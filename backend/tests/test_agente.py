"""Pruebas reproducibles del agente Musiq Live.

- El modelo de lenguaje es un guion (LLMGuionado): cada prueba dice qué decide el modelo, y se
  revisa lo que hace el código con esa decisión. No hace falta clave ni internet.
- El servicio de predicción es el real: POST /api/predict de la app, con el modelo provisional
  de 6 canciones, llamado por HTTP (ASGITransport). El resultado del clasificador es real.
- Las API externas (Wikipedia, MusicBrainz, setlist.fm, Ticketmaster, Open-Meteo, tipo de
  cambio, feriados) son respuestas fijas.

Las cinco pruebas que pide el enunciado son las primeras; las demás cubren las reglas del
código: guardrails, topes, umbral del router, validación de entrada y validador del plan.
"""

import asyncio
import dataclasses
import json
from datetime import date

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.agente.agente import (
    MENSAJE_ACLARAR,
    MENSAJE_FUERA_DE_ALCANCE,
    MENSAJE_LLM_CAIDO,
    AgenteMusiqLive,
)
from backend.app.agente.config import cargar_config
from backend.app.agente.demo import FUENTE_DEMO, conciertos_demo
from backend.app.agente.especialista import MENSAJE_PREDICCION_CAIDA
from backend.app.agente.esquemas import (
    Concierto,
    ConsultaAgente,
    CostosPlan,
    Lugar,
    PasoItinerario,
    PropuestaViaje,
    Ruta,
)
from backend.app.agente.http import ClienteHTTP
from backend.app.agente.investigacion import Investigador
from backend.app.agente.llm import ErrorLLM, LlamadaHerramienta
from backend.app.agente.planificacion import (
    Contexto,
    Geografia,
    enlaces,
    previsiones,
    validar,
)
from backend.app.agente.textos import mismo_nombre, numeros_en
from backend.app.main import app, cargar_predictor
from src.modelo_provisional import entrenar_provisional
from src.pipeline import guardar

HOY = date(2026, 12, 8)
FRAGMENTO = "guardé tu risa en una caja azul"


# ── Modelo de lenguaje guionado ──────────────────────────────────────────────────────────


class SesionGuionada:
    def __init__(self, turnos: list[list[LlamadaHerramienta]]):
        self.turnos = list(turnos)
        self.devueltos: list[tuple[str, dict]] = []  # lo que el código le devolvió al modelo

    async def siguiente(self):
        if not self.turnos:
            raise AssertionError("El guion no tiene más pasos")
        return self.turnos.pop(0)

    def devolver(self, resultados):
        self.devueltos += [(llamada.nombre, contenido) for llamada, contenido in resultados]


class LLMGuionado:
    nombre = "guionado"

    def __init__(self, estructuradas=(), turnos=(), falla=False):
        self.estructuradas = list(estructuradas)
        self.turnos = list(turnos)
        self.falla = falla
        self.prompts: list[str] = []
        self.sesiones: list[SesionGuionada] = []

    async def estructurado(self, esquema, *, sistema, prompt):
        if self.falla:
            raise ErrorLLM("sin conexión")
        self.prompts.append(prompt)
        salida = self.estructuradas.pop(0)
        assert isinstance(salida, esquema)
        return salida

    def sesion(self, *, sistema, mensajes, herramientas):
        sesion = SesionGuionada(self.turnos)
        self.sesiones.append(sesion)
        return sesion


def llamar(nombre: str, **argumentos) -> list[LlamadaHerramienta]:
    return [LlamadaHerramienta(nombre=nombre, argumentos=argumentos)]


def ruta(especialista: str, confianza: float = 0.95) -> Ruta:
    return Ruta(especialista=especialista, confianza=confianza, motivo="prueba")


# ── API externas falsas ──────────────────────────────────────────────────────────────────

CONCIERTO_SANTIAGO = {
    "name": "Mara Sol en vivo",
    "url": "https://www.ticketmaster.cl/mara-sol",
    "dates": {"start": {"localDate": "2027-02-20", "localTime": "21:00:00"}},
    "priceRanges": [{"min": 50, "currency": "USD"}],
    "_embedded": {
        "venues": [{
            "name": "Movistar Arena",
            "city": {"name": "Santiago"},
            "country": {"name": "Chile", "countryCode": "CL"},
            "location": {"latitude": "-33.46", "longitude": "-70.65"},
        }],
        "attractions": [{"name": "Mara Sol"}],
    },
}
TRIBUTO = {  # otra banda con el nombre del artista: el código debe descartarla
    **CONCIERTO_SANTIAGO,
    "name": "Tributo a Mara Sol",
    "dates": {"start": {"localDate": "2027-01-10"}},
    "_embedded": {**CONCIERTO_SANTIAGO["_embedded"], "attractions": [{"name": "Banda Tributo"}]},
}


def api_externa(request: httpx.Request, fallan: set[str] = frozenset()) -> httpx.Response:
    host, ruta_url = request.url.host, request.url.path
    if host in fallan:
        return httpx.Response(500)
    if host == "es.wikipedia.org" and ruta_url.endswith("api.php"):
        return httpx.Response(200, json={"query": {"search": [{"title": "Mara Sol"}]}})
    if host == "es.wikipedia.org":
        return httpx.Response(200, json={
            "type": "standard",
            "extract": "Mara Sol es una cantante de pop latino.",
            "content_urls": {"desktop": {"page": "https://es.wikipedia.org/wiki/Mara_Sol"}},
        })
    if host == "musicbrainz.org" and "/artist" in ruta_url:
        return httpx.Response(200, json={"artists": [{"id": "mb-1", "name": "Mara Sol"}]})
    if host == "musicbrainz.org":
        return httpx.Response(200, json={"release-groups": [
            {"title": "Viejo", "first-release-date": "2020-01-01", "primary-type": "Album"},
            {"title": "Caja Azul", "first-release-date": "2026-09-01", "primary-type": "Album"},
            {"title": "Futuro", "first-release-date": "2027-05-01", "primary-type": "Album"},
        ]})
    if host == "api.setlist.fm":
        return httpx.Response(200, json={"setlist": [{
            "eventDate": "15-11-2026",
            "artist": {"name": "Mara Sol"},
            "venue": {"name": "Teatro Municipal", "city": {
                "name": "Lima", "country": {"name": "Perú", "code": "PE"},
                "coords": {"lat": -12.05, "long": -77.04},
            }},
            "url": "https://www.setlist.fm/setlist/mara-sol/lima",
        }]})
    if host == "app.ticketmaster.com":
        return httpx.Response(200, json={"_embedded": {"events": [TRIBUTO, CONCIERTO_SANTIAGO]}})
    if host == "geocoding-api.open-meteo.com":
        return httpx.Response(200, json={"results": [{
            "name": "La Paz", "country": "Bolivia", "country_code": "BO",
            "latitude": -16.5, "longitude": -68.15,
        }]})
    if host == "open.er-api.com":
        return httpx.Response(200, json={"rates": {"USD": 1, "BOB": 6.96, "CLP": 950}})
    if host == "date.nager.at":
        return httpx.Response(200, json=[])
    raise AssertionError(f"Consulta no prevista: {request.url}")


class Ruteador(httpx.AsyncBaseTransport):
    """musiq.test va al servicio de predicción; lo demás, a las API falsas."""

    def __init__(self, musiq: httpx.AsyncBaseTransport, externo: httpx.AsyncBaseTransport):
        self.musiq, self.externo = musiq, externo
        self.externas: list[str] = []

    async def handle_async_request(self, request):
        if request.url.host == "musiq.test":
            return await self.musiq.handle_async_request(request)
        self.externas.append(request.url.host)
        return await self.externo.handle_async_request(request)


# ── Fixtures ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def ruta_modelo(tmp_path_factory):
    return guardar(entrenar_provisional(), tmp_path_factory.mktemp("modelo") / "model.joblib")


@pytest.fixture
def servicio_prediccion(monkeypatch, ruta_modelo):
    """El /api/predict real de la app, con el modelo provisional cargado."""
    monkeypatch.setenv("MODELO_PATH", str(ruta_modelo))
    monkeypatch.setattr(app.state, "predictor", cargar_predictor(), raising=False)
    return httpx.ASGITransport(app=app)


@pytest.fixture
def config(tmp_path):
    return dataclasses.replace(
        cargar_config(),
        musiq_api_url="http://musiq.test",
        setlistfm_api_key="clave-prueba",
        ticketmaster_api_key="clave-prueba",
        modo_http="real",
        dir_registros=tmp_path / "registros",
    )


@pytest.fixture
def armar(config, servicio_prediccion):
    """Arma el agente con el guion del modelo y el transporte que pida cada prueba."""

    def _armar(llm, musiq=None, externo=None, **cambios):
        transporte = Ruteador(
            musiq or servicio_prediccion, externo or httpx.MockTransport(api_externa)
        )
        http = ClienteHTTP(timeout_s=5, transporte=transporte)
        agente = AgenteMusiqLive(dataclasses.replace(config, **cambios), llm, http,
                                 hoy=lambda: HOY)
        agente.especialista.investigador.pausa_musicbrainz_s = 0
        return agente, transporte

    return _armar


def consultar(agente, *textos: str):
    roles = ["usuario", "agente"]
    mensajes = [{"rol": roles[i % 2], "texto": t} for i, t in enumerate(textos)]
    return asyncio.run(agente.atender(ConsultaAgente(mensajes=mensajes)))


def pasos(respuesta, tipo=None):
    return [(p.tipo, p.nombre) for p in respuesta.bitacora.pasos if tipo in (None, p.tipo)]


def propuesta(transporte="avion", salida="2027-02-19", regreso="2027-02-22", **costos):
    base = {"entrada_bs": 400, "transporte_bs": 3100, "hospedaje_bs": 450, "comida_bs": 320,
            "otros_bs": 200}
    return PropuestaViaje(
        transporte=transporte,
        fecha_salida=salida,
        fecha_regreso=regreso,
        costos=CostosPlan(**{**base, **costos}),
        itinerario=[
            PasoItinerario(fecha=salida, actividad="Viaje"),
            PasoItinerario(fecha="2027-02-20", actividad="Concierto"),
            PasoItinerario(fecha=regreso, actividad="Regreso"),
        ],
        recomendaciones=["Compra con anticipación"],
    )


# ── 1. Caso válido: usa el clasificador real y responde ─────────────────────────────────


def test_caso_valido_usa_el_clasificador_e_investiga_al_artista(armar, config):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[
            llamar("identificar_cancion", texto=FRAGMENTO),
            llamar("investigar_artista", artista="Mara Sol"),
            llamar("responder", tipo="respuesta", mensaje="Es Ventana Azul de Mara Sol."),
        ],
    )
    agente, transporte = armar(llm)
    respuesta = consultar(agente, FRAGMENTO)

    assert respuesta.tipo == "respuesta"
    assert respuesta.ruta == "identificar"
    # El resultado viene del clasificador real del primer parcial.
    assert (respuesta.cancion.titulo, respuesta.cancion.artista) == ("Ventana Azul", "Mara Sol")
    informe = respuesta.artista
    assert informe.ultimo_lanzamiento.titulo == "Caja Azul"  # no el de 2027, que no salió
    assert informe.ultimo_concierto.ciudad == "Lima"
    assert [c.ciudad for c in informe.proximos_conciertos] == ["Santiago"]  # sin el tributo
    assert {f.nombre for f in informe.fuentes} == {
        "Wikipedia", "MusicBrainz", "setlist.fm", "Ticketmaster"
    }
    # Bitácora: ruta, herramientas y las cuatro fuentes consultadas en paralelo.
    assert ("router", "identificar") in pasos(respuesta)
    assert ("herramienta", "identificar_cancion") in pasos(respuesta)
    assert len([p for p in pasos(respuesta) if p[1].startswith("fuente:")]) == 4
    assert respuesta.bitacora.errores == 0
    # Y queda guardada en JSONL, un paso por línea.
    archivo = config.dir_registros / f"{respuesta.bitacora.id}.jsonl"
    lineas = [json.loads(linea) for linea in archivo.read_text(encoding="utf-8").splitlines()]
    assert lineas[0]["evento"] == "inicio" and lineas[-1]["evento"] == "fin"


# ── 2. Otra ruta y otro patrón: planificar el viaje (proponer → validar → corregir) ──────


def test_ruta_viaje_planifica_y_el_validador_hace_corregir(armar):
    tarde = propuesta("bus", salida="2027-02-19")  # en bus son ~45 h: llega tarde al show
    bien = propuesta("avion", salida="2027-02-19")
    llm = LLMGuionado(
        estructuradas=[ruta("viaje"), tarde, bien],
        turnos=[
            llamar("identificar_cancion", texto=FRAGMENTO),
            llamar("investigar_artista", artista="Mara Sol"),
            llamar("planificar_viaje", origen="La Paz", presupuesto_bs=6000, numero_concierto=1),
            llamar("responder", tipo="respuesta", mensaje="Te armé el plan en avión."),
        ],
    )
    agente, _ = armar(llm)
    respuesta = consultar(
        agente, FRAGMENTO, "Es Ventana Azul de Mara Sol. ¿Planeo tu viaje?",
        "sí, quiero ir al de Santiago, salgo de La Paz y tengo 6000 Bs",
    )

    plan = respuesta.plan
    assert respuesta.tipo == "respuesta" and respuesta.ruta == "viaje"
    assert plan.valido and plan.revisiones == 1
    # El primer intento falló por la hora de llegada, y se le pidió corregir.
    assert "tarde para el show" in llm.prompts[-1]
    # El total lo suma el código, no el modelo.
    assert plan.total_bs == 400 + 3100 + 450 + 320 + 200
    assert {e.nombre for e in plan.enlaces} >= {"Entradas", "Vuelos", "Hospedaje", "Cómo llegar"}
    assert any("Documento de viaje" in p for p in plan.previsiones)  # Bolivia → Chile
    assert ("llm", "planificador:corregir") in pasos(respuesta)


# ── 3. Información incompleta: pregunta en vez de inventar ──────────────────────────────


def test_incompleto_no_inventa_el_origen_y_pregunta(armar):
    llm = LLMGuionado(
        estructuradas=[ruta("viaje")],
        turnos=[
            llamar("identificar_cancion", texto=FRAGMENTO),
            llamar("investigar_artista", artista="Mara Sol"),
            # El modelo inventa un origen y un presupuesto que el usuario no dijo:
            llamar("planificar_viaje", origen="Cochabamba", presupuesto_bs=3000,
                   numero_concierto=1),
            llamar("responder", tipo="pregunta",
                   mensaje="¿Desde qué ciudad sales y cuánto quieres gastar?"),
        ],
    )
    agente, _ = armar(llm)
    respuesta = consultar(agente, f"{FRAGMENTO}. Quiero ir a su próximo concierto")

    assert respuesta.tipo == "pregunta"
    assert respuesta.plan is None
    devuelto = dict(llm.sesiones[0].devueltos)["planificar_viaje"]
    assert "no escribió esa ciudad" in devuelto["error"]


def test_sin_fragmento_no_responde_sin_el_clasificador(armar):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[
            llamar("responder", tipo="respuesta", mensaje="Creo que es una de Shakira."),
            llamar("responder", tipo="pregunta", mensaje="¿Me escribes un fragmento?"),
        ],
    )
    agente, transporte = armar(llm)
    respuesta = consultar(agente, "¿cómo se llama esa canción que suena en la radio?")

    assert respuesta.tipo == "pregunta"
    assert "identificar_cancion" in llm.sesiones[0].devueltos[0][1]["error"]
    assert transporte.externas == []


# ── 4. Fuera de alcance: no usa herramientas ─────────────────────────────────────────────


def test_fuera_de_alcance_responde_sin_usar_herramientas(armar):
    llm = LLMGuionado(estructuradas=[ruta("fuera_de_alcance")])
    agente, transporte = armar(llm)
    respuesta = consultar(agente, "hazme la tarea de cálculo")

    assert respuesta.tipo == "fuera_de_alcance"
    assert respuesta.mensaje == MENSAJE_FUERA_DE_ALCANCE
    assert llm.sesiones == []
    assert respuesta.bitacora.llamadas_herramientas == 0
    assert transporte.externas == []


# ── 5. Falla del servicio de predicción: compuerta con mensaje claro ────────────────────


@pytest.mark.parametrize("musiq", [
    httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("apagado"))),
    httpx.MockTransport(lambda r: httpx.Response(503, json={"detail": "sin modelo"})),
], ids=["sin_conexion", "sin_modelo"])
def test_servicio_de_prediccion_caido_corta_con_un_mensaje_claro(armar, musiq):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[
            llamar("identificar_cancion", texto=FRAGMENTO),
            llamar("investigar_artista", artista="Mara Sol"),
        ],
    )
    agente, transporte = armar(llm, musiq=musiq)
    respuesta = consultar(agente, FRAGMENTO)

    assert respuesta.tipo == "error"
    assert respuesta.mensaje == MENSAJE_PREDICCION_CAIDA
    assert ("compuerta", "prediccion_no_disponible") in pasos(respuesta)
    assert transporte.externas == []  # no siguió con ninguna otra herramienta
    assert len(llm.sesiones[0].turnos) == 1  # ni volvió a preguntarle al modelo


# ── Guardrails y topes ───────────────────────────────────────────────────────────────────


def test_solo_investiga_artistas_que_devolvio_el_clasificador(armar):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[
            llamar("identificar_cancion", texto=FRAGMENTO),
            llamar("investigar_artista", artista="Shakira"),
            llamar("responder", tipo="respuesta", mensaje="Es Ventana Azul de Mara Sol."),
        ],
    )
    agente, transporte = armar(llm)
    respuesta = consultar(agente, FRAGMENTO)

    assert "no está entre las candidatas" in dict(llm.sesiones[0].devueltos)[
        "investigar_artista"]["error"]
    assert respuesta.artista is None
    assert transporte.externas == []


def _prediccion_dudosa(request):
    return httpx.Response(200, json={
        "titulo": "Ventana Azul", "artista": "Mara Sol", "probabilidad": 0.21,
        "candidatas": [
            {"titulo": "Ventana Azul", "artista": "Mara Sol", "probabilidad": 0.21},
            {"titulo": "Río de Cristal", "artista": "Dúo Brisa", "probabilidad": 0.2},
        ],
        "frase": None, "confianza_baja": True, "pasos": {}, "busqueda_id": None,
    })


def test_confianza_baja_con_artistas_distintos_obliga_a_preguntar(armar):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[
            llamar("identificar_cancion", texto="una caja con lluvia azul"),
            llamar("investigar_artista", artista="Mara Sol"),
            llamar("responder", tipo="pregunta", mensaje="¿Es de Mara Sol o de Dúo Brisa?"),
        ],
    )
    agente, transporte = armar(llm, musiq=httpx.MockTransport(_prediccion_dudosa))
    respuesta = consultar(agente, "una caja con lluvia azul")

    assert respuesta.tipo == "pregunta"
    assert respuesta.cancion.artista_seguro is False
    assert "pregunta" in dict(llm.sesiones[0].devueltos)["investigar_artista"]["error"]
    assert transporte.externas == []


def test_si_el_usuario_elige_el_artista_se_investiga(armar):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[
            llamar("identificar_cancion", texto="una caja con lluvia azul"),
            llamar("investigar_artista", artista="Mara Sol"),
            llamar("responder", tipo="respuesta", mensaje="Es de Mara Sol."),
        ],
    )
    agente, _ = armar(llm, musiq=httpx.MockTransport(_prediccion_dudosa))
    respuesta = consultar(agente, "una caja con lluvia azul", "¿Mara Sol o Dúo Brisa?",
                          "es la de mara sol")

    assert respuesta.tipo == "respuesta"
    assert respuesta.artista.proximos_conciertos


def test_tope_de_herramientas_corta_el_bucle(armar):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[llamar("identificar_cancion", texto=FRAGMENTO)] * 10,
    )
    agente, _ = armar(llm, max_pasos=10, max_herramientas=3)
    respuesta = consultar(agente, FRAGMENTO)

    assert respuesta.bitacora.llamadas_herramientas == 3
    assert ("compuerta", "tope_de_herramientas") in pasos(respuesta)
    assert respuesta.tipo == "respuesta" and "Ventana Azul" in respuesta.mensaje


def test_tope_de_pasos_corta_el_bucle(armar):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[llamar("responder", tipo="respuesta", mensaje="sin clasificador")] * 10,
    )
    agente, _ = armar(llm, max_pasos=2)
    respuesta = consultar(agente, FRAGMENTO)

    assert ("compuerta", "tope_de_pasos") in pasos(respuesta)
    assert respuesta.tipo == "error"


def test_poca_confianza_del_router_pide_aclaracion(armar):
    llm = LLMGuionado(estructuradas=[ruta("identificar", confianza=0.3)])
    agente, _ = armar(llm)
    respuesta = consultar(agente, "mmm")

    assert (respuesta.tipo, respuesta.mensaje) == ("pregunta", MENSAJE_ACLARAR)
    assert ("compuerta", "umbral_del_router") in pasos(respuesta)
    assert llm.sesiones == []


def test_si_el_modelo_no_responde_se_avisa(armar):
    agente, _ = armar(LLMGuionado(falla=True))
    respuesta = consultar(agente, FRAGMENTO)
    assert (respuesta.tipo, respuesta.mensaje) == ("error", MENSAJE_LLM_CAIDO)


def test_una_fuente_caida_no_tumba_a_las_demas():
    async def correr():
        externo = httpx.MockTransport(
            lambda r: api_externa(r, fallan={"app.ticketmaster.com"})
        )
        http = ClienteHTTP(timeout_s=5, transporte=externo)
        investigador = Investigador(http, setlistfm_api_key=None, ticketmaster_api_key="x",
                                    max_proximos=5, hoy=lambda: HOY, pausa_musicbrainz_s=0)
        return await investigador.investigar("Mara Sol")

    informe = asyncio.run(correr())
    assert informe.resumen and informe.ultimo_lanzamiento
    assert informe.proximos_conciertos == [] and informe.ultimo_concierto is None
    assert sorted(f.split(":")[0] for f in informe.faltantes) == ["Ticketmaster", "setlist.fm"]


def test_las_fuentes_se_consultan_en_paralelo():
    async def lenta(request):
        await asyncio.sleep(0.3)
        return api_externa(request)

    async def correr():
        http = ClienteHTTP(timeout_s=5, transporte=httpx.MockTransport(lenta))
        investigador = Investigador(http, setlistfm_api_key="x", ticketmaster_api_key="x",
                                    max_proximos=5, hoy=lambda: HOY, pausa_musicbrainz_s=0)
        return await investigador.investigar("Mara Sol")

    informe = asyncio.run(correr())
    # 6 consultas de 0,3 s: en serie serían 1,8 s; en paralelo, lo que tarda la fuente más
    # larga (Wikipedia y MusicBrainz hacen dos consultas seguidas).
    assert informe.segundos_sumados >= 1.7
    assert informe.segundos_reloj < 1.0


# ── Validación de entrada en la API ──────────────────────────────────────────────────────


@pytest.fixture
def cliente_api(monkeypatch):
    monkeypatch.setattr(app.state, "agente", None, raising=False)
    return TestClient(app)  # sin «with»: no hace falta cargar el modelo para estas pruebas


@pytest.mark.parametrize("mensajes", [
    [],
    [{"rol": "agente", "texto": "hola"}],
    [{"rol": "usuario", "texto": "   "}],
    [{"rol": "usuario", "texto": "a" * 1001}],
    [{"rol": "usuario", "texto": "hola"}] * 21,
], ids=["vacia", "termina_en_agente", "en_blanco", "muy_largo", "demasiados"])
def test_entrada_invalida_es_422_sin_llamar_al_modelo(cliente_api, mensajes):
    respuesta = cliente_api.post("/api/agente", json={"mensajes": mensajes})
    assert respuesta.status_code == 422


def test_sin_clave_de_gemini_responde_503(cliente_api, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    respuesta = cliente_api.post("/api/agente", json={"mensajes": [
        {"rol": "usuario", "texto": FRAGMENTO}
    ]})
    assert respuesta.status_code == 503
    assert "GEMINI_API_KEY" in respuesta.json()["detail"]


# ── Validador del plan: lo que se revisa con código ─────────────────────────────────────


@pytest.fixture
def contexto(config):
    concierto = Concierto(fecha=date(2027, 2, 20), hora="21:00", ciudad="Santiago",
                          pais="Chile", codigo_pais="CL", fuente="Ticketmaster",
                          precio_min=50, moneda="USD")
    return Contexto(
        concierto=concierto,
        origen=Lugar(nombre="La Paz", pais="Bolivia", codigo_pais="BO",
                     latitud=-16.5, longitud=-68.15),
        destino=Lugar(nombre="Santiago", pais="Chile", codigo_pais="CL",
                      latitud=-33.46, longitud=-70.65),
        distancia_km=2470,
        presupuesto_bs=6000,
        hoy=HOY,
        referencias=config.referencias,
        bs_por_unidad={"USD": 6.96},
        feriados=[(date(2027, 2, 21), "Feriado de prueba", "CL")],
    )


def test_validador_acepta_un_plan_correcto_y_avisa_feriados(contexto):
    revision = validar(propuesta(), contexto)
    assert revision.valido, revision.problemas
    assert revision.noches == 3
    assert any("feriado" in a for a in revision.avisos)


@pytest.mark.parametrize(("cambios", "problema"), [
    ({"salida": "2026-12-01"}, "anterior a hoy"),
    ({"salida": "20/02/2027"}, "AAAA-MM-DD"),
    ({"regreso": "2027-02-20"}, "misma noche"),
    ({"transporte": "bus"}, "tarde para el show"),
    ({"entrada_bs": 100}, "entrada más barata"),
    ({"transporte_bs": 500}, "transporte_bs"),
    ({"otros_bs": 5000}, "supera el presupuesto"),
], ids=["salida_pasada", "fecha_mal_escrita", "regreso_misma_noche", "llega_tarde",
        "entrada_barata", "transporte_irreal", "sin_presupuesto"])
def test_validador_rechaza(contexto, cambios, problema):
    revision = validar(propuesta(**cambios), contexto)
    assert not revision.valido
    assert any(problema in p for p in revision.problemas), revision.problemas


def test_validador_exige_avion_para_distancias_largas(contexto):
    contexto.distancia_km = 9000
    revision = validar(propuesta("auto", salida="2027-02-10"), contexto)
    assert any("Usa avión" in p for p in revision.problemas)


def test_validador_exige_el_dia_del_concierto_en_el_itinerario(contexto):
    plan = propuesta()
    plan.itinerario = [PasoItinerario(fecha="2027-02-19", actividad="Viaje")]
    assert any("día del concierto" in p for p in validar(plan, contexto).problemas)


# ── Conciertos de demostración (sin claves de setlist.fm ni Ticketmaster) ───────────────


def test_conciertos_demo_son_repetibles_futuros_y_estan_marcados():
    ultimo, proximos = conciertos_demo("Mara Sol", HOY)
    assert (ultimo, proximos) == conciertos_demo("Mara Sol", HOY)  # la demo se puede repetir
    assert ultimo.fecha < HOY < proximos[0].fecha
    assert [c.fecha for c in proximos] == sorted(c.fecha for c in proximos)
    assert (proximos[0].fecha - HOY).days < 16  # el primero cae dentro del pronóstico del clima
    todos = [ultimo, *proximos]
    assert all(c.fuente == FUENTE_DEMO and c.url is None for c in todos)  # sin enlaces falsos
    assert len({(c.lugar, c.ciudad) for c in todos}) == 4
    assert all(c.precio_min and c.moneda and c.hora for c in proximos)


def test_sin_claves_el_modo_demo_avisa_y_no_consulta_esas_api():
    hosts = []

    def registrar(request):
        hosts.append(request.url.host)
        return api_externa(request)

    async def correr(demo):
        http = ClienteHTTP(timeout_s=5, transporte=httpx.MockTransport(registrar))
        investigador = Investigador(http, setlistfm_api_key=None, ticketmaster_api_key=None,
                                    max_proximos=2, hoy=lambda: HOY, pausa_musicbrainz_s=0,
                                    conciertos_demo=demo)
        return await investigador.investigar("Mara Sol")

    sin_demo = asyncio.run(correr(False))  # por defecto no se simula nada
    assert sin_demo.ultimo_concierto is None and sin_demo.proximos_conciertos == []

    informe = asyncio.run(correr(True))
    assert informe.ultimo_concierto.fuente == FUENTE_DEMO
    assert len(informe.proximos_conciertos) == 2  # respeta el tope
    assert any("SIMULADOS" in f for f in informe.faltantes)
    assert {f.nombre for f in informe.fuentes} == {"Wikipedia", "MusicBrainz"}
    assert not {"api.setlist.fm", "app.ticketmaster.com"} & set(hosts)


def test_el_modelo_recibe_la_fuente_simulada_para_poder_avisarla(armar):
    llm = LLMGuionado(
        estructuradas=[ruta("identificar")],
        turnos=[
            llamar("identificar_cancion", texto=FRAGMENTO),
            llamar("investigar_artista", artista="Mara Sol"),
            llamar("responder", tipo="respuesta", mensaje="Fechas simuladas para la demo."),
        ],
    )
    agente, transporte = armar(llm, setlistfm_api_key=None, ticketmaster_api_key=None,
                               conciertos_demo=True)
    respuesta = consultar(agente, FRAGMENTO)

    assert respuesta.tipo == "respuesta"
    assert all(c.fuente == FUENTE_DEMO for c in respuesta.artista.proximos_conciertos)
    devuelto = dict(llm.sesiones[0].devueltos)["investigar_artista"]
    assert FUENTE_DEMO in json.dumps(devuelto, ensure_ascii=False)
    assert "app.ticketmaster.com" not in transporte.externas


def test_plan_con_concierto_simulado_lo_avisa_y_no_inventa_enlace_de_entradas(contexto):
    contexto.concierto = contexto.concierto.model_copy(update={"fuente": FUENTE_DEMO})
    plan = propuesta()
    revision = validar(plan, contexto)
    assert revision.valido, revision.problemas
    assert any("SIMULADOS" in p for p in previsiones(contexto, plan, revision))
    assert "Entradas" not in {e.nombre for e in enlaces(contexto, plan, revision)}


def test_sin_pais_el_origen_es_la_ciudad_mas_poblada():
    # Open-Meteo devuelve primero La Paz de México; el viaje sale de La Paz, Bolivia.
    resultados = [
        {"name": "La Paz", "country": "México", "country_code": "MX", "latitude": 24.14,
         "longitude": -110.31, "population": 250141},
        {"name": "La Paz", "country": "Bolivia", "country_code": "BO", "latitude": -16.5,
         "longitude": -68.15, "population": 2004652},
    ]
    transporte = httpx.MockTransport(lambda r: httpx.Response(200, json={"results": resultados}))
    geografia = Geografia(ClienteHTTP(timeout_s=5, transporte=transporte))
    assert asyncio.run(geografia.lugar("La Paz")).codigo_pais == "BO"
    assert asyncio.run(geografia.lugar("La Paz, México")).codigo_pais == "MX"


# ── Textos ───────────────────────────────────────────────────────────────────────────────


def test_nombres_sin_tildes_perdidas_y_montos():
    assert mismo_nombre("Sebastin Yatra", "Sebastián Yatra")
    assert mismo_nombre("Maná (banda)", "Mana")
    assert not mismo_nombre("Mara Sol", "Banda Tributo")
    assert numeros_en("tengo 3.000 Bs, o 2,5 mil, o 4k") == [3000, 2500, 4000]
