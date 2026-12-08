"""Patrón de Uso de herramientas: el bucle del especialista.

El modelo decide en cada paso qué herramienta usar (preguntar, ejecutar o responder); el código
ejecuta la herramienta, revisa sus reglas y le devuelve el resultado. El código también pone los
límites: máximo de pasos, máximo de herramientas y la compuerta del servicio de predicción.

Reglas que el código hace cumplir, diga lo que diga el modelo:
- investigar_artista solo acepta un artista que el clasificador devolvió en esta ejecución; con
  confianza baja y candidatas de distintos artistas, solo el que el usuario eligió.
- planificar_viaje solo usa un origen y un presupuesto que el usuario escribió.
- No se responde sin haber usado el clasificador (o sin haber preguntado lo que falta).
- Si el servicio de predicción está caído, se corta todo con un mensaje fijo.
"""

from dataclasses import dataclass

from backend.app.agente.bitacora import Bitacora, Cronometro
from backend.app.agente.config import ConfigAgente
from backend.app.agente.esquemas import (
    CancionIdentificada,
    InformeArtista,
    Mensaje,
    PlanValidado,
)
from backend.app.agente.http import ClienteHTTP
from backend.app.agente.investigacion import Investigador
from backend.app.agente.llm import LLM, DefinicionHerramienta, LlamadaHerramienta
from backend.app.agente.planificacion import ErrorPlan, Planificador
from backend.app.agente.prediccion import (
    PrediccionNoDisponible,
    TextoInvalido,
    identificar_cancion,
)
from backend.app.agente.textos import contiene_nombre, mismo_nombre, numeros_en

MENSAJE_PREDICCION_CAIDA = (
    "El servicio que identifica las canciones no está disponible en este momento, así que no "
    "puedo seguir. Intenta de nuevo en unos minutos."
)
MAX_MENSAJE = 1500

# ── Herramientas que ve el modelo ────────────────────────────────────────────────────────

IDENTIFICAR = DefinicionHerramienta(
    nombre="identificar_cancion",
    descripcion="Identifica la canción con el clasificador de Musiq (TF-IDF + KNN / Naive "
    "Bayes) a partir de un fragmento de su letra. Devuelve la canción, el artista, la "
    "probabilidad, si la confianza es baja, si el artista es seguro y las candidatas.",
    parametros={
        "type": "object",
        "properties": {
            "texto": {
                "type": "string",
                "description": "El fragmento de letra tal como lo escribió el usuario.",
            }
        },
        "required": ["texto"],
    },
)
INVESTIGAR = DefinicionHerramienta(
    nombre="investigar_artista",
    descripcion="Consulta a la vez Wikipedia, MusicBrainz, setlist.fm y Ticketmaster: quién es "
    "el artista, su último lanzamiento, su último concierto y sus próximos conciertos. Solo "
    "acepta un artista que identificar_cancion devolvió.",
    parametros={
        "type": "object",
        "properties": {
            "artista": {
                "type": "string",
                "description": "Nombre del artista, bien escrito (con sus tildes).",
            }
        },
        "required": ["artista"],
    },
)
PLANIFICAR = DefinicionHerramienta(
    nombre="planificar_viaje",
    descripcion="Planifica el viaje a uno de los próximos conciertos del artista: transporte, "
    "fechas, costos, itinerario, previsiones y enlaces. El plan lo revisa un validador con "
    "código. Necesita que antes se haya usado investigar_artista.",
    parametros={
        "type": "object",
        "properties": {
            "origen": {
                "type": "string",
                "description": "Ciudad desde donde sale el usuario, como la escribió "
                "(puede llevar el país: «Cochabamba, Bolivia»).",
            },
            "presupuesto_bs": {
                "type": "number",
                "description": "Presupuesto total en bolivianos que dijo el usuario.",
            },
            "numero_concierto": {
                "type": "integer",
                "description": "Cuál de los próximos conciertos: 1 es el más cercano en fecha.",
            },
        },
        "required": ["origen", "presupuesto_bs", "numero_concierto"],
    },
)
RESPONDER = DefinicionHerramienta(
    nombre="responder",
    descripcion="Termina tu turno con un mensaje para el usuario: una respuesta final o una "
    "pregunta cuando falta información.",
    parametros={
        "type": "object",
        "properties": {
            "tipo": {"type": "string", "enum": ["respuesta", "pregunta"]},
            "mensaje": {"type": "string", "description": "Texto para el usuario, en español."},
        },
        "required": ["tipo", "mensaje"],
    },
)

COMUN = """Eres Musiq Live, el asistente de la app Musiq: identificas canciones en español a \
partir de un fragmento de su letra y cuentas qué está haciendo el artista. Hablas en español, \
breve y cercano. En cada paso usas una herramienta; para terminar usas «responder».

Cómo trabajar:
1. La canción siempre sale del clasificador: usa identificar_cancion con el fragmento de letra \
que el usuario escribió (en este mensaje o antes en la conversación), tal cual. Si no hay ningún \
fragmento, usa responder con tipo "pregunta" y pídelo.
2. Si artista_seguro es true, usa investigar_artista con ese artista sin preguntar. Si el \
nombre del catálogo perdió tildes (por ejemplo «Sebastin Yatra»), escríbelo bien \
(«Sebastián Yatra»).
3. Si artista_seguro es false, usa responder con tipo "pregunta": muestra las 2 o 3 primeras \
candidatas (canción y artista) y pregunta cuál es. Si el usuario ya eligió una en la \
conversación, investiga ese artista.
- Usa solo datos que devolvieron las herramientas. No inventes fechas, lugares ni precios.
- Nunca escribas la letra de una canción.
- No pegues enlaces: la interfaz los muestra junto a tu mensaje.
- Si una herramienta devuelve "error", corrige y sigue, o explícale el problema al usuario.
- Si un concierto tiene fuente "Demo (simulado)", di una vez, claramente, que esas \
fechas y precios son simulados para la demostración."""

SISTEMA_IDENTIFICAR = COMUN + """
4. Al terminar, usa responder con tipo "respuesta", en 4 a 6 líneas: canción y artista, qué está \
haciendo (su último lanzamiento), su último concierto y el próximo. Si algún dato faltó, dilo en \
una frase. Si hay próximos conciertos, termina ofreciendo planear el viaje a uno."""

SISTEMA_VIAJE = COMUN + """
4. Para planificar necesitas la ciudad de origen y el presupuesto en bolivianos, dichos por el \
usuario, y cuál concierto (1 = el más cercano, si no dijo otro). Si falta el origen o el \
presupuesto, usa responder con tipo "pregunta" y pide solo eso. Nunca los inventes.
5. Usa planificar_viaje. Al responder, resume el plan en 4 a 6 líneas: transporte, fechas, \
total y si alcanza el presupuesto. Copia los números tal como los devolvió la herramienta: no \
calcules nada. Si el plan no es válido, explica por qué con los problemas que devolvió.
6. Si el artista no tiene conciertos anunciados, dilo y responde sin planificar."""


# ── Estado de una ejecución ──────────────────────────────────────────────────────────────


@dataclass
class Estado:
    mensajes: list[Mensaje]
    cancion: CancionIdentificada | None = None
    informe: InformeArtista | None = None
    plan: PlanValidado | None = None
    herramientas_usadas: int = 0

    @property
    def texto_del_usuario(self) -> str:
        return "\n".join(m.texto for m in self.mensajes if m.rol == "usuario")


@dataclass
class Final:
    tipo: str  # respuesta | pregunta | error
    mensaje: str


class ReglaIncumplida(Exception):
    """El modelo pidió algo que las reglas no permiten: se le devuelve como error."""


def _para_el_modelo_cancion(c: CancionIdentificada) -> dict:
    # Sin la frase: el modelo no necesita la letra y así no la repite.
    return {
        "titulo": c.titulo,
        "artista": c.artista,
        "probabilidad": round(c.probabilidad, 3),
        "confianza_baja": c.confianza_baja,
        "artista_seguro": c.artista_seguro,
        "candidatas": [
            {"titulo": x.titulo, "artista": x.artista, "probabilidad": round(x.probabilidad, 3)}
            for x in c.candidatas[:3]
        ],
    }


def _para_el_modelo_informe(i: InformeArtista) -> dict:
    return {
        "artista": i.artista,
        "resumen": i.resumen,
        "ultimo_lanzamiento": i.ultimo_lanzamiento.model_dump() if i.ultimo_lanzamiento else None,
        "ultimo_concierto": (
            i.ultimo_concierto.model_dump(
                mode="json", include={"fecha", "ciudad", "pais", "lugar", "fuente"}
            )
            if i.ultimo_concierto
            else None
        ),
        "proximos_conciertos": [
            {
                "numero": n,
                **c.model_dump(
                    mode="json",
                    include={
                        "fecha", "hora", "ciudad", "pais", "lugar", "precio_min", "moneda", "fuente"
                    },
                ),
            }
            for n, c in enumerate(i.proximos_conciertos, start=1)
        ],
        "faltantes": i.faltantes,
    }


def _para_el_modelo_plan(p: PlanValidado) -> dict:
    return {
        "valido": p.valido,
        "transporte": p.propuesta.transporte,
        "fecha_salida": p.propuesta.fecha_salida,
        "fecha_regreso": p.propuesta.fecha_regreso,
        "noches": p.noches,
        "horas_de_viaje_por_tramo": p.horas_de_viaje,
        "total_bs": p.total_bs,
        "presupuesto_bs": p.presupuesto_bs,
        "concierto": f"{p.concierto.fecha} en {p.concierto.lugar or p.concierto.ciudad}, "
        f"{p.concierto.ciudad} ({p.concierto.pais})",
        "problemas": p.problemas,
        "avisos": p.avisos[:3],
        "revisiones_del_validador": p.revisiones,
    }


# ── El especialista ──────────────────────────────────────────────────────────────────────


class Especialista:
    def __init__(
        self,
        llm: LLM,
        http: ClienteHTTP,
        config: ConfigAgente,
        investigador: Investigador,
        planificador: Planificador,
    ):
        self.llm = llm
        self.http = http
        self.config = config
        self.investigador = investigador
        self.planificador = planificador

    async def atender(self, ruta: str, estado: Estado, bitacora: Bitacora) -> Final:
        viaje = ruta == "viaje"
        herramientas = [IDENTIFICAR, INVESTIGAR, *([PLANIFICAR] if viaje else []), RESPONDER]
        sesion = self.llm.sesion(
            sistema=SISTEMA_VIAJE if viaje else SISTEMA_IDENTIFICAR,
            mensajes=estado.mensajes,
            herramientas=herramientas,
        )
        permitidas = {h.nombre for h in herramientas}

        for paso in range(1, self.config.max_pasos + 1):
            reloj = Cronometro()
            llamadas = await sesion.siguiente()
            pedidas = [ll.nombre for ll in llamadas]
            bitacora.anotar(
                "llm", f"especialista:{ruta}", {"paso": paso, "pide": pedidas}, reloj.ms
            )
            if not llamadas:
                bitacora.anotar("error", "sin_herramienta", {"paso": paso})
                break

            resultados: list[tuple[LlamadaHerramienta, dict]] = []
            for llamada in llamadas:
                if llamada.nombre == "responder":
                    final = self._responder(llamada.argumentos, estado, viaje)
                    if isinstance(final, Final):
                        bitacora.anotar("cierre", "responder", {"tipo": final.tipo})
                        return final
                    bitacora.anotar("error", "responder_rechazado", final)
                    resultados.append((llamada, final))
                    continue
                if estado.herramientas_usadas >= self.config.max_herramientas:
                    bitacora.anotar("compuerta", "tope_de_herramientas",
                                    {"maximo": self.config.max_herramientas})
                    return self._cierre_por_tope(estado)
                estado.herramientas_usadas += 1
                if llamada.nombre not in permitidas:
                    contenido = {"error": f"La herramienta {llamada.nombre} no existe aquí."}
                    bitacora.anotar("error", llamada.nombre, contenido)
                else:
                    contenido = await self._ejecutar(llamada, estado, bitacora)
                if contenido is None:  # compuerta: el servicio de predicción no responde
                    return Final("error", MENSAJE_PREDICCION_CAIDA)
                resultados.append((llamada, contenido))
            sesion.devolver(resultados)

        bitacora.anotar("compuerta", "tope_de_pasos", {"maximo": self.config.max_pasos})
        return self._cierre_por_tope(estado)

    # ── Ejecución de cada herramienta, con sus reglas ────────────────────────────────────

    async def _ejecutar(
        self, llamada: LlamadaHerramienta, estado: Estado, bitacora: Bitacora
    ) -> dict | None:
        reloj = Cronometro()
        args = llamada.argumentos
        try:
            if llamada.nombre == "identificar_cancion":
                estado.cancion = await identificar_cancion(
                    self.http, self.config.musiq_api_url, str(args.get("texto", ""))
                )
                resultado = {"resultado": _para_el_modelo_cancion(estado.cancion)}
            elif llamada.nombre == "investigar_artista":
                artista = self._artista_permitido(str(args.get("artista", "")), estado)
                estado.informe = await self.investigador.investigar(artista, bitacora.anotar)
                resultado = {"resultado": _para_el_modelo_informe(estado.informe)}
            elif llamada.nombre == "planificar_viaje":
                concierto, origen, presupuesto = self._viaje_permitido(args, estado)
                estado.plan = await self.planificador.planificar(
                    concierto, origen, presupuesto, bitacora.anotar
                )
                resultado = {"resultado": _para_el_modelo_plan(estado.plan)}
            else:
                raise ReglaIncumplida(f"Herramienta desconocida: {llamada.nombre}")
        except PrediccionNoDisponible as e:
            bitacora.anotar("compuerta", "prediccion_no_disponible", {"motivo": str(e)}, reloj.ms)
            return None
        except TextoInvalido as e:
            resultado = {"error": f"El fragmento no sirve: {e}. Pide al usuario otro fragmento."}
        except (ReglaIncumplida, ErrorPlan) as e:
            resultado = {"error": str(e)}

        bitacora.anotar(
            "error" if "error" in resultado else "herramienta",
            llamada.nombre,
            {"argumentos": args, **self._resumen_bitacora(llamada.nombre, resultado, estado)},
            reloj.ms,
        )
        return resultado

    @staticmethod
    def _resumen_bitacora(nombre: str, resultado: dict, estado: Estado) -> dict:
        if "error" in resultado:
            return {"error": resultado["error"]}
        if nombre == "identificar_cancion" and estado.cancion:
            c = estado.cancion
            return {"cancion": f"{c.titulo} — {c.artista}", "probabilidad": c.probabilidad,
                    "confianza_baja": c.confianza_baja, "artista_seguro": c.artista_seguro}
        if nombre == "investigar_artista" and estado.informe:
            i = estado.informe
            return {"proximos": len(i.proximos_conciertos), "faltantes": i.faltantes,
                    "segundos_reloj": i.segundos_reloj, "segundos_sumados": i.segundos_sumados}
        if nombre == "planificar_viaje" and estado.plan:
            p = estado.plan
            return {"valido": p.valido, "total_bs": p.total_bs, "revisiones": p.revisiones}
        return {}

    def _artista_permitido(self, pedido: str, estado: Estado) -> str:
        c = estado.cancion
        if c is None:
            raise ReglaIncumplida(
                "Primero usa identificar_cancion: solo se investigan artistas que devolvió "
                "el clasificador."
            )
        artistas = list(dict.fromkeys(x.artista for x in c.candidatas))
        elegido = next((a for a in artistas if mismo_nombre(a, pedido)), None)
        if elegido is None:
            raise ReglaIncumplida(
                f"«{pedido}» no está entre las candidatas del clasificador "
                f"({', '.join(artistas)}). Solo puedes investigar una de esas."
            )
        if not c.artista_seguro:
            titulos = [x.titulo for x in c.candidatas if x.artista == elegido]
            texto = estado.texto_del_usuario
            if not any(contiene_nombre(texto, n) for n in [elegido, pedido, *titulos]):
                raise ReglaIncumplida(
                    "La confianza es baja y las candidatas son de distintos artistas: usa "
                    "responder con tipo \"pregunta\" para que el usuario elija."
                )
        # Se usa la ortografía del modelo si es el mismo nombre: corrige las tildes perdidas.
        return pedido.strip() or elegido

    def _viaje_permitido(self, args: dict, estado: Estado):
        i = estado.informe
        if i is None:
            raise ReglaIncumplida("Primero usa investigar_artista para conocer sus conciertos.")
        if not i.proximos_conciertos:
            raise ReglaIncumplida(
                "El artista no tiene conciertos anunciados: no hay viaje que planificar."
            )
        try:
            numero = int(args.get("numero_concierto", 1))
            presupuesto = float(args.get("presupuesto_bs", 0))
        except (TypeError, ValueError) as e:
            raise ReglaIncumplida("numero_concierto y presupuesto_bs deben ser números.") from e
        if not 1 <= numero <= len(i.proximos_conciertos):
            raise ReglaIncumplida(
                f"numero_concierto debe estar entre 1 y {len(i.proximos_conciertos)}."
            )
        origen = str(args.get("origen", "")).strip()
        texto = estado.texto_del_usuario
        ciudad = origen.split(",")[0]
        if not ciudad or not contiene_nombre(texto, ciudad):
            raise ReglaIncumplida(
                "El usuario no escribió esa ciudad de origen. Pregúntale desde dónde sale; "
                "no la supongas."
            )
        if not any(abs(n - presupuesto) <= max(1, presupuesto * 0.01) for n in numeros_en(texto)):
            raise ReglaIncumplida(
                "El usuario no dijo ese presupuesto. Pregúntale cuánto quiere gastar en "
                "bolivianos; no lo supongas."
            )
        if not 0 < presupuesto <= self.config.presupuesto_max_bs:
            raise ReglaIncumplida(
                f"El presupuesto debe estar entre 1 y {self.config.presupuesto_max_bs:.0f} Bs."
            )
        return i.proximos_conciertos[numero - 1], origen, presupuesto

    def _responder(self, args: dict, estado: Estado, viaje: bool) -> Final | dict:
        tipo = args.get("tipo")
        mensaje = str(args.get("mensaje", "")).strip()
        if tipo not in ("respuesta", "pregunta") or not mensaje:
            return {"error": "responder necesita tipo (respuesta o pregunta) y un mensaje."}
        if tipo == "respuesta" and estado.cancion is None:
            return {"error": "Antes de responder usa identificar_cancion. Si el usuario no dio "
                    "un fragmento de letra, usa tipo \"pregunta\" y pídeselo."}
        sin_conciertos = estado.informe is not None and not estado.informe.proximos_conciertos
        if viaje and tipo == "respuesta" and estado.plan is None and not sin_conciertos:
            return {"error": "Para responder sobre el viaje usa planificar_viaje. Si falta el "
                    "origen o el presupuesto, usa tipo \"pregunta\"."}
        return Final(tipo, mensaje[:MAX_MENSAJE])

    @staticmethod
    def _cierre_por_tope(estado: Estado) -> Final:
        """Si se acaban los pasos, el código responde con lo que ya se averiguó."""
        c = estado.cancion
        if c is None:
            return Final("error", "No pude terminar dentro del límite de pasos. Escríbeme un "
                         "fragmento de la canción (al menos 3 palabras) y lo intento de nuevo.")
        partes = [f"Es «{c.titulo}» de {c.artista}."]
        if estado.plan:
            p = estado.plan
            partes.append(f"Plan en {p.propuesta.transporte}: {p.total_bs:.0f} Bs de "
                          f"{p.presupuesto_bs:.0f} Bs.")
        elif estado.informe and estado.informe.proximos_conciertos:
            x = estado.informe.proximos_conciertos[0]
            partes.append(f"Su próximo concierto es el {x.fecha} en {x.ciudad}, {x.pais}.")
        partes.append("Llegué al límite de pasos, así que te dejo lo que encontré.")
        return Final("respuesta", " ".join(partes))
