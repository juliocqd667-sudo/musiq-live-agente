"""Herramienta investigar_artista. Patrón de Paralelización.

Cuatro fuentes independientes se consultan a la vez con asyncio.gather:
- Wikipedia (es): quién es el artista.
- MusicBrainz: su último lanzamiento.
- setlist.fm: su último concierto (necesita SETLISTFM_API_KEY).
- Ticketmaster: sus próximos conciertos, con lugar, enlace y precio (necesita TICKETMASTER_API_KEY).

Si una fuente falla, las demás siguen: el informe dice qué faltó y por qué. Ningún dato lo
escribe el modelo: todo viene de las API, y el código revisa que cada resultado sea del artista
pedido (un homónimo o una banda tributo no cuentan).
"""

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from urllib.parse import quote

from backend.app.agente.demo import FUENTE_DEMO, conciertos_demo
from backend.app.agente.esquemas import Concierto, Fuente, InformeArtista, Lanzamiento
from backend.app.agente.http import ClienteHTTP, FuenteNoDisponible
from backend.app.agente.textos import contiene_nombre, mismo_nombre

WIKIPEDIA_API = "https://es.wikipedia.org/w/api.php"
WIKIPEDIA_RESUMEN = "https://es.wikipedia.org/api/rest_v1/page/summary/"
MUSICBRAINZ = "https://musicbrainz.org/ws/2"
SETLISTFM = "https://api.setlist.fm/rest/1.0/search/setlists"
TICKETMASTER = "https://app.ticketmaster.com/discovery/v2/events.json"

MAX_RESUMEN = 450
_LUCENE = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')


class SinDatos(Exception):
    """La fuente respondió, pero no tiene nada de este artista."""


class SinClave(Exception):
    """Falta la clave de la API en .env."""


def _resumir(texto: str) -> str:
    if len(texto) <= MAX_RESUMEN:
        return texto
    corte = texto[:MAX_RESUMEN].rsplit(". ", 1)[0]
    return corte + "." if len(corte) > 100 else texto[:MAX_RESUMEN] + "…"


def _numero(valor) -> float | None:
    try:
        return float(valor)
    except (TypeError, ValueError):
        return None


class Investigador:
    def __init__(
        self,
        http: ClienteHTTP,
        *,
        setlistfm_api_key: str | None,
        ticketmaster_api_key: str | None,
        max_proximos: int,
        hoy: Callable[[], date] = date.today,
        pausa_musicbrainz_s: float = 1.0,  # MusicBrainz pide como máximo una consulta por segundo
        conciertos_demo: bool = False,  # sin clave, usar conciertos simulados (demo/__init__.py)
    ):
        self.conciertos_demo = conciertos_demo
        self.pausa_musicbrainz_s = pausa_musicbrainz_s
        self.http = http
        self.setlistfm_api_key = setlistfm_api_key
        self.ticketmaster_api_key = ticketmaster_api_key
        self.max_proximos = max_proximos
        self.hoy = hoy

    # ── Fuentes ───────────────────────────────────────────────────────────────────────────

    async def wikipedia(self, artista: str) -> tuple[str, Fuente]:
        busqueda = await self.http.get_json(
            WIKIPEDIA_API,
            params={
                "action": "query",
                "list": "search",
                "srsearch": artista,
                "srlimit": 5,
                "format": "json",
            },
        )
        titulos = [r["title"] for r in (busqueda or {}).get("query", {}).get("search", [])]
        titulo = next((t for t in titulos if mismo_nombre(t, artista)), None)
        if titulo is None:
            raise SinDatos("no hay una página con el nombre del artista")
        pagina = await self.http.get_json(WIKIPEDIA_RESUMEN + quote(titulo.replace(" ", "_")))
        if not pagina or pagina.get("type") == "disambiguation" or not pagina.get("extract"):
            raise SinDatos("la página no tiene resumen")
        url = pagina.get("content_urls", {}).get("desktop", {}).get("page")
        url = url or f"https://es.wikipedia.org/wiki/{quote(titulo.replace(' ', '_'))}"
        return _resumir(pagina["extract"]), Fuente(nombre="Wikipedia", url=url)

    async def musicbrainz(self, artista: str) -> tuple[Lanzamiento, Fuente]:
        consulta = _LUCENE.sub(" ", artista)
        datos = await self.http.get_json(
            f"{MUSICBRAINZ}/artist/",
            params={"query": f"artist:({consulta})", "fmt": "json", "limit": 5},
            reintentos=2,
        )
        encontrado = next(
            (a for a in (datos or {}).get("artists", []) if mismo_nombre(a["name"], artista)),
            None,
        )
        if encontrado is None:
            raise SinDatos("no está en MusicBrainz")
        await asyncio.sleep(self.pausa_musicbrainz_s)
        grupos = await self.http.get_json(
            f"{MUSICBRAINZ}/release-group",
            params={"artist": encontrado["id"], "fmt": "json", "limit": 100},
            reintentos=2,
        )
        hoy = self.hoy().isoformat()
        publicados = [
            g
            for g in (grupos or {}).get("release-groups", [])
            if g.get("first-release-date") and g["first-release-date"] <= hoy
        ]
        if not publicados:
            raise SinDatos("no tiene lanzamientos con fecha")
        ultimo = max(publicados, key=lambda g: g["first-release-date"])
        return (
            Lanzamiento(
                titulo=ultimo["title"],
                fecha=ultimo["first-release-date"],
                tipo=ultimo.get("primary-type"),
            ),
            Fuente(
                nombre="MusicBrainz",
                url=f"https://musicbrainz.org/artist/{encontrado['id']}",
            ),
        )

    async def setlistfm(self, artista: str) -> Concierto:
        if not self.setlistfm_api_key:
            if self.conciertos_demo:
                return conciertos_demo(artista, self.hoy())[0]
            raise SinClave("falta SETLISTFM_API_KEY en .env")
        datos = await self.http.get_json(
            SETLISTFM,
            params={"artistName": artista, "p": 1},
            headers={"x-api-key": self.setlistfm_api_key, "Accept": "application/json"},
        )
        hoy = self.hoy()
        conciertos = []
        for s in (datos or {}).get("setlist", []):
            if not mismo_nombre(s.get("artist", {}).get("name", ""), artista):
                continue
            try:
                fecha = datetime.strptime(s["eventDate"], "%d-%m-%Y").date()
            except (KeyError, ValueError):
                continue
            if fecha > hoy:
                continue
            lugar = s.get("venue", {})
            ciudad = lugar.get("city", {})
            pais = ciudad.get("country", {})
            coordenadas = ciudad.get("coords", {})
            conciertos.append(
                Concierto(
                    fecha=fecha,
                    ciudad=ciudad.get("name", "?"),
                    pais=pais.get("name", "?"),
                    codigo_pais=pais.get("code"),
                    lugar=lugar.get("name"),
                    url=s.get("url"),
                    fuente="setlist.fm",
                    latitud=_numero(coordenadas.get("lat")),
                    longitud=_numero(coordenadas.get("long")),
                )
            )
        if not conciertos:
            raise SinDatos("no hay conciertos pasados registrados")
        return max(conciertos, key=lambda c: c.fecha)

    async def ticketmaster(self, artista: str) -> list[Concierto]:
        if not self.ticketmaster_api_key:
            if self.conciertos_demo:
                return conciertos_demo(artista, self.hoy())[1][: self.max_proximos]
            raise SinClave("falta TICKETMASTER_API_KEY en .env")
        datos = await self.http.get_json(
            TICKETMASTER,
            params={
                "apikey": self.ticketmaster_api_key,
                "keyword": artista,
                "classificationName": "music",
                "sort": "date,asc",
                "size": 50,
                "startDateTime": f"{self.hoy().isoformat()}T00:00:00Z",
            },
        )
        conciertos: list[Concierto] = []
        vistos = set()
        for evento in (datos or {}).get("_embedded", {}).get("events", []):
            embebido = evento.get("_embedded", {})
            artistas = [a.get("name", "") for a in embebido.get("attractions", [])]
            es_del_artista = (
                any(mismo_nombre(a, artista) for a in artistas)
                if artistas
                else contiene_nombre(evento.get("name", ""), artista)
            )
            inicio = evento.get("dates", {}).get("start", {})
            if not es_del_artista or not inicio.get("localDate"):
                continue
            lugar = (embebido.get("venues") or [{}])[0]
            ciudad = lugar.get("city", {}).get("name", "?")
            fecha = date.fromisoformat(inicio["localDate"])
            if (fecha, ciudad) in vistos:  # el mismo show suele venir repetido (VIP, etc.)
                continue
            vistos.add((fecha, ciudad))
            precio = (evento.get("priceRanges") or [{}])[0]
            ubicacion = lugar.get("location", {})
            conciertos.append(
                Concierto(
                    fecha=fecha,
                    hora=(inicio.get("localTime") or "")[:5] or None,
                    nombre=evento.get("name"),
                    ciudad=ciudad,
                    pais=lugar.get("country", {}).get("name", "?"),
                    codigo_pais=lugar.get("country", {}).get("countryCode"),
                    lugar=lugar.get("name"),
                    url=evento.get("url"),
                    fuente="Ticketmaster",
                    precio_min=_numero(precio.get("min")),
                    moneda=precio.get("currency"),
                    latitud=_numero(ubicacion.get("latitude")),
                    longitud=_numero(ubicacion.get("longitude")),
                )
            )
            if len(conciertos) == self.max_proximos:
                break
        if not conciertos:
            raise SinDatos("no hay conciertos anunciados")
        return conciertos

    # ── Agregador ─────────────────────────────────────────────────────────────────────────

    async def investigar(
        self, artista: str, anotar: Callable[..., None] | None = None
    ) -> InformeArtista:
        async def medir(nombre: str, tarea: Awaitable):
            inicio = time.perf_counter()
            try:
                return nombre, await tarea, None, time.perf_counter() - inicio
            except (FuenteNoDisponible, SinDatos, SinClave) as e:
                return nombre, None, e, time.perf_counter() - inicio

        inicio = time.perf_counter()
        resultados = await asyncio.gather(
            medir("Wikipedia", self.wikipedia(artista)),
            medir("MusicBrainz", self.musicbrainz(artista)),
            medir("setlist.fm", self.setlistfm(artista)),
            medir("Ticketmaster", self.ticketmaster(artista)),
            return_exceptions=True,  # un error inesperado en una fuente no tumba a las demás
        )
        reloj = time.perf_counter() - inicio

        informe = InformeArtista(artista=artista, segundos_reloj=round(reloj, 2))
        sumados = 0.0
        for resultado in resultados:
            if isinstance(resultado, BaseException):
                informe.faltantes.append(f"error inesperado: {type(resultado).__name__}")
                continue
            nombre, valor, error, segundos = resultado
            sumados += segundos
            if anotar:
                anotar(
                    "herramienta",
                    f"fuente:{nombre}",
                    {"ok": error is None, "error": str(error) if error else None},
                    round(segundos * 1000),
                )
            if error is not None:
                informe.faltantes.append(f"{nombre}: {error}")
            elif nombre == "Wikipedia":
                informe.resumen, fuente = valor
                informe.fuentes.append(fuente)
            elif nombre == "MusicBrainz":
                informe.ultimo_lanzamiento, fuente = valor
                informe.fuentes.append(fuente)
            elif nombre == "setlist.fm":
                informe.ultimo_concierto = valor
                if valor.url:
                    informe.fuentes.append(Fuente(nombre="setlist.fm", url=valor.url))
            elif nombre == "Ticketmaster":
                informe.proximos_conciertos = valor
                if valor[0].url:
                    informe.fuentes.append(Fuente(nombre="Ticketmaster", url=valor[0].url))
        todos = [informe.ultimo_concierto, *informe.proximos_conciertos]
        if any(c and c.fuente == FUENTE_DEMO for c in todos):
            informe.faltantes.append(
                "Conciertos: SIMULADOS para la demostración (faltan las claves de setlist.fm o "
                "Ticketmaster); los recintos son reales, las fechas y precios no"
            )
        informe.segundos_sumados = round(sumados, 2)
        return informe
