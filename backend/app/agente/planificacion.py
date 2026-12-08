"""Herramienta planificar_viaje. Patrón de Planificación: proponer → validar en código → corregir.

1. El código arma el contexto con datos reales, en paralelo: dónde quedan el origen y el
   concierto (Open-Meteo), el tipo de cambio (open.er-api), los feriados (Nager.Date) y el
   pronóstico si faltan 16 días o menos.
2. El modelo propone el viaje (transporte, fechas, costos, itinerario) como salida estructurada.
3. El validador revisa la propuesta con código: fechas, horas de viaje, costos mínimos, precio
   de la entrada y presupuesto. El modelo nunca calcula fechas ni dinero: el total lo suma el
   código. Si hay problemas, el modelo corrige, hasta max_revisiones_plan veces.
4. Las previsiones y los enlaces (entradas, vuelos, hospedaje, ruta) también los arma el código.
"""

import asyncio
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from urllib.parse import quote, urlencode

from backend.app.agente.bitacora import Cronometro
from backend.app.agente.config import ReferenciasViaje
from backend.app.agente.demo import FUENTE_DEMO
from backend.app.agente.esquemas import (
    Clima,
    Concierto,
    Fuente,
    Lugar,
    PlanValidado,
    PropuestaViaje,
)
from backend.app.agente.http import ClienteHTTP, FuenteNoDisponible
from backend.app.agente.llm import LLM
from backend.app.agente.textos import mismo_nombre

GEOCODIFICAR = "https://geocoding-api.open-meteo.com/v1/search"
PRONOSTICO = "https://api.open-meteo.com/v1/forecast"
TIPO_DE_CAMBIO = "https://open.er-api.com/v6/latest/USD"
FERIADOS = "https://date.nager.at/api/v3/PublicHolidays/{anio}/{pais}"

DIAS_DE_PRONOSTICO = 16
HORA_SALIDA = time(8, 0)  # se supone que se sale a las 8 de la mañana
HORA_SHOW_POR_DEFECTO = time(20, 0)
MARGEN_LLEGADA_H = 3  # llegar al menos 3 horas antes del show
HORAS_VIAJE_CORTO = 3  # hasta 3 horas de viaje se puede volver el mismo día
HORAS_TRAMO_NOCTURNO = 8  # un bus de 8 horas o más es una noche que no se paga hotel
MAX_KM_POR_TIERRA = 4000
MAX_NOCHES = 10
TRANSPORTES = ("bus", "auto", "avion")


class ErrorPlan(Exception):
    """No se puede planificar con estos datos (ciudad desconocida, concierto inexistente)."""


@dataclass
class Contexto:
    concierto: Concierto
    origen: Lugar
    destino: Lugar
    distancia_km: float
    presupuesto_bs: float
    hoy: date
    referencias: ReferenciasViaje
    bs_por_unidad: dict[str, float] | None = None  # cuántos Bs vale una unidad de cada moneda
    feriados: list[tuple[date, str, str]] = field(default_factory=list)  # fecha, nombre, país
    clima: Clima | None = None
    avisos: list[str] = field(default_factory=list)

    @property
    def hora_show(self) -> time:
        try:
            return time.fromisoformat(self.concierto.hora) if self.concierto.hora else None
        except ValueError:
            return None

    @property
    def inicio_show(self) -> datetime:
        return datetime.combine(self.concierto.fecha, self.hora_show or HORA_SHOW_POR_DEFECTO)

    @property
    def internacional(self) -> bool:
        return bool(
            self.origen.codigo_pais
            and self.destino.codigo_pais
            and self.origen.codigo_pais != self.destino.codigo_pais
        )

    @property
    def entrada_min_bs(self) -> float | None:
        c = self.concierto
        if c.precio_min is None or not c.moneda or not self.bs_por_unidad:
            return None
        tasa = self.bs_por_unidad.get(c.moneda.upper())
        return round(c.precio_min * tasa, 2) if tasa else None

    def factible(self, transporte: str) -> bool:
        return transporte == "avion" or self.distancia_km <= MAX_KM_POR_TIERRA

    def horas(self, transporte: str) -> float:
        r = self.referencias
        if transporte == "avion":
            return round(self.distancia_km / r.velocidad_avion_kmh + r.horas_extra_avion, 1)
        velocidad = r.velocidad_bus_kmh if transporte == "bus" else r.velocidad_auto_kmh
        return round(self.distancia_km / velocidad, 1)

    def transporte_bs(self, transporte: str) -> float:
        """Referencia de ida y vuelta, por persona."""
        r, d = self.referencias, self.distancia_km
        if transporte == "avion":
            return round(2 * (r.avion_bs_base + d * r.avion_bs_por_km))
        por_km = r.bus_bs_por_km if transporte == "bus" else r.auto_bs_por_km
        return round(2 * d * por_km)

    def noches_de_hotel(self, transporte: str, noches: int) -> int:
        en_viaje = 2 if transporte == "bus" and self.horas("bus") >= HORAS_TRAMO_NOCTURNO else 0
        return max(0, noches - en_viaje)

    def para_el_modelo(self) -> dict:
        """Lo que el planificador necesita saber, ya calculado por el código."""
        opciones = {
            t: {
                "posible": self.factible(t),
                "horas_por_tramo": self.horas(t),
                "costo_ida_y_vuelta_bs": self.transporte_bs(t),
            }
            for t in TRANSPORTES
        }
        return {
            "hoy": self.hoy.isoformat(),
            "concierto": {
                "fecha": self.concierto.fecha.isoformat(),
                "hora": (self.hora_show or HORA_SHOW_POR_DEFECTO).strftime("%H:%M"),
                "lugar": self.concierto.lugar,
                "ciudad": self.concierto.ciudad,
                "pais": self.concierto.pais,
            },
            "origen": f"{self.origen.nombre}, {self.origen.pais}",
            "distancia_km": self.distancia_km,
            "opciones_de_transporte": opciones,
            "hospedaje_bs_por_noche": self.referencias.hospedaje_bs_noche,
            "comida_bs_por_dia": self.referencias.comida_bs_dia,
            "entrada_minima_bs": self.entrada_min_bs,
            "presupuesto_bs": self.presupuesto_bs,
            "feriados_cercanos": [f"{f.isoformat()} {n} ({p})" for f, n, p in self.feriados],
            "clima_dia_del_concierto": self.clima.model_dump(mode="json") if self.clima else None,
            "regla_de_llegada": f"llegar al menos {MARGEN_LLEGADA_H} h antes del show, "
            f"saliendo a las {HORA_SALIDA.strftime('%H:%M')}",
        }


# ── Contexto: datos reales, consultados en paralelo ───────────────────────────────────────


def distancia_km(a: Lugar, b: Lugar) -> float:
    """Distancia en línea recta (fórmula del haversine)."""
    radio = 6371.0
    lat1, lat2 = math.radians(a.latitud), math.radians(b.latitud)
    dlat = lat2 - lat1
    dlon = math.radians(b.longitud - a.longitud)
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * radio * math.asin(math.sqrt(h))


class Geografia:
    def __init__(self, http: ClienteHTTP):
        self.http = http

    async def lugar(self, texto: str, pais: str | None = None) -> Lugar | None:
        """Busca una ciudad. «La Paz, Bolivia» usa lo que va después de la coma como país."""
        partes = [p.strip() for p in texto.split(",") if p.strip()]
        if not partes:
            return None
        ciudad, pista = partes[0], pais or (partes[-1] if len(partes) > 1 else None)
        datos = await self.http.get_json(
            GEOCODIFICAR,
            params={"name": ciudad, "count": 10, "language": "es", "format": "json"},
        )
        resultados = (datos or {}).get("results") or []
        if pista:
            del_pais = [
                r
                for r in resultados
                if mismo_nombre(r.get("country", ""), pista)
                or (r.get("country_code") or "").upper() == pista.upper()
            ]
            resultados = del_pais or resultados
        if not resultados:
            return None
        # El geocodificador no ordena por tamaño: «La Paz» trae primero la de México. Se elige la
        # ciudad más poblada con ese nombre (La Paz, Bolivia), salvo que se diga el país.
        def preferencia(r: dict) -> tuple[bool, int]:
            return not mismo_nombre(r.get("name", ""), ciudad), -(r.get("population") or 0)

        r = min(resultados, key=preferencia)
        return Lugar(
            nombre=r["name"],
            pais=r.get("country", "?"),
            codigo_pais=(r.get("country_code") or "").upper() or None,
            latitud=r["latitude"],
            longitud=r["longitude"],
        )

    async def clima(self, lugar: Lugar, dia: date) -> Clima | None:
        datos = await self.http.get_json(
            PRONOSTICO,
            params={
                "latitude": round(lugar.latitud, 3),
                "longitude": round(lugar.longitud, 3),
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "auto",
                "start_date": dia.isoformat(),
                "end_date": dia.isoformat(),
            },
        )
        diario = (datos or {}).get("daily") or {}
        try:
            return Clima(
                fecha=dia,
                maxima_c=diario["temperature_2m_max"][0],
                minima_c=diario["temperature_2m_min"][0],
                lluvia_mm=diario["precipitation_sum"][0] or 0,
            )
        except (KeyError, IndexError, TypeError):
            return None

    async def tipo_de_cambio(self) -> dict[str, float]:
        datos = await self.http.get_json(TIPO_DE_CAMBIO)
        tasas = (datos or {}).get("rates") or {}
        if "BOB" not in tasas:
            raise FuenteNoDisponible("no trae el boliviano")
        # tasas: unidades de cada moneda por 1 USD → Bs por una unidad de cada moneda.
        return {moneda: tasas["BOB"] / valor for moneda, valor in tasas.items() if valor}

    async def feriados(self, anio: int, pais: str) -> list[tuple[date, str, str]]:
        datos = await self.http.get_json(FERIADOS.format(anio=anio, pais=pais))
        return [(date.fromisoformat(f["date"]), f["localName"], pais) for f in datos or []]


async def armar_contexto(
    geografia: Geografia,
    concierto: Concierto,
    origen_texto: str,
    presupuesto_bs: float,
    referencias: ReferenciasViaje,
    hoy: date,
) -> Contexto:
    avisos: list[str] = []

    async def destino_y_clima() -> tuple[Lugar | None, Clima | None]:
        if concierto.latitud is not None and concierto.longitud is not None:
            destino = Lugar(
                nombre=concierto.ciudad,
                pais=concierto.pais,
                codigo_pais=concierto.codigo_pais,
                latitud=concierto.latitud,
                longitud=concierto.longitud,
            )
        else:
            destino = await geografia.lugar(concierto.ciudad, concierto.codigo_pais)
        dias = (concierto.fecha - hoy).days
        if destino is None or not 0 <= dias < DIAS_DE_PRONOSTICO:
            if destino is not None:
                avisos.append(
                    f"El pronóstico del clima se publica {DIAS_DE_PRONOSTICO} días antes: "
                    "revísalo cerca de la fecha."
                )
            return destino, None
        try:
            return destino, await geografia.clima(destino, concierto.fecha)
        except FuenteNoDisponible:
            avisos.append("No se pudo consultar el pronóstico del clima.")
            return destino, None

    async def feriados() -> list[tuple[date, str, str]]:
        paises = {concierto.codigo_pais} - {None}
        anios = {concierto.fecha.year, (concierto.fecha - timedelta(days=MAX_NOCHES)).year}
        resultado = await asyncio.gather(
            *(geografia.feriados(a, p) for a in anios for p in paises), return_exceptions=True
        )
        if any(isinstance(r, BaseException) for r in resultado):
            avisos.append("No se pudieron revisar los feriados del destino.")
        cerca = [
            f
            for r in resultado
            if not isinstance(r, BaseException)
            for f in r
            if abs((f[0] - concierto.fecha).days) <= MAX_NOCHES
        ]
        return sorted(set(cerca))

    async def cambio() -> dict[str, float] | None:
        try:
            return await geografia.tipo_de_cambio()
        except FuenteNoDisponible:
            avisos.append("No se pudo consultar el tipo de cambio: el precio de la entrada "
                          "no se pudo pasar a bolivianos.")
            return None

    async def origen() -> Lugar | None:
        try:
            return await geografia.lugar(origen_texto)
        except FuenteNoDisponible as e:
            raise ErrorPlan(f"No se pudo ubicar la ciudad de origen: {e}") from e

    try:
        (destino, clima), lugar_origen, tasas, cercanos = await asyncio.gather(
            destino_y_clima(), origen(), cambio(), feriados()
        )
    except FuenteNoDisponible as e:
        raise ErrorPlan(f"No se pudo ubicar el lugar del concierto: {e}") from e
    if lugar_origen is None:
        raise ErrorPlan(f"No encontré la ciudad «{origen_texto}». Pide al usuario otra forma "
                        "de escribirla, por ejemplo con el país: «Cochabamba, Bolivia».")
    if destino is None:
        raise ErrorPlan(f"No se pudo ubicar {concierto.ciudad} en el mapa.")
    return Contexto(
        concierto=concierto,
        origen=lugar_origen,
        destino=destino,
        distancia_km=round(distancia_km(lugar_origen, destino) * referencias.factor_ruta),
        presupuesto_bs=presupuesto_bs,
        hoy=hoy,
        referencias=referencias,
        bs_por_unidad=tasas,
        feriados=cercanos,
        clima=clima,
        avisos=avisos,
    )


# ── Validador: todo lo que se puede revisar con código se revisa con código ──────────────


@dataclass
class Revision:
    problemas: list[str]
    avisos: list[str]
    total_bs: float
    noches: int
    horas: float
    salida: date | None
    regreso: date | None

    @property
    def valido(self) -> bool:
        return not self.problemas


def _fecha(texto: str) -> date | None:
    try:
        return date.fromisoformat(texto.strip())
    except (ValueError, AttributeError):
        return None


def validar(propuesta: PropuestaViaje, ctx: Contexto) -> Revision:
    problemas: list[str] = []
    avisos: list[str] = []
    r = ctx.referencias
    t = propuesta.transporte
    c = propuesta.costos
    total = round(c.entrada_bs + c.transporte_bs + c.hospedaje_bs + c.comida_bs + c.otros_bs, 2)
    horas = ctx.horas(t)
    salida, regreso = _fecha(propuesta.fecha_salida), _fecha(propuesta.fecha_regreso)
    fecha_show = ctx.concierto.fecha

    if salida is None or regreso is None:
        problemas.append("Las fechas de salida y regreso deben tener el formato AAAA-MM-DD.")
        return Revision(problemas, avisos, total, 0, horas, salida, regreso)

    noches = (regreso - salida).days
    if salida < ctx.hoy:
        problemas.append(f"La salida ({salida}) es anterior a hoy ({ctx.hoy}).")
    if not ctx.factible(t):
        problemas.append(
            f"No se puede ir en {t}: son {ctx.distancia_km:.0f} km (más de {MAX_KM_POR_TIERRA} "
            "km por tierra). Usa avión."
        )
    llegada = datetime.combine(salida, HORA_SALIDA) + timedelta(hours=horas)
    limite = ctx.inicio_show - timedelta(hours=MARGEN_LLEGADA_H)
    if llegada > limite:
        dias_antes = math.ceil((llegada - limite).total_seconds() / 86400)
        problemas.append(
            f"Saliendo el {salida} a las {HORA_SALIDA.strftime('%H:%M')} en {t} ({horas} h) se "
            f"llega el {llegada:%Y-%m-%d %H:%M}, tarde para el show del "
            f"{ctx.inicio_show:%Y-%m-%d %H:%M}: sal al menos {dias_antes} día(s) antes."
        )
    if regreso < fecha_show:
        problemas.append(f"El regreso ({regreso}) es antes del concierto ({fecha_show}).")
    elif regreso == fecha_show and horas > HORAS_VIAJE_CORTO:
        problemas.append(
            f"Con {horas} h de viaje no se puede volver la misma noche del concierto: "
            "el regreso debe ser al día siguiente o después."
        )
    if noches > MAX_NOCHES:
        problemas.append(f"El viaje dura {noches} noches; el máximo es {MAX_NOCHES}.")

    # Costos: el modelo puede ajustar las referencias, pero no inventar un viaje imposible.
    tolerancia = r.tolerancia_minimos
    hotel = ctx.noches_de_hotel(t, max(noches, 0))
    minimos = {
        "transporte_bs": ctx.transporte_bs(t) * tolerancia,
        "hospedaje_bs": hotel * r.hospedaje_bs_noche * tolerancia,
        "comida_bs": (max(noches, 0) + 1) * r.comida_bs_dia * tolerancia,
    }
    for campo, minimo in minimos.items():
        if getattr(c, campo) + 0.01 < minimo:
            problemas.append(
                f"{campo} = {getattr(c, campo):.0f} Bs es muy bajo: el mínimo razonable es "
                f"{minimo:.0f} Bs."
            )
    if ctx.entrada_min_bs is not None and c.entrada_bs + 0.01 < ctx.entrada_min_bs:
        problemas.append(
            f"La entrada más barata cuesta {ctx.entrada_min_bs:.0f} Bs "
            f"({ctx.concierto.precio_min} {ctx.concierto.moneda}); entrada_bs no puede ser menos."
        )
    elif ctx.entrada_min_bs is None:
        avisos.append("El precio de la entrada no está publicado: el monto es una estimación.")
    if total > ctx.presupuesto_bs:
        problemas.append(
            f"El total ({total:.0f} Bs) supera el presupuesto ({ctx.presupuesto_bs:.0f} Bs). "
            "Baja costos dentro de los mínimos o cambia de transporte; si no alcanza, el "
            "presupuesto no es suficiente."
        )

    fechas = [_fecha(p.fecha) for p in propuesta.itinerario]
    if not fechas or any(f is None for f in fechas):
        problemas.append("Cada paso del itinerario necesita una fecha AAAA-MM-DD.")
    else:
        if any(f < salida or f > regreso for f in fechas):
            problemas.append("El itinerario tiene días fuera del viaje (entre salida y regreso).")
        if fechas != sorted(fechas):
            problemas.append("El itinerario debe estar en orden de fechas.")
        if fecha_show not in fechas:
            problemas.append(f"El itinerario debe incluir el día del concierto ({fecha_show}).")

    if t == "avion" and ctx.distancia_km < 300:
        avisos.append("Para menos de 300 km suele convenir más el bus o el auto que el avión.")
    for dia, nombre, pais in ctx.feriados:
        if salida <= dia <= regreso:
            avisos.append(f"{dia} es feriado en {pais} ({nombre}): habrá más demanda de pasajes "
                          "y hospedaje.")
    return Revision(problemas, avisos, total, noches, horas, salida, regreso)


# ── Previsiones y enlaces, armados por el código ─────────────────────────────────────────


def previsiones(ctx: Contexto, propuesta: PropuestaViaje, revision: Revision) -> list[str]:
    lista = []
    c = ctx.concierto
    if ctx.internacional:
        lista.append(f"Documento de viaje vigente (carnet o pasaporte): revisa los requisitos "
                     f"de entrada a {c.pais}.")
        lista.append("Seguro de viaje con cobertura médica.")
        if c.moneda and ctx.bs_por_unidad and c.moneda.upper() in ctx.bs_por_unidad:
            tasa = ctx.bs_por_unidad[c.moneda.upper()]
            unidades = 1 if tasa >= 0.1 else 1000  # 1 COP ≈ 0,0017 Bs: mejor por cada 1000
            lista.append(f"Moneda local: {c.moneda} ({unidades} {c.moneda} ≈ "
                         f"{tasa * unidades:.2f} Bs hoy).")
    if c.url:
        lista.append(f"Compra la entrada solo en el enlace oficial ({c.fuente}).")
    if c.fuente == FUENTE_DEMO:
        lista.append("Fecha y precio SIMULADOS para la demostración: confírmalos en los canales "
                     "oficiales del artista antes de comprar nada.")
    if propuesta.transporte == "avion":
        horas_antes = 3 if ctx.internacional else 2
        lista.append(f"Llega al aeropuerto {horas_antes} h antes del vuelo.")
    elif propuesta.transporte == "bus":
        lista.append(f"Compra el pasaje de bus con anticipación: cada tramo dura unas "
                     f"{revision.horas:.0f} h.")
    else:
        lista.append(f"Revisa el auto antes de salir: cada tramo dura unas {revision.horas:.0f} h.")
    if ctx.clima:
        if ctx.clima.lluvia_mm >= 5:
            lista.append(f"Se esperan {ctx.clima.lluvia_mm:.0f} mm de lluvia: lleva impermeable.")
        if ctx.clima.minima_c <= 10:
            lista.append(f"La mínima será de {ctx.clima.minima_c:.0f} °C: lleva abrigo.")
        if ctx.clima.maxima_c >= 28:
            lista.append(f"La máxima será de {ctx.clima.maxima_c:.0f} °C: lleva agua y gorra.")
    hora = (ctx.hora_show or HORA_SHOW_POR_DEFECTO).strftime("%H:%M")
    lista.append(f"El show es a las {hora}: llega a {c.lugar or 'el lugar'} 2 h antes.")
    margen = ctx.presupuesto_bs - revision.total_bs
    if margen > 0:
        lista.append(f"Te quedan {margen:.0f} Bs de margen para imprevistos.")
    return lista


def enlaces(ctx: Contexto, propuesta: PropuestaViaje, revision: Revision) -> list[Fuente]:
    c = ctx.concierto
    lista = []
    if c.url:
        lista.append(Fuente(nombre="Entradas", url=c.url))
    destino = f"{c.lugar + ', ' if c.lugar else ''}{c.ciudad}, {c.pais}"
    if propuesta.transporte == "avion" and revision.salida and revision.regreso:
        consulta = (f"Flights from {ctx.origen.nombre} to {ctx.destino.nombre} on "
                    f"{revision.salida} through {revision.regreso}")
        lista.append(Fuente(
            nombre="Vuelos",
            url="https://www.google.com/travel/flights?" + urlencode({"q": consulta, "hl": "es"}),
        ))
    if revision.salida and revision.regreso and revision.noches > 0:
        lista.append(Fuente(
            nombre="Hospedaje",
            url="https://www.booking.com/searchresults.es.html?" + urlencode({
                "ss": f"{c.ciudad}, {c.pais}",
                "checkin": revision.salida.isoformat(),
                "checkout": revision.regreso.isoformat(),
                "group_adults": 1,
            }),
        ))
    lista.append(Fuente(
        nombre="Cómo llegar",
        url="https://www.google.com/maps/dir/?api=1&origin="
        + quote(f"{ctx.origen.nombre}, {ctx.origen.pais}")
        + "&destination=" + quote(destino),
    ))
    return lista


# ── Planificador: el bucle proponer → validar → corregir ─────────────────────────────────

SISTEMA = """Eres el planificador de viajes de Musiq Live. Propón un viaje realista y económico \
para que el usuario vaya al concierto descrito en el contexto.

Reglas:
- Usa solo los datos del contexto. No inventes precios de entradas: si hay entrada_minima_bs, \
entrada_bs debe ser al menos ese valor.
- Elige un transporte con "posible": true. Parte de los costos de referencia; puedes ajustarlos \
un poco, pero no muy por debajo.
- Fechas en formato AAAA-MM-DD. Respeta regla_de_llegada y horas_por_tramo.
- hospedaje_bs cubre todas las noches; comida_bs todos los días; otros_bs traslados locales e \
imprevistos.
- No sumes el total: lo calcula el sistema. Intenta no pasarte del presupuesto.
- itinerario: un paso por día como mínimo, incluido el día del concierto, en orden.
- recomendaciones: hasta 4, cortas y concretas para este viaje."""


class Planificador:
    def __init__(
        self,
        llm: LLM,
        http: ClienteHTTP,
        referencias: ReferenciasViaje,
        max_revisiones: int,
        hoy: Callable[[], date] = date.today,
    ):
        self.llm = llm
        self.geografia = Geografia(http)
        self.referencias = referencias
        self.max_revisiones = max_revisiones
        self.hoy = hoy

    async def planificar(
        self,
        concierto: Concierto,
        origen: str,
        presupuesto_bs: float,
        anotar: Callable[..., None] | None = None,
    ) -> PlanValidado:
        anotar = anotar or (lambda *a, **k: None)
        reloj = Cronometro()
        ctx = await armar_contexto(
            self.geografia, concierto, origen, presupuesto_bs, self.referencias, self.hoy()
        )
        anotar("herramienta", "contexto_viaje", {
            "origen": ctx.origen.nombre,
            "destino": ctx.destino.nombre,
            "distancia_km": ctx.distancia_km,
            "entrada_min_bs": ctx.entrada_min_bs,
            "feriados": len(ctx.feriados),
            "clima": ctx.clima is not None,
        }, reloj.ms)

        datos = json.dumps(ctx.para_el_modelo(), ensure_ascii=False, indent=1)
        prompt = f"Contexto del viaje:\n{datos}"
        reloj = Cronometro()
        propuesta = await self.llm.estructurado(PropuestaViaje, sistema=SISTEMA, prompt=prompt)
        anotar("llm", "planificador:proponer", {"transporte": propuesta.transporte}, reloj.ms)

        revisiones = 0
        while True:
            revision = validar(propuesta, ctx)
            anotar("herramienta", "validador_plan", {
                "revision": revisiones,
                "valido": revision.valido,
                "total_bs": revision.total_bs,
                "problemas": revision.problemas,
            })
            if revision.valido or revisiones >= self.max_revisiones:
                break
            revisiones += 1
            reloj = Cronometro()
            correccion = (
                f"{prompt}\n\nTu propuesta anterior:\n{propuesta.model_dump_json(indent=1)}\n\n"
                "El validador encontró estos problemas; corrígelos todos:\n- "
                + "\n- ".join(revision.problemas)
            )
            propuesta = await self.llm.estructurado(
                PropuestaViaje, sistema=SISTEMA, prompt=correccion
            )
            anotar("llm", "planificador:corregir", {"revision": revisiones}, reloj.ms)

        return PlanValidado(
            propuesta=propuesta,
            concierto=concierto,
            origen=ctx.origen,
            distancia_km=ctx.distancia_km,
            horas_de_viaje=revision.horas,
            noches=max(revision.noches, 0),
            total_bs=revision.total_bs,
            presupuesto_bs=presupuesto_bs,
            valido=revision.valido,
            problemas=revision.problemas,
            avisos=ctx.avisos + revision.avisos,
            previsiones=previsiones(ctx, propuesta, revision),
            enlaces=enlaces(ctx, propuesta, revision),
            clima=ctx.clima,
            revisiones=revisiones,
        )
