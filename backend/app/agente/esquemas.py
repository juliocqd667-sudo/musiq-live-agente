"""Datos que entran y salen del agente Musiq Live.

Hay dos tipos de esquemas:
- los que llena el modelo de lenguaje (Ruta, PropuestaViaje): fechas como texto AAAA-MM-DD,
  porque el código las vuelve a revisar antes de usarlas;
- los que arma el código a partir de las herramientas (CancionIdentificada, InformeArtista,
  PlanValidado): el modelo nunca escribe estos datos, solo los lee.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

# ── Entrada ──────────────────────────────────────────────────────────────────────────────


class Mensaje(BaseModel):
    rol: Literal["usuario", "agente"]
    texto: str


class ConsultaAgente(BaseModel):
    mensajes: list[Mensaje] = Field(min_length=1)


# ── Lo que decide el modelo ───────────────────────────────────────────────────────────────


class Ruta(BaseModel):
    """Salida estructurada del router: a qué especialista va la conversación."""

    especialista: Literal["identificar", "viaje", "fuera_de_alcance"]
    confianza: float = Field(ge=0, le=1, description="Qué tan seguro estás, de 0 a 1")
    motivo: str = Field(description="Una frase corta con la razón")


class CostosPlan(BaseModel):
    entrada_bs: float = Field(ge=0)
    transporte_bs: float = Field(ge=0, description="Ida y vuelta, por persona")
    hospedaje_bs: float = Field(ge=0, description="Todas las noches, 0 si no duerme fuera")
    comida_bs: float = Field(ge=0, description="Todos los días del viaje")
    otros_bs: float = Field(ge=0, description="Traslados locales e imprevistos")


class PasoItinerario(BaseModel):
    fecha: str = Field(description="AAAA-MM-DD")
    actividad: str


class PropuestaViaje(BaseModel):
    """Lo que propone el planificador. El validador revisa cada campo antes de entregarlo."""

    transporte: Literal["bus", "avion", "auto"]
    fecha_salida: str = Field(description="AAAA-MM-DD")
    fecha_regreso: str = Field(description="AAAA-MM-DD")
    costos: CostosPlan
    itinerario: list[PasoItinerario]
    recomendaciones: list[str] = Field(description="Consejos cortos para el viaje, máximo 4")


# ── Lo que arma el código ─────────────────────────────────────────────────────────────────


class Candidata(BaseModel):
    titulo: str
    artista: str
    probabilidad: float


class CancionIdentificada(BaseModel):
    titulo: str
    artista: str
    probabilidad: float
    confianza_baja: bool
    frase: str | None
    candidatas: list[Candidata]
    # True si el artista es seguro aunque la canción no lo sea: con confianza baja, las dos
    # primeras candidatas son del mismo artista.
    artista_seguro: bool


class Fuente(BaseModel):
    nombre: str
    url: str


class Concierto(BaseModel):
    fecha: date
    hora: str | None = Field(default=None, description="HH:MM hora local, si se conoce")
    nombre: str | None = None
    ciudad: str
    pais: str
    codigo_pais: str | None = None
    lugar: str | None = None
    url: str | None = None
    fuente: str
    precio_min: float | None = None
    moneda: str | None = None
    latitud: float | None = None
    longitud: float | None = None


class Lanzamiento(BaseModel):
    titulo: str
    fecha: str
    tipo: str | None = None


class InformeArtista(BaseModel):
    artista: str
    resumen: str | None = None
    ultimo_lanzamiento: Lanzamiento | None = None
    ultimo_concierto: Concierto | None = None
    proximos_conciertos: list[Concierto] = []
    fuentes: list[Fuente] = []
    # Lo que no se pudo averiguar y por qué (fuente caída, sin clave, sin datos).
    faltantes: list[str] = []
    segundos_reloj: float = 0
    segundos_sumados: float = 0


class Lugar(BaseModel):
    nombre: str
    pais: str
    codigo_pais: str | None
    latitud: float
    longitud: float


class Clima(BaseModel):
    fecha: date
    maxima_c: float
    minima_c: float
    lluvia_mm: float


class PlanValidado(BaseModel):
    propuesta: PropuestaViaje
    concierto: Concierto
    origen: Lugar
    distancia_km: float
    horas_de_viaje: float
    noches: int
    total_bs: float
    presupuesto_bs: float
    valido: bool
    problemas: list[str]
    avisos: list[str]
    previsiones: list[str]
    enlaces: list[Fuente]
    clima: Clima | None
    revisiones: int


# ── Salida ────────────────────────────────────────────────────────────────────────────────


class PasoBitacora(BaseModel):
    tipo: Literal["router", "llm", "herramienta", "compuerta", "error", "cierre"]
    nombre: str
    detalle: dict = {}
    ms: int = 0


class ResumenBitacora(BaseModel):
    id: str
    ruta: str | None
    modelo: str
    pasos: list[PasoBitacora]
    llamadas_llm: int
    llamadas_herramientas: int
    errores: int
    duracion_ms: int


class RespuestaAgente(BaseModel):
    tipo: Literal["respuesta", "pregunta", "fuera_de_alcance", "error"]
    mensaje: str
    ruta: str | None
    cancion: CancionIdentificada | None = None
    artista: InformeArtista | None = None
    plan: PlanValidado | None = None
    bitacora: ResumenBitacora
