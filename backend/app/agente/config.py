"""Configuración del agente: límites de params.yaml y claves de .env."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from src.config import RAIZ, cargar_params

load_dotenv()

MODOS_HTTP = ("real", "grabar", "demo")


@dataclass(frozen=True)
class ReferenciasViaje:
    factor_ruta: float
    bus_bs_por_km: float
    auto_bs_por_km: float
    avion_bs_base: float
    avion_bs_por_km: float
    hospedaje_bs_noche: float
    comida_bs_dia: float
    velocidad_bus_kmh: float
    velocidad_auto_kmh: float
    velocidad_avion_kmh: float
    horas_extra_avion: float
    tolerancia_minimos: float


@dataclass(frozen=True)
class ConfigAgente:
    modelo: str
    modelos_respaldo: list[str]
    timeout_llm_s: float
    umbral_router: float
    max_pasos: int
    max_herramientas: int
    max_revisiones_plan: int
    max_caracteres_mensaje: int
    max_mensajes: int
    timeout_http_s: float
    presupuesto_max_bs: float
    max_proximos_conciertos: int
    referencias: ReferenciasViaje
    gemini_api_key: str | None = None
    ticketmaster_api_key: str | None = None
    setlistfm_api_key: str | None = None
    # Dónde está el servicio de predicción del primer parcial (POST /api/predict).
    musiq_api_url: str = "http://127.0.0.1:8000"
    # real: llama a las API; grabar: llama y guarda las respuestas; demo: solo usa lo grabado.
    modo_http: str = "real"
    # Sin claves de conciertos, usar conciertos simulados y marcados como tales (demostración).
    conciertos_demo: bool = False
    dir_grabaciones: Path = field(default=RAIZ / "backend" / "app" / "agente" / "grabaciones")
    dir_registros: Path = field(default=RAIZ / "registros" / "agente")


def cargar_config() -> ConfigAgente:
    params = dict(cargar_params()["agente"])
    referencias = ReferenciasViaje(**params.pop("referencias_viaje"))
    modo = os.getenv("AGENTE_MODO", "real").strip().lower()
    if modo not in MODOS_HTTP:
        raise ValueError(f"AGENTE_MODO debe ser uno de {MODOS_HTTP}, no «{modo}»")
    return ConfigAgente(
        **{**params, "modelo": os.getenv("GEMINI_MODELO") or params["modelo"]},
        referencias=referencias,
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        ticketmaster_api_key=os.getenv("TICKETMASTER_API_KEY") or None,
        setlistfm_api_key=os.getenv("SETLISTFM_API_KEY") or None,
        musiq_api_url=os.getenv("MUSIQ_API_URL", "http://127.0.0.1:8000").rstrip("/"),
        modo_http=modo,
        conciertos_demo=os.getenv("AGENTE_CONCIERTOS_DEMO", "").strip().lower()
        in ("1", "si", "sí", "true"),
    )
