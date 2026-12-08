"""Fuente de conciertos de demostración, para cuando faltan las claves de setlist.fm o Ticketmaster.

Los recintos son reales (nombre, ciudad, coordenadas y moneda), pero las fechas y los precios son
SIMULADOS: se generan a partir del nombre del artista, siempre iguales para el mismo artista y el
mismo día, para que la demostración se pueda repetir. Cada concierto lleva la fuente
«Demo (simulado)»: el agente y la web lo avisan, y nunca se presentan como fechas reales.

Se activa con AGENTE_CONCIERTOS_DEMO=1 en .env. Lo demás sigue siendo real: el clasificador,
Gemini, MusicBrainz, la ubicación, el tipo de cambio, los feriados y el clima.
"""

import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path

from backend.app.agente.esquemas import Concierto
from backend.app.agente.textos import normalizar_nombre

FUENTE_DEMO = "Demo (simulado)"
RECINTOS = json.loads((Path(__file__).parent / "recintos.json").read_text(encoding="utf-8"))[
    "recintos"
]
HORAS = ("20:00", "20:30", "21:00", "21:30")
# Días desde hoy de cada próximo concierto: el primero cae dentro del pronóstico del clima.
VENTANAS_PROXIMOS = ((9, 14), (35, 70), (80, 140))
VENTANA_ULTIMO = (15, 60)  # días antes de hoy


def _azar(artista: str, hoy: date) -> random.Random:
    semilla = hashlib.sha256(f"{normalizar_nombre(artista)}|{hoy.isoformat()}".encode()).hexdigest()
    return random.Random(int(semilla[:16], 16))


def _precio(rng: random.Random, rango: list[float]) -> float:
    minimo, maximo = rango
    paso = 10 ** max(0, len(str(int(minimo))) - 2)  # 150 → de 10 en 10; 35000 → de 1000 en 1000
    return round(rng.uniform(minimo, maximo) / paso) * paso


def _concierto(rng: random.Random, artista: str, recinto: dict, fecha: date, futuro: bool):
    return Concierto(
        fecha=fecha,
        hora=rng.choice(HORAS) if futuro else None,
        nombre=f"{artista} en vivo",
        ciudad=recinto["ciudad"],
        pais=recinto["pais"],
        codigo_pais=recinto["codigo_pais"],
        lugar=recinto["lugar"],
        url=None,  # no hay página de entradas: son fechas simuladas
        fuente=FUENTE_DEMO,
        precio_min=_precio(rng, recinto["precio_min_rango"]) if futuro else None,
        moneda=recinto["moneda"] if futuro else None,
        latitud=recinto["latitud"],
        longitud=recinto["longitud"],
    )


def conciertos_demo(artista: str, hoy: date) -> tuple[Concierto, list[Concierto]]:
    """(último concierto, próximos conciertos) simulados para el artista."""
    rng = _azar(artista, hoy)
    recintos = rng.sample(RECINTOS, k=4, counts=[r["peso"] for r in RECINTOS])
    # Con pesos, sample puede repetir un recinto: se quitan los repetidos.
    unicos = list({(r["lugar"], r["ciudad"]): r for r in recintos}.values())
    while len(unicos) < 4:
        extra = rng.choice(RECINTOS)
        if extra not in unicos:
            unicos.append(extra)
    ultimo = _concierto(
        rng, artista, unicos[0], hoy - timedelta(days=rng.randint(*VENTANA_ULTIMO)), False
    )
    proximos = [
        _concierto(rng, artista, recinto, hoy + timedelta(days=rng.randint(*ventana)), True)
        for recinto, ventana in zip(unicos[1:], VENTANAS_PROXIMOS, strict=True)
    ]
    return ultimo, proximos
