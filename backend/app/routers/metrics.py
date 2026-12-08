"""GET /api/metrics: resultados del entrenamiento para el panel de métricas."""

import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError

from backend.app.db.conexion import SesionDB
from backend.app.historial.servicio import acierto_con_usuarios_reales
from src.pipeline import METRICAS_PATH

router = APIRouter(prefix="/api", tags=["Métricas"])


@router.get("/metrics")
def ver_metricas(db: SesionDB) -> dict:
    """Contenido de models/metrics.json, que escribe el entrenamiento.

    El acierto con usuarios reales sale de las respuestas «¿Era esta?» guardadas en
    la base de datos; es null si la base no está disponible.
    """
    ruta = Path(os.getenv("METRICAS_PATH", METRICAS_PATH))
    if not ruta.exists():
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "Todavía no hay métricas: entrena el modelo con python -m src.pipeline",
        )
    metricas = json.loads(ruta.read_text(encoding="utf-8"))
    try:
        usuarios_reales = acierto_con_usuarios_reales(db)
    except SQLAlchemyError:
        usuarios_reales = None
    return {**metricas, "usuarios_reales": usuarios_reales}
