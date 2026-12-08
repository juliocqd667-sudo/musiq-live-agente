"""GET /api/catalogo: canciones que el modelo puede reconocer."""

from fastapi import APIRouter
from pydantic import BaseModel

from backend.app.prediccion import PredictorCargado

router = APIRouter(prefix="/api", tags=["Catálogo"])


class Cancion(BaseModel):
    titulo: str
    artista: str


class Catalogo(BaseModel):
    total: int
    canciones: list[Cancion]


@router.get("/catalogo", response_model=Catalogo)
def ver_catalogo(predictor: PredictorCargado) -> dict:
    canciones = sorted(predictor.catalogo.values(), key=lambda c: (c["artista"], c["titulo"]))
    return {"total": len(canciones), "canciones": canciones}
