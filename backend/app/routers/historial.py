"""Endpoints del historial y de la respuesta a "¿Era esta?". Requieren cuenta.

Para activarlos, en la app de FastAPI:
    from backend.app.routers.historial import router as historial_router
    app.include_router(historial_router)
"""

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, status

from backend.app.auth.dependencias import UsuarioActual
from backend.app.db.conexion import SesionDB
from backend.app.historial import servicio
from backend.app.historial.esquemas import BusquedaPublica, Historial, Respuesta

router = APIRouter(prefix="/api/historial", tags=["Historial"])

Filtro = Literal[servicio.FILTROS]


@router.get("", response_model=Historial)
def ver_historial(
    usuario: UsuarioActual,
    db: SesionDB,
    filtro: Filtro = "todas",
    limite: Annotated[int, Query(ge=1, le=100)] = 20,
    desde: Annotated[int, Query(ge=0)] = 0,
):
    """Búsquedas del usuario, de la más reciente a la más antigua."""
    busquedas, total = servicio.listar_historial(db, usuario, filtro, limite, desde)
    return Historial(
        resumen=servicio.resumen_historial(db, usuario),
        total_filtrado=total,
        busquedas=busquedas,
    )


@router.put("/{busqueda_id}/respuesta", response_model=BusquedaPublica)
def responder_era_esta(
    busqueda_id: int,
    datos: Respuesta,
    usuario: UsuarioActual,
    db: SesionDB,
):
    """Guarda "Sí, era esta" (true) o "No" (false). PUT porque responder de
    nuevo reemplaza la respuesta anterior en vez de agregar otra."""
    busqueda = servicio.responder(db, usuario, busqueda_id, datos.era_esta)
    if busqueda is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No existe esa búsqueda en tu historial")
    return busqueda
