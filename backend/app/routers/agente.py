"""POST /api/agente: conversa con Musiq Live.

El frontend envía la conversación completa (el agente no guarda estado entre consultas) y recibe
el mensaje, los datos que armó el código (canción, artista, plan) y la bitácora de la ejecución.
"""

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.agente.agente import (
    AgenteMusiqLive,
    ConsultaInvalida,
    crear_agente,
    validar_consulta,
)
from backend.app.agente.config import cargar_config
from backend.app.agente.esquemas import ConsultaAgente, RespuestaAgente

router = APIRouter(prefix="/api", tags=["Agente Musiq Live"])


def _agente(request: Request) -> AgenteMusiqLive:
    agente = getattr(request.app.state, "agente", None)
    if agente is None:
        config = cargar_config()
        if not config.gemini_api_key:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "El agente no está configurado: falta GEMINI_API_KEY en .env "
                "(se obtiene gratis en Google AI Studio).",
            )
        agente = request.app.state.agente = crear_agente(config)
    return agente


@router.post("/agente", response_model=RespuestaAgente)
async def consultar_agente(consulta: ConsultaAgente, request: Request) -> RespuestaAgente:
    try:
        # Primero la entrada: una consulta inválida no gasta llamadas al modelo.
        validar_consulta(consulta, cargar_config())
        return await _agente(request).atender(consulta)
    except ConsultaInvalida as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from None
