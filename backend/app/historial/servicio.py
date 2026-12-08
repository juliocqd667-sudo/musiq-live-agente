"""Lógica del historial y de las respuestas a "¿Era esta?".

Está separada de los endpoints para que la predicción (api de Victor) pueda
llamar a `guardar_busqueda` directamente, y para probarla sin HTTP.
"""

import logging
from datetime import UTC, datetime

from sqlalchemy import Select, case, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.db.modelos import Busqueda, Usuario

log = logging.getLogger(__name__)

# Filtros de la pantalla "Tu historial": por origen o por respuesta.
FILTROS = ("todas", "texto", "voz", "archivo", "acerto", "no_era", "sin_responder")


def guardar_busqueda(
    db: Session,
    *,
    usuario: Usuario | None,
    fragmento: str,
    origen: str,
    modelo: str,
    resultado: dict,
) -> Busqueda:
    """Guarda una búsqueda con el resultado del modelo.

    `resultado` es lo que devuelve Predictor.predecir:
        {"titulo", "artista", "probabilidad",
         "frase" (opcional), "candidatas" (opcional)}
    Sin usuario también se guarda: sirve para las métricas.
    """
    busqueda = Busqueda(
        usuario_id=usuario.id if usuario else None,
        fragmento=fragmento,
        origen=origen,
        titulo=resultado["titulo"],
        artista=resultado["artista"],
        # predict_proba puede dar 1.0000000000000002 y la base exige un máximo de 1.
        probabilidad=min(resultado["probabilidad"], 1.0),
        modelo=modelo,
        frase=resultado.get("frase"),
        candidatas=resultado.get("candidatas", []),
    )
    db.add(busqueda)
    db.commit()
    db.refresh(busqueda)
    return busqueda


def registrar_busqueda(db: Session, **datos) -> int | None:
    """Guarda la búsqueda y devuelve su id, o None si falla la base de datos.

    Buscar no necesita cuenta ni historial: si Postgres está caído, el usuario igual
    recibe su canción y solo se pierde el registro.
    """
    try:
        return guardar_busqueda(db, **datos).id
    except SQLAlchemyError:
        db.rollback()
        log.exception("No se pudo guardar la búsqueda en el historial")
        return None


def _aplicar_filtro(consulta: Select, filtro: str) -> Select:
    if filtro in ("texto", "voz", "archivo"):
        return consulta.where(Busqueda.origen == filtro)
    if filtro == "acerto":
        return consulta.where(Busqueda.respuesta.is_(True))
    if filtro == "no_era":
        return consulta.where(Busqueda.respuesta.is_(False))
    if filtro == "sin_responder":
        return consulta.where(Busqueda.respuesta.is_(None))
    return consulta  # "todas"


def listar_historial(
    db: Session, usuario: Usuario, filtro: str = "todas", limite: int = 20, desde: int = 0
) -> tuple[list[Busqueda], int]:
    """Búsquedas del usuario, de la más reciente a la más antigua.

    Devuelve la página pedida y el total que cumple el filtro (para paginar).
    """
    base = _aplicar_filtro(select(Busqueda).where(Busqueda.usuario_id == usuario.id), filtro)
    total = db.scalar(select(func.count()).select_from(base.subquery()))
    # id como desempate: dos búsquedas en el mismo instante salen en orden fijo.
    pagina = db.scalars(
        base.order_by(Busqueda.creado_en.desc(), Busqueda.id.desc()).limit(limite).offset(desde)
    ).all()
    return list(pagina), total


def resumen_historial(db: Session, usuario: Usuario) -> dict:
    """La línea "5 búsquedas · 4 con respuesta · 3 acertó" de la pantalla."""
    fila = db.execute(
        select(
            func.count(),
            func.count(Busqueda.respuesta),  # COUNT(col) no cuenta los NULL
            func.coalesce(func.sum(case((Busqueda.respuesta.is_(True), 1), else_=0)), 0),
        ).where(Busqueda.usuario_id == usuario.id)
    ).one()
    return {"total": fila[0], "con_respuesta": fila[1], "acertadas": fila[2]}


def responder(db: Session, usuario: Usuario, busqueda_id: int, era_esta: bool) -> Busqueda | None:
    """Guarda la respuesta a "¿Era esta?". Se puede cambiar si el usuario se equivocó.

    Devuelve None si la búsqueda no existe o es de otro usuario: para quien
    pregunta las dos cosas son iguales, así no se puede saber qué ids existen.
    """
    busqueda = db.get(Busqueda, busqueda_id)
    if busqueda is None or busqueda.usuario_id != usuario.id:
        return None
    busqueda.respuesta = era_esta
    busqueda.respondida_en = datetime.now(UTC)
    db.commit()
    db.refresh(busqueda)
    return busqueda


def acierto_con_usuarios_reales(db: Session) -> dict:
    """Métrica "Con usuarios reales" del panel: % de respuestas "sí, era esta",
    en total y separado por origen (texto / voz / archivo).

    Pensada para que el endpoint de métricas la incluya en su respuesta.
    """
    filas = db.execute(
        select(
            Busqueda.origen,
            func.count(),
            func.sum(case((Busqueda.respuesta.is_(True), 1), else_=0)),
        )
        .where(Busqueda.respuesta.is_not(None))
        .group_by(Busqueda.origen)
    ).all()
    respuestas = sum(f[1] for f in filas)
    aciertos = sum(f[2] for f in filas)

    def porcentaje(a: int, n: int) -> float | None:
        # None y no 0 cuando no hay respuestas: "sin datos" no es "0 % de acierto".
        return round(100 * a / n, 1) if n else None

    return {
        "respuestas": respuestas,
        "acierto": porcentaje(aciertos, respuestas),
        "por_origen": {
            origen: {"respuestas": n, "acierto": porcentaje(a, n)} for origen, n, a in filas
        },
    }
