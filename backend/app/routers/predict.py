"""POST /api/predict: identifica la canción de un fragmento, o de varios desde un archivo."""

from typing import Literal

from fastapi import APIRouter, HTTPException, UploadFile, status
from pydantic import BaseModel

from backend.app.auth.dependencias import UsuarioOpcional
from backend.app.db.conexion import SesionDB
from backend.app.historial.servicio import registrar_busqueda
from backend.app.prediccion import PredictorCargado
from backend.app.validaciones import (
    BYTES_MAXIMOS,
    error_del_archivo,
    error_del_texto,
    leer_fragmentos,
)

router = APIRouter(prefix="/api", tags=["Predicción"])


class Consulta(BaseModel):
    texto: str
    origen: Literal["texto", "voz"] = "texto"


class Candidata(BaseModel):
    titulo: str
    artista: str
    probabilidad: float


class Prediccion(Candidata):
    # Para responder «¿Era esta?»; es null solo si no se pudo guardar en la base.
    busqueda_id: int | None = None
    candidatas: list[Candidata]
    frase: str | None
    confianza_baja: bool
    pasos: dict


class FilaArchivo(BaseModel):
    fila: int
    texto: str
    titulo: str | None = None
    artista: str | None = None
    probabilidad: float | None = None
    estado: Literal["encontrada", "confianza_baja", "error"]
    error: str | None = None


class ResultadoArchivo(BaseModel):
    archivo: str
    total: int
    encontradas: int
    con_error: int
    filas: list[FilaArchivo]


def _invalido(mensaje: str) -> HTTPException:
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, mensaje)


@router.post("/predict", response_model=Prediccion)
def predecir(
    consulta: Consulta, predictor: PredictorCargado, usuario: UsuarioOpcional, db: SesionDB
) -> dict:
    if error := error_del_texto(consulta.texto):
        raise _invalido(error)
    resultado = predictor.predecir(consulta.texto)
    busqueda_id = registrar_busqueda(
        db,
        usuario=usuario,
        fragmento=consulta.texto.strip(),
        origen=consulta.origen,
        modelo=predictor.nombre,
        resultado=resultado,
    )
    return {**resultado, "busqueda_id": busqueda_id}


@router.post("/predict/batch", response_model=ResultadoArchivo)
def predecir_archivo(
    archivo: UploadFile, predictor: PredictorCargado, usuario: UsuarioOpcional, db: SesionDB
) -> dict:
    """Busca cada fragmento del archivo.

    422 solo si el archivo entero no sirve; una fila con error se informa en la
    respuesta y no detiene a las demás.
    """
    if error := error_del_archivo(archivo.filename):
        raise _invalido(error)
    try:
        # Basta un byte más que el límite para saber que lo supera.
        fragmentos = leer_fragmentos(archivo.filename, archivo.file.read(BYTES_MAXIMOS + 1))
    except ValueError as e:
        raise _invalido(str(e)) from None
    filas = []
    for numero, fragmento in fragmentos:
        fragmento = fragmento.strip()
        if error := error_del_texto(fragmento):
            filas.append({"fila": numero, "texto": fragmento, "estado": "error", "error": error})
            continue
        resultado = predictor.predecir(fragmento)
        registrar_busqueda(
            db,
            usuario=usuario,
            fragmento=fragmento,
            origen="archivo",
            modelo=predictor.nombre,
            resultado=resultado,
        )
        filas.append({
            "fila": numero,
            "texto": fragmento,
            "titulo": resultado["titulo"],
            "artista": resultado["artista"],
            "probabilidad": resultado["probabilidad"],
            "estado": "confianza_baja" if resultado["confianza_baja"] else "encontrada",
        })
    con_error = sum(f["estado"] == "error" for f in filas)
    return {
        "archivo": archivo.filename,
        "total": len(filas),
        "encontradas": len(filas) - con_error,
        "con_error": con_error,
        "filas": filas,
    }
