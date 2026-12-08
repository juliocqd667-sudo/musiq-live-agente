"""Herramienta identificar_cancion: el servicio de predicción del primer parcial.

Se llama por HTTP a POST /api/predict, el mismo endpoint que usa la web, para que el agente
use el modelo real (TF-IDF + KNN / Naive Bayes) y su búsqueda quede en el historial.
"""

import httpx

from backend.app.agente.esquemas import CancionIdentificada, Candidata
from backend.app.agente.http import ClienteHTTP
from backend.app.agente.textos import mismo_nombre
from backend.app.validaciones import error_del_texto


class TextoInvalido(Exception):
    """El fragmento no cumple las reglas del primer parcial (mínimo de palabras, largo)."""


class PrediccionNoDisponible(Exception):
    """El servicio de predicción no responde o no tiene el modelo cargado."""


async def identificar_cancion(http: ClienteHTTP, url_base: str, texto: str) -> CancionIdentificada:
    # Misma validación que la API, antes de llamar: el agente no gasta una llamada en vano.
    if error := error_del_texto(texto):
        raise TextoInvalido(error)
    try:
        respuesta = await http.post(f"{url_base}/api/predict", json_={"texto": texto.strip()})
    except httpx.HTTPError as e:
        raise PrediccionNoDisponible(f"sin conexión ({type(e).__name__})") from e
    if respuesta.status_code == 422:
        raise TextoInvalido(respuesta.json().get("detail", "Fragmento inválido"))
    if respuesta.status_code != 200:
        raise PrediccionNoDisponible(f"respondió {respuesta.status_code}")

    datos = respuesta.json()
    candidatas = [Candidata(**c) for c in datos["candidatas"]]
    # Con confianza baja, si las dos primeras candidatas son del mismo artista, el artista
    # es seguro aunque la canción no: se puede seguir sin preguntar.
    artista_seguro = not datos["confianza_baja"] or (
        len(candidatas) >= 2 and mismo_nombre(candidatas[0].artista, candidatas[1].artista)
    )
    return CancionIdentificada(
        titulo=datos["titulo"],
        artista=datos["artista"],
        probabilidad=datos["probabilidad"],
        confianza_baja=datos["confianza_baja"],
        frase=datos.get("frase"),
        candidatas=candidatas,
        artista_seguro=artista_seguro,
    )
