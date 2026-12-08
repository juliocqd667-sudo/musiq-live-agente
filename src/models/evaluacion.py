"""Métricas de evaluación del identificador de canciones y protocolo de las tres pruebas.

Por qué tres métricas:
- `top1`: proporción de fragmentos donde la primera canción sugerida es la correcta.
- `top5`: proporción donde la canción correcta aparece entre las 5 candidatas que
  muestra la pantalla de resultado (con desempate por similitud coseno cuando se
  dispone de `artefacto`, exactamente igual que en la API).
- `artista`: proporción donde el artista de la primera sugerencia coincide con el real,
  aunque se confunda otra canción del mismo intérprete.

Por qué tres pruebas:
1. `prueba_limpia`: el 20 % de los fragmentos de cada canción reservados para prueba
   (sin solapamiento con el 80 % de entrenamiento).
2. `prueba_con_errores`: esos mismos fragmentos deteriorados con `con_ruido` (palabras
   de menos, sin tildes y letras cambiadas) para simular memoria imperfecta o dictado.
3. `usuarios_reales`: el porcentaje de respuestas «Sí, era esta» registradas en uso
   real, desglosado por origen (`texto`, `voz`, `archivo`).
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import cargar_params
from src.data.ruido import con_ruido
from src.models.lineas_base import BusquedaLiteral, siempre_la_misma_cancion


def _parecido_por_cancion(pipeline: Pipeline, textos: list[str], artefacto: dict) -> np.ndarray:
    """Coseno de cada texto con el fragmento más parecido de cada canción, como en la API."""
    etiquetas = np.asarray(artefacto["etiquetas"])
    indices = [np.flatnonzero(etiquetas == c) for c in pipeline.classes_]
    parecido = np.zeros((len(textos), len(indices)))
    for inicio in range(0, len(textos), 256):  # por lotes: la matriz densa no crece sin límite
        lote = slice(inicio, inicio + 256)
        similitudes = (pipeline[:-1].transform(textos[lote]) @ artefacto["vectores"].T).toarray()
        parecido[lote] = np.stack([similitudes[:, i].max(axis=1) for i in indices], axis=1)
    return parecido


def evaluar(
    pipeline: Pipeline,
    prueba: pd.DataFrame,
    catalogo: dict[str, dict],
    artefacto: dict | None = None,
) -> dict:
    """Acierto top-1, top-5 y de artista sobre los fragmentos de prueba.

    Las candidatas se ordenan como en la API: a igual probabilidad, primero la canción con
    la frase más parecida (necesita `artefacto`). Sin él, como en las líneas base, una
    canción con probabilidad 0 no cuenta como candidata.
    """
    textos = prueba["fragmento"].tolist()
    probabilidades = pipeline.predict_proba(textos)
    if artefacto is not None:
        desempate, validas = _parecido_por_cancion(pipeline, textos, artefacto), True
    else:
        desempate, validas = np.zeros_like(probabilidades), probabilidades > 0
    orden = np.lexsort((-desempate, -probabilidades), axis=1)[:, :5]
    top5 = pipeline.classes_[orden]
    candidatas = np.broadcast_to(validas, probabilidades.shape)[
        np.arange(len(textos))[:, None], orden
    ]
    reales = prueba["etiqueta"].to_numpy()[:, None]
    artista = [catalogo[p]["artista"] for p in top5[:, 0]]
    return {
        "top1": float(np.mean(top5[:, 0] == reales[:, 0])),
        "top5": float(np.mean(((top5 == reales) & candidatas).any(axis=1))),
        "artista": float(np.mean(np.asarray(artista) == prueba["artista"].to_numpy())),
    }


def medir_lineas_base(
    train: pd.DataFrame, test: pd.DataFrame, catalogo: dict[str, dict]
) -> dict[str, dict]:
    """Las líneas base con la misma prueba y las mismas métricas que el modelo."""
    x, y = train["fragmento"].tolist(), train["etiqueta"].tolist()
    return {
        "siempre_la_misma": evaluar(siempre_la_misma_cancion().fit(x, y), test, catalogo),
        "busqueda_literal": evaluar(BusquedaLiteral().fit(x, y), test, catalogo),
    }


def evaluar_tres_pruebas(
    pipeline: Pipeline,
    train: pd.DataFrame,
    test: pd.DataFrame,
    catalogo: dict[str, dict],
    params: dict | None = None,
    artefacto: dict | None = None,
    usuarios_reales: dict | None = None,
) -> dict:
    """Ejecuta la prueba limpia, la prueba con errores, las líneas base y une usuarios reales."""
    params = params or cargar_params()
    test_con_errores = test.assign(fragmento=con_ruido(test["fragmento"].tolist(), params))
    resultado = {
        "prueba_limpia": evaluar(pipeline, test, catalogo, artefacto),
        "prueba_con_errores": evaluar(pipeline, test_con_errores, catalogo, artefacto),
        "lineas_base": medir_lineas_base(train, test, catalogo),
    }
    if usuarios_reales is not None:
        resultado["usuarios_reales"] = usuarios_reales
    return resultado


def tabla_comparativa_pruebas(metricas: dict) -> pd.DataFrame:
    """Resume en una tabla (en porcentaje) las pruebas y líneas base de `metrics.json`."""
    filas = []
    bloques = [
        ("Modelo (prueba limpia)", metricas.get("prueba_limpia")),
        ("Modelo (prueba con errores)", metricas.get("prueba_con_errores")),
        (
            "Línea base: búsqueda literal",
            metricas.get("lineas_base", {}).get("busqueda_literal"),
        ),
        (
            "Línea base: siempre la misma",
            metricas.get("lineas_base", {}).get("siempre_la_misma"),
        ),
    ]
    for nombre, valores in bloques:
        if valores:
            filas.append({
                "evaluacion": nombre,
                "top1": round(100 * valores["top1"], 1),
                "top5": round(100 * valores["top5"], 1),
                "artista": round(100 * valores["artista"], 1),
            })
    return pd.DataFrame(filas)
