"""Análisis de errores: dónde falla el modelo final y por qué.

Estas funciones arman las tablas de notebooks/02_errores.ipynb. Están aquí y no en el
notebook para poder probarlas, y sirven igual para Naive Bayes, KNN y las líneas base.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from src.data.ruido import con_ruido
from src.models import knn, lineas_base

CANDIDATAS = 5


def top_k_de(modelo):
    """La función que arma las candidatas de ese modelo, igual que las ve la aplicación.

    KNN da 0 a las canciones que no están entre sus vecinos: las desempata por parecido.
    """
    pasos = getattr(modelo, "named_steps", {})
    return knn.top_k if isinstance(pasos.get("modelo"), KNeighborsClassifier) else lineas_base.top_k


def predicciones(modelo, textos: list[str], etiquetas: list[str]) -> pd.DataFrame:
    """Una fila por fragmento: la canción real, la predicha y si acertó."""
    candidatas = top_k_de(modelo)(modelo, textos, k=CANDIDATAS)
    tabla = pd.DataFrame({
        "fragmento": textos,
        "real": etiquetas,
        "predicha": [c[0][0] for c in candidatas],
        "probabilidad": [c[0][1] for c in candidatas],
        "en_top5": [
            e in [cancion for cancion, _ in c]
            for e, c in zip(etiquetas, candidatas, strict=True)
        ],
    })
    tabla["acierto"] = tabla["real"] == tabla["predicha"]
    return tabla


def acierto_por_cancion(tabla: pd.DataFrame) -> pd.DataFrame:
    """Las canciones con menos acierto primero: dónde se concentran los errores."""
    return (
        tabla.groupby("real")
        .agg(fragmentos=("acierto", "size"), errores=("acierto", lambda a: int((~a).sum())))
        .assign(acierto=lambda t: 1 - t["errores"] / t["fragmentos"])
        .sort_values(["acierto", "fragmentos"], ascending=[True, False])
    )


def confusiones(tabla: pd.DataFrame) -> pd.DataFrame:
    """Los pares (canción real, canción predicha) que más se confunden."""
    errores = tabla[~tabla["acierto"]]
    return (
        errores.groupby(["real", "predicha"]).size().rename("veces")
        .reset_index().sort_values("veces", ascending=False, ignore_index=True)
    )


def acierto_por_largo(
    modelo, textos: list[str], etiquetas: list[str], largos: tuple[int, ...] = (3, 4, 5, 6)
) -> pd.DataFrame:
    """El acierto si el usuario solo recuerda las primeras palabras del fragmento."""
    filas = []
    for largo in largos:
        cortos = [" ".join(texto.split()[:largo]) for texto in textos]
        tabla = predicciones(modelo, cortos, etiquetas)
        filas.append({
            "palabras": largo, "top1": tabla["acierto"].mean(), "top5": tabla["en_top5"].mean(),
        })
    return pd.DataFrame(filas)


def acierto_con_ruido(
    modelo, textos: list[str], etiquetas: list[str], params: dict, repeticiones: int = 1
) -> pd.DataFrame:
    """El acierto con cada tipo de error por separado y con todos a la vez.

    Con pocos fragmentos el azar del ruido pesa mucho: `repeticiones` promedia varias
    pasadas, cada una con otra semilla.
    """
    ruido = params["ruido"]
    ninguno = {"quitar_palabras": 0, "borrar_tildes": False, "cambiar_letras": 0}
    pruebas = {
        "Sin errores": ninguno,
        "Palabras de menos": {**ninguno, "quitar_palabras": ruido["quitar_palabras"]},
        "Sin tildes": {**ninguno, "borrar_tildes": True},
        "Letras cambiadas": {**ninguno, "cambiar_letras": ruido["cambiar_letras"]},
        "Todos a la vez": ruido,
    }
    semilla = params["datos"]["semilla"]
    filas = []
    for nombre, cantidades in pruebas.items():
        pasadas = [
            predicciones(modelo, con_ruido(textos, params, cantidades, semilla + i), etiquetas)
            for i in range(repeticiones)
        ]
        filas.append({
            "prueba": nombre,
            "top1": np.mean([tabla["acierto"].mean() for tabla in pasadas]),
            "top5": np.mean([tabla["en_top5"].mean() for tabla in pasadas]),
        })
    return pd.DataFrame(filas).set_index("prueba")


def mas_parecido(modelo, texto: str, candidatos: list[str], n: int = 5) -> dict:
    """El fragmento de `candidatos` más parecido a `texto` y los n-gramas que comparten.

    Compara los vectores TF-IDF con los que decide el modelo. Los vectores ya tienen largo
    1, así que su producto es la similitud coseno.
    """
    vectorizar = modelo[:-1]
    vector = vectorizar.transform([texto])
    vectores = vectorizar.transform(candidatos)
    parecidos = (vectores @ vector.T).toarray().ravel()
    mejor = int(parecidos.argmax())
    pesos = vector.multiply(vectores[mejor]).toarray().ravel()
    nombres = modelo.named_steps["tfidf"].get_feature_names_out()
    comunes = [nombres[i] for i in np.argsort(-pesos)[:n] if pesos[i] > 0]
    return {
        "fragmento": candidatos[mejor],
        "parecido": float(parecidos[mejor]),
        "ngramas_en_comun": comunes,
    }


def explicar_error(
    modelo, fila: pd.Series, x_ent: list[str], y_ent: list[str], n: int = 5
) -> dict:
    """Por qué falló: qué vio el modelo y a qué se parece el fragmento en cada canción.

    `fila` es una fila de predicciones(). `preprocesado` es el texto después del NLP y
    `desconocidas` son sus palabras fuera del vocabulario del modelo: no las vio al entrenar
    o eran tan comunes que max_df las quitó. Con n-gramas de caracteres queda vacía.
    """
    def de_la_cancion(cancion: str) -> list[str]:
        return [x for x, y in zip(x_ent, y_ent, strict=True) if y == cancion]

    texto = fila["fragmento"]
    preprocesado = modelo.named_steps["prep"].procesar(texto)
    tfidf = modelo.named_steps["tfidf"]
    desconocidas = (
        [t for t in tfidf.build_analyzer()(preprocesado)
         if " " not in t and t not in tfidf.vocabulary_]
        if tfidf.analyzer == "word" else []
    )
    return {
        "fragmento": texto,
        "preprocesado": preprocesado,
        "desconocidas": desconocidas,
        "real": fila["real"],
        "predicha": fila["predicha"],
        "probabilidad": float(fila["probabilidad"]),
        "en_la_predicha": mas_parecido(modelo, texto, de_la_cancion(fila["predicha"]), n),
        "en_la_real": mas_parecido(modelo, texto, de_la_cancion(fila["real"]), n),
    }
