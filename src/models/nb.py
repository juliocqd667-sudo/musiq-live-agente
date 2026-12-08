"""Identificación de canciones con Naive Bayes multinomial.

Uso (desde la raíz del proyecto):
    python -m src.models.nb

Cómo funciona por dentro:
1. Al entrenar, por cada canción suma los pesos TF-IDF de cada n-grama en sus fragmentos
   y los convierte en probabilidades: qué tan típico es ese n-grama de esa canción.
2. Para un fragmento nuevo, cada canción parte de su probabilidad inicial (la proporción
   de fragmentos que tiene) y suma, por cada n-grama del fragmento, su peso TF-IDF por el
   logaritmo de su probabilidad en esa canción. Se usan logaritmos porque multiplicar
   muchas probabilidades chicas da un número casi cero.
3. Gana la canción con el mayor total. predict_proba convierte los totales en
   probabilidades que suman 1.

Por qué «ingenuo»: supone que los n-gramas son independientes entre sí. En una letra no
es cierto, pero alcanza para decidir qué canción es la más probable.

Por qué multinomial: está hecho para conteos, y TF-IDF son conteos con peso.

Qué hace alpha (suavizado): se suma a cada n-grama de cada canción, como si lo hubiéramos
visto alguna vez. Sin eso, una sola palabra que nunca salió en una canción dejaría su
probabilidad en cero. Con alpha chico el modelo confía más en lo que vio; con alpha grande
las probabilidades se aplanan y las canciones se parecen más entre sí.

Frente a KNN: al predecir no compara contra cada fragmento del catálogo, sino que usa una
tabla por canción, así que responde igual de rápido aunque el catálogo crezca.

El pipeline tiene los pasos "prep", "tfidf" y "modelo" que espera model.joblib, y todos
sus parámetros salen de params.yaml. El preprocesamiento es TextPreprocessor, el mismo
del entrenamiento y de la API.
"""

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import cargar_params
from src.models.comparar_knn import cargar_particiones, evaluar
from src.models.experiments import modelos, vectorizador
from src.nlp.preprocessing import TextPreprocessor
from src.nlp.vectorizador import grilla_de_ngramas
from src.pipeline import ajustar_a_los_datos


def crear_nb(
    params: dict | None = None,
    alpha: float = 0.1,
    analyzer: str | None = None,
    ngramas: tuple[int, int] | None = None,
) -> Pipeline:
    """Pipeline sin entrenar. Los n-gramas salen de params.yaml si no se indican."""
    params = params or cargar_params()
    nlp, v = params["nlp"], params["vectorizador"]
    return Pipeline([
        ("prep", TextPreprocessor(nlp["reduccion"], nlp["stopwords"])),
        ("tfidf", vectorizador(params).set_params(
            analyzer=analyzer or v["analyzer"],
            ngram_range=ngramas or tuple(v["ngram_range"]),
        )),
        ("modelo", modelos(params)["naive_bayes"][0].set_params(alpha=alpha)),
    ])


def buscar_alpha(fragmentos, etiquetas, params: dict | None = None) -> dict:
    """Ajusta alpha y los n-gramas con validación cruzada estratificada.

    Solo se usa el conjunto de entrenamiento; la prueba no se toca. Devuelve el pipeline
    entrenado con los mejores parámetros, su acierto en validación y `curva`: el acierto
    de cada alpha con cada variante de n-gramas, para justificar la elección.
    """
    params = params or cargar_params()
    exp = params["experimentos"]
    base = crear_nb(params)
    # spaCy es lento: el texto se preprocesa una sola vez, fuera del grid.
    textos = base.named_steps["prep"].fit(fragmentos).transform(fragmentos)
    busqueda = GridSearchCV(
        Pipeline(base.steps[1:]),
        [{**tfidf, **modelos(params)["naive_bayes"][1]} for tfidf in grilla_de_ngramas(params)],
        cv=StratifiedKFold(exp["cv"], shuffle=True, random_state=params["datos"]["semilla"]),
        scoring=exp["scoring"],
    ).fit(textos, etiquetas)
    mejor = busqueda.best_params_
    pipeline = crear_nb(
        params,
        alpha=mejor["modelo__alpha"],
        analyzer=mejor["tfidf__analyzer"],
        ngramas=mejor["tfidf__ngram_range"],
    ).fit(fragmentos, etiquetas)
    resultados = busqueda.cv_results_
    curva = pd.DataFrame({
        "analyzer": list(resultados["param_tfidf__analyzer"]),
        "ngram_range": list(resultados["param_tfidf__ngram_range"]),
        "alpha": list(resultados["param_modelo__alpha"]),
        "top1_cv": list(resultados["mean_test_score"]),
    })
    return {
        "pipeline": pipeline,
        "parametros": mejor,
        "top1_cv": busqueda.best_score_,
        "curva": curva,
    }


def main() -> dict:
    params = cargar_params()
    x_ent, x_pru, y_ent, y_pru, origen = cargar_particiones(params)
    busqueda = buscar_alpha(x_ent, y_ent, ajustar_a_los_datos(params, pd.Series(y_ent)))
    prueba = evaluar(busqueda["pipeline"], x_pru, y_pru)

    print(f"Datos: {origen}")
    print(f"Mejores parámetros: {busqueda['parametros']}")
    print(f"Acierto en validación cruzada: {100 * busqueda['top1_cv']:.1f} %\n")
    tabla = busqueda["curva"].assign(top1_cv=lambda c: (100 * c["top1_cv"]).round(1))
    print(tabla.pivot(index=["analyzer", "ngram_range"], columns="alpha", values="top1_cv"))
    print(f"\nEn prueba: top-1 {prueba['top1']} %, top-5 {prueba['top5']} %, "
          f"artista {prueba['artista']} %")
    return {"origen": origen, "parametros": busqueda["parametros"], "prueba": prueba}


if __name__ == "__main__":
    main()
