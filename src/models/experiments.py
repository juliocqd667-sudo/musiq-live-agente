"""Experimentos: 12 variantes de NLP × 2 modelos con GridSearchCV.

Variantes: raíces (lema o stem) × stop words (muletillas o spacy) × n-gramas (de palabras
1 o 1–2, de caracteres 3–5). Se elige la combinación con mejor acierto top-1 en validación
cruzada.
"""

from itertools import product

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.config import cargar_params
from src.nlp.filtrado import MODOS_REDUCCION, MODOS_STOPWORDS
from src.nlp.preprocessing import TextPreprocessor
from src.nlp.vectorizador import grilla_de_ngramas, variantes_de_ngramas, vectorizador


def modelos(params: dict) -> dict[str, tuple]:
    """Cada modelo con su grilla de params.yaml."""
    knn, nb = params["modelos"]["knn"], params["modelos"]["nb"]
    return {
        "knn": (KNeighborsClassifier(metric="cosine"),
                {"modelo__n_neighbors": knn["k"], "modelo__weights": knn["weights"]}),
        "naive_bayes": (MultinomialNB(), {"modelo__alpha": nb["alpha"]}),
    }


def experimentar(
    fragmentos: list[str], etiquetas: list[str], params: dict | None = None, n_jobs: int = -1
) -> pd.DataFrame:
    """Una fila por variante y modelo, con sus mejores parámetros y el acierto top-1 en CV."""
    params = params or cargar_params()
    exp = params["experimentos"]
    cv = StratifiedKFold(exp["cv"], shuffle=True, random_state=params["datos"]["semilla"])
    filas = []
    for reduccion, stopwords in product(MODOS_REDUCCION, MODOS_STOPWORDS):
        # spaCy es lento: cada combinación se preprocesa una sola vez, fuera del grid.
        textos = TextPreprocessor(reduccion, stopwords).fit(fragmentos).transform(fragmentos)
        for nombre, (modelo, grilla) in modelos(params).items():
            busqueda = GridSearchCV(
                Pipeline([("tfidf", vectorizador(params)), ("modelo", modelo)]),
                [{**tfidf, **grilla} for tfidf in grilla_de_ngramas(params)],
                cv=cv, scoring=exp["scoring"], n_jobs=n_jobs,
            ).fit(textos, etiquetas)
            resultados = pd.DataFrame(busqueda.cv_results_)
            for analyzer, ngrama in variantes_de_ngramas(params):
                mejor = resultados[(resultados["param_tfidf__analyzer"] == analyzer)
                                   & (resultados["param_tfidf__ngram_range"] == ngrama)]
                mejor = mejor.loc[mejor["mean_test_score"].idxmax()]
                filas.append({
                    "reduccion": reduccion,
                    "stopwords": stopwords,
                    "analyzer": analyzer,
                    "ngram_range": ngrama,
                    "modelo": nombre,
                    "parametros": {k.removeprefix("modelo__"): v for k, v in mejor["params"].items()
                                   if k.startswith("modelo__")},
                    "top1_cv": float(mejor["mean_test_score"]),
                })
    return pd.DataFrame(filas).sort_values("top1_cv", ascending=False, ignore_index=True)


def pipeline_ganador(resultados: pd.DataFrame, params: dict | None = None) -> Pipeline:
    """Pipeline completo (prep + tfidf + modelo) de la mejor fila, sin entrenar."""
    params = params or cargar_params()
    mejor = resultados.iloc[0]
    modelo = modelos(params)[mejor["modelo"]][0].set_params(**mejor["parametros"])
    return Pipeline([
        ("prep", TextPreprocessor(mejor["reduccion"], mejor["stopwords"])),
        ("tfidf", vectorizador(params).set_params(
            analyzer=mejor["analyzer"], ngram_range=mejor["ngram_range"])),
        ("modelo", modelo),
    ])
