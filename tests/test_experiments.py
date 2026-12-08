"""GridSearchCV sobre las 12 variantes y los 2 modelos, con las canciones de ejemplo."""

import copy

import pytest

from src.config import cargar_params
from src.modelo_provisional import CANCIONES
from src.models.experiments import experimentar, pipeline_ganador


@pytest.fixture(scope="module")
def datos():
    fragmentos = [f for _, _, partes in CANCIONES for f in partes]
    etiquetas = [titulo for titulo, _, partes in CANCIONES for _ in partes]
    return fragmentos, etiquetas


@pytest.fixture(scope="module")
def params():
    # Con 4 fragmentos por canción: 2 particiones, k chico y sin recortar vocabulario.
    p = copy.deepcopy(cargar_params())
    p["experimentos"]["cv"] = 2
    p["modelos"]["knn"]["k"] = [1, 2]
    p["vectorizador"]["max_df"] = 1.0
    return p


@pytest.fixture(scope="module")
def resultados(datos, params):
    return experimentar(*datos, params=params, n_jobs=1)


def test_compara_12_variantes_por_modelo(resultados):
    assert len(resultados) == 24
    assert resultados.groupby("modelo").size().to_dict() == {"knn": 12, "naive_bayes": 12}
    columnas = ["reduccion", "stopwords", "analyzer", "ngram_range"]
    assert len(resultados[columnas].drop_duplicates()) == 12


def test_compara_ngramas_de_palabras_y_de_caracteres(resultados):
    ngramas = set(zip(resultados["analyzer"], resultados["ngram_range"], strict=True))
    assert ngramas == {("word", (1, 1)), ("word", (1, 2)), ("char_wb", (3, 5))}


def test_el_ganador_usa_los_ngramas_de_su_variante(resultados, datos, params):
    caracteres = resultados[resultados["analyzer"] == "char_wb"]
    pipeline = pipeline_ganador(caracteres, params).fit(*datos)
    tfidf = pipeline.named_steps["tfidf"]
    assert (tfidf.analyzer, tfidf.ngram_range) == ("char_wb", (3, 5))
    assert pipeline.predict(["guardé tu risa en una caja azul"])[0] == "Ventana Azul"


def test_ordena_por_acierto_top1(resultados):
    aciertos = resultados["top1_cv"].tolist()
    assert aciertos == sorted(aciertos, reverse=True)
    assert all(0 <= a <= 1 for a in aciertos)


def test_pipeline_ganador_se_entrena_y_predice(resultados, datos, params):
    pipeline = pipeline_ganador(resultados, params).fit(*datos)
    assert list(pipeline.named_steps) == ["prep", "tfidf", "modelo"]
    assert pipeline.predict(["guardé tu risa en una caja azul"])[0] == "Ventana Azul"
