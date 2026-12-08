"""TF-IDF con n-gramas de palabras y de caracteres, con sus parámetros en params.yaml."""

import copy

import pytest

from src import pipeline
from src.config import cargar_params
from src.nlp.vectorizador import grilla_de_ngramas, variantes_de_ngramas, vectorizador


@pytest.fixture
def params():
    p = copy.deepcopy(cargar_params())
    p["vectorizador"]["max_df"] = 1.0  # con pocos textos no se recorta el vocabulario
    return p


def con_ngramas(params, analyzer, rango):
    params["vectorizador"].update(analyzer=analyzer, ngram_range=rango)
    return vectorizador(params)


def parecido(params, analyzer, rango, a, b):
    vectores = con_ngramas(params, analyzer, rango).fit_transform([a, b])
    return (vectores[0] @ vectores[1].T).toarray()[0, 0]


def test_usa_los_parametros_de_params_yaml():
    params = cargar_params()
    v = params["vectorizador"]
    tfidf = vectorizador(params)
    assert tfidf.analyzer == v["analyzer"]
    assert tfidf.ngram_range == tuple(v["ngram_range"])
    assert tfidf.max_features == v["max_features"]
    assert (tfidf.min_df, tfidf.max_df) == (v["min_df"], v["max_df"])
    assert tfidf.sublinear_tf == v["sublinear_tf"]


def test_unigramas_no_conservan_el_orden_y_bigramas_si(params):
    assert "caja azul" not in con_ngramas(params, "word", [1, 1]).fit(["caja azul"]).vocabulary_
    assert "caja azul" in con_ngramas(params, "word", [1, 2]).fit(["caja azul"]).vocabulary_


def test_ngramas_de_caracteres_parten_la_palabra(params):
    vocabulario = con_ngramas(params, "char_wb", [3, 5]).fit(["azul"]).vocabulary_
    assert {" az", "azu", "zul", "ul ", "azul"} <= set(vocabulario)


def test_caracteres_toleran_una_letra_mal_y_palabras_no(params):
    assert parecido(params, "word", [1, 1], "corazon roto", "corason rotto") == 0
    assert parecido(params, "char_wb", [3, 5], "corazon roto", "corason rotto") > 0.2


def test_max_features_limita_el_vocabulario(params):
    params["vectorizador"]["max_features"] = 2
    tfidf = con_ngramas(params, "word", [1, 1]).fit(["luna sol mar", "luna sol", "luna"])
    assert set(tfidf.vocabulary_) == {"luna", "sol"}


def test_max_df_quita_lo_que_esta_en_casi_todos_los_fragmentos(params):
    params["vectorizador"]["max_df"] = 0.5
    tfidf = con_ngramas(params, "word", [1, 1]).fit(["amor luna", "amor sol", "amor mar", "rio"])
    assert "amor" not in tfidf.vocabulary_


def test_variantes_de_los_experimentos():
    params = cargar_params()
    assert variantes_de_ngramas(params) == [
        ("word", (1, 1)), ("word", (1, 2)), ("char_wb", (3, 5))
    ]
    assert grilla_de_ngramas(params)[2] == {
        "tfidf__analyzer": ["char_wb"], "tfidf__ngram_range": [(3, 5)]
    }


@pytest.mark.parametrize(
    "analyzer, rango", [("word", [1, 1]), ("word", [1, 2]), ("char_wb", [3, 5])]
)
def test_cambiar_los_ngramas_en_params_y_reentrenar(params, tmp_path, analyzer, rango):
    params["entrenamiento"]["datos"] = str(tmp_path / "no-existe.csv")
    params["vectorizador"].update(analyzer=analyzer, ngram_range=rango)
    artefacto, metricas = pipeline.entrenar(rapido=True, params=params)
    tfidf = artefacto["pipeline"].named_steps["tfidf"]
    assert (tfidf.analyzer, tfidf.ngram_range) == (analyzer, tuple(rango))
    assert metricas["prueba_limpia"]["top5"] >= metricas["prueba_limpia"]["top1"]
