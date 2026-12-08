"""El preprocesador debe funcionar en Pipeline, con GridSearchCV (clone) y en model.joblib."""

import joblib
import pytest
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.config import cargar_params
from src.nlp.filtrado import reducir
from src.nlp.preprocessing import TextPreprocessor

FRAGMENTOS = [
    "[Coro] Y sigo bailando contigo yeah",
    "Bailando toda la noche, oh oh",
    "Canción de amor para ti",
    "Otra canción de amor sin ti",
]
CANCIONES = ["a", "a", "b", "b"]


def test_params_tiene_todas_las_secciones():
    params = cargar_params()
    for seccion in ("datos", "nlp", "vectorizador", "modelos", "experimentos", "api"):
        assert seccion in params


def test_procesar_quita_marcas_muletillas_y_tildes():
    assert TextPreprocessor().procesar("[Coro] Canción yeah") == "cancion"


def test_procesar_con_pasos_devuelve_cada_paso():
    pasos = TextPreprocessor().procesar_con_pasos("[Coro] Canción yeah")
    assert pasos["tokens"] == ["canción", "yeah"]
    assert pasos["sin_stopwords"] == ["canción"]
    assert pasos["final"] == "cancion"


def test_modo_de_reduccion_desconocido_falla():
    with pytest.raises(ValueError):
        reducir(["hola"], "otro")


@pytest.mark.parametrize("modo", [{"reduccion": "otro"}, {"stopwords": "otro"}])
def test_fit_rechaza_modos_desconocidos(modo):
    with pytest.raises(ValueError):
        TextPreprocessor(**modo).fit(FRAGMENTOS)


@pytest.mark.parametrize(("reduccion", "esperado"), [("lema", "seguir bailar cancion"),
                                                     ("stem", "sig bail cancion")])
def test_procesar_reduce_segun_el_modo(reduccion, esperado):
    assert TextPreprocessor(reduccion=reduccion).procesar("Sigo bailando canciones") == esperado


def test_guarda_las_muletillas_al_entrenar(monkeypatch):
    prep = TextPreprocessor().fit(FRAGMENTOS)
    check_is_fitted(prep)
    # Si params.yaml cambia después de entrenar, el modelo sigue con su lista.
    monkeypatch.setattr("src.nlp.filtrado.cargar_params",
                        lambda: {"nlp": {"muletillas": ["amor"]}})
    assert prep.procesar("amor yeah") == "amor"
    # Al reentrenar sí toma la lista nueva.
    assert prep.fit(FRAGMENTOS).procesar("amor yeah") == "yeah"


def _pipeline():
    return Pipeline([
        ("prep", TextPreprocessor()),
        ("tfidf", TfidfVectorizer()),
        ("modelo", MultinomialNB()),
    ])


def test_funciona_dentro_de_pipeline():
    pipe = _pipeline().fit(FRAGMENTOS, CANCIONES)
    assert pipe.predict(["sigo bailando contigo"])[0] == "a"


def test_clone_conserva_los_parametros():
    prep = TextPreprocessor(reduccion="stem", stopwords="spacy")
    copia = clone(prep)
    assert copia.get_params() == {"reduccion": "stem", "stopwords": "spacy"}
    # GridSearchCV cambia los parámetros con set_params sobre el pipeline.
    pipe = clone(_pipeline()).set_params(prep__reduccion="stem")
    assert pipe.named_steps["prep"].reduccion == "stem"


def test_se_guarda_y_carga_con_joblib(tmp_path):
    pipe = _pipeline().fit(FRAGMENTOS, CANCIONES)
    ruta = tmp_path / "model.joblib"
    joblib.dump(pipe, ruta)
    cargado = joblib.load(ruta)
    assert list(cargado.predict(FRAGMENTOS)) == list(pipe.predict(FRAGMENTOS))
