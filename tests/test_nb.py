"""Naive Bayes multinomial con su grilla de alpha, con las canciones de ejemplo."""

import pickle

import pytest

from backend.app.prediccion import Predictor
from src.config import cargar_params
from src.models.datos_ejemplo import cargar_fragmentos, separar_etiqueta
from src.models.nb import buscar_alpha, crear_nb, main
from src.pipeline import empaquetar


@pytest.fixture(scope="module")
def datos():
    fragmentos, etiquetas, _ = cargar_fragmentos()
    return fragmentos, etiquetas


@pytest.fixture(scope="module")
def modelo(datos):
    return crear_nb(alpha=0.1).fit(*datos)


@pytest.fixture(scope="module")
def busqueda(datos):
    return buscar_alpha(*datos)


def mejor(modelo, texto):
    return separar_etiqueta(modelo.predict([texto])[0])[0]


def test_tiene_los_pasos_que_espera_model_joblib(modelo):
    assert list(modelo.named_steps) == ["prep", "tfidf", "modelo"]
    assert modelo.named_steps["modelo"].alpha == 0.1


def test_toma_los_ngramas_de_params_yaml_si_no_se_indican():
    v = cargar_params()["vectorizador"]
    tfidf = crear_nb().named_steps["tfidf"]
    assert (tfidf.analyzer, tfidf.ngram_range) == (v["analyzer"], tuple(v["ngram_range"]))


def test_acepta_ngramas_de_caracteres(datos):
    tfidf = crear_nb(analyzer="char_wb", ngramas=(3, 5)).fit(*datos).named_steps["tfidf"]
    assert (tfidf.analyzer, tfidf.ngram_range) == ("char_wb", (3, 5))


def test_fragmento_del_catalogo_encuentra_su_cancion(modelo):
    assert mejor(modelo, "Las luces del puerto me hablan") == "Faro de Papel"


def test_usa_el_mismo_preprocesamiento_que_la_api(modelo):
    assert mejor(modelo, "[Coro] ¡¡LAS LUCES del puertooo me hablan!! yeah") == "Faro de Papel"


def test_las_probabilidades_suman_1(modelo):
    fila = modelo.predict_proba(["guardé tu risa en una caja"])[0]
    assert fila.sum() == pytest.approx(1)


def test_el_suavizado_evita_probabilidades_en_cero(modelo):
    # Ninguna canción tiene todas estas palabras: aun así, ninguna queda descartada.
    assert (modelo.predict_proba(["puerto arena faro calle barca"])[0] > 0).all()


def test_alpha_grande_aplana_las_probabilidades(datos):
    texto = ["Las luces del puerto me hablan"]
    confiado = crear_nb(alpha=0.01).fit(*datos).predict_proba(texto)[0].max()
    aplanado = crear_nb(alpha=10).fit(*datos).predict_proba(texto)[0].max()
    assert confiado > aplanado


def test_busqueda_usa_la_grilla_de_params(busqueda):
    assert busqueda["parametros"]["modelo__alpha"] in cargar_params()["modelos"]["nb"]["alpha"]
    assert 0 <= busqueda["top1_cv"] <= 1
    assert list(busqueda["pipeline"].named_steps) == ["prep", "tfidf", "modelo"]


def test_el_pipeline_queda_entrenado_con_los_mejores_parametros(busqueda):
    pipeline, mejores = busqueda["pipeline"], busqueda["parametros"]
    assert pipeline.named_steps["modelo"].alpha == mejores["modelo__alpha"]
    assert pipeline.named_steps["tfidf"].analyzer == mejores["tfidf__analyzer"]
    assert pipeline.named_steps["tfidf"].ngram_range == mejores["tfidf__ngram_range"]
    assert pipeline.predict(["Las luces del puerto me hablan"]).shape == (1,)


def test_la_curva_tiene_cada_alpha_con_cada_variante(busqueda):
    params = cargar_params()
    curva = busqueda["curva"]
    assert len(curva) == len(params["modelos"]["nb"]["alpha"]) * 3
    assert set(curva["alpha"]) == set(params["modelos"]["nb"]["alpha"])
    assert set(curva["ngram_range"]) == {(1, 1), (1, 2), (3, 5)}
    assert curva["top1_cv"].max() == pytest.approx(busqueda["top1_cv"])


def test_modelo_se_puede_serializar(modelo):
    # El entrenamiento lo guarda en disco y la API lo carga.
    copia = pickle.loads(pickle.dumps(modelo))
    assert mejor(copia, "Las luces del puerto me hablan") == "Faro de Papel"


def test_predictor_funciona_con_naive_bayes_y_da_la_frase(datos):
    fragmentos, etiquetas = datos
    catalogo = {
        e: dict(zip(("titulo", "artista"), separar_etiqueta(e), strict=True))
        for e in set(etiquetas)
    }
    pipeline = crear_nb(alpha=0.1).fit(fragmentos, etiquetas)
    artefacto = empaquetar(pipeline, "naive_bayes", fragmentos, etiquetas, catalogo)
    resultado = Predictor(artefacto, 0.3).predecir("Las luces del puerto me hablan")
    assert resultado["titulo"] == "Faro de Papel"
    assert resultado["frase"] == "Las luces del puerto me hablan"
    assert len(resultado["candidatas"]) == 5


def test_avisa_si_ningun_fragmento_se_parece_aunque_la_probabilidad_sea_alta(datos):
    fragmentos, etiquetas = datos
    catalogo = {
        e: dict(zip(("titulo", "artista"), separar_etiqueta(e), strict=True))
        for e in set(etiquetas)
    }
    pipeline = crear_nb(alpha=0.1).fit(fragmentos, etiquetas)
    artefacto = empaquetar(pipeline, "naive_bayes", fragmentos, etiquetas, catalogo)
    solo_una_palabra = "las luces del camino de otra historia"

    sin_mirar_el_parecido = Predictor(artefacto, 0.0)
    assert sin_mirar_el_parecido.predecir(solo_una_palabra)["confianza_baja"] is False

    predictor = Predictor(artefacto, 0.0, umbral_parecido=0.9)
    assert predictor.predecir(solo_una_palabra)["confianza_baja"] is True
    assert predictor.predecir("Las luces del puerto me hablan")["confianza_baja"] is False


def test_main_ajusta_y_mide_en_prueba(capsys):
    resultado = main()
    assert resultado["origen"] in ("ejemplo", "reales")
    assert 0 <= resultado["prueba"]["top1"] <= resultado["prueba"]["top5"] <= 100
    assert "Mejores parámetros" in capsys.readouterr().out
