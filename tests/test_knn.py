import pickle

import pytest

from backend.app.prediccion import Predictor
from src.config import cargar_params
from src.models.comparar_knn import cargar_particiones, evaluar, main
from src.models.datos_ejemplo import (
    cargar_fragmentos,
    etiqueta,
    fragmentar,
    separar_etiqueta,
)
from src.models.knn import buscar_hiperparametros, crear_knn, top_k
from src.pipeline import empaquetar


@pytest.fixture(scope="module")
def datos():
    return cargar_fragmentos()


@pytest.fixture(scope="module")
def modelo(datos):
    fragmentos, etiquetas, _ = datos
    return crear_knn(k=3).fit(fragmentos, etiquetas)


def mejor(modelo, texto):
    return separar_etiqueta(top_k(modelo, [texto])[0][0][0])[0]


# --- Datos de ejemplo -------------------------------------------------------

def test_fragmentos_alineados_con_etiquetas(datos):
    fragmentos, etiquetas, artistas = datos
    assert len(fragmentos) == len(etiquetas) == len(artistas)
    assert len(set(etiquetas)) == 10
    assert len(set(fragmentos)) == len(fragmentos)  # sin duplicados de estribillos


def test_fragmentar_con_ventana_deslizante():
    assert fragmentar(["a b c d e f g h"], palabras=4, paso=2) == ["a b c d", "c d e f", "e f g h"]
    assert fragmentar(["verso corto"], palabras=4, paso=2) == ["verso corto"]


def test_etiqueta_ida_y_vuelta():
    assert separar_etiqueta(etiqueta("Caja Azul", "Valeria Sol")) == ("Caja Azul", "Valeria Sol")


# --- KNN --------------------------------------------------------------------

def test_tiene_los_pasos_que_espera_model_joblib(modelo):
    assert list(modelo.named_steps) == ["prep", "tfidf", "modelo"]
    assert modelo.named_steps["modelo"].metric == "cosine"


def test_fragmento_del_catalogo_encuentra_su_cancion(modelo):
    assert mejor(modelo, "Las luces del puerto me hablan") == "Faro de Papel"


def test_usa_el_mismo_preprocesamiento_que_la_api(modelo):
    assert mejor(modelo, "[Coro] ¡¡LAS LUCES del puertooo me hablan!! yeah") == "Faro de Papel"


def test_top_k_devuelve_canciones_distintas(modelo):
    candidatas = top_k(modelo, ["guardé tu risa en una caja"])[0]
    assert len(candidatas) == 5
    assert len({c for c, _ in candidatas}) == 5


def test_top_k_completa_candidatas_aunque_k_vecinos_sea_1(datos):
    fragmentos, etiquetas, _ = datos
    knn1 = crear_knn(k=1).fit(fragmentos, etiquetas)
    candidatas = top_k(knn1, ["bailando contigo toda la noche"], k=5)[0]
    assert len(candidatas) == 5
    assert candidatas[0][1] == 1.0  # con un vecino, la primera se lleva todo el voto
    assert [p for _, p in candidatas[1:]] == [0.0] * 4


def test_modelo_se_puede_serializar(modelo):
    # El entrenamiento lo guarda en disco y la API lo carga.
    copia = pickle.loads(pickle.dumps(modelo))
    assert mejor(copia, "río abajo va mi barca") == "Río Abajo"


def test_evaluar_en_el_catalogo_completo(modelo, datos):
    fragmentos, etiquetas, _ = datos
    metricas = evaluar(modelo, fragmentos, etiquetas, top_k)
    # Sobre sus propios fragmentos KNN acierta casi siempre (distancia 0).
    assert metricas["top1"] > 90
    assert metricas["top5"] >= metricas["top1"]


def test_busqueda_usa_la_grilla_de_params(datos):
    fragmentos, etiquetas, _ = datos
    resultado = buscar_hiperparametros(fragmentos, etiquetas)
    assert resultado["parametros"]["modelo__n_neighbors"] in (1, 3, 5, 10)
    assert 0 <= resultado["top1_cv"] <= 1
    assert list(resultado["pipeline"].named_steps) == ["prep", "tfidf", "modelo"]


# --- KNN dentro de la API ---------------------------------------------------

def predictor_knn(datos, k):
    fragmentos, etiquetas, _ = datos
    catalogo = {
        e: dict(zip(("titulo", "artista"), separar_etiqueta(e), strict=True))
        for e in set(etiquetas)
    }
    pipeline = crear_knn(k=k).fit(fragmentos, etiquetas)
    return Predictor(empaquetar(pipeline, "knn", fragmentos, etiquetas, catalogo), 0.3), pipeline


def test_predictor_funciona_con_knn_y_da_la_frase(datos):
    predictor, _ = predictor_knn(datos, k=3)
    resultado = predictor.predecir("Las luces del puerto me hablan")
    assert resultado["titulo"] == "Faro de Papel"
    assert resultado["frase"] == "Las luces del puerto me hablan"


def test_predictor_con_k_1_ordena_las_candidatas_por_parecido(datos):
    # Con k=1 cuatro candidatas empatan en 0 %: deben ser las más parecidas, no unas al azar.
    predictor, pipeline = predictor_knn(datos, k=1)
    texto = "bailando contigo toda la noche"
    resultado = predictor.predecir(texto)
    esperadas = [separar_etiqueta(e)[0] for e, _ in top_k(pipeline, [texto])[0]]
    assert [c["titulo"] for c in resultado["candidatas"]] == esperadas


# --- De dónde salen los datos -----------------------------------------------

def test_sin_catalogo_real_compara_con_las_canciones_de_ejemplo():
    params = cargar_params()
    params["entrenamiento"]["datos"] = "data/processed/no-existe.csv"
    x_ent, x_pru, y_ent, y_pru, origen = cargar_particiones(params)
    assert origen == "ejemplo"
    assert len(x_ent) == len(y_ent) and len(x_pru) == len(y_pru)
    assert len(set(y_ent)) == 10


def test_con_catalogo_real_usa_la_particion_del_entrenamiento(tmp_path):
    ruta = tmp_path / "fragmentos.csv"
    ruta.write_text(
        "titulo,artista,fragmento,particion\n"
        "Una,Ana,la luna sale temprano,train\n"
        "Una,Ana,la luna se esconde,test\n"
        "Dos,Beto,el tren no se detiene,train\n"
        "Dos,Beto,el tren sigue de largo,test\n",
        encoding="utf-8",
    )
    params = cargar_params()
    params["entrenamiento"]["datos"] = str(ruta)
    x_ent, x_pru, y_ent, y_pru, origen = cargar_particiones(params)
    assert origen == "reales"
    assert x_ent == ["la luna sale temprano", "el tren no se detiene"]
    assert x_pru == ["la luna se esconde", "el tren sigue de largo"]
    assert y_pru == ["Una — Ana", "Dos — Beto"]


def test_main_compara_con_el_catalogo_real(tmp_path, monkeypatch):
    filas = ["titulo,artista,fragmento,particion"]
    for c, palabra in enumerate(("luna", "tren", "barca", "faro")):
        for i in range(8):
            particion = "test" if i >= 6 else "train"
            filas.append(f"Tema {c},Autor {c // 2},canto {palabra} {palabra} verso {i},{particion}")
    ruta = tmp_path / "fragmentos.csv"
    ruta.write_text("\n".join(filas) + "\n", encoding="utf-8")
    params = cargar_params()
    params["entrenamiento"]["datos"] = str(ruta)
    params["vectorizador"]["max_df"] = 1.0
    monkeypatch.setattr("src.models.comparar_knn.cargar_params", lambda: params)
    monkeypatch.setattr("src.models.knn.cargar_params", lambda: params)
    monkeypatch.setattr("src.models.comparar_knn.RUTA_RESULTADOS", tmp_path / "res.json")
    resultados = main()
    assert resultados["datos"]["origen"] == "reales"
    assert resultados["datos"]["canciones"] == 4
    assert resultados["prueba"]["KNN"]["top1"] == 100.0
    assert (tmp_path / "res.json").exists()
