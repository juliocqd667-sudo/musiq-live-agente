"""python -m src.pipeline: entrena, guarda model.joblib y escribe metrics.json."""

import copy
import json

import pandas as pd
import pytest
from sklearn.base import clone

from backend.app.prediccion import Predictor
from src import pipeline
from src.config import cargar_params
from src.data.ruido import con_ruido
from src.modelo_provisional import datos_de_ejemplo


@pytest.fixture
def params(tmp_path):
    p = copy.deepcopy(cargar_params())
    p["entrenamiento"]["datos"] = str(tmp_path / "no-existe.csv")
    p["vectorizador"]["max_df"] = 1.0
    return p


def test_sin_datos_reales_usa_los_de_ejemplo(params):
    datos, origen = pipeline.cargar_datos(params)
    assert origen == "ejemplo"
    assert len(datos) == len(datos_de_ejemplo())


def test_cada_cancion_tiene_fragmentos_de_prueba(params):
    datos, _ = pipeline.cargar_datos(params)
    por_cancion = datos.groupby("etiqueta")["particion"].agg(set)
    assert all(p == {"train", "test"} for p in por_cancion)


def test_respeta_la_particion_de_los_datos_reales(params, tmp_path):
    ruta = tmp_path / "fragmentos.csv"
    pd.DataFrame(datos_de_ejemplo()).assign(particion="train").to_csv(ruta, index=False)
    params["entrenamiento"]["datos"] = str(ruta)
    datos, origen = pipeline.cargar_datos(params)
    assert origen == "reales"
    assert set(datos["particion"]) == {"train"}


def test_modo_completo_compara_las_variantes(params):
    _, metricas = pipeline.entrenar(params=params)
    assert metricas["modo"] == "completo"
    assert len(metricas["variantes"]) == 24
    assert metricas["modelo"] == metricas["variantes"][0]["modelo"]


def test_mide_con_lo_reservado_pero_el_modelo_final_aprende_toda_la_letra(params):
    datos, _ = pipeline.cargar_datos(params)
    artefacto, metricas = pipeline.entrenar(rapido=True, params=params)

    assert metricas["fragmentos"]["test"] == (datos["particion"] == "test").sum()
    assert len(artefacto["fragmentos"]) == len(datos)
    assert artefacto["vectores"].shape[0] == len(datos)
    reservados = datos[datos["particion"] == "test"]
    assert set(reservados["fragmento"]) <= set(artefacto["fragmentos"])


def test_main_rapido_guarda_un_modelo_que_carga_la_api(monkeypatch, tmp_path, params):
    monkeypatch.setattr(pipeline, "MODELO_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(pipeline, "METRICAS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(pipeline, "cargar_params", lambda: params)
    pipeline.main(["--rapido", "--sin-descargar"])

    metricas = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert (metricas["modo"], metricas["datos"], metricas["canciones"]) == ("rapido", "ejemplo", 6)
    assert set(metricas["prueba_limpia"]) == {"top1", "top5", "artista"}
    assert set(metricas["prueba_con_errores"]) == {"top1", "top5", "artista"}
    assert set(metricas["lineas_base"]) == {"siempre_la_misma", "busqueda_literal"}
    predictor = Predictor.cargar(tmp_path / "model.joblib", umbral_confianza_baja=0.3)
    assert predictor.predecir("guardé tu risa en una caja azul")["titulo"] == "Ventana Azul"


def test_main_se_detiene_si_no_puede_preparar_los_datos(monkeypatch, tmp_path, params):
    def falla(_):
        raise RuntimeError("HTTP 429")

    monkeypatch.setattr(pipeline, "MODELO_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(pipeline, "cargar_params", lambda: params)
    monkeypatch.setattr("src.data.fragmentos.main", falla)
    with pytest.raises(SystemExit, match="HTTP 429"):
        pipeline.main(["--rapido"])
    assert not (tmp_path / "model.joblib").exists()


def test_main_avisa_si_el_catalogo_queda_incompleto(monkeypatch, tmp_path, params, caplog):
    ruta = tmp_path / "fragmentos.csv"
    pd.DataFrame(datos_de_ejemplo()).to_csv(ruta, index=False)
    params["entrenamiento"]["datos"] = str(ruta)
    monkeypatch.setattr(pipeline, "MODELO_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(pipeline, "METRICAS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(pipeline, "cargar_params", lambda: params)
    pipeline.main(["--rapido"])
    assert "El catálogo tiene 6 canciones, no 500" in caplog.text


def test_lineas_base_se_miden_con_la_misma_prueba_que_el_modelo():
    def filas(*textos):
        return pd.DataFrame([
            {"fragmento": texto, "etiqueta": f"Tema {c} — Autor {c}", "artista": f"Autor {c}"}
            for c, texto in textos
        ])

    train = filas(
        (0, "luna sale temprano"), (0, "luna llena"), (1, "tren de noche"), (2, "barca azul")
    )
    test = filas((0, "la luna sale"), (1, "el tren de noche"), (2, "una barca azul"))
    catalogo = {
        f"Tema {c} — Autor {c}": {"titulo": f"Tema {c}", "artista": f"Autor {c}"} for c in range(3)
    }
    medidas = pipeline.medir_lineas_base(train, test, catalogo)
    # Tema 0 tiene más fragmentos: predecirlo siempre acierta 1 de los 3 de prueba.
    assert medidas["siempre_la_misma"]["top1"] == pytest.approx(1 / 3)
    # Cada fragmento de prueba comparte palabras propias solo con su canción.
    assert medidas["busqueda_literal"]["top1"] == 1.0
    for metricas in medidas.values():
        assert set(metricas) == {"top1", "top5", "artista"}
        assert metricas["top5"] >= metricas["top1"]


def _knn_k1(params):
    """KNN con k=1: da 100 % a la canción del vecino y 0 % a todas las demás."""
    p = copy.deepcopy(params)
    p["entrenamiento"]["rapido"] = {"modelo": "knn", "parametros": {"n_neighbors": 1}}
    return p


def _solo_con_el_80(artefacto, datos):
    """El modelo con el que se miden las métricas: el final aprende también lo reservado."""
    train = datos[datos["particion"] == "train"]
    x, y = train["fragmento"].tolist(), train["etiqueta"].tolist()
    modelo = clone(artefacto["pipeline"]).fit(x, y)
    return pipeline.empaquetar(modelo, artefacto["nombre"], x, y, artefacto["catalogo"])


def test_top5_ordena_los_empates_como_la_api(params):
    artefacto, metricas = pipeline.entrenar(rapido=True, params=_knn_k1(params))
    datos, _ = pipeline.cargar_datos(params)
    prueba = datos[datos["particion"] == "test"]
    medido = _solo_con_el_80(artefacto, datos)
    modelo, catalogo = medido["pipeline"], medido["catalogo"]
    con_desempate = pipeline.evaluar(modelo, prueba, catalogo, medido)
    assert metricas["prueba_limpia"] == con_desempate
    # Sin desempate, las canciones con 0 % no cuentan: el top-5 de KNN k=1 es su top-1.
    sin_desempate = pipeline.evaluar(modelo, prueba, catalogo)
    assert sin_desempate["top5"] == sin_desempate["top1"]
    assert con_desempate["top5"] >= sin_desempate["top5"]


def test_top5_es_estable_con_empates(params):
    artefacto, _ = pipeline.entrenar(rapido=True, params=_knn_k1(params))
    datos, _ = pipeline.cargar_datos(params)
    prueba = datos[datos["particion"] == "test"]
    medidas = {
        str(pipeline.evaluar(artefacto["pipeline"], prueba, artefacto["catalogo"], artefacto))
        for _ in range(3)
    }
    assert len(medidas) == 1


def test_prueba_con_errores_desempata_igual_que_la_limpia(params):
    artefacto, metricas = pipeline.entrenar(rapido=True, params=_knn_k1(params))
    datos, _ = pipeline.cargar_datos(params)
    prueba = datos[datos["particion"] == "test"]
    con_errores = prueba.assign(fragmento=con_ruido(prueba["fragmento"].tolist(), params))
    medido = _solo_con_el_80(artefacto, datos)
    modelo, catalogo = medido["pipeline"], medido["catalogo"]
    assert metricas["prueba_con_errores"] == pipeline.evaluar(
        modelo, con_errores, catalogo, medido
    )
    # Con KNN k=1, sin el desempate el top-5 se reduce al top-1.
    assert metricas["prueba_con_errores"]["top5"] >= pipeline.evaluar(
        modelo, con_errores, catalogo
    )["top5"]
