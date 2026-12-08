"""Pruebas de las métricas de evaluación (top-1, top-5, artista) y de las tres pruebas."""

import pandas as pd
import pytest

from src.config import cargar_params
from src.modelo_provisional import datos_de_ejemplo
from src.models.evaluacion import (
    evaluar,
    evaluar_tres_pruebas,
    medir_lineas_base,
    tabla_comparativa_pruebas,
)
from src.models.nb import crear_nb
from src.pipeline import dividir_por_cancion


def _preparar_datos():
    params = cargar_params()
    params = {**params, "vectorizador": {**params["vectorizador"], "max_df": 1.0}}
    datos = pd.DataFrame(datos_de_ejemplo())
    datos["particion"] = dividir_por_cancion(datos, params)
    datos["etiqueta"] = datos["titulo"] + " — " + datos["artista"]
    catalogo = {
        f.etiqueta: {"titulo": f.titulo, "artista": f.artista}
        for f in datos.drop_duplicates("etiqueta").itertuples()
    }
    train = datos[datos["particion"] == "train"]
    test = datos[datos["particion"] == "test"]
    return params, train, test, catalogo


def test_evaluar_cumple_jerarquia_top1_menor_o_igual_a_top5_y_artista():
    params, train, test, catalogo = _preparar_datos()
    modelo = crear_nb(params).fit(train["fragmento"].tolist(), train["etiqueta"].tolist())
    m = evaluar(modelo, test, catalogo)
    assert set(m) == {"top1", "top5", "artista"}
    assert 0.0 <= m["top1"] <= m["top5"] <= 1.0
    assert 0.0 <= m["top1"] <= m["artista"] <= 1.0


def test_evaluar_tres_pruebas_incluye_limpia_errores_lineas_base_y_usuarios():
    params, train, test, catalogo = _preparar_datos()
    modelo = crear_nb(params).fit(train["fragmento"].tolist(), train["etiqueta"].tolist())
    usuarios = {
        "respuestas": 4,
        "acierto": 75.0,
        "por_origen": {"texto": {"respuestas": 4, "acierto": 75.0}},
    }
    res = evaluar_tres_pruebas(modelo, train, test, catalogo, params, usuarios_reales=usuarios)

    assert set(res) == {"prueba_limpia", "prueba_con_errores", "lineas_base", "usuarios_reales"}
    assert set(res["lineas_base"]) == {"siempre_la_misma", "busqueda_literal"}
    assert res["usuarios_reales"]["acierto"] == pytest.approx(75.0)

    tabla = tabla_comparativa_pruebas(res)
    assert len(tabla) == 4
    assert list(tabla.columns) == ["evaluacion", "top1", "top5", "artista"]


def test_medir_lineas_base_supera_el_piso_con_busqueda_literal():
    _, train, test, catalogo = _preparar_datos()
    base = medir_lineas_base(train, test, catalogo)
    assert base["busqueda_literal"]["top1"] >= base["siempre_la_misma"]["top1"]

