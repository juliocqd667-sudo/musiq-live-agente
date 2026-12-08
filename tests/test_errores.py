"""Las tablas del análisis de errores, con las canciones de ejemplo y con tablas a mano."""

import pandas as pd
import pytest

from src.config import cargar_params
from src.models import knn, lineas_base
from src.models.datos_ejemplo import cargar_fragmentos
from src.models.errores import (
    acierto_con_ruido,
    acierto_por_cancion,
    acierto_por_largo,
    confusiones,
    explicar_error,
    mas_parecido,
    predicciones,
    top_k_de,
)
from src.models.knn import crear_knn
from src.models.lineas_base import BusquedaLiteral
from src.models.nb import crear_nb

TEXTOS = ["Las luces del puerto me hablan", "guardé tu risa en una caja"]


@pytest.fixture(scope="module")
def datos():
    fragmentos, etiquetas, _ = cargar_fragmentos()
    return fragmentos, etiquetas


@pytest.fixture(scope="module")
def nb(datos):
    return crear_nb(alpha=0.1).fit(*datos)


@pytest.fixture(scope="module")
def knn1(datos):
    return crear_knn(k=1).fit(*datos)


def tabla_a_mano(*filas):
    return pd.DataFrame(
        [{"real": r, "predicha": p, "acierto": r == p} for r, p in filas]
    )


def test_cada_modelo_usa_sus_candidatas(nb, knn1, datos):
    assert top_k_de(nb) is lineas_base.top_k
    assert top_k_de(knn1) is knn.top_k
    assert top_k_de(BusquedaLiteral().fit(*datos)) is lineas_base.top_k


def test_predicciones_marca_los_aciertos(nb, datos):
    fragmentos, etiquetas = datos
    tabla = predicciones(nb, fragmentos[:20], etiquetas[:20])
    assert len(tabla) == 20
    assert tabla["acierto"].tolist() == (tabla["real"] == tabla["predicha"]).tolist()
    assert (tabla.loc[tabla["acierto"], "en_top5"]).all()
    assert tabla["probabilidad"].between(0, 1).all()


def test_predicciones_de_knn_coincide_con_lo_que_muestra_la_aplicacion(knn1):
    tabla = predicciones(knn1, TEXTOS, ["x", "y"])
    assert tabla["predicha"].tolist() == [c[0][0] for c in knn.top_k(knn1, TEXTOS)]
    assert tabla["probabilidad"].tolist() == [1.0, 1.0]


def test_acierto_por_cancion_pone_primero_las_que_mas_fallan():
    tabla = tabla_a_mano(("A", "A"), ("A", "A"), ("B", "A"), ("B", "B"), ("C", "A"))
    resumen = acierto_por_cancion(tabla)
    assert resumen.index.tolist() == ["C", "B", "A"]
    assert resumen.loc["B"].to_dict() == {"fragmentos": 2, "errores": 1, "acierto": 0.5}


def test_confusiones_cuenta_solo_los_errores():
    tabla = tabla_a_mano(("A", "A"), ("A", "B"), ("A", "B"), ("C", "B"))
    resumen = confusiones(tabla)
    assert resumen.iloc[0].to_dict() == {"real": "A", "predicha": "B", "veces": 2}
    assert len(resumen) == 2


def test_acierto_por_largo_corta_los_fragmentos(nb):
    fragmento = "Las luces del puerto me hablan"
    etiqueta = nb.predict([fragmento])[0]
    resumen = acierto_por_largo(nb, [fragmento], [etiqueta], largos=(6, 3))
    assert resumen["palabras"].tolist() == [6, 3]
    assert resumen.loc[0, "top1"] == 1


def test_acierto_con_ruido_mide_cada_error_por_separado(nb, datos):
    fragmentos, etiquetas = datos
    params = cargar_params()
    resumen = acierto_con_ruido(nb, fragmentos[:12], etiquetas[:12], params)
    assert resumen.index.tolist() == [
        "Sin errores", "Palabras de menos", "Sin tildes", "Letras cambiadas", "Todos a la vez"
    ]
    limpia = predicciones(nb, fragmentos[:12], etiquetas[:12])
    assert resumen.loc["Sin errores", "top1"] == limpia["acierto"].mean()
    assert resumen["top5"].ge(resumen["top1"]).all()


def test_repeticiones_promedia_y_es_reproducible(nb, datos):
    fragmentos, etiquetas = datos
    params = cargar_params()
    una = acierto_con_ruido(nb, fragmentos[:12], etiquetas[:12], params, repeticiones=3)
    otra = acierto_con_ruido(nb, fragmentos[:12], etiquetas[:12], params, repeticiones=3)
    pd.testing.assert_frame_equal(una, otra)


def test_mas_parecido_encuentra_el_fragmento_y_lo_que_comparten(nb):
    resultado = mas_parecido(
        nb, "las luces del puerto", ["Las luces del puerto me hablan", "río abajo va mi barca"]
    )
    assert resultado["fragmento"] == "Las luces del puerto me hablan"
    assert resultado["parecido"] > 0
    assert "puerto" in " ".join(resultado["ngramas_en_comun"])


def test_mas_parecido_sin_nada_en_comun(nb):
    resultado = mas_parecido(nb, "zzz yyy xxx", ["Las luces del puerto me hablan"])
    assert resultado["parecido"] == 0
    assert resultado["ngramas_en_comun"] == []


def test_explicar_error_compara_las_dos_canciones(nb, datos):
    fragmentos, etiquetas = datos
    real, predicha = etiquetas[0], next(e for e in etiquetas if e != etiquetas[0])
    fila = pd.Series({
        "fragmento": f"{fragmentos[0]} palabrainventada",
        "real": real,
        "predicha": predicha,
        "probabilidad": 0.5,
    })
    explicacion = explicar_error(nb, fila, fragmentos, etiquetas)
    assert explicacion["en_la_real"]["fragmento"] == fragmentos[0]
    assert explicacion["en_la_real"]["parecido"] > explicacion["en_la_predicha"]["parecido"]
    assert (explicacion["real"], explicacion["predicha"]) == (real, predicha)
    assert "palabrainventada" in explicacion["desconocidas"]


def test_con_ngramas_de_caracteres_no_lista_palabras_desconocidas(datos):
    fragmentos, etiquetas = datos
    modelo = crear_nb(analyzer="char_wb", ngramas=(3, 5)).fit(fragmentos, etiquetas)
    fila = pd.Series({
        "fragmento": "palabrainventada aqui", "real": etiquetas[0], "predicha": etiquetas[0],
        "probabilidad": 0.5,
    })
    assert explicar_error(modelo, fila, fragmentos, etiquetas)["desconocidas"] == []
