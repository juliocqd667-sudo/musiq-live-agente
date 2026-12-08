import numpy as np
import pytest

from src.models.lineas_base import BusquedaLiteral, siempre_la_misma_cancion, top_k

FRAGMENTOS = [
    "las luces del puerto me hablan de ti",
    "un faro de papel se moja en el mar",
    "guardé tu risa en una caja azul",
    "la escondí debajo de mi cama",
    "camino descalzo por la avenida",
]
ETIQUETAS = ["Faro", "Faro", "Caja", "Caja", "Calle"]


@pytest.fixture
def literal():
    return BusquedaLiteral().fit(FRAGMENTOS, ETIQUETAS)


def test_literal_elige_la_cancion_con_mas_palabras_en_comun(literal):
    assert literal.predict(["tu risa en una caja"])[0] == "Caja"
    assert literal.predict(["Las LUCES del puerto!!"])[0] == "Faro"


def test_literal_probabilidades_suman_uno(literal):
    fila = literal.predict_proba(["el mar y la avenida"])[0]
    assert fila.sum() == pytest.approx(1.0)
    assert (fila >= 0).all()


def test_literal_sin_palabras_en_comun_es_uniforme(literal):
    fila = literal.predict_proba(["xyz qwerty"])[0]
    assert np.allclose(fila, 1 / 3)


def test_siempre_la_misma_cancion_predice_la_mas_frecuente():
    modelo = siempre_la_misma_cancion().fit(FRAGMENTOS, ETIQUETAS)
    # Faro y Caja tienen 2 fragmentos; ante empate sklearn elige la primera en orden alfabético.
    assert set(modelo.predict(["cualquier cosa", "otra cosa"])) == {"Caja"}
    # Su top-k ordena por frecuencia: la que tiene 1 fragmento queda última.
    assert [c for c, _ in top_k(modelo, ["x"], k=3)[0]] == ["Caja", "Faro", "Calle"]


def test_top_k_no_pide_mas_de_las_que_hay(literal):
    assert len(top_k(literal, ["risa"], k=10)[0]) == 3
