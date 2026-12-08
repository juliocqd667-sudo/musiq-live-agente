"""Ruido simulado para la prueba con errores: quitar palabras, tildes y cambiar letras."""

import random

import pytest

from src.config import cargar_params
from src.data.ruido import (
    CONFUSIONES,
    agregar_ruido,
    cambiar_letras,
    con_ruido,
    quitar_palabras,
)

VERSO = "guardé tu risa en una caja azul y la escondí debajo de la cuna"
SIN_RUIDO = {"quitar_palabras": 0, "borrar_tildes": False, "cambiar_letras": 0}


@pytest.fixture
def azar():
    return random.Random(42)


def test_quitar_palabras_quita_la_proporcion_y_conserva_el_orden(azar):
    originales = "uno dos tres cuatro cinco seis siete ocho".split()
    resultado = quitar_palabras(" ".join(originales), 0.25, azar).split()
    assert len(resultado) == 6
    posiciones = [originales.index(palabra) for palabra in resultado]
    assert posiciones == sorted(posiciones)


def test_quitar_palabras_deja_el_minimo_que_acepta_la_api(azar):
    assert len(quitar_palabras(VERSO, 1.0, azar, minimo_palabras=3).split()) == 3
    corto = "muy pocas palabras"
    assert quitar_palabras(corto, 0.9, azar, minimo_palabras=3) == corto


def test_quitar_palabras_con_fragmentos_de_varias_lineas(azar):
    assert len(quitar_palabras("uno dos\ntres cuatro", 0.25, azar).split()) == 3


def test_cambiar_letras_usa_las_que_suenan_parecido(azar):
    resultado = cambiar_letras(VERSO, 0.5, azar)
    assert resultado != VERSO
    assert len(resultado) == len(VERSO)
    for original, nueva in zip(VERSO, resultado, strict=True):
        assert nueva == original or nueva == CONFUSIONES[original]


def test_cambiar_letras_respeta_las_mayusculas(azar):
    assert cambiar_letras("Bala", 1.0, azar) == "Vala"


def test_cambiar_letras_sin_letras_para_cambiar(azar):
    assert cambiar_letras("mar", 1.0, azar) == "mar"


def test_sin_ruido_el_fragmento_queda_igual(azar):
    assert agregar_ruido(VERSO, SIN_RUIDO, azar) == VERSO


def test_borrar_tildes_conserva_la_enie(azar):
    ruido = {**SIN_RUIDO, "borrar_tildes": True}
    assert agregar_ruido("guardé el año aquí", ruido, azar) == "guarde el año aqui"


def test_con_ruido_da_siempre_lo_mismo_para_la_misma_semilla():
    params = cargar_params()
    fragmentos = [VERSO, "el tren de medianoche no se detiene"]
    assert con_ruido(fragmentos, params) == con_ruido(fragmentos, params)
    assert con_ruido(fragmentos, params) != fragmentos


def test_otra_semilla_estropea_distinto():
    params = cargar_params()
    semilla = params["datos"]["semilla"]
    assert con_ruido([VERSO] * 3, params) == con_ruido([VERSO] * 3, params, semilla=semilla)
    assert con_ruido([VERSO] * 3, params) != con_ruido([VERSO] * 3, params, semilla=semilla + 1)


def test_con_ruido_usa_las_cantidades_que_se_le_piden():
    params = cargar_params()
    assert con_ruido([VERSO], params, ruido=SIN_RUIDO) == [VERSO]


def test_el_fragmento_con_ruido_sigue_siendo_valido_para_la_api():
    params = cargar_params()
    minimo = params["api"]["min_palabras"]
    assert all(len(f.split()) >= minimo for f in con_ruido(["una frase corta", VERSO], params))
