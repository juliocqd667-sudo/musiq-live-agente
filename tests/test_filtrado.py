"""Stop words (muletillas o spaCy) y reducción a raíces (stem o lema)."""

import pytest

from src.nlp.filtrado import lista_stopwords, quitar_stopwords, reducir

# Ejemplo de la propuesta: «yo», «aquí» y «para» forman parte de la frase.
FRASE = ["yo", "sigo", "aquí", "para", "verte", "yeah"]


def test_muletillas_conserva_las_palabras_de_la_frase():
    assert quitar_stopwords(FRASE, "muletillas") == ["yo", "sigo", "aquí", "para", "verte"]


def test_spacy_quita_tambien_las_palabras_funcionales():
    assert quitar_stopwords(FRASE, "spacy") == ["sigo", "verte"]


def test_spacy_incluye_las_muletillas():
    assert lista_stopwords("muletillas") <= lista_stopwords("spacy")


def test_spacy_reconoce_palabras_con_tilde():
    # Por eso el filtro va antes de quitar las tildes.
    assert quitar_stopwords(["aquí", "así"], "spacy") == []


@pytest.mark.parametrize("modo", ["muletillas", "spacy"])
def test_usa_las_muletillas_que_recibe(modo):
    assert quitar_stopwords(["amor", "uy"], modo, frozenset({"uy"})) == ["amor"]


def test_modo_desconocido_falla():
    with pytest.raises(ValueError):
        quitar_stopwords(["hola"], "otro")


def test_stem_corta_con_snowball():
    assert reducir(["bailando", "canciones"], "stem") == ["bail", "cancion"]


def test_lema_lleva_a_la_forma_de_diccionario():
    assert reducir(["sigo", "bailando", "canciones"], "lema") == ["seguir", "bailar", "canción"]


@pytest.mark.parametrize("modo", ["lema", "stem"])
def test_reducir_sin_tokens(modo):
    assert reducir([], modo) == []
