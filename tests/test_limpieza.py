"""Pruebas de limpieza de marcas de Genius y anotaciones de estructura."""

import pytest

from src.nlp.limpieza import limpiar_marcas
from src.nlp.normalizacion import normalizar
from src.nlp.tokenizacion import tokenizar


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("[Coro] Guardé tu risa en una caja azul", "Guardé tu risa en una caja azul"),
        ("[Verso 1: Bad Bunny & Jhay Cortez] Bailando sola", "Bailando sola"),
        ("Y sigo bailando contigo (x2)", "Y sigo bailando contigo"),
        ("Fuego lento (×3) en el corazón (2x)", "Fuego lento en el corazón"),
        ("Fuego lento x2 en el corazón", "Fuego lento en el corazón"),
        ("Canta conmigo (bis) toda la noche (repite)", "Canta conmigo toda la noche"),
        ("{Intro} Luz de domingo [Outro]", "Luz de domingo"),
        ("15 ContributorsCanción Lyrics\n[Intro]\nGuardé tu risa12Embed", "Guardé tu risa"),
        ("Primera líneaYou might also likeSegunda líneaEmbed", "Primera línea Segunda línea"),
    ],
)
def test_limpiar_marcas_quita_etiquetas_y_basura_de_genius(entrada, esperado):
    assert limpiar_marcas(entrada) == esperado


def test_limpiar_marcas_conserva_saltos_de_linea_entre_versos():
    letra = (
        "[Verso 1]\nPrimera línea del verso\nSegunda línea del verso (x2)\n[Coro]\nTercera línea"
    )
    assert limpiar_marcas(letra) == (
        "Primera línea del verso\nSegunda línea del verso\n\nTercera línea"
    )


def test_limpiar_marcas_evita_token_x_suelto_al_normalizar():
    limpio = limpiar_marcas("[Coro] Bailando contigo (x2) x3")
    tokens = tokenizar(normalizar(limpio))
    assert tokens == ["bailando", "contigo"]


def test_limpiar_marcas_no_altera_palabras_con_x():
    texto = "extraño tu xilófono y el taxi xyz"
    assert limpiar_marcas(texto) == texto


def test_limpiar_marcas_rechaza_no_cadenas():
    with pytest.raises(TypeError):
        limpiar_marcas(None)

