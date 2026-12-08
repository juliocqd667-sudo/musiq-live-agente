from src.nlp.tokenizacion import contar_palabras, normalizar_y_tokenizar, tokenizar


def test_tokeniza_texto_normalizado():
    assert tokenizar("yo sigo bailando contigo") == ["yo", "sigo", "bailando", "contigo"]


def test_contracciones_quedan_como_un_token():
    assert normalizar_y_tokenizar("Vamo' pa'l barrio, to' el mundo") == [
        "vamo", "pal", "barrio", "to", "el", "mundo",
    ]


def test_repeticiones_con_guion():
    assert normalizar_y_tokenizar("sí-sí-sí") == ["sí", "sí", "sí"]


def test_mezcla_con_ingles():
    assert normalizar_y_tokenizar("Baby, yeah, te quiero") == ["baby", "yeah", "te", "quiero"]


def test_dictado_por_voz_sin_puntuacion():
    escrito = "Y aunque se apague la noche, yo sigo bailando."
    dictado = "y aunque se apague la noche yo sigo bailando"
    assert normalizar_y_tokenizar(escrito) == normalizar_y_tokenizar(dictado)


def test_no_devuelve_signos_sueltos_si_el_texto_no_esta_normalizado():
    assert tokenizar("hola , mundo !") == ["hola", "mundo"]


def test_contar_palabras():
    assert contar_palabras("te quiero") == 2
    assert contar_palabras("🎵 !!! 123") == 0
