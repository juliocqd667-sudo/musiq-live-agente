import pytest

from src.nlp.normalizacion import normalizar, normalizar_paso_a_paso, quitar_tildes


def test_ejemplo_del_prototipo():
    texto = "Y aunque se apague la nocheee, yo sigo bailando contigo, yeah"
    assert normalizar(texto) == "y aunque se apague la noche yo sigo bailando contigo yeah"


@pytest.mark.parametrize("entrada, esperado", [
    ("HOLA Mundo", "hola mundo"),
    ("mira https://genius.com/letra y www.x.com", "mira y"),
    ("te espero 24 horas", "te espero horas"),
    ("¡Ay, corazón! ¿Por qué?", "ay corazón por qué"),
    ("bailando 💃🔥 contigo", "bailando contigo"),
    ("vamo' pa'l barrio", "vamo pal barrio"),
    ("nocheee!!!", "noche"),
    ("   muchos    espacios  ", "muchos espacios"),
])
def test_pasos_individuales(entrada, esperado):
    assert normalizar(entrada) == esperado


def test_no_colapsa_letras_dobles_del_espanol():
    assert normalizar("llorar en el carro sin leer") == "llorar en el carro sin leer"


def test_conserva_tildes_por_defecto_y_las_quita_si_se_pide():
    assert normalizar("Canción está") == "canción está"
    assert normalizar("Canción está", tildes=False) == "cancion esta"


def test_quitar_tildes_conserva_la_enie():
    assert quitar_tildes("año pingüino corazón") == "año pinguino corazon"


def test_tilde_combinada_se_unifica():
    # "o" + tilde combinada (dos caracteres) debe tratarse igual que "ó".
    assert normalizar("corazón") == "corazón"


def test_texto_vacio():
    assert normalizar("") == ""
    assert normalizar("!!! 123 🎵") == ""


def test_rechaza_tipos_que_no_son_texto():
    with pytest.raises(TypeError):
        normalizar(None)


def test_paso_a_paso_termina_igual_que_normalizar():
    texto = "Y aunque se apague la nocheee, yo sigo bailando contigo"
    pasos = normalizar_paso_a_paso(texto)
    assert [p["paso"] for p in pasos][0] == "minúsculas"
    assert pasos[-1]["texto"] == normalizar(texto)
