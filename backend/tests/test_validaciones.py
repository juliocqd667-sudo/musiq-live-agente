"""Reglas del fragmento y del archivo."""

import pytest

from backend.app.validaciones import error_del_archivo, error_del_texto, leer_fragmentos


@pytest.mark.parametrize(("texto", "mensaje"), [
    ("", "El texto está vacío"),
    ("   ", "El texto está vacío"),
    ("te quiero", "Escribe al menos 3 palabras"),
    ("🔥 🔥 🔥", "Escribe al menos 3 palabras"),
    ("a " * 600, "El texto supera los 1000 caracteres"),
])
def test_textos_invalidos(texto, mensaje):
    assert error_del_texto(texto) == mensaje


def test_texto_valido():
    assert error_del_texto("y sigo bailando contigo") is None


@pytest.mark.parametrize("nombre", ["frases.pdf", "frases", "frases.csv.exe"])
def test_extension_invalida(nombre):
    assert error_del_archivo(nombre) == "El archivo debe ser .csv o .txt"


def test_txt_salta_lineas_vacias_y_conserva_el_numero_de_fila():
    assert leer_fragmentos("a.txt", b"uno dos tres\n\ncuatro cinco seis\n") == [
        (1, "uno dos tres"), (3, "cuatro cinco seis")
    ]


@pytest.mark.parametrize(("nombre", "contenido", "mensaje"), [
    ("a.txt", "canción".encode("latin-1"), "El archivo debe estar en UTF-8"),
    ("a.txt", b"\n\n", "El archivo no tiene fragmentos"),
    ("a.csv", b"frase\nhola\n", "El .csv necesita una columna «texto»"),
    ("a.txt", b"una linea\n" * 501, "El archivo supera las 500 filas"),
    ("a.csv", b"texto\n" + b"x" * 200_000 + b"\n", "El .csv no tiene un formato válido"),
    ("a.txt", b"x" * (1024 * 1024 + 1), "El archivo supera los 1024 KB"),
])
def test_archivos_invalidos(nombre, contenido, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        leer_fragmentos(nombre, contenido)
