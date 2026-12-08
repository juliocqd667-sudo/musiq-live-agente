"""Normalización de fragmentos de letras de canciones.

Cada paso es una función pequeña para poder mostrar el "antes / después"
en la vista Analizar del frontend. `normalizar` los aplica en orden y es la
única función que deben usar el entrenamiento y la API, así el texto se
procesa exactamente igual en los dos lados.

Decisiones (justificación para el informe):
- Minúsculas: "Noche" y "noche" son la misma palabra para el modelo.
- URLs y emojis: no son parte de la letra; aparecen cuando el usuario pega
  texto de redes sociales.
- Números: se eliminan. En las letras casi siempre son marcas ("x2") o
  cifras que se escriben de muchas formas ("24" / "veinticuatro").
- Puntuación: se elimina; en un fragmento cantado o dictado por voz no
  existe, así que el modelo no debe depender de ella.
- Letras alargadas: "nocheee" -> "noche". Se colapsan 3 o más letras
  iguales seguidas a una sola. No se tocan las dobles ("llorar", "carro",
  "leer") porque en español son legítimas.
- Tildes: se conservan por defecto porque la lematización (spaCy) las
  necesita para reconocer la palabra ("canción", "está"). Se quitan al
  final del pipeline con `quitar_tildes`. La "ñ" se conserva siempre:
  "año" y "ano" son palabras distintas.
"""

import re
import unicodedata

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_NUMEROS = re.compile(r"\d+")
# Todo lo que no sea letra (incluidas las acentuadas y la ñ) o espacio:
# elimina puntuación, emojis y símbolos en un solo paso.
_NO_LETRAS = re.compile(r"[^a-záéíóúüñ\s]")
_ALARGADAS = re.compile(r"([a-záéíóúüñ])\1{2,}")
_ESPACIOS = re.compile(r"\s+")


def a_minusculas(texto: str) -> str:
    return texto.lower()


def quitar_urls(texto: str) -> str:
    return _URL.sub(" ", texto)


def quitar_numeros(texto: str) -> str:
    return _NUMEROS.sub(" ", texto)


def quitar_puntuacion_y_emojis(texto: str) -> str:
    # El apóstrofo se borra sin dejar espacio: "pa'l" -> "pal", "to'" -> "to".
    texto = texto.replace("'", "").replace("’", "")
    return _NO_LETRAS.sub(" ", texto)


def colapsar_alargadas(texto: str) -> str:
    return _ALARGADAS.sub(r"\1", texto)


def colapsar_espacios(texto: str) -> str:
    return _ESPACIOS.sub(" ", texto).strip()


def quitar_tildes(texto: str) -> str:
    """Quita tildes y diéresis pero conserva la ñ."""
    texto = texto.replace("ñ", "\0")
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )
    return sin_tildes.replace("\0", "ñ")


# Orden importante: las URLs se quitan antes que la puntuación (si no,
# "https://..." dejaría basura como "https www"), y los alargados después de
# la puntuación para que "nocheee!!!" quede como "noche".
PASOS = [
    ("minúsculas", a_minusculas),
    ("urls", quitar_urls),
    ("números", quitar_numeros),
    ("puntuación y emojis", quitar_puntuacion_y_emojis),
    ("letras alargadas", colapsar_alargadas),
    ("espacios", colapsar_espacios),
]


def normalizar(texto: str, tildes: bool = True) -> str:
    """Aplica todos los pasos de normalización.

    Con `tildes=False` también quita las tildes (para el final del pipeline).
    """
    if not isinstance(texto, str):
        raise TypeError("El texto debe ser una cadena")
    # NFC une caracteres que vienen separados ("a" + tilde combinada) en uno
    # solo, como pasa con texto copiado de algunas páginas o del dictado.
    texto = unicodedata.normalize("NFC", texto)
    for _, paso in PASOS:
        texto = paso(texto)
    if not tildes:
        texto = quitar_tildes(texto)
    return texto


def normalizar_paso_a_paso(texto: str) -> list[dict]:
    """Devuelve el resultado de cada paso, para la vista Analizar."""
    texto = unicodedata.normalize("NFC", texto)
    resultado = []
    for nombre, paso in PASOS:
        texto = paso(texto)
        resultado.append({"paso": nombre, "texto": texto})
    return resultado
