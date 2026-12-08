"""Tokenización de fragmentos ya normalizados.

Se tokeniza por palabras (no por caracteres ni sub-palabras) porque luego
los n-gramas y TF-IDF trabajan sobre palabras y pares de palabras.

Casos difíciles del dominio (ver tests/test_tokenizacion.py):
- Contracciones del habla: "pa'l", "to'", "na'" -> la normalización borra el
  apóstrofo, quedan "pal", "to", "na" como un solo token.
- Palabras en inglés mezcladas ("baby", "yeah"): se tokenizan igual; las
  muletillas se quitan después, en el paso de stop words.
- Repeticiones con guion ("sí-sí-sí"): el guion es puntuación, quedan tres
  tokens "sí".
- Texto de dictado por voz sin puntuación: no cambia nada, se separa por
  espacios igual que el texto escrito.
"""

import re

from src.nlp.normalizacion import normalizar

# Una palabra es una secuencia de letras del español. Como el texto ya viene
# normalizado bastaría con split(), pero la regex protege contra texto que
# llegue sin normalizar (no devuelve signos sueltos como tokens).
_PALABRA = re.compile(r"[a-záéíóúüñ]+")


def tokenizar(texto_normalizado: str) -> list[str]:
    return _PALABRA.findall(texto_normalizado)


def normalizar_y_tokenizar(texto: str) -> list[str]:
    """Atajo usado por la API para validar el número de palabras."""
    return tokenizar(normalizar(texto))


def contar_palabras(texto: str) -> int:
    return len(normalizar_y_tokenizar(texto))
