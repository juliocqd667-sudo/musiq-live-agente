"""Limpieza de marcas editoriales de Genius y anotaciones de estructura en letras.

Las letras descargadas de Genius (dataset de Kaggle) y los fragmentos pegados por
usuarios desde sitios de letras contienen etiquetas que no forman parte de lo que
se canta:
- Secciones entre corchetes: `[Coro]`, `[Verso 1: Artista]`, `[Intro]`, `[Puente]`,
  `[Letra de "..."]`, `[Estribillo]`, `[Outro]`, `[Instrumental]`.
- Indicadores de repetición: `(x2)`, `(x3)`, `(×2)`, `(2x)`, `x2`, `(bis)`,
  `(repite)`, `(coro)`. Deben eliminarse antes de `normalizar()` porque si no
  `quitar_numeros()` convierte `(x2)` en una `"x"` suelta que queda como token.
- Basura editorial de las páginas de Genius: encabezados `123 Contributors`,
  `Translations...`, `... Lyrics`, anuncios `You might also like` y el cierre
  `Embed` / `12Embed` pegado a la última palabra.
"""

import re

_CORCHETES = re.compile(r"\[[^\]]*\]")
_LLAVES = re.compile(r"\{[^}]*\}")
_REPETICION_PARENTESIS = re.compile(
    r"\(\s*(?:[x×]\s*\d+|\d+\s*[x×]|bis|coro|estribillo|repite(?:\s+\d+\s*veces)?)\s*\)",
    re.IGNORECASE,
)
_REPETICION_SUELTA = re.compile(r"\b(?:[x×]\d+|\d+[x×])\b", re.IGNORECASE)
_CABECERA_GENIUS = re.compile(
    r"^\s*(?:\d+\s*Contributors.*?Lyrics|"
    r"Translations.*?\n|"
    r"[^\n]*?\bLyrics\s*\n)",
    re.IGNORECASE | re.DOTALL,
)
_PUBLICIDAD_GENIUS = re.compile(
    r"(?:You might also like|See [^\n]+ LiveGet tickets as low as \$\d+)",
    re.IGNORECASE,
)
_CIERRE_EMBED = re.compile(r"\d*Embed\s*$", re.IGNORECASE)
_ESPACIOS_LINEA = re.compile(r"[ \t]+")


def limpiar_marcas(texto: str) -> str:
    """Quita las marcas de estructura, repetición y metadatos de Genius."""
    if not isinstance(texto, str):
        raise TypeError("El texto debe ser una cadena")
    texto = _CABECERA_GENIUS.sub("", texto)
    texto = _PUBLICIDAD_GENIUS.sub(" ", texto)
    texto = _CIERRE_EMBED.sub("", texto)
    texto = _CORCHETES.sub(" ", texto)
    texto = _LLAVES.sub(" ", texto)
    texto = _REPETICION_PARENTESIS.sub(" ", texto)
    texto = _REPETICION_SUELTA.sub(" ", texto)
    lineas = [_ESPACIOS_LINEA.sub(" ", linea).strip() for linea in texto.splitlines()]
    return "\n".join(lineas).strip()

