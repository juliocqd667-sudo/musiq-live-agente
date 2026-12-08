"""Comparar nombres y buscar datos en lo que escribió el usuario.

El catálogo tiene nombres que perdieron las tildes al descargarse («Sebastin Yatra»), y las API
escriben los nombres a su manera: se comparan sin tildes, mayúsculas ni signos, y con un margen
pequeño para esas letras perdidas.
"""

import re
import unicodedata
from difflib import SequenceMatcher

PARECIDO_MINIMO = 0.85


def normalizar_nombre(texto: str) -> str:
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    sin_parentesis = re.sub(r"\(.*?\)", " ", sin_tildes)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", sin_parentesis.lower()).split())


def mismo_nombre(a: str, b: str) -> bool:
    a, b = normalizar_nombre(a), normalizar_nombre(b)
    if not a or not b:
        return False
    return a == b or SequenceMatcher(None, a, b).ratio() >= PARECIDO_MINIMO


def contiene_nombre(texto: str, nombre: str) -> bool:
    """¿El texto menciona el nombre? (sin tildes, palabra completa)."""
    nombre = normalizar_nombre(nombre)
    return bool(nombre) and f" {nombre} " in f" {normalizar_nombre(texto)} "


_NUMERO = re.compile(r"(\d{1,3}(?:[.,\s]\d{3})+|\d+(?:[.,]\d+)?)\s*(mil\b|k\b)?", re.IGNORECASE)


def numeros_en(texto: str) -> list[float]:
    """Montos escritos por el usuario: «3000», «3.000», «3 000», «2,5 mil», «4k»."""
    valores = []
    for cifra, multiplicador in _NUMERO.findall(texto):
        if re.fullmatch(r"\d{1,3}(?:[.,\s]\d{3})+", cifra):
            valor = float(re.sub(r"[.,\s]", "", cifra))
        else:
            valor = float(cifra.replace(",", "."))
        valores.append(valor * 1000 if multiplicador else valor)
    return valores
