"""Ruido simulado: los errores de quien escribe o dicta un fragmento de memoria.

Alimenta la prueba con errores. En la aplicación nadie escribe la letra exacta, así que el
modelo también se mide con fragmentos que no vio y que además vienen estropeados.

Tres errores, con sus cantidades en la sección `ruido` de params.yaml:
- quitar_palabras: se recuerda el verso a medias.
- borrar_tildes: casi nadie las escribe.
- cambiar_letras: faltas de ortografía y errores de la transcripción por voz, con letras
  que en español suenan parecido («corazón» → «corasón»).

El azar sale de un generador con semilla: la prueba estropea siempre igual los mismos
fragmentos, así dos entrenamientos se pueden comparar.
"""

import random

from src.nlp.normalizacion import quitar_tildes

# Letras que en español suenan igual o parecido.
CONFUSIONES = {
    "b": "v", "v": "b", "c": "s", "s": "z", "z": "s", "g": "j", "j": "g", "y": "i", "i": "y",
}


def quitar_palabras(
    texto: str, proporcion: float, azar: random.Random, minimo_palabras: int = 3
) -> str:
    """Quita esa proporción de las palabras, pero deja el mínimo que acepta la API."""
    palabras = texto.split()
    cuantas = min(round(len(palabras) * proporcion), max(len(palabras) - minimo_palabras, 0))
    quitadas = set(azar.sample(range(len(palabras)), cuantas))
    return " ".join(p for i, p in enumerate(palabras) if i not in quitadas)


def cambiar_letras(texto: str, proporcion: float, azar: random.Random) -> str:
    """Cambia esa proporción de las letras que suenan parecido a otra."""
    letras = list(texto)
    posibles = [i for i, letra in enumerate(letras) if letra.lower() in CONFUSIONES]
    for i in azar.sample(posibles, round(len(posibles) * proporcion)):
        nueva = CONFUSIONES[letras[i].lower()]
        letras[i] = nueva.upper() if letras[i].isupper() else nueva
    return "".join(letras)


def agregar_ruido(
    texto: str, ruido: dict, azar: random.Random, minimo_palabras: int = 3
) -> str:
    """Los tres errores sobre un fragmento, con las cantidades de `ruido`."""
    texto = quitar_palabras(texto, ruido["quitar_palabras"], azar, minimo_palabras)
    if ruido["borrar_tildes"]:
        texto = quitar_tildes(texto)
    return cambiar_letras(texto, ruido["cambiar_letras"], azar)


def con_ruido(
    fragmentos: list[str], params: dict, ruido: dict | None = None, semilla: int | None = None
) -> list[str]:
    """Los fragmentos con errores, siempre iguales para la misma semilla.

    Sin `ruido` ni `semilla` usa las cantidades y la semilla de params.yaml.
    """
    azar = random.Random(params["datos"]["semilla"] if semilla is None else semilla)
    ruido = ruido or params["ruido"]
    minimo = params["api"]["min_palabras"]
    return [agregar_ruido(fragmento, ruido, azar, minimo) for fragmento in fragmentos]
