"""Carga de datos de ejemplo mientras no exista el catálogo real.

data/ejemplo/letras_ejemplo.csv tiene 10 canciones INVENTADAS por el equipo
(no hay letras reales, por derechos de autor), con dos canciones por artista
para poder medir el "acierto de artista".

Los fragmentos se arman con una ventana deslizante de palabras sobre cada
verso. Es una versión provisional: cuando el catálogo real esté listo
(parte de Julio), KNN y las líneas base reciben sus fragmentos con el mismo
formato: listas `fragmentos`, `canciones` y `artistas`.
"""

import csv
from pathlib import Path

RUTA_EJEMPLO = Path(__file__).resolve().parents[2] / "data" / "ejemplo" / "letras_ejemplo.csv"


def etiqueta(cancion: str, artista: str) -> str:
    """Clase del modelo. Se incluye el artista porque dos canciones distintas
    pueden llamarse igual."""
    return f"{cancion} — {artista}"


def separar_etiqueta(etiqueta_: str) -> tuple[str, str]:
    cancion, artista = etiqueta_.split(" — ", 1)
    return cancion, artista


def cargar_letras(ruta: Path = RUTA_EJEMPLO) -> list[dict]:
    with open(ruta, encoding="utf-8", newline="") as archivo:
        return [
            {"cancion": f["cancion"], "artista": f["artista"], "versos": f["letra"].split("|")}
            for f in csv.DictReader(archivo)
        ]


def fragmentar(versos: list[str], palabras: int = 6, paso: int = 2) -> list[str]:
    """Ventanas de `palabras` palabras que avanzan de a `paso` dentro de cada
    verso. Con paso < palabras las ventanas se solapan, como pasa cuando un
    usuario recuerda un pedazo que empieza en cualquier parte del verso."""
    fragmentos = []
    for verso in versos:
        tokens = verso.split()
        if len(tokens) <= palabras:
            fragmentos.append(verso)
            continue
        for inicio in range(0, len(tokens) - palabras + 1, paso):
            fragmentos.append(" ".join(tokens[inicio:inicio + palabras]))
    # Los versos que se repiten (estribillos) generan fragmentos duplicados;
    # se quitan para que no aparezcan a la vez en entrenamiento y prueba.
    return list(dict.fromkeys(fragmentos))


def cargar_fragmentos(ruta: Path = RUTA_EJEMPLO) -> tuple[list[str], list[str], list[str]]:
    """Devuelve (fragmentos, etiquetas, artistas), alineados por posición."""
    fragmentos, etiquetas, artistas = [], [], []
    for cancion in cargar_letras(ruta):
        for fragmento in fragmentar(cancion["versos"]):
            fragmentos.append(fragmento)
            etiquetas.append(etiqueta(cancion["cancion"], cancion["artista"]))
            artistas.append(cancion["artista"])
    return fragmentos, etiquetas, artistas
