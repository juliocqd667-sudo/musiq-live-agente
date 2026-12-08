"""Construcción del catálogo de canciones en español y sus fragmentos de 2 líneas.

Lee el dataset crudo de Genius (`data/raw/song_lyrics.csv`), filtra las canciones en
español, limpia las marcas editoriales de Genius (`src/nlp/limpieza.py`), corta cada
letra en fragmentos de `lineas_por_fragmento` líneas, descarta las canciones con menos
de `min_fragmentos` fragmentos válidos, selecciona las `catalogo` canciones más vistas
y divide cada canción 80 / 20 en entrenamiento y prueba (`data/processed/fragmentos.csv`).
Las canciones de la demostración (`canciones_demo`) entran siempre, antes que las demás.
De los remixes y versiones con casi la misma letra solo queda la primera.

Uso desde la raíz del proyecto:
    python -m src.data.fragmentos
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import RAIZ, cargar_params
from src.data.descarga import (
    ARCHIVO_CRUDO,
    comparable,
    descargar_canciones_demo,
    descargar_dataset,
)
from src.nlp.limpieza import limpiar_marcas
from src.nlp.tokenizacion import contar_palabras
from src.pipeline import dividir_por_cancion

CATALOGO_PATH = RAIZ / "data" / "processed" / "catalogo.csv"
FRAGMENTOS_PATH = RAIZ / "data" / "processed" / "fragmentos.csv"

# Las de la demostración entran aunque tengan pocos: 5 para que la validación cruzada no pierda
# particiones y 1 para probar.
_MIN_FRAGMENTOS_DEMO = 6
# Con más versos repetidos es otra versión de una canción que ya está: ningún modelo las separa.
_MAX_VERSOS_REPETIDOS = 0.2

# Descarta traducciones, listas de canciones o textos que no son letras reales en Genius.
_TITULO_DESCARTADO = (
    "traducción",
    "traducciones",
    "translation",
    "tracklist",
    "lista de canciones",
    "discografía",
)

log = logging.getLogger(__name__)


def es_cancion_valida(titulo: str, artista: str) -> bool:
    """Filtra entradas que en Genius son traducciones o listas y no canciones."""
    if not isinstance(titulo, str) or not isinstance(artista, str):
        return False
    titulo_limpio, artista_limpio = titulo.strip(), artista.strip()
    if not titulo_limpio or not artista_limpio:
        return False
    minuscula = f"{titulo_limpio} {artista_limpio}".lower()
    return not any(palabra in minuscula for palabra in _TITULO_DESCARTADO)


def extraer_fragmentos_de_letra(
    letra: str,
    lineas_por_fragmento: int = 2,
    min_palabras: int = 3,
    max_caracteres: int = 1000,
) -> list[str]:
    """Limpia las marcas de Genius y agrupa los versos en fragmentos de N líneas sin duplicados.

    Se eliminan los fragmentos duplicados dentro de la misma canción (por ejemplo, el
    estribillo repetido) para que el mismo fragmento nunca caiga a la vez en `train`
    y en `test` (fuga de datos).
    """
    limpia = limpiar_marcas(letra)
    versos = [linea.strip() for linea in limpia.splitlines() if contar_palabras(linea) >= 1]
    if len(versos) < lineas_por_fragmento:
        return []

    vistos: set[str] = set()
    unicos: list[str] = []
    for i in range(0, len(versos) - lineas_por_fragmento + 1, lineas_por_fragmento):
        bloque = "\n".join(versos[i : i + lineas_por_fragmento])
        if contar_palabras(bloque) >= min_palabras and len(bloque) <= max_caracteres:
            clave = comparable(bloque)
            if clave and clave not in vistos:
                vistos.add(clave)
                unicos.append(bloque)
    return unicos


def _leer_candidatas_espanol(
    ruta_cruda: Path,
    limite_candidatas: int = 5000,
    tamano_lote: int = 50_000,
    anio_min: int | None = None,
) -> pd.DataFrame:
    """Lee `song_lyrics.csv` por lotes y conserva las canciones en español más vistas."""
    columnas = ["title", "artist", "views", "lyrics", "language"]
    mejores: list[pd.DataFrame] = []

    for lote in pd.read_csv(
        ruta_cruda,
        usecols=lambda c: c in (*columnas, "year", "tag"),
        chunksize=tamano_lote,
        low_memory=False,
    ):
        if "language" in lote.columns:
            lote = lote[lote["language"] == "es"]
        if "tag" in lote.columns:
            lote = lote[lote["tag"].fillna("").str.lower() != "misc"]
        lote = lote.dropna(subset=["title", "artist", "lyrics"])
        if lote.empty:
            continue
        if anio_min is not None and "year" in lote.columns:
            anios = pd.to_numeric(lote["year"], errors="coerce")
            modernas = lote[(anios >= anio_min) & (anios <= 2026)]
            if not modernas.empty:
                lote = modernas
        lote["views"] = pd.to_numeric(lote.get("views", 0), errors="coerce").fillna(0)
        mejores.append(lote)
        if len(mejores) >= 10:
            acumulado = pd.concat(mejores, ignore_index=True)
            acumulado = acumulado.sort_values("views", ascending=False).head(limite_candidatas)
            mejores = [acumulado]

    if not mejores:
        return pd.DataFrame(columns=columnas)
    total = pd.concat(mejores, ignore_index=True)
    return total.sort_values("views", ascending=False).head(limite_candidatas)


def construir_dataset(
    ruta_cruda: str | Path | None = ARCHIVO_CRUDO,
    params: dict | None = None,
    ruta_salida: str | Path | None = None,
    ruta_catalogo: str | Path | None = None,
    ruta_demo: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera el catálogo de `datos.catalogo` canciones y `data/processed/fragmentos.csv`.

    Devuelve `(tabla_fragmentos, tabla_catalogo)`.
    """
    params = params or cargar_params()
    cfg_datos = params["datos"]
    cfg_api = params["api"]
    meta_catalogo = int(cfg_datos["catalogo"])
    lineas_por_frag = int(cfg_datos["lineas_por_fragmento"])
    min_fragmentos = int(cfg_datos["min_fragmentos"])
    min_palabras = int(cfg_api["min_palabras"])
    max_caracteres = int(cfg_api["max_caracteres"])

    partes = []
    if ruta_demo is not None:
        demo = pd.read_csv(ruta_demo).rename(
            columns={"titulo": "title", "artista": "artist", "letra": "lyrics"}
        )
        partes.append(demo.assign(views=0, minimo=_MIN_FRAGMENTOS_DEMO))
    if ruta_cruda is not None:
        genius = _leer_candidatas_espanol(
            Path(ruta_cruda), limite_candidatas=max(meta_catalogo * 6, 1000)
        )
        partes.append(genius.assign(minimo=min_fragmentos))
    candidatas = pd.concat(partes, ignore_index=True)

    filas_fragmentos: list[dict] = []
    filas_catalogo: list[dict] = []
    vistas_clases: set[tuple[str, str]] = set()
    versos_vistos: set[str] = set()

    for fila in candidatas.itertuples(index=False):
        titulo = str(getattr(fila, "title", "")).strip()
        artista = str(getattr(fila, "artist", "")).strip()
        letra = str(getattr(fila, "lyrics", ""))
        vistas = int(getattr(fila, "views", 0) or 0)
        anio = getattr(fila, "year", None)

        clave = (titulo.lower(), artista.lower())
        if clave in vistas_clases or not es_cancion_valida(titulo, artista):
            continue

        fragmentos = extraer_fragmentos_de_letra(
            letra,
            lineas_por_fragmento=lineas_por_frag,
            min_palabras=min_palabras,
            max_caracteres=max_caracteres,
        )
        versos = {comparable(verso) for f in fragmentos for verso in f.splitlines()}
        if (
            len(fragmentos) < fila.minimo
            or len(versos & versos_vistos) > _MAX_VERSOS_REPETIDOS * len(versos)
        ):
            if fila.minimo == _MIN_FRAGMENTOS_DEMO:
                log.warning(
                    "%s — %s no entra: tiene pocos fragmentos o repite otra canción",
                    titulo,
                    artista,
                )
            continue
        versos_vistos |= versos

        vistas_clases.add(clave)
        filas_catalogo.append({
            "titulo": titulo,
            "artista": artista,
            "vistas": vistas,
            "anio": int(anio) if pd.notna(anio) else None,
            "fragmentos": len(fragmentos),
        })
        for fragmento in fragmentos:
            filas_fragmentos.append({
                "titulo": titulo,
                "artista": artista,
                "fragmento": fragmento,
            })

        if len(filas_catalogo) >= meta_catalogo:
            break

    df_fragmentos = pd.DataFrame(
        filas_fragmentos, columns=["titulo", "artista", "fragmento"]
    )
    if not df_fragmentos.empty:
        df_fragmentos["particion"] = dividir_por_cancion(df_fragmentos, params)
    else:
        df_fragmentos["particion"] = pd.Series(dtype="str")

    df_catalogo = pd.DataFrame(
        filas_catalogo, columns=["titulo", "artista", "vistas", "anio", "fragmentos"]
    )

    destino_frag = Path(ruta_salida or (RAIZ / params["entrenamiento"]["datos"]))
    destino_frag.parent.mkdir(parents=True, exist_ok=True)
    df_fragmentos.to_csv(destino_frag, index=False, encoding="utf-8")

    destino_cat = Path(ruta_catalogo or CATALOGO_PATH)
    destino_cat.parent.mkdir(parents=True, exist_ok=True)
    df_catalogo.to_csv(destino_cat, index=False, encoding="utf-8")

    log.info(
        "Catálogo armado: %d canciones y %d fragmentos en %s",
        len(df_catalogo),
        len(df_fragmentos),
        destino_frag,
    )
    return df_fragmentos, df_catalogo


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Arma el catálogo de 500 canciones en español y sus fragmentos."
    )
    parser.add_argument(
        "--crudo",
        default=str(ARCHIVO_CRUDO),
        help="Ruta al CSV crudo de Genius (si no existe, intenta descargarlo de Kaggle)",
    )
    parser.add_argument("--kaggle-json", help="Ruta opcional a kaggle.json")
    parser.add_argument(
        "--solo-demo",
        action="store_true",
        help="Arma el catálogo solo con las canciones de la demostración, sin el dataset de Genius",
    )
    args = parser.parse_args(argumentos)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = cargar_params()
    ruta_demo = descargar_canciones_demo(params["canciones_demo"])
    ruta_cruda = None if args.solo_demo else Path(args.crudo)
    if ruta_cruda is not None and not ruta_cruda.exists():
        descargar_dataset(destino=ruta_cruda, ruta_kaggle_json=args.kaggle_json)
    construir_dataset(ruta_cruda=ruta_cruda, params=params, ruta_demo=ruta_demo)


if __name__ == "__main__":
    main()

