"""Descarga del dataset de letras de Genius desde Kaggle (con respaldo en HuggingFace).

Dataset público:
    carlosgdcj/genius-song-lyrics-with-language-information

Si existen credenciales de Kaggle en `~/.kaggle/kaggle.json` (o `KAGGLE_USERNAME` y
`KAGGLE_KEY`), descarga el archivo completo desde Kaggle. Si no hay `kaggle.json`
disponible, baja las canciones en español más vistas del espejo público del mismo dataset
de Genius en HuggingFace (`Dr3dre/Genius-song-lyrics-cleaned`) para que el flujo de un
solo comando funcione en cualquier máquina sin configuración manual. Sus archivos parquet
se leen por partes: de los 9 GB solo se baja lo que hace falta.

Las canciones de la demostración (`canciones_demo` en params.yaml) se buscan una por
una en LRCLIB (lrclib.net), una base abierta de letras, y se guardan en
`data/raw/canciones_demo.csv`.

Uso desde la raíz del proyecto:
    python -m src.data.descarga
"""

import argparse
import http.client
import io
import json
import logging
import os
import re
import shutil
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.config import RAIZ
from src.nlp.normalizacion import quitar_tildes

DATASET_KAGGLE = "carlosgdcj/genius-song-lyrics-with-language-information"
DATASET_HF_MIRROR = "Dr3dre/Genius-song-lyrics-cleaned"
URL_PARQUET_HF = f"https://huggingface.co/api/datasets/{DATASET_HF_MIRROR}/parquet/default/train"
ARCHIVO_CRUDO = RAIZ / "data" / "raw" / "song_lyrics.csv"
ARCHIVO_DEMO = RAIZ / "data" / "raw" / "canciones_demo.csv"
RUTA_KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
URL_LRCLIB = "https://lrclib.net/api/search"

# LRCLIB limita los pedidos seguidos (429 y 503): se reintenta con estas esperas.
_ESPERAS_LRCLIB = (0, 3, 10, 30, 60)
# HuggingFace a veces corta los pedidos: reintentar sin esperar solo lo empeora.
_ESPERAS_HF = (0, 10, 30)
_HILOS_HF = 32  # uno por archivo: casi todo el tiempo se va en esperar cada respuesta
# Las columnas cortas de un parquet están seguidas: con un pedido de este tamaño caen juntas.
_BYTES_POR_PEDIDO = 64 * 1024
_COLUMNAS_HF = [
    "title",
    "tag",
    "artist",
    "year",
    "views",
    "features",
    "lyrics",
    "id",
    "language_cld3",
    "language_ft",
    "language",
]

log = logging.getLogger(__name__)


class _ParquetRemoto(io.RawIOBase):
    """Un parquet en internet leído por partes: solo se bajan los bytes de las columnas pedidas."""

    def __init__(self, url: str):
        # La dirección final, tras las redirecciones, es la que acepta pedidos por partes.
        self.url, self.tamano = _pedir_hf(
            urllib.request.Request(url, method="HEAD"),
            lambda respuesta: (respuesta.geturl(), int(respuesta.headers["Content-Length"])),
        )
        self.posicion = 0
        self.bloque, self.inicio_bloque = b"", 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.posicion

    def seek(self, posicion: int, origen: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.posicion, io.SEEK_END: self.tamano}[origen]
        self.posicion = base + posicion
        return self.posicion

    def read(self, cantidad: int = -1) -> bytes:
        fin = self.tamano if cantidad < 0 else min(self.posicion + cantidad, self.tamano)
        if self.posicion >= fin:
            return b""
        desde = self.posicion - self.inicio_bloque
        if desde < 0 or desde + fin - self.posicion > len(self.bloque):
            hasta = min(max(fin, self.posicion + _BYTES_POR_PEDIDO), self.tamano)
            self.bloque, self.inicio_bloque = _pedir_hf(self._rango(hasta)), self.posicion
            desde = 0
        datos = self.bloque[desde : desde + fin - self.posicion]
        self.posicion += len(datos)
        return datos

    def _rango(self, hasta: int) -> urllib.request.Request:
        return urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.posicion}-{hasta - 1}"}
        )


def _pedir_hf(pedido: urllib.request.Request | str, leer=lambda respuesta: respuesta.read()):
    for espera in _ESPERAS_HF:
        time.sleep(espera)
        try:
            with urllib.request.urlopen(pedido, timeout=60) as respuesta:
                return leer(respuesta)
        except (OSError, http.client.HTTPException) as exc:
            log.info("HuggingFace no respondió (%s)", exc)
    raise RuntimeError(
        "HuggingFace no respondió. Vuelve a correr el comando en unos minutos; con "
        "--sin-descargar usa las canciones de ejemplo."
    )


def cargar_credenciales(ruta_json: str | Path | None = None) -> tuple[str, str]:
    """Obtiene (username, key) desde variables de entorno o desde kaggle.json."""
    usuario = os.getenv("KAGGLE_USERNAME")
    clave = os.getenv("KAGGLE_KEY")
    if usuario and clave:
        return usuario, clave

    candidatas = [Path(ruta_json)] if ruta_json else [RUTA_KAGGLE_JSON, RAIZ / "kaggle.json"]
    for ruta in candidatas:
        if ruta.exists():
            datos = json.loads(ruta.read_text(encoding="utf-8"))
            if datos.get("username") and datos.get("key"):
                return str(datos["username"]), str(datos["key"])

    raise FileNotFoundError(
        "No se encontraron credenciales de Kaggle. Coloca tu archivo kaggle.json en "
        f"{RUTA_KAGGLE_JSON} (o en la raíz del proyecto sin subirlo a Git) o define "
        "KAGGLE_USERNAME y KAGGLE_KEY."
    )


def _indice_en_espanol(url: str) -> pd.DataFrame:
    """Dónde está cada canción en español de un parquet, sin bajar ninguna letra."""
    parquet = pq.ParquetFile(_ParquetRemoto(url))
    partes = []
    for grupo in range(parquet.num_row_groups):
        tabla = parquet.read_row_group(
            grupo, columns=["title", "tag", "artist", "views", "language"], use_threads=False
        ).to_pandas()
        tabla = tabla[(tabla["language"] == "es") & (tabla["tag"] != "misc")]
        partes.append(tabla.assign(url=url, grupo=grupo, fila=tabla.index))
    return pd.concat(partes, ignore_index=True)


def _filas_elegidas(url: str, elegidas: pd.DataFrame) -> pd.DataFrame:
    """Las filas completas, letra incluida, de las canciones elegidas de un parquet."""
    parquet = pq.ParquetFile(_ParquetRemoto(url))
    return pd.concat(
        parquet.read_row_group(grupo, columns=_COLUMNAS_HF, use_threads=False)
        .to_pandas()
        .iloc[filas["fila"]]
        for grupo, filas in elegidas.groupby("grupo")
    )


def _recuperar_tildes(tabla: pd.DataFrame) -> pd.Series:
    """El espejo quitó de `artist` las letras especiales: ROSALÍA quedó «ROSALA».

    Siguen bien en `features` y en las marcas de la letra como «[Coro: ROSALÍA]»: de ahí se
    recuperan. Sin esa letra el nombre cambia del todo, así que no se confunde con otro artista.
    """
    textos = tabla["features"].fillna("").tolist()
    for letra in tabla["lyrics"].fillna(""):
        textos += re.findall(r"\[[^\]:]*:([^\]]+)\]", letra)
    nombres = Counter(n.strip() for texto in textos for n in re.split(r'[{}",/&]| y | and ', texto))
    originales: dict[str, str] = {}
    for nombre, _ in nombres.most_common():
        if not nombre.isascii():
            originales.setdefault(nombre.encode("ascii", "ignore").decode().strip(), nombre)
    return tabla["artist"].map(
        lambda artista: "".join(originales.get(p, p) for p in re.split(r"(, | & )", artista))
    )


def _descargar_desde_espejo_hf(destino: Path, canciones: int = 1000) -> Path:
    """Baja las `canciones` en español más vistas del espejo de Genius si no hay kaggle.json."""
    from src.data.fragmentos import es_cancion_valida

    archivos = json.loads(_pedir_hf(URL_PARQUET_HF))
    log.info("Buscando las canciones en español en los %d archivos de %s (unos minutos)...",
             len(archivos), DATASET_HF_MIRROR)
    with ThreadPoolExecutor(max_workers=_HILOS_HF) as pool:
        indice = pd.concat(pool.map(_indice_en_espanol, archivos), ignore_index=True)
    validas = [
        es_cancion_valida(t, a) for t, a in zip(indice["title"], indice["artist"], strict=True)
    ]
    elegidas = indice[validas].sort_values("views", ascending=False).head(canciones)

    log.info("Bajando la letra de las %d más vistas de %d...", len(elegidas), len(indice))
    with ThreadPoolExecutor(max_workers=_HILOS_HF) as pool:
        partes = pool.map(lambda par: _filas_elegidas(*par), elegidas.groupby("url"))
        tabla = pd.concat(partes, ignore_index=True)
    tabla["artist"] = _recuperar_tildes(tabla)

    destino.parent.mkdir(parents=True, exist_ok=True)
    tabla.sort_values("views", ascending=False).to_csv(destino, index=False, encoding="utf-8")
    log.info("Dataset crudo guardado con %d canciones en español en %s", len(tabla), destino)
    return destino


def descargar_dataset(
    destino: str | Path = ARCHIVO_CRUDO,
    dataset: str = DATASET_KAGGLE,
    ruta_kaggle_json: str | Path | None = None,
    forzar: bool = False,
) -> Path:
    """Descarga y descomprime song_lyrics.csv en `data/raw/song_lyrics.csv`."""
    destino = Path(destino)
    if destino.exists() and not forzar:
        log.info("El archivo crudo ya existe en %s", destino)
        return destino

    try:
        usuario, clave = cargar_credenciales(ruta_kaggle_json)
    except FileNotFoundError:
        log.info("No se encontró kaggle.json; usando el espejo público del dataset de Genius.")
        return _descargar_desde_espejo_hf(destino)

    os.environ["KAGGLE_USERNAME"] = usuario
    os.environ["KAGGLE_KEY"] = clave

    destino.parent.mkdir(parents=True, exist_ok=True)
    zip_temporal = destino.parent / "genius-song-lyrics.zip"

    kaggle_cli = shutil.which("kaggle")
    if kaggle_cli:
        import subprocess

        log.info("Descargando %s con el CLI de Kaggle...", dataset)
        subprocess.run(
            [kaggle_cli, "datasets", "download", "-d", dataset, "-p", str(destino.parent)],
            check=True,
        )
        zips = list(destino.parent.glob("*.zip"))
        if zips:
            zip_temporal = zips[0]
    else:
        import base64

        url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset}"
        token = base64.b64encode(f"{usuario}:{clave}".encode()).decode("ascii")
        req = urllib.request.Request(url, headers={"Authorization": f"Basic {token}"})
        log.info("Descargando %s desde %s...", dataset, url)
        with urllib.request.urlopen(req) as respuesta, open(zip_temporal, "wb") as salida:
            shutil.copyfileobj(respuesta, salida)

    if zip_temporal.exists():
        log.info("Descomprimiendo %s...", zip_temporal)
        with zipfile.ZipFile(zip_temporal, "r") as archivo_zip:
            miembros = [m for m in archivo_zip.namelist() if m.endswith(".csv")]
            if not miembros:
                raise RuntimeError(f"El archivo {zip_temporal} no contiene ningún .csv")
            archivo_zip.extract(miembros[0], path=destino.parent)
            extraido = destino.parent / miembros[0]
            if extraido != destino:
                extraido.replace(destino)
        zip_temporal.unlink(missing_ok=True)

    log.info("Dataset listo en %s", destino)
    return destino


def comparable(texto: str | None) -> str:
    """Sin mayúsculas, tildes ni signos, para comparar títulos, artistas y versos."""
    return " ".join(re.findall(r"\w+", quitar_tildes((texto or "").lower())))


def elegir_letra(resultados: list[dict], titulo: str, artista: str) -> str | None:
    """La versión con más versos distintos: con el título exacto o, si no hay, que empiece igual."""
    buscado, autor = comparable(titulo), comparable(artista)
    versiones = [
        r for r in resultados
        if r.get("plainLyrics") and autor in comparable(r.get("artistName"))
    ]
    exactas = [r for r in versiones if comparable(r.get("trackName")) == buscado]
    parecidas = [r for r in versiones if comparable(r.get("trackName")).startswith(f"{buscado} ")]
    letras = [r["plainLyrics"] for r in exactas or parecidas]
    return max(letras, key=lambda letra: len(set(letra.splitlines())), default=None)


def _buscar_en_lrclib(titulo: str, artista: str) -> list[dict]:
    consulta = urllib.parse.urlencode({"track_name": titulo, "artist_name": artista})
    pedido = urllib.request.Request(
        f"{URL_LRCLIB}?{consulta}", headers={"User-Agent": "Musiq (proyecto universitario)"}
    )
    for espera in _ESPERAS_LRCLIB:
        time.sleep(espera)
        try:
            with urllib.request.urlopen(pedido, timeout=40) as respuesta:
                return json.loads(respuesta.read())
        except OSError as exc:
            log.info("LRCLIB no respondió para %s (%s)", titulo, exc)
    return []


def descargar_canciones_demo(canciones: list[dict], destino: str | Path = ARCHIVO_DEMO) -> Path:
    """Baja de LRCLIB las letras de la demostración, sin repetir las que ya están en `destino`."""
    destino = Path(destino)
    guardadas = {}
    if destino.exists():
        previas = pd.read_csv(destino)
        guardadas = {(f.titulo, f.artista): f.letra for f in previas.itertuples()}

    filas, faltan = [], []
    for cancion in canciones:
        titulo, artista = cancion["titulo"], cancion["artista"]
        letra = guardadas.get((titulo, artista)) or elegir_letra(
            _buscar_en_lrclib(titulo, artista), titulo, artista
        )
        if letra:
            filas.append({"titulo": titulo, "artista": artista, "letra": letra})
        else:
            faltan.append(f"{titulo} — {artista}")
    if faltan:
        log.warning("No se encontró la letra de: %s", ", ".join(faltan))

    destino.parent.mkdir(parents=True, exist_ok=True)
    tabla = pd.DataFrame(filas, columns=["titulo", "artista", "letra"])
    tabla.to_csv(destino, index=False, encoding="utf-8")
    log.info("Canciones de la demostración: %d de %d en %s", len(filas), len(canciones), destino)
    return destino


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Descarga el dataset de Genius desde Kaggle.")
    parser.add_argument("--kaggle-json", help="Ruta opcional a kaggle.json")
    parser.add_argument("--forzar", action="store_true", help="Volver a descargar aunque exista")
    args = parser.parse_args(argumentos)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    descargar_dataset(ruta_kaggle_json=args.kaggle_json, forzar=args.forzar)


if __name__ == "__main__":
    main()
