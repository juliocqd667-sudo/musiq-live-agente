"""Consultas y estadísticas sobre el catálogo procesado de canciones."""

from pathlib import Path

import pandas as pd

from src.config import RAIZ, cargar_params
from src.data.fragmentos import CATALOGO_PATH, construir_dataset


def cargar_catalogo(ruta: str | Path = CATALOGO_PATH) -> pd.DataFrame:
    """Carga `data/processed/catalogo.csv` si existe, o lo resume desde los fragmentos."""
    ruta = Path(ruta)
    if ruta.exists():
        return pd.read_csv(ruta)

    params = cargar_params()
    ruta_frag = RAIZ / params["entrenamiento"]["datos"]
    if ruta_frag.exists():
        datos = pd.read_csv(ruta_frag)
        return (
            datos.groupby(["titulo", "artista"], as_index=False)
            .agg(fragmentos=("fragmento", "size"))
            .sort_values(["artista", "titulo"], ignore_index=True)
        )
    return pd.DataFrame(columns=["titulo", "artista", "fragmentos"])


def resumen_del_catalogo(datos_fragmentos: pd.DataFrame) -> dict:
    """Estadísticas descriptivas del catálogo y sus particiones para el informe y notebooks."""
    if datos_fragmentos.empty:
        return {
            "canciones": 0,
            "artistas": 0,
            "fragmentos_totales": 0,
            "train": 0,
            "test": 0,
            "min_fragmentos_por_cancion": 0,
            "mediana_fragmentos_por_cancion": 0.0,
            "max_fragmentos_por_cancion": 0,
        }
    por_cancion = datos_fragmentos.groupby(["titulo", "artista"]).size()
    particiones = datos_fragmentos["particion"].value_counts()
    return {
        "canciones": int(len(por_cancion)),
        "artistas": int(datos_fragmentos["artista"].nunique()),
        "fragmentos_totales": int(len(datos_fragmentos)),
        "train": int(particiones.get("train", 0)),
        "test": int(particiones.get("test", 0)),
        "min_fragmentos_por_cancion": int(por_cancion.min()),
        "mediana_fragmentos_por_cancion": float(por_cancion.median()),
        "max_fragmentos_por_cancion": int(por_cancion.max()),
    }


__all__ = ["CATALOGO_PATH", "cargar_catalogo", "construir_dataset", "resumen_del_catalogo"]

