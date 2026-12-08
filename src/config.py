"""Lectura de params.yaml, la única fuente de parámetros del proyecto."""

from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
PARAMS_PATH = RAIZ / "params.yaml"


def cargar_params(ruta: str | Path | None = None) -> dict:
    """Devuelve params.yaml como diccionario.

    Sin `ruta` usa el params.yaml de la raíz del repositorio, así funciona igual
    desde la raíz (entrenamiento), desde backend/ (API) o desde las pruebas.
    """
    with open(ruta or PARAMS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)
