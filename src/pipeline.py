"""Entrenamiento del modelo con un solo comando y formato de models/model.joblib.

    python -m src.pipeline            # experimentos, modelo ganador y métricas
    python -m src.pipeline --rapido   # sin experimentos: la configuración de params.yaml

Lee los fragmentos de `entrenamiento.datos` (params.yaml). Si no existe ese archivo lo arma
con src/data/fragmentos.py y, si no puede, falla con un mensaje. Las canciones inventadas de
src/modelo_provisional.py solo se usan con --sin-descargar.
"""

import argparse
import copy
import json
import logging
import random
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import RAIZ, cargar_params
from src.data.ruido import con_ruido
from src.models.evaluacion import evaluar, medir_lineas_base
from src.models.experiments import experimentar, modelos, pipeline_ganador, vectorizador
from src.nlp.preprocessing import TextPreprocessor

MODELO_PATH = RAIZ / "models" / "model.joblib"
METRICAS_PATH = RAIZ / "models" / "metrics.json"

log = logging.getLogger(__name__)


def empaquetar(
    pipeline: Pipeline,
    nombre: str,
    fragmentos: list[str],
    etiquetas: list[str],
    catalogo: dict[str, dict],
) -> dict:
    """Lo que guarda model.joblib y carga la API.

    El pipeline debe tener los pasos "prep", "tfidf" y "modelo". Los vectores de los
    fragmentos de entrenamiento se guardan para buscar la frase que más se parece.
    """
    return {
        "pipeline": pipeline,
        "nombre": nombre,
        "entrenado_en": date.today().isoformat(),
        "catalogo": catalogo,
        "fragmentos": fragmentos,
        "etiquetas": etiquetas,
        "vectores": pipeline[:-1].transform(fragmentos),
    }


def guardar(artefacto: dict, ruta: str | Path = MODELO_PATH) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefacto, ruta)
    return ruta


def cargar_datos(params: dict) -> tuple[pd.DataFrame, str]:
    """Fragmentos con titulo, artista, fragmento y particion ("train" o "test")."""
    ruta = RAIZ / params["entrenamiento"]["datos"]
    if ruta.exists():
        datos, origen = pd.read_csv(ruta), "reales"
    else:
        from src.modelo_provisional import datos_de_ejemplo

        log.warning("No existe %s: se entrena con las canciones de ejemplo", ruta)
        datos, origen = pd.DataFrame(datos_de_ejemplo()), "ejemplo"
    if "particion" not in datos:
        datos["particion"] = dividir_por_cancion(datos, params)
    datos["etiqueta"] = datos["titulo"] + " — " + datos["artista"]
    return datos, origen


def dividir_por_cancion(datos: pd.DataFrame, params: dict) -> list[str]:
    """80 / 20 dentro de cada canción: todas están en el catálogo y se evalúan con
    fragmentos que el modelo no vio."""
    azar = random.Random(params["datos"]["semilla"])
    particion = ["train"] * len(datos)
    for _, indices in datos.groupby(["titulo", "artista"]).groups.items():
        indices = list(indices)
        azar.shuffle(indices)
        n_test = max(1, round(len(indices) * params["datos"]["test_size"]))
        for i in indices[:n_test]:
            particion[datos.index.get_loc(i)] = "test"
    return particion


def ajustar_a_los_datos(params: dict, etiquetas: pd.Series) -> dict:
    """Con pocos fragmentos por canción, menos particiones y k que quepan en ellas."""
    params = copy.deepcopy(params)
    cv = min(params["experimentos"]["cv"], int(etiquetas.value_counts().min()))
    params["experimentos"]["cv"] = cv
    por_particion = len(etiquetas) * (cv - 1) // max(cv, 1)
    params["modelos"]["knn"]["k"] = [k for k in params["modelos"]["knn"]["k"] if k <= por_particion]
    return params


def entrenar(rapido: bool = False, params: dict | None = None) -> tuple[dict, dict]:
    """Devuelve (artefacto para model.joblib, métricas para metrics.json)."""
    params = params or cargar_params()
    datos, origen = cargar_datos(params)
    train, test = datos[datos["particion"] == "train"], datos[datos["particion"] == "test"]
    params = ajustar_a_los_datos(params, train["etiqueta"])
    catalogo = {
        fila.etiqueta: {"titulo": fila.titulo, "artista": fila.artista}
        for fila in datos.drop_duplicates("etiqueta").itertuples()
    }

    variantes = []
    if rapido or params["experimentos"]["cv"] < 2:
        config = params["entrenamiento"]["rapido"]
        modelo = modelos(params)[config["modelo"]][0].set_params(**config["parametros"])
        pipeline = Pipeline([
            ("prep", TextPreprocessor(params["nlp"]["reduccion"], params["nlp"]["stopwords"])),
            ("tfidf", vectorizador(params).set_params(
                ngram_range=tuple(params["vectorizador"]["ngram_range"]))),
            ("modelo", modelo),
        ])
        nombre = config["modelo"]
    else:
        resultados = experimentar(train["fragmento"].tolist(), train["etiqueta"].tolist(), params)
        variantes = json.loads(resultados.to_json(orient="records"))
        pipeline = pipeline_ganador(resultados, params)
        nombre = resultados.iloc[0]["modelo"]

    pipeline.fit(train["fragmento"].tolist(), train["etiqueta"].tolist())
    artefacto = empaquetar(
        pipeline, nombre, train["fragmento"].tolist(), train["etiqueta"].tolist(), catalogo
    )
    metricas = {
        "modelo": nombre,
        "entrenado_en": artefacto["entrenado_en"],
        "modo": "rapido" if not variantes else "completo",
        "datos": origen,
        "canciones": len(catalogo),
        "fragmentos": {"train": len(train), "test": len(test)},
        "prueba_limpia": evaluar(pipeline, test, catalogo, artefacto),
        "lineas_base": medir_lineas_base(train, test, catalogo),
        "prueba_con_errores": evaluar(
            pipeline,
            test.assign(fragmento=con_ruido(test["fragmento"].tolist(), params)),
            catalogo,
            artefacto,
        ),
        "variantes": variantes,
    }
    # Las métricas ya se midieron con el 20 % reservado. El modelo que usa la aplicación aprende
    # toda la letra: si no, nunca reconocería un coro que haya caído en la prueba.
    fragmentos, etiquetas = datos["fragmento"].tolist(), datos["etiqueta"].tolist()
    pipeline.fit(fragmentos, etiquetas)
    return empaquetar(pipeline, nombre, fragmentos, etiquetas, catalogo), metricas


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Entrena el modelo y escribe sus métricas.")
    parser.add_argument("--rapido", action="store_true", help="sin experimentos (segundos)")
    parser.add_argument(
        "--sin-descargar",
        action="store_true",
        help="no descargar ni armar fragmentos.csv si falta (usa datos de ejemplo)",
    )
    args = parser.parse_args(argumentos)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = cargar_params()
    ruta_datos = RAIZ / params["entrenamiento"]["datos"]
    if not ruta_datos.exists() and not args.sin_descargar:
        from src.data.fragmentos import main as preparar_datos

        try:
            preparar_datos([])
        except Exception as exc:
            # Sin esto se entrenaría con las canciones de ejemplo y parecería que salió bien.
            raise SystemExit(
                f"No se pudo preparar {ruta_datos}: {exc}\n"
                "Para entrenar con las canciones de ejemplo usa --sin-descargar."
            ) from exc

    artefacto, metricas = entrenar(rapido=args.rapido, params=params)
    if metricas["datos"] == "reales" and metricas["canciones"] < params["datos"]["catalogo"]:
        log.warning(
            "El catálogo tiene %d canciones, no %d: la descarga pudo quedar incompleta. "
            "Borra data/raw/song_lyrics.csv y data/processed/fragmentos.csv y vuelve a ejecutar.",
            metricas["canciones"], params["datos"]["catalogo"],
        )
    ruta_modelo = guardar(artefacto, Path(MODELO_PATH))
    ruta_metricas = Path(METRICAS_PATH)
    ruta_metricas.write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    prueba = metricas["prueba_limpia"]
    log.info(
        "Modelo %s (%s, datos %s): top-1 %.0f %%, top-5 %.0f %%, artista %.0f %%",
        metricas["modelo"], metricas["modo"], metricas["datos"],
        100 * prueba["top1"], 100 * prueba["top5"], 100 * prueba["artista"],
    )
    log.info("Guardado en %s y %s", ruta_modelo, ruta_metricas)


if __name__ == "__main__":
    main()
