"""TextPreprocessor: todos los pasos de NLP antes del vectorizador, en un solo transformador.

Vive dentro del pipeline de scikit-learn que se guarda en models/model.joblib, así
el entrenamiento y la API procesan el texto con exactamente el mismo código.

Cada paso lo implementa su dueño en su propio archivo:
    limpiar_marcas            src/nlp/limpieza.py       Frontend 2
    normalizar, quitar_tildes src/nlp/normalizacion.py  Backend 1
    tokenizar                 src/nlp/tokenizacion.py   Backend 1
    quitar_stopwords, reducir src/nlp/filtrado.py       Backend 2
"""

from sklearn.base import BaseEstimator, TransformerMixin

from src.nlp.filtrado import (
    MODOS_REDUCCION,
    MODOS_STOPWORDS,
    cargar_muletillas,
    quitar_stopwords,
    reducir,
    validar_modo,
)
from src.nlp.limpieza import limpiar_marcas
from src.nlp.normalizacion import normalizar, quitar_tildes
from src.nlp.tokenizacion import tokenizar


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Convierte fragmentos crudos en texto preprocesado, listo para TF-IDF.

    reduccion: "lema" (spaCy) o "stem" (Snowball).
    stopwords: "muletillas" o "spacy" (lista de spaCy más muletillas).

    Al entrenar guarda las muletillas de params.yaml en `muletillas_`, así viajan
    dentro de model.joblib y la API filtra con la misma lista que el entrenamiento,
    aunque params.yaml cambie después.
    """

    def __init__(self, reduccion: str = "lema", stopwords: str = "muletillas"):
        self.reduccion = reduccion
        self.stopwords = stopwords

    # X en mayúscula es la convención de scikit-learn.
    def fit(self, X, y=None) -> "TextPreprocessor":  # noqa: N803
        validar_modo(self.reduccion, MODOS_REDUCCION, "reducción")
        validar_modo(self.stopwords, MODOS_STOPWORDS, "stop words")
        self.muletillas_ = cargar_muletillas()
        return self

    def transform(self, X) -> list[str]:  # noqa: N803
        return [self.procesar(texto) for texto in X]

    def procesar(self, texto: str) -> str:
        return self.procesar_con_pasos(texto)["final"]

    def procesar_con_pasos(self, texto: str) -> dict:
        """Resultado de cada paso, para la vista Analizar y el campo `pasos` de la API.

        Las tildes se conservan hasta el final porque la lematización y la lista de
        stop words de spaCy las necesitan. Sin entrenar, las muletillas se leen de
        params.yaml.
        """
        limpio = limpiar_marcas(texto)
        normalizado = normalizar(limpio)
        tokens = tokenizar(normalizado)
        muletillas = getattr(self, "muletillas_", None)
        sin_stopwords = quitar_stopwords(tokens, self.stopwords, muletillas)
        raices = reducir(sin_stopwords, self.reduccion)
        return {
            "original": texto,
            "limpio": limpio,
            "normalizado": normalizado,
            "tokens": tokens,
            "sin_stopwords": sin_stopwords,
            "raices": raices,
            "final": quitar_tildes(" ".join(raices)),
        }
