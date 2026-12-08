"""Líneas base: modelos simples contra los que se compara KNN.

Si KNN no supera claramente a estas dos, no está aportando nada.

1. Siempre la misma canción: predice siempre la canción con más fragmentos.
   Es el piso: con N canciones acierta más o menos 1 de cada N (con 500
   canciones, 0,2 %).
2. Búsqueda literal: sin machine learning ni TF-IDF. Cuenta qué porcentaje
   de las palabras del fragmento aparece en cada fragmento del catálogo y
   elige la canción con la mejor coincidencia. Es lo que haría alguien con
   Ctrl+F. Sirve para mostrar qué agrega TF-IDF: que las palabras comunes
   ("la", "que", "amor") pesan menos que las propias de una canción.

Las dos tienen la misma interfaz que un modelo de sklearn (fit, predict,
predict_proba, classes_), así se evalúan con el mismo código que KNN.
"""

from collections import defaultdict

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier

from src.nlp.tokenizacion import normalizar_y_tokenizar


def siempre_la_misma_cancion() -> DummyClassifier:
    # "prior": predice la más frecuente (igual que "most_frequent"), pero su
    # probabilidad es la frecuencia de cada canción, así su top-5 son las 5
    # canciones con más fragmentos y no 4 elegidas al azar.
    return DummyClassifier(strategy="prior")


class BusquedaLiteral(ClassifierMixin, BaseEstimator):
    """Coincidencia de palabras: puntaje(canción) = máx. sobre sus fragmentos de
    |palabras del texto ∩ palabras del fragmento| / |palabras del texto|."""

    def fit(self, fragmentos, etiquetas):
        self.classes_ = np.array(sorted(set(etiquetas)))
        self._indice = {c: i for i, c in enumerate(self.classes_)}
        self._fragmentos = defaultdict(list)
        for fragmento, etiqueta in zip(fragmentos, etiquetas, strict=True):
            self._fragmentos[etiqueta].append(set(normalizar_y_tokenizar(fragmento)))
        return self

    def _puntajes(self, texto: str) -> np.ndarray:
        palabras = set(normalizar_y_tokenizar(texto))
        puntajes = np.zeros(len(self.classes_))
        if not palabras:
            return puntajes
        for etiqueta, conjuntos in self._fragmentos.items():
            mejor = max(len(palabras & f) for f in conjuntos)
            puntajes[self._indice[etiqueta]] = mejor / len(palabras)
        return puntajes

    def predict_proba(self, textos) -> np.ndarray:
        filas = []
        for texto in textos:
            puntajes = self._puntajes(texto)
            total = puntajes.sum()
            # Sin ninguna palabra en común: todas las canciones igual de probables.
            filas.append(puntajes / total if total else np.full(len(puntajes), 1 / len(puntajes)))
        return np.array(filas)

    def predict(self, textos) -> np.ndarray:
        return self.classes_[self.predict_proba(textos).argmax(axis=1)]


def top_k(modelo, textos, k: int = 5) -> list[list[tuple[str, float]]]:
    """Las k canciones con más probabilidad (para las líneas base)."""
    resultado = []
    for fila in modelo.predict_proba(textos):
        # mergesort es estable: a igual probabilidad respeta el orden de classes_.
        orden = np.argsort(-fila, kind="mergesort")[:k]
        resultado.append([(modelo.classes_[i], float(fila[i])) for i in orden])
    return resultado
