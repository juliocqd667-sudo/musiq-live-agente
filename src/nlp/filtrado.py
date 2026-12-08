"""Stop words y reducción a raíces (stemming o lematización).

Stop words: se comparan dos opciones, porque en letras de canciones no es obvio
quitarlas. Palabras como «yo», «sin» o «para» forman frases que identifican una
canción («sin ti», «otra vez»):
- "muletillas": quita solo el relleno del dominio (yeah, oh, eh...) de params.yaml.
- "spacy": la lista de stop words del español de spaCy más las muletillas.

La lista de spaCy trae palabras con tilde («aquí», «así»), por eso este paso va
antes de quitar las tildes.

Reducción: "stem" corta con Snowball («bailando» → «bail») y "lema" lleva a la
forma de diccionario con spaCy («bailando» → «bailar»).
"""

from functools import cache

import spacy
from nltk.stem.snowball import SnowballStemmer
from spacy.lang.es.stop_words import STOP_WORDS
from spacy.tokens import Doc

from src.config import cargar_params

MODOS_STOPWORDS = ("muletillas", "spacy")
MODOS_REDUCCION = ("lema", "stem")
MODELO_SPACY = "es_core_news_sm"

STOPWORDS_SPACY = frozenset(STOP_WORDS)
_STEMMER = SnowballStemmer("spanish")


def validar_modo(modo: str, modos: tuple[str, ...], que: str) -> None:
    if modo not in modos:
        raise ValueError(f"modo de {que} desconocido: {modo!r}; use {modos}")


def cargar_muletillas() -> frozenset[str]:
    """Muletillas de params.yaml. Se leen cada vez para ver los cambios al reentrenar."""
    return frozenset(cargar_params()["nlp"]["muletillas"])


@cache
def _spacy_mas(muletillas: frozenset[str]) -> frozenset[str]:
    return STOPWORDS_SPACY | muletillas


def lista_stopwords(modo: str, muletillas: frozenset[str] | None = None) -> frozenset[str]:
    """Palabras que se quitan con `modo`. Sin `muletillas`, las lee de params.yaml."""
    validar_modo(modo, MODOS_STOPWORDS, "stop words")
    if muletillas is None:
        muletillas = cargar_muletillas()
    if modo == "spacy":
        return _spacy_mas(muletillas)
    return frozenset(muletillas)


def quitar_stopwords(
    tokens: list[str], modo: str = "muletillas", muletillas: frozenset[str] | None = None
) -> list[str]:
    """Quita las stop words según `modo`: "muletillas" o "spacy" (spaCy + muletillas)."""
    stopwords = lista_stopwords(modo, muletillas)
    return [t for t in tokens if t not in stopwords]


@cache
def _nlp() -> spacy.language.Language:
    # Se carga una sola vez, solo con lo que usa el lematizador.
    return spacy.load(MODELO_SPACY, exclude=["parser", "ner"])


def reducir(tokens: list[str], modo: str = "lema") -> list[str]:
    """Reduce cada token a su raíz según `modo`: "lema" (spaCy) o "stem" (Snowball)."""
    validar_modo(modo, MODOS_REDUCCION, "reducción")
    if modo == "stem":
        return [_STEMMER.stem(t) for t in tokens]
    # Doc con los tokens ya separados: spaCy no los vuelve a dividir y usa el contexto.
    nlp = _nlp()
    return [t.lemma_.lower() for t in nlp(Doc(nlp.vocab, words=tokens))]
