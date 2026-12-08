"""Vectorizador TF-IDF: convierte el texto preprocesado en los números que usa el modelo.

Cómo funciona por dentro:
1. TF (frecuencia en el fragmento): cuántas veces aparece cada n-grama. Con
   sublinear_tf se usa 1 + log(tf): repetir una palabra 5 veces no vale 5 veces más.
2. IDF (rareza en el catálogo): un n-grama de pocos fragmentos pesa más que uno de
   casi todos. Así «caja azul» señala una canción y «mi amor» casi ninguna.
3. Cada fragmento queda como un vector de largo 1, para que los cortos y los largos
   sean comparables.

Qué n-gramas se comparan:
- Palabras (analyzer "word"). Con 1: «caja», «azul». Con 1–2 también «caja azul», que
  conserva el orden de las palabras.
- Caracteres (analyzer "char_wb", 3–5). «azul» da « az», «azu», «zul», «ul », « azu»…
  Si una letra está mal solo se pierden algunos pedazos de la palabra y no la palabra
  entera, por eso toleran mejor las faltas de ortografía y los errores al dictar.

Qué significa cada parámetro de la sección `vectorizador` de params.yaml:
- max_features: tamaño máximo del vocabulario; se quedan los n-gramas más frecuentes.
- min_df: frecuencia mínima. Con 1 cuenta un n-grama de un solo fragmento, porque una
  frase puede aparecer una sola vez en toda una canción y ser justo la que la identifica.
- max_df: frecuencia máxima. Con 0.5 se quita lo que está en más de la mitad de los
  fragmentos, porque no ayuda a distinguir canciones.
"""

from sklearn.feature_extraction.text import TfidfVectorizer


def vectorizador(params: dict) -> TfidfVectorizer:
    """TF-IDF con los parámetros de params.yaml, sin entrenar."""
    v = params["vectorizador"]
    return TfidfVectorizer(
        analyzer=v["analyzer"], ngram_range=tuple(v["ngram_range"]),
        max_features=v["max_features"], min_df=v["min_df"], max_df=v["max_df"],
        sublinear_tf=v["sublinear_tf"],
    )


def variantes_de_ngramas(params: dict) -> list[tuple[str, tuple[int, int]]]:
    """Cada par (analyzer, rango de n-gramas) que comparan los experimentos."""
    exp = params["experimentos"]
    return [
        *[("word", tuple(rango)) for rango in exp["ngram_ranges"]],
        *[("char_wb", tuple(rango)) for rango in exp["ngram_ranges_caracteres"]],
    ]


def grilla_de_ngramas(params: dict) -> list[dict]:
    """Las variantes en el formato de GridSearchCV: cada analyzer solo con sus rangos."""
    return [
        {"tfidf__analyzer": [analyzer], "tfidf__ngram_range": [rango]}
        for analyzer, rango in variantes_de_ngramas(params)
    ]
