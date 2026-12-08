"""Modelo provisional para desarrollar la API mientras no esté el catálogo real.

Las canciones son inventadas (no hay letras reales). No sirve para medir nada.

    python -m src.modelo_provisional
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.nlp.preprocessing import TextPreprocessor
from src.pipeline import empaquetar, guardar

CANCIONES = [
    ("Luz de Domingo", "Los Faros", [
        "la luz de domingo entra por la cocina\ny el café se enfría esperando tu voz",
        "las sábanas guardan tu forma dormida\ny el reloj camina más lento que yo",
        "luz de domingo no te vayas todavía\nque la semana me espera en el portón",
        "tus zapatos siguen junto a la escalera\ncomo si fueras a volver a las dos",
    ]),
    ("Calle Sin Nombre", "Los Faros", [
        "vivo en una calle que no tiene nombre\ndonde los perros conocen mi canción",
        "el cartero nunca encuentra mi ventana\ny las cartas vuelan solas al balcón",
        "calle sin nombre de faroles cansados\nnadie te busca pero aquí estoy yo",
        "pinté tu número con tiza en la pared\npara que el viento no olvide quién soy",
    ]),
    ("Ventana Azul", "Mara Sol", [
        "detrás de la ventana azul te vi bailar\ncon un vestido hecho de lluvia",
        "abro la ventana azul para escuchar\nlos tambores lejanos de la luna",
        "guardé tu risa en una caja azul\ny la escondí debajo de la cuna",
        "si cierras la ventana azul me quedo\ncontando gotas una por una",
    ]),
    ("Tren de Medianoche", "Mara Sol", [
        "el tren de medianoche no se detiene\npasa silbando por mi corazón",
        "compré un boleto sin destino ni andén\npara seguirte a donde vaya tu tren",
        "los vagones llevan cartas sin abrir\ny maletas llenas de canción",
        "medianoche en la estación vacía\nsolo el humo sabe tu dirección",
    ]),
    ("Río de Cristal", "Dúo Brisa", [
        "bajo al río de cristal a lavar mis penas\ny el agua me devuelve tu reflejo",
        "las piedras del río cantan tu nombre\ncuando la tarde se vuelve espejo",
        "río de cristal llévate mi tristeza\nhasta el mar donde ya no la veo",
        "mojé mis manos en tu orilla fría\ny encontré un anillo viejo",
    ]),
    ("Sombra en la Arena", "Dúo Brisa", [
        "dibujé tu sombra en la arena mojada\ny la marea se la llevó",
        "caminamos descalzos sobre la playa\nmientras el faro nos alumbró",
        "sombra en la arena no te borres\nque todavía no te digo adiós",
        "las gaviotas escriben en el cielo\nlo que la boca nunca te contó",
    ]),
]


def etiqueta(titulo: str, artista: str) -> str:
    return f"{titulo} — {artista}"


def datos_de_ejemplo() -> list[dict]:
    """Las canciones de ejemplo con el formato de los datos de entrenamiento."""
    return [
        {"titulo": titulo, "artista": artista, "fragmento": fragmento}
        for titulo, artista, partes in CANCIONES
        for fragmento in partes
    ]


def entrenar_provisional() -> dict:
    fragmentos, etiquetas, catalogo = [], [], {}
    for titulo, artista, partes in CANCIONES:
        clase = etiqueta(titulo, artista)
        catalogo[clase] = {"titulo": titulo, "artista": artista}
        fragmentos += partes
        etiquetas += [clase] * len(partes)
    pipeline = Pipeline([
        ("prep", TextPreprocessor()),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("modelo", MultinomialNB(alpha=0.1)),
    ]).fit(fragmentos, etiquetas)
    return empaquetar(pipeline, "provisional", fragmentos, etiquetas, catalogo)


if __name__ == "__main__":
    print(f"Modelo provisional guardado en {guardar(entrenar_provisional())}")
