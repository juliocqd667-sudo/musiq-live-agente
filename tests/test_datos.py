"""Pruebas del armado de catálogo, extracción de fragmentos, división 80/20 y descarga."""

import copy
import io
import random
import string

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.config import cargar_params
from src.data import descarga
from src.data.catalogo import resumen_del_catalogo
from src.data.descarga import cargar_credenciales, elegir_letra
from src.data.fragmentos import (
    construir_dataset,
    es_cancion_valida,
    extraer_fragmentos_de_letra,
)


def _letra_de_prueba(prefijo: str, n_fragmentos: int = 12) -> str:
    versos = [
        f"[Verso {i}]"
        f"\n{prefijo} verso número {i} bajo la luna brillante (x2)"
        f"\n{prefijo} caminando por la playa con el viento del mar {i}"
        for i in range(n_fragmentos)
    ]
    return "12 ContributorsCanción Lyrics\n" + "\n".join(versos) + "5Embed"


def test_extraer_fragmentos_limpia_marcas_y_agrupa_de_a_dos_lineas():
    letra = (
        "[Intro]\n"
        "Guardé tu risa en una caja azul (x2)\n"
        "y la escondí debajo de la cuna\n"
        "[Coro]\n"
        "abro la ventana azul para escuchar\n"
        "los tambores lejanos de la lunaEmbed"
    )
    fragmentos = extraer_fragmentos_de_letra(letra, lineas_por_fragmento=2, min_palabras=3)
    assert len(fragmentos) == 2
    assert fragmentos[0] == "Guardé tu risa en una caja azul\ny la escondí debajo de la cuna"
    assert "[Coro]" not in fragmentos[1]
    assert "Embed" not in fragmentos[1]


def test_extraer_fragmentos_elimina_estribillos_duplicados():
    estribillo_1 = "¡Y aunque se apague la noche, yo sigo bailando!\nLas estrellas se van a dormir."
    estribillo_2 = "y aunque se apague la noche yo sigo bailando\nlas estrellas se van a dormir"
    letra = f"[Coro]\n{estribillo_1}\n[Coro]\n{estribillo_2}"
    fragmentos = extraer_fragmentos_de_letra(letra, lineas_por_fragmento=2)
    assert fragmentos == [estribillo_1]


def test_es_cancion_valida_descarta_traducciones_y_tracklists():
    assert es_cancion_valida("Ventana Azul", "Mara Sol") is True
    assert es_cancion_valida(" Song - Traducción al Español", "Genius Traducciones") is False
    assert es_cancion_valida("Álbum Tracklist", "Varios") is False
    assert es_cancion_valida("", "Artista") is False


def test_construir_dataset_filtra_espanol_min_fragmentos_y_divide_80_20(tmp_path):
    params = copy.deepcopy(cargar_params())
    params["datos"]["catalogo"] = 2
    params["datos"]["min_fragmentos"] = 10
    params["entrenamiento"]["datos"] = str(tmp_path / "fragmentos.csv")

    crudo = tmp_path / "song_lyrics.csv"
    pd.DataFrame([
        {
            "title": "Canción Popular",
            "artist": "Artista Uno",
            "views": 50000,
            "year": 2023,
            "language": "es",
            "tag": "pop",
            "lyrics": _letra_de_prueba("primera", 12),
        },
        {
            "title": "En Inglés",
            "artist": "Artist Two",
            "views": 90000,
            "year": 2023,
            "language": "en",
            "tag": "pop",
            "lyrics": _letra_de_prueba("english", 12),
        },
        {
            "title": "Muy Corta",
            "artist": "Artista Tres",
            "views": 80000,
            "year": 2022,
            "language": "es",
            "tag": "pop",
            "lyrics": _letra_de_prueba("corta", 4),
        },
        {
            "title": "Segunda Canción",
            "artist": "Artista Uno",
            "views": 40000,
            "year": 2024,
            "language": "es",
            "tag": "urbano",
            "lyrics": _letra_de_prueba("segunda", 10),
        },
        {
            "title": "Tercera Canción",
            "artist": "Artista Cuatro",
            "views": 10000,
            "year": 2021,
            "language": "es",
            "tag": "rock",
            "lyrics": _letra_de_prueba("tercera", 10),
        },
    ]).to_csv(crudo, index=False)

    fragmentos, catalogo = construir_dataset(
        ruta_cruda=crudo,
        params=params,
        ruta_salida=tmp_path / "fragmentos.csv",
        ruta_catalogo=tmp_path / "catalogo.csv",
    )

    assert list(catalogo["titulo"]) == ["Canción Popular", "Segunda Canción"]
    assert set(fragmentos.columns) == {"titulo", "artista", "fragmento", "particion"}
    por_cancion = fragmentos.groupby("titulo")["particion"].value_counts().unstack(fill_value=0)
    assert por_cancion.loc["Segunda Canción", "train"] == 8
    assert por_cancion.loc["Segunda Canción", "test"] == 2

    resumen = resumen_del_catalogo(fragmentos)
    assert resumen["canciones"] == 2
    assert resumen["min_fragmentos_por_cancion"] == 10


def test_canciones_demo_entran_primero_aunque_tengan_pocos_fragmentos(tmp_path):
    params = copy.deepcopy(cargar_params())
    params["datos"]["catalogo"] = 2
    params["datos"]["min_fragmentos"] = 10

    crudo = tmp_path / "song_lyrics.csv"
    pd.DataFrame([
        {
            "title": f"Canción {nombre}",
            "artist": "Artista Uno",
            "views": vistas,
            "year": 2023,
            "language": "es",
            "tag": "pop",
            "lyrics": _letra_de_prueba(nombre, 12),
        }
        for nombre, vistas in (("primera", 500), ("segunda", 400))
    ]).to_csv(crudo, index=False)
    demo = tmp_path / "canciones_demo.csv"
    pd.DataFrame([
        {"titulo": "De la Demo", "artista": "Mara Sol", "letra": _letra_de_prueba("demo", 6)}
    ]).to_csv(demo, index=False)

    fragmentos, catalogo = construir_dataset(
        ruta_cruda=crudo,
        params=params,
        ruta_salida=tmp_path / "fragmentos.csv",
        ruta_catalogo=tmp_path / "catalogo.csv",
        ruta_demo=demo,
    )

    assert list(catalogo["titulo"]) == ["De la Demo", "Canción primera"]
    de_la_demo = fragmentos[fragmentos["titulo"] == "De la Demo"]
    assert de_la_demo["particion"].value_counts().to_dict() == {"train": 5, "test": 1}


def test_avisa_si_una_cancion_de_la_demo_no_entra(tmp_path, caplog):
    demo = tmp_path / "canciones_demo.csv"
    pd.DataFrame([
        {"titulo": "Larga", "artista": "Mara Sol", "letra": _letra_de_prueba("larga", 6)},
        {"titulo": "Corta", "artista": "Mara Sol", "letra": _letra_de_prueba("corta", 5)},
        {"titulo": "Copia", "artista": "Los Faros", "letra": _letra_de_prueba("larga", 6)},
    ]).to_csv(demo, index=False)

    with caplog.at_level("WARNING"):
        _, catalogo = construir_dataset(
            ruta_cruda=None,
            params=copy.deepcopy(cargar_params()),
            ruta_salida=tmp_path / "fragmentos.csv",
            ruta_catalogo=tmp_path / "catalogo.csv",
            ruta_demo=demo,
        )

    assert list(catalogo["titulo"]) == ["Larga"]
    assert "Corta — Mara Sol no entra" in caplog.text
    assert "Copia — Los Faros no entra" in caplog.text


def test_de_las_versiones_con_casi_la_misma_letra_solo_queda_la_mas_vista(tmp_path):
    params = copy.deepcopy(cargar_params())
    params["datos"]["catalogo"] = 5
    params["datos"]["min_fragmentos"] = 2

    def versos(prefijo, cantidad):
        return [f"{prefijo} camina despacio por la orilla número {i}" for i in range(cantidad)]

    luna = versos("luna", 20)
    crudo = tmp_path / "song_lyrics.csv"
    pd.DataFrame([
        {
            "title": titulo,
            "artist": artista,
            "views": vistas,
            "language": "es",
            "lyrics": "\n".join(letra),
        }
        for titulo, artista, vistas, letra in (
            ("Luna Remix", "Mara Sol & Los Faros", 900, luna),
            ("Luna", "Mara Sol", 800, luna),
            ("LUNA EN VIVO", "Otra Banda", 700, [f"¡{v.upper()}!" for v in luna]),
            ("Con 1 de cada 4", "Otra Banda", 600, luna[:5] + versos("mar", 15)),
            ("Con 1 de cada 5", "Otra Banda", 500, luna[:4] + versos("playa", 16)),
        )
    ]).to_csv(crudo, index=False)

    _, catalogo = construir_dataset(
        ruta_cruda=crudo,
        params=params,
        ruta_salida=tmp_path / "fragmentos.csv",
        ruta_catalogo=tmp_path / "catalogo.csv",
    )

    assert list(catalogo["titulo"]) == ["Luna Remix", "Con 1 de cada 5"]


def test_las_canciones_de_la_demo_ganan_a_su_copia_de_genius(tmp_path):
    params = copy.deepcopy(cargar_params())
    params["datos"]["catalogo"] = 5
    params["datos"]["min_fragmentos"] = 2

    crudo = tmp_path / "song_lyrics.csv"
    pd.DataFrame([{
        "title": "Título Con Otra Escritura",
        "artist": "MARA SOL",
        "views": 900,
        "language": "es",
        "lyrics": _letra_de_prueba("demo", 6),
    }]).to_csv(crudo, index=False)
    demo = tmp_path / "canciones_demo.csv"
    pd.DataFrame([
        {"titulo": "De la Demo", "artista": "Mara Sol", "letra": _letra_de_prueba("demo", 6)}
    ]).to_csv(demo, index=False)

    _, catalogo = construir_dataset(
        ruta_cruda=crudo,
        params=params,
        ruta_salida=tmp_path / "fragmentos.csv",
        ruta_catalogo=tmp_path / "catalogo.csv",
        ruta_demo=demo,
    )

    assert list(catalogo["titulo"]) == ["De la Demo"]


def test_solo_demo_no_necesita_el_dataset_de_genius(tmp_path):
    demo = tmp_path / "canciones_demo.csv"
    pd.DataFrame([
        {"titulo": "De la Demo", "artista": "Mara Sol", "letra": _letra_de_prueba("demo", 6)}
    ]).to_csv(demo, index=False)

    _, catalogo = construir_dataset(
        ruta_cruda=None,
        params=copy.deepcopy(cargar_params()),
        ruta_salida=tmp_path / "fragmentos.csv",
        ruta_catalogo=tmp_path / "catalogo.csv",
        ruta_demo=demo,
    )

    assert list(catalogo["titulo"]) == ["De la Demo"]


def test_elegir_letra_prefiere_el_titulo_exacto_y_la_version_mas_completa():
    resultados = [
        {"trackName": "Luna Azul (Remix)", "artistName": "Mara Sol", "plainLyrics": "a\nb\nc\nd"},
        {"trackName": "Luna Azul", "artistName": "Mara Sol", "plainLyrics": "a\nb"},
        {"trackName": "LUNA AZÚL", "artistName": "Mara Sol y Los Faros", "plainLyrics": "a\nb\nc"},
        {"trackName": "Luna Azul", "artistName": "Otra Persona", "plainLyrics": "w\nx\ny\nz"},
        {"trackName": "Luna Azul", "artistName": "Mara Sol", "plainLyrics": None},
    ]
    assert elegir_letra(resultados, "Luna Azul", "Mara Sol") == "a\nb\nc"


def test_elegir_letra_acepta_un_titulo_mas_largo_si_no_hay_exacto():
    resultados = [
        {"trackName": "Luna Azul | En Vivo", "artistName": "Varios & Mara Sol", "plainLyrics": "a"}
    ]
    assert elegir_letra(resultados, "Luna Azul", "Mara Sol") == "a"
    assert elegir_letra(resultados, "Azul", "Mara Sol") is None
    assert elegir_letra(resultados, "Luna Azul", "Otra Persona") is None


def test_descargar_canciones_demo_solo_pide_las_que_faltan(tmp_path, monkeypatch):
    destino = tmp_path / "canciones_demo.csv"
    pd.DataFrame([
        {"titulo": "Ya Está", "artista": "Mara Sol", "letra": "uno\ndos"},
        {"titulo": "Ya No Va", "artista": "Mara Sol", "letra": "tres\ncuatro"},
    ]).to_csv(destino, index=False)

    pedidas = []

    def buscar(titulo, artista):
        pedidas.append(titulo)
        if titulo == "No Existe":
            return []
        return [{"trackName": titulo, "artistName": artista, "plainLyrics": "cinco\nseis"}]

    monkeypatch.setattr(descarga, "_buscar_en_lrclib", buscar)
    descarga.descargar_canciones_demo(
        [
            {"titulo": "Ya Está", "artista": "Mara Sol"},
            {"titulo": "Nueva", "artista": "Los Faros"},
            {"titulo": "No Existe", "artista": "Los Faros"},
        ],
        destino,
    )

    assert pedidas == ["Nueva", "No Existe"]
    assert list(pd.read_csv(destino)["titulo"]) == ["Ya Está", "Nueva"]


def test_lrclib_reintenta_cuando_el_servidor_falla(monkeypatch):
    intentos = []

    class Respuesta:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'[{"trackName": "Luna"}]'

    def responder(pedido, timeout):
        intentos.append(pedido.full_url)
        if len(intentos) < 3:
            raise OSError("503")
        return Respuesta()

    monkeypatch.setattr(descarga, "_ESPERAS_LRCLIB", (0, 0, 0))
    monkeypatch.setattr(descarga.urllib.request, "urlopen", responder)

    assert descarga._buscar_en_lrclib("Luna", "Mara Sol") == [{"trackName": "Luna"}]
    assert len(intentos) == 3


def _espejo_de_prueba(
    tmp_path, monkeypatch, falla_desde: int | None = None, primero_falla: bool = False
) -> list[int]:
    """Responde como HuggingFace con un parquet inventado y anota los bytes de cada pedido."""
    azar = random.Random(1)

    def fila(titulo, vistas, idioma="es", tag="pop"):
        letra = "".join(azar.choices(string.ascii_lowercase + "\n", k=200_000))
        return {
            **dict.fromkeys(descarga._COLUMNAS_HF),
            "title": titulo,
            "tag": tag,
            "artist": "Mara Sol",
            "views": vistas,
            "lyrics": letra,
            "language": idioma,
        }

    tabla = pd.DataFrame([
        fila("Muy Vista", 900),
        fila("En Inglés", 1000, idioma="en"),
        fila("Un Libro", 950, tag="misc"),
        fila("Luna - Traducción al Español", 800),
        fila("Segunda", 700),
        fila("Otra Más", 600),
        fila("Poco Vista", 10),
        fila("Casi Nadie", 5),
    ])
    ruta = tmp_path / "0.parquet"
    pq.write_table(pa.Table.from_pandas(tabla, preserve_index=False), ruta, row_group_size=2)
    contenido = ruta.read_bytes()
    pedidos, limitados = [], set()

    class Respuesta(io.BytesIO):
        headers = {"Content-Length": str(len(contenido))}

        def geturl(self):
            return "https://hf.test/final/0.parquet"

    def responder(pedido, timeout):
        if pedido == descarga.URL_PARQUET_HF:
            return Respuesta(b'["https://hf.test/0.parquet"]')
        rango = pedido.get_header("Range")
        if rango is None:
            return Respuesta()
        if falla_desde is not None and len(pedidos) >= falla_desde:
            raise OSError("503")
        if primero_falla and rango not in limitados:
            limitados.add(rango)
            raise OSError("HTTP Error 429: Too Many Requests")
        desde, hasta = map(int, rango.removeprefix("bytes=").split("-"))
        pedidos.append(hasta - desde + 1)
        return Respuesta(contenido[desde : hasta + 1])

    monkeypatch.setattr(descarga, "_ESPERAS_HF", (0,))
    monkeypatch.setattr(descarga.urllib.request, "urlopen", responder)
    return pedidos


@pytest.mark.parametrize("bytes_por_pedido", [1, 64 * 1024])
def test_el_espejo_baja_las_mas_vistas_en_espanol(tmp_path, monkeypatch, bytes_por_pedido):
    _espejo_de_prueba(tmp_path, monkeypatch)
    monkeypatch.setattr(descarga, "_BYTES_POR_PEDIDO", bytes_por_pedido)
    destino = tmp_path / "song_lyrics.csv"

    descarga._descargar_desde_espejo_hf(destino, canciones=2)

    tabla = pd.read_csv(destino)
    assert list(tabla["title"]) == ["Muy Vista", "Segunda"]
    assert tabla["lyrics"].str.len().min() > 100_000


def test_el_espejo_no_baja_las_letras_que_no_hacen_falta(tmp_path, monkeypatch):
    pedidos = _espejo_de_prueba(tmp_path, monkeypatch)
    monkeypatch.setattr(descarga, "_BYTES_POR_PEDIDO", 1)

    descarga._descargar_desde_espejo_hf(tmp_path / "song_lyrics.csv", canciones=2)

    # Las letras van de a 2 por grupo: de las 8 solo se bajan las 4 de los grupos elegidos.
    assert sum(pedidos) < 0.6 * (tmp_path / "0.parquet").stat().st_size


def test_recupera_las_letras_que_el_espejo_quito_de_los_artistas():
    tabla = pd.DataFrame([
        {
            "artist": "Nio Maa & Mar Sol",
            "features": '{"Nio Maña",Otra}',
            "lyrics": "[Coro: Mará Sol]\nuna línea\n[Verso 2]\n[Puente: Pía & Lucía y Sofía]\notra",
        },
        {"artist": "Pa, Luca & Sofa", "features": None, "lyrics": "sin marcas"},
        {"artist": "Bad Luna, Nio Maa", "features": "{}", "lyrics": "[Coro: Otro Nombre]"},
    ])

    assert descarga._recuperar_tildes(tabla).tolist() == [
        "Nio Maña & Mará Sol",
        "Pía, Lucía & Sofía",
        "Bad Luna, Nio Maña",
    ]


def test_el_espejo_reintenta_un_pedido_limitado(tmp_path, monkeypatch):
    # Como HuggingFace cuando limita (429): cada pedido falla una vez y responde al reintentar.
    _espejo_de_prueba(tmp_path, monkeypatch, primero_falla=True)
    monkeypatch.setattr(descarga, "_ESPERAS_HF", (0, 0))
    destino = tmp_path / "song_lyrics.csv"

    descarga._descargar_desde_espejo_hf(destino, canciones=2)

    assert list(pd.read_csv(destino)["title"]) == ["Muy Vista", "Segunda"]


def test_el_espejo_falla_si_hf_no_responde(tmp_path, monkeypatch):
    def sin_respuesta(*_, **__):
        raise OSError("429")

    monkeypatch.setattr(descarga, "_ESPERAS_HF", (0,))
    monkeypatch.setattr(descarga.urllib.request, "urlopen", sin_respuesta)

    with pytest.raises(RuntimeError, match="HuggingFace"):
        descarga._descargar_desde_espejo_hf(tmp_path / "song_lyrics.csv")
    assert not (tmp_path / "song_lyrics.csv").exists()


def test_el_espejo_falla_si_se_corta_a_mitad_de_camino(tmp_path, monkeypatch):
    _espejo_de_prueba(tmp_path, monkeypatch, falla_desde=3)

    with pytest.raises(RuntimeError, match="HuggingFace"):
        descarga._descargar_desde_espejo_hf(tmp_path / "song_lyrics.csv")
    assert not (tmp_path / "song_lyrics.csv").exists()


def test_cargar_credenciales_lee_kaggle_json(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    ruta = tmp_path / "kaggle.json"
    ruta.write_text('{"username": "julio", "key": "secreto123"}', encoding="utf-8")
    assert cargar_credenciales(ruta) == ("julio", "secreto123")
