"""Endpoints que usan el modelo provisional: predict, batch, catálogo, métricas y health."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from src.modelo_provisional import entrenar_provisional
from src.pipeline import guardar


@pytest.fixture(scope="module")
def ruta_modelo(tmp_path_factory):
    return guardar(entrenar_provisional(), tmp_path_factory.mktemp("modelo") / "model.joblib")


@pytest.fixture
def cliente(monkeypatch, ruta_modelo):
    monkeypatch.setenv("MODELO_PATH", str(ruta_modelo))
    with TestClient(app) as c:  # el with ejecuta el lifespan, que carga el modelo
        yield c


def test_predice_la_cancion_del_fragmento(cliente):
    respuesta = cliente.post("/api/predict", json={"texto": "guardé tu risa en una caja azul"})
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert (datos["titulo"], datos["artista"]) == ("Ventana Azul", "Mara Sol")
    assert datos["frase"].startswith("guardé tu risa en una caja azul")
    assert datos["busqueda_id"] == 1


def test_devuelve_cinco_candidatas_ordenadas(cliente):
    datos = cliente.post("/api/predict", json={"texto": "el tren no se detiene"}).json()
    probabilidades = [c["probabilidad"] for c in datos["candidatas"]]
    assert len(probabilidades) == 5
    assert probabilidades == sorted(probabilidades, reverse=True)
    assert datos["candidatas"][0]["titulo"] == datos["titulo"]


def test_devuelve_los_pasos_del_preprocesamiento(cliente):
    respuesta = cliente.post("/api/predict", json={"texto": "[Coro] Sigo bailando yeah"})
    pasos = respuesta.json()["pasos"]
    assert pasos["tokens"] == ["sigo", "bailando", "yeah"]
    assert pasos["final"] == "seguir bailar"


def test_sin_palabras_conocidas_no_hay_frase_y_la_confianza_es_baja(cliente):
    datos = cliente.post("/api/predict", json={"texto": "xyz qwerty asdf"}).json()
    assert datos["frase"] is None
    assert datos["confianza_baja"] is True


def test_origen_invalido_es_422(cliente):
    respuesta = cliente.post("/api/predict", json={"texto": "hola", "origen": "fax"})
    assert respuesta.status_code == 422


def test_health_muestra_el_modelo_cargado(cliente):
    datos = cliente.get("/api/health").json()
    assert (datos["modelo"], datos["canciones"]) == ("provisional", 6)


def test_sin_modelo_predict_responde_503(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELO_PATH", str(tmp_path / "no-existe.joblib"))
    with TestClient(app) as c:
        assert c.post("/api/predict", json={"texto": "una frase cualquiera"}).status_code == 503
        archivo = {"archivo": ("frases.txt", "una frase cualquiera")}
        assert c.post("/api/predict/batch", files=archivo).status_code == 503
        assert c.get("/api/catalogo").status_code == 503
        assert c.get("/api/health").json()["modelo"] is None


def test_batch_txt_informa_las_filas_con_error(cliente):
    contenido = "guardé tu risa en una caja azul\n\nte quiero\nel tren de medianoche no para\n"
    respuesta = cliente.post("/api/predict/batch", files={"archivo": ("frases.txt", contenido)})
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert (datos["total"], datos["encontradas"], datos["con_error"]) == (3, 2, 1)
    assert datos["filas"][0]["titulo"] == "Ventana Azul"
    assert (datos["filas"][1]["fila"], datos["filas"][1]["estado"]) == (3, "error")
    assert datos["filas"][2]["titulo"] == "Tren de Medianoche"


def test_batch_csv_usa_la_columna_texto(cliente):
    contenido = "id,texto\n1,dibujé tu sombra en la arena\n"
    datos = cliente.post("/api/predict/batch", files={"archivo": ("frases.csv", contenido)}).json()
    assert datos["filas"][0]["titulo"] == "Sombra en la Arena"


def test_batch_csv_sin_columna_texto_es_422(cliente):
    archivo = ("frases.csv", "frase\nhola\n")
    assert cliente.post("/api/predict/batch", files={"archivo": archivo}).status_code == 422


def test_catalogo_lista_las_canciones_del_modelo(cliente):
    datos = cliente.get("/api/catalogo").json()
    assert datos["total"] == 6
    assert {"titulo": "Río de Cristal", "artista": "Dúo Brisa"} in datos["canciones"]


def test_metrics_sin_entrenamiento_es_404(cliente, monkeypatch, tmp_path):
    monkeypatch.setenv("METRICAS_PATH", str(tmp_path / "metrics.json"))
    assert cliente.get("/api/metrics").status_code == 404


def test_metrics_devuelve_el_archivo_del_entrenamiento(cliente, monkeypatch, tmp_path):
    ruta = tmp_path / "metrics.json"
    ruta.write_text('{"modelo": "knn", "top1": 0.8}', encoding="utf-8")
    monkeypatch.setenv("METRICAS_PATH", str(ruta))
    datos = cliente.get("/api/metrics").json()
    sin_respuestas = {"respuestas": 0, "acierto": None, "por_origen": {}}
    assert datos == {"modelo": "knn", "top1": 0.8, "usuarios_reales": sin_respuestas}


def test_batch_csv_con_un_campo_enorme_es_422(cliente):
    contenido = b"texto\n" + b"x" * 200_000 + b"\n"
    respuesta = cliente.post("/api/predict/batch", files={"archivo": ("frases.csv", contenido)})
    assert respuesta.status_code == 422


@pytest.mark.parametrize(("texto", "mensaje"), [
    ("", "El texto está vacío"),
    ("te quiero", "Escribe al menos 3 palabras"),
    ("🔥 🔥 🔥", "Escribe al menos 3 palabras"),
    ("amor " * 201, "El texto supera los 1000 caracteres"),
])
def test_predict_rechaza_textos_invalidos_con_422(cliente, texto, mensaje):
    respuesta = cliente.post("/api/predict", json={"texto": texto})
    assert (respuesta.status_code, respuesta.json()["detail"]) == (422, mensaje)


def test_predict_acepta_texto_dictado_por_voz(cliente):
    respuesta = cliente.post("/api/predict", json={"texto": "río de cristal", "origen": "voz"})
    assert respuesta.status_code == 200


@pytest.mark.parametrize(("nombre", "contenido", "mensaje"), [
    ("frases.pdf", b"una frase cualquiera", "El archivo debe ser .csv o .txt"),
    ("frases.txt", "canción de amor".encode("latin-1"), "El archivo debe estar en UTF-8"),
    ("frases.txt", b"\n\n", "El archivo no tiene fragmentos"),
    ("frases.txt", b"una frase cualquiera\n" * 501, "El archivo supera las 500 filas"),
])
def test_batch_rechaza_archivos_invalidos_con_422(cliente, nombre, contenido, mensaje):
    respuesta = cliente.post("/api/predict/batch", files={"archivo": (nombre, contenido)})
    assert (respuesta.status_code, respuesta.json()["detail"]) == (422, mensaje)


def test_batch_marca_la_confianza_baja(cliente):
    archivo = {"archivo": ("frases.txt", "xyz qwerty asdf\n")}
    fila = cliente.post("/api/predict/batch", files=archivo).json()["filas"][0]
    assert (fila["estado"], fila["error"]) == ("confianza_baja", None)
