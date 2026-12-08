"""La búsqueda de punta a punta: predicción, cuenta, historial, «¿Era esta?» y métricas."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from backend.app.db.conexion import obtener_sesion
from backend.app.db.modelos import Busqueda
from backend.app.main import app
from src.modelo_provisional import entrenar_provisional
from src.pipeline import guardar

FRAGMENTO = "guardé tu risa en una caja azul"


@pytest.fixture(scope="module")
def ruta_modelo(tmp_path_factory):
    return guardar(entrenar_provisional(), tmp_path_factory.mktemp("modelo") / "model.joblib")


@pytest.fixture
def api(monkeypatch, ruta_modelo):
    monkeypatch.setenv("MODELO_PATH", str(ruta_modelo))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def cabecera(api):
    datos = api.post(
        "/api/auth/registro",
        json={"nombre": "Fernando", "correo": "f@ejemplo.com", "contrasena": "clave-segura-1"},
    ).json()
    return {"Authorization": f"Bearer {datos['access_token']}"}


class SesionCaida:
    """Una sesión cuya base de datos no responde."""

    def _falla(self, *args, **kwargs):
        raise OperationalError("SELECT 1", {}, Exception("conexión rechazada"))

    add = commit = get = scalar = execute = _falla

    def rollback(self):
        pass


@pytest.fixture
def base_caida():
    app.dependency_overrides[obtener_sesion] = lambda: SesionCaida()


def test_buscar_sin_cuenta_se_guarda_sin_usuario(api, sesiones):
    datos = api.post("/api/predict", json={"texto": FRAGMENTO}).json()
    with sesiones() as db:
        busqueda = db.get(Busqueda, datos["busqueda_id"])
    assert busqueda.usuario_id is None
    assert (busqueda.titulo, busqueda.artista) == (datos["titulo"], datos["artista"])
    assert busqueda.fragmento == FRAGMENTO
    assert busqueda.modelo == "provisional"


def test_buscar_con_cuenta_llega_al_historial_y_se_responde(api, cabecera):
    datos = api.post(
        "/api/predict", json={"texto": FRAGMENTO, "origen": "voz"}, headers=cabecera
    ).json()

    historial = api.get("/api/historial", headers=cabecera).json()
    guardada = historial["busquedas"][0]
    assert guardada["id"] == datos["busqueda_id"]
    assert guardada["origen"] == "voz"
    assert guardada["frase"] == datos["frase"]
    assert guardada["candidatas"] == datos["candidatas"]

    url = f"/api/historial/{datos['busqueda_id']}/respuesta"
    assert api.put(url, json={"era_esta": True}, headers=cabecera).status_code == 200
    resumen = api.get("/api/historial", headers=cabecera).json()["resumen"]
    assert resumen == {"total": 1, "con_respuesta": 1, "acertadas": 1}


def test_las_respuestas_llegan_al_panel_de_metricas(api, cabecera, monkeypatch, tmp_path):
    ruta = tmp_path / "metrics.json"
    ruta.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("METRICAS_PATH", str(ruta))
    busqueda_id = api.post(
        "/api/predict", json={"texto": FRAGMENTO}, headers=cabecera
    ).json()["busqueda_id"]
    api.put(f"/api/historial/{busqueda_id}/respuesta", json={"era_esta": True}, headers=cabecera)

    reales = api.get("/api/metrics").json()["usuarios_reales"]
    assert reales["respuestas"] == 1
    assert reales["acierto"] == 100.0


def test_archivo_guarda_las_filas_validas_con_origen_archivo(api, cabecera):
    contenido = f"{FRAGMENTO}\nte quiero\n"
    api.post("/api/predict/batch", files={"archivo": ("f.txt", contenido)}, headers=cabecera)
    historial = api.get("/api/historial?filtro=archivo", headers=cabecera).json()
    assert historial["total_filtrado"] == 1  # «te quiero» tiene error y no se busca


def test_token_invalido_en_la_busqueda_es_401(api):
    r = api.post(
        "/api/predict", json={"texto": FRAGMENTO}, headers={"Authorization": "Bearer falso"}
    )
    assert r.status_code == 401


def test_con_la_base_caida_la_busqueda_igual_responde(api, base_caida):
    r = api.post("/api/predict", json={"texto": FRAGMENTO})
    assert r.status_code == 200
    assert r.json()["titulo"] == "Ventana Azul"
    assert r.json()["busqueda_id"] is None


def test_con_la_base_caida_el_login_responde_503_y_no_500(api, base_caida):
    r = api.post("/api/auth/login", json={"correo": "a@ejemplo.com", "contrasena": "x"})
    assert r.status_code == 503
    assert "base de datos" in r.json()["detail"]


def test_con_la_base_caida_las_metricas_siguen_sin_usuarios_reales(
    api, base_caida, monkeypatch, tmp_path
):
    ruta = tmp_path / "metrics.json"
    ruta.write_text('{"top1": 0.8}', encoding="utf-8")
    monkeypatch.setenv("METRICAS_PATH", str(ruta))
    assert api.get("/api/metrics").json() == {"top1": 0.8, "usuarios_reales": None}
