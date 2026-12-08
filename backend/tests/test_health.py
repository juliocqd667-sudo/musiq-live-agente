"""La API base responde en /api/health, publica Swagger en /api/docs y acepta al frontend."""

from fastapi.testclient import TestClient

from backend.app.main import app

cliente = TestClient(app)


def test_health_responde_ok():
    respuesta = cliente.get("/api/health")
    assert respuesta.status_code == 200
    assert respuesta.json()["estado"] == "ok"


def test_swagger_en_api_docs():
    assert cliente.get("/api/docs").status_code == 200
    assert cliente.get("/api/openapi.json").json()["info"]["title"] == "Identificador de canciones"


def test_cors_acepta_el_frontend_de_vite():
    respuesta = cliente.options(
        "/api/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert respuesta.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_rechaza_otros_origenes():
    respuesta = cliente.get("/api/health", headers={"Origin": "http://otro-sitio.com"})
    assert "access-control-allow-origin" not in respuesta.headers
