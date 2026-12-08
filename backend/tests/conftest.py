"""Fixtures compartidas: una app de FastAPI con SQLite en memoria.

Así las pruebas de los endpoints no necesitan Docker ni tocan la base real.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.db.conexion import Base, obtener_sesion
from backend.app.main import app as app_real
from backend.app.routers.auth import router as auth_router
from backend.app.routers.historial import router as historial_router


@pytest.fixture
def sesiones():
    """Fábrica de sesiones sobre una base en memoria nueva para cada prueba."""
    # StaticPool: todas las sesiones comparten la misma conexión, si no cada
    # una vería su propia base en memoria vacía.
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    event.listen(engine, "connect", lambda con, _: con.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


@pytest.fixture(autouse=True)
def app_sin_postgres(monkeypatch, sesiones):
    """La app real usa la base en memoria: las pruebas nunca tocan el Postgres real."""
    monkeypatch.setenv("JWT_SECRET", "secreto-solo-para-pruebas-0123456789")
    monkeypatch.setattr("backend.app.main.crear_tablas", lambda: None)

    def sesion_de_prueba():
        with sesiones() as sesion:
            yield sesion

    app_real.dependency_overrides[obtener_sesion] = sesion_de_prueba
    yield
    app_real.dependency_overrides.clear()


@pytest.fixture
def cliente(monkeypatch, sesiones):
    monkeypatch.setenv("JWT_SECRET", "secreto-solo-para-pruebas-0123456789")

    def sesion_de_prueba():
        with sesiones() as sesion:
            yield sesion

    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(historial_router)
    app.dependency_overrides[obtener_sesion] = sesion_de_prueba
    with TestClient(app) as c:
        yield c
