"""Pruebas de las tablas con SQLite en memoria (no necesitan Docker)."""

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.db.conexion import Base
from backend.app.db.modelos import Busqueda, Usuario


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    # SQLite no aplica claves foráneas (ni el borrado en cascada) si no se activa.
    event.listen(engine, "connect", lambda con, _: con.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(engine)
    with Session(engine) as sesion:
        yield sesion


def nueva_busqueda(**cambios):
    datos = dict(
        fragmento="y aunque se apague la noche",
        origen="texto",
        titulo="Canción A",
        artista="Artista A",
        probabilidad=0.82,
        candidatas=[{"titulo": "Canción B", "artista": "Artista B", "probabilidad": 0.11}],
        modelo="knn",
    )
    datos.update(cambios)
    return Busqueda(**datos)


def test_guarda_busqueda_de_un_usuario(db):
    usuario = Usuario(nombre="Fernando", correo="f@ejemplo.com", contrasena_hash="hash")
    usuario.busquedas.append(nueva_busqueda())
    db.add(usuario)
    db.commit()

    guardada = db.query(Busqueda).one()
    assert guardada.usuario.correo == "f@ejemplo.com"
    assert guardada.respuesta is None  # sin responder
    assert guardada.candidatas[0]["titulo"] == "Canción B"
    assert guardada.creado_en is not None


def test_busqueda_sin_cuenta(db):
    db.add(nueva_busqueda())
    db.commit()
    assert db.query(Busqueda).one().usuario_id is None


def test_correo_unico(db):
    db.add(Usuario(nombre="A", correo="repetido@ejemplo.com", contrasena_hash="x"))
    db.add(Usuario(nombre="B", correo="repetido@ejemplo.com", contrasena_hash="y"))
    with pytest.raises(IntegrityError):
        db.commit()


@pytest.mark.parametrize("cambio", [{"origen": "fax"}, {"probabilidad": 1.5}])
def test_restricciones_de_busqueda(db, cambio):
    db.add(nueva_busqueda(**cambio))
    with pytest.raises(IntegrityError):
        db.commit()


def test_borrar_usuario_borra_su_historial(db):
    usuario = Usuario(nombre="A", correo="a@ejemplo.com", contrasena_hash="x")
    usuario.busquedas.append(nueva_busqueda())
    db.add(usuario)
    db.commit()

    db.delete(usuario)
    db.commit()
    assert db.query(Busqueda).count() == 0
