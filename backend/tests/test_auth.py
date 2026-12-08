from datetime import UTC, datetime, timedelta

import jwt
import pytest

from backend.app.auth.seguridad import (
    ALGORITMO,
    hashear_contrasena,
    leer_token,
    verificar_contrasena,
)

FERNANDO = {"nombre": "Fernando", "correo": "fernando@ejemplo.com", "contrasena": "clave-segura-1"}


def registrar(cliente, **cambios):
    return cliente.post("/api/auth/registro", json={**FERNANDO, **cambios})


def cabecera(token):
    return {"Authorization": f"Bearer {token}"}


# --- Contraseñas y tokens ---------------------------------------------------

def test_hash_no_guarda_la_contrasena_y_usa_sal():
    h1, h2 = hashear_contrasena("abc12345"), hashear_contrasena("abc12345")
    assert "abc12345" not in h1
    assert h1 != h2  # misma contraseña, distinto hash por la sal
    assert verificar_contrasena("abc12345", h1)
    assert not verificar_contrasena("otra-clave", h1)


def test_token_lleva_el_id_del_usuario(cliente):
    token = registrar(cliente).json()["access_token"]
    assert leer_token(token) == 1


# --- Registro ---------------------------------------------------------------

def test_registro_devuelve_token_y_usuario_sin_hash(cliente):
    r = registrar(cliente)
    assert r.status_code == 201
    datos = r.json()
    assert datos["token_type"] == "bearer"
    assert datos["expira_en_horas"] == 8
    assert datos["usuario"]["correo"] == "fernando@ejemplo.com"
    assert "contrasena_hash" not in datos["usuario"]


def test_registro_con_correo_repetido(cliente):
    registrar(cliente)
    r = registrar(cliente, correo="FERNANDO@ejemplo.com")  # mayúsculas: mismo correo
    assert r.status_code == 409
    assert r.json()["detail"] == "Ya existe una cuenta con ese correo"


@pytest.mark.parametrize("cambio", [
    {"correo": "no-es-un-correo"},
    {"contrasena": "corta"},
    {"contrasena": "ñ" * 40},  # 40 caracteres pero 80 bytes: pasa el límite de bcrypt
    {"nombre": "   "},
])
def test_registro_rechaza_datos_invalidos(cliente, cambio):
    assert registrar(cliente, **cambio).status_code == 422


# --- Login ------------------------------------------------------------------

def test_login_correcto(cliente):
    registrar(cliente)
    credenciales = {"correo": "Fernando@Ejemplo.com", "contrasena": "clave-segura-1"}
    r = cliente.post("/api/auth/login", json=credenciales)
    assert r.status_code == 200
    assert r.json()["usuario"]["nombre"] == "Fernando"


@pytest.mark.parametrize("correo, contrasena", [
    ("fernando@ejemplo.com", "clave-equivocada"),
    ("nadie@ejemplo.com", "clave-segura-1"),
])
def test_login_incorrecto_no_revela_si_el_correo_existe(cliente, correo, contrasena):
    registrar(cliente)
    r = cliente.post("/api/auth/login", json={"correo": correo, "contrasena": contrasena})
    assert r.status_code == 401
    assert r.json()["detail"] == "Correo o contraseña incorrectos"


# --- Rutas protegidas -------------------------------------------------------

def test_yo_con_token(cliente):
    token = registrar(cliente).json()["access_token"]
    r = cliente.get("/api/auth/yo", headers=cabecera(token))
    assert r.status_code == 200
    assert r.json()["correo"] == "fernando@ejemplo.com"


def test_yo_sin_token(cliente):
    r = cliente.get("/api/auth/yo")
    assert r.status_code == 401
    assert r.json()["detail"] == "Necesitas ingresar para hacer esto"


def test_token_alterado(cliente):
    token = registrar(cliente).json()["access_token"]
    r = cliente.get("/api/auth/yo", headers=cabecera(token[:-2] + "xx"))
    assert r.status_code == 401
    assert r.json()["detail"] == "Token inválido"


def test_token_firmado_con_otro_secreto(cliente):
    registrar(cliente)
    falso = jwt.encode({"sub": "1"}, "otro-secreto-distinto-0123456789abcdef", algorithm=ALGORITMO)
    assert cliente.get("/api/auth/yo", headers=cabecera(falso)).status_code == 401


def test_token_vencido(cliente):
    registrar(cliente)
    hace_9_horas = datetime.now(UTC) - timedelta(hours=9)
    vencido = jwt.encode(
        {"sub": "1", "iat": hace_9_horas, "exp": hace_9_horas + timedelta(hours=8)},
        "secreto-solo-para-pruebas-0123456789",
        algorithm=ALGORITMO,
    )
    r = cliente.get("/api/auth/yo", headers=cabecera(vencido))
    assert r.status_code == 401
    assert r.json()["detail"] == "La sesión venció, vuelve a ingresar"
