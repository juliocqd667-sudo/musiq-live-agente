"""Hash de contraseñas y tokens JWT.

- Contraseñas: bcrypt. Es lento a propósito y agrega una sal aleatoria, así
  dos usuarios con la misma contraseña tienen hashes distintos y un ataque
  de fuerza bruta es caro.
- Sesión: JWT firmado con HS256. El token lleva el id del usuario ("sub") y
  vence a las 8 horas, como dice la pantalla de ingreso. El servidor no
  guarda sesiones: le basta verificar la firma con JWT_SECRET.
"""

import os
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from dotenv import load_dotenv

load_dotenv()

ALGORITMO = "HS256"
HORAS_DE_SESION = 8


def _secreto() -> str:
    secreto = os.getenv("JWT_SECRET")
    if not secreto:
        raise RuntimeError("Falta JWT_SECRET en el archivo .env")
    # Con HS256 una clave corta se puede adivinar por fuerza bruta (RFC 7518).
    if len(secreto.encode("utf-8")) < 32:
        raise RuntimeError("JWT_SECRET debe tener al menos 32 caracteres")
    return secreto


def hashear_contrasena(contrasena: str) -> str:
    return bcrypt.hashpw(contrasena.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verificar_contrasena(contrasena: str, hash_guardado: str) -> bool:
    return bcrypt.checkpw(contrasena.encode("utf-8"), hash_guardado.encode("utf-8"))


def crear_token(usuario_id: int) -> str:
    ahora = datetime.now(UTC)
    datos = {
        "sub": str(usuario_id),  # el estándar JWT pide que "sub" sea texto
        "iat": ahora,
        "exp": ahora + timedelta(hours=HORAS_DE_SESION),
    }
    return jwt.encode(datos, _secreto(), algorithm=ALGORITMO)


def leer_token(token: str) -> int:
    """Devuelve el id del usuario. Lanza jwt.InvalidTokenError si el token es
    falso, está alterado o ya venció (ExpiredSignatureError es una subclase)."""
    datos = jwt.decode(token, _secreto(), algorithms=[ALGORITMO])
    return int(datos["sub"])
