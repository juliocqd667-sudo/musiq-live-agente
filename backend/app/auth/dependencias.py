"""Dependencias de FastAPI para saber quién hace la petición.

El frontend manda el token en la cabecera:  Authorization: Bearer <token>

- UsuarioActual: el endpoint exige cuenta (historial, responder "¿Era esta?").
- UsuarioOpcional: el endpoint funciona sin cuenta, pero si hay token se usa
  (la predicción: buscar no necesita cuenta, pero si hay sesión se guarda en
  el historial).
"""

from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app.auth.seguridad import leer_token
from backend.app.db.conexion import SesionDB
from backend.app.db.modelos import Usuario

# auto_error=False: si no hay cabecera devolvemos nuestro propio mensaje.
_bearer = HTTPBearer(auto_error=False)


def _no_autorizado(detalle: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detalle,
        headers={"WWW-Authenticate": "Bearer"},
    )


def usuario_opcional(
    credenciales: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    db: SesionDB,
) -> Usuario | None:
    if credenciales is None:
        return None
    # "from None": el detalle del error de PyJWT no le sirve al cliente.
    try:
        usuario_id = leer_token(credenciales.credentials)
    except jwt.ExpiredSignatureError:
        raise _no_autorizado("La sesión venció, vuelve a ingresar") from None
    except jwt.InvalidTokenError:
        raise _no_autorizado("Token inválido") from None
    usuario = db.get(Usuario, usuario_id)
    if usuario is None:
        # El token es válido pero la cuenta ya no existe.
        raise _no_autorizado("Token inválido")
    return usuario


UsuarioOpcional = Annotated[Usuario | None, Depends(usuario_opcional)]


def usuario_actual(usuario: UsuarioOpcional) -> Usuario:
    if usuario is None:
        raise _no_autorizado("Necesitas ingresar para hacer esto")
    return usuario


UsuarioActual = Annotated[Usuario, Depends(usuario_actual)]
