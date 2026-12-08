"""Validación de lo que entra y sale de los endpoints de cuentas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class Registro(BaseModel):
    nombre: str = Field(min_length=1, max_length=80)
    correo: EmailStr
    contrasena: str = Field(min_length=8, max_length=72)

    @field_validator("nombre")
    @classmethod
    def nombre_no_vacio(cls, valor: str) -> str:
        valor = valor.strip()
        if not valor:
            raise ValueError("El nombre no puede estar vacío")
        return valor

    @field_validator("correo")
    @classmethod
    def correo_en_minusculas(cls, valor: str) -> str:
        # "Fer@Mail.com" y "fer@mail.com" son la misma cuenta.
        return valor.lower()

    @field_validator("contrasena")
    @classmethod
    def limite_de_bcrypt(cls, valor: str) -> str:
        # bcrypt solo usa los primeros 72 bytes; con tildes o emojis un
        # carácter ocupa más de un byte, por eso se cuenta en bytes.
        if len(valor.encode("utf-8")) > 72:
            raise ValueError("La contraseña es demasiado larga")
        return valor


class Login(BaseModel):
    correo: EmailStr
    contrasena: str = Field(min_length=1, max_length=72)

    @field_validator("correo")
    @classmethod
    def correo_en_minusculas(cls, valor: str) -> str:
        return valor.lower()


class UsuarioPublico(BaseModel):
    """Lo que se devuelve de un usuario: nunca el hash de la contraseña."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    nombre: str
    correo: str
    creado_en: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expira_en_horas: int
    usuario: UsuarioPublico
