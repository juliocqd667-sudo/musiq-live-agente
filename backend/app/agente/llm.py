"""Acceso al modelo de lenguaje.

El agente solo conoce la interfaz LLM: pedir una salida estructurada (router y planificador)
o abrir una sesión con herramientas (especialista). Así se prueba con un modelo guionado, sin
internet, y se puede cambiar de proveedor sin tocar el resto. La implementación real es Gemini.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from backend.app.agente.esquemas import Mensaje

T = TypeVar("T", bound=BaseModel)


class ErrorLLM(Exception):
    """El modelo no respondió o respondió algo que no se puede usar."""


@dataclass(frozen=True)
class DefinicionHerramienta:
    nombre: str
    descripcion: str
    parametros: dict  # JSON Schema de los argumentos


@dataclass
class LlamadaHerramienta:
    nombre: str
    argumentos: dict = field(default_factory=dict)
    id: str | None = None


class SesionHerramientas(Protocol):
    async def siguiente(self) -> list[LlamadaHerramienta]:
        """Pide al modelo su próximo paso: qué herramientas quiere usar."""

    def devolver(self, resultados: list[tuple[LlamadaHerramienta, dict]]) -> None:
        """Entrega al modelo el resultado de cada herramienta que pidió."""


class LLM(Protocol):
    nombre: str

    async def estructurado(self, esquema: type[T], *, sistema: str, prompt: str) -> T: ...

    def sesion(
        self, *, sistema: str, mensajes: list[Mensaje], herramientas: list[DefinicionHerramienta]
    ) -> SesionHerramientas: ...


# ── Gemini ────────────────────────────────────────────────────────────────────────────────


class LLMGemini:
    def __init__(self, api_key: str, modelo: str, temperatura: float = 0.2):
        from google import genai  # se importa aquí: las pruebas no necesitan la librería

        self._cliente = genai.Client(api_key=api_key)
        self.nombre = modelo
        self.temperatura = temperatura

    async def _generar(self, contenidos, config):
        try:
            return await self._cliente.aio.models.generate_content(
                model=self.nombre, contents=contenidos, config=config
            )
        except Exception as e:  # red, cuota, clave inválida: el agente decide qué responder
            raise ErrorLLM(f"{type(e).__name__}: {e}") from e

    async def estructurado(self, esquema: type[T], *, sistema: str, prompt: str) -> T:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=sistema,
            response_mime_type="application/json",
            response_schema=esquema,
            temperature=self.temperatura,
        )
        respuesta = await self._generar(prompt, config)
        if isinstance(respuesta.parsed, esquema):
            return respuesta.parsed
        try:
            return esquema.model_validate_json(respuesta.text or "")
        except ValidationError as e:
            raise ErrorLLM(f"Salida que no cumple {esquema.__name__}: {e}") from e

    def sesion(
        self, *, sistema: str, mensajes: list[Mensaje], herramientas: list[DefinicionHerramienta]
    ) -> "SesionGemini":
        return SesionGemini(self, sistema, mensajes, herramientas)


class SesionGemini:
    def __init__(
        self,
        llm: LLMGemini,
        sistema: str,
        mensajes: list[Mensaje],
        herramientas: list[DefinicionHerramienta],
    ):
        from google.genai import types

        self._llm = llm
        self._types = types
        self._config = types.GenerateContentConfig(
            system_instruction=sistema,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=h.nombre,
                            description=h.descripcion,
                            parameters_json_schema=h.parametros,
                        )
                        for h in herramientas
                    ]
                )
            ],
            # ANY: en cada paso el modelo debe usar una herramienta. Para terminar usa
            # «responder», así el código siempre sabe si es una respuesta o una pregunta.
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
            # El bucle lo controla el código (topes y bitácora), no la librería.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=llm.temperatura,
        )
        self._contenidos: list[Any] = [
            types.Content(
                role="user" if m.rol == "usuario" else "model",
                parts=[types.Part.from_text(text=m.texto)],
            )
            for m in mensajes
        ]

    async def siguiente(self) -> list[LlamadaHerramienta]:
        respuesta = await self._llm._generar(self._contenidos, self._config)
        if not respuesta.candidates or respuesta.candidates[0].content is None:
            raise ErrorLLM("El modelo no devolvió contenido")
        # Se guarda tal cual: Gemini necesita sus «thought signatures» en el historial.
        self._contenidos.append(respuesta.candidates[0].content)
        return [
            LlamadaHerramienta(nombre=fc.name, argumentos=dict(fc.args or {}), id=fc.id)
            for fc in respuesta.function_calls or []
        ]

    def devolver(self, resultados: list[tuple[LlamadaHerramienta, dict]]) -> None:
        partes = [
            self._types.Part.from_function_response(
                name=llamada.nombre, response=contenido, id=llamada.id
            )
            for llamada, contenido in resultados
        ]
        self._contenidos.append(self._types.Content(role="user", parts=partes))
