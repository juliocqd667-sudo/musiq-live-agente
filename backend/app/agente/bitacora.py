"""Bitácora de cada ejecución: ruta, llamadas al modelo, herramientas, resultados y errores.

Cada ejecución se guarda como un archivo JSONL en registros/agente/ (una línea por paso) para
poder reproducirla y revisarla después. La misma información vuelve en la respuesta de la API,
y la interfaz la muestra en «Bitácora».
"""

import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path

from backend.app.agente.esquemas import PasoBitacora, ResumenBitacora

log = logging.getLogger(__name__)

MAX_TEXTO = 300  # Los textos largos se recortan: la bitácora es para revisar, no para copiar.


def _recortar(valor):
    if isinstance(valor, str):
        return valor if len(valor) <= MAX_TEXTO else valor[:MAX_TEXTO] + "…"
    if isinstance(valor, dict):
        return {k: _recortar(v) for k, v in valor.items()}
    if isinstance(valor, list | tuple):
        return [_recortar(v) for v in valor[:10]]
    return valor


class Cronometro:
    def __init__(self):
        self.inicio = time.perf_counter()

    @property
    def ms(self) -> int:
        return round((time.perf_counter() - self.inicio) * 1000)


class Bitacora:
    def __init__(self, modelo: str, directorio: Path | None = None):
        self.id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.modelo = modelo
        self.directorio = directorio
        self.ruta: str | None = None
        self.pasos: list[PasoBitacora] = []
        self._reloj = Cronometro()

    def anotar(self, tipo: str, nombre: str, detalle: dict | None = None, ms: int = 0) -> None:
        paso = PasoBitacora(tipo=tipo, nombre=nombre, detalle=_recortar(detalle or {}), ms=ms)
        self.pasos.append(paso)
        log.info("[agente %s] %s %s %s", self.id, tipo, nombre, paso.detalle)

    def resumen(self) -> ResumenBitacora:
        contar = lambda tipo: sum(p.tipo == tipo for p in self.pasos)  # noqa: E731
        return ResumenBitacora(
            id=self.id,
            ruta=self.ruta,
            modelo=self.modelo,
            pasos=self.pasos,
            llamadas_llm=contar("llm") + contar("router"),
            llamadas_herramientas=contar("herramienta"),
            errores=contar("error"),
            duracion_ms=self._reloj.ms,
        )

    def guardar(self, entrada: list[dict], salida: dict) -> Path | None:
        """Escribe la ejecución completa. Si no se puede escribir, el agente responde igual."""
        if self.directorio is None:
            return None
        try:
            self.directorio.mkdir(parents=True, exist_ok=True)
            archivo = self.directorio / f"{self.id}.jsonl"
            resumen = self.resumen()
            lineas = [
                {"evento": "inicio", "id": self.id, "modelo": self.modelo, "entrada": entrada},
                *({"evento": "paso", **p.model_dump(mode="json")} for p in resumen.pasos),
                {
                    "evento": "fin",
                    "ruta": resumen.ruta,
                    "llamadas_llm": resumen.llamadas_llm,
                    "llamadas_herramientas": resumen.llamadas_herramientas,
                    "errores": resumen.errores,
                    "duracion_ms": resumen.duracion_ms,
                    "salida": _recortar(salida),
                },
            ]
            with archivo.open("w", encoding="utf-8") as f:
                for linea in lineas:
                    f.write(json.dumps(linea, ensure_ascii=False, default=str) + "\n")
            return archivo
        except OSError:
            log.exception("No se pudo guardar la bitácora %s", self.id)
            return None
