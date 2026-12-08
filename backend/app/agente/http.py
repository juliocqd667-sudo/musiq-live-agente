"""Cliente HTTP de las herramientas: tiempo límite, caché corta y modo grabar / demo.

- real:   llama a las API.
- grabar: llama a las API y guarda cada respuesta en agente/grabaciones/ (sin las claves).
- demo:   no sale a internet: responde con lo grabado. Sirve para la defensa si falla la red,
          y para repetir exactamente la misma ejecución.

El servicio de predicción del primer parcial nunca se graba: siempre se llama de verdad.
"""

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx

USER_AGENT = "MusiqLive/0.1 (proyecto academico)"
# Parámetros que nunca se guardan en una grabación ni forman parte de su nombre.
SECRETOS = {"apikey", "api_key", "x-api-key", "key"}


class FuenteNoDisponible(Exception):
    """La API no respondió, respondió con error o no hay grabación en modo demo."""


class ClienteHTTP:
    def __init__(
        self,
        *,
        timeout_s: float,
        modo: str = "real",
        dir_grabaciones: Path | None = None,
        transporte: httpx.AsyncBaseTransport | None = None,
        ttl_cache_s: float = 600,
    ):
        self.modo = modo
        self.dir_grabaciones = dir_grabaciones
        self.ttl_cache_s = ttl_cache_s
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cliente = httpx.AsyncClient(
            timeout=timeout_s,
            transport=transporte,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )

    async def cerrar(self) -> None:
        await self._cliente.aclose()

    @staticmethod
    def _clave(url: str, params: dict | None) -> str:
        limpios = {k: v for k, v in (params or {}).items() if k.lower() not in SECRETOS}
        texto = url + "?" + json.dumps(limpios, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(texto.encode()).hexdigest()[:16]

    def _archivo(self, clave: str) -> Path | None:
        return self.dir_grabaciones / f"{clave}.json" if self.dir_grabaciones else None

    async def get_json(
        self,
        url: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        reintentos: int = 0,
    ) -> Any:
        """GET a una API externa. Lanza FuenteNoDisponible si no hay datos que usar."""
        clave = self._clave(url, params)
        guardado = self._cache.get(clave)
        if guardado and time.monotonic() - guardado[0] < self.ttl_cache_s:
            return guardado[1]

        archivo = self._archivo(clave)
        if self.modo == "demo":
            if archivo is None or not archivo.exists():
                raise FuenteNoDisponible("modo demo sin grabación para esta consulta")
            return json.loads(archivo.read_text(encoding="utf-8"))["json"]

        for intento in range(reintentos + 1):
            try:
                respuesta = await self._cliente.get(url, params=params, headers=headers)
            except httpx.HTTPError as e:
                raise FuenteNoDisponible(f"sin conexión ({type(e).__name__})") from e
            # 503 / 429: la API está ocupada (MusicBrainz lo hace seguido); se espera y reintenta.
            if respuesta.status_code in (429, 503) and intento < reintentos:
                await asyncio.sleep(1.0 + intento)
                continue
            break
        if respuesta.status_code == 404:
            datos = None  # «no hay datos» es una respuesta válida, no un error
        elif respuesta.status_code >= 400:
            raise FuenteNoDisponible(f"respondió {respuesta.status_code}")
        else:
            try:
                datos = respuesta.json()
            except ValueError as e:
                raise FuenteNoDisponible("respondió algo que no es JSON") from e

        self._cache[clave] = (time.monotonic(), datos)
        if self.modo == "grabar" and archivo is not None:
            archivo.parent.mkdir(parents=True, exist_ok=True)
            limpios = {k: v for k, v in (params or {}).items() if k.lower() not in SECRETOS}
            archivo.write_text(
                json.dumps({"url": url, "params": limpios, "json": datos}, ensure_ascii=False),
                encoding="utf-8",
            )
        return datos

    async def post(self, url: str, *, json_: dict) -> httpx.Response:
        """POST sin caché ni grabación (servicio de predicción). Deja pasar errores de red."""
        return await self._cliente.post(url, json=json_)
