"""Orquestador de Musiq Live.

consulta → validar entrada (código) → router (LLM + umbral en código) → especialista (bucle de
herramientas con topes) → respuesta con la canción, el informe del artista, el plan y la bitácora.
"""

from collections.abc import Callable
from datetime import date

from backend.app.agente.bitacora import Bitacora, Cronometro
from backend.app.agente.config import ConfigAgente
from backend.app.agente.especialista import Especialista, Estado
from backend.app.agente.esquemas import ConsultaAgente, RespuestaAgente
from backend.app.agente.http import ClienteHTTP
from backend.app.agente.investigacion import Investigador
from backend.app.agente.llm import LLM, ErrorLLM
from backend.app.agente.planificacion import Planificador
from backend.app.agente.router import Router

MENSAJE_FUERA_DE_ALCANCE = (
    "Eso no lo puedo hacer. Soy Musiq Live: identifico una canción a partir de un fragmento de "
    "su letra, te cuento qué está haciendo el artista y sus conciertos, y planeo tu viaje a uno. "
    "¿Tienes un fragmento de alguna canción?"
)
MENSAJE_ACLARAR = (
    "No me queda claro qué necesitas. Puedo identificar una canción si me escribes un fragmento "
    "de su letra (al menos 3 palabras), o planear tu viaje a un concierto del artista. "
    "¿Qué prefieres?"
)
MENSAJE_LLM_CAIDO = (
    "El modelo de lenguaje no respondió (puede ser la conexión o el límite de uso de la clave "
    "de Gemini). Intenta de nuevo en un momento."
)


class ConsultaInvalida(Exception):
    """La consulta no cumple las reglas de entrada: se responde 422 sin gastar el modelo."""


def validar_consulta(consulta: ConsultaAgente, config: ConfigAgente) -> None:
    mensajes = consulta.mensajes
    if len(mensajes) > config.max_mensajes:
        raise ConsultaInvalida(f"La conversación tiene más de {config.max_mensajes} mensajes.")
    if mensajes[-1].rol != "usuario":
        raise ConsultaInvalida("El último mensaje debe ser del usuario.")
    for m in mensajes:
        if not m.texto.strip():
            raise ConsultaInvalida("Hay un mensaje vacío.")
        if len(m.texto) > config.max_caracteres_mensaje:
            raise ConsultaInvalida(
                f"Cada mensaje puede tener hasta {config.max_caracteres_mensaje} caracteres."
            )


class AgenteMusiqLive:
    def __init__(
        self,
        config: ConfigAgente,
        llm: LLM,
        http: ClienteHTTP,
        hoy: Callable[[], date] = date.today,
        guardar_bitacora: bool = True,
    ):
        self.config = config
        self.llm = llm
        self.http = http
        self.router = Router(llm)
        self.especialista = Especialista(
            llm,
            http,
            config,
            Investigador(
                http,
                setlistfm_api_key=config.setlistfm_api_key,
                ticketmaster_api_key=config.ticketmaster_api_key,
                max_proximos=config.max_proximos_conciertos,
                hoy=hoy,
                conciertos_demo=config.conciertos_demo,
            ),
            Planificador(llm, http, config.referencias, config.max_revisiones_plan, hoy),
        )
        self.guardar_bitacora = guardar_bitacora

    async def cerrar(self) -> None:
        await self.http.cerrar()

    async def atender(self, consulta: ConsultaAgente) -> RespuestaAgente:
        validar_consulta(consulta, self.config)
        if hasattr(self.llm, "usados"):
            self.llm.usados = []
        bitacora = Bitacora(
            self.llm.nombre, self.config.dir_registros if self.guardar_bitacora else None
        )
        estado = Estado(mensajes=list(consulta.mensajes))
        tipo, mensaje = "error", MENSAJE_LLM_CAIDO
        try:
            reloj = Cronometro()
            ruta = await self.router.decidir(consulta.mensajes)
            bitacora.anotar("router", ruta.especialista,
                            {"confianza": ruta.confianza, "motivo": ruta.motivo}, reloj.ms)
            if ruta.confianza < self.config.umbral_router:
                bitacora.ruta = "aclarar"
                bitacora.anotar("compuerta", "umbral_del_router",
                                {"confianza": ruta.confianza, "umbral": self.config.umbral_router})
                tipo, mensaje = "pregunta", MENSAJE_ACLARAR
            elif ruta.especialista == "fuera_de_alcance":
                bitacora.ruta = "fuera_de_alcance"
                tipo, mensaje = "fuera_de_alcance", MENSAJE_FUERA_DE_ALCANCE
            else:
                bitacora.ruta = ruta.especialista
                final = await self.especialista.atender(ruta.especialista, estado, bitacora)
                tipo, mensaje = final.tipo, final.mensaje
        except ErrorLLM as e:
            bitacora.anotar("error", "llm_no_disponible", {"error": str(e)})

        # Modelos que respondieron de verdad (puede entrar un respaldo si el principal falla).
        usados = getattr(self.llm, "usados", None)
        if usados:
            bitacora.modelo = ", ".join(usados)
        respuesta = RespuestaAgente(
            tipo=tipo,
            mensaje=mensaje,
            ruta=bitacora.ruta,
            cancion=estado.cancion,
            artista=estado.informe,
            plan=estado.plan,
            bitacora=bitacora.resumen(),
        )
        bitacora.guardar(
            entrada=[m.model_dump() for m in consulta.mensajes],
            salida=respuesta.model_dump(mode="json", exclude={"bitacora"}),
        )
        return respuesta


def crear_agente(config: ConfigAgente) -> AgenteMusiqLive:
    from backend.app.agente.llm import LLMGemini

    http = ClienteHTTP(
        timeout_s=config.timeout_http_s,
        modo=config.modo_http,
        dir_grabaciones=config.dir_grabaciones,
    )
    llm = LLMGemini(
        config.gemini_api_key,
        config.modelo,
        respaldos=config.modelos_respaldo,
        timeout_s=config.timeout_llm_s,
    )
    return AgenteMusiqLive(config, llm, http)
