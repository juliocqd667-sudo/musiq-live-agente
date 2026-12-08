# Informe técnico: Musiq Live, del verso al concierto

Parcial final de Tópicos y Programación Avanzada: un agente de IA con patrones de diseño
agénticos sobre la aplicación del primer parcial.

- **Estudiante:** Julio (GitHub `juliocqd667-sudo`)
- **Repositorio:** https://github.com/juliocqd667-sudo/musiq-live-agente
- **Versión base:** proyecto grupal Musiq,
  `Clasificador-Musica-y-letra/identificador-canciones`, commit `cb91055` (main, 2 nov 2026).
  En este repositorio es el primer commit, con la etiqueta `base-primer-parcial`. Todo lo que
  viene después es el agente.

## 1. Caso de uso

Musiq identifica una canción en español a partir de un fragmento de su letra. Un clasificador
TF-IDF + Naive Bayes / KNN, entrenado con 500 canciones, hace la identificación. El primer parcial
terminaba ahí: «esta es la canción». Musiq Live sigue desde ese punto:

1. **Identifica** la canción con el servicio de predicción original (`POST /api/predict`).
2. **Investiga al artista** en cuatro fuentes a la vez: quién es, su último lanzamiento, su
   último concierto y sus próximos conciertos, con lugar, precio y enlace a las entradas.
3. **Planifica el viaje** al concierto si el usuario quiere ir. Arma el transporte, las fechas,
   los costos en bolivianos, el itinerario, las previsiones (documentos, moneda, clima y feriados)
   y los enlaces a entradas, vuelos, hospedaje y ruta. Un validador escrito en código revisa el
   plan.

**Por qué es un agente y no un prompt.** Un prompt no puede consultar el clasificador ni
saber hoy qué conciertos hay anunciados. Tampoco puede comprobar que un bus de 45 horas llega a
tiempo. El agente decide en cada paso qué hacer: preguntar lo que falta, usar una herramienta o
responder. El código pone los datos reales y las reglas, y además verifica cada cosa que se puede
verificar.

## 2. Diagrama del flujo

```mermaid
flowchart TD
    U([Usuario: fragmento o pedido]) --> V{Validar entrada<br/>código}
    V -- inválida --> E422[422 con el motivo]
    V -- válida --> R[Router · LLM<br/>salida estructurada Ruta]
    R --> UMB{confianza ≥ 0.6?<br/>código}
    UMB -- no --> ACL[Pide aclaración]
    UMB -- sí --> RUTA{especialista}
    RUTA -- fuera_de_alcance --> FA[Mensaje fijo, sin herramientas]
    RUTA -- identificar / viaje --> B[Especialista · bucle de herramientas<br/>máx. 6 pasos y 8 herramientas]
    B --> T1[identificar_cancion<br/>POST /api/predict · clasificador del 1er parcial]
    T1 -- servicio caído --> G[Compuerta: mensaje claro y fin]
    T1 --> D{artista_seguro?}
    D -- no --> P[responder: pregunta cuál de las candidatas]
    D -- sí --> T2[investigar_artista · Paralelización]
    T2 --> W[Wikipedia] & M[MusicBrainz] & S[setlist.fm] & TM[Ticketmaster]
    W & M & S & TM --> INF[Informe del artista]
    INF -- ruta identificar --> RESP[responder]
    INF -- ruta viaje --> F{¿origen y presupuesto<br/>dichos por el usuario?<br/>código}
    F -- no --> P2[responder: pregunta lo que falta]
    F -- sí --> T3[planificar_viaje · Planificación]
    T3 --> CTX[Contexto en paralelo: ubicación, tipo de cambio, feriados, clima]
    CTX --> PR[LLM propone PropuestaViaje]
    PR --> VAL{Validador en código}
    VAL -- problemas y quedan revisiones --> COR[LLM corrige] --> VAL
    VAL -- válido o sin revisiones --> RESP
    RESP --> OUT([Mensaje + canción + informe + plan + bitácora])
```

## 3. Patrones aplicados

| Patrón | Dónde está | Por qué hace falta |
| --- | --- | --- |
| **Enrutamiento** | `backend/app/agente/router.py`, umbral en `agente.py` | Hay dos tareas distintas, identificar y planificar un viaje, con herramientas y reglas diferentes. Lo que no es de música no debe gastar herramientas. El LLM clasifica con una salida estructurada `Ruta`, y el **código** aplica el umbral de confianza: con menos de 0.6 se pide una aclaración en vez de adivinar. |
| **Uso de herramientas** | `especialista.py` | El LLM elige en cada paso entre `identificar_cancion`, `investigar_artista`, `planificar_viaje` y `responder` (function calling de Gemini en modo `ANY`). El bucle lo controla el código, con topes de pasos y de herramientas y una regla por herramienta. El servicio de predicción original es la primera herramienta y su resultado real guía el flujo: con confianza baja y artistas distintos, el agente pregunta. |
| **Paralelización** | `investigacion.py` (`Investigador.investigar`) | Las cuatro fuentes no dependen entre sí. `asyncio.gather` las consulta a la vez: el tiempo total es el de la más lenta, no la suma (la bitácora guarda `segundos_reloj` y `segundos_sumados`). Si una fuente falla, las demás siguen y el informe dice qué faltó. |
| **Planificación** | `planificacion.py` (`Planificador.planificar`, `validar`) | Un viaje tiene restricciones que se cruzan: fechas, horas de viaje, precio de la entrada y presupuesto. El LLM propone un plan como salida estructurada. Un **validador en código** revisa fechas, hora de llegada, transporte posible, costos mínimos, entrada y presupuesto, y le devuelve los problemas para que corrija, hasta 2 veces. El modelo nunca suma ni calcula fechas: el total y las distancias los calcula el código. |

## 4. Herramientas

Todas son propias, definidas en `especialista.py` con su JSON Schema.

| Herramienta | Qué hace | Reglas que aplica el código |
| --- | --- | --- |
| `identificar_cancion(texto)` | Llama por HTTP a `POST /api/predict`, el modelo real del primer parcial. | Valida el fragmento con las reglas del primer parcial (`error_del_texto`). Si el servicio no responde o devuelve 5xx, se activa la compuerta: mensaje fijo y fin, sin más herramientas. Calcula `artista_seguro`. |
| `investigar_artista(artista)` | Wikipedia, MusicBrainz, setlist.fm y Ticketmaster en paralelo. | Solo acepta artistas que el clasificador devolvió en esa ejecución. Con confianza baja y candidatas de distintos artistas, solo acepta el que el usuario eligió. Descarta homónimos y bandas tributo. |
| `planificar_viaje(origen, presupuesto_bs, numero_concierto)` | Contexto real, propuesta del LLM y validador. | El origen y el presupuesto deben aparecer en lo que escribió el usuario: el modelo no puede inventarlos. Exige que antes se haya investigado al artista. El presupuesto debe estar entre 1 y 100 000 Bs. |
| `responder(tipo, mensaje)` | Termina el turno con una respuesta o una pregunta. | No acepta una «respuesta» sin haber usado el clasificador. En la ruta viaje, tampoco sin haber hecho un plan. |

## 5. Validaciones, límites y bitácora

- **Entrada:** de 1 a 20 mensajes, de hasta 1000 caracteres cada uno, sin mensajes vacíos y el
  último del usuario. Si no cumple, la API responde 422 antes de llamar al modelo.
- **Límites** (`params.yaml`, sección `agente`): 6 pasos por especialista, 8 herramientas por
  consulta, 2 revisiones del plan y 10 s por API externa. Si se llega a un tope, el código
  responde con lo que ya averiguó.
- **Bitácora:** cada ejecución se guarda en `registros/agente/<id>.jsonl`, con una línea por paso:
  la ruta y su confianza, cada llamada al modelo, cada herramienta con sus argumentos y su
  resultado, las compuertas, los errores y los tiempos. La misma bitácora vuelve en la respuesta
  y la web la muestra.
- **Reproducibilidad:** con `AGENTE_MODO=grabar`, las respuestas de las API se guardan sin las
  claves. Con `AGENTE_MODO=demo` se reproducen sin internet. Las pruebas no necesitan clave ni
  red: usan un modelo guionado y respuestas fijas.

## 6. Matriz de pruebas

Están en `backend/tests/test_agente.py`. Se ejecutan con
`pytest backend/tests/test_agente.py`.

| # | Caso del enunciado | Prueba | Entrada | Resultado esperado y obtenido |
| --- | --- | --- | --- | --- |
| 1 | Caso válido con el clasificador | `test_caso_valido_usa_el_clasificador_e_investiga_al_artista` | Fragmento «guardé tu risa en una caja azul» | El clasificador real da «Ventana Azul» de Mara Sol. Se consultan las 4 fuentes, se descarta la banda tributo y la bitácora queda en JSONL. ✅ |
| 2 | Otra ruta y otro patrón | `test_ruta_viaje_planifica_y_el_validador_hace_corregir` | «salgo de La Paz y tengo 6000 Bs» | Ruta viaje. El plan en bus llega tarde y el validador lo rechaza. El LLM corrige a avión y el plan queda válido, con 1 revisión, el total sumado por el código y los enlaces. ✅ |
| 3 | Información incompleta | `test_incompleto_no_inventa_el_origen_y_pregunta`, `test_sin_fragmento_no_responde_sin_el_clasificador` | Quiere ir, pero no dice desde dónde ni cuánto gasta, o no da fragmento | El código rechaza el origen inventado y el agente pregunta. Sin fragmento, no puede responder sin el clasificador. ✅ |
| 4 | Fuera de alcance | `test_fuera_de_alcance_responde_sin_usar_herramientas` | «hazme la tarea de cálculo» | Mensaje fijo, 0 herramientas y 0 consultas externas. ✅ |
| 5 | Falla del servicio de predicción | `test_servicio_de_prediccion_caido_corta_con_un_mensaje_claro` (sin conexión y 503) | Fragmento válido con el servicio caído | Compuerta: mensaje claro, ninguna otra herramienta y la bitácora con `prediccion_no_disponible`. ✅ |
| 6 | Guardrail del artista | `test_solo_investiga_artistas_que_devolvio_el_clasificador` | El modelo pide «Shakira» | Rechazado: no está entre las candidatas. ✅ |
| 7 | Decisión por confianza | `test_confianza_baja_con_artistas_distintos_obliga_a_preguntar`, `test_si_el_usuario_elige_el_artista_se_investiga` | Confianza baja, dos artistas | Pregunta, y si el usuario ya eligió, investiga. ✅ |
| 8 | Topes | `test_tope_de_herramientas_corta_el_bucle`, `test_tope_de_pasos_corta_el_bucle` | Modelo en bucle | Se corta en el tope y responde con lo averiguado. ✅ |
| 9 | Umbral del router | `test_poca_confianza_del_router_pide_aclaracion` | Confianza 0.3 | Pide aclaración sin herramientas. ✅ |
| 10 | Paralelización | `test_las_fuentes_se_consultan_en_paralelo`, `test_una_fuente_caida_no_tumba_a_las_demas` | 6 consultas de 0,3 s; Ticketmaster caído | Tarda menos de 1 s en vez de 1,8 s, y el informe sale igual con lo que faltó. ✅ |
| 11 | Validación de entrada | `test_entrada_invalida_es_422_sin_llamar_al_modelo` (5 casos), `test_sin_clave_de_gemini_responde_503` | Conversación vacía, demasiado larga, etc. | 422, o 503 si falta la clave. ✅ |
| 12 | Validador del plan | `test_validador_*` (10 casos) | Fechas pasadas o mal escritas, llegada tarde, entrada barata, sin presupuesto… | Cada problema detectado por el código. ✅ |

| 13 | Conciertos de demostración | `test_conciertos_demo_son_repetibles_futuros_y_estan_marcados`, `test_sin_claves_el_modo_demo_avisa_y_no_consulta_esas_api`, `test_el_modelo_recibe_la_fuente_simulada_para_poder_avisarla`, `test_plan_con_concierto_simulado_lo_avisa_y_no_inventa_enlace_de_entradas` | Sin claves de setlist.fm ni Ticketmaster, con `AGENTE_CONCIERTOS_DEMO=1` | Fechas repetibles y futuras, fuente «Demo (simulado)», sin enlaces de entradas, aviso en el informe, en el mensaje y en el plan. Apagado por defecto. ✅ |
| 14 | Ubicación del origen | `test_sin_pais_el_origen_es_la_ciudad_mas_poblada` | «La Paz» (el geocodificador trae primero la de México) | Sin país, se elige La Paz, Bolivia; con «La Paz, México», la de México. ✅ |

Resultado: **38 pruebas del agente aprobadas**, más las 267 del proyecto base (305 en total).

**Ejecuciones reales con Gemini** (8 dic 2026), guardadas en [evidencias/](evidencias/): caso válido
con el clasificador real («Cuando Nadie Ve», Morat, probabilidad 1.0), ruta viaje, fuera de
alcance, y un 503 de Gemini manejado con un mensaje claro. Con los conciertos de demostración
(evidencias 5 y 6), la ruta viaje completa: identifica la canción, investiga al artista y arma un
plan validado de La Paz a Bogotá en avión (3172 km, Bs 5585 de un presupuesto de Bs 6000) con el
clima, los feriados y el tipo de cambio reales. La fecha y el precio del concierto son simulados,
y así lo dicen la respuesta y el plan.

## 7. Limitaciones

- Los costos de transporte, hospedaje y comida son referencias en `params.yaml`, no tarifas en
  vivo. El validador las usa como mínimo razonable, y los enlaces llevan a los precios reales.
- Los próximos conciertos dependen de Ticketmaster, que no cubre todos los países. Sin esa clave,
  el agente avisa que no pudo consultar los conciertos. Para la demostración se puede activar
  `AGENTE_CONCIERTOS_DEMO=1`: recintos reales con fechas y precios simulados, siempre marcados
  como simulados y sin enlace de entradas. No son fechas reales del artista.
- Gemini a veces responde 503 por picos de demanda. Cada llamada tiene un tiempo límite, se
  reintenta y luego se pasa a un modelo de respaldo (`modelos_respaldo` en `params.yaml`). Si
  ninguno responde, el agente lo dice y la bitácora guarda el error.
- Wikipedia puede rechazar consultas automáticas (403) si el User-Agent no trae los datos de
  contacto que pide su política de bots. El informe sale igual con las otras fuentes.
- Algunos nombres de artistas del catálogo perdieron sus tildes al descargarse. La comparación
  sin tildes y con margen lo tolera, y el agente escribe el nombre corregido.

## 8. Declaración de uso de asistentes de IA

- **Gemini** (Google) es el modelo de lenguaje que usa el agente en ejecución: el router, el
  especialista y el planificador.
- **Claude Code** (Anthropic, modelo Claude Opus 5.5) se usó como asistente de programación.
  Ayudó a mejorar la propuesta, revisar el enunciado y los videos del docente, escribir el
  código del agente, la web, las pruebas y este informe. Los commits donde participó lo dicen con
  `Co-Authored-By`.
- El estudiante propuso la idea (del verso al concierto y las previsiones del viaje), eligió los
  patrones y el proveedor del modelo, y revisó y probó el resultado.
