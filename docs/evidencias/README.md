# Evidencias: ejecuciones reales con Gemini

Bitácoras reales del 8 de diciembre de 2026, con la API levantada, el clasificador del primer
parcial (500 canciones) y Gemini real. Cada archivo tiene una línea por paso: la ruta y su
confianza, las llamadas al modelo, las herramientas con sus argumentos y resultados, los errores y
los tiempos. Para no publicar letras, el fragmento buscado aparece tapado.

| Archivo | Caso | Qué muestra |
| --- | --- | --- |
| `1_caso_valido_clasificador_real.jsonl` | Caso válido | Router → `identificar_cancion`: el clasificador real da «Cuando Nadie Ve» de Morat con probabilidad 1.0 → `investigar_artista` con 4 fuentes en paralelo (4,7 s de reloj contra 5,1 s sumados) → `responder`. |
| `2_ruta_viaje_sin_conciertos_anunciados.jsonl` | Otra ruta | Ruta `viaje`: identifica, investiga y, al no haber conciertos anunciados, responde sin inventar un plan. |
| `3_fuera_de_alcance.jsonl` | Fuera de alcance | El router lo detecta con confianza 1.0 y no se usa ninguna herramienta. |
| `4_gemini_saturado_503_error_controlado.jsonl` | Falla externa | Gemini respondió 503 en medio del bucle: el agente cierra con un mensaje claro y la bitácora guarda el error. |
| `5_demo_identificar_con_conciertos_simulados.jsonl` | Caso válido con conciertos de demostración | Con `AGENTE_CONCIERTOS_DEMO=1`: identifica «Cuando Nadie Ve» de Morat, investiga y responde con el último concierto y los próximos, avisando que las fechas y precios son simulados. |
| `6_demo_ruta_viaje_plan_validado.jsonl` | Otra ruta y patrón de Planificación | Segundo turno: «salgo de La Paz y tengo 6000 Bs». Router → viaje → `planificar_viaje`: contexto real (distancia, clima de Bogotá, feriados, tipo de cambio), propuesta del LLM y validador aprobado al primer intento: avión, Bs 5585 de 6000. |

En estas ejecuciones faltaban las claves de setlist.fm y Ticketmaster, y Wikipedia rechazó la
consulta (403, por su política de bots). La bitácora lo registra en `faltantes`, y el agente
siguió con las fuentes que sí respondieron. En las evidencias 5 y 6 los conciertos son de
demostración: el recinto es real, pero la fecha y el precio son simulados, y así lo marcan la
fuente «Demo (simulado)», el mensaje del agente y las previsiones del plan. La falla del servicio de predicción se prueba de
forma reproducible en `test_servicio_de_prediccion_caido_corta_con_un_mensaje_claro`.
