# Informe técnico — Backend 1

**Integrante:** Fernando Angulo · **Rama:** `backend1-fernando-angulo`

| Área | Tarea |
|---|---|
| Aplicación | PostgreSQL, registro y login con JWT, respuestas «¿Era esta?» e historial |
| NLP | Normalización y tokenización |
| Machine learning | KNN y líneas base |

---

## 1. NLP: normalización y tokenización

Código: `src/nlp/normalizacion.py`, `src/nlp/tokenizacion.py`.
Pruebas: `tests/test_normalizacion.py`, `tests/test_tokenizacion.py`.

El entrenamiento y la API usan la misma función `normalizar()`: el
vectorizador TF-IDF la llama dentro del pipeline que se serializa, así la
API no reimplementa el preprocesamiento.

### 1.1 Normalización paso a paso

Cada paso es una función separada; `normalizar_paso_a_paso()` devuelve el
resultado de cada uno para la vista «Analizar» del frontend.

Entrada: `Y aunque se apague la NOCHEEE, yo sigo bailando contigo 💃 https://genius.com`

| Paso | Resultado |
|---|---|
| Minúsculas | `y aunque se apague la nocheee, yo sigo bailando contigo 💃 https://genius.com` |
| URLs | `y aunque se apague la nocheee, yo sigo bailando contigo 💃` |
| Números | (sin cambios en este ejemplo) |
| Puntuación y emojis | `y aunque se apague la nocheee  yo sigo bailando contigo` |
| Letras alargadas | `y aunque se apague la noche  yo sigo bailando contigo` |
| Espacios | `y aunque se apague la noche yo sigo bailando contigo` |

### 1.2 Qué se elimina, qué se conserva y por qué

| Decisión | Justificación |
|---|---|
| Se pasa a minúsculas | «Noche» y «noche» son la misma palabra para el modelo. |
| Se eliminan URLs y emojis | No son parte de la letra; aparecen al pegar texto de redes sociales. |
| Se eliminan los números | En letras casi siempre son marcas o cifras que se escriben de varias formas («24» / «veinticuatro»). |
| Se elimina la puntuación | Un fragmento dictado por voz no la tiene: el modelo no debe depender de ella. |
| Se colapsan 3 o más letras iguales a una («nocheee» → «noche») | Se respetan las dobles del español («llorar», «carro», «leer»). Limitación conocida: «creeeer» → «crer». |
| **Las tildes se conservan** por defecto | La lematización (spaCy) las necesita para reconocer la palabra. Se quitan al final con `normalizar(texto, tildes=False)`. |
| **La «ñ» se conserva siempre** | «año» y «ano» son palabras distintas. |
| Se unifica Unicode (NFC) | Algunos textos copiados traen la tilde como un carácter aparte («o» + «´»); sin esto «corazón» serían dos palabras distintas. |

Orden de los pasos: las URLs se quitan antes que la puntuación (si no,
`https://...` dejaría basura como «https www»), y las letras alargadas
después de la puntuación para que «nocheee!!!» quede como «noche».

**Dependencia con la limpieza de Genius (Julio):** marcas como `(x2)` o
`[Coro]` se deben quitar antes de normalizar. Si llegan, la normalización
deja una «x» suelta como token (`(x2)` → `x`).

### 1.3 Tokenización y casos difíciles del dominio

Se tokeniza por palabras porque los n-gramas y TF-IDF trabajan sobre
palabras y pares de palabras. La regex `[a-záéíóúüñ]+` protege contra
texto que llegue sin normalizar (nunca devuelve signos sueltos).

| Entrada | Tokens | Caso |
|---|---|---|
| `Vamo' pa'l barrio, to' el mundo` | `vamo, pal, barrio, to, el, mundo` | Contracciones del habla: el apóstrofo se borra sin dejar espacio |
| `sí-sí-sí` | `sí, sí, sí` | Repeticiones con guion |
| `Baby, yeah, te quiero` | `baby, yeah, te, quiero` | Mezcla con inglés: las muletillas se quitan después, en stop words |
| `y aunque se apague la noche` (dictado) | igual que el texto escrito con comas | Voz sin puntuación |

`contar_palabras()` se usa en la API para validar el mínimo de 3 palabras.

---

## 2. Base de datos (PostgreSQL)

Código: `docker-compose.yml`, `backend/app/db/conexion.py`, `backend/app/db/modelos.py`.

- **PostgreSQL 16 en Docker Compose:** cualquier integrante (y el docente el
  día de la defensa) levanta la misma base con `docker compose up -d`. Se
  expone en el puerto **5433** para no chocar con un Postgres local.
- **Configuración en `.env`** (plantilla en `.env.example`); `.env` está en
  `.gitignore` para no subir contraseñas.
- **SQLAlchemy 2** con el driver psycopg 3. `obtener_sesion()` es una
  dependencia de FastAPI que abre una sesión por petición y siempre la cierra.

### Tablas

```
usuarios                          busquedas
─────────────────────             ──────────────────────────────────────
id            PK                  id                PK
nombre                            usuario_id        FK → usuarios (NULL = sin cuenta)
correo        UNIQUE              fragmento, origen (texto | voz | archivo)
contrasena_hash                   titulo, artista, probabilidad (0–1)
creado_en                         frase, candidatas (JSONB)
                                  modelo (knn | naive_bayes)
                                  respuesta (TRUE / FALSE / NULL), respondida_en
                                  creado_en
```

| Decisión | Justificación |
|---|---|
| La respuesta «¿Era esta?» va en la misma fila de la búsqueda | Es una sola por búsqueda; el historial sale con una sola consulta sin JOIN. |
| `usuario_id` puede ser NULL | Buscar no requiere cuenta; esas búsquedas igual sirven para métricas. |
| `candidatas` en JSONB | Siempre se leen junto con la búsqueda, nunca por separado. |
| Restricciones en la base (`CHECK`) | Aunque falle la validación de la API, la base no acepta un origen inválido ni una probabilidad fuera de 0–1. |
| No se guarda la letra de las canciones | Derechos de autor: solo el fragmento del usuario y la frase que coincidió. |
| Borrar un usuario borra su historial (`ON DELETE CASCADE`) | No quedan búsquedas huérfanas con datos de una cuenta eliminada. |

---

## 3. Registro y login con JWT

Código: `backend/app/auth/`, `backend/app/routers/auth.py`. Pruebas: `backend/tests/test_auth.py`.

- **Contraseñas con bcrypt:** agrega una sal aleatoria (dos usuarios con la
  misma contraseña tienen hashes distintos) y es lento a propósito contra
  fuerza bruta. En la base solo queda el hash (`$2b$...`).
- **Sesión con JWT (HS256):** el token lleva el id del usuario (`sub`) y vence
  a las **8 horas**, como indica la pantalla de ingreso. El servidor no guarda
  sesiones: verifica la firma con `JWT_SECRET`, que debe tener al menos 32
  caracteres (con HS256 una clave corta se adivina por fuerza bruta).
- **El login responde igual** si el correo no existe o si la contraseña es
  incorrecta, y tarda lo mismo (se compara contra un hash falso). Así no se
  puede averiguar qué correos están registrados.
- **La contraseña se valida en bytes** (máx. 72), porque bcrypt ignora lo que
  pasa de 72 bytes y una «ñ» ocupa 2.
- Dos dependencias reutilizables: `usuario_actual` (exige cuenta) y
  `usuario_opcional` (la predicción funciona sin cuenta, pero si hay token
  la búsqueda se guarda en el historial).

## 4. Historial y respuestas «¿Era esta?»

Código: `backend/app/historial/`, `backend/app/routers/historial.py`. Pruebas: `backend/tests/test_historial.py`.

- La lógica (`servicio.py`) está separada de los endpoints: la predicción
  llama a `guardar_busqueda()` directamente y se prueba sin HTTP.
- `/api/predict` y `/api/predict/batch` guardan cada búsqueda con
  `registrar_busqueda()` y devuelven `busqueda_id`. **Si Postgres está caído la
  búsqueda responde igual** con `busqueda_id: null`, porque buscar no necesita
  cuenta. Cuentas e historial responden 503 con un mensaje claro, no 500.
- La respuesta **se puede cambiar** (PUT reemplaza, no agrega otra).
- Si se responde una búsqueda **de otro usuario**, la API devuelve el mismo
  404 que si no existiera: no revela qué ids existen.
- El resumen («5 búsquedas · 4 con respuesta · 3 acertó») siempre es del
  historial completo, aunque la lista esté filtrada.
- `acierto_con_usuarios_reales()` calcula la tarjeta «Con usuarios reales» del
  panel de métricas (campo `usuarios_reales` de `GET /api/metrics`), total y por origen. Sin respuestas devuelve `None`, no
  0 %: «sin datos» no es «0 % de acierto».

## 5. Documentación de endpoints

Todos devuelven JSON. Los marcados con 🔒 requieren la cabecera
`Authorization: Bearer <token>`. FastAPI genera además la documentación
interactiva (Swagger) en `/api/docs`.

| Método | Ruta | Cuerpo / parámetros | Respuesta | Errores |
|---|---|---|---|---|
| POST | `/api/auth/registro` | `{nombre, correo, contrasena}` | 201 · `{access_token, token_type, expira_en_horas, usuario}` | 409 correo repetido · 422 datos inválidos |
| POST | `/api/auth/login` | `{correo, contrasena}` | 200 · igual que registro | 401 «Correo o contraseña incorrectos» |
| GET 🔒 | `/api/auth/yo` | — | 200 · `{id, nombre, correo, creado_en}` | 401 sin token, inválido o vencido |
| GET 🔒 | `/api/historial` | `filtro` = todas, texto, voz, archivo, acerto, no_era, sin_responder · `limite` 1–100 (20) · `desde` ≥ 0 | 200 · `{resumen, total_filtrado, busquedas}` | 401 · 422 parámetro inválido |
| PUT 🔒 | `/api/historial/{id}/respuesta` | `{era_esta: true \| false}` | 200 · la búsqueda actualizada | 401 · 404 no existe o es ajena · 422 |

---

## 6. KNN y líneas base

Código: `src/models/knn.py`, `src/models/lineas_base.py`,
`src/models/comparar_knn.py`. Pruebas: `tests/test_knn.py`,
`tests/test_lineas_base.py`.

Reproducir: `python -m src.models.comparar_knn`

### 6.1 Cómo funciona KNN por dentro

1. Cada fragmento del catálogo se convierte en un vector TF-IDF.
2. Para un fragmento nuevo se calcula su vector y la **distancia coseno**
   contra todos los fragmentos del catálogo. KNN no aprende parámetros:
   guarda los vectores y compara al predecir.
3. Los *k* fragmentos más cercanos votan por su canción (con
   `weights="distance"`, el más cercano vota más fuerte).
4. La probabilidad de cada canción es su parte de los votos.

**Por qué KNN es adecuado:** el usuario escribe un pedazo de una letra que
sí está en el catálogo, así que buscar el fragmento más parecido es
exactamente el problema.

**Integración:** el pipeline tiene los pasos `prep` (`TextPreprocessor`), `tfidf`
y `modelo`, el formato que espera `models/model.joblib`. Sus parámetros salen de
`params.yaml`, y la grilla de k y pesos es la misma de `src/models/experiments.py`.

**Por qué distancia coseno:** compara la dirección de los vectores y no su
largo, así un fragmento de 4 palabras puede parecerse a uno de 6.

**Top-5 de candidatas:** KNN solo da votos a las canciones de sus *k*
vecinos; con k = 1 habría una sola candidata. Las canciones se ordenan por
probabilidad y, a igual probabilidad, por la distancia a su fragmento más
cercano, así las candidatas extra son las más parecidas y no unas al azar.
`Predictor.predecir` usa el mismo criterio al responder en `/api/predict`.

### 6.2 Líneas base

| Línea base | Qué hace | Para qué sirve |
|---|---|---|
| Siempre la misma canción | Predice la canción con más fragmentos (`DummyClassifier`, estrategia `prior`) | Es el piso: con N canciones acierta ≈ 1 de cada N (con 500, 0,2 %) |
| Búsqueda literal | Sin ML: elige la canción cuyo fragmento comparte más palabras con el texto | Mide qué aporta TF-IDF frente a un Ctrl+F |

### 6.3 Datos y protocolo (provisional)

Mientras no exista el catálogo real se usan **10 canciones inventadas**
(`data/ejemplo/letras_ejemplo.csv`, sin letras reales por derechos de
autor), dos por artista para medir el acierto de artista. Cada verso se
corta en ventanas de 6 palabras que avanzan de a 2 (130 fragmentos).

- División entrenamiento / prueba 80 / 20 (`params.yaml`), **estratificada** y
  con **semilla 42**: 104 fragmentos para entrenar y 26 para probar. La prueba no
  se usa para ajustar nada.
- Ajuste de hiperparámetros con **validación cruzada estratificada de 5
  pliegues** sobre entrenamiento: k ∈ {1, 3, 5, 10}, pesos ∈ {uniform, distance},
  n-gramas ∈ {(1,1), (1,2)}.
- **Fuga de datos detectada:** con ventanas que avanzan de a 1 palabra, un
  fragmento de prueba comparte 5 de sus 6 palabras con uno de
  entrenamiento y el acierto subía artificialmente a 94,6 % (medido con la primera
  versión, sin `TextPreprocessor`). Por eso se usa paso 2.

### 6.4 Resultados en prueba (datos de ejemplo)

Preprocesamiento de `params.yaml` (lematización y solo muletillas). Mejores
parámetros: k = 1, pesos uniformes, unigramas · acierto en validación cruzada
68,3 %.

| Modelo | Top-1 | Top-5 | Artista |
|---|---|---|---|
| Siempre la misma canción | 15,4 % | 61,5 % | 26,9 % |
| Búsqueda literal | 73,1 % | 84,6 % | 76,9 % |
| **KNN** | **69,2 %** | **84,6 %** | 73,1 % |

**Interpretación:** KNN supera ampliamente al piso, pero con estos datos **no
supera a la búsqueda literal**. La diferencia es de 1 fragmento de 26, así que
con tan pocos datos no permite concluir que uno sea mejor que el otro. Falta
repetir la comparación con el catálogo real y con las pruebas con ruido y con
micrófono, que es donde se espera que TF-IDF aporte; hasta medirlo es una
hipótesis. Con 10 canciones el top-5 del piso es alto porque 5 de 10 es la mitad
del catálogo.

### 6.5 Análisis de errores de KNN

KNN falla en **8 de los 26** fragmentos de prueba:

| Fragmento | Real | Predicha |
|---|---|---|
| contando las olas que no van | Faro de Papel | Luna Tardía |
| olas que no van a volver | Faro de Papel | Luna Tardía |
| la escondí debajo de mi cama | Caja Azul | Calle de Arena |
| la abro despacio y vuelve la | Caja Azul | Río Abajo |
| y un plato de pescado para | Calle de Arena | Ventanas Abiertas |
| me espera con la mesa servida | Calle de Arena | Río Abajo |
| lleva tu nombre pintado en el | Corazón de Tren | Domingo Gris (mismo artista) |
| pero hoy me quedo pensando en | Domingo Gris | Luna Tardía |

**Hipótesis:** con k = 1 decide un solo vecino, y varios de estos fragmentos
tienen muchas palabras comunes («que», «no», «de», «me»), que pueden acercarlos a
otra canción.

**La hipótesis se probó y no se confirmó** quitando las palabras comunes con la
lista de spaCy, sobre la misma división:

| Reducción | Stop words | Validación cruzada | Top-1 en prueba | Top-5 en prueba |
|---|---|---|---|---|
| Lematización | Muletillas | 68,3 % | 69,2 % | 84,6 % |
| Lematización | spaCy + muletillas | 66,5 % | 69,2 % | 84,6 % |
| Stemming | Muletillas | 70,3 % | 69,2 % | 84,6 % |
| Stemming | spaCy + muletillas | 66,5 % | 73,1 % | 92,3 % |

Quitarlas baja el acierto en validación cruzada en los dos casos, y en prueba las
diferencias son de 1 fragmento o de un solo cruce. Con 10 canciones no se puede
afirmar que la lista de spaCy ayude. Es coherente con la decisión del prototipo de
quitar solo muletillas, porque palabras como «yo» o «se» ayudan a reconocer la
frase. La elección final sale de los experimentos con el catálogo real.

---

## 7. Pruebas automatizadas

Pruebas con pytest (`python -m pytest -q`), sin Docker: las de base de datos y
endpoints usan SQLite en memoria. Además se verificó el flujo completo contra el
PostgreSQL real de Docker.

| Archivo | Qué cubre |
|---|---|
| `test_normalizacion.py`, `test_tokenizacion.py` | Cada paso, casos difíciles, texto vacío, Unicode |
| `test_modelos.py` | Correo único, restricciones, borrado en cascada |
| `test_auth.py` | Hash con sal, registro, login, token vencido, alterado o con otra clave |
| `test_historial.py` | Filtros, paginación, resumen, respuesta ajena, métrica con usuarios reales |
| `test_integracion.py` | De punta a punta: búsqueda, historial, «¿Era esta?», métricas, y la API con la base caída |
| `test_knn.py`, `test_lineas_base.py` | Pasos del pipeline, top-5, serialización, KNN dentro de `Predictor`, líneas base |

## 8. Uso de asistentes de IA

Se usó Claude (Anthropic) como asistente de programación para proponer
código, pruebas y redacción de este informe. Los commits donde participó
llevan la línea `Co-Authored-By: Claude`. Todo el código fue revisado,
ejecutado y probado por el integrante, quien puede explicarlo y modificarlo.
