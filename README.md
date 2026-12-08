# Musiq Live: del verso al concierto

Agente de IA del **parcial final** de Tópicos y Programación Avanzada, construido sobre Musiq,
el identificador de canciones por letra del primer parcial.

Escribes un fragmento de una canción en español y Musiq Live:

1. la **identifica** con el clasificador del primer parcial (TF-IDF + Naive Bayes / KNN);
2. cuenta qué está haciendo el **artista**: su último lanzamiento, su último concierto y sus
   próximos conciertos, con enlace a las entradas;
3. si quieres ir, **planifica el viaje**: transporte, fechas, costos en bolivianos validados
   contra tu presupuesto, itinerario, previsiones (documentos, moneda, clima, feriados) y enlaces
   a vuelos, hospedaje y ruta.

Patrones agénticos: **Enrutamiento**, **Uso de herramientas**, **Paralelización** y
**Planificación**. El diseño, el diagrama, la justificación y la matriz de pruebas están en
[docs/informe_agente.md](docs/informe_agente.md).

## Cumplimiento del enunciado

| Requisito del parcial final | Dónde se cumple |
| --- | --- |
| Agente sobre la aplicación del primer parcial | Base: commit `cb91055` (etiqueta `base-primer-parcial`); agente en `backend/app/agente/` |
| El servicio de predicción original es una herramienta y su resultado real está en el flujo principal | `prediccion.py`: `identificar_cancion` llama a `POST /api/predict`. `especialista.py` no permite responder sin haberlo usado, y con confianza baja y artistas distintos obliga a preguntar |
| El LLM decide si pide información, ejecuta una operación o responde | Bucle de herramientas en `especialista.py`: `identificar_cancion`, `investigar_artista`, `planificar_viaje` y `responder(tipo = respuesta o pregunta)` |
| Validación de entradas | `agente.py` (`validar_consulta`, 422 antes de llamar al modelo) y `prediccion.py` (reglas del fragmento del primer parcial) |
| Tope de llamadas a herramientas | `params.yaml`, sección `agente`: `max_pasos: 6`, `max_herramientas: 8`, `max_revisiones_plan: 2` y tiempos límite |
| Registro de ruta, herramientas, resultados y errores | `bitacora.py` guarda un JSONL por ejecución en `registros/agente/`. Hay ejecuciones reales con Gemini en [docs/evidencias/](docs/evidencias/) |
| Al menos 2 patrones, justificados | 4 patrones: Enrutamiento (`router.py`), Uso de herramientas (`especialista.py`), Paralelización (`investigacion.py`) y Planificación (`planificacion.py`). Justificación en [docs/informe_agente.md](docs/informe_agente.md#3-patrones-aplicados) |
| Al menos 5 pruebas reproducibles: válida, otra ruta o patrón, incompleta, fuera de alcance y falla del servicio | `backend/tests/test_agente.py`, con 38 pruebas que pasan; matriz en [el informe](docs/informe_agente.md#6-matriz-de-pruebas) |
| Repositorio individual: versión base, historial de autoría e instrucciones | Esta página: [Versión base](#versión-base) y [Configurar y ejecutar](#configurar-las-claves). Historial: `git log base-primer-parcial..HEAD` |
| Informe técnico con diagrama, patrones, matriz y declaración de uso de IA | [docs/informe_agente.md](docs/informe_agente.md) |

## Versión base

Este repositorio parte de una copia exacta del proyecto grupal del primer parcial:

- Repositorio: `Clasificador-Musica-y-letra/identificador-canciones`
- Commit: `cb910559ba34c73b7b81f617df648d3e28c5218b` (main, 2 de noviembre de 2026)
- Aquí es el primer commit, con la etiqueta **`base-primer-parcial`**. Sus autores están en
  [CONTRIBUCIONES.md](CONTRIBUCIONES.md).

Todo lo que viene después de esa etiqueta es el agente. Para ver solo esos cambios:

```bash
git log --oneline base-primer-parcial..HEAD
git diff --stat base-primer-parcial
```

## Agente Musiq Live

```
backend/app/agente/
  agente.py          orquestador: valida la entrada, router, especialista, bitácora
  router.py          Enrutamiento: el LLM elige la ruta y el código aplica el umbral
  especialista.py    Uso de herramientas: bucle con topes y reglas en código
  prediccion.py      herramienta identificar_cancion → POST /api/predict (primer parcial)
  investigacion.py   Paralelización: Wikipedia, MusicBrainz, setlist.fm y Ticketmaster
  planificacion.py   Planificación: contexto real, propuesta del LLM y validador en código
  llm.py             interfaz del modelo y su implementación con Gemini
  http.py            cliente HTTP con caché y modos real / grabar / demo
  bitacora.py        registro JSONL de cada ejecución en registros/agente/
backend/app/routers/agente.py   POST /api/agente
frontend/src/pages/EnVivo.jsx   conversación con el agente (menú «En vivo»)
frontend/src/components/PanelMusiqLive.jsx   panel del artista en el resultado
backend/tests/test_agente.py    pruebas del agente
```

### Configurar las claves

Copia `.env.example` a `.env` (si no lo hiciste) y completa:

| Variable | Para qué | Cómo obtenerla |
| --- | --- | --- |
| `GEMINI_API_KEY` | El modelo del agente (obligatoria) | Gratis en [Google AI Studio](https://aistudio.google.com/apikey). La suscripción a Gemini o Google One no la incluye: es otra cosa. |
| `TICKETMASTER_API_KEY` | Próximos conciertos | Gratis en [developer.ticketmaster.com](https://developer.ticketmaster.com) (la «Consumer Key»). |
| `SETLISTFM_API_KEY` | Último concierto | Gratis en [api.setlist.fm](https://api.setlist.fm/docs/1.0/index.html). |

Sin las dos últimas, el agente funciona y avisa qué dato no pudo averiguar. Para demostrar la
ruta de viaje sin esas claves, `AGENTE_CONCIERTOS_DEMO=1` usa **conciertos de demostración**: los
recintos son reales (`backend/app/agente/demo/recintos.json`, con coordenadas y moneda), pero las
fechas y los precios son **simulados**. Cada uno lleva la fuente «Demo (simulado)»: el agente lo
dice en su respuesta, el plan lo pone en las previsiones y la web lo marca con la etiqueta
**Simulado**. No tienen enlace de entradas. Por defecto está apagado (`0`). Wikipedia,
MusicBrainz, Open-Meteo (ubicación y clima), el tipo de cambio y los feriados no necesitan clave.
El modelo principal es `gemini-3.5-flash-lite`, con respaldos si está saturado (Gemini a veces responde 503 por
picos de demanda). Se cambia con `GEMINI_MODELO`; los respaldos y los límites están en la sección `agente`
de `params.yaml`.

### Ejecutar

Igual que el proyecto base (ver [Levantar la API](#levantar-la-api) y
[Levantar el frontend](#levantar-el-frontend)). Con la API y la web corriendo:

- En http://localhost:5173, busca un fragmento: debajo del resultado aparece el panel
  **Musiq Live** con el artista, y el botón **Planear cómo ir al concierto**.
- En el menú **En vivo** está la conversación completa con el agente y su bitácora.
- Por API: `POST http://localhost:8000/api/agente` con
  `{"mensajes": [{"rol": "usuario", "texto": "<fragmento>"}]}` (documentado en
  http://localhost:8000/api/docs).

El agente llama al servicio de predicción por HTTP, en `MUSIQ_API_URL` (por defecto
`http://127.0.0.1:8000`, la misma API).

### Bitácora y modo demo

Cada ejecución queda en `registros/agente/<id>.jsonl`: ruta, llamadas al modelo, herramientas
con sus argumentos y resultados, compuertas, errores y tiempos.

Para la defensa, sin depender de la red de las API externas:

1. `AGENTE_MODO=grabar` en `.env`, y haz las consultas de la demostración: las respuestas de
   las API se guardan en `backend/app/agente/grabaciones/`, sin las claves.
2. `AGENTE_MODO=demo`: el agente usa solo lo grabado. Gemini y el clasificador siguen siendo
   reales.

### Pruebas del agente

```bash
pytest backend/tests/test_agente.py -v
```

No necesitan clave ni internet: el modelo de lenguaje es un guion, el clasificador es el real
(con el modelo provisional) y las API externas devuelven respuestas fijas.

# Proyecto base: Musiq

Identificador de canciones por letra: escribe o canta un fragmento de una canción en
español y el sistema dice cómo se llama y quién la canta.

La tarea es una clasificación de texto supervisada multiclase: cada canción del catálogo es una
clase. El fragmento pasa por un pipeline de NLP (limpieza, normalización, stop words,
stemming o lematización, n-gramas y TF-IDF) y lo clasifica un modelo KNN o Naive Bayes.

## Arquitectura

```
Entrenamiento:  dataset de Genius y LRCLIB → python -m src.pipeline → models/model.joblib
Uso:            navegador → frontend (React + Vite) → API (FastAPI) → model.joblib
                                                               └→ PostgreSQL (historial)
```

El backend carga el pipeline guardado y nunca reimplementa el preprocesamiento:
el entrenamiento y la API ejecutan exactamente el mismo código.

## Estructura del repositorio

```
src/                    Modelo
  data/                 descarga, catálogo, fragmentos, ruido simulado
  nlp/                  limpieza, normalización, filtrado, vectorización, preprocesador
  models/               KNN, Naive Bayes, líneas base, evaluación, experimentos
  pipeline.py           entrenamiento con un solo comando
backend/                API REST
  app/                  aplicación FastAPI y routers
  tests/                pruebas de la API
frontend/               interfaz en React + Vite
tests/                  pruebas del modelo y del NLP
notebooks/              análisis exploratorio y de errores
data/                   datos crudos y procesados (no se suben a Git)
models/                 modelo entrenado (no se sube a Git)
docs/                   informe técnico y documentación de la API
params.yaml             todos los parámetros del modelo y del NLP
```

## Requisitos

- Python **3.12** (spaCy todavía no garantiza versiones más nuevas)
- Node.js 20.19 o superior, para el frontend
- Docker Desktop, para PostgreSQL
- Git

## Instalación

### Windows (PowerShell)

```powershell
git clone https://github.com/juliocqd667-sudo/musiq-live-agente.git
cd musiq-live-agente
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
```

Si PowerShell bloquea la activación del entorno, ejecuta una sola vez:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Linux y macOS

```bash
git clone https://github.com/juliocqd667-sudo/musiq-live-agente.git
cd musiq-live-agente
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
```

`pip install -e .` hace que `src` y `backend` se puedan importar desde cualquier
carpeta. Sin ese paso, la API no puede cargar `model.joblib`.

## Comprobar que todo está bien

```bash
ruff check .
pytest
```

## Descargar datos y armar el catálogo

`python -m src.pipeline` lo hace solo si falta `data/processed/fragmentos.csv`. Para hacerlo
por separado, o para rehacer el catálogo si ya existe:

```bash
python -m src.data.fragmentos
```

Necesita internet y hace esto:

1. Baja de [LRCLIB](https://lrclib.net) la letra de las canciones de `canciones_demo` en
   `params.yaml` a `data/raw/canciones_demo.csv`. Son unas 300: LRCLIB limita los pedidos
   seguidos, así que la primera vez puede tardar cerca de una hora. Para sumar una canción al
   catálogo, agrega su título y artista a esa lista.
2. Baja el dataset de Genius a `data/raw/song_lyrics.csv`: completo desde Kaggle si tienes
   `~/.kaggle/kaggle.json` (o `kaggle.json` en la raíz del proyecto, sin subirlo a Git) y, si
   no, las 1000 canciones en español más vistas del espejo público en HuggingFace. Ese espejo
   pesa 9 GB, pero solo se baja lo necesario: revisa sus 32 archivos y luego pide esas letras.
   Tarda unos 20 minutos.
3. Filtra las canciones en español, limpia las marcas de Genius y escribe el catálogo de 500
   canciones (`datos.catalogo`): primero las de `canciones_demo` y después las más vistas, sin
   remixes ni versiones que repitan más de una quinta parte de los versos de otra. Con ellas
   escribe sus fragmentos de 2 líneas y la división 80 / 20 en `data/processed/fragmentos.csv`.

Si LRCLIB no responde, avisa qué canciones faltaron y sigue sin ellas: al volver a correrlo solo
pide esas, porque las letras ya descargadas no se vuelven a pedir. Si HuggingFace no responde,
el comando falla con un mensaje y `python -m src.data.fragmentos --solo-demo` arma el catálogo
únicamente con las canciones de `canciones_demo`.

Las letras y el modelo no se suben a Git. Para no depender de internet el día de una
demostración, guarda una copia de `data/` y `models/` y pégala en el clon antes de empezar.

## Notebooks

`notebooks/01_exploracion.ipynb` explora el catálogo, la limpieza de Genius y las tres pruebas;
`notebooks/02_errores.ipynb` analiza dónde falla el modelo final y por qué. Ábrelos en VS Code
o vuelve a ejecutarlos con:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploracion.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_errores.ipynb
```

Usa el catálogo real si existe `data/processed/fragmentos.csv`; si no, las canciones
inventadas de `data/ejemplo/`.

## Levantar la API

Desde la raíz del repositorio, con el entorno activado:

```bash
cp .env.example .env              # la primera vez: completa POSTGRES_PASSWORD y JWT_SECRET
docker compose up -d              # PostgreSQL, para las cuentas y el historial
python -m src.pipeline --rapido   # sin --rapido corre los experimentos; la primera vez descarga los datos
uvicorn backend.app.main:app --reload
```

Para probar sin internet, `python -m src.pipeline --rapido --sin-descargar` entrena en segundos
con canciones inventadas.

Si el puerto 5433 está ocupado en tu PC, cambia `POSTGRES_PORT` en `.env`.

La API carga `models/model.joblib` al iniciar (otra ruta con `MODELO_PATH`). Sin modelo,
arranca igual y `/api/predict` responde 503.

- Estado: http://localhost:8000/api/health
- Documentación Swagger: http://localhost:8000/api/docs

Por defecto la API acepta peticiones del frontend en `http://localhost:5173`. Para otros
orígenes, define `CORS_ORIGINS` separados por comas.

## Levantar el frontend

En otra terminal, con la API corriendo:

```bash
cd frontend
npm install
npm run dev
```

Se abre en http://localhost:5173. Usa la API en `http://localhost:8000`; para otra dirección,
define `VITE_API_URL` en `frontend/.env` (plantilla en `frontend/.env.example`).

La búsqueda por voz usa la Web Speech API del navegador: funciona en Chrome y Edge, con
internet, y necesita permiso para usar el micrófono.

## Flujo de trabajo (del proyecto grupal)

1. Actualiza `main` y crea una rama por tarea:
   `git switch main && git pull && git switch -c feat/knn-coseno`
2. Haz commits pequeños con [Conventional Commits](https://www.conventionalcommits.org/es/)
   en español: `feat(models): KNN con distancia coseno`.
   Tipos: `feat`, `fix`, `chore`, `docs`, `test`, `refactor`.
   Ámbitos: `data`, `nlp`, `models`, `pipeline`, `back`, `front`, `db`, `docs`.
3. Sube la rama y abre un pull request hacia `main` usando la plantilla.
4. Revisión: en la aplicación revisa la pareja; en el modelo, alguien del otro par.
5. Sin `force push` a `main` ni squash de todo el proyecto: se pierde la autoría.

Cada integrante configura su identidad una sola vez, con el mismo correo de su cuenta
de GitHub para que los commits se le atribuyan:

```bash
git config --global user.name "Tu Nombre"
git config --global user.email "tu-correo-de-github@ejemplo.com"
```

## Datos y derechos de autor

Las letras vienen del dataset público
[Genius Song Lyrics with Language Information](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information)
y, las de la demostración, de [LRCLIB](https://lrclib.net). Tienen derechos de autor. Por eso
las letras no se suben a Git (se descargan con un script), la aplicación y el agente nunca
muestran la letra completa y el uso es solo académico.

## Equipo

Proyecto base: ver [CONTRIBUCIONES.md](CONTRIBUCIONES.md). Agente Musiq Live: trabajo individual
del parcial final.
