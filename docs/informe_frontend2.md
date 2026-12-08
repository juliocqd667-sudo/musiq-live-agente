# Informe técnico — Frontend 2

**Integrante:** Julio (`juliocqd667-sudo`) · **Rama:** `frontend2-julio`

| Área | Tarea |
|---|---|
| NLP y datos | Descarga del dataset de Genius desde Kaggle (con respaldo en HuggingFace), filtrado a español, armado del catálogo de 500 canciones y fragmentos de 2 líneas, división 80/20 estratificada por canción y limpieza de marcas de Genius |
| Machine learning | Métricas de evaluación (`top-1`, `top-5`, `artista`), protocolo de las tres pruebas (prueba limpia, prueba con errores y prueba con usuarios reales) y análisis exploratorio (`notebooks/01_exploracion.ipynb`) |
| Aplicación | Pantallas de registro e ingreso (`/ingreso`), historial con filtros y paginación (`/historial`), vista paso a paso de NLP (`/analizar`) y panel de métricas y catálogo (`/metricas`) |

---

## 1. Datos, catálogo y fragmentos

Código: `src/data/descarga.py`, `src/data/fragmentos.py`, `src/data/catalogo.py`.
Parámetros: sección `datos` y `entrenamiento` de `params.yaml`.
Pruebas: `tests/test_datos.py`. Notebook: `notebooks/01_exploracion.ipynb`.

### 1.1 Fuente y flujo de un solo comando

Las letras provienen del dataset público de Kaggle
[Genius Song Lyrics with Language Information](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information)
(`carlosgdcj/genius-song-lyrics-with-language-information`). Por derechos de autor y
tamaño, ni `data/raw/song_lyrics.csv` ni `data/processed/fragmentos.csv` se suben a Git:
se regeneran automáticamente al ejecutar el comando único de entrenamiento:

```bash
python -m src.pipeline
```

Si `data/processed/fragmentos.csv` todavía no existe, `src.pipeline` invoca automáticamente
a `src.data.fragmentos` y `src.data.descarga`, que usa `~/.kaggle/kaggle.json` (o las
variables `KAGGLE_USERNAME` y `KAGGLE_KEY`) si están disponibles, o descarga los bloques
en español desde el espejo público del mismo dataset en HuggingFace
(`Dr3dre/Genius-song-lyrics-cleaned`) sin requerir configuración manual. También puede
ejecutarse por separado con `python -m src.data.fragmentos`.

### 1.2 Criterios de construcción del catálogo y prevención de fuga de datos

| Paso | Regla | Justificación |
|---|---|---|
| Lectura por lotes (`chunksize=50_000`) | Filtra `language == "es"` y descarta `tag == "misc"`, traducciones y listas (`tracklist`) | Permite procesar el archivo crudo sin agotar la memoria RAM y evita entradas que no son canciones. |
| Limpieza previa (`limpiar_marcas`) | Quita `[Coro]`, `[Verso 1: ...]`, `(x2)`, encabezados `Contributors...Lyrics` y cierres `Embed` | Evita que el modelo aprenda metadatos de la página de Genius en lugar de la letra real. |
| Fragmentos de 2 líneas (`lineas_por_fragmento: 2`) | Agrupa pares de versos consecutivos con al menos 3 palabras (`api.min_palabras`) y hasta 1000 caracteres | Un solo verso suele ser muy corto o ambiguo; dos versos representan el tamaño natural de un recuerdo o dictado. |
| Desduplicación dentro de cada canción | Normaliza minúsculas, tildes y puntuación al comparar fragmentos y conserva solo la primera aparición | Si un estribillo repetido (incluso con otra puntuación o mayúsculas) quedara a la vez en `train` y en `test`, habría fuga de datos y el acierto sería artificialmente alto. |
| Mínimo de fragmentos (`min_fragmentos: 10`) | Canciones con menos de 10 fragmentos distintos se descartan | Garantiza al menos 8 fragmentos para entrenar (5 pliegues de validación cruzada) y 2 para probar en cada canción. |
| Selección (`catalogo: 500`) | Las 500 canciones en español más vistas (`views`) que cumplen los requisitos | Define las 500 clases del clasificador supervisado multiclase. |
| División 80 / 20 por canción (`test_size: 0.2`, `semilla: 42`) | `dividir_por_cancion` separa 80 % `train` y 20 % `test` dentro de cada canción | Todas las canciones del catálogo existen en entrenamiento y todas se evalúan con fragmentos no vistos en prueba. |

### 1.3 Resumen exploratorio del catálogo real (`notebooks/01_exploracion.ipynb`)

- **Tamaño del catálogo:** 500 canciones en español, **10 457 fragmentos** de 2 líneas sin duplicados.
- **Valores faltantes:** 0 valores nulos y 0 cadenas vacías en `titulo`, `artista`, `fragmento` y `particion` dentro de `data/processed/fragmentos.csv`.
- **Distribución de clases:** todas las canciones tienen al menos 10 fragmentos distintos (mediana ~19 fragmentos por canción), manteniendo la proporción 80 % entrenamiento / 20 % prueba dentro de cada clase.
- **Largo de textos y palabras frecuentes:** el notebook documenta los cuartiles de longitud en caracteres y número de palabras antes y después de filtrar stop words y muletillas, mostrando cómo desaparecen partículas vacías (`que`, `de`, `la`, `y`, `en`) y emergen sustantivos y verbos con carga semántica (`amor`, `vida`, `noche`, `corazón`, `tiempo`).

---

## 2. NLP: limpieza de marcas de Genius

Código: `src/nlp/limpieza.py`. Integración: primer paso de `TextPreprocessor` en `src/nlp/preprocessing.py`.
Pruebas: `tests/test_limpieza.py`.

| Marca eliminada | Ejemplo | Por qué se quita antes de normalizar |
|---|---|---|
| Etiquetas entre corchetes o llaves | `[Coro]`, `[Verso 1: Artista]`, `{Intro}` | No se cantan; indican quién interpreta cada parte. |
| Indicadores de repetición | `(x2)`, `(×3)`, `(2x)`, `x2`, `(bis)`, `(repite)` | Si llegaran a `normalizar()`, `quitar_numeros()` borraría el `2` y dejaría una `"x"` suelta como token falso. |
| Cabeceras y cierres de Genius | `15 ContributorsCanción Lyrics`, `You might also like`, `12Embed` | Son elementos de la interfaz web de Genius pegados al texto en el dataset crudo (`risa12Embed` → `risa`). |

---

## 3. Machine learning: métricas de evaluación y las tres pruebas

Código: `src/models/evaluacion.py`. Integración: `src/pipeline.py` y `GET /api/metrics`.
Pruebas: `tests/test_evaluacion.py`.

### 3.1 Tres métricas complementarias

1. **Acierto top-1 (`top1`):** proporción de fragmentos de prueba donde la primera
   canción predicha coincide exactamente con la canción real. Es la métrica principal
   con la que `GridSearchCV` elige el modelo ganador.
2. **Acierto top-5 (`top5`):** proporción donde la canción real figura entre las 5
   candidatas que muestra la interfaz (`Resultado.jsx`), desempatando por similitud
   coseno contra los fragmentos de entrenamiento cuando varias clases empatan en
   probabilidad (por ejemplo, KNN con `k = 1`).
3. **Acierto de artista (`artista`):** proporción donde el intérprete de la primera
   canción coincide con el real. Permite distinguir si el modelo confunde canciones del
   mismo estilo/autor o si falla por completo.

### 3.2 Las tres pruebas del sistema (sobre 500 canciones reales, 2 096 fragmentos de prueba)

| Evaluación | Top-1 | Top-5 | Artista | Qué evalúa |
|---|---|---|---|---|
| **1. Modelo (`prueba_limpia`)** | **40,0 %** | **50,6 %** | **41,4 %** | Generalización sobre el 20 % de fragmentos reales reservados por canción que el modelo no vio al entrenar. Supera a ambas líneas base. |
| **2. Modelo (`prueba_con_errores`)** | **29,1 %** | **40,8 %** | **30,5 %** | Robustez ante los mismos fragmentos pasados por `con_ruido` (20 % menos de palabras, sin tildes y 20 % de letras confundidas fonéticamente). |
| **Línea base: `busqueda_literal`** | 36,6 % | 45,7 % | 37,9 % | Conteo de palabras exactas en común sin TF-IDF ni lematización. |
| **Línea base: `siempre_la_misma`** | 0,7 % | 3,1 % | 0,7 % | Piso estadístico al predecir siempre las canciones con más fragmentos. |
| **3. Usuarios reales (`usuarios_reales`)** | En vivo | — | — | Acierto calculado desde PostgreSQL a partir de las respuestas al botón «¿Era esta?», global y desglosado por origen (`texto`, `voz`, `archivo`). |

---

## 4. Aplicación (Frontend React)

Código: `frontend/src/pages/Ingreso.jsx`, `frontend/src/pages/Historial.jsx`,
`frontend/src/pages/Analizar.jsx`, `frontend/src/pages/Metricas.jsx`,
`frontend/src/api/cliente.js`, `frontend/src/estilos.css`.

| Pantalla | Ruta | Qué hace |
|---|---|---|
| `Ingreso.jsx` | `/ingreso` | Pestañas para iniciar sesión (`/api/auth/login`) o crear cuenta (`/api/auth/registro`), guarda el token JWT en `SesionContext` y devuelve al usuario a la pantalla de donde venía (por ejemplo, al responder «¿Era esta?»). |
| `Historial.jsx` | `/historial` | Muestra el resumen global (`total · con respuesta · acertó`), filtra por los 7 criterios de la API (`todas`, `texto`, `voz`, `archivo`, `acerto`, `no_era`, `sin_responder`), pagina de a 10 resultados y permite responder o corregir «¿Era esta?» sin salir de la lista. |
| `Analizar.jsx` | `/analizar` | Muestra los 7 pasos de `TextPreprocessor.procesar_con_pasos` (`original`, `limpio`, `normalizado`, `tokens`, `sin_stopwords`, `raices`, `final`), resalta qué muletillas o stop words se filtraron y permite probar cualquier fragmento en vivo. |
| `Metricas.jsx` | `/metricas` | Panel con el resumen del modelo entrenado, barras comparativas de las tres pruebas (limpia, con errores y usuarios reales), tabla contra las líneas base, ranking de las variantes de validación cruzada y buscador interactivo del catálogo (`/api/catalogo`). |

---

## 5. Pruebas automatizadas

```bash
python -m pytest -q
```

| Archivo | Qué cubre |
|---|---|
| `tests/test_limpieza.py` | Eliminación de etiquetas `[Coro]`, `[Verso 1: ...]`, repeticiones `(x2)`, `(bis)`, cabeceras `Contributors...Lyrics`, cierres `12Embed` y preservación de la letra real |
| `tests/test_datos.py` | Extracción de fragmentos de 2 líneas, eliminación de estribillos duplicados, descarte de traducciones y tracklists, filtrado a español, mínimo de fragmentos, división 80/20 y lectura de credenciales |
| `tests/test_evaluacion.py` | Cálculo de `top1`, `top5` (con desempate por similitud coseno) y `artista`, comparación contra líneas base y tabla resumen de las pruebas |

---

## 6. Uso de asistentes de IA

Se utilizó asistencia de IA (Gemini / Antigravity y Claude) para apoyar la escritura de
código, las pruebas automatizadas, el notebook de exploración (`notebooks/01_exploracion.ipynb`)
y la redacción de este informe técnico. Todo el código fue ejecutado, verificado con
`ruff check .` y `pytest` y revisado por el integrante.
