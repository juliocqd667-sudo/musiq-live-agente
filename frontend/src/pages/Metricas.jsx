import { useEffect, useState } from 'react'

import { verCatalogo, verMetricas } from '../api/cliente.js'
import { anchoDeBarra, porcentaje } from '../busqueda.js'
import Catalogo from '../components/Catalogo.jsx'

const NOMBRE_MODELO = {
  knn: 'KNN (distancia coseno)',
  naive_bayes: 'Naive Bayes multinomial',
  provisional: 'Modelo provisional',
}

function BloqueMetricas({ titulo, descripcion, metricas }) {
  if (!metricas) return null
  const filas = [
    { etiqueta: 'Acierto top-1 (primera canción)', valor: metricas.top1 },
    { etiqueta: 'Acierto top-5 (entre las 5 candidatas)', valor: metricas.top5 },
    { etiqueta: 'Acierto de artista', valor: metricas.artista },
  ]
  return (
    <section className="tarjeta pila">
      <div className="pila-chica">
        <h2 className="subtitulo">{titulo}</h2>
        <p className="nota">{descripcion}</p>
      </div>
      <div className="pila">
        {filas.map((f) => (
          <div key={f.etiqueta} className="pila-chica">
            <div className="hilera-separada">
              <span>{f.etiqueta}</span>
              <b>{porcentaje(f.valor)}</b>
            </div>
            <span className="barra">
              <span style={{ width: anchoDeBarra(f.valor) }} />
            </span>
          </div>
        ))}
      </div>
    </section>
  )
}

export default function Metricas() {
  const [metricas, setMetricas] = useState(null)
  const [catalogo, setCatalogo] = useState(null)
  const [cargando, setCargando] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let vigente = true
    Promise.all([
      verMetricas(),
      verCatalogo().catch(() => null),
    ])
      .then(([m, c]) => {
        if (!vigente) return
        setMetricas(m)
        setCatalogo(c)
      })
      .catch((e) => {
        if (vigente) setError(e.message)
      })
      .finally(() => {
        if (vigente) setCargando(false)
      })
    return () => {
      vigente = false
    }
  }, [])

  if (cargando) {
    return (
      <section className="tarjeta pila">
        <h1 className="titulo">Cómo le va al modelo</h1>
        <p className="parrafo suave">Cargando las métricas del entrenamiento…</p>
      </section>
    )
  }

  if (error || !metricas) {
    return (
      <section className="tarjeta pila">
        <h1 className="titulo">Cómo le va al modelo</h1>
        <p role="alert" className="error">
          {error || 'No se pudieron cargar las métricas.'}
        </p>
        <p className="nota">
          Ejecuta <code>python -m src.pipeline</code> en la raíz del proyecto para entrenar el
          modelo y generar <code>models/metrics.json</code>.
        </p>
      </section>
    )
  }

  const usuarios = metricas.usuarios_reales
  const lineasBase = metricas.lineas_base ?? {}
  const variantes = metricas.variantes ?? []

  return (
    <div className="pila-grande">
      <header className="pila-chica">
        <span className="ceja">Evaluación experimental y uso real</span>
        <h1 className="titulo">Cómo le va al modelo</h1>
        <p className="entrada">
          Resultados sobre el 20 % de fragmentos de prueba de cada canción (que el modelo nunca vio
          al entrenar), prueba con errores simulados y respuestas de usuarios reales.
        </p>
      </header>

      <section className="tarjeta tarjeta-chica hilera-separada" aria-label="Resumen del modelo">
        <div className="hilera">
          <span className="pill pill-ok">
            {NOMBRE_MODELO[metricas.modelo] ?? metricas.modelo}
          </span>
          <span className="pill pill-neutra">
            Datos: {metricas.datos === 'reales' ? 'catálogo real' : 'ejemplo provisional'}
          </span>
          <span className="pill pill-neutra">Modo: {metricas.modo}</span>
        </div>
        <span className="nota">
          {metricas.canciones} canciones · {metricas.fragmentos?.train ?? 0} fragmentos de
          entrenamiento y {metricas.fragmentos?.test ?? 0} de prueba · {metricas.entrenado_en}
        </span>
      </section>

      <div className="dos-columnas">
        <BloqueMetricas
          titulo="1. Prueba limpia"
          descripcion="Fragmentos reales de la partición de prueba (20 % por canción), sin alteraciones."
          metricas={metricas.prueba_limpia}
        />
        <BloqueMetricas
          titulo="2. Prueba con errores"
          descripcion="Los mismos fragmentos de prueba con 20 % menos de palabras, sin tildes y 20 % de letras confundidas."
          metricas={metricas.prueba_con_errores}
        />
      </div>

      <section className="tarjeta pila" aria-labelledby="prueba-usuarios">
        <div className="hilera-separada">
          <div className="pila-chica">
            <h2 id="prueba-usuarios" className="subtitulo">
              3. Prueba con usuarios reales («¿Era esta?»)
            </h2>
            <p className="nota">
              Calculada en vivo desde PostgreSQL a partir de las respuestas de los usuarios.
            </p>
          </div>
          {usuarios && (
            <span className="pill pill-neutra">
              {usuarios.respuestas} {usuarios.respuestas === 1 ? 'respuesta' : 'respuestas'}
            </span>
          )}
        </div>

        {!usuarios ? (
          <p className="parrafo suave">
            La base de datos no está disponible en este momento.
          </p>
        ) : usuarios.respuestas === 0 ? (
          <p className="parrafo suave">
            Todavía no hay respuestas registradas. Busca una canción y responde «¿Era esta?» para
            inaugurar el indicador.
          </p>
        ) : (
          <div className="pila">
            <div className="pila-chica">
              <div className="hilera-separada">
                <span>Acierto general confirmado por usuarios</span>
                <b>{usuarios.acierto} %</b>
              </div>
              <span className="barra">
                <span style={{ width: `${Math.round(usuarios.acierto)}%` }} />
              </span>
            </div>
            <div className="hilera">
              {Object.entries(usuarios.por_origen ?? {}).map(([origen, info]) => (
                <span key={origen} className="pill pill-neutra">
                  {origen}: {info.acierto ?? 0} % ({info.respuestas})
                </span>
              ))}
            </div>
          </div>
        )}
      </section>

      {(lineasBase.busqueda_literal || lineasBase.siempre_la_misma) && (
        <section className="tarjeta caja-tabla" aria-labelledby="comparacion-base">
          <div className="encabezado-tabla">
            <h2 id="comparacion-base" className="subtitulo">
              Comparación contra las líneas base
            </h2>
            <p className="nota">
              Evaluadas sobre exactamente los mismos fragmentos de prueba que el modelo ganador.
            </p>
          </div>
          <table className="tabla">
            <thead>
              <tr>
                <th scope="col">Método</th>
                <th scope="col" className="derecha">
                  Top-1
                </th>
                <th scope="col" className="derecha">
                  Top-5
                </th>
                <th scope="col" className="derecha">
                  Artista
                </th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="cancion-fila" data-etiqueta="Método">
                  Modelo ganador ({NOMBRE_MODELO[metricas.modelo] ?? metricas.modelo})
                </td>
                <td className="derecha" data-etiqueta="Top-1">
                  {porcentaje(metricas.prueba_limpia.top1)}
                </td>
                <td className="derecha" data-etiqueta="Top-5">
                  {porcentaje(metricas.prueba_limpia.top5)}
                </td>
                <td className="derecha" data-etiqueta="Artista">
                  {porcentaje(metricas.prueba_limpia.artista)}
                </td>
              </tr>
              {lineasBase.busqueda_literal && (
                <tr>
                  <td data-etiqueta="Método">Línea base: búsqueda literal (palabras en común)</td>
                  <td className="derecha" data-etiqueta="Top-1">
                    {porcentaje(lineasBase.busqueda_literal.top1)}
                  </td>
                  <td className="derecha" data-etiqueta="Top-5">
                    {porcentaje(lineasBase.busqueda_literal.top5)}
                  </td>
                  <td className="derecha" data-etiqueta="Artista">
                    {porcentaje(lineasBase.busqueda_literal.artista)}
                  </td>
                </tr>
              )}
              {lineasBase.siempre_la_misma && (
                <tr>
                  <td data-etiqueta="Método">Línea base: siempre la canción más frecuente</td>
                  <td className="derecha" data-etiqueta="Top-1">
                    {porcentaje(lineasBase.siempre_la_misma.top1)}
                  </td>
                  <td className="derecha" data-etiqueta="Top-5">
                    {porcentaje(lineasBase.siempre_la_misma.top5)}
                  </td>
                  <td className="derecha" data-etiqueta="Artista">
                    {porcentaje(lineasBase.siempre_la_misma.artista)}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </section>
      )}

      {variantes.length > 0 && (
        <section className="tarjeta caja-tabla" aria-labelledby="tabla-variantes">
          <div className="encabezado-tabla">
            <h2 id="tabla-variantes" className="subtitulo">
              Experimentos de validación cruzada ({variantes.length} combinaciones)
            </h2>
            <p className="nota">
              Comparación de reducción (lema vs. stem), stop words (muletillas vs. spaCy), n-gramas
              y modelo sobre el conjunto de entrenamiento.
            </p>
          </div>
          <table className="tabla">
            <thead>
              <tr>
                <th scope="col">#</th>
                <th scope="col">Modelo</th>
                <th scope="col">Reducción / Stop words</th>
                <th scope="col">N-gramas</th>
                <th scope="col" className="derecha">
                  Top-1 CV
                </th>
              </tr>
            </thead>
            <tbody>
              {variantes.slice(0, 12).map((v, i) => (
                <tr key={`${v.modelo}-${v.reduccion}-${v.stopwords}-${v.analyzer}-${v.ngram_range.join('-')}`}>
                  <td className="numero" data-etiqueta="#">
                    {i + 1}
                  </td>
                  <td className="cancion-fila" data-etiqueta="Modelo">
                    {v.modelo}
                  </td>
                  <td data-etiqueta="NLP">
                    {v.reduccion} · {v.stopwords}
                  </td>
                  <td className="nombre-archivo" data-etiqueta="N-gramas">
                    {v.analyzer} [{v.ngram_range.join(', ')}]
                  </td>
                  <td className="derecha" data-etiqueta="Top-1 CV">
                    {porcentaje(v.top1_cv)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {catalogo && <Catalogo canciones={catalogo.canciones} />}
    </div>
  )
}
