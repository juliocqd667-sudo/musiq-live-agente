import { Link, useLocation } from 'react-router-dom'

import { porcentaje } from '../busqueda.js'
import { IconoAtras } from '../components/Iconos.jsx'

const NOMBRE_DEL_ORIGEN = { texto: 'Texto', voz: 'Voz', archivo: 'Archivo' }

const EXPLICACION_PASOS = [
  {
    clave: 'original',
    numero: '1',
    titulo: 'Texto original',
    responsable: 'Entrada del usuario',
    detalle: 'El fragmento tal como se escribió o se transcribió desde el micrófono.',
    tipo: 'texto',
  },
  {
    clave: 'limpio',
    numero: '2',
    titulo: 'Limpieza de marcas de Genius',
    responsable: 'src/nlp/limpieza.py (Frontend 2)',
    detalle:
      'Elimina etiquetas de estructura como [Coro] o [Verso 1], marcas de repetición como (x2) o (bis) y encabezados o cierres de Genius.',
    tipo: 'texto',
  },
  {
    clave: 'normalizado',
    numero: '3',
    titulo: 'Normalización',
    responsable: 'src/nlp/normalizacion.py (Backend 1)',
    detalle:
      'Pasa a minúsculas, quita URLs, números, signos de puntuación y emojis, y colapsa letras alargadas (nocheee → noche) conservando tildes y la ñ.',
    tipo: 'texto',
  },
  {
    clave: 'tokens',
    numero: '4',
    titulo: 'Tokenización por palabras',
    responsable: 'src/nlp/tokenizacion.py (Backend 1)',
    detalle: 'Separa el texto normalizado en palabras válidas del español.',
    tipo: 'lista',
  },
  {
    clave: 'sin_stopwords',
    numero: '5',
    titulo: 'Filtrado de muletillas y stop words',
    responsable: 'src/nlp/filtrado.py (Backend 2)',
    detalle:
      'Quita interjecciones y muletillas musicales (yeah, oh, eh, mmm…) que se repiten en muchas canciones sin identificar ninguna.',
    tipo: 'lista',
  },
  {
    clave: 'raices',
    numero: '6',
    titulo: 'Reducción a raíces (lematización / stemming)',
    responsable: 'src/nlp/filtrado.py (Backend 2)',
    detalle:
      'Lleva cada palabra a su lema con spaCy (cantando → cantar) o su raíz con Snowball, para que distintas conjugaciones coincidan.',
    tipo: 'lista',
  },
  {
    clave: 'final',
    numero: '7',
    titulo: 'Texto final para el vectorizador TF-IDF',
    responsable: 'src/nlp/preprocessing.py → src/nlp/vectorizador.py',
    detalle:
      'Une las raíces y quita las tildes al final para que el vectorizador TF-IDF arme los n-gramas y el modelo calcule la canción más probable.',
    tipo: 'codigo',
  },
]

export default function Analizar() {
  const { state: busqueda } = useLocation()
  const pasos = busqueda?.resultado?.pasos

  if (!busqueda || !pasos) {
    return (
      <section className="tarjeta pila">
        <h1 className="titulo">Todavía no buscaste ninguna canción</h1>
        <p className="parrafo suave">
          Busca primero un fragmento para ver paso a paso cómo lo procesó el pipeline de NLP.
        </p>
        <div>
          <Link to="/" className="boton-principal">
            Buscar una canción
          </Link>
        </div>
      </section>
    )
  }

  const { texto, origen, resultado } = busqueda
  const quitadas = pasos.tokens.filter((t) => !pasos.sin_stopwords.includes(t))

  return (
    <div className="pila-grande">
      <div className="hilera-separada">
        <Link to="/resultado" state={busqueda} className="enlace">
          <IconoAtras />
          Volver al resultado
        </Link>
      </div>

      <header className="pila-chica">
        <span className="ceja">Pipeline de NLP paso a paso</span>
        <h1 className="titulo">Cómo se analizó tu fragmento</h1>
        <p className="entrada">
          El entrenamiento y la API aplican exactamente las mismas funciones de{' '}
          <code>TextPreprocessor</code> antes de transformar la letra en vectores TF-IDF.
        </p>
      </header>

      <section className="tarjeta tarjeta-chica hilera-separada" aria-label="Fragmento analizado">
        <div>
          <span className="ceja ceja-suave">Fragmento buscado</span>
          <div className="buscaste">«{texto}»</div>
        </div>
        <span className="pill pill-neutra">
          {NOMBRE_DEL_ORIGEN[origen] ?? 'Texto'} · {resultado.titulo} — {resultado.artista} (
          {porcentaje(resultado.probabilidad)})
        </span>
      </section>

      <div className="pila">
        {EXPLICACION_PASOS.map((etapa) => {
          const valor = pasos[etapa.clave]
          return (
            <section key={etapa.clave} className="tarjeta tarjeta-chica pila-chica">
              <div className="hilera-separada">
                <span className="hilera">
                  <span className="paso-numero">{etapa.numero}</span>
                  <h2 className="subtitulo subtitulo-chico">{etapa.titulo}</h2>
                </span>
                <span className="nombre-archivo suave">{etapa.responsable}</span>
              </div>
              <p className="nota">{etapa.detalle}</p>

              {etapa.tipo === 'texto' && (
                <div className="frase">
                  <p>{valor || <span className="suave">(vacío)</span>}</p>
                </div>
              )}

              {etapa.tipo === 'codigo' && (
                <div className="frase">
                  <p className="nombre-archivo">{valor || '(vacío)'}</p>
                </div>
              )}

              {etapa.tipo === 'lista' && (
                <div className="hilera">
                  {Array.isArray(valor) && valor.length > 0 ? (
                    valor.map((token, idx) => (
                      <span key={`${token}-${idx}`} className="token-chip">
                        {token}
                      </span>
                    ))
                  ) : (
                    <span className="suave">(sin tokens)</span>
                  )}
                  {etapa.clave === 'sin_stopwords' && quitadas.length > 0 && (
                    <span className="nota">
                      Filtradas: <b>{quitadas.join(', ')}</b>
                    </span>
                  )}
                </div>
              )}
            </section>
          )
        })}
      </div>
    </div>
  )
}
