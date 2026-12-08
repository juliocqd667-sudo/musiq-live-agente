import { useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'

import { consultarAgente } from '../api/cliente.js'
import RespuestaAgente from '../components/RespuestaAgente.jsx'

// La API acepta hasta 20 mensajes: se manda el primero (suele tener el fragmento) y los últimos.
const MAX_MENSAJES = 20

const SUGERENCIAS = [
  'Quiero ir a su próximo concierto',
  'Salgo de La Paz y tengo 3000 Bs',
  '¿Qué está haciendo el artista?',
]

const PILL_DEL_TIPO = {
  pregunta: ['pill-aviso', 'Necesito un dato'],
  fuera_de_alcance: ['pill-neutra', 'Fuera de alcance'],
  error: ['pill-aviso', 'No se pudo'],
}

function aEnviar(conversacion) {
  const mensajes = conversacion.map(({ rol, texto }) => ({ rol, texto }))
  if (mensajes.length <= MAX_MENSAJES) return mensajes
  return [mensajes[0], ...mensajes.slice(-(MAX_MENSAJES - 1))]
}

export default function EnVivo() {
  const { state, pathname } = useLocation()
  const navigate = useNavigate()
  const [conversacion, setConversacion] = useState(state?.conversacion ?? [])
  const [borrador, setBorrador] = useState(state?.borrador ?? '')
  const [pensando, setPensando] = useState(false)
  const [error, setError] = useState(null)
  const campo = useRef(null)
  const final = useRef(null)

  useEffect(() => {
    if (state?.borrador) campo.current?.focus()
  }, [state])

  useEffect(() => {
    final.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [conversacion, pensando])

  async function enviar(evento) {
    evento.preventDefault()
    const texto = borrador.trim()
    if (!texto || pensando) return
    const conPregunta = [...conversacion, { rol: 'usuario', texto }]
    setConversacion(conPregunta)
    setBorrador('')
    setError(null)
    setPensando(true)
    try {
      const respuesta = await consultarAgente(aEnviar(conPregunta))
      const nueva = [...conPregunta, { rol: 'agente', texto: respuesta.mensaje, respuesta }]
      setConversacion(nueva)
      // Queda en el historial del navegador: sobrevive a recargar y a volver atrás.
      navigate(pathname, { replace: true, state: { conversacion: nueva } })
    } catch (e) {
      setError(e.message)
      setConversacion(conversacion)
      setBorrador(texto)
    } finally {
      setPensando(false)
    }
  }

  function empezarDeNuevo() {
    setConversacion([])
    setError(null)
    navigate(pathname, { replace: true, state: null })
  }

  return (
    <div className="pila-grande columna-media">
      <header className="pila-chica">
        <span className="ceja">Musiq Live</span>
        <h1 className="titulo">Del verso al concierto</h1>
        <p className="entrada">
          Escribe un fragmento de una canción: te digo cuál es, qué está haciendo el artista y
          dónde toca. Si quieres ir, te planeo el viaje con tu presupuesto.
        </p>
      </header>

      <section className="chat-live" aria-label="Conversación" aria-live="polite">
        {conversacion.length === 0 && (
          <p className="suave">
            Por ejemplo, escribe al menos tres palabras de una canción que tengas en la cabeza.
          </p>
        )}
        {conversacion.map((mensaje, i) =>
          mensaje.rol === 'usuario' ? (
            <div key={i} className="burbuja-live burbuja-usuario">
              {mensaje.texto}
            </div>
          ) : (
            <div key={i} className="burbuja-live burbuja-agente pila">
              {PILL_DEL_TIPO[mensaje.respuesta?.tipo] && (
                <span className={`pill ${PILL_DEL_TIPO[mensaje.respuesta.tipo][0]}`}>
                  {PILL_DEL_TIPO[mensaje.respuesta.tipo][1]}
                </span>
              )}
              {mensaje.respuesta?.cancion && (
                <span className="ceja">
                  {mensaje.respuesta.cancion.titulo} · {mensaje.respuesta.cancion.artista}
                </span>
              )}
              <p className="parrafo mensaje-live">{mensaje.texto}</p>
              {mensaje.respuesta && <RespuestaAgente respuesta={mensaje.respuesta} />}
            </div>
          ),
        )}
        {pensando && (
          <div className="burbuja-live burbuja-agente suave" role="status">
            Pensando: clasificador, Wikipedia, MusicBrainz, setlist.fm, Ticketmaster…
          </div>
        )}
        <div ref={final} />
      </section>

      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}

      <form className="pila-chica" onSubmit={enviar}>
        <textarea
          ref={campo}
          className="campo"
          rows={2}
          maxLength={1000}
          value={borrador}
          placeholder="Un fragmento de la canción, o los datos de tu viaje"
          aria-label="Tu mensaje"
          onChange={(e) => setBorrador(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) enviar(e)
          }}
        />
        <div className="hilera-separada">
          <div className="filtros">
            {SUGERENCIAS.map((sugerencia) => (
              <button
                key={sugerencia}
                type="button"
                className="chip"
                onClick={() => setBorrador((actual) => `${actual} ${sugerencia}`.trim())}
              >
                {sugerencia}
              </button>
            ))}
          </div>
          <div className="hilera">
            {conversacion.length > 0 && (
              <button type="button" className="enlace" onClick={empezarDeNuevo}>
                Empezar de nuevo
              </button>
            )}
            <button type="submit" className="boton-principal" disabled={pensando}>
              Enviar
            </button>
          </div>
        </div>
      </form>
    </div>
  )
}
