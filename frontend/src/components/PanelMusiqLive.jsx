import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

import { consultarAgente } from '../api/cliente.js'
import RespuestaAgente from './RespuestaAgente.jsx'

// Una consulta por fragmento: si se vuelve atrás o React monta dos veces (StrictMode), se
// reutiliza la misma en vez de gastar otra llamada al modelo.
const consultas = new Map()

function consultarUnaVez(texto) {
  if (!consultas.has(texto)) {
    const consulta = consultarAgente([{ rol: 'usuario', texto }])
    consulta.catch(() => consultas.delete(texto))
    consultas.set(texto, consulta)
  }
  return consultas.get(texto)
}

// Con la canción ya identificada, Musiq Live cuenta qué está haciendo el artista y ofrece
// planear el viaje a su próximo concierto.
export default function PanelMusiqLive({ texto, artista }) {
  const [estado, setEstado] = useState({ cargando: true })

  useEffect(() => {
    let vigente = true
    setEstado({ cargando: true })
    consultarUnaVez(texto).then(
      (respuesta) => vigente && setEstado({ respuesta }),
      (error) => vigente && setEstado({ error: error.message }),
    )
    return () => {
      vigente = false
    }
  }, [texto])

  const { respuesta } = estado
  const conversacion = respuesta && [
    { rol: 'usuario', texto },
    { rol: 'agente', texto: respuesta.mensaje, respuesta },
  ]
  const hayConcierto = respuesta?.artista?.proximos_conciertos.length > 0

  return (
    <section className="tarjeta pila panel-live" aria-labelledby="titulo-live" aria-busy={estado.cargando}>
      <div className="hilera-separada">
        <div className="pila-chica">
          <span className="ceja">Musiq Live</span>
          <h2 id="titulo-live" className="subtitulo">
            Qué está haciendo {respuesta?.cancion?.artista ?? artista}
          </h2>
        </div>
        {respuesta && (
          <Link
            to="/en-vivo"
            state={{
              conversacion,
              borrador: hayConcierto ? 'Quiero ir a su próximo concierto. Salgo de ' : '',
            }}
            className="boton-principal"
          >
            {hayConcierto ? 'Planear cómo ir al concierto' : 'Seguir en Musiq Live'}
          </Link>
        )}
      </div>

      {estado.cargando && (
        <p className="suave" role="status">
          Consultando a la vez Wikipedia, MusicBrainz, setlist.fm y Ticketmaster…
        </p>
      )}
      {estado.error && <p className="nota">Musiq Live no está disponible: {estado.error}</p>}
      {respuesta && (
        <>
          <p className="parrafo mensaje-live">{respuesta.mensaje}</p>
          <RespuestaAgente respuesta={respuesta} />
        </>
      )}
    </section>
  )
}
