import { useState } from 'react'
import { Link, useLocation } from 'react-router-dom'

import { predecir, responderEraEsta } from '../api/cliente.js'
import { useSesion } from '../sesion/SesionContext.jsx'
import { IconoCheck, IconoEquis } from './Iconos.jsx'

export default function EraEsta({ busqueda, alResponder }) {
  const { texto, origen, busquedaId, usuarioId, respuesta } = busqueda
  const { usuario } = useSesion()
  const location = useLocation()
  const [cambiando, setCambiando] = useState(false)
  const [enviando, setEnviando] = useState(false)
  const [error, setError] = useState('')

  if (!usuario) {
    return (
      <div className="era-esta hilera-separada">
        <div>
          <h2 className="subtitulo">¿Era esta?</h2>
          <span className="suave">
            Ingresa para responder y guardar esta búsqueda en tu historial.
          </span>
        </div>
        <Link
          to="/ingreso"
          state={{ volverA: location.pathname, estado: location.state }}
          className="boton"
        >
          Ingresar para responder
        </Link>
      </div>
    )
  }

  async function responder(eraEsta) {
    setEnviando(true)
    setError('')
    try {
      // Una búsqueda hecha sin sesión no es de este usuario: la API solo deja responder las
      // propias, así que se repite con su token para que quede en su historial.
      const id = usuarioId === usuario.id ? busquedaId : (await predecir(texto, origen)).busqueda_id
      if (id === null) throw new Error('La base de datos no está disponible, intenta más tarde')
      await responderEraEsta(id, eraEsta)
      alResponder({ busquedaId: id, usuarioId: usuario.id, respuesta: eraEsta })
      setCambiando(false)
    } catch (e) {
      setError(e.message)
    } finally {
      setEnviando(false)
    }
  }

  if (respuesta !== null && !cambiando) {
    return (
      <div className="era-esta">
        <div role="status" className={`gracias ${respuesta ? 'gracias-ok' : 'gracias-no'}`}>
          <span className="hilera">
            {respuesta ? <IconoCheck tamano={20} /> : <IconoEquis tamano={20} />}
            {respuesta ? '¡Gracias! Guardamos que acertó.' : 'Gracias. Guardamos que no era esta.'}
          </span>
          <button type="button" className="enlace" onClick={() => setCambiando(true)}>
            Cambiar respuesta
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="era-esta pila-chica">
      <div className="hilera">
        <h2 className="subtitulo">¿Era esta?</h2>
        <button
          type="button"
          className="boton-si"
          onClick={() => responder(true)}
          disabled={enviando}
        >
          <IconoCheck />
          Sí, era esta
        </button>
        <button
          type="button"
          className="boton-no"
          onClick={() => responder(false)}
          disabled={enviando}
        >
          <IconoEquis />
          No
        </button>
      </div>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      <span className="nota">
        Tu respuesta se guarda en tu historial y sirve para medir qué tan bien acierta el sistema.
      </span>
    </div>
  )
}
