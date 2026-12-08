import { useState } from 'react'
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom'

import { IconoAtras } from '../components/Iconos.jsx'
import { useSesion } from '../sesion/SesionContext.jsx'

export default function Ingreso() {
  const { usuario, ingresar, registrarse } = useSesion()
  const location = useLocation()
  const navigate = useNavigate()

  const [modo, setModo] = useState('ingreso')
  const [nombre, setNombre] = useState('')
  const [correo, setCorreo] = useState('')
  const [contrasena, setContrasena] = useState('')
  const [enviando, setEnviando] = useState(false)
  const [error, setError] = useState('')

  const destino = location.state?.volverA ?? '/'
  const estadoDestino = location.state?.estado

  if (usuario) {
    return <Navigate to={destino} state={estadoDestino} replace />
  }

  function cambiarModo(nuevoModo) {
    setModo(nuevoModo)
    setError('')
  }

  async function alEnviar(evento) {
    evento.preventDefault()
    if (enviando) return
    setEnviando(true)
    setError('')
    try {
      if (modo === 'registro') {
        await registrarse(nombre.trim(), correo.trim(), contrasena)
      } else {
        await ingresar(correo.trim(), contrasena)
      }
      navigate(destino, { replace: true, state: estadoDestino })
    } catch (e) {
      setError(e.message)
      setEnviando(false)
    }
  }

  const esRegistro = modo === 'registro'

  return (
    <div className="columna-chica pila-grande">
      <div>
        <Link to={destino} state={estadoDestino} className="enlace">
          <IconoAtras />
          {location.state?.volverA ? 'Volver' : 'Volver a buscar'}
        </Link>
      </div>

      <header className="pila-chica">
        <span className="ceja">Cuenta opcional</span>
        <h1 className="titulo">{esRegistro ? 'Crear una cuenta' : 'Ingresar a tu cuenta'}</h1>
        <p className="parrafo suave">
          No necesitas cuenta para identificar canciones. Con una cuenta guardas tu historial y
          puedes responder «¿Era esta?» para medir el acierto real del modelo.
        </p>
      </header>

      <section className="tarjeta pila" aria-label={esRegistro ? 'Registro' : 'Ingreso'}>
        <div className="pestanas" role="tablist" aria-label="Tipo de acceso">
          <button
            type="button"
            role="tab"
            aria-selected={!esRegistro}
            className={`pestana ${!esRegistro ? 'pestana-activa' : ''}`}
            onClick={() => cambiarModo('ingreso')}
          >
            Ingresar
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={esRegistro}
            className={`pestana ${esRegistro ? 'pestana-activa' : ''}`}
            onClick={() => cambiarModo('registro')}
          >
            Crear cuenta
          </button>
        </div>

        <form className="pila" onSubmit={alEnviar}>
          {esRegistro && (
            <div className="pila-chica">
              <label htmlFor="nombre" className="etiqueta">
                Tu nombre
              </label>
              <input
                id="nombre"
                type="text"
                className="campo campo-input"
                placeholder="Por ejemplo: Julio"
                autoComplete="name"
                required
                minLength={2}
                maxLength={80}
                value={nombre}
                onChange={(e) => setNombre(e.target.value)}
              />
            </div>
          )}

          <div className="pila-chica">
            <label htmlFor="correo" className="etiqueta">
              Correo electrónico
            </label>
            <input
              id="correo"
              type="email"
              className="campo campo-input"
              placeholder="tu-correo@ejemplo.com"
              autoComplete="email"
              required
              value={correo}
              onChange={(e) => setCorreo(e.target.value)}
            />
          </div>

          <div className="pila-chica">
            <label htmlFor="contrasena" className="etiqueta">
              Contraseña
            </label>
            <input
              id="contrasena"
              type="password"
              className="campo campo-input"
              placeholder="Al menos 8 caracteres"
              autoComplete={esRegistro ? 'new-password' : 'current-password'}
              required
              minLength={8}
              value={contrasena}
              onChange={(e) => setContrasena(e.target.value)}
            />
            <span className="nota">
              La contraseña se guarda con bcrypt y la sesión dura 8 horas (JWT).
            </span>
          </div>

          {error && (
            <p role="alert" className="error">
              {error}
            </p>
          )}

          <div className="hilera">
            <button type="submit" className="boton-principal" disabled={enviando}>
              {enviando
                ? esRegistro
                  ? 'Creando cuenta…'
                  : 'Ingresando…'
                : esRegistro
                  ? 'Crear cuenta'
                  : 'Ingresar'}
            </button>
          </div>
        </form>
      </section>
    </div>
  )
}
