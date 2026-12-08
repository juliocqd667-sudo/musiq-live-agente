import { createContext, useContext, useEffect, useState } from 'react'

import {
  borrarToken,
  crearCuenta,
  EVENTO_SESION_VENCIDA,
  guardarToken,
  iniciarSesion,
  leerToken,
  usuarioDeLaSesion,
} from '../api/cliente.js'

const Sesion = createContext(null)

export function SesionProvider({ children }) {
  const [usuario, setUsuario] = useState(null)

  useEffect(() => {
    if (leerToken()) usuarioDeLaSesion().then(setUsuario).catch(() => {})

    const cerrar = () => setUsuario(null)
    window.addEventListener(EVENTO_SESION_VENCIDA, cerrar)
    return () => window.removeEventListener(EVENTO_SESION_VENCIDA, cerrar)
  }, [])

  function entrar(respuesta) {
    guardarToken(respuesta.access_token)
    setUsuario(respuesta.usuario)
  }

  const valor = {
    usuario,
    ingresar: async (correo, contrasena) => entrar(await iniciarSesion(correo, contrasena)),
    registrarse: async (nombre, correo, contrasena) =>
      entrar(await crearCuenta(nombre, correo, contrasena)),
    salir() {
      borrarToken()
      setUsuario(null)
    },
  }

  return <Sesion.Provider value={valor}>{children}</Sesion.Provider>
}

export const useSesion = () => useContext(Sesion)
