// Lo que recibe la pantalla de resultado en location.state. Va en el historial del
// navegador para que sobreviva a recargar la página y a volver atrás.

export const estadoDeBusqueda = (texto, origen, resultado, usuario) => ({
  texto,
  origen,
  resultado,
  busquedaId: resultado.busqueda_id,
  usuarioId: usuario?.id ?? null,
  respuesta: null,
})

// Una fila de /api/historial no trae `pasos` ni `confianza_baja`.
export const estadoDesdeHistorial = (fila, usuario) => ({
  texto: fila.fragmento,
  origen: fila.origen,
  resultado: fila,
  busquedaId: fila.id,
  usuarioId: usuario.id,
  respuesta: fila.respuesta,
})

export const porcentaje = (probabilidad) => `${Math.round(probabilidad * 100)} %`

export const anchoDeBarra = (probabilidad) => `${Math.round(probabilidad * 100)}%`
