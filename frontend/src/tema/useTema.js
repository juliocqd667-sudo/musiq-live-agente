import { useLayoutEffect, useState } from 'react'

const CLAVE_TEMA = 'tema'

function temaInicial() {
  const guardado = localStorage.getItem(CLAVE_TEMA)
  if (guardado) return guardado
  return window.matchMedia('(prefers-color-scheme: light)').matches ? 'claro' : 'oscuro'
}

export function useTema() {
  const [tema, setTema] = useState(temaInicial)

  // Antes de pintar, para que no parpadee el otro tema al cargar.
  useLayoutEffect(() => {
    document.documentElement.dataset.tema = tema
  }, [tema])

  function cambiarTema() {
    const nuevo = tema === 'claro' ? 'oscuro' : 'claro'
    localStorage.setItem(CLAVE_TEMA, nuevo)
    setTema(nuevo)
  }

  return { tema, cambiarTema }
}
