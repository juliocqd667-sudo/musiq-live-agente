import { useEffect, useRef, useState } from 'react'

import { IconoMicrofono, IconoParar } from './Iconos.jsx'

// Fijo en vez del idioma del navegador: Chrome en Latinoamérica reporta «es-419», que
// no todos los servicios de reconocimiento aceptan.
const IDIOMA = 'es-ES'

const MENSAJES_DE_ERROR = {
  'not-allowed': 'El navegador no dio permiso para usar el micrófono.',
  'service-not-allowed': 'El navegador no dio permiso para usar el micrófono.',
  'audio-capture': 'No se encontró ningún micrófono.',
  'no-speech': 'No se escuchó nada. Intenta de nuevo, más cerca del micrófono.',
  network: 'No se pudo transcribir: el reconocimiento de voz necesita internet.',
}

const ALTOS_DE_LA_ONDA = [18, 34, 50, 26, 42, 22, 46, 30, 16, 38, 24]

export default function Microfono({ texto, escuchando, alCambiarEscucha, alTranscribir }) {
  const [error, setError] = useState('')
  const reconocedor = useRef(null)

  const Reconocimiento = window.SpeechRecognition ?? window.webkitSpeechRecognition

  useEffect(() => () => reconocedor.current?.abort(), [])

  function empezar() {
    // Lo dictado se agrega al final de lo que ya está escrito, sin borrarlo.
    const escrito = texto.trim()
    const nuevo = new Reconocimiento()
    nuevo.lang = IDIOMA
    nuevo.continuous = true
    nuevo.interimResults = true
    nuevo.onresult = (evento) => {
      const partes = Array.from(evento.results, (resultado) => resultado[0].transcript)
      alTranscribir(`${escrito} ${partes.join('').trim()}`.trim())
    }
    nuevo.onerror = (evento) => {
      if (evento.error === 'aborted') return
      setError(MENSAJES_DE_ERROR[evento.error] ?? 'No se pudo transcribir la voz.')
    }
    nuevo.onend = () => alCambiarEscucha(false)

    reconocedor.current = nuevo
    setError('')
    alCambiarEscucha(true)
    nuevo.start()
  }

  if (!Reconocimiento) {
    return (
      <p className="nota">
        Este navegador no puede transcribir la voz. Usa Chrome o Edge, o escribe el fragmento.
      </p>
    )
  }

  return (
    <div className="microfono">
      <button
        type="button"
        className={escuchando ? 'boton-microfono boton-microfono-activo' : 'boton-microfono'}
        onClick={escuchando ? () => reconocedor.current.stop() : empezar}
        aria-label={escuchando ? 'Dejar de escuchar' : 'Empezar a escuchar'}
      >
        {escuchando ? <IconoParar tamano={32} /> : <IconoMicrofono tamano={40} />}
      </button>
      <p role="status" className="microfono-estado">
        {escuchando
          ? 'Escuchando… toca de nuevo para terminar'
          : 'Toca el micrófono y canta o dicta un pedazo'}
      </p>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      <div className="microfono-detalle">
        {escuchando ? (
          <div className="onda" aria-hidden="true">
            {ALTOS_DE_LA_ONDA.map((alto, i) => (
              <span key={i} style={{ '--alto': `${alto / 16}rem` }} />
            ))}
          </div>
        ) : (
          <p className="nota">
            Funciona en Chrome y Edge, con internet. Usa tu voz: con la canción sonando de fondo, la
            transcripción sale mal.
          </p>
        )}
      </div>
    </div>
  )
}
