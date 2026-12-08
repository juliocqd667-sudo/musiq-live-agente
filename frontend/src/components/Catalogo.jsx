import { useMemo, useState } from 'react'

import { IconoBuscar, IconoEquis } from './Iconos.jsx'

const ORDENES = [
  { id: 'titulo', etiqueta: 'Por canción' },
  { id: 'artista', etiqueta: 'Por artista' },
]

// Sin mayúsculas, tildes ni signos: «rosalia» encuentra a ROSALÍA y «corazon», «Corazón Partío».
const normalizar = (texto) =>
  texto
    .normalize('NFD')
    .replace(/\p{Diacritic}/gu, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()

const comparar = (a, b) => a.localeCompare(b, 'es', { sensitivity: 'base', numeric: true })

export default function Catalogo({ canciones }) {
  const [consulta, setConsulta] = useState('')
  const [orden, setOrden] = useState('titulo')

  // Se normaliza y se ordena una sola vez: el filtro corre con cada letra que se escribe.
  // Se ordena por el texto normalizado para que «¡Corre!» quede en la C y no antes de la A.
  const ordenadas = useMemo(() => {
    const [primero, segundo] = orden === 'titulo' ? ['titulo', 'artista'] : ['artista', 'titulo']
    return canciones
      .map((c) => ({ ...c, claves: { titulo: normalizar(c.titulo), artista: normalizar(c.artista) } }))
      .sort(
        (a, b) =>
          comparar(a.claves[primero], b.claves[primero]) ||
          comparar(a.claves[segundo], b.claves[segundo]),
      )
  }, [canciones, orden])

  // Cada palabra puede estar en el título o en el artista, en cualquier orden.
  const palabras = normalizar(consulta).split(' ').filter(Boolean)
  const visibles = ordenadas.filter((c) =>
    palabras.every((p) => c.claves.titulo.includes(p) || c.claves.artista.includes(p)),
  )

  return (
    <section className="tarjeta pila" aria-labelledby="explorar-catalogo">
      <div className="pila-chica">
        <h2 id="explorar-catalogo" className="subtitulo">
          Catálogo reconocido ({canciones.length} canciones)
        </h2>
        <p className="nota">
          Todas las canciones que el modelo puede reconocer. No importan las tildes ni las
          mayúsculas, y puedes juntar canción y artista: «bad bunny dakiti».
        </p>
      </div>

      <div className="buscador-catalogo">
        <label className="campo-con-icono">
          <span className="oculto">Buscar en el catálogo</span>
          <IconoBuscar />
          <input
            type="search"
            className="campo campo-input"
            placeholder="Busca una canción o un artista…"
            value={consulta}
            onChange={(e) => setConsulta(e.target.value)}
          />
        </label>
        {consulta && (
          <button type="button" className="enlace" onClick={() => setConsulta('')}>
            <IconoEquis />
            Limpiar
          </button>
        )}
      </div>

      <div className="hilera-separada">
        <div className="filtros" role="group" aria-label="Ordenar el catálogo">
          {ORDENES.map((o) => (
            <button
              key={o.id}
              type="button"
              className={`chip ${orden === o.id ? 'chip-activo' : ''}`}
              aria-pressed={orden === o.id}
              onClick={() => setOrden(o.id)}
            >
              {o.etiqueta}
            </button>
          ))}
        </div>
        <span className="nota" aria-live="polite">
          {palabras.length > 0
            ? `${visibles.length} de ${canciones.length} coinciden`
            : `${canciones.length} canciones`}
        </span>
      </div>

      {visibles.length > 0 ? (
        <ul className="grilla-catalogo lista-catalogo">
          {visibles.map((c) => (
            <li key={`${c.titulo}-${c.artista}`} className="item-catalogo">
              <b>{c.titulo}</b>
              <span className="suave">{c.artista}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="parrafo suave">
          Ninguna canción coincide con «{consulta.trim()}». Prueba con menos palabras o solo con el
          artista.
        </p>
      )}
    </section>
  )
}
