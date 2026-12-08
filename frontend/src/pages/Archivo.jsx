import { useState } from 'react'

import { predecirArchivo } from '../api/cliente.js'
import { porcentaje } from '../busqueda.js'
import { IconoArchivo, IconoBajar, IconoSubir } from '../components/Iconos.jsx'
import { useSesion } from '../sesion/SesionContext.jsx'

const ESTADOS = {
  encontrada: { texto: 'Encontrada', clase: 'pill-ok' },
  confianza_baja: { texto: 'Confianza baja', clase: 'pill-aviso' },
}

function descargarCsv({ archivo, filas }) {
  const celda = (valor) => `"${String(valor ?? '').replaceAll('"', '""')}"`
  const lineas = filas.map((fila) =>
    [
      fila.fila,
      fila.texto,
      fila.titulo,
      fila.artista,
      fila.probabilidad === null ? '' : porcentaje(fila.probabilidad),
      fila.error ?? ESTADOS[fila.estado].texto,
    ]
      .map(celda)
      .join(','),
  )
  const csv = ['fila,fragmento,cancion,artista,probabilidad,estado', ...lineas].join('\n')

  // La marca BOM del inicio hace que Excel lea bien las tildes.
  const enlace = document.createElement('a')
  enlace.href = URL.createObjectURL(new Blob(['﻿', csv], { type: 'text/csv;charset=utf-8' }))
  enlace.download = `resultados-${archivo.replace(/\.[^.]+$/, '')}.csv`
  enlace.click()
  URL.revokeObjectURL(enlace.href)
}

function EstadoDeFila({ fila }) {
  if (fila.estado === 'error') return <span className="pill pill-neutra">{fila.error}</span>
  const { texto, clase } = ESTADOS[fila.estado]
  return <span className={`pill ${clase}`}>{texto}</span>
}

export default function Archivo() {
  const [enviando, setEnviando] = useState(false)
  const [error, setError] = useState('')
  const [resultado, setResultado] = useState(null)
  const { usuario } = useSesion()

  // Las reglas del archivo (formato, tamaño, filas) las valida la API.
  async function alElegirArchivo(evento) {
    const archivo = evento.target.files[0]
    evento.target.value = '' // para poder volver a elegir el mismo archivo
    if (!archivo) return
    setEnviando(true)
    setError('')
    setResultado(null)
    try {
      setResultado(await predecirArchivo(archivo))
    } catch (e) {
      setError(e.message)
    } finally {
      setEnviando(false)
    }
  }

  return (
    <div className="pila-grande">
      <header className="pila-chica">
        <h1 className="titulo">Buscar varios fragmentos a la vez</h1>
        <p className="entrada">
          Un fragmento por línea en un .txt, o una columna «texto» en un .csv.
        </p>
      </header>

      <label htmlFor="archivo" className="zona-archivo">
        <span className="icono-en-caja">
          <IconoSubir tamano={24} />
        </span>
        <span className="zona-archivo-titulo">
          {enviando ? 'Buscando los fragmentos…' : 'Haz clic para elegir tu archivo'}
        </span>
        <span className="suave">.csv o .txt, en UTF-8 · hasta 500 filas y 1 MB</span>
        <input
          id="archivo"
          className="oculto"
          type="file"
          accept=".csv,.txt"
          onChange={alElegirArchivo}
          disabled={enviando}
        />
      </label>

      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}

      {resultado && (
        <>
          <section className="tarjeta tarjeta-chica hilera-separada" aria-label="Archivo cargado">
            <span className="hilera">
              <IconoArchivo tamano={22} />
              <span className="nombre-archivo">{resultado.archivo}</span>
              <span className="suave">
                {resultado.total} filas · {resultado.encontradas} buscadas, {resultado.con_error}{' '}
                con error
              </span>
            </span>
            <button
              type="button"
              className="boton boton-chico"
              onClick={() => descargarCsv(resultado)}
            >
              <IconoBajar />
              Descargar resultados
            </button>
          </section>

          <div className="tarjeta caja-tabla">
            <table className="tabla tabla-archivo">
              <thead>
                <tr>
                  <th scope="col">Fila</th>
                  <th scope="col">Fragmento</th>
                  <th scope="col">Canción</th>
                  <th scope="col">Artista</th>
                  <th scope="col" className="derecha">
                    Probabilidad
                  </th>
                  <th scope="col">Estado</th>
                </tr>
              </thead>
              <tbody>
                {resultado.filas.map((fila) => (
                  <tr key={fila.fila}>
                    <td className="numero" data-etiqueta="Fila">
                      {fila.fila}
                    </td>
                    <td className="fragmento" data-etiqueta="Fragmento">
                      {fila.texto}
                    </td>
                    <td className="cancion-fila" data-etiqueta="Canción">
                      {fila.titulo ?? '—'}
                    </td>
                    <td data-etiqueta="Artista">{fila.artista ?? '—'}</td>
                    <td className="derecha" data-etiqueta="Probabilidad">
                      {fila.probabilidad === null ? '—' : porcentaje(fila.probabilidad)}
                    </td>
                    <td data-etiqueta="Estado">
                      <EstadoDeFila fila={fila} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="nota">
            {usuario
              ? 'Las filas con error no se buscan; las demás quedaron en tu historial.'
              : 'Las filas con error no se buscan. Ingresa para guardar los resultados en tu historial.'}
          </p>
        </>
      )}
    </div>
  )
}
