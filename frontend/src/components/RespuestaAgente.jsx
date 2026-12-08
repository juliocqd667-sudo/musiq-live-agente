// Lo que devolvió Musiq Live además del mensaje: el informe del artista, el plan de viaje y la
// bitácora de la ejecución. Todos estos datos los armó el código a partir de las herramientas;
// el modelo de lenguaje solo escribe el mensaje.

const MESES = { day: 'numeric', month: 'long', year: 'numeric' }
const TRANSPORTE = { bus: 'Bus', auto: 'Auto', avion: 'Avión' }
const COSTOS = [
  ['entrada_bs', 'Entrada'],
  ['transporte_bs', 'Transporte (ida y vuelta)'],
  ['hospedaje_bs', 'Hospedaje'],
  ['comida_bs', 'Comida'],
  ['otros_bs', 'Traslados e imprevistos'],
]

export const fecha = (texto) =>
  new Date(`${texto}T00:00`).toLocaleDateString('es', MESES)

export const bolivianos = (monto) => `Bs ${Math.round(monto).toLocaleString('es')}`

function EnlaceExterno({ href, children, className = 'enlace' }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" className={className}>
      {children}
    </a>
  )
}

function Dato({ titulo, children }) {
  return (
    <div className="dato-live pila-chica">
      <span className="ceja ceja-suave">{titulo}</span>
      {children}
    </div>
  )
}

// Conciertos de la fuente de demostración (sin claves de setlist.fm o Ticketmaster): el recinto es
// real, la fecha y el precio no. Se marcan siempre para que nadie los tome por fechas reales.
const esSimulado = (concierto) => concierto?.fuente?.startsWith('Demo')

function Simulado({ concierto }) {
  if (!esSimulado(concierto)) return null
  return (
    <span className="pill pill-aviso" title="Fecha y precio simulados para la demostración">
      Simulado
    </span>
  )
}

function lugarDe(concierto) {
  return [concierto.lugar, concierto.ciudad, concierto.pais].filter(Boolean).join(', ')
}

function InformeArtista({ informe }) {
  const [proximo, ...otros] = informe.proximos_conciertos
  return (
    <div className="pila">
      {informe.resumen && <p className="parrafo suave">{informe.resumen}</p>}
      <div className="datos-live">
        <Dato titulo="Último lanzamiento">
          {informe.ultimo_lanzamiento ? (
            <span>
              <b>{informe.ultimo_lanzamiento.titulo}</b>
              {informe.ultimo_lanzamiento.tipo && ` · ${informe.ultimo_lanzamiento.tipo}`}
              <br />
              <span className="suave">{informe.ultimo_lanzamiento.fecha}</span>
            </span>
          ) : (
            <span className="suave">Sin datos</span>
          )}
        </Dato>
        <Dato titulo="Último concierto">
          {informe.ultimo_concierto ? (
            <span>
              <b>{fecha(informe.ultimo_concierto.fecha)}</b>{' '}
              <Simulado concierto={informe.ultimo_concierto} />
              <br />
              {lugarDe(informe.ultimo_concierto)}
              {informe.ultimo_concierto.url && (
                <>
                  <br />
                  <EnlaceExterno href={informe.ultimo_concierto.url}>Ver en setlist.fm</EnlaceExterno>
                </>
              )}
            </span>
          ) : (
            <span className="suave">Sin datos</span>
          )}
        </Dato>
        <Dato titulo="Próximo concierto">
          {proximo ? (
            <span>
              <b>{fecha(proximo.fecha)}</b>
              {proximo.hora && ` · ${proximo.hora}`} <Simulado concierto={proximo} />
              <br />
              {lugarDe(proximo)}
              {proximo.precio_min != null && (
                <>
                  <br />
                  <span className="suave">
                    Desde {proximo.precio_min} {proximo.moneda}
                  </span>
                </>
              )}
              {proximo.url && (
                <>
                  <br />
                  <EnlaceExterno href={proximo.url}>Entradas</EnlaceExterno>
                </>
              )}
            </span>
          ) : (
            <span className="suave">No hay conciertos anunciados</span>
          )}
        </Dato>
      </div>

      {otros.length > 0 && (
        <ol className="conciertos-live" start={2}>
          {otros.map((concierto) => (
            <li key={`${concierto.fecha} ${concierto.ciudad}`}>
              <b>{fecha(concierto.fecha)}</b> · {lugarDe(concierto)}{' '}
              <Simulado concierto={concierto} />
              {concierto.url && (
                <>
                  {' · '}
                  <EnlaceExterno href={concierto.url}>Entradas</EnlaceExterno>
                </>
              )}
            </li>
          ))}
        </ol>
      )}

      {informe.faltantes.length > 0 && (
        <span className="nota">No se pudo averiguar: {informe.faltantes.join(' · ')}</span>
      )}
      {informe.fuentes.length > 0 && (
        <span className="nota">
          Fuentes:{' '}
          {informe.fuentes.map((fuente, i) => (
            <span key={fuente.nombre}>
              {i > 0 && ' · '}
              <EnlaceExterno href={fuente.url}>{fuente.nombre}</EnlaceExterno>
            </span>
          ))}
        </span>
      )}
    </div>
  )
}

function PlanDeViaje({ plan }) {
  const { propuesta } = plan
  const alcanza = plan.total_bs <= plan.presupuesto_bs
  return (
    <div className="pila plan-live">
      <div className="hilera-separada">
        <h3 className="subtitulo subtitulo-chico">
          {TRANSPORTE[propuesta.transporte]} a {plan.concierto.ciudad}{' '}
          <Simulado concierto={plan.concierto} />
        </h3>
        {plan.valido ? (
          <span className="pill pill-ok">Revisado por el validador</span>
        ) : (
          <span className="pill pill-aviso">El plan tiene problemas</span>
        )}
      </div>
      <p className="parrafo">
        Sales el <b>{fecha(propuesta.fecha_salida)}</b> desde {plan.origen.nombre} y vuelves el{' '}
        <b>{fecha(propuesta.fecha_regreso)}</b>. Unos {Math.round(plan.distancia_km)} km, cerca de{' '}
        {Math.round(plan.horas_de_viaje)} h por tramo, {plan.noches}{' '}
        {plan.noches === 1 ? 'noche' : 'noches'}.
      </p>

      {plan.problemas.length > 0 && (
        <div role="status" className="aviso">
          <div>
            <strong>Lo que no cuadra</strong>
            <ul className="lista-live">
              {plan.problemas.map((problema) => (
                <li key={problema}>{problema}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      <table className="tabla costos-live">
        <tbody>
          {COSTOS.map(([campo, nombre]) => (
            <tr key={campo}>
              <td>{nombre}</td>
              <td>{bolivianos(propuesta.costos[campo])}</td>
            </tr>
          ))}
          <tr className="total-live">
            <td>Total (lo suma el sistema)</td>
            <td>{bolivianos(plan.total_bs)}</td>
          </tr>
          <tr>
            <td>Tu presupuesto</td>
            <td className={alcanza ? 'ok-live' : 'aviso-live'}>
              {bolivianos(plan.presupuesto_bs)} · {alcanza ? 'alcanza' : 'no alcanza'}
            </td>
          </tr>
        </tbody>
      </table>

      <div className="dos-columnas-live">
        <div className="pila-chica">
          <span className="ceja ceja-suave">Itinerario</span>
          <ol className="lista-live">
            {propuesta.itinerario.map((paso, i) => (
              <li key={i}>
                <b>{fecha(paso.fecha)}</b>: {paso.actividad}
              </li>
            ))}
          </ol>
        </div>
        <div className="pila-chica">
          <span className="ceja ceja-suave">Previsiones</span>
          <ul className="lista-live">
            {plan.previsiones.map((prevision) => (
              <li key={prevision}>{prevision}</li>
            ))}
            {propuesta.recomendaciones.map((consejo) => (
              <li key={consejo}>{consejo}</li>
            ))}
          </ul>
        </div>
      </div>

      {plan.avisos.length > 0 && (
        <span className="nota">Avisos: {plan.avisos.join(' · ')}</span>
      )}
      <div className="hilera">
        {plan.enlaces.map((enlace) => (
          <EnlaceExterno key={enlace.nombre} href={enlace.url} className="boton boton-chico">
            {enlace.nombre}
          </EnlaceExterno>
        ))}
      </div>
    </div>
  )
}

function Bitacora({ bitacora }) {
  return (
    <details className="bitacora-live">
      <summary>
        Bitácora · ruta <b>{bitacora.ruta ?? '—'}</b> · {bitacora.llamadas_llm} llamadas al
        modelo · {bitacora.llamadas_herramientas} herramientas · {bitacora.errores} errores ·{' '}
        {(bitacora.duracion_ms / 1000).toFixed(1)} s
      </summary>
      <ol className="pasos-live">
        {bitacora.pasos.map((paso, i) => (
          <li key={i}>
            <span className={`pill tipo-${paso.tipo}`}>{paso.tipo}</span> <code>{paso.nombre}</code>
            {paso.ms > 0 && <span className="suave"> · {paso.ms} ms</span>}
            {Object.keys(paso.detalle).length > 0 && (
              <pre>{JSON.stringify(paso.detalle, null, 1)}</pre>
            )}
          </li>
        ))}
      </ol>
      <span className="nota">
        Modelo {bitacora.modelo} · ejecución {bitacora.id} (registros/agente/{bitacora.id}.jsonl)
      </span>
    </details>
  )
}

export default function RespuestaAgente({ respuesta, conBitacora = true }) {
  return (
    <div className="pila">
      {respuesta.artista && <InformeArtista informe={respuesta.artista} />}
      {respuesta.plan && <PlanDeViaje plan={respuesta.plan} />}
      {conBitacora && <Bitacora bitacora={respuesta.bitacora} />}
    </div>
  )
}
