import { Link } from 'react-router-dom'

// Lugar de una pantalla mientras no esté hecha.
export default function Pendiente({ titulo }) {
  return (
    <section className="tarjeta pila">
      <h1 className="titulo">{titulo}</h1>
      <p className="parrafo suave">Esta pantalla todavía no está hecha.</p>
      <div>
        <Link to="/" className="boton">
          Volver a buscar
        </Link>
      </div>
    </section>
  )
}
