import pytest

from backend.app.db.modelos import Usuario
from backend.app.historial.servicio import acierto_con_usuarios_reales, guardar_busqueda


def crear_cuenta(cliente, correo="fernando@ejemplo.com"):
    r = cliente.post(
        "/api/auth/registro",
        json={"nombre": "Fernando", "correo": correo, "contrasena": "clave-segura-1"},
    )
    datos = r.json()
    return datos["usuario"]["id"], {"Authorization": f"Bearer {datos['access_token']}"}


def resultado(titulo="Canción A", probabilidad=0.82):
    return {
        "titulo": titulo,
        "artista": "Artista A",
        "probabilidad": probabilidad,
        "frase": "y aunque se apague la noche",
        "candidatas": [{"titulo": "Canción B", "artista": "Artista B", "probabilidad": 0.11}],
    }


def guardar(sesiones, usuario_id, titulo="Canción A", origen="texto"):
    with sesiones() as db:
        usuario = db.get(Usuario, usuario_id) if usuario_id else None
        return guardar_busqueda(
            db, usuario=usuario, fragmento=f"fragmento de {titulo}",
            origen=origen, modelo="knn", resultado=resultado(titulo),
        ).id


def responder(cliente, cabecera, busqueda_id, era_esta):
    return cliente.put(
        f"/api/historial/{busqueda_id}/respuesta", json={"era_esta": era_esta}, headers=cabecera
    )


# --- Ver historial ----------------------------------------------------------

def test_historial_vacio(cliente):
    _, cabecera = crear_cuenta(cliente)
    datos = cliente.get("/api/historial", headers=cabecera).json()
    assert datos == {
        "resumen": {"total": 0, "con_respuesta": 0, "acertadas": 0},
        "total_filtrado": 0,
        "busquedas": [],
    }


def test_historial_requiere_cuenta(cliente):
    assert cliente.get("/api/historial").status_code == 401


def test_historial_mas_reciente_primero(cliente, sesiones):
    uid, cabecera = crear_cuenta(cliente)
    for titulo in ("Primera", "Segunda", "Tercera"):
        guardar(sesiones, uid, titulo)
    busquedas = cliente.get("/api/historial", headers=cabecera).json()["busquedas"]
    assert [b["titulo"] for b in busquedas] == ["Tercera", "Segunda", "Primera"]
    assert busquedas[0]["respuesta"] is None
    assert busquedas[0]["candidatas"][0]["titulo"] == "Canción B"


def test_cada_usuario_ve_solo_su_historial(cliente, sesiones):
    uid_a, cabecera_a = crear_cuenta(cliente, "a@ejemplo.com")
    uid_b, _ = crear_cuenta(cliente, "b@ejemplo.com")
    guardar(sesiones, uid_a, "De A")
    guardar(sesiones, uid_b, "De B")
    guardar(sesiones, None, "Sin cuenta")
    busquedas = cliente.get("/api/historial", headers=cabecera_a).json()["busquedas"]
    assert [b["titulo"] for b in busquedas] == ["De A"]


def test_paginacion(cliente, sesiones):
    uid, cabecera = crear_cuenta(cliente)
    for i in range(5):
        guardar(sesiones, uid, f"Canción {i}")
    datos = cliente.get("/api/historial?limite=2&desde=2", headers=cabecera).json()
    assert datos["total_filtrado"] == 5
    assert [b["titulo"] for b in datos["busquedas"]] == ["Canción 2", "Canción 1"]


@pytest.mark.parametrize("parametros", ["limite=0", "limite=101", "desde=-1", "filtro=inventado"])
def test_parametros_invalidos(cliente, parametros):
    _, cabecera = crear_cuenta(cliente)
    assert cliente.get(f"/api/historial?{parametros}", headers=cabecera).status_code == 422


# --- Responder "¿Era esta?" -------------------------------------------------

def test_responder_y_cambiar_respuesta(cliente, sesiones):
    uid, cabecera = crear_cuenta(cliente)
    bid = guardar(sesiones, uid)

    r = responder(cliente, cabecera, bid, True)
    assert r.status_code == 200
    assert r.json()["respuesta"] is True
    assert r.json()["respondida_en"] is not None

    # Se equivocó de botón: la respuesta se reemplaza, no se duplica.
    assert responder(cliente, cabecera, bid, False).json()["respuesta"] is False
    assert cliente.get("/api/historial", headers=cabecera).json()["resumen"]["con_respuesta"] == 1


def test_no_puede_responder_busqueda_ajena(cliente, sesiones):
    uid_a, _ = crear_cuenta(cliente, "a@ejemplo.com")
    _, cabecera_b = crear_cuenta(cliente, "b@ejemplo.com")
    bid = guardar(sesiones, uid_a)
    r = responder(cliente, cabecera_b, bid, True)
    # Mismo 404 que si no existiera: no revela qué búsquedas hay.
    assert r.status_code == 404
    assert responder(cliente, cabecera_b, 9999, True).json() == r.json()


def test_responder_requiere_cuenta(cliente, sesiones):
    bid = guardar(sesiones, None)
    r = cliente.put(f"/api/historial/{bid}/respuesta", json={"era_esta": True})
    assert r.status_code == 401


def test_respuesta_debe_ser_booleana(cliente, sesiones):
    uid, cabecera = crear_cuenta(cliente)
    bid = guardar(sesiones, uid)
    r = cliente.put(
        f"/api/historial/{bid}/respuesta", json={"era_esta": "quizás"}, headers=cabecera
    )
    assert r.status_code == 422


# --- Filtros y resumen ------------------------------------------------------

@pytest.fixture
def historial_variado(cliente, sesiones):
    """Como el prototipo: 5 búsquedas, 4 con respuesta, 3 acertó."""
    uid, cabecera = crear_cuenta(cliente)
    respuestas = [
        ("texto", True), ("texto", False), ("voz", True), ("voz", None), ("archivo", True),
    ]
    for i, (origen, era_esta) in enumerate(respuestas):
        bid = guardar(sesiones, uid, f"Canción {i}", origen)
        if era_esta is not None:
            responder(cliente, cabecera, bid, era_esta)
    return cabecera


def test_resumen_como_el_prototipo(cliente, historial_variado):
    resumen = cliente.get("/api/historial", headers=historial_variado).json()["resumen"]
    assert resumen == {"total": 5, "con_respuesta": 4, "acertadas": 3}


@pytest.mark.parametrize("filtro, cantidad", [
    ("todas", 5), ("texto", 2), ("voz", 2), ("archivo", 1),
    ("acerto", 3), ("no_era", 1), ("sin_responder", 1),
])
def test_filtros(cliente, historial_variado, filtro, cantidad):
    datos = cliente.get(f"/api/historial?filtro={filtro}", headers=historial_variado).json()
    assert datos["total_filtrado"] == cantidad
    assert len(datos["busquedas"]) == cantidad
    # El resumen siempre es del historial completo, no del filtro.
    assert datos["resumen"]["total"] == 5


# --- Métrica "con usuarios reales" -----------------------------------------

def test_acierto_con_usuarios_reales(cliente, historial_variado, sesiones):
    with sesiones() as db:
        metrica = acierto_con_usuarios_reales(db)
    assert metrica["respuestas"] == 4
    assert metrica["acierto"] == 75.0
    assert metrica["por_origen"]["texto"] == {"respuestas": 2, "acierto": 50.0}
    assert metrica["por_origen"]["voz"] == {"respuestas": 1, "acierto": 100.0}


def test_acierto_sin_respuestas_es_none_no_cero(sesiones):
    with sesiones() as db:
        vacia = {"respuestas": 0, "acierto": None, "por_origen": {}}
        assert acierto_con_usuarios_reales(db) == vacia
