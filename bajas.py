"""Bajas, lesiones, sanciones y alineaciones.

Dos formas de cargarlas:
  1. Manual: data/bajas.csv con columnas Div,Equipo,Jugador,Importancia,Motivo,Fuente
     Importancia de 0 a 1: 1 = jugador clave e insustituible, 0.5 = titular habitual,
     0.2 = rotación, 0.1 = suplente.
  2. Automática con API-Football (variable API_FOOTBALL_KEY): lesionados y sancionados del
     partido (/injuries) y, si ya se publicaron (≈40 min antes), las alineaciones (/fixtures/lineups).
     La importancia se calcula con las estadísticas de la temporada (/players): proporción de
     minutos jugados y participación en goles y asistencias del equipo.

Cómo afecta al modelo: cada punto de importancia ausente multiplica los goles esperados del
equipo por exp(-ALFA_ATAQUE) y los del rival por exp(+ALFA_DEFENSA). Con los valores por
defecto, perder a un jugador clave (1.0) quita ≈6 % de goles al equipo y da ≈3 % más al rival.
OJO: estos coeficientes son una hipótesis razonable, NO están validados con un backtest,
porque no hay datos históricos gratuitos de bajas para miles de partidos.
Además, las cuotas ya incluyen las bajas conocidas, así que el ajuste solo aporta si
la noticia sale después de que se fijaron las cuotas.
"""
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

import fuentes  # noqa: F401  (carga las claves privadas de ~/.config/apuestas/env)

RAIZ = os.path.dirname(os.path.abspath(__file__))
ARCHIVO = os.path.join(RAIZ, "data", "bajas.csv")
ALFA_ATAQUE, ALFA_DEFENSA = 0.06, 0.03
BASE_API = "https://v3.football.api-sports.io"


def cargar_manual(ruta=ARCHIVO):
    if not os.path.exists(ruta):
        return pd.DataFrame(columns=["Div", "Equipo", "Jugador", "Importancia", "Motivo", "Fuente"])
    return pd.read_csv(ruta)


def impacto(bajas, equipo):
    return float(bajas.loc[bajas["Equipo"] == equipo, "Importancia"].sum())


def ajustar_goles(lam, mu, local, visitante, bajas):
    """Devuelve (lam, mu) ajustados por las bajas de cada equipo."""
    il, iv = impacto(bajas, local), impacto(bajas, visitante)
    lam2 = lam * np.exp(-ALFA_ATAQUE * il + ALFA_DEFENSA * iv)
    mu2 = mu * np.exp(-ALFA_ATAQUE * iv + ALFA_DEFENSA * il)
    return lam2, mu2, il, iv


# ------------------------------------------------------------------ API-Football
def _api(ruta, **params):
    clave = os.environ["API_FOOTBALL_KEY"]
    req = urllib.request.Request(f"{BASE_API}/{ruta}?{urllib.parse.urlencode(params)}",
                                 headers={"x-apisports-key": clave})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def importancia_jugadores(team_id, season, cache_dir=os.path.join(RAIZ, "data", "cache_jugadores")):
    """{player_id: (nombre, importancia)} a partir de minutos y goles+asistencias. Se guarda 7 días."""
    os.makedirs(cache_dir, exist_ok=True)
    ruta = os.path.join(cache_dir, f"{team_id}_{season}.json")
    if os.path.exists(ruta) and (pd.Timestamp.now().timestamp() - os.path.getmtime(ruta)) < 7 * 86400:
        datos = json.load(open(ruta))
    else:
        datos, pagina, total = [], 1, 1
        while pagina <= total:
            r = _api("players", team=team_id, season=season, page=pagina)
            datos += r.get("response", [])
            total = r.get("paging", {}).get("total", 1)
            pagina += 1
        json.dump(datos, open(ruta, "w"))
    filas = []
    for d in datos:
        st = d["statistics"][0] if d.get("statistics") else {}
        g = st.get("games", {}) or {}
        go = st.get("goals", {}) or {}
        filas.append((d["player"]["id"], d["player"]["name"], g.get("minutes") or 0,
                      (go.get("total") or 0) + (go.get("assists") or 0)))
    if not filas:
        return {}
    df = pd.DataFrame(filas, columns=["id", "nombre", "min", "ga"])
    share_min = df["min"] / max(df["min"].max(), 1)            # 1 = el que más juega
    share_ga = df["ga"] / max(df["ga"].sum(), 1)              # parte de goles+asist. del equipo
    imp = (0.6 * share_min + 0.4 * np.clip(share_ga * 4, 0, 1)).clip(0, 1)
    return {i: (n, round(float(v), 2)) for i, n, v in zip(df["id"], df["nombre"], imp)}


def bajas_api_football(fixture_id, season, div, traducir=lambda n, d: n):
    """Bajas de un partido: lesionados/sancionados y, si hay alineación, titulares habituales que no salen."""
    filas = []
    for item in _api("injuries", fixture=fixture_id).get("response", []):
        team = item["team"]
        imp = importancia_jugadores(team["id"], season)
        nombre, valor = imp.get(item["player"]["id"], (item["player"]["name"], 0.2))
        filas.append({"Div": div, "Equipo": traducir(team["name"], div), "Jugador": nombre,
                      "Importancia": valor, "Motivo": item["player"].get("reason", ""), "Fuente": "API-Football"})
    alineaciones = _api("fixtures/lineups", fixture=fixture_id).get("response", [])
    for al in alineaciones:  # con alineación oficial: ausentes = los 11 que más juegan y no son titulares
        team = al["team"]
        imp = importancia_jugadores(team["id"], season)
        titulares = {p["player"]["id"] for p in al.get("startXI", [])}
        habituales = sorted(imp.items(), key=lambda kv: -kv[1][1])[:11]
        ya = {f["Jugador"] for f in filas}
        for pid, (nombre, valor) in habituales:
            if pid not in titulares and nombre not in ya:
                filas.append({"Div": div, "Equipo": traducir(team["name"], div), "Jugador": nombre,
                              "Importancia": round(valor * 0.7, 2), "Motivo": "no es titular",
                              "Fuente": "API-Football alineación"})
    return pd.DataFrame(filas)
