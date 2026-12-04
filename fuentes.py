"""Fuentes de próximos partidos y cuotas.

Orden de preferencia (modo "auto"):
  1. The Odds API   -> si existe la variable de entorno ODDS_API_KEY
  2. API-Football   -> si existe la variable de entorno API_FOOTBALL_KEY
  3. football-data.co.uk (fixtures.csv, gratis y sin clave)

Todas devuelven un DataFrame con las columnas que espera el modelo:
Div, Date, HomeTeam, AwayTeam, AvgH/D/A, MaxH/D/A, B365H/D/A (si existe), PSH/D/A (si existe)
Los nombres de equipo se traducen a los de football-data para que cuadren con el histórico.
"""
import difflib
import io
import json
import os
import re
import unicodedata
import urllib.parse
import urllib.request
from datetime import date, timedelta

import numpy as np
import pandas as pd

from features import leer_csv, parsear_fecha

# Claves privadas: ~/.config/apuestas/env (fuera del proyecto compartido)
_ENV_PRIVADO = os.path.expanduser("~/.config/apuestas/env")
if os.path.exists(_ENV_PRIVADO):
    for _l in open(_ENV_PRIVADO):
        if "=" in _l and not _l.startswith("#"):
            _k, _v = _l.strip().split("=", 1)
            os.environ.setdefault(_k, _v)

# Códigos football-data -> claves de cada API
ODDS_API_LIGAS = {"E0": "soccer_epl", "SP1": "soccer_spain_la_liga", "D1": "soccer_germany_bundesliga",
                  "I1": "soccer_italy_serie_a", "F1": "soccer_france_ligue_one"}
API_FOOTBALL_LIGAS = {"E0": 39, "SP1": 140, "D1": 78, "I1": 135, "F1": 61}

# Equivalencias manuales cuando el parecido de nombres no basta
ALIAS_EQUIPOS = {
    "manchester united": "Man United", "manchester city": "Man City", "tottenham hotspur": "Tottenham",
    "wolverhampton wanderers": "Wolves", "wolverhampton": "Wolves", "nottingham forest": "Nott'm Forest",
    "newcastle united": "Newcastle", "brighton and hove albion": "Brighton", "brighton & hove albion": "Brighton",
    "west ham united": "West Ham", "leeds united": "Leeds", "sheffield united": "Sheffield United",
    "atletico madrid": "Ath Madrid", "atletico de madrid": "Ath Madrid", "athletic bilbao": "Ath Bilbao",
    "athletic club": "Ath Bilbao", "real betis": "Betis", "celta vigo": "Celta", "rayo vallecano": "Vallecano",
    "real sociedad": "Sociedad", "espanyol": "Espanol", "deportivo alaves": "Alaves", "alaves": "Alaves",
    "real oviedo": "Oviedo", "bayern munich": "Bayern Munich", "fc bayern munchen": "Bayern Munich",
    "borussia dortmund": "Dortmund", "borussia monchengladbach": "M'gladbach", "bayer leverkusen": "Leverkusen",
    "eintracht frankfurt": "Ein Frankfurt", "vfb stuttgart": "Stuttgart", "1. fc koln": "FC Koln",
    "fc koln": "FC Koln", "vfl wolfsburg": "Wolfsburg", "sc freiburg": "Freiburg", "1899 hoffenheim": "Hoffenheim",
    "tsg hoffenheim": "Hoffenheim", "fsv mainz 05": "Mainz", "mainz 05": "Mainz", "werder bremen": "Werder Bremen",
    "fc st. pauli": "St Pauli", "st. pauli": "St Pauli", "hamburger sv": "Hamburg", "1. fc union berlin": "Union Berlin",
    "inter milan": "Inter", "internazionale": "Inter", "ac milan": "Milan", "as roma": "Roma", "ss lazio": "Lazio",
    "hellas verona": "Verona", "paris saint germain": "Paris SG", "paris saint-germain": "Paris SG",
    "olympique marseille": "Marseille", "olympique de marseille": "Marseille", "olympique lyonnais": "Lyon",
    "as monaco": "Monaco", "stade rennais": "Rennes", "saint-etienne": "St Etienne", "as saint-etienne": "St Etienne",
    "rc lens": "Lens", "lille osc": "Lille", "ogc nice": "Nice", "stade brestois 29": "Brest", "rc strasbourg": "Strasbourg",
    "paris fc": "Paris FC", "manchester utd": "Man United", "man utd": "Man United", "gladbach": "M'gladbach",
    "koln": "FC Koln", "cologne": "FC Koln", "nottingham": "Nott'm Forest", "hamburg sv": "Hamburg",
}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s.replace("-", " ")).strip()


class TraductorEquipos:
    """Traduce nombres de una API a los nombres del histórico de football-data."""

    def __init__(self, historico=None, estricto=False):
        self.por_liga = {} if historico is None else {
            d: sorted(set(g["HomeTeam"]) | set(g["AwayTeam"])) for d, g in historico.groupby("Div")}
        self.estricto = estricto
        self.no_encontrados = set()

    def __call__(self, nombre, div):
        conocidos = self.por_liga.get(div, [])
        n = _norm(nombre)
        if n in ALIAS_EQUIPOS:
            return ALIAS_EQUIPOS[n]
        normales = {_norm(c): c for c in conocidos}
        if n in normales:
            return normales[n]
        limpio = re.sub(r"\b(fc|cf|ac|as|sc|afc|ssc|ud|cd|rcd|ca|club|calcio|de|1\.)\b", "", n).strip()
        parecidos = [c for cn, c in normales.items()
                     if limpio and (limpio == cn or (min(len(limpio), len(cn)) >= 5 and (limpio in cn or cn in limpio)))]
        if len(parecidos) == 1:
            return parecidos[0]
        m = difflib.get_close_matches(limpio or n, list(normales), n=1, cutoff=0.85 if self.estricto else 0.6)
        if m:
            return normales[m[0]]
        self.no_encontrados.add(f"{div}: {nombre}")
        return nombre  # equipo nuevo: el modelo le dará un Elo de recién ascendido


def _get_json(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode()), dict(r.headers)


def _resumir_cuotas(fila, cuotas_por_casa):
    """cuotas_por_casa: {casa: (H, D, A)} -> columnas Avg, Max, B365, PS."""
    if not cuotas_por_casa:
        return fila
    arr = np.array(list(cuotas_por_casa.values()), dtype=float)
    for i, res in enumerate("HDA"):
        fila[f"Avg{res}"] = round(float(np.nanmean(arr[:, i])), 3)
        fila[f"Max{res}"] = float(np.nanmax(arr[:, i]))
    for casa, pre in (("bet365", "B365"), ("pinnacle", "PS")):
        for k, v in cuotas_por_casa.items():
            if casa in k.lower().replace(" ", ""):
                fila.update({f"{pre}H": v[0], f"{pre}D": v[1], f"{pre}A": v[2]})
    return fila


# ---------------------------------------------------------------- The Odds API
def de_odds_api(ligas, traducir, clave=None):
    clave = clave or os.environ["ODDS_API_KEY"]
    filas = []
    for div in ligas:
        if div not in ODDS_API_LIGAS:
            continue
        q = urllib.parse.urlencode({"apiKey": clave, "regions": "eu,uk", "markets": "h2h", "oddsFormat": "decimal"})
        eventos, cab = _get_json(f"https://api.the-odds-api.com/v4/sports/{ODDS_API_LIGAS[div]}/odds/?{q}")
        filas += parsear_odds_api(eventos, div, traducir)
        print(f"  The Odds API {div}: {len(eventos)} partidos (peticiones restantes: {cab.get('x-requests-remaining', '?')})")
    return pd.DataFrame(filas)


def parsear_odds_api(eventos, div, traducir):
    filas = []
    for ev in eventos:
        cuotas = {}
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk.get("key") != "h2h":
                    continue
                o = {x["name"]: x["price"] for x in mk.get("outcomes", [])}
                if ev["home_team"] in o and ev["away_team"] in o and "Draw" in o:
                    cuotas[bk["key"]] = (o[ev["home_team"]], o["Draw"], o[ev["away_team"]])
        fila = {"Div": div, "Date": pd.Timestamp(ev["commence_time"]).tz_convert(None).normalize(),
                "HomeTeam": traducir(ev["home_team"], div), "AwayTeam": traducir(ev["away_team"], div)}
        filas.append(_resumir_cuotas(fila, cuotas))
    return filas


# ---------------------------------------------------------------- API-Football
def de_api_football(ligas, traducir, clave=None, dias=7):
    clave = clave or os.environ["API_FOOTBALL_KEY"]
    cab = {"x-apisports-key": clave}
    base = "https://v3.football.api-sports.io"
    hoy = date.today()
    temporada = hoy.year if hoy.month >= 7 else hoy.year - 1
    filas = []
    for div in ligas:
        if div not in API_FOOTBALL_LIGAS:
            continue
        q = urllib.parse.urlencode({"league": API_FOOTBALL_LIGAS[div], "season": temporada,
                                    "from": hoy.isoformat(), "to": (hoy + timedelta(days=dias)).isoformat()})
        fx, _ = _get_json(f"{base}/fixtures?{q}", cab)
        if fx.get("errors"):
            print(f"  API-Football {div}: {fx['errors']}")
        cuotas_fx = {}
        pagina, total = 1, 1
        while pagina <= total:  # cuotas 1X2 (bet=1) de toda la liga en pocas peticiones
            q = urllib.parse.urlencode({"league": API_FOOTBALL_LIGAS[div], "season": temporada, "bet": 1, "page": pagina})
            od, _ = _get_json(f"{base}/odds?{q}", cab)
            total = od.get("paging", {}).get("total", 1)
            cuotas_fx.update(parsear_odds_api_football(od))
            pagina += 1
        n = 0
        for f in fx.get("response", []):
            fid = f["fixture"]["id"]
            fila = {"Div": div, "Date": pd.Timestamp(f["fixture"]["date"]).tz_convert(None).normalize(),
                    "HomeTeam": traducir(f["teams"]["home"]["name"], div),
                    "AwayTeam": traducir(f["teams"]["away"]["name"], div)}
            filas.append(_resumir_cuotas(fila, cuotas_fx.get(fid, {})))
            n += 1
        print(f"  API-Football {div}: {n} partidos, {sum(1 for f in filas[-n:] if 'AvgH' in f) if n else 0} con cuotas")
    return pd.DataFrame(filas)


def parsear_odds_api_football(od):
    """-> {fixture_id: {casa: (H, D, A)}}"""
    out = {}
    for item in od.get("response", []):
        casas = {}
        for bk in item.get("bookmakers", []):
            for bet in bk.get("bets", []):
                if bet.get("id") == 1 or bet.get("name") == "Match Winner":
                    v = {x["value"]: float(x["odd"]) for x in bet.get("values", [])}
                    if {"Home", "Draw", "Away"} <= set(v):
                        casas[bk["name"]] = (v["Home"], v["Draw"], v["Away"])
        out[item["fixture"]["id"]] = casas
    return out


# ---------------------------------------------------------------- football-data
def de_football_data(ligas, traducir=None):
    req = urllib.request.Request("https://www.football-data.co.uk/fixtures.csv", headers={"User-Agent": "Mozilla/5.0"})
    df = leer_csv(io.BytesIO(urllib.request.urlopen(req, timeout=30).read()))
    df = df[df["Div"].isin(ligas)].copy()
    df["Date"] = parsear_fecha(df["Date"].astype(str))
    print(f"  football-data.co.uk: {len(df)} partidos")
    return df


def obtener_proximos(ligas, historico, fuente="auto"):
    traducir = TraductorEquipos(historico)
    orden = {"auto": ["oddsapi", "apifootball", "footballdata"]}.get(fuente, [fuente])
    funciones = {"oddsapi": (de_odds_api, "ODDS_API_KEY"), "apifootball": (de_api_football, "API_FOOTBALL_KEY"),
                 "footballdata": (de_football_data, None)}
    for f in orden:
        fn, var = funciones[f]
        if var and not os.environ.get(var):
            if fuente != "auto":
                raise SystemExit(f"Falta la variable de entorno {var}")
            continue
        try:
            print(f"Fuente: {f}")
            df = fn(ligas, traducir)
            if len(df) and "AvgH" in df and df["AvgH"].notna().any():
                if traducir.no_encontrados:
                    print("  Aviso, equipos sin equivalencia en el histórico:", sorted(traducir.no_encontrados))
                return df
            print("  Sin partidos con cuotas, pruebo la siguiente fuente")
        except Exception as e:
            print(f"  Error con {f}: {e}")
            if fuente != "auto":
                raise
    raise SystemExit("Ninguna fuente devolvió partidos con cuotas.")
