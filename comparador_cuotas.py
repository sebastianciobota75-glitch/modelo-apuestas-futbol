"""Comparador de cuotas entre casas: ¿cuándo paga Winamax (o cualquier casa, con --casas todas) más que el consenso?

Para cada selección de Winamax calcula la cuota justa del mercado (sin margen) y avisa cuando Winamax paga
más que esa cuota justa (valor) o mucho más (posible error de cuota).

Consenso (en este orden):
  1. Pinnacle sin margen (método de potencia, margen.py): la casa más afinada del mercado.
  2. Si no hay Pinnacle: mediana de las probabilidades sin margen de las demás casas (mínimo 3 casas).

Fuentes:
  - The Odds API (https://the-odds-api.com, plan gratis: 500 créditos/mes). Clave en ODDS_API_KEY o en
    ~/.config/apuestas/env. Trae Pinnacle, Winamax (winamax_fr / winamax_de), Betfair Exchange y otras 7 casas.
    Cada respuesta se guarda en data/comparador/ para poder repetir el análisis sin gastar créditos (--cache).
  - Cuotas de Winamax.es apuntadas a mano o con escaner_winamax.js en data/cuotas_winamax.csv
    (Partido,Mercado,Apuesta,Cuota). Si existen, sustituyen a las de Winamax Francia de la API.

Coste por ejecución (1 crédito = 1 mercado × 1 grupo de hasta 10 casas):
  fútbol 5 ligas × 2 mercados (Resultado, total de goles) = 10 · NBA 3 mercados = 3 · total 13 créditos.
  Córners y tarjetas (--corners) van partido a partido: ~2 créditos por partido y solo si alguna casa los da.

Uso:
  python comparador_cuotas.py                        # fútbol + NBA con la API
  python comparador_cuotas.py --ligas SP1 --sin-nba   # solo LaLiga (2 créditos)
  python comparador_cuotas.py --corners --ligas SP1   # añade córners y tarjetas partido a partido
  python comparador_cuotas.py --cache data/comparador/odds_api_2026-12-05_1130.json   # sin gastar créditos
Salida: resultados/comparador/comparador_<fecha>.csv (todas las selecciones) y un resumen por pantalla.
No apuesta nada: solo compara cuotas.
"""
import argparse
import glob
import json
import os
import re
import urllib.parse
from datetime import datetime

import numpy as np
import pandas as pd

from fuentes import ODDS_API_LIGAS, TraductorEquipos, _get_json, _norm
from margen import potencia

DIR = os.path.dirname(os.path.abspath(__file__))
DIR_CACHE = os.path.join(DIR, "data", "comparador")
DIR_SALIDA = os.path.join(DIR, "resultados", "comparador")
URL = "https://api.the-odds-api.com/v4/sports"

# 10 casas = 1 "región" de coste. Pinnacle es la referencia; Winamax la casa objetivo.
CASAS = ["pinnacle", "winamax_fr", "winamax_de", "betfair_ex_eu", "williamhill", "unibet_fr",
         "betclic_fr", "marathonbet", "onexbet", "sport888"]
NOMBRE_CASA = {"pinnacle": "Pinnacle", "winamax_fr": "Winamax FR", "winamax_de": "Winamax DE",
               "betfair_ex_eu": "Betfair Exchange", "williamhill": "William Hill", "unibet_fr": "Unibet",
               "betclic_fr": "Betclic", "marathonbet": "Marathonbet", "onexbet": "1xBet", "sport888": "888sport",
               "winamax_es": "Winamax ES (a mano)"}
# Comisión sobre la ganancia neta en los exchanges (Betfair: 5 % tarifa base; Matchbook y Smarkets: 2 %)
COMISION = {"betfair_ex_eu": 0.05, "betfair_ex_uk": 0.05, "matchbook": 0.02, "smarkets": 0.02}
NOMBRE_CASA.update({"betfair_ex_uk": "Betfair Exchange UK", "betfair_sb_uk": "Betfair Sportsbook", "matchbook": "Matchbook",
                    "smarkets": "Smarkets", "paddypower": "Paddy Power", "skybet": "Sky Bet", "ladbrokes_uk": "Ladbrokes",
                    "coral": "Coral", "betfred_uk": "Betfred", "betway": "Betway", "betvictor": "BetVictor",
                    "unibet_uk": "Unibet UK", "betsson": "Betsson", "nordicbet": "NordicBet", "tipico_de": "Tipico",
                    "pmu_fr": "PMU", "leovegas": "LeoVegas", "leovegas_se": "LeoVegas SE", "coolbet": "Coolbet",
                    "unibet_nl": "Unibet NL", "unibet_se": "Unibet SE", "codere_it": "Codere", "betano_uk": "Betano",
                    "boylesports": "BoyleSports", "virginbet": "Virgin Bet", "livescorebet": "LiveScore Bet",
                    "grosvenor": "Grosvenor", "casumo": "Casumo", "everygame": "Everygame", "betonlineag": "BetOnline",
                    "mybookieag": "MyBookie", "gtbets": "GTbets", "betanysports": "BetAnySports"})
NBA = "basketball_nba"
MERCADOS_FUTBOL = "h2h,totals"
MERCADOS_NBA = "h2h,spreads,totals"
MERCADOS_CORNERS = "alternate_totals_corners,alternate_team_totals_corners,alternate_totals_cards"

# Nombre del mercado tal como lo escribe Winamax
MERCADO_WINAMAX = {
    ("futbol", "h2h"): "Resultado", ("futbol", "totals"): "Número total de goles",
    ("futbol", "spreads"): "Hándicap asiático", ("futbol", "double_chance"): "Doble oportunidad",
    ("futbol", "draw_no_bet"): "Ganador sin empate", ("futbol", "btts"): "Ambos equipos marcan",
    ("futbol", "alternate_totals_corners"): "Número total de córners",
    ("futbol", "alternate_totals_cards"): "Número total de tarjetas",
    ("futbol", "alternate_team_totals_corners"): "Número de córners de {equipo}",
    ("nba", "h2h"): "Ganador (prórroga incluida)", ("nba", "spreads"): "Hándicap (prórroga incluida)",
    ("nba", "totals"): "Número total de puntos (prórroga incluida)",
}

# Backtest (backtest_comparador.py, 18.077 partidos, cuotas de cierre de football-data, EV entre el umbral y 25 %)
BACKTEST = {
    "blanda": "una sola casa blanda (Bet365) por encima de la justa de Pinnacle: ROI −8,3 % (IC −14,9/−1,6), 1.611 apuestas",
    "mejor_5": "la mejor cuota del mercado con EV > 5 %: ROI +5,3 % (IC +0,1/+10,6), 4.593 apuestas",
    "regla_80": "con probabilidad ≥ 80 % casi nunca hay valor: 32 casos con EV > 5 % en 10 temporadas",
}


def coma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- descarga
REGIONES = None  # si se fija (--regiones), se piden regiones enteras en vez de la lista CASAS


def pedir(ruta, mercados, clave):
    casas = {"regions": REGIONES} if REGIONES else {"bookmakers": ",".join(CASAS)}
    q = urllib.parse.urlencode({"apiKey": clave, **casas, "markets": mercados, "oddsFormat": "decimal", "dateFormat": "iso"})
    datos, cab = _get_json(f"{URL}/{ruta}?{q}")
    print(f"  {ruta.split('/')[0]}: créditos gastados {cab.get('x-requests-last', '?')}, "
          f"restantes {cab.get('x-requests-remaining', '?')}")
    return datos


def descargar(ligas, con_nba, corners, clave, max_partidos_corners):
    eventos = []
    for div in ligas:
        deporte = ODDS_API_LIGAS[div]
        evs = pedir(f"{deporte}/odds/", MERCADOS_FUTBOL, clave)
        for e in evs:
            e["_div"] = div
        eventos += evs
        if corners:
            for e in evs[:max_partidos_corners]:
                try:
                    det = pedir(f"{deporte}/events/{e['id']}/odds", MERCADOS_CORNERS, clave)
                except Exception as err:  # mercado no disponible para el partido
                    print(f"    sin córners/tarjetas para {e['home_team']} - {e['away_team']}: {err}")
                    continue
                for bk in det.get("bookmakers", []):
                    destino = next((b for b in e["bookmakers"] if b["key"] == bk["key"]), None)
                    if destino is None:
                        e["bookmakers"].append(bk)
                    else:
                        destino["markets"] += bk["markets"]
    if con_nba:
        evs = pedir(f"{NBA}/odds/", MERCADOS_NBA, clave)
        for e in evs:
            e["_div"] = "NBA"
        eventos += evs
    return eventos


# ---------------------------------------------------------------- tabla larga
def a_tabla(eventos):
    """Una fila por casa y selección: evento, mercado, línea, lado, cuota."""
    filas = []
    for e in eventos:
        dep = "nba" if e.get("_div") == "NBA" else "futbol"
        H, A = e["home_team"], e["away_team"]
        for bk in e.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk["key"].endswith("_lay"):  # en un exchange, la cuota "en contra" no es una apuesta a favor
                    continue
                for o in mk.get("outcomes", []):
                    nombre, punto = o.get("name"), o.get("point")
                    if mk["key"] in ("h2h", "draw_no_bet"):
                        lado = "1" if nombre == H else "2" if nombre == A else "X"
                    elif mk["key"] in ("spreads",):
                        lado = "1" if nombre == H else "2"
                    elif "team_totals" in mk["key"]:  # córners de un equipo: el equipo va en description
                        quien = "1" if o.get("description") == H else "2"
                        lado = f"{quien}:{'mas' if nombre == 'Over' else 'menos'}"
                    elif "totals" in mk["key"]:
                        lado = "mas" if nombre == "Over" else "menos"
                    else:
                        lado = nombre
                    # La línea identifica el par: en hándicap se guarda la del local (la del visitante es la opuesta)
                    linea = np.nan if punto is None else (float(punto) if lado != "2" or mk["key"] != "spreads" else -float(punto))
                    filas.append({"id": e["id"], "deporte": dep, "div": e.get("_div"), "inicio": e["commence_time"],
                                  "local": H, "visitante": A, "casa": bk["key"], "mercado": mk["key"],
                                  "linea": linea, "lado": lado, "cuota": float(o["price"])})
    return pd.DataFrame(filas)


def quitar_margen(t):
    """Probabilidad sin margen de cada casa en cada mercado completo (todas sus salidas presentes)."""
    t = t.copy()
    t["prob_casa"] = np.nan
    t["margen_%"] = np.nan
    clave = ["id", "casa", "mercado", "linea"]
    for _, g in t.groupby(clave, dropna=False):
        n_lados = 3 if (g["mercado"].iloc[0] == "h2h" and g["deporte"].iloc[0] == "futbol") else 2
        if len(g) != n_lados or g["lado"].duplicated().any():
            continue
        q = g["cuota"].values
        t.loc[g.index, "prob_casa"] = potencia(q)[0]
        t.loc[g.index, "margen_%"] = round(100 * ((1 / q).sum() - 1), 1)
    return t


def consenso(ref):
    """Probabilidad justa por selección con las casas de `ref` (sin la casa que se evalúa):
    Pinnacle si está; si no, mediana de las demás casas sin margen (≥3)."""
    clave = ["id", "mercado", "linea", "lado"]
    filas = []
    for k, g in ref.dropna(subset=["prob_casa"]).groupby(clave, dropna=False):
        pin = g[g["casa"] == "pinnacle"]
        if len(pin):
            p, fuente = float(pin["prob_casa"].iloc[0]), "Pinnacle sin margen"
        elif len(g) >= 3:
            p, fuente = float(g["prob_casa"].median()), f"mediana de {len(g)} casas sin margen"
        else:
            continue
        mejor = g.loc[g["cuota"].idxmax()]
        filas.append(dict(zip(clave, k), prob_justa=p, fuente_consenso=fuente, n_casas=len(g),
                          cuota_media=round(g["cuota"].mean(), 3), mejor_otra=mejor["cuota"],
                          casa_mejor_otra=NOMBRE_CASA.get(mejor["casa"], mejor["casa"])))
    return pd.DataFrame(filas)


def derivados(c, t):
    """Doble oportunidad y Ganador sin empate a partir del 1X2 justo (Winamax los da y la API no siempre)."""
    filas = []
    h2h = c[(c["mercado"] == "h2h") & c["linea"].isna()]
    fut = set(t.loc[t["deporte"] == "futbol", "id"])
    for i, g in h2h[h2h["id"].isin(fut)].groupby("id"):
        p = dict(zip(g["lado"], g["prob_justa"]))
        if set(p) != {"1", "X", "2"}:
            continue
        base = dict(id=i, linea=np.nan, fuente_consenso=g["fuente_consenso"].iloc[0] + " (derivada del 1X2)",
                    n_casas=g["n_casas"].min(), cuota_media=np.nan, mejor_otra=np.nan, casa_mejor_otra="")
        for lado, pr in (("1X", p["1"] + p["X"]), ("12", p["1"] + p["2"]), ("X2", p["X"] + p["2"])):
            filas.append({**base, "mercado": "double_chance", "lado": lado, "prob_justa": pr})
        for lado in ("1", "2"):
            filas.append({**base, "mercado": "draw_no_bet", "lado": lado, "prob_justa": p[lado] / (p["1"] + p["2"])})
    return pd.concat([c, pd.DataFrame(filas)], ignore_index=True) if filas else c


# ---------------------------------------------------------------- cuotas de Winamax.es a mano
def leer_winamax_manual(ruta, eventos):
    """data/cuotas_winamax.csv -> filas de la casa 'winamax_es' casadas con los partidos de la API."""
    if not ruta or not os.path.exists(ruta):
        return pd.DataFrame()
    w = pd.read_csv(ruta)
    trad = TraductorEquipos()
    por_partido = {}
    for e in eventos:
        if e.get("_div") == "NBA":
            continue
        clave = (_norm(trad(e["home_team"], e["_div"])), _norm(trad(e["away_team"], e["_div"])))
        por_partido[clave] = e
    filas, sin_casar = [], set()
    for _, r in w.iterrows():
        try:
            loc, vis = [_norm(x) for x in str(r["Partido"]).split("-", 1)]
        except ValueError:
            continue
        e = por_partido.get((loc, vis)) or next(
            (ev for (h, a), ev in por_partido.items() if (loc in h or h in loc) and (vis in a or a in vis)), None)
        if e is None:
            sin_casar.add(r["Partido"])
            continue
        merc, ap, cuota = r["Mercado"], str(r["Apuesta"]).strip(), float(r["Cuota"])
        m_ou = re.match(r"^(Más|Menos) de ([\d.,]+)$", ap)
        if merc == "1X2":
            lado = ap.split(" ")[0]
            fila = ("h2h", np.nan, lado)
        elif merc == "Goles totales" and m_ou:
            fila = ("totals", float(m_ou.group(2).replace(",", ".")), "mas" if m_ou.group(1) == "Más" else "menos")
        elif merc == "Doble oportunidad":
            fila = ("double_chance", np.nan, ap)
        elif merc == "Empate no apuesta":
            lado = "1" if _norm(ap) in _norm(str(r["Partido"]).split("-")[0]) else "2"
            fila = ("draw_no_bet", np.nan, lado)
        elif merc == "Ambos marcan":
            fila = ("btts", np.nan, "Yes" if ap.startswith("S") else "No")
        else:
            continue  # mercados sin consenso en la API (margen de victoria, rangos...)
        filas.append({"id": e["id"], "deporte": "futbol", "div": e["_div"], "inicio": e["commence_time"],
                      "local": e["home_team"], "visitante": e["away_team"], "casa": "winamax_es",
                      "mercado": fila[0], "linea": fila[1], "lado": fila[2], "cuota": cuota})
    if sin_casar:
        print(f"  Winamax a mano: sin partido en la API para {', '.join(sorted(sin_casar))}")
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- comparación
def etiqueta(r):
    """Selección en el lenguaje de Winamax."""
    m, lado, L = r["mercado"], r["lado"], r["linea"]
    H, A = r["local"], r["visitante"]
    if m in ("h2h", "draw_no_bet"):
        return {"1": H, "2": A, "X": "Empate"}[lado]
    if m == "double_chance":
        return {"1X": f"{H} o empate", "12": f"{H} o {A}", "X2": f"Empate o {A}"}[lado]
    if m == "spreads":
        v = L if lado == "1" else -L
        return f"{H if lado == '1' else A} ({'+' if v > 0 else ''}{coma(v, 1)})"
    if "team_totals" in m:
        return f"{'Más' if lado.endswith('mas') else 'Menos'} de {coma(L, 1)}"
    if "totals" in m:
        return f"{'Más' if lado == 'mas' else 'Menos'} de {coma(L, 1)}"
    if m == "btts":
        return "Sí" if lado == "Yes" else "No"
    return str(lado)


def _cruzar(obj, c):
    obj = obj.copy()
    obj["linea_k"] = obj["linea"].fillna(-999)
    c = c.copy()
    c["linea_k"] = c["linea"].fillna(-999)
    return obj.merge(c.drop(columns="linea"), on=["id", "mercado", "linea_k", "lado"], how="inner").drop(columns="linea_k")


# Casas con licencia de la DGOJ en España, con el feed de The Odds API que más se le parece.
# La API no da las versiones .es: Winamax ES ~ winamax_fr/de, Codere ES ~ codere_it, LeoVegas.es ~ leovegas (UK).
# El Exchange de Betfair.es es un mercado solo para España: sus cuotas pueden diferir de las de betfair_ex_eu/uk.
# Bet365, Bwin, Sportium, Pokerstars, Kirolbet o Retabet no están en la API (en Europa/Reino Unido).
CASAS_ESPANA = ["winamax_fr", "winamax_de", "betfair_ex_eu", "betfair_ex_uk", "betfair_sb_uk", "williamhill",
                "sport888", "betway", "marathonbet", "codere_it", "leovegas"]


def comparar(t, ev_min, ev_error, prob_min, casas="espana"):
    """casas='espana': solo casas con licencia en España (CASAS_ESPANA); las demás sirven para la cuota justa.
    casas='winamax': solo Winamax (ES a mano > FR > DE). casas='todas': cada casa contra el consenso de las demás.
    También vale una lista de claves separada por comas (p. ej. 'betfair_ex_eu,betfair_sb_uk,williamhill')."""
    t = quitar_margen(t)
    trozos = []
    if casas == "winamax":
        win = t[t["casa"].str.startswith("winamax")].copy()
        orden = {"winamax_es": 0, "winamax_fr": 1, "winamax_de": 2}
        win["_o"] = win["casa"].map(orden)
        win = win.sort_values("_o").drop_duplicates(["id", "mercado", "linea", "lado"]).drop(columns="_o")
        c = derivados(consenso(t[~t["casa"].str.startswith("winamax")]), t)
        trozos.append(_cruzar(win, c))
    else:
        if casas == "todas":
            lista = sorted(t["casa"].unique())
        elif casas == "espana":
            lista = [k for k in CASAS_ESPANA if k in set(t["casa"])]
        else:
            lista = [k.strip() for k in casas.split(",")]
        for casa in lista:
            # Las casas del mismo grupo (Winamax FR/DE/ES, Betfair...) no cuentan para el consenso de su hermana
            grupo = casa.split("_")[0]
            ref = t[t["casa"].str.split("_").str[0] != grupo]
            c = derivados(consenso(ref), t)
            trozos.append(_cruzar(t[t["casa"] == casa], c))
    x = pd.concat(trozos, ignore_index=True) if trozos else pd.DataFrame()
    if x.empty:
        return x
    # En los exchanges se paga comisión sobre la ganancia: se compara la cuota neta
    com = x["casa"].map(COMISION).fillna(0.0)
    x["cuota_neta"] = 1 + (x["cuota"] - 1) * (1 - com)
    x["cuota_justa"] = 1 / x["prob_justa"]
    x["ev_%"] = 100 * (x["cuota_neta"] * x["prob_justa"] - 1)
    x["diferencia_vs_mejor_otra_%"] = 100 * (x["cuota"] / x["mejor_otra"] - 1)
    x["mercado_winamax"] = [MERCADO_WINAMAX.get((d, m), m).format(equipo=h if str(l).startswith("1:") else v)
                            for d, m, l, h, v in zip(x["deporte"], x["mercado"], x["lado"], x["local"], x["visitante"])]
    x["apuesta"] = x.apply(etiqueta, axis=1)
    x["partido"] = x["local"] + " - " + x["visitante"]

    def aviso(r):
        if r["ev_%"] >= 100 * ev_error:
            return "POSIBLE ERROR DE CUOTA"
        if r["ev_%"] >= 100 * ev_min:
            return "VALOR"
        return ""
    x["aviso"] = x.apply(aviso, axis=1).fillna("")
    x["cumple_80"] = x["prob_justa"] >= prob_min

    def justificar(r):
        neta = f" ({coma(r['cuota_neta'])} tras la comisión del exchange)" if r["cuota_neta"] < r["cuota"] - 1e-9 else ""
        p = f"{NOMBRE_CASA.get(r['casa'], r['casa'])} paga {coma(r['cuota'])}{neta} en «{r['apuesta']}» ({r['mercado_winamax']}). "
        p += f"Cuota justa del mercado: {coma(r['cuota_justa'])} ({coma(100 * r['prob_justa'], 1)} %, {r['fuente_consenso']}). "
        if pd.notna(r["mejor_otra"]):
            p += (f"Otras {int(r['n_casas'])} casas: media {coma(r['cuota_media'])}, mejor {coma(r['mejor_otra'])} "
                  f"({r['casa_mejor_otra']}). ")
        p += f"Valor esperado {'+' if r['ev_%'] >= 0 else ''}{coma(r['ev_%'], 1)} %."
        if r["aviso"] == "POSIBLE ERROR DE CUOTA":
            p += " Diferencia muy grande: comprueba que la línea y el mercado son los mismos; si es un error, la casa puede anularla."
        return p
    x["justificacion"] = x.apply(justificar, axis=1)
    cols = ["aviso", "cumple_80", "deporte", "div", "inicio", "partido", "mercado_winamax", "apuesta", "casa",
            "cuota", "cuota_neta", "cuota_justa", "prob_justa", "ev_%", "fuente_consenso", "n_casas", "cuota_media", "mejor_otra",
            "casa_mejor_otra", "diferencia_vs_mejor_otra_%", "justificacion"]
    x = x[cols].sort_values("ev_%", ascending=False)
    x["casa"] = x["casa"].map(lambda k: NOMBRE_CASA.get(k, k))
    for col, d in (("cuota_justa", 3), ("prob_justa", 4), ("ev_%", 2), ("diferencia_vs_mejor_otra_%", 2)):
        x[col] = x[col].round(d)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ligas", default="SP1,E0,D1,I1,F1", help="códigos football-data separados por comas")
    ap.add_argument("--sin-nba", action="store_true")
    ap.add_argument("--corners", action="store_true", help="córners y tarjetas partido a partido (gasta más)")
    ap.add_argument("--max-partidos-corners", type=int, default=10)
    ap.add_argument("--cache", help="JSON guardado de una ejecución anterior (no gasta créditos)")
    ap.add_argument("--winamax", default=os.path.join(DIR, "data", "cuotas_winamax.csv"),
                    help="cuotas de Winamax.es a mano (Partido,Mercado,Apuesta,Cuota); '' para no usarlas")
    ap.add_argument("--ev-min", type=float, default=0.02, help="EV mínimo para marcar VALOR (0,02 = 2 %%)")
    ap.add_argument("--ev-error", type=float, default=0.10, help="EV para marcar POSIBLE ERROR DE CUOTA")
    ap.add_argument("--prob-min", type=float, default=0.80, help="regla de sebas: probabilidad mínima")
    ap.add_argument("--casas", default="espana",
                    help="'espana' (por defecto: casas con licencia en España), 'winamax', 'todas' "
                         "(cada casa contra las demás) o claves separadas por comas")
    ap.add_argument("--regiones", default=None,
                    help="regiones de The Odds API en vez de la lista fija de 10 casas, p. ej. 'eu,uk' "
                         "(1 crédito por región y mercado; 'uk' trae Betfair Sportsbook, Paddy Power, Sky Bet...)")
    a = ap.parse_args()

    if a.cache:
        eventos = json.load(open(a.cache))
        print(f"Usando {a.cache} ({len(eventos)} partidos, 0 créditos)")
    else:
        clave = os.environ.get("ODDS_API_KEY")
        if not clave:
            raise SystemExit("Falta ODDS_API_KEY. Sácala gratis en https://the-odds-api.com (botón 'Get API Key') y ponla "
                             "en ~/.config/apuestas/env como ODDS_API_KEY=tu_clave, o usa --cache con un JSON guardado.")
        global REGIONES
        REGIONES = a.regiones
        ligas = [l for l in a.ligas.split(",") if l in ODDS_API_LIGAS]
        eventos = descargar(ligas, not a.sin_nba, a.corners, clave, a.max_partidos_corners)
        os.makedirs(DIR_CACHE, exist_ok=True)
        ruta = os.path.join(DIR_CACHE, f"odds_api_{datetime.now():%Y-%m-%d_%H%M}.json")
        json.dump(eventos, open(ruta, "w"))
        print(f"Guardado {ruta}")

    t = a_tabla(eventos)
    manual = leer_winamax_manual(a.winamax, eventos)
    if len(manual):
        t = pd.concat([t, manual], ignore_index=True)
    if t.empty:
        raise SystemExit("La API no devolvió cuotas.")
    res = comparar(t, a.ev_min, a.ev_error, a.prob_min, a.casas)
    os.makedirs(DIR_SALIDA, exist_ok=True)
    salida = os.path.join(DIR_SALIDA, f"comparador_{datetime.now():%Y-%m-%d}.csv")
    res.to_csv(salida, index=False)

    n_win = t["casa"].str.startswith("winamax").groupby(t["id"]).any().sum()
    print(f"\n{t['id'].nunique()} partidos, {n_win} con cuotas de Winamax, {t['casa'].nunique()} casas, "
          f"{len(res)} selecciones comparadas ({a.casas}) -> {salida}")
    for titulo, sub in (("POSIBLES ERRORES DE CUOTA", res[res["aviso"] == "POSIBLE ERROR DE CUOTA"]),
                        (f"VALOR con probabilidad ≥ {a.prob_min:.0%} (regla de sebas)",
                         res[(res["aviso"] == "VALOR") & res["cumple_80"]]),
                        ("VALOR por debajo del 80 % (solo informativo)", res[(res["aviso"] == "VALOR") & ~res["cumple_80"]])):
        print(f"\n== {titulo}: {len(sub)}")
        for _, r in sub.head(15).iterrows():
            print(f"  [{r['div']}] {r['partido']}: {r['justificacion']}")
    print("\nBacktest (backtest_comparador.py):")
    for v in BACKTEST.values():
        print(f"  - {v}")


if __name__ == "__main__":
    main()
