"""NBA: probabilidades y selecciones para los PRÓXIMOS partidos, con el lenguaje de Winamax.

Mercados (prórroga incluida, como en Winamax):
- Ganador:          "Gana Boston Celtics"
- Hándicap:         "Boston Celtics gana por más de 5,5 puntos" /
                    "Boston Celtics no gana por más de 5,5 puntos" (cubre el rival)
- Total de puntos:  "Más de 224,5 puntos en el partido" / "Menos de 224,5 puntos en el partido"

Fuentes:
1. --archivo mis_partidos.csv  (columnas, las de hándicap y total son opcionales):
       Fecha, Local, Visitante, cuota_local, cuota_visitante,
       handicap_local, cuota_handicap_local, cuota_handicap_visitante,
       total, cuota_mas, cuota_menos
   handicap_local es lo que muestra Winamax junto al local: "Celtics -5,5" -> -5.5.
   Sin cuota de hándicap o total se supone 1,91.
2. The Odds API (variable ODDS_API_KEY): cuotas de Winamax si las publica, si no la media.

Uso:
    python nba/predecir_nba.py --archivo nba/ejemplo_partidos_nba.csv
    python nba/predecir_nba.py --banca 112 --prob-min 0.84
"""
import argparse
import os
import re
import sys
import unicodedata
import urllib.parse

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

from features_nba import RAIZ, cargar_historico, crear_features

sys.path.insert(0, RAIZ)

CUOTA_LINEA = 1.909
ALIAS = {"sixers": "Philadelphia 76ers", "blazers": "Portland Trail Blazers", "cavs": "Cleveland Cavaliers",
         "wolves": "Minnesota Timberwolves", "mavs": "Dallas Mavericks", "la clippers": "Los Angeles Clippers",
         "la lakers": "Los Angeles Lakers", "okc": "Oklahoma City Thunder", "nola": "New Orleans Pelicans",
         "gsw": "Golden State Warriors", "warriors": "Golden State Warriors", "nyk": "New York Knicks"}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s).strip()


def traducir(nombre, equipos):
    n = _norm(nombre)
    if n in ALIAS:
        return ALIAS[n]
    candidatos = [e for e in equipos if n == _norm(e) or n in _norm(e)]
    if len(candidatos) == 1:
        return candidatos[0]
    raise ValueError(f"No reconozco el equipo '{nombre}' (opciones: {', '.join(sorted(equipos))})")


def _num(x):
    return pd.to_numeric(pd.Series(x).astype(str).str.replace(",", "."), errors="coerce").to_numpy()


def de_archivo(ruta, equipos):
    d = pd.read_csv(ruta, sep=None, engine="python")
    out = pd.DataFrame({"Date": pd.to_datetime(d["Fecha"], dayfirst=True),
                        "HomeTeam": [traducir(x, equipos) for x in d["Local"]],
                        "AwayTeam": [traducir(x, equipos) for x in d["Visitante"]],
                        "OddsH": _num(d["cuota_local"]), "OddsA": _num(d["cuota_visitante"])})
    opc = {"handicap_local": "hcp", "cuota_handicap_local": "c_hcp_h", "cuota_handicap_visitante": "c_hcp_a",
           "total": "OU", "cuota_mas": "c_mas", "cuota_menos": "c_menos"}
    for col, nuevo in opc.items():
        out[nuevo] = _num(d[col]) if col in d else np.nan
    out["Spread"] = -out["hcp"]
    return out


def de_odds_api(equipos, clave):
    from fuentes import _get_json
    q = urllib.parse.urlencode({"apiKey": clave, "regions": "eu", "markets": "h2h,spreads,totals",
                                "oddsFormat": "decimal"})
    eventos, cab = _get_json(f"https://api.the-odds-api.com/v4/sports/basketball_nba/odds/?{q}")
    print(f"The Odds API: {len(eventos)} partidos (peticiones restantes: {cab.get('x-requests-remaining', '?')})")
    filas = []
    for ev in eventos:
        h, a = traducir(ev["home_team"], equipos), traducir(ev["away_team"], equipos)
        casas = ev.get("bookmakers", [])
        wina = [b for b in casas if "winamax" in b["key"]]
        usar = wina[:1] or casas
        acum = {k: [] for k in ["OddsH", "OddsA", "hcp", "c_hcp_h", "c_hcp_a", "OU", "c_mas", "c_menos"]}
        for b in usar:
            for m in b["markets"]:
                o = {x["name"]: x for x in m["outcomes"]}
                if m["key"] == "h2h" and ev["home_team"] in o:
                    acum["OddsH"].append(o[ev["home_team"]]["price"])
                    acum["OddsA"].append(o[ev["away_team"]]["price"])
                elif m["key"] == "spreads" and ev["home_team"] in o:
                    acum["hcp"].append(o[ev["home_team"]]["point"])
                    acum["c_hcp_h"].append(o[ev["home_team"]]["price"])
                    acum["c_hcp_a"].append(o[ev["away_team"]]["price"])
                elif m["key"] == "totals" and "Over" in o:
                    acum["OU"].append(o["Over"]["point"])
                    acum["c_mas"].append(o["Over"]["price"])
                    acum["c_menos"].append(o["Under"]["price"])
        fila = {"Date": pd.Timestamp(ev["commence_time"]).tz_convert("Europe/Madrid").tz_localize(None).normalize(),
                "HomeTeam": h, "AwayTeam": a, "casa": "Winamax" if wina else "media del mercado"}
        for k, v in acum.items():
            # Hándicap y total: la línea más repetida y la cuota media de esa línea
            fila[k] = float(pd.Series(v).mode().iloc[0]) if v and k in ("hcp", "OU") else (
                float(np.mean(v)) if v else np.nan)
        filas.append(fila)
    out = pd.DataFrame(filas)
    if len(out):
        out["Spread"] = -out["hcp"]
    return out


def _temporada(fecha):
    anio = fecha.year + 1 if fecha.month >= 8 else fecha.year
    return f"{(anio - 1) % 100:02d}{anio % 100:02d}"


def _pts(x):
    return f"{abs(x):.1f}".replace(".", ",").replace(",0", "")


def opciones_partido(r, p_local, mu_margen, mu_total, sd):
    """Todas las selecciones de un partido con su probabilidad y cuota."""
    h, a = r["HomeTeam"], r["AwayTeam"]
    op = [("Ganador", f"Gana {h}", p_local, r["OddsH"]),
          ("Ganador", f"Gana {a}", 1 - p_local, r["OddsA"])]
    if pd.notna(r.get("hcp")):
        linea = -r["hcp"]  # puntos que el local debe ganar para cubrir
        p_h = 1 - norm.cdf(linea, mu_margen, sd["margen"])
        c_h = r["c_hcp_h"] if pd.notna(r.get("c_hcp_h")) else CUOTA_LINEA
        c_a = r["c_hcp_a"] if pd.notna(r.get("c_hcp_a")) else CUOTA_LINEA
        if linea > 0:  # local favorito
            op += [("Hándicap", f"{h} gana por más de {_pts(linea)} puntos", p_h, c_h),
                   ("Hándicap", f"{h} no gana por más de {_pts(linea)} puntos", 1 - p_h, c_a)]
        elif linea < 0:  # visitante favorito
            op += [("Hándicap", f"{a} no gana por más de {_pts(linea)} puntos", p_h, c_h),
                   ("Hándicap", f"{a} gana por más de {_pts(linea)} puntos", 1 - p_h, c_a)]
    if pd.notna(r.get("OU")):
        p_mas = 1 - norm.cdf(r["OU"], mu_total, sd["total"])
        op += [("Total de puntos", f"Más de {_pts(r['OU'])} puntos en el partido", p_mas,
                r["c_mas"] if pd.notna(r.get("c_mas")) else CUOTA_LINEA),
               ("Total de puntos", f"Menos de {_pts(r['OU'])} puntos en el partido", 1 - p_mas,
                r["c_menos"] if pd.notna(r.get("c_menos")) else CUOTA_LINEA)]
    return op


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archivo", help="CSV de próximos partidos (si no, The Odds API con ODDS_API_KEY)")
    p.add_argument("--modelo", default="mercado_corregido",
                   help="mercado_corregido, logistica_nba_mercado, logistica_nba, gbm_nba")
    p.add_argument("--prob-min", type=float, default=0.80, help="probabilidad mínima de una selección")
    p.add_argument("--umbral", type=float, default=0.0, help="ventaja mínima (prob × cuota − 1)")
    p.add_argument("--banca", type=float, default=100.0)
    p.add_argument("--beneficio", type=float, default=5.0, help="beneficio buscado por apuesta (€)")
    a = p.parse_args()

    hist = cargar_historico()
    equipos = set(hist["HomeTeam"]) | set(hist["AwayTeam"])
    if a.archivo:
        prox = de_archivo(a.archivo, equipos)
    elif os.environ.get("ODDS_API_KEY"):
        prox = de_odds_api(equipos, os.environ["ODDS_API_KEY"])
    else:
        sys.exit("Pasa --archivo mis_partidos.csv o define ODDS_API_KEY")
    if prox.empty:
        sys.exit("No hay próximos partidos.")
    ultimo = hist["Date"].max()
    if (prox["Date"].min() - ultimo).days > 3:
        print(f"AVISO: el histórico acaba el {ultimo.date()}. Ejecuta antes `python nba/descargar_nba.py` "
              "para que el Elo y la forma estén al día; si no, las predicciones están desfasadas.\n")

    prox["Season"] = [_temporada(f) for f in prox["Date"]]
    prox["HomePts"] = prox["AwayPts"] = np.nan
    prox["_nuevo"] = True
    todo = pd.concat([hist.assign(_nuevo=False), prox], ignore_index=True)
    todo = todo.sort_values(["Date", "HomeTeam"], kind="stable").reset_index(drop=True)
    df = crear_features(todo)
    df = df[df["_nuevo"] == True].copy()
    # Si faltan los últimos días de resultados, el descanso sale falso (parece que nadie ha jugado
    # en una semana y el modelo sube los puntos esperados). En ese caso se deja como desconocido.
    hueco = (df["Date"] - ultimo).dt.days > 2
    if hueco.any():
        cansancio = ["descanso_h", "descanso_a", "b2b_h", "b2b_a", "ult7_h", "ult7_a", "dif_descanso"]
        df.loc[hueco, cansancio] = np.nan
        print(f"Nota: faltan resultados desde el {ultimo.date()}; descanso y back-to-back se tratan como desconocidos.\n")

    modelos = joblib.load(os.path.join(RAIZ, "resultados", "nba", "modelo_nba.joblib"))
    feats, m = modelos[a.modelo]
    p_local = m.predict_proba(df[feats])[:, 1]
    # Los modelos de hándicap y total predicen cuánto se desvía el resultado de la línea del mercado
    lineas = {"margen": "Spread", "total": "OU"}
    mu = {n: (df[lineas[n]] + modelos[f"pred_{n}"][1].predict(df[modelos[f"pred_{n}"][0]])).to_numpy()
          for n in lineas}
    sd = modelos["desviacion"]

    filas = []
    for i, (_, r) in enumerate(df.iterrows()):
        for mercado, seleccion, prob, cuota in opciones_partido(r, p_local[i], mu["margen"][i], mu["total"][i], sd):
            ev = prob * cuota - 1 if pd.notna(cuota) else np.nan
            filas.append({"Fecha": r["Date"].date(), "Partido": f"{r['HomeTeam']} - {r['AwayTeam']}",
                          "Mercado": f"{mercado} (prórroga incluida)", "Selección": seleccion,
                          "Probabilidad_%": round(100 * prob, 1), "Cuota_justa": round(1 / prob, 2),
                          "Cuota": cuota, "Ventaja_%": round(100 * ev, 1) if pd.notna(ev) else np.nan})
    out = pd.DataFrame(filas)
    tot = out[out["Mercado"].str.startswith("Total") & out["Selección"].str.startswith("Más")]
    if len(tot) >= 5 and not 0.2 <= (tot["Probabilidad_%"] > 50).mean() <= 0.8:
        print(f"AVISO: el modelo ve 'Más de' en {(tot['Probabilidad_%'] > 50).mean():.0%} de los partidos. "
              "Revisa que el histórico esté al día; un sesgo así suele ser falta de datos, no ventaja.\n")
    ruta = os.path.join(RAIZ, "resultados", "nba", "proximos_partidos_nba.csv")
    out.to_csv(ruta, index=False)

    elegibles = out[(out["Probabilidad_%"] >= 100 * a.prob_min) & (out["Ventaja_%"] > 100 * a.umbral)]
    elegibles = elegibles.sort_values("Probabilidad_%", ascending=False).copy()
    max_stake, en_juego, stakes = 0.10 * a.banca, 0.0, []
    for _, r in elegibles.iterrows():
        stake = min(a.beneficio / (r["Cuota"] - 1), max_stake)
        if en_juego + stake > 0.20 * a.banca + 1e-9:
            stake = 0.0
        en_juego += stake
        stakes.append(round(stake, 2))
    elegibles["Stake_€"] = stakes
    elegibles["Gana_€"] = (elegibles["Stake_€"] * (elegibles["Cuota"] - 1)).round(2)

    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 500):
        print(out.to_string(index=False))
        print(f"\nSelecciones con probabilidad >= {a.prob_min:.0%} y ventaja > {a.umbral:.0%} "
              f"(stake = mín(beneficio/(cuota−1), 10 % de {a.banca:.0f} €), máx. 20 % en juego):")
        print(elegibles.to_string(index=False) if len(elegibles) else "  Ninguna. Hoy no hay apuesta que cumpla tus reglas.")
    print(f"\nGuardado en {ruta}")


if __name__ == "__main__":
    main()
