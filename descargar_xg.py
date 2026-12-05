"""Descarga los goles esperados (xG) de Understat de las 5 grandes ligas.

Understat publica, para cada partido y equipo, xG, xG sin penaltis (npxG),
presión (PPDA) y pases al área ("deep"). Este script deja un CSV con un
partido por fila en data/xg/understat_partidos.csv.

Orden de fuentes:
  1. understat.com directamente (la API interna de cada liga y temporada).
  2. Si understat no responde, la copia pública en GitHub
     (qwsnxnjene/football-prediction, carpeta raw/), que va de 2018/19 a
     febrero de 2026.

Uso:
    python descargar_xg.py                  # todas las temporadas desde 2018
    python descargar_xg.py --desde 2024     # solo desde 2024/25
"""
import argparse
import ast
import io
import json
import os
import urllib.request

import pandas as pd

RAIZ = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(RAIZ, "data", "xg", "understat_partidos.csv")

# liga de Understat -> (código football-data, nombre en la copia de GitHub)
LIGAS = {"La_liga": ("SP1", "La_Liga"), "EPL": ("E0", "EPL"), "Bundesliga": ("D1", "Bundesliga"),
         "Serie_A": ("I1", "Serie_A"), "Ligue_1": ("F1", "Ligue_1")}
ESPEJO = "https://raw.githubusercontent.com/qwsnxnjene/football-prediction/main/raw/{liga}_{anio}_raw.csv"


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                               "X-Requested-With": "XMLHttpRequest"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8")


def _desde_understat(liga, anio):
    """Una fila por equipo y partido, igual que la copia de GitHub."""
    datos = json.loads(_get(f"https://understat.com/getLeagueData/{liga}/{anio}"))
    filas = []
    for eq in datos["teams"].values():
        for p in eq["history"]:
            filas.append({**p, "team": eq["title"], "ppda": str(p["ppda"]),
                          "ppda_allowed": str(p["ppda_allowed"])})
    return pd.DataFrame(filas)


def _desde_espejo(liga, anio):
    return pd.read_csv(io.StringIO(_get(ESPEJO.format(liga=LIGAS[liga][1], anio=anio))))


def _ppda(valor):
    d = valor if isinstance(valor, dict) else ast.literal_eval(str(valor))
    return float(d["att"]), float(d["def"])


def a_partidos(filas, div):
    """De una fila por equipo a una fila por partido (local y visitante)."""
    filas = filas.copy()
    filas["Date"] = pd.to_datetime(filas["date"]).dt.normalize()
    for c in ["xG", "xGA", "npxG", "npxGA", "deep", "deep_allowed", "scored", "missed"]:
        filas[c] = pd.to_numeric(filas[c])
    pp = filas["ppda"].map(_ppda)
    filas["ppda_att"], filas["ppda_def"] = [a for a, _ in pp], [d for _, d in pp]
    loc, vis = filas[filas["h_a"] == "h"], filas[filas["h_a"] == "a"]
    # Se emparejan por fecha y por los xG cruzados (el xG del local es el xGA del visitante)
    loc = loc.assign(k1=loc["xG"].round(4), k2=loc["xGA"].round(4))
    vis = vis.assign(k1=vis["xGA"].round(4), k2=vis["xG"].round(4))
    m = loc.merge(vis, on=["Date", "k1", "k2"], suffixes=("_h", "_a"))
    return pd.DataFrame({
        "Div": div, "Date": m["Date"].dt.strftime("%Y-%m-%d"),
        "equipo_h": m["team_h"], "equipo_a": m["team_a"],
        "goles_h": m["scored_h"], "goles_a": m["scored_a"],
        "xg_h": m["xG_h"], "xg_a": m["xG_a"], "npxg_h": m["npxG_h"], "npxg_a": m["npxG_a"],
        # PPDA = pases del rival / acciones defensivas propias (menos = más presión)
        "ppda_att_h": m["ppda_att_h"], "ppda_def_h": m["ppda_def_h"],
        "ppda_att_a": m["ppda_att_a"], "ppda_def_a": m["ppda_def_a"],
        "deep_h": m["deep_h"], "deep_a": m["deep_a"],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=2018)
    ap.add_argument("--hasta", type=int, default=2026)
    args = ap.parse_args()
    previo = pd.read_csv(SALIDA) if os.path.exists(SALIDA) else pd.DataFrame()
    partes = []
    for liga, (div, _) in LIGAS.items():
        for anio in range(args.desde, args.hasta + 1):
            filas, fuente = None, None
            for fuente, f in (("understat", _desde_understat), ("github", _desde_espejo)):
                try:
                    filas = f(liga, anio)
                    if len(filas):
                        break
                except Exception:
                    filas = None
            if filas is None or not len(filas):
                print(f"  {liga} {anio}/{anio + 1 - 2000:02d}: sin datos")
                continue
            p = a_partidos(filas, div)
            print(f"  {liga} {anio}/{anio + 1 - 2000:02d}: {len(p)} partidos ({fuente})")
            partes.append(p)
    nuevo = pd.concat([previo] + partes, ignore_index=True)
    nuevo = nuevo.drop_duplicates(["Div", "Date", "equipo_h", "equipo_a"], keep="last")
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    nuevo.sort_values(["Date", "Div"]).to_csv(SALIDA, index=False)
    print(f"Guardado {SALIDA}: {len(nuevo)} partidos")


if __name__ == "__main__":
    main()
