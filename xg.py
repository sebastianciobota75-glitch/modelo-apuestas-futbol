"""Variables de goles esperados (xG) previas a cada partido.

Lee data/xg/understat_partidos.csv (ver descargar_xg.py) y, si el CSV de
football-data trae columnas HxG/AxG (p. ej. data/raw/SP1_2627.csv), también
las usa. Para cada equipo guarda medias exponenciales de lo que genera y
concede, y las da al partido SIGUIENTE, nunca al mismo (sin trampa).

Variables por equipo (sufijo _h local, _a visitante):
  xgf, xgc      xG a favor / en contra (media exponencial)
  npxgf, npxgc  igual sin penaltis
  deepf, deepc  pases que llegan cerca del área a favor / en contra
  ppda          presión: pases que deja dar al rival por acción defensiva
  suerte        goles a favor - xG a favor (+ = ha marcado más de lo que merecía)
  suerte_c      goles en contra - xG en contra
y diferencias: xgd_diff, npxgd_diff.
"""
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.abspath(__file__))
ARCHIVO = os.path.join(RAIZ, "data", "xg", "understat_partidos.csv")
ALFA = 0.10            # peso del último partido en la media exponencial (~10 partidos)
MIN_PARTIDOS = 3       # con menos, la variable queda vacía (la rellena el imputador)
PRIOR_PARTIDOS = 4     # encogimiento hacia la media de la liga al principio

VARS = ["xgf", "xgc", "npxgf", "npxgc", "deepf", "deepc", "ppda", "suerte", "suerte_c"]
FEATURES_XG = [f"{v}_{l}" for l in ("h", "a") for v in VARS] + ["xgd_diff", "npxgd_diff"]


def cargar_xg(historico):
    """Devuelve el CSV de Understat con los nombres de equipo de football-data.

    El nombre se traduce emparejando partidos: mismo día (±1), misma liga y
    mismo marcador. Así no hace falta mantener una tabla de alias a mano.
    """
    if not os.path.exists(ARCHIVO):
        return pd.DataFrame()
    xg = pd.read_csv(ARCHIVO, parse_dates=["Date"])
    mapa = _mapa_nombres(xg, historico)
    for lado in ("h", "a"):
        xg[f"equipo_{lado}"] = [mapa.get((d, e), e) for d, e in zip(xg["Div"], xg[f"equipo_{lado}"])]
    return xg


def _mapa_nombres(xg, hist):
    votos = defaultdict(Counter)
    h = hist.dropna(subset=["FTHG"])[["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]]
    for desfase in (0, 1, -1):
        x = xg.assign(Date=xg["Date"] + pd.Timedelta(days=desfase))
        m = x.merge(h, left_on=["Div", "Date", "goles_h", "goles_a"], right_on=["Div", "Date", "FTHG", "FTAG"])
        for r in m.itertuples(index=False):
            votos[(r.Div, r.equipo_h)][r.HomeTeam] += 1
            votos[(r.Div, r.equipo_a)][r.AwayTeam] += 1
    return {k: c.most_common(1)[0][0] for k, c in votos.items() if c.most_common(1)[0][1] >= 3}


def _filas_xg_partido(df, xg):
    """Une el xG de cada partido a df (por liga, fecha ±1 y equipos)."""
    out = pd.DataFrame(index=df.index, columns=["xg_h", "xg_a", "npxg_h", "npxg_a", "deep_h", "deep_a",
                                                "ppda_att_h", "ppda_def_h", "ppda_att_a", "ppda_def_a"],
                       dtype=float)
    if len(xg):
        base = df[["Div", "Date", "HomeTeam", "AwayTeam"]].reset_index()
        for desfase in (0, 1, -1):
            x = xg.assign(Date=xg["Date"] + pd.Timedelta(days=desfase))
            m = base.merge(x, left_on=["Div", "Date", "HomeTeam", "AwayTeam"],
                           right_on=["Div", "Date", "equipo_h", "equipo_a"]).set_index("index")
            m = m[~m.index.duplicated()]
            faltan = out.index[out["xg_h"].isna()].intersection(m.index)
            out.loc[faltan] = m.loc[faltan, out.columns].to_numpy(dtype=float)
    # xG que venga en el propio CSV de football-data (temporada en curso)
    for col_df, col in (("HxG", "xg_h"), ("AxG", "xg_a")):
        if col_df in df.columns:
            v = pd.to_numeric(df[col_df], errors="coerce")
            out[col] = out[col].fillna(v)
    return out


def añadir_features_xg(df, xg=None):
    """df: salida de features.crear_features (ordenado por fecha)."""
    df = df.copy()
    if xg is None:
        xg = cargar_xg(df)
    pm = _filas_xg_partido(df, xg)
    media_liga = defaultdict(lambda: {"xg": 1.35, "deep": 6.0, "ppda": 11.0})
    estado = {}   # (Div, equipo) -> dict de medias y nº de partidos
    filas = []
    for i, r in enumerate(df.itertuples(index=False)):
        idx = df.index[i]
        f = {}
        for lado, eq in (("h", r.HomeTeam), ("a", r.AwayTeam)):
            e = estado.get((r.Div, eq))
            for v in VARS:
                f[f"{v}_{lado}"] = e[v] if e and e["n"] >= MIN_PARTIDOS and not np.isnan(e[v]) else np.nan
        filas.append(f)

        x = pm.loc[idx]
        if pd.isna(r.FTHG) or pd.isna(x["xg_h"]):
            continue
        ml = media_liga[r.Div]
        ml["xg"] += 0.01 * ((x["xg_h"] + x["xg_a"]) / 2 - ml["xg"])
        tiene_deep = not pd.isna(x["deep_h"])
        if tiene_deep:
            ml["deep"] += 0.01 * ((x["deep_h"] + x["deep_a"]) / 2 - ml["deep"])
        for lado, eq, gf, gc in (("h", r.HomeTeam, r.FTHG, r.FTAG), ("a", r.AwayTeam, r.FTAG, r.FTHG)):
            otro = "a" if lado == "h" else "h"
            obs = {"xgf": x[f"xg_{lado}"], "xgc": x[f"xg_{otro}"],
                   "npxgf": x[f"npxg_{lado}"], "npxgc": x[f"npxg_{otro}"],
                   "deepf": x[f"deep_{lado}"], "deepc": x[f"deep_{otro}"],
                   "ppda": (x[f"ppda_att_{lado}"] / x[f"ppda_def_{lado}"]
                            if x[f"ppda_def_{lado}"] else np.nan),
                   "suerte": gf - x[f"xg_{lado}"], "suerte_c": gc - x[f"xg_{otro}"]}
            clave = (r.Div, eq)
            if clave not in estado:
                # Arranca encogido hacia la media de la liga (un recién llegado no es "0 xG")
                p = {"xgf": ml["xg"], "xgc": ml["xg"], "npxgf": ml["xg"] * 0.92, "npxgc": ml["xg"] * 0.92,
                     "deepf": ml["deep"], "deepc": ml["deep"], "ppda": ml["ppda"], "suerte": 0.0, "suerte_c": 0.0}
                estado[clave] = {**p, "n": 0}
            e = estado[clave]
            a = max(ALFA, 1 / (e["n"] + 1 + PRIOR_PARTIDOS))
            for v, val in obs.items():
                if not pd.isna(val):
                    e[v] = e[v] + a * (val - e[v])
            e["n"] += 1
    f = pd.DataFrame(filas, index=df.index)
    df = pd.concat([df.drop(columns=[c for c in f.columns if c in df.columns]), f], axis=1)
    df["xgd_diff"] = (df["xgf_h"] - df["xgc_h"]) - (df["xgf_a"] - df["xgc_a"])
    df["npxgd_diff"] = (df["npxgf_h"] - df["npxgc_h"]) - (df["npxgf_a"] - df["npxgc_a"])
    df[["xg_real_h", "xg_real_a"]] = pm[["xg_h", "xg_a"]].to_numpy()
    return df
