"""Carga de datos y creación de variables (features) PREVIAS a cada partido.

Todas las variables de un partido se calculan solo con información disponible
antes del pitido inicial, para no "hacer trampa" en el backtest.
"""
import glob
import os
from collections import defaultdict, deque

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.abspath(__file__))

# Columnas de cuotas: los nombres cambian según la temporada.
ALIAS = {
    "AvgH": ["AvgH", "BbAvH"], "AvgD": ["AvgD", "BbAvD"], "AvgA": ["AvgA", "BbAvA"],
    "MaxH": ["MaxH", "BbMxH"], "MaxD": ["MaxD", "BbMxD"], "MaxA": ["MaxA", "BbMxA"],
    "Avg>2.5": ["Avg>2.5", "BbAv>2.5"], "Avg<2.5": ["Avg<2.5", "BbAv<2.5"],
    "Max>2.5": ["Max>2.5", "BbMx>2.5"], "Max<2.5": ["Max<2.5", "BbMx<2.5"],
}
COLS = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HST", "AST",
        "B365H", "B365D", "B365A", "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA", "HxG", "AxG",
        "B365>2.5", "B365<2.5", "PC>2.5", "PC<2.5"]

VENTANA = 6          # partidos para la "forma"
ELO_K = 20
ELO_LOCAL = 60       # ventaja de campo en puntos Elo
ELO_REGRESION = 0.25 # vuelta a la media al empezar temporada


def _leer(ruta, temporada):
    df = leer_csv(ruta)
    for nuevo, opciones in ALIAS.items():
        for o in opciones:
            if o in df.columns:
                df[nuevo] = df[o]
                break
    out = pd.DataFrame({c: df[c] if c in df.columns else np.nan for c in COLS + list(ALIAS)})
    out["Season"] = temporada
    return out.dropna(subset=["HomeTeam", "AwayTeam"])


def leer_csv(ruta_o_buffer):
    """football-data mezcla UTF-8 y Latin-1 según la temporada."""
    try:
        df = pd.read_csv(ruta_o_buffer, encoding="utf-8-sig", on_bad_lines="skip")
    except UnicodeDecodeError:
        if hasattr(ruta_o_buffer, "seek"):
            ruta_o_buffer.seek(0)
        df = pd.read_csv(ruta_o_buffer, encoding="latin-1", on_bad_lines="skip")
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    return df


def parsear_fecha(serie):
    f = pd.to_datetime(serie, format="%d/%m/%Y", errors="coerce")
    return f.fillna(pd.to_datetime(serie, format="%d/%m/%y", errors="coerce"))


def unificar_nombres(df):
    """Algunas temporadas escriben distinto el mismo equipo (p. ej. 'Man City' y
    'Manchester City'). Se traduce cada nombre nuevo al usado en temporadas anteriores."""
    from fuentes import TraductorEquipos
    mapa = {}
    for div, g in df.groupby("Div"):
        vistos = set()
        for temp in sorted(g["Season"].unique()):
            gt = g[g["Season"] == temp]
            nombres = set(gt["HomeTeam"]) | set(gt["AwayTeam"])
            tr = TraductorEquipos(estricto=True)
            tr.por_liga = {div: sorted(vistos)}
            for nm in nombres - vistos:
                nuevo = tr(nm, div)
                if nuevo != nm:
                    mapa[(div, nm)] = nuevo
            vistos |= {mapa.get((div, nm), nm) for nm in nombres}
    for col in ["HomeTeam", "AwayTeam"]:
        df[col] = [mapa.get((d, t), t) for d, t in zip(df["Div"], df[col])]
    return df


def cargar_historico(carpeta=None):
    carpeta = carpeta or os.path.join(RAIZ, "data", "raw")
    partes = []
    for ruta in sorted(glob.glob(os.path.join(carpeta, "*_*.csv"))):
        temporada = os.path.basename(ruta).split("_")[1][:4]
        partes.append(_leer(ruta, temporada))
    df = unificar_nombres(pd.concat(partes, ignore_index=True))
    df["Date"] = parsear_fecha(df["Date"])
    df = df.dropna(subset=["Date"]).drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"])
    for c in ["FTHG", "FTAG", "HST", "AST"] + COLS[9:] + list(ALIAS):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values(["Date", "Div"]).reset_index(drop=True)


def _prob_mercado(df, pre):
    """Probabilidades implícitas de las cuotas, quitando el margen de la casa."""
    inv = 1 / df[[pre + "H", pre + "D", pre + "A"]].to_numpy(dtype=float)
    return inv / inv.sum(axis=1, keepdims=True)


def crear_features(df):
    """Añade Elo y forma reciente a cada partido. Los partidos sin resultado
    (próximos partidos) reciben features pero no actualizan el estado."""
    df = df.copy()
    elo = {}
    temporada_eq = {}
    hist = defaultdict(lambda: deque(maxlen=VENTANA))  # (pts, gf, gc, tirosP, tirosC)
    pi = defaultdict(lambda: [0.0, 0.0])   # pi-rating [en casa, fuera]
    ewm = {}                               # medias exponenciales [tiros a puerta F, C, goles F, C]
    filas = []
    for r in df.itertuples(index=False):
        feats = {}
        for lado, eq in (("h", r.HomeTeam), ("a", r.AwayTeam)):
            clave = (r.Div, eq)
            if clave not in elo:
                elo[clave] = 1500.0 if not elo else _elo_novato(elo, r.Div)
            if temporada_eq.get(clave) not in (None, r.Season):
                elo[clave] = 1500 + (elo[clave] - 1500) * (1 - ELO_REGRESION)
            temporada_eq[clave] = r.Season
            h = hist[clave]
            arr = np.array(h, dtype=float) if len(h) >= 3 else None
            feats[f"elo_{lado}"] = elo[clave]
            nombres = ["pts", "gf", "gc", "tp", "tc"]
            for i, n in enumerate(nombres):
                feats[f"{n}_{lado}"] = np.nanmean(arr[:, i]) if arr is not None else np.nan
            e = ewm.get(clave, [np.nan] * 4)
            for i, n in enumerate(["ewm_tp", "ewm_tc", "ewm_gf", "ewm_gc"]):
                feats[f"{n}_{lado}"] = e[i]
        feats["pi_h"] = pi[(r.Div, r.HomeTeam)][0]
        feats["pi_a"] = pi[(r.Div, r.AwayTeam)][1]
        filas.append(feats)

        if pd.isna(r.FTHG) or pd.isna(r.FTAG):
            continue
        # Actualizar Elo
        kh, ka = (r.Div, r.HomeTeam), (r.Div, r.AwayTeam)
        esperado = 1 / (1 + 10 ** ((elo[ka] - elo[kh] - ELO_LOCAL) / 400))
        real = 1.0 if r.FTHG > r.FTAG else 0.5 if r.FTHG == r.FTAG else 0.0
        margen = np.log1p(abs(r.FTHG - r.FTAG)) + 1
        delta = ELO_K * margen * (real - esperado)
        elo[kh] += delta
        elo[ka] -= delta
        # Actualizar forma
        ph = 3 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 0
        pa = 3 if r.FTAG > r.FTHG else 1 if r.FTHG == r.FTAG else 0
        hist[kh].append((ph, r.FTHG, r.FTAG, r.HST, r.AST))
        hist[ka].append((pa, r.FTAG, r.FTHG, r.AST, r.HST))
        # Pi-ratings (Constantinou y Fenton, 2013)
        _actualizar_pi(pi[kh], pi[ka], r.FTHG - r.FTAG)
        # Medias exponenciales de tiros a puerta y goles
        for clave, vals in ((kh, (r.HST, r.AST, r.FTHG, r.FTAG)), (ka, (r.AST, r.HST, r.FTAG, r.FTHG))):
            viejo = ewm.get(clave)
            if viejo is None:
                ewm[clave] = list(vals)
            else:
                ewm[clave] = [v if np.isnan(o) else o if np.isnan(v) else o + EWM_ALFA * (v - o)
                              for o, v in zip(viejo, vals)]

    f = pd.DataFrame(filas, index=df.index)
    df = pd.concat([df, f], axis=1)
    df["elo_diff"] = df["elo_h"] - df["elo_a"] + ELO_LOCAL
    for n in ["pts", "gf", "gc", "tp", "tc"]:
        df[f"{n}_diff"] = df[f"{n}_h"] - df[f"{n}_a"]
    df["pi_gd"] = _pi_gol(df["pi_h"]) - _pi_gol(df["pi_a"])
    pm = _prob_mercado(df, "Avg")
    df["mkt_h"], df["mkt_d"], df["mkt_a"] = pm[:, 0], pm[:, 1], pm[:, 2]
    df["mkt_logit_ha"] = np.log(df["mkt_h"] / df["mkt_a"])
    df["y"] = df["FTR"].map({"H": 0, "D": 1, "A": 2})
    return df


PI_LAMBDA, PI_GAMMA, EWM_ALFA = 0.035, 0.7, 0.12


def _pi_gol(r):
    """Diferencia de goles esperada que implica un pi-rating."""
    return np.sign(r) * (10 ** (np.abs(r) / 3) - 1)


def _actualizar_pi(ph, pa, gd):
    error = gd - (_pi_gol(ph[0]) - _pi_gol(pa[1]))
    psi = 3 * np.log10(1 + abs(error)) * np.sign(error)
    d_casa, d_fuera = psi * PI_LAMBDA, -psi * PI_LAMBDA
    ph[0] += d_casa
    ph[1] += d_casa * PI_GAMMA
    pa[1] += d_fuera
    pa[0] += d_fuera * PI_GAMMA


def _elo_novato(elo, div):
    """Un equipo recién ascendido empieza con el Elo medio de los más flojos de su liga."""
    vals = sorted(v for (d, _), v in elo.items() if d == div)
    return float(np.mean(vals[:4])) if len(vals) >= 4 else 1500.0


FEATURES_FUTBOL = ["elo_diff", "elo_h", "elo_a", "pts_h", "pts_a", "gf_h", "gf_a",
                   "gc_h", "gc_a", "tp_h", "tp_a", "tc_h", "tc_a",
                   "pts_diff", "gf_diff", "gc_diff", "tp_diff", "tc_diff"]
FEATURES_MERCADO = FEATURES_FUTBOL + ["mkt_logit_ha", "mkt_d"]
FEATURES_COMPLETAS = FEATURES_FUTBOL + ["pi_h", "pi_a", "pi_gd", "ewm_tp_h", "ewm_tc_h", "ewm_gf_h", "ewm_gc_h",
                                        "ewm_tp_a", "ewm_tc_a", "ewm_gf_a", "ewm_gc_a"]
