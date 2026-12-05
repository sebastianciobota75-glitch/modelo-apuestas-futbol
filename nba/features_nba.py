"""Variables (features) PREVIAS a cada partido de la NBA.

Igual que en features.py (fútbol): cada variable se calcula solo con partidos
jugados ANTES de la fecha del partido, para que el backtest no haga trampa.

Variables:
- Elo con margen de victoria (estilo FiveThirtyEight): diferencia de Elo y probabilidad Elo.
- Forma: margen medio y puntos a favor/en contra en los últimos 10 partidos,
  y margen medio con media exponencial (pesa más lo reciente).
- Temporada: margen medio y % de victorias en lo que va de temporada.
- Cansancio: días de descanso, partido en días consecutivos (back-to-back),
  partidos jugados en los últimos 7 días.
- Mercado (solo en los modelos "+mercado"): probabilidad sin margen de la
  moneyline, hándicap (spread) y línea de puntos totales.
"""
import os
import sys
from collections import defaultdict, deque

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from margen import METODOS  # noqa: E402

DATOS = os.path.join(RAIZ, "data", "nba", "partidos_nba.csv")

ELO_INICIAL = 1505
ELO_K = 20
ELO_LOCAL = 100        # ventaja de campo en puntos Elo (≈3 puntos de partido)
ELO_REGRESION = 0.25   # vuelta a la media al empezar temporada
VENTANA = 10
# Primer partido de play-in/playoffs de cada temporada (comprobado: antes quedan 1.230 partidos)
INICIO_PLAYOFFS = {
    "0708": "2008-04-19", "0809": "2009-04-18", "0910": "2010-04-17", "1011": "2011-04-16", "1112": "2012-04-28",
    "1213": "2013-04-20", "1314": "2014-04-19", "1415": "2015-04-18", "1516": "2016-04-16", "1617": "2017-04-15",
    "1718": "2018-04-14", "1819": "2019-04-13", "1920": "2020-08-15", "2021": "2021-05-18", "2122": "2022-04-12",
    "2223": "2023-04-11", "2324": "2024-04-16", "2425": "2025-04-15", "2526": "2026-04-14", "2627": "2027-04-13",
}
# Campo neutral: burbuja de Orlando (2020) y semifinales/final de la NBA Cup en Las Vegas
NEUTRAL_DESDE_HASTA = [("2020-07-30", "2020-10-15")]
NEUTRAL_FECHAS = {"2023-12-07", "2023-12-09", "2024-12-14", "2024-12-17", "2025-12-13", "2025-12-16"}
ALFA_EWM = 0.15

FEATURES_NBA = [
    "elo_diff", "elo_prob",
    "forma_margen_h", "forma_margen_a", "forma_pf_h", "forma_pf_a", "forma_pc_h", "forma_pc_a",
    "ewm_margen_h", "ewm_margen_a", "temp_margen_h", "temp_margen_a", "temp_vict_h", "temp_vict_a",
    "partidos_temp_h", "partidos_temp_a",
    "descanso_h", "descanso_a", "b2b_h", "b2b_a", "ult7_h", "ult7_a",
    "dif_margen", "dif_ewm", "dif_descanso", "playoffs", "neutral",
]
FEATURES_MERCADO = FEATURES_NBA + ["mkt_logit", "Spread", "OU"]
# Para hándicap y total: los puntos van RELATIVOS a la media reciente de la liga.
# La anotación de la NBA ha subido de ~200 a ~230 puntos por partido desde 2010;
# con puntos absolutos el modelo confundía "época con más puntos" con "partido de más puntos".
FEATURES_LINEA = [
    "elo_diff", "forma_margen_h", "forma_margen_a", "ewm_margen_h", "ewm_margen_a",
    "temp_margen_h", "temp_margen_a", "dif_margen", "dif_ewm",
    "descanso_h", "descanso_a", "b2b_h", "b2b_a", "ult7_h", "ult7_a", "dif_descanso",
    "forma_pf_rel_h", "forma_pf_rel_a", "forma_pc_rel_h", "forma_pc_rel_a", "forma_total_rel",
    "ou_rel", "dias_sin_datos", "playoffs", "neutral",
]
LIGA_VENTANA = 300  # anotaciones de equipo (≈150 partidos) para la media de la liga


def cargar_historico(ruta=DATOS):
    df = pd.read_csv(ruta, dtype={"Season": str}, parse_dates=["Date"])
    return df.sort_values(["Date", "HomeTeam"], kind="stable").reset_index(drop=True)


def prob_mercado(df, metodo="proporcional"):
    """Probabilidad sin margen de que gane el local según la moneyline."""
    cuotas = df[["OddsH", "OddsA"]].to_numpy(float)
    return METODOS[metodo](cuotas)[:, 0]


def _mult_margen(margen, dif_elo_ganador):
    return ((abs(margen) + 3) ** 0.8) / (7.5 + 0.006 * dif_elo_ganador)


def marcar_fase(df):
    ini = df["Season"].map(INICIO_PLAYOFFS)
    df["playoffs"] = (df["Date"] >= pd.to_datetime(ini)).astype(int)
    neutral = df["Date"].dt.strftime("%Y-%m-%d").isin(NEUTRAL_FECHAS)
    for a, b in NEUTRAL_DESDE_HASTA:
        neutral |= df["Date"].between(a, b)
    df["neutral"] = neutral.astype(int)
    return df


def crear_features(df, elo_k=None, elo_local=None, elo_regresion=None):
    """Añade las columnas de FEATURES_MERCADO y el objetivo y (1 si gana el local).
    Las filas sin resultado (partidos futuros) reciben features pero no actualizan el estado."""
    elo_k = ELO_K if elo_k is None else elo_k
    elo_local = ELO_LOCAL if elo_local is None else elo_local
    elo_regresion = ELO_REGRESION if elo_regresion is None else elo_regresion
    df = marcar_fase(df.copy())
    elo = defaultdict(lambda: ELO_INICIAL)
    temporada_equipo = {}
    ultimos = defaultdict(lambda: deque(maxlen=VENTANA))   # (pf, pc)
    ewm = {}
    temp = defaultdict(lambda: [0, 0.0, 0])                 # partidos, suma margen, victorias
    fechas = defaultdict(list)
    liga = deque(maxlen=LIGA_VENTANA)                       # puntos por equipo y partido
    ultima_fecha_liga = None

    filas = []
    for fecha, grupo in df.groupby("Date", sort=True):
        pendientes = []
        for i, r in grupo.iterrows():
            h, a, s = r["HomeTeam"], r["AwayTeam"], r["Season"]
            for t in (h, a):
                if temporada_equipo.get(t) != s:  # nueva temporada
                    if t in temporada_equipo:
                        elo[t] = ELO_INICIAL + (1 - elo_regresion) * (elo[t] - ELO_INICIAL)
                    temporada_equipo[t] = s
                    temp[t] = [0, 0.0, 0]
            f = {"_i": i}
            f["liga_pf"] = np.mean(liga) if liga else np.nan
            f["dias_sin_datos"] = min((fecha - ultima_fecha_liga).days, 120) if ultima_fecha_liga is not None else 0
            local = 0 if r["neutral"] else elo_local
            dif = elo[h] + local - elo[a]
            f["elo_diff"], f["elo_prob"] = dif, 1 / (1 + 10 ** (-dif / 400))
            for t, suf in ((h, "h"), (a, "a")):
                u = ultimos[t]
                f[f"forma_pf_{suf}"] = np.mean([x[0] for x in u]) if u else np.nan
                f[f"forma_pc_{suf}"] = np.mean([x[1] for x in u]) if u else np.nan
                f[f"forma_margen_{suf}"] = f[f"forma_pf_{suf}"] - f[f"forma_pc_{suf}"] if u else np.nan
                f[f"ewm_margen_{suf}"] = ewm.get(t, np.nan)
                n, sm, v = temp[t]
                # media de temporada "encogida" hacia 0 con 5 partidos ficticios
                f[f"temp_margen_{suf}"] = sm / (n + 5)
                f[f"temp_vict_{suf}"] = (v + 2.5) / (n + 5)
                f[f"partidos_temp_{suf}"] = n
                prev = fechas[t]
                f[f"descanso_{suf}"] = min((fecha - prev[-1]).days, 7) if prev else 7
                f[f"b2b_{suf}"] = int(bool(prev) and (fecha - prev[-1]).days == 1)
                f[f"ult7_{suf}"] = sum(1 for d in prev[-5:] if (fecha - d).days <= 7)
            filas.append(f)
            if pd.notna(r["HomePts"]):
                pendientes.append(r)
        # El estado se actualiza al acabar el día (dos partidos del mismo día no se "ven")
        for r in pendientes:
            h, a = r["HomeTeam"], r["AwayTeam"]
            m = r["HomePts"] - r["AwayPts"]
            dif = elo[h] + (0 if r["neutral"] else elo_local) - elo[a]
            esperado = 1 / (1 + 10 ** (-dif / 400))
            real = 1.0 if m > 0 else 0.0
            delta = elo_k * _mult_margen(m, dif if m > 0 else -dif) * (real - esperado)
            elo[h] += delta
            elo[a] -= delta
            for t, pf, pc in ((h, r["HomePts"], r["AwayPts"]), (a, r["AwayPts"], r["HomePts"])):
                ultimos[t].append((pf, pc))
                ewm[t] = (pf - pc) if t not in ewm else (1 - ALFA_EWM) * ewm[t] + ALFA_EWM * (pf - pc)
                temp[t][0] += 1
                temp[t][1] += pf - pc
                temp[t][2] += int(pf > pc)
                fechas[t].append(fecha)
                liga.append(pf)
            ultima_fecha_liga = fecha

    feats = pd.DataFrame(filas).set_index("_i")
    df = df.join(feats)
    df["dif_margen"] = df["temp_margen_h"] - df["temp_margen_a"]
    df["dif_ewm"] = df["ewm_margen_h"] - df["ewm_margen_a"]
    df["dif_descanso"] = df["descanso_h"] - df["descanso_a"]
    for suf in ("h", "a"):
        df[f"forma_pf_rel_{suf}"] = df[f"forma_pf_{suf}"] - df["liga_pf"]
        df[f"forma_pc_rel_{suf}"] = df[f"forma_pc_{suf}"] - df["liga_pf"]
    df["forma_total_rel"] = df[["forma_pf_rel_h", "forma_pf_rel_a", "forma_pc_rel_h", "forma_pc_rel_a"]].sum(axis=1) / 2
    df["ou_rel"] = df["OU"] - 2 * df["liga_pf"]
    df["mkt_h"] = prob_mercado(df)
    df["mkt_logit"] = np.log(df["mkt_h"] / (1 - df["mkt_h"]))
    df["margen"] = df["HomePts"] - df["AwayPts"]
    df["total"] = df["HomePts"] + df["AwayPts"]
    df["y"] = np.where(df["margen"].notna(), (df["margen"] > 0).astype(float), np.nan)
    return df


class CorreccionLinea:
    """Regresión de (resultado - línea del mercado) centrada en la MEDIANA.

    Los totales tienen cola a la derecha (prórrogas, partidos rotos): la media de
    (puntos - línea) es positiva aunque el "Más de" salga solo la mitad de las veces.
    Si se predice la media, el modelo pide "Más de" casi siempre. Por eso se resta
    la diferencia entre media y mediana de los errores de entrenamiento."""

    def __init__(self, fabrica):
        self.fabrica = fabrica

    def fit(self, X, residuo):
        self.modelo_ = self.fabrica().fit(X, residuo)
        resto = residuo - self.modelo_.predict(X)
        self.ajuste_ = float(np.median(resto))
        self.fabrica = None  # no se guarda la función (no se podría cargar desde otro script)
        return self

    def predict(self, X):
        return self.modelo_.predict(X) + self.ajuste_


class MercadoMasCorreccion:
    """Probabilidad = sigmoide(a · logit_mercado + b + w · x), con penalización SOLO sobre w.

    Si se mete el logit del mercado como una variable más en una logística regularizada,
    la penalización encoge también su coeficiente y aleja la predicción del mercado (que es
    lo más fiable que tenemos). Aquí el mercado entra sin penalizar y las variables de
    baloncesto solo pueden corregirlo un poco (lam controla cuánto)."""

    def __init__(self, feats, lam=10.0, col_mercado="mkt_logit"):
        self.feats, self.lam, self.col_mercado = feats, lam, col_mercado

    def _X(self, df):
        X = df[self.feats].to_numpy(float)
        X = np.where(np.isnan(X), self.media_, X)
        return (X - self.media_) / self.escala_

    def fit(self, df, y):
        from scipy.optimize import minimize
        X0 = df[self.feats].to_numpy(float)
        self.media_ = np.nanmean(X0, axis=0)
        self.escala_ = np.nanstd(X0, axis=0) + 1e-9
        X, m, y = self._X(df), df[self.col_mercado].to_numpy(float), np.asarray(y, float)
        n = len(y)

        def perdida(th):
            a, b, w = th[0], th[1], th[2:]
            z = a * m + b + X @ w
            p = 1 / (1 + np.exp(-z))
            ll = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
            g = p - y
            grad = np.concatenate([[np.mean(g * m), np.mean(g)], X.T @ g / n + 2 * self.lam * w / n])
            return ll + self.lam * (w @ w) / n, grad

        th0 = np.concatenate([[1.0, 0.0], np.zeros(X.shape[1])])
        self.theta_ = minimize(perdida, th0, jac=True, method="L-BFGS-B").x
        return self

    def predict_proba(self, df):
        a, b, w = self.theta_[0], self.theta_[1], self.theta_[2:]
        z = a * df[self.col_mercado].to_numpy(float) + b + self._X(df) @ w
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])
