"""Experimentos v2 (fútbol): ponderación temporal, cambios de plantilla y calibración de mercados.

Preguntas que responde, todas fuera de muestra (walk-forward: cada mes se predice solo
con partidos anteriores):

1. ¿Ayuda dar más peso a esta temporada y a la anterior?
   Pesos por antigüedad con distintas vidas medias, y un esquema "x3 a las 2 últimas temporadas".
2. ¿Ayudan variables de cambio de plantilla?
   No hay un histórico gratuito de fichajes, así que se usan aproximaciones que sí se pueden
   medir sin trampas: equipo recién ascendido, partidos jugados en la temporada (al principio
   el Elo arrastra la plantilla vieja) y la "corrección del mercado": cuánto se ha separado el
   mercado de nuestro Elo en los partidos ya jugados de esta temporada (si el equipo ha fichado
   bien o vendido a su estrella, las cuotas lo reflejan antes que los resultados).
3. ¿Están bien calibradas las selecciones "X gana por al menos 4 goles de diferencia: No"
   y el resto de mercados de las combinadas? Se reconstruyen las probabilidades con el método
   que usamos para apostar (1X2 del mercado + total de goles + Dixon-Coles) y se comparan con
   la frecuencia real.

Uso:  python experimentos_v2.py            (≈5-10 min)
Genera resultados/v2_logloss.csv, resultados/v2_calibracion_mercados.csv
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import margen
import montecarlo as mc
from features import (ELO_LOCAL, FEATURES_FUTBOL, FEATURES_MERCADO, RAIZ, cargar_historico,
                      crear_features, leer_csv, parsear_fecha)

SALIDA = os.path.join(RAIZ, "resultados")
PRIMERA_TEMPORADA_TEST = "1819"
FEATURES_PLANTILLA = ["promovido_h", "promovido_a", "jornada_h", "jornada_a",
                      "corr_mkt_h", "corr_mkt_a", "corr_mkt_diff", "elo_x_inicio"]


# ------------------------------------------------------------------ variables de plantilla
def anadir_plantilla(df):
    """Variables de cambio de plantilla, solo con información previa al partido."""
    df = df.copy()
    equipos_temp = {}
    for (div, temp), g in df.groupby(["Div", "Season"]):
        equipos_temp[(div, temp)] = set(g["HomeTeam"]) | set(g["AwayTeam"])
    temps = sorted(df["Season"].unique())
    previa = {t: temps[i - 1] for i, t in enumerate(temps) if i > 0}
    # Logit (local vs visitante) que implica el Elo, para compararlo con el del mercado
    p_elo = 1 / (1 + 10 ** (-(df["elo_h"] - df["elo_a"] + ELO_LOCAL) / 400))
    resid = df["mkt_logit_ha"] - np.log(p_elo / (1 - p_elo)) * 1.25
    jornada, corr = {}, {}
    out = {k: [] for k in ["promovido_h", "promovido_a", "jornada_h", "jornada_a", "corr_mkt_h", "corr_mkt_a"]}
    for i, r in enumerate(df.itertuples(index=False)):
        for lado, eq, signo in (("h", r.HomeTeam, 1), ("a", r.AwayTeam, -1)):
            ant = previa.get(r.Season)
            prom = float(ant is not None and eq not in equipos_temp.get((r.Div, ant), {eq}))
            k = (r.Div, r.Season, eq)
            out[f"promovido_{lado}"].append(prom)
            out[f"jornada_{lado}"].append(jornada.get(k, 0))
            out[f"corr_mkt_{lado}"].append(corr.get(k, 0.0))
        # Actualizar tras el partido (el residuo usa la cuota previa, se conoce antes del pitido)
        if not np.isnan(resid.iat[i]):
            for eq, signo in ((r.HomeTeam, 1), (r.AwayTeam, -1)):
                k = (r.Div, r.Season, eq)
                corr[k] = corr.get(k, 0.0) + 0.25 * (signo * resid.iat[i] / 2 - corr.get(k, 0.0))
        if not pd.isna(r.FTHG):
            for eq in (r.HomeTeam, r.AwayTeam):
                k = (r.Div, r.Season, eq)
                jornada[k] = jornada.get(k, 0) + 1
    for k, v in out.items():
        df[k] = v
    df["corr_mkt_diff"] = df["corr_mkt_h"] - df["corr_mkt_a"]
    inicio = np.exp(-(df["jornada_h"] + df["jornada_a"]) / 10)
    df["elo_x_inicio"] = df["elo_diff"] * inicio
    return df


# ------------------------------------------------------------------ pesos temporales
def pesos(train_fechas, train_temps, hoy, esquema):
    if esquema is None:
        return None
    if esquema.startswith("vida"):
        h = float(esquema[4:])  # vida media en temporadas
        dias = (hoy - train_fechas).dt.days.to_numpy()
        return 0.5 ** (dias / (365 * h))
    if esquema == "x3_ult2":
        temps = sorted(train_temps.unique())
        ult = set(temps[-2:])
        return np.where(train_temps.isin(ult), 3.0, 1.0)
    raise ValueError(esquema)


def _logistica():
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))


CONFIGS = {  # nombre: (features, esquema de pesos)
    "futbol": (FEATURES_FUTBOL, None),
    "futbol_vida1": (FEATURES_FUTBOL, "vida1"),
    "futbol_vida2": (FEATURES_FUTBOL, "vida2"),
    "futbol_vida4": (FEATURES_FUTBOL, "vida4"),
    "futbol_x3_ult2": (FEATURES_FUTBOL, "x3_ult2"),
    "futbol_plantilla": (FEATURES_FUTBOL + FEATURES_PLANTILLA, None),
    "futbol_plantilla_vida2": (FEATURES_FUTBOL + FEATURES_PLANTILLA, "vida2"),
    "mercado": (FEATURES_MERCADO, None),
    "mercado_vida2": (FEATURES_MERCADO, "vida2"),
    "mercado_plantilla": (FEATURES_MERCADO + FEATURES_PLANTILLA, None),
    "mercado_plantilla_vida2": (FEATURES_MERCADO + FEATURES_PLANTILLA, "vida2"),
}


def _bloque(args):
    jugados, corte, fin = args
    train = jugados[jugados["Date"] < corte]
    test = jugados[(jugados["Date"] >= corte) & (jugados["Date"] < fin)]
    if not len(test):
        return None
    res = pd.DataFrame(index=test.index)
    for nombre, (feats, esq) in CONFIGS.items():
        w = pesos(train["Date"], train["Season"], corte, esq)
        m = _logistica().fit(train[feats], train["y"].astype(int), logisticregression__sample_weight=w)
        res[[f"{nombre}_H", f"{nombre}_D", f"{nombre}_A"]] = m.predict_proba(test[feats])
    return res


def walk_forward_mensual(df):
    jugados = df[df["y"].notna() & df[["AvgH", "AvgD", "AvgA"]].notna().all(axis=1)].copy()
    jugados = jugados[jugados["Season"] != jugados["Season"].min()]
    ini = jugados.loc[jugados["Season"] == PRIMERA_TEMPORADA_TEST, "Date"].min()
    cortes = pd.date_range(ini.to_period("M").to_timestamp(), jugados["Date"].max() + pd.offsets.MonthBegin(1), freq="MS")
    tareas = [(jugados, c, cortes[i + 1]) for i, c in enumerate(cortes[:-1])]
    with ProcessPoolExecutor() as ex:
        partes = [p for p in ex.map(_bloque, tareas) if p is not None]
    return jugados.join(pd.concat(partes), how="inner")


def tabla_logloss(preds):
    y = preds["y"].astype(int).to_numpy()
    filas = []
    ult2 = preds["Season"].isin(sorted(preds["Season"].unique())[-2:]).to_numpy()
    inicio = (preds["jornada_h"] + preds["jornada_a"] < 16).to_numpy()
    def met(cols, mask):
        p = preds.loc[mask, cols].to_numpy()
        p = p / p.sum(1, keepdims=True)
        yy = y[mask]
        return log_loss(yy, p, labels=[0, 1, 2]), np.mean(((p - np.eye(3)[yy]) ** 2).sum(1))
    todas = np.ones(len(preds), bool)
    for nombre in ["mercado_cuota_media"] + list(CONFIGS):
        cols = ["mkt_h", "mkt_d", "mkt_a"] if nombre == "mercado_cuota_media" else [f"{nombre}_{r}" for r in "HDA"]
        fila = {"modelo": nombre}
        for etiqueta, mask in (("todo", todas), ("ult2_temporadas", ult2), ("primeras_8_jornadas", inicio)):
            ll, br = met(cols, mask)
            fila[f"logloss_{etiqueta}"] = round(ll, 4)
            fila[f"brier_{etiqueta}"] = round(br, 4)
        filas.append(fila)
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ calibración de mercados
def _leer_ou():
    import glob
    partes = []
    for ruta in sorted(glob.glob(os.path.join(RAIZ, "data", "raw", "*_*.csv"))):
        d = leer_csv(ruta)
        o = next((c for c in ["Avg>2.5", "BbAv>2.5"] if c in d.columns), None)
        u = next((c for c in ["Avg<2.5", "BbAv<2.5"] if c in d.columns), None)
        if o is None:
            continue
        partes.append(pd.DataFrame({"Div": d["Div"], "Date": parsear_fecha(d["Date"]), "HomeTeam": d["HomeTeam"],
                                    "AwayTeam": d["AwayTeam"], "FTHG": d["FTHG"], "FTAG": d["FTAG"],
                                    "AvgH": d.get("AvgH", d.get("BbAvH")), "AvgD": d.get("AvgD", d.get("BbAvD")),
                                    "AvgA": d.get("AvgA", d.get("BbAvA")), "O25": d[o], "U25": d[u],
                                    "Season": os.path.basename(ruta).split("_")[1][:4]}))
    df = pd.concat(partes).dropna(subset=["FTHG", "AvgH", "AvgD", "AvgA", "O25", "U25"])
    return df.reset_index(drop=True)


def _total_desde_ou(p_mas):
    """Goles esperados totales cuya Poisson da P(más de 2,5) = p_mas."""
    return brentq(lambda t: 1 - poisson.cdf(2, t) - p_mas, 0.3, 8)


def _probs_partido(fila):
    ph, pd_, pa, po = fila
    total = _total_desde_ou(po)
    lam, mu = mc.lambdas_desde_1x2(ph, pa, total)
    m = mc.matriz_dc(lam, mu)
    g = np.arange(mc.MAXG + 1)
    d = g[:, None] - g[None, :]
    t = g[:, None] + g[None, :]
    r = {}
    for n in (2, 3, 4, 5):
        r[f"local_gana_por_{n}+"] = m[d >= n].sum()
        r[f"visit_gana_por_{n}+"] = m[d <= -n].sum()
    for L in (1.5, 2.5, 3.5, 4.5, 5.5, 6.5):
        r[f"mas_de_{L}"] = m[t > L].sum()
    r["ambos_marcan"] = m[1:, 1:].sum()
    r["local_o_empate"] = m[d >= 0].sum()
    r["visit_o_empate"] = m[d <= 0].sum()
    r["local_marca"] = m[1:, :].sum()
    r["visit_marca"] = m[:, 1:].sum()
    return r


def calibrar_mercados():
    df = _leer_ou()
    p1x2 = margen.METODOS["shin"](df[["AvgH", "AvgD", "AvgA"]].to_numpy(float))
    pou = margen.METODOS["shin"](df[["O25", "U25"]].to_numpy(float))[:, 0]
    entradas = list(zip(p1x2[:, 0], p1x2[:, 1], p1x2[:, 2], pou))
    with ProcessPoolExecutor() as ex:
        probs = pd.DataFrame(list(ex.map(_probs_partido, entradas, chunksize=200)), index=df.index)
    d, t = df["FTHG"] - df["FTAG"], df["FTHG"] + df["FTAG"]
    real = {}
    for n in (2, 3, 4, 5):
        real[f"local_gana_por_{n}+"] = d >= n
        real[f"visit_gana_por_{n}+"] = d <= -n
    for L in (1.5, 2.5, 3.5, 4.5, 5.5, 6.5):
        real[f"mas_de_{L}"] = t > L
    real["ambos_marcan"] = (df["FTHG"] > 0) & (df["FTAG"] > 0)
    real["local_o_empate"] = d >= 0
    real["visit_o_empate"] = d <= 0
    real["local_marca"] = df["FTHG"] > 0
    real["visit_marca"] = df["FTAG"] > 0
    filas = []
    for k, ok in real.items():
        for lado, p, acierto in (("Sí", probs[k], ok), ("No", 1 - probs[k], ~ok)):
            for lo, hi in ((0.80, 0.84), (0.84, 0.88), (0.88, 0.92), (0.92, 0.96), (0.96, 1.0)):
                sel = (p >= lo) & (p < hi)
                if sel.sum() < 50:
                    continue
                filas.append({"mercado": k, "apuesta": lado, "tramo": f"{int(lo*100)}-{int(hi*100)} %",
                              "partidos": int(sel.sum()), "prob_media_%": round(100 * p[sel].mean(), 1),
                              "acierto_real_%": round(100 * acierto[sel].mean(), 1),
                              "desvio_pp": round(100 * (acierto[sel].mean() - p[sel].mean()), 1)})
    # Recientes (temporadas 24/25 y 25/26) para ver si algo ha cambiado
    rec = df["Season"].isin(["2425", "2526"])
    for k in ("local_gana_por_4+", "visit_gana_por_4+"):
        p = 1 - probs[k]
        sel = rec & (p >= 0.80)
        filas.append({"mercado": k, "apuesta": "No (solo 24/25-25/26)", "tramo": ">=80 %",
                      "partidos": int(sel.sum()), "prob_media_%": round(100 * p[sel].mean(), 1),
                      "acierto_real_%": round(100 * (~real[k])[sel].mean(), 1),
                      "desvio_pp": round(100 * ((~real[k])[sel].mean() - p[sel].mean()), 1)})
    return pd.DataFrame(filas)


def main():
    os.makedirs(SALIDA, exist_ok=True)
    print("Cargando datos...")
    df = anadir_plantilla(crear_features(cargar_historico()))
    print("Walk-forward mensual (cada mes se reentrena con todo lo anterior)...")
    preds = walk_forward_mensual(df)
    tabla = tabla_logloss(preds)
    tabla.to_csv(os.path.join(SALIDA, "v2_logloss.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(tabla.to_string(index=False))
    print("\nCalibración de mercados (1X2 + más/menos 2,5 del mercado -> Dixon-Coles)...")
    cal = calibrar_mercados()
    cal.to_csv(os.path.join(SALIDA, "v2_calibracion_mercados.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(cal.to_string(index=False))


if __name__ == "__main__":
    main()
