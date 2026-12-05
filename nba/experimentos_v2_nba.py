"""NBA v2: ponderación temporal y aproximación a traspasos/lesiones, validado fuera de muestra.

- Walk-forward mensual: cada mes se predice solo con partidos anteriores (así los partidos
  de esta temporada ya cuentan para el modelo, cosa que el walk-forward por temporadas no hacía).
- Pesos temporales: vida media de 1, 2 y 4 temporadas, y "x3 a las 2 últimas".
- Traspasos y lesiones: no hay histórico gratuito de bajas ni de traspasos con fecha.
  Se aproxima con la "corrección del mercado": cuánto se ha separado la moneyline de nuestro
  Elo en los últimos partidos de cada equipo (si llega una estrella o se lesiona, el mercado
  lo descuenta antes que los resultados), y con su cambio en los últimos 5 partidos.

Uso:  python nba/experimentos_v2_nba.py      Genera resultados/nba/v2_logloss_nba.csv
"""
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features_nba import FEATURES_MERCADO, FEATURES_NBA, RAIZ, cargar_historico, crear_features

SALIDA = os.path.join(RAIZ, "resultados", "nba")
PRIMERA_TEMPORADA_TEST = "1011"
FEATURES_PLANTILLA = ["corr_mkt_h", "corr_mkt_a", "corr_mkt_diff", "salto_mkt_h", "salto_mkt_a"]


def anadir_plantilla(df):
    df = df.copy()
    resid = df["mkt_logit"] - np.log(df["elo_prob"] / (1 - df["elo_prob"]))
    corr, hist = defaultdict(float), defaultdict(list)
    out = {k: [] for k in ["corr_mkt_h", "corr_mkt_a", "salto_mkt_h", "salto_mkt_a"]}
    # Mismo criterio que features_nba: el estado se actualiza al acabar cada día
    for fecha, g in df.groupby("Date", sort=True):
        for i in g.index:
            for lado, eq in (("h", df.at[i, "HomeTeam"]), ("a", df.at[i, "AwayTeam"])):
                k = (df.at[i, "Season"], eq)
                out[f"corr_mkt_{lado}"].append((i, corr[k]))
                h = hist[k]
                out[f"salto_mkt_{lado}"].append((i, (h[-1] - h[-6]) if len(h) >= 6 else 0.0))
        for i in g.index:
            if np.isnan(resid.at[i]):
                continue
            for eq, s in ((df.at[i, "HomeTeam"], 1), (df.at[i, "AwayTeam"], -1)):
                k = (df.at[i, "Season"], eq)
                corr[k] += 0.2 * (s * resid.at[i] / 2 - corr[k])
                hist[k].append(corr[k])
    for k, v in out.items():
        df[k] = pd.Series(dict(v))
    df["corr_mkt_diff"] = df["corr_mkt_h"] - df["corr_mkt_a"]
    return df


def pesos(fechas, temps, hoy, esquema):
    if esquema is None:
        return None
    if esquema.startswith("vida"):
        return 0.5 ** ((hoy - fechas).dt.days.to_numpy() / (365 * float(esquema[4:])))
    ult = set(sorted(temps.unique())[-2:])
    return np.where(temps.isin(ult), 3.0, 1.0)


CONFIGS = {
    "nba": (FEATURES_NBA, None),
    "nba_vida1": (FEATURES_NBA, "vida1"),
    "nba_vida2": (FEATURES_NBA, "vida2"),
    "nba_vida4": (FEATURES_NBA, "vida4"),
    "nba_x3_ult2": (FEATURES_NBA, "x3_ult2"),
    "nba_plantilla": (FEATURES_NBA + FEATURES_PLANTILLA, None),
    "nba_plantilla_vida2": (FEATURES_NBA + FEATURES_PLANTILLA, "vida2"),
    "nba_mercado": (FEATURES_MERCADO, None),
    "nba_mercado_vida2": (FEATURES_MERCADO, "vida2"),
    "nba_mercado_plantilla_vida2": (FEATURES_MERCADO + FEATURES_PLANTILLA, "vida2"),
}


def _modelo():
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))


def _bloque(args):
    jugados, corte, fin = args
    train = jugados[jugados["Date"] < corte]
    test = jugados[(jugados["Date"] >= corte) & (jugados["Date"] < fin)]
    if not len(test):
        return None
    res = pd.DataFrame(index=test.index)
    for nombre, (feats, esq) in CONFIGS.items():
        w = pesos(train["Date"], train["Season"], corte, esq)
        m = _modelo().fit(train[feats], train["y"].astype(int), logisticregression__sample_weight=w)
        res[nombre] = m.predict_proba(test[feats])[:, 1]
    return res


def main():
    df = anadir_plantilla(crear_features(cargar_historico()))
    jugados = df[df["y"].notna() & df["mkt_h"].notna() & (df["Season"] != df["Season"].min())].copy()
    ini = jugados.loc[jugados["Season"] == PRIMERA_TEMPORADA_TEST, "Date"].min()
    cortes = pd.date_range(ini.to_period("M").to_timestamp(), jugados["Date"].max() + pd.offsets.MonthBegin(1), freq="MS")
    tareas = [(jugados, c, cortes[i + 1]) for i, c in enumerate(cortes[:-1])]
    with ProcessPoolExecutor() as ex:
        partes = [p for p in ex.map(_bloque, tareas) if p is not None]
    preds = jugados.join(pd.concat(partes), how="inner")
    y = preds["y"].astype(int).to_numpy()
    ult2 = preds["Season"].isin(sorted(preds["Season"].unique())[-2:]).to_numpy()
    filas = []
    for nombre in ["mercado_moneyline"] + list(CONFIGS):
        p = preds["mkt_h" if nombre == "mercado_moneyline" else nombre].to_numpy()
        fila = {"modelo": nombre}
        for et, m in (("todo", np.ones(len(y), bool)), ("ult2_temporadas", ult2)):
            fila[f"logloss_{et}"] = round(log_loss(y[m], p[m], labels=[0, 1]), 4)
            fila[f"brier_{et}"] = round(brier_score_loss(y[m], p[m]), 4)
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(SALIDA, "v2_logloss_nba.csv"), index=False)
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
