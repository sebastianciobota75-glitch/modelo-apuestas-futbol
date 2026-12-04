"""Compara todos los modelos públicos conocidos del sector en el mismo backtest
temporada a temporada, y entrena un ensamble (stacking) de todos ellos.

Modelos:
  mercado_shin    probabilidades de la cuota media sin margen (método de Shin): la referencia a batir
  poisson, dixon_coles, poisson_biv, bradley_terry   (modelos_goles.py)
  elo             regresión logística sobre la diferencia de Elo
  pi_ratings      regresión logística sobre los pi-ratings (Constantinou y Fenton, 2013)
  xg_tiros        "xG" aproximado: regresión de Poisson de los goles sobre tiros a puerta recientes
  logistica       regresión logística con todas las variables
  gbm             gradient boosting con todas las variables
  ensamble        stacking de todos los modelos de fútbol (sin cuotas)
  ensamble_mercado  stacking de todo + probabilidades del mercado

Métricas: log loss, Brier, % de acierto, ROI apostando con ventaja > 5 % a cuotas Bet365,
y CLV (closing line value): cuánto mejor es la cuota que tomas que la cuota justa de cierre
de Pinnacle. Un CLV positivo sostenido es la señal que usan los profesionales para saber
si tienen ventaja real, porque es mucho menos ruidoso que el beneficio.

Uso:  python comparar_modelos.py      (tarda ~15-20 min la primera vez por los modelos de goles)
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson as poisson_dist
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import margen
import modelos_goles as mg
from features import FEATURES_COMPLETAS, RAIZ, cargar_historico, crear_features

SALIDA = os.path.join(RAIZ, "resultados")
CACHE_GOLES = os.path.join(SALIDA, "cache_modelos_goles.csv")
PRIMERA_OOS, PRIMERA_TEST = "1718", "1819"
UMBRAL, CUOTA_MAX = 0.05, 10.0
R = ["H", "D", "A"]


def _logistica(C=0.05):
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=C, max_iter=3000))


class XGTiros:
    """Goles esperados de cada equipo a partir de tiros a puerta y goles recientes
    (medias exponenciales), con regresión de Poisson. football-data no trae xG real;
    los tiros a puerta son la aproximación más cercana disponible gratis."""
    COLS_H = ["ewm_tp_h", "ewm_tc_a", "ewm_gf_h", "ewm_gc_a"]
    COLS_A = ["ewm_tp_a", "ewm_tc_h", "ewm_gf_a", "ewm_gc_h"]

    def _X(self, df, cols):
        return np.log1p(df[cols].to_numpy(float))

    def fit(self, df, y=None):
        ok = df[self.COLS_H + self.COLS_A + ["FTHG", "FTAG"]].notna().all(axis=1)
        d = df[ok]
        self.imp = SimpleImputer().fit(np.vstack([self._X(d, self.COLS_H), self._X(d, self.COLS_A)]))
        self.mh = PoissonRegressor(alpha=1e-3, max_iter=500).fit(self.imp.transform(self._X(d, self.COLS_H)), d["FTHG"])
        self.ma = PoissonRegressor(alpha=1e-3, max_iter=500).fit(self.imp.transform(self._X(d, self.COLS_A)), d["FTAG"])
        return self

    def predict_proba(self, df):
        lam = self.mh.predict(self.imp.transform(self._X(df, self.COLS_H)))
        mu = self.ma.predict(self.imp.transform(self._X(df, self.COLS_A)))
        px = poisson_dist.pmf(mg.G[None, :], lam[:, None])
        py = poisson_dist.pmf(mg.G[None, :], mu[:, None])
        mat = px[:, :, None] * py[:, None, :]
        mat /= mat.sum(axis=(1, 2), keepdims=True)
        return np.stack([np.tril(mat, -1).sum(axis=(1, 2)), np.trace(mat, axis1=1, axis2=2),
                         np.triu(mat, 1).sum(axis=(1, 2))], axis=1)


# nombre: (columnas, fábrica). xg_tiros recibe el DataFrame entero.
MODELOS_FEATURES = {
    "elo": (["elo_diff"], lambda: _logistica(1.0)),
    "pi_ratings": (["pi_gd", "pi_h", "pi_a"], lambda: _logistica(1.0)),
    "xg_tiros": (None, XGTiros),
    "logistica": (FEATURES_COMPLETAS, lambda: _logistica(0.05)),
    "gbm": (FEATURES_COMPLETAS, lambda: HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.03, max_depth=3, l2_regularization=1.0)),
}
MODELOS_GOLES = list(mg.MODELOS)
BASE_FUTBOL = MODELOS_GOLES + list(MODELOS_FEATURES)
# experimentos_ml.py: un ensamble reducido (mercado + logística + pi-ratings + Dixon-Coles)
# predice mejor fuera de muestra que meter los 10 modelos (log loss 0,9730 frente a 0,9735).
STACKS = {"ensamble": BASE_FUTBOL,
          "ensamble_mercado": ["mercado_shin", "logistica", "pi_ratings", "dixon_coles"]}


def _X(df, cols):
    return df if cols is None else df[cols]


def _cols(m):
    return [f"{m}_{r}" for r in R]


def añadir_mercado(df):
    pm = margen.shin(df[["AvgH", "AvgD", "AvgA"]].to_numpy(float))
    df[_cols("mercado_shin")] = pm
    return df


def _stack_X(df, bases):
    p = np.clip(df[[c for m in bases for c in _cols(m)]].to_numpy(float), 1e-4, 1)
    return np.log(p)


def comparar_margen(df):
    """¿Qué método de quitar margen da probabilidades más fiables?"""
    filas = []
    for pre, nombre in (("Avg", "cuota media antes del partido"), ("PSC", "Pinnacle al cierre")):
        d = df.dropna(subset=[f"{pre}H", f"{pre}D", f"{pre}A", "y"])
        for met, fn in margen.METODOS.items():
            p = fn(d[[f"{pre}H", f"{pre}D", f"{pre}A"]].to_numpy(float))
            filas.append({"cuotas": nombre, "metodo": met, "partidos": len(d),
                          "log_loss": round(log_loss(d["y"].astype(int), p), 5)})
    return pd.DataFrame(filas)


def modelos_goles_con_cache(df):
    """Los modelos de goles son lentos: se guardan y solo se calculan los partidos nuevos."""
    claves = ["Div", "Date", "HomeTeam", "AwayTeam"]
    cols = [f"{m}_{r}" for m in MODELOS_GOLES for r in R]
    base = df[claves].copy()
    if os.path.exists(CACHE_GOLES):
        c = pd.read_csv(CACHE_GOLES, parse_dates=["Date"])
        if set(claves) <= set(c.columns):
            base = base.merge(c[claves + cols].drop_duplicates(claves), on=claves, how="left")
    for col in cols:
        if col not in base:
            base[col] = np.nan
    base.index = df.index
    faltan = base[cols].isna().all(axis=1) & (df["Date"] >= pd.Timestamp("2017-07-01"))
    if faltan.any():
        desde = df.loc[faltan, "Date"].min()
        print(f"  ajustando modelos de goles para {int(faltan.sum())} partidos nuevos desde {desde.date()} (puede tardar)...")
        trozo = df[df["Date"] >= desde - pd.Timedelta(days=mg.VENTANA_DIAS + 30)]
        nuevo = mg.predecir_todo(trozo, desde=desde)
        idx = nuevo.index.intersection(base.index[faltan])
        base.loc[idx, cols] = nuevo.loc[idx, cols].to_numpy()
        base.to_csv(CACHE_GOLES, index=False)
    else:
        print("  (modelos de goles leídos de la caché)")
    return base[cols]


def walk_forward(df):
    df = df.copy()
    jug = df["y"].notna()
    temporadas = sorted(df.loc[jug, "Season"].unique())
    for t in [s for s in temporadas if s >= PRIMERA_OOS]:
        sel = jug & (df["Season"] < t)
        if t > PRIMERA_OOS:  # la primera temporada solo sirve para calentar Elo y ratings
            sel &= df["Season"] > temporadas[0]
        train, test = df[sel], df["Season"] == t
        for m, (cols, fab) in MODELOS_FEATURES.items():
            mod = fab().fit(_X(train, cols), train["y"].astype(int))
            df.loc[test, _cols(m)] = mod.predict_proba(_X(df[test], cols))
        print(f"  temporada {t}: modelos de variables listos")
    # Stacking: se entrena con predicciones fuera de muestra de temporadas anteriores
    for t in [s for s in temporadas if s >= PRIMERA_TEST]:
        prev = jug & (df["Season"] >= PRIMERA_OOS) & (df["Season"] < t)
        test = df["Season"] == t
        for nombre, bases in STACKS.items():
            okp = prev & df[[c for m in bases for c in _cols(m)]].notna().all(axis=1)
            st = LogisticRegression(C=0.1, max_iter=3000).fit(_stack_X(df[okp], bases), df.loc[okp, "y"].astype(int))
            okt = test & df[[c for m in bases for c in _cols(m)]].notna().all(axis=1)
            df.loc[okt, _cols(nombre)] = st.predict_proba(_stack_X(df[okt], bases))
    return df


def metricas(df, modelos):
    rng = np.random.default_rng(0)
    test = df[(df["Season"] >= PRIMERA_TEST) & df["y"].notna()]
    test = test.dropna(subset=[c for m in modelos for c in _cols(m)] + ["B365H", "B365D", "B365A"])
    y = test["y"].astype(int).to_numpy()
    Y = np.eye(3)[y]
    cierre = margen.shin(test[["PSCH", "PSCD", "PSCA"]].to_numpy(float))
    filas = []
    for m in modelos:
        p = test[_cols(m)].to_numpy(float)
        p = p / p.sum(axis=1, keepdims=True)
        fila = {"modelo": m, "partidos": len(test), "log_loss": round(log_loss(y, p), 4),
                "brier": round(((p - Y) ** 2).sum(axis=1).mean(), 4),
                "acierto_%": round(100 * (p.argmax(1) == y).mean(), 1)}
        if m != "mercado_shin":
            cuotas = test[["B365H", "B365D", "B365A"]].to_numpy(float)
            ev = p * cuotas - 1
            apuesta = (ev > UMBRAL) & (cuotas <= CUOTA_MAX)
            ben = np.where(Y == 1, cuotas - 1, -1.0)[apuesta]
            clv = (cuotas * cierre - 1)[apuesta]  # cuota tomada / cuota justa de cierre - 1
            clv = clv[np.isfinite(clv)]
            boots = [rng.choice(ben, len(ben)).mean() for _ in range(500)] if len(ben) else [np.nan]
            fila.update({"apuestas": int(apuesta.sum()),
                         "ROI_%": round(100 * ben.mean(), 2) if len(ben) else np.nan,
                         "IC95_%": f"{100 * np.percentile(boots, 2.5):.1f} / {100 * np.percentile(boots, 97.5):.1f}",
                         "CLV_%": round(100 * clv.mean(), 2) if len(clv) else np.nan,
                         "apuestas_con_CLV>0_%": round(100 * (clv > 0).mean(), 1) if len(clv) else np.nan})
        filas.append(fila)
    return pd.DataFrame(filas).sort_values("log_loss")


def entrenar_finales(df):
    """Modelos finales con todos los datos, para predecir.py."""
    jug = df["y"].notna() & (df["Season"] > df["Season"].min())
    finales = {m: (cols, fab().fit(_X(df[jug], cols), df.loc[jug, "y"].astype(int)))
               for m, (cols, fab) in MODELOS_FEATURES.items()}
    stacks = {}
    for nombre, bases in STACKS.items():
        ok = df["y"].notna() & df[[c for m in bases for c in _cols(m)]].notna().all(axis=1)
        stacks[nombre] = (bases, LogisticRegression(C=0.1, max_iter=3000).fit(
            _stack_X(df[ok], bases), df.loc[ok, "y"].astype(int)))
    return {"features": finales, "stacks": stacks}


def probabilidades_todas(df, finales, desde):
    """Para predecir.py: calcula las probabilidades de todos los modelos en las filas >= desde."""
    df = añadir_mercado(df)
    nuevos = df["Date"] >= desde
    goles = mg.predecir_todo(df[df["Date"] >= pd.Timestamp(desde) - pd.Timedelta(days=mg.VENTANA_DIAS + 30)],
                             desde=desde)
    for c in goles:
        df.loc[goles.index, c] = goles[c]
    for m, (cols, mod) in finales["features"].items():
        df.loc[nuevos, _cols(m)] = mod.predict_proba(_X(df[nuevos], cols))
    for nombre, (bases, st) in finales["stacks"].items():
        ok = nuevos & df[[c for m in bases for c in _cols(m)]].notna().all(axis=1)
        if ok.any():
            df.loc[ok, _cols(nombre)] = st.predict_proba(_stack_X(df[ok], bases))
    return df


def main():
    os.makedirs(SALIDA, exist_ok=True)
    print("Cargando datos...")
    df = añadir_mercado(crear_features(cargar_historico()))

    print("\n1) Métodos para quitar el margen de la casa (log loss, menor = más fiable):")
    mgn = comparar_margen(df)
    print(mgn.to_string(index=False))
    mgn.to_csv(os.path.join(SALIDA, "comparativa_margen.csv"), index=False)

    print("\n2) Modelos de goles")
    goles = modelos_goles_con_cache(df)
    for c in goles.columns:
        if c.split("_")[-1] in R and c.rsplit("_", 1)[0] in MODELOS_GOLES:
            df[c] = goles[c].to_numpy()

    print("\n3) Modelos de variables y ensambles (walk-forward)")
    df = walk_forward(df)
    modelos = ["mercado_shin", "ensamble_mercado", "ensamble"] + BASE_FUTBOL
    tabla = metricas(df, modelos)
    tabla.to_csv(os.path.join(SALIDA, "comparativa_modelos.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\n4) Comparativa temporadas 2018/19 a 2026/27 (apuestas con ventaja > 5 %, cuotas Bet365):\n")
        print(tabla.to_string(index=False))
    cols = ["Season", "Div", "Date", "HomeTeam", "AwayTeam", "FTR", "B365H", "B365D", "B365A", "PSCH", "PSCD", "PSCA"]
    df.loc[df["Season"] >= PRIMERA_TEST, cols + [c for m in modelos for c in _cols(m)]].to_csv(
        os.path.join(SALIDA, "predicciones_todos_modelos.csv"), index=False)

    joblib.dump(entrenar_finales(df), os.path.join(SALIDA, "modelos_todos.joblib"))
    print("\nModelos guardados en resultados/modelos_todos.joblib")


if __name__ == "__main__":
    # Se importa a sí mismo para que los modelos guardados se puedan cargar desde predecir.py.
    # En Windows el paralelismo necesita este bloque; no lo quites.
    import comparar_modelos
    comparar_modelos.main()
