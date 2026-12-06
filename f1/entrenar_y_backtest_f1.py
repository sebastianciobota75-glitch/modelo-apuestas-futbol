"""Backtest temporada a temporada del modelo de F1 y entrenamiento del modelo final.

Para cada temporada de prueba se entrena SOLO con las anteriores y se predice cada GP con
la información disponible antes de la carrera (modelo "pre") y con la parrilla (modelo "post").

Uso:  python f1/entrenar_y_backtest_f1.py [--desde-test 2018] [--sims 20000]
Salida en resultados/f1/: backtest.csv, calibracion.csv, coeficientes.csv,
                          predicciones_backtest.csv, modelo_f1.pkl
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import modelo_f1 as M

OUT = Path(__file__).resolve().parent.parent / "resultados" / "f1"
DESDE_TRAIN = 2010


def tabla_parrilla(train):
    """Probabilidad histórica de ganar / podio según la posición de salida (baseline)."""
    g = train.assign(gr=train.grid.fillna(20).clip(1, 20)).groupby("gr")
    return g["y_victoria"].mean(), g["y_podio"].mean(), g["y_pole"].mean()


def predecir_carrera(modelo, carrera, sims, semilla):
    out = {}
    for nombre, con in (("pre", False), ("post", True)):
        pr, _ = modelo.predecir(carrera, con, sims, semilla)
        for c in ["victoria", "podio", "top6", "top10", "termina"]:
            out[f"{nombre}_{c}"] = pr[c].to_numpy()
    out["p_pole"] = pr["pole"].to_numpy()
    out["p_dnf"] = modelo.dnf.predict(carrera)
    return pd.DataFrame(out, index=carrera.index)


def logloss_ganador(df, col):
    w = df[df.y_victoria == 1]
    return float(-np.log(np.clip(w[col], 1e-6, 1)).mean())


def logloss_bin(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def metricas(df):
    r = {"carreras": df.raceId.nunique()}
    for col in ["uniforme", "parrilla_vic", "pre_victoria", "post_victoria"]:
        r[f"LL_ganador_{col}"] = logloss_ganador(df, col)
    for col in ["parrilla_pod", "pre_podio", "post_podio"]:
        r[f"LL_podio_{col}"] = logloss_bin(df.y_podio, df[col])
    w = df[df.y_pole == 1]
    r["LL_pole_uniforme"] = float(-np.log(w["uniforme"]).mean())
    r["LL_pole_modelo"] = float(-np.log(np.clip(w["p_pole"], 1e-6, 1)).mean())
    r["Brier_abandono_modelo"] = float(((df.p_dnf - df.y_dnf) ** 2).mean())
    r["Brier_abandono_media"] = float(((df.y_dnf.mean() - df.y_dnf) ** 2).mean())
    # % de GPs en que el favorito del modelo gana
    fav = df.loc[df.groupby("raceId")["post_victoria"].idxmax()]
    r["acierto_favorito_post_pct"] = float(fav.y_victoria.mean() * 100)
    fav = df.loc[df.groupby("raceId")["pre_victoria"].idxmax()]
    r["acierto_favorito_pre_pct"] = float(fav.y_victoria.mean() * 100)
    return r


def calibracion(df):
    filas = []
    cortes = [0, .02, .05, .1, .2, .3, .45, .6, .8, 1.01]
    for mercado, p, y in [("victoria_post", "post_victoria", "y_victoria"), ("victoria_pre", "pre_victoria", "y_victoria"),
                          ("podio_post", "post_podio", "y_podio"), ("podio_pre", "pre_podio", "y_podio"),
                          ("top6_post", "post_top6", "y_top6"), ("top10_post", "post_top10", "y_top10"),
                          ("pole", "p_pole", "y_pole"), ("abandono", "p_dnf", "y_dnf")]:
        b = pd.cut(df[p], cortes, right=False)
        g = df.groupby(b, observed=True)
        t = pd.DataFrame({"n": g.size(), "prob_media_pct": g[p].mean() * 100, "real_pct": g[y].mean() * 100})
        t.insert(0, "mercado", mercado)
        filas.append(t.reset_index().rename(columns={p: "tramo"}))
    out = pd.concat(filas)
    out["tramo"] = out["tramo"].astype(str)
    return out.round(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde-test", type=int, default=2018)
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--k", type=int, default=3, help="posiciones que usa Plackett-Luce al entrenar")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("Construyendo features (2006 → hoy)...")
    df, estado = M.construir_features(2006)
    jugadas = df.groupby("raceId")["y_victoria"].transform("sum") > 0
    df = df[jugadas]
    ultimo = int(df.year.max())

    preds = []
    for temp in range(a.desde_test, ultimo + 1):
        train = df[(df.year >= DESDE_TRAIN) & (df.year < temp)]
        modelo = M.ModeloF1.entrenar(train, k=a.k)
        pv, pp, _ = tabla_parrilla(train)
        test = df[df.year == temp]
        for rid, carrera in test.groupby("raceId"):
            pr = predecir_carrera(modelo, carrera, a.sims, int(rid))
            gr = carrera.grid.fillna(20).clip(1, 20)
            pr["parrilla_vic"] = (gr.map(pv) / gr.map(pv).sum()).to_numpy()
            pr["parrilla_pod"] = np.clip(gr.map(pp).to_numpy() * 3 / gr.map(pp).sum(), 0, 1)
            pr["uniforme"] = 1 / len(carrera)
            preds.append(pd.concat([carrera, pr], axis=1))
        print(f"  {temp}: {test.raceId.nunique()} GPs predichos")
    P = pd.concat(preds)

    filas = [{"temporada": "TOTAL", **metricas(P)}]
    for temp, g in P.groupby("year"):
        filas.append({"temporada": temp, **metricas(g)})
    bt = pd.DataFrame(filas).round(4)
    cal = calibracion(P)

    final = M.ModeloF1.entrenar(df[df.year >= DESDE_TRAIN], k=a.k)
    coef = pd.concat({"pre": final.pre.coeficientes(), "post": final.post.coeficientes(),
                      "ganador_pre": final.pre_win.coeficientes(), "ganador_post": final.post_win.coeficientes(),
                      "pole": final.pole.coeficientes(),
                      "abandono": pd.Series(final.dnf.b[1:], index=final.dnf.cols)}).rename("coef")

    bt.to_csv(OUT / "backtest.csv", index=False)
    cal.to_csv(OUT / "calibracion.csv", index=False)
    coef.round(4).to_csv(OUT / "coeficientes.csv")
    cols = ["year", "round", "grandPrixId", "driverId", "constructorId", "grid", "pos",
            "pre_victoria", "post_victoria", "pre_podio", "post_podio", "post_top6", "post_top10",
            "p_pole", "p_dnf", "parrilla_vic"]
    P[cols].round(4).to_csv(OUT / "predicciones_backtest.csv", index=False)
    with open(OUT / "modelo_f1.pkl", "wb") as f:
        pickle.dump({"modelo": final, "estado": estado, "ultimo_gp": int(df.raceId.max())}, f)

    pd.set_option("display.width", 250)
    print("\n=== Backtest (log loss: cuanto más bajo, mejor) ===")
    print(bt.to_string(index=False))
    print("\n=== Calibración ===")
    print(cal.to_string(index=False))
    print("\n=== Coeficientes del modelo final ===")
    print(coef.round(3).to_string())


if __name__ == "__main__":
    main()
