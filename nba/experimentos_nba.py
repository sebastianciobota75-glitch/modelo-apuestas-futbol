"""NBA: experimentos para mejorar el modelo, uno a uno, con el mismo backtest walk-forward.

Cada mejora se mide por el log loss fuera de muestra (2010/11 en adelante) y se compara con
el mercado mediante un test de Diebold-Mariano por partidos (¿la diferencia es real o suerte?).
Los hiperparámetros del Elo se eligen SOLO con 2008/09-2009/10, que nunca se usan como prueba.

Uso:
    python nba/experimentos_nba.py
Genera resultados/nba/experimentos_nba.csv
"""
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features_nba import MercadoMasCorreccion, FEATURES_MERCADO, FEATURES_NBA, RAIZ, cargar_historico, crear_features

SALIDA = os.path.join(RAIZ, "resultados", "nba")
PRIMERA_TEST = "1011"
SIN_FASE = [f for f in FEATURES_NBA if f not in ("playoffs", "neutral")]


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def diebold_mariano(y, p_modelo, p_mercado):
    """Diferencia media de log loss por partido (modelo − mercado) y su p-valor (bilateral)."""
    d = _ll(y, p_modelo) - _ll(y, p_mercado)
    z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return d.mean(), 2 * (1 - norm.cdf(abs(z)))


def logistica(C=0.05):
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def walk_forward(df, feats, C=0.05, vida_media=None, elegir_C=False, desde=PRIMERA_TEST):
    jug = df[df["y"].notna() & df["mkt_h"].notna() & (df["Season"] != df["Season"].min())]
    temporadas = sorted(jug["Season"].unique())
    salida = []
    for t in [s for s in temporadas if s >= desde]:
        train, test = jug[jug["Season"] < t], jug[jug["Season"] == t]
        pesos = None
        if vida_media:  # las temporadas recientes pesan más
            edad = temporadas.index(t) - train["Season"].map(temporadas.index)
            pesos = 0.5 ** ((edad - 1) / vida_media)
        c = C
        if elegir_C:  # C elegido con la última temporada de entrenamiento como validación
            tr2, va = train[train["Season"] < train["Season"].max()], train[train["Season"] == train["Season"].max()]
            c = min((0.005, 0.02, 0.05, 0.2, 1.0),
                    key=lambda cc: log_loss(va["y"], logistica(cc).fit(tr2[feats], tr2["y"]).predict_proba(va[feats])[:, 1]))
        m = logistica(c)
        m.fit(train[feats], train["y"].astype(int), logisticregression__sample_weight=pesos)
        salida.append(pd.Series(m.predict_proba(test[feats])[:, 1], index=test.index))
    return pd.concat(salida)


def afinar_elo(hist):
    """Rejilla de K, ventaja local y regresión, evaluada solo en 2008/09-2009/10."""
    mejores = []
    for k, local, reg in itertools.product((15, 20, 25, 30), (60, 80, 100), (0.25, 0.4)):
        df = crear_features(hist, elo_k=k, elo_local=local, elo_regresion=reg)
        v = df[df["Season"].isin(["0809", "0910"]) & df["y"].notna()]
        mejores.append((log_loss(v["y"], v["elo_prob"]), k, local, reg))
    mejores.sort()
    return mejores[0]


def main():
    hist = cargar_historico()
    base = crear_features(hist)
    filas = []

    def anotar(nombre, df, p, comentario=""):
        sel = df.loc[p.index]
        y = sel["y"].to_numpy()
        dm, pval = diebold_mariano(y, p.to_numpy(), sel["mkt_h"].to_numpy())
        filas.append({"experimento": nombre, "partidos": len(p), "log_loss": round(log_loss(y, p), 4),
                      "log_loss_mercado": round(log_loss(y, sel["mkt_h"]), 4),
                      "dif_vs_mercado_x1000": round(1000 * dm, 2), "p_valor": round(pval, 4), "nota": comentario})
        print(filas[-1])

    anotar("A. solo baloncesto (base)", base, walk_forward(base, SIN_FASE))
    anotar("B. + playoffs y campo neutral", base, walk_forward(base, FEATURES_NBA))
    anotar("C. + temporadas recientes pesan más (vida media 3)", base, walk_forward(base, FEATURES_NBA, vida_media=3))
    anotar("D. + C elegido por validación", base, walk_forward(base, FEATURES_NBA, elegir_C=True))
    ll, k, local, reg = afinar_elo(hist)
    afinado = crear_features(hist, elo_k=k, elo_local=local, elo_regresion=reg)
    anotar(f"E. Elo afinado (K={k}, local={local}, regresión={reg})", afinado, walk_forward(afinado, FEATURES_NBA),
           f"log loss Elo 08/09-09/10: {ll:.4f}")
    p_elo = afinado.loc[afinado["Season"] >= PRIMERA_TEST].dropna(subset=["y", "mkt_h"])["elo_prob"]
    anotar("E2. Elo afinado, solo Elo", afinado, p_elo)
    anotar("F. mercado + baloncesto (base)", base, walk_forward(base, FEATURES_MERCADO))
    anotar("G. mercado + baloncesto, vida media 3", base, walk_forward(base, FEATURES_MERCADO, vida_media=3))
    anotar("H. mercado + baloncesto, C por validación", base, walk_forward(base, FEATURES_MERCADO, elegir_C=True))
    jug = base[base["y"].notna() & base["mkt_h"].notna() & (base["Season"] != base["Season"].min())]
    for nombre, fab in [("I. solo mercado recalibrado (pendiente y constante)", lambda: MercadoMasCorreccion([], 0)),
                        ("J. mercado sin penalizar + corrección baloncesto (lam=1e4)",
                         lambda: MercadoMasCorreccion(FEATURES_NBA, 1e4))]:
        partes = []
        for t in sorted(s for s in jug["Season"].unique() if s >= PRIMERA_TEST):
            tr, te = jug[jug["Season"] < t], jug[jug["Season"] == t]
            partes.append(pd.Series(fab().fit(tr, tr["y"]).predict_proba(te)[:, 1], index=te.index))
        a, b = fab().fit(jug, jug["y"]).theta_[:2]
        anotar(nombre, base, pd.concat(partes), f"pendiente del mercado {a:.3f} (1 = bien calibrado)")
    out = pd.DataFrame(filas)
    out.to_csv(os.path.join(SALIDA, "experimentos_nba.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60):
        print("\n", out.to_string(index=False))
    print("\ndif_vs_mercado_x1000 > 0: el modelo es PEOR que el mercado; p_valor < 0,05: diferencia significativa.")


if __name__ == "__main__":
    main()
