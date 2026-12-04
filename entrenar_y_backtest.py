"""Entrena el modelo temporada a temporada (walk-forward) y simula apuestas de valor.

Para cada temporada de prueba, el modelo solo se entrena con temporadas
ANTERIORES, igual que si lo hubieras usado en tiempo real.

Uso:
    python entrenar_y_backtest.py
Genera en resultados/: predicciones.csv, apuestas.csv, resumen.csv, beneficio.png
y guarda el modelo final (entrenado con todo) en resultados/modelo.joblib
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES_FUTBOL, FEATURES_MERCADO, RAIZ, cargar_historico, crear_features

SALIDA = os.path.join(RAIZ, "resultados")
UMBRALES = [0.00, 0.03, 0.05, 0.10, 0.15, 0.20]  # ventaja mínima exigida (valor esperado)
CUOTA_MAX = 10.0
PRIMERA_TEMPORADA_TEST = "1819"  # las dos primeras temporadas solo sirven para calentar el Elo/entrenar

MODELOS = {
    "logistica_futbol": (FEATURES_FUTBOL, lambda: make_pipeline(
        SimpleImputer(), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))),
    "gbm_futbol": (FEATURES_FUTBOL, lambda: HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.03, max_depth=3, l2_regularization=1.0)),
    "logistica_futbol_mercado": (FEATURES_MERCADO, lambda: make_pipeline(
        SimpleImputer(), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))),
}


def walk_forward(df):
    jugados = df[df["y"].notna() & df[["AvgH", "AvgD", "AvgA"]].notna().all(axis=1)].copy()
    jugados = jugados[jugados["Season"] != jugados["Season"].min()]  # 1ª temporada: Elo sin calentar
    temporadas = sorted(jugados["Season"].unique())
    preds = []
    for t in [s for s in temporadas if s >= PRIMERA_TEMPORADA_TEST]:
        train, test = jugados[jugados["Season"] < t], jugados[jugados["Season"] == t].copy()
        for nombre, (feats, fabrica) in MODELOS.items():
            m = fabrica().fit(train[feats], train["y"].astype(int))
            p = m.predict_proba(test[feats])
            test[[f"{nombre}_H", f"{nombre}_D", f"{nombre}_A"]] = p
        preds.append(test)
    return pd.concat(preds)


def simular(preds, modelo, casa):
    """Apuesta 1 unidad a cada resultado cuya ventaja esperada supere el umbral."""
    filas = []
    for _, r in preds.iterrows():
        for res in "HDA":
            cuota = r.get(f"{casa}{res}")
            if pd.isna(cuota) or cuota > CUOTA_MAX:
                continue
            p = r[f"{modelo}_{res}"]
            ev = p * cuota - 1
            gana = r["FTR"] == res
            filas.append({"Season": r["Season"], "Div": r["Div"], "Date": r["Date"],
                          "HomeTeam": r["HomeTeam"], "AwayTeam": r["AwayTeam"], "apuesta": res,
                          "cuota": cuota, "prob_modelo": p, "ventaja": ev,
                          "beneficio": cuota - 1 if gana else -1.0})
    return pd.DataFrame(filas)


def resumir(ap, modelo, casa, rng):
    out = []
    for u in UMBRALES:
        sel = ap[ap["ventaja"] > u]
        if len(sel) == 0:
            continue
        roi = sel["beneficio"].mean()
        # Intervalo de confianza 95% por bootstrap
        boots = [rng.choice(sel["beneficio"].to_numpy(), len(sel)).mean() for _ in range(500)]
        out.append({"modelo": modelo, "cuotas": casa, "umbral_ventaja": u, "apuestas": len(sel),
                    "acierto_%": round(100 * (sel["beneficio"] > 0).mean(), 1),
                    "cuota_media": round(sel["cuota"].mean(), 2),
                    "beneficio_unidades": round(sel["beneficio"].sum(), 1),
                    "ROI_%": round(100 * roi, 2),
                    "IC95_bajo_%": round(100 * np.percentile(boots, 2.5), 2),
                    "IC95_alto_%": round(100 * np.percentile(boots, 97.5), 2),
                    "temporadas_en_positivo": f"{(sel.groupby('Season')['beneficio'].sum() > 0).sum()}"
                                              f"/{sel['Season'].nunique()}"})
    return out


def main():
    os.makedirs(SALIDA, exist_ok=True)
    print("Cargando datos y creando features...")
    df = crear_features(cargar_historico())
    print(f"{len(df)} partidos, {df['Div'].nunique()} ligas, temporadas {df['Season'].min()}-{df['Season'].max()}")

    preds = walk_forward(df)
    preds.to_csv(os.path.join(SALIDA, "predicciones.csv"), index=False)

    print("\nCalidad de las probabilidades (log loss, menor es mejor):")
    y = preds["y"].astype(int)
    print(f"  casas de apuestas (cuota media) {log_loss(y, preds[['mkt_h', 'mkt_d', 'mkt_a']]):.4f}")
    for m in MODELOS:
        print(f"  {m:28s}    {log_loss(y, preds[[f'{m}_H', f'{m}_D', f'{m}_A']]):.4f}")

    rng = np.random.default_rng(0)
    resumen, todas = [], []
    for m in MODELOS:
        for casa in ["B365", "Max"]:
            ap = simular(preds, m, casa)
            ap["modelo"], ap["cuotas"] = m, casa
            todas.append(ap)
            resumen += resumir(ap, m, casa, rng)
    # Referencia: apostar a todo a ciegas
    for casa in ["B365", "Max"]:
        ap = simular(preds.assign(azar_H=1, azar_D=1, azar_A=1), "azar", casa)
        resumen += [dict(resumir(ap, "apostar_a_todo", casa, rng)[0], umbral_ventaja=None)]
    resumen = pd.DataFrame(resumen)
    resumen.to_csv(os.path.join(SALIDA, "resumen.csv"), index=False)
    pd.concat(todas).to_csv(os.path.join(SALIDA, "apuestas.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n", resumen.to_string(index=False))

    _grafico(pd.concat(todas))

    # Modelo final con todos los datos, para predecir próximos partidos
    final = {}
    jugados = df[df["y"].notna() & (df["Season"] != df["Season"].min())]
    for m, (feats, fabrica) in MODELOS.items():
        final[m] = (feats, fabrica().fit(jugados[feats], jugados["y"].astype(int)))
    joblib.dump(final, os.path.join(SALIDA, "modelo.joblib"))
    print("\nModelo guardado en resultados/modelo.joblib")


def _grafico(ap):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for (m, casa), g in ap[ap["ventaja"] > 0.05].groupby(["modelo", "cuotas"]):
        g = g.sort_values("Date")
        ax.plot(g["Date"], g["beneficio"].cumsum(), label=f"{m} · cuotas {casa}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Beneficio acumulado (1 unidad por apuesta, ventaja > 5%)")
    ax.set_ylabel("Unidades")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "beneficio.png"), dpi=120)


if __name__ == "__main__":
    main()
