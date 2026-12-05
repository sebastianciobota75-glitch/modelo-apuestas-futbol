"""NBA: entrena temporada a temporada (walk-forward) y compara con el mercado.

Para cada temporada de prueba el modelo solo se entrena con temporadas
ANTERIORES, igual que si lo hubieras usado en tiempo real.

Qué mide:
1. Calidad de las probabilidades (log loss, Brier) frente a la moneyline sin margen.
2. Apuestas de valor a ganador (moneyline), 1 unidad por apuesta.
3. Hándicap y puntos totales contra la línea, suponiendo la cuota estándar 1,91 (-110),
   porque el histórico no trae el precio de esas líneas.
4. Las reglas de sebas: solo selecciones con probabilidad >= 80 % / 84 %.
5. Simulación de banca: de 100 € a 200 € con ~5 € de beneficio por apuesta,
   máx. 10 % por apuesta y 20 % en juego.

Uso:
    python nba/descargar_nba.py
    python nba/entrenar_y_backtest_nba.py
Genera en resultados/nba/: predicciones_nba.csv, resumen_nba.csv, lineas_nba.csv,
reglas_80_nba.csv, calibracion_nba.csv, banca_nba.csv, beneficio_nba.png y modelo_nba.joblib
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features_nba import CorreccionLinea, MercadoMasCorreccion, FEATURES_LINEA, FEATURES_MERCADO, FEATURES_NBA, RAIZ, cargar_historico, crear_features

SALIDA = os.path.join(RAIZ, "resultados", "nba")
PRIMERA_TEMPORADA_TEST = "1011"   # 07/08 calienta el Elo; 08/09-09/10 solo entrenan
UMBRALES = [0.00, 0.02, 0.05, 0.10]
UMBRALES_PUNTOS = [1, 2, 3, 4, 5]  # diferencia (puntos) entre predicción y línea
CUOTA_LINEA = 1.909                # -110 americano
CUOTA_MAX = 10.0

MODELOS = {
    "logistica_nba": (FEATURES_NBA, lambda: make_pipeline(
        SimpleImputer(), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))),
    "gbm_nba": (FEATURES_NBA, lambda: HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.03, max_depth=3, l2_regularization=1.0)),
    "logistica_nba_mercado": (FEATURES_MERCADO, lambda: make_pipeline(
        SimpleImputer(), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))),
    # El mercado entra sin penalizar; el baloncesto solo lo corrige un poco (ver experimentos_nba.py)
    "mercado_corregido": (FEATURES_NBA + ["mkt_logit"], lambda: MercadoMasCorreccion(FEATURES_NBA, 1e4)),
}
REGRESIONES = {  # (features, objetivo, columna de la línea)
    "margen": (FEATURES_LINEA, "margen", "Spread"),
    "total": (FEATURES_LINEA, "total", "OU"),
}


def _reg():
    # Muy regularizado: el mercado ya es casi insesgado y solo buscamos pequeñas correcciones
    return make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1000.0))


def ajustar_linea(nombre, datos):
    """Se aprende la DIFERENCIA con la línea del mercado (real - línea), no el total en bruto:
    así el modelo parte de la línea y solo la corrige."""
    feats, obj, linea = REGRESIONES[nombre]
    d = datos[datos[obj].notna() & datos[linea].notna()]
    return CorreccionLinea(_reg).fit(d[feats], d[obj] - d[linea])


def predecir_linea(modelo, nombre, datos):
    feats, _, linea = REGRESIONES[nombre]
    return datos[linea] + modelo.predict(datos[feats])


def walk_forward(df):
    jugados = df[df["y"].notna() & df["mkt_h"].notna() & (df["Season"] != df["Season"].min())].copy()
    preds = []
    for t in sorted(s for s in jugados["Season"].unique() if s >= PRIMERA_TEMPORADA_TEST):
        train, test = jugados[jugados["Season"] < t], jugados[jugados["Season"] == t].copy()
        for nombre, (feats, fabrica) in MODELOS.items():
            test[nombre] = fabrica().fit(train[feats], train["y"].astype(int)).predict_proba(test[feats])[:, 1]
        for nombre in REGRESIONES:
            test[f"pred_{nombre}"] = predecir_linea(ajustar_linea(nombre, train), nombre, test)
        preds.append(test)
    return pd.concat(preds)


def _ic(beneficios, rng):
    b = np.asarray(beneficios)
    boots = [rng.choice(b, len(b)).mean() for _ in range(500)]
    return round(100 * np.percentile(boots, 2.5), 2), round(100 * np.percentile(boots, 97.5), 2)


def _fila(sel, rng, **claves):
    lo, hi = _ic(sel["beneficio"], rng)
    return dict(claves, apuestas=len(sel), **{
        "acierto_%": round(100 * (sel["beneficio"] > 0).mean(), 1),
        "cuota_media": round(sel["cuota"].mean(), 3),
        "beneficio_unidades": round(sel["beneficio"].sum(), 1),
        "ROI_%": round(100 * sel["beneficio"].mean(), 2), "IC95_bajo_%": lo, "IC95_alto_%": hi,
        "temporadas_en_positivo": f"{(sel.groupby('Season')['beneficio'].sum() > 0).sum()}/{sel['Season'].nunique()}"})


def apuestas_ganador(preds, col_prob):
    """Una fila por partido y lado (local/visitante) con la probabilidad del modelo."""
    partes = []
    for lado, cuota, p, gana in (("local", "OddsH", preds[col_prob], preds["y"] == 1),
                                 ("visitante", "OddsA", 1 - preds[col_prob], preds["y"] == 0)):
        d = preds[["Season", "Date", "HomeTeam", "AwayTeam"]].copy()
        d["lado"], d["cuota"], d["prob_modelo"] = lado, preds[cuota], p
        d["prob_mercado"] = preds["mkt_h"] if lado == "local" else 1 - preds["mkt_h"]
        d["ventaja"] = d["prob_modelo"] * d["cuota"] - 1
        d["beneficio"] = np.where(gana, d["cuota"] - 1, -1.0)
        partes.append(d)
    ap = pd.concat(partes)
    return ap[ap["cuota"].notna() & (ap["cuota"] <= CUOTA_MAX)]


def apuestas_linea(preds, nombre):
    _, obj, linea = REGRESIONES[nombre]
    d = preds[preds[linea].notna() & preds[obj].notna()].copy()
    d["dif"] = d[f"pred_{nombre}"] - d[linea]
    real = d[obj] - d[linea]
    signo = np.sign(d["dif"])  # +1: local cubre / over;  -1: visitante cubre / under
    d["cuota"] = CUOTA_LINEA
    d["beneficio"] = np.where(real == 0, 0.0, np.where(np.sign(real) == signo, CUOTA_LINEA - 1, -1.0))
    return d


def reglas_80(preds, modelo, rng):
    """Selecciones de alta probabilidad (las que quiere sebas)."""
    ap = apuestas_ganador(preds, modelo)
    out = []
    for umbral in (0.80, 0.84, 0.90):
        filtros = {
            "mercado >= umbral": ap["prob_mercado"] >= umbral,
            "modelo >= umbral": ap["prob_modelo"] >= umbral,
            "modelo y mercado >= umbral": (ap["prob_modelo"] >= umbral) & (ap["prob_mercado"] >= umbral),
            "modelo y mercado >= umbral y ventaja > 0": (ap["prob_modelo"] >= umbral)
                                                         & (ap["prob_mercado"] >= umbral) & (ap["ventaja"] > 0),
        }
        for nombre, f in filtros.items():
            sel = ap[f]
            if len(sel):
                out.append(_fila(sel, rng, umbral=umbral, criterio=nombre.replace("umbral", f"{umbral:.0%}"),
                                 prob_media_modelo=round(sel["prob_modelo"].mean(), 3)))
    return pd.DataFrame(out)


def calibracion(preds, modelo):
    ap = apuestas_ganador(preds, modelo)
    ap = ap[ap["prob_modelo"] >= 0.5]
    tramos = pd.cut(ap["prob_modelo"], [0.5, 0.6, 0.7, 0.8, 0.84, 0.9, 0.95, 1.0])
    g = ap.assign(gana=ap["beneficio"] > 0).groupby(tramos, observed=True)
    return pd.DataFrame({"partidos": g.size(), "prob_modelo_media": g["prob_modelo"].mean().round(3),
                         "prob_mercado_media": g["prob_mercado"].mean().round(3),
                         "acierto_real": g["gana"].mean().round(3), "cuota_media": g["cuota"].mean().round(3),
                         "ROI_%": (100 * g["beneficio"].mean()).round(2)}).reset_index(names="tramo")


def simular_banca(preds, modelo, inicio=100.0, objetivo=200.0, beneficio_obj=5.0, max_apuesta=0.10,
                  max_en_juego=0.20, prob_min=0.84, prob_mercado_min=0.80, exigir_valor=False, suelo=20.0):
    """Recorre los días en orden desde varias fechas de inicio y apuesta como sebas.
    Cada día: como mucho las apuestas que quepan en el 20 % de la banca, cada una
    con stake = min(5 € / (cuota - 1), 10 % de la banca). Para al llegar a 200 €
    o al bajar del suelo."""
    ap = apuestas_ganador(preds, modelo)
    f = (ap["prob_modelo"] >= prob_min) & (ap["prob_mercado"] >= prob_mercado_min)
    if exigir_valor:
        f &= ap["ventaja"] > 0
    ap = ap[f].sort_values(["Date", "prob_modelo"], ascending=[True, False])
    por_dia = {d: g for d, g in ap.groupby("Date")}
    dias = sorted(por_dia)
    resultados = []
    inicios = pd.date_range(preds["Date"].min(), preds["Date"].max(), freq="MS")
    for ini in inicios:
        banca, n_ap, ganadas, fin = inicio, 0, 0, None
        for d in (x for x in dias if x >= ini):
            en_juego = 0.0
            for _, r in por_dia[d].iterrows():
                stake = min(beneficio_obj / (r["cuota"] - 1), max_apuesta * banca)
                if en_juego + stake > max_en_juego * banca + 1e-9:
                    break
                en_juego += stake
                banca += stake * r["beneficio"]
                n_ap += 1
                ganadas += r["beneficio"] > 0
            if banca >= objetivo or banca < suelo:
                fin = d
                break
        estado = "llega a 200" if banca >= objetivo else ("se arruina" if banca < suelo else "sin terminar")
        resultados.append({"inicio": ini.date(), "estado": estado, "banca_final": round(banca, 2),
                           "apuestas": n_ap, "acertadas": int(ganadas),
                           "dias": (fin - ini).days if fin is not None else None})
    return pd.DataFrame(resultados)


def main():
    os.makedirs(SALIDA, exist_ok=True)
    print("Cargando datos NBA y creando features...")
    df = crear_features(cargar_historico())
    print(f"{len(df)} partidos, temporadas {df['Season'].min()}-{df['Season'].max()}")

    preds = walk_forward(df)
    preds.to_csv(os.path.join(SALIDA, "predicciones_nba.csv"), index=False)
    y = preds["y"].astype(int)
    print(f"\nBacktest fuera de muestra: {len(preds)} partidos, temporadas "
          f"{preds['Season'].min()}-{preds['Season'].max()}")
    print("\n1) Calidad de las probabilidades (menor es mejor):")
    from features_nba import prob_mercado
    calidad = [("mercado (moneyline sin margen, proporcional)", preds["mkt_h"]),
               ("mercado (sin margen, Shin)", prob_mercado(preds, "shin")),
               ("mercado (sin margen, potencia)", prob_mercado(preds, "potencia")),
               ("Elo solo", preds["elo_prob"])]
    calidad += [(m, preds[m]) for m in MODELOS]
    for nombre, p in calidad:
        print(f"  {nombre:38s} log loss {log_loss(y, p):.4f}   Brier {brier_score_loss(y, p):.4f}   "
              f"acierto {100 * ((p > 0.5) == y).mean():.1f} %")

    rng = np.random.default_rng(0)
    resumen, todas = [], []
    for m in MODELOS:
        ap = apuestas_ganador(preds, m)
        ap["modelo"] = m
        todas.append(ap)
        for u in UMBRALES:
            sel = ap[ap["ventaja"] > u]
            if len(sel):
                resumen.append(_fila(sel, rng, modelo=m, umbral_ventaja=u))
    ap = apuestas_ganador(preds.assign(azar=0.5), "azar")
    resumen.append(_fila(ap, rng, modelo="apostar_a_todo", umbral_ventaja=None))
    fav = ap[ap["prob_mercado"] > 0.5]
    resumen.append(_fila(fav, rng, modelo="siempre_al_favorito", umbral_ventaja=None))
    resumen = pd.DataFrame(resumen)
    resumen.to_csv(os.path.join(SALIDA, "resumen_nba.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\n2) Apuestas de valor a ganador (1 unidad por apuesta):\n", resumen.to_string(index=False))

    lineas = []
    for nombre in REGRESIONES:
        d = apuestas_linea(preds, nombre)
        mae_mod = (d[f"pred_{nombre}"] - d[REGRESIONES[nombre][1]]).abs().mean()
        mae_mkt = (d[REGRESIONES[nombre][2]] - d[REGRESIONES[nombre][1]]).abs().mean()
        print(f"\n   Error medio en {nombre}: modelo {mae_mod:.2f} puntos, línea del mercado {mae_mkt:.2f}")
        for u in UMBRALES_PUNTOS:
            sel = d[d["dif"].abs() >= u]
            if len(sel):
                lineas.append(_fila(sel, rng, mercado="hándicap" if nombre == "margen" else "total puntos",
                                    diferencia_min_puntos=u))
    d = apuestas_linea(preds, "total")
    sesgo = d.groupby("Season").agg(prediccion_menos_linea=("dif", "mean"), pide_mas=("dif", lambda x: (x > 0).mean()))
    print("\n   Sesgo del modelo de totales por temporada (debe rondar 0 y 50 %):")
    print("  ", sesgo.round(2).T.to_string().replace("\n", "\n   "))
    lineas = pd.DataFrame(lineas)
    lineas.to_csv(os.path.join(SALIDA, "lineas_nba.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\n3) Hándicap y totales contra la línea (cuota supuesta 1,91):\n", lineas.to_string(index=False))

    mejor = "mercado_corregido"
    r80 = reglas_80(preds, mejor, rng)
    r80.to_csv(os.path.join(SALIDA, "reglas_80_nba.csv"), index=False)
    cal = calibracion(preds, mejor)
    cal.to_csv(os.path.join(SALIDA, "calibracion_nba.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(f"\n4) Selecciones de alta probabilidad ({mejor}):\n", r80.to_string(index=False))
        print("\n   Calibración (¿acierta lo que dice?):\n", cal.to_string(index=False))

    bancas = []
    for valor in (False, True):
        b = simular_banca(preds, mejor, exigir_valor=valor)
        b["exige_ventaja"] = valor
        bancas.append(b)
    bancas = pd.concat(bancas)
    bancas.to_csv(os.path.join(SALIDA, "banca_nba.csv"), index=False)
    print("\n5) Simulación de banca 100 € -> 200 € (una simulación por cada mes de inicio):")
    for valor, b in bancas.groupby("exige_ventaja"):
        cnt = b["estado"].value_counts(normalize=True).mul(100).round(1).to_dict()
        lleg = b[b["estado"] == "llega a 200"]
        print(f"   exige ventaja={valor}: {len(b)} simulaciones -> {cnt}; "
              f"mediana {lleg['dias'].median()} días y {lleg['apuestas'].median()} apuestas cuando llega")

    _grafico(pd.concat(todas))

    final = {}
    jugados = df[df["y"].notna() & df["mkt_h"].notna() & (df["Season"] != df["Season"].min())]
    for m, (feats, fabrica) in MODELOS.items():
        final[m] = (feats, fabrica().fit(jugados[feats], jugados["y"].astype(int)))
    for nombre in REGRESIONES:
        final[f"pred_{nombre}"] = (REGRESIONES[nombre][0], ajustar_linea(nombre, jugados))
    # Desviación de los errores fuera de muestra: sirve para pasar de "margen esperado"
    # a probabilidad de cubrir un hándicap o una línea de puntos (distribución normal).
    final["desviacion"] = {n: float((preds[f"pred_{n}"] - preds[o]).std()) for n, (_, o, _) in REGRESIONES.items()}
    joblib.dump(final, os.path.join(SALIDA, "modelo_nba.joblib"))
    print("\nModelo guardado en resultados/nba/modelo_nba.joblib")


def _grafico(ap):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for m, g in ap[ap["ventaja"] > 0.02].groupby("modelo"):
        g = g.sort_values("Date")
        ax.plot(g["Date"], g["beneficio"].cumsum(), label=m)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("NBA: beneficio acumulado a ganador (1 unidad por apuesta, ventaja > 2 %)")
    ax.set_ylabel("Unidades")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "beneficio_nba.png"), dpi=120)


if __name__ == "__main__":
    main()
