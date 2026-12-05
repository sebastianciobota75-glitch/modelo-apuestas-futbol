"""¿Mejoran los goles esperados (xG) el modelo? Backtest walk-forward.

Compara, en los mismos partidos (5 grandes ligas, temporadas 2019/20 a
2025/26; la 2018/19 solo calienta las medias de xG y entrena):

  1X2 (Resultado)
    mercado              cuota media sin margen (la referencia a batir)
    futbol               Elo + forma + tiros a puerta (lo que había)
    futbol_xg            lo anterior + xG, npxG, PPDA, pases al área y "suerte"
    futbol_mercado       lo que había con cuotas
    futbol_mercado_xg    lo anterior + xG
  Más/menos 2,5 goles
    mercado_ou           cuota media sin margen
    poisson_futbol       Poisson de goles con Elo + forma + tiros
    poisson_xg           lo anterior + xG
    mercado_ou_xg        cuota de mercado corregida con xG (logística)

Cada temporada se predice con un modelo entrenado solo con las anteriores.
Salidas en resultados/xg/: logloss.csv, por_temporada.csv, calibracion.csv,
apuestas.csv, diferencias.csv (bootstrap emparejado).

Uso:
    python experimentos_xg.py
"""
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURES_FUTBOL, FEATURES_MERCADO, RAIZ, cargar_historico, crear_features
from xg import FEATURES_XG, añadir_features_xg

SALIDA = os.path.join(RAIZ, "resultados", "xg")
PRIMERA_TRAIN, PRIMERA_TEST = "1819", "1920"
EPS = 1e-12


def _logit(c=0.05):
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=c, max_iter=3000))


def _poisson():
    return make_pipeline(SimpleImputer(), StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=1000))


MODELOS_1X2 = {
    "futbol": FEATURES_FUTBOL,
    "futbol_xg": FEATURES_FUTBOL + FEATURES_XG,
    "futbol_mercado": FEATURES_MERCADO,
    "futbol_mercado_xg": FEATURES_MERCADO + FEATURES_XG,
}
# Para goles: lo que genera cada equipo y lo que concede el rival
GOLES_FUTBOL = ["elo_diff", "elo_h", "elo_a", "gf_h", "gc_h", "gf_a", "gc_a", "tp_h", "tc_h", "tp_a", "tc_a",
                "ewm_gf_h", "ewm_gc_h", "ewm_gf_a", "ewm_gc_a", "ewm_tp_h", "ewm_tc_h", "ewm_tp_a", "ewm_tc_a"]
GOLES_XG = GOLES_FUTBOL + FEATURES_XG


def ll_1x2(y, p):
    p = np.clip(p, EPS, 1)
    return -np.log(p[np.arange(len(y)), y])


def ll_bin(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def preparar():
    print("Cargando datos, Elo, forma y xG...")
    df = añadir_features_xg(crear_features(cargar_historico()))
    df = df[df["y"].notna() & (df["Season"] >= PRIMERA_TRAIN)].copy()
    df = df[df[["AvgH", "AvgD", "AvgA"]].notna().all(axis=1)]
    df["y"] = df["y"].astype(int)
    df["goles"] = df["FTHG"] + df["FTAG"]
    df["over"] = (df["goles"] > 2.5).astype(int)
    inv = 1 / df[["Avg>2.5", "Avg<2.5"]].to_numpy(dtype=float)
    df["mkt_over"] = inv[:, 0] / inv.sum(axis=1)
    df["mkt_over_logit"] = np.log(df["mkt_over"] / (1 - df["mkt_over"]))
    return df.reset_index(drop=True)


def walk_forward(df):
    out = []
    for t in sorted(s for s in df["Season"].unique() if s >= PRIMERA_TEST):
        tr, te = df[df["Season"] < t], df[df["Season"] == t].copy()
        for nombre, feats in MODELOS_1X2.items():
            p = _logit().fit(tr[feats], tr["y"]).predict_proba(te[feats])
            te[[f"{nombre}_H", f"{nombre}_D", f"{nombre}_A"]] = p
        # Goles: dos Poisson (local y visitante) -> P(más de 2,5)
        for nombre, feats in (("poisson_futbol", GOLES_FUTBOL), ("poisson_xg", GOLES_XG)):
            lh = _poisson().fit(tr[feats], tr["FTHG"]).predict(te[feats])
            la = _poisson().fit(tr[feats], tr["FTAG"]).predict(te[feats])
            te[f"{nombre}_over"] = 1 - poisson.cdf(2, lh + la)
            te[f"{nombre}_lh"], te[f"{nombre}_la"] = lh, la
        ok = tr["mkt_over"].notna()
        f_ou = ["mkt_over_logit"] + FEATURES_XG
        m = _logit(0.05).fit(tr.loc[ok, f_ou], tr.loc[ok, "over"])
        te["mercado_ou_xg_over"] = np.where(te["mkt_over"].notna(),
                                            m.predict_proba(te[f_ou].fillna({"mkt_over_logit": 0}))[:, 1], np.nan)
        out.append(te)
    p = pd.concat(out, ignore_index=True)
    p[["mercado_H", "mercado_D", "mercado_A"]] = p[["mkt_h", "mkt_d", "mkt_a"]].to_numpy()
    p["mercado_ou_over"] = p["mkt_over"]
    return p


def tabla_logloss(p):
    filas = []
    y = p["y"].to_numpy()
    for m in ["mercado"] + list(MODELOS_1X2):
        pr = p[[f"{m}_H", f"{m}_D", f"{m}_A"]].to_numpy()
        oh = np.eye(3)[y]
        filas.append({"mercado_apuesta": "1X2", "modelo": m, "partidos": len(p),
                      "log_loss": ll_1x2(y, pr).mean(), "brier": ((pr - oh) ** 2).sum(axis=1).mean()})
    q = p[p["mkt_over"].notna()]
    for m in ["mercado_ou", "poisson_futbol", "poisson_xg", "mercado_ou_xg"]:
        pr = q[f"{m}_over"].to_numpy()
        filas.append({"mercado_apuesta": "Más/menos 2,5", "modelo": m, "partidos": len(q),
                      "log_loss": ll_bin(q["over"].to_numpy(), pr).mean(),
                      "brier": ((pr - q["over"]) ** 2).mean()})
    return pd.DataFrame(filas).round(5)


def diferencias(p, rng, n=2000):
    """Bootstrap emparejado: ¿cuánto baja el log loss al añadir xG? (negativo = mejora)."""
    y = p["y"].to_numpy()
    q = p[p["mkt_over"].notna()]
    yo = q["over"].to_numpy()
    pares = {
        "1X2: futbol_xg - futbol": (ll_1x2(y, p[["futbol_xg_H", "futbol_xg_D", "futbol_xg_A"]].to_numpy())
                                    - ll_1x2(y, p[["futbol_H", "futbol_D", "futbol_A"]].to_numpy())),
        "1X2: futbol_mercado_xg - futbol_mercado": (
            ll_1x2(y, p[["futbol_mercado_xg_H", "futbol_mercado_xg_D", "futbol_mercado_xg_A"]].to_numpy())
            - ll_1x2(y, p[["futbol_mercado_H", "futbol_mercado_D", "futbol_mercado_A"]].to_numpy())),
        "1X2: futbol_mercado_xg - mercado": (
            ll_1x2(y, p[["futbol_mercado_xg_H", "futbol_mercado_xg_D", "futbol_mercado_xg_A"]].to_numpy())
            - ll_1x2(y, p[["mercado_H", "mercado_D", "mercado_A"]].to_numpy())),
        "1X2: futbol_xg - mercado": (ll_1x2(y, p[["futbol_xg_H", "futbol_xg_D", "futbol_xg_A"]].to_numpy())
                                     - ll_1x2(y, p[["mercado_H", "mercado_D", "mercado_A"]].to_numpy())),
        "2,5: poisson_xg - poisson_futbol": ll_bin(yo, q["poisson_xg_over"]) - ll_bin(yo, q["poisson_futbol_over"]),
        "2,5: poisson_xg - mercado_ou": ll_bin(yo, q["poisson_xg_over"]) - ll_bin(yo, q["mercado_ou_over"]),
        "2,5: mercado_ou_xg - mercado_ou": ll_bin(yo, q["mercado_ou_xg_over"]) - ll_bin(yo, q["mercado_ou_over"]),
    }
    filas = []
    for k, d in pares.items():
        d = np.asarray(d)
        b = [rng.choice(d, len(d)).mean() for _ in range(n)]
        filas.append({"comparacion": k, "dif_log_loss": d.mean(), "IC95_bajo": np.percentile(b, 2.5),
                      "IC95_alto": np.percentile(b, 97.5), "prob_mejora": float(np.mean(np.array(b) < 0))})
    return pd.DataFrame(filas).round(5)


def por_temporada(p):
    filas = []
    for t, g in p.groupby("Season"):
        y = g["y"].to_numpy()
        f = {"temporada": t, "partidos": len(g)}
        for m in ["mercado"] + list(MODELOS_1X2):
            f[m] = ll_1x2(y, g[[f"{m}_H", f"{m}_D", f"{m}_A"]].to_numpy()).mean()
        q = g[g["mkt_over"].notna()]
        for m in ["mercado_ou", "poisson_futbol", "poisson_xg", "mercado_ou_xg"]:
            f[f"2,5 {m}"] = ll_bin(q["over"].to_numpy(), q[f"{m}_over"]).mean()
        filas.append(f)
    return pd.DataFrame(filas).round(4)


def calibracion(p):
    """Por tramos de probabilidad: lo que dice el modelo frente a lo que pasó."""
    filas = []
    largo = []
    for m in ["mercado", "futbol", "futbol_xg", "futbol_mercado", "futbol_mercado_xg"]:
        for i, r in enumerate("HDA"):
            largo.append(pd.DataFrame({"modelo": m, "p": p[f"{m}_{r}"], "real": (p["y"] == i).astype(int)}))
    for m in ["mercado_ou", "poisson_futbol", "poisson_xg", "mercado_ou_xg"]:
        q = p[p["mkt_over"].notna()]
        largo.append(pd.DataFrame({"modelo": m, "p": q[f"{m}_over"], "real": q["over"]}))
        largo.append(pd.DataFrame({"modelo": m, "p": 1 - q[f"{m}_over"], "real": 1 - q["over"]}))
    largo = pd.concat(largo)
    largo["tramo"] = pd.cut(largo["p"], np.arange(0, 1.01, 0.1))
    for (m, t), g in largo.groupby(["modelo", "tramo"], observed=True):
        if len(g) >= 30:
            filas.append({"modelo": m, "tramo": str(t), "n": len(g), "prob_media_%": 100 * g["p"].mean(),
                          "acierto_real_%": 100 * g["real"].mean()})
    c = pd.DataFrame(filas).round(1)
    c["desvio_pp"] = (c["acierto_real_%"] - c["prob_media_%"]).round(1)
    return c


def apuestas(p, umbral=0.05):
    """Apuesta 1 u. si prob x cuota - 1 > umbral. CLV contra el cierre de Pinnacle sin margen."""
    filas = []
    pin = p[["PSCH", "PSCD", "PSCA"]].to_numpy(dtype=float)
    pin = (1 / pin) / (1 / pin).sum(axis=1, keepdims=True)
    for m in ["futbol", "futbol_xg", "futbol_mercado", "futbol_mercado_xg"]:
        for casa in ["B365", "Max"]:
            for i, r in enumerate("HDA"):
                c = p[f"{casa}{r}"].to_numpy(dtype=float)
                ev = p[f"{m}_{r}"].to_numpy() * c - 1
                sel = (ev > umbral) & (c <= 10) & ~np.isnan(c)
                gana = (p["y"].to_numpy() == i)
                filas.append(pd.DataFrame({
                    "modelo": m, "cuotas": casa, "Season": p["Season"][sel], "cuota": c[sel],
                    "beneficio": np.where(gana[sel], c[sel] - 1, -1.0),
                    "clv": c[sel] * pin[sel, i] - 1}))
    ap = pd.concat(filas)
    q = p[p["mkt_over"].notna() & p["Max>2.5"].notna()]
    for m in ["poisson_futbol", "poisson_xg", "mercado_ou_xg"]:
        for lado, col, prob, real in (("más", "Max>2.5", q[f"{m}_over"], q["over"]),
                                      ("menos", "Max<2.5", 1 - q[f"{m}_over"], 1 - q["over"])):
            c = q[col].to_numpy(dtype=float)
            sel = (prob.to_numpy() * c - 1 > umbral)
            pc = q[["PC>2.5", "PC<2.5"]].to_numpy(dtype=float)
            with np.errstate(invalid="ignore", divide="ignore"):
                justa = (1 / pc) / (1 / pc).sum(axis=1, keepdims=True)
            jl = justa[:, 0] if lado == "más" else justa[:, 1]
            ap = pd.concat([ap, pd.DataFrame({
                "modelo": f"{m} ({lado} 2,5)", "cuotas": "Max", "Season": q["Season"][sel], "cuota": c[sel],
                "beneficio": np.where(real.to_numpy()[sel] == 1, c[sel] - 1, -1.0),
                "clv": c[sel] * jl[sel] - 1})])
    rng = np.random.default_rng(1)
    res = []
    for (m, casa), g in ap.groupby(["modelo", "cuotas"], sort=False):
        b = [rng.choice(g["beneficio"].to_numpy(), len(g)).mean() for _ in range(500)]
        res.append({"modelo": m, "cuotas": casa, "apuestas": len(g),
                    "acierto_%": 100 * (g["beneficio"] > 0).mean(), "cuota_media": g["cuota"].mean(),
                    "ROI_%": 100 * g["beneficio"].mean(), "IC95_bajo_%": 100 * np.percentile(b, 2.5),
                    "IC95_alto_%": 100 * np.percentile(b, 97.5), "CLV_medio_%": 100 * g["clv"].mean(),
                    "temporadas_positivas": f"{(g.groupby('Season')['beneficio'].sum() > 0).sum()}"
                                            f"/{g['Season'].nunique()}"})
    return pd.DataFrame(res).round(2)


def motor_mercados(df, n=3000, semilla=0):
    """Qué total de goles darle al Montecarlo (analizar_equipo.py). El 1X2 es el del
    mercado en todos los casos; solo cambia el total. Muestra de n partidos."""
    import montecarlo as mc
    from goles_xg import total_desde_cuotas
    df = df[df["mkt_over"].notna()].copy()
    for c, (a, b) in {"xg_tot_h": ("xgf_h", "xgc_a"), "xg_tot_a": ("xgf_a", "xgc_h")}.items():
        df[c] = (df[a] + df[b]) / 2
    df["xg_ratio"] = np.log(df["xg_tot_h"] / df["xg_tot_a"])
    m_xg = ["mkt_logit_ha", "mkt_d", "mkt_over_logit", "xg_tot_h", "xg_tot_a", "xg_ratio", "suerte_h",
            "suerte_a", "ppda_h", "ppda_a", "deepf_h", "deepc_h", "deepf_a", "deepc_a"]
    fuentes = {"Dixon-Coles aprox. (Elo+forma+tiros)": GOLES_FUTBOL, "Poisson con xG": GOLES_XG,
               "cuotas 1X2 y 2,5 + xG": m_xg}
    tots, tes = {k: [] for k in fuentes}, []
    for t in sorted(s for s in df["Season"].unique() if s >= PRIMERA_TEST):
        tr, te = df[df["Season"] < t], df[df["Season"] == t]
        tes.append(te)
        for k, f in fuentes.items():
            tots[k].append(_poisson().fit(tr[f], tr["FTHG"]).predict(te[f])
                           + _poisson().fit(tr[f], tr["FTAG"]).predict(te[f]))
    te = pd.concat(tes)
    tots = {k: np.concatenate(v) for k, v in tots.items()}
    tots["cuotas Más/Menos 2,5"] = np.array([total_desde_cuotas({2.5: (a, b)})
                                            for a, b in zip(te["Avg>2.5"], te["Avg<2.5"])])
    idx = np.random.default_rng(semilla).choice(len(te), min(n, len(te)), replace=False)
    hg, ag = te["FTHG"].to_numpy(int)[idx], te["FTAG"].to_numpy(int)[idx]
    ph, pa = te["mkt_h"].to_numpy()[idx], te["mkt_a"].to_numpy()[idx]
    g = np.add.outer(np.arange(11), np.arange(11))
    d = np.abs(np.subtract.outer(np.arange(11), np.arange(11)))
    filas = []
    for k, T in tots.items():
        r = {"marcador exacto": [], "más/menos 2,5": [], "ambos marcan": [], "gana por 2 o más": []}
        for i, j in enumerate(idx):
            lam, mu = mc.lambdas_desde_1x2(ph[i], pa[i], T[j])
            m = mc.matriz_dc(lam, mu)
            r["marcador exacto"].append(-np.log(max(m[min(hg[i], 10), min(ag[i], 10)], EPS)))
            r["más/menos 2,5"].append(ll_bin(int(hg[i] + ag[i] > 2), m[g > 2].sum()))
            r["ambos marcan"].append(ll_bin(int(hg[i] > 0 and ag[i] > 0), m[1:, 1:].sum()))
            r["gana por 2 o más"].append(ll_bin(int(abs(hg[i] - ag[i]) >= 2), m[d >= 2].sum()))
        filas.append({"total_de_goles": k, "partidos": len(idx), **{c: np.mean(v) for c, v in r.items()}})
    return pd.DataFrame(filas).round(5)


def main():
    os.makedirs(SALIDA, exist_ok=True)
    df = preparar()
    p = walk_forward(df)
    print(f"{len(p)} partidos de prueba, temporadas {p['Season'].min()}-{p['Season'].max()}")
    rng = np.random.default_rng(0)
    salidas = {"logloss": tabla_logloss(p), "diferencias": diferencias(p, rng), "por_temporada": por_temporada(p),
               "calibracion": calibracion(p), "apuestas": apuestas(p), "motor_mercados": motor_mercados(df)}
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 200):
        for k, v in salidas.items():
            v.to_csv(os.path.join(SALIDA, f"{k}.csv"), index=False)
            if k != "calibracion":
                print(f"\n== {k}\n{v.to_string(index=False)}")
    cols = ["Div", "Date", "HomeTeam", "AwayTeam", "Season", "y", "goles"] + \
           [c for c in p.columns if c.endswith(("_H", "_D", "_A", "_over"))]
    p[cols].to_csv(os.path.join(SALIDA, "predicciones_xg.csv.gz"), index=False)

    # Modelo final de goles con xG (para goles_xg.py cuando no hay cuotas de Más/Menos)
    ml = _poisson().fit(df[GOLES_XG], df["FTHG"])
    mv = _poisson().fit(df[GOLES_XG], df["FTAG"])
    joblib.dump((GOLES_XG, ml, mv), os.path.join(SALIDA, "modelo_goles_xg.joblib"))
    print("\nModelo de goles con xG guardado en resultados/xg/modelo_goles_xg.joblib")


if __name__ == "__main__":
    main()
