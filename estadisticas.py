"""Modelos para córners, tarjetas y tiros a puerta (por equipo y totales).

Método (como en el modelo de goles, pero con otros conteos):
  - para cada equipo, media exponencial (reciente pesa más) de lo que genera y de lo que
    concede: córners a favor/en contra, tarjetas propias/provocadas al rival, tiros a puerta.
  - valor esperado del local = media de la liga en casa × (lo que genera el local / media)
    × (lo que concede el visitante / media); igual para el visitante.
  - el conteo se modela con binomial negativa (más dispersión que Poisson; la dispersión se
    estima de los datos de cada liga).
Fuente: columnas HC/AC (córners), HY/AY/HR/AR (tarjetas), HST/AST (tiros a puerta) de
football-data.co.uk. Tarjetas totales = amarillas + rojas.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from features import RAIZ, leer_csv, parsear_fecha, unificar_nombres

ALFA = 0.05          # peso de cada partido nuevo en la media exponencial (ajustado en backtest)
ENCOGER = 0.6        # encoge los ratings hacia la media de la liga (ajustado en backtest)
MIN_PARTIDOS = 5
STATS = {"corners": ("HC", "AC"), "tarjetas": ("TH", "TA"), "tiros_puerta": ("HST", "AST")}


def cargar_stats():
    partes = []
    for ruta in sorted(glob.glob(os.path.join(RAIZ, "data", "raw", "*_*.csv"))):
        liga, temp = os.path.basename(ruta)[:-4].split("_")
        d = leer_csv(ruta)
        if not {"HC", "HY"} <= set(d.columns):
            continue
        d = d.assign(Div=liga, Season=temp)
        partes.append(d)
    for ruta in sorted(glob.glob(os.path.join(RAIZ, "data", "stats", "*_*.csv"))):
        liga, temp = os.path.basename(ruta)[:-4].split("_")
        partes.append(leer_csv(ruta).assign(Div=liga, Season=temp))
    cols = ["Div", "Season", "Date", "HomeTeam", "AwayTeam", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR"]
    df = pd.concat([p.reindex(columns=cols) for p in partes], ignore_index=True)
    df["Date"] = parsear_fecha(df["Date"].astype(str))
    for c in cols[5:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["TH"] = df["HY"] + df["HR"].fillna(0)
    df["TA"] = df["AY"] + df["AR"].fillna(0)
    df = unificar_nombres(df.dropna(subset=["Date", "HomeTeam"]))
    return df.drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"], keep="last").sort_values("Date").reset_index(drop=True)


def recorrer(df, nuevos=None):
    """Recorre los partidos en orden y devuelve, para cada uno (y para los `nuevos`), los
    valores esperados de cada estadística calculados solo con partidos anteriores."""
    estado, liga_media, out = {}, {}, []
    filas = list(df.itertuples(index=False))
    if nuevos is not None:
        filas += [r._replace(**{c: np.nan for c in ("HST", "AST", "HC", "AC", "TH", "TA")})
                  if hasattr(r, "TH") else r for r in nuevos.itertuples(index=False)]
    for r in filas:
        pred = {}
        for st, (ch, ca) in STATS.items():
            lm = liga_media.get((r.Div, st))
            eh, ea = estado.get((r.Div, r.HomeTeam, st)), estado.get((r.Div, r.AwayTeam, st))
            if lm and eh and ea and eh[2] >= MIN_PARTIDOS and ea[2] >= MIN_PARTIDOS:
                mh, ma = lm  # medias de la liga: local, visitante
                media = (mh + ma) / 2
                fl = (eh[0] / media) * (ea[1] / media)
                fv = (ea[0] / media) * (eh[1] / media)
                pred[f"{st}_L"] = mh * fl ** ENCOGER
                pred[f"{st}_V"] = ma * fv ** ENCOGER
            else:
                pred[f"{st}_L"] = pred[f"{st}_V"] = np.nan
        out.append(pred)
        for st, (ch, ca) in STATS.items():
            xh, xa = getattr(r, ch), getattr(r, ca)
            if pd.isna(xh) or pd.isna(xa):
                continue
            for eq, f, c in ((r.HomeTeam, xh, xa), (r.AwayTeam, xa, xh)):
                k = (r.Div, eq, st)
                if k not in estado:
                    estado[k] = [f, c, 1]
                else:
                    e = estado[k]
                    estado[k] = [e[0] + ALFA * (f - e[0]), e[1] + ALFA * (c - e[1]), e[2] + 1]
            lm = liga_media.get((r.Div, st), (xh, xa))
            liga_media[(r.Div, st)] = (lm[0] + 0.01 * (xh - lm[0]), lm[1] + 0.01 * (xa - lm[1]))
    return pd.DataFrame(out)


def dispersion(df, pred, st):
    """Estima k de la binomial negativa (var = mu + mu²/k) para el total del partido."""
    ch, ca = STATS[st]
    y = df[ch] + df[ca]
    mu = pred[f"{st}_L"] + pred[f"{st}_V"]
    ok = y.notna() & mu.notna()
    y, mu = y[ok].to_numpy(), mu[ok].to_numpy()
    exceso = ((y - mu) ** 2 - mu).mean()
    return float(np.clip((mu ** 2).mean() / exceso, 2, 500)) if exceso > 0 else 500.0


def prob_mas_de(mu, k, linea):
    """P(X > linea) con binomial negativa de media mu y dispersión k."""
    p = k / (k + mu)
    return 1 - nbinom.cdf(np.floor(linea), k, p)


def backtest(desde="2324"):
    df = cargar_stats()
    pred = recorrer(df)
    res = []
    for st, (ch, ca) in STATS.items():
        for div in sorted(df["Div"].unique()):
            m = (df["Div"] == div)
            k = dispersion(df[m & (df["Season"] < desde)], pred[m & (df["Season"] < desde)], st)
            test = m & (df["Season"] >= desde) & pred[f"{st}_L"].notna() & df[ch].notna()
            y = (df.loc[test, ch] + df.loc[test, ca]).to_numpy()
            mu = (pred.loc[test, f"{st}_L"] + pred.loc[test, f"{st}_V"]).to_numpy()
            base = np.full_like(mu, y.mean())
            for linea in {"corners": [8.5, 9.5, 10.5], "tarjetas": [3.5, 4.5, 5.5], "tiros_puerta": [7.5, 8.5, 9.5]}[st]:
                p = np.clip(prob_mas_de(mu, k, linea), 1e-4, 1 - 1e-4)
                pb = np.clip(prob_mas_de(base, k, linea), 1e-4, 1 - 1e-4)
                o = (y > linea).astype(float)
                ll = -(o * np.log(p) + (1 - o) * np.log(1 - p)).mean()
                llb = -(o * np.log(pb) + (1 - o) * np.log(1 - pb)).mean()
                # calibración en la zona que importa con la penalización: P > 90 %
                alta = (p > 0.9) | (p < 0.1)
                acierto_alta = np.where(p[alta] > 0.5, o[alta], 1 - o[alta]).mean() if alta.any() else np.nan
                prob_alta = np.where(p[alta] > 0.5, p[alta], 1 - p[alta]).mean() if alta.any() else np.nan
                res.append({"stat": st, "liga": div, "linea": linea, "partidos": len(y), "k": round(k, 1),
                            "logloss_modelo": round(ll, 4), "logloss_media_liga": round(llb, 4),
                            "apuestas_>90%": int(alta.sum()),
                            "prob_media_>90%": round(100 * prob_alta, 1) if alta.any() else np.nan,
                            "acierto_real_>90%": round(100 * acierto_alta, 1) if alta.any() else np.nan})
    return pd.DataFrame(res)


if __name__ == "__main__":
    r = backtest()
    r.to_csv(os.path.join(RAIZ, "resultados", "backtest_estadisticas.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(r.to_string(index=False))
