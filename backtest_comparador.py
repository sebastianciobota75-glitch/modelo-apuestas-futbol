"""Backtest del comparador de cuotas con el histórico de football-data (2016/17 a 2025/26).

Pregunta: si una casa "blanda" paga más que la cuota justa de Pinnacle (sin margen), ¿se gana dinero?
Winamax no está en football-data, así que se usa Bet365 como casa blanda de referencia (mismo tipo de
casa: margen alto, mercado minorista) y "Max" (la mejor cuota del mercado) como segundo caso.

Dos momentos:
  - "escaneo": cuotas recogidas por football-data el viernes / martes antes de la jornada (PSH, B365H...).
    Es lo que verías al lanzar el comparador uno o dos días antes del partido.
  - "cierre": cuotas justo antes del inicio (PSCH, B365CH...).

Mercados: Resultado (1X2), Más/Menos de 2,5 goles y Hándicap asiático de la línea principal.
Para cada selección: EV = cuota_casa × prob_justa_Pinnacle − 1. Se apuesta 1 unidad si EV supera el umbral.

Uso: python backtest_comparador.py  ->  resultados/comparador/backtest_comparador.csv
"""
import glob
import os

import numpy as np
import pandas as pd

from features import leer_csv, parsear_fecha
from margen import potencia

DIR = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(DIR, "resultados", "comparador")
UMBRALES = [0.0, 0.02, 0.05, 0.10]
# Por encima de este EV casi siempre es un dato erróneo o un "error palpable" que la casa anula: fuera.
EV_TECHO = 0.25


def cargar():
    dfs = []
    for f in sorted(glob.glob(os.path.join(DIR, "data", "raw", "*.csv"))):
        d = leer_csv(f)
        dfs.append(d.assign(temporada=os.path.basename(f).split("_")[1][:4]))
    df = pd.concat(dfs, ignore_index=True)
    df["Date"] = parsear_fecha(df["Date"])
    return df.dropna(subset=["FTHG", "FTAG"])


def selecciones(df, momento):
    c = "C" if momento == "cierre" else ""
    filas = []
    g = df["FTHG"].values
    a = df["FTAG"].values
    # --- 1X2
    ps = df[[f"PS{c}H", f"PS{c}D", f"PS{c}A"]].values.astype(float)
    ok = np.isfinite(ps).all(axis=1) & (ps > 1).all(axis=1)
    justa = np.full_like(ps, np.nan)
    justa[ok] = potencia(ps[ok])
    gana = np.stack([g > a, g == a, g < a], axis=1)
    for i, r in enumerate("HDA"):
        for casa in ("B365", "Max"):
            filas.append(pd.DataFrame({
                "mercado": "Resultado", "seleccion": {"H": "1", "D": "X", "A": "2"}[r], "casa": casa,
                "temporada": df["temporada"].values, "div": df["Div"].values,
                "cuota": df[f"{casa}{c}{r}"].values.astype(float), "prob": justa[:, i],
                "retorno": np.where(gana[:, i], 1.0, -1.0), "push": False}))
    # --- Más/Menos de 2,5
    po = df[[f"P{c}>2.5", f"P{c}<2.5"]].values.astype(float)
    ok = np.isfinite(po).all(axis=1) & (po > 1).all(axis=1)
    justa = np.full_like(po, np.nan)
    justa[ok] = potencia(po[ok])
    mas = (g + a) > 2.5
    for i, (lado, sel) in enumerate(((">", "Más de 2,5"), ("<", "Menos de 2,5"))):
        for casa in ("B365", "Max"):
            filas.append(pd.DataFrame({
                "mercado": "Número total de goles", "seleccion": sel, "casa": casa,
                "temporada": df["temporada"].values, "div": df["Div"].values,
                "cuota": df[f"{casa}{c}{lado}2.5"].values.astype(float), "prob": justa[:, i],
                "retorno": np.where(mas if i == 0 else ~mas, 1.0, -1.0), "push": False}))
    # --- Hándicap asiático, línea principal (solo líneas enteras o medias: sin cuartos)
    linea = df[f"AH{c}h"].values.astype(float) if f"AH{c}h" in df else np.full(len(df), np.nan)
    pa = df[[f"P{c}AHH", f"P{c}AHA"]].values.astype(float)
    ok = np.isfinite(pa).all(axis=1) & (pa > 1).all(axis=1) & np.isfinite(linea) & (np.abs(linea * 2 - np.round(linea * 2)) < 1e-9)
    justa = np.full_like(pa, np.nan)
    justa[ok] = potencia(pa[ok])
    d_local = (g - a) + np.nan_to_num(linea)
    for i, lado in enumerate("HA"):
        d = d_local if lado == "H" else -d_local
        for casa in ("B365", "Max"):
            cuota = df[f"{casa}{c}AH{lado}"].values.astype(float)
            filas.append(pd.DataFrame({
                "mercado": "Hándicap asiático", "seleccion": "Local" if lado == "H" else "Visitante", "casa": casa,
                "temporada": df["temporada"].values, "div": df["Div"].values,
                "cuota": cuota, "prob": np.where(ok, justa[:, i], np.nan),
                "retorno": np.sign(d).astype(float), "push": d == 0}))
    s = pd.concat(filas, ignore_index=True).dropna(subset=["cuota", "prob"])
    s = s[s["cuota"] > 1]
    # Beneficio por unidad: gana -> cuota-1, pierde -> -1, push -> 0.
    s["beneficio"] = np.where(s["retorno"] > 0, s["cuota"] - 1, np.where(s["retorno"] < 0, -1.0, 0.0))
    # En AH la prob justa de Pinnacle ya es "condicionada a no push" (2 resultados): EV sobre apuestas resueltas.
    s["ev"] = s["cuota"] * s["prob"] - 1
    s["momento"] = momento
    return s


def resumir(s, umbral, filtro_80=False):
    x = s[(s["ev"] > umbral) & (s["ev"] <= EV_TECHO)]
    if filtro_80:
        x = x[x["prob"] >= 0.80]
    n = len(x)
    if n == 0:
        return None
    roi = x["beneficio"].mean()
    ee = x["beneficio"].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    resueltas = x[~x["push"]]
    return {"n_apuestas": n, "acierto_%": round(100 * (resueltas["retorno"] > 0).mean(), 1),
            "prob_justa_media_%": round(100 * x["prob"].mean(), 1), "cuota_media": round(x["cuota"].mean(), 2),
            "ev_esperado_%": round(100 * x["ev"].mean(), 2), "roi_%": round(100 * roi, 2),
            "ic95_inf_%": round(100 * (roi - 1.96 * ee), 2), "ic95_sup_%": round(100 * (roi + 1.96 * ee), 2),
            "temporadas_en_positivo": f"{(x.groupby('temporada')['beneficio'].sum() > 0).sum()}/{x['temporada'].nunique()}"}


def main():
    os.makedirs(SALIDA, exist_ok=True)
    df = cargar()
    print(f"{len(df)} partidos")
    filas = []
    for momento in ("escaneo", "cierre"):
        s = selecciones(df, momento)
        for casa in ("B365", "Max"):
            for mercado in ("todos", "Resultado", "Número total de goles", "Hándicap asiático"):
                sub = s[s["casa"] == casa]
                if mercado != "todos":
                    sub = sub[sub["mercado"] == mercado]
                for u in UMBRALES:
                    for f80 in (False, True):
                        r = resumir(sub, u, f80)
                        if r:
                            filas.append({"momento": momento, "casa": casa, "mercado": mercado,
                                          "ev_min_%": int(100 * u), "solo_prob_80": f80, **r})
    out = pd.DataFrame(filas)
    for momento in ("escaneo", "cierre"):
        s = selecciones(df, momento)
        for casa in ("B365", "Max"):
            n = int((s[s["casa"] == casa]["ev"] > EV_TECHO).sum())
            print(f"{momento} {casa}: {n} selecciones con EV > {EV_TECHO:.0%} descartadas (dato o cuota errónea)")
    out.to_csv(os.path.join(SALIDA, "backtest_comparador.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.max_columns", 30):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
