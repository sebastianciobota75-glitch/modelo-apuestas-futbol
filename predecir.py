"""Calcula probabilidades y apuestas de valor para los PRÓXIMOS partidos.

Fuentes de partidos y cuotas (ver fuentes.py): The Odds API (ODDS_API_KEY),
API-Football (API_FOOTBALL_KEY) o, sin claves, football-data.co.uk.

Uso:
    python predecir.py                       # elige la fuente automáticamente
    python predecir.py --fuente oddsapi --casa PS
    python predecir.py --archivo mis_partidos.csv --umbral 0.05
El CSV propio necesita columnas: Div, Date, HomeTeam, AwayTeam, AvgH, AvgD, AvgA
y, para apostar, B365H, B365D, B365A (o las de tu casa de apuestas).
"""
import argparse
import os

import joblib
import pandas as pd

from features import RAIZ, cargar_historico, crear_features, leer_csv, parsear_fecha
from fuentes import TraductorEquipos, obtener_proximos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fuente", default="auto", choices=["auto", "oddsapi", "apifootball", "footballdata"],
                   help="auto: The Odds API si hay ODDS_API_KEY, si no API-Football si hay API_FOOTBALL_KEY, si no football-data")
    p.add_argument("--archivo", help="CSV de próximos partidos (por defecto descarga fixtures.csv)")
    p.add_argument("--modelo", default="ensamble_mercado",
                   help="ensamble_mercado, ensamble, dixon_coles, poisson, poisson_biv, bradley_terry, elo, "
                        "pi_ratings, xg_tiros, logistica, gbm, logistica_futbol_mercado...")
    p.add_argument("--umbral", type=float, default=0.05, help="ventaja mínima para recomendar apuesta")
    p.add_argument("--casa", default="B365", help="prefijo de las cuotas con las que apostarías (B365, PS, Max, Avg)")
    a = p.parse_args()

    hist = cargar_historico()
    ligas = sorted(hist["Div"].unique())
    if a.archivo:
        prox = leer_csv(a.archivo)
        prox = prox[prox["Div"].isin(ligas)].copy()
        prox["Date"] = parsear_fecha(prox["Date"].astype(str))
        tr = TraductorEquipos(hist)
        for c in ["HomeTeam", "AwayTeam"]:
            prox[c] = [tr(t, d) for t, d in zip(prox[c], prox["Div"])]
    else:
        prox = obtener_proximos(ligas, hist, a.fuente)
    prox = prox.dropna(subset=["Date"])
    if prox.empty:
        print("No hay próximos partidos de las ligas descargadas.")
        return
    if f"{a.casa}H" not in prox or prox[f"{a.casa}H"].isna().all():
        print(f"Aviso: no hay cuotas {a.casa}; uso la cuota media del mercado (Avg)")
        a.casa = "Avg"
    prox["Season"] = hist["Season"].max()
    prox["FTHG"] = prox["FTAG"] = float("nan")
    prox["FTR"] = None
    prox["_nuevo"] = True
    todo = pd.concat([hist.assign(_nuevo=False), prox], ignore_index=True).sort_values(["Date", "Div"], kind="stable")
    for c in ["AvgH", "AvgD", "AvgA", f"{a.casa}H", f"{a.casa}D", f"{a.casa}A"]:
        todo[c] = pd.to_numeric(todo.get(c), errors="coerce")
    df = crear_features(todo.reset_index(drop=True))
    simples = joblib.load(os.path.join(RAIZ, "resultados", "modelo.joblib"))
    if a.modelo in simples:
        df = df[df["_nuevo"] == True]
        feats, modelo = simples[a.modelo]
        probs = modelo.predict_proba(df[feats])
    else:  # modelos de comparar_modelos.py (Dixon-Coles, pi-ratings, ensambles...)
        from comparar_modelos import probabilidades_todas
        finales = joblib.load(os.path.join(RAIZ, "resultados", "modelos_todos.joblib"))
        df = probabilidades_todas(df, finales, desde=df.loc[df["_nuevo"] == True, "Date"].min())
        df = df[df["_nuevo"] == True]
        probs = df[[f"{a.modelo}_H", f"{a.modelo}_D", f"{a.modelo}_A"]].to_numpy(float)
    filas = []
    for (_, r), pr in zip(df.iterrows(), probs):
        fila = {"Liga": r["Div"], "Fecha": r["Date"].date(), "Local": r["HomeTeam"], "Visitante": r["AwayTeam"]}
        mejor = None
        for res, pm in zip("HDA", pr):
            cuota = r[f"{a.casa}{res}"]
            ev = pm * cuota - 1 if pd.notna(cuota) else float("nan")
            fila[f"P({res})%"] = round(100 * pm, 1)
            fila[f"cuota_{res}"] = cuota
            fila[f"ventaja_{res}%"] = round(100 * ev, 1)
            if pd.notna(ev) and ev > a.umbral and (mejor is None or ev > mejor[1]):
                mejor = (res, ev)
        fila["APUESTA"] = {"H": "1 (local)", "D": "X (empate)", "A": "2 (visitante)"}[mejor[0]] if mejor else "-"
        filas.append(fila)
    out = pd.DataFrame(filas)
    ruta = os.path.join(RAIZ, "resultados", "proximos_partidos.csv")
    out.to_csv(ruta, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        print(out.to_string(index=False))
    print(f"\nGuardado en {ruta}")


if __name__ == "__main__":
    main()
