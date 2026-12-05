"""La mejor selección de cada partido entre TODOS sus mercados: la más acertada y bien pagada.

Lee la tabla de mercados del Montecarlo (analizar_equipo.py -> resultados/analisis_*_mercados.csv:
Partido, Mercado, Apuesta, Prob_modelo_%, Cuota_Winamax) y, para cada partido, puntúa cada
selección con cuota por el crecimiento esperado de la banca con ¼ de Kelly:

    g = p·log(1 + f·(cuota − 1)) + (1 − p)·log(1 − f)

g premia a la vez acertar (p alta) y cobrar bien (cuota alta), y vale 0 si no hay valor.
Así, entre un 1,10 al 92 % y un 1,60 al 70 %, gana la que más hace crecer la banca a la larga.

Por partido devuelve:
  - la mejor con valor (EV > 0), si la hay;
  - la más segura con cuota mínima (por defecto 1,15) y la que menos pierde si ninguna tiene valor.
Cada una con su stake de la escala 10-50 (valoración de la apuesta, stakes.py), de mayor a menor stake.

Uso:
  python mejor_apuesta.py resultados/analisis_barcelona_mercados.csv
  python mejor_apuesta.py tabla.csv --cuota-min 1.20 --prob-min 60
"""
import argparse
import os

import numpy as np
import pandas as pd

from stakes import escala, kelly

RAIZ = os.path.dirname(os.path.abspath(__file__))


def crecimiento(p, cuota, fraccion=0.25):
    f = kelly(p, cuota, fraccion)
    if f <= 0:
        return 0.0
    return p * np.log(1 + f * (cuota - 1)) + (1 - p) * np.log(1 - f)


def _columna_cuota(t):
    for c in t.columns:
        if c.lower().startswith("cuota_") and c != "Cuota_justa":
            return c
    raise SystemExit("La tabla no tiene columna de cuota de la casa (Cuota_Winamax)")


def mejores(t, cuota_min=1.15, prob_min=50.0):
    col = _columna_cuota(t)
    t = t[t[col].notna()].copy()
    t["p"] = t["Prob_modelo_%"].astype(float) / 100
    if "Prob_devolucion_%" in t:   # empate no apuesta / hándicap asiático: parte devuelta
        t["p_dev"] = t["Prob_devolucion_%"].fillna(0).astype(float) / 100
    else:
        t["p_dev"] = 0.0
    t["cuota"] = t[col].astype(float)
    t["EV_%"] = 100 * (t["p"] * t["cuota"] + t["p_dev"] - 1)
    t["crecimiento"] = [crecimiento(p, c) for p, c in zip(t["p"], t["cuota"])]
    filas = []
    for partido, g in t.groupby("Partido", sort=False):
        con_valor = g[(g["EV_%"] > 0) & (g["Prob_modelo_%"] >= prob_min)]
        if len(con_valor):
            r = con_valor.sort_values(["crecimiento", "p"], ascending=False).iloc[0]
            filas.append(_fila(r, "mejor con valor")) 
        jugables = g[(g["cuota"] >= cuota_min) & (g["Prob_modelo_%"] >= prob_min)]
        if len(jugables):
            # la más segura entre las que menos pierden (EV ≥ −3 %); si no hay, la de mejor EV
            buenas = jugables[jugables["EV_%"] >= -3]
            r = (buenas.sort_values(["p", "EV_%"], ascending=False).iloc[0] if len(buenas)
                 else jugables.sort_values("EV_%", ascending=False).iloc[0])
            tipo = "más segura" if r["EV_%"] > 0 else "más segura (sin valor)"
            if not len(con_valor) or r.name != con_valor.sort_values(["crecimiento", "p"], ascending=False).index[0]:
                filas.append(_fila(r, tipo)) 
    out = pd.DataFrame(filas)
    if len(out):
        out = out.sort_values(["stake", "EV_%"], ascending=False).reset_index(drop=True)
    return out


def _fila(r, tipo):
    n = escala(r["p"])
    return {"Partido": r["Partido"], "Tipo": tipo, "Mercado": r["Mercado"], "Apuesta": r["Apuesta"],
            "Prob_%": round(100 * r["p"], 1), "Cuota": r["cuota"], "Cuota_justa": round(1 / r["p"], 2),
            "EV_%": round(r["EV_%"], 1), "stake": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tabla")
    ap.add_argument("--cuota-min", type=float, default=1.15)
    ap.add_argument("--prob-min", type=float, default=50.0)
    a = ap.parse_args()
    out = mejores(pd.read_csv(a.tabla), a.cuota_min, a.prob_min)
    if not len(out):
        print("Ninguna selección con cuota cumple los mínimos.")
        return
    with pd.option_context("display.width", 220, "display.max_colwidth", 45):
        print(out.to_string(index=False))
    destino = os.path.join(RAIZ, "resultados", "mejores_apuestas.csv")
    out.to_csv(destino, index=False)
    print(f"\nOrdenadas de mayor a menor stake. Guardado en {destino}")
    if not (out["EV_%"] > 0).any():
        print("Aviso: ninguna selección tiene valor según el modelo; lo más prudente es no apostar.")


if __name__ == "__main__":
    main()
