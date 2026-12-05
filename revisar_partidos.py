"""Recalcula la probabilidad de las selecciones de un día a partir de las cuotas del mercado.

Método (el mismo que validamos en experimentos_v2.py):
1. 1X2 sin margen (Shin) y probabilidad de más de 2,5 goles (margen típico del 5 % quitado).
2. Goles esperados de cada equipo que reproducen ese 1X2 y ese total (Dixon-Coles).
3. Probabilidad exacta de cada mercado de Winamax, con un escenario pesimista en el que el
   favorito marca un 10 % más de lo esperado (p. ej. una baja de última hora en el rival).
4. Se corrige con la calibración histórica del tramo (resultados/v2_calibracion_mercados.csv).

Uso:  python revisar_partidos.py data/partidos_sabado_2026-12-05.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson

import margen
import montecarlo as mc
from features import RAIZ

MARGEN_TOTALES = 1.05


def total_desde_mas25(cuota):
    p = (1 / cuota) / MARGEN_TOTALES
    return brentq(lambda t: 1 - poisson.cdf(2, t) - p, 0.3, 8)


def analizar(fila, umbral=0.80):
    ph, px, pa = margen.METODOS["shin"]([[fila.CuotaL, fila.CuotaX, fila.CuotaV]])[0]
    total = total_desde_mas25(fila.CuotaMas25)
    lam, mu = mc.lambdas_desde_1x2(ph, pa, total)
    base = mc.mercados_winamax(mc.matriz_dc(lam, mu), fila.Local, fila.Visitante)
    fav_local = ph > pa
    lam2, mu2 = (lam * 1.10, mu) if fav_local else (lam, mu * 1.10)
    pes = {(a, b): p for a, b, p in mc.mercados_winamax(mc.matriz_dc(lam2, mu2), fila.Local, fila.Visitante)}
    filas = [{"Partido": f"{fila.Local} - {fila.Visitante}", "Hora": fila.Hora_Canarias, "Mercado": a,
              "Selección": b, "Prob_%": round(100 * p, 1), "Prob_pesimista_%": round(100 * pes[(a, b)], 1),
              "Cuota_justa": round(1 / p, 2) if p > 0 else None}
             for a, b, p in base if p >= umbral]
    info = {"Partido": f"{fila.Local} - {fila.Visitante}", "P_local_%": round(100 * ph, 1),
            "P_empate_%": round(100 * px, 1), "P_visit_%": round(100 * pa, 1), "Goles_esperados": round(lam + mu, 2),
            "xG_local": round(lam, 2), "xG_visit": round(mu, 2)}
    return info, filas


def main(ruta):
    partidos = pd.read_csv(ruta)
    infos, todas = [], []
    for f in partidos.itertuples(index=False):
        info, filas = analizar(f)
        sel = next((r for r in filas if f"{r['Mercado']}: {r['Selección']}" ==
                    f.Seleccion.replace("Mónaco", "Monaco")), None)
        info["Selección_combinada"] = f.Seleccion
        info["Prob_selección_%"] = sel["Prob_%"] if sel else None
        info["Prob_pesimista_%"] = sel["Prob_pesimista_%"] if sel else None
        infos.append(info)
        todas += filas
    infos, todas = pd.DataFrame(infos), pd.DataFrame(todas)
    base = os.path.splitext(os.path.basename(ruta))[0]
    infos.to_csv(os.path.join(RAIZ, "resultados", f"revision_{base}.csv"), index=False)
    todas.to_csv(os.path.join(RAIZ, "resultados", f"selecciones_80_{base}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.max_columns", 20):
        print(infos.to_string(index=False))
        print()
        print(todas.sort_values(["Partido", "Prob_%"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RAIZ, "data", "partidos_sabado_2026-12-05.csv"))
