"""Cuánto apostar en cada apuesta: Kelly, Martingala y D'Alembert, siempre con el tope del 20 %.

Métodos
  plano       siempre la misma cantidad (referencia).
  kelly       f = (p·cuota − 1) / (cuota − 1) de la banca. Si la apuesta no tiene valor (EV ≤ 0),
              Kelly dice 0: no apostar. Se usa una fracción (¼ por defecto) porque p es una estimación.
  martingala  dobla el stake tras cada fallo y vuelve a la base tras un acierto.
  dalembert   sube una unidad tras cada fallo y baja una tras cada acierto (mínimo 1 unidad).
Ningún método apuesta más del 20 % de la banca (tope de sebas) ni más de lo que hay.

Martingala y D'Alembert no cambian el valor esperado de las apuestas: solo reparten
el riesgo de otra forma. Kelly es el único que mira la ventaja.

Uso:
  python stakes.py stake --banca 106.88 --cuota 1.76 --prob 53.2        # los 4 métodos para una apuesta
  python stakes.py stake --banca 106.88 --cuota 1.76 --prob 53.2 --racha PGP   # racha previa (G/P) para Martingala/D'Alembert
  python stakes.py simular            # backtest de los 4 métodos (resultados/stakes/)
  python stakes.py ordenar selecciones.csv   # stake 10-50 y orden de mayor a menor

Escala de stake 10-50 (petición de sebas): es la valoración de la apuesta, no los puntos.
10 = poco segura, 50 = muy segura, según la probabilidad del modelo (55 % o menos -> 10,
90 % o más -> 50, de 5 en 5).
"""
import argparse
import os

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.abspath(__file__))
TOPE = 0.20


def kelly(p, cuota, fraccion=0.25):
    """Fracción de la banca a apostar (0 si no hay valor)."""
    if cuota <= 1:
        return 0.0
    f = (p * cuota - 1) / (cuota - 1)
    return max(0.0, f * fraccion)


def stake(metodo, banca, cuota, p, racha="", base=None, fraccion=0.25, tope=TOPE):
    """racha: resultados previos del método, 'G' acierto / 'P' fallo, el más reciente al final."""
    base = base if base is not None else max(round(0.02 * banca, 2), 0.1)  # 2 % de la banca
    if metodo == "plano":
        s = base
    elif metodo == "kelly":
        s = kelly(p, cuota, fraccion) * banca
    elif metodo == "martingala":
        fallos = len(racha) - len(racha.rstrip("P"))
        s = base * 2 ** fallos
    elif metodo == "dalembert":
        u = 1
        for r in racha:
            u = u + 1 if r == "P" else max(1, u - 1)
        s = base * u
    else:
        raise ValueError(metodo)
    return round(max(0.0, min(s, tope * banca, banca)), 2)


METODOS = ["plano", "kelly", "martingala", "dalembert"]

# Escala de sebas: el stake es la VALORACIÓN de la apuesta, no los puntos que se juegan.
# 10 = poco segura, 50 = muy segura, según la probabilidad de acierto del modelo.
ESCALA_MIN, ESCALA_MAX = 10, 50
P_MIN, P_MAX = 0.55, 0.90   # 55 % o menos -> stake 10; 90 % o más -> stake 50


def escala(p):
    """Stake de 10 a 50 (de 5 en 5) según la probabilidad del modelo."""
    x = min(max((p - P_MIN) / (P_MAX - P_MIN), 0.0), 1.0)
    return int(5 * round((ESCALA_MIN + x * (ESCALA_MAX - ESCALA_MIN)) / 5))


def ordenar(tabla):
    """tabla con columnas seleccion, cuota, prob (en %). Añade stake 10-50 y EV, de mayor a menor stake."""
    t = tabla.copy()
    p = t["prob"].astype(float) / 100
    t["stake"] = [escala(x) for x in p]
    t["EV_%"] = (100 * (p * t["cuota"].astype(float) - 1)).round(1)
    return t.sort_values(["stake", "prob"], ascending=False).reset_index(drop=True)


def simular_secuencia(apuestas, metodo, banca0, base, fraccion=0.25):
    """apuestas: array (p_modelo, cuota, gana). Devuelve la evolución de la banca."""
    banca, racha, hist = banca0, "", [banca0]
    base_fija = base
    for p, c, g in apuestas:
        if banca < 0.1:
            hist.append(banca)
            continue
        s = stake(metodo, banca, c, p, racha, base_fija, fraccion)
        if s <= 0:
            hist.append(banca)
            continue
        banca += s * (c - 1) if g else -s
        racha += "G" if g else "P"
        hist.append(banca)
    return np.array(hist)


def _apuestas_backtest():
    """Selecciones del backtest con xG (2019/20-2025/26) parecidas a las patas de las combinadas:
    favoritos 1X2 a cuota 1,40-2,00 de Bet365, con la probabilidad del modelo fútbol+mercado+xG."""
    ruta = os.path.join(RAIZ, "resultados", "xg", "predicciones_xg.csv.gz")
    if not os.path.exists(ruta):
        raise SystemExit("Falta resultados/xg/predicciones_xg.csv.gz: ejecuta antes python experimentos_xg.py")
    p = pd.read_csv(ruta, parse_dates=["Date"])
    from features import cargar_historico
    h = cargar_historico()[["Div", "Date", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"]]
    p = p.merge(h, on=["Div", "Date", "HomeTeam", "AwayTeam"])
    filas = []
    for i, r in enumerate("HDA"):
        c = p[f"B365{r}"]
        filas.append(pd.DataFrame({"Date": p["Date"], "p": p[f"futbol_mercado_xg_{r}"], "cuota": c,
                                   "gana": (p["y"] == i).astype(int)})[(c >= 1.4) & (c <= 2.0)])
    return pd.concat(filas).sort_values("Date").reset_index(drop=True)


def simular(n_apuestas=300, n_sim=5000, banca0=106.88, semilla=0):
    ap = _apuestas_backtest()
    rng = np.random.default_rng(semilla)
    ev_real = (ap["gana"] * ap["cuota"] - 1).mean()
    print(f"{len(ap)} apuestas tipo 'pata de combinada' (cuota 1,40-2,00). "
          f"Rendimiento real apostando plano: {100 * ev_real:+.1f} %")
    escenarios = {"todas (como ahora: EV negativo)": ap,
                  "solo con valor según el modelo (EV > 0)": ap[ap["p"] * ap["cuota"] > 1]}
    filas = []
    for nombre, datos in escenarios.items():
        arr = datos[["p", "cuota", "gana"]].to_numpy()
        for m in METODOS:
            finales, minimos, ruinas, apostado = [], [], 0, []
            for _ in range(n_sim):
                idx = rng.integers(0, len(arr), n_apuestas)
                h = simular_secuencia(arr[idx], m, banca0, base=0.02 * banca0)
                finales.append(h[-1])
                minimos.append(h.min())
                ruinas += h.min() < banca0 * 0.5
            finales = np.array(finales)
            filas.append({"escenario": nombre, "metodo": m, "apuestas": n_apuestas,
                          "banca_final_mediana": np.median(finales),
                          "banca_final_p10": np.percentile(finales, 10),
                          "banca_final_p90": np.percentile(finales, 90),
                          "prob_acabar_ganando_%": 100 * (finales > banca0).mean(),
                          "prob_perder_mitad_%": 100 * ruinas / n_sim,
                          "peor_minimo_mediano": np.median(minimos)})
    t = pd.DataFrame(filas).round(2)
    os.makedirs(os.path.join(RAIZ, "resultados", "stakes"), exist_ok=True)
    t.to_csv(os.path.join(RAIZ, "resultados", "stakes", "simulacion_stakes.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t.to_string(index=False))
    return t


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stake")
    s.add_argument("--banca", type=float, required=True)
    s.add_argument("--cuota", type=float, required=True)
    s.add_argument("--prob", type=float, required=True, help="probabilidad del modelo en %")
    s.add_argument("--racha", default="", help="resultados previos, p. ej. GPP (el último al final)")
    s.add_argument("--base", type=float, help="unidad base (por defecto 2 %% de la banca)")
    s.add_argument("--fraccion", type=float, default=0.25, help="fracción de Kelly (0,25 = ¼ Kelly)")
    sub.add_parser("simular")
    o = sub.add_parser("ordenar", help="ordena por stake 10-50 un CSV con seleccion,cuota,prob")
    o.add_argument("archivo")
    a = ap.parse_args()
    if a.cmd == "ordenar":
        t = ordenar(pd.read_csv(a.archivo))
        with pd.option_context("display.width", 220, "display.max_colwidth", 70):
            print(t.to_string(index=False))
        print("Stake = valoración de la apuesta (10 poco segura, 50 muy segura); no son puntos.")
        return
    if a.cmd == "simular":
        simular()
        return
    p = a.prob / 100
    ev = p * a.cuota - 1
    print(f"Banca {a.banca:.2f} · cuota {a.cuota} · prob {a.prob:.1f} % · EV {100 * ev:+.1f} % · "
          f"tope 20 % = {TOPE * a.banca:.2f}")
    for m in METODOS:
        print(f"  {m:11s} {stake(m, a.banca, a.cuota, p, a.racha.upper(), a.base, a.fraccion):6.2f} puntos")
    if ev <= 0:
        print("Kelly = 0: según el modelo esta apuesta no tiene valor.")


if __name__ == "__main__":
    main()
