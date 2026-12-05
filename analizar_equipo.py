"""Analiza los próximos partidos de un equipo con simulación Montecarlo.

Para cada partido y cada apuesta habitual (1X2, doble oportunidad, empate no apuesta,
más/menos goles, ambos marcan, hándicaps, margen de victoria, rangos de goles...):
  - probabilidad del modelo (200.000 simulaciones),
  - frecuencia histórica en los últimos partidos del equipo en la misma condición (casa/fuera),
  - cuota de la casa (Winamax si está en data/cuotas_winamax.csv) y su probabilidad implícita,
  - cuota justa del modelo y valor esperado (EV),
  - una justificación en texto.

Uso:
  python analizar_equipo.py --equipo Barcelona --partidos partidos.csv
  python analizar_equipo.py --equipo TODOS --partidos jornada.csv     (todos los partidos del archivo)
partidos.csv: Div,Date,HomeTeam,AwayTeam[,AvgH,AvgD,AvgA]  (las cuotas 1X2 son opcionales)
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd

import bajas as bj
import goles_xg as gx
import margen
import modelos_goles as mg
import montecarlo as mc
from comparar_modelos import probabilidades_todas
from features import RAIZ, cargar_historico, crear_features, parsear_fecha
from xg import añadir_features_xg

SALIDA = os.path.join(RAIZ, "resultados")
N_SIM = 200_000


def _dc_lambdas(hist, div, local, visit, hoy):
    liga = hist[(hist["Div"] == div) & hist["FTHG"].notna()]
    train = liga[liga["Date"] >= hoy - pd.Timedelta(days=mg.VENTANA_DIAS)]
    equipos = sorted(set(liga["HomeTeam"]) | set(liga["AwayTeam"]) | {local, visit})
    th = mg._ajustar("dixon_coles", train, equipos, None, hoy)
    idx = {e: i for i, e in enumerate(equipos)}
    lam, mu = mg._lambdas(th, len(equipos), np.array([idx[local]]), np.array([idx[visit]]))
    rho = np.tanh(th[2 * len(equipos) + 1]) * 0.3
    return float(lam[0]), float(mu[0]), float(rho)


def _ultimos(hist, equipo, como, n=20):
    col = "HomeTeam" if como == "local" else "AwayTeam"
    return hist[(hist[col] == equipo) & hist["FTHG"].notna()].sort_values("Date").tail(n)


def _contexto(hist, raw_temp, fila, equipo, bajas):
    """Datos que se usan para justificar cada apuesta."""
    L, V = fila["HomeTeam"], fila["AwayTeam"]
    h2h = hist[(((hist["HomeTeam"] == L) & (hist["AwayTeam"] == V)) |
                ((hist["HomeTeam"] == V) & (hist["AwayTeam"] == L))) & hist["FTHG"].notna()].sort_values("Date").tail(6)
    c = {"elo_L": fila["elo_h"], "elo_V": fila["elo_a"], "pts_L": fila["pts_h"], "pts_V": fila["pts_a"],
         "gf_L": fila["gf_h"], "gc_L": fila["gc_h"], "gf_V": fila["gf_a"], "gc_V": fila["gc_a"],
         "h2h": ", ".join(f"{r.HomeTeam} {int(r.FTHG)}-{int(r.FTAG)} {r.AwayTeam}" for r in h2h.itertuples()),
         "bajas_L": bajas.loc[bajas["Equipo"] == L, "Jugador"].tolist(),
         "bajas_V": bajas.loc[bajas["Equipo"] == V, "Jugador"].tolist()}
    for eq, k in ((L, "L"), (V, "V")):  # xG de la temporada actual (football-data lo publica desde 2026/27)
        t = raw_temp[(raw_temp["HomeTeam"] == eq) | (raw_temp["AwayTeam"] == eq)]
        if len(t) and "HxG" in t:
            xgf = np.where(t["HomeTeam"] == eq, t["HxG"], t["AxG"]).astype(float)
            xgc = np.where(t["HomeTeam"] == eq, t["AxG"], t["HxG"]).astype(float)
            c[f"xgf_{k}"], c[f"xgc_{k}"], c[f"pj_{k}"] = np.nanmean(xgf), np.nanmean(xgc), len(t)
    return c


def _justificar(mer, ap, p, frec, ev, c, L, V, lam, mu):
    t = []
    if mer in ("1X2", "Doble oportunidad", "Empate no apuesta", "Hándicap asiático", "Hándicap europeo",
               "Margen de victoria", "Gana sin encajar", "1X2 + Garantía 2 goles"):
        t.append(f"Elo {L} {c['elo_L']:.0f} vs {V} {c['elo_V']:.0f} (+60 por jugar en casa)")
        t.append(f"forma últimos 6: {L} {c['pts_L']:.1f} pts/partido, {V} {c['pts_V']:.1f}")
    if mer.startswith("Goles") or mer in ("Ambos marcan", "Rango de goles", "Portería a cero",
                                          "Hándicap asiático", "Margen de victoria", "Gana sin encajar"):
        t.append(f"goles esperados {L} {lam:.2f} - {mu:.2f} {V}")
        if "xgf_L" in c and "xgf_V" in c:
            t.append(f"xG 26/27: {L} {c['xgf_L']:.2f} a favor/{c['xgc_L']:.2f} en contra, "
                     f"{V} {c['xgf_V']:.2f}/{c['xgc_V']:.2f}")
        t.append(f"media últimos 6: {L} marca {c['gf_L']:.1f} y encaja {c['gc_L']:.1f}, "
                 f"{V} marca {c['gf_V']:.1f} y encaja {c['gc_V']:.1f}")
    if mer == "1X2 + Garantía 2 goles":
        t.append("Winamax paga el 'Resultado' prepartido si el equipo llega a ir 2 goles arriba aunque no gane; "
                 "el modelo baraja el orden de los goles en cada simulación para estimar esa probabilidad extra")
    if not np.isnan(frec):
        t.append(f"se cumplió en el {100 * frec:.0f} % de los últimos partidos comparables")
    if c["bajas_L"] or c["bajas_V"]:
        b = []
        if c["bajas_L"]:
            b.append(f"{L} sin {', '.join(c['bajas_L'][:3])}")
        if c["bajas_V"]:
            b.append(f"{V} sin {', '.join(c['bajas_V'][:3])}")
        t.append("bajas: " + "; ".join(b))
    if c["h2h"] and mer in ("1X2", "Ambos marcan", "Goles totales"):
        t.append(f"últimos cara a cara: {c['h2h']}")
    if not np.isnan(ev):
        t.append("la cuota paga MÁS de lo que indica el modelo (valor)" if ev > 0.02 else
                 "cuota justa, sin margen claro" if ev > -0.02 else
                 "la cuota paga MENOS de lo que indica el modelo (sin valor)")
    return "; ".join(t) + "."


def analizar(equipo, partidos, cuotas_casa, casa="Winamax"):
    hist = cargar_historico()
    raw = pd.read_csv(os.path.join(RAIZ, "data", "raw", "SP1_2627.csv"))  # xG de la temporada actual
    bajas = bj.cargar_manual()
    prox = partidos.copy()
    prox["Date"] = parsear_fecha(prox["Date"].astype(str))
    prox["Season"] = hist["Season"].max()
    prox["_nuevo"] = True
    todo = pd.concat([hist.assign(_nuevo=False), prox], ignore_index=True).sort_values(["Date", "Div"], kind="stable")
    df = crear_features(todo.reset_index(drop=True))
    df = añadir_features_xg(df)
    modelo_xg = gx.cargar_modelo()
    finales = joblib.load(os.path.join(SALIDA, "modelos_todos.joblib"))
    df = probabilidades_todas(df, finales, desde=prox["Date"].min())
    df = df[df["_nuevo"] == True]

    tablas, resumen = [], []
    sel = df if equipo.upper() == "TODOS" else df[(df["HomeTeam"] == equipo) | (df["AwayTeam"] == equipo)]
    for _, f in sel.iterrows():
        L, V = f["HomeTeam"], f["AwayTeam"]
        hay_mercado = pd.notna(f.get("ensamble_mercado_H"))
        base = "ensamble_mercado" if hay_mercado else "ensamble"
        p1x2 = f[[f"{base}_H", f"{base}_D", f"{base}_A"]].to_numpy(float)
        lam0, mu0, rho = _dc_lambdas(hist, f["Div"], L, V, f["Date"])
        partido = f"{L}-{V}"
        cq = cuotas_casa[cuotas_casa["Partido"] == partido]
        # 1X2 del mejor modelo + total de goles: cuotas de Más/Menos si las hay, si no
        # Poisson con xG, y si tampoco, Dixon-Coles (orden según experimentos_xg.py)
        total, fuente_total = gx.total_goles(f, cq, lam0 + mu0, modelo_xg)
        lam, mu = mc.lambdas_desde_1x2(p1x2[0], p1x2[2], total, rho)
        # Bajas: con cuotas, el mercado ya las descuenta en el 1X2, así que solo se ajustan los goles
        # esperados a medias; sin cuotas se aplica el ajuste completo.
        lam_b, mu_b, il, iv = bj.ajustar_goles(lam, mu, L, V, bajas)
        peso = 0.5 if hay_mercado else 1.0
        lam, mu = lam + peso * (lam_b - lam), mu + peso * (mu_b - mu)
        gl, gv = mc.simular(lam, mu, rho, N_SIM)
        vmax = mc.ventajas(gl, gv)

        # Frecuencias históricas: últimos 20 partidos del equipo en la misma condición
        como = "visitante" if V == equipo else "local"
        prev = _ultimos(hist, V if como == "visitante" else L, como)
        # (las etiquetas L/V solo nombran al local y al visitante; el rival real varía en cada partido)
        frec = {(m, a): p for m, a, p, *_ in mc.mercados(prev["FTHG"].to_numpy(int), prev["FTAG"].to_numpy(int), L, V)}
        ctx = _contexto(hist, raw, f, equipo, bajas)
        filas = []
        for mer, ap, pg, pp, pm in mc.mercados(gl, gv, L, V, vmax):
            fr = frec.get((mer, ap), np.nan)
            mer_cuota = "1X2" if mer == mc.GARANTIA else mer  # misma cuota que el 1X2 normal
            q = cq[(cq["Mercado"] == mer_cuota) & (cq["Apuesta"] == ap)]["Cuota"]
            cuota = float(q.iloc[0]) if len(q) else np.nan
            ev = mc.valor_esperado(pg, pp, pm, cuota) if not np.isnan(cuota) else np.nan
            filas.append({"Partido": partido, "Fecha": f["Date"].date(), "Mercado": mer, "Apuesta": ap,
                          "Prob_modelo_%": round(100 * pg, 1), "Prob_devolucion_%": round(100 * pp, 1) if pp else 0.0,
                          "Frecuencia_historica_%": round(100 * fr, 0) if not np.isnan(fr) else np.nan,
                          "Cuota_justa": round(mc.cuota_justa(pg, pp, pm), 2),
                          f"Cuota_{casa}": cuota,
                          f"Prob_implicita_{casa}_%": round(100 / cuota, 1) if not np.isnan(cuota) else np.nan,
                          "EV_%": round(100 * ev, 1) if not np.isnan(ev) else np.nan,
                          "Justificacion": _justificar(mer, ap, pg, fr, ev, ctx, L, V, lam, mu)})
        t = pd.DataFrame(filas)
        t = t[(t["Prob_modelo_%"] >= 1) & (t["Prob_modelo_%"] <= 99)]  # quita apuestas imposibles o seguras
        tablas.append(t)
        top = mc.marcadores_top(gl, gv)
        d = gl - gv
        resumen.append({"Partido": partido, "Fecha": f["Date"].date(), "Modelo_1X2": base,
                        "P(1)_modelo_sin_bajas%": round(100 * p1x2[0], 1),
                        "P(1)%": round(100 * (d > 0).mean(), 1), "P(X)%": round(100 * (d == 0).mean(), 1),
                        "P(2)%": round(100 * (d < 0).mean(), 1),
                        "Goles_esperados": f"{lam:.2f} - {mu:.2f}", "Fuente_total_goles": fuente_total, "Impacto_bajas": f"{L} {il:.1f} / {V} {iv:.1f}",
                        "Marcadores_mas_probables": ", ".join(f"{s} ({100 * p:.1f}%)" for s, p in top[:5])})
    return pd.concat(tablas, ignore_index=True), pd.DataFrame(resumen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--equipo", default="Barcelona")
    p.add_argument("--partidos", required=True)
    p.add_argument("--cuotas", default=os.path.join(RAIZ, "data", "cuotas_winamax.csv"))
    a = p.parse_args()
    tabla, resumen = analizar(a.equipo, pd.read_csv(a.partidos), pd.read_csv(a.cuotas))
    base = os.path.join(SALIDA, f"analisis_{a.equipo.lower()}")
    tabla.to_csv(base + "_mercados.csv", index=False)
    resumen.to_csv(base + "_resumen.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 60):
        print(resumen.to_string(index=False))
        print(tabla.drop(columns="Justificacion").to_string(index=False))
    print(f"\nGuardado en {base}_mercados.csv y {base}_resumen.csv")


if __name__ == "__main__":
    main()
