"""Probabilidades y cuotas justas de un GP de F1 (o ranking de cara a 2027) para Winamax.

Uso:
  python f1/predecir_f1.py                                  # ranking "GP neutro" con la forma actual
  python f1/predecir_f1.py --gp australia                   # antes de la clasificación
  python f1/predecir_f1.py --gp australia --parrilla f1/entradas/parrilla.csv   # con la parrilla
  python f1/predecir_f1.py --gp australia --cuotas f1/entradas/cuotas_winamax.csv  # busca valor

--gp: id del GP (australia, china, japan, bahrain, saudi-arabia, miami, monaco, spain,
      canada, austria, great-britain, belgium, hungary, netherlands, italy, azerbaijan,
      singapore, united-states, mexico, sao-paulo, las-vegas, qatar, abu-dhabi...)
--parrilla: CSV con columnas piloto,equipo[,parrilla]. Sin parrilla usa el modelo previo a
      la clasificación. Si no se pasa, usa la alineación del último GP (cámbiala para 2027).
--cuotas: CSV piloto,mercado,cuota  (mercado: victoria, podio, top6, top10, pole, termina,
      abandono). Marca las apuestas con valor (EV > --umbral).

Salida: resultados/f1/prediccion_<gp>.csv, duelos_<gp>.csv, mercados_carrera_<gp>.csv
"""
import argparse
import pickle
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import datos_f1 as D
import estadisticas_f1 as E
import modelo_f1 as M

RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / "resultados" / "f1"


def _n(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return s.replace("-", " ").replace(".", "")


def resolver(valor, tabla_ids):
    """Acepta id de F1DB, nombre completo o apellido."""
    v = _n(valor)
    for i, nombre in tabla_ids.items():
        if v in (_n(i), _n(nombre)):
            return i
    cand = [i for i, nombre in tabla_ids.items() if _n(nombre).split()[-1] == v or _n(i).endswith(v)]
    if len(cand) >= 1:
        return cand[-1]
    raise SystemExit(f"No reconozco '{valor}'. Usa el id de F1DB (p. ej. max-verstappen).")


def cargar():
    f = OUT / "modelo_f1.pkl"
    if not f.exists():
        raise SystemExit("Falta el modelo: ejecuta antes  python f1/entrenar_y_backtest_f1.py")
    with open(f, "rb") as fh:
        return pickle.load(fh)


def alineacion(parrilla, nombres, equipos):
    if parrilla:
        t = pd.read_csv(parrilla)
        t["driverId"] = t["piloto"].map(lambda x: resolver(x, nombres))
        t["constructorId"] = t["equipo"].map(lambda x: resolver(x, equipos))
        if "parrilla" not in t:
            t["parrilla"] = np.nan
        return t[["driverId", "constructorId", "parrilla"]]
    p = D.pilotos()
    ult = p[p.raceId == p.raceId.max()]
    return ult[["driverId", "constructorId"]].assign(parrilla=np.nan).reset_index(drop=True)


def cuota(p):
    return np.where(p > 0.0005, 1 / np.clip(p, 1e-9, None), np.nan)


def calcular(gp=None, parrilla=None, sims=100_000):
    """Devuelve (probabilidades por piloto, duelos, mercados de carrera, etiqueta, con_parrilla, alineación, nombres)."""
    pk = cargar()
    modelo, est = pk["modelo"], pk["estado"]
    nombres, equipos = D.nombres_pilotos(), D.nombres_equipos()
    car = D.carreras()
    circuito, etiqueta = None, "neutro"
    if gp:
        g = car[car.grandPrixId == gp]
        if g.empty:
            raise SystemExit(f"GP desconocido: {gp}. Opciones: {sorted(car[car.year >= 2024].grandPrixId.unique())}")
        circuito, etiqueta = g.sort_values("date").circuitId.iloc[-1], gp

    al = alineacion(parrilla, nombres, equipos)
    con_parrilla = al["parrilla"].notna().all()
    n = len(al)
    feats = pd.DataFrame([est.features(r.driverId, r.constructorId, circuito,
                                       r.parrilla if con_parrilla else None, n) for r in al.itertuples()])
    pr, sim = modelo.predecir(feats, con_parrilla, sims, semilla=7)
    res = pd.DataFrame({
        "piloto": al.driverId.map(lambda d: nombres.get(d, d)),
        "equipo": al.constructorId.map(lambda e: equipos.get(e, e)),
        "parrilla": al.parrilla,
    })
    for c in ["victoria", "podio", "top6", "top10", "pole", "termina"]:
        res[f"p_{c}"] = (pr[c].to_numpy() * 100).round(1)
        res[f"cuota_{c}"] = cuota(pr[c].to_numpy()).round(2)
    res["p_abandono"] = (100 - res["p_termina"]).round(1)
    res["cuota_abandono"] = cuota(1 - pr["termina"].to_numpy()).round(2)
    res = res.sort_values("p_victoria", ascending=False)

    # duelos entre compañeros (Winamax: "duelo de pilotos"): gana quien acaba delante;
    # si abandona uno, gana el otro; si abandonan los dos, se cuenta como nulo
    filas = []
    for eq, idx in al.groupby("constructorId").groups.items():
        idx = list(idx)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                x, y = sim[:, idx[i]], sim[:, idx[j]]
                xa = np.where(x == 0, 99, x)
                ya = np.where(y == 0, 99, y)
                gana_a = (xa < ya).mean()
                nulo = ((x == 0) & (y == 0)).mean()
                pa = gana_a / (1 - nulo)
                filas.append({"equipo": equipos.get(eq, eq), "piloto_a": nombres.get(al.driverId[idx[i]]),
                              "piloto_b": nombres.get(al.driverId[idx[j]]), "p_a": round(pa * 100, 1),
                              "cuota_a": round(1 / pa, 2), "cuota_b": round(1 / (1 - pa), 2)})
    du = pd.DataFrame(filas)

    # mercados de carrera
    mc = []
    n_ab = (sim == 0).sum(1)
    for linea in (0.5, 1.5, 2.5, 3.5, 4.5):
        p = (n_ab > linea).mean()
        mc.append({"mercado": f"Abandonos: más de {linea}", "prob_pct": p * 100, "cuota_justa": 1 / p})
        mc.append({"mercado": f"Abandonos: menos de {linea}", "prob_pct": (1 - p) * 100, "cuota_justa": 1 / (1 - p)})
    if con_parrilla:
        i_pole = int(np.argmin(al.parrilla.to_numpy()))
        p = (sim[:, i_pole] == 1).mean()
        mc.append({"mercado": "Gana el poleman: Sí", "prob_pct": p * 100, "cuota_justa": 1 / p})
    if circuito:
        ci = E.circuitos(car, 2014).set_index("grandPrixId")
        if gp in ci.index:
            r = ci.loc[gp]
            for nombre, col in [("Safety car", "prob_sc"), ("Safety car o VSC", "prob_sc_o_vsc"),
                                ("Bandera roja", "prob_roja")]:
                p = r[col] / 100
                mc.append({"mercado": f"{nombre}: Sí", "prob_pct": p * 100, "cuota_justa": 1 / p})
                mc.append({"mercado": f"{nombre}: No", "prob_pct": (1 - p) * 100, "cuota_justa": 1 / (1 - p)})
    mc = pd.DataFrame(mc).round(2)

    return res, du, mc, etiqueta, con_parrilla, al, nombres


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gp", default=None)
    ap.add_argument("--parrilla", default=None)
    ap.add_argument("--cuotas", default=None)
    ap.add_argument("--umbral", type=float, default=0.05)
    ap.add_argument("--sims", type=int, default=100_000)
    a = ap.parse_args()

    res, du, mc, etiqueta, con_parrilla, al, nombres = calcular(a.gp, a.parrilla, a.sims)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"prediccion_{etiqueta}.csv", index=False)
    du.to_csv(OUT / f"duelos_{etiqueta}.csv", index=False)
    mc.to_csv(OUT / f"mercados_carrera_{etiqueta}.csv", index=False)

    pd.set_option("display.width", 250)
    modo = "con parrilla" if con_parrilla else "antes de la clasificación"
    print(f"\n=== {etiqueta} ({modo}) — probabilidad % y cuota justa ===")
    print(res[["piloto", "equipo", "parrilla", "p_victoria", "cuota_victoria", "p_podio", "cuota_podio",
               "p_top6", "p_top10", "p_pole", "cuota_pole", "p_abandono"]].to_string(index=False))
    print(f"\n=== Duelos de compañeros ===\n{du.to_string(index=False)}")
    print(f"\n=== Mercados de carrera ===\n{mc.to_string(index=False)}")

    if a.cuotas:
        cu = pd.read_csv(a.cuotas)
        cu["piloto_id"] = cu["piloto"].map(lambda x: resolver(x, nombres))
        idx = dict(zip(al.driverId, al.index))
        val = []
        for r in cu.itertuples():
            if r.piloto_id not in idx:
                continue
            p = res.loc[idx[r.piloto_id], f"p_{r.mercado}"] / 100
            ev = p * r.cuota - 1
            kelly = max(ev / (r.cuota - 1), 0) / 4
            val.append({"piloto": nombres.get(r.piloto_id), "mercado": r.mercado, "cuota_winamax": r.cuota,
                        "prob_modelo_pct": round(p * 100, 1), "cuota_justa": round(1 / p, 2) if p > 0 else np.nan,
                        "EV_pct": round(ev * 100, 1), "stake_kelly_1_4_pct": round(kelly * 100, 2),
                        "valor": "SÍ" if ev > a.umbral else ""})
        val = pd.DataFrame(val).sort_values("EV_pct", ascending=False)
        val.to_csv(OUT / f"valor_{etiqueta}.csv", index=False)
        print(f"\n=== Valor contra Winamax (EV > {a.umbral:.0%}) ===\n{val.to_string(index=False)}")


if __name__ == "__main__":
    main()
