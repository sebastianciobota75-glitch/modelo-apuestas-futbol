"""Registro de cuotas de F1 de Winamax: para saber si el modelo gana dinero de verdad.

Cada foto de cuotas se guarda con la probabilidad del modelo en ese momento. Cuando se corre
el GP se liquida con los datos de F1DB y el informe mide:
  - ROI de las apuestas con valor (EV > umbral) a stake fijo;
  - CLV: cuota apuntada frente a la última foto antes de la salida ("cierre");
  - Brier del modelo frente al de Winamax sin margen (¿sabe el modelo algo que la casa no?).
Revisión seria a partir de ~300 selecciones liquidadas; antes de eso todo es ruido.

Base de datos: data/f1/cuotas_f1.db (tabla `cuotas`, una fila por foto y selección).

Subcomandos:
  apuntar     Mete un CSV de cuotas (piloto,mercado,cuota[,linea]) de un GP o del campeonato.
              Fases: futuro (semanas antes), pre_quali (jueves/viernes), post_quali (sábado
              noche) y cierre (justo antes de la salida). Calcula la probabilidad del modelo.
  liquidar    Rellena el resultado de cada selección de los GPs ya disputados
              (antes: python f1/descargar_f1.py).
  informe     ROI, CLV y Brier por mercado y fase. Guarda resultados/f1/informe_cuotas.csv.
  campeonato  Probabilidades de campeón 2027 (simula la temporada) y, con --cuotas, valor.
  calendario  Calendario 2027 con las fechas en que toca apuntar.

Mercados: victoria, podio, top6, top10, pole, abandono, termina, duelo (piloto = "A vs B",
gana A), sc_si, sc_no, roja_si, roja_no, abandonos_mas / abandonos_menos (con --linea),
campeon.

Uso:
  python f1/cuotas_f1.py apuntar --gp bahrain --temporada 2027 --fase pre_quali --archivo cuotas.csv
  python f1/cuotas_f1.py apuntar --gp bahrain --temporada 2027 --fase post_quali --archivo cuotas.csv \
         --parrilla f1/entradas/parrilla.csv
  python f1/cuotas_f1.py liquidar
  python f1/cuotas_f1.py informe [--umbral 0.05]
  python f1/cuotas_f1.py campeonato [--alineacion f1/entradas/alineacion_2027.csv] [--cuotas campeon.csv]
"""
import argparse
import copy
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import datos_f1 as D
import predecir_f1 as P

RAIZ = Path(__file__).resolve().parent.parent
DB = RAIZ / "data" / "f1" / "cuotas_f1.db"
OUT = RAIZ / "resultados" / "f1"

# Calendario 2027 (formula1.com, anunciado en 2026). Fecha = domingo de carrera.
CALENDARIO_2027 = [
    (1, "bahrain", "2027-03-14", True), (2, "saudi-arabia", "2027-03-21", False),
    (3, "australia", "2027-04-04", True), (4, "japan", "2027-04-11", True),
    (5, "china", "2027-04-18", False), (6, "miami", "2027-05-02", False),
    (7, "canada", "2027-05-23", True), (8, "monaco", "2027-06-06", True),
    (9, "portugal", "2027-06-20", False), (10, "great-britain", "2027-07-04", True),
    (11, "austria", "2027-07-11", False), (12, "belgium", "2027-07-25", False),
    (13, "hungary", "2027-08-01", False), (14, "italy", "2027-09-05", True),
    (15, "spain", "2027-09-12", False), (16, "azerbaijan", "2027-09-26", False),
    (17, "turkey", "2027-10-03", False), (18, "singapore", "2027-10-10", False),
    (19, "united-states", "2027-10-24", False), (20, "mexico", "2027-10-31", False),
    (21, "sao-paulo", "2027-11-07", True), (22, "las-vegas", "2027-11-21", False),
    (23, "qatar", "2027-12-05", True), (24, "abu-dhabi", "2027-12-12", True),
]
PUNTOS = np.array([25, 18, 15, 12, 10, 8, 6, 4, 2, 1])


def conectar():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS cuotas (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, temporada INTEGER, gp TEXT, fase TEXT,
        mercado TEXT, seleccion TEXT, linea REAL, cuota REAL, casa TEXT,
        prob_modelo REAL, prob_mercado REAL, resultado TEXT)""")
    return con


# ---------------- probabilidad del modelo para cada selección ----------------

def _prob(fila, res, du, mc, nombres):
    m, sel = fila["mercado"], str(fila["seleccion"])
    if m in ("victoria", "podio", "top6", "top10", "pole", "termina", "abandono"):
        pid = P.resolver(sel, nombres)
        x = res[res.piloto == nombres.get(pid)]
        return float(x[f"p_{m}"].iloc[0]) / 100 if len(x) else np.nan
    if m == "duelo":
        a, b = [P.resolver(s, nombres) for s in sel.split(" vs ")]
        a, b = nombres.get(a), nombres.get(b)
        x = du[(du.piloto_a == a) & (du.piloto_b == b)]
        if len(x):
            return float(x.p_a.iloc[0]) / 100
        x = du[(du.piloto_a == b) & (du.piloto_b == a)]
        return 1 - float(x.p_a.iloc[0]) / 100 if len(x) else np.nan  # solo compañeros
    etiquetas = {"sc_si": "Safety car: Sí", "sc_no": "Safety car: No",
                 "roja_si": "Bandera roja: Sí", "roja_no": "Bandera roja: No"}
    if m in etiquetas:
        x = mc[mc.mercado == etiquetas[m]]
    elif m in ("abandonos_mas", "abandonos_menos"):
        lado = "más" if m == "abandonos_mas" else "menos"
        x = mc[mc.mercado == f"Abandonos: {lado} de {fila['linea']}"]
    else:
        return np.nan
    return float(x.prob_pct.iloc[0]) / 100 if len(x) else np.nan


def _sin_margen(df):
    """Probabilidad justa de Winamax (método potencia) cuando está el mercado completo."""
    out = pd.Series(np.nan, index=df.index)
    for (m, linea), g in df.groupby(["mercado", df["linea"].fillna(-1)]):
        objetivo = {"victoria": 1, "pole": 1, "campeon": 1, "podio": 3, "top6": 6, "top10": 10}.get(m)
        q = 1 / g["cuota"].to_numpy()
        if objetivo is None:
            # mercados de dos lados Sí/No: normalizar por pares
            continue
        if q.sum() < objetivo * 0.98:  # mercado incompleto: no se puede quitar el margen
            continue
        lo, hi = 0.5, 3.0
        for _ in range(60):
            k = (lo + hi) / 2
            if (q ** k).sum() > objetivo:
                lo = k
            else:
                hi = k
        out[g.index] = np.clip(q ** k, 0, 1)
    pares = {"sc_si": "sc_no", "roja_si": "roja_no", "abandonos_mas": "abandonos_menos"}
    for a, b in pares.items():
        for linea in df.loc[df.mercado == a, "linea"].fillna(-1).unique():
            ia = df[(df.mercado == a) & (df.linea.fillna(-1) == linea)].index
            ib = df[(df.mercado == b) & (df.linea.fillna(-1) == linea)].index
            if len(ia) and len(ib):
                qa, qb = 1 / df.loc[ia[0], "cuota"], 1 / df.loc[ib[0], "cuota"]
                out[ia[0]], out[ib[0]] = qa / (qa + qb), qb / (qa + qb)
    return out


def apuntar(a):
    cu = pd.read_csv(a.archivo)
    cu = cu.rename(columns={"piloto": "seleccion"})
    if "linea" not in cu:
        cu["linea"] = np.nan
    cu["mercado"] = cu["mercado"].str.strip().str.lower()
    if a.gp == "campeonato":
        probs = campeonato_probs(a.alineacion, a.sims)
        nombres = D.nombres_pilotos()
        cu["prob_modelo"] = [probs.get(nombres.get(P.resolver(s, nombres)), np.nan) for s in cu.seleccion]
    else:
        res, du, mc, *_ , nombres = P.calcular(a.gp, a.parrilla, a.sims)
        cu["prob_modelo"] = [_prob(f, res, du, mc, nombres) for _, f in cu.iterrows()]
    cu["prob_mercado"] = _sin_margen(cu)
    cu["ts"] = a.ts or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    cu["temporada"], cu["gp"], cu["fase"], cu["casa"] = a.temporada, a.gp, a.fase, a.casa
    cols = ["ts", "temporada", "gp", "fase", "mercado", "seleccion", "linea", "cuota", "casa",
            "prob_modelo", "prob_mercado"]
    with conectar() as con:
        cu[cols].to_sql("cuotas", con, if_exists="append", index=False)
    cu["EV_pct"] = ((cu.prob_modelo * cu.cuota - 1) * 100).round(1)
    cu["valor"] = np.where(cu.EV_pct > a.umbral * 100, "SÍ", "")
    print(f"Apuntadas {len(cu)} cuotas de {a.gp} {a.temporada} ({a.fase}).")
    print(cu[["mercado", "seleccion", "linea", "cuota", "prob_modelo", "prob_mercado", "EV_pct", "valor"]]
          .round(3).sort_values("EV_pct", ascending=False).to_string(index=False))


# ---------------- liquidación ----------------

def _resultado_gp(temporada, gp):
    c = D.carreras()
    r = c[(c.year == temporada) & (c.grandPrixId == gp) & c.disputada]
    if r.empty:
        return None
    r = r.iloc[0]
    p = D.pilotos()
    p = p[p.raceId == r.raceId]
    return r, p


def liquidar(_a):
    nombres = D.nombres_pilotos()
    with conectar() as con:
        pend = pd.read_sql("SELECT * FROM cuotas WHERE resultado IS NULL", con)
        hechos = 0
        for (temp, gp), g in pend.groupby(["temporada", "gp"]):
            if gp == "campeonato":
                st = D._f1db("seasons-driver-standings")
                st = st[(st.year == temp)]
                c = D.carreras()
                if c[(c.year == temp)].disputada.all() and len(st):
                    campeon = st.sort_values("positionNumber").driverId.iloc[0]
                    for _, f in g.iterrows():
                        ok = P.resolver(f.seleccion, nombres) == campeon
                        con.execute("UPDATE cuotas SET resultado=? WHERE id=?", ("ganada" if ok else "perdida", f.id))
                        hechos += 1
                continue
            rg = _resultado_gp(temp, gp)
            if rg is None:
                continue
            r, p = rg
            por_id = p.set_index("driverId")
            for _, f in g.iterrows():
                m = f.mercado
                res = None
                if m in ("victoria", "podio", "top6", "top10", "pole", "termina", "abandono"):
                    d = P.resolver(f.seleccion, nombres)
                    if d not in por_id.index:
                        res = "nula"  # no tomó la salida
                    else:
                        x = por_id.loc[d]
                        val = {"victoria": x.victoria, "podio": x.podio, "top6": x.top6, "top10": x.puntos_top10,
                               "pole": x.pole, "termina": 1 - x.dnf, "abandono": x.dnf}[m]
                        res = "ganada" if val else "perdida"
                elif m == "duelo":
                    a_, b_ = [P.resolver(s, nombres) for s in f.seleccion.split(" vs ")]
                    if a_ not in por_id.index or b_ not in por_id.index:
                        res = "nula"
                    else:
                        pa, pb = por_id.loc[a_].pos, por_id.loc[b_].pos
                        if pa != pa and pb != pb:
                            res = "nula"
                        else:
                            res = "ganada" if (pb != pb) or (pa == pa and pa < pb) else "perdida"
                elif m in ("sc_si", "sc_no", "roja_si", "roja_no"):
                    hay = r.hay_sc if m.startswith("sc") else r.hay_roja
                    res = "ganada" if bool(hay) == m.endswith("si") else "perdida"
                elif m in ("abandonos_mas", "abandonos_menos"):
                    mas = r.abandonos > f.linea
                    res = "ganada" if mas == (m == "abandonos_mas") else "perdida"
                if res:
                    con.execute("UPDATE cuotas SET resultado=? WHERE id=?", (res, int(f.id)))
                    hechos += 1
    print(f"Liquidadas {hechos} selecciones.")


# ---------------- informe ----------------

def informe(a):
    with conectar() as con:
        df = pd.read_sql("SELECT * FROM cuotas", con)
    if df.empty:
        print("Todavía no hay cuotas apuntadas.")
        return
    df["clave"] = df.temporada.astype(str) + "|" + df.gp + "|" + df.mercado + "|" + df.seleccion.astype(str) + "|" + df.linea.fillna(-1).astype(str)
    # cierre = última foto de esa selección (idealmente la fase 'cierre')
    ult = df.sort_values("ts").groupby("clave").cuota.last()
    df["cuota_cierre"] = df.clave.map(ult)
    df["CLV_pct"] = (df.cuota / df.cuota_cierre - 1) * 100
    df["EV"] = df.prob_modelo * df.cuota - 1
    liq = df[df.resultado.isin(["ganada", "perdida"])].copy()
    liq["y"] = (liq.resultado == "ganada").astype(int)
    liq["beneficio"] = np.where(liq.y == 1, liq.cuota - 1, -1.0)
    val = liq[liq.EV > a.umbral]

    filas = []
    for (m, fase), g in df.groupby(["mercado", "fase"]):
        l = liq[(liq.mercado == m) & (liq.fase == fase)]
        v = val[(val.mercado == m) & (val.fase == fase)]
        lm = l.dropna(subset=["prob_mercado"])
        filas.append({
            "mercado": m, "fase": fase, "cuotas_apuntadas": len(g), "liquidadas": len(l),
            "apuestas_valor": len(v), "ROI_valor_pct": v.beneficio.mean() * 100 if len(v) else np.nan,
            "CLV_medio_valor_pct": g[g.EV > a.umbral].CLV_pct.mean(),
            "Brier_modelo": ((lm.prob_modelo - lm.y) ** 2).mean() if len(lm) else np.nan,
            "Brier_winamax": ((lm.prob_mercado - lm.y) ** 2).mean() if len(lm) else np.nan,
        })
    t = pd.DataFrame(filas).round(3)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "informe_cuotas.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
    if len(val):
        print(f"\nTOTAL apuestas con valor: {len(val)}, ROI {val.beneficio.mean() * 100:.1f} %, "
              f"CLV medio {df[df.EV > a.umbral].CLV_pct.mean():.1f} %")
    print(f"Selecciones liquidadas: {len(liq)} (revisión seria a partir de ~300).")


# ---------------- campeonato ----------------

def campeonato_probs(alineacion=None, sims=20_000, semilla=3, sd_temporada=0.7):
    """Simula la temporada 2027 GP a GP con el modelo previo a la clasificación.

    sd_temporada: cuánto puede cambiar el nivel de cada coche respecto a 2026 (no se sabe en
    diciembre). Sin ese ruido el campeón saldría demasiado seguro.
    """
    pk = P.cargar()
    modelo, est = pk["modelo"], copy.deepcopy(pk["estado"])
    est.nueva_temporada(2027)  # la forma de 2026 se encoge hacia la media en pretemporada
    nombres, equipos = D.nombres_pilotos(), D.nombres_equipos()
    al = P.alineacion(alineacion, nombres, equipos)
    car = D.carreras()
    rng = np.random.default_rng(semilla)
    n = len(al)
    eq_codes = pd.factorize(al.constructorId)[0]
    shock_eq = rng.normal(0, sd_temporada, (sims, eq_codes.max() + 1))[:, eq_codes]
    shock_pil = rng.normal(0, sd_temporada / 2, (sims, n))
    pts = np.zeros((sims, n))
    for _, gp, _, _ in CALENDARIO_2027:
        g = car[car.grandPrixId == gp].sort_values("date")
        circ = g.circuitId.iloc[-1] if len(g) else None
        f = pd.DataFrame([est.features(r.driverId, r.constructorId, circ, None, n) for r in al.itertuples()])
        u = modelo.pre_win.utilidad(f) + shock_eq + shock_pil
        p_dnf = modelo.dnf.predict(f)
        dnf = rng.random((sims, n)) < p_dnf
        s = u + rng.gumbel(size=(sims, n))
        s[dnf] = -np.inf
        orden = np.argsort(-s, axis=1)[:, :10]
        filas = np.arange(sims)[:, None]
        ok = ~dnf[filas, orden]
        np.add.at(pts, (np.repeat(np.arange(sims), 10), orden.ravel()), (PUNTOS * ok).ravel())
    pts += rng.random(pts.shape) * 1e-3  # desempate
    campeon = pts.argmax(1)
    prob = np.bincount(campeon, minlength=n) / sims
    return {nombres.get(d, d): float(p) for d, p in zip(al.driverId, prob)}


def campeonato(a):
    probs = campeonato_probs(a.alineacion, a.sims)
    t = pd.DataFrame({"piloto": list(probs), "p_campeon_pct": np.array(list(probs.values())) * 100})
    t["cuota_justa"] = np.where(t.p_campeon_pct > 0, 100 / t.p_campeon_pct.clip(lower=1e-9), np.nan)
    t = t.sort_values("p_campeon_pct", ascending=False).round(2)
    if a.cuotas:
        cu = pd.read_csv(a.cuotas)
        nombres = D.nombres_pilotos()
        cu["piloto"] = [nombres.get(P.resolver(s, nombres)) for s in cu.piloto]
        t = t.merge(cu[["piloto", "cuota"]].rename(columns={"cuota": "cuota_winamax"}), on="piloto", how="left")
        t["EV_pct"] = (t.p_campeon_pct / 100 * t.cuota_winamax - 1) * 100
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "campeon_2027.csv", index=False)
    print(t.round(2).to_string(index=False))


def calendario(_a):
    filas = []
    for rnd, gp, fecha, sprint in CALENDARIO_2027:
        dom = pd.Timestamp(fecha)
        filas.append({"ronda": rnd, "gp": gp, "carrera": fecha, "sprint": "sí" if sprint else "",
                      "apuntar_pre_quali": (dom - pd.Timedelta(days=3)).date(),
                      "apuntar_post_quali": (dom - pd.Timedelta(days=1)).date(),
                      "apuntar_cierre": f"{fecha} (1 h antes)"})
    t = pd.DataFrame(filas)
    t.to_csv(RAIZ / "f1" / "entradas" / "calendario_2027.csv", index=False)
    print(t.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("apuntar")
    s.add_argument("--gp", required=True, help="id del GP (bahrain...) o 'campeonato'")
    s.add_argument("--temporada", type=int, default=2027)
    s.add_argument("--fase", default="pre_quali", choices=["futuro", "pre_quali", "post_quali", "cierre"])
    s.add_argument("--archivo", required=True)
    s.add_argument("--parrilla", default=None)
    s.add_argument("--alineacion", default=None)
    s.add_argument("--casa", default="winamax")
    s.add_argument("--ts", default=None, help="fecha y hora de la foto (UTC), si no es ahora")
    s.add_argument("--umbral", type=float, default=0.05)
    s.add_argument("--sims", type=int, default=50_000)
    s.set_defaults(f=apuntar)
    s = sub.add_parser("liquidar"); s.set_defaults(f=liquidar)
    s = sub.add_parser("informe"); s.add_argument("--umbral", type=float, default=0.05); s.set_defaults(f=informe)
    s = sub.add_parser("campeonato")
    s.add_argument("--alineacion", default=None)
    s.add_argument("--cuotas", default=None, help="CSV piloto,cuota del mercado de campeón")
    s.add_argument("--sims", type=int, default=20_000)
    s.set_defaults(f=campeonato)
    s = sub.add_parser("calendario"); s.set_defaults(f=calendario)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
