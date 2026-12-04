"""Sistema de puntos (apuestas simuladas, sin dinero real).

Empieza con 100 puntos. Reglas de sebas (04/12/2026):
  - cada acierto tiene que dar MÁS de 2 puntos de beneficio;
  - cada fallo resta lo que darían 10 aciertos (fallo = -10 × beneficio de la apuesta).
Así, el valor esperado de una apuesta es G × (11·p − 10): solo compensa si la probabilidad
real de acertar supera 10/11 = 90,9 %. Se elige, entre las apuestas con p > 90,9 %, la de mayor
valor esperado; la cantidad apostada es 10 puntos o la necesaria para ganar 2,1 si la cuota es baja.
Si ninguna llega al 90,9 %, ese partido no se apuesta.
Todo queda en data/apuestas.db (SQLite).

Uso:
  python puntos.py elegir --partido Barcelona-Celta [--stake 10] [--ev-min 0]
  python puntos.py liquidar --partido Barcelona-Celta --goles 3-0 [--xg 2.1-0.6] [--notas "..."]
  python puntos.py estado
"""
import argparse
import os
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

import montecarlo as mc

RAIZ = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(RAIZ, "data", "apuestas.db")
MERCADOS = os.path.join(RAIZ, "resultados", "analisis_barcelona_mercados.csv")
RESUMEN = os.path.join(RAIZ, "resultados", "analisis_barcelona_resumen.csv")
SALDO_INICIAL = 100.0
GANANCIA_MIN, PENALIZACION, STAKE_BASE = 2.1, 10, 10.0


def conectar():
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS apuestas (
        id INTEGER PRIMARY KEY AUTOINCREMENT, registrada TEXT, partido TEXT, fecha_partido TEXT,
        mercado TEXT, apuesta TEXT, cuota REAL, prob_modelo REAL, ev REAL, stake REAL,
        estado TEXT DEFAULT 'pendiente', resultado TEXT, beneficio REAL, saldo_despues REAL,
        justificacion TEXT);
    CREATE TABLE IF NOT EXISTS analisis_fallos (
        id INTEGER PRIMARY KEY AUTOINCREMENT, apuesta_id INTEGER, partido TEXT, fecha TEXT,
        resultado TEXT, xg TEXT, goles_esperados_modelo TEXT, prob_modelo REAL,
        diagnostico TEXT, notas TEXT);
    """)
    return con


def saldo(con):
    r = con.execute("SELECT COALESCE(SUM(beneficio),0) FROM apuestas WHERE estado!='pendiente'").fetchone()[0]
    return SALDO_INICIAL + r


def kelly(p, cuota):
    b = cuota - 1
    return (b * p - (1 - p)) / b


def elegir(partido, mercados=MERCADOS, reemplazar=False):
    con = conectar()
    pend = con.execute("SELECT id FROM apuestas WHERE partido=? AND estado='pendiente'", (partido,)).fetchone()
    if pend and not reemplazar:
        print("Ya hay una apuesta pendiente para", partido)
        return None
    t = pd.read_csv(mercados)
    t = t[(t["Partido"] == partido)].dropna(subset=["EV_%"])
    cuota = [c for c in t.columns if c.startswith("Cuota_") and c != "Cuota_justa"][0]
    t = t[(t["Prob_devolucion_%"] == 0)]  # sin apuestas con devolución, para que Kelly sea exacto
    t = t.copy()
    t["stake"] = np.maximum(STAKE_BASE, GANANCIA_MIN / (t[cuota] - 1))
    t["G"] = t["stake"] * (t[cuota] - 1)
    p = t["Prob_modelo_%"] / 100
    t["ev_puntos"] = t["G"] * (p - PENALIZACION * (1 - p))
    cand = t[t["ev_puntos"] > 0]
    if cand.empty:
        print(f"Ninguna apuesta de {partido} supera el {100 * PENALIZACION / (PENALIZACION + 1):.1f} % "
              f"de probabilidad que exige la penalización: no se apuesta.")
        return None
    b = cand.sort_values("ev_puntos", ascending=False).iloc[0]
    if pend:
        con.execute("DELETE FROM apuestas WHERE id=?", pend)
    s = saldo(con)
    stake = round(float(b["stake"]), 1)
    con.execute("""INSERT INTO apuestas (registrada, partido, fecha_partido, mercado, apuesta, cuota, prob_modelo,
                   ev, stake, justificacion) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (datetime.now().isoformat(timespec="minutes"), partido, str(b["Fecha"]), b["Mercado"], b["Apuesta"],
                 float(b[cuota]), float(b["Prob_modelo_%"]), float(b["EV_%"]), stake, b["Justificacion"]))
    con.commit()
    print(f"APUESTA: {partido} · {b['Mercado']} · {b['Apuesta']} @ {b[cuota]} · {stake} puntos "
          f"(gana {b['G']:.2f}, si falla -{PENALIZACION * b['G']:.1f}; prob. {b['Prob_modelo_%']}%, "
          f"valor esperado {b['ev_puntos']:+.2f} puntos) · saldo {s:.2f}")
    return b


def liquidar(partido, goles, xg=None, notas="", ventaja=None):
    """ventaja: "L-V", máxima ventaja que llegó a tener cada equipo (para la Garantía 2 goles)."""
    con = conectar()
    fila = con.execute("SELECT id, mercado, apuesta, cuota, stake, prob_modelo FROM apuestas "
                       "WHERE partido=? AND estado='pendiente'", (partido,)).fetchone()
    if not fila:
        print("No hay apuesta pendiente para", partido)
        return
    aid, mer, ap, cuota, stake, prob = fila
    gl, gv = (int(x) for x in goles.split("-"))
    L, V = partido.split("-")
    vmax = None
    if ventaja:
        vl, vv = (int(x) for x in ventaja.split("-"))
        vmax = (np.array([vl]), np.array([vv]))
    elif mer == mc.GARANTIA:
        print("Aviso: apuesta con Garantía 2 goles sin --ventaja; se liquida solo con el resultado final.")
        vmax = (np.array([max(gl - gv, 0)]), np.array([max(gv - gl, 0)]))
    res = {(m, a): (g, p, h) for m, a, g, p, h in mc.mercados(np.array([gl]), np.array([gv]), L, V, vmax)}
    g, p, h = res[(mer, ap)]
    G = stake * (cuota - 1)
    if g:
        ben, estado = G, "ganada"
    elif p:
        ben, estado = 0.0, "nula"
    elif h:
        ben, estado = -PENALIZACION * G / 2, "media perdida"
    else:
        ben, estado = -PENALIZACION * G, "perdida"
    nuevo = saldo(con) + ben
    con.execute("UPDATE apuestas SET estado=?, resultado=?, beneficio=?, saldo_despues=? WHERE id=?",
                (estado, goles, ben, nuevo, aid))
    if estado in ("perdida", "media perdida"):
        ge = ""
        if os.path.exists(RESUMEN):
            r = pd.read_csv(RESUMEN)
            r = r[r["Partido"] == partido]
            ge = r["Goles_esperados"].iloc[0] if len(r) else ""
        diag = diagnosticar(mer, ap, gl, gv, ge, xg)
        con.execute("""INSERT INTO analisis_fallos (apuesta_id, partido, fecha, resultado, xg,
                       goles_esperados_modelo, prob_modelo, diagnostico, notas) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (aid, partido, datetime.now().date().isoformat(), goles, xg or "", ge, prob, diag, notas))
        print("Análisis guardado:", diag)
    con.commit()
    print(f"{partido} {goles}: apuesta {estado} ({ben:+.2f} puntos). Saldo: {nuevo:.2f}")


def diagnosticar(mer, ap, gl, gv, ge, xg):
    """Explica en una frase por qué falló la apuesta."""
    partes = []
    try:
        el, ev = (float(x) for x in ge.split(" - "))
        partes.append(f"el modelo esperaba {el:.1f}-{ev:.1f} y acabó {gl}-{gv}")
    except Exception:
        el = ev = None
    if xg:
        xl, xv = (float(x) for x in xg.split("-"))
        if (xl > xv) == (gl > gv) or abs(xl - xv) < 0.3:
            partes.append(f"el xG ({xl:.1f}-{xv:.1f}) cuadra con el resultado: el modelo sobrevaloró a un equipo")
        else:
            partes.append(f"el xG ({xl:.1f}-{xv:.1f}) no cuadra con el resultado: probablemente mala suerte/varianza")
    if el is not None and xg:
        if abs(xl - el) > 1 or abs(xv - ev) > 1:
            partes.append("las ocasiones reales se alejaron más de 1 gol de lo previsto: revisar bajas/alineación")
    return "; ".join(partes) or "sin datos suficientes"


def cancelar(partido):
    con = conectar()
    con.execute("DELETE FROM apuestas WHERE partido=? AND estado='pendiente'", (partido,))
    con.commit()
    print("Apuesta pendiente cancelada:", partido)


def estado():
    con = conectar()
    df = pd.read_sql("SELECT partido, fecha_partido, mercado, apuesta, cuota, stake, estado, resultado, "
                     "beneficio, saldo_despues FROM apuestas ORDER BY id", con)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.to_string(index=False) if len(df) else "Sin apuestas todavía.")
    print(f"\nSaldo: {saldo(con):.2f} puntos (inicial {SALDO_INICIAL:.0f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("elegir"); e.add_argument("--partido", required=True)
    e.add_argument("--mercados", default=MERCADOS); e.add_argument("--reemplazar", action="store_true")
    l = sub.add_parser("liquidar"); l.add_argument("--partido", required=True); l.add_argument("--goles", required=True)
    l.add_argument("--xg"); l.add_argument("--notas", default="")
    l.add_argument("--ventaja", help="máxima ventaja de local y visitante durante el partido, p. ej. 2-0")
    sub.add_parser("estado")
    c = sub.add_parser("cancelar"); c.add_argument("--partido", required=True)
    a = p.parse_args()
    if a.cmd == "elegir":
        elegir(a.partido, a.mercados, a.reemplazar)
    elif a.cmd == "liquidar":
        liquidar(a.partido, a.goles, a.xg, a.notas, a.ventaja)
    elif a.cmd == "cancelar":
        cancelar(a.partido)
    else:
        estado()
