"""Historial de cuotas: guarda cada foto de cuotas (Winamax y el resto) para saber,
con el tiempo, en qué mercados y ligas Winamax paga más de lo justo, y para
rellenar solo la cuota de cierre de cada selección del registro (CLV).

Base de datos: data/historial_cuotas.db (tabla `cuotas`, una fila por foto,
partido, casa, mercado, línea y lado).

Subcomandos:
  capturar   Pide cuotas a The Odds API (Resultado y goles; 2 créditos por liga),
             guarda el JSON en data/comparador/ y lo mete en el historial.
             Clave en ODDS_API_KEY o en ~/.config/apuestas/env (nunca en el código).
  importar   Mete en el historial JSON ya descargados (data/comparador/odds_api_*.json,
             sin gastar créditos) y las cuotas de Winamax.es apuntadas a mano o con
             escaner_winamax.js (data/cuotas_winamax.csv).
  cierres    Rellena `cuota_cierre` y `prob_mercado` (Pinnacle de cierre sin margen) de las
             selecciones de data/apuestas.db que sean Resultado (1X2) o Más/Menos goles.
  informe    Winamax frente a la cuota justa de Pinnacle en la última foto antes de cada partido:
             por mercado, liga y lado. Guarda resultados/historial/winamax_vs_justa.csv.

Uso:
  python historial_cuotas.py capturar --ligas SP1 E0     # 4 créditos
  python historial_cuotas.py importar
  python historial_cuotas.py cierres
  python historial_cuotas.py informe

Con 500 créditos al mes da para ~80 fotos de LaLiga + Premier (p. ej. mañana, 2 h antes
y 15 min antes de cada jornada). La foto de 15 min antes es la que vale como cierre.
"""
import argparse
import glob
import json
import os
import re
import sqlite3
import urllib.parse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from fuentes import ODDS_API_LIGAS, _get_json, _norm
from margen import potencia

RAIZ = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(RAIZ, "data", "historial_cuotas.db")
DB_REGISTRO = os.environ.get("APUESTAS_DB", os.path.join(RAIZ, "data", "apuestas.db"))
DIR_JSON = os.path.join(RAIZ, "data", "comparador")
DIR_SALIDA = os.path.join(RAIZ, "resultados", "historial")
WINAMAX_MANUAL = os.path.join(RAIZ, "data", "cuotas_winamax.csv")
CASAS = "pinnacle,winamax_fr,winamax_de,betfair_ex_eu,williamhill,unibet_fr,betclic_fr,marathonbet,onexbet,sport888"
ORDEN_WINAMAX = ["winamax_es", "winamax_fr", "winamax_de"]


def conectar():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS cuotas (
        ts TEXT, id_evento TEXT, div TEXT, inicio TEXT, local TEXT, visitante TEXT,
        casa TEXT, mercado TEXT, linea REAL, lado TEXT, cuota REAL,
        UNIQUE (ts, id_evento, casa, mercado, linea, lado))""")
    con.execute("CREATE INDEX IF NOT EXISTS i_ev ON cuotas (id_evento, casa, mercado)")
    return con


# ---------------------------------------------------------------- entrada
def _filas_odds_api(eventos, ts):
    filas = []
    for e in eventos:
        H, A = e["home_team"], e["away_team"]
        for bk in e.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk["key"] not in ("h2h", "totals"):
                    continue
                for o in mk.get("outcomes", []):
                    if mk["key"] == "h2h":
                        lado, linea = ("1" if o["name"] == H else "2" if o["name"] == A else "X"), -1.0
                    else:
                        lado, linea = ("mas" if o["name"] == "Over" else "menos"), float(o.get("point", 2.5))
                    filas.append((ts, e["id"], e.get("_div"), e["commence_time"], H, A, bk["key"],
                                  "1X2" if mk["key"] == "h2h" else "goles", linea, lado, float(o["price"])))
    return filas


def _ts_de_archivo(ruta):
    m = re.search(r"(\d{4}-\d{2}-\d{2})(?:_(\d{2})(\d{2}))?", os.path.basename(ruta))
    if m and m.group(2):
        return f"{m.group(1)}T{m.group(2)}:{m.group(3)}:00Z"
    return datetime.fromtimestamp(os.path.getmtime(ruta), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _guardar(filas):
    con = conectar()
    antes = con.execute("SELECT COUNT(*) FROM cuotas").fetchone()[0]
    con.executemany("INSERT OR IGNORE INTO cuotas VALUES (?,?,?,?,?,?,?,?,?,?,?)", filas)
    con.commit()
    return con.execute("SELECT COUNT(*) FROM cuotas").fetchone()[0] - antes


def _winamax_manual(ts, eventos_conocidos):
    """data/cuotas_winamax.csv (Partido,Mercado,Apuesta,Cuota) -> filas de 'winamax_es'."""
    if not os.path.exists(WINAMAX_MANUAL):
        return []
    t = pd.read_csv(WINAMAX_MANUAL)
    filas = []
    for partido, g in t.groupby("Partido"):
        loc, vis = [s.strip() for s in str(partido).split("-", 1)] if "-" in str(partido) else (partido, "")
        ev = _buscar_evento(loc, vis, eventos_conocidos)
        id_ev, div, inicio = (ev if ev else (f"manual:{partido}", None, None))
        for r in g.itertuples(index=False):
            mer, ap = str(r.Mercado), str(r.Apuesta)
            if mer == "1X2":
                lado = ap.split()[0]
                filas.append((ts, id_ev, div, inicio, loc, vis, "winamax_es", "1X2", -1.0, lado, float(r.Cuota)))
            elif mer == "Goles totales":
                m = re.match(r"(M\S+s|Menos) de ([\d.,]+)", ap)
                if m:
                    lado = "menos" if m.group(1).lower().startswith("menos") else "mas"
                    filas.append((ts, id_ev, div, inicio, loc, vis, "winamax_es", "goles",
                                  float(m.group(2).replace(",", ".")), lado, float(r.Cuota)))
    return filas


def _buscar_evento(loc, vis, eventos):
    """eventos: DataFrame id_evento, div, inicio, local, visitante. Empareja por nombre aproximado."""
    if eventos is None or not len(eventos):
        return None
    nl, nv = _norm(loc), _norm(vis)
    for r in eventos.itertuples(index=False):
        a, b = _norm(r.local), _norm(r.visitante)
        if (nl in a or a in nl or nl.split()[0] in a) and (nv in b or b in nv or nv.split()[0] in b):
            return r.id_evento, r.div, r.inicio
    return None


def _eventos():
    con = conectar()
    return pd.read_sql("SELECT DISTINCT id_evento, div, inicio, local, visitante FROM cuotas "
                       "WHERE id_evento NOT LIKE 'manual:%'", con)


def importar(archivos=None):
    archivos = archivos or sorted(glob.glob(os.path.join(DIR_JSON, "odds_api_*.json")))
    total = 0
    for ruta in archivos:
        eventos = json.load(open(ruta, encoding="utf-8"))
        eventos = [e for e in eventos if e.get("_div") != "NBA"]
        n = _guardar(_filas_odds_api(eventos, _ts_de_archivo(ruta)))
        print(f"  {os.path.basename(ruta)}: {n} cuotas nuevas")
        total += n
    if os.path.exists(WINAMAX_MANUAL):
        n = _guardar(_winamax_manual(_ts_de_archivo(WINAMAX_MANUAL), _eventos()))
        print(f"  cuotas_winamax.csv: {n} cuotas nuevas de Winamax.es")
        total += n
    print(f"Historial: {total} cuotas nuevas en {DB}")


def capturar(ligas):
    clave = os.environ.get("ODDS_API_KEY")
    if not clave:
        raise SystemExit("Falta ODDS_API_KEY (ponla en ~/.config/apuestas/env)")
    ts = datetime.now(timezone.utc)
    eventos = []
    for div in ligas:
        q = urllib.parse.urlencode({"apiKey": clave, "bookmakers": CASAS, "markets": "h2h,totals",
                                    "oddsFormat": "decimal", "dateFormat": "iso"})
        evs, cab = _get_json(f"https://api.the-odds-api.com/v4/sports/{ODDS_API_LIGAS[div]}/odds/?{q}")
        for e in evs:
            e["_div"] = div
        eventos += evs
        print(f"  {div}: {len(evs)} partidos · créditos restantes {cab.get('x-requests-remaining', '?')}")
    os.makedirs(DIR_JSON, exist_ok=True)
    ruta = os.path.join(DIR_JSON, f"odds_api_{ts:%Y-%m-%d_%H%M}.json")
    json.dump(eventos, open(ruta, "w", encoding="utf-8"))
    importar([ruta])


# ---------------------------------------------------------------- cierre y CLV
def tabla_cierre():
    """Última foto antes del inicio de cada partido, con la probabilidad justa de Pinnacle."""
    con = conectar()
    t = pd.read_sql("SELECT * FROM cuotas WHERE inicio IS NULL OR ts <= inicio", con)
    if not len(t):
        return t
    ult = t.groupby(["id_evento", "casa", "mercado", "linea"])["ts"].transform("max")
    t = t[t["ts"] == ult].copy()
    pin = t[t["casa"] == "pinnacle"]
    justas = []
    for (ev, mer, lin), g in pin.groupby(["id_evento", "mercado", "linea"]):
        lados = ["1", "X", "2"] if mer == "1X2" else ["mas", "menos"]
        c = g.set_index("lado")["cuota"].reindex(lados)
        if c.isna().any():
            continue
        p = potencia(c.to_numpy()[None, :])[0]
        for lado, pj in zip(lados, p):
            justas.append({"id_evento": ev, "mercado": mer, "linea": lin, "lado": lado, "prob_justa": pj})
    return t.merge(pd.DataFrame(justas), on=["id_evento", "mercado", "linea", "lado"], how="left")


def _seleccion_a_clave(sel, local, visit):
    """Texto de la selección -> (mercado, línea, lado) si es 1X2 o Más/Menos goles totales."""
    s = _norm(sel)
    if "+" in s or "crear apuesta" in s or " o empate" in s or "empate o " in s or "diferencia" in s:
        return None  # combinadas, doble oportunidad y hándicaps: la API no da esas cuotas
    m = (re.search(r"total de goles:? (mas|menos) de ([\d.,]+)", s)
         or re.search(r"^(mas|menos) de ([\d.,]+) goles?$", s))
    if m:
        return "goles", float(m.group(2).replace(",", ".")), m.group(1)
    if re.search(r"\bempate\b", s) and "no apuesta" not in s:
        return "1X2", -1.0, "X"
    nl, nv = _norm(local), _norm(visit)
    if re.search(r"\b(gana|victoria)\b", s) and "por" not in s and "doble" not in s:
        if nl and nl.split()[0] in s:
            return "1X2", -1.0, "1"
        if nv and nv.split()[0] in s:
            return "1X2", -1.0, "2"
    return None


def cierres():
    if not os.path.exists(DB_REGISTRO):
        raise SystemExit(f"No existe {DB_REGISTRO}")
    reg = sqlite3.connect(DB_REGISTRO)
    if not reg.execute("SELECT name FROM sqlite_master WHERE name='selecciones'").fetchone():
        raise SystemExit("data/apuestas.db no tiene tabla de selecciones (registro.py)")
    sel = pd.read_sql("SELECT id, partido, seleccion, cuota, cuota_cierre, prob_mercado FROM selecciones", reg)
    cierre = tabla_cierre()
    eventos = cierre[["id_evento", "div", "inicio", "local", "visitante"]].drop_duplicates("id_evento")
    hechas = 0
    for r in sel[sel["cuota_cierre"].isna()].itertuples(index=False):
        loc, vis = (str(r.partido).split("-", 1) + [""])[:2]
        ev = _buscar_evento(loc.strip(), vis.strip(), eventos)
        clave = _seleccion_a_clave(r.seleccion, loc, vis)
        if not ev or not clave:
            continue
        mer, lin, lado = clave
        c = cierre[(cierre["id_evento"] == ev[0]) & (cierre["mercado"] == mer) & (cierre["linea"] == lin)
                   & (cierre["lado"] == lado)]
        win = c[c["casa"].isin(ORDEN_WINAMAX)].sort_values("casa", key=lambda s: s.map(ORDEN_WINAMAX.index))
        pin = c[c["casa"] == "pinnacle"]
        if not len(win):
            continue
        cuota_c = float(win["cuota"].iloc[0])
        pj = float(pin["prob_justa"].iloc[0]) if len(pin) and pd.notna(pin["prob_justa"].iloc[0]) else None
        reg.execute("UPDATE selecciones SET cuota_cierre=? WHERE id=?", (cuota_c, r.id))
        if pj is not None and pd.isna(r.prob_mercado):
            reg.execute("UPDATE selecciones SET prob_mercado=? WHERE id=?", (round(100 * pj, 1), r.id))
        hechas += 1
        clv = r.cuota / cuota_c - 1
        print(f"  #{r.id} {r.partido} · {r.seleccion}: cogida a {r.cuota} · cierre Winamax {cuota_c}"
              f" ({clv:+.1%})" + (f" · justa Pinnacle {1 / pj:.2f}" if pj else ""))
    reg.commit()
    print(f"Cuotas de cierre rellenadas: {hechas}")


def informe():
    c = tabla_cierre()
    if not len(c):
        raise SystemExit("Historial vacío: ejecuta primero `importar` o `capturar`.")
    win = c[c["casa"].isin(ORDEN_WINAMAX) & c["prob_justa"].notna()].copy()
    win = win.sort_values("casa", key=lambda s: s.map(ORDEN_WINAMAX.index)).drop_duplicates(
        ["id_evento", "mercado", "linea", "lado"])
    win["cuota_justa"] = 1 / win["prob_justa"]
    win["valor_pct"] = 100 * (win["cuota"] * win["prob_justa"] - 1)
    win["paga_de_mas"] = win["valor_pct"] > 0
    os.makedirs(DIR_SALIDA, exist_ok=True)
    win.to_csv(os.path.join(DIR_SALIDA, "winamax_vs_justa.csv"), index=False)
    print(f"{win['id_evento'].nunique()} partidos, {len(win)} selecciones de Winamax con cuota justa de Pinnacle")
    for col in ("mercado", "div", "lado"):
        g = win.groupby(col).agg(selecciones=("valor_pct", "size"), valor_medio_pct=("valor_pct", "mean"),
                                 paga_de_mas_pct=("paga_de_mas", "mean"))
        g["paga_de_mas_pct"] *= 100
        print(f"\nPor {col}:\n" + g.round(2).to_string())
    top = win.sort_values("valor_pct", ascending=False).head(10)
    print("\nDonde más paga Winamax por encima de lo justo:")
    for r in top.itertuples(index=False):
        nombre = {"1": r.local, "2": r.visitante, "X": "Empate"}.get(r.lado, f"{r.lado.capitalize()} de {r.linea:g} goles")
        print(f"  {r.local} - {r.visitante} · {nombre}: Winamax {r.cuota:.2f} vs justa {r.cuota_justa:.2f}"
              f" ({r.valor_pct:+.1f} %)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capturar")
    c.add_argument("--ligas", nargs="+", default=["SP1"], choices=list(ODDS_API_LIGAS))
    i = sub.add_parser("importar")
    i.add_argument("archivos", nargs="*")
    sub.add_parser("cierres")
    sub.add_parser("informe")
    a = ap.parse_args()
    if a.cmd == "capturar":
        capturar(a.ligas)
    elif a.cmd == "importar":
        importar(a.archivos)
    elif a.cmd == "cierres":
        cierres()
    else:
        informe()


if __name__ == "__main__":
    main()
