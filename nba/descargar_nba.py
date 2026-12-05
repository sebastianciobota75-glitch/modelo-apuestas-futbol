"""Descarga resultados y cuotas históricas de la NBA (temporadas 2007/08 en adelante).

Fuente: la base OddsData.sqlite del proyecto público
github.com/kyleskom/NBA-Machine-Learning-Sports-Betting, que recoge de
SportsbookReview (SBR) para cada partido: fecha, local, visitante, moneyline
(cuota a ganador en formato americano), hándicap (spread), línea de puntos
totales (OU) y el resultado final.

La temporada 2026/27 sale del dataset público de Hugging Face minmaxxxer/nba-odds-2026-27
(resultados y cuotas de cierre de consenso sin margen, actualizado cada lunes).
Esa base se actualiza con retraso, así que los partidos posteriores (sin cuotas)
se completan con el marcador público de ESPN, día a día, hasta ayer. Sin esos
resultados el Elo y la forma de la temporada en curso estarían desfasados.

Uso:
    python nba/descargar_nba.py              # descarga y genera data/nba/partidos_nba.csv
    python nba/descargar_nba.py --sqlite ruta/OddsData.sqlite   # usar un archivo ya descargado
    python nba/descargar_nba.py --sin-espn   # no completar con ESPN

Columnas del CSV resultante:
    Season (p. ej. 2324), Date, HomeTeam, AwayTeam, HomePts, AwayPts,
    ML_Home, ML_Away (americanas), OddsH, OddsA (decimales), Spread (puntos que
    el mercado espera que gane el local; positivo = local favorito), OU (línea de total).
"""
import argparse
import datetime as dt
import json
import os
import re
import sqlite3
import tempfile
import urllib.request

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESTINO = os.path.join(RAIZ, "data", "nba", "partidos_nba.csv")
URL = ("https://raw.githubusercontent.com/kyleskom/NBA-Machine-Learning-Sports-Betting/"
       "master/Data/OddsData.sqlite")

# Algunos equipos cambiaron de nombre: se usa siempre el actual.
RENOMBRES = {
    "New Jersey Nets": "Brooklyn Nets",
    "Seattle SuperSonics": "Oklahoma City Thunder",
    "New Orleans Hornets": "New Orleans Pelicans",
    "New Orleans/Oklahoma City Hornets": "New Orleans Pelicans",
    "Charlotte Bobcats": "Charlotte Hornets",
    "LA Clippers": "Los Angeles Clippers",
}


def americana_a_decimal(ml):
    ml = pd.to_numeric(ml, errors="coerce").astype(float)
    return np.where(ml > 0, 1 + ml / 100, np.where(ml < 0, 1 + 100 / -ml, np.nan))


def _tablas_por_temporada(con):
    """Para cada temporada elige la tabla con fechas reales (las '_new' en las antiguas)."""
    tablas = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
    elegidas = {}
    for t in tablas:
        m = re.search(r"(\d{4})-(\d{2})", t)
        if not m:
            continue
        temporada = m.group(1)[2:] + m.group(2)
        d = pd.read_sql(f'select Date from "{t}" limit 5', con)
        fechas_ok = pd.to_datetime(d["Date"], format="%Y-%m-%d", errors="coerce").notna().all()
        if not fechas_ok:
            continue
        n = con.execute(f'select count(*) from "{t}"').fetchone()[0]
        if temporada not in elegidas or n > elegidas[temporada][1]:
            elegidas[temporada] = (t, n)
    return {k: v[0] for k, v in sorted(elegidas.items())}


def convertir(ruta_sqlite):
    con = sqlite3.connect(ruta_sqlite)
    partes = []
    for temporada, tabla in _tablas_por_temporada(con).items():
        d = pd.read_sql(f'select * from "{tabla}"', con)
        d["Season"] = temporada
        partes.append(d)
    df = pd.concat(partes, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    for c in ["Home", "Away"]:
        df[c] = df[c].replace(RENOMBRES)
    pts, mg = pd.to_numeric(df["Points"], errors="coerce"), pd.to_numeric(df["Win_Margin"], errors="coerce")
    out = pd.DataFrame({
        "Season": df["Season"], "Date": df["Date"], "HomeTeam": df["Home"], "AwayTeam": df["Away"],
        "HomePts": (pts + mg) / 2, "AwayPts": (pts - mg) / 2,
        "ML_Home": df["ML_Home"], "ML_Away": df["ML_Away"],
        "OddsH": americana_a_decimal(df["ML_Home"]), "OddsA": americana_a_decimal(df["ML_Away"]),
        "Spread": pd.to_numeric(df["Spread"], errors="coerce"), "OU": pd.to_numeric(df["OU"], errors="coerce"),
    })
    # Datos sucios: marcadores a 0, hándicaps o totales imposibles
    out.loc[(out["HomePts"] <= 0) | (out["AwayPts"] <= 0), ["HomePts", "AwayPts"]] = np.nan
    out.loc[out["Spread"].abs() > 30, "Spread"] = np.nan
    out.loc[(out["OU"] < 150) | (out["OU"] > 300), "OU"] = np.nan
    # Hasta 2021/22 el spread viene en valor absoluto (puntos del favorito); desde 2022/23 con signo.
    # Se reconstruye el signo con la moneyline: positivo = el local es favorito.
    fav_local = out["OddsH"] < out["OddsA"]
    signo = np.where(out["OddsH"].isna(), np.sign(out["Spread"]), np.where(fav_local, 1, -1))
    out["Spread"] = out["Spread"].abs() * signo
    # Cuotas imposibles (sin margen o con margen absurdo) se descartan, el partido se conserva
    sobre = 1 / out["OddsH"] + 1 / out["OddsA"]
    out.loc[(sobre < 1.0) | (sobre > 1.15), ["ML_Home", "ML_Away", "OddsH", "OddsA"]] = np.nan
    out = out.drop_duplicates(["Date", "HomeTeam", "AwayTeam"]).sort_values(["Date", "HomeTeam"])
    return out.reset_index(drop=True)


HF_TEMPORADA = ("https://huggingface.co/datasets/minmaxxxer/nba-odds-2026-27/resolve/main/nba_2026_27_odds.csv")
MARGEN_MEDIO = 1.039
COPIA_TEMPORADA = os.path.join(RAIZ, "data", "nba", "nba_2026_27_odds.csv")


def temporada_actual(ruta_o_url):
    """Temporada 2026/27 del dataset público de Hugging Face minmaxxxer/nba-odds-2026-27
    (se actualiza cada lunes): resultado y cuotas de cierre de consenso SIN margen,
    hándicap y total de cierre. Al no traer margen, las cuotas son las "justas"."""
    d = pd.read_csv(ruta_o_url)
    d = d[d["home_score"].notna()]
    out = pd.DataFrame({
        "Season": "2627", "Date": pd.to_datetime(d["date_et"]),
        "HomeTeam": d["home_team"].replace(RENOMBRES), "AwayTeam": d["away_team"].replace(RENOMBRES),
        "HomePts": d["home_score"].astype(float), "AwayPts": d["away_score"].astype(float),
        # Las cuotas de ese dataset son JUSTAS (sin margen). Para que el backtest no apueste a
        # cuotas imposibles se les añade el margen medio de la casa histórica (3,9 %).
        "OddsH": d["close_fair_home_odds"] / MARGEN_MEDIO, "OddsA": d["close_fair_away_odds"] / MARGEN_MEDIO,
        # allí -5.5 = local favorito por 5,5; aquí positivo = local favorito
        "Spread": -d["close_spread_home"], "OU": d["close_total"]})
    return out


ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={fecha}"


def resultados_espn(desde, hasta):
    """Marcadores de ESPN (temporada regular, play-in y playoffs) entre dos fechas, sin cuotas."""
    filas, dia = [], desde
    while dia <= hasta:
        try:
            req = urllib.request.Request(ESPN.format(fecha=dia.strftime("%Y%m%d")),
                                         headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                datos = json.load(r)
        except Exception as e:
            print("FALLO ESPN", dia, e)
            dia += dt.timedelta(days=1)
            continue
        for ev in datos.get("events", []):
            temporada = ev.get("season", {})
            if temporada.get("type") == 1 or not ev.get("status", {}).get("type", {}).get("completed"):
                continue  # pretemporada o no terminado
            eq = {c["homeAway"]: c for c in ev["competitions"][0]["competitors"]}
            if set(eq) != {"home", "away"}:
                continue
            anio = int(temporada.get("year", dia.year))
            filas.append({"Season": f"{(anio - 1) % 100:02d}{anio % 100:02d}", "Date": pd.Timestamp(dia),
                          "HomeTeam": eq["home"]["team"]["displayName"],
                          "AwayTeam": eq["away"]["team"]["displayName"],
                          "HomePts": float(eq["home"]["score"]), "AwayPts": float(eq["away"]["score"])})
        dia += dt.timedelta(days=1)
    out = pd.DataFrame(filas)
    if len(out):
        for c in ["HomeTeam", "AwayTeam"]:
            out[c] = out[c].replace(RENOMBRES)
        out = out[out["HomeTeam"] != out["AwayTeam"]]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sqlite", help="OddsData.sqlite ya descargado (si no, se descarga)")
    p.add_argument("--sin-espn", action="store_true", help="no completar resultados recientes con ESPN")
    a = p.parse_args()
    ruta = a.sqlite
    if not ruta:
        ruta = os.path.join(tempfile.mkdtemp(), "OddsData.sqlite")
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(ruta, "wb") as f:
            f.write(r.read())
    df = convertir(ruta)
    try:
        req = urllib.request.Request(HF_TEMPORADA, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            contenido = r.read()
        with open(COPIA_TEMPORADA, "wb") as f:
            f.write(contenido)
        actual = temporada_actual(COPIA_TEMPORADA)
        print(f"Temporada 2026/27 de Hugging Face: {len(actual)} partidos")
    except Exception as e:
        print("No pude descargar la temporada 2026/27 de Hugging Face, uso la copia local:", e)
        actual = temporada_actual(COPIA_TEMPORADA) if os.path.exists(COPIA_TEMPORADA) else pd.DataFrame()
    if len(actual):
        df = pd.concat([df, actual], ignore_index=True)
        df = df.drop_duplicates(["Date", "HomeTeam", "AwayTeam"], keep="last").sort_values(["Date", "HomeTeam"])
    if not a.sin_espn:
        desde = df["Date"].max().date() + dt.timedelta(days=1)
        hasta = dt.date.today() - dt.timedelta(days=1)
        if desde <= hasta:
            print(f"Completando resultados con ESPN del {desde} al {hasta}...")
            extra = resultados_espn(desde, hasta)
            if len(extra):
                df = pd.concat([df, extra], ignore_index=True)
                df = df.drop_duplicates(["Date", "HomeTeam", "AwayTeam"]).sort_values(["Date", "HomeTeam"])
    os.makedirs(os.path.dirname(DESTINO), exist_ok=True)
    df.to_csv(DESTINO, index=False, date_format="%Y-%m-%d")
    print(f"{len(df)} partidos, temporadas {df['Season'].min()}-{df['Season'].max()}, "
          f"hasta {df['Date'].max().date()} -> {DESTINO}")
    print(df.groupby("Season").agg(partidos=("Date", "size"), con_cuotas=("OddsH", "count")).T.to_string())


if __name__ == "__main__":
    main()
