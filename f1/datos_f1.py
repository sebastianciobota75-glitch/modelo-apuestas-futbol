"""Carga y une los datos de F1 en dos tablas:

carreras()  -> una fila por GP: circuito, vueltas, safety cars, VSC, banderas rojas,
               abandonos, ganador, poleman, paradas medias...
pilotos()   -> una fila por piloto y GP: parrilla, clasificación, posición final,
               victoria, podio, abandono, paradas.
"""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent / "data" / "f1"
F1DB = BASE / "f1db"
RD = BASE / "racedata"


def _f1db(nombre):
    return pd.read_csv(F1DB / f"f1db-{nombre}.csv", low_memory=False)


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=1)
def carreras():
    r = _f1db("races")
    gp = _f1db("grands-prix")[["id", "fullName", "name"]].rename(columns={"id": "grandPrixId"})
    r = r.merge(gp, on="grandPrixId", how="left")
    r = r.rename(columns={"id": "raceId"})
    r["date"] = pd.to_datetime(r["date"])
    r["clave"] = (r["year"].astype(str) + " " + r["fullName"]).map(_norm)
    r["sprint"] = r["sprintRaceDate"].notna()
    cols = ["raceId", "year", "round", "date", "grandPrixId", "fullName", "circuitId",
            "circuitType", "laps", "sprint", "clave"]
    r = r[cols].copy()

    # --- safety cars, VSC y banderas rojas (TracingInsights) ---
    sc = pd.read_csv(RD / "safety_cars.csv")
    vsc = pd.read_csv(RD / "virtual_safety_cars.csv")
    rf = pd.read_csv(RD / "red_flags.csv")
    renombra = {"mexico city grand prix": "mexican grand prix",
                "2022 brazilian grand prix": "2022 sao paulo grand prix"}
    for df in (sc, vsc, rf):
        df["clave"] = df["Race"].map(_norm)
        for a, b in renombra.items():
            df["clave"] = df["clave"].str.replace(a, b, regex=False)
    # alias para nombres que no casan (p. ej. "Bahrain Grand Prix in Malaysia")
    claves = set(r["clave"])
    alias = {}
    for k in set(sc.clave) | set(vsc.clave) | set(rf.clave):
        if k in claves:
            continue
        year = k[:4]
        cand = [c for c in claves if c.startswith(year) and c[5:] in k]
        cand = sorted(cand, key=len, reverse=True)
        if cand:
            alias[k] = cand[0]
    for df in (sc, vsc, rf):
        df["clave"] = df["clave"].replace(alias)

    def agg(df, nombre, vueltas=None):
        g = df.groupby("clave")
        out = g.size().rename(f"n_{nombre}").to_frame()
        if vueltas:
            out[f"vueltas_{nombre}"] = g[vueltas].sum()
        return out

    sc["FullLaps"] = pd.to_numeric(sc["FullLaps"], errors="coerce")
    sc["Deployed"] = pd.to_numeric(sc["Deployed"], errors="coerce")
    vsc["FullLaps"] = pd.to_numeric(vsc["FullLaps"], errors="coerce")
    r = r.merge(agg(sc, "sc", "FullLaps"), left_on="clave", right_index=True, how="left")
    r = r.merge(sc[sc["Deployed"] <= 1].groupby("clave").size().rename("sc_vuelta1"),
                left_on="clave", right_index=True, how="left")
    r = r.merge(agg(vsc, "vsc", "FullLaps"), left_on="clave", right_index=True, how="left")
    r = r.merge(agg(rf, "roja"), left_on="clave", right_index=True, how="left")
    for c in ["n_sc", "vueltas_sc", "sc_vuelta1", "n_vsc", "vueltas_vsc", "n_roja"]:
        r[c] = r[c].fillna(0).astype(int)
    r["hay_sc"] = (r["n_sc"] > 0).astype(int)
    r["hay_vsc"] = (r["n_vsc"] > 0).astype(int)
    r["hay_roja"] = (r["n_roja"] > 0).astype(int)
    r["hay_sc_o_vsc"] = ((r["n_sc"] + r["n_vsc"]) > 0).astype(int)

    # --- resumen de la carrera a partir de los resultados ---
    p = pilotos(solo_disputadas=False)
    g = p.groupby("raceId")
    gan = p[p["pos"] == 1].drop_duplicates("raceId").set_index("raceId")
    res = pd.DataFrame({
        "salen": g.size(),
        "abandonos": g["dnf"].sum(),
        "paradas_medias": g["paradas"].mean(),
    })
    res["ganador"] = gan["driverId"]
    res["equipo_ganador"] = gan["constructorId"]
    res["parrilla_ganador"] = gan["grid"]
    res["paradas_ganador"] = gan["paradas"]
    r = r.merge(res, left_on="raceId", right_index=True, how="left")
    r["disputada"] = r["ganador"].notna()
    # el ganador sale de la pole (grid==1)
    r["gana_poleman"] = (r["parrilla_ganador"] == 1).astype(float).where(r["disputada"])
    return r.drop(columns="clave")


@lru_cache(maxsize=2)
def pilotos(solo_disputadas=True):
    rr = _f1db("races-race-results")
    q = _f1db("races-qualifying-results")[["raceId", "driverId", "positionNumber"]].rename(
        columns={"positionNumber": "quali"})
    q = q.drop_duplicates(["raceId", "driverId"])
    d = rr[["raceId", "year", "round", "driverId", "constructorId", "positionNumber", "positionText",
            "gridPositionNumber", "pitStops", "points", "laps", "reasonRetired", "fastestLap"]].copy()
    d = d.rename(columns={"positionNumber": "pos", "gridPositionNumber": "grid", "pitStops": "paradas"})
    d = d[~d["positionText"].isin(["DNQ", "DNPQ", "DNS", "EX"])]
    d = d.merge(q, on=["raceId", "driverId"], how="left")
    # quali ausente (p. ej. sale desde el pit lane sin tiempo): usar la parrilla
    d["quali"] = d["quali"].fillna(d["grid"])
    d["grid"] = d["grid"].fillna(d["quali"])
    d["dnf"] = d["pos"].isna().astype(int)
    d["victoria"] = (d["pos"] == 1).astype(int)
    d["podio"] = (d["pos"] <= 3).astype(int)
    d["top6"] = (d["pos"] <= 6).astype(int)
    d["puntos_top10"] = (d["pos"] <= 10).astype(int)
    d["pole"] = (d["quali"] == 1).astype(int)
    d = d.drop_duplicates(["raceId", "driverId"])
    if solo_disputadas:
        d = d[d.groupby("raceId")["pos"].transform("min") == 1]
    r = _f1db("races")[["id", "date", "circuitId", "grandPrixId"]].rename(columns={"id": "raceId"})
    r["date"] = pd.to_datetime(r["date"])
    d = d.merge(r, on="raceId", how="left")
    return d.sort_values(["date", "raceId", "pos"]).reset_index(drop=True)


def nombres_pilotos():
    dr = _f1db("drivers")
    return dict(zip(dr["id"], dr["name"]))


def nombres_equipos():
    c = _f1db("constructors")
    return dict(zip(c["id"], c["name"]))
