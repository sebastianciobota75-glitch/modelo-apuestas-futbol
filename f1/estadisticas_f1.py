"""Estudio histórico de la F1 para apostar: circuitos, temporadas, pilotos, paradas y duelos.

Uso:  python f1/estadisticas_f1.py [--desde 2014] [--temporada 2026]
Salida en resultados/f1/:
  circuitos.csv          prob. de safety car, VSC, bandera roja, abandonos, paradas y
                         % de victorias desde la pole por GP (con cuota justa)
  temporadas.csv         lo mismo por año
  pilotos_<temporada>.csv  victorias, podios, poles, conversión pole→victoria, abandonos...
  pilotos_historico.csv  palmarés desde --desde
  duelos_<temporada>.csv duelos entre compañeros (clasificación y carrera)
  paradas_equipos_<temporada>.csv  tiempo medio en pit lane por equipo
  parrilla_historica.csv % de victoria / podio según la posición de salida
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import datos_f1 as D

OUT = Path(__file__).resolve().parent.parent / "resultados" / "f1"


def cuota(p):
    return np.where(p > 0, 1 / np.clip(p, 1e-9, None), np.nan).round(2)


def suaviza(exitos, n, p0, k=4):
    """Media bayesiana: con pocas ediciones tira hacia la media global."""
    return (exitos + k * p0) / (n + k)


def circuitos(c, desde):
    x = c[(c.year >= desde) & c.disputada].copy()
    glob = x[["hay_sc", "hay_vsc", "hay_sc_o_vsc", "hay_roja", "sc_vuelta1"]].mean()
    g = x.groupby("grandPrixId")
    t = pd.DataFrame({
        "gp": g["fullName"].last(),
        "ediciones": g.size(),
        "ultima": g["year"].max(),
        "sc_pct": g["hay_sc"].mean(),
        "vsc_pct": g["hay_vsc"].mean(),
        "sc_o_vsc_pct": g["hay_sc_o_vsc"].mean(),
        "roja_pct": g["hay_roja"].mean(),
        "sc_vuelta1_pct": g["sc_vuelta1"].apply(lambda s: (s > 0).mean()),
        "media_sc": g["n_sc"].mean(),
        "media_abandonos": g["abandonos"].mean(),
        "paradas_medias": g["paradas_medias"].mean(),
        "paradas_ganador": g["paradas_ganador"].mean(),
        "gana_poleman_pct": g["gana_poleman"].mean(),
        "gana_desde_top3_pct": g["parrilla_ganador"].apply(lambda s: (s <= 3).mean()),
        "parrilla_media_ganador": g["parrilla_ganador"].mean(),
    })
    n = t["ediciones"]
    t["prob_sc"] = suaviza(g["hay_sc"].sum(), n, glob.hay_sc)
    t["prob_sc_o_vsc"] = suaviza(g["hay_sc_o_vsc"].sum(), n, glob.hay_sc_o_vsc)
    t["prob_roja"] = suaviza(g["hay_roja"].sum(), n, glob.hay_roja)
    t["cuota_justa_sc_si"] = cuota(t["prob_sc"])
    t["cuota_justa_sc_no"] = cuota(1 - t["prob_sc"])
    t["cuota_justa_roja_si"] = cuota(t["prob_roja"])
    t["cuota_justa_roja_no"] = cuota(1 - t["prob_roja"])
    pct = [col for col in t.columns if col.endswith("_pct") or col.startswith("prob_")]
    t[pct] = (t[pct] * 100).round(1)
    t = t.round(2).sort_values("prob_sc", ascending=False)
    return t.reset_index()


def temporadas(c, desde):
    x = c[(c.year >= desde) & c.disputada]
    g = x.groupby("year")
    t = pd.DataFrame({
        "carreras": g.size(),
        "sc_pct": g["hay_sc"].mean() * 100,
        "vsc_pct": g["hay_vsc"].mean() * 100,
        "sc_o_vsc_pct": g["hay_sc_o_vsc"].mean() * 100,
        "roja_pct": g["hay_roja"].mean() * 100,
        "media_abandonos": g["abandonos"].mean(),
        "paradas_medias": g["paradas_medias"].mean(),
        "gana_poleman_pct": g["gana_poleman"].mean() * 100,
        "ganadores_distintos": g["ganador"].nunique(),
    })
    return t.round(2).reset_index()


def tabla_pilotos(p, nombres, equipos):
    g = p.groupby("driverId")
    t = pd.DataFrame({
        "equipo": g["constructorId"].last().map(equipos),
        "carreras": g.size(),
        "victorias": g["victoria"].sum(),
        "podios": g["podio"].sum(),
        "poles": g["pole"].sum(),
        "top10": g["puntos_top10"].sum(),
        "abandonos": g["dnf"].sum(),
        "media_parrilla": g["grid"].mean(),
        "media_final": g["pos"].mean(),
        "puntos": g["points"].sum(),
    })
    pole_win = p[p.pole == 1].groupby("driverId")["victoria"].mean()
    t["pole_a_victoria_pct"] = (pole_win * 100).reindex(t.index)
    for c in ["victorias", "podios", "poles", "top10", "abandonos"]:
        t[f"{c}_pct"] = t[c] / t["carreras"] * 100
    fin = p.dropna(subset=["pos", "grid"])
    t["posiciones_ganadas"] = (fin["grid"] - fin["pos"]).groupby(fin["driverId"]).mean()
    t.insert(0, "piloto", t.index.map(lambda d: nombres.get(d, d)))
    return t.round(2).sort_values(["victorias", "podios", "puntos"], ascending=False).reset_index()


def duelos(p, nombres, equipos):
    filas = []
    for (eq,), d in p.groupby(["constructorId"]):
        pil = d["driverId"].value_counts()
        pil = pil[pil >= 3].index.tolist()
        for i in range(len(pil)):
            for j in range(i + 1, len(pil)):
                a, b = pil[i], pil[j]
                w = d[d.driverId.isin([a, b])].pivot_table(index="raceId", columns="driverId",
                                                            values=["quali", "pos"], aggfunc="first")
                q = w["quali"].dropna()  # carreras que disputan los dos
                r = w["pos"].loc[q.index]
                ambos = r.dropna()
                # en carrera: si uno abandona, gana el que acaba; si abandonan los dos, nulo
                r_a = ((r[a] < r[b]) | (r[b].isna() & r[a].notna())).sum()
                r_b = ((r[b] < r[a]) | (r[a].isna() & r[b].notna())).sum()
                filas.append({
                    "equipo": equipos.get(eq, eq),
                    "piloto_a": nombres.get(a, a), "piloto_b": nombres.get(b, b),
                    "quali_a": int((q[a] < q[b]).sum()), "quali_b": int((q[b] < q[a]).sum()),
                    "carrera_a": int(r_a), "carrera_b": int(r_b),
                    "carreras_ambos_acaban": len(ambos),
                })
    t = pd.DataFrame(filas)
    if len(t):
        t = t[(t.quali_a + t.quali_b + t.carrera_a + t.carrera_b) > 0].reset_index(drop=True)
        t["prob_quali_a_pct"] = ((t.quali_a + 1) / (t.quali_a + t.quali_b + 2) * 100).round(1)
        t["prob_carrera_a_pct"] = ((t.carrera_a + 1) / (t.carrera_a + t.carrera_b + 2) * 100).round(1)
    return t


def paradas_equipos(temporada, equipos):
    ps = pd.read_csv(D.F1DB / "f1db-races-pit-stops.csv", low_memory=False)
    ps = ps[ps.year == temporada]
    ps["seg"] = ps["timeMillis"] / 1000
    # quitar paradas anómalas (banderas rojas, reparaciones, drive-through largos)
    ps = ps[ps.seg < 60]
    med = ps.groupby("raceId")["seg"].transform("median")
    ok = ps[ps.seg < 1.4 * med].copy()
    # el pit lane mide distinto en cada circuito: comparar contra la mediana de esa carrera
    ok["vs_mediana"] = ok["seg"] - ok.groupby("raceId")["seg"].transform("median")
    g = ok.groupby("constructorId")
    t = pd.DataFrame({"paradas": g.size(), "vs_mediana_carrera_s": g["vs_mediana"].mean(),
                      "pitlane_mediana_s": g["seg"].median(), "pitlane_mejor_s": g["seg"].min()})
    t["descartadas_lentas"] = ps.groupby("constructorId").size() - t["paradas"]
    t.insert(0, "equipo", t.index.map(lambda e: equipos.get(e, e)))
    return t.round(3).sort_values("vs_mediana_carrera_s").reset_index(drop=True)


def parrilla_historica(p, desde):
    x = p[(p.year >= desde) & p.grid.notna() & (p.grid >= 1)]
    g = x.groupby(x.grid.clip(upper=20).astype(int))
    t = pd.DataFrame({"salidas": g.size(), "victoria_pct": g["victoria"].mean() * 100,
                      "podio_pct": g["podio"].mean() * 100, "top6_pct": g["top6"].mean() * 100,
                      "top10_pct": g["puntos_top10"].mean() * 100, "abandono_pct": g["dnf"].mean() * 100})
    t.index.name = "parrilla"
    return t.round(1).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=2014, help="primer año del histórico (2014 = era híbrida)")
    ap.add_argument("--temporada", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c, p = D.carreras(), D.pilotos()
    temp = a.temporada or int(p.year.max())
    nombres, equipos = D.nombres_pilotos(), D.nombres_equipos()

    ci = circuitos(c, a.desde); ci.to_csv(OUT / "circuitos.csv", index=False)
    te = temporadas(c, 2000); te.to_csv(OUT / "temporadas.csv", index=False)
    pt = tabla_pilotos(p[p.year == temp], nombres, equipos); pt.to_csv(OUT / f"pilotos_{temp}.csv", index=False)
    ph = tabla_pilotos(p[p.year >= a.desde], nombres, equipos); ph.to_csv(OUT / "pilotos_historico.csv", index=False)
    du = duelos(p[p.year == temp], nombres, equipos); du.to_csv(OUT / f"duelos_{temp}.csv", index=False)
    pe = paradas_equipos(temp, equipos); pe.to_csv(OUT / f"paradas_equipos_{temp}.csv", index=False)
    pg = parrilla_historica(p, a.desde); pg.to_csv(OUT / "parrilla_historica.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\n=== Temporadas (desde 2000) ===\n{te.tail(13).to_string(index=False)}")
    print(f"\n=== Circuitos (desde {a.desde}) — más safety car ===")
    print(ci[["grandPrixId", "ediciones", "sc_pct", "sc_o_vsc_pct", "roja_pct", "media_abandonos",
              "paradas_ganador", "gana_poleman_pct", "prob_sc", "cuota_justa_sc_si"]].head(30).to_string(index=False))
    print(f"\n=== Pilotos {temp} ===")
    print(pt[["piloto", "equipo", "carreras", "victorias", "podios", "poles", "pole_a_victoria_pct",
              "abandonos", "media_parrilla", "media_final", "posiciones_ganadas"]].head(22).to_string(index=False))
    print(f"\n=== Duelos de compañeros {temp} ===\n{du.to_string(index=False)}")
    print(f"\n=== Pit lane por equipo {temp} ===\n{pe.to_string(index=False)}")
    print(f"\n=== Victoria/podio según parrilla (desde {a.desde}) ===\n{pg.head(12).to_string(index=False)}")


if __name__ == "__main__":
    main()
