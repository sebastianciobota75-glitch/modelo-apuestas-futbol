"""Descarga resultados históricos y cuotas de football-data.co.uk.

Uso:
    python descargar_datos.py                       # ligas y temporadas por defecto
    python descargar_datos.py --ligas E0 SP1 --temporadas 2324 2425 2526 2627

Códigos de liga: E0 Premier, E1 Championship, SP1 LaLiga, SP2 Segunda,
D1 Bundesliga, I1 Serie A, F1 Ligue 1, N1 Eredivisie, P1 Portugal.
Temporadas: 4 dígitos, p. ej. 2425 = 2024/25.
"""
import argparse
import os
import urllib.request

LIGAS = ["E0", "SP1", "D1", "I1", "F1"]
TEMPORADAS = ["1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
URL = "https://www.football-data.co.uk/mmz4281/{temp}/{liga}.csv"
DESTINO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ligas", nargs="+", default=LIGAS)
    p.add_argument("--temporadas", nargs="+", default=TEMPORADAS)
    a = p.parse_args()
    os.makedirs(DESTINO, exist_ok=True)
    for t in a.temporadas:
        for l in a.ligas:
            ruta = os.path.join(DESTINO, f"{l}_{t}.csv")
            try:
                req = urllib.request.Request(URL.format(temp=t, liga=l), headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as r, open(ruta, "wb") as f:
                    f.write(r.read())
                print("OK  ", ruta)
            except Exception as e:  # temporada inexistente, sin conexión, etc.
                print("FALLO", l, t, e)


if __name__ == "__main__":
    main()
