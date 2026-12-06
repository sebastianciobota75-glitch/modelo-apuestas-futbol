"""Descarga el histórico de F1 (1950 → hoy) de dos fuentes públicas y gratuitas.

- F1DB (github.com/f1db/f1db): resultados, clasificación, parrilla, paradas en boxes,
  vuelta rápida... de todas las carreras desde 1950. Se actualiza tras cada GP.
- TracingInsights RaceData (github.com/TracingInsights/RaceData): safety cars,
  virtual safety cars y banderas rojas carrera a carrera.

Uso:  python f1/descargar_f1.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data" / "f1"
FUENTES = {
    "f1db": ("https://github.com/f1db/f1db/releases/latest/download/f1db-csv.zip", [
        "f1db-races.csv", "f1db-grands-prix.csv", "f1db-circuits.csv", "f1db-drivers.csv",
        "f1db-constructors.csv", "f1db-races-race-results.csv", "f1db-races-qualifying-results.csv",
        "f1db-races-starting-grid-positions.csv", "f1db-races-pit-stops.csv",
        "f1db-races-sprint-race-results.csv", "f1db-races-fastest-laps.csv",
        "f1db-seasons-driver-standings.csv",
    ]),
    "racedata": ("https://github.com/TracingInsights/RaceData/releases/latest/download/data.zip", [
        "safety_cars.csv", "virtual_safety_cars.csv", "red_flags.csv",
    ]),
}


def descargar(nombre, url, archivos):
    destino = BASE / nombre
    destino.mkdir(parents=True, exist_ok=True)
    print(f"Descargando {nombre} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "modelo-apuestas-f1"})
    with urllib.request.urlopen(req, timeout=180) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    por_nombre = {Path(n).name: n for n in z.namelist()}
    for a in archivos:
        if a not in por_nombre:
            print(f"  AVISO: {a} no está en el zip")
            continue
        (destino / a).write_bytes(z.read(por_nombre[a]))
        print(f"  {a}")


if __name__ == "__main__":
    for nombre, (url, archivos) in FUENTES.items():
        try:
            descargar(nombre, url, archivos)
        except Exception as e:  # noqa: BLE001
            print(f"ERROR descargando {nombre}: {e}", file=sys.stderr)
            sys.exit(1)
    print("Listo. Datos en", BASE)
