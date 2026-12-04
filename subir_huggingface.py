"""Sube el modelo entrenado y los datos a repositorios PRIVADOS de Hugging Face.

Requisitos:
    pip install huggingface_hub
    Crea un token con permiso "Write" en https://huggingface.co/settings/tokens
    y guárdalo en la variable de entorno HF_TOKEN (o haz `huggingface-cli login`).

Uso:
    python subir_huggingface.py                    # usuario por defecto: sebasca
    python subir_huggingface.py --usuario otro --nombre mi-modelo
"""
import argparse
import os

from huggingface_hub import HfApi

RAIZ = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--usuario", default="sebasca")
    p.add_argument("--nombre", default="modelo-apuestas-futbol")
    a = p.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    print("Conectado como", api.whoami()["name"])

    modelo = f"{a.usuario}/{a.nombre}"
    api.create_repo(modelo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=os.path.join(RAIZ, "resultados"), repo_id=modelo, repo_type="model",
                      allow_patterns=["modelo.joblib", "resumen.csv", "beneficio.png"])
    api.upload_folder(folder_path=RAIZ, repo_id=modelo, repo_type="model",
                      allow_patterns=["*.py", "README.md", "requirements.txt"])
    print("Modelo:", f"https://huggingface.co/{modelo}")

    datos = f"{a.usuario}/{a.nombre}-datos"
    api.create_repo(datos, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=os.path.join(RAIZ, "data", "raw"), path_in_repo="raw",
                      repo_id=datos, repo_type="dataset", allow_patterns=["*.csv"])
    api.upload_folder(folder_path=os.path.join(RAIZ, "resultados"), path_in_repo="backtest",
                      repo_id=datos, repo_type="dataset", allow_patterns=["predicciones.csv", "apuestas.csv"])
    print("Datos: ", f"https://huggingface.co/datasets/{datos}")


if __name__ == "__main__":
    main()
