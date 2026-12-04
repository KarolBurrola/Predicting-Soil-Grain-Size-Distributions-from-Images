from pathlib import Path
import sys
import zipfile

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "soil-grain-size-from-photos"
DATA_DIR = Path(__file__).resolve().parent / "raw"

def descarga_datos() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / f"{COMPETITION}.zip"

    try:
        api = KaggleApi()
        api.authenticate()
        print(f"Descargando '{COMPETITION}' en {DATA_DIR} ...")
        api.competition_download_files(COMPETITION, path=str(DATA_DIR), quiet=False)
    except Exception:
        print("Error al cargar los datos", file=sys.stderr)
        sys.exit(1)

    if zip_path.exists():
        print(f"Descomprimiendo {zip_path.name} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        zip_path.unlink()
        print("Descarga y extracción completadas.")
    else:
        print("Descarga completada.")


if __name__ == "__main__":
    descarga_datos()
