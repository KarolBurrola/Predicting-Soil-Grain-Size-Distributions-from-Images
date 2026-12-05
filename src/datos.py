"""Carga de etiquetas y fotos.

Es la misma lógica de 01-exploracion.ipynb (sección 2), puesta en una función
para no copiarla en cada libreta.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

camera_map = {
    "Motorola_Edge": "Motorola Edge",
    "Motorola_Edge_60_fusion": "Motorola Edge 60 Fusion",
    "Samsung_A52": "Samsung A52",
    "iPhone14": "iPhone 14",
    "iPhone16": "iPhone 16",
    "iPhone_16": "iPhone 16",
}


def cargar_datos(data_dir):
    """Regresa train_labels, sample_sub y photos_df (una fila por foto)."""
    data_dir = Path(data_dir)
    train_labels = pd.read_csv(data_dir / "Training_labels_updated.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv")
    ppm_df = pd.read_csv(data_dir / "ppm_updated.csv")

    train_files = sorted(p for p in (data_dir / "Training-All_Photos_updated").rglob("*") if p.is_file())
    test_files = sorted(p for p in (data_dir / "Test_All_Photos").rglob("*") if p.is_file())

    registros = []
    for p in train_files:
        partes = p.stem.split("_")
        with Image.open(p) as img:
            w, h = img.size
        registros.append({
            "split": "train",
            "path": p,
            "phone": camera_map["_".join(partes[:-2])],
            "sample_id": partes[-2],
            "img_width": w,
            "img_height": h,
        })

    for p in test_files:
        for prefijo in ("iPhone_16_", "iPhone16_", "iPhone14_"):
            if p.stem.startswith(prefijo):
                cam = camera_map[prefijo[:-1]]
                sid = re.sub(r"\s*\(\d+\)$", "", p.stem[len(prefijo):])
                sid = sid.replace("ü", "ue").replace(",", "_")
                break
        with Image.open(p) as img:
            w, h = img.size
        registros.append({
            "split": "test",
            "path": p,
            "phone": cam,
            "sample_id": sid,
            "img_width": w,
            "img_height": h,
        })

    photos_df = pd.DataFrame(registros).merge(ppm_df, on="phone", how="left")
    photos_df["ppm_efectivo"] = photos_df["ppm"] * (
        np.maximum(photos_df["img_width"], photos_df["img_height"])
        / np.maximum(photos_df["width"], photos_df["height"])
    )
    return train_labels, sample_sub, photos_df
