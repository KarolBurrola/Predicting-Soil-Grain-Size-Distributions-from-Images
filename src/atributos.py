"""Atributos sencillos de textura de una foto.

Antes de medir, cada foto se reescala a la misma escala física (PPM_OBJETIVO px/mm)
usando su ppm_efectivo, como se concluyó en 01-exploracion.
"""

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

PPM_OBJETIVO = 4.6    # escala de casi todas las fotos de entrenamiento
LADO_RECORTE = 512    # recorte central de 512 x 512 px (≈ 11 cm de lado)
ESCALAS = [1, 2, 4, 8]  # en px; a 4.6 px/mm son ≈ 0.2, 0.4, 0.9 y 1.7 mm


def atributos_textura(path, ppm_efectivo):
    """Regresa un diccionario con 6 números que describen la textura de la foto."""
    # 1. Abrir en escala de grises y reescalar a PPM_OBJETIVO píxeles por mm
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        factor = PPM_OBJETIVO / ppm_efectivo
        img = img.resize((round(img.width * factor), round(img.height * factor)), Image.LANCZOS)
        gris = np.asarray(img, dtype=float) / 255

    # 2. Recorte central (los bordes suelen tener la charola o sombras)
    alto, ancho = gris.shape
    lado = min(LADO_RECORTE, alto, ancho)
    y0, x0 = (alto - lado) // 2, (ancho - lado) // 2
    gris = gris[y0:y0 + lado, x0:x0 + lado]

    # 3. Brillo, contraste y "cantidad de detalle" en cada escala.
    #    Granos grandes -> más detalle en las escalas grandes.
    atributos = {"brillo": gris.mean(), "contraste": gris.std()}
    for s in ESCALAS:
        detalle = ndimage.gaussian_filter(gris, s) - ndimage.gaussian_filter(gris, 2 * s)
        atributos[f"detalle_{s}px"] = np.abs(detalle).mean() / (gris.std() + 1e-6)
    return atributos
