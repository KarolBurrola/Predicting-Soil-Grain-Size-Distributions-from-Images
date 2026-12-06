"""Atributos de textura de una foto.

Antes de medir, cada foto se reescala a la misma escala física (PPM_OBJETIVO px/mm)
usando su ppm_efectivo, como se concluyó en 01-exploracion.
"""

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

PPM_OBJETIVO = 4.6      # escala de casi todas las fotos de entrenamiento
LADO_RECORTE = 512      # recorte central de 512 x 512 px (≈ 11 cm de lado)
ESCALAS = [1, 2, 4, 8]  # en px; a 4.6 px/mm son ≈ 0.2, 0.4, 0.9 y 1.7 mm


def atributos_textura(path, ppm_efectivo):
    """6 números de textura (línea base de la libreta 02): brillo, contraste y detalle en 4 escalas."""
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


def atributos_piramide(path, ppm_efectivo, n_niveles=6):
    """Fracciones de textura en n_niveles escalas (modelo final de las libretas 03 y 04).

    Regresa n_niveles números que suman 1: qué parte del detalle de la foto está en
    cada escala, de la más fina (dog_frac_0, ≈ 0.2 mm) a la más gruesa (≈ 7 mm).
    No dependen del brillo ni del contraste de la foto.
    """
    # 1. Abrir en escala de grises y reescalar a PPM_OBJETIVO píxeles por mm
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        factor = PPM_OBJETIVO / ppm_efectivo
        img = img.resize((round(img.width * factor), round(img.height * factor)), Image.LANCZOS)
        gris = np.asarray(img, dtype=np.float32) / 255.0

    # 2. Recorte central y normalización: media 0 y desviación 1 (quita brillo y contraste)
    alto, ancho = gris.shape
    lado = min(LADO_RECORTE, alto, ancho)
    y0, x0 = (alto - lado) // 2, (ancho - lado) // 2
    recorte = gris[y0:y0 + lado, x0:x0 + lado]
    norm = (recorte - recorte.mean()) / (recorte.std() + 1e-6)

    # 3. Pirámide: en cada nivel medimos el detalle que quita un desenfoque
    #    y luego reducimos la imagen a la mitad para pasar a la escala siguiente.
    nivel = norm
    energias = []
    for _ in range(n_niveles):
        suave = ndimage.gaussian_filter(nivel, sigma=1.4)
        energias.append(float(np.abs(nivel - suave).mean()))
        nivel = suave[::2, ::2]

    # 4. Pasar a fracciones que suman 1
    total = sum(energias) + 1e-8
    return {f"dog_frac_{k}": energias[k] / total for k in range(n_niveles)}
