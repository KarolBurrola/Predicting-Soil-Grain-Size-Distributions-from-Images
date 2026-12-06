
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

PPM_OBJETIVO = 4.6
LADO_RECORTE = 512
ESCALAS = [1, 2, 4, 8]


def atributos_textura(path, ppm_efectivo):

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        factor = PPM_OBJETIVO / ppm_efectivo
        img = img.resize((round(img.width * factor), round(img.height * factor)), Image.LANCZOS)
        gris = np.asarray(img, dtype=float) / 255


    alto, ancho = gris.shape
    lado = min(LADO_RECORTE, alto, ancho)
    y0, x0 = (alto - lado) // 2, (ancho - lado) // 2
    gris = gris[y0:y0 + lado, x0:x0 + lado]



    atributos = {"brillo": gris.mean(), "contraste": gris.std()}
    for s in ESCALAS:
        detalle = ndimage.gaussian_filter(gris, s) - ndimage.gaussian_filter(gris, 2 * s)
        atributos[f"detalle_{s}px"] = np.abs(detalle).mean() / (gris.std() + 1e-6)
    return atributos


def atributos_piramide(path, ppm_efectivo, n_niveles=6):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        factor = PPM_OBJETIVO / ppm_efectivo
        img = img.resize((round(img.width * factor), round(img.height * factor)), Image.LANCZOS)
        gris = np.asarray(img, dtype=np.float32) / 255.0

    alto, ancho = gris.shape
    lado = min(LADO_RECORTE, alto, ancho)
    y0, x0 = (alto - lado) // 2, (ancho - lado) // 2
    recorte = gris[y0:y0 + lado, x0:x0 + lado]
    norm = (recorte - recorte.mean()) / (recorte.std() + 1e-6)

    nivel = norm
    energias = []
    for _ in range(n_niveles):
        suave = ndimage.gaussian_filter(nivel, sigma=1.4)
        energias.append(float(np.abs(nivel - suave).mean()))
        nivel = suave[::2, ::2]

    total = sum(energias) + 1e-8
    return {f"dog_frac_{k}": energias[k] / total for k in range(n_niveles)}
