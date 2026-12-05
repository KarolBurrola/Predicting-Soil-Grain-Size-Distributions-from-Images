"""Métrica de la competencia y ajuste de curvas.

EMD con peso logarítmico (Wasserstein-1):
    EMD = suma_i |F_i - F_hat_i| * (log10(x_{i+1}) - log10(x_i)),  i = 0..9
Es el área entre la curva real y la predicha con el eje x en escala log.
0 es perfecto y 500 es lo peor posible.
"""

import numpy as np

sizes_mm = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200])
pesos = np.diff(np.log10(sizes_mm))  # ancho de cada intervalo en escala log (≈ 0.5)


def emd_por_muestra(y_real, y_pred):
    """EMD de cada muestra (una por renglón)."""
    y_real = np.atleast_2d(y_real).astype(float)
    y_pred = np.atleast_2d(y_pred).astype(float)
    errores = np.abs(y_real - y_pred)[:, :-1]  # la columna de 200 mm siempre es 100
    return (errores * pesos).sum(axis=1)


def emd(y_real, y_pred):
    """EMD promedio: el número que reporta Kaggle."""
    return emd_por_muestra(y_real, y_pred).mean()


def ajustar_curva(curvas):
    """Deja la curva válida para Kaggle: entre 0 y 100, sin bajar y terminando en 100."""
    curvas = np.clip(np.atleast_2d(curvas).astype(float), 0, 100)
    curvas = np.maximum.accumulate(curvas, axis=1)
    curvas[:, -1] = 100.0
    return curvas
