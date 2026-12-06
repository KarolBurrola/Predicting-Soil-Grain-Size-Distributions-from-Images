"""Modelos propios del proyecto."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone


class CurvaLogit(BaseEstimator, RegressorMixin):
    """Envuelve un regresor para que prediga la curva granulométrica en escala logit.

    La curva vale entre 0 y 100 y tiene forma de S. En lugar de predecir los
    porcentajes directamente, el modelo predice z = log(p / (1 - p)) y al final se
    regresa con p = 1 / (1 + e^(-z)). Así la predicción nunca sale de 0-100, aunque
    el modelo tenga que extrapolar (por ejemplo, con fotos de otra cámara).

    La última columna (200 mm) siempre vale 100, así que no se predice.
    """

    def __init__(self, modelo, minimo=0.005):
        self.modelo = modelo
        self.minimo = minimo  # 0 % y 100 % se recortan a 0.5 % y 99.5 % para que exista el logit

    def fit(self, X, y):
        p = np.clip(np.asarray(y)[:, :-1] / 100, self.minimo, 1 - self.minimo)
        self.modelo_ = clone(self.modelo).fit(X, np.log(p / (1 - p)))
        return self

    def predict(self, X):
        z = self.modelo_.predict(X)
        curva = 100 / (1 + np.exp(-z))
        return np.column_stack([curva, np.full(len(curva), 100.0)])
