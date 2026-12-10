
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from src.metrica import ajustar_curva, emd_por_muestra

SEMILLA = 42
RUTA_BITACORA = Path(__file__).resolve().parent.parent / "experimentos.csv"


def validar_modelo(fotos, train_labels, crear_modelo, feature_cols, agrupar=True,
                   phones_train=None, phones_val=None, agregacion="mean"):
    size_cols = [c for c in train_labels.columns if c != "sample_id"]
    datos = fotos.merge(train_labels, on="sample_id").reset_index(drop=True)
    X = datos[feature_cols].to_numpy()
    y = datos[size_cols].to_numpy()

    if agrupar:
        n_muestras = datos["sample_id"].nunique()
        pliegues = GroupKFold(n_splits=n_muestras).split(X, y, groups=datos["sample_id"])
    else:
        pliegues = KFold(n_splits=5, shuffle=True, random_state=SEMILLA).split(X)

    pred_fotos = pd.DataFrame(np.nan, index=datos.index, columns=size_cols)
    for idx_train, idx_val in pliegues:
        if phones_train is not None:
            idx_train = idx_train[datos.loc[idx_train, "phone"].isin(phones_train)]
        if phones_val is not None:
            idx_val = idx_val[datos.loc[idx_val, "phone"].isin(phones_val)]
        if len(idx_train) == 0 or len(idx_val) == 0:
            continue
        modelo = crear_modelo()
        modelo.fit(X[idx_train], y[idx_train])
        pred_fotos.loc[idx_val] = ajustar_curva(modelo.predict(X[idx_val]))


    pred_fotos["sample_id"] = datos["sample_id"]
    fotos_limpias = pred_fotos.dropna()
    if agregacion == "median":
        pred = fotos_limpias.groupby("sample_id")[size_cols].median()
    else:
        pred = fotos_limpias.groupby("sample_id")[size_cols].mean()
    pred[size_cols] = ajustar_curva(pred[size_cols].to_numpy())
    reales = train_labels.set_index("sample_id").loc[pred.index, size_cols]
    pred["emd"] = emd_por_muestra(reales.to_numpy(), pred[size_cols].to_numpy())
    return pred


def registrar_experimento(experimento, descripcion, validacion, errores, emd_publico=None, notas=""):
    fila = pd.DataFrame([{
        "fecha": date.today().isoformat(),
        "experimento": experimento,
        "descripcion": descripcion,
        "validacion": validacion,
        "emd_validacion": round(float(np.mean(errores)), 2),
        "emd_validacion_std": round(float(np.std(errores)), 2),
        "n_muestras": len(errores),
        "emd_publico": emd_publico,
        "notas": notas,
    }])
    if RUTA_BITACORA.exists() and RUTA_BITACORA.stat().st_size > 0:
        bitacora = pd.read_csv(RUTA_BITACORA)
        repetido = (bitacora["experimento"] == experimento) & (bitacora["validacion"] == validacion)
        if emd_publico is None and repetido.any():
            fila["emd_publico"] = bitacora.loc[repetido, "emd_publico"].iloc[0]
        bitacora = pd.concat([bitacora[~repetido], fila], ignore_index=True)
    else:
        bitacora = fila
    bitacora.to_csv(RUTA_BITACORA, index=False)
    return bitacora
