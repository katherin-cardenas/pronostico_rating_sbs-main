"""
Entrena un modelo XGBoost con rezagos temporales sobre el historial mensual
de calificaciones (data/processed/rating_mensual_promedio.csv) y genera
data/processed/proyeccion_xgb_septiembre.csv.
"""

import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

PATH_PROCESSED = os.path.join("data", "processed")
ARCHIVO_ENTRADA = os.path.join(PATH_PROCESSED, "rating_mensual_promedio.csv")
ARCHIVO_SALIDA = os.path.join(PATH_PROCESSED, "proyeccion_xgb_septiembre.csv")

ESCALA_ORDINAL = ["D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]
NUM_A_RATING = {i: cat for i, cat in enumerate(ESCALA_ORDINAL)}

MESES_ORDEN = {
    "ENERO": 0, "FEBRERO": 1, "MARZO": 2, "ABRIL": 3, "MAYO": 4, "JUNIO": 5,
    "JULIO": 6, "AGOSTO": 7, "SEPTIEMBRE": 8, "SETIEMBRE": 8, "OCTUBRE": 9,
    "NOVIEMBRE": 10, "DICIEMBRE": 11,
}

FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "diff_1",
    "media_movil_3",
    "n_agencias_prev",
    "n_periodos_previos",
]


def orden_periodo(periodo: str) -> tuple[int, int]:
    p = re.sub(r"\s+", " ", str(periodo).upper().strip())
    m = re.match(r"(\d{4})\s*-\s*([A-ZÁÉÍÓÚ]+)", p)
    if not m:
        return (0, 0)
    anio, mes_nombre = m.groups()
    return (int(anio), MESES_ORDEN.get(mes_nombre, 0))


def construir_dataset_entrenamiento(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["orden"] = df["periodo"].apply(orden_periodo)
    df = df.sort_values(["entidad_norm", "orden"]).reset_index(drop=True)

    g = df.groupby("entidad_norm")
    df["lag_1"] = g["calificacion_mes_num"].shift(1)
    df["lag_2"] = g["calificacion_mes_num"].shift(2)
    df["lag_3"] = g["calificacion_mes_num"].shift(3)
    df["diff_1"] = df["lag_1"] - df["lag_2"]
    df["media_movil_3"] = df[["lag_1", "lag_2", "lag_3"]].mean(axis=1)
    df["n_agencias_prev"] = g["n_agencias"].shift(1)
    df["n_periodos_previos"] = g.cumcount()

    # Solo filas con al menos un rezago previo sirven como objetivo de entrenamiento
    return df.dropna(subset=["lag_1"]).reset_index(drop=True)


def construir_features_prediccion(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["orden"] = df["periodo"].apply(orden_periodo)
    df = df.sort_values(["entidad_norm", "orden"])

    filas = []
    for entidad, grupo in df.groupby("entidad_norm"):
        vals = grupo["calificacion_mes_num"].tolist()
        lag_1 = vals[-1]
        lag_2 = vals[-2] if len(vals) >= 2 else np.nan
        lag_3 = vals[-3] if len(vals) >= 3 else np.nan
        diff_1 = lag_1 - lag_2 if not np.isnan(lag_2) else np.nan
        media_movil_3 = float(np.nanmean([lag_1, lag_2, lag_3]))

        filas.append(
            {
                "entidad": entidad,
                "Ultimo_Periodo_Real": grupo["periodo"].iloc[-1],
                "Ultima_Nota_Real_Letra": grupo["calificacion_mes_letra"].iloc[-1],
                "lag_1": lag_1,
                "lag_2": lag_2,
                "lag_3": lag_3,
                "diff_1": diff_1,
                "media_movil_3": media_movil_3,
                "n_agencias_prev": float(grupo["n_agencias"].iloc[-1]),
                "n_periodos_previos": len(grupo),
            }
        )

    return pd.DataFrame(filas)


def main():
    df_mensual = pd.read_csv(ARCHIVO_ENTRADA)
    df_train_all = construir_dataset_entrenamiento(df_mensual)

    # Validacion temporal usando el ultimo periodo disponible como corte
    ultimo_orden = df_train_all["orden"].max()
    train_mask = df_train_all["orden"] < ultimo_orden
    val_mask = df_train_all["orden"] == ultimo_orden

    params = {
        "n_estimators": 150,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }

    if val_mask.sum() > 0 and train_mask.sum() > 0:
        modelo_val = XGBRegressor(**params)
        modelo_val.fit(df_train_all.loc[train_mask, FEATURES], df_train_all.loc[train_mask, "calificacion_mes_num"])
        preds_val = np.clip(modelo_val.predict(df_train_all.loc[val_mask, FEATURES]), 0, len(ESCALA_ORDINAL) - 1)
        y_val = df_train_all.loc[val_mask, "calificacion_mes_num"]
        mae = mean_absolute_error(y_val, preds_val)
        rmse = root_mean_squared_error(y_val, preds_val)
        print(f"Validación temporal (corte {ultimo_orden}): MAE = {mae:.4f} | RMSE = {rmse:.4f}")

    # Entrenamiento final con todo el historico
    modelo_final = XGBRegressor(**params)
    modelo_final.fit(df_train_all[FEATURES], df_train_all["calificacion_mes_num"])

    df_pred = construir_features_prediccion(df_mensual)
    pred_continua = np.clip(modelo_final.predict(df_pred[FEATURES]), 0, len(ESCALA_ORDINAL) - 1)
    pred_entera = np.rint(pred_continua).astype(int)

    salida = pd.DataFrame(
        {
            "entidad": df_pred["entidad"],
            "Ultimo_Periodo_Real": df_pred["Ultimo_Periodo_Real"],
            "Ultima_Nota_Real_Letra": df_pred["Ultima_Nota_Real_Letra"],
            "Proyeccion_Septiembre_2026": [NUM_A_RATING[i] for i in pred_entera],
            "prediccion_num": np.round(pred_continua, 3),
        }
    )

    salida.to_csv(ARCHIVO_SALIDA, index=False, encoding="utf-8-sig")
    print(f"Guardado: {ARCHIVO_SALIDA} ({len(salida)} entidades)")
    print("\nMuestra de proyecciones:")
    print(salida.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
