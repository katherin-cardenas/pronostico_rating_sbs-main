"""
Calcula la calificación mensual promedio por entidad (consolidando agencias)
y la calificación histórica ponderada con EWMA a partir de data/processed/ratings_long.csv.

Salidas:
    - data/processed/rating_mensual_promedio.csv
    - data/processed/rating_historico_ewma.csv
"""

import os
import re

import numpy as np
import pandas as pd

PATH_PROCESSED = os.path.join("data", "processed")
ARCHIVO_ENTRADA = os.path.join(PATH_PROCESSED, "ratings_long.csv")

ESCALA_ORDINAL = ["D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]
RATING_A_NUM = {cat: i for i, cat in enumerate(ESCALA_ORDINAL)}
NUM_A_RATING = {i: cat for cat, i in RATING_A_NUM.items()}

MESES_ORDEN = {
    "ENERO": 0, "FEBRERO": 1, "MARZO": 2, "ABRIL": 3, "MAYO": 4, "JUNIO": 5,
    "JULIO": 6, "AGOSTO": 7, "SEPTIEMBRE": 8, "SETIEMBRE": 8, "OCTUBRE": 9,
    "NOVIEMBRE": 10, "DICIEMBRE": 11,
}

ALIAS_ENTIDAD = {
    "CRAC CREDINKA": "CREDINKA",
    "FINANC. CREDINKA": "CREDINKA",
}

# Sufijos de instrumentos especificos (ej. bonos ABS) que se excluyen del rating de entidad
SUFIJOS_EXCLUIR_INSTRUMENTO = ["(ABS)", "-ABS"]


def clean_str(s):
    if pd.isna(s):
        return ""
    return re.sub(r"\s+", " ", str(s).upper().strip())


def es_instrumento_no_entidad(nombre_entidad):
    limpio = clean_str(nombre_entidad)
    return any(sufijo in limpio for sufijo in SUFIJOS_EXCLUIR_INSTRUMENTO)


def normalizar_entidad(nombre):
    limpio = clean_str(nombre)
    return ALIAS_ENTIDAD.get(limpio, limpio)


def orden_periodo(periodo):
    p = clean_str(periodo)
    m = re.match(r"(\d{4})\s*-\s*([A-ZÁÉÍÓÚ]+)", p)
    if not m:
        return (0, 0)
    anio, mes_nombre = m.groups()
    return (int(anio), MESES_ORDEN.get(mes_nombre, 0))


def main(alpha_ewma: float = 0.5):
    print(f"Cargando {ARCHIVO_ENTRADA}...")
    df = pd.read_csv(ARCHIVO_ENTRADA)

    if "rating_ordinal" not in df.columns:
        raise SystemExit("El archivo de entrada no contiene la columna 'rating_ordinal'.")

    df = df.dropna(subset=["rating_ordinal"]).copy()

    antes = len(df)
    df = df[~df["entidad"].apply(es_instrumento_no_entidad)].copy()
    if antes != len(df):
        print(f"Excluidas {antes - len(df)} filas de instrumentos (ABS)")

    df["entidad_norm"] = df["entidad"].apply(normalizar_entidad)
    df["orden"] = df["periodo"].apply(orden_periodo)

    print(f"Registros con rating válido: {len(df)}")
    print(f"Entidades únicas: {df['entidad_norm'].nunique()}")

    # Promedio mensual por entidad consolidando agencias
    rating_mensual = (
        df.groupby(["entidad_norm", "periodo", "orden"])
        .agg(
            calificacion_mes_num=("rating_ordinal", "mean"),
            n_agencias=("rating_ordinal", "count"),
            agencias=("clasificadora", lambda x: ", ".join(sorted(set(x)))),
        )
        .reset_index()
    )
    rating_mensual["calificacion_mes_letra"] = (
        rating_mensual["calificacion_mes_num"]
        .round()
        .clip(0, len(ESCALA_ORDINAL) - 1)
        .map(NUM_A_RATING)
    )
    rating_mensual = rating_mensual.sort_values(["entidad_norm", "orden"])

    out_mensual = os.path.join(PATH_PROCESSED, "rating_mensual_promedio.csv")
    rating_mensual.drop(columns=["orden"]).to_csv(out_mensual, index=False, encoding="utf-8-sig")
    print(f"Guardado: {out_mensual} ({len(rating_mensual)} filas)")

    # Calificacion historica ponderada con EWMA
    filas_historico = []
    for entidad, grupo in rating_mensual.groupby("entidad_norm"):
        grupo = grupo.sort_values("orden")
        serie = grupo["calificacion_mes_num"]
        ewma = serie.ewm(alpha=alpha_ewma, adjust=True).mean()
        valor_final = ewma.iloc[-1]
        filas_historico.append(
            {
                "entidad": entidad,
                "calificacion_historica_num": round(valor_final, 3),
                "calificacion_historica_letra": NUM_A_RATING.get(
                    int(np.clip(round(valor_final), 0, len(ESCALA_ORDINAL) - 1))
                ),
                "n_periodos_considerados": len(grupo),
                "primer_periodo": grupo["periodo"].iloc[0],
                "ultimo_periodo": grupo["periodo"].iloc[-1],
                "ultima_calificacion_num": round(serie.iloc[-1], 3),
                "ultima_calificacion_letra": NUM_A_RATING.get(
                    int(np.clip(round(serie.iloc[-1]), 0, len(ESCALA_ORDINAL) - 1))
                ),
            }
        )

    rating_historico = pd.DataFrame(filas_historico).sort_values(
        "calificacion_historica_num", ascending=False
    )

    out_historico = os.path.join(PATH_PROCESSED, "rating_historico_ewma.csv")
    rating_historico.to_csv(out_historico, index=False, encoding="utf-8-sig")
    print(f"Guardado: {out_historico} ({len(rating_historico)} entidades)")

    print(f"\nParámetro alpha_ewma = {alpha_ewma}")
    print("\nTop 10 entidades mejor calificadas:")
    print(rating_historico.head(10).to_string(index=False))

    pocas = rating_historico[rating_historico["n_periodos_considerados"] <= 3]
    print("\nEntidades con 3 o menos periodos registrados:")
    print(pocas[["entidad", "n_periodos_considerados", "primer_periodo", "ultimo_periodo"]].to_string(index=False))


if __name__ == "__main__":
    main(alpha_ewma=0.5)
