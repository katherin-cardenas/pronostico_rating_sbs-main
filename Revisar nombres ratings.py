"""
Revisa los nombres únicos de entidades en data/processed/ratings_long.csv,
detecta posibles variantes por similitud de texto y muestra el rango de
periodos registrados por cada entidad.
"""

import os
import re
from difflib import SequenceMatcher

import pandas as pd

PATH_PROCESSED = os.path.join("data", "processed")


def clean_str(s):
    if pd.isna(s):
        return ""
    return re.sub(r"\s+", " ", str(s).upper().strip())


def main():
    df = pd.read_csv(os.path.join(PATH_PROCESSED, "ratings_long.csv"))
    df["entidad_clean"] = df["entidad"].apply(clean_str)

    entidades = sorted(df["entidad_clean"].unique())
    print(f"Entidades distintas encontradas: {len(entidades)}\n")
    for e in entidades:
        print(" -", e)

    print("\n--- Posibles variantes por similitud (> 0.50) ---")
    for i, e1 in enumerate(entidades):
        for e2 in entidades[i + 1:]:
            similitud = SequenceMatcher(None, e1, e2).ratio()
            if similitud > 0.5:
                print(f"  '{e1}' <-> '{e2}' (similitud: {similitud:.2f})")

    print("\n--- Rango de periodos por entidad ---")
    resumen = (
        df.groupby("entidad_clean")["periodo"]
        .agg(primer_periodo="min", ultimo_periodo="max", n_periodos="nunique")
        .reset_index()
        .sort_values("n_periodos")
    )
    print(resumen.to_string(index=False))


if __name__ == "__main__":
    main()
