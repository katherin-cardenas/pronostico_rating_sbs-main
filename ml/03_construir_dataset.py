from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sbs_comun import ESCALA, INDICADORES, TIPO_RATING, clave_entidad, periodo_rating_a_fecha

# usamos 3 meses de rezago para los indicadores (ej. cierre de diciembre para el rating de marzo)
# asi evitamos data leakage con info que aun no existia al momento de calificar
LAG_MESES = 3
UMBRAL_CAMBIO = 0.5
PROC = Path("data/processed")
RATING_NUM = {c: i for i, c in enumerate(ESCALA)}


def grupo(nota: float) -> str | float:
    # agrupamos la escala de 11 niveles en las 4 categorias principales (A, B, C, D)
    if pd.isna(nota):
        return np.nan
    n = round(nota)
    return "A" if n >= 8 else "B" if n >= 5 else "C" if n >= 2 else "D"


def cargar_ratings() -> pd.DataFrame:
    r = pd.read_csv(PROC / "ratings_long.csv")
    r = r[r["tipo_entidad"].isin(TIPO_RATING)].copy()
    # sacamos los patrimonios fideicometidos (ABS) porque no son entidades financieras como tal
    r = r[~r["entidad"].str.upper().str.contains("ABS", regex=False)]
    r["nota"] = r["rating_letra"].str.strip().map(RATING_NUM)
    r["nota"] = r["nota"].fillna(r["rating_ordinal"])
    r = r.dropna(subset=["nota"])
    r["tipo"] = r["tipo_entidad"].map(TIPO_RATING)
    r["clave"] = r["entidad"].map(clave_entidad)
    fe = r["periodo"].map(periodo_rating_a_fecha)
    r["anio"] = fe.str[0]
    r["mes"] = fe.str[1]
    # indice correlativo por semestre desde 2012 (0 = 2012-mar, 1 = 2012-sep, etc.)
    r["t"] = (r["anio"] - 2012) * 2 + (r["mes"] == 9).astype(int)

    # consolidamos si una misma entidad fue evaluada por mas de una clasificadora en el semestre
    panel = (r.groupby(["clave", "t"])
             .agg(entidad=("entidad", "first"), tipo=("tipo", lambda s: s.mode().iat[0]),
                  periodo=("periodo", "first"), anio=("anio", "first"), mes=("mes", "first"),
                  nota=("nota", "mean"), nota_std=("nota", "std"), nota_min=("nota", "min"),
                  nota_max=("nota", "max"), n_agencias=("nota", "size"))
             .reset_index())
    panel["nota_std"] = panel["nota_std"].fillna(0)
    return panel.sort_values(["clave", "t"]).reset_index(drop=True)


def features_rating(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    g = p.groupby("clave")
    for k in (1, 2, 3):
        prev = g["nota"].shift(k)
        # verificamos que el shift sea realmente del semestre anterior y no haya huecos en el medio
        consecutivo = g["t"].shift(k) == p["t"] - k
        p[f"nota_lag{k}"] = prev.where(consecutivo)
    p["delta_1"] = p["nota"] - p["nota_lag1"]
    p["delta_2"] = p["nota"] - p["nota_lag2"]
    p["media_3"] = p[["nota", "nota_lag1", "nota_lag2"]].mean(axis=1)
    p["dispersion_agencias"] = p["nota_max"] - p["nota_min"]
    p["semestres_historia"] = g.cumcount() + 1
    cambio = (p["delta_1"].abs() >= UMBRAL_CAMBIO).astype(float)
    p["cambios_previos"] = cambio.groupby(p["clave"]).cumsum()

    # armamos los targets mirando un semestre hacia adelante (t + 1)
    sig_nota = g["nota"].shift(-1)
    sig_ok = g["t"].shift(-1) == p["t"] + 1
    p["nota_siguiente"] = sig_nota.where(sig_ok)
    p["periodo_objetivo"] = g["periodo"].shift(-1).where(sig_ok)
    p["t_objetivo"] = p["t"] + 1
    p["y_categoria"] = p["nota_siguiente"].map(grupo)
    d = p["nota_siguiente"] - p["nota"]
    p["y_cambio"] = np.select([d <= -UMBRAL_CAMBIO, d >= UMBRAL_CAMBIO], ["baja", "sube"], "estable")
    p.loc[p["nota_siguiente"].isna(), "y_cambio"] = np.nan
    p["categoria_actual"] = p["nota"].map(grupo)
    return p


def features_indicadores(ind: pd.DataFrame) -> pd.DataFrame:
    ind = ind.copy()
    ind["fecha"] = pd.PeriodIndex(ind["fecha"], freq="M")
    ancho = ind.pivot_table(index=["tipo", "clave", "fecha"], columns="indicador", values="valor",
                            aggfunc="first").reset_index()
    cols = [c for c in INDICADORES if c in ancho.columns]
    # reindexamos por mes continuo para que los deltas de 6 y 12 meses no salten meses vacios
    piezas = []
    for (tipo, clave), g in ancho.groupby(["tipo", "clave"]):
        idx = pd.period_range(g["fecha"].min(), g["fecha"].max(), freq="M")
        g = g.set_index("fecha").reindex(idx)
        g["tipo"], g["clave"] = tipo, clave
        out = pd.DataFrame(index=idx)
        out["tipo"], out["clave"] = tipo, clave
        for c in cols:
            s = g[c]
            out[c] = s
            out[f"{c}_d6"] = s - s.shift(6)
            out[f"{c}_d12"] = s - s.shift(12)
            out[f"{c}_vol12"] = s.rolling(12, min_periods=6).std()
        piezas.append(out.rename_axis("fecha").reset_index())
    f = pd.concat(piezas, ignore_index=True)
    # comparamos cada entidad contra la mediana de su propio sector en ese mes
    for c in cols:
        med = f.groupby(["tipo", "fecha"])[c].transform("median")
        f[f"{c}_vs_pares"] = f[c] - med
    return f


def main():
    ratings = features_rating(cargar_ratings())
    ruta_ind = PROC / "indicadores_panel.csv"
    if not ruta_ind.exists():
        raise SystemExit("Falta indicadores_panel.csv. Corre primero: python ml/02_procesar_indicadores.py")
    feats = features_indicadores(pd.read_csv(ruta_ind))

    # cruzamos cada semestre con los indicadores de 3 meses atras
    ref = pd.PeriodIndex.from_fields(year=ratings["anio"], month=ratings["mes"], freq="M") - LAG_MESES
    ratings["fecha_ref"] = ref
    ds = ratings.merge(feats.rename(columns={"fecha": "fecha_ref"}), on=["tipo", "clave", "fecha_ref"],
                       how="left")
    ds = ds.copy()
    ds["tiene_indicadores"] = ds[[c for c in INDICADORES if c in ds.columns]].notna().any(axis=1)
    for tipo in ["Banco", "Financiera", "CMAC", "CRAC"]:
        ds[f"tipo_{tipo}"] = (ds["tipo"] == tipo).astype(int)

    # exportamos un log del cruce para detectar si alguna entidad no hizo match por nombre
    disponibles = feats.groupby("tipo")["clave"].unique().to_dict()
    cruce = (ds.groupby(["tipo", "clave"])
             .agg(entidad_rating=("entidad", "first"), semestres=("t", "size"),
                  con_indicadores=("tiene_indicadores", "mean"))
             .reset_index())
    cruce["clave_en_indicadores"] = [c in set(disponibles.get(t, [])) for t, c in zip(cruce["tipo"], cruce["clave"])]
    cruce.to_csv(PROC / "cruce_entidades.csv", index=False, encoding="utf-8-sig")

    ds["fecha_ref"] = ds["fecha_ref"].astype(str)
    ds.to_csv(PROC / "dataset_modelo.csv", index=False, encoding="utf-8-sig")

    modelable = ds.dropna(subset=["y_categoria"])
    print(f"Guardado {PROC / 'dataset_modelo.csv'}: {len(ds)} filas, {ds.shape[1]} columnas")
    print(f"Filas con objetivo (t+1 conocido): {len(modelable)}")
    print("\nFilas y % con indicadores por tipo:")
    print(modelable.groupby("tipo").agg(filas=("clave", "size"), entidades=("clave", "nunique"),
                                        con_indicadores=("tiene_indicadores", "mean")).round(2).to_string())
    print("\nDistribución de y_cambio (desbalance de clases):")
    print(modelable["y_cambio"].value_counts(normalize=True).round(3).to_string())
    print("\nDistribución de y_categoria:")
    print(modelable["y_categoria"].value_counts().to_string())
    sin = cruce[~cruce["clave_en_indicadores"]]
    if len(sin):
        print("\nEntidades con rating pero sin indicadores (revisar ALIAS en sbs_comun.py):")
        print(sin[["tipo", "entidad_rating", "clave", "semestres"]].to_string(index=False))


if __name__ == "__main__":
    main()