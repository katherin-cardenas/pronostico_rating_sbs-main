# Paso 4: entrenamiento y comparación de modelos
# Modelos: regresión logística, random forest, gradient boosting, xgboost, lightgbm y MLP
# Línea base: persistencia (se asume que el rating no cambia)
# Validación con ventana expansiva: se entrena con semestres pasados y se prueba en el siguiente
# Se prueban 3 grupos de variables: solo rating, solo indicadores y todo junto
# Uso: python ml/04_entrenar_comparar.py
#      python ml/04_entrenar_comparar.py --solo-metricas  (no reentrena, solo recalcula métricas)

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).parent))
from sbs_comun import INDICADORES

warnings.filterwarnings("ignore")
SEMILLA = 42
INICIO_TEST = 2018            # desde aquí se evalúa
PROC = Path("data/processed")
OUT = Path("resultados")

CLASES = {"categoria": ["A", "B", "C", "D"], "cambio": ["baja", "estable", "sube"]}
OBJETIVO = {"categoria": "y_categoria", "cambio": "y_cambio"}
TIPOS = ["Banco", "Financiera", "CMAC", "CRAC"]


### Grupos de variables
def conjuntos_variables(ds: pd.DataFrame) -> dict[str, list[str]]:
    tipo = [f"tipo_{t}" for t in TIPOS]
    rating = ["nota", "nota_lag1", "nota_lag2", "nota_lag3", "delta_1", "delta_2", "media_3",
              "nota_std", "dispersion_agencias", "n_agencias", "semestres_historia", "cambios_previos"]
    ind = [c for c in ds.columns
           if any(c == i or c.startswith(i + "_") for i in INDICADORES) and ds[c].notna().any()]
    return {"rating": rating + tipo, "indicadores": ind + tipo, "completo": rating + ind + tipo}


### Modelos
class Persistencia:

    def __init__(self, tarea):
        self.tarea = tarea

    def predecir(self, X_df):
        if self.tarea == "categoria":
            return X_df["categoria_actual"].to_numpy()
        return np.array(["estable"] * len(X_df))


def _sobremuestrear(X, y, rng):
    clases, conteos = np.unique(y, return_counts=True)
    idx = [np.where(y == c)[0] for c in clases]
    idx = [rng.choice(i, conteos.max(), replace=True) for i in idx]
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def construir_modelos() -> dict:
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True)
    modelos = {
        "Regresión logística": lambda: make_pipeline(
            imp(), StandardScaler(),
            LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")),
        "Random Forest": lambda: make_pipeline(
            imp(), RandomForestClassifier(n_estimators=400, min_samples_leaf=3, max_features="sqrt",
                                          class_weight="balanced_subsample", n_jobs=-1,
                                          random_state=SEMILLA)),
        "Gradient Boosting (sklearn)": lambda: HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
            class_weight="balanced", random_state=SEMILLA),
        "MLP (red neuronal)": lambda: make_pipeline(
            imp(), StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, learning_rate_init=1e-3,
                          max_iter=600, random_state=SEMILLA)),
    }
    try:
        from xgboost import XGBClassifier
        modelos["XGBoost"] = lambda: XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=SEMILLA, n_jobs=-1, verbosity=0)
    except ImportError:
        print("(XGBoost no instalado: se omite)")
    try:
        from lightgbm import LGBMClassifier
        modelos["LightGBM"] = lambda: LGBMClassifier(
            n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, class_weight="balanced", random_state=SEMILLA, verbose=-1)
    except ImportError:
        print("(LightGBM no instalado: se omite)")
    return modelos


def entrenar_predecir(nombre, fabrica, X_tr, y_tr, X_te, clases, rng):
    presentes = np.array(sorted(set(y_tr)))
    if len(presentes) == 1:
        P = np.zeros((len(X_te), len(clases)))
        P[:, clases.index(presentes[0])] = 1
        return P
    cod = {c: i for i, c in enumerate(presentes)}
    y_cod = np.array([cod[c] for c in y_tr])
    modelo = fabrica()
    if nombre.startswith("MLP"):
        X_b, y_b = _sobremuestrear(X_tr, y_cod, rng)
        modelo.fit(X_b, y_b)
    elif nombre == "XGBoost":
        modelo.fit(X_tr, y_cod, sample_weight=compute_sample_weight("balanced", y_cod))
    else:
        modelo.fit(X_tr, y_cod)
    p = modelo.predict_proba(X_te)
    P = np.zeros((len(X_te), len(clases)))
    for j, c in enumerate(presentes):
        P[:, clases.index(c)] = p[:, j]
    return P


### Métricas
def metricas(y, pred, P, clases):
    m = {"n": len(y),
         "accuracy": accuracy_score(y, pred),
         "balanced_accuracy": balanced_accuracy_score(y, pred),
         # solo con las clases que aparecen (los bancos casi no tienen D)
         "macro_f1": f1_score(y, pred, labels=[c for c in clases if c in set(y)], average="macro",
                              zero_division=0)}
    if P is not None:
        Y = np.array([[yy == c for c in clases] for yy in y]).astype(int)
        validas = [j for j in range(len(clases)) if 0 < Y[:, j].sum() < len(y)]
        if validas:
            m["roc_auc_macro"] = np.mean([roc_auc_score(Y[:, j], P[:, j]) for j in validas])
        for c in ("baja", "sube", "D", "C"):
            if c in clases and Y[:, clases.index(c)].sum() > 0:
                m[f"pr_auc_{c}"] = average_precision_score(Y[:, clases.index(c)], P[:, clases.index(c)])
    return m


### Validación temporal
def validar(ds, tarea, feats, modelos):
    clases = CLASES[tarea]
    ycol = OBJETIVO[tarea]
    d = ds.dropna(subset=[ycol]).reset_index(drop=True)
    t_inicio = (INICIO_TEST - 2012) * 2
    rng = np.random.default_rng(SEMILLA)
    registros = []
    for t_obj in sorted(d.loc[d["t_objetivo"] >= t_inicio, "t_objetivo"].unique()):
        tr = d[d["t_objetivo"] < t_obj]
        te = d[d["t_objetivo"] == t_obj]
        base = te[["clave", "entidad", "tipo", "periodo", "periodo_objetivo", ycol]].copy()
        base["persistencia"] = Persistencia(tarea).predecir(te)
        for nombre_fs, cols in feats.items():
            X_tr, X_te = tr[cols].to_numpy(float), te[cols].to_numpy(float)
            for nombre, fab in modelos.items():
                P = entrenar_predecir(nombre, fab, X_tr, tr[ycol].to_numpy(), X_te, clases, rng)
                r = base.copy()
                r["modelo"], r["variables"] = nombre, nombre_fs
                r["pred"] = np.array(clases)[P.argmax(1)]
                for j, c in enumerate(clases):
                    r[f"p_{c}"] = P[:, j]
                registros.append(r)
        print(f"  [{tarea}] semestre objetivo {te['periodo_objetivo'].iat[0]}: train={len(tr)} test={len(te)}")
    return pd.concat(registros, ignore_index=True)


def resumir(pred, tarea):
    clases, ycol = CLASES[tarea], OBJETIVO[tarea]
    filas, filas_tipo = [], []
    una = pred[(pred["modelo"] == pred["modelo"].iat[0]) & (pred["variables"] == "completo")]
    filas.append({"modelo": "Persistencia (línea base)", "variables": "rating",
                  **metricas(una[ycol].to_numpy(), una["persistencia"].to_numpy(), None, clases)})
    for tipo, g in una.groupby("tipo"):
        filas_tipo.append({"modelo": "Persistencia (línea base)", "variables": "rating", "tipo": tipo,
                           **metricas(g[ycol].to_numpy(), g["persistencia"].to_numpy(), None, clases)})
    for (m, v), g in pred.groupby(["modelo", "variables"]):
        P = g[[f"p_{c}" for c in clases]].to_numpy()
        filas.append({"modelo": m, "variables": v, **metricas(g[ycol].to_numpy(), g["pred"].to_numpy(), P, clases)})
        for tipo, gt in g.groupby("tipo"):
            Pt = gt[[f"p_{c}" for c in clases]].to_numpy()
            filas_tipo.append({"modelo": m, "variables": v, "tipo": tipo,
                               **metricas(gt[ycol].to_numpy(), gt["pred"].to_numpy(), Pt, clases)})
    res = pd.DataFrame(filas).sort_values(["variables", "macro_f1"], ascending=[True, False])
    return res, pd.DataFrame(filas_tipo)


### Gráficos y proyección
def graficar_confusion(pred, tarea, archivo):
    clases, ycol = CLASES[tarea], OBJETIVO[tarea]
    g0 = pred[pred["variables"] == "completo"]
    paneles = [("Persistencia", g0[g0["modelo"] == g0["modelo"].iat[0]], "persistencia")]
    paneles += [(m, g, "pred") for m, g in g0.groupby("modelo")]
    n = len(paneles)
    ncol = 4
    nfil = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nfil, ncol, figsize=(3.4 * ncol, 3.4 * nfil))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    for ax, (titulo, g, col) in zip(axes, paneles):
        cm = confusion_matrix(g[ycol], g[col], labels=clases)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(clases)):
            for j in range(len(clases)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cmn[i, j] > 0.6 else "black", fontsize=9)
        ax.set_xticks(range(len(clases)), clases)
        ax.set_yticks(range(len(clases)), clases)
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real")
    fig.suptitle(f"Matrices de confusión - tarea '{tarea}' (variables: completo, fuera de muestra)")
    fig.tight_layout()
    fig.savefig(archivo, dpi=130)
    plt.close(fig)


def graficar_importancia(ds, tarea, cols, archivo):
    ycol = OBJETIVO[tarea]
    d = ds.dropna(subset=[ycol])
    rf = make_pipeline(SimpleImputer(strategy="median"),
                       RandomForestClassifier(n_estimators=500, min_samples_leaf=3, n_jobs=-1,
                                              class_weight="balanced_subsample", random_state=SEMILLA))
    rf.fit(d[cols].to_numpy(float), d[ycol])
    imp = pd.Series(rf[-1].feature_importances_, index=cols).sort_values().tail(20)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(imp.index, imp.values, color="#2b6cb0")
    ax.set_title(f"Importancia de variables (Random Forest) - tarea '{tarea}'")
    ax.set_xlabel("Reducción media de impureza")
    fig.tight_layout()
    fig.savefig(archivo, dpi=130)
    plt.close(fig)
    return imp.sort_values(ascending=False)


def proyectar(ds, feats, modelos):
    ultimo = ds["t"].max()
    actual = ds[ds["t"] == ultimo].copy()
    salida = actual[["entidad", "tipo", "periodo", "categoria_actual", "nota"]].copy()
    rng = np.random.default_rng(SEMILLA)
    cols = feats["completo"]
    for tarea in ("categoria", "cambio"):
        ycol, clases = OBJETIVO[tarea], CLASES[tarea]
        d = ds.dropna(subset=[ycol])
        for nombre, fab in modelos.items():
            P = entrenar_predecir(nombre, fab, d[cols].to_numpy(float), d[ycol].to_numpy(),
                                  actual[cols].to_numpy(float), clases, rng)
            salida[f"{tarea}__{nombre}"] = np.array(clases)[P.argmax(1)]
            if tarea == "cambio":
                salida[f"prob_baja__{nombre}"] = P[:, clases.index("baja")].round(3)
    return salida


### Main
def main():
    OUT.mkdir(exist_ok=True)
    ds = pd.read_csv(PROC / "dataset_modelo.csv")
    feats = conjuntos_variables(ds)
    modelos = construir_modelos()
    print(f"Modelos: {list(modelos)}")
    print({k: len(v) for k, v in feats.items()}, "variables por conjunto")

    solo_metricas = "--solo-metricas" in sys.argv
    for tarea in ("categoria", "cambio"):
        print(f"\n=== Tarea: {tarea} ===")
        if solo_metricas:
            pred = pd.read_csv(OUT / f"predicciones_oos_{tarea}.csv")
        else:
            pred = validar(ds, tarea, feats, modelos)
            pred.to_csv(OUT / f"predicciones_oos_{tarea}.csv", index=False, encoding="utf-8-sig")
        res, por_tipo = resumir(pred, tarea)
        res.round(4).to_csv(OUT / f"metricas_{tarea}.csv", index=False, encoding="utf-8-sig")
        por_tipo.round(4).to_csv(OUT / f"metricas_por_tipo_{tarea}.csv", index=False, encoding="utf-8-sig")
        graficar_confusion(pred, tarea, OUT / f"matrices_confusion_{tarea}.png")
        imp = graficar_importancia(ds, tarea, feats["completo"], OUT / f"importancia_{tarea}.png")
        cols_print = [c for c in ["modelo", "variables", "accuracy", "balanced_accuracy", "macro_f1",
                                  "roc_auc_macro", "pr_auc_baja", "pr_auc_D"] if c in res.columns]
        print(res[cols_print].round(3).to_string(index=False))
        print("\nTop 8 variables:", ", ".join(imp.index[:8]))

    if solo_metricas:
        return
    proy = proyectar(ds, feats, modelos)
    proy.to_csv(OUT / "proyeccion_siguiente_semestre.csv", index=False, encoding="utf-8-sig")
    print(f"\nResultados en {OUT.resolve()}")


if __name__ == "__main__":
    main()
