# Pipeline de ML: predicción de clasificaciones de riesgo (SBS)

Todo se corre **desde la raíz del repo**, en este orden:

```bash
pip install pandas scikit-learn xgboost lightgbm matplotlib xlrd openpyxl httpx
python ml/01_descarga_indicadores.py        # baja indicadores de bancos, financieras, CMAC y CRAC (~10-20 min)
python ml/02_procesar_indicadores.py        # -> data/processed/indicadores_panel.csv
python ml/03_construir_dataset.py           # -> data/processed/dataset_modelo.csv (+ diagnóstico de cruce)
python ml/04_entrenar_comparar.py           # -> resultados/ (~7-10 min)
```

Si solo cambian gráficos o métricas, usen `python ml/04_entrenar_comparar.py --solo-metricas` (no reentrena).

## Fuentes
| Base | Fuente | Periodicidad |
|---|---|---|
| Clasificaciones (objetivo) | SBS, Resumen de Clasificaciones (`ratings_long.csv`, desde 2012-MARZO) | semestral |
| Indicadores bancos | SBS, boletín **B-2401**, Indicadores Financieros por Empresa Bancaria | mensual |
| Indicadores financieras | SBS, boletín **B-3301** | mensual |
| Indicadores cajas municipales | SBS, boletín **C-1301** | mensual |
| Indicadores cajas rurales | SBS, boletín **C-2301** | mensual |

Justificación: es la misma institución que publica las clasificaciones (mismo universo de supervisadas),
sale todos los meses con definiciones homogéneas (glosario SBS SF-0002) y cubre las cuatro tipologías.

## Diseño
- **Unidad**: entidad × semestre (t). **Objetivo**: clasificación del semestre t+1.
- **Sin fuga de datos**: los indicadores se toman del mes de referencia = mes de t − 3 (dic. para MARZO,
  jun. para SEPTIEMBRE). En la validación, una fila entra a entrenamiento solo si su objetivo t+1 es
  anterior al semestre que se evalúa.
- **Variables** (~90): rezagos del rating (t−1…t−3), Δ, media móvil, dispersión entre agencias,
  n.º de agencias, historial de cambios; 16 indicadores (RCG, morosidad, refinanciados, cobertura de
  provisiones, eficiencia, ROE, ROA, liquidez MN/ME, endeudamiento…) con **nivel, cambio 6m y 12m,
  volatilidad 12m y brecha frente a la mediana de su tipo** (desempeño relativo a los pares).
- **Dos tareas**: `categoria` (A/B/C/D en t+1) y `cambio` (baja/estable/sube, |Δ| ≥ 0.5 escalones).
- **Modelos**: persistencia (línea base) + regresión logística multinomial, Random Forest,
  Gradient Boosting (sklearn), XGBoost, LightGBM y MLP.
- **Validación**: ventana expansiva por semestre, evaluando desde 2018-MARZO.
- **Desbalance**: `class_weight="balanced"` / pesos por muestra; sobremuestreo para la MLP.
- **Ablación**: se comparan tres conjuntos de variables (`rating`, `indicadores`, `completo`).

## Salidas (`resultados/`)
- `metricas_{tarea}.csv`: accuracy, balanced accuracy, macro-F1, ROC-AUC macro y PR-AUC (baja, sube, C, D)
- `metricas_por_tipo_{tarea}.csv`: lo mismo por bancos, financieras, CMAC y CRAC
- `matrices_confusion_{tarea}.png`, `importancia_{tarea}.png`
- `predicciones_oos_{tarea}.csv`: todas las predicciones fuera de muestra
- `proyeccion_siguiente_semestre.csv`: proyección de cada modelo y probabilidad de baja

## Si una entidad no cruza
`03_construir_dataset.py` imprime las entidades con rating y sin indicadores. Si deberían cruzar,
agreguen el alias en `ALIAS` de `ml/sbs_comun.py` (por ejemplo `"metropolitana lima": "lima"`).
Que no crucen Agrobanco, COFIDE y Banco de la Nación es normal: son estatales y no están en B-2401.
