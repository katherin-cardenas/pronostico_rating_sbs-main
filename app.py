
import os
import re
import sys
import unicodedata
from io import BytesIO

import altair as alt
import pandas as pd
import streamlit as st

PATH_PROCESSED = os.path.join("data", "processed")
PATH_RESULTADOS = "resultados"

# funciones del pipeline nuevo (carpeta ml/) para cruzar nombres de entidades
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml"))
try:
    from sbs_comun import clave_entidad
except ImportError:
    clave_entidad = None

# nombres para mostrar de los indicadores del pipeline nuevo
NOMBRE_INDICADOR = {
    "rcg": "Ratio de Capital Global (%)",
    "morosidad": "Morosidad (%)",
    "cartera_alto_riesgo": "Cartera de alto riesgo (%)",
    "refinanciados": "Refinanciados / Créditos (%)",
    "cobertura_provisiones": "Cobertura de provisiones (%)",
    "roe": "ROE (%)",
    "roa": "ROA (%)",
    "eficiencia": "Gastos de operación / Margen (%)",
    "liquidez_mn": "Liquidez MN (%)",
    "liquidez_me": "Liquidez ME (%)",
    "endeudamiento": "Pasivo / Capital y reservas (veces)",
}
MODELO_CATEGORIA = "LightGBM"         # mejor macro-F1 en la tarea de categoría
MODELO_BAJA = "Random Forest"         # mejor PR-AUC para detectar bajas

ESCALA_ORDINAL = ["D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]
NUM_A_RATING = {i: cat for i, cat in enumerate(ESCALA_ORDINAL)}

st.set_page_config(page_title="Calificación crediticia SBS", layout="centered")


def _prox_periodo(periodo):
    ultimo_per = str(periodo).upper()
    if "MARZO" in ultimo_per:
        return ultimo_per.replace("MARZO", "SEPTIEMBRE")
    if "SEPTIEMBRE" in ultimo_per or "SETIEMBRE" in ultimo_per:
        partes = ultimo_per.split("-")
        try:
            anio_prox = int(partes[0].strip()) + 1
            return f"{anio_prox} - MARZO"
        except (ValueError, IndexError):
            return "Siguiente Periodo"
    return "Siguiente Periodo"


def _exportar_excel(hojas):
    output = BytesIO()
    try:
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            for nombre_hoja, df_hoja in hojas.items():
                df_hoja.to_excel(writer, sheet_name=nombre_hoja[:31], index=False)
    except ImportError:
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            for nombre_hoja, df_hoja in hojas.items():
                df_hoja.to_excel(writer, sheet_name=nombre_hoja[:31], index=False)
    return output.getvalue()


def _limpiar_texto_cruce(texto):
    if pd.isna(texto):
        return ""
    normalizado = unicodedata.normalize("NFD", str(texto).upper())
    t = "".join(c for c in normalizado if unicodedata.category(c) != "Mn")
    for prefijo in ["BANCO DE ", "BANCO ", "BCO. ", "BCO ", "PERU"]:
        t = t.replace(prefijo, "")
    return t.strip()


def _unificar_indicador(nombre):
    n = str(nombre).upper()
    if (
        "ROE" in n
        or "RENTABILIDAD PATRIMONIAL" in n
        or "UTILIDAD NETA ANUALIZADA / PATRIMONIO PROMEDIO" in n
    ):
        return "ROE (%)"
    if "CAPITAL GLOBAL" in n:
        return "Ratio de Capital Global (%)"
    return n


def _grafico_indicador(df_datos, titulo, color_linea, color_punto):
    periodos_ordenados = sorted(df_datos["periodo"].unique().tolist())
    return (
        alt.Chart(df_datos)
        .mark_line(
            point=alt.OverlayMarkDef(color=color_punto, size=70, filled=True, opacity=1),
            strokeWidth=2.5,
            color=color_linea,
        )
        .encode(
            x=alt.X("periodo:N", title="Periodo", sort=periodos_ordenados, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("valor:Q", title="Porcentaje (%)", scale=alt.Scale(zero=False)),
            tooltip=["periodo", "indicador_agrupado", "valor"],
        )
        .properties(height=280, title=titulo)
    )


def _seleccionar_pronostico_entidad(entidad, fila_hist, modelo_elegido, df_ml=None, df_xgb=None):
    if "XGBoost" in modelo_elegido and df_xgb is not None and not df_xgb.empty:
        fila_mod = df_xgb[df_xgb["entidad"] == entidad]
        if not fila_mod.empty:
            return (
                fila_mod["prediccion_num"].iloc[0],
                fila_mod["Proyeccion_Septiembre_2026"].iloc[0],
                "XGBoost",
            )
        return (
            fila_hist["calificacion_historica_num"],
            fila_hist["calificacion_historica_letra"],
            "EWMA (XGBoost no disponible)",
        )

    if "Regresión Logística" in modelo_elegido and df_ml is not None and not df_ml.empty:
        fila_mod = df_ml[df_ml["entidad"] == entidad]
        if not fila_mod.empty:
            return (
                fila_mod["prediccion_num"].iloc[0],
                fila_mod["Proyeccion_Septiembre_2026"].iloc[0],
                "Regresión Logística",
            )
        return (
            fila_hist["calificacion_historica_num"],
            fila_hist["calificacion_historica_letra"],
            "EWMA (ML no disponible)",
        )

    return (
        fila_hist["calificacion_historica_num"],
        fila_hist["calificacion_historica_letra"],
        "EWMA",
    )


def construir_reporte_excel(
    entidad, df_historico, df_mensual, df_indicadores, modelo_elegido="EWMA", df_ml=None, df_xgb=None
):
    if entidad not in df_historico["entidad"].astype(str).tolist():
        return b""

    fila = df_historico[df_historico["entidad"] == entidad].iloc[0]
    historia = df_mensual[df_mensual["entidad_norm"] == entidad].copy()
    if not historia.empty:
        historia = historia.sort_values("periodo").reset_index(drop=True)
        historia = historia[["periodo", "calificacion_mes_num", "calificacion_mes_letra", "n_agencias", "agencias"]].copy()
        historia["n_agencias"] = historia["n_agencias"].astype(str)

    _, pronostico, nombre_modelo = _seleccionar_pronostico_entidad(
        entidad, fila, modelo_elegido, df_ml=df_ml, df_xgb=df_xgb
    )

    resumen = pd.DataFrame(
        [
            ["Entidad", entidad],
            ["Último periodo real", fila["ultimo_periodo"]],
            ["Calificación histórica (Base)", fila["calificacion_historica_letra"]],
            [f"Pronóstico activo ({nombre_modelo})", pronostico],
            ["Semestres analizados", int(fila["n_periodos_considerados"])],
            ["Primer periodo", fila["primer_periodo"]],
        ],
        columns=["Indicador", "Valor"],
    )

    hojas = {"Resumen": resumen}
    if not historia.empty:
        hojas["Historial"] = historia

    if not df_indicadores.empty:
        ind_entidad = df_indicadores[df_indicadores["entidad"].astype(str).str.upper() == entidad.upper()].copy()
        if not ind_entidad.empty:
            hojas["Indicadores"] = ind_entidad[["periodo", "indicador", "valor"]].reset_index(drop=True)

    return _exportar_excel(hojas)


def construir_reporte_general(
    df_historico, df_mensual, df_indicadores=None, modelo_elegido="EWMA", df_ml=None, df_xgb=None
):
    if df_historico is None or df_historico.empty:
        return b""

    historico = df_historico.copy()
    if "ultima_calificacion_num" not in historico.columns:
        historico["ultima_calificacion_num"] = historico.get("calificacion_historica_num", pd.Series(dtype=float))
    if "ultima_calificacion_letra" not in historico.columns:
        historico["ultima_calificacion_letra"] = historico.get("calificacion_historica_letra", pd.Series(dtype=object))

    historico["n_periodos_considerados"] = pd.to_numeric(historico["n_periodos_considerados"], errors="coerce")
    historico["calificacion_historica_num"] = pd.to_numeric(historico["calificacion_historica_num"], errors="coerce")
    historico["proximo_periodo"] = historico["ultimo_periodo"].apply(_prox_periodo)

    if "XGBoost" in modelo_elegido and df_xgb is not None and not df_xgb.empty:
        historico = pd.merge(
            historico,
            df_xgb[["entidad", "prediccion_num", "Proyeccion_Septiembre_2026"]],
            on="entidad",
            how="left",
        )
        historico["calificacion_historica_num"] = historico["prediccion_num"].fillna(historico["calificacion_historica_num"])
        historico["calificacion_historica_letra"] = historico["Proyeccion_Septiembre_2026"].fillna(historico["calificacion_historica_letra"])
        historico["modelo"] = "XGBoost"
        etiqueta_num = "Proyección XGBoost (num)"
        etiqueta_letra = "Proyección XGBoost (letra)"
    elif "Regresión Logística" in modelo_elegido and df_ml is not None and not df_ml.empty:
        historico = pd.merge(
            historico,
            df_ml[["entidad", "prediccion_num", "Proyeccion_Septiembre_2026"]],
            on="entidad",
            how="left",
        )
        historico["calificacion_historica_num"] = historico["prediccion_num"].fillna(historico["calificacion_historica_num"])
        historico["calificacion_historica_letra"] = historico["Proyeccion_Septiembre_2026"].fillna(historico["calificacion_historica_letra"])
        historico["modelo"] = "Regresión Logística"
        etiqueta_num = "Proyección ML (num)"
        etiqueta_letra = "Proyección ML (letra)"
    else:
        historico["modelo"] = "EWMA (alpha=0.5)"
        etiqueta_num = "EWMA histórico (num)"
        etiqueta_letra = "EWMA histórico (letra)"

    cols_resumen = [
        "entidad",
        "ultimo_periodo",
        "proximo_periodo",
        "calificacion_historica_num",
        "calificacion_historica_letra",
        "ultima_calificacion_num",
        "ultima_calificacion_letra",
        "n_periodos_considerados",
        "primer_periodo",
        "modelo",
    ]
    resumen = historico[cols_resumen].copy().sort_values("calificacion_historica_num", ascending=False)
    resumen = resumen.rename(
        columns={
            "entidad": "Entidad",
            "ultimo_periodo": "Último periodo real",
            "proximo_periodo": "Próximo periodo estimado",
            "calificacion_historica_num": etiqueta_num,
            "calificacion_historica_letra": etiqueta_letra,
            "ultima_calificacion_num": "Última calificación real (num)",
            "ultima_calificacion_letra": "Última calificación real (letra)",
            "n_periodos_considerados": "N° periodos",
            "primer_periodo": "Primer periodo",
            "modelo": "Modelo",
        }
    )

    historial_mensual = df_mensual.copy()
    historial_mensual["n_agencias"] = historial_mensual["n_agencias"].astype(str)
    agencias = historial_mensual[["entidad_norm", "periodo", "agencias", "n_agencias"]].rename(
        columns={
            "entidad_norm": "Entidad",
            "periodo": "Periodo",
            "agencias": "Agencias que calificaron",
            "n_agencias": "N° agencias",
        }
    )

    hojas = {
        "Resumen_Global": resumen,
        "Historial_Mensual_Todos": historial_mensual,
        "Agencias_Que_Rankearon": agencias,
    }
    return _exportar_excel(hojas)



@st.cache_data
def cargar_datos():
    historico = pd.read_csv(os.path.join(PATH_PROCESSED, "rating_historico_ewma.csv"))
    mensual = pd.read_csv(os.path.join(PATH_PROCESSED, "rating_mensual_promedio.csv"))
    mensual["periodo"] = mensual["periodo"].str.replace(r"\s*-\s*", " - ", regex=True)

    ruta_ml = os.path.join(PATH_PROCESSED, "proyeccion_ml_septiembre.csv")
    ml_preds = pd.read_csv(ruta_ml) if os.path.exists(ruta_ml) else pd.DataFrame()

    ruta_xgb = os.path.join(PATH_PROCESSED, "proyeccion_xgb_septiembre.csv")
    xgb_preds = pd.read_csv(ruta_xgb) if os.path.exists(ruta_xgb) else pd.DataFrame()

    return historico, mensual, ml_preds, xgb_preds


@st.cache_data
def cargar_pipeline_ml():
    # salidas de ml/04_entrenar_comparar.py y ml/02_procesar_indicadores.py
    def leer(ruta):
        return pd.read_csv(ruta) if os.path.exists(ruta) else pd.DataFrame()

    proy = leer(os.path.join(PATH_RESULTADOS, "proyeccion_siguiente_semestre.csv"))
    if not proy.empty and "clave" not in proy.columns:
        # archivo generado con una versión anterior del paso 4
        proy["clave"] = proy["entidad"].map(_clave)
    met_cat = leer(os.path.join(PATH_RESULTADOS, "metricas_categoria.csv"))
    met_cam = leer(os.path.join(PATH_RESULTADOS, "metricas_cambio.csv"))
    panel = leer(os.path.join(PATH_PROCESSED, "indicadores_panel.csv"))
    dataset = leer(os.path.join(PATH_PROCESSED, "dataset_modelo.csv"))
    # tipo de entidad más reciente de cada clave (para elegir sus indicadores)
    tipos = {}
    if not dataset.empty:
        tipos = dataset.sort_values("t").groupby("clave")["tipo"].last().to_dict()
    return proy, met_cat, met_cam, panel, tipos


def _modelos_en_proyeccion(proy):
    return [c.split("__", 1)[1] for c in proy.columns if c.startswith("categoria__")]


def _clave(entidad):
    return clave_entidad(entidad) if clave_entidad else str(entidad).lower()


@st.cache_data
def cargar_indicadores():
    ruta_ind = os.path.join(PATH_PROCESSED, "indicadores_historico.csv")
    if not os.path.exists(ruta_ind):
        return pd.DataFrame()
    return pd.read_csv(ruta_ind)


def main():
    try:
        df_historico, df_mensual, df_ml, df_xgb = cargar_datos()
    except FileNotFoundError:
        st.error(
            "No se encontraron los archivos en `data/processed/`. "
            "Ejecuta primero `Promedios_ratings.py` para generarlos."
        )
        st.stop()

    df_indicadores = cargar_indicadores()
    df_proy, df_met_cat, df_met_cam, df_panel, tipos_ent = cargar_pipeline_ml()

    st.title("Calificación crediticia histórica - SBS Perú")
    st.caption(
        "Consulta de calificaciones históricas de bancos, financieras, cajas municipales y cajas rurales, "
        "con proyección por suavizado exponencial (EWMA) y seis modelos de machine learning."
    )

    # Panel lateral: seleccion de modelo
    st.sidebar.header("Configuración")
    opciones_modelo = ["Suavizado Exponencial (EWMA)"]
    if not df_ml.empty:
        opciones_modelo.append("Regresión Logística (ML)")
    if not df_xgb.empty:
        opciones_modelo.append("XGBoost (ML)")
    modelo_elegido = st.sidebar.selectbox("Modelo de proyección:", opciones_modelo)

    # Buscador principal
    entidades = sorted(df_historico["entidad"].unique())
    entidad_seleccionada = st.selectbox(
        "Busca una entidad:",
        options=entidades,
        index=None,
        placeholder="Escribe para buscar (ej. BANCO DE CREDITO, INTERBANK...)",
    )

    if entidad_seleccionada is None:
        st.info("Selecciona una entidad para ver su calificación.")
        st.stop()

    fila = df_historico[df_historico["entidad"] == entidad_seleccionada].iloc[0]
    pred_num_activa, pred_letra_activa, nombre_modelo = _seleccionar_pronostico_entidad(
        entidad_seleccionada, fila, modelo_elegido, df_ml=df_ml, df_xgb=df_xgb
    )
    prox_per = _prox_periodo(fila["ultimo_periodo"])

    # Tarjetas resumen
    st.markdown("### Resultados de la proyección")
    col1, col2, col3 = st.columns(3)
    col1.metric(
        label=f"Proyección: {prox_per}",
        value=pred_letra_activa,
        delta=f"Modelo: {nombre_modelo}",
        delta_color="normal",
        help="Proyección según el modelo seleccionado en el panel lateral.",
    )
    col2.metric(
        label="Última calificación real",
        value=fila["ultima_calificacion_letra"],
        help=f"Calificación registrada en el periodo {fila['ultimo_periodo']}",
    )
    col3.metric(
        label="Historial analizado",
        value=f"{int(fila['n_periodos_considerados'])} semestres",
        help=f"Desde {fila['primer_periodo']} hasta {fila['ultimo_periodo']}",
    )

    if fila["n_periodos_considerados"] <= 3:
        st.warning(
            f"Esta entidad solo cuenta con {int(fila['n_periodos_considerados'])} periodo(s) "
            "registrado(s). Puede corresponder a un ingreso reciente o a una salida del mercado."
        )

    st.divider()

    # Evolucion historica + punto proyectado
    st.subheader(f"Evolución de calificación - {entidad_seleccionada}")
    historia_entidad = df_mensual[df_mensual["entidad_norm"] == entidad_seleccionada].copy()

    if historia_entidad.empty:
        st.write("No hay historial mensual detallado para esta entidad.")
    else:
        historia_entidad = historia_entidad.sort_values("periodo")
        historia_entidad["rating_letra_punto"] = historia_entidad["calificacion_mes_num"].round().map(
            lambda x: NUM_A_RATING.get(int(x), "?")
        )
        historia_entidad["Tipo"] = "Historial Real"

        fila_pred = pd.DataFrame(
            [
                {
                    "periodo": prox_per,
                    "calificacion_mes_num": pred_num_activa,
                    "calificacion_mes_letra": pred_letra_activa,
                    "rating_letra_punto": pred_letra_activa,
                    "n_agencias": "-",
                    "agencias": f"Predicción {nombre_modelo}",
                    "Tipo": f"Proyección ({nombre_modelo})",
                }
            ]
        )

        df_chart = pd.concat([historia_entidad, fila_pred], ignore_index=True)
        df_chart["n_agencias"] = df_chart["n_agencias"].astype(str)
        orden_periodos = list(historia_entidad["periodo"]) + [prox_per]

        base = alt.Chart(df_chart).encode(
            x=alt.X("periodo:N", sort=orden_periodos, title="Periodo"),
            y=alt.Y(
                "calificacion_mes_num:Q",
                title="Calificación (ordinal)",
                scale=alt.Scale(domain=[0, len(ESCALA_ORDINAL) - 1]),
                axis=alt.Axis(
                    values=list(range(len(ESCALA_ORDINAL))),
                    labelExpr="[" + ",".join(f"'{v}'" for v in ESCALA_ORDINAL) + "][datum.value]",
                ),
            ),
        )

        linea = base.mark_line(color="#5c92d1", strokeWidth=2)
        puntos = base.mark_point(size=90, opacity=1, filled=True).encode(
            color=alt.Color(
                "Tipo:N",
                scale=alt.Scale(
                    domain=["Historial Real", f"Proyección ({nombre_modelo})"],
                    range=["#5c92d1", "#ff4b4b"],
                ),
                legend=alt.Legend(title="Leyenda", orient="bottom"),
            ),
            tooltip=["periodo", "rating_letra_punto", "calificacion_mes_num", "agencias", "Tipo"],
        )

        grafico = alt.layer(linea, puntos).properties(height=500)
        st.altair_chart(grafico, width="stretch")

        with st.expander("Ver tabla completa de periodos"):
            st.dataframe(
                df_chart[["periodo", "calificacion_mes_letra", "Tipo", "n_agencias", "agencias"]].rename(
                    columns={
                        "periodo": "Periodo",
                        "calificacion_mes_letra": "Calificación",
                        "Tipo": "Origen del Dato",
                        "n_agencias": "N° agencias",
                        "agencias": "Agencias Evaluadoras",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    slug_entidad = re.sub(r"[^a-z0-9]+", "-", entidad_seleccionada.lower()).strip("-") or "entidad"
    st.download_button(
        label="Descargar reporte de la entidad en Excel",
        data=construir_reporte_excel(
            entidad_seleccionada,
            df_historico,
            df_mensual,
            df_indicadores,
            modelo_elegido,
            df_ml=df_ml,
            df_xgb=df_xgb,
        ),
        file_name=f"reporte_{slug_entidad}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()

    # Predicción con los modelos de ML del pipeline nuevo
    clave_sel = _clave(entidad_seleccionada)
    st.subheader(f"Predicción con modelos de ML - {entidad_seleccionada}")
    fila_ml = df_proy[df_proy["clave"] == clave_sel] if not df_proy.empty else pd.DataFrame()

    if df_proy.empty:
        st.info("Corre `python ml/04_entrenar_comparar.py` para generar las predicciones de los modelos de ML.")
    elif fila_ml.empty:
        st.info(
            "Esta entidad no tiene clasificación en el último semestre, así que los modelos no generan "
            "una predicción para ella."
        )
    else:
        f_ml = fila_ml.iloc[0]
        modelos_ml = _modelos_en_proyeccion(df_proy)
        prox_ml = _prox_periodo(f_ml["periodo"])
        votos = pd.Series([f_ml[f"cambio__{m}"] for m in modelos_ml]).value_counts()

        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Categoría proyectada",
            f_ml.get(f"categoria__{MODELO_CATEGORIA}", "-"),
            help=f"Grupo de riesgo (A, B, C o D) para {prox_ml} según {MODELO_CATEGORIA}, el mejor modelo en esta tarea.",
        )
        c1.caption(f"Actual: {f_ml['categoria_actual']} · {prox_ml}")
        c2.metric(
            "Cambio esperado",
            votos.index[0],
            help="Lo que predice la mayoría de los modelos: baja, estable o sube.",
        )
        c2.caption(f"{votos.iloc[0]} de {len(modelos_ml)} modelos coinciden")
        col_baja = f"prob_baja__{MODELO_BAJA}"
        if col_baja in df_proy.columns:
            puesto = int(df_proy[col_baja].rank(ascending=False, method="min")[fila_ml.index[0]])
            c3.metric(
                "Riesgo de baja",
                f"{f_ml[col_baja]:.2f}",
                help=(
                    f"Puntaje de {MODELO_BAJA} (el mejor para detectar bajas). Sirve para ordenar entidades: "
                    "como se entrenó con pesos de clase, no es una probabilidad calibrada."
                ),
            )
            c3.caption(f"Puesto {puesto} de {len(df_proy)} entidades")

        tabla_ml = pd.DataFrame(
            {
                "Modelo": modelos_ml,
                "Categoría proyectada": [f_ml[f"categoria__{m}"] for m in modelos_ml],
                "Cambio proyectado": [f_ml[f"cambio__{m}"] for m in modelos_ml],
                "Puntaje de baja": [f_ml[f"prob_baja__{m}"] for m in modelos_ml],
            }
        )
        with st.expander("Ver la predicción de cada modelo"):
            st.dataframe(tabla_ml, width="stretch", hide_index=True)
            st.caption(
                f"Modelos entrenados con datos hasta {f_ml['periodo']} usando el grupo de variables compacto "
                "(historia del rating + indicadores financieros clave)."
            )

    st.divider()

    # Indicadores financieros
    st.subheader(f"Contexto financiero - {entidad_seleccionada}")

    ind_ent = pd.DataFrame()
    if not df_panel.empty:
        tipo_sel = tipos_ent.get(clave_sel)
        ind_ent = df_panel[(df_panel["clave"] == clave_sel) & (df_panel["tipo"] == tipo_sel)]

    if not ind_ent.empty:
        st.markdown(f"Indicadores mensuales reportados a la SBS ({tipo_sel}). Fuente: boletines de indicadores financieros.")
        disponibles = [i for i in NOMBRE_INDICADOR if i in set(ind_ent["indicador"])]
        por_defecto = [i for i in ["rcg", "morosidad", "roe"] if i in disponibles]
        elegidos = st.multiselect(
            "Indicadores a graficar:",
            options=disponibles,
            default=por_defecto,
            format_func=lambda i: NOMBRE_INDICADOR[i],
        )
        # mediana de su tipo de entidad para comparar con sus pares
        pares = (
            df_panel[(df_panel["tipo"] == tipo_sel) & (df_panel["indicador"].isin(elegidos))]
            .groupby(["fecha", "indicador"], as_index=False)["valor"].median()
        )
        for ind in elegidos:
            serie = ind_ent[ind_ent["indicador"] == ind][["fecha", "valor"]].assign(Serie=entidad_seleccionada)
            med = pares[pares["indicador"] == ind][["fecha", "valor"]].assign(Serie=f"Mediana {tipo_sel}")
            datos = pd.concat([serie, med], ignore_index=True)
            grafico_ind = (
                alt.Chart(datos)
                .mark_line(strokeWidth=2)
                .encode(
                    x=alt.X("fecha:T", title="Mes"),
                    y=alt.Y("valor:Q", title=NOMBRE_INDICADOR[ind], scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "Serie:N",
                        scale=alt.Scale(range=["#3b82f6", "#9ca3af"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    strokeDash=alt.StrokeDash("Serie:N", scale=alt.Scale(range=[[1, 0], [4, 3]]), legend=None),
                    tooltip=["fecha:T", "Serie", alt.Tooltip("valor:Q", format=".2f")],
                )
                .properties(height=260, title=NOMBRE_INDICADOR[ind])
            )
            st.altair_chart(grafico_ind, width="stretch")
    elif df_indicadores.empty:
        st.info(
            "Ejecuta `parser_indicadores_final.py` para generar `indicadores_historico.csv` "
            "y mostrar los indicadores financieros."
        )
    else:
        entidad_query = _limpiar_texto_cruce(entidad_seleccionada)
        mascara_entidad = df_indicadores["entidad"].apply(
            lambda x: (
                entidad_query in _limpiar_texto_cruce(x) or _limpiar_texto_cruce(x) in entidad_query
                if _limpiar_texto_cruce(x)
                else False
            )
        )
        ind_entidad = df_indicadores[mascara_entidad].copy()

        if ind_entidad.empty:
            st.info(f"No hay indicadores financieros cargados para **{entidad_seleccionada}** (disponible para Banca Múltiple).")
        else:
            palabras_clave = [
                "ROE",
                "RENTABILIDAD PATRIMONIAL",
                "CAPITAL GLOBAL",
                "UTILIDAD NETA ANUALIZADA / PATRIMONIO PROMEDIO",
            ]
            mascara_ind = ind_entidad["indicador"].str.upper().str.contains("|".join(palabras_clave))
            df_plot = ind_entidad[mascara_ind].copy()

            if df_plot.empty:
                st.write("No se encontraron los ratios de ROE o Capital Global para esta entidad.")
            else:
                df_plot["indicador_agrupado"] = df_plot["indicador"].apply(_unificar_indicador)

                df_solvencia = df_plot[df_plot["indicador_agrupado"] == "Ratio de Capital Global (%)"]
                if not df_solvencia.empty:
                    st.altair_chart(
                        _grafico_indicador(df_solvencia, "Solvencia (Ratio de Capital Global)", "#3b82f6", "#93c5fd"),
                        width="stretch",
                    )
                else:
                    st.write("Datos de solvencia no disponibles.")

                st.divider()

                df_roe = df_plot[df_plot["indicador_agrupado"] == "ROE (%)"]
                if not df_roe.empty:
                    st.altair_chart(
                        _grafico_indicador(df_roe, "Rentabilidad (ROE)", "#93c5fd", "#dc2626"),
                        width="stretch",
                    )
                else:
                    st.write("Datos de rentabilidad no disponibles.")

    # Resumen global
    st.divider()
    st.subheader("Panorama global del sistema financiero")

    st.download_button(
        label="Descargar reporte general en Excel",
        data=construir_reporte_general(
            df_historico, df_mensual, df_indicadores, modelo_elegido, df_ml=df_ml, df_xgb=df_xgb
        ),
        file_name="reporte_general_sbs.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    with st.expander(f"Ver proyecciones de todas las entidades ({nombre_modelo})"):
        if "XGBoost" in modelo_elegido and not df_xgb.empty:
            st.markdown("Proyecciones generadas con **XGBoost**.")
            df_global = (
                df_xgb[["entidad", "Ultimo_Periodo_Real", "Proyeccion_Septiembre_2026", "prediccion_num"]]
                .sort_values(by="prediccion_num", ascending=False)
                .rename(
                    columns={
                        "entidad": "Entidad Financiera",
                        "Ultimo_Periodo_Real": "Último Dato Real",
                        "Proyeccion_Septiembre_2026": "Proyección XGBoost (Próx. Periodo)",
                    }
                )
            )
            st.dataframe(
                df_global[["Entidad Financiera", "Último Dato Real", "Proyección XGBoost (Próx. Periodo)"]],
                width="stretch",
                hide_index=True,
            )
        elif "Regresión Logística" in modelo_elegido and not df_ml.empty:
            st.markdown("Proyecciones generadas con **Regresión Logística**.")
            df_global = (
                df_ml[["entidad", "Ultimo_Periodo_Real", "Proyeccion_Septiembre_2026", "prediccion_num"]]
                .sort_values(by="prediccion_num", ascending=False)
                .rename(
                    columns={
                        "entidad": "Entidad Financiera",
                        "Ultimo_Periodo_Real": "Último Dato Real",
                        "Proyeccion_Septiembre_2026": "Proyección ML (Próx. Periodo)",
                    }
                )
            )
            st.dataframe(
                df_global[["Entidad Financiera", "Último Dato Real", "Proyección ML (Próx. Periodo)"]],
                width="stretch",
                hide_index=True,
            )
        else:
            st.markdown("Proyecciones generadas con **Suavizado Exponencial (EWMA)**.")
            df_global = (
                df_historico[["entidad", "ultimo_periodo", "calificacion_historica_letra", "calificacion_historica_num"]]
                .sort_values(by="calificacion_historica_num", ascending=False)
                .rename(
                    columns={
                        "entidad": "Entidad Financiera",
                        "ultimo_periodo": "Último Dato Real",
                        "calificacion_historica_letra": "Proyección EWMA (Próx. Periodo)",
                    }
                )
            )
            st.dataframe(
                df_global[["Entidad Financiera", "Último Dato Real", "Proyección EWMA (Próx. Periodo)"]],
                width="stretch",
                hide_index=True,
            )

    # Ranking de riesgo de baja con el mejor modelo para esa tarea
    col_baja = f"prob_baja__{MODELO_BAJA}"
    if not df_proy.empty and col_baja in df_proy.columns:
        st.markdown(f"#### Entidades con mayor riesgo de baja ({MODELO_BAJA})")
        tipos_filtro = st.multiselect(
            "Tipo de entidad:", sorted(df_proy["tipo"].unique()), default=sorted(df_proy["tipo"].unique())
        )
        ranking = (
            df_proy[df_proy["tipo"].isin(tipos_filtro)]
            .sort_values(col_baja, ascending=False)
            .assign(**{"Puntaje de baja": lambda d: d[col_baja].round(3)})
            .rename(
                columns={
                    "entidad": "Entidad",
                    "tipo": "Tipo",
                    "categoria_actual": "Categoría actual",
                    f"cambio__{MODELO_BAJA}": "Cambio proyectado",
                }
            )
        )
        st.dataframe(
            ranking[["Entidad", "Tipo", "Categoría actual", "Cambio proyectado", "Puntaje de baja"]].head(15),
            width="stretch",
            hide_index=True,
            column_config={
                "Puntaje de baja": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")
            },
        )
        st.caption(
            "El puntaje sirve para priorizar qué entidades revisar. En la validación 2018-2026 este modelo "
            "ordenó las bajas unas 4 veces mejor que el azar (PR-AUC 0.29 frente a 0.066)."
        )

    # Comparación de modelos (validación temporal)
    if not df_met_cat.empty or not df_met_cam.empty:
        with st.expander("Ver comparación de modelos (validación 2018-2026)"):
            st.markdown(
                "Validación con ventana expansiva: cada semestre desde 2018 se predice entrenando solo con "
                "semestres anteriores. Grupos de variables: **rating** (solo historia de la nota), "
                "**indicadores** (solo financieros), **completo** (todo) y **compacto** (rating + indicadores clave)."
            )
            cols_m = ["modelo", "variables", "accuracy", "balanced_accuracy", "macro_f1"]
            tab_cat, tab_cam = st.tabs(["Categoría (A/B/C/D)", "Cambio (baja/estable/sube)"])
            with tab_cat:
                if not df_met_cat.empty:
                    st.dataframe(df_met_cat[cols_m + ["pr_auc_D"]].round(3), width="stretch", hide_index=True)
                ruta_img = os.path.join(PATH_RESULTADOS, "matrices_confusion_categoria.png")
                if os.path.exists(ruta_img):
                    st.image(ruta_img)
            with tab_cam:
                if not df_met_cam.empty:
                    st.dataframe(df_met_cam[cols_m + ["pr_auc_baja"]].round(3), width="stretch", hide_index=True)
                ruta_img = os.path.join(PATH_RESULTADOS, "matrices_confusion_cambio.png")
                if os.path.exists(ruta_img):
                    st.image(ruta_img)


if __name__ == "__main__":
    main()
