"""
Parser de indicadores financieros de la SBS (Banca Múltiple - reporte 2401).
Permite procesar un archivo individual o consolidar todo un directorio en
data/processed/indicadores_historico.csv.
"""

from __future__ import annotations

import logging
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sbs_indicadores_parser")

FILA_BUSQUEDA_MAX = 15
_RE_ESPACIOS = re.compile(r"\s+")
_RE_NOTA_PIE = re.compile(r"(\*+|\d+/)\s*$")


def _es_encabezado_seccion(texto: str) -> bool:
    if not isinstance(texto, str):
        return False
    return texto.strip().isupper() and "/" not in texto


def normalizar_nombre_entidad(nombre: str) -> str:
    n = unicodedata.normalize("NFKC", nombre)
    n = _RE_ESPACIOS.sub(" ", n).strip()
    # Elimina marcadores de nota al pie encadenados al final (ej. "*** 1/")
    while True:
        n2 = _RE_NOTA_PIE.sub("", n).strip()
        if n2 == n:
            break
        n = n2
    return n


def _detectar_periodo(df: pd.DataFrame) -> str | None:
    for i in range(min(FILA_BUSQUEDA_MAX, len(df))):
        celda = df.iloc[i, 0]
        if isinstance(celda, pd.Timestamp) or (hasattr(celda, "year") and hasattr(celda, "month")):
            return pd.Timestamp(celda).strftime("%Y-%m")
        if isinstance(celda, str):
            m = re.search(r"(\d{4}-\d{2}-\d{2})", celda)
            if m:
                return pd.Timestamp(m.group(1)).strftime("%Y-%m")
    log.warning("No se detectó la fecha de corte en las primeras filas; periodo=None")
    return None


def _detectar_fila_entidades(df: pd.DataFrame) -> int:
    mejor_fila, mejor_conteo = None, -1
    for i in range(min(FILA_BUSQUEDA_MAX, len(df))):
        fila = df.iloc[i, 1:]
        conteo = fila.apply(lambda v: isinstance(v, str) and v.strip() != "").sum()
        if conteo > mejor_conteo:
            mejor_fila, mejor_conteo = i, conteo
    if mejor_fila is None or mejor_conteo < 1:
        raise ValueError("No se pudo detectar la fila de nombres de entidad en el archivo.")
    log.info("Fila de entidades detectada: %d (%d columnas con texto)", mejor_fila, mejor_conteo)
    return mejor_fila


def parsear_archivo_indicadores(ruta: Path) -> pd.DataFrame:
    xls = pd.ExcelFile(ruta)
    df = pd.read_excel(xls, sheet_name=xls.sheet_names[0], header=None)
    ncols = df.shape[1]

    periodo = _detectar_periodo(df)
    fila_entidades = _detectar_fila_entidades(df)

    # Columnas vacias en fila_entidades actuan como etiquetas de indicador; el resto son entidades
    columnas_etiqueta = [0]
    columna_entidad_de = {}
    etiqueta_actual = 0
    for c in range(1, ncols):
        valor_entidad = df.iloc[fila_entidades, c]
        if pd.isna(valor_entidad) or not isinstance(valor_entidad, str) or valor_entidad.strip() == "":
            columnas_etiqueta.append(c)
            etiqueta_actual = c
        else:
            columna_entidad_de[c] = etiqueta_actual

    entidades = {c: df.iloc[fila_entidades, c] for c in columna_entidad_de}
    log.info("Columnas etiqueta: %s | Columnas entidad: %s", columnas_etiqueta, list(columna_entidad_de))

    registros = []
    seccion_actual = {c: None for c in columnas_etiqueta}

    for i in range(fila_entidades + 1, len(df)):
        for col_lbl in columnas_etiqueta:
            etiqueta = df.iloc[i, col_lbl]
            if pd.isna(etiqueta) or not isinstance(etiqueta, str):
                continue
            if _es_encabezado_seccion(etiqueta):
                seccion_actual[col_lbl] = etiqueta.strip()
                continue

            for col_dato, col_lbl_de in columna_entidad_de.items():
                if col_lbl_de != col_lbl:
                    continue
                entidad = entidades.get(col_dato)
                if pd.isna(entidad):
                    continue
