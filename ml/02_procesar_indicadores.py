# Paso 2: lee todos los excel descargados y arma un solo panel
# Salida: data/processed/indicadores_panel.csv (fecha, tipo, entidad, indicador, valor)
# Los nombres de los indicadores cambian entre años y tipos, por eso se pasan a un nombre fijo

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from sbs_comun import (BOLETINES, INDICADORES, MESES, clave_entidad,
                       indicador_canonico, indicadores_por_entidad)

warnings.filterwarnings("ignore")
RAW = Path("data/raw/indicadores_todos")
LEGADO_BANCOS = Path("data/raw/indicadores_financieros")
SALIDA = Path("data/processed/indicadores_panel.csv")


def leer_excel(ruta: Path) -> dict[str, pd.DataFrame]:
    # algunos .XLS de la SBS en realidad son .xlsx
    for engine in (None, "openpyxl", "xlrd"):
        try:
            return pd.read_excel(ruta, sheet_name=None, header=None, engine=engine)
        except Exception:
            continue
    raise ValueError(f"No se pudo leer {ruta}")


def archivos() -> list[tuple[str, str, Path]]:
    salida = []
    for codigo in BOLETINES:
        for f in sorted((RAW / codigo).glob("*.xls")):
            salida.append((codigo, f.stem, f))
    if not any(c == "B-2401" for c, _, _ in salida) and LEGADO_BANCOS.exists():
        for f in sorted(LEGADO_BANCOS.glob("*.xls")):
            m = re.match(r"(\d{4})_(\w+)", f.stem)
            if m and m.group(2) in MESES:
                salida.append(("B-2401", f"{m.group(1)}-{MESES.index(m.group(2)) + 1:02d}", f))
    return salida


def main():
    lista = archivos()
    if not lista:
        raise SystemExit("No hay archivos. Corran primero: python ml/01_descarga_indicadores.py")

    filas, sin_mapear, errores = [], {}, []
    for codigo, fecha, ruta in lista:
        try:
            hojas = leer_excel(ruta)
        except ValueError as e:
            errores.append(str(e))
            continue
        registros = []
        for df in hojas.values():
            registros = indicadores_por_entidad(df)
            if registros:
                break
        for reg in registros:
            canon = indicador_canonico(reg["indicador"])
            if canon is None:
                sin_mapear[reg["indicador"]] = sin_mapear.get(reg["indicador"], 0) + 1
                continue
            filas.append({"fecha": fecha, "tipo": BOLETINES[codigo], "entidad_ind": reg["entidad"],
                          "indicador": canon, "valor": reg["valor"]})

    panel = pd.DataFrame(filas)
    # quitamos los totales del sistema
    panel = panel[~panel["entidad_ind"].str.contains(r"total|promedio|sistema", case=False, regex=True)]
    panel["clave"] = panel["entidad_ind"].map(clave_entidad)
    # si un indicador sale repetido nos quedamos con el primero
    panel = panel.drop_duplicates(["fecha", "tipo", "clave", "indicador"], keep="first")
    panel = panel[["fecha", "tipo", "entidad_ind", "clave", "indicador", "valor"]].sort_values(
        ["tipo", "clave", "fecha", "indicador"])
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(SALIDA, index=False, encoding="utf-8-sig")

    print(f"Archivos leídos: {len(lista) - len(errores)} | errores: {len(errores)}")
    print(f"Guardado {SALIDA}: {len(panel):,} filas")
    print("\nCobertura (meses con datos) por tipo:")
    print(panel.groupby("tipo").agg(meses=("fecha", "nunique"), entidades=("clave", "nunique"),
                                    desde=("fecha", "min"), hasta=("fecha", "max")).to_string())
    print("\nCobertura por indicador (% de filas entidad-mes con dato):")
    base = panel.groupby(["tipo", "fecha", "clave"]).ngroups
    cob = panel.groupby(["tipo", "indicador"]).size().unstack(0).reindex(INDICADORES)
    print((cob / panel.groupby("tipo").apply(lambda g: g.groupby(["fecha", "clave"]).ngroups) * 100)
          .round(0).to_string())
    if sin_mapear:
        top = sorted(sin_mapear.items(), key=lambda kv: -kv[1])[:15]
        print("\nIndicadores no usados más frecuentes (agreguen reglas en sbs_comun.py si les sirven):")
        for nombre, n in top:
            print(f"  {n:5d}  {nombre}")
    _ = base


if __name__ == "__main__":
    main()
