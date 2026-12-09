"""
Descarga de indicadores financieros (Banca Múltiple - reporte 2401) desde la SBS.

Patrón de URL:
    https://intranet2.sbs.gob.pe/estadistica/financiera/{anio}/{MesNombre}/B-2401-{abrev}{anio}.XLS
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sbs_indicadores")

RAW_DIR = Path("data/raw/indicadores_financieros")
RAW_DIR.mkdir(parents=True, exist_ok=True)

COD_REPORTE = "2401"

MESES = [
    ("Enero", "en"),
    ("Febrero", "fe"),
    ("Marzo", "ma"),
    ("Abril", "ab"),
    ("Mayo", "my"),
    ("Junio", "jn"),
    ("Julio", "jl"),
    ("Agosto", "ag"),
    ("Setiembre", "se"),
    ("Octubre", "oc"),
    ("Noviembre", "no"),
    ("Diciembre", "di"),
]


def construir_url(anio: int, mes_nombre: str, abrev: str) -> str:
    return (
        f"https://intranet2.sbs.gob.pe/estadistica/financiera/"
        f"{anio}/{mes_nombre}/B-{COD_REPORTE}-{abrev}{anio}.XLS"
    )


def descargar_indicador(anio: int, mes_nombre: str, abrev: str) -> Path | None:
    dest = RAW_DIR / f"{anio}_{mes_nombre}.xls"
    if dest.exists():
        return dest

    url = construir_url(anio, mes_nombre, abrev)
    try:
        with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, verify=False) as client:
            resp = client.get(url, timeout=30, follow_redirects=True)
        if resp.status_code != 200 or len(resp.content) < 1000:
            log.warning(
                "Sin archivo válido para %s %s (%s, %d bytes)",
                mes_nombre,
                anio,
                resp.status_code,
                len(resp.content),
            )
            return None
        dest.write_bytes(resp.content)
        log.info("Descargado: %s (%d bytes)", dest.name, len(resp.content))
        return dest
    except httpx.HTTPError as e:
        log.warning("Error descargando %s %s: %s", mes_nombre, anio, e)
        return None


def descargar_historico(anio_inicio: int, anio_fin: int) -> list[Path]:
    descargados = []
    fallidos = []
    for anio in range(anio_inicio, anio_fin + 1):
        for mes_nombre, abrev in MESES:
            ruta = descargar_indicador(anio, mes_nombre, abrev)
            if ruta:
                descargados.append(ruta)
            else:
                fallidos.append((anio, mes_nombre))

    log.info("Descargados: %d | Fallidos: %d", len(descargados), len(fallidos))
    if fallidos:
        log.warning("Periodos sin archivo válido: %s", fallidos)
    return descargados


def probar_abreviaturas(anio: int, mes_nombre: str, candidatos: list[str]) -> str | None:
    for abrev in candidatos:
        url = construir_url(anio, mes_nombre, abrev)
        try:
            with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, verify=False) as client:
                resp = client.get(url, timeout=15, follow_redirects=True)
            if resp.status_code == 200 and len(resp.content) > 1000:
                log.info("Abreviatura válida para %s: '%s'", mes_nombre, abrev)
                return abrev
            log.info("  '%s' -> status %s (%d bytes)", abrev, resp.status_code, len(resp.content))
        except httpx.HTTPError as e:
            log.info("  '%s' -> error %s", abrev, e)

    log.warning("Ninguna abreviatura funcionó para %s", mes_nombre)
    return None


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "probar_abreviaturas":
        anio_prueba = 2023
        candidatos = {
            "Febrero": ["fb", "fe", "f2"],
            "Setiembre": ["st", "se", "s9", "sp"],
            "Diciembre": ["dc", "di", "d1"],
        }
        for mes_nombre, cands in candidatos.items():
            print(f"\n--- {mes_nombre} {anio_prueba} ---")
            probar_abreviaturas(anio_prueba, mes_nombre, cands)
    elif len(sys.argv) >= 4 and sys.argv[1] == "historico":
        anio_inicio, anio_fin = int(sys.argv[2]), int(sys.argv[3])
        descargar_historico(anio_inicio, anio_fin)
    else:
        ruta = descargar_indicador(2026, "Marzo", "ma")
        if ruta:
            print(f"Archivo descargado en: {ruta}")
            print(f"Parsear archivo: python parser_indicadores_final.py {ruta}")
            print("Descarga histórica: python descarga_indicadores.py historico 2015 2026")
        else:
            print("No se pudo descargar el archivo de prueba.")
