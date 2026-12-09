"""
Descarga individual de un reporte de indicadores financieros (Banca Múltiple - 2401)
desde el portal de la SBS para inspección de estructura.
"""

from __future__ import annotations

import logging
from pathlib import Path

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sbs_indicadores")

RAW_DIR = Path("data/raw/indicadores_financieros")
RAW_DIR.mkdir(parents=True, exist_ok=True)

COD_REPORTE = "2401"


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


if __name__ == "__main__":
    ruta = descargar_indicador(2026, "Marzo", "ma")
    if ruta:
        print(f"Archivo descargado en: {ruta}")
    else:
        print("No se pudo descargar el archivo.")
