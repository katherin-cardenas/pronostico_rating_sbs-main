# Paso 1: descarga de indicadores financieros de la SBS
# Boletines: B-2401 (bancos), B-3301 (financieras), C-1301 (cajas municipales), C-2301 (cajas rurales)
# Se guardan en data/raw/indicadores_todos/{codigo}/{AAAA-MM}.xls
# Uso: python ml/01_descarga_indicadores.py            -> 2012 hasta hoy
#      python ml/01_descarga_indicadores.py 2015 2026  -> solo ese rango de años
# Si el archivo ya existe no se vuelve a descargar. Para bancos se reusan los de data/raw/indicadores_financieros

from __future__ import annotations

import shutil
import sys
import time
from datetime import date
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from sbs_comun import BOLETINES, CODIGOS_MES, MESES

BASE = "https://intranet2.sbs.gob.pe/estadistica/financiera"
DESTINO = Path("data/raw/indicadores_todos")
LEGADO_BANCOS = Path("data/raw/indicadores_financieros")  # los que ya teníamos de bancos


def url(codigo: str, anio: int, mes: int) -> str:
    return f"{BASE}/{anio}/{MESES[mes - 1]}/{codigo}-{CODIGOS_MES[mes - 1]}{anio}.XLS"


def copiar_legado(dest: Path, anio: int, mes: int) -> bool:
    origen = LEGADO_BANCOS / f"{anio}_{MESES[mes - 1]}.xls"
    if origen.exists():
        shutil.copy(origen, dest)
        return True
    return False


def descargar(client: httpx.Client, codigo: str, anio: int, mes: int) -> str:
    carpeta = DESTINO / codigo
    carpeta.mkdir(parents=True, exist_ok=True)
    dest = carpeta / f"{anio}-{mes:02d}.xls"
    if dest.exists():
        return "ya"
    if codigo == "B-2401" and copiar_legado(dest, anio, mes):
        return "copiado"
    for intento in range(3):
        try:
            r = client.get(url(codigo, anio, mes), timeout=40)
            if r.status_code == 200 and len(r.content) > 1000:
                dest.write_bytes(r.content)
                return "ok"
            return f"http {r.status_code}"
        except httpx.HTTPError as e:
            if intento == 2:
                return f"error {type(e).__name__}"
            time.sleep(2 * (intento + 1))
    return "error"


def main():
    args = sys.argv[1:]
    anio_ini = int(args[0]) if len(args) > 0 else 2012
    anio_fin = int(args[1]) if len(args) > 1 else date.today().year
    codigos = args[2:] or list(BOLETINES)

    hoy = date.today()
    resumen = {c: {"ok": 0, "ya": 0, "copiado": 0, "falta": []} for c in codigos}
    # verify=False porque el certificado de la SBS da error a veces
    with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True, verify=False) as client:
        for codigo in codigos:
            print(f"\n=== {codigo} ({BOLETINES.get(codigo, '?')}) ===")
            for anio in range(anio_ini, anio_fin + 1):
                for mes in range(1, 13):
                    if (anio, mes) > (hoy.year, hoy.month):
                        break
                    estado = descargar(client, codigo, anio, mes)
                    if estado in ("ok", "ya", "copiado"):
                        resumen[codigo][estado] += 1
                    else:
                        resumen[codigo]["falta"].append(f"{anio}-{mes:02d} ({estado})")
                    if estado == "ok":
                        print(f"  {anio}-{mes:02d} descargado")
                        time.sleep(0.3)  # pausa para no saturar la página

    print("\nResumen:")
    for codigo, r in resumen.items():
        print(f"  {codigo}: nuevos={r['ok']} copiados={r['copiado']} existentes={r['ya']} faltan={len(r['falta'])}")
        if r["falta"]:
            print("     faltan:", ", ".join(r["falta"][:12]), "..." if len(r["falta"]) > 12 else "")
    print("\nSiguiente paso: python ml/02_procesar_indicadores.py")


if __name__ == "__main__":
    main()
