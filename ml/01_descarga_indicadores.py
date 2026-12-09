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
LEGADO_BANCOS = Path("data/raw/indicadores_financieros")


def url(codigo: str, anio: int, mes: int) -> str:
    # patron fijo de rutas en la intranet de la sbs (ej. .../2024/Marzo/B-2401-ma2024.XLS)
    return f"{BASE}/{anio}/{MESES[mes - 1]}/{codigo}-{CODIGOS_MES[mes - 1]}{anio}.XLS"


def copiar_legado(dest: Path, anio: int, mes: int) -> bool:
    # si ya teniamos los excel de bancos descargados de antes, los copiamos para no pedirlos de nuevo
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
    
    # hasta 3 intentos por si la web de la sbs se queda colgada o corta la conexion
    for intento in range(3):
        try:
            r = client.get(url(codigo, anio, mes), timeout=40)
            # validamos peso > 1KB porque a veces devuelve una pagina html de error con status 200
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
    # permite pasar rango de años y codigos por consola; si no, baja todo desde 2012
    args = sys.argv[1:]
    anio_ini = int(args[0]) if len(args) > 0 else 2012
    anio_fin = int(args[1]) if len(args) > 1 else date.today().year
    codigos = args[2:] or list(BOLETINES)

    hoy = date.today()
    resumen = {c: {"ok": 0, "ya": 0, "copiado": 0, "falta": []} for c in codigos}
    
    # verify=False porque el certificado SSL de intranet2.sbs suele tirar error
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
                        time.sleep(0.3)  # pequeña pausa para que no nos bloqueen la ip

    print("\nResumen:")
    for codigo, r in resumen.items():
        print(f"  {codigo}: nuevos={r['ok']} copiados={r['copiado']} existentes={r['ya']} faltan={len(r['falta'])}")
        if r["falta"]:
            print("     faltan:", ", ".join(r["falta"][:12]), "..." if len(r["falta"]) > 12 else "")
    print("\nSiguiente paso: python ml/02_procesar_indicadores.py")


if __name__ == "__main__":
    main()