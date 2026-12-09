from __future__ import annotations

import math
import numbers
import re
import unicodedata

# codigos de los reportes mensuales de la sbs segun el tipo de entidad
BOLETINES = {
    "B-2401": "Banco",
    "B-3301": "Financiera",
    "C-1301": "CMAC",
    "C-2301": "CRAC",
}

# mapeo para estandarizar como vienen los tipos en ratings_long.csv
TIPO_RATING = {
    "Banco": "Banco",
    "Financiera": "Financiera",
    "Caja Municipal de Ahorro y Crédito": "CMAC",
    "Caja Rural de Ahorro y Crédito": "CRAC",
}

MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto",
         "Setiembre", "Octubre", "Noviembre", "Diciembre"]
CODIGOS_MES = ["en", "fe", "ma", "ab", "my", "jn", "jl", "ag", "se", "oc", "no", "di"]

ESCALA = ["D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]


# regex para limpiar las llamadas a pie de pagina de los excel (ej. "1/", "2/") y asteriscos
_NOTA = re.compile(r"(?<![\d/])\d{1,2}/(?![\d/])")


def limpiar(texto) -> str:
    texto = _NOTA.sub(" ", str(texto)).replace("*", " ")
    return re.sub(r"\s+", " ", texto).strip()


def _numero(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and not math.isnan(x)


def _texto(x) -> bool:
    return isinstance(x, str) and x.strip() != ""


def indicadores_por_entidad(df) -> list[dict]:
    # lee la matriz cruda del excel de la sbs detectando donde empiezan los datos y donde estan las cabeceras
    df = df.reset_index(drop=True)
    filas, cols = df.shape
    primera = next((r for r in range(filas) if sum(_numero(v) for v in df.iloc[r]) >= 2), None)
    if not primera:
        return []
    
    # la fila con mas textos arriba de los numeros suele ser la de los nombres de las entidades
    encabezado = max(range(primera), key=lambda r: (sum(_texto(v) for v in df.iloc[r]), -r))
    debajo = df.iloc[encabezado + 1:]
    entidades = {c: limpiar(df.iat[encabezado, c]) for c in range(cols)
                 if _texto(df.iat[encabezado, c]) and any(_numero(v) for v in debajo.iloc[:, c])}
    etiquetas = [c for c in range(cols) if c not in entidades and any(_texto(v) for v in debajo.iloc[:, c])]
    if not etiquetas:
        return []

    seccion, salida = None, []
    for r in range(encabezado + 1, filas):
        textos = {c: df.iat[r, c] for c in etiquetas if _texto(df.iat[r, c])}
        valores = {c: df.iat[r, c] for c in entidades if _numero(df.iat[r, c])}
        
        # si la fila no tiene numeros, es el titulo de una seccion (ej. Liquidez, Solvencia)
        if not valores:
            if etiquetas[0] in textos:
                seccion = limpiar(textos[etiquetas[0]])
            continue
        
        # emparejamos cada valor con el texto mas cercano a su izquierda
        for c, v in valores.items():
            izquierda = [e for e in textos if e < c]
            if izquierda:
                salida.append({"entidad": entidades[c], "seccion": seccion,
                               "indicador": limpiar(textos[max(izquierda)]), "valor": float(v)})
    return salida


def sin_tildes(s) -> str:
    s = unicodedata.normalize("NFD", str(s).lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _norm_indicador(nombre: str) -> str:
    n = sin_tildes(nombre)
    n = re.sub(r"\(.*?\)", " ", n)  # quitamos notas con fechas entre parentesis
    n = n.replace("m.n.", "mn").replace("m. n.", "mn").replace("m.e.", "me").replace("m. e.", "me")
    
    # uniformizamos diferencias de redaccion entre boletines de bancos y cajas
    n = n.replace(" sobre ", " / ").replace("liquidez en ", "liquidez ")
    n = n.replace("operacion anualizados", "operacion")
    n = n.replace("utilidad anualizada", "utilidad neta anualizada").replace("anualizado /", "anualizados /")
    n = re.sub(r"\s*/\s*", " / ", n)
    return re.sub(r"\s+", " ", n).strip()


# reglas para mapear las variantes de texto a una clave corta fija
REGLAS_INDICADOR = [
    ("rcg", lambda n: n.startswith("ratio de capital global")),
    ("endeudamiento", lambda n: n.startswith("pasivo total / capital social y reservas")),
    ("morosidad", lambda n: n in ("creditos atrasados / creditos directos", "cartera atrasada / creditos directos")),
    ("mora_90", lambda n: n.startswith("creditos atrasados con mas de 90 dias")),
    ("refinanciados", lambda n: n.startswith("creditos refinanciados y reestructurados / creditos directos")),
    ("cartera_alto_riesgo", lambda n: "alto riesgo" in n and "ajustada" not in n),
    ("cobertura_provisiones", lambda n: n.startswith("provisiones / creditos atrasados")),
    ("eficiencia", lambda n: n.startswith("gastos de operacion / margen financiero total")),
    ("gastos_adm", lambda n: n.startswith("gastos de administracion anualizados /")),
    ("ingfin_ingtot", lambda n: n.startswith("ingresos financieros / ingresos totales")),
    ("ingfin_activo", lambda n: n.startswith("ingresos financieros anualizados / activo productivo")),
    ("roe", lambda n: n.startswith("utilidad neta anualizada / patrimonio promedio")),
    ("roa", lambda n: n.startswith("utilidad neta anualizada / activo promedio")),
    ("liquidez_mn", lambda n: n.startswith("ratio de liquidez mn")),
    ("liquidez_me", lambda n: n.startswith("ratio de liquidez me")),
    ("creditos_por_personal", lambda n: n.startswith("creditos directos / personal")
                                       or n.startswith("creditos directos / empleados")),
    ("depositos_creditos", lambda n: n.startswith("depositos / creditos directos")),
    ("adeudos_pasivo", lambda n: n.startswith("adeudos / pasivo total")),
]
INDICADORES = [r[0] for r in REGLAS_INDICADOR]


def indicador_canonico(nombre: str) -> str | None:
    n = _norm_indicador(nombre)
    for canon, regla in REGLAS_INDICADOR:
        if regla(n):
            return canon
    return None


# palabras genericas que volamos para quedarnos solo con el nombre distintivo de la entidad
_RUIDO = {
    "b", "bn", "banco", "bank", "cmac", "cmcp", "crac", "cr", "caja", "cajas", "financiera", "financ",
    "el", "la", "los", "del", "de", "peru", "s", "a", "sa", "en", "liquida", "liquid", "liquidacion",
    "con", "sucursales", "exterior", "municipal", "rural", "ahorro", "y", "of", "e",
}

# diccionario manual para entidades que cambiaron de razon social o vienen abreviadas distinto
ALIAS = {
    "bbva": "bbva", "continental": "bbva",
    "banbif": "interamericano finanzas", "interamericano finanzas": "interamericano finanzas",
    "santander cons": "santander consumer", "santander consumer": "santander consumer",
    "icbc": "icbc",
    "financiero": "pichincha",                   # paso a ser Banco Pichincha en 2019
    "azteca": "alfin",                           # paso a ser Alfin Banco en 2021
    "edyficar": "edyficar",
    "lima": "lima",                              # CMCP Lima / Caja Metropolitana
    "metropolitana lima": "lima",
    "cencosud scotia": "cencosud scotia", "cencosud": "cencosud scotia",
    "sr luren": "luren", "senor luren": "luren", "luren": "luren",
    "libertadore": "libertadores ayacucho", "libertadores ayacucho": "libertadores ayacucho",
    "libertadores": "libertadores ayacucho",
    "amerika": "amerika", "tfc": "tfc",
    "infinance xp": "infinance", "infinance": "infinance",
    "mitsui auto finance": "mitsui", "mitsui": "mitsui",
    "sipan": "sipan", "raiz": "raiz", "nacion": "nacion",
    "china": "bank china",
}


def clave_entidad(nombre: str) -> str:
    n = sin_tildes(nombre)
    n = re.sub(r"\(.*?\)?$", " ", n)  # sacamos aclaraciones al final tipo (en liquidacion)
    n = re.sub(r"\b(s\.a\.|s\.a|saa)\b", " ", n)
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    tokens = [t for t in n.split() if t not in _RUIDO]
    k = " ".join(tokens)
    if k in ALIAS:
        return ALIAS[k]
    # buscamos coincidencia parcial por si el alias viene acompanado de otra palabra
    for alias, destino in ALIAS.items():
        if alias and re.search(rf"\b{re.escape(alias)}\b", k):
            return destino
    return k


_MES_NUM = {"MARZO": 3, "SEPTIEMBRE": 9, "SETIEMBRE": 9}


def periodo_rating_a_fecha(periodo: str):
    # convierte strings como "2024 - MARZO" a tupla (2024, 3) para poder cruzar fechas
    m = re.match(r"(\d{4})\s*-\s*([A-ZÁÉÍÓÚ]+)", str(periodo).upper().strip())
    if not m:
        return None
    return int(m.group(1)), _MES_NUM.get(m.group(2))