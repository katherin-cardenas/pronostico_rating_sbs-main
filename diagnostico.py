"""
Script de verificación para comparar la respuesta HTTP cruda del portal SBS
entre dos periodos distintos (2012 - MARZO vs 2026 - SEPTIEMBRE).
"""

import re
from playwright.sync_api import sync_playwright

URL_RESUMEN = "https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx"
PATRON_PERIODO = re.compile(r"^\d{4}\s*-\s*[A-ZÁÉÍÓÚ]+$")


def _localizar_select_periodo(page):
    selects = page.locator("select")
    for i in range(selects.count()):
        opciones = [o.strip() for o in selects.nth(i).locator("option").all_text_contents()]
        if any(PATRON_PERIODO.match(o) for o in opciones):
            return selects.nth(i)
    raise RuntimeError("No se encontró el selector de periodo")


def consultar_y_capturar_respuesta(page, etiqueta_periodo: str) -> str:
    select_periodo = _localizar_select_periodo(page)
    select_periodo.select_option(label=etiqueta_periodo)

    with page.expect_response(
        lambda r: r.url == URL_RESUMEN and r.request.method == "POST",
        timeout=15000,
    ) as response_info:
        page.get_by_role("button", name="Consultar").click()

    response = response_info.value
    page.wait_for_load_state("networkidle", timeout=15000)
    return response.text()


def extraer_fragmento_banco_credito(respuesta: str) -> str:
    idx = respuesta.upper().find("BANCO DE CREDITO")
    if idx == -1:
        return "(no se encontró 'BANCO DE CREDITO' en la respuesta)"
    return respuesta[max(0, idx - 50): idx + 400]


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()
        page.goto(URL_RESUMEN, timeout=30000)
        page.wait_for_function("document.querySelectorAll('select').length > 0", timeout=15000)

        print("Consultando 2012 - MARZO...")
        resp_2012 = consultar_y_capturar_respuesta(page, "2012 - MARZO")
        print(f"Longitud: {len(resp_2012)} caracteres")

        print("\nConsultando 2026 - SEPTIEMBRE...")
        resp_2026 = consultar_y_capturar_respuesta(page, "2026 - SEPTIEMBRE")
        print(f"Longitud: {len(resp_2026)} caracteres")

        iguales = "Sí" if resp_2012 == resp_2026 else "No"
        print(f"\nRespuestas idénticas: {iguales}")

        print("\n--- Fragmento 'BANCO DE CREDITO' (2012 - MARZO) ---")
        print(extraer_fragmento_banco_credito(resp_2012))

        print("\n--- Fragmento 'BANCO DE CREDITO' (2026 - SEPTIEMBRE) ---")
        print(extraer_fragmento_banco_credito(resp_2026))

        browser.close()


if __name__ == "__main__":
    main()
