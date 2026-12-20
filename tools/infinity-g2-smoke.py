"""Exercise the local desktop viewer, refresh, dual and casual G2 controllers."""
import argparse
from playwright.sync_api import sync_playwright

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--port", type=int, default=8018)
args = cli.parse_args()
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 960})
    errors = []
    page.route("https://**/*", lambda route: route.abort())
    page.on("pageerror", lambda error: errors.append(str(error)))
    origin = f"http://127.0.0.1:{args.port}/?lang=zh&"

    def ready():
        page.wait_for_function("""window.__kf?.infinity?.ready &&
            __kf.infinity.controllers.some(c => c.last?.guide?.visits > 0)""", timeout=30000)
        assert not errors, errors
        print(page.locator("#name-0").inner_text(), page.locator("#name-1").inner_text(),
              page.evaluate("__kf.infinity.controllers.map(c => [c.last?.guide?.visits,c.pilot.native])"))

    try:
        page.goto(origin + "left=infinity_g2&right=hybrid_night2", wait_until="domcontentloaded")
        ready()
        page.reload(wait_until="domcontentloaded")
        ready()
        assert page.locator("#infinity-vision").get_attribute("aria-pressed") != "true"
        page.locator("#infinity-vision").click()
        page.wait_for_function("document.querySelector('#infinity-telemetry').innerText.includes('PUCT')")
        print(page.locator("#infinity-telemetry").inner_text())
        page.goto(origin + "left=infinity_guide&right=infinity_g2", wait_until="domcontentloaded")
        ready()
        page.wait_for_function("""__kf.infinity.controllers.length===2 &&
            __kf.infinity.controllers.every(c => c.last?.guide)""")
        assert page.locator("#name-0").inner_text().strip() == "Infinity G1"
        assert page.locator("#name-1").inner_text().strip() == "Infinity G2"
        page.goto(origin + "opponent=infinity_g2", wait_until="domcontentloaded")
        ready()
        assert page.locator("#ranked-start").is_disabled()
        assert not errors, errors
    finally:
        browser.close()
