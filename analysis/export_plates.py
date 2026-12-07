"""Export every benchmark plate of site/screenshots.html as a 2x (Retina) PNG.

Serves site/ on a local port, opens the page in headless Chromium at device scale factor 2,
then screenshots each `.plate-frame` once per toggle state (pill button). Output names match
the in-page "Exporter PNG 2x Retina" button.

    uv run python analysis/export_plates.py            # -> site/exports/*.png
    uv run python analysis/export_plates.py --only 01  # a single plate
"""

from __future__ import annotations

import argparse
import functools
import http.server
import re
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
SITE = REPO / "site"


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

    handler = functools.partial(Quiet, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=SITE / "exports")
    ap.add_argument("--only", default="", help="plate prefix, e.g. 01")
    ap.add_argument("--width", type=int, default=1228, help="CSS viewport width")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    httpd, port = serve(SITE)
    saved: list[Path] = []
    errors: list[str] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": args.width, "height": 1000}, device_scale_factor=2)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(f"http://127.0.0.1:{port}/screenshots.html", wait_until="networkidle")
            page.wait_for_function("window.__PLATES_READY === true", timeout=20000)
            page.add_style_tag(content=".studio-nav{position:static!important}")
            for section in page.query_selector_all("section[data-plate]"):
                plate = section.get_attribute("data-plate") or "plate"
                if args.only and not plate.startswith(args.only):
                    continue
                frame = section.query_selector(".plate-frame")
                buttons = section.query_selector_all(".pill-group .pill-btn")
                states = buttons or [None]
                for btn in states:
                    suffix = ""
                    if btn is not None:
                        btn.click()
                        page.wait_for_timeout(120)
                        suffix = "_" + slug(btn.get_attribute("data-view") or btn.inner_text())
                    path = args.out / f"holo-optimise_plate-{plate}{suffix}@2x.png"
                    frame.screenshot(path=str(path))
                    saved.append(path)
                if buttons:
                    buttons[0].click()
            browser.close()
    finally:
        httpd.shutdown()

    for p in saved:
        print(p.relative_to(REPO))
    if errors:
        print("Page errors:")
        for e in errors:
            print("  ", e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
