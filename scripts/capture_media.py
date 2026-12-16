"""Screenshots and GIFs for the README (docs/media/), taken from the running project.

    uv run uvicorn src.api.main:app --port 8001      # in another terminal
    uv run --with playwright playwright install chromium
    uv run --with playwright python -m scripts.capture_media [swagger] [graph] [ci]

Playwright is used through `--with` and is not a project dependency. The Swagger capture
asks the real API (one /ask call, ~US$ 0.001); the graph capture uses the local Neo4j
Browser; the CI capture opens the public GitHub Actions page.
"""

from __future__ import annotations

import io
import sys
from collections.abc import Callable
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, ViewportSize, sync_playwright

MEDIA_DIR = Path("docs/media")
API_URL = "http://localhost:8001"
NEO4J_BROWSER_URL = "http://localhost:7474"
REPO = "LucasN5/Projeto-RAG-corporativo-com-busca-h-brida-reranking-e-GraphRAG"
QUESTION = "Qual contrato substituiu o C04 de vigilância, com qual fornecedor e por qual valor?"
VIEWPORT: ViewportSize = {"width": 1280, "height": 860}
GRAPH_VIEWPORT: ViewportSize = {"width": 1500, "height": 950}
GIF_WIDTH = 960


class Recorder:
    """Collects page screenshots as GIF frames, each with its own duration."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.frames: list[tuple[Image.Image, int]] = []

    def snap(self, duration_ms: int) -> None:
        image = Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")
        height = round(image.height * GIF_WIDTH / image.width)
        self.frames.append(
            (image.resize((GIF_WIDTH, height), Image.Resampling.LANCZOS), duration_ms)
        )

    def save_gif(self, path: Path) -> None:
        images = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f, _ in self.frames]
        images[0].save(
            path,
            save_all=True,
            append_images=images[1:],
            duration=[d for _, d in self.frames],
            loop=0,
            optimize=True,
        )


def swagger(page: Page) -> None:
    rec = Recorder(page)
    page.goto(f"{API_URL}/docs")
    page.wait_for_selector("#operations-default-ask_ask_post")
    rec.snap(1200)
    page.click("#operations-default-ask_ask_post .opblock-summary")
    page.click("button.try-out__btn")
    body = page.locator("textarea.body-param__text")
    body.fill("")
    rec.snap(800)
    payload = f'{{\n  "question": "{QUESTION}",\n  "k": 5\n}}'
    for i in range(0, len(payload) + 1, 6):
        body.fill(payload[:i])
        rec.snap(60)
    body.fill(payload)
    rec.snap(1000)
    page.click("button.execute")
    page.wait_for_timeout(300)
    rec.snap(1500)  # "executing": retrieval, reranking and the answer take ~10 s
    page.wait_for_selector(
        ".responses-wrapper .live-responses-table .response-col_status", timeout=120_000
    )
    page.get_by_text("Server response", exact=True).scroll_into_view_if_needed()
    page.evaluate("window.scrollBy(0, -20)")
    page.wait_for_timeout(500)
    rec.snap(7000)
    rec.save_gif(MEDIA_DIR / "ask-swagger.gif")
    page.locator(".live-responses-table").first.screenshot(path=str(MEDIA_DIR / "ask-response.png"))


GRAPH_QUERY = (
    "MATCH p=(:Person {name: 'Carlos Eduardo Lima'})<-[:APPROVED_BY]-(:Contract)"
    "-[:SUPPLIED_BY]->(:Supplier) RETURN p"
)


def dismiss_tips(page: Page) -> None:
    for name in ("Got it", "Dismiss"):
        button = page.get_by_role("button", name=name)
        if button.count():
            button.first.click()


def click_named(page: Page, name: str, fallback: tuple[int, int]) -> None:
    """Click a button by accessible name; icon buttons without one fall back to a position."""
    button = page.get_by_role("button", name=name)
    if button.count():
        button.first.click()
    else:
        page.mouse.click(*fallback)


def graph(page: Page) -> None:
    """Neo4j Browser: contracts Carlos approved and their suppliers (question q014)."""
    page.goto(
        f"{NEO4J_BROWSER_URL}/browser/?dbms=neo4j://localhost:7687&preselectAuthMethod=NO_AUTH"
    )
    page.wait_for_selector("text=Connect to instance")
    page.get_by_test_id("connection-form-submit").click()  # auth is off locally
    page.wait_for_selector(".cm-content")
    page.wait_for_timeout(2000)
    dismiss_tips(page)
    page.locator(".cm-content").first.click()
    page.keyboard.insert_text(GRAPH_QUERY)
    page.keyboard.press("Escape")  # close autocomplete
    page.keyboard.press("Control+Enter")
    page.wait_for_selector("text=Results overview")
    page.wait_for_timeout(3000)
    dismiss_tips(page)
    # Color nodes by type: every node also has the Entity label, which must lose priority.
    click_named(page, "Styling", fallback=(131, 48))
    page.wait_for_timeout(1000)
    entity = page.get_by_text("Entity", exact=True).first.bounding_box()
    if entity is not None:
        page.mouse.move(22, entity["y"] + entity["height"] / 2)
        page.mouse.down()
        for y in range(int(entity["y"]), 720, 20):
            page.mouse.move(22, y)
            page.wait_for_timeout(30)
        page.mouse.up()
    page.wait_for_timeout(1000)
    click_named(page, "Fullscreen", fallback=(1378, 148))
    page.wait_for_timeout(2000)
    page.mouse.move(560, 555)
    page.mouse.wheel(0, -350)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(MEDIA_DIR / "graph-neo4j.png"))
    shrink(MEDIA_DIR / "graph-neo4j.png", 1600)


def ci(page: Page) -> None:
    """The latest successful GitHub Actions run on main (public repo, no login)."""
    runs = page.request.get(
        f"https://api.github.com/repos/{REPO}/actions/workflows/ci.yml/runs",
        params={"branch": "main", "status": "success", "per_page": 1},
    ).json()
    page.goto(runs["workflow_runs"][0]["html_url"])
    page.wait_for_selector("text=retrieval quality gate")
    page.wait_for_timeout(2000)
    page.screenshot(
        path=str(MEDIA_DIR / "ci-run.png"),
        clip={"x": 0, "y": 170, "width": VIEWPORT["width"], "height": 660},
    )
    shrink(MEDIA_DIR / "ci-run.png", 1600)


def shrink(path: Path, width: int) -> None:
    image = Image.open(path)
    if image.width > width:
        height = round(image.height * width / image.width)
        image.resize((width, height), Image.Resampling.LANCZOS).save(path, optimize=True)


CAPTURES: dict[str, Callable[[Page], None]] = {"swagger": swagger, "graph": graph, "ci": ci}
SCALE = {"swagger": 1, "graph": 2, "ci": 2}
VIEWPORTS = {"swagger": VIEWPORT, "graph": GRAPH_VIEWPORT, "ci": VIEWPORT}


def main(argv: list[str]) -> int:
    names = argv or list(CAPTURES)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for name in names:
            page = browser.new_page(viewport=VIEWPORTS[name], device_scale_factor=SCALE[name])
            CAPTURES[name](page)
            page.close()
            print(f"{name}: saved to {MEDIA_DIR}/")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
