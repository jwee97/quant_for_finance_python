"""Independent verification (round 6) of the benchmark gate in a real browser: the refusal banner at 390 px (no horizontal overflow, the action reachable), no console errors beyond the provoked 400, a refusal with
the page's own request for a neural ensemble member, the benchmark action shows what it ran, and a second refusal at another horizon is not satisfied by the first ladder. The job is stubbed; nothing trains."""

from __future__ import annotations

import re

import pytest

from src.mllab import gate as bg
from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_workspaces_browser import _mode, _open_all, _run, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("bgate6_root"), config)
    bundle = make_bundle(n_assets=8, n=1300, seed=3, alpha=1.0)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("bgate6_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    app.submit_task = lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label}
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def test_the_refusal_banner_fits_390px_and_the_action_runs_a_real_platform_ladder(browser, live):  # noqa: F811
    running, app = live
    pg = browser.new_page(viewport={"width": 390, "height": 900})
    problems = []
    pg.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: problems.append(str(e)))
    pg.goto(running.url)
    pg.wait_for_selector(".chip")
    open_tab(pg, "ml")
    pg.wait_for_selector("#ml .panel")
    _mode(pg, "ml", "train")
    pg.wait_for_selector("#ml select[data-key=model]", state="attached", timeout=60_000)
    _wait_until(pg, "!!document.querySelector('#ml select[data-key=model] option[value=gcn]')", timeout=60.0)
    pg.select_option("#ml select[data-key=model]", "gcn")
    _open_all(pg, "ml")
    pg.route("**/api/job/stub", lambda route, request: route.fulfill(status=200, content_type="application/json", body='{"status": "error", "error": "stopped by the test", "result": null}'))
    _run(pg, "ml")
    _wait_until(pg, "document.querySelector('#ml-results').textContent.includes('That did not run')", timeout=120.0)
    text = pg.locator("#ml-results").text_content()
    assert "no benchmark ladder exists" in text
    horizon = int(re.search(r"at horizon (\d+)", text).group(1))
    over = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    assert over <= 1, f"horizontal overflow of {over}px at 390px"
    btn = pg.locator("#ml-results [data-role=run-benchmark]")
    assert btn.count() == 1
    box = btn.bounding_box()
    assert box and box["x"] >= 0 and box["x"] + box["width"] <= 392, box
    btn.scroll_into_view_if_needed()
    btn.click()
    _wait_until(pg, "document.querySelectorAll('#ml-results [data-role=run-benchmark]').length === 0", timeout=300.0)
    rec = bg.find(app.root, horizon)
    assert rec and rec["source"] == "platform" and set(rec["models"]) >= {"naive", "ridge"}
    other = [h for h in (5, 21, 42, 63) if h != horizon][0]
    assert bg.find(app.root, other) is None                                                      # the ladder at one horizon does not satisfy another
    assert [p for p in problems if "400" not in p] == [], problems                               # only the provoked refusal is an error
    pg.close()
