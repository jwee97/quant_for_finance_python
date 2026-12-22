"""The benchmark gate in the Machine learning workspace in a real browser (S14.0.27, default policy ``enforce``): training a neural network with no recorded benchmark ladder is REFUSED by the server and the page shows the
refusal with a 'Run the benchmark first' action; the action runs the real ladder on the platform data (naive and ridge) at the horizon the refusal names, which records it; after that the same request is accepted. Only the
background job is stubbed (nothing is trained). Skipped when Playwright or Chromium is missing."""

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
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _mode, _open_all, _page, _run, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("bgate_root"), config)
    bundle = make_bundle(n_assets=8, n=1300, seed=3, alpha=1.0)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("bgate_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    app.submit_task = lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label}                    # nothing is trained
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def test_a_refused_network_shows_the_way_forward_and_the_action_records_a_real_ladder(browser, live):  # noqa: F811
    running, app = live
    pg = _page(browser, running)
    pg.click("#tab-ml")
    pg.wait_for_selector("#ml .panel")
    _mode(pg, "ml", "train")
    pg.wait_for_selector("#ml select[data-key=model]", state="attached", timeout=60_000)
    _wait_until(pg, "!!document.querySelector('#ml select[data-key=model] option[value=lstm]')", timeout=60.0)
    pg.select_option("#ml select[data-key=model]", "lstm")
    _open_all(pg, "ml")
    _wait_until(pg, "document.querySelector('#ml select[data-key=model]').value === 'lstm'", timeout=30.0)
    pg.route("**/api/job/stub", lambda route, request: route.fulfill(status=200, content_type="application/json", body='{"status": "error", "error": "stopped by the test", "result": null}'))
    _run(pg, "ml")
    _wait_until(pg, "document.querySelector('#ml-results').textContent.includes('That did not run')", timeout=120.0)
    text = pg.locator("#ml-results").text_content()
    assert "no benchmark ladder exists" in text and "Linear versus nonlinear benchmarks" in text
    horizon = int(re.search(r"at horizon (\d+)", text).group(1))                                                       # the horizon the form's request trains at
    button = pg.locator("#ml-results [data-role=run-benchmark]")
    assert button.count() == 1 and button.text_content().strip() == "Run the benchmark first"
    assert bg.find(app.root, horizon) is None and any(r["status"] == "refused" for r in bg.read_events(app.root))          # the refusal was logged
    button.click()
    _wait_until(pg, "document.querySelectorAll('#ml-results [data-role=run-benchmark]').length === 0 && !document.querySelector('#ml-results').textContent.includes('no benchmark ladder exists')", timeout=300.0)
    rec = bg.find(app.root, horizon)
    assert rec and rec["source"] == "platform" and rec["models"] == ["naive", "ridge"] and rec["horizon"] == horizon     # a real ladder run by the lab on the platform data
    _run(pg, "ml")                                                                                                # the same request is now accepted by the gate (the stubbed job then ends with the test's message)
    _wait_until(pg, "document.querySelector('#ml-results').textContent.includes('stopped by the test')", timeout=120.0)
    assert "benchmark ladder" not in pg.locator("#ml-results").text_content()
    st = bg.status(app.root)
    assert st["event_counts"].get("refused", 0) >= 1 and st["event_counts"].get("satisfied", 0) >= 1 and st["ladder_horizons"] == [horizon]
    assert [p for p in pg.problems if "status of 400" not in p] == [] and len(pg.problems) == 1, pg.problems                # the one 400 is the refusal the test provoked
    pg.close()


def test_the_status_route_is_served_to_the_page(browser, live):  # noqa: F811
    running, app = live
    pg = _page(browser, running)
    got = pg.evaluate("window.QL.api('/api/ml/benchmark-gate')")
    assert got["default"] == "enforce" and got["mode"] in ("enforce", "flag") and "not a security boundary" in got["policy"]
    pg.close()
