"""The benchmark policy UI paths in a real browser (owner decisions 1 and 2): the validation-status badge on the network GNN result (exploratory is labelled UNVALIDATED, formal shows the benchmark verdict) and the rank-target
benchmark action of the Machine learning workspace (the refusal names the target family; the action runs the real rank ladder on the platform data and records it; the same request is then accepted). Only background-job
scheduling is stubbed for the ML request (nothing is trained). Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from src.benchmarks import policy as pol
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
CARD = "[data-role=net-card]"
RES = "[data-role=net-results]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("bpol_root"), config)
    bundle = make_bundle(n_assets=8, n=1300, seed=3, alpha=1.0)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("bpol_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def _gnn(pg, mode):
    pg.click("#tab-signals")
    pg.wait_for_selector(f"{CARD} [data-role=net-form]", timeout=60000)
    pg.click(f"{CARD} button[data-tab=gnn]")
    pg.wait_for_selector(f"{CARD} [data-role=net-run]")
    pg.locator(f"{CARD} input[data-key=n_dates]").fill("200")
    pg.locator(f"{CARD} input[data-key=n_assets]").fill("8")
    pg.locator(f"{CARD} input[data-key=epochs]").fill("12")
    pg.select_option(f"{CARD} select[data-key=research_mode]", mode)
    pg.click(f"{CARD} [data-role=net-run]")
    _wait_until(pg, f"!!document.querySelector('{RES} [data-role=benchmark-status-badge]')", timeout=300.0)
    return pg.locator(f"{RES} [data-role=benchmark-status-badge]")


def test_the_gnn_result_shows_unvalidated_for_exploratory_and_the_verdict_for_formal(browser, live):  # noqa: F811
    running, app = live
    pg = _page(browser, running)
    badge = _gnn(pg, "exploratory")
    assert badge.get_attribute("data-status") == "unvalidated" and "UNVALIDATED" in badge.text_content() and "Not eligible for promotion" in badge.text_content()
    assert pol.read(app.root) == []                                                                         # nothing was recorded for an exploratory run
    badge = _gnn(pg, "formal")
    _wait_until(pg, f"document.querySelector('{RES} [data-role=benchmark-status-badge]').dataset.status !== 'unvalidated'", timeout=300.0)
    assert badge.get_attribute("data-status") in ("benchmark_passed", "benchmark_failed")
    assert pol.read(app.root) and pol.read(app.root)[-1]["policy"] == "network.gnn"
    assert not [p for p in pg.problems if "pageerror" in p], pg.problems
    pg.close()


def test_the_rank_target_refusal_names_the_family_and_the_action_records_a_rank_ladder(browser, live):  # noqa: F811
    running, app = live
    app.submit_task = lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label}           # nothing is trained
    pg = _page(browser, running)
    pg.click("#tab-ml")
    pg.wait_for_selector("#ml .panel")
    _mode(pg, "ml", "train")
    pg.wait_for_selector("#ml select[data-key=model]", state="attached", timeout=60_000)
    _wait_until(pg, "!!document.querySelector('#ml select[data-key=model] option[value=lstm]')", timeout=60.0)
    _open_all(pg, "ml")
    if pg.locator("#ml select[data-key=kind] option[value=rank]").count() == 0:
        pytest.skip("the ML page offers no rank target in this build")
    pg.select_option("#ml select[data-key=kind]", "rank")
    pg.select_option("#ml select[data-key=model]", "lstm")
    pg.route("**/api/job/stub", lambda route, request: route.fulfill(status=200, content_type="application/json", body='{"status": "error", "error": "stopped by the test", "result": null}'))
    _run(pg, "ml")
    _wait_until(pg, "document.querySelector('#ml-results').textContent.includes('That did not run')", timeout=120.0)
    button = pg.locator("#ml-results [data-role=run-benchmark]")
    assert button.count() == 1 and "rank" in button.text_content()
    button.click()
    _wait_until(pg, "document.querySelectorAll('#ml-results [data-role=run-benchmark]').length === 0", timeout=400.0)
    recs = [r for r in bg.read_records(app.root) if bg.is_ladder(r)]
    assert recs and recs[-1]["dataset"]["target_kind"] == "rank" and recs[-1]["source"] == "platform" and recs[-1]["target_metrics"]
    pg.close()
