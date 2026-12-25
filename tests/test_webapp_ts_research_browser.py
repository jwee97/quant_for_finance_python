"""The time-series research card on the Forecast page in a real browser: every control runs the analysis it names, results come from the backend, origin and evidence labels are shown, the negative control
fails visibly, a failure is reported on the page. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("ts_root"), config)
    bundle = make_bundle(n_assets=2, n=400, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("ts_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-forecast")
    pg.wait_for_selector("[data-role=ts-research-card]", timeout=60000)
    return pg


def _run(pg, expect):
    pg.click("[data-role=ts-run]")
    _wait_until(pg, f"document.querySelector('[data-role=ts-results]').textContent.includes({expect!r})", timeout=120.0)
    return pg.locator("[data-role=ts-results]").text_content()


def test_fair_comparison_shows_origin_evidence_search_size_and_no_promotion(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    text = _run(pg, "Comparison against random_walk")
    for needle in ("simulated", "identical rolling origins", "search size declared", "Holm", "Model confidence set", "No outperformance threshold", "no registered policy verdict"):
        assert needle in text, needle
    assert pg.locator("[data-role=ts-results] [data-role=ts-source]").count() == 1
    assert pg.locator("[data-role=ts-results]").evaluate("e => e.dataset.originClass") == "synthetic_simulation"


def test_exploratory_tier_is_marked_unvalidated(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option("[data-role=ts-research-card] select[data-key=tier]", "exploratory")
    text = _run(pg, "UNVALIDATED")
    assert "unvalidated" in text.lower() and "Comparison against" not in text


def test_causality_harness_passes_a_causal_model_and_fails_the_negative_control(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option("[data-role=ts-research-card] select[data-key=mode]", "causality")
    pg.select_option("[data-role=ts-research-card] select[data-key=model]", "var")
    assert "PASSED (expected PASS)" in _run(pg, "PASSED")
    pg.select_option("[data-role=ts-research-card] select[data-key=model]", "leaky_centred_smoother")
    assert "FAILED (expected FAIL" in _run(pg, "FAILED")


def test_diagnostics_and_protocol_cards_and_an_error_is_reported(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option("[data-role=ts-research-card] select[data-key=mode]", "diagnostics")
    pg.select_option("[data-role=ts-research-card] select[data-key=dgp]", "regimes")
    text = _run(pg, "ARCH-LM")
    assert "Ljung-Box" in text and "Variance ratio" in text and "True process" in text
    pg.fill("[data-role=ts-research-card] input[data-key=seed]", "-5")
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Could not run')", timeout=60.0)
    pg.select_option("[data-role=ts-research-card] select[data-key=mode]", "protocol")
    assert "registered" in pg.locator("[data-role=ts-results]").text_content()
