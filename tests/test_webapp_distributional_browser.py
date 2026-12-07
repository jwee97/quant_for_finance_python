"""The Distributional forecasting card on the Forecast page, in a real browser: every tab runs the analysis it names, results come from the backend with their provenance, synthetic data are labelled, a long request
runs as a job, refused requests are reported on the page. Skipped when Playwright or Chromium is missing."""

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
CARD = "[data-role=dist-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("dist_root"), config)
    bundle = make_bundle(n_assets=6, n=1800, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("dist_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-forecast")
    pg.wait_for_selector(f"{CARD} [data-role=dist-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=dist-run]")


def _run(pg, expect, timeout=180.0):
    pg.click(f"{CARD} [data-role=dist-run]")
    _wait_until(pg, f"document.querySelector('[data-role=dist-results]').textContent.includes({expect!r}) || !!document.querySelector('[data-role=dist-results] .banner.err')", timeout=timeout)
    return pg.locator("[data-role=dist-results]").text_content()


def test_the_card_names_its_limits_and_offers_every_view(browser, live):  # noqa: F811
    pg = _open(browser, live)
    text = pg.locator(CARD).text_content()
    assert "not evidence of alpha" in text and "rewriting the future" in text
    assert pg.locator(f"{CARD} button[data-tab]").count() == 13
    assert not pg.problems, pg.problems
    pg.close()


def test_the_score_tab_scores_a_forecast_and_catches_a_narrow_one(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=n]", "1200")
    text = _run(pg, "PIT histogram")
    assert "CRPS" in text and "Coverage of the 90% interval" in text and "Mincer-Zarnowitz" in text
    src = pg.locator("[data-role=dist-source]")
    assert src.get_attribute("data-source") == "simulated" and "SIMULATED" in src.text_content() and "not a market" in src.text_content()
    assert pg.locator("[data-role=dist-scoreboard]").count() == 1 and pg.locator("[data-role=dist-results] svg").count() >= 1
    pg.select_option(f"{CARD} select[data-key=forecast]", "too_narrow")
    text = _run(pg, "PIT: forecasts too narrow")
    assert "PIT: forecasts too narrow" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_the_propriety_tab_shows_a_proper_rule_and_an_improper_one(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "propriety")
    pg.fill(f"{CARD} input[data-key=n]", "20000")
    text = _run(pg, "Minimiser")
    assert "minimised at s = " in text and "IMPROPER" not in text
    pg.select_option(f"{CARD} select[data-key=score]", "squared_error_of_sigma")
    text = _run(pg, "IMPROPER")
    assert "Proper rule" in text and "no" in text
    pg.close()


def test_the_models_tab_scores_models_against_the_oracle(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "worlds")
    pg.fill(f"{CARD} input[data-key=n_train]", "1000")
    pg.fill(f"{CARD} input[data-key=n_test]", "1000")
    pg.uncheck(f"{CARD} [data-key=models] input[value=linear_qr]")
    text = _run(pg, "Excess over oracle")
    assert "dboost_normal" in text and "Oracle (the true law)" in text and "CRPS excess over the oracle" in text
    assert pg.locator("[data-role=dist-models]").count() == 1
    assert not pg.problems, pg.problems
    pg.close()


def test_walkforward_runs_with_evidence_and_labels_the_synthetic_source(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "walkforward")
    pg.fill(f"{CARD} input[data-key=n_obs]", "1500")
    pg.fill(f"{CARD} input[data-key=min_train]", "600")
    pg.fill(f"{CARD} input[data-key=horizon]", "5")
    pg.fill(f"{CARD} input[data-key=refit_every]", "40")
    pg.uncheck(f"{CARD} [data-key=models] input[value=linear_qr]")
    pg.uncheck(f"{CARD} [data-key=models] input[value=dboost_normal]")
    text = _run(pg, "Cumulative CRPS gain over the baseline")
    assert "Sequential verdict" in text and "Sequential evidence: bound" in text and "SIMULATED" in text
    assert "Skill vs baseline" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_conformal_tab_reports_the_aci_bound(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "conformal")
    pg.fill(f"{CARD} input[data-key=n_obs]", "2500")
    text = _run(pg, "Rolling coverage")
    assert "ACI bound" in text and "met" in text and "none for a time series" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_ensemble_and_tail_and_portfolio_tabs(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "ensemble")
    text = _run(pg, "Beta-transformed pool parameters")
    assert "linear_pool" in text and "PIT variance" in text
    _tab(pg, "tail")
    text = _run(pg, "Out-of-sample exceedances")
    assert "Generalised Pareto fit" in text and "gaussian" in text
    _tab(pg, "portfolio")
    pg.select_option(f"{CARD} select[data-key=kind]", "decision")
    text = _run(pg, "Books for your forecast distributions")
    assert "CHANGES the decision" in text or "does not change the decision" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_audit_passes_and_a_bad_request_is_reported_on_the_page(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "audit")
    pg.fill(f"{CARD} input[data-key=n_obs]", "1400")
    pg.fill(f"{CARD} input[data-key=min_train]", "500")
    pg.uncheck(f"{CARD} [data-key=models] input[value=linear_qr]")
    pg.uncheck(f"{CARD} [data-key=models] input[value=dboost_normal]")
    text = _run(pg, "Point-in-time audit passed")
    assert "changed no forecast" in text
    pg.fill(f"{CARD} input[data-key=horizon]", "5000")
    pg.click(f"{CARD} [data-role=dist-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=60000)
    assert "between" in pg.locator(f"{CARD} .banner.err").text_content()
    assert all("400" in p for p in pg.problems), pg.problems                                       # the refused request is the only console complaint
    pg.close()


def test_a_long_request_runs_as_a_background_job_and_the_page_draws_the_result(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "walkforward")
    pg.fill(f"{CARD} input[data-key=n_obs]", "2600")
    pg.fill(f"{CARD} input[data-key=min_train]", "700")
    pg.fill(f"{CARD} input[data-key=refit_every]", "20")
    pg.check(f"{CARD} [data-key=models] input[value=quantile_gbm]")
    pg.uncheck(f"{CARD} input[data-key=evidence]")
    pg.click(f"{CARD} [data-role=dist-run]")
    _wait_until(pg, "(document.querySelector('[data-role=dist-status]').textContent.includes('background job') && (window.__sawJob = true)) || !!window.__sawJob || !!document.querySelector('[data-role=dist-results] [data-role=dist-models]')", timeout=60.0)
    _wait_until(pg, "!!document.querySelector('[data-role=dist-results] [data-role=dist-models]') || !!document.querySelector('[data-role=dist-results] .banner.err')", timeout=300.0)
    assert pg.locator("[data-role=dist-results] [data-role=dist-models]").count() == 1
    assert pg.evaluate("!!window.__sawJob"), "the request was answered synchronously: it should have been a background job"
    assert not pg.problems, pg.problems
    pg.close()


def test_the_portfolio_tab_runs_net_of_cost_books_on_platform_prices_and_shows_the_multiple_testing(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "portfolio")
    pg.select_option(f"{CARD} select[data-key=kind]", "net")
    pg.fill(f"{CARD} input[data-key=tickers]", "A00, A01, A02, A03")
    pg.fill(f"{CARD} input[data-key=rows]", "1600")
    pg.fill(f"{CARD} input[data-key=min_train]", "600")
    pg.fill(f"{CARD} input[data-key=n_scenarios]", "500")
    text = _run(pg, "Net-of-cost books", timeout=280.0)
    assert "HISTORICAL" in text and "equal_weight" in text and "cvar:vol_scaled_normal" in text and "Holm" in text and "Multiple testing over" in text
    assert "not evidence of an edge" in text and "no forecaster" in text
    assert pg.locator("[data-role=dist-net-books] tbody tr").count() >= 10 and pg.locator("[data-role=dist-net-contrasts] tbody tr").count() >= 3
    assert not pg.problems, pg.problems
    pg.close()
