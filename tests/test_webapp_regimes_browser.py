"""The Bayesian regimes card on the Market Regime Lab page in a real browser: every control runs the analysis it names, results come from the backend, filtered and smoothed probabilities are labelled,
the protected segments are not offered, synthetic studies are marked, and failures are reported on the page. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import numpy as np
import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_ml_portfolio_allocation_api import BASE
from tests.test_webapp import _fetch
from tests.test_webapp_assets_ml import finished
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=regime-bayes-card] "


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("rb_root"), config)
    bundle = make_bundle(n_assets=3, n=1500, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("rb_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    finished(app, app.extra_post["/api/ml/train"]({**BASE, "name": "base", "mode": "development"}))
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-regime")
    pg.wait_for_selector("[data-role=regime-bayes-card]", timeout=60000)
    pg.wait_for_selector(CARD + "select[data-key=ticker] option", timeout=60000, state="attached")
    return pg


def _run(pg, expect, timeout=180.0):
    pg.click("[data-role=rb-run]")
    _wait_until(pg, f"document.querySelector('[data-role=rb-results]').textContent.includes({expect!r}) || document.querySelector('[data-role=rb-results] .banner.err') !== null", timeout=timeout)
    return pg.locator("[data-role=rb-results]").text_content()


def _series_text():
    x = np.concatenate([np.random.default_rng(1).normal(0, 1, 160), np.random.default_rng(2).normal(3, 1, 100), np.random.default_rng(3).normal(-1, 2, 80)])
    return ", ".join(f"{v:.4f}" for v in x)


def test_bocpd_on_typed_numbers_shows_filtered_charts_heat_map_and_alarms(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(CARD + "select[data-key=source]", "values")
    pg.fill(CARD + "textarea[data-key=values]", _series_text())
    text = _run(pg, "Run-length posterior")
    for needle in ("Series with alarms", "Changepoint probability (filtered)", "Expected run length (filtered)", "Filtered (real-time)", "alarm(s)", "Retraining recommendation"):
        assert needle in text, needle
    assert pg.locator("[data-role=rb-heatmap] canvas").count() == 1 and int(pg.locator("[data-role=rb-heatmap] canvas").get_attribute("data-cells")) > 100
    assert pg.locator("[data-role=kind-filtered]").count() >= 3
    pg.select_option(CARD + "select[data-key=hazard]", "weibull")
    text = _run(pg, "varies because the hazard")
    assert "varies because the hazard depends on the age of the run" in text
    pg.select_option(CARD + "select[data-key=hazard]", "learned_constant")
    text = _run(pg, "Log marginal likelihood")
    assert "hindsight" in text and pg.locator("[data-role=rb-hazard-table] tbody tr").count() == 7
    assert not pg.problems, pg.problems
    pg.close()


def test_a_saved_experiment_offers_only_train_and_validation_and_a_ticker_runs_offline(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(CARD + "select[data-key=source]", "experiment")
    assert pg.locator(CARD + "select[data-key=segment] option").all_inner_texts() == ["Validation", "Training (in-sample)"]
    text = _run(pg, "Run-length posterior")
    assert "saved experiment" in text and "validation segment" in text
    pg.select_option(CARD + "select[data-key=source]", "ticker")
    pg.fill(CARD + "input[data-key=start]", "2019-01-01")
    pg.fill(CARD + "input[data-key=end]", "2021-12-31")
    text = _run(pg, "Run-length posterior")
    assert "SPY daily log returns" in text and "offline price store" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_regime_models_label_filtered_against_smoothed_and_show_durations(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    sel = CARD + "select[data-key=mode]"
    pg.select_option(sel, "hmm")
    pg.select_option(CARD + "select[data-key=source]", "ticker")
    pg.fill(CARD + "input[data-key=start]", "2015-01-01")
    pg.fill(CARD + "input[data-key=end]", "2019-12-31")
    text = _run(pg, "How long regimes last")
    for needle in ("filtered against smoothed", "Filtered (real-time)", "Smoothed (retrospective, not tradeable)", "out of sample", "Regime uncertainty", "Weibull shape"):
        assert needle in text, needle
    pg.select_option(CARD + "select[data-key=fitFraction]", "1")
    text = _run(pg, "parameters were fitted on the whole series")
    assert "not tradeable as it stands" in text
    pg.select_option(CARD + "select[data-key=hmmModel]", "hsmm")
    pg.fill(CARD + "input[data-key=maxDur]", "20")
    pg.select_option(CARD + "select[data-key=fitFraction]", "0.6")
    text = _run(pg, "Fitted duration distributions")
    assert "lower bound" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_every_other_analysis_runs_from_its_controls(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    sel = CARD + "select[data-key=mode]"
    pg.select_option(sel, "hierarchical")
    pg.select_option(CARD + "select[data-key=source]", "values")
    pg.fill(CARD + "textarea[data-key=values]", _series_text())
    pg.fill(CARD + "input[data-key=iters]", "120")
    text = _run(pg, "Posterior state membership")
    assert "smoothed" in text.lower() and "number of occupied states" in text
    pg.select_option(sel, "switching")
    text = _run(pg, "Probability of the high state-noise regime")
    assert "GPB2" in text and "Largest probability difference" in text
    pg.select_option(sel, "smc")
    pg.fill(CARD + "input[data-key=particles]", "300")
    pg.fill(CARD + "input[data-key=repeats]", "2")
    text = _run(pg, "Effective sample size")
    assert "Monte Carlo s.e." in text and "Filtered volatility" in text
    pg.select_option(sel, "breaks")
    pg.check(CARD + "[data-key=tests] input[value=chow]")
    text = _run(pg, "Series with detected breaks")
    for needle in ("sup-F", "OLS-CUSUM", "Page CUSUM", "retrospective", "online", "F statistic at each candidate break date"):
        assert needle in text, needle
    pg.select_option(sel, "policy")
    text = _run(pg, "Volatility-target scale")
    assert "No improvement in profit" in text and "proposal only" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_simulations_are_synthetic_and_the_illustration_scores_nothing(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    sel = CARD + "select[data-key=mode]"
    pg.select_option(sel, "simulate")
    pg.select_option(CARD + "select[data-key=study]", "smoothing_bias")
    pg.fill(CARD + "input[data-key=nSims]", "20")
    text = _run(pg, "Smoothed minus filtered")
    assert "Synthetic data" in text and "look-ahead" in text and "buy and hold" in text.lower()
    pg.select_option(CARD + "select[data-key=study]", "calibration")
    pg.fill(CARD + "input[data-key=nSims]", "3")
    text = _run(pg, "Reliability")
    assert "smoothed true parameters" in text and "Expected calibration error" in text
    pg.select_option(sel, "illustration")
    pg.fill(CARD + "input[data-key=illStart]", "2012-01-01")
    pg.fill(CARD + "input[data-key=illEnd]", "2018-12-31")
    text = _run(pg, "HISTORICAL ILLUSTRATION")
    assert "nothing is scored" in text.lower() or "No regime truth" in text
    assert "Sharpe" not in text
    assert not pg.problems, pg.problems
    pg.close()


def test_bad_input_is_reported_on_the_page(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(CARD + "select[data-key=source]", "values")
    pg.fill(CARD + "textarea[data-key=values]", "1, 2, 3")
    pg.click("[data-role=rb-run]")
    _wait_until(pg, "document.querySelector('[data-role=rb-results] .banner.err') !== null", timeout=30.0)
    assert "at least 30 numbers" in pg.locator("[data-role=rb-results] .banner.err").text_content()
    pg.fill(CARD + "textarea[data-key=values]", _series_text())
    pg.fill(CARD + "input[data-key=threshold]", "7")
    pg.click("[data-role=rb-run]")
    _wait_until(pg, "document.querySelector('[data-role=rb-results] .banner.err') !== null", timeout=30.0)
    assert "threshold must be between" in pg.locator("[data-role=rb-results] .banner.err").text_content()
    assert all("400 (Bad Request)" in p for p in pg.problems), pg.problems                  # the only console errors are the refused requests this test sends on purpose
    pg.close()
