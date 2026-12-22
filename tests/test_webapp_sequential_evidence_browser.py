"""The sequential evidence section of the Research Evidence page in a real browser: every control runs the analysis it names, results come from the backend, the assumptions are shown beside the numbers, the
protected segments are not offered, and failures are reported on the page. Skipped when Playwright or Chromium is missing."""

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


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("seq_root"), config)
    bundle = make_bundle(n_assets=3, n=1500, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("seq_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    parent = finished(app, app.extra_post["/api/ml/train"]({**BASE, "name": "base", "mode": "development"}))
    finished(app, app.extra_post["/api/ml/rebacktest"]({"id": parent["id"], "name": "inverse vol", "signal": {"method": "portfolio_allocation", "holding_period": 1, "allocation": {"allocator": "inverse_vol"}}}))
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-evidence")
    pg.wait_for_selector("[data-role=sequential-card]", timeout=60000)
    pg.wait_for_selector("[data-role=sequential-card] select[data-key=exp] option", timeout=60000, state="attached")
    return pg


def _run(pg, expect):
    pg.click("[data-role=seq-run]")
    _wait_until(pg, f"document.querySelector('[data-role=seq-results]').textContent.includes({expect!r})", timeout=120.0)
    return pg.locator("[data-role=seq-results]").text_content()


def test_typed_numbers_give_an_e_process_a_confidence_sequence_and_the_assumptions(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option("[data-role=sequential-card] select[data-key=source]", "values")
    pg.fill("[data-role=sequential-card] textarea[data-key=values]", ", ".join(f"{v:.4f}" for v in (np.random.default_rng(1).uniform(-1, 1, 250) + 0.2)))
    pg.fill("[data-role=sequential-card] input[data-key=bound]", "1.5")
    text = _run(pg, "Evidence against the null")
    for needle in ("Where the true mean can be", "Final e-value (mixture)", "Anytime-valid p", "Ordinary t statistic", "anytime-valid", "What this relies on"):
        assert needle in text, needle
    pg.click("[data-role=seq-assumptions] summary")
    assert "conditional mean" in pg.locator("[data-role=seq-assumptions]").text_content() and "Waudby-Smith" in pg.locator("[data-role=seq-assumptions]").text_content()
    assert pg.locator("[data-role=seq-results] svg").count() >= 2 or pg.locator("[data-role=seq-results] canvas").count() >= 2
    assert not pg.problems, pg.problems
    pg.close()


def test_a_saved_experiment_offers_only_the_train_and_validation_segments(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    options = pg.locator("[data-role=sequential-card] select[data-key=segment] option").all_inner_texts()
    assert options == ["Validation", "Training (in-sample)"], options
    text = _run(pg, "Source: saved experiment")
    assert "validation segment" in text and "Final e-value (mixture)" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_a_bad_input_is_reported_on_the_page_not_swallowed(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option("[data-role=sequential-card] select[data-key=source]", "values")
    pg.fill("[data-role=sequential-card] textarea[data-key=values]", "1, 2, 3")
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=seq-results] .banner.err') !== null", timeout=30.0)
    assert "at least five numbers" in pg.locator("[data-role=seq-results] .banner.err").text_content()
    pg.fill("[data-role=sequential-card] textarea[data-key=values]", "0.1, 0.2, 5.0, 0.1, 0.2, 0.1")
    pg.fill("[data-role=sequential-card] input[data-key=bound]", "1")
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=seq-results] .banner.err') !== null && document.querySelector('[data-role=seq-results] .banner.err').textContent.includes('outside')", timeout=30.0)
    pg.close()


def test_the_other_analyses_run_from_their_controls(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option("[data-role=sequential-card] select[data-key=mode]", "compare")
    text = _run(pg, "Verdict:")
    assert "Evidence that one beats the other" in text and "Average loss difference" in text
    pg.select_option("[data-role=sequential-card] select[data-key=mode]", "risk")
    pg.fill("[data-role=sequential-card] input[data-key=window]", "100")
    pg.fill("[data-role=sequential-card] input[data-key=level]", "0.95")
    text = _run(pg, "exceedance(s)")
    assert "Evidence that the risk forecast is too low" in text and "Expected Shortfall" in text and "Joint" in text
    pg.select_option("[data-role=sequential-card] select[data-key=mode]", "candidates")
    for cb in pg.locator("[data-role=sequential-card] [data-key=picked] input[type=checkbox]").all():
        cb.check()
    text = _run(pg, "e-BH rejects")
    assert "Reality Check p =" in text and "Evidence of each candidate" in text and "HAC t-tests with BH" in text and "permutation test of the best candidate" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_candidates_need_two_experiments_and_say_so(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option("[data-role=sequential-card] select[data-key=mode]", "candidates")
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=seq-results] .banner.err') !== null", timeout=30.0)
    assert "at least two experiments" in pg.locator("[data-role=seq-results] .banner.err").text_content()
    pg.close()


def test_simulations_are_labelled_synthetic_and_show_the_inflation_of_peeking(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option("[data-role=sequential-card] select[data-key=mode]", "simulate")
    pg.select_option("[data-role=sequential-card] select[data-key=sim]", "peeking")
    pg.fill("[data-role=sequential-card] input[data-key=nSims]", "80")
    text = _run(pg, "t test with peeking")
    assert "Synthetic data" in text and "betting e process" in text and "normal mixture confidence sequence" in text and "Seed 2026" in text
    pg.select_option("[data-role=sequential-card] select[data-key=sim]", "violations")
    text = _run(pg, "ar1 positive")
    assert "negative skew clipped" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_online_fdr_sprt_decay_sharpe_and_the_prospective_ledger_run_from_their_controls(browser, live):  # noqa: F811
    from tests.test_sequential_evidence_api import _fill_ledger

    running, app = live
    _fill_ledger(app, "browser-ledger", skill=1.0, n=60, replays=5, seed=3)
    pg = _open(browser, running)
    sel = "[data-role=sequential-card] "
    pg.select_option(sel + "select[data-key=mode]", "fdr")
    pg.fill(sel + "textarea[data-key=stream]", ", ".join(["0.00001"] * 30 + ["0.6", "0.7", "0.8", "0.9", "0.5", "0.4"] * 5))
    text = _run(pg, "rejected")
    assert "lord pp rejected" in text and "Level it was tested at" in text and "What this relies on" in text
    assert "looks dependent" in text and "e-LOND" in text                                              # 30 identical p-values trigger the dependence screen (a warning banner, not a refusal)
    pg.select_option(sel + "select[data-key=procedure]", "e_bh")
    pg.fill(sel + "textarea[data-key=stream]", ", ".join(["500"] * 10 + ["1"] * 30))
    assert "e bh rejected 10 of 40" in _run(pg, "e bh rejected")
    pg.select_option(sel + "select[data-key=procedure]", "online_e_bh")
    pg.fill(sel + "textarea[data-key=stream]", ", ".join(["1000000000"] * 10 + ["1"] * 30))
    text = _run(pg, "online e bh rejected")
    assert "online e bh rejected 10 of 40" in text and "Rejected at step" in text and "accept-to-reject" in text and "Rejections are never retracted" in text
    pg.select_option(sel + "select[data-key=mode]", "sprt")
    pg.select_option(sel + "select[data-key=source]", "values")
    pg.fill(sel + "textarea[data-key=values]", ", ".join(["0.9"] * 12))
    pg.fill(sel + "input[data-key=mu0]", "0")
    pg.fill(sel + "input[data-key=mu1]", "1")
    pg.fill(sel + "input[data-key=sigma]", "1")
    text = _run(pg, "accepted H1")
    assert "Log likelihood ratio against the two boundaries" in text
    pg.select_option(sel + "select[data-key=mode]", "decay")
    pg.fill(sel + "input[data-key=refDays]", "150")
    text = _run(pg, "reference")
    assert "Evidence of a persistent fall" in text
    pg.select_option(sel + "select[data-key=mode]", "series")
    pg.select_option(sel + "select[data-key=source]", "experiment")                    # the series and SPRT views share the choice of source: the SPRT step above left it on typed values
    pg.check(sel + "input[data-key=sharpe]")
    text = _run(pg, "Sharpe ratio bounds")
    assert "exact transformation" in text.lower()
    pg.select_option(sel + "select[data-key=mode]", "ledger")
    pg.fill(sel + "input[data-key=strategy]", "browser-ledger")
    pg.fill(sel + "input[data-key=refIc]", "0.1")
    text = _run(pg, "non-overlapping settled prospective decision")
    assert "60 non-overlapping" in text and "Replays are never counted" in text and "Evidence that the forecasts have skill" in text
    pg.fill(sel + "input[data-key=strategy]", "no-such-ledger")
    text = _run(pg, "at least five")
    assert not pg.problems, pg.problems
    pg.close()
