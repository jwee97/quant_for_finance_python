"""The Market microstructure card on the Execution page in a real browser: every control runs the analysis it names, results come from the backend and are labelled simulated, the unavailable-data state names the
event data a calibration needs, user events are labelled as such, and failures are shown on the page.  Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import numpy as np
import pytest

from src.microstructure import hawkes as hk
from src.microstructure import hawkes_sim as hs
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
CARD = "[data-role=micro-card]"
RES = "[data-role=micro-results]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("micro_root"), config)
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("micro_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-exec")
    pg.wait_for_selector(CARD, timeout=60000)
    return pg


def _run(pg, expect, timeout=180.0):
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"document.querySelector('{RES}').textContent.includes({expect!r})", timeout=timeout)
    return pg.locator(RES).text_content()


def test_the_fit_view_runs_from_its_controls_and_shows_branching_intensity_kernels_and_the_network(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=T]", "200")
    text = _run(pg, "Branching ratio")
    for needle in ("SIMULATED events", "stable", "Conditional intensity", "Excitation kernels", "kernel-integral matrix", "Excitation network", "True branching ratio (simulation)", "Assumptions:"):
        assert needle in text, needle
    assert pg.locator(f"{RES} svg").count() >= 3
    pg.select_option(f"{CARD} select[data-key=model]", "cox_loggaussian")
    pg.check(f"{CARD} input[data-key=factor]")
    text = _run(pg, "Branching ratio")
    assert "SIMULATED" in text and not pg.problems, pg.problems
    pg.close()


def test_changing_the_data_generating_process_changes_the_result(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=T]", "200")
    pg.fill(f"{CARD} input[data-key=self]", "0.1")
    pg.fill(f"{CARD} input[data-key=cross]", "0.0")
    _run(pg, "True branching ratio")
    low = pg.locator(f"{RES} .tile").first.inner_text()
    pg.fill(f"{CARD} input[data-key=self]", "0.6")
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"!document.querySelector('{RES}').textContent.includes('Computing') && document.querySelector('{RES} .tile') && document.querySelector('{RES} .tile').innerText !== {low!r}", timeout=120.0)
    assert pg.locator(f"{RES} .tile").first.inner_text() != low
    pg.close()


def test_without_event_data_the_page_says_exactly_what_is_needed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=source]", "user_file")
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"document.querySelector('{RES} .banner.warn') !== null", timeout=30.0)
    t = pg.locator(f"{RES}").text_content()
    assert "No event-level data is available" in t and "timestamped trades" in t and "limit-order-book messages" in t and "daily or intraday OHLCV" in t
    pg.close()


def test_user_events_are_fitted_and_labelled_as_supplied_and_bad_lines_are_reported(browser, live):  # noqa: F811
    ev = hs.simulate_cluster(hk.HawkesParams.simple([0.5], [[0.4]], 5.0), 150.0, seed=3)
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=source]", "user_file")
    pg.fill(f"{CARD} textarea[data-key=csv]", "1.0 0\nabc 0")
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"document.querySelector('{RES} .banner.err') !== null", timeout=30.0)
    assert "cannot read the line" in pg.locator(f"{RES} .banner.err").text_content()
    pg.fill(f"{CARD} textarea[data-key=csv]", "\n".join(f"{t:.6f},a" for t in ev.times[0]))
    text = _run(pg, "Events supplied by you")
    assert "Branching ratio" in text and "SIMULATED events" not in text
    pg.close()


def test_goodness_of_fit_and_forecast_views_run(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=T]", "250")
    pg.select_option(f"{CARD} select[data-key=view]", "gof")
    text = _run(pg, "Q-Q plot of rescaled times")
    assert "KS distance" in text and "Ljung-Box" in text
    pg.select_option(f"{CARD} select[data-key=view]", "forecast")
    text = _run(pg, "Gain per event vs Poisson", timeout=240.0)
    assert "Liquidity shock" in text and "Brier" in text and "Forecast of the intensity" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_the_spurious_excitation_demonstration_runs_as_a_job_and_shows_every_specification(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=view]", "spurious")
    pg.fill(f"{CARD} input[data-key=T]", "300")
    pg.fill(f"{CARD} input[data-key=rep]", "1")
    text = _run(pg, "Plain multivariate Hawkes", timeout=300.0)
    for needle in ("Factor-adjusted (true factor observed)", "causal proxy", "Cox benchmark", "NO excitation of any kind", "Rejects 'no cross-excitation'"):
        assert needle in text, needle
    assert pg.locator("[data-role=spurious-bars]").count() == 1
    assert not pg.problems, pg.problems
    pg.close()


def test_a_bad_number_is_reported_on_the_page(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=T]", "")
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"document.querySelector('{RES} .banner.err') !== null", timeout=30.0)
    assert "must be a number" in pg.locator(f"{RES} .banner.err").text_content()
    pg.close()


def test_the_precomputed_studies_view_is_labelled_synthetic_and_shows_the_spurious_table(browser, live):  # noqa: F811
    from pathlib import Path

    if not (Path(__file__).resolve().parents[1] / "reports" / "microstructure_hawkes_studies.json").exists():
        pytest.skip("the studies report has not been generated")
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=view]", "studies")
    text = _run(pg, "Precomputed SYNTHETIC studies")
    assert "Plain multivariate Hawkes" in text and "market making" in text and "execution timing" in text and not pg.problems, pg.problems
    pg.close()


def test_the_state_dependent_model_can_be_simulated_and_fitted_from_the_controls(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=D]", "1")
    pg.fill(f"{CARD} input[data-key=T]", "400")
    pg.fill(f"{CARD} input[data-key=self]", "0.15")
    pg.fill(f"{CARD} input[data-key=statePeriod]", "20")
    pg.fill(f"{CARD} input[data-key=stateScale]", "3.5")
    pg.check(f"{CARD} input[data-key=useState]")
    text = _run(pg, "State-dependent fit")
    assert "2 regimes" in text and "branching ratio by regime" in text
    assert not pg.problems, pg.problems
    pg.uncheck(f"{CARD} input[data-key=useState]")
    pg.fill(f"{CARD} input[data-key=statePeriod]", "0")
    text = _run(pg, "Branching ratio")
    assert "State-dependent fit" not in text
    pg.close()


def test_user_events_with_a_regime_path_are_fitted_state_dependently(browser, live):  # noqa: F811
    from src.microstructure import hawkes as hk2

    cov = hk2.make_covariates(200.0, np.r_[np.arange(0.0, 200.0, 20.0), 200.0], np.arange(10) % 2)
    ev = hs.simulate_cluster(hk2.HawkesParams(np.array([[0.4], [0.6]]), np.array([[[0.15]], [[0.5]]]), 6.0), 200.0, seed=2, cov=cov)
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=source]", "user_file")
    pg.fill(f"{CARD} textarea[data-key=csv]", "\n".join(f"{t:.6f},a" for t in ev.times[0]))
    pg.fill(f"{CARD} input[data-key=T]", "200")
    pg.fill(f"{CARD} textarea[data-key=statecsv]", "\n".join(f"{20 * k},{k % 2}" for k in range(10)))
    pg.check(f"{CARD} input[data-key=useState]")
    text = _run(pg, "State-dependent fit")
    assert "Events supplied by you" in text
    pg.close()
