"""The Covariance research card on the Stock Universe Explorer page, in a real browser: every tab runs the analysis it names, results come from the backend with their provenance, the assumptions are shown beside the numbers,
synthetic data are labelled, and failures are reported on the page. Skipped when Playwright or Chromium is missing."""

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
CARD = "[data-role=cov-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("cov_root"), config)
    bundle = make_bundle(n_assets=4, n=1500, seed=5, alpha=0.5, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("cov_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-universe")
    pg.wait_for_selector(f"{CARD} [data-role=cov-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=cov-run]")


def _run(pg, expect, timeout=120.0):
    pg.click(f"{CARD} [data-role=cov-run]")
    _wait_until(pg, f"document.querySelector('[data-role=cov-results]').textContent.includes({expect!r})", timeout=timeout)
    return pg.locator("[data-role=cov-results]").text_content()


def test_the_estimator_tab_shows_spectrum_correlation_checks_assumptions_and_the_synthetic_label(browser, live):  # noqa: F811
    pg = _open(browser, live)
    assert "Realised kernels need intraday data" in pg.locator(CARD).text_content()
    pg.fill(f"{CARD} input[data-key=n_obs]", "400")
    pg.fill(f"{CARD} input[data-key=n_assets]", "16")
    pg.select_option(f"{CARD} select[data-key=method]", "nonlinear_shrinkage")
    assert "Ledoit and Wolf (2020)" in pg.locator("[data-role=cov-assumptions]").text_content()
    text = _run(pg, "Eigenvalue spectrum before and after")
    for needle in ("Correlation matrix of the estimate", "Validity of the matrix", "Positive definite", "Loss against the true covariance", "Condition number", "What the estimator reports"):
        assert needle in text, needle
    src = pg.locator("[data-role=cov-source]")
    assert src.get_attribute("data-source") == "simulated" and "SIMULATED" in src.text_content() and "not a market" in src.text_content()
    pg.click("[data-role=cov-assumptions-block] summary")
    assert "Implemented from the formulas, not replicated" in pg.locator("[data-role=cov-assumptions-block]").text_content()
    assert pg.locator("[data-role=cov-results] svg").count() >= 2
    assert not pg.problems, pg.problems
    pg.close()


def test_a_method_that_needs_more_assets_is_refused_on_the_page_not_swallowed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=n_assets]", "8")
    pg.select_option(f"{CARD} select[data-key=method]", "nonlinear_shrinkage")
    pg.click(f"{CARD} [data-role=cov-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=60000)
    assert "at least 12 assets" in pg.locator(f"{CARD} .banner.err").text_content()
    pg.fill(f"{CARD} input[data-key=n_assets]", "5000")
    pg.click(f"{CARD} [data-role=cov-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=60000)
    assert "between" in pg.locator(f"{CARD} .banner.err").text_content()
    pg.close()


def test_the_platform_source_is_labelled_historical(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=source]", "platform")
    pg.fill(f"{CARD} input[data-key=rows]", "600")
    pg.select_option(f"{CARD} select[data-key=method]", "lw_constant_correlation")
    text = _run(pg, "Validity of the matrix")
    src = pg.locator("[data-role=cov-source]")
    assert src.get_attribute("data-source") == "platform" and "Historical" in src.text_content()
    assert "Loss against the true covariance" not in text, "no truth is known on market data"
    assert "shrinkage_intensity" in text
    pg.close()


def test_compare_shows_intervals_the_holm_column_the_repairs_and_the_no_superiority_note(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "compare")
    pg.select_option(f"{CARD} select[data-key=source]", "simulated")
    pg.fill(f"{CARD} input[data-key=n_obs]", "900")
    pg.fill(f"{CARD} input[data-key=n_assets]", "14")
    pg.fill(f"{CARD} input[data-key=window]", "120")
    pg.fill(f"{CARD} input[data-key=max_dates]", "20")
    text = _run(pg, "Paired difference of squared returns")
    for needle in ("Calibration", "Holm p", "PD repairs", "Effective bets", "CVaR 95%", "Turnover", "Frobenius loss (truth known)", "no superiority is claimed unless the interval excludes zero", "baseline"):
        assert needle in text, needle
    assert pg.locator("[data-role=cov-compare-table] tbody tr").count() == 4
    assert pg.locator("[data-role=cov-source]").get_attribute("data-source") == "simulated"
    assert not pg.problems, pg.problems
    pg.close()


def test_the_simulation_geometry_dependence_and_realised_tabs_run(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "study")
    pg.fill(f"{CARD} input[data-key=n_rep]", "4")
    text = _run(pg, "Frobenius (relative)")
    assert "95% t-intervals" in text and pg.locator("[data-role=cov-source]").get_attribute("data-source") == "simulated"
    _tab(pg, "geometry")
    text = _run(pg, "Frechet (Karcher) mean of the estimates")
    assert "Affine-invariant distance between the estimates" in text and "Geodesic between" in text
    _tab(pg, "dependence")
    pg.select_option(f"{CARD} select[data-key=source]", "platform")
    pg.fill(f"{CARD} input[data-key=rows]", "1400")
    pg.fill(f"{CARD} input[data-key=window]", "400")
    pg.fill(f"{CARD} input[data-key=min_train]", "700")
    text = _run(pg, "Tail dependence over time", timeout=180.0)
    assert "Out-of-sample log score of the copula models" in text and "descriptive" in text
    _tab(pg, "realised")
    pg.fill(f"{CARD} input[data-key=n_days]", "1")
    text = _run(pg, "Realised kernel", timeout=180.0)
    assert "SIMULATED" in pg.locator("[data-role=cov-source]").text_content() and "platform holds no intraday data" in text
    assert not pg.problems, pg.problems
    pg.close()
