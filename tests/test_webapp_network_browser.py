"""The Network card on the Signals page, in a real browser: every tab runs the analysis it names, results come from the backend with their provenance, synthetic data are labelled, the blocked supply-chain
network says what data it needs, failures are reported on the page. Skipped when Playwright or Chromium is missing."""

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
CARD = "[data-role=net-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("net_root"), config)
    bundle = make_bundle(n_assets=10, n=1500, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("net_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-signals")
    pg.wait_for_selector(f"{CARD} [data-role=net-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=net-run]")


def _run(pg, expect, timeout=180.0):
    pg.click(f"{CARD} [data-role=net-run]")
    _wait_until(pg, f"document.querySelector('[data-role=net-results]').textContent.includes({expect!r}) || !!document.querySelector('[data-role=net-results] .banner.err')", timeout=timeout)
    return pg.locator("[data-role=net-results]").text_content()


def test_the_card_names_its_limits_and_offers_every_view(browser, live):  # noqa: F811
    pg = _open(browser, live)
    text = pg.locator(CARD).text_content()
    assert "association, not a cause" in text and "rewriting the future" in text
    assert pg.locator(f"{CARD} button[data-tab]").count() == 12
    assert not pg.problems, pg.problems
    pg.close()


def test_residuals_tab_runs_the_audit_and_labels_the_synthetic_source(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=n_obs]", "700")
    pg.fill(f"{CARD} input[data-key=n_assets]", "10")
    pg.fill(f"{CARD} input[data-key=ts_window]", "120")
    text = _run(pg, "Share of variance removed")
    assert "Betas in force" in text and "Latest residual returns" in text
    src = pg.locator("[data-role=net-source]")
    assert src.get_attribute("data-source") == "simulated" and "SIMULATED" in src.text_content() and "not a market" in src.text_content()
    assert "Point-in-time audit passed" in pg.locator("[data-role=net-audit]").text_content()
    assert pg.locator("[data-role=net-results] svg").count() >= 1
    assert not pg.problems, pg.problems
    pg.close()


def test_graph_tab_draws_the_network_and_reports_recovery_against_the_planted_truth(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "graph")
    pg.fill(f"{CARD} input[data-key=n_obs]", "1200")
    pg.fill(f"{CARD} input[data-key=n_assets]", "10")
    pg.fill(f"{CARD} input[data-key=ts_window]", "150")
    pg.select_option(f"{CARD} select[data-key=factor_set]", "true")
    pg.fill(f"{CARD} input[data-key=window]", "400")
    text = _run(pg, "Association matrix")
    assert "Centrality" in text and "Recovery against the planted truth" in text
    assert pg.locator("[data-role=net-results] svg.netgraph").count() == 1
    assert pg.locator("[data-role=net-recovery]").count() == 1 and pg.locator("[data-role=net-centrality]").count() == 1
    assert not pg.problems, pg.problems
    pg.close()


def test_supply_chain_is_blocked_with_the_data_it_needs(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "similarity")
    pg.select_option(f"{CARD} select[data-key=kind]", "supply_chain")
    pg.click(f"{CARD} [data-role=net-run]")
    pg.wait_for_selector("[data-role=net-blocked]", timeout=60000)
    assert "customer-supplier" in pg.locator("[data-role=net-blocked]").text_content()
    pg.select_option(f"{CARD} select[data-key=kind]", "labels")
    text = _run(pg, "Centrality")
    assert "group" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_the_comparison_tab_runs_the_harness_and_says_it_is_simulated(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "compare")
    pg.fill(f"{CARD} input[data-key=n_obs]", "800")
    pg.fill(f"{CARD} input[data-key=n_assets]", "10")
    pg.fill(f"{CARD} input[data-key=n_boot]", "100")
    for name in ("ml_ridge", "net_partial_conditional", "net_leadlag"):
        pg.uncheck(f"{CARD} [data-key=strategies] input[value={name}]")
    text = _run(pg, "Benchmarks and network candidates after costs", timeout=240.0)
    assert "Evidence over all candidates" in text and "Cumulative net return" in text
    assert "SIMULATED data" in pg.locator("[data-role=net-warning]").first.text_content()
    assert pg.locator("[data-role=net-verdict]").count() >= 1
    assert not pg.problems, pg.problems
    pg.close()


def test_audit_tab_passes_and_a_bad_request_is_reported_on_the_page(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "audit")
    pg.fill(f"{CARD} input[data-key=n_obs]", "600")
    pg.fill(f"{CARD} input[data-key=n_assets]", "10")
    text = _run(pg, "PASS")
    assert "changed no output" in text
    pg.fill(f"{CARD} input[data-key=n_assets]", "5000")
    pg.click(f"{CARD} [data-role=net-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=60000)
    assert "between" in pg.locator(f"{CARD} .banner.err").text_content()
    assert all("400" in p for p in pg.problems), pg.problems                                      # the refused request is the only console complaint
    pg.close()


def test_a_long_request_is_run_as_a_background_job_and_the_page_shows_its_result(browser, live):  # noqa: F811
    """The default comparison of all 12 strategies on 2500 rows of 15 assets is estimated at more than the synchronous limit: the server answers with a job, the page polls it and then draws the result."""
    pg = _open(browser, live)
    _tab(pg, "compare")
    pg.fill(f"{CARD} input[data-key=n_obs]", "2500")
    pg.fill(f"{CARD} input[data-key=n_assets]", "15")
    pg.fill(f"{CARD} input[data-key=n_boot]", "100")
    for name in ("net_orthogonal", "net_cointegration", "net_partial_laplacian", "net_corr_neighbour"):
        pg.check(f"{CARD} [data-key=strategies] input[value={name}]")
    seen = []
    pg.on("request", lambda r: seen.append(r.url) if "/api/job/" in r.url else None)
    text = _run(pg, "Benchmarks and network candidates after costs", timeout=300.0)
    assert "Evidence over all candidates" in text and "Cumulative net return" in text
    assert seen, "the page never polled a job: the request was answered synchronously"
    assert not pg.problems, pg.problems
    pg.close()
