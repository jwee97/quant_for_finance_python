"""Verifier's browser flows for the cross-lab hand-offs (Playwright, Chromium): each hand-off is driven from the sender's controls to the receiving backend's answer on a 1400 px desktop and a 390 px phone, with the
console watched, the refusal reason read on the page and the result checked after leaving the page and coming back. The regime path is run on the REAL bundled data (the server's default loader), which is where it
matters. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from tests import ux_probe as ux
from tests.app_roots import isolated_root
from tests.test_webapp_browser import browser, open_tab  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _start, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
PFE = "[data-role=pfe-card]"


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    running = _start(tmp_path_factory, "vint")
    yield running
    running.stop()


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    cfg = load_config()
    running = server.start(App(cfg, root=isolated_root(tmp_path_factory.mktemp("vint_real"), cfg)), "127.0.0.1", 0)
    yield running
    running.stop()


def _go(pg, page):
    pg.evaluate("(p) => window.QL.showTab(p)", page)


def _fits(pg):
    assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "horizontal page scroll"


def _clean(pg):
    bad = [p for p in pg.problems if "Failed to load" not in p]
    assert not bad, bad


def _dist_run(pg, horizon):
    pg.click("[data-role=dist-card] button[data-tab=walkforward]")
    pg.wait_for_selector("[data-role=dist-card] [data-key=horizon]")
    pg.fill("[data-role=dist-card] [data-key=horizon]", str(horizon))
    pg.fill("[data-role=dist-card] [data-key=n_obs]", "1200")
    pg.fill("[data-role=dist-card] [data-key=min_train]", "500")
    pg.fill("[data-role=dist-card] [data-key=refit_every]", "60")
    for m in ("linear_qr", "dboost_normal", "bayes_linear"):
        box = pg.locator(f"[data-role=dist-card] [data-key=models] input[value={m}]")
        if box.count() and box.is_checked():
            box.uncheck()
    pg.click("[data-role=dist-run]")
    pg.wait_for_selector("[data-role=dist-handoff] [data-role=handoff-send]", timeout=240000)


def _pfe_run_and_wait(pg, ok_selector, timeout=240000):
    pg.click(f"{PFE} [data-role=pfe-run]")
    pg.wait_for_selector(f"{ok_selector}, {PFE} [data-role=pfe-error]", timeout=timeout)


@pytest.mark.parametrize("width", [1400, 390])
def test_distribution_to_portfolio_runs_end_to_end_keeps_its_result_and_shows_a_mismatch_reason(browser, syn, width):  # noqa: F811
    pg = ux.new_page(browser, syn.url + "#/forecast", width=width, height=900)
    try:
        pg.wait_for_selector("[data-role=dist-card] button[data-tab=walkforward]", timeout=60000)
        _dist_run(pg, 5)
        pg.click("[data-role=dist-handoff] [data-role=handoff-send]")
        pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff]", timeout=60000)
        assert pg.input_value(f"{PFE} select[data-key=kind]") == "distributional"
        _pfe_run_and_wait(pg, f"{PFE} [data-role=pfe-handoff-check]")
        assert pg.locator(f"{PFE} [data-role=pfe-error]").count() == 0, pg.inner_text(PFE)[-600:]
        check = pg.inner_text(f"{PFE} [data-role=pfe-handoff-check]")
        assert "accepted" in check.lower() and "horizon 5 days equals the sender's" in check and "currency" in check and "model_version equals the sender's" in check
        contracts = pg.inner_text(f"{PFE} [data-role=pfe-contracts]")
        assert "horizon (trading days)" in contracts and "5" in contracts and "model version" in contracts and "currency" in contracts
        _fits(pg)
        _go(pg, "forecast")                                                                                 # leave the page and come back: the allocation result is still there
        pg.wait_for_selector("[data-role=dist-card]")
        _go(pg, "alphalab")
        pg.wait_for_selector(f"{PFE} [data-role=pfe-contracts]", timeout=30000)
        assert "accepted" in pg.inner_text(f"{PFE} [data-role=pfe-handoff-check]").lower()
        # the user changes the horizon in the receiver: the backend refuses the stale hand-off and the page shows why
        pg.fill(f"{PFE} [data-key=horizon]", "10")
        _pfe_run_and_wait(pg, f"{PFE} [data-role=pfe-handoff-check]")
        assert "horizon mismatch" in pg.inner_text(f"{PFE} [data-role=pfe-error]")
        _fits(pg)
        _clean(pg)
    finally:
        pg.close()


def _regime_hmm_run(pg, end):
    pg.wait_for_selector("[data-role=regime-bayes-card]", timeout=60000)
    pg.select_option("[data-role=regime-bayes-card] select[data-key=mode]", "hmm")
    pg.fill("[data-role=regime-bayes-card] [data-key=start]", "2015-01-01")
    pg.fill("[data-role=regime-bayes-card] [data-key=end]", end)
    pg.click("[data-role=rb-run]")
    pg.wait_for_selector("[data-role=rb-handoffs] [data-role=handoff-send], [data-role=rb-error]", timeout=300000)
    assert pg.locator("[data-role=rb-error]").count() == 0, pg.inner_text("[data-role=rb-error]")


@pytest.mark.parametrize("width", [1400, 390])
def test_regime_path_reaches_the_portfolio_through_the_browser_on_real_data_when_the_study_ends_inside_the_book(browser, real, width):  # noqa: F811
    pg = ux.new_page(browser, real.url + "#/regime", width=width, height=900)
    try:
        _regime_hmm_run(pg, "2020-11-12")
        hint = pg.inner_text("[data-role=rb-handoffs]")
        assert "real-time FILTERED probability rows" in hint
        pg.click("[data-role=rb-handoffs] [data-handoff=regime_to_pfe] [data-role=handoff-send]")
        pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff]", timeout=60000)
        assert pg.input_value(f"{PFE} select[data-key=kind]") == "regime"
        _pfe_run_and_wait(pg, f"{PFE} [data-role=pfe-handoff-check]", 400000)
        assert pg.locator(f"{PFE} [data-role=pfe-error]").count() == 0, pg.inner_text(f"{PFE} [data-role=pfe-results]")[:600]
        text = pg.inner_text(f"{PFE} [data-role=pfe-results]")
        assert "EXTERNAL REGIME PATH" in text and "accepted" in pg.inner_text(f"{PFE} [data-role=pfe-handoff-check]").lower()
        _fits(pg)
        _go(pg, "regime")
        _go(pg, "alphalab")
        pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff-check]", timeout=30000)                          # the result survives leaving the page
        _clean(pg)
    finally:
        pg.close()


def test_the_default_regime_study_runs_to_2026_and_the_portfolio_refuses_its_path_with_the_reason_on_the_page(browser, real):  # noqa: F811
    pg = ux.new_page(browser, real.url + "#/regime", width=1400, height=900)
    try:
        _regime_hmm_run(pg, "")
        pg.click("[data-role=rb-handoffs] [data-handoff=regime_to_pfe] [data-role=handoff-send]")
        pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff]", timeout=60000)
        _pfe_run_and_wait(pg, f"{PFE} [data-role=pfe-handoff-check]", 400000)
        assert "after the last day of the data window" in pg.inner_text(f"{PFE} [data-role=pfe-error]")
        _clean(pg)
    finally:
        pg.close()


@pytest.mark.parametrize("width", [1400, 390])
def test_systemic_caps_hand_off_refusal_reason_is_visible_and_the_result_survives_navigation(browser, syn, width):  # noqa: F811
    pg = ux.new_page(browser, syn.url + "#/scenarios", width=width, height=900)
    try:
        card = "[data-role=sys-card]"
        pg.wait_for_selector(f"{card} [data-role=sys-form]", timeout=60000)
        pg.locator(f"{card} [data-key=kind]").select_option("mes")
        pg.click(f"{card} [data-role=sys-run]")
        _wait_until(pg, "document.querySelector('[data-role=sys-results]').textContent.includes('Marginal Expected Shortfall') || !!document.querySelector('[data-role=sys-error]')", timeout=120.0)
        box = "[data-role=sys-handoff]"
        pg.wait_for_selector(f"{box} [data-role=handoff-send]", timeout=30000)
        pg.select_option(f"{box} select[data-handoff-key=source]", "simulated")
        pg.fill(f"{box} input[data-handoff-key=n_assets]", "6")
        pg.click(f"{box} [data-role=handoff-send]")
        pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff]", timeout=120000)
        _pfe_run_and_wait(pg, f"{PFE} [data-role=pfe-handoff-check]")
        assert "binding" in pg.inner_text(f"{PFE} [data-role=pfe-results]").lower() and "Systemic exposure caps" in pg.inner_text(PFE)
        _fits(pg)
        _go(pg, "scenarios")
        _go(pg, "alphalab")
        pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff-check]", timeout=30000)
        # a cap naming an asset that is not in the book is refused by the backend and the page says so
        caps = pg.input_value(f"{PFE} [data-key=systemic_caps_text]")
        pg.fill(f"{PFE} [data-key=systemic_caps_text]", caps + ", NOPE:0.1")
        _pfe_run_and_wait(pg, f"{PFE} [data-role=pfe-handoff-check]")
        assert "not in the book" in pg.inner_text(f"{PFE} [data-role=pfe-error]")
        _fits(pg)
        _clean(pg)
    finally:
        pg.close()


@pytest.mark.parametrize("width", [1400, 390])
def test_rates_book_runs_from_the_page_is_labelled_simulated_and_fits_a_phone(browser, syn, width):  # noqa: F811
    pg = ux.new_page(browser, syn.url + "#/alphalab", width=width, height=900)
    try:
        pg.wait_for_selector(f"{PFE} button[data-tab=validate]", timeout=60000)
        pg.click(f"{PFE} button[data-tab=validate]")
        pg.select_option(f"{PFE} select[data-key=kind]", "rates")
        pg.check(f"{PFE} input[data-key=use_carry]")                                                        # the default (no return view) is the empty book: carry gives the optimiser something to hold
        _pfe_run_and_wait(pg, f"{PFE} [data-role=pfe-source]")
        assert pg.locator(f"{PFE} [data-role=pfe-error]").count() == 0, pg.inner_text(f"{PFE} [data-role=pfe-results]")[:500]
        assert "SIMULATED" in pg.locator(f"{PFE} [data-role=pfe-source]").text_content().upper()
        out = pg.inner_text(f"{PFE} [data-role=pfe-results]")
        assert "assumed" in out and "no yield-curve or swap history" in out and "net DV01" in out and "gross DV01" in out and "PV01" in out
        assert "net DV01 0," not in out and "gross DV01 0 per bp" not in out
        _fits(pg)
        pg.fill(f"{PFE} [data-key=dv01_limit]", "-5")                                                       # a refusal from the backend is shown, not swallowed
        _pfe_run_and_wait(pg, f"{PFE} [data-role=pfe-source]")
        assert pg.locator(f"{PFE} [data-role=pfe-error]").count() == 1
        _clean(pg)
    finally:
        pg.close()


@pytest.mark.parametrize("width", [1400, 390])
def test_fundamentals_panel_is_offered_and_the_alpha_lab_refusal_reason_is_visible(browser, syn, width):  # noqa: F811
    pg = ux.new_page(browser, syn.url, width=width, height=900)
    try:
        pg.wait_for_selector(".chip", timeout=60000)
        open_tab(pg, "fundamentals")
        pg.wait_for_selector("#fundamentals .panel", timeout=60000)
        pg.click("#fundamentals .labtop button[data-mode=lab15]")
        pg.wait_for_selector("[data-role=lab15-inputs]")
        pg.select_option("[data-role=lab15-inputs] [data-key=analysis]", "factors")
        pg.select_option("[data-role=lab15-inputs] select[data-key=kind]", "handoff")
        pg.click("#fundamentals .runbar button.btn.primary")
        pg.wait_for_selector("[data-role=fund-handoff]", timeout=90000)
        box = "[data-role=fund-handoff]"
        assert pg.locator(f"{box} [data-role=handoff-send]").count() == 1
        assert "association, not evidence of alpha" in pg.inner_text(box)
        pg.click(f"{box} [data-role=handoff-send]")
        _wait_until(pg, "((document.querySelector('[data-handoff=fund_to_alpha] [data-role=handoff-reason]') || {}).textContent || '').length > 0", timeout=30.0)
        reason = pg.inner_text(f"{box} [data-role=handoff-reason]").lower()
        assert "simulated" in reason and "not sent" in reason
        _fits(pg)
        _clean(pg)
    finally:
        pg.close()
