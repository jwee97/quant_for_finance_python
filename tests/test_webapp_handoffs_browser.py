"""Cross-workspace hand-offs in a real browser (MASTER_SPEC section 22, integration): the Distributional forecast, the Execution realism assumptions, the Regime study and the Alpha Lab signal each hand SETTINGS to
the Portfolio Construction Lab (the regime study also to the Alpha Lab) with provenance and a fingerprint of the request; the receiver shows where they came from, leaves its other settings alone, refuses
incompatible provenance with a visible reason; and a change in the sender's source shows up in the receiver. Desktop and a 390 px phone. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from tests import ux_probe as ux
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _start

sync_api = pytest.importorskip("playwright.sync_api")
PFE = "[data-role=pfe-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = _start(tmp_path_factory, "handoffs")
    yield running
    running.stop()


def _go(pg, page):
    pg.evaluate("(p) => window.QL.showTab(p)", page)                                          # the menu is collapsed on a phone; the hash route is what the menu sets


def _banner(pg):
    pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff]", timeout=60000)
    return pg.inner_text(f"{PFE} [data-role=pfe-handoff]")


def _pfe_kind(pg):
    return pg.input_value(f"{PFE} select[data-key=kind]")


def _fits(pg):
    assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "horizontal page scroll"


def _settle(pg, sel, timeout=240000):
    pg.wait_for_selector(sel, timeout=timeout)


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
    _settle(pg, "[data-role=dist-handoff] [data-role=handoff-send]")


@pytest.mark.parametrize("width", [1400, 390])
def test_a_density_model_is_handed_from_the_distributional_forecast_to_the_portfolio_and_follows_the_source(browser, live, width):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/forecast", width=width, height=900)
    try:
        pg.wait_for_selector("[data-role=dist-card] button[data-tab=walkforward]", timeout=60000)
        _dist_run(pg, 5)
        _fits(pg)
        models = pg.locator("[data-role=dist-handoff] select[data-handoff-key=model] option").all_inner_texts()
        assert models and set(models) <= {"constant_normal", "vol_scaled_normal", "bayes_linear", "historical", "linear_qr", "dboost_normal"}
        pg.select_option("[data-role=dist-handoff] select[data-handoff-key=model]", models[-1])
        pg.click("[data-role=dist-handoff] [data-role=handoff-send]")
        text = _banner(pg)
        assert "Received from Distributional forecasting" in text and "simulated" in text and "density_model = " + models[-1] in text and "scenarios = density_forecast" in text and "horizon = 5" in text
        assert "request " in text and len(text.split("request ")[1].split(")")[0]) == 14
        assert _pfe_kind(pg) == "distributional" and pg.input_value(f"{PFE} select[data-key=density_model]") == models[-1] and pg.input_value(f"{PFE} [data-key=horizon]") == "5"
        pg.click(f"{PFE} [data-role=handoff-back]")                                                    # the receiver can go back to the sender
        pg.wait_for_selector("[data-role=dist-card]")
        assert pg.evaluate("location.hash").startswith("#/forecast")
        _fits(pg)
        # rewrite the SOURCE: another horizon and a re-run reach the receiver, which keeps the setting the user made there in between
        _go(pg, "alphalab")
        pg.wait_for_selector(f"{PFE} [data-key=risk_aversion]")
        pg.fill(f"{PFE} [data-key=risk_aversion]", "9")
        _go(pg, "forecast")
        _dist_run(pg, 10)
        pg.click("[data-role=dist-handoff] [data-role=handoff-send]")
        text = _banner(pg)
        assert "horizon = 10" in text and pg.input_value(f"{PFE} [data-key=horizon]") == "10" and pg.input_value(f"{PFE} [data-key=risk_aversion]") == "9"
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def _exec_run(pg, tab, expect, set_fields=None, scenario=None):
    pg.click(f"[data-role=exec-card] button[data-tab={tab}]")
    if scenario:
        pg.select_option("[data-role=exec-card] select[data-key=name]", scenario)
    for k, v in (set_fields or {}).items():
        pg.fill(f"[data-role=exec-card] [data-key={k}]", str(v))
    pg.click("[data-role=exec-run]")
    _settle(pg, f"[data-role=exec-handoff]:has-text('{expect}') [data-role=handoff-send]", 120000)               # the hand-off of THIS run, not a stale one


@pytest.mark.parametrize("width", [1400, 390])
def test_execution_assumptions_become_portfolio_constraints_and_follow_the_source(browser, live, width):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/strategy", width=width, height=900)
    try:
        pg.wait_for_selector("[data-role=exec-card] button[data-tab=participation]", timeout=60000)
        _exec_run(pg, "participation", "session limit 0.07", {"max_adv_share": "0.07", "adv": "100000"})
        _fits(pg)
        pg.click("[data-role=exec-handoff] [data-role=handoff-send]")
        text = _banner(pg)
        assert "Received from Execution and backtesting realism" in text and "max_participation = 0.07" in text and "use_liquidity = true" in text
        assert _pfe_kind(pg) == "constrained" and pg.input_value(f"{PFE} [data-key=max_participation]") == "0.07" and pg.is_checked(f"{PFE} input[data-key=use_liquidity]")
        _go(pg, "strategy")
        _exec_run(pg, "participation", "session limit 0.03", {"max_adv_share": "0.03", "adv": "100000"})
        pg.click("[data-role=exec-handoff] [data-role=handoff-send]")
        _banner(pg)
        assert pg.input_value(f"{PFE} [data-key=max_participation]") == "0.03"
        _go(pg, "strategy")
        _exec_run(pg, "scenario", "borrow fee", scenario="short_carry")
        pg.click("[data-role=exec-handoff] [data-role=handoff-send]")
        text = _banner(pg)
        assert "borrow_bps = 200" in text and pg.input_value(f"{PFE} [data-key=borrow_bps]") == "200" and pg.input_value(f"{PFE} [data-key=max_participation]") == "0.03"     # the earlier limit is still there
        _go(pg, "strategy")
        _exec_run(pg, "scenario", "margin rate of 0.5263", scenario="margin_liquidation")
        pg.click("[data-role=exec-handoff] [data-role=handoff-send]")
        text = _banner(pg)
        assert "margin_rate = 0.5263" in text and pg.input_value(f"{PFE} [data-key=borrow_bps]") == "200"
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def _regime_run(pg, mode_label_text="Hidden Markov"):
    pg.wait_for_selector("[data-role=regime-bayes-card]", timeout=60000)
    pg.select_option("[data-role=regime-bayes-card] select[data-key=mode]", "hmm")                 # the Hidden Markov family
    pg.click("[data-role=rb-run]")
    _settle(pg, "[data-role=rb-handoffs] [data-role=handoff-send]", 240000)


def _rerun(pg):
    pg.wait_for_selector("[data-role=regime-bayes-card] select[data-key=mode]", timeout=60000)
    if pg.input_value("[data-role=regime-bayes-card] select[data-key=mode]") != "hmm":
        pg.select_option("[data-role=regime-bayes-card] select[data-key=mode]", "hmm")
    pg.click("[data-role=rb-run]")
    _settle(pg, "[data-role=rb-handoffs] [data-role=handoff-send]", 240000)


@pytest.mark.parametrize("width", [1400, 390])
def test_regime_settings_go_to_the_portfolio_and_the_alpha_lab_and_typed_series_are_refused(browser, live, width):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/regime", width=width, height=900)
    try:
        _regime_run(pg)
        _fits(pg)
        pg.select_option("[data-role=rb-handoffs] select[data-handoff-key=mode]", "blend")
        pg.check("[data-role=rb-handoffs] input[data-handoff-key=use_means]")
        pg.click("[data-role=rb-handoffs] [data-handoff=regime_to_pfe] [data-role=handoff-send]")
        text = _banner(pg)
        assert "Received from Regime Research Lab" in text and "mode = blend" in text and "use_means = true" in text and "platform" in text
        assert _pfe_kind(pg) == "regime" and pg.input_value(f"{PFE} select[data-key=mode]") == "blend" and pg.is_checked(f"{PFE} input[data-key=use_means]")
        assert "Settings only: nothing was computed for you" in text
        pg.click(f"{PFE} [data-role=handoff-back]")
        _rerun(pg)                                                                                      # the regime card does not keep a result across a page change: run it again
        pg.click("[data-role=rb-handoffs] [data-handoff=regime_to_alpha] [data-role=handoff-send]")
        pg.wait_for_selector("[data-role=aml-handoff]", timeout=60000)
        assert "Received from Regime Research Lab" in pg.inner_text("[data-role=aml-handoff]")
        assert pg.input_value("[data-role=aml-card][data-lab=aml-alpha] select[data-key=kind]") == "regime"
        _go(pg, "regime")
        _rerun(pg)
        pg.click("[data-role=rb-handoffs] [data-handoff=regime_to_alpha_adaptive] [data-role=handoff-send]")
        pg.wait_for_function("() => { const e = document.querySelector('[data-role=aml-card][data-lab=aml-alpha] select[data-key=kind]'); return !!e && e.value === 'combination'; }", timeout=60000)
        # a series of typed numbers is refused, with the reason beside the button
        _go(pg, "regime")
        pg.select_option("[data-role=regime-bayes-card] select[data-key=source]", "values")
        pg.fill("[data-role=regime-bayes-card] textarea[data-key=values]", ", ".join(f"{0.01 * ((i * 37) % 17 - 8):.3f}" for i in range(400)))
        pg.click("[data-role=rb-run]")
        _settle(pg, "[data-role=rb-handoffs] [data-role=handoff-send]", 240000)
        pg.click("[data-role=rb-handoffs] [data-handoff=regime_to_pfe] [data-role=handoff-send]")
        pg.wait_for_function("() => (document.querySelector('[data-handoff=regime_to_pfe] [data-role=handoff-reason]') || {}).textContent?.includes('does not accept user_file')", timeout=30000)
        assert pg.evaluate("location.hash").startswith("#/regime")                                      # nothing moved
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def _alpha_run(pg, source="platform", signal=None):
    root = "[data-role=aml-card][data-lab=aml-alpha]"
    pg.wait_for_selector(f"{root} [data-role=aml-run]", timeout=60000)
    pg.select_option(f"{root} select[data-key=kind]", "cross_section")
    pg.select_option(f"{root} select[data-key=source]", source)
    if signal:
        pg.select_option(f"{root} select[data-key=signal]", signal)
    pg.click(f"{root} [data-role=aml-run]")
    _settle(pg, f"{root} [data-role=aml-handoff-card] [data-role=handoff-send]", 240000)


@pytest.mark.parametrize("width", [1400, 390])
def test_an_alpha_signal_becomes_the_expected_return_input_of_a_portfolio_book_and_simulated_ones_are_refused(browser, live, width):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/alphalab", width=width, height=900)
    try:
        _alpha_run(pg, "simulated")
        pg.click("[data-role=aml-handoff-card] [data-role=handoff-send]")
        pg.wait_for_function("() => (document.querySelector('[data-role=aml-handoff-card] [data-role=handoff-reason]') || {}).textContent?.includes('does not accept simulated')", timeout=30000)
        assert not pg.locator(f"{PFE} [data-role=pfe-handoff]").count()
        _alpha_run(pg, "platform")
        _fits(pg)
        pg.fill("[data-role=aml-handoff-card] input[data-handoff-key=ic]", "0.05")
        pg.click("[data-role=aml-handoff-card] [data-role=handoff-send]")
        text = _banner(pg)
        assert "Received from Alpha Lab" in text and "platform" in text and "alpha_ic = 0.05" in text and "mu_method = external" in text
        first = pg.input_value(f"{PFE} [data-key=alpha_text]")
        assert _pfe_kind(pg) == "mean_variance" and pg.input_value(f"{PFE} select[data-key=mu_method]") == "external" and pg.input_value(f"{PFE} select[data-key=source]") == "platform" and ":" in first
        asof = pg.input_value(f"{PFE} [data-key=alpha_asof]")
        assert len(asof) == 10
        pg.click(f"{PFE} [data-role=pfe-run]")
        pg.wait_for_selector(f"{PFE} [data-role=pfe-results] :text('EXTERNAL ALPHA')", timeout=240000)
        assert asof in pg.inner_text(f"{PFE} [data-role=pfe-results]")
        # rewrite the SOURCE: another signal gives another vector in the receiver
        _go(pg, "alphalab")
        _alpha_run(pg, "platform", signal="lowvol_63")
        pg.click("[data-role=aml-handoff-card] [data-role=handoff-send]")
        _banner(pg)
        assert pg.input_value(f"{PFE} [data-key=alpha_text]") != first
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def test_a_regime_study_on_a_saved_experiment_with_none_saved_says_so_instead_of_doing_nothing(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/regime", width=1400, height=900)
    try:
        pg.wait_for_selector("[data-role=regime-bayes-card] select[data-key=source]", timeout=60000)
        pg.select_option("[data-role=regime-bayes-card] select[data-key=source]", "experiment")
        assert "No saved experiment yet" in pg.inner_text("[data-role=regime-bayes-card]")
        pg.click("[data-role=rb-run]")
        pg.wait_for_selector("[data-role=rb-error][role=alert]", timeout=30000)
        assert "Choose a saved experiment" in pg.inner_text("[data-role=rb-error]")
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()
