"""The options and volatility lab card on the Options page, in a real browser: every tab runs against the backend, simulated and historical results are labelled, bad inputs are reported on the page, long requests run
as jobs, the validation suite is shown with its verdict, no console error appears and the card fits a phone. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser, open_tab  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=ovl-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("ovl_root"), config)
    bundle = make_bundle(n_assets=5, n=700, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("ovl_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-options")
    pg.wait_for_selector(f"{CARD} [data-role=ovl-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=ovl-run]")


def _set(pg, key, value):
    el = pg.locator(f"{CARD} [data-key={key}]")
    if el.evaluate("e => e.tagName") == "SELECT":
        el.select_option(value)
    elif el.get_attribute("type") == "checkbox":
        el.set_checked(bool(value))
    else:
        el.fill(str(value))


def _run(pg, expect=None, timeout=180.0):
    pg.click(f"{CARD} [data-role=ovl-run]")
    cond = "!!document.querySelector('[data-role=ovl-error]')"
    if expect:
        cond = f"document.querySelector('[data-role=ovl-results]').textContent.includes({expect!r}) || " + cond
    _wait_until(pg, cond, timeout=timeout)
    return pg.locator("[data-role=ovl-results]").text_content()


def _ok(pg, tab):
    assert not pg.locator("[data-role=ovl-error]").count(), (tab, pg.locator("[data-role=ovl-error]").text_content())


def test_card_mounts_on_the_options_page_with_a_tab_per_view_and_the_simulation_warning(browser, live):  # noqa: F811
    pg = _open(browser, live)
    tabs = [pg.locator(f"{CARD} button[data-tab]").nth(i).get_attribute("data-tab") for i in range(pg.locator(f"{CARD} button[data-tab]").count())]
    assert tabs == ["surface", "rough", "volstrat", "hedging", "modelrisk", "validation"]
    text = pg.locator(CARD).text_content()
    assert "no option quotes" in text and "SIMULATED" in text and not pg.problems
    pg.close()


def test_the_vogt_smile_is_fitted_with_and_without_the_constraint_and_labelled_simulated(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _set(pg, "n_points", 31)
    _set(pg, "n_starts", 2)
    text = _run(pg, "Penalty fit")
    _ok(pg, "surface")
    assert "Constrained SVI" in text and "Butterfly density" in text and "Gatheral-Jacquier" in pg.locator("[data-role=ovl-source]").locator("xpath=following-sibling::p[1]").text_content()
    assert pg.locator("[data-role=ovl-source]").get_attribute("data-source") == "simulated" and "SIMULATED" in pg.locator("[data-role=ovl-source]").text_content()
    assert not pg.problems
    pg.close()


def test_every_surface_view_runs(browser, live):  # noqa: F811
    pg = _open(browser, live)
    expect = {"essvi": "eSSVI parameters", "diagnose": "Verdicts", "localvol": "Dupire PDE", "density": "Breeden-Litzenberger"}
    for kind, text in expect.items():
        _set(pg, "kind", kind)
        pg.wait_for_selector(f"{CARD} [data-role=ovl-run]")
        out = _run(pg, text)
        _ok(pg, kind)
        assert text in out, (kind, out[:300])
    assert not pg.problems, pg.problems
    pg.close()


def test_rough_views_run_and_the_hurst_view_shows_the_noise_artefact(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "rough")
    expect = {"forward_variance": "Forward variance curve", "rbergomi": "Implied volatility smile", "rough_heston": "Mean variance", "vol_of_vol": "Implied vol-of-vol", "hurst": "Hurst estimates"}
    for kind, text in expect.items():
        _set(pg, "kind", kind)
        pg.wait_for_selector(f"{CARD} [data-role=ovl-run]")
        out = _run(pg, text)
        _ok(pg, kind)
        assert text in out, (kind, out[:300])
    _set(pg, "kind", "vol_of_vol")
    _set(pg, "source", "platform")
    out = _run(pg, "Hurst estimate of the noisy daily proxy")
    assert pg.locator("[data-role=ovl-source]").get_attribute("data-source") == "platform" and "HISTORICAL" in pg.locator("[data-role=ovl-source]").text_content()
    assert "NOT evidence of rough volatility" in out
    assert not pg.problems, pg.problems
    pg.close()


def test_volatility_strategy_views_run_and_historical_prices_are_labelled(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "volstrat")
    expect = {"heston_swaps": "Swap strikes", "replication": "Replication", "swap_value": "Seasoned variance swap", "vrp": "Variance risk premium", "signals": "Risk reversal", "dispersion": "Dispersion study", "crossasset": "Connectedness"}
    for kind, text in expect.items():
        _set(pg, "kind", kind)
        pg.wait_for_selector(f"{CARD} [data-role=ovl-run]")
        if kind == "signals":
            _set(pg, "market_days", 130)
            _set(pg, "every", 5)
        if kind == "dispersion":
            _set(pg, "n_worlds", 3)
            _set(pg, "n_days", 600)
        out = _run(pg, text, timeout=240)
        _ok(pg, kind)
        assert text in out, (kind, out[:300])
    _set(pg, "source", "platform")
    _set(pg, "tickers", "A00, A01, A02")
    _set(pg, "pair", "A00, A01")
    _run(pg, "Connectedness")
    _ok(pg, "crossasset")
    assert pg.locator("[data-role=ovl-source]").get_attribute("data-source") == "platform" and "HISTORICAL" in pg.locator("[data-role=ovl-source]").text_content()
    assert not pg.problems, pg.problems
    pg.close()


def test_hedging_views_run(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "hedging")
    expect = {"static": "Worst full-revaluation hedge error", "dynamic": "Hedging error", "costs": "proportional costs", "rl": "Learner against the exact optimum"}
    for kind, text in expect.items():
        _set(pg, "kind", kind)
        pg.wait_for_selector(f"{CARD} [data-role=ovl-run]")
        if kind == "dynamic":
            _set(pg, "n_paths", 1500)
        if kind == "rl":
            _set(pg, "n_dates", 5)
            _set(pg, "n_nodes", 21)
            _set(pg, "n_hold", 5)
            _set(pg, "n_rounds", 80)
        out = _run(pg, text, timeout=240)
        _ok(pg, kind)
        assert text in out, (kind, out[:300])
    assert not pg.problems, pg.problems
    pg.close()


def test_deep_hedging_runs_as_a_job_and_shows_the_three_rules(browser, live):  # noqa: F811
    pytest.importorskip("torch")
    pg = _open(browser, live)
    _tab(pg, "hedging")
    _set(pg, "kind", "deep")
    pg.wait_for_selector(f"{CARD} [data-role=ovl-run]")
    _set(pg, "iterations", 10)
    _set(pg, "batch", 256)
    _set(pg, "steps", 8)
    out = _run(pg, "Rules on common test paths", timeout=400)
    _ok(pg, "deep")
    assert "deep" in out and "Certainty equivalent" in out
    pg.close()


def test_model_risk_views_run(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "modelrisk")
    expect = {"stability": "Calibration of merton", "scenarios": "Joint Monte Carlo", "mot": "Model-independent bounds", "attribution": "One-step P&L"}
    for kind, text in expect.items():
        _set(pg, "kind", kind)
        pg.wait_for_selector(f"{CARD} [data-role=ovl-run]")
        if kind == "stability":
            _set(pg, "n_boot", 5)
        if kind == "scenarios":
            _set(pg, "mc_n", 600)
        if kind == "mot":
            _set(pg, "n", 31)
        out = _run(pg, text, timeout=240)
        _ok(pg, kind)
        assert text in out, (kind, out[:300])
        if kind == "scenarios":
            assert "HYPOTHETICAL" in out
    pg.close()


def test_the_validation_suite_is_shown_with_its_verdict(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "validation")
    out = _run(pg, "checks passed")
    _ok(pg, "validation")
    assert "26 of 26 checks passed" in out and pg.locator("[data-role=ovl-verdict]").get_attribute("class").endswith("ok")
    assert not pg.problems, pg.problems
    pg.close()


def test_a_bad_input_is_reported_on_the_page_not_swallowed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _set(pg, "n_starts", 99)
    _run(pg)
    assert "n_starts must be between" in pg.locator("[data-role=ovl-error]").text_content()
    _tab(pg, "modelrisk")
    _set(pg, "kind", "scenarios")
    _set(pg, "legs", "not json")
    _run(pg)
    assert "not valid JSON" in pg.locator("[data-role=ovl-error]").text_content()
    _set(pg, "legs", "[{\"K\": 100, \"T\": 1, \"qty\": 0}]")
    _run(pg)
    assert "qty must not be zero" in pg.locator("[data-role=ovl-error]").text_content()
    pg.close()


def test_the_card_fits_a_phone_in_both_themes(browser, live):  # noqa: F811
    for scheme in ("light", "dark"):
        pg = browser.new_page(viewport={"width": 390, "height": 800}, color_scheme=scheme)
        pg.problems = []
        pg.on("pageerror", lambda e: pg.problems.append(str(e)))
        pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
        pg.goto(live.url)
        pg.wait_for_selector(".chip")
        open_tab(pg, "options")
        pg.wait_for_selector(f"{CARD} [data-role=ovl-form]", timeout=60000)
        for tab, expect in (("surface", "Penalty fit"), ("rough", "Implied volatility smile"), ("volstrat", "Swap strikes"), ("hedging", "Worst full-revaluation"), ("modelrisk", "Calibration of merton"), ("validation", "checks passed")):
            _tab(pg, tab)
            if tab == "modelrisk":
                _set(pg, "n_boot", 3)
            _run(pg, expect)
            assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (scheme, tab, pg.evaluate("document.documentElement.scrollWidth"))
        assert not pg.problems, pg.problems
        pg.close()
