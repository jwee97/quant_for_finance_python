"""The systemic-risk card on the Scenarios page, in a real browser: every tab runs against the backend, simulated and historical results are labelled, the integration scenario shows every parameter as calibrated or
hypothetical and refuses the forecast reading, failures are reported on the page, and the card fits a phone. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import json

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
CARD = "[data-role=sys-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("sys_root"), config)
    bundle = make_bundle(n_assets=6, n=400, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("sys_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-scenarios")
    pg.wait_for_selector(f"{CARD} [data-role=sys-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=sys-run]")


def _set(pg, key, value):
    el = pg.locator(f"{CARD} [data-key={key}]")
    if el.evaluate("e => e.tagName") == "SELECT":
        el.select_option(value)
    else:
        el.fill(str(value))


def _run(pg, expect=None, timeout=120.0):
    pg.click(f"{CARD} [data-role=sys-run]")
    cond = "!!document.querySelector('[data-role=sys-error]')"
    if expect:
        cond = f"document.querySelector('[data-role=sys-results]').textContent.includes({expect!r}) || " + cond
    _wait_until(pg, cond, timeout=timeout)
    return pg.locator("[data-role=sys-results]").text_content()


def test_card_mounts_on_the_scenarios_page_with_a_tab_per_analysis_and_the_prediction_warning(browser, live):  # noqa: F811
    pg = _open(browser, live)
    tabs = [pg.locator(f"{CARD} button[data-tab]").nth(i).get_attribute("data-tab") for i in range(pg.locator(f"{CARD} button[data-tab]").count())]
    assert tabs == ["measures", "liquidity", "stress", "firesale", "clearing", "agents", "collateral", "scenario"]
    assert "not a prediction" in pg.locator(CARD).text_content() and not pg.problems
    pg.close()


def test_covar_on_a_simulated_world_shows_the_closed_form_truth_and_labels_the_source(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _set(pg, "n_obs", 1500)
    text = _run(pg, "TRUTH")
    assert "TRUTH (closed form, normal)" in text and "quantreg" in text and pg.locator("[data-role=sys-source]").get_attribute("data-source") == "simulated"
    assert "SIMULATED" in pg.locator("[data-role=sys-source]").text_content()
    _set(pg, "source", "platform")                                                           # the platform's bundled prices: labelled historical
    pg.click(f"{CARD} [data-role=sys-run]")
    pg.wait_for_selector("[data-role=sys-source][data-source=platform]", timeout=60000)
    text = pg.locator("[data-role=sys-results]").text_content()
    assert pg.locator("[data-role=sys-source]").get_attribute("data-source") == "platform" and "HISTORICAL" in pg.locator("[data-role=sys-source]").text_content() and "TRUTH" not in text
    assert not pg.problems
    pg.close()


def test_measures_mes_lrmes_and_srisk_run(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _set(pg, "kind", "mes")
    assert "Marginal Expected Shortfall" in _run(pg, "Marginal Expected Shortfall")
    _set(pg, "kind", "lrmes")
    assert "exact normal" in _run(pg, "exact normal")
    _set(pg, "kind", "srisk")
    text = _run(pg, "aggregate shortfall")
    assert "USER-SUPPLIED" in text or "user_file" in pg.locator("[data-role=sys-source]").get_attribute("data-source")
    assert "SRISK (k = 0.08)" in text
    pg.close()


def test_a_bad_input_is_reported_on_the_page_not_swallowed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _set(pg, "q", 0.9)
    _run(pg)
    assert "q must be between" in pg.locator("[data-role=sys-error]").text_content()
    _set(pg, "q", 0.05)
    _set(pg, "kind", "srisk")
    _set(pg, "firms", "not json")
    _run(pg)
    assert "firms is not valid JSON" in pg.locator("[data-role=sys-error]").text_content()
    pg.close()


def test_every_other_tab_runs_its_default_analysis_against_the_backend(browser, live):  # noqa: F811
    pg = _open(browser, live)
    expectations = {"liquidity": "Liquidity-adjusted risk", "stress": "Reverse stress test", "firesale": "Fire-sale amplification", "clearing": "Clearing", "agents": "Agent-based liquidation", "collateral": "Result"}
    for tab, expect in expectations.items():
        _tab(pg, tab)
        text = _run(pg, expect)
        assert not pg.locator("[data-role=sys-error]").count(), (tab, pg.locator("[data-role=sys-error]").text_content())
        assert expect in text, (tab, text[:300])
    assert not pg.problems, pg.problems
    pg.close()


def test_fire_sale_views_and_the_agent_simulation_show_conservation_and_the_tipping_point(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "firesale")
    _set(pg, "kind", "endogenous")
    _set(pg, "x0", 0.07)
    text = _run(pg, "Result")
    assert "diverged" in text                                                          # the iteration confirms that no finite fixed point exists past the tipping shock
    _set(pg, "kind", "spiral")
    assert "stable linear" in _run(pg, "stable linear")
    _tab(pg, "agents")
    text = _run(pg, "conservation")
    assert "units max relative error" in text
    pg.close()


def test_scenario_tab_labels_every_parameter_and_calibration_evidence_upgrades_one(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "scenario")
    text = _run(pg, "Every parameter")
    banner = pg.locator("[data-role=sys-claim]")
    assert banner.get_attribute("data-level") == "hypothetical" and "not a forecast" in banner.text_content()
    assert pg.locator("[data-role=sys-param-table]").text_content().count("HYPOTHETICAL") >= 15 and "engine p star" in text.lower()
    ev = {"depth_total": {"source": "own study", "data_window": "2019-2023", "method": "regression", "error": "se 5%"}}
    pg.locator(f"{CARD} [data-key=_evidence]").fill(json.dumps(ev))
    text = _run(pg, "CALIBRATED")
    assert "CALIBRATED" in pg.locator("[data-role=sys-param-table]").text_content() and "regression" in text
    badge = pg.locator("[data-role=sys-status-badge][data-status=calibrated]")
    assert badge.count() == 0 or "CALIBRATED" in badge.first.text_content()
    pg.locator(f"{CARD} [data-key=_evidence]").fill("{not json")
    _run(pg)
    assert "evidence is not valid JSON" in pg.locator("[data-role=sys-error]").text_content()
    pg.locator(f"{CARD} [data-key=_evidence]").fill("")
    pg.locator(f"{CARD} [data-key=calibrate]").check()
    _run(pg, "calibrated")
    assert "daily returns" in pg.locator("[data-role=sys-param-table]").text_content()                # the calibrated volatility carries its data window
    pg.close()


def test_the_card_fits_a_phone(browser, live):  # noqa: F811
    pg = browser.new_page(viewport={"width": 390, "height": 800})
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    open_tab(pg, "scenarios")
    pg.wait_for_selector(f"{CARD} [data-role=sys-form]", timeout=60000)
    for tab, expect in (("measures", "CoVaR and DeltaCoVaR"), ("firesale", "Fire-sale amplification"), ("scenario", "Every parameter")):
        _tab(pg, tab)
        _run(pg, expect)
        assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (tab, pg.evaluate("document.documentElement.scrollWidth"))
    pg.close()
