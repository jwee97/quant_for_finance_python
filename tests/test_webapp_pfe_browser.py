"""The portfolio engine card (S18) in a real browser: mounted under the Alpha, Risk and Portfolio Lab page, every analysis runs from its generated controls against the backend, sources are labelled, server errors
are shown on the page, long requests run as jobs, an infeasible set is explained, the card fits a phone in both themes and the console stays clean. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_alpha_ml_browser import _set, _small
from tests.test_webapp_browser import browser, open_tab  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=pfe-card]"
SMALL = {"n_assets": 6, "n_obs": 500, "n_boot": 10, "n_points": 4, "max_dates": 5, "periods": 5, "n_draws": 15, "n_scenarios": 800, "max_scenarios": 300}


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("pfe_root"), config)
    bundle = make_bundle(n_assets=9, n=1800, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("pfe_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-alphalab")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")


def _run(pg, timeout=300.0):
    pg.click(f"{CARD} [data-role=pfe-run]")
    _wait_until(pg, f"!!document.querySelector('{CARD} [data-role=pfe-error]') || !!document.querySelector('{CARD} [data-role=pfe-source]')", timeout=timeout)
    return pg.locator(f"{CARD} [data-role=pfe-results]").text_content()


def _kinds(pg):
    out = {}
    for t in range(pg.locator(f"{CARD} button[data-tab]").count()):
        tab = pg.locator(f"{CARD} button[data-tab]").nth(t).get_attribute("data-tab")
        _tab(pg, tab)
        out[tab] = pg.locator(f"{CARD} select[data-key=kind] option").evaluate_all("els => els.map(e => e.value)")
    return out


def test_card_mounts_under_the_portfolio_lab_with_its_tabs_and_the_source_warning(browser, live):  # noqa: F811
    pg = _open(browser, live)
    tabs = [pg.locator(f"{CARD} button[data-tab]").nth(i).get_attribute("data-tab") for i in range(pg.locator(f"{CARD} button[data-tab]").count())]
    assert tabs == ["construct", "constraints", "dynamic", "analytics", "alpha", "validate"]
    text = pg.locator(CARD).text_content()
    assert "Portfolio construction and decision engine" in text and "known truth" in text and "not evidence of alpha" in text and not pg.problems
    assert pg.locator(f"{CARD} [data-role=pfe-limits]").count() == 1
    pg.close()


def test_every_analysis_runs_from_its_controls_and_labels_its_source(browser, live):  # noqa: F811
    pg = _open(browser, live)
    ran, all_kinds = 0, _kinds(pg)
    for tab, kinds in all_kinds.items():
        _tab(pg, tab)
        for kid in kinds:
            _set(pg, CARD, "kind", kid)
            pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")
            _small(pg, CARD, SMALL)
            if kid == "walk_forward":
                _set(pg, CARD, "n_obs", 1500)
                _set(pg, CARD, "window", 250)
                _set(pg, CARD, "methods", "min_variance, hrp")
            if kid == "combine":
                _set(pg, CARD, "n_obs", 800)
            out = _run(pg)
            assert not pg.locator(f"{CARD} [data-role=pfe-error]").count(), (tab, kid, pg.locator(f"{CARD} [data-role=pfe-error]").first.text_content())
            if kid != "assets":
                assert pg.locator(f"{CARD} [data-role=pfe-source]").get_attribute("data-source") in ("simulated", "platform"), (tab, kid)
                assert "SIMULATED" in pg.locator(f"{CARD} [data-role=pfe-source]").text_content()
            assert out.strip()
            ran += 1
    assert ran == sum(len(v) for v in all_kinds.values()) == 30 and not pg.problems, pg.problems
    pg.close()


def test_platform_results_are_historical_a_bad_input_is_reported_and_an_infeasible_set_is_explained(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _set(pg, CARD, "kind", "mean_variance")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")
    _set(pg, CARD, "source", "platform")
    out = _run(pg)
    txt = pg.locator(f"{CARD} [data-role=pfe-source]").text_content()
    assert "HISTORICAL" in txt and pg.locator(f"{CARD} [data-role=pfe-source]").get_attribute("data-source") == "platform"
    assert "protected" in pg.locator(CARD).text_content() and "Weights" in out and "Optimality certificate" in out and not pg.problems
    _set(pg, CARD, "source", "simulated")
    _small(pg, CARD, SMALL)
    _set(pg, CARD, "risk_aversion", 99999)
    _run(pg)
    assert "risk_aversion must be between" in pg.locator(f"{CARD} [data-role=pfe-error]").text_content()
    _set(pg, CARD, "risk_aversion", "")
    _run(pg)
    assert "must be a number" in pg.locator(f"{CARD} [data-role=pfe-error]").text_content()
    _set(pg, CARD, "risk_aversion", 5)
    _set(pg, CARD, "max_weight", 0.1)
    out = _run(pg)
    assert "infeasible" in out and "Diagnosis" in out
    assert not [x for x in pg.problems if "status of 400" not in x], pg.problems                    # the deliberate bad requests above are logged by the browser as 400s; anything else is a defect
    pg.close()


def test_a_long_request_runs_as_a_job_and_finishes(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _set(pg, CARD, "kind", "regime")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")
    _small(pg, CARD, {"n_assets": 6, "n_obs": 700})
    out = _run(pg, timeout=300)
    assert not pg.problems and "Regime-conditioned allocation" in out
    pg.close()


def test_the_card_survives_a_page_redraw_and_fits_a_phone_in_both_themes(browser, live):  # noqa: F811
    for scheme in ("light", "dark"):
        pg = browser.new_page(viewport={"width": 390, "height": 800}, color_scheme=scheme)
        pg.problems = []
        pg.on("pageerror", lambda e: pg.problems.append(str(e)))
        pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
        pg.goto(live.url)
        pg.wait_for_selector(".chip")
        open_tab(pg, "alphalab")
        pg.wait_for_selector(f"{CARD} [data-role=pfe-form]", timeout=60000)
        for tab, kid, expect in (("construct", "mean_variance", "Weights"), ("constraints", "constrained", "Constraint satisfaction"), ("analytics", "sensitivity", "Exact change"), ("validate", "assets", "Asset-class support")):
            _tab(pg, tab)
            _set(pg, CARD, "kind", kid)
            pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")
            _small(pg, CARD, SMALL)
            out = _run(pg)
            assert expect in out, (tab, kid, out[:200])
            assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (scheme, tab, kid, pg.evaluate("document.documentElement.scrollWidth"))
        pg.click("#alphalab .seg button[data-mode=risk]")                                           # the host page redraws itself: the card must come back
        pg.wait_for_selector(f"{CARD} [data-role=pfe-form]", timeout=60000)
        assert not pg.problems, pg.problems
        pg.close()
