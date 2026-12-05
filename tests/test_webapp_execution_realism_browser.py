"""The Execution realism card on the ML Strategy Explorer page, in a real browser: the audit refuses a same-close fill as realistic, every tab runs the analysis it names against the backend, simulated results are
labelled, failures are reported on the page. Skipped when Playwright or Chromium is missing."""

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
CARD = "[data-role=exec-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("exec_root"), config)
    bundle = make_bundle(n_assets=6, n=400, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("exec_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-strategy")
    pg.wait_for_selector(f"{CARD} [data-role=exec-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=exec-run]")


def _run(pg, expect, timeout=120.0):
    pg.click(f"{CARD} [data-role=exec-run]")
    _wait_until(pg, f"document.querySelector('[data-role=exec-results]').textContent.includes({expect!r}) || !!document.querySelector('[data-role=exec-error]')", timeout=timeout)
    return pg.locator("[data-role=exec-results]").text_content()


def test_the_card_names_its_limits_and_offers_every_view(browser, live):  # noqa: F811
    pg = _open(browser, live)
    text = pg.locator(CARD).text_content()
    assert "never presented as realistic" in text and "calibrated to a market" in text
    assert pg.locator(f"{CARD} button[data-tab]").count() == 7
    assert not pg.problems, pg.problems
    pg.close()


def test_a_same_close_study_is_refused_as_realistic_and_a_lagged_one_is_only_simplified(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=source]", "vectorized")
    pg.fill(f"{CARD} input[data-key=signal_lag]", "0")
    text = _run(pg, "NOT REALISTIC")
    v = pg.locator("[data-role=exec-verdict]")
    assert v.get_attribute("data-level") == "optimistic" and "OPTIMISTIC" in v.text_content() and "may NOT be presented as realistic" in text
    assert "same-close" in pg.locator("[data-role=exec-plan]").text_content() or "same_close" in pg.locator("[data-role=exec-plan]").text_content()
    pg.fill(f"{CARD} input[data-key=signal_lag]", "1")
    text = _run(pg, "SIMPLIFIED")
    assert pg.locator("[data-role=exec-verdict]").get_attribute("data-level") == "simplified" and "participation_or_volume" in text
    assert pg.locator("[data-role=exec-components-table] tbody tr").count() >= 15
    assert not pg.problems, pg.problems
    pg.close()


def test_a_declared_study_is_classified_from_the_component_statuses_and_the_adapter_is_modelled(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=fill_convention]", "same_close_assumed")
    pg.fill(f"{CARD} input[data-key=lag_sessions]", "0")
    _run(pg, "NOT REALISTIC")
    assert pg.locator("[data-role=exec-verdict]").get_attribute("data-level") == "optimistic"
    pg.select_option(f"{CARD} select[data-key=fill_convention]", "next_open")
    pg.fill(f"{CARD} input[data-key=lag_sessions]", "1")
    _run(pg, "MODELLED")
    assert pg.locator("[data-role=exec-verdict]").get_attribute("data-level") == "modelled" and "Simulated assumptions" in pg.locator("[data-role=exec-simulated]").text_content()
    pg.select_option(f"{CARD} select[data-key=source]", "adapter")
    _run(pg, "MODELLED")
    assert "may NOT" not in pg.locator("[data-role=exec-results]").text_content()
    pg.close()


def test_a_scenario_compares_the_platform_with_a_closed_form(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "scenario")
    pg.select_option(f"{CARD} select[data-key=name]", "short_carry")
    text = _run(pg, "Every check passed")
    assert "borrow fees booked" in text and pg.locator("[data-role=exec-source]").get_attribute("data-source") == "simulated"
    assert pg.locator("[data-role=exec-checks] tbody tr").count() == 4
    pg.select_option(f"{CARD} select[data-key=name]", "engine_equivalence")
    text = _run(pg, "vectorised engine")
    assert "Every check passed" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_the_order_book_studies_run_and_say_they_are_simulated(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "book")
    pg.fill(f"{CARD} input[data-key=n_rep]", "40")
    text = _run(pg, "Fill probability")
    assert "SIMULATED" in text and pg.locator("[data-role=exec-source]").get_attribute("data-source") == "simulated"
    pg.select_option(f"{CARD} select[data-key=study]", "queue")
    text = _run(pg, "pro rata")
    assert "all ahead" in text and "all behind" in text
    pg.select_option(f"{CARD} select[data-key=study]", "parent")
    pg.fill(f"{CARD} input[data-key=n_rep]", "10")
    text = _run(pg, "Largest gap")
    assert "market move" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_impact_shortfall_rules_and_participation_tabs(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "impact")
    pg.fill(f"{CARD} input[data-key=n_paths]", "5000")
    text = _run(pg, "independent linear solve")
    assert pg.locator("[data-role=exec-results] svg").count() >= 1 and "twap" in text
    _tab(pg, "shortfall")
    text = _run(pg, "Total shortfall")
    assert "62.0000" in text.replace(",", "") and pg.locator("[data-role=exec-sf-total]").get_attribute("class").endswith("ok")
    _tab(pg, "rules")
    text = _run(pg, "rounded down")
    assert "10.23" in text and "settles T+1 on 2024-07-05" in text and "TICK" in text
    _tab(pg, "participation")
    text = _run(pg, "Filled")
    assert "unfilled 710" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_a_bad_input_is_reported_on_the_page_not_swallowed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "book")
    pg.fill(f"{CARD} input[data-key=n_rep]", "1")
    _run(pg, "n_rep must be between")
    assert "n_rep must be between" in pg.locator("[data-role=exec-error]").text_content()
    pg.close()
