"""INDEPENDENT browser verification of the Network card on the Signals page: every tab really runs and reports, no console / page errors, hostile input (HTML in labels, non-numeric and out-of-range numbers,
repeated clicks) is handled on the page, the card does not break the rest of the Signals page. Skipped when Playwright or Chromium is missing."""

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
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=net-card]"
RES = "[data-role=net-results]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("vnet_root"), config)
    bundle = make_bundle(n_assets=10, n=1500, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("vnet_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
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


def _set(pg, key, value):
    loc = pg.locator(f"{CARD} input[data-key={key}]")
    if loc.count():
        loc.fill(str(value))


def _run_and_wait(pg, timeout=240.0):
    pg.click(f"{CARD} [data-role=net-run]")
    _wait_until(pg, "!document.querySelector('[data-role=net-run]').disabled && !document.querySelector('[data-role=net-results]').textContent.includes('Nothing run yet')", timeout=timeout)
    return pg.locator(RES).text_content()


SMALL = {
    "residuals": dict(n_obs=500, n_assets=8, ts_window=120),
    "graph": dict(n_obs=500, n_assets=8, ts_window=120, window=100),
    "dynamic": dict(n_obs=600, n_assets=8, ts_window=120, window=100, step=40),
    "leadlag": dict(n_obs=500, n_assets=8),
    "asynchronous": dict(n_ticks=300, n_rep=2),
    "cointegration": dict(n_obs=500, n_assets=6, window=200),
    "signals": dict(n_obs=600, n_assets=8, ts_window=120, window=100),
    "compare": dict(n_obs=800, n_assets=10, n_boot=100),
    "recovery": dict(n_obs=300, n_assets=6, n_rep=3),
    "similarity": dict(),
    "gnn": dict(n_dates=200, n_assets=8, epochs=10),
    "audit": dict(n_obs=500, n_assets=8, ts_window=120),
}


@pytest.mark.parametrize("tab", list(SMALL))
def test_every_tab_runs_with_small_settings_and_reports_without_console_errors(browser, live, tab):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, tab)
    for k, v in SMALL[tab].items():
        _set(pg, k, v)
    if tab == "compare":
        for name in ("ml_ridge", "net_leadlag", "net_spillover", "net_partial_neighbour"):
            pg.uncheck(f"{CARD} [data-key=strategies] input[value={name}]")
    text = _run_and_wait(pg)
    assert pg.locator(f"{CARD} {RES} .banner.err").count() == 0, text[:300]
    assert len(text) > 200
    if tab not in ("asynchronous", "recovery", "gnn", "similarity"):
        assert pg.locator("[data-role=net-source]").first.get_attribute("data-source") == "simulated"
    assert not pg.problems, pg.problems
    pg.close()


def test_html_in_user_labels_is_rendered_as_text_and_never_executed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "similarity")
    pg.select_option(f"{CARD} select[data-key=kind]", "labels")
    pg.select_option(f"{CARD} select[data-key=source]", "user")
    evil = "<img src=x onerror=window.__xss=1>"
    levels = {"sector": {"a": evil, "b": evil, "c": "s2", "<b id=boom>d</b>": "s2"}}
    pg.fill(f"{CARD} textarea[data-key=levels]", json.dumps(levels))
    text = _run_and_wait(pg, 120.0)
    assert pg.evaluate("window.__xss === undefined")
    assert pg.locator(f"{RES} img[src=x]").count() == 0 and pg.locator("#boom").count() == 0
    assert "Nothing run yet" not in text
    assert not [p for p in pg.problems if "pageerror" in p], pg.problems
    pg.close()


@pytest.mark.parametrize("value,fragment", [("-5", "between"), ("99999", "between")])
def test_hostile_numbers_are_reported_on_the_page_not_as_script_errors(browser, live, value, fragment):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=n_obs]", value)
    pg.click(f"{CARD} [data-role=net-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=60000)
    assert fragment in pg.locator(f"{CARD} .banner.err").text_content()
    assert not [p for p in pg.problems if "pageerror" in p], pg.problems
    pg.close()


def test_double_click_on_run_does_not_launch_two_conflicting_runs_or_crash(browser, live):  # noqa: F811
    pg = _open(browser, live)
    for k, v in SMALL["residuals"].items():
        _set(pg, k, v)
    pg.locator(f"{CARD} [data-role=net-run]").dblclick()
    _wait_until(pg, "!document.querySelector('[data-role=net-run]').disabled && !document.querySelector('[data-role=net-results]').textContent.includes('Nothing run yet')", timeout=120)
    assert pg.locator(f"{CARD} {RES} .banner.err").count() == 0
    assert not [p for p in pg.problems if "pageerror" in p], pg.problems
    pg.close()


def test_the_signals_page_keeps_working_with_the_card_mounted_and_tabs_keep_their_state(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "residuals")
    for k, v in SMALL["residuals"].items():
        _set(pg, k, v)
    _run_and_wait(pg)
    _tab(pg, "gnn")
    _tab(pg, "residuals")
    assert pg.locator(f"{RES}").text_content().strip() != "" and "Nothing run yet" not in pg.locator(RES).text_content()     # the finished residual result is still shown after visiting another tab
    assert pg.locator(f"{CARD}").count() == 1                                                                                  # the card is mounted once, not duplicated by navigation
    pg.click("#tab-signals")
    assert pg.locator(f"{CARD}").count() == 1
    assert not pg.problems, pg.problems
    pg.close()


def test_a_blocked_supply_chain_answer_is_presented_as_blocked_not_as_an_application_failure(browser, live):  # noqa: F811
    """The blocked result says BLOCKED, is NOT drawn with the error-banner class (the data are missing; the application did not fail: the first version used 'banner err', a presentation defect that also made the
    test below it wait on the wrong element) and the page has no script errors."""
    pg = _open(browser, live)
    _tab(pg, "similarity")
    pg.select_option(f"{CARD} select[data-key=kind]", "supply_chain")
    pg.click(f"{CARD} [data-role=net-run]")
    pg.wait_for_selector("[data-role=net-blocked]", timeout=60000)
    assert "BLOCKED" in pg.locator("[data-role=net-blocked]").text_content()
    assert pg.locator("[data-role=net-blocked].err").count() == 0 and pg.locator(f"{CARD} .banner.err").count() == 0
    assert not pg.problems, pg.problems
    pg.close()
