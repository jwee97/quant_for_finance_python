"""Independent browser verification of the Market microstructure card on the Execution page: no console/page errors on load and across every analysis view, garbage input is shown as a page message (not a
silent failure), the unavailable-data banner names the data, and the labels (SIMULATED / user_file) are present. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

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
CARD = "[data-role=micro-card]"
RES = "[data-role=micro-results]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("vh_root"), config)
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("vh_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-exec")
    pg.wait_for_selector(CARD, timeout=60000)
    return pg


def test_card_loads_on_the_execution_page_without_console_or_page_errors(browser, live):  # noqa: F811
    pg = _open(browser, live)
    assert pg.locator(CARD).count() == 1
    text = pg.locator(CARD).text_content()
    assert "daily bars cannot calibrate an event-level model" in text
    assert not pg.problems, pg.problems


def test_user_events_with_garbage_lines_show_a_page_message_not_a_silent_failure(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=source]", "user_file")
    pg.fill(f"{CARD} textarea[data-key=csv]", "not,a,number\nfoo bar")
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"document.querySelector('{RES}').textContent.length > 0", timeout=60000)
    assert "cannot read the line" in pg.locator(RES).text_content()
    pg.fill(f"{CARD} textarea[data-key=csv]", "\n".join(f"{0.5 * k:.3f},{k % 2}" for k in range(1, 25)))
    pg.fill(f"{CARD} input[data-key=T]", "5")                                              # T smaller than the last event: the backend refuses and the page shows it
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"document.querySelector('{RES}').textContent.length > 0", timeout=60000)
    assert "T must" in pg.locator(RES).text_content() or "event times" in pg.locator(RES).text_content()


def test_a_simulated_fit_is_labelled_and_user_events_are_labelled_user_file(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=T]", "120")
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"document.querySelector('{RES}').textContent.includes('Branching ratio')", timeout=180000)
    assert "SIMULATED" in pg.locator(RES).text_content()
    pg.select_option(f"{CARD} select[data-key=source]", "user_file")
    pg.fill(f"{CARD} textarea[data-key=csv]", "\n".join(f"{0.37 * k:.3f},{k % 2}" for k in range(1, 40)))
    pg.click("[data-role=micro-run]")
    _wait_until(pg, f"document.querySelector('{RES}').textContent.includes('user_file')", timeout=120000)
    assert not pg.problems, pg.problems


def test_every_view_runs_without_console_errors(browser, live):  # noqa: F811
    pg = _open(browser, live)
    for view, expect, timeout in (("gof", "Kolmogorov", 120000), ("forecast", "predictive", 180000), ("exec", "TWAP", 300000), ("studies", "SYNTHETIC", 60000)):
        pg.select_option(f"{CARD} select[data-key=view]", view)
        if view == "exec":
            pg.fill(f"{CARD} input[data-key=paths]", "50")
        pg.click("[data-role=micro-run]")
        _wait_until(pg, f"document.querySelector('{RES}').textContent.length > 40", timeout=timeout)
        assert "Traceback" not in pg.locator(RES).text_content()
    assert not pg.problems, pg.problems
