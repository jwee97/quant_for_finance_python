"""Two cross-lab hand-offs in a real browser (MASTER_SPEC sections 12, 15, 18, 22): the Systemic Risk Lab computes exposure caps on the server and hands them to the Portfolio Construction Lab, whose own backend
enforces them; the Fundamentals Lab offers its factor panel to the Alpha Lab, which refuses a simulated one with the reason beside the button. Skipped when Playwright or Chromium is missing."""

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
CARD = "[data-role=sys-card]"
PFE = "[data-role=pfe-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("integ_root"), config)
    bundle = make_bundle(n_assets=6, n=500, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("integ_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def test_systemic_caps_are_computed_on_the_server_handed_over_and_enforced_by_the_portfolio_backend(browser, live):  # noqa: F811
    pg = _page(browser, live)
    pg.click("#tab-scenarios")
    pg.wait_for_selector(f"{CARD} [data-role=sys-form]", timeout=60000)
    pg.locator(f"{CARD} [data-key=kind]").select_option("mes")
    pg.click(f"{CARD} [data-role=sys-run]")
    _wait_until(pg, "document.querySelector('[data-role=sys-results]').textContent.includes('Marginal Expected Shortfall') || !!document.querySelector('[data-role=sys-error]')", timeout=120.0)
    box = "[data-role=sys-handoff]"
    pg.wait_for_selector(f"{box} [data-role=handoff-send]", timeout=30000)
    assert "association" in pg.inner_text(box) and "not a forecast" in pg.inner_text(box)
    pg.select_option(f"{box} select[data-handoff-key=source]", "simulated")
    pg.fill(f"{box} input[data-handoff-key=n_assets]", "6")
    pg.click(f"{box} [data-role=handoff-send]")
    pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff]", timeout=120000)
    text = pg.inner_text(f"{PFE} [data-role=pfe-handoff]")
    assert "Received from" in text and "use_systemic = true" in text
    assert pg.input_value(f"{PFE} select[data-key=kind]") == "constrained" and pg.is_checked(f"{PFE} input[data-key=use_systemic]")
    pg.click(f"{PFE} [data-role=pfe-run]")
    pg.wait_for_selector(f"{PFE} [data-role=pfe-handoff-check]", timeout=240000)
    check = pg.inner_text(f"{PFE} [data-role=pfe-handoff-check]")
    assert "accepted" in check.lower() and "asset order" in check
    assert "Systemic exposure caps" in pg.inner_text(PFE)
    assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    pg.close()


def test_a_simulated_fundamentals_panel_is_offered_but_the_alpha_lab_refuses_it_with_the_reason(browser, live):  # noqa: F811
    pg = _page(browser, live)
    open_tab(pg, "fundamentals")
    pg.wait_for_selector("#fundamentals .panel")
    pg.click("#fundamentals .labtop button[data-mode=lab15]")
    pg.wait_for_selector("[data-role=lab15-inputs]")
    pg.select_option("[data-role=lab15-inputs] [data-key=analysis]", "factors")
    pg.select_option("[data-role=lab15-inputs] select[data-key=kind]", "handoff")
    pg.click("#fundamentals .runbar button.btn.primary")
    pg.wait_for_selector("[data-role=lab15-source], [data-role=lab15-error]", timeout=60000)
    box = "[data-role=fund-handoff]"
    pg.wait_for_selector(box, timeout=30000)
    text = pg.inner_text(box)
    if pg.locator(f"{box} [data-role=handoff-send]").count():
        pg.click(f"{box} [data-role=handoff-send]")
        pg.wait_for_function("() => (document.querySelector('[data-handoff=fund_to_alpha] [data-role=handoff-reason]') || {}).textContent?.length > 0", timeout=30000)
        assert "simulated" in pg.inner_text(f"{box} [data-role=handoff-reason]").lower()
        assert pg.evaluate("location.hash") != "#/alphalab"                                         # nothing moved
    else:
        assert "Not offered" in text
    assert not pg.problems, pg.problems
    pg.close()
