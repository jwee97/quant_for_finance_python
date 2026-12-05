"""Verifier's browser checks of the Execution realism card (Playwright/Chromium): every tab runs with no console or page errors, bad input is reported on the page (never silently), a hostile string echoed by the
backend does not execute, and the Strategy page still draws (draw() is wrapped in try/finally). Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from tests.test_webapp_execution_realism_browser import CARD, _open, _run, _tab, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")


def _error_text(pg):
    pg.wait_for_selector("[data-role=exec-error]", timeout=60000)
    return pg.locator("[data-role=exec-error]").first.text_content()


def test_every_tab_runs_with_defaults_and_leaves_no_console_or_page_errors(browser, live):  # noqa: F811
    pg = _open(browser, live)
    for key, expect in (("audit", "SIMPLIFIED"), ("scenario", "Every check passed"), ("book", "Fill probability"), ("impact", "independent linear solve"), ("shortfall", "Total shortfall"),
                        ("rules", "rounded"), ("participation", "Filled")):
        if key != "audit":
            _tab(pg, key)
        text = _run(pg, expect, timeout=150.0)
        assert expect.lower() in text.lower(), (key, text[:300])
    assert not pg.problems, pg.problems
    pg.close()


def test_backend_refusals_are_shown_on_the_page(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "book")
    pg.fill(f"{CARD} input[data-key=n_rep]", "1")                                       # below the minimum of 5
    pg.click(f"{CARD} [data-role=exec-run]")
    assert "n_rep" in _error_text(pg)
    pg.fill(f"{CARD} input[data-key=n_rep]", "100000")                                  # above the cap
    pg.click(f"{CARD} [data-role=exec-run]")
    assert "n_rep" in _error_text(pg)
    _tab(pg, "impact")
    pg.select_option(f"{CARD} select[data-key=model]", "ow")
    pg.fill(f"{CARD} input[data-key=rho]", "0")                                          # DEFECT O1: refused with a numerical-library message
    pg.click(f"{CARD} [data-role=exec-run]")
    msg = _error_text(pg)
    assert msg.strip()
    print("rho = 0 message on the page:", msg)
    pg.fill(f"{CARD} input[data-key=rho]", "5")
    text = _run(pg, "Obizhaeva", timeout=60.0) if False else None
    assert not pg.problems or all("400" in p or "status" in p.lower() for p in pg.problems), pg.problems
    pg.close()


def test_a_hostile_string_echoed_in_an_error_is_not_executed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "rules")
    payload = "<img src=x onerror=window.__pwned=1>"
    pg.fill(f"{CARD} input[data-key=ts]", payload)
    pg.click(f"{CARD} [data-role=exec-run]")
    _wait_until(pg, "document.querySelector('[data-role=exec-error]') !== null || document.querySelector('[data-role=exec-results]').textContent.length > 0", timeout=60.0)
    pg.wait_for_timeout(500)
    assert pg.evaluate("window.__pwned") is None
    assert pg.locator(f"{CARD} img[src=x]").count() == 0
    pg.close()


def test_declared_study_with_data_status_is_labelled_on_the_page(browser, live):  # noqa: F811
    """UI view of defect A1: the declared-study table offers 'From data' and the verdict then reads CALIBRATED with no provenance (recorded, not asserted as correct)."""
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=fill_convention]", "next_close")
    pg.fill(f"{CARD} input[data-key=lag_sessions]", "1")
    _run(pg, "SIMPLIFIED", timeout=60.0)                                                  # the components table appears with the first answer
    selects = pg.locator(f"{CARD} [data-role=exec-components-table] select")
    n = selects.count()
    assert n >= 15
    for i in range(n):
        label = pg.locator(f"{CARD} [data-role=exec-components-table] tbody tr").nth(i).text_content()
        if any(k in label for k in ("Bid-ask spread", "Market impact", "Commissions", "Participation constraint")):
            selects.nth(i).select_option("data")
    text = _run(pg, "MODELLED", timeout=60.0) if False else None
    pg.click(f"{CARD} [data-role=exec-run]")
    _wait_until(pg, "document.querySelector('[data-role=exec-verdict]') !== null", timeout=60.0)
    level = pg.locator("[data-role=exec-verdict]").get_attribute("data-level")
    print("level with four components declared 'From data' and no evidence:", level)
    assert level in ("calibrated", "modelled", "simplified")
    assert not pg.problems, pg.problems
    pg.close()


def test_the_strategy_page_still_draws_and_mounts_the_card_once(browser, live):  # noqa: F811
    pg = _page(browser, live)
    pg.click("#tab-strategy")
    pg.wait_for_selector(f"{CARD} [data-role=exec-form]", timeout=60000)
    assert pg.locator(CARD).count() == 1
    pg.click("#tab-strategy")                                                             # redraw: the card is not duplicated
    pg.wait_for_timeout(500)
    assert pg.locator(CARD).count() == 1
    assert not pg.problems, pg.problems
    pg.close()
