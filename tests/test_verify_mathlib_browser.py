"""Independent browser verification of the mathematical research library card on the Model Comparison page: no console errors or page errors while opening the card and running one method per area, the
synthetic / user-data banner matches the source, a failing known-answer check is displayed as such, results never show NaN/undefined text, and the controls come from the catalogue. Skipped when Playwright or
Chromium is missing."""

from __future__ import annotations

import pytest

from src.mathlib import catalog
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_mathlib_browser import CARD, _open, _run, live  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")


def test_card_opens_and_one_method_per_area_runs_without_console_or_page_errors_and_with_clean_text(browser, live):  # noqa: F811
    pg = _open(browser, live)
    areas = catalog.describe()["areas"]
    assert len(areas) >= 8
    options = pg.locator(CARD + "select[data-key=area] option").all_text_contents()
    assert len(options) == len(areas)
    for area in areas:
        pg.select_option(CARD + "select[data-key=area]", area["id"])
        m = area["methods"][0]
        pg.select_option(CARD + "select[data-key=method]", m["id"])
        _run(pg)
        out = pg.locator(CARD + "[data-role=ml-results]").text_content()
        assert "Synthetic data:" in out and "not market data" in out
        for bad in ("NaN", "undefined", "[object Object]", "Infinity"):
            assert bad not in out, (m["key"], bad)
        assert pg.locator(CARD + "[data-role=ml-results] .banner.err").count() == 0, m["key"]
    assert not pg.problems, pg.problems                                                           # no console error, no uncaught page error
    pg.close()


def test_a_failed_server_side_validation_is_shown_in_the_card_and_typed_data_are_labelled_as_the_users(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=area]", "survival")
    pg.select_option(CARD + "select[data-key=method]", "competing")
    pg.fill(CARD + "textarea[data-key=x]", ", ".join(str(0.1 * (i + 1)) for i in range(20)))
    pg.fill(CARD + "textarea[data-key=y]", ", ".join(["0"] * 20))                                  # no event at all: pinned defect (HTTP 500 on the server); the card must still not break
    pg.click(CARD + "[data-role=ml-run]")
    _wait_until(pg, f"document.querySelector('{CARD}[data-role=ml-results] .banner.err') !== null || document.querySelector('{CARD}[data-role=ml-results]').textContent.includes('Result')", timeout=60.0)
    assert pg.locator(CARD + "[data-role=ml-results] .banner.err").count() == 1                      # an error banner, not a blank card
    pg.fill(CARD + "textarea[data-key=y]", ", ".join(["1", "2"] * 10))
    _run(pg)
    assert "Your data:" in pg.locator(CARD + "[data-role=ml-source]").text_content()
    assert all("500" in t or "400" in t for t in pg.problems), pg.problems                         # only the browser's own log line for the refusals provoked here
    pg.close()


def test_block_one_permutation_warning_is_visible_on_the_card_and_disappears_with_a_longer_block(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=area]", "transport")
    pg.select_option(CARD + "select[data-key=method]", "shift")
    pg.fill(CARD + "input[data-key=n_perm]", "19")
    _run(pg)
    warn = pg.locator(CARD + "[data-role=ml-warning]")
    assert warn.count() == 1 and "i.i.d. permutation" in warn.first.text_content() and warn.first.is_visible()
    pg.fill(CARD + "input[data-key=block]", "10")
    _run(pg)
    assert pg.locator(CARD + "[data-role=ml-warning]").count() == 0
    assert not pg.problems, pg.problems
    pg.close()
