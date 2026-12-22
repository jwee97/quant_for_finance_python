"""The pre-registration card on the Research Evidence page in a real browser: it shows the awaiting-approval state, the recomputed checks and the consumed classification from the backend, the backend refuses a
confirmatory use of the consumed holdout and labels a retrospective one, the card fits a 390 px phone and nothing is logged as a console error. Skipped without Playwright."""
from __future__ import annotations

import pytest

from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_observatory_browser import live  # noqa: F401  (an app on synthetic prices)
from tests.test_webapp_workspaces_browser import _page, _wait_until

pytest.importorskip("playwright.sync_api")
CARD = "[data-role=prereg-card]"


def _open(browser, live, width=1400):  # noqa: F811
    pg = _page(browser, live)
    pg.set_viewport_size({"width": width, "height": 1000})
    open_tab(pg, "evidence")
    pg.wait_for_selector(CARD + " [data-role=prereg-state]", timeout=60000)
    return pg


def test_the_card_shows_an_awaiting_plan_that_is_not_frozen_with_its_blockers_and_checks(browser, live):  # noqa: F811
    pg = _open(browser, live)
    state = pg.inner_text(CARD + " [data-role=prereg-state]")
    assert "awaiting owner approval" in state and "no freeze record" in state and "hash and rule checks pass" in state
    blockers = pg.inner_text(CARD + " [data-role=prereg-blockers]")
    assert "data:" in blockers and "approval:" in blockers and "time:" in blockers
    checks = pg.inner_text(CARD + " [data-role=prereg-checks]")
    assert "no hand-picked holdout date" in checks and "FAIL" not in checks
    consumed = pg.inner_text(CARD + " [data-role=prereg-consumed]")
    assert "nvda_mu_allocation_study_v1" in consumed and "forbidden" in consumed and "consumed" in consumed
    assert "Observatory" in pg.inner_text("#evidence") and pg.locator("[data-role=obs-card]").count() == 1
    assert not pg.problems, pg.problems


def test_a_confirmatory_use_of_the_consumed_holdout_is_refused_by_the_backend_and_a_labelled_one_is_allowed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.click(CARD + " [data-role=prereg-check]")
    _wait_until(pg, "document.querySelector('[data-role=prereg-use-out]').textContent.includes('Refused')", timeout=30.0)
    assert "permanently consumed" in pg.inner_text(CARD + " [data-role=prereg-use-out]")
    pg.select_option(CARD + " select[data-key=purpose]", "retrospective")
    pg.click(CARD + " [data-role=prereg-check]")
    _wait_until(pg, "document.querySelector('[data-role=prereg-use-out]').textContent.includes('Allowed only with this label')", timeout=30.0)
    assert "not confirmatory evidence" in pg.inner_text(CARD + " [data-role=prereg-use-out]")
    pg.fill(CARD + " input[data-key=start]", "not a date")
    pg.click(CARD + " [data-role=prereg-check]")
    _wait_until(pg, "document.querySelector('[data-role=prereg-use-out] .banner.err') !== null", timeout=30.0)
    assert not [p for p in pg.problems if "400" not in p], pg.problems


def test_the_card_fits_a_phone(browser, live):  # noqa: F811
    pg = _open(browser, live, width=390)
    assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), pg.evaluate("document.documentElement.scrollWidth")
    box = pg.locator(CARD).bounding_box()
    assert box["x"] + box["width"] <= 391
    assert not [p for p in pg.problems if "400" not in p], pg.problems
