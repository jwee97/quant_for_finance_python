"""The research data layer card on the Data health page in a real browser: each tool runs from its controls against the backend, look-ahead and missing policies are refused on the page. Needs Playwright (skipped without)."""
from __future__ import annotations

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start

pytest.importorskip("playwright.sync_api")
CARD = "[data-role=datalayer-card] "


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = _start(tmp_path_factory, "datalayer")
    yield running
    running.stop()


@pytest.fixture()
def pg(browser, live):  # noqa: F811
    page = _open(browser, live)
    page.click("#tab-datahealth")
    page.wait_for_selector(CARD + "select[data-key=tool]", timeout=60000)
    yield page
    assert not [p for p in page.problems if "400" not in p], page.problems
    page.close()


def _run(pg):
    pg.click(CARD + "[data-role=datalayer-run]")
    pg.wait_for_function("document.querySelector('[data-role=datalayer-out]').textContent.length > 0", timeout=30000)
    return pg.inner_text(CARD + "[data-role=datalayer-out]")


def test_bitemporal_as_of_shows_the_value_known_then(pg):
    out = _run(pg)
    assert "102" in out and "104" not in out and "100" not in out.split("known_at")[0].replace("2020", "")


def test_adjust_and_delisting_run_and_label_assumptions(pg):
    pg.select_option(CARD + "select[data-key=tool]", "adjust")
    out = _run(pg)
    assert "total_return" in out and "reinvested" in out
    pg.select_option(CARD + "select[data-key=tool]", "delisting")
    pg.select_option(CARD + "select[data-key=policy]", "performance_loss")
    out = _run(pg)
    assert "ASSUMPTION" in out


def test_bad_input_reported_on_the_page(pg):
    pg.select_option(CARD + "select[data-key=tool]", "adjust")
    pg.fill(CARD + "textarea[data-key=prices]", "2020-01-02,abc\n2020-01-03,2")
    out = _run(pg)
    assert "not a number" in out
    pg.select_option(CARD + "select[data-key=tool]", "quality")
    out = _run(pg)
    assert pg.locator(CARD + ".banner.err").count() == 1
