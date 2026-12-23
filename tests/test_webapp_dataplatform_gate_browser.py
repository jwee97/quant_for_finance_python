"""The licence-gate card on the Data health page in a real browser: mode, the path matrix with provenance labels, the rights matrix with reviewer and clause, the shadow log. Needs Playwright and Chromium."""
from __future__ import annotations

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start

pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live_gate(tmp_path_factory):
    running = _start(tmp_path_factory, "dataplatform_gate")
    yield running
    running.stop()


@pytest.fixture()
def pg(browser, live_gate):  # noqa: F811
    page = _open(browser, live_gate)
    yield page
    assert not page.problems, page.problems
    page.close()


def _go(pg):
    pg.click("#tab-datahealth")
    pg.wait_for_selector("#view-datahealth:not([hidden])")
    pg.wait_for_selector("[data-role=dataplatform-gate] table", timeout=60000)


def test_gate_card_shows_mode_paths_rights_and_provenance(pg):
    _go(pg)
    card = pg.locator("[data-role=dataplatform-gate]")
    assert card.count() == 1
    text = card.inner_text()
    for word in ("shadow", "Not legal advice", "Unknown is denied", "evaluated", "observed_call", "UNREAD", "Quarantined", "owner decision", "No guarded call has been recorded"):
        assert word in text, word
    tables = card.locator("table")
    assert tables.count() == 2                                                            # the path table and the rights table (the log is empty)
    assert card.locator("tbody tr").count() >= 25 + 33
    assert "data.committed_fomc_text" in text and "route.health_export" in text and "bundle.rawstore_export" in text


def test_gate_card_marks_the_wired_path_and_a_refusal(pg):
    _go(pg)
    card = pg.locator("[data-role=dataplatform-gate]")
    wired = card.locator("tbody tr:has-text('bundle.rawstore_export')")
    assert wired.inner_text().split("\t").count("yes") >= 1                               # calls the gate: yes
    refused = card.locator("tbody tr:has-text('data.committed_etf_csv')")
    assert "refuse" in refused.inner_text()
