"""The data-platform cards on the Data health page in a real browser: the provider registry with licence and quarantine columns and the quality dimension matrix without a composite score. Needs Playwright and Chromium."""
from __future__ import annotations

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start

pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live_dp(tmp_path_factory):
    running = _start(tmp_path_factory, "dataplatform")
    yield running
    running.stop()


@pytest.fixture()
def pg(browser, live_dp):  # noqa: F811
    page = _open(browser, live_dp)
    yield page
    assert not page.problems, page.problems
    page.close()


def _go(pg):
    pg.click("#tab-datahealth")
    pg.wait_for_selector("#view-datahealth:not([hidden])")
    pg.wait_for_selector("[data-role=dataplatform-quality] table", timeout=60000)


def test_registry_card_lists_rows_with_origin_terms_and_quarantine(pg):
    _go(pg)
    card = pg.locator("[data-role=dataplatform-registry]")
    assert card.count() == 1
    rows = card.locator("tbody tr")
    assert rows.count() > 25
    text = card.inner_text()
    for word in ("NOT VERIFIED", "Quarantined", "Synthetic", "Historical", "Live observation", "User provided", "not legal advice"):
        assert word in text, word
    assert "treasury_fiscaldata" in text and "Unsupported" in text


def test_quality_card_shows_dimensions_and_never_a_composite_score(pg):
    _go(pg)
    card = pg.locator("[data-role=dataplatform-quality]")
    text = card.inner_text()
    for dim in ("completeness", "validity", "uniqueness", "timeliness", "consistency", "plausibility"):
        assert dim in text
    assert "No composite score" in text and "uncalibrated heuristic" in text
    assert card.locator("tbody tr").count() >= 25


def test_cards_survive_a_dataset_change(pg):
    _go(pg)
    pg.select_option("[data-role=health-controls] select", "market")
    pg.wait_for_selector("[data-role=dataplatform-quality]:has-text('nothing to check')", timeout=60000)      # the fresh test root's market store holds no series
    assert pg.locator("[data-role=dataplatform-registry]").count() == 1
