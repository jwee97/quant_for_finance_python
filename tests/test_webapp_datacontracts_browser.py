"""The research contracts and integrity card on the Data health page in a real browser: each tool runs from its controls against the backend, the backend's refusals reach the page, the planted-defect controls run, and the
card fits a 390 px phone without horizontal scrolling or console errors. Needs Playwright (skipped without)."""
from __future__ import annotations

import json

import pytest

from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start, _wait_until

pytest.importorskip("playwright.sync_api")
CARD = "[data-role=datacontracts-card] "
OUT = "[data-role=datacontracts-out]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = _start(tmp_path_factory, "datacontracts")
    yield running
    running.stop()


def _go(page):
    open_tab(page, "datahealth")
    page.wait_for_selector(CARD + "select[data-key=tool]", timeout=60000)
    return page


@pytest.fixture()
def pg(browser, live):  # noqa: F811
    page = _go(_open(browser, live))
    yield page
    assert not [p for p in page.problems if "400" not in p], page.problems
    page.close()


def _run(pg, button="datacontracts-run"):
    pg.click(CARD + f"[data-role={button}]")
    _wait_until(pg, f"(document.querySelector('{OUT}').textContent.length > 0) && !document.querySelector('{OUT}').textContent.includes('Working')", 30)
    return pg.inner_text(CARD + OUT)


def _tool(pg, name):
    pg.select_option(CARD + "select[data-key=tool]", name)


def test_the_card_sits_beside_the_data_layer_card_not_on_a_new_page(pg):
    assert pg.locator("[data-role=datalayer-card]").count() == 1 and pg.locator(CARD).count() == 1
    assert pg.locator("#tab-datacontracts").count() == 0


def test_a_valid_contract_is_accepted_and_a_broken_one_is_refused_by_the_backend(pg):
    out = _run(pg)
    assert "AlphaForecast is valid" in out
    rec = json.loads(pg.input_value(CARD + "textarea[data-key=record]"))
    rec["horizon_days"] = 0
    pg.fill(CARD + "textarea[data-key=record]", json.dumps(rec))
    out = _run(pg)
    assert "horizon_days must be positive" in out
    pg.fill(CARD + "textarea[data-key=record]", "{not json")
    assert "not valid JSON" in _run(pg)
    pg.select_option(CARD + "select[data-key=contract]", "FeatureSet")
    pg.fill(CARD + "textarea[data-key=record]", json.dumps({"feature_set_id": "f", "snapshot_id": "s", "as_of": "2030-03-01", "known_at": {"x": "2030-03-02"}}))
    assert "look-ahead" in _run(pg)


def test_universe_membership_shows_the_removed_asset_before_and_not_after_and_strict_refuses(pg):
    _tool(pg, "universe")
    out = _run(pg)
    assert "complete" in out and "ZZZ" in out
    rows = pg.locator(CARD + OUT + " table tbody tr")
    assert rows.count() == 3
    pg.select_option(CARD + "select[data-key=strict]", "true")
    pg.fill(CARD + "textarea[data-key=coverage]", "2021-01-01,complete")
    out = _run(pg)
    assert "not covered by a complete history" in out and pg.locator(CARD + ".banner.err").count() == 1


def test_fx_valuation_reconciles_and_the_stale_policy_refuses(pg):
    _tool(pg, "fx")
    out = _run(pg)
    assert "reconciles: true" in out and "stale rate was carried forward" in out
    pg.select_option(CARD + "select[data-key=mode]", "refuse")
    out = _run(pg)
    assert "refuses a rate older than" in out
    pg.fill(CARD + "input[data-key=at]", "2024-01-02 12:00")
    assert "usable" in _run(pg)                                                              # the rate is public only from 17:00


def test_units_calendar_and_provenance_tools(pg):
    _tool(pg, "units")
    assert "converted: 1.5" in _run(pg)
    _tool(pg, "calendar")
    out = _run(pg)
    assert "2020-11-26" in out and "is_business_day" in out
    _tool(pg, "provenance")
    out = _run(pg)
    assert "identical: false" in out and "2.000001" in out


def test_integrity_check_flags_the_planted_leak_and_passes_the_clean_builder(pg):
    _tool(pg, "integrity")
    pg.select_option(CARD + "select[data-key=check]", "truncation_invariance")
    pg.fill(CARD + "textarea[data-key=close]", ", ".join(str(100 + 0.3 * i + (i % 7) * 0.5) for i in range(120)))
    out = _run(pg)
    assert "Defect found" in out                                                              # the default builder is the planted forward-return defect
    pg.select_option(CARD + "select[data-key=builder]", "trailing_features")
    out = _run(pg)
    assert "Passed" in out


def test_the_planted_defect_controls_run_and_all_are_caught(pg):
    out = _run(pg, "datacontracts-controls")
    assert "Planted defects caught" in out
    import re

    m = re.search(r"Planted defects caught (\d+)/(\d+); clean controls passed (\d+)/(\d+)", out)
    assert m and m.group(1) == m.group(2) and m.group(3) == m.group(4) and int(m.group(2)) >= 14


def test_the_card_fits_a_390_px_phone(browser, live):  # noqa: F811
    page = _go(_open(browser, live, 390, 800))
    try:
        for tool in ("validate", "universe", "fx", "integrity"):
            _tool(page, tool)
            _run(page)
        page.click(CARD + "[data-role=datacontracts-controls]")
        _wait_until(page, f"document.querySelector('{OUT}').textContent.includes('Planted defects caught')", 30)
        overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert overflow <= 1, overflow
        box = page.locator(CARD.strip()).bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= 391
        assert not [p for p in page.problems if "400" not in p], page.problems
    finally:
        page.close()
