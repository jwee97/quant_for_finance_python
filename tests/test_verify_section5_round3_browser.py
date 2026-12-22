"""Section 5 round-3 browser checks (Playwright, run alone): the three forecast samples carry stated assumptions and validate; removing the assumptions in the textarea makes the BACKEND refuse and the
page shows the rule; a number typed as a date is shown as a refusal (not accepted as 1970); the card still fits 390 px after those refusals."""
from __future__ import annotations

import json

import pytest

from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_datacontracts_browser import CARD, OUT, _go, _run, _tool  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start

pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = _start(tmp_path_factory, "datacontracts_r3")
    yield running
    running.stop()


@pytest.mark.parametrize("contract", ["AlphaForecast", "DistributionForecast", "RiskForecast"])
def test_forecast_sample_has_assumptions_and_removing_them_is_refused_by_the_backend(browser, live, contract):  # noqa: F811
    page = _go(_open(browser, live))
    try:
        page.select_option(CARD + "select[data-key=contract]", contract)
        rec = json.loads(page.input_value(CARD + "textarea[data-key=record]"))
        assert rec["assumptions"] and all(a.strip() for a in rec["assumptions"])
        assert f"{contract} is valid" in _run(page)
        for bad in ([], [""], ["  "]):
            page.fill(CARD + "textarea[data-key=record]", json.dumps({**rec, "assumptions": bad}))
            assert "assumptions" in _run(page)
        page.fill(CARD + "textarea[data-key=record]", json.dumps({k: v for k, v in rec.items() if k != "assumptions"}))
        assert "assumptions" in _run(page)
        page.fill(CARD + "textarea[data-key=record]", json.dumps({**rec, "as_of": 20300228}))
        out = _run(page)
        assert "timestamp" in out or "date" in out, out
        assert "is valid" not in out
    finally:
        page.close()


def test_a_number_in_a_date_field_of_the_universe_tool_is_not_read_as_1970(browser, live):  # noqa: F811
    page = _go(_open(browser, live))
    try:
        _tool(page, "universe")
        page.fill(CARD + "textarea[data-key=events]", "AAA,add,20190101")
        out = _run(page)
        assert "1970" not in out and ("date" in out.lower() or "not" in out.lower()), out
    finally:
        page.close()


def test_the_card_fits_390_px_after_refusals(browser, live):  # noqa: F811
    page = _go(_open(browser, live, 390, 800))
    try:
        page.fill(CARD + "textarea[data-key=record]", json.dumps({"asset": "A", "as_of": 20300228}))
        _run(page)
        overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert overflow <= 1, overflow
        assert not [p for p in page.problems if "400" not in p], page.problems
    finally:
        page.close()
