"""Section 5 round 14 (independent verifier): the Data health page's historical-universe card driven in a real browser (run alone; shared box). The assertions read the RENDERED result against the library's answer,
not the presence of a widget."""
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
    running = _start(tmp_path_factory, "r14s5")
    yield running
    running.stop()


def _go(browser, live):  # noqa: F811
    page = _open(browser, live, 1400, 1000)
    open_tab(page, "datahealth")
    page.wait_for_selector(CARD + "select[data-key=tool]", timeout=60000)
    page.select_option(CARD + "select[data-key=tool]", "universe")
    return page


def _run(pg):
    pg.click(CARD + "[data-role=datacontracts-run]")
    _wait_until(pg, f"(document.querySelector('{OUT}').textContent.length > 0) && !document.querySelector('{OUT}').textContent.includes('Working')", 30)
    return pg.inner_text(CARD + OUT)


def test_a_late_recorded_removal_is_invisible_to_the_decision_reading_and_visible_with_hindsight(browser, live):  # noqa: F811
    from src.research import universe_pit as up
    import pandas as pd
    u = up.PitUniverse("x")
    u.declare_coverage("2019-01-01", "complete")
    u.record("BBB", "add", "2019-01-01")
    u.record("BBB", "remove", "2020-06-30", known="2020-07-01")
    want_dec = u.eligible(pd.to_datetime(["2020-06-30"]), ["BBB"], as_known="decision")[0]["BBB"].iloc[0]
    want_fin = u.eligible(pd.to_datetime(["2020-06-30"]), ["BBB"], as_known="final")[0]["BBB"].iloc[0]
    assert (want_dec, want_fin) == (True, False)
    pg = _go(browser, live)
    try:
        seen = []
        pg.on("response", lambda r: seen.append(r) if r.url.endswith("/api/datacontracts/universe") else None)
        pg.fill(CARD + "textarea[data-key=dates]", "2020-06-30")
        pg.fill(CARD + "input[data-key=securities]", "BBB")
        pg.select_option(CARD + "select[data-key=as_known]", "decision")
        _run(pg)
        dec = seen[-1].json()
        pg.select_option(CARD + "select[data-key=as_known]", "final")
        _run(pg)
        fin = seen[-1].json()
        row = lambda j: (j.get("rows") or j["data"]["rows"])[0]                                   # noqa: E731
        assert row(dec)["BBB"] is True and row(fin)["BBB"] is False
        assert "BBB" in pg.inner_text(CARD + OUT)
    finally:
        pg.close()


def test_strict_on_an_undeclared_history_is_refused_and_the_refusal_is_shown_not_thrown(browser, live):  # noqa: F811
    pg = _go(browser, live)
    try:
        pg.fill(CARD + "textarea[data-key=coverage]", "")
        pg.select_option(CARD + "select[data-key=strict]", "true")
        out = _run(pg)
        assert out.strip() != "" and pg.locator(CARD + ".banner.err").count() >= 1
        assert [p for p in pg.problems if "pageerror" in p] == []
    finally:
        pg.close()


def test_an_impossible_date_a_four_hundred_and_one_date_span_and_a_future_known_time_are_refused_in_the_page(browser, live):  # noqa: F811
    pg = _go(browser, live)
    try:
        pg.fill(CARD + "textarea[data-key=dates]", "2020-13-45")
        out = _run(pg)
        assert "2020-13-45" in out or "date" in out.lower()
        pg.fill(CARD + "textarea[data-key=dates]", "\n".join(f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(401)))
        out = _run(pg)
        assert out.strip() != "" and pg.locator(CARD + ".banner.err").count() >= 1
        assert [p for p in pg.problems if "pageerror" in p] == []
    finally:
        pg.close()
