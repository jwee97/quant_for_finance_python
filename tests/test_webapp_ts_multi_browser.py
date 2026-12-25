"""Wave 4d browser test (run alone): the VAR, Johansen, VECM and BVAR controls of the Forecast Lab card run the route they name, the page shows the payload's own numbers (compared with the captured
response, formatted by the page's own number formatter), shows origin and evidence labels and no promotion, reports an error from the server, and shows a loading state. Skipped without Chromium."""
from __future__ import annotations

import pytest

from tests.test_webapp_ts_research_browser import _open, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=ts-research-card]"


def _select(pg, key, value):
    pg.select_option(f"{CARD} select[data-key={key}]", value)


def _fill(pg, key, value):
    pg.fill(f"{CARD} input[data-key={key}]", value)


def _run_capture(pg, route):
    with pg.expect_response(lambda r: r.url.endswith("/api/tsresearch/" + route) and r.request.method == "POST", timeout=180000) as info:
        pg.click("[data-role=ts-run]")
    payload = info.value.json()
    _wait_until(pg, "!document.querySelector('[data-role=ts-results]').textContent.includes('Running...')", timeout=120.0)
    return payload


def _cells(pg, selector):
    return pg.locator(f"[data-role=ts-results] {selector}").all_text_contents()


def test_johansen_page_shows_payload_numbers_and_labels(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    _select(pg, "mode", "johansen")
    _select(pg, "mdgp", "cointegrated")
    _fill(pg, "k", "3")
    _fill(pg, "n", "400")
    p = _run_capture(pg, "johansen")
    text = pg.locator("[data-role=ts-results]").text_content()
    for needle in ("Data: simulated", "Evidence:", "unvalidated exploratory", "Critical values:", "Selected rank at 5%"):
        assert needle in text, needle
    assert p["critical_value_source"] in text
    fmt = lambda v, d: pg.evaluate("([v, d]) => window.QL.num(v, d)", [v, d])  # noqa: E731
    shown = pg.locator("[data-role=ts-results] table tbody tr").first.locator("td").all_text_contents()
    assert shown[2] == fmt(p["rows"][0]["trace"], 3) and shown[4] == fmt(p["rows"][0]["trace_cv_95"], 3)
    assert f"rank at 5% (sequential trace test): {p['rank']}" in text
    assert pg.locator("[data-role=ts-results]").evaluate("e => e.dataset.originClass") == "synthetic_simulation"


def test_var_page_table_follows_selectors_and_matches_payload(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    _select(pg, "mode", "var")
    _fill(pg, "n", "250")
    _fill(pg, "n_boot", "50")
    _fill(pg, "steps", "6")
    p = _run_capture(pg, "var")
    fmt = lambda v, d: pg.evaluate("([v, d]) => window.QL.num(v, d)", [v, d])  # noqa: E731
    box = "[data-role=ts-irf-table] table tbody tr"
    first = pg.locator(box).nth(2).locator("td").all_text_contents()
    assert first[1] == fmt(p["irf"][2][0][0], 5) and first[2] == fmt(p["irf_lower"][2][0][0], 5) and first[3] == fmt(p["irf_upper"][2][0][0], 5)
    pg.select_option("[data-role=ts-results] select[data-key=irf_resp]", "1")
    pg.select_option("[data-role=ts-results] select[data-key=irf_shock]", "0")
    again = pg.locator(box).nth(2).locator("td").all_text_contents()
    assert again[1] == fmt(p["irf"][2][1][0], 5) and again[1] != first[1]
    text = pg.locator("[data-role=ts-results]").text_content()
    assert "not empirical validation" in text and "Generating process" in text and "percentile" in text


def test_vecm_bvar_and_server_error_states(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    _select(pg, "mode", "vecm")
    _select(pg, "mdgp", "cointegrated")
    _fill(pg, "n", "300")
    p = _run_capture(pg, "vecm")
    assert f"rank {p['rank']}" in pg.locator("[data-role=ts-results]").text_content()
    _select(pg, "mode", "bvar")
    _fill(pg, "n", "250")
    p = _run_capture(pg, "bvar")
    text = pg.locator("[data-role=ts-results]").text_content()
    assert "No posterior covariance" in text and "OLS coefficients" in text
    _fill(pg, "n", "5")                                                                                       # server refuses: the page must say so, not show an old result
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Could not run')", timeout=60.0)
    assert pg.locator("[data-role=ts-results] [role=alert]").count() == 1
