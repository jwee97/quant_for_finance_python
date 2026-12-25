"""Wave 4e browser test (run alone): the ARIMA mode of the Forecast Lab card runs /api/tsresearch/arima, the page shows the payload's own numbers (compared with the captured response, formatted by the page's own
formatter), a MUTATION CONTROL proves the comparison can fail, labels and the refusal of an interior gap are shown. Skipped without Chromium."""
from __future__ import annotations

import pytest

from tests.test_webapp_ts_research_browser import _open, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=ts-research-card]"


def _capture(pg):
    with pg.expect_response(lambda r: r.url.endswith("/api/tsresearch/arima") and r.request.method == "POST", timeout=180000) as info:
        pg.click("[data-role=ts-run]")
    payload = info.value.json() if info.value.ok else None
    _wait_until(pg, "!document.querySelector('[data-role=ts-results]').textContent.includes('Running...')", timeout=60.0)
    return payload


def test_arima_page_payload_equals_display_with_mutation_control_and_error_state(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "arima")
    pg.fill(f"{CARD} input[data-key=n]", "300")
    p = _capture(pg)
    text = pg.locator("[data-role=ts-results]").text_content()
    for needle in ("Data: simulated", "Evidence:", "unvalidated exploratory", "exact Gaussian likelihood", "Seasonal terms", "Residual Ljung-Box", "Forecast with 95% intervals"):
        assert needle in text, needle
    assert pg.locator("[data-role=ts-results]").evaluate("e => e.dataset.originClass") == "synthetic_simulation"
    fmt = lambda v, d: pg.evaluate("([v, d]) => window.QL.num(v, d)", [v, d])  # noqa: E731
    tables = pg.locator("[data-role=ts-results] table")
    params = tables.nth(0).locator("tbody tr")
    assert params.count() == len(p["params"])
    for i, row in enumerate(p["params"]):
        cells = params.nth(i).locator("td").all_text_contents()
        assert cells[0] == row["name"] and cells[1] == fmt(row["value"], 4)
    fc = tables.nth(1).locator("tbody tr")
    assert fc.count() == len(p["forecast"])
    last = fc.nth(len(p["forecast"]) - 1).locator("td").all_text_contents()
    assert last[1] == fmt(p["forecast"][-1]["mean"], 4) and last[2] == fmt(p["forecast"][-1]["lower"], 4) and last[3] == fmt(p["forecast"][-1]["upper"], 4)
    assert f"log-likelihood {fmt(p['loglik'], 3)}" in text and f"AIC {fmt(p['aic'], 3)}" in text
    # mutation control: change one displayed cell; the same comparison must now fail, so it is capable of failing
    tables.nth(1).locator("tbody tr").nth(0).locator("td").nth(1).evaluate("e => { e.textContent = '999.9999'; }")
    first = tables.nth(1).locator("tbody tr").nth(0).locator("td").all_text_contents()
    assert first[1] != fmt(p["forecast"][0]["mean"], 4)
    # error state: an interior gap is refused by the server and the page says so
    pg.select_option(f"{CARD} select[data-key=amissing]", "interior")
    with pg.expect_response(lambda r: r.url.endswith("/api/tsresearch/arima"), timeout=60000) as info:
        pg.click("[data-role=ts-run]")
    assert info.value.status == 400
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Could not run')", timeout=60.0)
    assert "inside the sample" in pg.locator("[data-role=ts-results]").text_content() and pg.locator("[data-role=ts-results] [role=alert]").count() == 1
