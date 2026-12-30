"""Wave 4x browser test (run alone): the State space and Dynamic factor modes of the Forecast Lab card run /api/tsresearch/statespace and /api/tsresearch/dfm; the page shows the payload's own numbers (compared with the
captured response, formatted by the page's own formatter), a MUTATION CONTROL proves the comparison can fail, labels and causal flags are shown, and a refusal is shown as an error. Skipped without Chromium."""
from __future__ import annotations

import pytest

from tests.test_webapp_ts_research_browser import _open, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=ts-research-card]"


def _capture(pg, route):
    with pg.expect_response(lambda r: r.url.endswith(route) and r.request.method == "POST", timeout=180000) as info:
        pg.click("[data-role=ts-run]")
    payload = info.value.json() if info.value.ok else None
    _wait_until(pg, "!document.querySelector('[data-role=ts-results]').textContent.includes('Running...')", timeout=60.0)
    return payload, info.value.status


def test_statespace_page_payload_equals_display_with_mutation_control_and_error_state(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "statespace")
    pg.select_option(f"{CARD} select[data-key=smodel]", "kalman_hedge_ratio")
    pg.fill(f"{CARD} input[data-key=sn]", "200")
    pg.fill(f"{CARD} input[data-key=sq]", "0.02")
    p, st = _capture(pg, "/api/tsresearch/statespace")
    assert st == 200
    text = pg.locator("[data-role=ts-results]").text_content()
    for needle in ("Data: simulated", "unvalidated exploratory", "Causality: filtered causal", "smoothed NOT causal", "fixed q", "Last dates (filtered)"):
        assert needle in text, needle
    fmt = lambda v, d: pg.evaluate("([v, d]) => window.QL.num(v, d)", [v, d])  # noqa: E731
    rows = pg.locator("[data-role=ts-results] table").nth(0).locator("tbody tr")
    assert rows.count() == len(p["tail"])
    cells = rows.nth(rows.count() - 1).locator("td").all_text_contents()
    assert cells[0] == p["tail"][-1]["date"] and cells[1] == fmt(p["tail"][-1]["beta"], 4) and cells[2] == fmt(p["tail"][-1]["alpha"], 4)
    rows.nth(0).locator("td").nth(1).evaluate("e => { e.textContent = '999.9999'; }")                 # mutation control
    assert rows.nth(0).locator("td").all_text_contents()[1] != fmt(p["tail"][0]["beta"], 4)
    pg.select_option(f"{CARD} select[data-key=smodel]", "local_level")                                    # q for a local level is refused by the server and shown
    pg.fill(f"{CARD} input[data-key=sq]", "0.02")
    _, st = _capture(pg, "/api/tsresearch/statespace")
    assert st == 400
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Could not run')", timeout=60.0)
    assert pg.locator("[data-role=ts-results] [role=alert]").count() == 1


def test_dfm_page_payload_equals_display_with_mutation_control(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "dfm")
    pg.fill(f"{CARD} input[data-key=dN]", "40")
    pg.fill(f"{CARD} input[data-key=dn]", "120")
    pg.fill(f"{CARD} input[data-key=drep]", "5")
    p, st = _capture(pg, "/api/tsresearch/dfm")
    assert st == 200
    text = pg.locator("[data-role=ts-results]").text_content()
    for needle in ("Data: simulated", "Causality: filtered causal", "parameters estimated on the whole sample: yes", "Bai-Ng selects", "Ragged-edge nowcast", "Measured selection rates"):
        assert needle in text, needle
    fmt = lambda v, d: pg.evaluate("([v, d]) => window.QL.num(v, d)", [v, d])  # noqa: E731
    assert f"IC1 {p['selected']['ic1']}, IC2 {p['selected']['ic2']}, IC3 {p['selected']['ic3']}" in text
    t0 = pg.locator("[data-role=ts-results] table").nth(0).locator("tbody tr")
    assert t0.count() == len(p["bai_ng"])
    last = t0.nth(t0.count() - 1).locator("td").all_text_contents()
    assert last[2] == fmt(p["bai_ng"][-1]["ic2"], 4)
    assert f"Nowcast RMSE {fmt(p['nowcast']['rmse'], 4)}" in text
    t0.nth(0).locator("td").nth(2).evaluate("e => { e.textContent = '999.9999'; }")
    assert t0.nth(0).locator("td").all_text_contents()[2] != fmt(p["bai_ng"][0]["ic2"], 4)
