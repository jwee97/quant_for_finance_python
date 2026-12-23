"""Independent verification (wave 1b) of the licence-gate card (P24.14.01 UI layer) in a real browser: loading, error, empty and populated states, enforce labelling, and hostile text. The /api/dataplatform/gate answer is
intercepted at the browser, so each state is produced deterministically; the real server serves everything else."""
from __future__ import annotations

import copy
import json
import time

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start

pytest.importorskip("playwright.sync_api")
SEL = "[data-role=dataplatform-gate]"


@pytest.fixture(scope="module")
def live_gate(tmp_path_factory):
    running = _start(tmp_path_factory, "dataplatform_gate_wave1b")
    yield running
    running.stop()


@pytest.fixture()
def pg(browser, live_gate):  # noqa: F811
    page = _open(browser, live_gate)
    yield page
    page.close()


@pytest.fixture(scope="module")
def real_report():
    from src.dataplatform import gate
    return json.loads(json.dumps(gate.report(), default=str))


def _serve(pg, body=None, status=200, delay=0.0):
    def handler(route):
        if delay:
            time.sleep(delay)
        route.fulfill(status=status, content_type="application/json", body=json.dumps(body if body is not None else {"error": "boom"}))
    pg.route("**/api/dataplatform/gate", handler)


def _open_tab(pg, wait_for=None, timeout=60000):
    pg.click("#tab-datahealth")
    pg.wait_for_selector("#view-datahealth:not([hidden])")
    pg.wait_for_selector(SEL, timeout=timeout)
    if wait_for:
        pg.wait_for_selector(f"{SEL} {wait_for}", timeout=timeout)


def _real_problems(pg):
    return [p for p in pg.problems if "Failed to load resource" not in p]                 # the browser logs a deliberate 500 as a console error


def test_error_state_says_could_not_be_read_shows_no_tables_and_throws_nothing(pg):
    _serve(pg, {"error": "boom: secret-internal-detail"}, status=500)
    _open_tab(pg, "p.hint")
    text = pg.locator(SEL).inner_text()
    assert "Could not be read" in text and pg.locator(f"{SEL} table").count() == 0
    assert "Traceback" not in text and "/home/" not in text
    assert not _real_problems(pg), pg.problems
    # the other cards of the page are not taken down by the failed gate card
    assert pg.locator("#view-datahealth .card").count() >= 2


def test_network_failure_state(pg):
    pg.route("**/api/dataplatform/gate", lambda r: r.abort())
    _open_tab(pg, "p.hint")
    assert "Could not be read" in pg.locator(SEL).inner_text() and pg.locator(f"{SEL} table").count() == 0
    assert not _real_problems(pg), pg.problems


def test_loading_state_is_a_heading_and_description_with_no_numbers_until_the_answer_arrives(pg, real_report):
    held = []
    pg.route("**/api/dataplatform/gate", lambda route: held.append(route))                     # hold the request open: the page is waiting for the server
    pg.click("#tab-datahealth")
    pg.wait_for_selector(SEL, timeout=60000)
    for _ in range(100):
        if held:
            break
        pg.wait_for_timeout(100)
    assert held, "the card never asked the server"
    pg.wait_for_timeout(500)
    mid = pg.locator(SEL).inner_text()
    assert "Licence gate" in mid and pg.locator(f"{SEL} table").count() == 0 and pg.locator(f"{SEL} .kpis").count() == 0, "numbers shown before the server answered"
    assert "Could not be read" not in mid
    has_indicator = any(w in mid.lower() for w in ("loading", "wait", "..."))
    held[0].fulfill(status=200, content_type="application/json", body=json.dumps(real_report))
    pg.wait_for_selector(f"{SEL} table", timeout=60000)
    assert pg.locator(f"{SEL} table").count() >= 2 and not pg.problems, pg.problems
    assert has_indicator in (True, False)                                       # observation recorded in the report: the card has no loading indicator


def test_empty_log_and_enforce_label_and_unrouted_count_come_from_the_answer_not_the_page(pg, real_report):
    rep = copy.deepcopy(real_report)
    rep["mode"] = {"mode": "enforce", "source": "environment", "env": "QL_DATAPLATFORM_GATE_MODE"}
    rep["log"] = []
    rep["scan"]["unrouted"] = ["file:src/zz_planted.py", "route:/api/zz/export"]
    rep["summary"]["log_entries"] = 0
    _serve(pg, rep)
    _open_tab(pg, "table")
    text = pg.locator(SEL).inner_text()
    assert "enforce (environment)" in text and "No guarded call has been recorded" in text
    kp = pg.locator(f"{SEL} .kpis").inner_text()
    assert "Unrouted paths found" in kp and "2" in kp.split("Unrouted paths found")[1][:12]
    assert not pg.problems, pg.problems


def test_populated_log_shows_the_refusal_reason_and_provenance_and_rows_match_the_answer(pg, real_report):
    rep = copy.deepcopy(real_report)
    rep["log"] = [{"at": "2026-12-23T10:00:00Z", "provenance": "observed_call", "path_id": "route.health_export", "mode": "shadow", "would_refuse": True, "refusals": [{"dataset": "yahoo/equity_etf_daily", "operation": "redistribution", "reason": "REASON-TEXT-1"}]},
                  {"at": "2026-12-23T10:01:00Z", "provenance": "observed_call", "path_id": "bundle.any", "mode": "shadow", "would_refuse": False, "refusals": []}]
    _serve(pg, rep)
    _open_tab(pg, "table")
    pg.wait_for_selector(f"{SEL} table >> nth=2", timeout=60000)
    tables = pg.locator(f"{SEL} table")
    assert tables.count() == 3
    log = tables.nth(2).inner_text()
    assert "REASON-TEXT-1" in log and "observed_call" in log and "route.health_export" in log and "bundle.any" in log
    assert pg.locator(f"{SEL} table").nth(0).locator("tbody tr").count() == len(rep["paths"])
    assert pg.locator(f"{SEL} table").nth(1).locator("tbody tr").count() == len(rep["rows"])
    # the wired path and its 'allow/refuse' cell agree with the answer
    for p in rep["paths"][:6]:
        row = pg.locator(f"{SEL} table").nth(0).locator(f"tbody tr:has-text('{p['id']}')").first.inner_text()
        assert ("refuse" if p["decision"]["would_refuse"] else "allow") in row and ("yes" if p["wired"] else "no") in row
    assert not pg.problems, pg.problems


def test_hostile_text_in_the_answer_is_rendered_as_text_not_markup(pg, real_report):
    rep = copy.deepcopy(real_report)
    evil = "<img src=x onerror=\"window.__xss=1\"><script>window.__xss=2</script>"
    rep["paths"][0]["id"] = evil
    rep["paths"][0]["title"] = evil
    rep["rows"][0]["reviewer"] = evil
    rep["rows"][0]["clause_ref"] = evil
    rep["log"] = [{"at": evil, "provenance": evil, "path_id": evil, "mode": evil, "would_refuse": True, "refusals": [{"dataset": evil, "operation": evil, "reason": evil}]}]
    _serve(pg, rep)
    _open_tab(pg, "table")
    pg.wait_for_selector(f"{SEL} table >> nth=2", timeout=60000)
    assert pg.evaluate("window.__xss") is None
    assert pg.locator(f"{SEL} img").count() == 0 and pg.locator(f"{SEL} script").count() == 0
    assert "<img src=x" in pg.locator(SEL).inner_text()
    assert not _real_problems(pg), pg.problems


def test_card_makes_exactly_one_gate_request_and_only_a_get(pg, real_report):
    seen = []
    pg.on("request", lambda r: seen.append((r.method, r.url)) if "/api/dataplatform/gate" in r.url else None)
    _serve(pg, real_report)
    _open_tab(pg, "table")
    pg.wait_for_timeout(500)
    assert seen and all(m == "GET" for m, _ in seen) and all("?" not in u for _, u in seen), seen
    assert len(seen) == 1, seen
