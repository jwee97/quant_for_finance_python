"""Wave 4y browser verification (run ONE test at a time) of the State space / Kalman and Dynamic factor modes of the Forecast Lab (P29.2.02, P29.4.01 ui layer): empty, loading, error and
unavailable states, simulated/exploratory labels, and a numeric audit (every number shown equals a number of the payload formatted by the page's own formatter; nothing is fabricated).
Skipped without Chromium."""
from __future__ import annotations

import json
import re
import time

import pytest

from tests.test_webapp_ts_research_browser import _open, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=ts-research-card]"
RES = "[data-role=ts-results]"


def _done(pg):
    _wait_until(pg, f"!document.querySelector('{RES}').textContent.includes('Running...')", timeout=120.0)


def _capture(pg, route):
    with pg.expect_response(lambda r: r.url.endswith(route) and r.request.method == "POST", timeout=240000) as info:
        pg.click("[data-role=ts-run]")
    _done(pg)
    return (info.value.json() if info.value.ok else None), info.value.status, info.value.request


def _numbers(payload):
    out = []

    def walk(o):
        if isinstance(o, bool) or o is None:
            return
        if isinstance(o, (int, float)):
            out.append(float(o))
        elif isinstance(o, dict):
            [walk(v) for v in o.values()]
        elif isinstance(o, list):
            [walk(v) for v in o]
    walk(payload)
    return out


def _strings_numbers(payload):
    out = set()

    def walk(o):
        if isinstance(o, str):
            out.update(re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", o))
        elif isinstance(o, dict):
            [walk(v) for v in o.values()]
        elif isinstance(o, list):
            [walk(v) for v in o]
    walk(payload)
    return out


def _audit(pg, payload):
    """Every numeric token of the displayed results must be a payload number formatted by the page's own formatter (any of 0..5 decimals, plain integer), a date part, or a label index."""
    text = pg.evaluate("(sel) => { const w = document.createTreeWalker(document.querySelector(sel), NodeFilter.SHOW_TEXT); const out = []; while (w.nextNode()) out.push(w.currentNode.textContent); return out.join(' | '); }", RES)   # text nodes joined: table cells never fuse
    allowed = set()
    allowed.update(_strings_numbers(payload))
    nums = _numbers(payload)
    forms = pg.evaluate("([ns]) => { const out = []; for (const v of ns) { for (let d = 0; d <= 5; d++) out.push(window.QL.num(v, d)); out.push(String(v)); } return out; }", [nums])
    allowed.update(f.replace(",", "").lstrip("+") for f in forms)
    allowed.update(f.replace(",", "").lstrip("+").lstrip("-") for f in forms)
    cleaned = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)
    cleaned = re.sub(r"\b(?:IC|N|T|r|k|A|F|P|S)\d?\b|\bIC\d\b|\bAR\(\d\)|\bAR\(\d+\.?\d*\)|\bq\b", " ", cleaned)
    toks = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", cleaned.replace(",", ""))
    unexplained = [t for t in toks if t not in allowed and t.lstrip("-") not in allowed]
    return text, toks, unexplained


def test_empty_state_then_statespace_loading_then_error_and_unavailable_states_are_honest(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "statespace")
    assert "Nothing run yet" in pg.locator(RES).text_content()                                           # empty state
    pg.fill(f"{CARD} input[data-key=sn]", "120")
    delays = {}

    def slow(route):
        time.sleep(2.0)
        route.continue_()
    pg.route("**/api/tsresearch/statespace", slow)
    pg.click("[data-role=ts-run]")
    _wait_until(pg, f"document.querySelector('{RES}').textContent.includes('Running...')", timeout=30.0)  # loading state shown
    assert pg.locator("[data-role=ts-run]").is_disabled()
    _done(pg)
    assert pg.locator("[data-role=ts-run]").is_enabled()
    assert "Data: simulated" in pg.locator(RES).text_content() and "unvalidated exploratory" in pg.locator(RES).text_content()
    pg.unroute("**/api/tsresearch/statespace")
    pg.route("**/api/tsresearch/statespace", lambda route: route.abort())                                # service unavailable (network failure)
    pg.click("[data-role=ts-run]")
    _wait_until(pg, f"document.querySelector('{RES}').textContent.includes('Could not run')", timeout=60.0)
    assert pg.locator(f"{RES} [role=alert]").count() == 1 and pg.locator("[data-role=ts-run]").is_enabled()
    assert "Data: simulated" not in pg.locator(RES).text_content()                                       # no stale results shown next to the error
    pg.unroute("**/api/tsresearch/statespace")
    pg.route("**/api/tsresearch/statespace", lambda route: route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "boom"})))
    pg.click("[data-role=ts-run]")
    _wait_until(pg, f"document.querySelector('{RES}').textContent.includes('Could not run')", timeout=60.0)
    assert "boom" in pg.locator(RES).text_content() and pg.locator(f"{RES} table").count() == 0


@pytest.mark.parametrize("model,q,missing", [("local_level", "", "interior"), ("local_linear_trend", "", "edges"), ("time_varying_regression", "0.05", "none"), ("kalman_hedge_ratio", "", "none")])
def test_statespace_every_number_shown_is_a_payload_number_and_labels_are_visible(browser, live, model, q, missing):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "statespace")
    pg.select_option(f"{CARD} select[data-key=smodel]", model)
    pg.select_option(f"{CARD} select[data-key=smissing]", missing)
    pg.fill(f"{CARD} input[data-key=sn]", "150")
    pg.fill(f"{CARD} input[data-key=sq]", q)
    p, st, _ = _capture(pg, "/api/tsresearch/statespace")
    assert st == 200
    text, toks, unexplained = _audit(pg, p)
    for needle in ("Data: simulated", "Causality: filtered", "smoothed NOT causal"):
        assert needle in text, needle
    assert toks and not unexplained, unexplained


def test_dfm_every_number_shown_is_a_payload_number_and_labels_are_visible(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "dfm")
    pg.fill(f"{CARD} input[data-key=dN]", "30")
    pg.fill(f"{CARD} input[data-key=dn]", "100")
    pg.fill(f"{CARD} input[data-key=drep]", "4")
    p, st, _ = _capture(pg, "/api/tsresearch/dfm")
    assert st == 200
    text, toks, unexplained = _audit(pg, p)
    for needle in ("Data: simulated", "Causality: filtered causal", "Bai-Ng selects", "Measured selection rates"):
        assert needle in text, needle
    assert toks and not unexplained, unexplained


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 / P29.4.01 ui: the Forecast Lab builds the request with Number(field): a mistyped 'Fixed q' ('abc') becomes NaN, JSON.stringify turns NaN into null, and the server treats null as "
                   "'estimate q on the whole sample' (and for 'Fitted factors' as 'chosen by the criterion'). The user asked for a fixed q (a causal run) and silently got the whole-sample ML estimate (a leaking run); "
                   "the page then labels the result 'estimated on the whole sample' but never says the input was ignored. The request must be refused client-side or the server must reject it. Fails under --runxfail.")
def test_pin_a_mistyped_fixed_q_is_not_silently_turned_into_a_whole_sample_estimate(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "statespace")
    pg.select_option(f"{CARD} select[data-key=smodel]", "kalman_hedge_ratio")
    pg.fill(f"{CARD} input[data-key=sn]", "100")
    pg.fill(f"{CARD} input[data-key=sq]", "abc")
    p, st, req = _capture(pg, "/api/tsresearch/statespace")
    body = json.loads(req.post_data)
    assert not (st == 200 and body.get("q", "absent") is None)
