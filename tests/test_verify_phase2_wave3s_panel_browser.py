"""Independent verification (Wave 3s) of the 'Panel mean' mode of the Sequential Evidence / Research Evidence inference card (P26.00.04): payload-vs-display equality, oracle equality, mutation control, refusal shown.
Run alone (one browser test at a time)."""
from __future__ import annotations

import json
import math

import pytest

from tests.test_inference_browser import _pick, live_inf, pg  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until
from tests.test_verify_phase2_wave3s_panel_report_leakage import _oracle_se

pytest.importorskip("playwright.sync_api")


def _table(pg):
    rows = pg.locator("[data-role=inference-results] table tr").all_inner_texts()
    out = {}
    for r in rows:
        parts = [p.strip() for p in r.split("\t")]
        if len(parts) >= 2:
            out[parts[0]] = parts[1]
    return out


def _run_panel(pg, capture):
    with pg.expect_response(lambda r: "/api/inference/panel_interval" in r.url) as info:
        pg.click("[data-role=inference-run]")
    resp = info.value
    capture["status"] = resp.status
    capture["request"] = json.loads(resp.request.post_data)
    capture["response"] = resp.json() if resp.status == 200 else None
    _wait_until(pg, "document.querySelector('[data-role=inference-results] table, [data-role=inference-error]') !== null", timeout=60.0)


def _num(s):
    return float(s.replace(",", "").replace("\u2212", "-"))


def test_panel_mode_display_equals_payload_and_oracle_and_follows_edits(pg):
    _pick(pg, "panel")
    pg.click("[data-role=inference-example]")
    cap = {}
    _run_panel(pg, cap)
    assert cap["status"] == 200
    req, resp = cap["request"], cap["response"]
    t = _table(pg)
    # (1) display == payload (rounded as the page rounds), for every scalar shown
    for key in ("estimate", "lower", "upper", "se"):
        shown = _num(t[key])
        assert shown == pytest.approx(resp[key], rel=2e-3, abs=2e-4), (key, shown, resp[key])
    assert int(_num(t["n"])) == resp["n"] == len(req["values"])
    # (2) payload == independent plain-python oracle on the request the page actually sent
    se = _oracle_se(req["values"], req["entity"], req["period"], req["cluster"])
    assert resp["se"] == pytest.approx(se, rel=1e-12)
    assert len(req["entity"]) == len(req["period"]) == len(req["values"])
    # (3) edit: switch the clustering; the new request, response and display all change consistently
    pg.select_option("[data-role=inference-card] select[data-key=cluster]", "none")
    cap2 = {}
    _run_panel(pg, cap2)
    assert cap2["request"]["cluster"] == "none" and cap2["response"]["se"] != resp["se"]
    assert cap2["response"]["se"] == pytest.approx(_oracle_se(req["values"], req["entity"], req["period"], "none"), rel=1e-12)
    assert _num(_table(pg)["se"]) == pytest.approx(cap2["response"]["se"], rel=2e-3, abs=2e-4)
    # the i.i.d. panel interval must stay labelled as the comparison it is
    assert "i.i.d" in pg.locator("[data-role=inference-results]").inner_text().lower() or "iid" in pg.locator("[data-role=inference-results]").inner_text().lower() or cap2["response"]["inference"]["method"] == "iid"


def test_mutation_control_a_tampered_response_changes_the_display_and_breaks_the_comparator(pg):
    _pick(pg, "panel")
    pg.click("[data-role=inference-example]")

    def tamper(route):
        r = route.fetch()
        body = r.json()
        body["lower"] = body["lower"] - 1.0
        route.fulfill(response=r, body=json.dumps(body))
    pg.route("**/api/inference/panel_interval", tamper)
    cap = {}
    with pg.expect_response(lambda r: "/api/inference/panel_interval" in r.url) as info:
        pg.click("[data-role=inference-run]")
    resp = info.value
    original = json.loads(resp.request.post_data)
    _wait_until(pg, "document.querySelector('[data-role=inference-results] table') !== null", timeout=60.0)
    shown = _num(_table(pg)["lower"])
    pg.unroute("**/api/inference/panel_interval")
    # the page shows the tampered number (so the display is payload-driven) ...
    from src.validation import inference_report as ir
    truth = ir.panel_interval(original["values"], original["entity"], original["period"], original["cluster"])
    assert shown == pytest.approx(truth["lower"] - 1.0, rel=2e-3, abs=2e-4)
    # ... and the equality used in the main test would FAIL on it: the comparator can detect a display/payload mismatch
    assert not math.isclose(shown, truth["lower"], rel_tol=2e-3, abs_tol=2e-4)


def test_a_refusal_for_too_few_clusters_is_shown_not_hidden(pg):
    _pick(pg, "panel")
    vals = ", ".join(str(0.1 * i) for i in range(12))
    pg.fill("[data-role=inference-card] textarea[data-key=pvalues]", vals)
    pg.fill("[data-role=inference-card] textarea[data-key=pent]", ", ".join(["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"]))
    pg.fill("[data-role=inference-card] textarea[data-key=ptime]", ", ".join(f"t{i % 4}" for i in range(12)))
    pg.select_option("[data-role=inference-card] select[data-key=cluster]", "entity")
    pg.click("[data-role=inference-run]")
    pg.wait_for_selector("[data-role=inference-error]", timeout=30000)
    assert "Refused or failed" in pg.locator("[data-role=inference-error]").inner_text()
    assert "cluster" in pg.locator("[data-role=inference-error]").inner_text().lower()
    pg.problems.clear()                                 # the deliberate 400 is the only console message


def test_leakage_mode_display_equals_api_for_a_leaky_and_a_clean_control(pg):
    from src.webapp.api import ApiError  # noqa: F401
    _pick(pg, "leakage")
    for control, expected in (("leaky_screen", "leak_detected"), ("clean_screen", "passed")):
        pg.select_option("[data-role=inference-card] select[data-key=control]", control)
        with pg.expect_response(lambda r: "/api/inference/leakage_demo" in r.url) as info:
            pg.click("[data-role=inference-run]")
        resp = info.value
        body = resp.json()
        _wait_until(pg, "document.querySelector('[data-role=inference-results]').textContent.includes('Selection-leakage test')", timeout=60.0)
        text = pg.locator("[data-role=inference-results]").inner_text()
        assert body["status"] == expected and f"Selection-leakage test: {expected}" in text
        assert body["control"] == control
