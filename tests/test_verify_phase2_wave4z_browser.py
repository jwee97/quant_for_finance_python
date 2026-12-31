"""Wave 4z INDEPENDENT browser verification (run ONE test at a time) of the Forecast Lab State space and Dynamic factor modes after the causal-prior / strict-input fixes (P29.2.02, P29.4.01 ui layer):
the causal / default prior choice is displayed honestly, every displayed number is a payload number, mistyped numeric fields are server-refused and shown as errors with no stale result next to them.
Skipped without Chromium. Synthetic data only."""
from __future__ import annotations

import json

import pytest

from tests.test_verify_phase2_wave4y_browser import CARD, RES, _audit, _capture, _done  # noqa: F401
from tests.test_webapp_ts_research_browser import _open, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

pytest.importorskip("playwright.sync_api")


@pytest.mark.parametrize("model,causal", [("local_level", "true"), ("local_level", "false"), ("local_linear_trend", "true"), ("local_linear_trend", "false")])
def test_prior_choice_is_sent_and_labelled_truthfully_and_every_number_is_a_payload_number(browser, live, model, causal):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "statespace")
    pg.select_option(f"{CARD} select[data-key=smodel]", model)
    pg.select_option(f"{CARD} select[data-key=scausal]", causal)
    pg.fill(f"{CARD} input[data-key=sn]", "120")
    p, st, req = _capture(pg, "/api/tsresearch/statespace")
    assert st == 200 and json.loads(req.post_data)["causal"] is (causal == "true")
    assert p["causal"]["filtered"] is (causal == "true") and p["causal"]["smoothed"] is False
    text, toks, unexplained = _audit(pg, p)
    assert ("Causality: filtered causal" in text) == (causal == "true") and ("Causality: filtered NOT causal" in text) == (causal == "false"), text[:400]
    assert ("FIRST observation" in text) == (causal == "true") and ("WHOLE-sample mean" in text) == (causal == "false")
    assert "Data: simulated" in text and toks and not unexplained, unexplained


@pytest.mark.parametrize("field,value,mode", [("sn", "abc", "statespace"), ("sn", "", "statespace"), ("dN", "abc", "dfm"), ("dk", "abc", "dfm"), ("dkmax", "", "dfm"), ("dn", "1e999", "dfm")])
def test_a_mistyped_numeric_field_is_refused_by_the_server_and_shown_as_an_error_with_no_stale_result(browser, live, field, value, mode):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", mode)
    if mode == "dfm":
        pg.fill(f"{CARD} input[data-key=dN]", "30")
        pg.fill(f"{CARD} input[data-key=dn]", "100")
    else:
        pg.fill(f"{CARD} input[data-key=sn]", "100")
    route = "/api/tsresearch/" + mode
    p, st, _ = _capture(pg, route)                                                                      # a valid run first: it must not stay on the page after the failing one
    assert st == 200
    pg.fill(f"{CARD} input[data-key={field}]", value)
    p2, st2, req = _capture(pg, route)
    assert st2 == 400, (field, value, st2)
    text = pg.locator(RES).text_content()
    assert "Could not run" in text and "Data: simulated" not in text and pg.locator(f"{RES} [role=alert]").count() == 1
    assert pg.locator("[data-role=ts-run]").is_enabled()


def test_dfm_with_the_largest_k_not_below_the_smaller_panel_dimension_shows_the_server_message(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "dfm")
    pg.fill(f"{CARD} input[data-key=dN]", "10")
    pg.fill(f"{CARD} input[data-key=dn]", "100")
    pg.fill(f"{CARD} input[data-key=dkmax]", "10")
    p, st, _ = _capture(pg, "/api/tsresearch/dfm")
    assert st == 400
    text = pg.locator(RES).text_content()
    assert "must be smaller than min(n_series, n) = 10" in text and "Bai-Ng selects" not in text
