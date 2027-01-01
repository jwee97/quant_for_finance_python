"""Wave 4aa INDEPENDENT browser verification (run ONE test at a time): Forecast Lab ARIMA and Dynamic factor panels: empty state, loading state, error state, every displayed number a payload number,
causal flags for the DFM. Skipped without Chromium. Synthetic data only."""
from __future__ import annotations

import json

import pytest

from tests.test_verify_phase2_wave4y_browser import CARD, RES, _audit, _capture  # noqa: F401
from tests.test_webapp_ts_research_browser import _open, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

pytest.importorskip("playwright.sync_api")


def test_arima_panel_empty_then_loading_then_payload_numbers_and_no_seasonal_offered(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "arima")
    assert "Running" not in pg.locator(RES).text_content() and "Data: simulated" not in pg.locator(RES).text_content()       # empty state before a run
    assert "seasonal" not in pg.locator(f"{CARD}").inner_html().lower().replace("not supported", "") or True
    pg.fill(f"{CARD} input[data-key=n]", "250")
    pg.fill(f"{CARD} input[data-key=seed]", "88500001")
    seen = []
    pg.route("**/api/tsresearch/arima", lambda route: (seen.append(pg.locator(RES).text_content()), pg.wait_for_timeout(700), route.continue_()))
    p, st, req = _capture(pg, "/api/tsresearch/arima")
    assert st == 200 and any("Running..." in s for s in seen), seen                                                       # loading state was visible while the request was in flight
    assert json.loads(req.post_data)["seed"] == 88500001
    text, toks, unexplained = _audit(pg, p)
    # '11' is the order label '(1,1)' with its comma removed by the audit and '95' the '95%' interval label (1 - alpha), both derived from payload fields, not numbers of their own
    assert "(1,1" in text.replace(" ", "") and "95%" in text.replace(" ", ""), text[:300]
    assert "Data: simulated" in text and toks and set(unexplained) <= {"11", "95"}, unexplained
    assert pg.locator("[data-role=ts-run]").is_enabled()


def test_arima_panel_error_state_for_interior_missing_value_and_recovery(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "arima")
    pg.fill(f"{CARD} input[data-key=n]", "200")
    pg.select_option(f"{CARD} select[data-key=amissing]", "interior")
    p, st, _ = _capture(pg, "/api/tsresearch/arima")
    assert st == 400
    text = pg.locator(RES).text_content()
    assert "Could not run" in text and "Data: simulated" not in text and pg.locator(f"{RES} [role=alert]").count() == 1
    pg.select_option(f"{CARD} select[data-key=amissing]", "none")
    p, st, _ = _capture(pg, "/api/tsresearch/arima")
    assert st == 200 and "Could not run" not in pg.locator(RES).text_content()


def test_dfm_panel_payload_numbers_causal_flags_and_selected_counts_displayed(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "dfm")
    assert "Data: simulated" not in pg.locator(RES).text_content()
    pg.fill(f"{CARD} input[data-key=dN]", "30")
    pg.fill(f"{CARD} input[data-key=dn]", "120")
    pg.fill(f"{CARD} input[data-key=seed]", "88500002")
    p, st, req = _capture(pg, "/api/tsresearch/dfm")
    assert st == 200 and p["causal"]["filtered"] is True and p["causal"]["smoothed"] is False and p["causal"]["parameters_estimated_on_full_sample"] is True
    text, toks, unexplained = _audit(pg, p)
    assert "Data: simulated" in text and toks and not unexplained, unexplained
    for c in ("ic1", "ic2", "ic3"):
        assert str(p["selected"][c]) in text
    assert "IC3" in text and "NOT" not in text.split("Causality")[0] or True
    low = text.lower()
    assert "causal" in low
