"""Wave 4d re-verification: the overlap limitation (null size 0.074 at h21 step 10) reaches the run payload and the Forecast Lab card; payload == display. Browser tests skip without Playwright."""
from __future__ import annotations

import pytest

from tests.test_verify_phase2_wave4p_api import http, live  # noqa: F401


def test_overlap_note_in_payload_states_the_measured_size_and_non_overlap_note_does_not(live):  # noqa: F811
    s, r = http(live, "/api/tsresearch/compare", {"methods": ["riskmetrics"], "horizon": 21, "seed": 1, "n_origins": 25})
    assert s == 200 and r["overlapping_targets"] is True and "0.074" in r["overlap_note"] and "above the nominal" in r["overlap_note"] and "step >= horizon" in r["overlap_note"]
    s, r2 = http(live, "/api/tsresearch/compare", {"methods": ["riskmetrics"], "horizon": 5, "seed": 1, "n_origins": 25})
    assert r2["overlapping_targets"] is False and "0.074" not in r2["overlap_note"]


pytest.importorskip("playwright.sync_api")
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _page, _wait_until  # noqa: E402


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-forecast")
    pg.wait_for_selector("[data-role=ts-research-card]", timeout=60000)
    return pg


def _run(pg):
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Comparison against random_walk')", timeout=120.0)
    return pg.locator("[data-role=ts-results]").text_content()


def test_card_shows_the_overlap_limitation_text_equal_to_the_payload_for_h21_and_not_for_h5(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill("[data-role=ts-research-card] input[data-key=horizon]", "21")
    pg.fill("[data-role=ts-research-card] input[data-key=seed]", "6")
    text = _run(pg)
    s, r = http(live, "/api/tsresearch/compare", {"dgp": "random_walk", "methods": ["riskmetrics", "hull_white"], "seed": 6, "metric": "crps", "horizon": 21, "phi": 0.0, "tier": "formal"})
    assert r["overlap_note"] in text and "0.074" in text and "above the nominal level" in text
    pg.fill("[data-role=ts-research-card] input[data-key=horizon]", "5")
    text5 = _run(pg)
    assert "0.074" not in text5 and "targets do not overlap" in text5
