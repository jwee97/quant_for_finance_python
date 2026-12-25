"""Wave 4c re-verification (independent) of the /api/tsresearch/* routes and the Forecast Lab card: HAR through compare, payload == display for the new fields, search-size bodies, overlap labels. SYNTHETIC data.
Browser tests skip when Playwright/Chromium is missing."""
from __future__ import annotations

import json
import re

import pytest

from tests.test_verify_phase2_wave4p_api import http, live  # noqa: F401  (module-scoped live server fixture)


def test_search_size_and_step_cannot_be_set_through_the_compare_body(live):  # noqa: F811
    for extra in ({"search_size": 1}, {"search_size": 10 ** 9}, {"step": 1}, {"baselines": []}, {"refit_days": 1}):
        s, r = http(live, "/api/tsresearch/compare", extra)
        assert s == 400 and "error" in r, extra


def test_har_runs_through_compare_with_the_full_new_payload_and_is_reproducible(live):  # noqa: F811
    body = {"dgp": "regimes", "methods": ["har", "garch"], "seed": 5, "metric": "qlike", "horizon": 5, "n_origins": 30}
    s, r = http(live, "/api/tsresearch/compare", body)
    assert s == 200 and "har" in r["candidates"] and r["source"] == "simulated" and r["status"]["promotion_eligible"] is False and r["primary_metric"] == "qlike"
    rep = r["report"]
    assert rep["hypotheses_tested"] == rep["search_size"] == len(rep["comparisons"]) == 5 and rep["step"] == 10 and rep["evidence_hash"] == r["identity"]["hash"]
    har = next(c for c in rep["comparisons"] if c["model"] == "har")
    assert har["mean_loss"] == pytest.approx(r["mean_loss"]["har"]) and har["mean_loss_benchmark"] == pytest.approx(r["mean_loss"]["random_walk"])
    assert har["loss_difference"] == pytest.approx(har["mean_loss_benchmark"] - har["mean_loss"]) and (har["skill"] > 0) == (har["loss_difference"] > 0)
    assert har["dm_p_search_adjusted"] == pytest.approx(min(1.0, har["dm_p_one_sided"] * rep["search_size"]))
    assert r["fit_calls"]["har"] == r["fit_calls"]["random_walk"] and r["stale_state_reused"]["har"] == 0
    s2, r2 = http(live, "/api/tsresearch/compare", body)
    assert r2 == r
    json.dumps(r, allow_nan=False)


def test_overlap_labels_in_the_payload_for_horizon_21(live):  # noqa: F811
    s, r = http(live, "/api/tsresearch/compare", {"methods": ["riskmetrics"], "horizon": 21, "seed": 1, "n_origins": 25})
    assert s == 200 and r["overlapping_targets"] is True and "OVERLAP" in r["overlap_note"] and r["report"]["dm_effective_horizon"] == 3 and r["step"] == 10


def test_exploratory_run_reports_no_comparison_and_stays_unvalidated(live):  # noqa: F811
    s, r = http(live, "/api/tsresearch/compare", {"tier": "exploratory", "methods": ["har"], "seed": 2})
    assert s == 200 and r["report"] is None and r["status"]["validation_status"] == "unvalidated" and r["status"]["promotion_eligible"] is False


def test_plan_lists_the_deep_net_as_registered_and_nothing_uncovered(live):  # noqa: F811
    s, p = http(live, "/api/tsresearch/plan")
    assert s == 200 and p["causality_unregistered"] == [] and p["policy"]["registered"] is False


pytest.importorskip("playwright.sync_api")
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _page, _wait_until  # noqa: E402


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-forecast")
    pg.wait_for_selector("[data-role=ts-research-card]", timeout=60000)
    return pg


def _run(pg, expect):
    pg.click("[data-role=ts-run]")
    _wait_until(pg, f"document.querySelector('[data-role=ts-results]').textContent.includes({expect!r})", timeout=120.0)
    return pg.locator("[data-role=ts-results]").text_content()


def test_card_shows_the_new_fields_equal_to_the_payload_overlap_run(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill("[data-role=ts-research-card] input[data-key=horizon]", "21")
    pg.fill("[data-role=ts-research-card] input[data-key=seed]", "6")
    text = _run(pg, "Comparison against random_walk")
    s, r = http(live, "/api/tsresearch/compare", {"dgp": "random_walk", "methods": ["riskmetrics", "hull_white"], "seed": 6, "metric": "crps", "horizon": 21, "phi": 0.0, "tier": "formal"})
    rep = r["report"]
    assert r["overlap_note"] in text and f"hypotheses tested: {rep['hypotheses_tested']}" in text and f"search size declared: {rep['search_size']}" in text
    assert f"origin spacing: {rep['step']} days (horizon {rep['horizon']})" in text and "Search-adjusted p" in text and "Loss difference (benchmark - model)" in text
    assert "Data: simulated (not real prices)" in text and "promotion eligible: true" not in text.lower()
    rows = pg.locator("[data-role=ts-results] table").nth(1).locator("tr")
    texts = [rows.nth(k).text_content() for k in range(rows.count())]
    for c in rep["comparisons"]:
        row = next(t for t in texts if t.startswith(c["model"]))
        pv = lambda v: "n/a" if v is None else "<0.001" if v < 0.001 else f"{v:.3f}"                          # the card's own p formatting, restated here
        assert pv(c["dm_p_holm"]) in row and pv(c["dm_p_search_adjusted"]) in row and pv(c["dm_p_one_sided"]) in row
        assert row.endswith("yes" if c["beats_benchmark_holm_5pct"] else "no")


def test_card_har_candidate_row_matches_payload(browser, live):  # noqa: F811
    pg = _open(browser, live)
    boxes = pg.locator("[data-role=ts-research-card] input[type=checkbox]")
    names = [boxes.nth(i).get_attribute("value") or boxes.nth(i).get_attribute("data-method") or "" for i in range(boxes.count())]
    if "har" not in names:
        pytest.skip("card exposes no per-method checkbox for har in this build; covered over HTTP")
    for i, nme in enumerate(names):
        boxes.nth(i).set_checked(nme in ("har", "riskmetrics"))
    pg.fill("[data-role=ts-research-card] input[data-key=seed]", "5")
    text = _run(pg, "Comparison against random_walk")
    s, r = http(live, "/api/tsresearch/compare", {"dgp": "random_walk", "methods": ["riskmetrics", "har"], "seed": 5, "tier": "formal"})
    har = next(c for c in r["report"]["comparisons"] if c["model"] == "har")
    rows = pg.locator("[data-role=ts-results] table").nth(1).locator("tr")
    row = next(rows.nth(i).text_content() for i in range(rows.count()) if rows.nth(i).text_content().startswith("har"))
    pv = lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"
    assert pv(har["dm_p_holm"]) in row and pv(har["dm_p_one_sided"]) in row
