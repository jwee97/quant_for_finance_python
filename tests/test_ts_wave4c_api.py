"""Wave 4c API: replacement for the retired search-size pin; overlap and stale-state fields; strict metric."""
import pytest

from src.webapp.tsresearch_api import TsResearchApi

A = TsResearchApi()


def test_compare_reports_hypotheses_tested_search_size_overlap_and_fit_schedule():
    r = A.compare({"dgp": "random_walk", "methods": ["riskmetrics", "gbm"], "seed": 4, "metric": "qlike", "horizon": 5})
    assert r["source"] == "simulated" and r["status"]["promotion_eligible"] is False and r["primary_metric"] == "qlike"
    assert r["report"]["models_compared"] == len(r["models"]) == 6 and r["report"]["hypotheses_tested"] == 5 and r["report"]["search_size"] == 5
    assert r["overlapping_targets"] is False and r["step"] == 10 and len(set(r["fit_calls"].values())) == 1
    assert all("loss_difference" in c and "dm_p_search_adjusted" in c for c in r["report"]["comparisons"])


def test_overlapping_horizon_is_labelled():
    r = A.compare({"dgp": "random_walk", "methods": ["riskmetrics"], "seed": 4, "horizon": 21})
    assert r["overlapping_targets"] is True and "OVERLAP" in r["overlap_note"] and r["report"]["dm_effective_horizon"] == 3


def test_compare_formal_is_reproducible_wave4c():
    import json
    a = A.compare({"dgp": "random_walk", "methods": ["riskmetrics", "hull_white"], "seed": 3})
    assert a == A.compare({"dgp": "random_walk", "methods": ["riskmetrics", "hull_white"], "seed": 3})
    json.dumps(a, allow_nan=False)
    assert a["report"]["search_size"] == a["report"]["hypotheses_tested"] == 5 and "not empirical" in a["evidence_class"]
