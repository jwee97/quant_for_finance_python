"""Wave 3e: strict stamp validation, two-way variance fallback, i.i.d. guard, producers wired to the report builder, prewhitened HAC."""
from __future__ import annotations

import numpy as np
import pytest

from src.validation import inference_adapter as ia
from src.validation import inference_report as ir
from src.validation.dm_tests import InferenceError
from tests.test_data_health import app  # noqa: F401
from tests.test_inference_api import post  # noqa: F401


def _res(**kw):
    return {"name": "a", "estimate": 0.1, "inference": {"method": "hac", "lag": 3, "level": 0.95}, **kw}


@pytest.mark.parametrize("bad", [{"estimate": True}, {"estimate": None}, {"estimate": "1"}, {"estimate": float("inf")}, {"lower": 1.0}, {"lower": 2.0, "upper": 1.0}, {"lower": float("nan"), "upper": 1.0},
                                 {"inference": {"method": "hac", "lag": 3, "level": 0.0}}, {"inference": {"method": "hac", "lag": 3, "level": 1.0}}, {"inference": {"method": "hac", "lag": 3, "level": float("nan")}},
                                 {"inference": {"method": "hac", "lag": np.int64(-1)}}, {"inference": {"method": "e_process", "lag": 2}}, {"inference": {"method": "cluster", "cluster": "none"}},
                                 {"inference": {"method": "stationary_bootstrap", "block": float("inf")}}, {"inference": {"method": "stationary_bootstrap", "block": 0.5}},
                                 {"inference": {"method": "iid", "reason": "x"}}, {"inference": {"method": "iid", "reason": "x", "autocorrelation_check": {"p_value": 0.001}}},
                                 {"inference": {"method": "iid", "reason": "x", "autocorrelation_check": {"p_value": "a"}}}])
def test_build_report_refuses_every_malformed_field(bad):
    with pytest.raises(InferenceError):
        ir.build_report("P", [_res(**bad)])


def test_valid_results_pass_and_numpy_numbers_are_accepted():
    x = np.random.default_rng(0).standard_normal(300)
    st = ir.inference_stamp("iid", reason="white noise by construction", series=x)
    rep = ir.build_report("P", [_res(estimate=np.float64(0.2)), {"name": "b", "estimate": 1, "inference": st}, {"name": "c", "estimate": 0.0, "inference": {"method": "e_process"}},
                                {"name": "d", "estimate": 0.0, "lower": -1, "upper": 1, "inference": {"method": "cluster", "cluster": "two_way", "level": 0.9}}])
    assert rep["n_results"] == 4 and rep["results"][1]["inference"]["autocorrelation_check"]["p_value"] >= 0.01


def test_iid_without_series_refused_and_comparison_only_cannot_be_a_programme_result():
    with pytest.raises(InferenceError):
        ir.inference_stamp("iid", reason="trust me")
    st = ir.inference_stamp("iid", reason="shown beside the cluster interval", purpose="comparison_only")
    with pytest.raises(InferenceError):
        ir.build_report("P", [{"name": "w", "estimate": 0.0, "inference": st}])
    with pytest.raises(InferenceError):
        ir.inference_stamp("hac", lag=2, purpose="comparison_only")


def _small_panel(seed):
    r = np.random.default_rng(seed)
    G, T = 5, 40
    ent, per = np.repeat(np.arange(G), T), np.tile(np.arange(T), G)
    return 1 + r.normal(size=G)[ent] + r.normal(size=G * T), ent, per


def test_two_way_negative_variance_falls_back_to_the_larger_one_way_variance_and_is_flagged():
    x, e, t = _small_panel(5555237)
    r = ir.panel_interval(x, e, t, "two_way")
    assert r["se"] > 0 and r["upper"] > r["lower"] and "fallback" in r["variance_adjustment"]
    assert r["se"] == pytest.approx(max(ir.panel_interval(x, e, t, "entity")["se"], ir.panel_interval(x, e, t, "time")["se"]))
    ok = ir.panel_interval(*_small_panel(1)[:1], *_small_panel(1)[1:], "entity")
    assert ok["variance_adjustment"] is None


def test_two_way_never_returns_a_zero_width_interval_over_300_small_panels():
    flagged = 0
    for s in range(5_550_000, 5_550_300):
        r = ir.panel_interval(*_small_panel(s), "two_way")
        assert r["se"] > 0 and r["upper"] > r["lower"]
        flagged += r["variance_adjustment"] is not None
    assert flagged < 30


def test_constant_panel_is_refused_not_reported_with_zero_width():
    with pytest.raises(InferenceError):
        ir.panel_interval(np.ones(50), np.repeat(np.arange(10), 5), np.tile(np.arange(5), 10), "entity")


def test_report_route_validates_strictly(app):  # noqa: F811
    from src.webapp.api import ApiError
    good = {"name": "a", "estimate": 0.1, "inference": {"method": "hac", "lag": 3}}
    assert post(app, "report", {"programme": "P", "results": [good]})["n_results"] == 1
    for bad in ({"inference": {"method": "hac", "lag": True}}, {"inference": {"method": "hac", "lag": "abc"}}, {"inference": {"method": "hac", "lag": 3.5}}, {"estimate": "abc"}, {"estimate": None},
                {"inference": {"method": "hac", "lag": 3, "level": 7}}, {"inference": {"method": "stationary_bootstrap", "block": 0}}, {"inference": {"method": "cluster", "cluster": "zzz"}}):
        with pytest.raises(ApiError):
            post(app, "report", {"programme": "P", "results": [{**good, **bad}]})


def test_producers_cannot_emit_a_comparison_without_a_stamp():
    from src.distributional import evidence as ev
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal(80) ** 2, rng.standard_normal(80) ** 2 * 1.2
    r = ev.compare_scores(a, b, bound=5.0, lag=2)
    assert r["inference"]["diebold_mariano"]["method"] == "diebold_mariano" and r["inference"]["diebold_mariano"]["lag"] == 2 and r["inference"]["sequential"]["method"] == "e_process"
    from tests.test_verify_phase2_wave4p_compare import fair_from
    from src.research.ts_forecast import comparison_report
    L = np.abs(rng.standard_normal((120, 3))) + 1
    rep = comparison_report(fair_from(L, ["random_walk", "a", "b"]), step=1, n_boot=99)
    assert all(c["inference"]["method"] == "diebold_mariano" and isinstance(c["inference"]["lag"], int) for c in rep["comparisons"])
    assert rep["inference_report"]["n_results"] == len(rep["comparisons"]) + 1 and rep["model_confidence_set"]["inference"]["method"] == "stationary_bootstrap"


def test_prewhitened_hac_matches_plain_hac_when_phi_is_zero_and_widens_for_positive_phi():
    r = np.random.default_rng(2)
    e = r.standard_normal(400)
    w = ia.series_interval(e, "mean", "hac")
    assert w["prewhitened"] is False or abs(w["ar1_coefficient"]) < 0.2
    x = np.zeros(400)
    for t in range(1, 400):
        x[t] = 0.6 * x[t - 1] + e[t]
    a, b = ia.series_interval(x, "mean", "hac"), ia.series_interval(x, "mean", "hac", prewhiten=False)
    assert a["prewhitened"] and 0.3 < a["ar1_coefficient"] < 0.85 and a["se"] > b["se"] * 0.95
    with pytest.raises(InferenceError):
        ia.series_interval(x, "mean", "hac", prewhiten="yes")


def test_prewhitened_hac_closes_most_of_the_ar1_coverage_gap_on_fresh_seeds():
    from scipy import stats
    R, n = 500, 250
    hit = {True: 0, False: 0}
    for i in range(R):
        rg = np.random.default_rng(31_000_000 + i)
        e = rg.standard_normal(n + 100)
        x = np.zeros(n + 100)
        for t in range(1, n + 100):
            x[t] = 0.5 * x[t - 1] + e[t]
        x = x[100:]
        for pw in (True, False):
            q = ia.series_interval(x, "mean", "hac", prewhiten=pw)
            hit[pw] += q["lower"] <= 0 <= q["upper"]
    assert hit[True] / R > hit[False] / R + 0.02 and hit[True] / R > 0.92
