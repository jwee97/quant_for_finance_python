"""Independent verification (Wave 3v) after Wave 3h: hostile and degenerate inputs for P26.00.04 (interval methods, report builder, routes) and the literal structure of the report builder. Synthetic data only; no
network. The verifier's own seeds: 101e6-102e6. Defects are pinned as strict xfail (they fail under --runxfail); facts about accepted-but-weak behaviour are asserted as measured and named FACT."""
from __future__ import annotations

import ast
import json
import math
import pathlib

import numpy as np
import pytest
from scipy.signal import lfilter

from src.validation import inference_adapter as ia
from src.validation import inference_report as ir
from src.validation.dm_tests import InferenceError
from tests.test_data_health import app  # noqa: F401

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def _x(n=120, seed=101_000_001, phi=0.0):
    return lfilter([1.0], [1.0, -phi], np.random.default_rng(seed).standard_normal(n + 200))[200:]


SCALES = [1e-300, 1e-200, 1e-100, 1e-20, 1.0, 1e20, 1e100, 1e150, 1e200, 1e300]


@pytest.mark.parametrize("method", ["hac", "studentised", "stationary", "moving", "circular", "subsampling"])
@pytest.mark.parametrize("scale", SCALES)
def test_any_float_scale_is_a_finite_interval_bracketing_its_estimate_or_a_typed_refusal(method, scale):
    x = _x() * scale
    try:
        r = ia.series_interval(x, "mean", method, n_boot=99)
    except InferenceError:
        return
    assert all(math.isfinite(r[k]) for k in ("estimate", "lower", "upper")) and r["lower"] <= r["upper"]
    if method in ("hac", "studentised"):
        assert r["lower"] <= r["estimate"] <= r["upper"]


@pytest.mark.parametrize("method", ["hac", "studentised"])
@pytest.mark.parametrize("scale", [1e-300, 1e-100, 1e100, 1e300])
def test_the_hac_family_is_scale_equivariant_to_within_rounding(method, scale):
    x = _x()
    a = ia.series_interval(x, "mean", method, n_boot=99, seed=3)
    b = ia.series_interval(x * scale, "mean", method, n_boot=99, seed=3)
    assert b["lower"] / scale == pytest.approx(a["lower"], rel=1e-9, abs=1e-12) and b["upper"] / scale == pytest.approx(a["upper"], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("eps", [1e-6, 1e-10, 1e-13])
@pytest.mark.parametrize("method", ["hac", "studentised", "stationary", "moving", "circular", "subsampling"])
def test_a_near_constant_series_gives_a_finite_interval_or_a_typed_refusal_never_a_crash(method, eps):
    y = 1.0 + eps * _x()
    try:
        r = ia.series_interval(y, "mean", method, n_boot=99)
    except InferenceError:
        return
    assert math.isfinite(r["lower"]) and math.isfinite(r["upper"]) and r["lower"] <= r["upper"]


@pytest.mark.parametrize("method", ["hac", "studentised", "stationary", "moving", "circular", "subsampling", "iid"])
@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "bool", "big_int", "string", "none", "complex", "nested", "short", "empty"])
def test_non_numeric_non_finite_and_short_series_are_typed_refusals_for_every_method(method, bad):
    x = list(_x(60))
    series = {"nan": x[:-1] + [float("nan")], "inf": x[:-1] + [float("inf")], "-inf": x[:-1] + [float("-inf")], "bool": [True, False] * 20, "big_int": [10**400] * 40, "string": ["a"] * 40,
              "none": [None] * 40, "complex": [1 + 1j] * 40, "nested": [[1.0]] * 40, "short": x[:29], "empty": []}[bad]
    with pytest.raises(InferenceError):
        ia.series_interval(series, "mean", method, n_boot=99)


@pytest.mark.parametrize("level", [0.4999, 0.0, 1.0, 1.5, -0.95, float("nan"), float("inf"), True, False, "0.95", None, 10**400])
@pytest.mark.parametrize("method", ["hac", "studentised"])
def test_an_invalid_level_is_a_typed_refusal(level, method):
    with pytest.raises(InferenceError):
        ia.series_interval(_x(), "mean", method, level, n_boot=99)


@pytest.mark.parametrize("level", [0.5, 0.9, 0.999, 0.999999999999])
def test_extreme_but_legal_levels_give_nested_finite_intervals(level):
    a = ia.series_interval(_x(), "mean", "hac", level)
    b = ia.series_interval(_x(), "mean", "hac", 0.95)
    assert math.isfinite(a["lower"]) and math.isfinite(a["upper"]) and a["t_degrees_of_freedom"] >= 3.0
    assert (a["upper"] - a["lower"] >= b["upper"] - b["lower"]) == (level >= 0.95)


@pytest.mark.parametrize("phi", [0.97, 0.999, -0.97])
def test_a_very_persistent_short_series_gets_a_wide_interval_with_df_at_least_three(phi):
    z = _x(30, 101_000_005, phi)
    r = ia.series_interval(z, "mean", "hac")
    assert r["t_degrees_of_freedom"] >= 3.0 and math.isfinite(r["lower"]) and math.isfinite(r["upper"])


def test_the_effective_df_rule_is_the_stated_formula_and_never_exceeds_the_cap():
    for n in (30, 50, 100, 250, 1000, 5000):
        for seed in range(3):
            x = _x(n, 101_000_010 + seed, 0.5)
            r = ia.series_interval(x, "mean", "hac")
            s = n * (n / 100.0) ** 0.3
            phi = r["ar1_coefficient"]
            assert r["t_degrees_of_freedom"] == pytest.approx(min(0.4 * s, max(0.7 * s * (1 - phi) / (1 + phi), 3.0)), rel=1e-12)


def test_the_studentised_and_percentile_methods_are_labelled_and_hac_and_iid_are_not():
    x = _x(150, 101_000_020, 0.5)
    for m in ("studentised", "stationary", "moving", "circular", "subsampling"):
        r = ia.series_interval(x, "mean", m, n_boot=99)
        assert r["coverage_label"]["claim"] and "measured" in json.dumps(r["coverage_label"]).lower()
    assert "coverage_label" not in ia.series_interval(x, "mean", "hac")


# ----------------------------------------------------------------------------- builder: stamp forgeries (new variants) and label-only facts
def _white(n=200, seed=101_100_001):
    return list(np.random.default_rng(seed).standard_normal(n))


def _res(series, stamp, width=1.0):
    m = float(np.mean(series))
    return {"name": "a", "estimate": m, "lower": m - width, "upper": m + width, "inference": stamp, "series": series}


@pytest.mark.parametrize("stamp", [
    {"method": "HAC", "lag": 2}, {"method": "hac ", "lag": 2}, {"method": "hac"}, {"method": "hac", "lag": -1}, {"method": "hac", "lag": 1.5}, {"method": "hac", "lag": True}, {"method": "hac", "lag": "2"},
    {"method": "hac", "lag": float("nan")}, {"method": "hac", "lag": 2, "block": 3}, {"method": "stationary_bootstrap"}, {"method": "stationary_bootstrap", "block": 0.5},
    {"method": "stationary_bootstrap", "block": float("inf")}, {"method": "cluster", "cluster": "none"}, {"method": "cluster"}, {"method": "e_process", "lag": 1}, {"method": None}, {}, "hac", ["hac"], None, 7])
def test_malformed_stamps_are_typed_refusals(stamp):
    w = _white()
    with pytest.raises(InferenceError):
        ir.build_report("P", [_res(w, stamp)])


def test_a_result_without_any_inference_field_is_refused():
    w = _white()
    r = _res(w, None)
    r.pop("inference")
    with pytest.raises(InferenceError):
        ir.build_report("P", [r])


def test_the_report_names_method_and_lag_for_every_lag_method_and_block_for_every_block_method():
    w = _white()
    out = ir.build_report("P", [_res(w, ir.inference_stamp("hac", lag=3)), _res(w, ir.inference_stamp("stationary_bootstrap", block=4.0))])
    assert "hac, lag 3" in out["results"][0]["inference_line"] and "block 4.0" in out["results"][1]["inference_line"]
    assert "nominal coverage not demonstrated" in out["results"][1]["inference_line"] and "not demonstrated" not in out["results"][0]["inference_line"]


def test_FACT_a_hac_stamp_is_a_label_the_builder_does_not_check_against_the_interval_or_the_series():
    """FACT (P26.00.04, limitation, NOT a literal criterion): the builder validates that a method and lag are NAMED; it does not recompute a HAC interval from a carried series. A result stamped 'hac, lag 2' with a width of
    2e-6 on a phi = 0.8 series is accepted. Only an i.i.d. stamp is re-checked against its series."""
    x = list(_x(300, 101_100_050, 0.8))
    m = float(np.mean(x))
    out = ir.build_report("P", [{"name": "a", "estimate": m, "lower": m - 1e-6, "upper": m + 1e-6, "inference": ir.inference_stamp("hac", lag=2), "series": x}])
    assert out["n_results"] == 1


def test_FACT_a_short_serially_dependent_series_can_still_be_stamped_iid_because_the_check_has_little_power():
    """FACT (measured, 200 series each, phi 0.6): n = 30 is accepted as i.i.d. in 121 of 200 cases, n = 40 in 74 of 200. The Ljung-Box screen cannot refuse what it cannot detect."""
    acc = 0
    for s in range(200):
        x = list(_x(30, 101_200_000 + s, 0.6))
        try:
            st = ir.inference_stamp("iid", series=x, reason="r")
            ir.build_report("P", [_res(x, st)])
            acc += 1
        except InferenceError:
            pass
    assert 90 <= acc <= 150


def test_a_stamp_for_a_white_series_cannot_be_attached_to_a_different_strongly_dependent_series_of_the_same_length():
    w, d = _white(300), list(_x(300, 101_100_060, 0.8))
    st = ir.inference_stamp("iid", series=w, reason="white")
    try:
        ir.build_report("P", [_res(d, st)])
    except InferenceError:
        return
    raise AssertionError("accepted")  # the result's carried series is checked against the digest: a swap must be refused


@pytest.mark.xfail(strict=True, reason="LIMITATION PINNED (P26.00.04, Wave 3v): the i.i.d. stamp binds the CARRIED series, not the result. A strongly dependent series can be stamped i.i.d. through a white carried series while the result's estimate and "
                                       "interval are those of the dependent one: the builder accepts (estimate 0.0 interval [-1, 1] is not tied to any series). Closing it needs producers to hand the builder the data they computed from.")
def test_an_iid_result_whose_estimate_is_not_the_mean_of_the_series_its_stamp_commits_to_is_refused():
    w = _white(300)
    st = ir.inference_stamp("iid", series=w, reason="white")
    big = float(np.mean(w)) + 5.0
    with pytest.raises(InferenceError):
        ir.build_report("P", [{"name": "a", "estimate": big, "lower": big - 0.1, "upper": big + 0.1, "inference": st, "series": w}])


# ----------------------------------------------------------------------------- hostile request bodies on the routes
from tests.test_verify_phase2_wave3u_hostile import _http  # noqa: E402


def test_routes_refuse_hostile_bodies_with_a_400_never_a_500(app):  # noqa: F811
    call, run = _http(app)
    try:
        cases = [b'{"series": [1,2,3], "series": [4,5,6], "method": "hac"}', b"[" * 5000 + b"]" * 5000, b'{"series": [1.0, 2.0], "method": "\xff\xfe"}', '{"series": [1.0], "method": "\\ud800"}', "", "null", "[]", '{"series": "x"}',
                 '{"series": [NaN, 1, 2]}', '{"series": [1e999, 1, 2]}', '{"series": [1,2,3], "method": "studentised", "level": "high"}', '{"series": ' + json.dumps(_white(60)) + ', "method": "studentised", "n_boot": 10**9}']
        for path in ("interval", "report", "mcs"):
            for body in cases:
                code, rep = call(path, body)
                assert code == 400, (path, str(body)[:40], code, rep)
    finally:
        run.stop()


def test_the_interval_route_carries_the_coverage_label_for_percentile_and_studentised_and_not_for_hac(app):  # noqa: F811
    call, run = _http(app)
    try:
        series = [float(v) for v in _x(150, 101_300_001, 0.5)]
        out = {}
        for m in ("hac", "studentised", "stationary"):
            code, rep = call("interval", {"series": series, "statistic": "mean", "method": m, "seed": 3})
            assert code == 200, (m, rep)
            out[m] = rep
        assert "coverage_label" not in out["hac"] and out["studentised"]["coverage_label"]["claim"] and out["stationary"]["coverage_label"]["claim"].startswith("nominal coverage NOT demonstrated")
    finally:
        run.stop()


# ----------------------------------------------------------------------------- producer inventory
def _modules_with(names: tuple[str, ...]) -> set[str]:
    found = set()
    for p in SRC.rglob("*.py"):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            n = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else None
            if n in names:
                found.add(str(p.relative_to(SRC)))
    return found


def test_FACT_modules_outside_the_builder_that_compute_their_own_dependence_aware_inference_are_listed():
    """FACT (producer inventory, Wave 3v): modules that call a HAC variance / block bootstrap helper and do NOT route a result through build_report. Programme rows P26.01-P26.10 are all Not started, so no programme comparison
    exists yet that could bypass the builder; existing comparisons in these modules are not programme results. Recorded as asserted, not as a defect."""
    own = _modules_with(("hac_variance", "_hac_mean", "bootstrap_means", "dependent_interval", "stationary_bootstrap", "newey_west", "hac_mean"))
    routed = _modules_with(("build_report",))
    bypass = sorted(m for m in own if m not in routed and not m.startswith(("validation/", "stats/", "probability/")))
    assert {"network/compare.py", "fundamentals/evaluate.py", "ml/inference.py", "ml/comparison.py", "ml/benchmarks.py"} <= set(bypass), bypass


@pytest.mark.xfail(strict=True, reason="LITERAL TEXT NOT MET (P26.00.04, Wave 3v): 'Dependence-aware inference helpers are used for every programme comparison ... a result without [method and lag] is refused by the report builder.' "
                                       "Modules that compute a dependence-aware interval or p-value (network.compare, fundamentals.evaluate, ml.inference, ml.comparison, ml.benchmarks, mllab.core, ...) do not pass their results through the builder; "
                                       "no programme (P26.01-P26.10 all Not started) exists to route yet, so this cannot be closed by the tracked state, only by routing each future programme and the existing comparisons.")
def test_every_module_computing_dependence_aware_inference_routes_its_results_through_the_builder():
    own = _modules_with(("hac_variance", "_hac_mean", "bootstrap_means", "dependent_interval", "stationary_bootstrap", "newey_west", "hac_mean"))
    routed = _modules_with(("build_report",))
    bypass = sorted(m for m in own if m not in routed and not m.startswith(("validation/", "stats/", "probability/")))
    assert not bypass, bypass
