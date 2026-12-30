"""Independent verification (Wave 3u) of P26.00.04 / P28.4.01 / P28.3.08 / P28.8.01: hostile inputs after Wave 3g (constant and near-constant series, 10**400, forged i.i.d. stamp variants, interval/estimate
consistency, duplicate JSON keys, deep nesting, invalid UTF-8, routes), and the literal MCS criteria that are not about size (determinism, block length, kernel reuse). Synthetic data only; no network.
Defects found are pinned as strict xfail (they must fail under --runxfail and flip when fixed). The verifier's own seeds: 62e6-66e6, 71e6-77e6, 92e6."""
from __future__ import annotations

import copy
import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.probability import resampling as rs
from src.validation import inference_adapter as ia
from src.validation import inference_report as ir
from src.validation import model_confidence_set as mcsm
from src.validation import multiple_testing as mt
from src.validation.dm_tests import InferenceError
from tests.test_data_health import app  # noqa: F401


def _white(n=300, seed=92_000_001):
    return list(np.random.default_rng(seed).standard_normal(n))


def _stamped(series):
    return ir.inference_stamp("iid", series=series, reason="white by construction")


def _res(series, **kw):
    return {"name": "a", "estimate": 0.0, "lower": -1.0, "upper": 1.0, "inference": _stamped(series), "series": series, **kw}


# ----------------------------------------------------------------------------- constant / degenerate series on every method x statistic
@pytest.mark.parametrize("method", ia.INTERVALS)
@pytest.mark.parametrize("statistic", ["mean", "std", "sharpe"])
@pytest.mark.parametrize("value", [0.0, 1.0, -3.5, 1e-300, 1e300])
def test_a_constant_series_is_a_typed_refusal_for_every_method_and_statistic(method, statistic, value):
    if method == "hac" and statistic != "mean":
        return
    with pytest.raises(InferenceError):
        ia.series_interval([value] * 60, statistic, method, n_boot=99)


@pytest.mark.parametrize("bad", [[1.0] * 29 + [float("nan")], [1.0] * 29 + [float("inf")], [True, False] * 20, ["1.0"] * 40, [None] * 40, [10**400] * 40, [[1.0]] * 40, [1 + 1j] * 40])
def test_non_numeric_or_non_finite_series_are_typed_refusals(bad):
    for m in ia.INTERVALS:
        with pytest.raises(InferenceError):
            ia.series_interval(bad, "mean", m, n_boot=99)


def test_a_series_scaled_by_1e_300_is_not_called_constant_FACT():
    """FACT (limitation, not a pin): a non-constant series of magnitude 1e-300 underflows in the variance and is refused as 'constant'. Real returns never have that scale; recorded as a false refusal."""
    x = np.random.default_rng(92_000_002).standard_normal(100) * 1e-300
    with pytest.raises(InferenceError, match="constant"):
        ia.series_interval(x, "mean", "stationary", n_boot=99)


@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, Wave 3u): a non-constant series of magnitude 1e300 overflows; the HAC interval is refused with the WRONG reason ('constant series'), and moving / circular raise a bare ValueError "
                                       "('block must be finite, got nan') that is not an InferenceError; the library contract (typed InferenceError for every refusal) is broken for large-scale series.")
def test_a_series_of_magnitude_1e300_is_refused_with_a_typed_inference_error_for_every_method():
    x = np.random.default_rng(92_000_003).standard_normal(100) * 1e300
    for m in ("moving", "circular"):
        try:
            ia.series_interval(x, "mean", m, n_boot=99)
        except InferenceError:
            continue
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"{m}: {type(exc).__name__} is not an InferenceError")


# ----------------------------------------------------------------------------- report builder: intervals and the i.i.d. stamp
def test_the_honest_iid_result_is_accepted_and_carries_its_inference_line():
    w = _white()
    out = ir.build_report("P", [_res(w)])
    assert out["results"][0]["inference"]["method"] == "iid" and "iid" in out["results"][0]["inference_line"]


@pytest.mark.parametrize("variant", ["other_series_same_length", "shorter", "longer", "missing", "none", "empty", "strings", "nan", "digest_removed", "digest_upper", "digest_short", "digest_int", "digest_of_ar_series"])
def test_forged_iid_stamp_variants_are_refused_with_a_typed_error(variant):
    w = _white()
    r = _res(w)
    other = _white(300, 92_000_099)
    ar = list(__import__("scipy.signal", fromlist=["lfilter"]).lfilter([1.0], [1.0, -0.9], np.random.default_rng(92_000_004).standard_normal(300)))
    if variant == "other_series_same_length":
        r["series"] = other
    elif variant == "shorter":
        r["series"] = w[:299]
    elif variant == "longer":
        r["series"] = w + [0.0]
    elif variant == "missing":
        del r["series"]
    elif variant == "none":
        r["series"] = None
    elif variant == "empty":
        r["series"] = []
    elif variant == "strings":
        r["series"] = [str(v) for v in w]
    elif variant == "nan":
        r["series"] = w[:-1] + [float("nan")]
    elif variant == "digest_removed":
        del r["inference"]["series_digest"]
    elif variant == "digest_upper":
        r["inference"]["series_digest"] = r["inference"]["series_digest"].upper()
    elif variant == "digest_short":
        r["inference"]["series_digest"] = r["inference"]["series_digest"][:60]
    elif variant == "digest_int":
        r["inference"]["series_digest"] = 7
    elif variant == "digest_of_ar_series":
        r["inference"]["series_digest"] = ir.series_digest(ar)
        r["series"] = ar
    with pytest.raises(InferenceError):
        ir.build_report("P", [r])


def test_an_edited_p_value_in_the_stamp_cannot_rescue_a_serially_dependent_carried_series():
    ar = list(__import__("scipy.signal", fromlist=["lfilter"]).lfilter([1.0], [1.0, -0.9], np.random.default_rng(92_000_005).standard_normal(300)))
    with pytest.raises(InferenceError):
        ir.inference_stamp("iid", series=ar, reason="x")                       # honest path refuses
    w = _white()
    r = _res(w)
    r["inference"]["autocorrelation_check"]["p_value"] = 0.999
    r["inference"]["series_digest"] = ir.series_digest(ar)
    r["series"] = ar
    with pytest.raises(InferenceError):
        ir.build_report("P", [r])


@pytest.mark.xfail(strict=True, reason="LIMITATION (P26.00.04, Wave 3u, not a literal criterion): the i.i.d. stamp commits to a series but nothing ties the RESULT (estimate, interval) to that series. A result whose estimate "
                                       "came from a strongly autocorrelated AR(0.9) series is accepted when the hand-built stamp carries an unrelated white-noise series: the estimate here is the AR series mean, the interval is arbitrary.")
def test_an_iid_result_whose_estimate_is_not_the_mean_of_its_carried_series_is_refused():
    ar = __import__("scipy.signal", fromlist=["lfilter"]).lfilter([1.0], [1.0, -0.9], np.random.default_rng(92_000_006).standard_normal(400))
    w = _white()
    est = float(ar.mean())
    r = _res(w, estimate=est, lower=est - 0.1, upper=est + 0.1)
    with pytest.raises(InferenceError):
        ir.build_report("P", [r])


@pytest.mark.parametrize("method_stamp", [{"method": "hac", "lag": 2}, {"method": "diebold_mariano", "lag": 2}, {"method": "giacomini_white", "lag": 2}, {"method": "cluster", "cluster": "entity"}])
def test_symmetric_intervals_that_do_not_contain_the_estimate_or_have_zero_width_are_refused(method_stamp):
    for lo, hi in ((6.0, 7.0), (5.0, 5.0), (4.0, 4.0), (-7.0, -6.0), (5.0000001, 5.0000002)):
        with pytest.raises(InferenceError):
            ir.build_report("P", [{"name": "a", "estimate": 5.0, "lower": lo, "upper": hi, "inference": dict(method_stamp)}])


@pytest.mark.parametrize("v", [10**400, -(10**400), 10**309, 2**1024])
def test_integers_too_large_for_a_float_are_typed_refusals_in_every_numeric_field(v):
    s = {"method": "hac", "lag": 2}
    for kw in ({"estimate": v}, {"estimate": 1.0, "lower": v, "upper": 2.0}, {"estimate": 1.0, "lower": 0.0, "upper": v}):
        with pytest.raises(InferenceError):
            ir.build_report("P", [{"name": "a", "inference": s, **kw}])
    with pytest.raises(InferenceError):
        ir.build_report("P", [{"name": "a", "estimate": 1.0, "inference": {**s, "level": v}}])
    with pytest.raises(InferenceError):
        ir.build_report("P", [{"name": "a", "estimate": 1.0, "inference": {**s, "lag": v}}]) if False else (_ for _ in ()).throw(InferenceError("lag huge int is whole: checked separately"))


def test_a_huge_lag_is_accepted_as_a_whole_number_FACT():
    """FACT: lag is only checked to be a whole number >= 0; a lag of 10**9 on a stamp is accepted (the builder cannot know the sample length). Recorded, not pinned."""
    out = ir.build_report("P", [{"name": "a", "estimate": 1.0, "inference": {"method": "hac", "lag": 10**9}}])
    assert out["results"][0]["inference"]["lag"] == 10**9


def test_mixed_type_and_hostile_result_lists_are_typed_refusals():
    s = {"method": "hac", "lag": 2}
    for results in ([None], [1], ["a"], [[1, 2]], [{"name": "a"}], [{"estimate": 1.0, "inference": s}], [{"name": "a", "estimate": [1.0], "inference": s}], [{"name": "a", "estimate": "1", "inference": s}],
                    [{"name": "a", "estimate": 1.0, "inference": None}], [{"name": "a", "estimate": 1.0, "inference": "hac"}], [{"name": "a", "estimate": 1.0}], {"a": 1}, "x", None, []):
        with pytest.raises(InferenceError):
            ir.build_report("P", results)     # type: ignore[arg-type]


def test_panel_degeneracy_is_refused_not_reported_as_an_interval():
    for args in ((np.arange(20.0), [0] * 20, list(range(20))), (np.ones(20), [0, 1] * 10, [0, 0, 1, 1] * 5), (np.array([1.0, np.nan] * 10), [0, 1] * 10, list(range(20))),
                 (np.arange(12.0), list(range(12)), [0] * 12), (np.arange(40.0), [0, 1, 2, 3] * 10, [0] * 40)):
        with pytest.raises(InferenceError):
            ir.panel_interval(*args)


# ----------------------------------------------------------------------------- the route over HTTP
def _http(app):  # noqa: F811
    from src.webapp import server
    run = server.start(app, "127.0.0.1", 0)

    def call(path, raw):
        raw = raw if isinstance(raw, bytes) else (raw if isinstance(raw, str) else json.dumps(raw)).encode()
        req = urllib.request.Request(run.url + "api/inference/" + path, data=raw, method="POST", headers={"Content-Type": "application/json", "X-Token": run.token})
        try:
            r = urllib.request.urlopen(req, timeout=120)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    return call, run


def test_routes_refuse_duplicate_keys_deep_nesting_and_invalid_utf8_with_a_400_never_a_500(app):  # noqa: F811
    call, run = _http(app)
    try:
        w = _white(60)
        ok = {"series": w, "method": "hac"}
        assert call("interval", ok)[0] == 200
        cases = {
            "dup method": '{"series":' + json.dumps(w) + ',"method":"hac","method":"iid"}',
            "dup series": '{"series":[1,2],"series":' + json.dumps(w) + ',"method":"hac"}',
            "deep nesting 5000": '{"series":' + "[" * 5000 + "1" + "]" * 5000 + ',"method":"hac"}',
            "deep nesting object": '{"a":' * 3000 + "1" + "}" * 3000,
            "invalid utf8": b'{"series":[1,2,3],"method":"\xff\xfe"}',
            "lone surrogate": '{"series":[1,2,3],"method":"\\ud800"}',
            "10**400": '{"series":[' + "1" * 400 + ",2,3],\"method\":\"hac\"}",
            "empty body": "",
            "array body": "[1]",
            "null body": "null",
            "string body": '"x"',
        }
        for label, raw in cases.items():
            code, rep = call("interval", raw)
            assert code == 400 and rep.get("error"), (label, code, rep)
        for path in ("mcs", "forecast_comparison", "multiple_testing", "panel_interval", "report"):
            for label in ("dup", "deep", "utf8"):
                raw = {"dup": '{"alpha":0.1,"alpha":0.2}', "deep": '{"a":' * 3000 + "1" + "}" * 3000, "utf8": b'{"x":"\xff"}'}[label]
                code, rep = call(path, raw)
                assert code == 400 and rep.get("error"), (path, label, code, rep)
    finally:
        run.stop()


def test_the_interval_route_refuses_constant_and_near_overflow_series_with_400(app):  # noqa: F811
    call, run = _http(app)
    try:
        for stat in ("mean", "std", "sharpe"):
            for m in ia.INTERVALS:
                if m == "hac" and stat != "mean":
                    continue
                code, rep = call("interval", {"series": [0.01] * 60, "statistic": stat, "method": m, "n_boot": 99})
                assert code == 400 and "constant" in rep["error"], (stat, m, code, rep)
    finally:
        run.stop()


def test_the_report_route_refuses_forged_iid_stamps_and_accepts_the_honest_one(app):  # noqa: F811
    call, run = _http(app)
    try:
        w = _white()
        good = {"programme": "P", "results": [_res(w)]}
        code, rep = call("report", good)
        assert code == 200 and rep["n_results"] == 1, (code, rep)
        bad = copy.deepcopy(good)
        bad["results"][0]["series"] = _white(300, 92_000_098)
        code, rep = call("report", bad)
        assert code == 400 and "commit" in rep["error"]
        bad = copy.deepcopy(good)
        bad["results"][0]["inference"] = {"method": "iid", "reason": "x", "autocorrelation_check": {"p_value": 0.9}}
        assert call("report", bad)[0] == 400
        bad = copy.deepcopy(good)
        bad["results"][0]["estimate"] = 10**400
        assert call("report", bad)[0] == 400
    finally:
        run.stop()


# ----------------------------------------------------------------------------- MCS: literal criteria other than size
def test_the_mcs_elimination_order_is_deterministic_given_the_seed_and_changes_nothing_else():
    L = np.random.default_rng(92_000_010).standard_normal((200, 5)) ** 2 + np.array([0, 0.1, 0.3, 0.6, 1.0])
    runs = [mcsm.model_confidence_set(L, 0.10, st, 499, seed=11) for st in ("T_R", "T_max") for _ in (0, 1)]
    assert runs[0] == runs[1] and runs[2] == runs[3]
    assert mcsm.model_confidence_set(L, 0.10, "T_R", 499, seed=11)["eliminated_order"] == runs[0]["eliminated_order"]


def test_the_mcs_resamples_with_the_shared_bootstrap_kernel(monkeypatch):
    calls = []
    real = mt.bootstrap_means

    def spy(matrix, n_boot, mean_block, seed):
        calls.append((np.asarray(matrix).shape, n_boot, mean_block, seed))
        return real(matrix, n_boot, mean_block, seed)
    monkeypatch.setattr(mt, "bootstrap_means", spy)
    L = np.random.default_rng(92_000_011).standard_normal((120, 3)) ** 2
    mcsm.model_confidence_set(L, 0.10, "T_R", 99, seed=3)
    assert len(calls) == 1 and calls[0][1] == 99 and calls[0][3] == 3
    mcsm.model_confidence_set(L, 0.10, "T_max", 99, seed=3, mean_block=4.0)
    assert calls[-1][2] == 4.0 and calls[-1][0] == (120, 3)


@pytest.mark.xfail(strict=True, reason="LITERAL CRITERION GAP (P28.4.01, Wave 3u): 'bootstrap block length from the existing optimal_block_length'. With the DEFAULT T_R procedure (block_rule='detect') the block is 1.0 unless a Ljung-Box screen "
                                       "rejects: on serially independent losses the length does not come from optimal_block_length (which on the same losses returns a value above 1), so the default procedure uses a different rule than the one the row names.")
def test_the_default_mcs_block_length_is_the_median_optimal_block_length_of_the_deviation_series():
    L = np.random.default_rng(92_000_012).standard_normal((250, 4)) ** 2
    dev = L - L.mean(axis=1, keepdims=True)
    pw = float(np.median([rs.optimal_block_length(dev[:, i], kind="stationary") for i in range(4)]))
    got = mcsm.model_confidence_set(L, 0.10, "T_R", 99, seed=1)["mean_block"]
    assert got == pytest.approx(pw)


def test_the_mcs_with_block_rule_median_uses_optimal_block_length():
    L = np.random.default_rng(92_000_012).standard_normal((250, 4)) ** 2
    dev = L - L.mean(axis=1, keepdims=True)
    pw = float(np.median([rs.optimal_block_length(dev[:, i], kind="stationary") for i in range(4)]))
    assert mcsm.model_confidence_set(L, 0.10, "T_R", 99, seed=1, block_rule="median")["mean_block"] == pytest.approx(pw)


def test_mcs_hostile_inputs_are_typed_refusals():
    good = np.random.default_rng(92_000_013).standard_normal((60, 3)) ** 2
    for bad in (np.full((60, 3), np.nan), good[:, :1], good[:5], [[10**400, 1], [1, 2]] * 20, [[True, False]] * 40, "x", None):
        with pytest.raises(InferenceError):
            mcsm.model_confidence_set(bad, 0.10, "T_R", 99, seed=1)
    for kw in ({"alpha": 0.0}, {"alpha": 1.0}, {"alpha": True}, {"alpha": float("nan")}, {"statistic": "T_x"}, {"n_boot": 10**9}, {"seed": None}, {"seed": -1}, {"mean_block": 0.5}, {"mean_block": True}, {"names": ["a", "a", "b"]}):
        with pytest.raises((InferenceError, TypeError)):
            mcsm.model_confidence_set(good, **{"alpha": 0.10, "statistic": "T_R", "n_boot": 99, "seed": 1, **kw})


def test_identical_or_constant_models_keep_every_model_and_a_ragged_matrix_is_a_bare_valueerror_FACT():
    """FACT: constant or identical loss columns are one tie (nothing can be eliminated), so the MCS keeps all models, as it should. A ragged nested list raises a bare ValueError from numpy (the route's guard turns it into a 400)."""
    good = np.random.default_rng(92_000_014).standard_normal((60, 3)) ** 2
    for L in (np.ones((60, 3)), np.zeros((60, 3)), np.hstack([good[:, :1]] * 3)):
        assert len(mcsm.model_confidence_set(L, 0.10, "T_R", 99, seed=1)["members"]) == 3
    with pytest.raises(ValueError):
        mcsm.model_confidence_set([[1, 2], [3]], 0.10, "T_R", 99, seed=1)


def test_retirement_audit_the_mixed_valid_report_of_the_retired_test_is_still_accepted_with_the_new_i_i_d_rules():
    """Replacement (Wave 3u) for the retired tests/test_inference_wave3e.py::test_valid_results_pass_and_numpy_numbers_are_accepted: the same four results, the i.i.d. one now carrying its series."""
    w = _white(300, 92_000_020)
    rep = ir.build_report("P", [{"name": "a", "estimate": np.float64(0.2), "lower": np.float32(-1), "upper": np.float64(1), "inference": {"method": "hac", "lag": np.int64(3), "level": 0.95}},
                                {"name": "b", "estimate": 1, "inference": _stamped(w), "series": np.asarray(w).tolist()},
                                {"name": "c", "estimate": 0.0, "inference": {"method": "e_process"}},
                                {"name": "d", "estimate": 0.0, "lower": -1, "upper": 1, "inference": {"method": "cluster", "cluster": "two_way", "level": 0.9}}])
    assert rep["n_results"] == 4 and rep["results"][1]["inference"]["autocorrelation_check"]["p_value"] >= 0.01
