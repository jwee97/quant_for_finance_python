"""Independent verification (Wave 3t) of P26.00.04: hostile bodies against validate_stamp, build_report, the panel/interval/report/mcs routes. Every refusal must be a typed InferenceError / 4xx ApiError and nothing may return
a zero-width or NaN interval as valid. Synthetic data only; no network. Defects found are pinned as strict xfail (they flip when fixed)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.validation import inference_adapter as ia
from src.validation import inference_report as ir
from src.validation.dm_tests import InferenceError
from tests.test_data_health import app  # noqa: F401
from tests.test_inference_api import post  # noqa: F401

H = {"method": "hac", "lag": 3, "level": 0.95}


def _r(**kw):
    return [{"name": "a", "estimate": 0.1, "inference": dict(H), **kw}]


def _st(**kw):
    return [{"name": "a", "estimate": 0.1, "inference": {**H, **kw}}]


# ------------------------------------------------------------------------------------------------ validate_stamp / build_report refusals (all typed)
HOSTILE_STAMPS = [
    {"lag": True}, {"lag": False}, {"lag": -1}, {"lag": 3.0}, {"lag": 3.5}, {"lag": float("nan")}, {"lag": float("inf")}, {"lag": "3"}, {"lag": None}, {"lag": [3]}, {"lag": np.float64(3)}, {"lag": np.bool_(True)}, {"lag": np.int64(-2)},
    {"level": 0.0}, {"level": 1.0}, {"level": -0.1}, {"level": 7}, {"level": True}, {"level": float("nan")}, {"level": float("inf")}, {"level": "0.95"}, {"level": 1 - 1e-17},
    {"block": 2.0}, {"cluster": "entity"}, {"unknown_param": 1} if False else {"method": "e_process", "lag": 2},
    {"method": "stationary_bootstrap", "lag": None, "block": 0}, {"method": "stationary_bootstrap", "lag": None, "block": 0.999}, {"method": "stationary_bootstrap", "lag": None, "block": -2},
    {"method": "stationary_bootstrap", "lag": None, "block": float("nan")}, {"method": "stationary_bootstrap", "lag": None, "block": float("inf")}, {"method": "stationary_bootstrap", "lag": None, "block": True},
    {"method": "stationary_bootstrap", "lag": None, "block": "3"}, {"method": "stationary_bootstrap", "lag": None, "block": None},
    {"method": "cluster", "lag": None, "cluster": "none"}, {"method": "cluster", "lag": None, "cluster": "zzz"}, {"method": "cluster", "lag": None, "cluster": ["entity"]}, {"method": "cluster", "lag": None, "cluster": {"a": 1}},
    {"method": "cluster", "lag": None, "cluster": None}, {"method": "cluster", "lag": None, "cluster": 1}, {"method": "cluster", "lag": None, "cluster": "ENTITY"},
    {"method": "nope"}, {"method": None}, {"method": ["hac"]}, {"method": {"a": 1}}, {"method": "HAC"}, {"method": 3}, {"method": "e_process", "block": 2.0}, {"method": "e_process", "cluster": "time"},
    {"method": "iid"}, {"method": "iid", "reason": "x"}, {"method": "iid", "reason": "x", "autocorrelation_check": {"p_value": 0.0}}, {"method": "iid", "reason": "x", "autocorrelation_check": {"p_value": 0.0099}},
    {"method": "iid", "reason": "x", "autocorrelation_check": {"p_value": float("nan")}}, {"method": "iid", "reason": "x", "autocorrelation_check": {"p_value": True}}, {"method": "iid", "reason": "x", "autocorrelation_check": {"p_value": 1.2}},
    {"method": "iid", "reason": "x", "autocorrelation_check": "ok"}, {"method": "iid", "reason": "x", "autocorrelation_check": {}}, {"method": "iid", "reason": "", "autocorrelation_check": {"p_value": 0.5}},
    {"method": "iid", "reason": None, "autocorrelation_check": {"p_value": 0.5}}, {"method": "iid", "reason": "x", "lag": 2, "autocorrelation_check": {"p_value": 0.5}},
    {"purpose": "comparison_only"} if False else {"method": "iid", "reason": "r", "purpose": "comparison_only", "autocorrelation_check": {"p_value": 1.0}},
]


@pytest.mark.parametrize("bad", HOSTILE_STAMPS, ids=lambda d: json.dumps(d, default=str)[:70])
def test_hostile_stamps_are_refused_with_a_typed_error(bad):
    res = [{"name": "a", "estimate": 0.1, "inference": {**H, **bad}}]
    with pytest.raises(InferenceError):
        ir.build_report("P", res)


HOSTILE_RESULTS = [
    {"estimate": None}, {"estimate": True}, {"estimate": "1"}, {"estimate": float("nan")}, {"estimate": float("-inf")}, {"estimate": np.bool_(False)}, {"estimate": np.float16("inf")}, {"estimate": [0.1]}, {"estimate": {"v": 1}},
    {"lower": 1.0}, {"upper": 1.0}, {"lower": 2.0, "upper": 1.0}, {"lower": float("nan"), "upper": 1.0}, {"lower": 0.0, "upper": float("inf")}, {"lower": True, "upper": 1.0}, {"lower": "0", "upper": "1"}, {"lower": None, "upper": 1.0},
    {"name": ""}, {"name": None}, {"name": 3}, {"name": ["a"]},
]


@pytest.mark.parametrize("bad", HOSTILE_RESULTS, ids=lambda d: json.dumps(d, default=str)[:60])
def test_hostile_results_are_refused_with_a_typed_error(bad):
    with pytest.raises(InferenceError):
        ir.build_report("P", [{**_r()[0], **bad}])


@pytest.mark.parametrize("results", [[], None, "x", {}, [1], ["a"], [None], [[1, 2]], [{"name": "a"}], [{"estimate": 1.0}], ({"name": "a"},)], ids=repr)
def test_hostile_result_lists_are_refused(results):
    with pytest.raises(InferenceError):
        ir.build_report("P", results)


@pytest.mark.parametrize("prog", ["", None, 3, ["P"], b"P"], ids=repr)
def test_hostile_programme_names_are_refused(prog):
    with pytest.raises(InferenceError):
        ir.build_report(prog, _r())


def test_good_inputs_with_numpy_scalars_unicode_and_extra_keys_are_accepted_and_nothing_non_finite_leaves():
    rep = ir.build_report("pr\u00f6gramme \u202e", [{"name": "\u03b1\u03b2\u03b3", "estimate": np.float32(0.25), "lower": np.float64(-1), "upper": np.int64(2), "inference": {"method": "cluster", "cluster": "two_way", "level": np.float64(0.9)}, "extra": 1}])
    r = rep["results"][0]
    assert np.isfinite(r["estimate"]) and r["interval"] == [-1.0, 2.0] and r["inference"]["level"] == 0.9


# ------------------------------------------------------------------------------------------------ panel intervals
def _panel(G, T, seed=0, f=None):
    rng = np.random.default_rng(seed)
    ent, per = np.repeat(np.arange(G), T), np.tile(np.arange(T), G)
    x = rng.standard_normal(G * T) if f is None else f(ent, per, rng)
    return x, ent, per


@pytest.mark.parametrize("G", [1, 2, 3, 4])
@pytest.mark.parametrize("kind", ["entity", "two_way"])
def test_fewer_than_five_clusters_never_gives_an_interval(G, kind):
    x, e, t = _panel(G, 30)
    with pytest.raises(InferenceError):
        ir.panel_interval(x, e, t, kind)
    x, e, t = _panel(30, G)
    with pytest.raises(InferenceError):
        ir.panel_interval(x, e, t, "time" if kind == "entity" else kind)


@pytest.mark.parametrize("kind", ["entity", "time", "two_way", "none"])
def test_constant_and_perfectly_collinear_panels_are_refused_or_have_positive_width(kind):
    x, e, t = _panel(8, 10)
    with pytest.raises(InferenceError):
        ir.panel_interval(np.ones_like(x), e, t, kind)
    # values equal to an entity effect only: variance across time clusters is zero (every period has the same sum structure)
    f = np.floor(e).astype(float)
    try:
        r = ir.panel_interval(f, e, t, kind)
    except InferenceError:
        return
    assert np.isfinite(r["lower"]) and np.isfinite(r["upper"]) and r["upper"] > r["lower"] and r["se"] > 0


def test_two_way_never_returns_a_zero_width_or_nan_interval_over_2000_small_panels_with_planted_structure():
    flagged = bad = 0
    rng = np.random.default_rng(82_000_001)
    for _ in range(2000):
        G, T = int(rng.integers(5, 9)), int(rng.integers(5, 12))
        ent, per = np.repeat(np.arange(G), T), np.tile(np.arange(T), G)
        x = rng.normal(size=G)[ent] * rng.choice([0, 1, 3]) + rng.normal(size=T)[per] * rng.choice([0, 1, 3]) + rng.normal(size=G * T)
        try:
            r = ir.panel_interval(x, ent, per, "two_way")
        except InferenceError:
            continue
        flagged += r["variance_adjustment"] is not None
        bad += not (np.isfinite([r["lower"], r["upper"], r["se"]]).all() and r["upper"] > r["lower"] and r["se"] > 0)
    assert bad == 0 and flagged > 0                                 # the fallback is exercised, and every flagged interval has positive width


def test_panel_hostile_values_raise_inference_error_not_a_bare_exception():
    for v in ([1.0] * 9, [float("nan")] * 12, [float("inf")] + [1.0] * 11, [[1.0]] * 12):
        n = len(v)
        try:
            ir.panel_interval(v, list(range(n)), list(range(n)), "none")
        except InferenceError:
            continue
        except Exception as exc:                                     # pragma: no cover
            pytest.fail(f"untyped {type(exc).__name__} for {v!r}")
        pytest.fail(f"accepted {v!r}")


# ------------------------------------------------------------------------------------------------ routes over HTTP (duplicate keys, huge arrays, NaN, unknown fields, ...)
def _http(app):
    from src.webapp import server
    run = server.start(app, "127.0.0.1", 0)

    def call(path, raw):
        raw = raw if isinstance(raw, bytes) else (raw if isinstance(raw, str) else json.dumps(raw)).encode()
        req = urllib.request.Request(run.url + "api/inference/" + path, data=raw, method="POST", headers={"Content-Type": "application/json", "X-Token": run.token})
        try:
            r = urllib.request.urlopen(req, timeout=60)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    return call


def test_report_and_interval_routes_refuse_hostile_bodies_with_a_4xx_and_a_message(app):  # noqa: F811
    call = _http(app)
    h = '{"method":"hac","lag":3}'
    cases = {
        "dup outer": '{"programme":"P","programme":"Q","results":[]}',
        "dup inner": '{"programme":"P","results":[{"name":"a","estimate":0.1,"inference":{"method":"hac","lag":3,"lag":-1}}]}',
        "dup estimate": '{"programme":"P","results":[{"name":"a","estimate":0.1,"estimate":9,"inference":' + h + '}]}',
        "NaN": '{"programme":"P","results":[{"name":"a","estimate":NaN,"inference":' + h + '}]}',
        "Infinity": '{"programme":"P","results":[{"name":"a","estimate":Infinity,"inference":' + h + '}]}',
        "1e999": '{"programme":"P","results":[{"name":"a","estimate":1e999,"inference":' + h + '}]}',
        "unknown field": '{"programme":"P","results":[],"x":1}',
        "nested list result": '{"programme":"P","results":[[1,2]]}',
        "bool lag": '{"programme":"P","results":[{"name":"a","estimate":0.1,"inference":{"method":"hac","lag":true}}]}',
        "not an object": "[1]",
        "201 results": json.dumps({"programme": "P", "results": [{"name": "a", "estimate": 0.1, "inference": H}] * 201}),
        "empty results": '{"programme":"P","results":[]}',
        "programme 81 chars": json.dumps({"programme": "x" * 81, "results": [{"name": "a", "estimate": 0.1, "inference": H}]}),
    }
    for label, body in cases.items():
        code, rep = call("report", body)
        assert code == 400 and rep.get("error"), (label, code, rep)
    ok_code, ok = call("report", json.dumps({"programme": "pr\u00f6", "results": [{"name": "\u00e9", "estimate": 0.1, "inference": H}]}))
    assert ok_code == 200 and ok["n_results"] == 1
    e = np.random.default_rng(1).standard_normal(60)
    for label, body in {"huge array": {"series": [0.5] * 20001}, "bool series": {"series": [True] * 40}, "nested": {"series": [[1.0]] * 40}, "string numbers": {"series": ["1.0"] * 40}, "n_boot 0": {"series": e.tolist(), "method": "stationary", "n_boot": 0},
                        "level 1": {"series": e.tolist(), "level": 1}, "level True": {"series": e.tolist(), "level": True}, "unknown": {"series": e.tolist(), "foo": 1}, "short": {"series": [1.0, 2.0] * 5}, "constant hac": {"series": [1.0] * 60, "method": "hac"},
                        "iid on AR(0.9)": {"series": __import__("scipy.signal", fromlist=["lfilter"]).lfilter([1.0], [1.0, -0.9], np.random.default_rng(2).standard_normal(300)).tolist(), "method": "iid"}}.items():
        code, rep = call("interval", body)
        assert code == 400 and rep.get("error"), (label, code, rep)


@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, found Wave 3t): the interval route and ia.series_interval return a ZERO-WIDTH interval [1, 1] (mean, std, variance) or a NaN interval (sharpe) as a 200 for a CONSTANT series under every bootstrap method "
                                       "(stationary, moving, circular, subsampling) and under method=iid, while the HAC branch of the same function refuses a constant series. A zero-width or NaN interval is reported as a valid interval.")
@pytest.mark.parametrize("method", ["stationary", "moving", "circular", "subsampling", "iid"])
def test_constant_series_is_refused_by_every_interval_method(method):
    try:
        r = ia.series_interval(np.ones(60), "mean", method, n_boot=99)
    except InferenceError:
        return
    assert r["upper"] > r["lower"]


@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, found Wave 3t): a constant series with statistic=sharpe returns lower = upper = NaN under every non-HAC method instead of a refusal; clean() turns it into nulls with a 200.")
@pytest.mark.parametrize("method", ["stationary", "moving", "circular", "subsampling", "iid"])
def test_a_nan_interval_is_never_returned_as_a_result(method):
    try:
        r = ia.series_interval(np.ones(60), "sharpe", method, n_boot=99)
    except InferenceError:
        return
    assert np.isfinite(r["lower"]) and np.isfinite(r["upper"])


@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, found Wave 3t): build_report accepts a SUPPLIED interval with lower == upper (zero width) and prints it as a valid result with a cluster/hac stamp; only lower > upper is refused.")
def test_build_report_refuses_a_zero_width_interval():
    with pytest.raises(InferenceError):
        ir.build_report("P", _r(lower=0.1, upper=0.1))


@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, found Wave 3t): build_report accepts an interval that does not contain its own estimate (estimate 0.1, interval [1, 2]); a 'valid interval' for a point estimate must bracket it.")
def test_build_report_refuses_an_interval_that_does_not_contain_the_estimate():
    with pytest.raises(InferenceError):
        ir.build_report("P", _r(lower=1.0, upper=2.0))


@pytest.mark.xfail(strict=True, reason="DEFECT (P26.00.04, found Wave 3t): an integer too large for a float (10**400) in estimate/lower/upper escapes _real as a bare OverflowError (library) and a generic 'could not be processed (OverflowError)' 400 on the route, not the typed InferenceError refusal.")
def test_a_huge_integer_is_a_typed_refusal():
    with pytest.raises(InferenceError):
        ir.build_report("P", _r(estimate=10 ** 400))


@pytest.mark.xfail(strict=True, reason="LIMITATION/DEFECT (P26.00.04, found Wave 3t): a hand-written i.i.d. stamp {'method': 'iid', 'reason': 'x', 'autocorrelation_check': {'p_value': 0.9}} is accepted by build_report and by POST /api/inference/report: the "
                                       "Ljung-Box p-value is an ATTESTATION the builder cannot check without the series, so 'i.i.d. intervals are refused for serially dependent series' holds only for callers that go through inference_stamp(series=...) honestly.")
def test_a_forged_iid_attestation_is_not_accepted():
    with pytest.raises(InferenceError):
        ir.build_report("P", _st(method="iid", lag=None, reason="x", autocorrelation_check={"p_value": 0.9}))


def test_library_iid_stamp_requires_the_series_and_refuses_an_ar1_series_but_comparison_only_cannot_be_a_result():
    rng = np.random.default_rng(82_000_002)
    white = rng.standard_normal(400)
    ar = np.zeros(400)
    for t in range(1, 400):
        ar[t] = 0.5 * ar[t - 1] + white[t]
    with pytest.raises(InferenceError):
        ir.inference_stamp("iid", reason="r")
    with pytest.raises(InferenceError):
        ir.inference_stamp("iid", reason="r", series=ar)
    s = ir.inference_stamp("iid", reason="r", series=white)
    assert s["autocorrelation_check"]["p_value"] >= 0.01
    c = ir.inference_stamp("iid", reason="shown beside the cluster interval", purpose="comparison_only")
    with pytest.raises(InferenceError):
        ir.build_report("P", [{"name": "w", "estimate": 0.0, "inference": c}])


def test_mcs_route_hostile_bodies(app):  # noqa: F811
    from src.webapp.api import ApiError
    base = [[float(i % 5), float((i * 3) % 7)] for i in range(40)]
    for body in ({"losses": [[1.0]] * 40}, {"losses": base, "names": ["a", "a"]}, {"losses": base, "names": ["a"]}, {"losses": base, "alpha": 0.9}, {"losses": base, "alpha": True}, {"losses": [[True, False]] * 40},
                 {"losses": base + [[1.0]]}, {"losses": base[:5]}, {"losses": base, "n_boot": 10 ** 6}, {"losses": base, "seed": -1}, {"losses": base, "statistic": "x"}, {"losses": base, "extra": 1}, {"losses": [[float("nan"), 1.0]] * 40},
                 {"losses": base, "names": ["x" * 41, "b"]}, {"losses": base, "mean_block": 0}, {"losses": [[1.0, 2.0, 3.0]] * 40, "names": [1, 2, 3]}):
        with pytest.raises(ApiError):
            post(app, "mcs", body)
    r = post(app, "mcs", {"losses": [[1.0, 1.0, 1.0]] * 40})                  # identical constant models are TIES: nothing is eliminated and nothing is claimed
    assert r["members"] == ["model_0", "model_1", "model_2"] and all(np.isfinite(v) for v in r["mcs_pvalues"].values())
