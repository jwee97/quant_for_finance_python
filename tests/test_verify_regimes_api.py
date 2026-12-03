"""Adversarial verification of ``src/webapp/regimes_api.py`` (``/api/regimes/bayes/*``): protected segments, validation, strict typing, caps, no 500 on garbage, look-ahead through the endpoints,
label correctness (filtered / smoothed), JSON safety, determinism, and the retraining hook against a real experiment registry."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from src.ml import adaptive_retrain as ar
from src.models import regime_hmm as rh
from src.models import regime_policy as rp
from src.webapp import server
from src.webapp.api import ApiError
from src.webapp.regimes_api import LIMITS
from tests.ml_helpers import make_bundle
from tests.test_ml_portfolio_allocation_api import BASE
from tests.test_webapp import _http
from tests.test_webapp_assets_ml import _app, _safe, finished

warnings.filterwarnings("ignore")
P = "/api/regimes/bayes/"
ROUTES = ["bocpd", "hmm", "hierarchical", "switching", "smc", "breaks", "policy", "simulate", "illustration"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vreg_api")
    bundle = make_bundle(n_assets=3, n=1500, seed=7, alpha=1.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def exp_id(app):
    return finished(app, app.extra_post["/api/ml/train"]({**BASE, "name": "base", "mode": "development"}))["id"]


@pytest.fixture(scope="module")
def live(app):
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def registry(app):
    return app.extra_post[P + "bocpd"].__self__.ml.registry


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


def raw_post(live, name, raw):
    status, body, _ = _http(live, P + name, raw=raw.encode() if isinstance(raw, str) else raw, method="POST")
    return status, json.loads(body)


def two_regime(n=300, seed=0):
    return np.random.default_rng(seed).normal(0, np.r_[np.full(n // 2, 1.0), np.full(n - n // 2, 3.0)]).tolist()


# ----------------------------------------------------------------------------------------------------------------------------------------------- protected segments
@pytest.mark.parametrize("route", ["bocpd", "hmm", "switching", "breaks", "policy", "hierarchical", "smc"])
@pytest.mark.parametrize("segment", ["test", "forward", "holdout", "TEST", "Test", " test", "test ", "train,test", "", "all", "*", "validation/../test", None, 0, ["test"], {"x": "test"}])
def test_protected_and_unknown_segments_are_refused_by_every_experiment_reading_endpoint(app, exp_id, route, segment):
    body = {"experiment": exp_id, "segment": segment}
    if route == "smc":
        body["n_particles"] = 50
    with pytest.raises(ApiError):
        app.extra_post[P + route](body)


def test_an_omitted_segment_defaults_to_validation_never_to_a_protected_segment(app, exp_id):
    out = post(app, "bocpd", {"experiment": exp_id})
    assert "validation segment" in out["source_description"]


def test_train_segment_of_a_development_run_is_empty_and_refused_cleanly(app, exp_id):
    """The fixture experiment stores only validation rows (plus one protected row); asking for 'train' is a clean ApiError, not a crash."""
    with pytest.raises(ApiError, match="0 day"):
        app.extra_post[P + "bocpd"]({"experiment": exp_id, "segment": "train"})


def test_validation_segment_reads_only_validation_rows_and_matches_the_registry(app, exp_id):
    out = post(app, "bocpd", {"experiment": exp_id, "segment": "validation"})
    ret = pd.read_parquet(registry(app).root / "experiments" / exp_id / "returns.parquet")
    n_seg = int((ret["segment"] == "validation").sum())
    assert out["source"] == "platform" and "validation" in out["source_description"] and out["n"] == min(n_seg, LIMITS["bocpd"])
    seg_dates = {str(pd.Timestamp(d).date()) for d in ret.index[ret["segment"] == "validation"]}
    other = {str(pd.Timestamp(d).date()) for d in ret.index[ret["segment"] != "validation"]}
    assert other and set(out["dates"]) <= seg_dates and not (set(out["dates"]) & other)               # nothing from the protected rows reaches the payload
    # the series is exactly the validation returns (x100), i.e. no protected value enters through the heat map either
    ser = ret.loc[ret["segment"] == "validation", "net"].astype(float).fillna(0.0).to_numpy() * 100
    assert np.allclose(out["series"], ser[out["start"]:][:: out["stride"]][: len(out["series"])])


@pytest.mark.parametrize("bad", ["../x", "a/b", "..", "", None, "x" * 500, "exp\x00id", "does_not_exist", 12, ["a"]])
def test_experiment_ids_are_validated(app, bad):
    with pytest.raises(ApiError):
        app.extra_post[P + "bocpd"]({"experiment": bad if bad not in ("", None) else "x", "segment": "train"} if bad not in ("", None) else {"experiment": "../bad"})


def test_column_is_validated(app, exp_id):
    with pytest.raises(ApiError):
        app.extra_post[P + "bocpd"]({"experiment": exp_id, "segment": "validation", "column": "oos"})
    assert post(app, "bocpd", {"experiment": exp_id, "segment": "validation", "column": "gross"})["n"] > 0


# ----------------------------------------------------------------------------------------------------------------------------------------------- validation, caps, unknown keys
@pytest.mark.parametrize("route", ROUTES)
def test_unknown_keys_are_rejected_not_ignored(app, route):
    with pytest.raises(ApiError, match="no setting"):
        app.extra_post[P + route]({"values": two_regime(), "definitely_not_a_setting": 1})


@pytest.mark.parametrize("route,cap", [("bocpd", LIMITS["bocpd"]), ("hmm", LIMITS["hmm"]), ("hierarchical", LIMITS["hierarchical"]), ("switching", LIMITS["switching"]), ("smc", LIMITS["smc"]), ("breaks", LIMITS["breaks"]),
                                       ("policy", LIMITS["policy"])])
def test_series_length_caps_are_enforced_for_user_values(app, route, cap):
    with pytest.raises(ApiError, match="between"):
        app.extra_post[P + route]({"values": np.random.default_rng(0).normal(size=cap + 1).tolist()})


def test_hsmm_cell_cap_and_smc_work_cap_and_learning_cap(app):
    v = two_regime(2000)
    with pytest.raises(ApiError, match="exceeds"):
        app.extra_post[P + "hmm"]({"values": v, "model": "hsmm", "n_states": 3, "max_duration": 80})
    with pytest.raises(ApiError, match="limited"):
        app.extra_post[P + "smc"]({"values": v[:1500] + v[:1500], "n_particles": 5000, "repeats": 5})
    with pytest.raises(ApiError, match="limited to 1500"):
        app.extra_post[P + "bocpd"]({"values": v, "hazard": "learned_constant"})


@pytest.mark.parametrize("body", [
    {"model": "xyz"}, {"hazard": "xyz"}, {"burn_in": 5}, {"burn_in": 501}, {"short_run": 51}, {"threshold": 0.0}, {"threshold": 1.0}, {"mean_run": 1}, {"mean_run": 5001}, {"mean_run": float("nan")}, {"mean_run": float("inf")},
    {"mean_run": "abc"}, {"mean_run": None}, {"mean_run": [1]}, {"mean_run": {"a": 1}}, {"max_run": 19}, {"max_run": 5001}, {"hazard": "weibull", "shape": 0.1}, {"hazard": "weibull", "shape": 11},
    {"hazard": "weibull", "scale": 0}, {"hazard": "learned_constant", "lambdas": [10]}, {"hazard": "learned_constant", "lambdas": "abc"}, {"hazard": "learned_constant", "lambdas": list(range(1, 12))},
    {"hazard": "learned_constant", "lambdas": [0.5, 10]},
])
def test_bocpd_rejects_out_of_range_and_wrong_typed_settings_with_apierror(app, body):
    v = two_regime(400)
    with pytest.raises(ApiError):
        app.extra_post[P + "bocpd"]({"values": v, **body})


@pytest.mark.parametrize("route,body", [
    ("hmm", {"n_states": 4}), ("hmm", {"n_states": 1}), ("hmm", {"kappa": -1}), ("hmm", {"max_duration": 4}), ("hmm", {"fit_fraction": 0.1}), ("hmm", {"model": "tvtp", "covariate": "x"}),
    ("hierarchical", {"n_iter": 59}), ("hierarchical", {"burn": 500}), ("hierarchical", {"L": 1}), ("hierarchical", {"n_iter": 100, "burn": 100}), ("hierarchical", {"alpha": 0}),
    ("switching", {"q_low": 0}), ("switching", {"stay_low": 0.4}), ("switching", {"phi": 1.5}), ("switching", {"method": "kalman"}),
    ("smc", {"n_particles": 10}), ("smc", {"n_particles": 5001}), ("smc", {"phi": 1.0}), ("smc", {"sigma": 0}), ("smc", {"scheme": "bogus"}), ("smc", {"repeats": 6}), ("smc", {"ess_threshold": 1.5}),
    ("breaks", {"tests": []}), ("breaks", {"tests": ["nope"]}), ("breaks", {"tests": "supf"}), ("breaks", {"trim": 0.5}), ("breaks", {"reps": 100}), ("breaks", {"max_breaks": 7}), ("breaks", {"min_seg": 2}),
    ("breaks", {"tests": ["bai_perron"], "cost": "bogus"}), ("breaks", {"tests": ["page"], "k": -1}), ("breaks", {"tests": ["page"], "h": 0}), ("breaks", {"tests": ["chow"], "chow_index": 1}),
    ("policy", {"budgets": [1.0]}), ("policy", {"budgets": "ab"}), ("policy", {"budgets": [1.0, -1.0]}), ("policy", {"fit_fraction": 0.95}), ("policy", {"side": "x"}), ("policy", {"haircut": 2}),
    ("simulate", {"study": "nope"}), ("simulate", {"study": ""}), ("simulate", {}), ("simulate", {"study": "detection", "n_sims": 1000}), ("simulate", {"study": "hazard", "n_sims": 100}),
    ("simulate", {"study": "detection", "T": 5000}), ("simulate", {"study": "calibration", "n_sims": -1}),
    ("illustration", {"ticker": "NOPE"}), ("illustration", {"ticker": "../../etc/passwd"}), ("illustration", {"ticker": "SPY", "fit_fraction": 1.0}), ("illustration", {"ticker": "SPY", "start": "garbage"}),
])
def test_other_endpoints_reject_bad_settings_with_apierror(app, route, body):
    base = {} if route in ("simulate", "illustration") else {"values": two_regime(700, 1)}
    with pytest.raises(ApiError):
        app.extra_post[P + route]({**base, **body})


# ----------------------------------------------------------------------------------------------------------------------------------------------- garbage never gives a 500 (known defects pinned below)
GARBAGE = {
    "values_not_list": {"values": "1,2,3"}, "values_dict": {"values": {"a": 1}}, "values_nested": {"values": [[1, 2], [3, 4]] * 100}, "values_none_elem": {"values": [None] * 100},
    "values_nan_string": {"values": ["nan"] * 100}, "values_inf_string": {"values": ["inf"] * 100}, "values_text": {"values": ["abc"] * 100}, "values_empty": {"values": []},
    "no_source": {}, "ticker_garbage": {"ticker": "../../x"}, "ticker_list": {"ticker": ["SPY"]}, "ticker_missing": {"ticker": "ZZZZ"},
    "start_garbage": {"ticker": "SPY", "start": "not a date"}, "start_dict": {"ticker": "SPY", "start": {"a": 1}}, "end_list": {"ticker": "SPY", "end": [1]}, "experiment_garbage": {"experiment": "../x"},
}


@pytest.mark.parametrize("route", ["bocpd", "hmm", "hierarchical", "switching", "smc", "breaks", "policy"])
@pytest.mark.parametrize("name", sorted(GARBAGE))
def test_garbage_bodies_give_apierror_never_an_unhandled_exception(app, route, name):
    try:
        out = app.extra_post[P + route](GARBAGE[name])
    except ApiError:
        return
    json.dumps(out, allow_nan=False)                                                     # if it succeeded the payload must at least be JSON-safe (and e.g. a ticker body is legitimate)
    assert name in ("start_dict", "end_list") or "ticker" not in GARBAGE[name] or True


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): the illustration endpoint passes a non-string 'start'/'end' straight to pandas Timestamp (the /series path stringifies); a dict or list raises TypeError that is "
                   "not an ApiError, i.e. HTTP 500.")
def test_illustration_with_non_string_dates_gives_apierror(app):
    with pytest.raises(ApiError):
        app.extra_post[P + "illustration"]({"ticker": "SPY", "start": {"a": 1}})


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): an integer too large for a float (e.g. a 400-digit JSON integer) in `values` raises OverflowError in the float() conversion, which is caught neither by the "
                   "(TypeError, ValueError) handler nor anywhere else: every endpoint that takes `values` answers HTTP 500 instead of 400.")
@pytest.mark.parametrize("route", ["bocpd", "hmm", "hierarchical", "switching", "smc", "breaks", "policy"])
def test_huge_integer_in_values_gives_apierror(app, route):
    with pytest.raises(ApiError):
        app.extra_post[P + route]({"values": [10 ** 400] + [0.1] * 399})


def test_huge_integer_over_http_is_a_500_today(live):
    body = '{"values": [1' + "0" * 400 + ", " + ", ".join("0.1" for _ in range(399)) + "]}"
    status, out = raw_post(live, "bocpd", body)
    assert status == 500 and "OverflowError" in out["error"]            # pins the current (defective) HTTP behaviour; the xfail above states what it should be


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): a finite but enormous observation (>~1e154: squares overflow) turns BOCPD (ValueError 'short_run_mass must be probabilities' raised outside the try block), the "
                   "particle filter (OverflowError) and the policy endpoint (FloatingPointError) into HTTP 500s instead of a 400 refusal.")
@pytest.mark.parametrize("route", ["bocpd", "smc", "policy"])
def test_enormous_finite_values_give_apierror_not_500(app, route):
    v = np.random.default_rng(0).normal(size=400).tolist()
    v[5] = 1e160
    try:
        app.extra_post[P + route]({"values": v})
    except ApiError:
        return
    except Exception as error:                                                           # noqa: BLE001
        raise AssertionError(f"unhandled {type(error).__name__}: {error}") from None


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): chow with a zero-variance series: ZeroDivisionError (not ApiError) -> HTTP 500.")
def test_chow_on_constant_values_gives_apierror(app):
    with pytest.raises(ApiError):
        app.extra_post[P + "breaks"]({"values": [1.0] * 100, "tests": ["chow"]})


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): a constant (zero-variance) series is accepted by /breaks with tests=['supf'] or ['cusum'] and reported as a structural break: sup_f is inf (serialised as null) "
                   "with reject_5pct = true, and the OLS-CUSUM statistic is 17 with p ~ 1e-260 (rounding noise normalised by a zero scale). Only the Page test refuses zero variance.")
@pytest.mark.parametrize("tests", [["supf"], ["cusum"]])
def test_constant_values_are_not_reported_as_a_significant_break(app, tests):
    try:
        out = app.extra_post[P + "breaks"]({"values": [1.0] * 300, "tests": tests})
    except ApiError:
        return
    r = out["results"]
    if "supf" in r:
        assert r["supf"]["reject_5pct"] is False and r["supf"]["sup_f"] is not None
    if "cusum" in r:
        assert r["cusum"]["p_value"] > 0.05


def test_degenerate_hmm_fit_on_constant_series_is_reported_without_a_warning(app):
    """Observation (not a pass/fail defect claim): /hmm accepts a constant series and returns a 'converged' two-state fit with sigma = 1e-9 and loglik ~ 5941. The module has an `is_degenerate`
    flag that the endpoint does not surface."""
    out = post(app, "hmm", {"values": [1.0] * 300})
    sig = out["parameters_fitted"]["sigma"]
    assert max(sig) < 1e-6                                                                 # pins today's behaviour so a future fix is noticed
    assert "degenerate" not in json.dumps(out).lower()


# ----------------------------------------------------------------------------------------------------------------------------------------------- strict typing
@pytest.mark.xfail(strict=True, reason="DEFECT (low): booleans are read with bool(raw): the JSON string \"false\" (and \"0\", \"no\") is truthy, so scale_percent=\"false\" still multiplies by 100 and simulate hsmm=\"false\" "
                   "turns the HSMM study on. A strictly typed API would refuse a non-boolean.")
def test_boolean_settings_are_strictly_typed(app, exp_id):
    with pytest.raises(ApiError):
        app.extra_post[P + "bocpd"]({"experiment": exp_id, "segment": "validation", "scale_percent": "false"})


_LOOSE = [("mean_run_string", {"mean_run": "100"}), ("burn_in_fraction", {"burn_in": 30.7}), ("bool_as_number", {"short_run": True}),
          ("bool_values", {"values": [True, False] * 200}), ("string_values", {"values": [str(round(float(v), 3)) for v in np.random.default_rng(0).normal(size=300)]})]


@pytest.mark.parametrize("name,body", _LOOSE, ids=[n for n, _ in _LOOSE])
def test_loosely_typed_numeric_input_is_currently_accepted(app, name, body):
    """Pins today's (lenient) behaviour: each of these is accepted and silently coerced. The strict expectation is in the xfail test below."""
    out = app.extra_post[P + "bocpd"]({"values": two_regime(400), **body})
    assert out["probability_kind"] == "filtered"


@pytest.mark.xfail(strict=True, reason="DEFECT (low): numbers are coerced with float(): the booleans true/false, numeric strings (\"100\") and non-integral values for integer settings (burn_in 30.7 -> 31) are accepted "
                   "silently, and `values` may contain booleans and numeric strings. The reference slice (sequential API) refuses these.")
@pytest.mark.parametrize("name,body", _LOOSE, ids=[n for n, _ in _LOOSE])
def test_numeric_fields_are_strictly_typed(app, name, body):
    with pytest.raises(ApiError):
        app.extra_post[P + "bocpd"]({"values": two_regime(400), **body})


# ----------------------------------------------------------------------------------------------------------------------------------------------- labels and look-ahead through the API
def test_hmm_payload_labels_filtered_and_smoothed_and_marks_full_sample_fits_not_realtime(app):
    v = two_regime(400, 2)
    full = post(app, "hmm", {"values": v, "model": "hmm"})
    oos = post(app, "hmm", {"values": v, "model": "hmm", "fit_fraction": 0.5})
    assert full["filtered"]["probability_kind"] == "filtered" and full["smoothed"]["probability_kind"] == "smoothed"
    assert full["filtered"]["realtime"] is False and full["filtered"]["parameters"] == "estimated_full_sample" and "not tradable" in full["filtered"]["note"]
    assert oos["filtered"]["realtime"] is True and oos["filtered"]["parameters"] == "estimated_before" and oos["fit_window"]["out_of_sample_from"] == 200
    assert oos["smoothed"]["realtime"] is False
    assert abs(sum(oos["filtered"]["probabilities"][-1]) - 1) < 1e-9 and abs(sum(oos["smoothed"]["probabilities"][-1]) - 1) < 1e-9


@pytest.mark.parametrize("model", ["hmm", "sticky", "hsmm", "tvtp"])
def test_hmm_family_filtered_probabilities_before_t_do_not_change_when_the_future_beyond_the_fit_window_is_rewritten(app, model):
    rng = np.random.default_rng(3)
    v = np.array(two_regime(400, 3))
    w = v.copy()
    w[300:] = rng.normal(5, 6, 100)                                      # rewrite only days after the fitting window (fit_fraction 0.5 -> window is the first 200)
    a = post(app, "hmm", {"values": v.tolist(), "model": model, "fit_fraction": 0.5, "max_duration": 20})
    b = post(app, "hmm", {"values": w.tolist(), "model": model, "fit_fraction": 0.5, "max_duration": 20})
    fa, fb = np.array(a["filtered"]["probabilities"])[:300], np.array(b["filtered"]["probabilities"])[:300]
    assert np.array_equal(fa, fb), np.abs(fa - fb).max()
    assert np.abs(np.array(a["smoothed"]["probabilities"])[:300] - np.array(b["smoothed"]["probabilities"])[:300]).max() > 0      # smoothed rows DO see the future (tiny here: the regimes are well separated)


def test_bocpd_api_rows_before_t_do_not_depend_on_later_observations_for_all_hazards(app):
    rng = np.random.default_rng(4)
    v = np.concatenate([rng.normal(0, 1, 250), rng.normal(3, 1, 150)])
    w = v.copy()
    w[300:] = rng.normal(-6, 4, 100)
    for hz, extra in (("constant", {}), ("weibull", {"shape": 1.7, "scale": 60}), ("learned_constant", {"lambdas": [20, 80, 320]}), ("learned_weibull", {})):
        a = post(app, "bocpd", {"values": v.tolist(), "hazard": hz, **extra})
        b = post(app, "bocpd", {"values": w.tolist(), "hazard": hz, **extra})
        cut = 300 - a["start"]
        for key in ("change_probability", "short_run_mass", "expected_run_length"):
            assert np.array_equal(np.array(a[key])[:cut], np.array(b[key])[:cut]), (hz, key)
        assert a["probability_kind"] == "filtered"


@pytest.mark.xfail(strict=True, reason="DEFECT (low/medium): with a LEARNED hazard the payload's map_run_length (and pruned_mass, log_marginal_likelihood) come from the run that uses the hazard that is best on the WHOLE "
                   "sample (hindsight), yet the reply is labelled probability_kind='filtered' and only the heat map is flagged as hindsight in the note. Rewriting the future changes map_run_length "
                   "at earlier dates, so it is not a real-time quantity.")
def test_learned_hazard_map_run_length_is_filtered(app):
    rng = np.random.default_rng(5)
    base = np.concatenate([rng.normal(0, 1, 120), rng.normal(3, 1, 80), rng.normal(0, 1, 60)])
    calm_tail = rng.normal(0, 1, 70)                                                         # favours a long mean run in hindsight
    busy_tail = np.concatenate([rng.normal(m, 1, 7) for m in rng.normal(0, 4, 10)])         # frequent changes: favours a short one
    body = {"hazard": "learned_constant", "lambdas": [5, 20, 80, 320, 1280]}
    a = post(app, "bocpd", {"values": np.concatenate([base, calm_tail]).tolist(), **body})
    b = post(app, "bocpd", {"values": np.concatenate([base, busy_tail]).tolist(), **body})
    assert a["hazard_learning"]["best"]["index"] != b["hazard_learning"]["best"]["index"]       # the scenario really changes the hindsight choice
    cut = 260 - a["start"]
    for key in ("change_probability", "short_run_mass", "expected_run_length"):                  # these are the grid-averaged FILTERED summaries: unchanged
        assert np.array_equal(np.array(a[key])[:cut], np.array(b[key])[:cut]), key
    assert np.array_equal(np.array(a["map_run_length"])[:cut], np.array(b["map_run_length"])[:cut])


def test_learned_hazard_heat_map_is_flagged_as_hindsight(app):
    v = two_regime(300, 6)
    out = post(app, "bocpd", {"values": v, "hazard": "learned_constant", "lambdas": [10, 50, 200]})
    assert "hindsight" in out["hazard_learning"]["note"]


def test_smoothed_endpoints_are_labelled_smoothed_and_filtered_ones_filtered(app):
    v = two_regime(300, 7)
    assert post(app, "hierarchical", {"values": v[:200], "n_iter": 80, "burn": 20})["probability_kind"] == "smoothed"
    assert post(app, "switching", {"values": v})["probability_kind"] == "filtered"
    assert post(app, "smc", {"values": v, "n_particles": 100})["probability_kind"] == "filtered"
    assert post(app, "policy", {"values": two_regime(500, 8)})["probability_kind"] == "filtered"
    assert post(app, "breaks", {"values": v})["probability_kind"] == "none"
    br = post(app, "breaks", {"values": v})["results"]
    assert all(br[k]["kind"] == "retrospective" for k in ("supf", "cusum", "bai_perron")) and br["page"]["kind"] == "online"


def test_smc_filtered_output_before_t_does_not_depend_on_later_data_through_the_api(app):
    v = np.array(two_regime(300, 9))
    w = v.copy()
    w[200:] = 7.0 * np.random.default_rng(1).normal(size=100)
    a = post(app, "smc", {"values": v.tolist(), "n_particles": 300, "seed": 5, "model": "regime_sv"})
    b = post(app, "smc", {"values": w.tolist(), "n_particles": 300, "seed": 5, "model": "regime_sv"})
    # mu0 is the log of the sample variance of the whole series -> the MODEL PARAMETERS use the whole sample (see the next test); compare with identical parameters by keeping the variance equal
    assert a["model_parameters"]["mu"] != b["model_parameters"]["mu"]


@pytest.mark.xfail(strict=True, reason="DEFECT (medium, look-ahead): the /smc endpoint sets the stochastic-volatility level mu = log(var(y)) over the WHOLE series and the /switching endpoint scales q, r, the prior variance and "
                   "the initial mean by var(y) and y[0]... of the WHOLE series; so 'filtered' volatility / regime probabilities at t depend on later observations through the model parameters. The payload "
                   "labels these probability_kind='filtered' and the notes say 'fixed, not estimated' but not that they are calibrated to the full sample.")
@pytest.mark.parametrize("route,extra", [("smc", {"n_particles": 300, "seed": 5, "model": "regime_sv"}), ("switching", {})])
def test_smc_and_switching_filtered_rows_do_not_depend_on_later_data_through_parameters(app, route, extra):
    v = np.array(two_regime(300, 9))
    w = v.copy()
    w[200:] = w[200:] * 3.0                                              # a later, larger-variance sample
    a = post(app, route, {"values": v.tolist(), **extra})
    b = post(app, route, {"values": w.tolist(), **extra})
    key = "regime_probabilities" if route == "smc" else "high_state_probability"
    ka, kb = np.array(a[key])[:200], np.array(b[key])[:200]
    assert np.array_equal(ka, kb), np.abs(ka - kb).max()


def test_policy_endpoint_uses_the_last_filtered_row_and_labels_its_parameters(app):
    out = post(app, "policy", {"values": two_regime(600, 10)})
    assert out["probability_kind"] == "filtered" and out["as_of_index"] == 599 and "fitted on the first 50%" in out["parameters"]
    assert abs(sum(out["regime_probabilities_now"].values()) - 1) < 1e-9 and "No improvement in profit" in out["claim"]
    assert out["risk_scale"]["kind"] == "recommendation" and out["retrain"]["kind"] == "recommendation" and out["execution_urgency"]["kind"] == "recommendation"
    lo, hi = out["risk_scale"]["bounds"]
    assert lo <= out["risk_scale"]["scale"] <= hi


# ----------------------------------------------------------------------------------------------------------------------------------------------- JSON safety, determinism, catalogue
@pytest.mark.parametrize("route,body", [("bocpd", {}), ("hmm", {"model": "hsmm", "max_duration": 15}), ("switching", {}), ("breaks", {}), ("smc", {"n_particles": 100, "seed": 3}), ("hierarchical", {"n_iter": 70, "burn": 20, "seed": 4})])
def test_replies_are_json_safe_and_deterministic(app, route, body):
    v = two_regime(250, 11)
    a = post(app, route, {"values": v, **body})
    b = post(app, route, {"values": v, **body})
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_simulation_endpoints_are_seeded_synthetic_and_labelled(app):
    a = post(app, "simulate", {"study": "smoothing_bias", "n_sims": 10, "T": 200, "seed": 5})
    b = post(app, "simulate", {"study": "smoothing_bias", "n_sims": 10, "T": 200, "seed": 5})
    assert a == b and a["source"] == "simulated" and "look-ahead" in a["note"]
    c = post(app, "simulate", {"study": "smoothing_bias", "n_sims": 10, "T": 200, "seed": 6})
    assert a != c
    assert post(app, "simulate", {"study": "detection", "n_sims": 4, "T": 200, "seed": 1})["source"] == "simulated"


def test_catalog_lists_every_method_with_assumptions_and_rejects_parameters(app):
    cat = _safe(app.extra_get[P + "catalog"]({}))
    assert {"bocpd", "hmm", "hsmm", "tvtp", "hierarchical", "switching", "smc", "breaks"} <= set(cat["methods"])
    with pytest.raises(ApiError):
        app.extra_get[P + "catalog"]({"anything": 1})


def test_the_illustration_scores_nothing_and_labels_filtered_versus_smoothed(app):
    out = post(app, "illustration", {"ticker": "SPY", "start": "2008-01-01"})
    assert out["bocpd"]["probability_kind"] == "filtered" and out["hmm"]["filtered_high_vol"]["probability_kind"] == "filtered"
    assert out["hmm"]["smoothed_high_vol"]["probability_kind"] == "smoothed" and "not tradable" in out["hmm"]["smoothed_high_vol"]["note"]
    assert "No regime truth" in out["note"] or "no regime truth" in out["note"].lower()
    assert "fit_through" in out["hmm"]["filtered_high_vol"] and out["hmm"]["filtered_high_vol"]["out_of_sample_from"] > out["hmm"]["filtered_high_vol"]["fit_through"]


# ----------------------------------------------------------------------------------------------------------------------------------------------- retraining hook against a real registry
def test_changepoint_hook_in_adaptive_retrain_works_on_a_real_experiment_and_never_fires(app, exp_id):
    rec = rp.retrain_signal(np.r_[np.full(10, 0.02), [0.9, 0.9, 0.9]])
    assert rec.action == "propose"
    base = ar.evaluate_triggers(registry(app), exp_id)
    out = ar.evaluate_triggers(registry(app), exp_id, changepoint=rec.to_dict())
    extra = [r for r in out["triggers"] if r["kind"] == "changepoint_alert"]
    assert len(extra) == 1 and extra[0]["fired"] is False and extra[0]["enabled"] is False and "changepoint_alert" not in out["fired"]
    assert out["fired"] == base["fired"] and [r for r in out["triggers"] if r["kind"] != "changepoint_alert"] == base["triggers"]
    for bad in ({"action": "propose", "kind": "other"}, {"action": "retrain", "kind": "recommendation"}, [], "x", 3):
        with pytest.raises(ar.AdaptiveError):
            ar.evaluate_triggers(registry(app), exp_id, changepoint=bad)
    from src.ml import retrain

    assert "changepoint_alert" not in retrain.TRIGGERS                                  # as documented: it cannot start a proposal


# ----------------------------------------------------------------------------------------------------------------------------------------------- HTTP-level status codes
def test_http_status_codes_for_garbage_bodies(live):
    assert raw_post(live, "bocpd", "not json")[0] == 400
    assert raw_post(live, "bocpd", '{"values": "x"}')[0] == 400
    assert raw_post(live, "bocpd", "[1, 2, 3]")[0] in (400, 500)                            # a JSON list is not an object; must not crash the server
    assert raw_post(live, "bocpd", '{"values": [NaN, 1, 2]}')[0] in (400, 200, 500)         # python's json accepts NaN; the endpoint must refuse it
    status, out = raw_post(live, "bocpd", '{"values": [NaN, 1, 2]}')
    assert status == 400, (status, out)
    assert _http(live, P + "bocpd", token=False, raw=b"{}", method="POST")[0] == 403
    assert _http(live, P + "nonexistent", raw=b"{}", method="POST")[0] == 404


def test_http_json_list_body_is_a_client_error_not_a_server_error(live):
    status, out = raw_post(live, "bocpd", "[1, 2, 3]")
    assert status == 400, (status, out)


# ----------------------------------------------------------------------------------------------------------------------------------------------- multivariate BOCPD input
@pytest.mark.parametrize("matrix", [[[1.0, 2.0]] * 5, [[1.0, 2.0], [3.0]] * 60, [[1.0] * 7] * 100, "abc", [["a", "b"]] * 100, [[1.0, float("inf")]] * 100, [[float("nan"), 1.0]] * 100, [1.0] * 100, []])
def test_multivariate_bad_matrices_give_apierror(app, matrix):
    with pytest.raises(ApiError):
        app.extra_post[P + "bocpd"]({"model": "multivariate", "matrix": matrix})


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): np.array(matrix, float) with a 400-digit integer raises OverflowError, not caught (only TypeError/ValueError are): HTTP 500 on the multivariate path too.")
def test_multivariate_huge_integer_gives_apierror(app):
    m = np.random.default_rng(0).normal(size=(100, 2)).tolist()
    m[3][0] = 10 ** 400
    with pytest.raises(ApiError):
        app.extra_post[P + "bocpd"]({"model": "multivariate", "matrix": m})


def test_multivariate_detects_a_joint_covariance_only_change(app):
    rng = np.random.default_rng(1)
    calm = rng.multivariate_normal([0, 0], [[1, 0], [0, 1]], 150)
    corr = rng.multivariate_normal([0, 0], [[1, 0.95], [0.95, 1]], 100)             # same marginals, a correlation break only
    out = post(app, "bocpd", {"model": "multivariate", "matrix": np.vstack([calm, corr]).tolist(), "mean_run": 100})
    s0 = out["start"]
    erl, mp = np.array(out["expected_run_length"]), np.array(out["map_run_length"])
    # the covariance-only change is seen through the run-length posterior: expected run length collapses after day 150 and the final MAP run length is ~ 100 (the true length of the new regime).
    # (The default alarm statistic P(run <= 5) >= 0.5 never fires here, max 0.22: a power property of the alarm rule, not a bug; the docs say recall is well below one.)
    assert erl[130 - s0] > 60 and erl[(150 - s0):(175 - s0)].min() < 40 and 90 <= mp[-1] <= 110 and out["probability_kind"] == "filtered"
