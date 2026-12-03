"""Adversarial verification of ``/api/microstructure/*`` (independent verifier): garbage input must be an ``ApiError`` (HTTP 400), never another exception (HTTP 500); strict typing of booleans;
caps enforced BEFORE any heavy work; provenance labels; JSON safety; job semantics; and the API's reported 'truth' against the closed form. Real defects are pinned as strict xfails with the reason."""

from __future__ import annotations

import json
import math
import time
import warnings

import numpy as np
import pytest

from src.microstructure import hawkes as hk
from src.microstructure import hawkes_sim as hs
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

warnings.filterwarnings("ignore")
P = "/api/microstructure/"
HAWKES = {"model": "hawkes", "D": 2, "mu": [0.5, 0.4], "alpha": [[0.4, 0.15], [0.05, 0.3]], "beta": 6.0, "T": 100.0, "seed": 3}
EV = {"times": list(np.linspace(0.1, 9.9, 20)), "types": [0, 1] * 10, "T": 10.0}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hawkes_api_verify")
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


def refused(app, name, body, text=None):
    """The route must raise ApiError (the server turns it into a 400); any other exception type would be an HTTP 500."""
    with pytest.raises(ApiError, match=text) if text else pytest.raises(ApiError):
        app.extra_post[P + name](body)


def job(app, name, body, timeout=240.0):
    r = app.extra_post[P + name](body)
    assert set(r) == {"job"}
    j = wait(app, r, timeout)
    return j


# ============================================================================================================================================== things that hold
@pytest.mark.parametrize("route", ["simulate", "fit", "diagnostics", "forecast"])
def test_unknown_keys_and_wrong_source_are_refused(app, route):
    refused(app, route, {"scenario": HAWKES, "bogus": 1})
    refused(app, route, {"source": "bloomberg", "scenario": HAWKES})
    refused(app, route, {"source": ["simulated"]})


def test_there_is_no_hidden_event_data_user_file_requires_an_events_object(app):
    refused(app, "fit", {"source": "user_file"}, "events must be an object")
    refused(app, "fit", {"source": "user_file", "events": []})
    refused(app, "fit", {"source": "user_file", "events": {"times": [1.0] * 9, "types": [0] * 9}}, "between 10 and")


@pytest.mark.parametrize("bad", [{"times": "abc", "types": "abc"}, {"times": [None] * 12, "types": [0] * 12, "T": 20.0}, {"times": [[1, 2]] * 12, "types": [0] * 12},
                                 {"times": list(range(12)), "types": [0] * 12, "T": -3}, {"times": list(range(12)), "types": [0] * 12, "T": "abc"},
                                 {"times": [-1.0] + list(range(1, 12)), "types": [0] * 12, "T": 50.0}, {"times": list(range(12)), "types": [-1] * 12, "T": 50.0},
                                 {"times": list(range(12)), "types": [0] * 11 + [9], "T": 50.0}, {"times": list(range(12)), "types": [0] * 12, "T": 50.0, "marks": [-1.0] * 12},
                                 {"times": list(range(12)), "types": [0] * 12, "T": 50.0, "marks": ["a"] * 12}, {"times": list(range(12)), "types": [0] * 12, "T": 5.0},
                                 {"times": list(range(12)), "types": [0] * 12, "T": 50.0, "names": ["a", "b"]}, {"times": list(range(12)), "types": [float("nan")] * 12, "T": 50.0}])
def test_malformed_user_events_are_refused_with_apierror(app, bad):
    refused(app, "fit", {"source": "user_file", "events": bad})


def test_size_caps_are_enforced_before_fitting(app):
    t0 = time.time()
    refused(app, "fit", {"source": "user_file", "events": {"times": np.linspace(0, 99, 6200).tolist(), "types": [0] * 6200, "T": 100.0}}, "at most")
    refused(app, "fit", {"source": "user_file", "events": {"times": np.linspace(0, 99, 2600).tolist(), "types": [0] * 2600, "T": 100.0}, "kernel": "power"}, "at most")
    refused(app, "fit", {"source": "user_file", "events": {"times": np.linspace(0, 99, 20001).tolist(), "types": [0] * 20001, "T": 100.0}})
    refused(app, "fit", {"source": "user_file", "events": {"times": np.linspace(0, 99, 40).tolist(), "types": list(range(7)) * 5 + [0] * 5, "T": 100.0}}, "event types")
    refused(app, "simulate", {"scenario": {**HAWKES, "mu": [50.0, 50.0], "T": 1000.0}}, "events")
    refused(app, "simulate", {"scenario": {**HAWKES, "alpha": [[0.9, 0.2], [0.2, 0.9]]}}, "branching ratio")
    assert time.time() - t0 < 10.0


def test_provenance_envelope_labels_simulated_and_user_file_and_is_json_safe(app):
    sim = post(app, "simulate", {"scenario": HAWKES})
    assert sim["event_source"] == "simulated" and sim["source"] == "simulated"
    fit = post(app, "fit", {"source": "user_file", "events": EV})
    assert fit["event_source"] == "user_file" and fit["source"] == "user_file"
    json.dumps(fit, allow_nan=False)


def test_fit_through_the_api_equals_the_library_fit_of_the_same_simulation(app):
    out = post(app, "fit", {"scenario": HAWKES, "tie": "shared", "std_errors": False, "n_starts": 2})
    p = hk.HawkesParams.simple(HAWKES["mu"], HAWKES["alpha"], HAWKES["beta"])
    ev = hs.simulate_cluster(p, 100.0, seed=3, max_events=12000, names=["type0", "type1"])
    f = hk.fit_mle(ev, "exp", kernel_tie="shared", n_starts=2, max_branching=0.99)
    assert out["loglik"] == pytest.approx(f.loglik, rel=1e-9)
    assert np.allclose(np.array(out["params"]["alpha"]), f.params.alpha)


def test_studies_endpoint_serves_the_stored_report_unmodified(app):
    from pathlib import Path

    out = _safe(app.extra_get[P + "studies"]({}))
    stored = json.loads((Path(__file__).resolve().parents[1] / "reports" / "microstructure_hawkes_studies.json").read_text())
    assert out["available"] is True and out["label"] == "simulated, precomputed"
    assert out["studies"]["spurious_no_excitation"] == stored["studies"]["spurious_no_excitation"]


# ============================================================================================================================================== jobs
def test_jobs_return_a_job_id_finish_and_are_labelled_simulated(app):
    j = job(app, "recovery", {"horizons": [30], "n_rep": 3, "seed": 1})
    assert j["status"] == "done", j["error"]
    res = _safe(j["result"])
    assert res["event_source"] == "simulated" and res["rows"][0]["n_rep"] >= 1
    j2 = job(app, "cancellation", {"T": 50.0, "seed": 1})
    assert j2["status"] == "done", j2["error"]
    assert _safe(j2["result"])["event_source"] == "simulated"


def test_a_job_with_invalid_numbers_is_refused_synchronously_not_queued(app):
    for name, body in (("spurious", {"n_rep": 0}), ("recovery", {"n_rep": 1000}), ("market_making", {"n_paths": 5}), ("execution", {"n_paths": 3}), ("lob", {"n_events": 10}), ("cancellation", {"T": 1.0}),
                       ("network", {"kind": "x"}), ("network", {"n_assets": 99})):
        refused(app, name, body)


def test_job_results_are_deterministic_for_a_fixed_seed(app):
    a = job(app, "recovery", {"horizons": [30], "n_rep": 3, "seed": 5})["result"]
    b = job(app, "recovery", {"horizons": [30], "n_rep": 3, "seed": 5})["result"]
    assert a["rows"] == b["rows"]


# ============================================================================================================================================== DEFECTS (strict xfail)
def _defect(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


@_defect("API-1: marks shorter than times -> IndexError from EventData.from_stream is not caught in MicrostructureApi._events (HTTP 500)")
def test_marks_of_the_wrong_length_are_an_apierror(app):
    refused(app, "fit", {"source": "user_file", "events": {**EV, "marks": [1.0, 2.0]}})


@_defect("API-2: a non-finite event type (JSON Infinity) -> OverflowError in int(ty.max()) (HTTP 500); NaN is handled")
def test_infinite_event_type_is_an_apierror(app):
    refused(app, "fit", {"source": "user_file", "events": {**EV, "types": [float("inf")] + [0] * 19}})


@_defect("API-3: max_branching is converted with float() outside the validation: a string or list -> ValueError/TypeError (HTTP 500) on fit, diagnostics and forecast")
@pytest.mark.parametrize("route", ["fit", "diagnostics"])
@pytest.mark.parametrize("bad", ["abc", [0.9]])
def test_garbage_max_branching_is_an_apierror(app, route, bad):
    refused(app, route, {"scenario": HAWKES, "max_branching": bad})


@_defect("API-4: path_range is parsed with float(r[0]) after the (expensive) fit: a string, number or non-numeric pair -> ValueError/TypeError (HTTP 500)")
@pytest.mark.parametrize("bad", ["ab", 5, [0, "x"]])
def test_garbage_path_range_is_an_apierror(app, bad):
    refused(app, "simulate", {"scenario": HAWKES, "path_range": bad})


@_defect("API-5: the Cox scenarios simulate BEFORE the event cap is checked: mu = 1e9 asks numpy for 563 GiB (MemoryError, HTTP 500, and a memory spike a smaller value would turn into an OOM kill); the Hawkes branch checks the theory count first")
def test_cox_scenario_cap_is_checked_before_simulating(app):
    refused(app, "simulate", {"scenario": {"model": "cox_loggaussian", "D": 2, "T": 100.0, "mu": [1e9, 1e9]}})


@_defect("API-6: cox_shotnoise with extreme loadings -> numpy 'lam value too large' ValueError (HTTP 500)")
def test_extreme_shotnoise_loadings_are_an_apierror(app):
    refused(app, "simulate", {"scenario": {"model": "cox_shotnoise", "D": 2, "T": 100.0, "loadings": [1e3, 1e3]}})


@_defect("API-7: booleans are read with bool(): the JSON/string value 'false' is truthy, so std_errors='false' still computes standard errors (the sequential API's _bool refuses non-booleans)")
def test_string_false_is_not_read_as_true(app):
    out = post(app, "fit", {"scenario": HAWKES, "std_errors": "false"})
    assert out["standard_errors"] in (None, {}) or out["standard_errors"].get("available") is not True


@_defect("API-7b: use_factor / marked given as the string 'false' are treated as true (the refusal that follows names the wrong cause)")
def test_string_false_for_use_factor_is_not_a_request_for_a_factor(app):
    out = post(app, "fit", {"scenario": HAWKES, "use_factor": "false", "std_errors": False})
    assert out["options"]["factor"] is False


@_defect("API-8: for a marked scenario (gamma != 0, unit-mean log-normal marks, mark_ref = 1) the reported branching ratio, 'true_phi' and theory mean intensity ignore E[w] = exp(gamma (gamma-1) sigma^2 / 2): "
         "reported 0.6 / 1.25 events per unit time for a process whose true branching ratio is 0.763 and mean intensity 2.107; the simulation itself is right")
def test_marked_scenario_truth_reports_the_mark_weighted_branching_ratio(app):
    sc = {"model": "hawkes", "D": 1, "mu": [0.5], "alpha": [[0.6]], "beta": 6.0, "T": 200.0, "seed": 3, "gamma": 1.5, "mark_sigma": 0.8}
    out = post(app, "simulate", {"scenario": sc})
    ew = math.exp(1.5 * 0.5 * 0.64 / 2.0)
    assert out["info"]["branching_ratio"] == pytest.approx(0.6 * ew, rel=1e-6)
    assert out["info"]["theory_mean_intensity"][0] == pytest.approx(0.5 / (1 - 0.6 * ew), rel=1e-6)


@_defect("API-9: the stability guard (>= 0.98) for a marked scenario ignores E[w]: a process with true mark-weighted branching ratio 1.2 passes the guard and is simulated until the event budget is exhausted")
def test_marked_supercritical_scenario_is_refused_by_the_stability_guard_not_by_the_event_budget(app):
    sc = {"model": "hawkes", "D": 1, "mu": [0.5], "alpha": [[0.9]], "beta": 6.0, "T": 100.0, "seed": 3, "gamma": 2.5, "mark_sigma": 0.8}
    with pytest.raises(ApiError, match="branching ratio"):
        app.extra_post[P + "simulate"]({"scenario": sc})


@_defect("API-10: 'tie' is in the whitelist of /spurious but is never passed on: an invalid value is accepted and has no effect (a control that does nothing)")
def test_spurious_rejects_an_invalid_tie_value(app):
    refused(app, "spurious", {"D": 2, "T": 100.0, "n_rep": 1, "tie": "bogus"})


@_defect("API-11: settings that belong to other routes are accepted and silently ignored by the shared fit-options parser (e.g. horizon, split, quantile on /fit)")
def test_fit_refuses_settings_of_other_routes(app):
    refused(app, "fit", {"scenario": HAWKES, "horizon": 3.0, "split": 0.5, "quantile": 0.9})


@_defect("API-12: fractional counts are truncated silently (D = 1.5 -> 1, seed = 1.5 -> 1, n_assets = 3.5 -> 3) and numeric strings / booleans are accepted by the shared _num helper")
@pytest.mark.parametrize("field,val", [("seed", 1.5), ("D", "2"), ("T", "100")])
def test_integer_and_number_fields_are_strictly_typed(app, field, val):
    refused(app, "simulate", {"scenario": {**HAWKES, field: val}})


@_defect("API-13: the tracker claims API and UI layers 'yes' for state-dependent Hawkes, but no route, scenario setting or UI control can supply a state (piecewise-constant z(t)): only the library (hawkes.fit_mle with Covariates.state) and a catalogue entry exist")
def test_the_api_can_simulate_or_fit_a_state_dependent_model(app):
    import inspect

    from src.webapp import microstructure_api as m

    src = inspect.getsource(m.MicrostructureApi._scenario) + inspect.getsource(m.MicrostructureApi._fit_opts)
    accepted = [k for k in ("state", "states", "state_edges", "regime") if f'"{k}"' in src]
    assert accepted, "no state-related setting is accepted by the scenario or fit parsers"
