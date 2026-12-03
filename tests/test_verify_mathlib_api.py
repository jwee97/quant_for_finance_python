"""Independent verification (adversarial) of src/webapp/mathlib_api.py and the registry's parameter validation: garbage bodies and parameters must end in a rejection (ApiError -> HTTP 400), never an unhandled
exception (HTTP 500); provenance labels must match where the numbers came from; requests must be capped; and defects found by fuzzing are pinned with strict xfail.

The compute functions are replaced by a stub in the validation sweeps so that only validation is exercised (and the sweep is fast); the pinned defects call the real functions."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.mathlib import catalog
from src.webapp.api import ApiError
from src.webapp.mathlib_api import MathlibApi

API = MathlibApi(None)
POST = API.post_routes()
GARBAGE = [None, "x", "", [], {}, 1, 0, -1, 2.5, True, False, float("nan"), float("inf"), 1e308, 10 ** 30, "NaN", "1e999", [1, 2, 3], {"a": 1}, [None], [[1, 2], [3]], [float("nan")], "\x00"]


def call(area, body):
    return POST[f"/api/mathlib/{area}"](body)


@pytest.fixture()
def stubbed(monkeypatch):
    for spec in catalog.METHODS.values():
        monkeypatch.setitem(spec, "fn", lambda p: {"summary": [], "tables": [], "charts": [], "checks": []})


def test_every_parameter_of_every_method_survives_garbage_values_with_a_value_error_or_acceptance_never_a_crash_except_for_pinned_defects(stubbed):
    crashes = []
    for key, spec in catalog.METHODS.items():
        for p in spec["params"]:
            for g in GARBAGE:
                try:
                    out = call(spec["area"], {"method": spec["id"], "params": {p["key"]: g}})
                    json.dumps(out, allow_nan=False)
                except ApiError:
                    pass
                except Exception as error:                                              # noqa: BLE001
                    crashes.append((key, p["key"], p["type"], type(error).__name__))
    kinds = {(t, e) for _, _, t, e in crashes}
    assert kinds <= {("select", "TypeError")}, kinds                                    # the only crash class found is the one pinned below


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): a list or object given for a 'select' parameter makes validate() raise TypeError (unhashable type in `v not in {...}`), i.e. HTTP 500 instead of 400; "
                   "reproduced for every select parameter of every method (e.g. POST /api/mathlib/infotheory {'method': 'mi', 'params': {'system': []}}).")
def test_a_list_or_object_for_a_select_parameter_is_rejected_with_a_client_error(stubbed):
    for bad in ([], {}, [1, 2], {"a": 1}):
        with pytest.raises(ApiError):
            call("infotheory", {"method": "mi", "params": {"system": bad}})


def test_body_level_garbage_is_rejected_cleanly(stubbed):
    for area in {s["area"] for s in catalog.METHODS.values()}:
        for body in (None, {}, {"method": None}, {"method": ["a"]}, {"method": {"a": 1}}, {"method": 1}, {"method": "x" * 100_000}, {"method": "mi", "params": None}, {"method": "mi", "params": []},
                     {"method": "mi", "params": "x"}, {"params": {}}, {"method": "mi", "extra": 1}, {"method": "mi", "params": {"unknown": 1}}):
            with pytest.raises(ApiError):
                call(area, body)


def test_numbers_are_range_checked_and_integers_must_be_whole(stubbed):
    spec = catalog.METHODS["infotheory.mi"]
    n = next(p for p in spec["params"] if p["key"] == "n")
    for bad in (n["min"] - 1, n["max"] + 1, n["min"] + 0.5):
        with pytest.raises(ApiError):
            call("infotheory", {"method": "mi", "params": {"n": bad}})
    for ok in (n["min"], n["max"]):
        assert call("infotheory", {"method": "mi", "params": {"n": ok}})["params"]["n"] == ok
    with pytest.raises(ApiError):
        call("infotheory", {"method": "mi", "params": {"system": "no-such-system"}})


def test_series_must_be_lists_of_finite_numbers_within_the_cap(stubbed):
    with pytest.raises(ApiError):
        call("infotheory", {"method": "mi", "params": {"x": [1.0, float("nan")]}})
    with pytest.raises(ApiError):
        call("infotheory", {"method": "mi", "params": {"x": [1.0, float("inf")]}})
    with pytest.raises(ApiError):
        call("infotheory", {"method": "mi", "params": {"x": "1,2,3"}})
    with pytest.raises(ApiError):
        call("infotheory", {"method": "mi", "params": {"x": list(range(100_000))}})
    with pytest.raises(ApiError):
        call("infotheory", {"method": "mi", "params": {"x": [[1, 2], [3, 4]]}})


def test_notes_and_provenance_are_present_and_the_catalogue_rejects_settings():
    cat = API.catalog({})
    assert cat["notes"] and "not" in cat["notes"][0].lower()
    with pytest.raises(ApiError):
        API.catalog({"x": "1"})
    json.dumps(cat, allow_nan=False)


# ---------------------------------------------------------------------------------------------------------------------------------------------- provenance honesty
def test_generated_data_are_labelled_simulated_and_typed_series_user_file_in_every_series_method():
    r = np.random.default_rng(0)
    x, y = r.standard_normal(80).tolist(), r.standard_normal(80).tolist()
    out = call("infotheory", {"method": "mi", "params": {"n_perm": 19}})
    assert out["source"] == "simulated" and out["sources"] == {"mathlib": "simulated"}
    out = call("infotheory", {"method": "mi", "params": {"x": x, "y": y, "n_perm": 19}})
    assert out["source"] == "user_file" and out["sources"] == {"mathlib": "user_file"} and "exact value" not in json.dumps(out["summary"]).lower()          # no 'known answer' is shown for typed data
    out = call("dynamics", {"method": "mmd", "params": {"x": x, "y": y, "n_perm": 19}})
    assert out["source"] == "user_file" and not out["checks"]
    out = call("transport", {"method": "wasserstein", "params": {"x": x, "y": y}})
    assert out["source"] == "user_file"
    with pytest.raises(ApiError):
        call("infotheory", {"method": "mi", "params": {"x": x}})                              # half-supplied data are refused rather than completed with simulated data


# ---------------------------------------------------------------------------------------------------------------------------------------------- pinned defects found by fuzzing the real functions
@pytest.mark.xfail(strict=True, raises=ZeroDivisionError, reason="DEFECT (medium): calculus.girsanov crashes (ZeroDivisionError -> HTTP 500) for in-range inputs for which the drift-shifted estimate has zero standard error, "
                   "e.g. S0 = 1 (the minimum) with the default strike 100, or K = 2000: every simulated payoff is zero, se = 0, and the check divides by it.")
def test_girsanov_with_a_deep_out_of_the_money_call_inside_the_documented_ranges_is_answered_not_crashed():
    call("calculus", {"method": "girsanov", "params": {"S0": 1.0}})


@pytest.mark.xfail(strict=True, raises=ZeroDivisionError, reason="DEFECT (medium): calculus.feynman_kac with lam = 0 (the minimum of its range) crashes (ZeroDivisionError -> HTTP 500): exp(-0 * integral) is constant, "
                   "the Monte Carlo standard error is 0 and the check divides by it.")
def test_feynman_kac_with_zero_discount_intensity_is_answered_not_crashed():
    call("calculus", {"method": "feynman_kac", "params": {"lam": 0.0}})


@pytest.mark.xfail(strict=True, raises=IndexError, reason="DEFECT (medium): survival.competing with typed cause codes that contain no event (all zero, negative or fractional codes, which are truncated to 0) raises IndexError "
                   "(HTTP 500) instead of a validation message; cause codes are also not required to be whole non-negative numbers.")
def test_competing_risks_with_no_event_in_the_typed_data_is_rejected_with_a_client_error():
    t = np.random.default_rng(0).exponential(1, 40).tolist()
    for codes in ([0] * 40, [-1] * 40, [0.5] * 40):
        with pytest.raises(ApiError):
            call("survival", {"method": "competing", "params": {"x": t, "y": codes}})


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): survival.hazard accepts typed event flags that are not 0/1: flags of 2 or 0.5 are used as case weights by the Cox fit but ignored by Kaplan-Meier, 'Events' is reported as "
                   "the sum of the flags (76 for 38 events), and the Cox standard errors change. The flags must be refused unless they are 0 or 1.")
def test_typed_event_flags_other_than_zero_and_one_are_rejected():
    r = np.random.default_rng(0)
    t, z = r.exponential(1, 60).tolist(), r.standard_normal(60).tolist()
    ev = (r.random(60) < 0.7).astype(float)
    with pytest.raises(ApiError):
        call("survival", {"method": "hazard", "params": {"x": t, "y": (2 * ev).tolist(), "z": z}})


def test_cox_with_typed_data_of_perfect_separation_returns_without_crashing_but_the_estimates_are_missing():
    r = np.random.default_rng(0)
    t = np.sort(r.exponential(1, 60)).tolist()
    z = np.sort(r.standard_normal(60)).tolist()
    ev = (r.random(60) < 0.7).astype(float).tolist()
    out = call("survival", {"method": "hazard", "params": {"x": t, "y": ev, "z": z}})
    row = out["tables"][0]["rows"][0]
    assert row[1] is None                                                                  # a null coefficient with no explanation on the page: documented here as a usability limitation (not asserted to be a defect)


# ---------------------------------------------------------------------------------------------------------------------------------------------- request-time caps
@pytest.mark.parametrize("area,method,params", [("infotheory", "te", {"n": 3000, "k": 4, "l": 4, "lag": 10, "n_surrogates": 199, "method": "ksg"}),
                                                ("infotheory", "dependence", {"n": 1000, "n_perm": 299})])
@pytest.mark.xfail(strict=True, reason="DEFECT (medium): the documented contract is that a request answers in seconds (anything longer must be a job), but requests inside the allowed ranges run for more than 60 s "
                   "(measured: infotheory.te at its maxima > 60 s, infotheory.dependence at its maxima > 60 s; infotheory.mi 29 s and dynamics.mmd 28 s). The test uses a 20 s budget and a thread so the suite stays fast.")
def test_a_request_inside_the_documented_ranges_answers_within_a_bounded_time(area, method, params):
    import subprocess
    import sys
    from pathlib import Path
    code = ("import json,sys; from src.webapp.mathlib_api import MathlibApi; from src.webapp.api import ApiError\n"
            "try:\n    MathlibApi(None).post_routes()['/api/mathlib/%s'](%r)\nexcept ApiError: pass\n" % (area, {"method": method, "params": params}))
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], timeout=20, check=True, env={**__import__("os").environ, "OMP_NUM_THREADS": "1"})   # TimeoutExpired = failure; the child is killed
