"""Wave-two API verification (13 new methods): strict validation and no HTTP-500 paths, provenance labels, request-time budgets at the maxima of the numeric ranges and with series at their maximum length, honest
documentation status (multivariate EVT is bivariate only; mean-field games / control and strategic execution stay Not started), and the catalogue entries that carry the stated caveats."""

from __future__ import annotations

import csv
import json
import signal
import time
from pathlib import Path

import numpy as np
import pytest

from src.mathlib import catalog
from src.webapp.api import ApiError
from src.webapp.mathlib_api import MathlibApi

NEW = ["bayes.particle_filter", "bayes.smc", "bayes.vi", "bayes.ppc", "optimisation.diffqp", "optimisation.adjoint", "optimisation.riemannian", "optimisation.spd", "extremes.tail_dependence",
       "extremes.pickands", "extremes.conditional", "causal.forest", "calculus.neural_sde"]
API = MathlibApi(None)
POST = API.post_routes()
GARBAGE = [None, "x", "", [], {}, 1, 0, -1, 2.5, True, False, float("nan"), float("inf"), 1e308, 10 ** 30, "NaN", [1, 2, 3], {"a": 1}, [None], [[1, 2], [3]], [float("nan")], "\x00"]


def call(key, params):
    spec = catalog.METHODS[key]
    return POST[f"/api/mathlib/{spec['area']}"]({"method": spec["id"], "params": params})


def test_all_thirteen_new_methods_are_registered_with_requirements_assumptions_and_references():
    for key in NEW:
        spec = catalog.METHODS[key]
        assert spec["requirement"].startswith("S17.") and spec["assumptions"] and spec["references"] and spec["params"], key
    assert {"bayes", "extremes"} <= {s["area"] for s in catalog.METHODS.values()}
    assert len(catalog.METHODS) >= 51


@pytest.fixture()
def stubbed(monkeypatch):
    for key in NEW:
        monkeypatch.setitem(catalog.METHODS[key], "fn", lambda p: {"summary": [], "tables": [], "charts": [], "checks": []})


def test_garbage_for_every_parameter_of_every_new_method_is_a_client_error_or_accepted_never_a_crash(stubbed):
    crashes = []
    for key in NEW:
        spec = catalog.METHODS[key]
        for p in spec["params"]:
            for g in GARBAGE:
                try:
                    json.dumps(call(key, {p["key"]: g}), allow_nan=False)
                except ApiError:
                    pass
                except Exception as error:                                                                         # noqa: BLE001
                    crashes.append((key, p["key"], type(error).__name__))
    assert not crashes, crashes[:5]
    for key in NEW:
        spec = catalog.METHODS[key]
        for p in spec["params"]:
            if p["type"] in ("number", "int"):
                for bad in (True, [1], {"a": 1}, "abc", p["max"] * 2 + 1, p["min"] - abs(p["min"]) - 1):
                    with pytest.raises(ApiError):
                        call(key, {p["key"]: bad})
            elif p["type"] == "select":
                for bad in ([], {}, 1, True, "nope"):
                    with pytest.raises(ApiError):
                        call(key, {p["key"]: bad})
        with pytest.raises(ApiError):
            call(key, {"unknown_setting": 1})


def test_series_inputs_are_checked_for_finiteness_length_and_pairing():
    with pytest.raises(ApiError):
        call("extremes.tail_dependence", {"x": [1.0, float("nan")] * 200, "y": [1.0] * 400})
    with pytest.raises(ApiError):
        call("extremes.tail_dependence", {"x": list(np.arange(500.0)), "y": list(np.arange(400.0))})
    with pytest.raises(ApiError):
        call("bayes.ppc", {"x": "1,2,3"})


def test_degenerate_typed_data_never_cause_an_unhandled_exception():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(3000).tolist()
    xx = rng.uniform(-1, 1, 500).tolist()
    cases = [("bayes.ppc", {"x": [1.0] * 60}), ("bayes.ppc", {"x": [0.0] * 60}), ("bayes.ppc", {"x": [1.0, 2.0] * 30}), ("bayes.particle_filter", {"x": [1.0] * 60}), ("bayes.particle_filter", {"x": (1e8 * rng.standard_normal(100)).tolist()}),
             ("extremes.tail_dependence", {"x": [1.0] * 2000, "y": x[:2000]}), ("extremes.tail_dependence", {"x": x, "y": x}), ("extremes.tail_dependence", {"x": x, "y": [-v for v in x]}),
             ("extremes.pickands", {"x": [1.0] * 1000, "y": x[:1000]}), ("extremes.pickands", {"x": x[:1000], "y": x[:1000]}), ("extremes.conditional", {"x": x, "y": x}), ("extremes.conditional", {"x": [1.0] * 3000, "y": x}),
             ("extremes.conditional", {"x": x, "y": [round(v) for v in x]}), ("causal.forest", {"x": xx, "y": rng.standard_normal(500).tolist(), "z": [1] * 500}), ("causal.forest", {"x": [0.0] * 500, "y": rng.standard_normal(500).tolist(), "z": [0, 1] * 250}),
             ("causal.forest", {"x": xx, "y": [5.0] * 500, "z": [0, 1] * 250}), ("causal.forest", {"x": xx, "y": rng.standard_normal(500).tolist(), "z": [0] * 499 + [1]}), ("calculus.neural_sde", {"x": [1.0] * 300, "epochs": 50}),
             ("calculus.neural_sde", {"x": (1e6 * rng.standard_normal(300)).tolist(), "epochs": 50}), ("optimisation.riemannian", {"dim": 12, "scale": 1000.0, "n_obs": 30}), ("optimisation.riemannian", {"dim": 12, "scale": 0.01, "n_obs": 30}),
             ("optimisation.adjoint", {"S0": 10.0, "K": 500.0}), ("optimisation.adjoint", {"S0": 500.0, "K": 10.0, "sigma": 1.0, "T": 5.0}), ("bayes.smc", {"dim": 4, "n": 400, "rho": 0.95, "N": 100, "ess_frac": 0.2, "n_mh": 1}),
             ("bayes.vi", {"dim": 4, "rho": 0.95, "n_iter": 200, "n": 20})]
    for key, params in cases:
        try:
            json.dumps(call(key, params), allow_nan=False)
        except ApiError:
            pass


def test_provenance_labels_generated_data_simulated_and_typed_series_user_file_with_no_known_answer_for_typed_data():
    for key in NEW:
        if key == "calculus.neural_sde":
            continue
        out = call(key, {})
        assert out["source"] == "simulated" and out["sources"] == {"mathlib": "simulated"} and out["summary"], key
        assert any("Mathematical demonstration" in n for n in out["notes"])
    rng = np.random.default_rng(1)
    typed = call("bayes.ppc", {"x": rng.standard_normal(100).tolist()})
    assert typed["source"] == "user_file" and typed["sources"] == {"mathlib": "user_file"}
    u = np.random.default_rng(2).standard_normal((3000, 2)).tolist()
    td = call("extremes.tail_dependence", {"x": [a for a, _ in u], "y": [b for _, b in u]})
    assert td["source"] == "user_file" and not any("closed form" in c["name"].lower() for c in td["checks"])


class _Timeout(Exception):
    pass


def _timed(key, params, budget=40):
    def h(*_):
        raise _Timeout()
    signal.signal(signal.SIGALRM, h)
    signal.alarm(budget)
    t0 = time.time()
    try:
        call(key, params)
        status = "ok"
    except ApiError as error:
        status = f"ApiError {str(error)[:50]}"
    finally:
        signal.alarm(0)
    return time.time() - t0, status


@pytest.mark.parametrize("key", NEW)
def test_new_methods_answer_within_the_budget_at_the_maxima_of_their_numeric_ranges(key):
    spec = catalog.METHODS[key]
    elapsed, status = _timed(key, {p["key"]: p["max"] for p in spec["params"] if p["type"] in ("number", "int") and p["key"] != "seed"})
    print(f"CAPTIME2 {key} {elapsed:.1f}s {status}")
    assert elapsed < 40, (key, elapsed)


def test_neural_sde_defaults_and_the_largest_accepted_requests_stay_within_about_twenty_seconds_and_the_overlimit_request_is_refused():
    t_default, s1 = _timed("calculus.neural_sde", {})
    t_big, s2 = _timed("calculus.neural_sde", {"paths": 20, "steps": 4000, "epochs": 100, "hidden": 24})
    print(f"CAPTIME2 neural_sde default {t_default:.1f}s big {t_big:.1f}s")
    assert s1 == "ok" and s2 == "ok" and t_default < 30 and t_big < 40
    with pytest.raises(ApiError, match="8 million"):
        call("calculus.neural_sde", {"paths": 20, "steps": 4000, "epochs": 500})


@pytest.mark.parametrize("key", [k for k in NEW if any(p["type"] == "series" for p in catalog.METHODS[k]["params"])])
def test_new_series_methods_answer_within_the_budget_with_series_at_their_maximum_length(key):
    spec = catalog.METHODS[key]
    r = np.random.default_rng(0)
    params = {p["key"]: r.standard_normal(p["max_len"]).tolist() for p in spec["params"] if p["type"] == "series"}
    if key == "causal.forest":
        params["z"] = (r.random(len(params["x"])) < 0.5).astype(int).tolist()
    elapsed, status = _timed(key, params)
    print(f"CAPTIME2-SERIES {key} {elapsed:.1f}s {status}")
    assert elapsed < 40, (key, elapsed)


# ---------------------------------------------------------------------------------------------------------------------------------------------- documentation honesty
def _rows():
    path = Path(__file__).resolve().parents[1] / "tracking" / "requirements.csv"
    return {r["id"]: r for r in csv.DictReader(open(path))}


def test_requirement_rows_do_not_overclaim_multivariate_evt_is_in_progress_and_the_game_rows_are_not_started():
    rows = _rows()
    assert rows["S17.8.01"]["status"] in ("In progress", "Not started") and "ivariate only" in rows["S17.8.01"]["limitations"]
    for rid in ("S17.7.06", "S17.7.07", "S17.7.08"):
        assert rows[rid]["status"] == "Not started", rid
    for key in ("extremes.pickands",):
        text = " ".join(catalog.METHODS[key]["assumptions"]).lower()
        assert "extreme-value copula" in text or "extreme value copula" in text
    doc = (Path(__file__).resolve().parents[1] / "docs" / "mathematical_research_library.md").read_text()
    assert "multivariate (d > 2) extreme value theory" in doc and "Mean-field games, mean-field control and strategic execution" in doc
    assert not [k for k in catalog.METHODS if "mean_field" in k or "mfg" in k or "strategic" in k]               # nothing is offered under those names
