"""The /api/inference routes: strict bodies (unknown keys, booleans, NaN, caps), the numbers agree with the Python API, provenance and evidence labels, backend validation."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.validation import dm_tests as dm
from src.webapp.api import ApiError
from tests.test_data_health import app  # noqa: F401

RNG = np.random.default_rng(1)
A = (RNG.standard_normal(60) ** 2).tolist()
B = (RNG.standard_normal(60) ** 2).tolist()


def post(app, path, body):  # noqa: F811
    return app.extra_post[f"/api/inference/{path}"](body)


def test_routes_are_mounted(app):  # noqa: F811
    for g in ("registry", "simulations"):
        assert f"/api/inference/{g}" in app.extra_get
    for p in ("forecast_comparison", "mcs", "interval", "multiple_testing", "leakage_demo"):
        assert f"/api/inference/{p}" in app.extra_post


def test_forecast_comparison_matches_the_python_api_and_is_labelled(app):  # noqa: F811
    r = post(app, "forecast_comparison", {"test": "dm", "loss_a": A, "loss_b": B, "horizon": 3})
    ref = dm.diebold_mariano(A, B, horizon=3)
    assert r["statistic"] == pytest.approx(ref["statistic"]) and r["p_value"] == pytest.approx(ref["p_value"]) and r["source"] == "user_provided" and r["registry_id"] == "diebold_mariano"
    y = RNG.standard_normal(60)
    cw = post(app, "forecast_comparison", {"test": "clark_west", "actual": y.tolist(), "restricted": [0.0] * 60, "unrestricted": (0.3 * y).tolist()})
    assert cw["alternative"] == "greater" and cw["registry_id"] == "clark_west"
    gw = post(app, "forecast_comparison", {"test": "giacomini_white", "loss_a": A, "loss_b": B, "instruments": [[1.0, float(i % 2)] for i in range(60)]})
    assert gw["q"] == 2 and gw["df"] == 2
    json.dumps(r)


BAD_BODIES = [{"loss_a": A, "loss_b": B, "extra": 1}, {"loss_a": A, "loss_b": B, "horizon": True}, {"loss_a": A, "loss_b": B, "horizon": 0}, {"loss_a": A, "loss_b": B, "horizon": 1.5},
              {"loss_a": A, "loss_b": B, "hln": "yes"}, {"loss_a": [True] * 20, "loss_b": B}, {"loss_a": A[:30], "loss_b": B}, {"loss_a": A, "loss_b": [None] * 60}, {"loss_a": A, "loss_b": B, "kernel": "gauss"},
              {"loss_a": A, "loss_b": B, "horizon": 4, "lag": 1}, {"loss_a": A, "loss_b": B, "actual": A}, {"test": "clark_west", "loss_a": A}, {"test": "other", "loss_a": A, "loss_b": B},
              {"loss_a": A, "loss_b": B, "alternative": "x"}, {"loss_a": "abc", "loss_b": B}, {"loss_a": A + [1.0] * 30000, "loss_b": B}, {"loss_a": [float("nan")] * 60, "loss_b": B}]


@pytest.mark.parametrize("body", BAD_BODIES)
def test_forecast_comparison_refuses_bad_bodies_with_a_400_class_error(app, body):  # noqa: F811
    with pytest.raises(ApiError):
        post(app, "forecast_comparison", body)


def test_mcs_route_and_refusals(app):  # noqa: F811
    L = (RNG.standard_normal((120, 4)) ** 2)
    L[:, 3] += 1.5
    r = post(app, "mcs", {"losses": L.tolist(), "names": ["a", "b", "c", "d"], "n_boot": 199, "seed": 1})
    assert "d" not in r["members"] and r["source"] == "user_provided" and set(r["mcs_pvalues"]) == {"a", "b", "c", "d"}
    for bad in ({"losses": [[1.0, 2.0]] * 5}, {"losses": L.tolist(), "n_boot": 10}, {"losses": L.tolist(), "alpha": 0.9}, {"losses": L.tolist(), "names": ["a"]}, {"losses": L.tolist(), "x": 1},
                {"losses": [[1.0, True]] * 30}, {"losses": [[1.0, 2.0], [1.0]] * 20}, {"losses": L.tolist(), "statistic": "no"}):
        with pytest.raises(ApiError):
            post(app, "mcs", bad)


def test_interval_route_refuses_iid_on_dependent_series_and_accepts_the_rest(app):  # noqa: F811
    x = np.zeros(300)
    e = RNG.standard_normal(300)
    for t in range(1, 300):
        x[t] = 0.7 * x[t - 1] + e[t]
    with pytest.raises(ApiError, match="serially correlated"):
        post(app, "interval", {"series": x.tolist(), "method": "iid"})
    for m in ("hac", "stationary", "moving", "circular", "subsampling"):
        r = post(app, "interval", {"series": x.tolist(), "method": m, "n_boot": 99})
        assert r["lower"] < r["upper"] and r["method"] == m and r["ljung_box"]["p_value"] < 0.01
    for bad in ({"series": [1.0] * 10}, {"series": x.tolist(), "statistic": "median"}, {"series": x.tolist(), "level": 2.0}, {"series": x.tolist(), "method": "tapered"}, {"series": x.tolist(), "n_boot": True}):
        with pytest.raises(ApiError):
            post(app, "interval", bad)


def test_multiple_testing_route_states_the_assumption_and_matches_the_front_door(app):  # noqa: F811
    p = [0.001, 0.01, 0.02, 0.3, 0.6]
    r = post(app, "multiple_testing", {"method": "bh", "p": p, "alpha": 0.05})
    assert r["n_rejected"] == 3 and "PRDS" in r["dependence_assumption"] and r["registry_id"] == "mt_bh"
    assert post(app, "multiple_testing", {"method": "e_bh", "e": [100.0, 80.0, 1.0], "alpha": 0.1})["error_rate"] == "FDR"
    for bad in ({"method": "romano_wolf", "p": p}, {"method": "bh", "e": p}, {"method": "bh", "p": [2.0]}, {"method": "bh", "p": p, "foo": 1}, {"method": "bh", "p": []}, {"method": "bh", "p": [True]}):
        with pytest.raises(ApiError):
            post(app, "multiple_testing", bad)


def test_leakage_demo_route_detects_the_planted_leak_and_passes_the_clean_control(app):  # noqa: F811
    assert post(app, "leakage_demo", {"control": "leaky_screen", "seed": 1})["status"] == "leak_detected"
    r = post(app, "leakage_demo", {"control": "clean_screen", "seed": 1})
    assert r["status"] == "passed" and r["source"] == "synthetic"
    with pytest.raises(ApiError):
        post(app, "leakage_demo", {"control": "nope"})


def test_registry_and_simulation_routes(app):  # noqa: F811
    r = app.extra_get["/api/inference/registry"]({})
    ids = {m["method_id"] for m in r["methods"]}
    assert {"diebold_mariano", "model_confidence_set", "mt_bh"} <= ids and r["ladder"][0] == "unverified" and "e_bh" in r["sequential"]
    s = app.extra_get["/api/inference/simulations"]({})
    assert s["source"] == "synthetic"
    with pytest.raises(ApiError):
        app.extra_get["/api/inference/registry"]({"x": "1"})
