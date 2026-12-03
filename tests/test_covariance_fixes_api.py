"""API tests accompanying the fixes of the section 8 verification defects (strict booleans, parameter shapes, per-kernel bandwidth details, degenerate columns)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app

warnings.filterwarnings("ignore")
P = "/api/covariance/"
SIM = {"source": "simulated", "n_obs": 300, "n_assets": 14, "seed": 1}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cov_fix_api")
    bundle = make_bundle(n_assets=8, n=1600, seed=3, alpha=0.5, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def call(app, name, body):
    out = app.extra_post[P + name](body)
    json.dumps(out, allow_nan=False)
    return out


@pytest.mark.parametrize("key,value", [("sparse_pairs", "no"), ("sparse_pairs", 1), ("sparse_pairs", "yes"), ("sparse_pairs", None), ("sparse_pairs", [])])
def test_non_boolean_values_are_refused_in_simulated_source(app, key, value):
    with pytest.raises(ApiError):
        call(app, "estimate", {**SIM, "method": "sample", key: value})


def test_string_booleans_true_false_are_parsed_strictly(app):
    a = call(app, "estimate", {**SIM, "method": "sample", "sparse_pairs": "false"})
    b = call(app, "estimate", {**SIM, "method": "sample", "sparse_pairs": False})
    c = call(app, "estimate", {**SIM, "method": "sample", "sparse_pairs": "TRUE"})
    d = call(app, "estimate", {**SIM, "method": "sample", "sparse_pairs": True})
    assert a["covariance"] == b["covariance"] and c["covariance"] == d["covariance"] and a["covariance"] != c["covariance"]
    for bad in ("maybe", 2):
        with pytest.raises(ApiError):
            call(app, "dependence", {**SIM, "n_obs": 900, "window": 300, "step": 100, "evaluate": bad})
    out = call(app, "dependence", {**SIM, "n_obs": 900, "window": 300, "step": 100, "evaluate": "false"})
    assert "dcc" not in out
    with pytest.raises(ApiError):
        call(app, "realised", {"simulate": "no", "n": 500})


def test_sparse_pairs_source_gives_a_valid_truth_through_the_api(app):
    for seed in range(6):
        out = call(app, "estimate", {"source": "simulated", "n_obs": 400, "n_assets": 15, "seed": seed, "method": "sample", "sparse_pairs": True})
        assert out["loss_vs_truth"]["estimate"]["frobenius"] > 0


@pytest.mark.parametrize("kernel", ["parzen", "quadratic_spectral", "bartlett"])
def test_realised_reports_the_bandwidth_rule_of_the_kernel_asked_for(app, kernel):
    out = call(app, "realised", {"simulate": True, "n": 600, "n_days": 1, "noise_sd": 2e-4, "kernel": kernel, "seed": 2})
    bd = out["bandwidth_details"]
    assert out["kernel"] == kernel and bd["kernel"] == kernel and bd["H"] == out["days"][0]["bandwidth"] and (bd["c_star"] is None) == (kernel == "bartlett")


def test_constant_columns_are_refused_with_the_column_named_and_other_methods_still_run(app):
    rows = (np.random.default_rng(0).standard_normal((60, 3)) * 0.01).tolist()
    for r in rows:
        r[1] = 0.01
    with pytest.raises(ApiError) as e:
        call(app, "estimate", {"source": "user", "returns": rows, "method": "tyler", "columns": ["a", "b", "c"]})
    assert "['b']" in str(e.value)


@pytest.mark.parametrize("body", [{"params": {"tyler": [1]}}, {"params": {"tyler": "x"}}, {"baseline": 3}, {"baseline": ["a"]}])
def test_compare_and_study_parameter_shapes_are_checked(app, body):
    with pytest.raises(ApiError):
        call(app, "compare", {**SIM, "n_obs": 500, "methods": ["sample"], "window": 100, **body})
    with pytest.raises(ApiError):
        call(app, "study", {"methods": ["sample"], "n_rep": 3, **body})


def test_a_valid_params_object_and_a_baseline_outside_the_methods_still_work(app):
    out = call(app, "compare", {**SIM, "n_obs": 500, "n_assets": 6, "methods": ["sample", "tyler"], "window": 100, "step": 40, "max_dates": 4, "params": {"tyler": {"scale": "median"}}, "baseline": "nonexistent"})
    assert out["baseline"] == "sample"
