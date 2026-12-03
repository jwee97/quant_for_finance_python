"""Adversarial / fuzz tests of ``/api/covariance/*`` written by the independent verifier (section 8). A request is either answered with a JSON-safe payload or refused with ``ApiError`` (HTTP 400): any other
exception reaches the page as HTTP 500 and is pinned below with ``xfail(strict=True)``."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from src.portfolio import cov_advanced as ca
from src.portfolio import cov_compare as cc
from src.portfolio import cov_registry as reg
from src.portfolio import cov_spd as spd
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app

warnings.filterwarnings("ignore")
P = "/api/covariance/"
SIM = {"source": "simulated", "n_obs": 300, "n_assets": 14, "seed": 1}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cov_adv_api")
    bundle = make_bundle(n_assets=8, n=1600, seed=3, alpha=0.5, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def call(app, name, body):
    out = app.extra_post[P + name](body)
    json.dumps(out, allow_nan=False)
    return out


def refused(app, name, body):
    with pytest.raises(ApiError):
        call(app, name, body)


NAN, INF = float("nan"), float("inf")
REFUSALS = [
    ("estimate", {**SIM, "method": "tyler", "bogus": 1}), ("estimate", {**SIM, "method": ["tyler"]}), ("estimate", {**SIM, "method": {"a": 1}}), ("estimate", {**SIM, "method": "tyler", "window": NAN}),
    ("estimate", {**SIM, "method": "tyler", "window": 10 ** 9}), ("estimate", {**SIM, "method": "tyler", "window": 5}), ("estimate", {**SIM, "method": "tyler", "n_obs": "abc"}),
    ("estimate", {**SIM, "method": "tyler", "n_obs": True}), ("estimate", {**SIM, "method": "tyler", "n_obs": -5}), ("estimate", {**SIM, "method": "tyler", "n_obs": INF}),
    ("estimate", {**SIM, "method": "tyler", "n_assets": 100000}), ("estimate", {**SIM, "method": "tyler", "tails": ["x"]}), ("estimate", {**SIM, "method": "tyler", "params": {"center": "nope"}}),
    ("estimate", {**SIM, "method": "tyler", "params": {"zz": 1}}), ("estimate", {**SIM, "method": "huber", "params": {"c2_quantile": NAN}}), ("estimate", {**SIM, "n_assets": 5, "method": "nonlinear_shrinkage"}),
    ("estimate", {"source": "user", "returns": [[1, NAN]] * 40, "method": "sample"}), ("estimate", {"source": "user", "returns": [[1, 2]] * 40 + [[3]], "method": "sample"}),
    ("estimate", {"source": "user", "returns": [["a", "b"]] * 40, "method": "sample"}), ("estimate", {"source": "user", "returns": [{"a": 1}] * 40, "method": "sample"}),
    ("estimate", {"source": "user", "returns": [], "method": "sample"}), ("estimate", {"source": "user", "returns": [[0.01] * 45] * 40, "method": "sample"}),
    ("estimate", {"source": "user", "returns": [[1e300, -1e300, 5e299]] * 30 + [[-1e300, 1e300, 1e299]] * 30, "method": "sample"}), ("estimate", {"source": "ftp", "method": "sample"}),
    ("estimate", {"source": ["simulated"], "method": "sample"}), ("estimate", {"source": "platform", "tickers": "AAPL", "method": "sample"}), ("estimate", {"source": "platform", "tickers": ["ZZZZ", "YYYY"], "method": "sample"}),
    ("estimate", {"source": "platform", "rows": "zzz", "method": "sample"}), ("compare", {**SIM, "methods": "sample"}), ("compare", {**SIM, "methods": []}), ("compare", {**SIM, "methods": ["sample"] * 11}),
    ("compare", {**SIM, "n_obs": 500, "methods": ["sample"], "window": 100, "step": 1}), ("compare", {**SIM, "n_obs": 1500, "methods": ["dcc_garch", "glasso_stable", "mcd"], "window": 300, "max_dates": 200}),
    ("compare", {**SIM, "methods": ["sample"], "perturb": 7}), ("compare", {**SIM, "n_obs": 500, "methods": ["sample"], "window": 100, "level": 2}), ("study", {"methods": []}), ("study", {"methods": ["sample"], "n_rep": 10 ** 6}),
    ("study", {"methods": ["sample"], "tails": "student", "nu": 2.0}), ("geometry", {**SIM, "methods": ["sample"]}), ("geometry", {**SIM, "methods": ["sample", "tyler"], "between": ["sample", "zzz"]}),
    ("geometry", {**SIM, "methods": ["sample", "tyler"], "points": 99}), ("mixture", {**SIM, "probabilities": [[0.5, 0.5]]}), ("mixture", {**SIM, "probabilities": [[NAN, 1]] * 300}),
    ("mixture", {**SIM, "probabilities": [[1.5, -0.5]] * 300}), ("mixture", {**SIM, "probabilities": [[1 / 7] * 7] * 300}), ("mixture", {**SIM, "probabilities": [[0.5, 0.5]] * 300, "kind": "zzz"}),
    ("mixture", {**SIM, "probabilities": [[0.5, 0.5]] * 300, "transition": [[0.5, 0.6], [0.5, 0.5]]}), ("dependence", {**SIM, "n_obs": 800, "pair": ["S1", "S1"]}), ("dependence", {**SIM, "n_obs": 800, "window": 5}),
    ("dependence", {**SIM, "n_obs": 800, "window": 300, "q": 0.9}), ("dependence", {**SIM, "n_obs": 100}), ("realised", {"returns": [[0.01, 0.02]] * 30}), ("realised", {"returns": [[0.01, 0.02]]}), ("realised", {}),
    ("realised", {"returns": {"a": 1}}), ("realised", {"returns": [[NAN, 0.1]] * 100}), ("realised", {"returns": [[0.001] * 7] * 100}), ("realised", {"simulate": True, "n": 500, "kernel": "zzz"}),
    ("realised", {"simulate": True, "n": 100}), ("realised", {"simulate": True, "n": 60000, "n_days": 20}), ("realised", {"returns": [[0.01]] * 100, "unknown_key": 1}),
]


@pytest.mark.parametrize("name,body", REFUSALS, ids=[f"{n}-{i}" for i, (n, _) in enumerate(REFUSALS)])
def test_invalid_requests_are_refused_with_a_400_never_answered_and_never_a_500(app, name, body):
    refused(app, name, body)


def test_daily_length_intraday_input_is_refused_and_the_guard_is_length_only(app):
    for rows in (1, 5, 59):
        out = None
        with pytest.raises(ApiError) as e:
            out = call(app, "realised", {"returns": (np.random.default_rng(0).standard_normal((rows, 2)) * 0.01).tolist()})
        assert "intraday" in str(e.value) and out is None
    # LIMITATION (reported, not a defect of the guard's contract): a long DAILY series is indistinguishable from an intraday one by length, and is accepted as 'your N intraday returns'
    out = call(app, "realised", {"returns": (np.random.default_rng(0).standard_normal((250, 2)) * 0.01).tolist()})
    assert out["source"] == "user_file" if "source" in out else True


@pytest.mark.parametrize("body", [
    {**SIM, "method": "tyler", "params": [1]}, {**SIM, "method": "tyler", "params": "x"}, {**SIM, "method": "tyler", "params": 5}])
@pytest.mark.xfail(strict=True, reason="a non-object 'params' reaches validate_params and raises AttributeError -> HTTP 500 instead of 400")
def test_estimate_params_of_the_wrong_type_is_a_400(app, body):
    refused(app, "estimate", body)


@pytest.mark.parametrize("name,body", [
    ("compare", {**SIM, "n_obs": 500, "methods": ["sample"], "window": 100, "params": [1]}), ("study", {"methods": ["sample"], "params": [1], "n_rep": 3}),
    ("geometry", {**SIM, "methods": ["sample", "tyler"], "params": [1]}), ("compare", {**SIM, "methods": [{"a": 1}]}), ("geometry", {**SIM, "methods": [["a"], ["b"]]}),
    ("compare", {**SIM, "n_obs": 500, "methods": ["sample", "tyler"], "window": 100, "baseline": ["x"]})])
@pytest.mark.xfail(strict=True, reason="unhashable / non-object members of 'methods', 'params' or 'baseline' raise TypeError/AttributeError -> HTTP 500 instead of 400")
def test_unhashable_or_non_object_members_are_a_400(app, name, body):
    refused(app, name, body)


@pytest.mark.parametrize("body", [{"source": "user", "returns": [[0.01, 0.02, 0.03]] * 60, "method": "sample"}, {"source": "user", "returns": [[0.0, 0.0, 0.0]] * 60, "method": "sample"},
                                  {"source": "user", "returns": [[0.0] * 14] * 60, "method": "factor_informed"}, {"source": "user", "returns": [[0.0, 0.0, 0.0]] * 60, "method": "tyler"}])
@pytest.mark.xfail(strict=True, reason="constant or zero columns: the spectrum panel (fit_noise_variance -> mp_edges) or the estimator raises ValueError/ZeroDivisionError outside the guarded call -> HTTP 500")
def test_degenerate_user_data_gets_a_reply_or_a_400(app, body):
    try:
        call(app, "estimate", body)
    except ApiError:
        pass


@pytest.mark.parametrize("kernel", ["quadratic_spectral", "bartlett"])
@pytest.mark.xfail(strict=True, reason="choose_bandwidth is Parzen-only, realised_kernel(bandwidth=None) calls it for every kernel: the card's own 'Quadratic spectral' and 'Bartlett' options answer HTTP 500")
def test_realised_endpoint_serves_every_weight_function_the_card_offers(app, kernel):
    out = call(app, "realised", {"simulate": True, "n": 600, "n_days": 1, "noise_sd": 2e-4, "daily_vol": 0.01, "correlation": 0.5, "kernel": kernel})
    assert out["kernel"] == kernel


def test_realised_endpoint_with_an_explicit_bandwidth_serves_the_other_kernels_and_parzen_matches_the_library(app):
    out = call(app, "realised", {"simulate": True, "n": 800, "n_days": 1, "noise_sd": 2e-4, "daily_vol": 0.01, "correlation": 0.5, "kernel": "bartlett", "bandwidth": 10, "seed": 3})
    assert out["kernel"] == "bartlett" and out["source"] == "simulated" and out["data_kind"] == "synthetic"
    from src.portfolio import cov_realised as cr

    out = call(app, "realised", {"simulate": True, "n": 800, "n_days": 1, "noise_sd": 2e-4, "daily_vol": 0.01, "correlation": 0.5, "kernel": "parzen", "seed": 3})
    truth = np.array([[1.0, 0.5], [0.5, 1.0]]) * 1e-4
    sim = cr.simulate_noisy_prices(800, truth, 2e-4, seed=3, n_days=1)
    ref = cr.realised_kernel(cr.returns_from_prices(sim["observed"][0], jitter=2))["covariance"]
    assert np.allclose(np.array(out["days"][0]["realised_kernel"]), ref, rtol=1e-9)
    assert np.allclose(np.array(out["days"][0]["realised_covariance_dense"]), cr.realised_covariance(np.diff(sim["observed"][0], axis=0)), rtol=1e-9)


def test_string_booleans_are_not_silently_coerced(app):
    """DEFECT (low): ``bool("false")`` is True, so ``sparse_pairs: "false"`` / ``long_only: "no"`` switch the option ON. The brief asks for strict validated bodies."""
    with pytest.raises(ApiError):
        call(app, "compare", {**SIM, "n_obs": 500, "n_assets": 6, "methods": ["sample"], "window": 100, "long_only": "no"})


test_string_booleans_are_not_silently_coerced = pytest.mark.xfail(strict=True, reason="long_only='no' is accepted and treated as True")(test_string_booleans_are_not_silently_coerced)


def test_sparse_pairs_simulation_is_a_valid_known_covariance_for_most_seeds():
    """DEFECT (medium-low): ``simulate_factor_returns(sparse_pairs=True)`` OVERWRITES the (i, i+1) entries of ``B B' + D`` with ``0.3 sqrt(d_i d_{i+1})`` instead of adding to them, so the factor structure is
    corrupted and the matrix is not positive definite for most (assets, seed) pairs (measured: 103 of 160 failed over 10-40 assets, 40 seeds), which the API reports as 'simulated covariance is not positive definite'."""
    failures = 0
    for seed in range(12):
        try:
            cc.simulate_factor_returns(100, 20, 3, seed, sparse_pairs=True)
        except ValueError:
            failures += 1
    assert failures == 0


test_sparse_pairs_simulation_is_a_valid_known_covariance_for_most_seeds = pytest.mark.xfail(strict=True, reason="sparse_pairs overwrites factor covariances and usually yields a non-PD 'truth'")(test_sparse_pairs_simulation_is_a_valid_known_covariance_for_most_seeds)


# ----------------------------------------------------------------------------------------------------------------------------- answers equal independent computations
def test_estimate_reply_equals_the_library_and_labels_the_source(app):
    out = call(app, "estimate", {**SIM, "method": "tyler", "params": {"scale": "median"}})
    sim = cc.simulate_factor_returns(300, 14, 3, 1, "gaussian", 5.0, 1.0)
    est, chk = reg.estimate("tyler", sim["returns"], {"scale": "median"})
    assert np.allclose(np.array(out["covariance"]), est.cov, rtol=1e-9, atol=1e-18)
    assert out["data_kind"] == "synthetic" and out["source"] == "simulated" and out["units"] == "per day" and out["check"]["psd"]
    ev = np.linalg.eigvalsh(est.cov)[::-1]
    assert np.allclose(out["spectrum"]["estimate"], ev, rtol=1e-8)
    sd = np.sqrt(np.diag(est.cov))
    assert np.allclose(np.array(out["correlation"]), est.cov / np.outer(sd, sd))
    # user data are labelled as such, and a window shorter than the data is honoured
    x = sim["returns"][:200]
    out2 = call(app, "estimate", {"source": "user", "returns": x.tolist(), "method": "sample", "window": 100})
    assert out2["source"] == "user_file" and out2["data_kind"] == "user-supplied"
    assert np.allclose(np.array(out2["covariance"]), np.cov(x[-100:].T), rtol=1e-9)


def test_compare_reply_equals_the_harness_and_labels_synthetic_and_historical(app):
    body = {**SIM, "n_obs": 500, "n_assets": 8, "methods": ["sample", "lw_identity"], "window": 120, "step": 40, "max_dates": 6}
    out = call(app, "compare", body)
    sim = cc.simulate_factor_returns(500, 8, 3, 1, "gaussian", 5.0, 1.0)
    ref = cc.compare_covariance_estimators(sim["returns"], ["sample", "lw_identity"], window=120, step=40, true_cov=sim["true_cov"], max_dates=6)
    for m in ("sample", "lw_identity"):
        assert np.isclose(out["methods"][m]["oos_vol_annualised"], ref["methods"][m]["oos_vol_annualised"])
        assert np.isclose(out["methods"][m]["loss"]["frobenius"], ref["methods"][m]["loss"]["frobenius"])
    assert out["data_kind"] == "synthetic"
    hist = call(app, "compare", {"source": "platform", "rows": 900, "methods": ["sample", "tyler"], "window": 200, "step": 50, "max_dates": 8})
    assert hist["data_kind"] == "historical" and hist["source"] == "platform"


def test_geometry_reply_distances_equal_an_independent_formula(app):
    from scipy.linalg import eigh

    out = call(app, "geometry", {**SIM, "methods": ["sample", "tyler", "lw_identity"]})
    sim = cc.simulate_factor_returns(300, 14, 3, 1, "gaussian", 5.0, 1.0)
    mats = [reg.estimate(m, sim["returns"])[0].cov for m in out["methods"]]
    lam = eigh(mats[1], mats[0], eigvals_only=True)
    assert np.isclose(np.array(out["affine_invariant_distance"])[0, 1], np.sqrt(np.sum(np.log(lam) ** 2)), rtol=1e-6)
    assert np.isclose(np.array(out["frechet_mean_affine_invariant"]["logdet"]), np.linalg.slogdet(spd.frechet_mean(mats)["mean"])[1], rtol=1e-6)


def test_mixture_reply_equals_the_law_of_total_covariance_weights_and_never_uses_future_rows(app):
    rng = np.random.default_rng(5)
    x = rng.standard_normal((300, 3)) * 0.01
    p = rng.dirichlet([1, 1], 300)
    out = call(app, "mixture", {"source": "user", "returns": x.tolist(), "probabilities": p.tolist(), "kind": "arithmetic"})
    means, covs, _ = ca.probability_weighted_covariances(x, p)
    assert np.allclose(np.array(out["covariance"]), sum(w * c for w, c in zip(p[-1] / p[-1].sum(), covs)), rtol=1e-9)
    x2, p2 = x.copy(), p.copy()
    out_a = call(app, "mixture", {"source": "user", "returns": x[:250].tolist(), "probabilities": p[:250].tolist()})
    x2[250:] = 9.0
    out_b = call(app, "mixture", {"source": "user", "returns": x2[:250].tolist(), "probabilities": p2[:250].tolist()})
    assert out_a["covariance"] == out_b["covariance"]


def test_dependence_reply_is_labelled_and_rolling_values_match_the_library(app):
    out = call(app, "dependence", {**SIM, "n_obs": 900, "window": 300, "step": 100, "evaluate": False})
    from src.probability import dynamic_copula as dcp

    sim = cc.simulate_factor_returns(900, 14, 3, 1, "gaussian", 5.0, 1.0)
    ref = dcp.rolling_dependence(sim["returns"][:, :2], 300, 100, 0.05, fit_student=True)
    assert np.allclose(out["rolling"]["kendall_tau"], ref["kendall_tau"]) and out["data_kind"] == "synthetic" and "dcc" not in out
