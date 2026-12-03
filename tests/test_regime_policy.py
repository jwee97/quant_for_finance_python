"""Regime uncertainty, adaptive weights, regime-conditioned covariance / alpha / risk budgets and the changepoint policies (``src/models/regime_policy.py``). Synthetic data only; the policies are
checked for what they promise (bounds, direction, causality, the filtered-only contract), never for profit."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.models import regime_bayes as rb
from src.models import regime_policy as rp


# ---------------------------------------------------------------------------------------------------------------------------------------- uncertainty
def test_entropy_matches_scipy_and_has_the_right_extremes():
    p = np.array([[0.7, 0.2, 0.1], [1 / 3, 1 / 3, 1 / 3], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(rp.regime_entropy(p, False), [stats.entropy(r) for r in p], atol=1e-12)
    np.testing.assert_allclose(rp.regime_entropy(p), rp.regime_entropy(p, False) / np.log(3))
    n = rp.regime_entropy(p)
    assert n[1] == pytest.approx(1.0) and n[2] == 0.0
    u = rp.regime_uncertainty(p)
    assert u["margin"][0] == pytest.approx(0.5) and u["effective_regimes"][1] == pytest.approx(3.0) and u["map_state"].tolist() == [0, 0, 0]


# ---------------------------------------------------------------------------------------------------------------------------------------- adaptive weights
def _two_models(T=400, switch=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 1, T)
    y[switch:] = rng.normal(3, 1, T - switch)
    ll = np.column_stack([stats.norm.logpdf(y, 0, 1), stats.norm.logpdf(y, 3, 1)])
    return y, ll


def test_weights_sum_to_one_and_forgetting_one_is_bayesian_model_averaging():
    y, ll = _two_models()
    out = rp.adaptive_model_weights(ll, 1.0)
    for k in ("predictive", "posterior"):
        np.testing.assert_allclose(out[k].sum(1), 1.0, atol=1e-12)
    cum = np.cumsum(ll[:60], axis=0)
    bma = np.exp(cum - cum.max(1, keepdims=True))
    bma /= bma.sum(1, keepdims=True)
    np.testing.assert_allclose(out["posterior"][:60], bma, atol=1e-10)


def test_forgetting_makes_the_weights_recover_after_a_switch_and_lambda_zero_follows_the_latest_likelihood():
    y, ll = _two_models()
    full = rp.adaptive_model_weights(ll, 1.0)["posterior"][:, 1]
    forget = rp.adaptive_model_weights(ll, 0.95)["posterior"][:, 1]
    assert full[199] < 1e-6 and forget[199] < 1e-6
    first_full = int(np.argmax(full[200:] > 0.5))
    first_forget = int(np.argmax(forget[200:] > 0.5))
    assert first_forget < first_full                                           # forgetting re-weights sooner after the switch
    assert forget[300] > 0.99
    w0 = rp.adaptive_model_weights(ll, 1e-9)["posterior"]
    lat = np.exp(ll - ll.max(1, keepdims=True))
    np.testing.assert_allclose(w0, lat / lat.sum(1, keepdims=True), atol=1e-6)


def test_predictive_weights_use_only_the_past():
    y, ll = _two_models()
    base = rp.adaptive_model_weights(ll, 0.97)
    ll2 = ll.copy()
    ll2[100:] = ll2[100:, ::-1]                                                                           # from day 100 the data say the opposite
    other = rp.adaptive_model_weights(ll2, 0.97)
    np.testing.assert_array_equal(base["predictive"][:101], other["predictive"][:101])               # the weights for forecasting day 100 do not know day 100
    np.testing.assert_array_equal(base["posterior"][:100], other["posterior"][:100])
    assert not np.array_equal(base["posterior"][100], other["posterior"][100])
    fc = np.column_stack([np.zeros(400), np.full(400, 3.0)])
    comb = rp.combine_forecasts(fc, base["predictive"])
    assert comb[100] < 0.1 and comb[350] > 2.9
    with pytest.raises(ValueError):
        rp.adaptive_model_weights(ll, 1.5)
    with pytest.raises(ValueError):
        rp.combine_forecasts(fc, base["predictive"][:5])


def test_regime_model_weights_sum_to_one_and_reject_bad_tables():
    p = np.array([[0.8, 0.2], [0.1, 0.9]])
    w = rp.regime_model_weights(p, [[0.7, 0.3], [0.2, 0.8]])
    np.testing.assert_allclose(w.sum(1), 1.0)
    np.testing.assert_allclose(w[0], [0.8 * 0.7 + 0.2 * 0.2, 0.8 * 0.3 + 0.2 * 0.8])
    with pytest.raises(ValueError):
        rp.regime_model_weights(p, [[0.7, 0.4], [0.2, 0.8]])


# ---------------------------------------------------------------------------------------------------------------------------------------- mixture covariance and moments
def test_mixture_covariance_is_the_law_of_total_covariance_and_matches_monte_carlo():
    S = np.array([[[1.0, 0.2], [0.2, 0.5]], [[4.0, -1.0], [-1.0, 3.0]]])
    mu = np.array([[0.0, 0.0], [1.0, -2.0]])
    p = np.array([0.7, 0.3])
    out = rp.mixture_covariance(S, p, mu)
    rng = np.random.default_rng(1)
    k = rng.random(400000) < 0.3
    X = np.where(k[:, None], rng.multivariate_normal(mu[1], S[1], 400000), rng.multivariate_normal(mu[0], S[0], 400000))
    np.testing.assert_allclose(out["cov"], np.cov(X.T), atol=0.03)
    np.testing.assert_allclose(out["mean"], X.mean(0), atol=0.01)
    np.testing.assert_allclose(out["cov"], 0.7 * S[0] + 0.3 * S[1] + 0.7 * 0.3 * np.outer(mu[1] - mu[0], mu[1] - mu[0]), atol=1e-12)
    assert np.linalg.eigvalsh(out["cov"]).min() > 0


def test_mixture_covariance_edge_cases_and_validation():
    S = np.array([np.eye(2), 3 * np.eye(2)])
    np.testing.assert_allclose(rp.mixture_covariance(S, [1.0, 0.0])["cov"], np.eye(2))
    t = rp.mixture_covariance(S, np.array([[1.0, 0], [0.5, 0.5], [0, 1.0]]))["cov"]
    assert t.shape == (3, 2, 2) and np.allclose(t[1], 2 * np.eye(2))
    with pytest.raises(ValueError, match="positive semi-definite"):
        rp.mixture_covariance(np.array([np.eye(2), [[1, 2], [2, 1.0]]]), [0.5, 0.5])
    with pytest.raises(ValueError):
        rp.mixture_covariance(S, [0.5, 0.2])
    with pytest.raises(rb.LookAheadError):
        rp.mixture_covariance(S, rb.RegimePath(np.array([[0.5, 0.5]]), "smoothed"))
    ok = rb.RegimePath(np.array([[0.5, 0.5]]), "filtered", "known")
    assert np.allclose(rp.mixture_covariance(S, ok)["cov"], 2 * np.eye(2))


def test_weighted_moments_with_hard_assignments_equal_subset_moments():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 1, (200, 2)), rng.normal(2, 3, (150, 2))])
    P = np.zeros((350, 2))
    P[:200, 0], P[200:, 1] = 1, 1
    m = rp.regime_weighted_moments(X, P, ridge=0.0)
    np.testing.assert_allclose(m["mean"][1], X[200:].mean(0))
    np.testing.assert_allclose(m["cov"][1], np.cov(X[200:].T, ddof=0))
    np.testing.assert_allclose(m["n_eff"], [200, 150])
    soft = np.full((350, 2), 0.5)
    assert rp.regime_weighted_moments(X, soft)["n_eff"][0] == pytest.approx(350)
    with pytest.raises(ValueError, match="no probability mass"):
        rp.regime_weighted_moments(X, np.column_stack([np.ones(350), np.zeros(350)]))


# ---------------------------------------------------------------------------------------------------------------------------------------- alpha
def test_conditional_ic_with_hard_probabilities_equals_the_subset_correlation():
    rng = np.random.default_rng(3)
    n = 600
    z = (rng.random(n) < 0.4).astype(int)
    s = rng.normal(size=n)
    r = np.where(z == 1, 0.5 * s, 0.0 * s) + rng.normal(size=n)
    P = np.column_stack([1 - z, z]).astype(float)
    out = rp.regime_conditional_alpha(s, r, P)
    for k in (0, 1):
        sel = z == k
        assert out["regimes"][k]["ic"] == pytest.approx(np.corrcoef(s[sel], r[sel])[0, 1])
        assert out["regimes"][k]["mean_forward_return"] == pytest.approx(r[sel].mean())
    lo, hi = out["regimes"][1]["ic_interval"]
    assert lo < out["regimes"][1]["ic"] < hi and lo > 0.1
    assert out["regimes"][0]["ic_interval"][0] < 0 < out["regimes"][0]["ic_interval"][1]
    assert out["kind"] == "association"
    tiny = rp.regime_conditional_alpha(s[:20], r[:20], P[:20])
    assert any("insufficient" in x.get("note", "") for x in tiny["regimes"])                                           # 20 rows: a regime with fewer than 10 effective observations is not scored


def test_the_regime_alpha_forecast_is_fitted_only_on_outcomes_known_at_train_end():
    rng = np.random.default_rng(4)
    n, horizon = 800, 5
    z = (rng.random(n) < 0.5).astype(int)
    P = np.column_stack([1 - z, z]).astype(float)
    s = rng.normal(size=n)
    r = np.where(z == 1, 0.4 * s, -0.1 * s) + rng.normal(size=n)
    out = rp.fit_apply_regime_alpha(s, r, P, 500, horizon)
    assert out["slopes"][1] == pytest.approx(0.4, abs=0.12) and out["slopes"][0] == pytest.approx(-0.1, abs=0.12)
    r2 = r.copy()
    r2[500 - horizon:] = rng.normal(size=n - 500 + horizon) * 10                                   # rewrite every outcome not yet known at the training end
    other = rp.fit_apply_regime_alpha(s, r2, P, 500, horizon)
    np.testing.assert_array_equal(out["slopes"], other["slopes"])
    np.testing.assert_array_equal(out["forecast"], other["forecast"])
    assert len(out["forecast"]) == n - 500
    with pytest.raises(rb.LookAheadError):
        rp.fit_apply_regime_alpha(s, r, rb.RegimePath(P, "smoothed"), 500, horizon)
    with pytest.raises(ValueError):
        rp.fit_apply_regime_alpha(s, r, P, 10, horizon)
    np.testing.assert_allclose(rp.blend_alpha([0.1, -0.2], [[0.5, 0.5], [1, 0]]), [-0.05, 0.1])


# ---------------------------------------------------------------------------------------------------------------------------------------- risk budgets
def test_risk_scale_is_bounded_follows_the_formula_and_requires_realtime_probabilities():
    b = [1.0, 0.4]
    r = rp.risk_scale([0.75, 0.25], b)
    assert r.scale == pytest.approx(0.75 * 1.0 + 0.25 * 0.4) and not r.clipped
    assert rp.risk_scale([0.0, 1.0], b, lo=0.5).scale == 0.5 and rp.risk_scale([0.0, 1.0], b, lo=0.5).clipped
    assert rp.risk_scale([1.0, 0.0], [3.0, 1.0], hi=1.5).scale == 1.5
    assert rp.risk_scale([0.9, 0.1], b, mode="conservative", threshold=0.2).scale == 1.0
    assert rp.risk_scale([0.7, 0.3], b, mode="conservative", threshold=0.2).scale == pytest.approx(0.4)
    plain, hair = rp.risk_scale([0.5, 0.5], b), rp.risk_scale([0.5, 0.5], b, uncertainty_haircut=0.5)
    assert hair.scale == pytest.approx(plain.scale * 0.5) and hair.uncertainty == pytest.approx(1.0)
    assert rp.risk_scale([[0.1, 0.9], [0.9, 0.1]], b).scale == pytest.approx(0.9 + 0.04)                 # the latest row is used
    for bad in (dict(budgets=[1.0]), dict(budgets=[-1.0, 1.0])):
        with pytest.raises(ValueError):
            rp.risk_scale([0.5, 0.5], **bad)
    with pytest.raises(ValueError):
        rp.risk_scale([0.5, 0.5], b, lo=2.0, hi=1.0)
    with pytest.raises(rb.LookAheadError):
        rp.risk_scale(rb.RegimePath(np.array([[0.5, 0.5]]), "smoothed"), b)
    with pytest.raises(rb.LookAheadError):
        rp.risk_scale(rb.RegimePath(np.array([[0.5, 0.5]]), "filtered", "estimated_full_sample"), b)


def test_blended_risk_budgets_sum_to_one_and_interpolate_between_regimes():
    B = [[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]]
    np.testing.assert_allclose(rp.blend_risk_budgets(B, [1.0, 0.0]), B[0])
    mix = rp.blend_risk_budgets(B, [0.5, 0.5])
    assert mix.sum() == pytest.approx(1.0) and np.allclose(mix, [0.3, 0.25, 0.45])
    np.testing.assert_allclose(rp.blend_risk_budgets(B, [0.5, 0.5], floor=0.3), np.array([0.3, 0.3, 0.45]) / 1.05)
    with pytest.raises(ValueError):
        rp.blend_risk_budgets([[0, 0], [1, 1]], [0.5, 0.5])


def test_volatility_target_scale_hits_the_target_when_not_bounded():
    S = np.array([np.diag([0.0001, 0.0002]), np.diag([0.0009, 0.0016])])
    w = np.array([0.6, 0.4])
    out = rp.volatility_target_scale(w, S, [0.5, 0.5], 0.12, lo=0.1, hi=5.0)
    mix = 0.5 * S[0] + 0.5 * S[1]
    assert out["unscaled_vol"] == pytest.approx(np.sqrt(252 * w @ mix @ w))
    assert out["scale"] * out["unscaled_vol"] == pytest.approx(0.12) and not out["clipped"]
    assert rp.volatility_target_scale(w, S, [0.5, 0.5], 0.12, lo=1.0, hi=1.0)["clipped"]
    assert rp.volatility_target_scale(w, S, [0, 1.0], 0.12, lo=0.1, hi=5.0)["scale"] < out["scale"]          # the stressed regime asks for less risk


# ---------------------------------------------------------------------------------------------------------------------------------------- policies
def test_retrain_signal_needs_persistent_evidence_and_respects_the_cooldown():
    quiet = np.full(30, 0.02)
    assert rp.retrain_signal(quiet).action == "none"
    spike = np.concatenate([quiet, [0.8]])
    assert rp.retrain_signal(spike).action == "watch"
    two = np.concatenate([quiet, [0.8, 0.9]])
    assert rp.retrain_signal(two, persistence=3).action == "watch"
    three = np.concatenate([quiet, [0.8, 0.9, 0.7]])
    r = rp.retrain_signal(three)
    assert r.action == "propose" and r.consecutive == 3 and "3 consecutive" in r.reason
    cd = rp.retrain_signal(three, days_since_last=5, cooldown_days=21)
    assert cd.action == "watch" and cd.cooldown_active
    assert rp.retrain_signal(three, days_since_last=30).action == "propose"
    for bad in (dict(threshold=0.0), dict(persistence=0)):
        with pytest.raises(ValueError):
            rp.retrain_signal(three, **bad)
    with pytest.raises(ValueError):
        rp.retrain_signal([1.4])


def test_the_retrain_path_is_causal():
    rng = np.random.default_rng(5)
    x = rng.random(80) * 0.3
    x[50:56] = 0.9
    a = rp.retrain_signal_path(x)
    y = x.copy()
    y[60:] = 1.0
    b = rp.retrain_signal_path(y)
    assert a[:60] == b[:60] and "propose" in a[:60] and a[10] == "none"


def test_execution_urgency_direction_bounds_and_regime_base():
    assert rp.execution_urgency(0.0).multiplier == 1.0
    assert rp.execution_urgency(0.8, side="derisk").multiplier == pytest.approx(1.8)
    assert rp.execution_urgency(0.8, side="add_risk").multiplier == pytest.approx(0.6)
    assert rp.execution_urgency(1.0, side="derisk", sensitivity=3.0).multiplier == 2.0
    assert rp.execution_urgency(1.0, side="add_risk", sensitivity=5.0, bounds=(0.5, 2.0)).multiplier == 0.5
    r = rp.execution_urgency(0.0, [0.5, 0.5], urgency_by_regime=[1.0, 2.0])
    assert r.multiplier == pytest.approx(1.5) and r.base == pytest.approx(1.5)
    with pytest.raises(ValueError):
        rp.execution_urgency(1.5)
    with pytest.raises(ValueError):
        rp.execution_urgency(0.5, side="x")
    with pytest.raises(ValueError):
        rp.execution_urgency(0.5, [0.5, 0.5], urgency_by_regime=[1.0])
