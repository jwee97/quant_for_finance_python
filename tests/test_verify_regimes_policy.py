"""Independent verification of ``src/models/regime_policy.py``: dynamic model averaging, mixture covariance, conditioned alpha and risk budgets, retraining / urgency rules, with the verifier's own formulas
and with rewrite-the-future look-ahead tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.models import regime_bayes as rb
from src.models import regime_policy as rp


# ----------------------------------------------------------------------------------------------------------------------------------------------- uncertainty
def test_entropy_margin_and_effective_regimes_against_scipy():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(4), size=50)
    u = rp.regime_uncertainty(P)
    assert np.allclose(u["entropy"], [stats.entropy(p) for p in P], atol=1e-12)
    assert np.allclose(u["normalised_entropy"], u["entropy"] / np.log(4)) and np.allclose(u["effective_regimes"], np.exp(u["entropy"]))
    s = np.sort(P, 1)[:, ::-1]
    assert np.allclose(u["margin"], s[:, 0] - s[:, 1]) and np.array_equal(u["map_state"], P.argmax(1))
    uni = rp.regime_uncertainty(np.full((1, 3), 1 / 3))
    assert abs(uni["normalised_entropy"][0] - 1) < 1e-12 and abs(uni["effective_regimes"][0] - 3) < 1e-12
    one = rp.regime_uncertainty(np.array([[1.0, 0.0, 0.0]]))
    assert one["entropy"][0] == 0 and one["max_prob"][0] == 1
    assert rp.regime_entropy(np.array([[1.0]]))[0] == 0                    # K = 1: no division by log 1 = 0 explosion


# ----------------------------------------------------------------------------------------------------------------------------------------------- dynamic model averaging
def dma_reference(L, a, prior=None):
    T, M = L.shape
    w = np.full(M, 1 / M) if prior is None else np.asarray(prior, float) / np.sum(prior)
    pred, post = [], []
    for t in range(T):
        wp = w ** a
        wp /= wp.sum()
        pred.append(wp)
        w = wp * np.exp(L[t] - L[t].max())
        w /= w.sum()
        post.append(w)
    return np.array(pred), np.array(post)


@pytest.mark.parametrize("a", [1.0, 0.99, 0.9, 0.5, 0.05])
def test_adaptive_model_weights_equal_the_textbook_recursion(a):
    L = np.random.default_rng(1).normal(-1, 1, (40, 3))
    out = rp.adaptive_model_weights(L, a, prior=[1, 2, 1])
    pr, po = dma_reference(L, a, [1, 2, 1])
    assert np.allclose(out["predictive"], pr, atol=1e-12) and np.allclose(out["posterior"], po, atol=1e-12)
    assert np.allclose(out["predictive"].sum(1), 1) and np.allclose(out["posterior"].sum(1), 1)


def test_forgetting_one_is_bayesian_model_averaging_and_predictive_weights_are_causal():
    rng = np.random.default_rng(2)
    L = rng.normal(-1, 1, (60, 3))
    bma = np.exp(np.cumsum(L, 0) - np.cumsum(L, 0).max(1, keepdims=True))
    bma /= bma.sum(1, keepdims=True)
    assert np.allclose(rp.adaptive_model_weights(L, 1.0)["posterior"], bma, atol=1e-10)
    for a in (1.0, 0.95):
        base = rp.adaptive_model_weights(L, a)["predictive"]
        for t in (10, 35):
            L2 = L.copy()
            L2[t:] = rng.normal(5, 3, L2[t:].shape)                         # rewrite y_t and the future
            assert np.array_equal(rp.adaptive_model_weights(L2, a)["predictive"][: t + 1], base[: t + 1])             # weights for day t use y_{<t} only


def test_adaptive_weights_survive_extreme_log_likelihoods_and_validate():
    L = np.zeros((6, 2))
    L[:, 0] = -1e5                                                          # one model hopeless
    out = rp.adaptive_model_weights(L, 0.9)
    assert np.isfinite(out["posterior"]).all() and out["posterior"][-1, 1] > 0.999 and (out["posterior"] > 0).all()
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            rp.adaptive_model_weights(L, bad)
    with pytest.raises(ValueError):
        rp.adaptive_model_weights(np.array([[np.nan, 0.0]]), 0.9)
    with pytest.raises(ValueError):
        rp.adaptive_model_weights(L, 0.9, prior=[1.0, 0.0])


def test_forecast_combination_and_regime_table_weights():
    f = np.arange(6.0).reshape(3, 2)
    w = np.array([[0.5, 0.5], [1.0, 0.0], [0.2, 0.8]])
    assert np.allclose(rp.combine_forecasts(f, w), [0.5, 2.0, 0.2 * 4 + 0.8 * 5])
    P = np.array([[0.7, 0.3], [0.1, 0.9]])
    tb = np.array([[1.0, 0.0], [0.25, 0.75]])
    assert np.allclose(rp.regime_model_weights(P, tb), P @ tb)
    with pytest.raises(ValueError):
        rp.regime_model_weights(P, np.array([[1.0, 0.5], [0.0, 1.0]]))


# ----------------------------------------------------------------------------------------------------------------------------------------------- covariance
def test_mixture_covariance_is_the_law_of_total_covariance_and_matches_a_simulated_mixture():
    S = np.array([[[1.0, 0.3], [0.3, 0.5]], [[4.0, -1.0], [-1.0, 3.0]], [[0.2, 0.0], [0.0, 0.1]]])
    mu = np.array([[0.0, 1.0], [2.0, -1.0], [-1.0, 0.5]])
    p = np.array([0.5, 0.3, 0.2])
    out = rp.mixture_covariance(S, p, mu)
    mbar = p @ mu
    ref = sum(p[k] * (S[k] + np.outer(mu[k] - mbar, mu[k] - mbar)) for k in range(3))
    assert np.allclose(out["cov"], ref, atol=1e-12) and np.allclose(out["mean"], mbar)
    rng = np.random.default_rng(3)
    z = rng.choice(3, 400000, p=p)
    X = np.array([rng.multivariate_normal(mu[k], S[k], size=int((z == k).sum())) for k in range(3)], dtype=object)
    sample = np.vstack([np.asarray(x) for x in X])
    assert np.allclose(np.cov(sample, rowvar=False), ref, atol=0.05)
    assert np.linalg.eigvalsh(out["cov"]).min() > 0
    # limits
    assert np.allclose(rp.mixture_covariance(S, np.array([0.0, 1.0, 0.0]), mu)["cov"], S[1])
    with pytest.raises(ValueError):
        rp.mixture_covariance(np.array([[[1.0, 2.0], [0.0, 1.0]]]), np.array([1.0]))             # not symmetric
    with pytest.raises(ValueError):
        rp.mixture_covariance(np.array([[[1.0, 2.0], [2.0, 1.0]]]), np.array([1.0]))              # indefinite


def test_weighted_moments_match_numpy_weighted_covariance_and_effective_sample_size():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(300, 3))
    P = rng.dirichlet([2, 1], size=300)
    out = rp.regime_weighted_moments(X, P, ridge=0.0)
    for k in range(2):
        w = P[:, k]
        assert np.allclose(out["mean"][k], np.average(X, axis=0, weights=w))
        assert np.allclose(out["cov"][k], np.cov(X, rowvar=False, aweights=w, bias=True), atol=1e-10)
        assert abs(out["n_eff"][k] - w.sum() ** 2 / (w ** 2).sum()) < 1e-9
    with pytest.raises(ValueError):
        rp.regime_weighted_moments(X, np.column_stack([np.ones(300), np.zeros(300)]))


# ----------------------------------------------------------------------------------------------------------------------------------------------- alpha
def test_regime_conditional_alpha_with_hard_assignments_equals_ordinary_correlation_and_fisher_interval():
    rng = np.random.default_rng(5)
    n = 400
    s = rng.normal(size=n)
    reg = rng.random(n) < 0.4
    r = np.where(reg, 0.5 * s, -0.1 * s) + rng.normal(size=n)
    P = np.column_stack([~reg, reg]).astype(float)
    out = rp.regime_conditional_alpha(s, r, P)
    for k, m in enumerate((~reg, reg)):
        row = out["regimes"][k]
        ic = np.corrcoef(s[m], r[m])[0, 1]
        assert abs(row["ic"] - ic) < 1e-10 and abs(row["mean_forward_return"] - r[m].mean()) < 1e-10
        z = np.arctanh(ic)
        se = 1 / np.sqrt(m.sum() - 3)
        assert np.allclose(row["ic_interval"], np.tanh([z - 1.959964 * se, z + 1.959964 * se]), atol=1e-5)
        slope = np.polyfit(s[m], r[m], 1)[0]
        assert abs(row["slope"] - slope) < 1e-10
    assert out["kind"] == "association"
    thin = rp.regime_conditional_alpha(s, r, np.column_stack([np.r_[np.ones(5), np.zeros(n - 5)], np.r_[np.zeros(5), np.ones(n - 5)]]))
    assert "insufficient" in thin["regimes"][0]["note"]


def test_fit_apply_regime_alpha_uses_only_rows_whose_outcomes_were_known_at_the_training_end():
    rng = np.random.default_rng(6)
    n, te, h = 400, 250, 5
    s = rng.normal(size=n)
    r = 0.3 * s + rng.normal(size=n)
    P = rng.dirichlet([3, 3], size=n)
    base = rp.fit_apply_regime_alpha(s, r, P, te, h)
    r2 = r.copy()
    r2[te - h:] = rng.normal(9, 5, n - te + h)                                 # rewrite every outcome that was not yet known at te
    again = rp.fit_apply_regime_alpha(s, r2, P, te, h)
    assert np.array_equal(base["slopes"], again["slopes"]) and np.array_equal(base["forecast"], again["forecast"])
    assert base["forecast_start"] == te and len(base["forecast"]) == n - te
    r3 = r.copy()
    r3[te - h - 1] += 50                                                        # an outcome that WAS known: the fit must react
    assert not np.array_equal(rp.fit_apply_regime_alpha(s, r3, P, te, h)["slopes"], base["slopes"])
    # the recovered slope is near the truth in both regimes (alpha does not depend on the regime here)
    assert np.all(np.abs(base["slopes"] - 0.3) < 0.2)
    with pytest.raises(ValueError):
        rp.fit_apply_regime_alpha(s, r, P, 20, 5)
    with pytest.raises(ValueError):
        rp.fit_apply_regime_alpha(s, r, P, n, 5)


# ----------------------------------------------------------------------------------------------------------------------------------------------- risk budgets
def test_risk_scale_formulas_bounds_and_modes():
    p = np.array([0.6, 0.4])
    r = rp.risk_scale(p, [1.0, 0.4])
    assert abs(r.scale - (0.6 * 1.0 + 0.4 * 0.4)) < 1e-12 and not r.clipped and r.kind == "recommendation"
    h = -(p * np.log(p)).sum() / np.log(2)
    r2 = rp.risk_scale(p, [1.0, 0.4], uncertainty_haircut=0.5)
    assert abs(r2.scale - 0.76 * (1 - 0.5 * h)) < 1e-12
    assert rp.risk_scale(p, [1.0, 0.4], mode="conservative", threshold=0.3).scale == 0.4
    assert rp.risk_scale(p, [1.0, 0.4], mode="conservative", threshold=0.5).scale == 1.0
    assert rp.risk_scale(np.array([0.0, 1.0]), [1.0, 0.1], lo=0.25).clipped and rp.risk_scale(np.array([1.0, 0.0]), [5.0, 0.1], hi=1.5).scale == 1.5
    # a (T, K) array: the last row is used
    assert abs(rp.risk_scale(np.array([[1.0, 0.0], [0.0, 1.0]]), [1.0, 0.5]).scale - 0.5) < 1e-12
    for bad in ([1.0], [1.0, -0.2], [1.0, np.nan]):
        with pytest.raises(ValueError):
            rp.risk_scale(p, bad)
    with pytest.raises(ValueError):
        rp.risk_scale(np.array([0.7, 0.4]), [1.0, 0.4])                     # not a probability vector
    with pytest.raises(ValueError):
        rp.risk_scale(p, [1.0, 0.4], lo=2.0, hi=1.0)


def test_conservative_mode_with_threshold_above_every_probability_raises_value_error():
    """It raises ValueError (good) but with numpy's cryptic 'zero-size array' message (cosmetic; mode is not exposed by the API)."""
    with pytest.raises(ValueError):
        rp.risk_scale(np.array([0.5, 0.5]), [1.0, 0.4], mode="conservative", threshold=0.9)


def test_blend_risk_budgets_and_volatility_target():
    B = np.array([[1.0, 1.0, 2.0], [3.0, 1.0, 0.0]])
    out = rp.blend_risk_budgets(B, np.array([[0.5, 0.5]]), floor=0.05)
    Bn = B / B.sum(1, keepdims=True)
    mix = np.maximum(0.5 * Bn[0] + 0.5 * Bn[1], 0.05)
    assert np.allclose(out, mix / mix.sum()) and abs(out.sum() - 1) < 1e-12
    covs = np.array([[[0.0001]], [[0.0009]]])
    pr = np.array([0.5, 0.5])
    vt = rp.volatility_target_scale([1.0], covs, pr, 0.2)
    vol = np.sqrt(252 * (0.5 * 0.0001 + 0.5 * 0.0009))
    assert abs(vt["unscaled_vol"] - vol) < 1e-12 and abs(vt["raw_scale"] - 0.2 / vol) < 1e-12 and 0.25 <= vt["scale"] <= 1.5
    with pytest.raises(ValueError):
        rp.volatility_target_scale([0.0], covs, pr, 0.2)


# ----------------------------------------------------------------------------------------------------------------------------------------------- retrain and urgency
def test_retrain_signal_rules_and_causal_path():
    m = np.array([0.1, 0.2, 0.6, 0.7, 0.8])
    r = rp.retrain_signal(m, threshold=0.5, persistence=3)
    assert r.action == "propose" and r.consecutive == 3 and r.kind == "recommendation"
    assert rp.retrain_signal(m, threshold=0.5, persistence=4).action == "watch"
    assert rp.retrain_signal(m, threshold=0.5, persistence=3, cooldown_days=21, days_since_last=5).action == "watch"
    assert rp.retrain_signal(m, threshold=0.5, persistence=3, cooldown_days=21, days_since_last=21).action == "propose"
    assert rp.retrain_signal(np.array([0.05, 0.1]), threshold=0.5).action == "none"
    rng = np.random.default_rng(7)
    mm = rng.random(60)
    path = rp.retrain_signal_path(mm, threshold=0.6, persistence=2)
    mm2 = mm.copy()
    mm2[30:] = rng.random(30)
    path2 = rp.retrain_signal_path(mm2, threshold=0.6, persistence=2)
    assert path[:30] == path2[:30]
    for bad in ([], [1.2], [np.nan], [-0.5]):
        with pytest.raises(ValueError):
            rp.retrain_signal(bad)
    for kw in ({"threshold": 0.0}, {"persistence": 0}, {"cooldown_days": -1}):
        with pytest.raises(ValueError):
            rp.retrain_signal([0.5], **kw)


def test_execution_urgency_formula_monotonicity_bounds_and_validation():
    p = np.array([0.7, 0.3])
    u = rp.execution_urgency(0.4, p, urgency_by_regime=[1.0, 0.5], side="derisk", sensitivity=1.0)
    assert abs(u.multiplier - (0.7 * 1.0 + 0.3 * 0.5) * 1.4) < 1e-12
    a = rp.execution_urgency(0.4, side="add_risk", sensitivity=1.0)
    assert abs(a.multiplier - 0.8) < 1e-12
    cps = np.linspace(0, 1, 11)
    d = [rp.execution_urgency(c, side="derisk", sensitivity=2.0).multiplier for c in cps]
    ad = [rp.execution_urgency(c, side="add_risk", sensitivity=2.0).multiplier for c in cps]
    assert np.all(np.diff(d) >= 0) and np.all(np.diff(ad) <= 0) and min(d) >= 0.5 and max(d) <= 2.0 and min(ad) >= 0.5
    assert rp.execution_urgency(1.0, side="derisk", sensitivity=5.0).multiplier == 2.0
    assert rp.execution_urgency(0.9, side="neutral").multiplier == 1.0
    for kw in ({"change_prob": 1.1}, {"change_prob": float("nan")}, {"side": "x"}, {"sensitivity": -1.0}, {"bounds": (0.0, 2.0)}):
        with pytest.raises(ValueError):
            rp.execution_urgency(**{"change_prob": 0.3, **kw})


# ----------------------------------------------------------------------------------------------------------------------------------------------- the contract
def test_filtered_path_policies_use_only_the_last_row_and_do_not_leak_future():
    rng = np.random.default_rng(8)
    P = rng.dirichlet([2, 2], size=100)
    path = rb.RegimePath(P, "filtered", "estimated_before")
    a = rp.risk_scale(path.as_of(60), [1.0, 0.3]).scale
    P2 = P.copy()
    P2[61:] = rng.dirichlet([1, 1], size=39)
    b = rp.risk_scale(rb.RegimePath(P2, "filtered", "estimated_before").as_of(60), [1.0, 0.3]).scale
    assert a == b
    sm = rb.RegimePath(P, "smoothed", "known")
    with pytest.raises(rb.LookAheadError):
        rp.risk_scale(sm, [1.0, 0.3])
    # entropy/uncertainty are descriptive and accept any path, as documented (they do not drive a decision)
    assert rp.regime_uncertainty(sm)["entropy"].shape == (100,)


def test_a_bare_array_bypasses_the_realtime_check_by_design_so_the_api_must_always_wrap_in_regimepath():
    """Documented behaviour: plain arrays are trusted ('the caller asserts it is real-time'). Pin that this is the contract, so that the API/UI never feeds smoothed arrays directly."""
    P = np.array([[0.2, 0.8]])
    assert abs(rp.risk_scale(P, [1.0, 0.4]).scale - (0.2 * 1.0 + 0.8 * 0.4)) < 1e-12
