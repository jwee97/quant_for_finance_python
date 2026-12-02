"""Particle filters (``src/models/regime_smc.py``) against the exact Kalman filter, the exact HMM filter, and a fine-grid filter, with Monte Carlo error bounds and convergence in N. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pytest

from src.econometrics.statespace import StateSpace
from src.models import regime_hmm as rh
from src.models import regime_smc as smc


def _lg(seed=0, T=80):
    rng = np.random.default_rng(seed)
    F, H, Q, R = [[0.9]], [[1.0]], [[0.3]], [[0.5]]
    x = np.zeros(T)
    x[0] = rng.normal(0, 1)
    for t in range(1, T):
        x[t] = 0.9 * x[t - 1] + rng.normal(0, np.sqrt(0.3))
    y = x + rng.normal(0, np.sqrt(0.5), T)
    model = smc.LinearGaussianModel(F, H, Q, R, [0.0], [[1.0]])
    ref = StateSpace(T=F, Z=H, H=R, Q=Q, a0=[0.0], P0=[[1.0]]).filter(y)
    return y, model, ref


@pytest.mark.parametrize("method", ["bootstrap", "auxiliary"])
def test_loglik_and_filtered_mean_agree_with_the_kalman_filter_within_monte_carlo_error(method):
    y, model, ref = _lg()
    lls, errs = [], []
    for seed in range(12):
        r = smc.particle_filter(y, model, 2000, method=method, seed=seed)
        lls.append(r.loglik)
        errs.append(np.abs(r.filtered_mean[:, 0] - ref.filtered_state[:, 0]).mean())
    lls = np.array(lls)
    se = lls.std(ddof=1) / np.sqrt(len(lls))
    assert abs(lls.mean() - ref.loglik) < 4 * se + 0.05                                   # the log of an unbiased estimate is biased by ~ var/2, which is tiny here
    assert np.mean(errs) < 0.03
    assert r.kind == "filtered"


def test_the_likelihood_estimate_is_unbiased_on_the_natural_scale():
    y, model, ref = _lg(1, 25)
    est = np.array([np.exp(smc.particle_filter(y, model, 200, seed=s).loglik - ref.loglik) for s in range(400)])
    assert abs(est.mean() - 1.0) < 4 * est.std(ddof=1) / np.sqrt(len(est)) + 1e-3


def test_error_shrinks_like_one_over_root_n():
    y, model, ref = _lg(2, 60)
    def rmse(N):
        e = [np.mean((smc.particle_filter(y, model, N, seed=s).filtered_mean[:, 0] - ref.filtered_state[:, 0]) ** 2) for s in range(16)]
        return np.sqrt(np.mean(e))
    sizes = np.array([100, 400, 1600, 6400])
    r = np.array([rmse(n) for n in sizes])
    slope = np.polyfit(np.log(sizes), np.log(r), 1)[0]
    assert -0.75 < slope < -0.3 and r[-1] < r[0] / 3                                       # theory: -0.5


def test_two_dimensional_linear_gaussian_model_matches_the_kalman_filter():
    rng = np.random.default_rng(3)
    F = np.array([[0.8, 0.1], [0.0, 0.7]])
    H = np.array([[1.0, 0.5]])
    Q = np.diag([0.2, 0.1])
    R = np.array([[0.4]])
    x = np.zeros(2)
    y = []
    for _ in range(60):
        x = F @ x + rng.multivariate_normal([0, 0], Q)
        y.append(H @ x + rng.normal(0, np.sqrt(0.4)))
    y = np.array(y)
    ref = StateSpace(T=F, Z=H, H=R, Q=Q, a0=np.zeros(2), P0=np.eye(2)).filter(y)
    r = smc.particle_filter(y, smc.LinearGaussianModel(F, H, Q, R, np.zeros(2), np.eye(2)), 4000, seed=1)
    assert abs(r.loglik - ref.loglik) < 1.0
    assert np.abs(r.filtered_mean - ref.filtered_state).mean() < 0.06


@pytest.mark.parametrize("method", ["bootstrap", "auxiliary"])
def test_discrete_regime_model_matches_the_exact_hmm_filter(method):
    A = np.array([[0.95, 0.05], [0.1, 0.9]])
    pi = np.array([0.6, 0.4])
    mu, sig = np.array([0.0, 0.0]), np.array([1.0, 3.0])
    s, y = rh.simulate_hmm(200, pi, A, mu, sig, seed=4)
    var = sig ** 2
    log_b = -0.5 * (np.log(2 * np.pi * var)[None, :] + y[:, None] ** 2 / var[None, :])
    alpha, logc, ll, *_ = rh.forward(log_b, pi, A)
    r = smc.particle_filter(y, smc.HMMModel(pi, A, mu, sig), 20000, method=method, seed=2)
    assert np.abs(r.regime_probs - alpha).max() < 0.06 and np.abs(r.regime_probs - alpha).mean() < 0.01
    assert abs(r.loglik - ll) < 0.5


def test_regime_probability_error_falls_with_n_on_the_discrete_model():
    A = np.array([[0.95, 0.05], [0.1, 0.9]])
    pi = np.array([0.5, 0.5])
    mu, sig = np.zeros(2), np.array([1.0, 3.0])
    s, y = rh.simulate_hmm(120, pi, A, mu, sig, seed=5)
    var = sig ** 2
    alpha = rh.forward(-0.5 * (np.log(2 * np.pi * var)[None, :] + y[:, None] ** 2 / var[None, :]), pi, A)[0]
    err = lambda N: np.mean([np.abs(smc.particle_filter(y, smc.HMMModel(pi, A, mu, sig), N, seed=k).regime_probs - alpha).mean() for k in range(10)])
    assert err(8000) < err(200) / 3


def test_the_stochastic_volatility_filter_matches_the_grid_filter():
    m = smc.SVModel(-1.0, 0.95, 0.25)
    rng = np.random.default_rng(6)
    h = np.empty(150)
    h[0] = rng.normal(-1.0, 0.25 / np.sqrt(1 - 0.95 ** 2))
    for t in range(1, 150):
        h[t] = -1.0 + 0.95 * (h[t - 1] + 1.0) + 0.25 * rng.normal()
    y = np.exp(h / 2) * rng.normal(size=150)
    ref = smc.grid_filter(y, m, M=500)
    for method in ("bootstrap", "auxiliary"):
        lls = [smc.particle_filter(y, m, 3000, method=method, seed=s) for s in range(6)]
        assert abs(np.mean([r.loglik for r in lls]) - ref["loglik"]) < 1.0
        assert np.abs(np.mean([r.filtered_mean[:, 0] for r in lls], axis=0) - ref["mean_h"]).mean() < 0.06


def test_regime_switching_particle_filter_matches_the_exact_grid_filter():
    m = smc.RegimeSVModel([-2.0, 0.5], [0.9, 0.9], [0.15, 0.2], [[0.97, 0.03], [0.05, 0.95]], [0.5, 0.5])
    rng = np.random.default_rng(7)
    p = m.init_sample(1, rng)
    y = []
    s_true = []
    for t in range(200):
        if t > 0:
            p = m.transition(p, t, rng)
        s_true.append(int(p[0, 0]))
        y.append(np.exp(p[0, 1] / 2) * rng.normal())
    y = np.array(y)
    ref = smc.grid_filter(y, m, M=300)
    runs = [smc.particle_filter(y, m, 4000, seed=s) for s in range(5)]
    probs = np.mean([r.regime_probs for r in runs], axis=0)
    assert np.abs(probs - ref["regime_probs"]).mean() < 0.03
    assert abs(np.mean([r.loglik for r in runs]) - ref["loglik"]) < 1.5
    assert np.allclose(runs[0].regime_probs.sum(1), 1.0)


def test_filtered_outputs_up_to_t_do_not_depend_on_later_observations():
    y, model, _ = _lg(3, 100)
    y2 = y.copy()
    y2[60:] += 5.0
    for method in ("bootstrap", "auxiliary"):
        a = smc.particle_filter(y, model, 500, method=method, seed=9)
        b = smc.particle_filter(y2, model, 500, method=method, seed=9)
        np.testing.assert_array_equal(a.filtered_mean[:60], b.filtered_mean[:60])
        np.testing.assert_array_equal(a.log_pred[:60], b.log_pred[:60])
        assert not np.array_equal(a.filtered_mean[60:], b.filtered_mean[60:])


def test_resampling_is_triggered_by_the_ess_and_a_threshold_of_zero_never_resamples():
    y, model, _ = _lg(4, 60)
    never = smc.particle_filter(y, model, 300, ess_threshold=0.0, seed=1)
    always = smc.particle_filter(y, model, 300, ess_threshold=1.0, seed=1)
    some = smc.particle_filter(y, model, 300, ess_threshold=0.5, seed=1)
    assert not never.resampled.any() and always.resampled.all() and 0 < some.resampled.sum() < len(y)
    assert never.ess[-1] < never.ess[0]                                                    # without resampling the weights degenerate
    assert np.all(some.ess[~some.resampled] >= 150 - 1e-9)                                  # steps that did not resample had ESS above the threshold


@pytest.mark.parametrize("scheme", ["multinomial", "systematic", "stratified", "residual"])
def test_resampling_schemes_are_unbiased_and_return_n_indices(scheme):
    w = np.array([0.5, 0.3, 0.15, 0.05])
    N = 4
    rng = np.random.default_rng(10)
    counts = np.zeros(4)
    reps = 20000
    for _ in range(reps):
        idx = smc.resample_indices(w, rng, scheme)
        assert len(idx) == N
        counts += np.bincount(idx, minlength=4)
    np.testing.assert_allclose(counts / reps / N, w, atol=0.01)


def test_systematic_counts_are_within_one_of_n_times_the_weight():
    w = np.random.default_rng(11).dirichlet(np.ones(50))
    c = np.bincount(smc.resample_indices(w, np.random.default_rng(1), "systematic"), minlength=50)
    assert np.all(c >= np.floor(50 * w) - 1e-9) and np.all(c <= np.ceil(50 * w) + 1e-9)


def test_reproducible_and_validated():
    y, model, _ = _lg(5, 30)
    a, b = smc.particle_filter(y, model, 200, seed=3), smc.particle_filter(y, model, 200, seed=3)
    np.testing.assert_array_equal(a.filtered_mean, b.filtered_mean)
    with pytest.raises(ValueError, match="method"):
        smc.particle_filter(y, model, 200, method="x")
    with pytest.raises(ValueError, match="10 particles"):
        smc.particle_filter(y, model, 5)
    with pytest.raises(ValueError, match="missing"):
        smc.particle_filter(np.append(y, np.nan), model, 100)
    with pytest.raises(ValueError):
        smc.SVModel(0, 1.2, 0.1)
    with pytest.raises(ValueError):
        smc.resample_indices([0.5, 0.5], np.random.default_rng(0), "bad")
