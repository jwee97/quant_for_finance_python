"""Independent verification of the particle filters (``src/models/regime_smc.py``): own Kalman filter, own HMM forward recursion, own grid filter; unbiasedness of the likelihood estimate;
resampling schemes; causality under a fixed seed; edge cases."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from scipy.special import logsumexp

from src.models import regime_smc as smc


# ----------------------------------------------------------------------------------------------------------------------------------------------- references
def kalman_1d(y, F, c, Q, H, R, m0, P0):
    """x_1 ~ N(m0, P0) (before y_1); x_t = F x_{t-1} + c + w."""
    m, P, ll, means = m0, P0, 0.0, []
    for t, yt in enumerate(y):
        if t > 0:
            m, P = F * m + c, F * P * F + Q
        S = H * P * H + R
        v = yt - H * m
        ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
        K = P * H / S
        m, P = m + K * v, (1 - K * H) * P
        means.append(m)
    return ll, np.array(means)


def hmm_forward_plain(y, pi, A, mu, sd):
    a = pi * stats.norm.pdf(y[0], mu, sd)
    ll = np.log(a.sum())
    a /= a.sum()
    out = [a.copy()]
    for t in range(1, len(y)):
        a = (a @ A) * stats.norm.pdf(y[t], mu, sd)
        ll += np.log(a.sum())
        a /= a.sum()
        out.append(a.copy())
    return ll, np.array(out)


def sv_grid(y, mu, phi, sig, M=1500, width=8.0):
    """Own implementation of the exact filter for the SV model by quadrature (trapezoid weights)."""
    sd = sig / np.sqrt(1 - phi ** 2)
    g = np.linspace(mu - width * sd, mu + width * sd, M)
    dg = g[1] - g[0]
    ker = stats.norm.pdf(g[None, :], mu + phi * (g[:, None] - mu), sig)         # ker[h', h]
    p = stats.norm.pdf(g, mu, sd)
    ll, means = 0.0, []
    for t, yt in enumerate(y):
        if t > 0:
            p = (p @ ker) * dg
        p = p * stats.norm.pdf(yt, 0.0, np.exp(g / 2))
        z = p.sum() * dg
        ll += np.log(z)
        p = p / z
        means.append((p * g).sum() * dg)
    return ll, np.array(means)


# ----------------------------------------------------------------------------------------------------------------------------------------------- Kalman
@pytest.mark.parametrize("method,scheme", [("bootstrap", "systematic"), ("bootstrap", "residual"), ("auxiliary", "stratified"), ("auxiliary", "multinomial")])
def test_particle_filter_matches_exact_kalman_loglik_and_mean_within_mc_error(method, scheme):
    rng = np.random.default_rng(0)
    F, c, Q, H, R, m0, P0 = 0.85, 0.1, 0.4, 1.0, 0.6, 0.5, 1.5
    x, y = rng.normal(m0, np.sqrt(P0)), []
    for t in range(40):
        if t:
            x = F * x + c + rng.normal(0, np.sqrt(Q))
        y.append(H * x + rng.normal(0, np.sqrt(R)))
    y = np.array(y)
    ll, means = kalman_1d(y, F, c, Q, H, R, m0, P0)
    model = smc.LinearGaussianModel([[F]], [[H]], [[Q]], [[R]], [m0], [[P0]], c=[c])
    lls, ms = [], []
    for s in range(12):
        r = smc.particle_filter(y, model, 4000, method=method, scheme=scheme, seed=s)
        lls.append(r.loglik)
        ms.append(r.filtered_mean[:, 0])
    lls = np.array(lls)
    se = lls.std(ddof=1) / np.sqrt(len(lls))
    assert abs(lls.mean() - ll) < 4 * se + 0.05, (lls.mean(), ll, se)
    assert np.abs(np.mean(ms, 0) - means).max() < 0.1
    assert r.kind == "filtered"


def test_likelihood_estimate_is_unbiased_on_the_natural_scale_bootstrap_and_auxiliary():
    rng = np.random.default_rng(1)
    F, c, Q, H, R, m0, P0 = 0.7, 0.0, 0.5, 1.0, 0.5, 0.0, 1.0
    y = rng.normal(0, 1.2, 8)
    ll, _ = kalman_1d(y, F, c, Q, H, R, m0, P0)
    model = smc.LinearGaussianModel([[F]], [[H]], [[Q]], [[R]], [m0], [[P0]])
    for method in ("bootstrap", "auxiliary"):
        ratios = np.array([np.exp(smc.particle_filter(y, model, 30, method=method, seed=s).loglik - ll) for s in range(1500)])
        se = ratios.std(ddof=1) / np.sqrt(len(ratios))
        assert abs(ratios.mean() - 1) < 4.5 * se, (method, ratios.mean(), se)
        assert ratios.std() > 0.03                                            # N=30 is genuinely noisy, so the test has power


def test_rmse_declines_with_particle_count_roughly_like_n_to_minus_half():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1.3, 25)
    F, Q, H, R, m0, P0 = 0.9, 0.3, 1.0, 0.5, 0.0, 1.0
    ll, means = kalman_1d(y, F, 0.0, Q, H, R, m0, P0)
    model = smc.LinearGaussianModel([[F]], [[H]], [[Q]], [[R]], [m0], [[P0]])
    errs = {}
    for N in (100, 400, 1600):
        e = [np.sqrt(np.mean((smc.particle_filter(y, model, N, seed=s).filtered_mean[:, 0] - means) ** 2)) for s in range(20)]
        errs[N] = np.mean(e)
    slope = np.polyfit(np.log([100, 400, 1600]), np.log([errs[n] for n in (100, 400, 1600)]), 1)[0]
    assert -0.8 < slope < -0.3, (slope, errs)


def test_two_dimensional_linear_gaussian_matches_kalman_in_both_components():
    rng = np.random.default_rng(3)
    F = np.array([[0.9, 0.2], [0.0, 0.7]])
    Q = np.diag([0.3, 0.2])
    H = np.array([[1.0, 0.5]])
    R = np.array([[0.4]])
    m0, P0 = np.zeros(2), np.eye(2)
    y = rng.normal(0, 1, 30)
    # own multivariate Kalman
    m, P, ll = m0, P0, 0.0
    ms = []
    for t, yt in enumerate(y):
        if t:
            m, P = F @ m, F @ P @ F.T + Q
        S = H @ P @ H.T + R
        v = yt - H @ m
        ll += float(-0.5 * (np.log(2 * np.pi * S[0, 0]) + v[0] ** 2 / S[0, 0]))
        K = P @ H.T / S[0, 0]
        m, P = m + (K @ v), P - K @ H @ P
        ms.append(m)
    ms = np.array(ms)
    model = smc.LinearGaussianModel(F, H, Q, R, m0, P0)
    runs = [smc.particle_filter(y, model, 20000, seed=s) for s in range(24)]
    lls = np.array([r.loglik for r in runs])
    assert abs(lls.mean() - ll) < 4 * lls.std(ddof=1) / np.sqrt(len(lls)) + 0.02
    M = np.array([r.filtered_mean for r in runs])
    se = M.std(0, ddof=1) / np.sqrt(len(runs))
    assert np.all(np.abs(M.mean(0) - ms) < 4.5 * se + 0.01)


# ----------------------------------------------------------------------------------------------------------------------------------------------- HMM, SV
def test_particle_filter_regime_probabilities_match_the_exact_hmm_filter():
    pi, A = np.array([0.5, 0.5]), np.array([[0.93, 0.07], [0.12, 0.88]])
    mu, sd = np.array([0.0, 0.0]), np.array([1.0, 2.5])
    rng = np.random.default_rng(5)
    y = np.concatenate([rng.normal(0, 1, 40), rng.normal(0, 2.5, 40), rng.normal(0, 1, 20)])
    ll, ex = hmm_forward_plain(y, pi, A, mu, sd)
    m = smc.HMMModel(pi, A, mu, sd)
    for method in ("bootstrap", "auxiliary"):
        r = smc.particle_filter(y, m, 20000, method=method, seed=6)
        assert np.abs(r.regime_probs - ex).max() < 0.03, method
        assert abs(r.loglik - ll) < 0.5


def test_stochastic_volatility_matches_an_independent_grid_filter():
    rng = np.random.default_rng(7)
    mu, phi, sig = -1.0, 0.9, 0.3
    h = [rng.normal(mu, sig / np.sqrt(1 - phi ** 2))]
    for _ in range(59):
        h.append(mu + phi * (h[-1] - mu) + sig * rng.normal())
    y = np.exp(np.array(h) / 2) * rng.normal(size=60)
    ll, means = sv_grid(y, mu, phi, sig)
    m = smc.SVModel(mu, phi, sig)
    lls, ms = [], []
    for s in range(8):
        r = smc.particle_filter(y, m, 6000, seed=s)
        lls.append(r.loglik)
        ms.append(r.filtered_mean[:, 0])
    assert abs(np.mean(lls) - ll) < 4 * np.std(lls, ddof=1) / np.sqrt(8) + 0.1
    assert np.abs(np.mean(ms, 0) - means).max() < 0.12
    # the module's own grid filter agrees with mine
    g = smc.grid_filter(y, m)
    assert abs(g["loglik"] - ll) < 0.05


# ----------------------------------------------------------------------------------------------------------------------------------------------- resampling
@pytest.mark.parametrize("scheme", ["systematic", "stratified", "residual", "multinomial"])
def test_every_resampling_scheme_is_unbiased_and_has_bounded_offspring(scheme):
    w = np.array([0.5, 0.2, 0.15, 0.1, 0.04, 0.01])
    N = len(w)
    rng = np.random.default_rng(8)
    counts = np.zeros(N)
    reps = 20000
    for _ in range(reps):
        idx = smc.resample_indices(w, rng, scheme)
        assert len(idx) == N and idx.min() >= 0 and idx.max() < N
        counts += np.bincount(idx, minlength=N)
    exp = N * w
    se = np.sqrt(N * w * (1 - w) / reps)
    assert np.all(np.abs(counts / reps - exp) < 5 * se + 1e-3), (scheme, counts / reps, exp)
    if scheme in ("systematic", "stratified", "residual"):
        idx = smc.resample_indices(w, np.random.default_rng(0), scheme)
        c = np.bincount(idx, minlength=N)
        assert np.all(np.abs(c - exp) < 1.0 + 1e-9)                              # |count - N w| < 1: the low-variance property


def test_resampling_with_degenerate_weights_and_bad_scheme():
    rng = np.random.default_rng(0)
    for scheme in ("systematic", "stratified", "residual", "multinomial"):
        idx = smc.resample_indices(np.array([0.0, 0.0, 1.0, 0.0]), rng, scheme)
        assert set(idx.tolist()) == {2}
    with pytest.raises(ValueError):
        smc.resample_indices(np.ones(4) / 4, rng, "bogus")


def test_ess_threshold_extremes():
    rng = np.random.default_rng(9)
    y = rng.normal(0, 1, 30)
    model = smc.LinearGaussianModel([[0.9]], [[1.0]], [[0.3]], [[0.5]], [0.0], [[1.0]])
    never = smc.particle_filter(y, model, 300, ess_threshold=0.0)
    always = smc.particle_filter(y, model, 300, ess_threshold=1.0)
    assert never.resampled.sum() == 0 and always.resampled.all()
    assert abs(smc.ess_of(np.log(np.ones(10) / 10)) - 10) < 1e-12 and abs(smc.ess_of(np.log([1.0, 1e-300, 1e-300])) - 1) < 1e-9


# ----------------------------------------------------------------------------------------------------------------------------------------------- causality, validation
@pytest.mark.parametrize("method", ["bootstrap", "auxiliary"])
@pytest.mark.parametrize("scheme", ["systematic", "residual", "multinomial"])
def test_filtered_outputs_up_to_t_are_bit_identical_when_the_future_is_rewritten_under_the_same_seed(method, scheme):
    rng = np.random.default_rng(10)
    x = rng.normal(0, 1, 90)
    y = x.copy()
    y[50:] = rng.normal(5, 3, 40)
    m = smc.RegimeSVModel([-1.0, 0.5], [0.9, 0.9], [0.2, 0.2], [[0.97, 0.03], [0.05, 0.95]], [0.5, 0.5])
    a = smc.particle_filter(x, m, 500, method=method, scheme=scheme, seed=3)
    b = smc.particle_filter(y, m, 500, method=method, scheme=scheme, seed=3)
    for f in ("filtered_mean", "filtered_var", "regime_probs", "ess", "log_pred"):
        assert np.array_equal(getattr(a, f)[:50], getattr(b, f)[:50]), f
    assert not np.array_equal(a.filtered_mean[60:], b.filtered_mean[60:])


def test_validation_and_extreme_inputs():
    m = smc.SVModel(-1.0, 0.9, 0.3)
    y = np.random.default_rng(11).normal(0, 1, 30)
    for kw in ({"N": 5}, {"method": "x"}, {"ess_threshold": 1.5}, {"ess_threshold": -0.1}):
        with pytest.raises(ValueError):
            smc.particle_filter(y, m, **{"N": 100, **kw})
    for bad in (np.nan, np.inf):
        yy = y.copy()
        yy[3] = bad
        with pytest.raises(ValueError):
            smc.particle_filter(yy, m, 100)
    with pytest.raises(ValueError):
        smc.SVModel(0, 1.0, 0.3)
    with pytest.raises(ValueError):
        smc.RegimeSVModel([0, 0], [0.9, 1.0], [0.2, 0.2], [[0.9, 0.1], [0.1, 0.9]], [0.5, 0.5])
    # a constant zero series (log y^2 = -inf in log-vol regressions) is fine for the density-based filter
    r = smc.particle_filter(np.zeros(40), m, 200, seed=1)
    assert np.isfinite(r.loglik) and np.isfinite(r.filtered_mean).all()
    # an outlier of 1e5 on a model with unit scale
    yy = y.copy()
    yy[10] = 1e5
    r = smc.particle_filter(yy, m, 500, seed=1)
    assert np.isfinite(r.loglik) and np.isfinite(r.filtered_mean).all()


@pytest.mark.xfail(strict=True, reason="DEFECT (low/medium): SVModel.obs_logpdf computes float(y)**2 in Python floats; a finite |y| > ~1e154 raises OverflowError instead of a clean ValueError. "
                   "Through /api/regimes/bayes/smc this is an unhandled exception (HTTP 500) on a finite, validated-as-OK series.")
def test_extreme_outlier_beyond_overflow_does_not_produce_nan_filter():
    """exp(-h) * y^2 overflows for |y| ~ 1e160: every particle gets weight -inf, the normaliser is -inf and the output turns NaN silently."""
    m = smc.SVModel(-1.0, 0.9, 0.3)
    y = np.random.default_rng(12).normal(0, 1, 30)
    y[10] = 1e160
    try:
        r = smc.particle_filter(y, m, 300, seed=1)
    except (ValueError, FloatingPointError):
        return                                                            # a clean refusal is acceptable
    assert np.isfinite(r.filtered_mean).all() and np.isfinite(r.loglik)
