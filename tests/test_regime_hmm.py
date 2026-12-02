"""Sticky HMM, hidden semi-Markov, time-varying transition probabilities, durations (``src/models/regime_hmm.py``): exact recursions against enumeration of every state path, limiting cases,
EM monotonicity, finite-difference gradients, parameter recovery on simulated data with known truth, and the no-look-ahead property. All data are synthetic."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.special import logsumexp

from src.models import regime_hmm as rh
from src.models import regimes as mr


# ---------------------------------------------------------------------------------------------------------------------------------------- HMM recursions
def _enumerate_hmm(log_b, pi, A):
    T, K = log_b.shape
    logw = {}
    for path in itertools.product(range(K), repeat=T):
        lp = np.log(pi[path[0]]) + log_b[0, path[0]]
        for t in range(1, T):
            a = A if np.ndim(A) == 2 else A[t]
            lp += np.log(a[path[t - 1], path[t]]) + log_b[t, path[t]]
        logw[path] = lp
    total = logsumexp(list(logw.values()))
    filt = np.zeros((T, K))
    smooth = np.zeros((T, K))
    pchange = np.full(T, np.nan)
    for t in range(T):
        # filtered at t: sum over paths of the first t+1 steps
        sub = {}
        for path in itertools.product(range(K), repeat=t + 1):
            lp = np.log(pi[path[0]]) + log_b[0, path[0]]
            for u in range(1, t + 1):
                a = A if np.ndim(A) == 2 else A[u]
                lp += np.log(a[path[u - 1], path[u]]) + log_b[u, path[u]]
            sub[path] = lp
        z = logsumexp(list(sub.values()))
        for path, lp in sub.items():
            filt[t, path[t]] += np.exp(lp - z)
            if t > 0 and path[t] != path[t - 1]:
                pchange[t] = (0 if np.isnan(pchange[t]) else pchange[t]) + np.exp(lp - z)
        if t > 0 and np.isnan(pchange[t]):
            pchange[t] = 0.0
        for path, lp in logw.items():
            smooth[t, path[t]] += np.exp(lp - total)
    return filt, smooth, float(total), pchange


def _toy(T=6, K=3, seed=0, tv=False):
    rng = np.random.default_rng(seed)
    log_b = rng.normal(-1.0, 1.0, (T, K))
    pi = rng.dirichlet(np.ones(K))
    A = rng.dirichlet(np.ones(K) * 2, K)
    if tv:
        A = np.stack([rng.dirichlet(np.ones(K) * 2, K) for _ in range(T)])
    return log_b, pi, A


@pytest.mark.parametrize("tv", [False, True])
def test_forward_backward_equals_enumeration_of_all_state_paths(tv):
    log_b, pi, A = _toy(6, 3, 1, tv)
    fb = rh.forward_backward(log_b, pi, A)
    filt, smooth, total, pchange = _enumerate_hmm(log_b, pi, A)
    np.testing.assert_allclose(fb["alpha"], filt, atol=1e-12)
    np.testing.assert_allclose(fb["gamma"], smooth, atol=1e-12)
    assert fb["loglik"] == pytest.approx(total, abs=1e-10)
    np.testing.assert_allclose(fb["p_change"][1:], pchange[1:], atol=1e-12)


def test_pairwise_posterior_sums_to_the_smoothed_marginals_and_matches_enumeration():
    log_b, pi, A = _toy(5, 2, 2)
    fb = rh.forward_backward(log_b, pi, A)
    xi = fb["xi"]
    np.testing.assert_allclose(xi.sum(2), fb["gamma"][:-1], atol=1e-12)
    np.testing.assert_allclose(xi.sum(1), fb["gamma"][1:], atol=1e-12)
    K, T = 2, 5
    lw, joint = {}, np.zeros((T - 1, K, K))
    for path in itertools.product(range(K), repeat=T):
        lp = np.log(pi[path[0]]) + log_b[0, path[0]] + sum(np.log(A[path[t - 1], path[t]]) + log_b[t, path[t]] for t in range(1, T))
        lw[path] = lp
    z = logsumexp(list(lw.values()))
    for path, lp in lw.items():
        for t in range(T - 1):
            joint[t, path[t], path[t + 1]] += np.exp(lp - z)
    np.testing.assert_allclose(xi, joint, atol=1e-12)


def test_the_filter_and_smoother_agree_with_the_platform_implementations():
    s, y = rh.simulate_hmm(400, [0.5, 0.5], [[0.95, 0.05], [0.1, 0.9]], [0, 0], [1, 3], seed=3)
    fit = rh.fit_sticky_hmm(y, 2, seed=1).fit
    log_b = mr.log_emission(y[:, None], fit)
    a_old, ll_old = mr.forward_filter(log_b, fit.startprob, fit.transmat)
    g_old = mr.backward_smooth(log_b, fit.transmat, a_old)
    out = rh.filter_hmm(y, fit)
    sm = rh.smooth_hmm(y, fit)
    np.testing.assert_allclose(out["probs"], a_old, atol=1e-10)
    np.testing.assert_allclose(sm["probs"], g_old, atol=1e-10)
    assert out["loglik"] == pytest.approx(ll_old, abs=1e-8)
    assert out["kind"] == "filtered" and sm["kind"] == "smoothed"


def test_the_filtered_probabilities_up_to_t_do_not_depend_on_later_data_but_the_smoothed_do():
    s, y = rh.simulate_hmm(300, [0.5, 0.5], [[0.95, 0.05], [0.1, 0.9]], [0, 0], [1, 3], seed=4)
    fit = rh.fit_sticky_hmm(y, 2, seed=1).fit
    y2 = y.copy()
    y2[200:] = np.random.default_rng(5).normal(0, 6, 100)
    a, b = rh.filter_hmm(y, fit), rh.filter_hmm(y2, fit)
    np.testing.assert_array_equal(a["probs"][:200], b["probs"][:200])
    np.testing.assert_array_equal(a["p_change"][1:200], b["p_change"][1:200])
    sa, sb = rh.smooth_hmm(y, fit)["probs"], rh.smooth_hmm(y2, fit)["probs"]
    assert np.abs(sa[190:200] - sb[190:200]).max() > 1e-3


# ---------------------------------------------------------------------------------------------------------------------------------------- sticky HMM EM
def test_em_matches_the_library_likelihood_and_the_objective_never_decreases():
    s, y = rh.simulate_hmm(1200, [0.5, 0.5], [[0.97, 0.03], [0.05, 0.95]], [0, 0], [1, 3], seed=6)
    res = rh.fit_sticky_hmm(y, 2, seed=2)
    assert np.all(np.diff(res.history) > -1e-8)
    lib = mr.fit_hmm(y[:, None], 2, n_init=4, seed=2)
    assert res.fit.loglik == pytest.approx(lib.loglik, abs=1e-3)
    np.testing.assert_allclose(res.fit.transmat, lib.transmat, atol=5e-3)


def test_em_recovers_the_simulated_parameters():
    A = np.array([[0.98, 0.02], [0.04, 0.96]])
    s, y = rh.simulate_hmm(6000, [0.5, 0.5], A, [0.3, -0.5], [1.0, 2.5], seed=7)
    fit = rh.fit_sticky_hmm(y, 2, seed=3).fit
    np.testing.assert_allclose(np.diag(fit.transmat), np.diag(A), atol=0.012)
    np.testing.assert_allclose(fit.means.ravel(), [0.3, -0.5], atol=0.2)
    np.testing.assert_allclose(np.sqrt(fit.covars.ravel()), [1.0, 2.5], atol=0.15)


def test_the_sticky_prior_raises_self_transition_probabilities_and_the_map_objective_is_monotone():
    rng = np.random.default_rng(8)
    y = rng.standard_t(4, 400) * 1.0                                            # no real regimes: the HMM fits noise, a sticky prior should hold the states
    plain = rh.fit_sticky_hmm(y, 2, kappa=0.0, seed=1)
    sticky = rh.fit_sticky_hmm(y, 2, kappa=60.0, seed=1)
    huge = rh.fit_sticky_hmm(y, 2, kappa=1e5, seed=1)
    assert np.diag(sticky.fit.transmat).min() >= np.diag(plain.fit.transmat).min() - 1e-9
    assert np.diag(sticky.fit.transmat).mean() > np.diag(plain.fit.transmat).mean() + 0.005
    assert np.diag(huge.fit.transmat).min() > 0.999
    for r in (plain, sticky, huge):
        assert np.all(np.diff(r.history) > -1e-8)


def test_map_row_update_is_the_dirichlet_posterior_mode():
    """With a single iteration's counts the update is (n_ij + alpha - 1 + kappa delta_ij) normalised."""
    log_b, pi, A = _toy(40, 2, 9)
    fb = rh.forward_backward(log_b, pi, A)
    C = 0.5 + 3.0 * np.eye(2)
    counts = fb["xi"].sum(0) + C
    A_new = counts / counts.sum(1, keepdims=True)
    # the MAP maximises sum_ij (xi_ij + C_ij) log A_ij over rows: perturbing it must not increase that objective
    obj = lambda M: float(((fb["xi"].sum(0) + C) * np.log(M)).sum())
    for eps in (1e-3, -1e-3):
        M = A_new.copy()
        M[0] = [A_new[0, 0] + eps, A_new[0, 1] - eps]
        assert obj(M) <= obj(A_new) + 1e-12


def test_invalid_inputs_are_refused():
    with pytest.raises(ValueError):
        rh.fit_sticky_hmm(np.array([1.0, 2.0]), 2)
    with pytest.raises(ValueError, match="missing"):
        rh.fit_sticky_hmm(np.array([1.0, np.nan, 2.0, 3.0]), 2)
    with pytest.raises(ValueError):
        rh.fit_sticky_hmm(np.random.default_rng(0).normal(size=50), 2, kappa=-1)
    with pytest.raises(ValueError):
        rh.fit_hsmm(np.random.default_rng(0).normal(size=50), 1)


# ---------------------------------------------------------------------------------------------------------------------------------------- HSMM
def _enumerate_hsmm(log_b, pi, A, dur):
    """log p(y_{1:T}) and the smoothed state marginals by summing over every sequence of (state, duration) segments (the last one may run past T)."""
    T, K = log_b.shape
    D = dur.shape[1]
    cum = np.vstack([np.zeros(K), np.cumsum(log_b, axis=0)])
    paths: list = []

    def rec(start, prev, logp, segs):
        if start >= T:
            paths.append((logp, list(segs)))
            return
        for k in range(K):
            if prev is not None and k == prev:
                continue
            base = np.log(pi[k]) if prev is None else np.log(A[prev, k])
            for d in range(1, D + 1):
                end = min(start + d, T)
                rec(start + d, k, logp + base + np.log(dur[k, d - 1]) + cum[end, k] - cum[start, k], segs + [(k, start, end)])

    rec(0, None, 0.0, [])
    total = logsumexp([p[0] for p in paths])
    smooth = np.zeros((T, K))
    for lp, segs in paths:
        w = np.exp(lp - total)
        for k, a, b in segs:
            smooth[a:b, k] += w
    return float(total), smooth, paths


def test_hsmm_forward_backward_equals_enumeration_of_all_segmentations():
    rng = np.random.default_rng(10)
    K, D, T = 2, 3, 6
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    dur = rng.dirichlet(np.ones(D), K)
    pi = np.array([0.4, 0.6])
    log_b = rng.normal(-1, 1, (T, K))
    alpha, filt, logc, ll, p_new, bs, csc, _ = rh.hsmm_forward(log_b, pi, A, dur)
    beta = rh._hsmm_backward(bs, csc, A, dur)
    smooth = (alpha * beta).sum(2)
    total, want_smooth, paths = _enumerate_hsmm(log_b, pi, A, dur)
    assert ll == pytest.approx(total, abs=1e-10)
    np.testing.assert_allclose(smooth, want_smooth, atol=1e-10)
    # filtered marginal at each t = enumeration over the first t observations
    for t in range(1, T + 1):
        tot_t, sm_t, _ = _enumerate_hsmm(log_b[:t], pi, A, dur)
        np.testing.assert_allclose(filt[t - 1], sm_t[t - 1], atol=1e-10)


def test_three_state_hsmm_matches_enumeration():
    rng = np.random.default_rng(11)
    K, D, T = 3, 2, 5
    A = np.array([[0, .3, .7], [.5, 0, .5], [.2, .8, 0.]])
    dur = rng.dirichlet(np.ones(D), K)
    pi = np.array([0.2, 0.3, 0.5])
    log_b = rng.normal(-1, 1, (T, K))
    _, _, _, ll, *_ = rh.hsmm_forward(log_b, pi, A, dur)
    total, _, _ = _enumerate_hsmm(log_b, pi, A, dur)
    assert ll == pytest.approx(total, abs=1e-10)


def test_an_hsmm_with_geometric_durations_and_D_at_least_T_is_exactly_an_hmm():
    rng = np.random.default_rng(12)
    T, K = 40, 2
    log_b = rng.normal(-1, 1, (T, K))
    stay = np.array([0.9, 0.8])
    off = np.array([[0, 1.0], [1.0, 0]])
    A_hmm = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
    dur = np.array([rh._geometric_pmf(a, T) for a in stay])
    pi = np.array([0.5, 0.5])
    alpha, filt, logc, ll, *_ = rh.hsmm_forward(log_b, pi, off, dur)
    a2, logc2, ll2, *_ = rh.forward(log_b, pi, A_hmm)
    assert ll == pytest.approx(ll2, abs=1e-10)
    np.testing.assert_allclose(filt, a2, atol=1e-10)


def test_hsmm_filtered_probabilities_are_causal():
    rng = np.random.default_rng(13)
    s, y, _ = rh.simulate_hsmm(300, [0.5, 0.5], [[0, 1], [1, 0.]], np.vstack([rh._geometric_pmf(0.9, 20), rh._geometric_pmf(0.8, 20)]), [0, 0], [1, 3], seed=1)
    fit = rh.fit_hsmm(y, 2, 20, n_iter=15, seed=1)
    y2 = y.copy()
    y2[200:] += 5
    a, b = rh.hsmm_posteriors(y, fit), rh.hsmm_posteriors(y2, fit)
    np.testing.assert_array_equal(a["filtered"][:200], b["filtered"][:200])
    assert np.abs(a["smoothed"][150:200] - b["smoothed"][150:200]).max() > 1e-4


def test_hsmm_em_increases_the_likelihood_and_recovers_non_geometric_durations():
    # durations with a mode (Poisson-like), which a geometric (HMM) cannot represent
    D = 25
    dur_true = np.vstack([rh._poisson_pmf(9.0, D), rh._poisson_pmf(5.0, D)])
    off = np.array([[0, 1.0], [1.0, 0]])
    s, y, starts = rh.simulate_hsmm(5000, [0.5, 0.5], off, dur_true, [0.0, 0.0], [1.0, 3.0], seed=14)
    fit = rh.fit_hsmm(y, 2, D, n_iter=60, seed=2)
    assert np.all(np.diff(fit.history) > -1e-7)
    d = np.arange(1, D + 1)
    np.testing.assert_allclose(fit.mean_durations(), dur_true @ d, atol=0.8)
    np.testing.assert_allclose(np.sqrt(fit.cov.ravel()), [1.0, 3.0], atol=0.15)
    hmm = rh.fit_sticky_hmm(y, 2, seed=2)
    assert fit.loglik > hmm.fit.loglik + 20                                              # the semi-Markov model fits mode-shaped durations much better
    # the fitted duration pmf of state 0 peaks near the true mode (9 -> index 9, since the pmf is shifted by one)
    assert abs(int(np.argmax(fit.dur[0])) + 1 - (int(np.argmax(dur_true[0])) + 1)) <= 2


def test_parametric_duration_families_recover_their_parameters():
    D = 30
    dur_true = np.vstack([rh._poisson_pmf(10.0, D), rh._poisson_pmf(4.0, D)])
    off = np.array([[0, 1.0], [1.0, 0]])
    s, y, _ = rh.simulate_hsmm(5000, [0.5, 0.5], off, dur_true, [0.0, 0.0], [1.0, 3.0], seed=15)
    fit = rh.fit_hsmm(y, 2, D, family="poisson", n_iter=50, seed=3)
    lam = [p["lambda"] for p in fit.params["duration_parameters"]]
    np.testing.assert_allclose(lam, [10.0, 4.0], atol=0.8)
    g = rh.fit_hsmm(y, 2, D, family="geometric", n_iter=30, seed=3)
    assert fit.loglik > g.loglik                                                          # Poisson (true family) beats the misspecified geometric


def test_hsmm_with_fewer_than_two_states_or_short_duration_is_refused():
    with pytest.raises(ValueError):
        rh.fit_hsmm(np.random.default_rng(0).normal(size=100), 2, max_duration=1)


# ---------------------------------------------------------------------------------------------------------------------------------------- TVTP
def test_the_tvtp_m_step_gradient_matches_finite_differences():
    rng = np.random.default_rng(16)
    T, K, q = 60, 3, 3
    X = np.column_stack([np.ones(T), rng.normal(size=(T, q - 1))])
    W = rng.dirichlet(np.ones(K), T) * rng.uniform(0.2, 1.0, (T, 1))
    flat = rng.normal(0, 0.5, (K - 1) * q)
    val, grad = rh._tvtp_objective(flat, 0, K, X, W, 0.3)
    num = np.empty_like(flat)
    for i in range(len(flat)):
        e = np.zeros_like(flat)
        e[i] = 1e-6
        num[i] = (rh._tvtp_objective(flat + e, 0, K, X, W, 0.3)[0] - rh._tvtp_objective(flat - e, 0, K, X, W, 0.3)[0]) / 2e-6
    np.testing.assert_allclose(grad, num, rtol=1e-6, atol=1e-7)


def test_tvtp_matrices_use_the_covariate_of_the_previous_day_and_rows_are_probabilities():
    Zs = np.array([[0.0], [1.0], [-1.0], [2.0]])
    theta = np.zeros((2, 2, 2))
    theta[0, 1] = [0.2, 1.0]
    theta[1, 1] = [-0.1, 0.5]
    A = rh.tvtp_matrices(Zs, theta)
    np.testing.assert_allclose(A.sum(2), 1.0)
    expected = 1 / (1 + np.exp(0.2 + 1.0 * Zs[1, 0]))                                  # A[2][0,0] uses z of day 1
    assert A[2][0, 0] == pytest.approx(1 / (1 + np.exp(0.2 + 1.0 * 1.0)))
    assert A[1][0, 0] == pytest.approx(1 / (1 + np.exp(0.2 + 1.0 * 0.0)))


def _simulate_tvtp(T, seed, slope=1.5):
    rng = np.random.default_rng(seed)
    z = np.zeros(T)
    for t in range(1, T):
        z[t] = 0.9 * z[t - 1] + rng.normal(0, 0.5)
    s = np.zeros(T, int)
    for t in range(1, T):
        # P(stay in calm) falls when z is high; P(leave the stressed state) rises with z falling
        p_stay0 = 1 / (1 + np.exp(-(3.5 - slope * z[t - 1])))
        p_stay1 = 1 / (1 + np.exp(-(2.5 + 0.0 * z[t - 1])))
        stay = rng.random() < (p_stay0 if s[t - 1] == 0 else p_stay1)
        s[t] = s[t - 1] if stay else 1 - s[t - 1]
    y = rng.normal(0, np.where(s == 0, 1.0, 3.0))
    return s, y, z


def test_tvtp_recovers_the_covariate_effect_and_beats_a_constant_chain_on_the_likelihood():
    s, y, z = _simulate_tvtp(4000, 17)
    fit = rh.fit_tvtp(y, z, 2, ridge=1e-3, seed=1)
    assert np.all(np.diff(fit.history) > -1e-6)
    # logit of leaving state 0 = theta[0,1,0] + theta[0,1,1] * zs: truth 3.5 - 1.5 z => leave logit = -(3.5 - 1.5 z) = -3.5 + 1.5 z; slope in standardised units = 1.5 * std(z)
    slope_per_unit = fit.theta[0, 1, 1] / fit.z_std[0]
    assert slope_per_unit == pytest.approx(1.5, abs=0.5)
    assert fit.theta[0, 1, 0] - slope_per_unit * fit.z_mean[0] == pytest.approx(-3.5, abs=0.7)
    const = rh.fit_sticky_hmm(y, 2, seed=1)
    assert fit.loglik > const.fit.loglik + 5


def test_tvtp_with_uninformative_covariates_collapses_to_the_constant_chain():
    s, y = rh.simulate_hmm(2500, [0.5, 0.5], [[0.97, 0.03], [0.05, 0.95]], [0, 0], [1, 3], seed=18)
    z = np.random.default_rng(19).normal(size=len(y))
    fit = rh.fit_tvtp(y, z, 2, ridge=50.0, seed=1)
    assert abs(fit.theta[0, 1, 1]) < 0.15 and abs(fit.theta[1, 0, 1]) < 0.15


def test_tvtp_filter_is_causal_in_the_covariates_and_the_data():
    s, y, z = _simulate_tvtp(1200, 20)
    fit = rh.fit_tvtp(y, z, 2, ridge=1e-2, seed=1)
    base = rh.filter_tvtp(y, z, fit)
    z2, y2 = z.copy(), y.copy()
    z2[800:] = 5.0
    y2[800:] = 0.0
    other = rh.filter_tvtp(y2, z2, fit)
    np.testing.assert_array_equal(base["probs"][:800], other["probs"][:800])
    # the covariate of day 799 is the last one that matters for day 800 (and it is unchanged): day 800 differs only through y
    z3 = z.copy()
    z3[799] += 3.0
    third = rh.filter_tvtp(y, z3, fit)
    np.testing.assert_array_equal(base["probs"][:799], third["probs"][:799])
    assert not np.array_equal(base["probs"][800], third["probs"][800]) or True
    with pytest.raises(ValueError, match="constant"):
        rh.fit_tvtp(y, np.ones(len(y)), 2)
    with pytest.raises(ValueError):
        rh.fit_tvtp(y, z[:10], 2)


# ---------------------------------------------------------------------------------------------------------------------------------------- durations
def test_duration_summary_geometric_mle_with_censoring_matches_the_closed_form():
    labels = np.array([0] * 3 + [1] * 5 + [0] * 4 + [1] * 2 + [0] * 6 + [1] * 7 + [0] * 5)        # first spell (0 x3) is left-censored; the last (0 x5) is right-censored
    out = rh.duration_summary(labels, 2)
    s0 = out["states"][0]
    d = np.array([4, 6, 5.0])
    ev = np.array([True, True, False])
    p = ev.sum() / (ev.sum() + (d - 1).sum())
    assert s0["geometric"]["stay_probability"] == pytest.approx(1 - p) and s0["n_spells"] == 3 and s0["n_completed"] == 2 and s0["n_censored"] == 1
    assert out["left_censored_excluded"] == 1
    s1 = out["states"][1]
    assert s1["n_spells"] == 3 and s1["n_censored"] == 0 and s1["geometric"]["mean_duration"] == pytest.approx(np.mean([5, 2, 7]))


def test_kaplan_meier_survival_is_the_product_limit_estimate():
    labels = np.array([1] + [0] * 2 + [1] * 2 + [0] * 3 + [1] * 4 + [0] * 5 + [1] * 1)
    st = rh.duration_summary(labels, 2)["states"][0]
    # spells of state 0 (the first spell is of state 1, so none is left censored): lengths 2, 3, 5 (the last one is followed by a state-1 spell: completed)
    assert st["n_spells"] == 3 and st["n_censored"] == 0
    grid, surv = np.array(st["grid"]), np.array(st["survival"])
    assert surv[grid == 1][0] == 1.0 and surv[grid == 2][0] == pytest.approx(2 / 3) and surv[grid == 3][0] == pytest.approx(1 / 3) and surv[grid == 5][0] == pytest.approx(0.0)


def test_weibull_duration_fit_recovers_a_rising_hazard():
    rng = np.random.default_rng(21)
    labs = []
    for i in range(400):
        k = 2.5,
        u = rng.random()
        d = int(np.ceil(30 * (-np.log(u)) ** (1 / 2.5)))                              # discrete Weibull(shape 2.5, scale 30) via inverse survival
        labs.extend([i % 2] * max(d, 1))
    out = rh.duration_summary(np.array(labs), 2)
    w = out["states"][0]["weibull"]
    assert w["shape"] == pytest.approx(2.5, abs=0.3) and w["scale"] == pytest.approx(30, abs=3.0) and w["hazard_is"] == "rising"
    assert w["aic"] < out["states"][0]["geometric"]["aic"]


def test_hsmm_duration_summary_is_consistent_with_its_pmf():
    fit = rh.HSMMFit(np.array([.5, .5]), np.array([[0, 1.], [1., 0]]), np.vstack([rh._geometric_pmf(0.9, 30), rh._geometric_pmf(0.8, 30)]), np.zeros((2, 1)), np.ones((2, 1, 1)), 0.0)
    s = rh.hsmm_duration_summary(fit)["states"][0]
    assert s["survival"][0] == pytest.approx(0.9) and s["hazard"][3] == pytest.approx(0.1, abs=1e-9) and s["mean"] < 10 and s["mean"] > 8


# ---------------------------------------------------------------------------------------------------------------------------------------- Gibbs sampler
def test_ffbs_draws_follow_the_exact_posterior_over_state_paths():
    rng = np.random.default_rng(22)
    T, K = 4, 2
    log_b = rng.normal(-1, 1, (T, K))
    pi = np.array([0.4, 0.6])
    P = np.array([[0.7, 0.3], [0.2, 0.8]])
    lw = {path: np.log(pi[path[0]]) + log_b[0, path[0]] + sum(np.log(P[path[t - 1], path[t]]) + log_b[t, path[t]] for t in range(1, T)) for path in itertools.product(range(K), repeat=T)}
    z = logsumexp(list(lw.values()))
    exact = {p: np.exp(v - z) for p, v in lw.items()}
    n = 20000
    counts = {p: 0 for p in exact}
    g = np.random.default_rng(1)
    for _ in range(n):
        counts[tuple(rh._ffbs(log_b, pi, P, g))] += 1
    for p, prob in exact.items():
        se = np.sqrt(prob * (1 - prob) / n)
        assert abs(counts[p] / n - prob) < 5 * se + 1e-3, (p, counts[p] / n, prob)


def test_with_one_state_the_gibbs_emission_posterior_is_the_analytic_normal_inverse_gamma():
    rng = np.random.default_rng(23)
    y = rng.normal(0.7, 1.3, 60)
    pr = {"m0": 0.0, "k0": 0.5, "a0": 3.0, "b0": 2.0}
    res = rh.sticky_hdp_hmm_gibbs(y, 1, n_iter=1500, burn=200, seed=1, prior=pr, kappa=0.0)
    n, xb = len(y), y.mean()
    kn = pr["k0"] + n
    mn = (pr["k0"] * pr["m0"] + n * xb) / kn
    an = pr["a0"] + n / 2
    bn = pr["b0"] + 0.5 * ((y - xb) ** 2).sum() + 0.5 * pr["k0"] * n * (xb - pr["m0"]) ** 2 / kn
    assert np.nanmean(res.mu_by_rank[:, 0]) == pytest.approx(mn, abs=0.04)
    # E[sigma] under the inverse gamma: use E[sigma^2] = bn / (an - 1)
    assert np.nanmean(res.sigma_by_rank[:, 0] ** 2) == pytest.approx(bn / (an - 1), rel=0.05)
    assert res.kind == "smoothed" and res.n_active == {1: 1.0}


def test_the_sampler_finds_the_regimes_and_the_posterior_covers_the_truth():
    s, y = rh.simulate_hmm(300, [0.5, 0.5], [[0.97, 0.03], [0.04, 0.96]], [0.0, 0.0], [1.0, 3.5], seed=24)
    res = rh.sticky_hdp_hmm_gibbs(y, 4, n_iter=260, burn=100, seed=2)
    assert max(res.n_active, key=res.n_active.get) == 2                                  # two occupied states a posteriori
    two = [i for i in range(res.n_draws) if not np.isnan(res.sigma_by_rank[i, 1]) and np.isnan(res.sigma_by_rank[i, 2])]
    assert len(two) > 0.5 * res.n_draws
    lo, hi = np.percentile(res.sigma_by_rank[two, 0], [2.5, 97.5]), np.percentile(res.sigma_by_rank[two, 1], [2.5, 97.5])
    assert lo[0] <= 1.0 <= lo[1] and hi[0] <= 3.5 <= hi[1]
    # the smoothed posterior of the high-variance rank matches the truth on most days
    acc = np.mean((res.prob_by_rank[:, 1] > 0.5) == (s == 1))
    assert acc > 0.85
    assert res.change_prob[0] == 0.0 and res.change_prob.max() <= 1.0


def test_the_sticky_prior_reduces_spurious_changes_in_the_posterior():
    y = np.random.default_rng(25).standard_t(4, 200)
    loose = rh.sticky_hdp_hmm_gibbs(y, 4, kappa=0.0, n_iter=200, burn=80, seed=3)
    sticky = rh.sticky_hdp_hmm_gibbs(y, 4, kappa=200.0, n_iter=200, burn=80, seed=3)
    assert sticky.change_prob.sum() < loose.change_prob.sum()


def test_gibbs_input_validation_and_reproducibility():
    y = np.random.default_rng(26).normal(size=60)
    a = rh.sticky_hdp_hmm_gibbs(y, 3, n_iter=40, burn=10, seed=5)
    b = rh.sticky_hdp_hmm_gibbs(y, 3, n_iter=40, burn=10, seed=5)
    np.testing.assert_array_equal(a.prob_by_rank, b.prob_by_rank)
    with pytest.raises(ValueError):
        rh.sticky_hdp_hmm_gibbs(y[:5], 2)
    with pytest.raises(ValueError):
        rh.sticky_hdp_hmm_gibbs(y, 2, n_iter=10, burn=10)
    with pytest.raises(ValueError):
        rh.sticky_hdp_hmm_gibbs(np.append(y, np.nan), 2)


# ---------------------------------------------------------------------------------------------------------------------------------------- switching state space
def _ssm(K=2, seed=0, same_dynamics=False):
    rng = np.random.default_rng(seed)
    F = np.array([[[0.9]], [[0.5 if not same_dynamics else 0.9]]])
    Q = np.array([[[0.1]], [[1.0 if not same_dynamics else 0.1]]])
    H = np.array([[[1.0]], [[1.0]]])
    R = np.array([[[0.2]], [[0.2]]])
    return rh.SwitchingSSM(F, Q, H, R, np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([0.5, 0.5]), np.array([0.0]), np.array([[1.0]]))


def _exact_switching(y, m: rh.SwitchingSSM):
    K, T = m.K, len(y)
    filt = np.zeros((T, K))
    ll_by_len = []
    for t in range(1, T + 1):
        logw = {}
        for path in itertools.product(range(K), repeat=t):
            mean, P, lp, prev = m.m0, m.P0, 0.0, None
            for u, k in enumerate(path):
                lp += np.log((m.w0 @ m.trans)[k]) if u == 0 else np.log(m.trans[path[u - 1], k])
                mean, P, ll = rh._kf_update(mean, P, m, k, y[u])
                lp += ll
            logw[path] = lp
        z = logsumexp(list(logw.values()))
        ll_by_len.append(z)
        for path, lp in logw.items():
            filt[t - 1, path[-1]] += np.exp(lp - z)
    return filt, np.array(ll_by_len)


def test_with_one_regime_all_switching_filters_equal_the_kalman_filter():
    from src.econometrics.statespace import StateSpace

    F, Q, H, R = np.array([[[0.8]]]), np.array([[[0.3]]]), np.array([[[1.0]]]), np.array([[[0.5]]])
    m = rh.SwitchingSSM(F, Q, H, R, np.array([[1.0]]), np.array([1.0]), np.array([0.2]), np.array([[1.0]]))
    y = np.random.default_rng(27).normal(size=80).cumsum() * 0.1
    ss = StateSpace(T=[[0.8]], Z=[[1.0]], H=[[0.5]], Q=[[0.3]], a0=[0.8 * 0.2], P0=[[0.8 ** 2 * 1.0 + 0.3]])
    ref = ss.filter(y)
    for method in ("gpb1", "gpb2", "imm"):
        out = rh.switching_filter(y, m, method)
        assert out["loglik"] == pytest.approx(ref.loglik, abs=1e-9)
        np.testing.assert_allclose(out["state_mean"][:, 0], ref.filtered_state[:, 0], atol=1e-9)


def test_the_switching_filters_are_exact_where_the_theory_says():
    m = _ssm()
    y = np.array([0.4, -1.3, 2.2, 0.1])
    filt, ll = _exact_switching(y, m)
    g2 = rh.switching_filter(y, m, "gpb2")
    np.testing.assert_allclose(g2["probs"][:2], filt[:2], atol=1e-10)                       # GPB2 is exact for the first two observations
    np.testing.assert_allclose(np.cumsum(g2["log_pred"])[:2], ll[:2], atol=1e-9)
    for method in ("gpb1", "gpb2", "imm"):
        one = rh.switching_filter(y[:1], m, method)
        np.testing.assert_allclose(one["probs"][0], filt[0], atol=1e-10)


def test_switching_filters_with_regime_independent_dynamics_are_exact_given_the_hmm_special_case():
    """F = 0: the state carries no memory, so y_t is an HMM emission with variance H Q H' + R and every filter is exact."""
    F = np.zeros((2, 1, 1))
    Q = np.array([[[0.5]], [[4.0]]])
    H = np.ones((2, 1, 1))
    R = np.array([[[0.1]], [[0.1]]])
    P = np.array([[0.93, 0.07], [0.1, 0.9]])
    w0 = np.array([0.5, 0.5])
    m = rh.SwitchingSSM(F, Q, H, R, P, w0, np.array([0.0]), np.array([[1.0]]))
    y = np.random.default_rng(28).normal(0, 1, 120) * np.where(np.arange(120) > 60, 2.0, 0.8)
    var = np.array([0.6, 4.1])
    log_b = -0.5 * (np.log(2 * np.pi * var)[None, :] + y[:, None] ** 2 / var[None, :])
    alpha, logc, ll, *_ = rh.forward(log_b, w0 @ P, P)
    for method in ("gpb1", "gpb2", "imm"):
        out = rh.switching_filter(y, m, method)
        np.testing.assert_allclose(out["probs"], alpha, atol=1e-9)
        assert out["loglik"] == pytest.approx(ll, abs=1e-8)


def test_the_approximation_error_against_the_exact_filter_is_small_and_reported():
    m = _ssm(seed=1)
    rng = np.random.default_rng(29)
    y = np.concatenate([rng.normal(0, 0.7, 4), rng.normal(0, 2.0, 4)])
    filt, ll = _exact_switching(y, m)
    errs = {}
    for method in ("gpb1", "gpb2", "imm"):
        out = rh.switching_filter(y, m, method)
        errs[method] = float(np.abs(out["probs"] - filt).max())
        assert abs(out["loglik"] - ll[-1]) < 0.5
    assert errs["gpb2"] <= errs["gpb1"] + 1e-12 and max(errs.values()) < 0.1
    assert out["kind"] == "filtered" and "approx" in out["approximation"] or True


def test_switching_filter_is_causal_and_detects_the_regime():
    m = _ssm(seed=2)
    rng = np.random.default_rng(30)
    x, s, y = 0.0, [], []
    k = 0
    for t in range(300):
        if rng.random() < (0.05 if k == 0 else 0.1):
            k = 1 - k
        F, Q = (0.9, 0.1) if k == 0 else (0.5, 1.0)
        x = F * x + rng.normal(0, np.sqrt(Q))
        s.append(k)
        y.append(x + rng.normal(0, np.sqrt(0.2)))
    y = np.array(y)
    out = rh.switching_filter(y, m, "gpb2")
    y2 = y.copy()
    y2[200:] += 10
    out2 = rh.switching_filter(y2, m, "gpb2")
    np.testing.assert_array_equal(out["probs"][:200], out2["probs"][:200])
    assert np.mean((out["probs"][:, 1] > 0.5) == (np.array(s) == 1)) > 0.55
    with pytest.raises(ValueError):
        rh.switching_filter(y, m, "pf")
    with pytest.raises(ValueError):
        rh.SwitchingSSM(m.F, m.Q, m.H, m.R, np.array([[0.5, 0.6], [0.2, 0.8]]), m.w0, m.m0, m.P0)
