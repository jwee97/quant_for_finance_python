"""Hawkes processes: the likelihood against three independent evaluations, the analytic gradient against finite differences, simulation against theory (thinning and branching representations), maximum
likelihood and regularised estimation by parameter recovery, time-rescaling diagnostics, point-in-time behaviour, stability, invalid inputs, and the spurious cross-excitation investigation.
Simulations are seeded; statistical claims are checked with standard errors or Wilson intervals."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.microstructure import hawkes as hk
from src.microstructure import hawkes_diag as hd
from src.microstructure import hawkes_sim as hs
from src.validation.sequential_sim import wilson


def _random_events(D=2, T=50.0, n=(60, 80), seed=0, marks=False):
    rng = np.random.default_rng(seed)
    t = [np.sort(rng.uniform(0, T, k)) for k in n[:D]]
    return hk.EventData(t, T, [rng.lognormal(0, 0.5, len(x)) for x in t] if marks else None)


P2 = hk.HawkesParams.simple([0.5, 0.7], [[0.3, 0.1], [0.2, 0.4]], [[2.0, 3.0], [4.0, 5.0]])


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- likelihood
def test_exponential_likelihood_vectorised_recursive_and_bruteforce_agree():
    ev = _random_events()
    a, b, c = hk.loglik(ev, P2), hk.loglik_exp_recursive(ev, P2), hk.loglik_bruteforce(ev, P2)
    assert a == pytest.approx(b, abs=1e-9) and a == pytest.approx(c, abs=1e-9)


def test_poisson_limit_is_n_log_mu_minus_mu_T():
    ev = _random_events(D=1, n=(40,))
    p = hk.HawkesParams.simple([0.8], [[0.0]], 1.0)
    assert hk.loglik(ev, p) == pytest.approx(40 * np.log(0.8) - 0.8 * 50.0, abs=1e-10)


def test_univariate_closed_form_two_events():
    """One event at t1 and one at t2: ell = log mu + log(mu + a b e^{-b (t2 - t1)}) - mu T - a (2 - e^{-b (T - t1)} - e^{-b (T - t2)})."""
    mu, a, b, T, t1, t2 = 0.5, 0.4, 3.0, 5.0, 1.0, 1.7
    ev = hk.EventData([np.array([t1, t2])], T)
    want = np.log(mu) + np.log(mu + a * b * np.exp(-b * (t2 - t1))) - mu * T - a * (2 - np.exp(-b * (T - t1)) - np.exp(-b * (T - t2)))
    assert hk.loglik(ev, hk.HawkesParams.simple([mu], [[a]], b)) == pytest.approx(want, abs=1e-12)


def test_long_sample_with_fast_decay_does_not_overflow_the_block_rescaling():
    rng = np.random.default_rng(1)
    T = 20000.0
    ev = hk.EventData([np.sort(rng.uniform(0, T, 4000))], T)
    p = hk.HawkesParams.simple([0.2], [[0.3]], 500.0)                               # beta T = 1e7: many blocks
    assert np.isfinite(hk.loglik(ev, p)) and hk.loglik(ev, p) == pytest.approx(hk.loglik_exp_recursive(ev, p), rel=1e-9)


@pytest.mark.parametrize("H", [np.inf, 5.0])
def test_power_law_likelihood_matches_bruteforce_with_and_without_truncation(H):
    ev = _random_events()
    p = hk.HawkesParams.simple([0.5, 0.7], [[0.3, 0.1], [0.2, 0.4]], 1.0, kernel="power", eta=2.2, c=0.3, H=H)
    assert hk.loglik(ev, p) == pytest.approx(hk.loglik_bruteforce(ev, p), abs=1e-9)


def _full_model(seed=2):
    rng = np.random.default_rng(seed)
    ev = _random_events(marks=True, seed=seed)
    edges = np.linspace(0, ev.T, 11)
    cov = hk.make_covariates(ev.T, edges, rng.integers(0, 2, 10), edges, rng.normal(size=(10, 1)))
    p = hk.HawkesParams(np.array([[0.5, 0.7], [0.9, 0.4]]), np.array([[[0.3, 0.1], [0.2, 0.4]], [[0.1, 0.2], [0.3, 0.2]]]), [[2.0, 3.0], [4.0, 5.0]], kappa=[[0.5], [-0.3]], gamma=[0.4, 0.7],
                        mark_ref=hk.default_mark_ref(ev))
    return ev, cov, p


def test_states_factors_marks_and_a_conditional_window_match_bruteforce():
    ev, cov, p = _full_model()
    for t0 in (0.0, 20.0):
        assert hk.loglik(ev, p, cov, t_start=t0) == pytest.approx(hk.loglik_bruteforce(ev, p, cov, t0), abs=1e-9)


def test_the_conditional_likelihood_chains_blocks_exactly():
    """log p(events in [0,T]) = log p(events in [0,a]) + log p(events in (a,T] | past): the identity behind out-of-sample scoring."""
    ev = _random_events(seed=3)
    a = 20.0
    first = hk.loglik(ev.truncate(a), P2)
    assert hk.loglik(ev, P2) == pytest.approx(first + hk.loglik(ev, P2, t_start=a), abs=1e-9)


def _fd(ev, p, cov=None, t0=0.0, h=1e-6):
    ll, g = hk.loglik(ev, p, cov, t0, grad=True)
    worst = 0.0

    def rel(a, b):
        return abs(a - b) / max(1.0, abs(b))

    def f(**kw):
        return hk.loglik(ev, p.copy(**kw), cov, t0)

    for z in range(p.Z):
        for i in range(p.D):
            m = p.mu.copy(); m[z, i] += h; up = f(mu=m); m[z, i] -= 2 * h
            worst = max(worst, rel(g["mu"][z, i], (up - f(mu=m)) / (2 * h)))
            for j in range(p.D):
                m = p.alpha.copy(); m[z, i, j] += h; up = f(alpha=m); m[z, i, j] -= 2 * h
                worst = max(worst, rel(g["alpha"][z, i, j], (up - f(alpha=m)) / (2 * h)))
    if p.kernel == "exp":
        for i in range(p.D):
            for j in range(p.D):
                m = p.beta.copy(); m[i, j] += h; up = f(beta=m); m[i, j] -= 2 * h
                worst = max(worst, rel(g["kernel"][i, j, 0], (up - f(beta=m)) / (2 * h)))
    else:
        worst = max(worst, rel(g["kernel"][:, :, 0].sum(), (f(eta=p.eta + h) - f(eta=p.eta - h)) / (2 * h)), rel(g["kernel"][:, :, 1].sum(), (f(c=p.c + h) - f(c=p.c - h)) / (2 * h)))
    for i in range(p.D):
        for r in range(p.K):
            m = p.kappa.copy(); m[i, r] += h; up = f(kappa=m); m[i, r] -= 2 * h
            worst = max(worst, rel(g["kappa"][i, r], (up - f(kappa=m)) / (2 * h)))
    for j in range(p.D):
        m = p.gamma.copy(); m[j] += h; up = f(gamma=m); m[j] -= 2 * h
        worst = max(worst, rel(g["gamma"][j], (up - f(gamma=m)) / (2 * h)))
    return worst


def test_analytic_gradient_equals_finite_differences_for_every_parameter_block():
    ev, cov, p = _full_model()
    assert _fd(_random_events(), P2) < 1e-6
    assert _fd(ev, p, cov) < 1e-6 and _fd(ev, p, cov, 20.0) < 1e-6
    pp = hk.HawkesParams.simple([0.5, 0.7], [[0.3, 0.1], [0.2, 0.4]], 1.0, kernel="power", eta=2.2, c=0.3, H=5.0)
    assert _fd(_random_events(), pp) < 1e-6
    p3 = hk.HawkesParams.simple([0.5, 0.7], [[0.3, 0.1], [0.2, 0.4]], 1.0, kernel="power", eta=2.2, c=0.3, kappa=[[0.5], [-0.3]], gamma=[0.4, 0.7], mark_ref=hk.default_mark_ref(ev))
    cov1 = hk.make_covariates(ev.T, None, None, np.linspace(0, ev.T, 11), np.random.default_rng(1).normal(size=(10, 1)))
    assert _fd(ev, p3, cov1, 10.0) < 1e-6


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- stability
def test_branching_ratio_is_the_spectral_radius_and_mean_intensity_solves_the_linear_system():
    p = hk.HawkesParams.simple([0.5, 0.3], [[0.4, 0.15], [0.1, 0.3]], 5.0)
    st = hk.stability_report(p)
    assert st["branching_ratio"] == pytest.approx(np.max(np.abs(np.linalg.eigvals([[0.4, 0.15], [0.1, 0.3]]))))
    lam = np.array(st["stationary_mean_intensity"])
    assert np.allclose((np.eye(2) - np.array(st["kernel_integral_matrix"])) @ lam, [0.5, 0.3]) and st["stable"] and not st["near_critical"]


def test_supercritical_and_near_critical_parameters_are_flagged_and_cannot_be_simulated():
    p = hk.HawkesParams.simple([0.5], [[1.2]], 3.0)
    st = hk.stability_report(p)
    assert not st["stable"] and st["stationary_mean_intensity"] is None
    with pytest.raises(hs.SimulationError):
        hs.simulate_cluster(p, 10.0)
    assert hk.stability_report(hk.HawkesParams.simple([0.5], [[0.97]], 3.0))["near_critical"]


def test_marks_and_truncation_change_the_branching_ratio_as_derived():
    ev = hk.EventData([np.arange(1.0, 6.0)], 10.0, [np.array([1.0, 2.0, 3.0, 4.0, 5.0])])
    p = hk.HawkesParams.simple([0.5], [[0.2]], 2.0, gamma=[1.0], mark_ref=[3.0])
    assert hk.branching_matrix(p, ev)[0, 0] == pytest.approx(0.2 * 1.0)             # E[m/m_ref] = 1 at the sample mean
    pt = hk.HawkesParams.simple([0.5], [[0.2]], 1.0, kernel="power", eta=2.5, c=1.0, H=3.0)
    assert hk.branching_matrix(pt)[0, 0] == pytest.approx(0.2 * (1 - (1 / 4.0) ** 1.5))


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- simulation
def _rate_check(sim, p, T, n_rep, seed0):
    rates = np.array([sim(p, T, seed=seed0 + r).counts / T for r in range(n_rep)])
    return rates.mean(axis=0), rates.std(axis=0, ddof=1) / np.sqrt(n_rep), rates


def test_thinning_and_branching_constructions_match_the_theoretical_mean_intensity_and_each_other():
    p = hk.HawkesParams.simple([0.5, 0.3], [[0.4, 0.15], [0.1, 0.3]], [[8.0, 6.0], [6.0, 10.0]])
    lam = hs.theory_mean_intensity(p)
    for sim in (hs.simulate_hawkes, hs.simulate_cluster):
        m, se, _ = _rate_check(sim, p, 400.0, 30, 100)
        assert np.all(np.abs(m - lam) < 4 * se), (sim.__name__, m, lam, se)


def test_count_variance_matches_the_asymptotic_covariance():
    p = hk.HawkesParams.simple([0.5], [[0.5]], 4.0)
    T = 200.0
    counts = np.array([hs.simulate_cluster(p, T, seed=r).counts[0] for r in range(400)])
    theory = hs.theory_count_covariance_rate(p)[0, 0] * T                             # lambda / (1 - n)^2 T
    se = theory * np.sqrt(2.0 / 399.0) * 1.6                                          # generous: counts of clustered processes are heavy tailed
    assert abs(counts.var(ddof=1) - theory) < 4 * se


def test_power_law_simulators_agree_in_mean_rate():
    p = hk.HawkesParams.simple([0.4], [[0.4]], 1.0, kernel="power", eta=2.5, c=0.5, H=20.0)
    lam = hs.theory_mean_intensity(p)[0]
    for sim in (hs.simulate_hawkes, hs.simulate_cluster):
        m, se, _ = _rate_check(sim, p, 150.0, 20, 7)
        assert abs(m[0] - lam) < 4 * se[0], (sim.__name__, m, lam)


def test_marked_simulation_thinning_and_branching_agree_with_marked_theory():
    sampler = hs.lognormal_marks(0.5)
    p = hk.HawkesParams.simple([0.5], [[0.3]], 5.0, gamma=[1.0], mark_ref=[1.0])
    # E[m^gamma] for m ~ LogNormal(-s^2/2, s) with gamma = 1 is exactly 1, so the branching ratio is 0.3 and the mean rate 0.5 / 0.7
    lam = 0.5 / (1 - 0.3)
    for sim in (hs.simulate_hawkes, hs.simulate_cluster):
        rates = np.array([sim(p, 300.0, seed=r, mark_sampler=sampler).counts[0] / 300.0 for r in range(30)])
        assert abs(rates.mean() - lam) < 4 * rates.std(ddof=1) / np.sqrt(30)


def test_state_dependent_simulation_matches_the_occupancy_weighted_rate():
    edges = np.arange(0, 301, 30.0)
    cov = hk.make_covariates(300.0, edges, np.tile([0, 1], 5))
    p = hk.HawkesParams(np.array([[0.4], [1.0]]), np.array([[[0.1]], [[0.5]]]), 6.0)
    lam = [0.4 / 0.9, 1.0 / 0.5]
    exp_rate = 0.5 * sum(lam)                                                         # fast dynamics: each regime reaches its stationary rate quickly
    for sim in (hs.simulate_hawkes, hs.simulate_cluster):
        r = np.array([sim(p, 300.0, seed=s, cov=cov).counts[0] / 300.0 for s in range(30)])
        assert abs(r.mean() - exp_rate) < 4 * r.std(ddof=1) / np.sqrt(30) + 0.03


def test_simulation_is_reproducible_and_respects_the_window():
    p = hk.HawkesParams.simple([0.5], [[0.3]], 4.0)
    a, b = hs.simulate_hawkes(p, 50.0, seed=5), hs.simulate_hawkes(p, 50.0, seed=5)
    assert np.array_equal(a.times[0], b.times[0]) and a.times[0].max() <= 50.0 and np.all(np.diff(a.times[0]) >= 0)


def test_cox_loggaussian_has_the_requested_mean_rate_and_overdispersion():
    ev, cov, info = hs.simulate_cox_loggaussian(3000.0, [1.0, 0.8], [1.0, 0.8], sd=0.7, theta=1.0, seed=3)
    assert np.allclose(ev.counts / 3000.0, [1.0, 0.8], rtol=0.15)
    bins = np.arange(0, 3000, 2.0)
    c = np.histogram(ev.times[0], bins)[0]
    assert c.var() > 1.5 * c.mean()                                                   # a Cox process is overdispersed (a Poisson process would have ratio 1)
    sn, _, _ = hs.simulate_cox_shotnoise(500.0, [1.0], [0.5], seed=1)
    assert sn.n > 100


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- estimation
def test_mle_recovers_a_bivariate_model_and_the_standard_errors_cover():
    ev = hs.simulate_hawkes(P2.copy(beta=np.array([[8.0, 6.0], [6.0, 10.0]]), alpha=np.array([[0.4, 0.15], [0.1, 0.3]]), mu=np.array([[0.5, 0.3]])), 1500.0, seed=11)
    f = hk.fit_mle(ev, kernel_tie="pair", std_errors=True)
    se = f.standard_errors
    assert se["available"] and f.converged
    a, sa = f.params.alpha[0], np.array(se["alpha"][0])
    assert np.all(np.abs(a - [[0.4, 0.15], [0.1, 0.3]]) < 4 * sa)
    assert abs(f.branching_ratio - 0.48) < 0.08 and f.bic < -2 * hk.loglik(ev, hk.HawkesParams.simple(ev.counts / ev.T, np.zeros((2, 2)), 1.0))


def test_the_mle_beats_the_poisson_fit_and_the_gradient_vanishes_at_it():
    ev = hs.simulate_hawkes(hk.HawkesParams.simple([0.5], [[0.5]], 5.0), 800.0, seed=2)
    f = hk.fit_mle(ev)
    assert f.loglik > hk.loglik(ev, hk.HawkesParams.simple([ev.n / ev.T], [[0.0]], 1.0)) + 20
    lay_grad = hk.loglik(ev, f.params, grad=True)[1]
    assert abs(lay_grad["mu"][0, 0] * f.params.mu[0, 0]) < 1e-2 and abs(lay_grad["alpha"][0, 0, 0]) < 1e-2
    # the score identity for a free baseline: the time-average of the fitted intensity reproduces the event rate
    assert hk.mean_intensity_of_fit(ev, f.params, n_grid=40000)[0] == pytest.approx(ev.n / ev.T, rel=0.02)


def test_power_law_mle_recovers_the_branching_coefficient_and_kernel_shape_though_eta_and_c_trade_off():
    """eta and c are strongly correlated (different pairs give nearly the same kernel), so the test checks identified quantities: the branching coefficient, the kernel's mass within a few lags and the likelihood."""
    p = hk.HawkesParams.simple([0.3], [[0.5]], 1.0, kernel="power", eta=2.6, c=0.5)
    ev = hs.simulate_cluster(p, 1200.0, seed=4)
    f = hk.fit_mle(ev, "power", H=30.0, max_branching=None, n_starts=2)
    q = f.params
    G = lambda m, u: 1 - (m.c / (u + m.c)) ** (m.eta - 1)
    assert abs(q.alpha[0, 0, 0] - 0.5) < 0.12 and f.converged
    assert all(abs(G(q, u) - G(p, u)) < 0.1 for u in (0.5, 1.0, 3.0, 10.0))
    assert f.loglik >= hk.loglik(ev, p.copy(H=30.0)) - 1e-6


def test_marked_mle_recovers_the_mark_exponent_and_zero_exponent_when_unmarked():
    sampler = hs.lognormal_marks(0.6)
    p = hk.HawkesParams.simple([0.4], [[0.35]], 5.0, gamma=[0.8], mark_ref=[1.0])
    ev = hs.simulate_cluster(p, 1500.0, seed=6, mark_sampler=sampler)
    f = hk.fit_mle(ev, marked=True, max_branching=None)
    assert abs(f.params.gamma[0] - 0.8) < 0.3
    p0 = p.copy(gamma=np.zeros(1))
    ev0 = hs.simulate_cluster(p0, 1500.0, seed=7, mark_sampler=sampler)
    assert abs(hk.fit_mle(ev0, marked=True, max_branching=None).params.gamma[0]) < 0.3


def test_state_dependent_mle_recovers_regime_specific_branching():
    edges = np.arange(0, 1201, 20.0)
    cov = hk.make_covariates(1200.0, edges, np.tile([0, 1], 30))
    p = hk.HawkesParams(np.array([[0.4], [0.8]]), np.array([[[0.15]], [[0.55]]]), 6.0)
    ev = hs.simulate_cluster(p, 1200.0, seed=8, cov=cov)
    f = hk.fit_mle(ev, cov=cov, max_branching=None)
    a = f.params.alpha[:, 0, 0]
    assert abs(a[0] - 0.15) < 0.1 and abs(a[1] - 0.55) < 0.12 and a[1] > a[0] + 0.2
    assert f.stability["per_state_branching_ratio"][1] > f.stability["per_state_branching_ratio"][0]


def test_factor_loading_is_recovered_by_a_cox_fit_and_a_constrained_fit_respects_stability():
    ev, cov, info = hs.simulate_cox_loggaussian(800.0, [1.0, 0.8], [1.0, 0.6], sd=0.7, theta=0.8, seed=5)
    f = hk.fit_mle(ev, cov=cov, alpha_mask=np.zeros((2, 2), bool), max_branching=None, n_starts=1, std_errors=True)
    assert np.allclose(f.params.kappa[:, 0], [1.0, 0.6], atol=0.25) and f.branching_ratio == 0.0
    ev2 = hs.simulate_hawkes(hk.HawkesParams.simple([0.2], [[0.9]], 3.0), 400.0, seed=1)
    g = hk.fit_mle(ev2, max_branching=0.5)
    assert g.branching_ratio <= 0.5 + 1e-6 and g.notes


def test_penalised_fit_recovers_the_sparse_support_shrinks_and_stays_stable():
    alpha = np.diag([0.3, 0.3, 0.3, 0.3])
    alpha[1, 0] = 0.3                                                                   # a single true cross edge 0 -> 1
    ev = hs.simulate_cluster(hk.HawkesParams.simple([0.4] * 4, alpha, 6.0), 600.0, seed=3)
    dense = hk.fit_penalised(ev, 0.0, beta=6.0)
    sparse = hk.fit_penalised(ev, 0.02, beta=6.0)
    off = ~np.eye(4, dtype=bool)
    assert (sparse.params.alpha[0][off] > 1e-8).sum() < (dense.params.alpha[0][off] > 1e-8).sum()
    assert sparse.params.alpha[0][1, 0] > 0.1 and sparse.branching_ratio <= 0.95 + 1e-9
    assert sparse.params.alpha[0][off].sum() <= dense.params.alpha[0][off].sum() + 1e-9
    path = hk.penalty_path(ev, [0.0, 0.02, 0.5], beta=6.0)
    assert path[-1]["n_nonzero"] <= path[0]["n_nonzero"] and path[-1]["n_nonzero"] >= 0


def test_penalised_fit_matches_the_unpenalised_mle_at_zero_penalty():
    ev = hs.simulate_cluster(hk.HawkesParams.simple([0.4, 0.3], [[0.3, 0.1], [0.0, 0.3]], 6.0), 800.0, seed=9)
    a = hk.fit_penalised(ev, 0.0, beta=6.0, maxiter=2000, tol=1e-10)
    b = hk.fit_mle(ev, kernel_tie="fixed", init=hk.HawkesParams.simple([0.4, 0.3], [[0.3, 0.1], [0.1, 0.3]], 6.0), max_branching=None)
    assert a.loglik == pytest.approx(b.loglik, abs=0.5)


def test_parameter_recovery_error_falls_with_sample_size_and_wald_coverage_is_reasonable():
    p = hk.HawkesParams.simple([0.5], [[0.4]], 5.0)
    r = hd.parameter_recovery(p, [100.0, 800.0], n_rep=12, seed=1)
    small, large = r["rows"]
    assert large["alpha"][0][0]["rmse"] < small["alpha"][0][0]["rmse"] and large["branching_ratio"]["rmse"] < small["branching_ratio"]["rmse"]
    assert abs(large["alpha"][0][0]["bias"]) < 0.1 and r["label"] == "simulated"
    cov = large["alpha_wald_coverage"]
    assert cov["wilson95"][1] > 0.6                                                     # coverage not rejected as terrible at n_rep = 12 (small sample of replications)


def test_parametric_bootstrap_interval_contains_the_estimate():
    ev = hs.simulate_cluster(hk.HawkesParams.simple([0.5], [[0.4]], 5.0), 300.0, seed=2)
    f = hk.fit_mle(ev, max_branching=None)
    b = hd.parametric_bootstrap(ev, f, n_boot=12, seed=3)
    lo, hi = b["branching_ratio"]["interval"]
    assert lo < f.branching_ratio < hi + 0.1 and b["n_boot"] >= 10


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- goodness of fit
def test_rescaled_times_are_exponential_under_the_true_model_and_the_ks_test_is_not_rejecting_beyond_its_size():
    p = hk.HawkesParams.simple([0.5, 0.3], [[0.3, 0.1], [0.1, 0.3]], 6.0)
    rej = 0
    n = 40
    for r in range(n):
        ev = hs.simulate_cluster(p, 150.0, seed=r)
        tr = hd.time_rescaling(ev, p)
        rej += any(c["ks_p_value"] < 0.05 for c in tr["components"])
    assert wilson(rej, n)[1] < 0.35                                                    # two comparisons per dataset: nominal ~10%; the lower Wilson bound is far from 35%+
    tau = np.concatenate(hd.rescaled_times(hs.simulate_cluster(p, 800.0, seed=99), p))
    assert abs(tau.mean() - 1.0) < 0.06 and abs(tau.var() - 1.0) < 0.15


def test_a_misspecified_poisson_fit_is_rejected_by_time_rescaling_and_ljung_box():
    ev = hs.simulate_cluster(hk.HawkesParams.simple([0.4], [[0.6]], 3.0), 600.0, seed=3)
    pois = hk.HawkesParams.simple([ev.n / ev.T], [[0.0]], 1.0)
    bad, good = hd.time_rescaling(ev, pois), hd.time_rescaling(ev, hk.fit_mle(ev, max_branching=None).params)
    assert bad["reject_ks"] and bad["components"][0]["ks_p_value"] < 1e-6 and bad["components"][0]["var_tau"] > 1.5
    assert not good["reject_ks"] and good["components"][0]["ks_p_value"] > 0.01
    assert len(bad["components"][0]["qq"]["empirical"]) == len(bad["components"][0]["qq"]["theoretical"]) == 200


def test_ljung_box_matches_a_reference_value_and_detects_dependence():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    lb = hd.ljung_box(x, 10)
    r = np.array([np.corrcoef(x[k:], x[:-k])[0, 1] for k in range(1, 11)])
    assert lb["p_value"] > 0.01 and lb["statistic"] == pytest.approx(500 * 502 * (r ** 2 / (500 - np.arange(1, 11))).sum(), rel=0.05)
    y = np.convolve(x, [1, 0.8], "same")
    assert hd.ljung_box(y, 10)["p_value"] < 1e-3


def test_compensator_at_the_end_equals_the_integral_of_the_intensity_path():
    ev = hs.simulate_cluster(P2, 20.0, seed=1)
    q = np.linspace(0, 20.0, 40001)[1:]
    lam = hk.intensity_at(ev, P2, q - 1e-12)
    integral = np.trapezoid(np.vstack([hk.intensity_at(ev, P2, [1e-12]), lam]), np.r_[0.0, q], axis=0) if hasattr(np, "trapezoid") else None
    comp = hk.compensator_at(ev, P2, [20.0])[0]
    # intensity jumps at events make trapezoid quadrature approximate: the closed form is the reference, the quadrature checks it to the grid error
    assert np.allclose(comp, integral, rtol=2e-3)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- point-in-time and inputs
def test_intensity_at_a_time_never_depends_on_later_events():
    ev = hs.simulate_cluster(P2, 40.0, seed=2)
    q = np.linspace(1, 20.0, 30)
    a = hk.intensity_at(ev, P2, q)
    later = hk.EventData([np.r_[t[t <= 20.0], np.sort(np.random.default_rng(1).uniform(20.0, 40.0, 50))] for t in ev.times], 40.0)
    assert np.allclose(a, hk.intensity_at(later, P2, q)) and np.allclose(a, hk.intensity_at(ev.truncate(20.0), P2, q))


@pytest.mark.parametrize("bad", [dict(times=[np.array([2.0, 1.0])], T=5.0), dict(times=[np.array([1.0, 9.0])], T=5.0), dict(times=[np.array([np.nan])], T=5.0), dict(times=[np.array([1.0])], T=-1.0),
                                 dict(times=[np.array([1.0])], T=5.0, marks=[np.array([-1.0])]), dict(times=[np.array([1.0, 2.0])], T=5.0, marks=[np.array([1.0])])])
def test_invalid_event_data_is_rejected(bad):
    with pytest.raises(ValueError):
        hk.EventData(**bad)


def test_invalid_parameters_and_arguments_are_rejected():
    with pytest.raises(ValueError):
        hk.HawkesParams.simple([-1.0], [[0.1]], 1.0)
    with pytest.raises(ValueError):
        hk.HawkesParams.simple([1.0], [[-0.1]], 1.0)
    with pytest.raises(ValueError):
        hk.HawkesParams.simple([1.0], [[0.1]], 1.0, kernel="power", eta=0.9)
    ev = _random_events(D=1, n=(30,))
    with pytest.raises(ValueError):
        hk.loglik(ev, P2)                                                               # dimension mismatch
    with pytest.raises(ValueError):
        hk.fit_mle(hk.EventData([np.array([1.0, 2.0])], 5.0))
    with pytest.raises(ValueError):
        hk.fit_penalised(ev, -1.0)
    with pytest.raises(ValueError):
        hk.make_covariates(10.0, [0.0, 5.0], [0])                                      # grid does not end at T


def test_from_stream_sorts_stably_and_truncate_keeps_the_past_only():
    ev = hk.EventData.from_stream([3.0, 1.0, 2.0, 2.0], [1, 0, 1, 0], 5.0, 2)
    assert np.array_equal(ev.times[0], [1.0, 2.0]) and np.array_equal(ev.times[1], [2.0, 3.0])
    assert ev.truncate(2.0).n == 3 and ev.truncate(2.0).T == 2.0


# ------------------------------------------------------------------------------------------------------------------------------------------------------------- the investigation
def test_common_factor_alone_produces_spurious_cross_excitation_that_the_factor_adjusted_model_removes():
    r = hd.spurious_excitation_study(D=2, T=450.0, n_rep=4, seed=3)
    s = r["specifications"]
    plain, oracle = s["plain"]["mean_offdiag_branching"]["mean"], s["adjusted_oracle"]["mean_offdiag_branching"]["mean"]
    assert plain > 0.1 and oracle < 0.5 * plain and oracle < 0.08                       # measured: plain about 0.24, oracle-adjusted about 0.03
    assert s["plain"]["cross_excitation_lr_rejection"]["rate"] >= 0.75 and s["adjusted_oracle"]["cross_excitation_lr_rejection"]["rate"] <= 0.25
    assert s["adjusted_proxy"]["mean_offdiag_branching"]["mean"] < plain                  # a causal proxy removes part of it, not all
    assert r["cox_benchmark"]["mean_bic"] < r["cox_benchmark"]["factor_adjusted_hawkes_mean_bic"] and r["label"] == "simulated"
    assert r["poisson_control"]["mean_offdiag_branching"] < 0.05


def test_the_adjusted_model_still_finds_a_genuine_cross_edge_when_a_common_factor_is_present():
    r = hd.spurious_excitation_study(D=2, T=500.0, n_rep=3, seed=5, true_cross=0.3, include_poisson_control=False)
    o = r["specifications"]["adjusted_oracle"]
    assert o["cross_excitation_lr_rejection"]["rate"] >= 0.66
    phi = np.array(o["phi_mean"])
    assert phi[1, 0] > phi[0, 1] + 0.1                                                  # the true direction 0 -> 1 dominates


def test_covariates_are_left_continuous_so_an_event_sees_the_value_just_before_it():
    cov = hk.Covariates(np.array([0.0, 1.0, 2.0, 3.0]), np.zeros(3, int), np.array([[10.0], [20.0], [30.0]]))
    assert list(cov.at([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])) == [0, 0, 0, 1, 1, 2, 2]
    # an event-driven covariate (a queue that drops at a cancellation): the cancel is explained by the queue BEFORE it
    ev, c, _ = hs.simulate_book_events(400.0, seed=3, alpha=np.zeros((6, 6)), theta_cancel=0.1)
    q = np.exp(c.factors)
    exposure = (np.diff(c.edges)[:, None] * q).sum(axis=0)
    best = {}
    for kap in (0.0, 1.0):
        e1 = hk.EventData([ev.times[4]], ev.T)
        c1 = hk.Covariates(c.edges, c.state, c.factors[:, [0]])
        best[kap] = max(hk.loglik(e1, hk.HawkesParams.simple([m], [[0.0]], 1.0, kappa=[[kap]]), c1) for m in np.linspace(0.02, 0.6, 60))
    assert best[1.0] > best[0.0] + 5 and abs(ev.counts[4] / exposure[0] - 0.1) < 0.03


def test_a_binding_stationarity_constraint_is_reported_not_hidden():
    """A Poisson process with a linear trend has an unconstrained branching ratio above 1; the constrained fit must say that the constraint binds and what it cost, and a stationary process must not."""
    rng = np.random.default_rng(3)
    T = 300.0
    trend = hk.EventData([np.sort(T * np.sqrt(rng.uniform(0, 1, 600)))], T)
    f = hk.fit_mle(trend)
    st = f.stability
    assert st["constraint_binding"] and not st["stationarity_supported"] and st["unconstrained"]["unconstrained_branching_ratio"] > 0.99
    assert st["unconstrained"]["loglik_cost_of_constraint"] >= -1e-6 and "not stationary" in st["non_stationarity_warning"] and f.branching_ratio <= 0.99 + 1e-6
    ok = hk.fit_mle(hs.simulate_cluster(hk.HawkesParams.simple([0.5], [[0.4]], 5.0), 300.0, seed=1))
    assert not ok.stability["constraint_binding"] and ok.stability["stationarity_supported"]


def test_mean_mark_weight_enters_the_branching_ratio_and_the_theoretical_mean_intensity():
    p = hk.HawkesParams.simple([0.5], [[0.6]], 6.0, gamma=[1.5])
    ew = np.exp(1.5 * 0.5 * 0.64 / 2.0)                                                # unit-mean log-normal marks, sigma 0.8
    assert hk.branching_matrix(p, None, mean_weights=[ew])[0, 0] == pytest.approx(0.6 * ew)
    assert hs.theory_mean_intensity(p, None, mean_weights=[ew])[0] == pytest.approx(0.5 / (1 - 0.6 * ew))
    lam = hs.theory_mean_intensity(p, None, mean_weights=[ew])[0]
    rates = [hs.simulate_cluster(p, 300.0, seed=s, mark_sampler=hs.lognormal_marks(0.8)).counts[0] / 300.0 for s in range(25)]
    assert abs(np.mean(rates) - lam) < 4 * np.std(rates, ddof=1) / 5


def test_cox_simulators_refuse_an_excessive_expected_count_before_allocating():
    with pytest.raises(hs.SimulationError):
        hs.simulate_cox_loggaussian(100.0, [1e9], [1.0], max_events=10_000)
    with pytest.raises(hs.SimulationError):
        hs.simulate_cox_shotnoise(100.0, [1.0, 1.0], [1e3, 1e3], max_events=10_000)
