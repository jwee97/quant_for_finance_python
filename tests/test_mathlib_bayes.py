"""Bayesian computation (src/mathlib/bayes.py): the particle filter against the exact Kalman filter, the tempered SMC sampler against the closed-form evidence and posterior of a conjugate regression, mean-field
variational inference against the exact posterior and the known mean-field optimum, and posterior predictive checks."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from src.mathlib import bayes as bs
from src.validation import sequential_sim as sim


def _ok(k, n, bound):
    return sim.wilson(k, n)[1] <= bound


def _regression(n=80, d=3, seed=0, rho=0.8, s2=0.5, t2=4.0):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, d))
    X[:, 1] = rho * X[:, 0] + np.sqrt(1 - rho ** 2) * X[:, 1]
    y = X @ np.array([1.0, -0.5, 0.3][:d]) + np.sqrt(s2) * r.standard_normal(n)
    return X, y, s2, t2


def _ar1_data(T=100, seed=0):
    r = np.random.default_rng(seed)
    x, y = np.zeros(T), np.zeros(T)
    for t in range(T):
        x[t] = (0.9 * x[t - 1] if t else 0.0) + 0.5 * r.standard_normal()
        y[t] = x[t] + 0.4 * r.standard_normal()
    return y


# ------------------------------------------------------------------------------------------------------------------------------------------ conjugate reference
def test_conjugate_posterior_and_evidence_match_brute_force():
    X, y, s2, t2 = _regression()
    ex = bs.blr_posterior(X, y, s2, t2)
    assert ex["log_evidence"] == pytest.approx(multivariate_normal(np.zeros(len(y)), s2 * np.eye(len(y)) + t2 * X @ X.T).logpdf(y), abs=1e-9)
    logp, grad = bs.blr_log_joint(X, y, s2, t2)
    m = ex["mean"]
    assert np.allclose(grad(m[None])[0], 0, atol=1e-9)                                              # the posterior mode (= mean) has zero gradient of the log joint
    h = 1e-6
    w0 = np.array([0.3, 0.2, -0.4])
    fd = np.array([(logp(w0 + h * e)[0] - logp(w0 - h * e)[0]) / (2 * h) for e in np.eye(3)])
    assert np.allclose(grad(w0[None])[0], fd, atol=1e-5)
    with pytest.raises(ValueError):
        bs.blr_posterior(X, y, -1.0, 1.0)


# ------------------------------------------------------------------------------------------------------------------------------------------ particle filter
@pytest.mark.parametrize("method", ["bootstrap", "auxiliary"])
def test_the_particle_filter_matches_the_kalman_filter_and_improves_with_more_particles(method):
    y = _ar1_data()
    args = (y, [[0.9]], [[1.0]], [[0.25]], [[0.16]], [0.0], [[1.0]])
    big = bs.particle_filter_vs_kalman(*args, N=4000, method=method, seed=1)
    small = bs.particle_filter_vs_kalman(*args, N=100, method=method, seed=1)
    assert big["mean_rmse"] < 0.02 and big["mean_rmse"] < small["mean_rmse"]
    assert abs(big["pf_loglik"] - big["kalman_loglik"]) < 0.8
    assert big["pf_var"][20:].mean() == pytest.approx(big["kalman_var"][20:].mean(), rel=0.08)                  # pointwise variances are noisy: compare their average
    assert np.all(big["ess"] > 0) and np.all(big["ess"] <= 4000 + 1e-6)


def test_the_particle_filter_log_likelihood_is_unbiased_in_the_likelihood_scale():
    y = _ar1_data(40, 3)
    args = (y, [[0.9]], [[1.0]], [[0.25]], [[0.16]], [0.0], [[1.0]])
    ex = bs.particle_filter_vs_kalman(*args, N=200, seed=0)["kalman_loglik"]
    vals = np.array([bs.particle_filter_vs_kalman(*args, N=200, seed=s)["pf_loglik"] for s in range(60)])
    lik = np.exp(vals - ex)
    assert lik.mean() == pytest.approx(1.0, abs=4 * lik.std(ddof=1) / np.sqrt(len(lik)))             # E[p-hat] = p


# ------------------------------------------------------------------------------------------------------------------------------------------ SMC sampler
def _smc(seed, N=1500, **kw):
    X, y, s2, t2 = _regression()
    logp, _ = bs.blr_log_joint(X, y, s2, t2)
    d = X.shape[1]
    lp = lambda z: -0.5 * (z ** 2).sum(1) / t2 - 0.5 * d * np.log(2 * np.pi * t2)  # noqa: E731
    return bs.smc_sampler(lp, lambda n, g: np.sqrt(t2) * g.standard_normal((n, d)), lambda z: logp(z) - lp(z), d, N, seed=seed, **kw), bs.blr_posterior(X, y, s2, t2)


def test_the_smc_sampler_recovers_the_evidence_and_the_posterior():
    runs = [_smc(s) for s in range(8)]
    ex = runs[0][1]
    logz = np.array([r[0]["log_evidence"] for r in runs])
    assert logz.mean() == pytest.approx(ex["log_evidence"], abs=0.15) and logz.std(ddof=1) < 0.3
    res = runs[0][0]
    assert res["reached_one"] and res["temperatures"][0] == 0 and res["temperatures"][-1] == 1.0 and np.all(np.diff(res["temperatures"]) > 0)
    assert np.allclose(res["mean"], ex["mean"], atol=0.03) and np.allclose(np.diag(res["cov"]), np.diag(ex["cov"]), rtol=0.25)
    assert all(a >= 0.45 * 1500 for a in res["ess"][:-1]) and min(res["acceptance"]) > 0.05


def test_the_smc_evidence_is_unbiased_for_a_one_dimensional_normal_target():
    t2, s2, y = 4.0, 1.0, 0.7                                                                       # y ~ N(w, s2), w ~ N(0, t2): evidence N(y; 0, s2 + t2)
    exact = -0.5 * (np.log(2 * np.pi * (s2 + t2)) + y ** 2 / (s2 + t2))
    est = []
    for s in range(30):
        out = bs.smc_sampler(lambda z: -0.5 * z[:, 0] ** 2 / t2 - 0.5 * np.log(2 * np.pi * t2), lambda n, g: np.sqrt(t2) * g.standard_normal((n, 1)),
                             lambda z: -0.5 * (y - z[:, 0]) ** 2 / s2 - 0.5 * np.log(2 * np.pi * s2), 1, 400, seed=s)
        est.append(np.exp(out["log_evidence"] - exact))
    assert np.mean(est) == pytest.approx(1.0, abs=4 * np.std(est, ddof=1) / np.sqrt(len(est)) + 0.01)
    with pytest.raises(ValueError):
        bs.smc_sampler(lambda z: z[:, 0], lambda n, g: g.standard_normal((n, 1)), lambda z: z[:, 0], 1, 10)


# ------------------------------------------------------------------------------------------------------------------------------------------ variational inference
def test_mean_field_vi_finds_the_exact_mean_and_the_known_mean_field_variances():
    X, y, s2, t2 = _regression()
    ex = bs.blr_posterior(X, y, s2, t2)
    logp, grad = bs.blr_log_joint(X, y, s2, t2)
    vi = bs.advi_mean_field(logp, grad, 3, 1500, seed=2)
    opt = bs.mean_field_optimum(ex["mean"], ex["precision"])
    assert np.allclose(vi["mean"], ex["mean"], atol=0.01) and np.allclose(vi["sd"], opt["sd"], rtol=0.06)
    true_sd = np.sqrt(np.diag(ex["cov"]))
    assert np.all(vi["sd"] < true_sd) and vi["sd"][0] < 0.8 * true_sd[0]                           # the first two weights are strongly correlated: mean-field understates their uncertainty
    kl = bs.gaussian_kl_diag_vs_full(opt["mean"], opt["sd"], ex["mean"], ex["cov"])
    assert vi["elbo"] == pytest.approx(ex["log_evidence"] - kl, abs=0.05) and vi["elbo"] < ex["log_evidence"]       # ELBO = log evidence - KL(q || posterior)


def test_mean_field_vi_is_exact_when_the_posterior_factorises():
    r = np.random.default_rng(0)
    X = np.linalg.qr(r.standard_normal((60, 3)))[0] * np.sqrt(60)                                    # orthogonal columns: a diagonal posterior precision
    y = X @ np.array([0.5, 1.0, -1.0]) + r.standard_normal(60)
    ex = bs.blr_posterior(X, y, 1.0, 4.0)
    logp, grad = bs.blr_log_joint(X, y, 1.0, 4.0)
    vi = bs.advi_mean_field(logp, grad, 3, 1200, seed=1)
    assert np.allclose(vi["sd"], np.sqrt(np.diag(ex["cov"])), rtol=0.06) and np.allclose(vi["mean"], ex["mean"], atol=0.02)
    assert bs.gaussian_kl_diag_vs_full(ex["mean"], np.sqrt(np.diag(ex["cov"])), ex["mean"], ex["cov"]) == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------------------------------------------------------------------------------ posterior predictive checks
def test_ppp_of_the_mean_is_one_half_under_a_flat_prior_and_the_checks_detect_heavy_tails():
    r = np.random.default_rng(0)
    y = r.standard_normal(300)
    ppc = bs.posterior_predictive_check(y, bs.normal_posterior_predictive(y, n_rep=4000, seed=1))
    assert ppc["mean"]["ppp"] == pytest.approx(0.5, abs=0.05)                                       # ybar_rep - ybar ~ N(0, 2 s^2/n): symmetric
    heavy = r.standard_t(3, 500)
    bad = bs.posterior_predictive_check(heavy, bs.normal_posterior_predictive(heavy, n_rep=1000, seed=2))
    assert bad["max"]["ppp"] < 0.02 and bad["excess_kurtosis"]["ppp"] < 0.01 and bad["mean"]["ppp"] > 0.01
    ar = np.zeros(400)
    for t in range(1, 400):
        ar[t] = 0.8 * ar[t - 1] + r.standard_normal()
    dep = bs.posterior_predictive_check(ar, bs.normal_posterior_predictive(ar, n_rep=500, seed=3))
    assert dep["lag1_autocorrelation"]["ppp"] < 0.01                                                # an i.i.d. model does not reproduce serial dependence


def test_ppp_values_are_conservative_under_a_correct_model():
    extreme, n_sim = 0, 150
    for s in range(n_sim):
        r = np.random.default_rng(s)
        y = r.standard_normal(100)
        p = bs.posterior_predictive_check(y, bs.normal_posterior_predictive(y, n_rep=300, seed=s), statistics=("max",))["max"]["ppp"]
        extreme += (p < 0.05) or (p > 0.95)
    assert _ok(extreme, n_sim, 0.10)                                                                  # at most the nominal two-sided 10%: never anti-conservative here
    with pytest.raises(ValueError):
        bs.normal_posterior_predictive([1.0, 2.0])
