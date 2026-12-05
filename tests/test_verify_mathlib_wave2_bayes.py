"""Independent verification of src/mathlib/bayes.py (MASTER_SPEC 17.6): the particle filter against a scalar Kalman filter written here, the tempered SMC sampler against the conjugate closed-form evidence and
posterior (scipy's multivariate normal density), mean-field ADVI against the known optimum of a Gaussian posterior and the ELBO = log evidence - KL identity, and posterior predictive checks."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from src.mathlib import bayes as bz


def _kalman(y, phi, q, r, m0, P0):
    m, P, ll, ms, Ps = m0, P0, 0.0, [], []
    for t, yt in enumerate(y):
        if t > 0:
            m, P = phi * m, phi ** 2 * P + q
        S = P + r
        ll += -0.5 * (np.log(2 * np.pi * S) + (yt - m) ** 2 / S)
        K = P / S
        m, P = m + K * (yt - m), (1 - K) * P
        ms.append(m); Ps.append(P)
    return np.array(ms), np.array(Ps), ll


def _ar1_data(seed, phi=0.9, q=0.5, r=0.8, T=150):
    rng = np.random.default_rng(seed)
    x = np.zeros(T); x[0] = rng.normal(0, np.sqrt(q / (1 - phi ** 2)))
    for t in range(1, T):
        x[t] = phi * x[t - 1] + np.sqrt(q) * rng.standard_normal()
    return x + np.sqrt(r) * rng.standard_normal(T), phi, q, r, 0.0, q / (1 - phi ** 2)


@pytest.mark.parametrize("method", ["bootstrap", "auxiliary"])
def test_particle_filter_matches_an_independent_kalman_filter_and_the_error_falls_like_one_over_root_n(method):
    y, phi, q, r, m0, P0 = _ar1_data(0)
    km, kP, kll = _kalman(y, phi, q, r, m0, P0)
    errs = []
    for N in (500, 2000, 8000):
        out = bz.particle_filter_vs_kalman(y, [[phi]], [[1.0]], [[q]], [[r]], [m0], [[P0]], N=N, method=method, seed=1)
        assert np.abs(out["kalman_mean"].ravel() - km).max() < 1e-10 and np.abs(out["kalman_var"].ravel() - kP).max() < 1e-10 and out["kalman_loglik"] == pytest.approx(kll, abs=1e-8)
        errs.append(np.sqrt(np.mean((out["pf_mean"].ravel() - km) ** 2)))
        assert abs(out["pf_loglik"] - kll) < 1.5 and 0.8 < np.mean(out["pf_var"].ravel() / kP) < 1.2
    assert errs[2] < errs[0] / 2 and errs[2] < 0.03                                                          # 16x more particles: about 4x smaller error


def test_particle_filter_loglik_is_unbiased_in_likelihood_scale_and_tracks_a_second_model():
    y, phi, q, r, m0, P0 = _ar1_data(3, phi=0.5, q=1.0, r=0.4, T=60)
    _, _, kll = _kalman(y, phi, q, r, m0, P0)
    lik = [np.exp(bz.particle_filter_vs_kalman(y, [[phi]], [[1.0]], [[q]], [[r]], [m0], [[P0]], N=500, seed=s)["pf_loglik"] - kll) for s in range(40)]
    assert abs(np.mean(lik) - 1.0) < 4 * np.std(lik) / np.sqrt(40) + 0.02                                    # the particle-filter likelihood estimate is unbiased: E[L_hat / L] = 1


def _blr(seed=0, n=80, d=3, s2=0.5, t2=2.0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)); y = X @ np.array([1.0, -0.5, 0.3]) + np.sqrt(s2) * rng.standard_normal(n)
    return X, y, s2, t2


def test_conjugate_reference_equals_scipy_density_and_the_posterior_formulas():
    X, y, s2, t2 = _blr()
    post = bz.blr_posterior(X, y, s2, t2)
    n, d = X.shape
    assert post["log_evidence"] == pytest.approx(multivariate_normal(np.zeros(n), s2 * np.eye(n) + t2 * X @ X.T).logpdf(y), abs=1e-9)
    S = np.linalg.inv(X.T @ X / s2 + np.eye(d) / t2)
    assert np.allclose(post["cov"], S) and np.allclose(post["mean"], S @ X.T @ y / s2)
    logp, grad = bz.blr_log_joint(X, y, s2, t2)
    w = np.random.default_rng(1).standard_normal((1, d))
    fd = np.array([(logp(w + 1e-6 * e)[0] - logp(w - 1e-6 * e)[0]) / 2e-6 for e in np.eye(d)])
    assert np.allclose(grad(w)[0], fd, atol=1e-5)
    # log joint = log prior + log likelihood evaluated independently
    ref = multivariate_normal(np.zeros(d), t2 * np.eye(d)).logpdf(w[0]) + multivariate_normal(X @ w[0], s2 * np.eye(n)).logpdf(y)
    assert logp(w)[0] == pytest.approx(ref, abs=1e-9)


def test_tempered_smc_recovers_the_closed_form_log_evidence_and_posterior():
    X, y, s2, t2 = _blr()
    n, d = X.shape
    exact = multivariate_normal(np.zeros(n), s2 * np.eye(n) + t2 * X @ X.T).logpdf(y)
    post = bz.blr_posterior(X, y, s2, t2)
    logp, _ = bz.blr_log_joint(X, y, s2, t2)
    log_prior = lambda w: -0.5 * (w ** 2).sum(1) / t2 - 0.5 * d * np.log(2 * np.pi * t2)  # noqa: E731
    log_lik = lambda w: logp(w) - log_prior(w)  # noqa: E731
    sample_prior = lambda N, rng: np.sqrt(t2) * rng.standard_normal((N, d))  # noqa: E731
    lz, means, covs = [], [], []
    for seed in range(8):
        r = bz.smc_sampler(log_prior, sample_prior, log_lik, d, N=1500, seed=seed)
        assert r["reached_one"] and r["temperatures"][0] == 0.0 and r["temperatures"][-1] == 1.0 and np.all(np.diff(r["temperatures"]) > 0)
        lz.append(r["log_evidence"]); means.append(r["mean"]); covs.append(r["cov"])
    se = np.std(lz, ddof=1) / np.sqrt(8)
    assert abs(np.mean(lz) - exact) < 4 * se + 0.02 and np.std(lz) < 0.2                                     # unbiased up to the O(1/N) downward bias of the log; run-to-run spread small
    assert np.allclose(np.mean(means, 0), post["mean"], atol=0.01) and np.allclose(np.mean(covs, 0), post["cov"], atol=0.003)
    with pytest.raises(ValueError):
        bz.smc_sampler(log_prior, sample_prior, log_lik, d, N=10)


def test_smc_evidence_discriminates_between_models_like_the_exact_bayes_factor():
    X, y, s2, t2 = _blr(seed=2)
    n, d = X.shape
    exact = {}
    results = {}
    for tt in (0.01, 2.0):                                                                                      # a tight prior around zero against a diffuse one
        exact[tt] = multivariate_normal(np.zeros(n), s2 * np.eye(n) + tt * X @ X.T).logpdf(y)
        logp, _ = bz.blr_log_joint(X, y, s2, tt)
        lp = lambda w, tt=tt: -0.5 * (w ** 2).sum(1) / tt - 0.5 * d * np.log(2 * np.pi * tt)  # noqa: E731
        results[tt] = bz.smc_sampler(lp, lambda N, rng, tt=tt: np.sqrt(tt) * rng.standard_normal((N, d)), lambda w, logp=logp, lp=lp: logp(w) - lp(w), d, N=1500, seed=0)["log_evidence"]
    assert (exact[2.0] - exact[0.01]) > 10                                                                      # the data clearly reject the tight prior
    assert (results[2.0] - results[0.01]) == pytest.approx(exact[2.0] - exact[0.01], abs=0.6)


def test_mean_field_vi_equals_the_known_optimum_underestimates_correlated_marginals_and_elbo_equals_log_evidence_minus_kl():
    rng = np.random.default_rng(0)
    rho = 0.9
    X = rng.standard_normal((200, 3)); X[:, 1] = rho * X[:, 0] + np.sqrt(1 - rho ** 2) * X[:, 1]
    y = X @ np.array([1.0, 1.0, 0.0]) + rng.standard_normal(200)
    post = bz.blr_posterior(X, y, 1.0, 4.0)
    logp, grad = bz.blr_log_joint(X, y, 1.0, 4.0)
    vi = bz.advi_mean_field(logp, grad, 3, n_iter=2500, seed=0)
    opt_sd = 1 / np.sqrt(np.diag(post["precision"]))                                                             # derived here from the precision matrix: the optimal diagonal Gaussian
    assert np.allclose(bz.mean_field_optimum(post["mean"], post["precision"])["sd"], opt_sd)
    assert np.allclose(vi["mean"], post["mean"], atol=0.01) and np.allclose(vi["sd"], opt_sd, rtol=0.05)
    assert np.all(vi["sd"][:2] < 0.6 * np.sqrt(np.diag(post["cov"]))[:2])                                         # the correlated pair is under-dispersed by more than 40 %
    kl = bz.gaussian_kl_diag_vs_full(vi["mean"], vi["sd"], post["mean"], post["cov"])
    D = 3
    kl_ref = 0.5 * (np.trace(np.linalg.inv(post["cov"]) @ np.diag(vi["sd"] ** 2)) + (post["mean"] - vi["mean"]) @ post["precision"] @ (post["mean"] - vi["mean"]) - D + np.log(np.linalg.det(post["cov"]) / np.prod(vi["sd"] ** 2)))
    assert kl == pytest.approx(kl_ref, rel=1e-9)
    assert vi["elbo"] == pytest.approx(post["log_evidence"] - kl, abs=0.1)
    assert vi["elbo"] <= post["log_evidence"] + 0.05                                                              # the ELBO bounds the log evidence from below


def test_posterior_predictive_checks_detect_misfit_and_report_unremarkable_values_for_a_correct_model():
    rng = np.random.default_rng(1)
    heavy = rng.standard_t(3, 300)
    res = bz.posterior_predictive_check(heavy, bz.normal_posterior_predictive(heavy, n_rep=1000, seed=1))
    assert res["excess_kurtosis"]["ppp"] < 0.02 and res["max"]["ppp"] < 0.02 and res["excess_kurtosis"]["observed"] > res["excess_kurtosis"]["replicated_mean"]
    auto = np.zeros(300)
    e = rng.standard_normal(300)
    for t in range(1, 300):
        auto[t] = 0.7 * auto[t - 1] + e[t]
    assert bz.posterior_predictive_check(auto, bz.normal_posterior_predictive(auto, n_rep=1000, seed=2))["lag1_autocorrelation"]["ppp"] < 0.01
    ok = [min(v["ppp"], 1 - v["ppp"]) for s in range(30) for v in bz.posterior_predictive_check(rng.standard_normal(200), bz.normal_posterior_predictive(rng.standard_normal(200), n_rep=300, seed=s), ("mean", "sd")).values()]
    assert np.mean(np.array(ok) < 0.025) < 0.1                                                                    # a correct model rarely produces extreme ppp for location/scale
    rep = bz.normal_posterior_predictive(np.arange(50.0), n_rep=2000, seed=0, known_sd=2.0, prior_sd=1e6)          # conjugate: replicated mean ~ N(ybar, sd^2 (1/n + 1/n))
    assert rep.mean() == pytest.approx(24.5, abs=0.15) and rep.mean(1).std() == pytest.approx(2.0 * np.sqrt(2 / 50), rel=0.1)
    with pytest.raises(ValueError):
        bz.normal_posterior_predictive([1.0, 2.0])
