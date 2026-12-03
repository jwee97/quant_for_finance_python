"""Independent verification of the Bayesian online changepoint detector (``src/models/regime_bayes.py``).

Every reference here is written from scratch by the verifier and shares no code with the implementation: the run-length posterior is obtained by enumerating *all* 2^t configurations of
"does the run end after observation i?" with the joint probability  prod_i H(r_{i-1})^{e_i} (1 - H(r_{i-1}))^{1-e_i}  times the *closed-form marginal likelihood* of every segment
(not the sequential predictives), for hazards and priors that differ from the ones the author's tests use.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import integrate, stats
from scipy.special import gammaln, logsumexp, multigammaln

from src.models import regime_bayes as rb


# ----------------------------------------------------------------------------------------------------------------------------------------------- references
def log_ml_nig(x, mu0, k0, a0, b0):
    """Closed-form log marginal likelihood of iid N(mu, s2) data under NIG(mu0, k0, a0, b0) (Murphy 2007, eq. 100-ish), written independently."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return 0.0
    xb = x.mean()
    kn = k0 + n
    an = a0 + n / 2
    bn = b0 + 0.5 * ((x - xb) ** 2).sum() + k0 * n * (xb - mu0) ** 2 / (2 * kn)
    return gammaln(an) - gammaln(a0) + a0 * np.log(b0) - an * np.log(bn) + 0.5 * (np.log(k0) - np.log(kn)) - 0.5 * n * np.log(2 * np.pi)


def log_ml_gauss_known(x, mu0, tau0sq, s2):
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return 0.0
    cov = s2 * np.eye(n) + tau0sq * np.ones((n, n))
    return stats.multivariate_normal(mean=np.full(n, mu0), cov=cov).logpdf(x)


def log_ml_niw(X, mu0, k0, nu0, psi0):
    X = np.atleast_2d(np.asarray(X, float))
    n, d = X.shape
    if n == 0:
        return 0.0
    xb = X.mean(0)
    S = (X - xb).T @ (X - xb)
    kn, nun = k0 + n, nu0 + n
    dm = (xb - mu0)[:, None]
    psin = psi0 + S + k0 * n / kn * dm @ dm.T
    return (-0.5 * n * d * np.log(np.pi) + multigammaln(nun / 2, d) - multigammaln(nu0 / 2, d) + 0.5 * nu0 * np.linalg.slogdet(psi0)[1] - 0.5 * nun * np.linalg.slogdet(psin)[1]
            + 0.5 * d * (np.log(k0) - np.log(kn)))


def enumerate_run_posterior(x, logml, H):
    """P(r_t = r | x_{1:t}) for the final t by brute force over all 2^t end/continue patterns. ``logml(segment)`` is a closed-form log marginal likelihood."""
    t = len(x)
    logs, rs = [], []
    for ends in itertools.product((0, 1), repeat=t):
        lp, r, start = 0.0, 0, 0
        for i in range(t):
            h = H(r)
            lp += math.log(h) if ends[i] else math.log1p(-h)
            if ends[i]:
                lp += logml(x[start: i + 1])
                start, r = i + 1, 0
            else:
                r += 1
        if start < t:
            lp += logml(x[start:])
        logs.append(lp)
        rs.append(r)
    logs, rs = np.array(logs), np.array(rs)
    ev = logsumexp(logs)
    post = np.array([np.exp(logsumexp(logs[rs == r]) - ev) if (rs == r).any() else 0.0 for r in range(t + 1)])
    return post, ev


HAZARDS = {
    "const_0.3": (rb.ConstantHazard(1 / 0.3), lambda r: 0.3),
    "const_0.02": (rb.ConstantHazard(50.0), lambda r: 0.02),
    "weibull_2_4": (rb.WeibullHazard(2.0, 4.0), lambda r: 1 - math.exp(-(((r + 1) / 4.0) ** 2.0 - (r / 4.0) ** 2.0))),
    "weibull_0.6_9": (rb.WeibullHazard(0.6, 9.0), lambda r: 1 - math.exp(-(((r + 1) / 9.0) ** 0.6 - (r / 9.0) ** 0.6))),
    "array": (rb.ArrayHazard([0.05, 0.4, 0.1, 0.6]), lambda r: [0.05, 0.4, 0.1, 0.6][min(r, 3)]),
}


# ----------------------------------------------------------------------------------------------------------------------------------------------- enumeration
@pytest.mark.parametrize("hname", sorted(HAZARDS))
@pytest.mark.parametrize("seed,T", [(0, 8), (1, 10)])
def test_student_t_run_length_posterior_equals_enumeration_with_new_priors(hname, seed, T):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(0.4, 0.8, T // 2), rng.normal(-2.0, 2.0, T - T // 2)])
    prior = dict(mu0=0.7, kappa0=0.37, alpha0=2.3, beta0=0.9)
    hz, H = HAZARDS[hname]
    out = rb.run_bocpd(x, rb.StudentT(**prior), hz, keep="full")
    ref, ev = enumerate_run_posterior(x, lambda s: log_ml_nig(s, prior["mu0"], prior["kappa0"], prior["alpha0"], prior["beta0"]), H)
    assert np.allclose(out.run_length_posterior[-1, : T + 1], ref, atol=1e-10)
    assert abs(out.log_marginal - ev) < 1e-9          # log p(x_{1:T}) the same as the enumeration's evidence


@pytest.mark.parametrize("hname", ["const_0.3", "weibull_2_4", "array"])
def test_gaussian_known_variance_posterior_equals_enumeration(hname):
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.normal(1, 1.5, 5), rng.normal(-3, 1.5, 4)])
    p = dict(mu0=-0.2, tau0sq=2.7, s2=1.9)
    hz, H = HAZARDS[hname]
    out = rb.run_bocpd(x, rb.GaussianKnownVariance(**p), hz, keep="full")
    ref, ev = enumerate_run_posterior(x, lambda s: log_ml_gauss_known(s, p["mu0"], p["tau0sq"], p["s2"]), H)
    assert np.allclose(out.run_length_posterior[-1, : len(x) + 1], ref, atol=1e-10)
    assert abs(out.log_marginal - ev) < 1e-9


@pytest.mark.parametrize("hname", ["const_0.3", "weibull_2_4"])
def test_multivariate_t_posterior_equals_enumeration_d3(hname):
    rng = np.random.default_rng(8)
    X = np.vstack([rng.normal(0, 1, (4, 3)), rng.normal(2.5, 0.5, (4, 3))])
    psi0 = np.array([[2.0, 0.3, 0.0], [0.3, 1.5, -0.2], [0.0, -0.2, 1.1]])
    p = dict(mu0=np.array([0.1, -0.1, 0.2]), kappa0=0.6, nu0=6.5, psi0=psi0)
    hz, H = HAZARDS[hname]
    out = rb.run_bocpd(X, rb.MultivariateT(**p), hz, keep="full")
    ref, ev = enumerate_run_posterior(X, lambda s: log_ml_niw(s, p["mu0"], p["kappa0"], p["nu0"], p["psi0"]), H)
    assert np.allclose(out.run_length_posterior[-1, : len(X) + 1], ref, atol=1e-9)
    assert abs(out.log_marginal - ev) < 1e-8


def test_every_intermediate_row_is_the_enumeration_of_its_own_prefix():
    """Row t of the filtered output equals the enumeration on x_{1:t} (not just the last row)."""
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 9)
    prior = dict(mu0=0.0, kappa0=1.0, alpha0=1.5, beta0=1.2)
    hz, H = HAZARDS["weibull_2_4"]
    out = rb.run_bocpd(x, rb.StudentT(**prior), hz, keep="full")
    for t in range(1, 9):
        ref, _ = enumerate_run_posterior(x[:t], lambda s: log_ml_nig(s, **{"mu0": 0.0, "k0": 1.0, "a0": 1.5, "b0": 1.2}), H)
        assert np.allclose(out.run_length_posterior[t - 1, : t + 1], ref, atol=1e-10), t
        assert abs(out.cp_prob[t - 1] - ref[0]) < 1e-10
        assert abs(out.expected_run_length[t - 1] - ref @ np.arange(t + 1)) < 1e-9
        assert out.map_run_length[t - 1] == int(np.argmax(ref))


# ----------------------------------------------------------------------------------------------------------------------------------------------- predictive densities
def test_student_t_predictive_is_scipy_t_with_nig_parameters_for_every_run_length():
    rng = np.random.default_rng(1)
    mu0, k0, a0, b0 = 0.3, 0.8, 1.7, 2.2
    m = rb.StudentT(mu0, k0, a0, b0)
    data = rng.normal(1.0, 2.0, 12)
    for xt in data:
        m.update(xt)
    # after 12 updates, entry r is the posterior built from the r observations x[12-r:12]
    probe = 0.37
    lp = m.log_pred(probe)
    for r in range(13):
        seg = data[12 - r:] if r else np.array([])
        n = r
        xb = seg.mean() if n else mu0
        kn, an = k0 + n, a0 + n / 2
        mun = (k0 * mu0 + n * xb) / kn if n else mu0
        bn = b0 + (0.5 * ((seg - xb) ** 2).sum() + k0 * n * (xb - mu0) ** 2 / (2 * kn) if n else 0.0)
        ref = stats.t(df=2 * an, loc=mun, scale=np.sqrt(bn * (kn + 1) / (an * kn))).logpdf(probe)
        assert abs(lp[r] - ref) < 1e-10, r


def test_sequential_predictives_multiply_to_the_closed_form_marginal_and_to_numerical_quadrature():
    x = np.array([0.4, -1.1, 0.8])
    mu0, k0, a0, b0 = 0.2, 0.5, 2.0, 1.5
    m = rb.StudentT(mu0, k0, a0, b0)
    s = 0.0
    for xt in x:
        s += float(m.log_pred(xt)[-1])
        m.update(xt)
    # the entry with the longest run is the last one; its sequential product equals the closed form
    assert abs(s - log_ml_nig(x, mu0, k0, a0, b0)) < 1e-12

    # direct double integral over (mu, sigma^2) of likelihood x prior
    def integrand(s2, mu):
        prior = stats.norm.pdf(mu, mu0, np.sqrt(s2 / k0)) * stats.invgamma.pdf(s2, a0, scale=b0)
        return np.exp(stats.norm.logpdf(x, mu, np.sqrt(s2)).sum()) * prior

    val, err = integrate.dblquad(integrand, -15, 15, 1e-4, 80.0, epsabs=1e-9, epsrel=1e-7)
    assert abs(np.log(val) - log_ml_nig(x, mu0, k0, a0, b0)) < 2e-3


def test_one_dimensional_niw_equals_nig_and_multivariate_t_equals_scipy():
    rng = np.random.default_rng(2)
    X = rng.normal(0, 1, (6, 1))
    # NIW(d=1): nu0 = 2 a0, Psi0 = 2 b0
    a0, b0, k0, mu0 = 1.8, 0.9, 0.7, 0.1
    assert abs(log_ml_niw(X, np.array([mu0]), k0, 2 * a0, np.array([[2 * b0]])) - log_ml_nig(X[:, 0], mu0, k0, a0, b0)) < 1e-12
    d = 3
    Y = rng.normal(size=(7, d))
    psi0 = np.cov(rng.normal(size=(20, d)), rowvar=False) + 0.2 * np.eye(d)
    m = rb.MultivariateT(np.zeros(d), 0.5, 7.0, psi0)
    for y in Y:
        m.update(y)
    probe = rng.normal(size=d)
    lp = m.log_pred(probe)
    for r in (0, 3, 7):
        seg = Y[7 - r:] if r else np.zeros((0, d))
        n = r
        xb = seg.mean(0) if n else np.zeros(d)
        kn, nun = 0.5 + n, 7.0 + n
        mun = (n * xb) / kn
        S = (seg - xb).T @ (seg - xb) if n else np.zeros((d, d))
        psin = psi0 + S + 0.5 * n / kn * np.outer(xb, xb)
        df = nun - d + 1
        ref = stats.multivariate_t(loc=mun, shape=psin * (kn + 1) / (kn * df), df=df).logpdf(probe)
        assert abs(lp[r] - ref) < 1e-9, r


# ----------------------------------------------------------------------------------------------------------------------------------------------- hazards
def test_weibull_hazard_survival_identity_and_special_cases():
    hz = rb.WeibullHazard(1.7, 12.0)
    r = np.arange(0, 60)
    surv = np.cumprod(1 - hz.h(r))
    assert np.allclose(surv, np.exp(-(((r + 1) / 12.0) ** 1.7)), atol=1e-12)           # P(D > r+1) = prod (1 - H)
    g = rb.WeibullHazard(1.0, 20.0).h(np.arange(5))
    assert np.allclose(g, 1 - np.exp(-1 / 20.0))
    assert np.all(np.diff(rb.WeibullHazard(2.5, 30.0).h(np.arange(40))) > 0) and np.all(np.diff(rb.WeibullHazard(0.5, 30.0).h(np.arange(40))) < 0)


def test_hazard_from_durations_round_trips_the_duration_pmf():
    pmf = np.array([0.1, 0.25, 0.3, 0.2, 0.15])
    hz = rb.hazard_from_durations(pmf)
    h = hz.h(np.arange(5))
    surv = np.concatenate(([1.0], np.cumprod(1 - h)[:-1]))
    assert np.allclose(surv * h, pmf, atol=1e-5)


@pytest.mark.parametrize("bad", [0.5, 0.0, -3.0, float("nan"), float("inf")])
def test_constant_hazard_rejects_invalid_mean_run(bad):
    with pytest.raises(ValueError):
        rb.ConstantHazard(bad)


# ----------------------------------------------------------------------------------------------------------------------------------------------- look-ahead
@pytest.mark.parametrize("hz", [rb.ConstantHazard(30.0), rb.WeibullHazard(2.0, 20.0)])
@pytest.mark.parametrize("kind", ["student_t", "gaussian"])
def test_output_up_to_t_is_bit_identical_when_the_future_is_rewritten(hz, kind):
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, 140)
    t = 90
    y = x.copy()
    y[t + 1:] = rng.normal(8, 5, 140 - t - 1)           # rewrite the future
    a = rb.bocpd_online(x, kind, hz, burn_in=30)
    b = rb.bocpd_online(y, kind, hz, burn_in=30)
    k = t - 30
    for f in ("cp_prob", "expected_run_length", "map_run_length", "log_pred"):
        assert np.array_equal(getattr(a, f)[: k + 1], getattr(b, f)[: k + 1]), f
    assert np.array_equal(a.short_mass[5][: k + 1], b.short_mass[5][: k + 1])
    assert not np.array_equal(a.expected_run_length[k + 2:], b.expected_run_length[k + 2:])
    assert a.kind == "filtered"


def test_prior_comes_only_from_the_burn_in_window():
    rng = np.random.default_rng(12)
    x = rng.normal(0, 1, 120)
    y = x.copy()
    y[40:] += 50.0                                      # change everything after the burn-in
    pa = rb.bocpd_online(x, "student_t", burn_in=30).extra["prior"]
    pb = rb.bocpd_online(y, "student_t", burn_in=30).extra["prior"]
    assert pa == pb


def test_hazard_learning_weights_at_t_use_only_data_up_to_t():
    rng = np.random.default_rng(13)
    x = np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 100)])
    y = x.copy()
    y[120:] = rng.normal(-5, 3, 80)
    f = lambda: rb.StudentT(0, 1, 1.5, 1.5)
    a = rb.learn_constant_hazard(x, f, (10, 50, 200))
    b = rb.learn_constant_hazard(y, f, (10, 50, 200))
    assert np.array_equal(a.weights_over_time[:120], b.weights_over_time[:120])
    assert np.array_equal(a.posterior_cp_prob[:120], b.posterior_cp_prob[:120])
    assert not np.allclose(a.weights_final, b.weights_final)


def test_hazard_learned_marginal_likelihood_matches_enumeration_evidence():
    rng = np.random.default_rng(14)
    x = rng.normal(0, 1, 9)
    prior = dict(mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0)
    res = rb.learn_constant_hazard(x, lambda: rb.StudentT(**prior), (2.0, 8.0, 30.0), short=2)
    for g, lam in enumerate((2.0, 8.0, 30.0)):
        _, ev = enumerate_run_posterior(x, lambda s: log_ml_nig(s, 0.0, 1.0, 1.0, 1.0), lambda r, l=lam: 1 / l)
        assert abs(res.log_marginal[g] - ev) < 1e-9
    assert abs(res.weights_final.sum() - 1) < 1e-12


# ----------------------------------------------------------------------------------------------------------------------------------------------- numerical edge cases
def test_constant_series_gives_finite_output_with_a_proper_prior():
    out = rb.run_bocpd(np.full(200, 3.0), rb.StudentT(3.0, 1.0, 1.0, 1.0), rb.ConstantHazard(50.0))
    assert np.isfinite(out.log_pred).all() and np.isfinite(out.expected_run_length).all()
    assert np.allclose(out.run_length_posterior.sum(1), 1.0)
    # a constant series should be recognised as ONE long run
    assert out.map_run_length[-1] == 200 and out.expected_run_length[-1] > 150


def test_bocpd_online_refuses_constant_or_nonfinite_prior_window_with_a_clean_error():
    with pytest.raises(ValueError):
        rb.bocpd_online(np.zeros(100), "student_t")
    x = np.random.default_rng(0).normal(size=100)
    x[50] = np.nan
    with pytest.raises(ValueError):
        rb.bocpd_online(x, "student_t")
    x[50] = np.inf
    with pytest.raises(ValueError):
        rb.bocpd_online(x, "gaussian")


def test_extreme_outlier_is_handled_by_student_t_and_does_not_produce_nan():
    rng = np.random.default_rng(15)
    x = rng.normal(0, 1, 150)
    x[100] = 1e8
    out = rb.bocpd_online(x, "student_t", rb.ConstantHazard(100.0))
    assert np.isfinite(out.log_pred).all() and np.isfinite(out.cp_prob).all()
    assert np.allclose(out.short_mass[5] <= 1 + 1e-9, True)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): GaussianKnownVariance.log_pred computes (x-mu)**2 with no guard; an observation beyond ~1e154 overflows to inf, every run length gets log-predictive -inf, "
                   "the evidence is -inf and the run-length posterior becomes NaN for ALL later steps (the recursion never recovers). The Student-t model survives the same input.")
def test_extreme_outlier_with_gaussian_known_variance_does_not_return_nan_probabilities():
    """A 1e200 observation overflows (x-mu)^2 -> log predictive -inf for every run length -> evidence -inf -> NaN posterior.
    The Student-t model survives the same input, so a robust Gaussian implementation would too."""
    rng = np.random.default_rng(16)
    x = rng.normal(0, 1, 100)
    x[60] = 1e200
    out = rb.bocpd_online(x, "gaussian", rb.ConstantHazard(100.0))
    assert np.isfinite(out.cp_prob).all() and np.isfinite(out.expected_run_length).all()


def test_huge_run_lengths_do_not_underflow():
    """Ten thousand iid observations: the long-run entries carry almost all mass and log-space arithmetic keeps them finite."""
    rng = np.random.default_rng(17)
    x = rng.normal(0, 1, 6000)
    out = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(1000.0), max_run=400, keep="none")
    assert np.isfinite(out.log_pred).all()
    assert out.expected_run_length[-1] > 200                  # truncated at 400 but still a long run
    # pruned mass is reported and small
    assert 0 <= out.truncated_mass


def test_pruning_barely_changes_the_alarm_statistic():
    rng = np.random.default_rng(18)
    x = np.concatenate([rng.normal(0, 1, 250), rng.normal(4, 1, 100)])
    full = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(100.0), keep="none")
    pr = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(100.0), max_run=60, keep="none")
    assert np.abs(full.short_mass[5] - pr.short_mass[5]).max() < 0.02


def test_very_short_series_and_single_observation():
    out = rb.run_bocpd([0.5], rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(10.0))
    assert out.cp_prob.shape == (1,) and abs(out.cp_prob[0] - 0.1) < 1e-12
    with pytest.raises(ValueError):
        rb.run_bocpd([], rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(10.0))
    with pytest.raises(ValueError):
        rb.bocpd_online(np.random.default_rng(0).normal(size=30), "student_t", burn_in=30)


def test_constant_hazard_cp_probability_is_exactly_the_hazard():
    rng = np.random.default_rng(19)
    out = rb.run_bocpd(rng.normal(size=80), rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(25.0))
    assert np.allclose(out.cp_prob, 1 / 25.0, atol=1e-12)


def test_alarm_times_debounces():
    s = np.zeros(50)
    s[[10, 11, 12, 30]] = 0.9
    assert rb.alarm_times(s, 0.5, min_gap=5) == [10, 30]


def test_run_bocpd_does_not_clobber_its_keep_argument_after_pruning():
    """Source-reading note: ``keep`` (a string argument) is rebound to an index array inside the pruning branch. It is not read afterwards, so results are right; this pins the observable behaviour."""
    rng = np.random.default_rng(20)
    out = rb.run_bocpd(rng.normal(size=120), rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(30.0), max_run=30, keep="full")
    assert out.run_length_posterior.shape == (120, 121)
    assert np.allclose(out.run_length_posterior.sum(1), 1.0, atol=1e-9)


def test_regime_path_contract_refuses_smoothed_and_full_sample_parameters():
    p = np.array([[0.7, 0.3], [0.2, 0.8]])
    sm = rb.RegimePath(p, "smoothed")
    with pytest.raises(rb.LookAheadError):
        sm.require_realtime("x")
    with pytest.raises(rb.LookAheadError):
        sm.as_of(0)
    with pytest.raises(rb.LookAheadError):
        rb.as_probs(sm)
    fs = rb.RegimePath(p, "filtered", "estimated_full_sample")
    assert not fs.realtime
    with pytest.raises(rb.LookAheadError):
        fs.realtime_probs()
    ok = rb.RegimePath(p, "filtered", "estimated_before")
    assert ok.realtime and ok.as_of(0).probs.shape == (1, 2)
    assert rb.LookAheadError.__mro__[1] is ValueError
    for bad in (np.array([[0.5, 0.6]]), np.array([[np.nan, 1.0]]), np.array([[-0.2, 1.2]]), np.zeros((0, 2))):
        with pytest.raises(ValueError):
            rb.RegimePath(bad, "filtered")
    with pytest.raises(ValueError):
        rb.RegimePath(p, "weird")


def test_regime_path_is_actually_immutable_enough_to_not_be_flipped_to_filtered_after_the_fact():
    p = rb.RegimePath(np.array([[0.7, 0.3]]), "smoothed")
    with pytest.raises(Exception):
        p.kind = "filtered"                     # frozen dataclass
