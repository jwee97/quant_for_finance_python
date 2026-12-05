"""Conditional kernel density, distributional boosting and the conjugate Bayesian predictive: gradients against finite differences, closed forms against numerical integration and Monte Carlo,
simulation-based calibration of the posterior, recovery of known conditional distributions, honest gaps to the oracle, invalid input."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from src.distributional import density as dn
from src.distributional import scoring as sc
from src.distributional import sim
from src.distributional.predictive import MixtureNormal, Normal, StudentT


def _split(world, n=2500, n_test=2500, seed=0):
    return sim.simulate(world, n, seed=seed), sim.simulate(world, n_test, seed=seed + 1000)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- boosting: gradients
@pytest.mark.parametrize("family", ["normal", "student_t"])
def test_the_analytic_gradients_match_finite_differences(family):
    rng = np.random.default_rng(0)
    y, mu, s = rng.standard_normal(20) * 2, rng.standard_normal(20), 0.3 * rng.standard_normal(20)
    nu = 4.5
    _, gm, gs = dn.nll_and_grad(family, y, mu, s, nu)
    h = 1e-6
    fm = (dn.nll_and_grad(family, y, mu + h, s, nu)[0] - dn.nll_and_grad(family, y, mu - h, s, nu)[0]) / (2 * h)
    fs = (dn.nll_and_grad(family, y, mu, s + h, nu)[0] - dn.nll_and_grad(family, y, mu, s - h, nu)[0]) / (2 * h)
    assert np.allclose(gm, fm, atol=1e-7) and np.allclose(gs, fs, atol=1e-7)


def test_the_nll_equals_minus_the_log_density():
    y, mu, s = np.array([0.4, -1.2]), np.array([0.1, 0.3]), np.array([0.2, -0.1])
    assert np.allclose(dn.nll_and_grad("normal", y, mu, s)[0], -stats.norm.logpdf(y, mu, np.exp(s)))
    assert np.allclose(dn.nll_and_grad("student_t", y, mu, s, 5.0)[0], -stats.t.logpdf(y, 5.0, mu, np.exp(s)))


@pytest.mark.parametrize("family,nu", [("normal", 5.0), ("student_t", 4.0)])
def test_the_natural_gradient_is_the_gradient_times_the_inverse_fisher_information(family, nu):
    rng = np.random.default_rng(1)
    y, mu, s = rng.standard_normal(15), rng.standard_normal(15), 0.2 * rng.standard_normal(15)
    sig = np.exp(s)
    _, gm, gs = dn.nll_and_grad(family, y, mu, s, nu)
    imm, iss = (1.0 / sig ** 2, 2.0) if family == "normal" else ((nu + 1.0) / ((nu + 3.0) * sig ** 2), 2.0 * nu / (nu + 3.0))
    ngm, ngs = dn.negative_natural_gradient(family, y, mu, s, nu)
    assert np.allclose(ngm, -gm / imm, atol=1e-10) and np.allclose(ngs, -gs / iss, atol=1e-10)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- boosting: recovery
def test_boosting_recovers_a_known_conditional_mean_and_scale():
    tr, te = _split("hetero", seed=1)
    pred = dn.DistributionalBoosting("normal", n_estimators=300).fit(tr["X"], tr["y"]).predict(te["X"])
    o = te["oracle"]
    assert np.corrcoef(pred.mu, o.mu)[0, 1] > 0.9
    assert np.corrcoef(np.log(pred.sigma), np.log(o.sigma))[0, 1] > 0.85
    c, c_o = pred.crps(te["y"]).mean(), o.crps(te["y"]).mean()
    const = Normal(np.full(2500, tr["y"].mean()), np.full(2500, tr["y"].std())).crps(te["y"]).mean()
    assert c_o < c < const and (c - c_o) / c_o < 0.04, (c, c_o, const)


def test_the_t_booster_beats_the_normal_booster_on_heavy_tails_in_log_score():
    tr, te = _split("student", seed=2)
    n = dn.DistributionalBoosting("normal").fit(tr["X"], tr["y"]).predict(te["X"])
    t = dn.DistributionalBoosting("student_t", nu=4.0).fit(tr["X"], tr["y"]).predict(te["X"])
    assert (-t.logpdf(te["y"])).mean() < (-n.logpdf(te["y"])).mean() - 0.02
    assert t.crps(te["y"]).mean() < n.crps(te["y"]).mean() * 1.01


def test_boosting_is_calibrated_out_of_sample_in_its_own_world_and_the_pit_says_so():
    tr, te = _split("hetero", seed=3)
    pred = dn.DistributionalBoosting("normal").fit(tr["X"], tr["y"]).predict(te["X"])
    d = sc.pit_diagnostics(pred.pit(te["y"]))
    lo, hi = pred.interval(0.9)
    cov = float(((te["y"] >= lo) & (te["y"] <= hi)).mean())
    assert abs(cov - 0.9) < 0.03 and d["ks"]["p_value"] > 1e-3


def test_boosting_does_not_beat_the_unconditional_normal_on_pure_noise():
    tr, te = _split("noise", seed=4)
    b = dn.DistributionalBoosting("normal").fit(tr["X"], tr["y"]).predict(te["X"]).crps(te["y"]).mean()
    u = Normal(np.full(2500, tr["y"].mean()), np.full(2500, tr["y"].std())).crps(te["y"]).mean()
    assert b >= u * 0.995 and b < u * 1.05                                                    # no skill, small cost: early stopping limits the damage


def test_early_stopping_picks_a_round_and_the_curves_are_reported():
    tr, _ = _split("hetero", seed=5)
    m = dn.DistributionalBoosting("normal", n_estimators=400, learning_rate=0.2).fit(tr["X"], tr["y"])
    d = m.diagnostics()
    assert 1 <= d["best_iteration"] <= 400 and len(d["validation_nll"]) == 400 and np.argmin(d["validation_nll"]) + 1 == d["best_iteration"] and "NGBoost is not installed" in d["implementation"]


def test_boosting_is_reproducible_with_a_seed_and_depends_only_on_its_training_rows():
    tr, te = _split("hetero", n=800, n_test=50, seed=6)
    a = dn.DistributionalBoosting(subsample=0.7, seed=3).fit(tr["X"], tr["y"]).predict(te["X"][:50])
    b = dn.DistributionalBoosting(subsample=0.7, seed=3).fit(tr["X"], tr["y"]).predict(te["X"][:50])
    assert np.array_equal(a.mu, b.mu) and np.array_equal(a.sigma, b.sigma)
    X2, y2 = tr["X"].copy(), tr["y"].copy()
    X2[500:], y2[500:] = np.random.default_rng(0).standard_normal((300, 3)), np.random.default_rng(1).standard_normal(300)
    c = dn.DistributionalBoosting(seed=3).fit(tr["X"][:500], tr["y"][:500]).predict(te["X"][:20])
    d = dn.DistributionalBoosting(seed=3).fit(X2[:500], y2[:500]).predict(te["X"][:20])
    assert np.array_equal(c.mu, d.mu)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- conditional KDE
def test_conditional_kde_returns_a_proper_density_and_recovers_a_bimodal_conditional_law():
    tr, te = _split("bimodal", n=3000, n_test=800, seed=7)
    m = dn.ConditionalKDE(k=60).fit(tr["X"], tr["y"])
    pred = m.predict(te["X"])
    assert isinstance(pred, MixtureNormal)
    one = pred.subset([0])
    mass = integrate.quad(lambda t: float(np.exp(one.logpdf(np.array([t]))[0])), -12, 12, limit=400)[0]
    assert mass == pytest.approx(1.0, abs=1e-6)
    c, c_o = pred.crps(te["y"]).mean(), te["oracle"].crps(te["y"]).mean()
    gauss = Normal(np.full(800, tr["y"].mean()), np.full(800, tr["y"].std())).crps(te["y"]).mean()
    assert c < gauss and (c - c_o) / c_o < 0.08, (c, c_o, gauss)
    ls_kde, ls_g = (-pred.logpdf(te["y"])).mean(), sc.log_score_normal(te["y"], tr["y"].mean(), tr["y"].std()).mean()
    assert ls_kde < ls_g - 0.2                                                               # the Gaussian puts its mass in the gap between the modes
    assert m.diagnostics(te["X"])["effective_neighbours_mean"] > 3


def test_conditional_kde_pit_is_uniform_under_the_true_world_and_selection_is_reported():
    tr, te = _split("regime", n=3000, n_test=1500, seed=8)
    m = dn.ConditionalKDE().fit(tr["X"], tr["y"])
    p = m.predict(te["X"]).pit(te["y"])
    assert stats.kstest(p, "uniform").pvalue > 1e-3
    sel = m.diagnostics()["selection"]
    assert len(sel["grid"]) == 25 and sel["chosen"]["bandwidth_x"] in {0.25, 0.5, 0.8, 1.2, 2.0}


def test_conditional_kde_has_no_edge_on_noise():
    tr, te = _split("noise", n=2000, n_test=1000, seed=9)
    k = dn.ConditionalKDE().fit(tr["X"], tr["y"]).predict(te["X"]).crps(te["y"]).mean()
    o = te["oracle"].crps(te["y"]).mean()
    assert k > o * 0.999                                                                     # it cannot beat the truth, and pays for its neighbours' noise


def test_conditional_kde_refuses_bad_settings_and_uses_only_training_rows():
    with pytest.raises(ValueError):
        dn.ConditionalKDE(k=2)
    with pytest.raises(ValueError):
        dn.ConditionalKDE(bandwidth_x=-1.0)
    tr, te = _split("hetero", n=300, n_test=20, seed=10)
    a = dn.ConditionalKDE(bandwidth_x=0.5, bandwidth_y=0.3).fit(tr["X"][:200], tr["y"][:200]).predict(te["X"])
    y2 = tr["y"].copy()
    y2[200:] = 99.0
    b = dn.ConditionalKDE(bandwidth_x=0.5, bandwidth_y=0.3).fit(tr["X"][:200], y2[:200]).predict(te["X"])
    assert np.array_equal(a.mu, b.mu)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- Bayesian linear
def _linear(n=60, p=2, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    return X, 0.5 + X @ np.array([1.0, -0.7][:p]) + noise * rng.standard_normal(n)


def test_the_posterior_predictive_is_the_student_t_of_the_closed_form_and_matches_monte_carlo():
    X, y = _linear(40, seed=1)
    m = dn.BayesianLinear().fit(X, y)
    xs = np.array([[0.3, -0.4]])
    pred = m.predict(xs)
    assert isinstance(pred, StudentT) and pred.nu == pytest.approx(2.0 * (2.0 + 20.0))
    beta, s2 = m.posterior_samples(400000, seed=2)
    rng = np.random.default_rng(3)
    draws = beta[:, 0] + beta[:, 1:] @ m.std_(xs)[0] + np.sqrt(s2) * rng.standard_normal(len(s2))
    qs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    assert np.allclose(np.quantile(draws, qs), pred.quantile(qs)[0], atol=0.02)
    assert abs(draws.mean() - pred.mu[0]) < 0.01


def test_with_a_vague_prior_the_posterior_mean_is_ols_and_the_predictive_variance_matches_the_frequentist_one():
    X, y = _linear(200, seed=4)
    m = dn.BayesianLinear(a0=1e-3, b0=1e-3, prior_scale=1e4, intercept_scale=1e4).fit(X, y)
    D = np.column_stack([np.ones(200), m.std_(X)])
    ols, res, *_ = np.linalg.lstsq(D, y, rcond=None)
    assert np.allclose(m.mn_, ols, atol=1e-5)
    s2_hat = float(((y - D @ ols) ** 2).sum() / (200 - 3))
    xs = X[:1]
    d = m.predict(xs)
    lev = float(np.einsum("ij,jk,ik->i", np.column_stack([1, m.std_(xs)]), np.linalg.inv(D.T @ D), np.column_stack([1, m.std_(xs)]))[0])
    assert d.scale[0] ** 2 == pytest.approx(s2_hat * (1 + lev), rel=0.03)


def test_simulation_based_calibration_of_the_conjugate_posterior():
    r = dn.simulation_based_calibration(n_rep=400, n=25, p=2, n_draws=99, seed=11)
    assert r["min_p_value"] > 0.001, r                                                        # ranks are uniform for every parameter (a wrong posterior is rejected at this size)


def test_sbc_detects_a_deliberately_wrong_posterior():
    """The check has power: fit with a prior much tighter than the one the truth is drawn from, and the ranks pile up in the tails."""
    rng = np.random.default_rng(12)
    ranks = []
    for _ in range(400):
        s2 = 1.0 / rng.gamma(2.0, 1.0)
        beta = rng.standard_normal(3) * np.sqrt(s2) * np.r_[10.0, 3.0, 3.0]
        X = rng.standard_normal((25, 2))
        y = beta[0] + X @ beta[1:] + math.sqrt(s2) * rng.standard_normal(25)
        m = dn.BayesianLinear(prior_scale=0.2, standardise=False).fit(X, y)                     # a prior 15x tighter than the truth's
        bd, _ = m.posterior_samples(99, seed=int(rng.integers(1 << 30)))
        ranks.append(int((bd[:, 1] < beta[1]).sum()))
    counts = np.histogram(ranks, bins=10, range=(0, 100))[0]
    assert stats.chisquare(counts).pvalue < 0.01


def test_the_predictive_interval_has_exact_nominal_coverage_over_the_prior_predictive():
    """Averaged over parameters drawn from the prior, a posterior predictive interval covers with probability exactly the nominal level."""
    rng = np.random.default_rng(13)
    hits, reps = 0, 1500
    for _ in range(reps):
        s2 = 1.0 / rng.gamma(2.0, 1.0)
        beta = rng.standard_normal(3) * np.sqrt(s2) * np.r_[10.0, 3.0, 3.0]
        X = rng.standard_normal((20, 2))
        y = beta[0] + X @ beta[1:] + math.sqrt(s2) * rng.standard_normal(20)
        xn = rng.standard_normal((1, 2))
        yn = beta[0] + xn @ beta[1:] + math.sqrt(s2) * rng.standard_normal(1)
        lo, hi = dn.BayesianLinear(standardise=False).fit(X, y).predict(xn).interval(0.8)
        hits += int(lo[0] <= yn[0] <= hi[0])
    lo_, hi_ = sc.wilson(hits, reps, 0.99)
    assert lo_ <= 0.8 <= hi_, hits / reps


def test_posterior_predictive_checks_flag_heteroskedasticity_and_heavy_tails_and_pass_a_correct_model():
    rng = np.random.default_rng(14)
    n = 400
    X = rng.standard_normal((n, 2))
    good = 0.5 + X @ [1.0, -0.7] + rng.standard_normal(n)
    r_good = dn.BayesianLinear().fit(X, good).posterior_predictive_check(X, good, seed=1)["statistics"]
    assert not any(v["flag"] for v in r_good.values()), r_good
    het = 0.5 + X @ [1.0, -0.7] + np.exp(0.8 * X[:, 0]) * rng.standard_normal(n)
    r_het = dn.BayesianLinear().fit(X, het).posterior_predictive_check(X, het, seed=1)["statistics"]
    assert r_het["heteroskedasticity_in_x0"]["flag"]
    heavy = 0.5 + X @ [1.0, -0.7] + rng.standard_t(2.5, n)
    r_heavy = dn.BayesianLinear().fit(X, heavy).posterior_predictive_check(X, heavy, seed=1)["statistics"]
    assert r_heavy["kurtosis"]["flag"] or r_heavy["max_abs"]["flag"]


def test_the_variance_decomposition_has_the_known_leverage_form_and_epistemic_shrinks_with_n():
    X, y = _linear(60, seed=15)
    m = dn.BayesianLinear().fit(X, y)
    near, far = m.decompose(np.zeros((1, 2))), m.decompose(np.array([[6.0, 6.0]]))
    assert far["epistemic"][0] > 5 * near["epistemic"][0] and near["aleatoric"][0] == pytest.approx(far["aleatoric"][0])
    X2, y2 = _linear(2000, seed=15)
    m2 = dn.BayesianLinear().fit(X2, y2)
    assert m2.decompose(np.zeros((1, 2)))["epistemic"][0] < near["epistemic"][0] / 10
    d = m.predict(np.zeros((1, 2)))
    assert d.std()[0] ** 2 == pytest.approx(sum(v[0] for v in m.decompose(np.zeros((1, 2))).values()), rel=1e-9)         # total predictive variance = aleatoric + epistemic


def test_bayesian_refuses_bad_settings_and_data():
    with pytest.raises(ValueError):
        dn.BayesianLinear(a0=0.0)
    with pytest.raises(ValueError):
        dn.BayesianLinear().fit(np.zeros((5, 2)), np.zeros(5))
    m = dn.BayesianLinear().fit(*_linear(30, seed=16))
    with pytest.raises(ValueError):
        m.predict(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        dn.DistributionalBoosting("laplace")
    with pytest.raises(ValueError):
        dn.DistributionalBoosting("student_t", nu=1.5)
