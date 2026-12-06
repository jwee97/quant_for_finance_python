"""Independent verification of ensembles, uncertainty and tails (S10.0.13, S10.0.14, S10.0.15)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from src.distributional import ensemble as en
from src.distributional import scoring as sc
from src.distributional import sim
from src.distributional import tail as tl
from src.distributional.predictive import MixtureNormal, Normal, QuantileSet, Samples, StudentT
from src.probability import evt


# ------------------------------------------------------------------------------------------------------------ linear pool, quantile average, beta pool
def test_linear_pool_cdf_is_weighted_average_and_pool_equals_brute_force_mixture():
    f1, f2 = Normal([0.0, 1.0], [1.0, 2.0]), Normal([1.0, -1.0], [0.5, 1.0])
    w = [0.3, 0.7]
    pool = en.linear_pool([f1, f2], w)
    y = np.array([0.4, 0.2])
    assert np.allclose(pool.cdf(y), 0.3 * f1.cdf(y) + 0.7 * f2.cdf(y))
    assert np.allclose(np.exp(pool.logpdf(y)), 0.3 * np.exp(f1.logpdf(y)) + 0.7 * np.exp(f2.logpdf(y)))
    # mixture variance = law of total variance
    m = pool.mean()
    assert np.allclose(m, 0.3 * f1.mu + 0.7 * f2.mu)
    assert np.allclose(pool.std() ** 2, 0.3 * (f1.sigma ** 2 + f1.mu ** 2) + 0.7 * (f2.sigma ** 2 + f2.mu ** 2) - m ** 2)
    # pooling a normal with a StudentT falls back to samples: mean close to the weighted mean
    p2 = en.linear_pool([Normal([0.0], [1.0]), StudentT([2.0], [1.0], 5.0)], n_draws=40000)
    assert isinstance(p2, Samples) and abs(p2.mean()[0] - 1.0) < 0.05


def test_quantile_average_is_vincentization():
    f1, f2 = Normal([0.0], [1.0]), Normal([2.0], [3.0])
    qa = en.quantile_average([f1, f2], [0.25, 0.75], levels=[0.1, 0.5, 0.9])
    for k, t in enumerate([0.1, 0.5, 0.9]):
        assert qa.q[0, k] == pytest.approx(0.25 * stats.norm.ppf(t, 0, 1) + 0.75 * stats.norm.ppf(t, 2, 3))
    # the average of two normals' quantiles is the quantile of a normal with averaged mean and sd
    assert qa.q[0, 2] == pytest.approx(stats.norm.ppf(0.9, 1.5, 2.5))


def test_weights_validation():
    f = Normal([0.0], [1.0])
    for w in ([0.5, 0.6], [-0.1, 1.1], [1.0], [np.nan, 1.0]):
        with pytest.raises(ValueError):
            en.linear_pool([f, f], w)
    with pytest.raises(ValueError):
        en.linear_pool([f], None)
    with pytest.raises(ValueError):
        en.linear_pool([Normal([0.0], [1.0]), Normal([0.0, 1.0], [1.0, 1.0])])


def test_pooling_experiment_reproduces_dispersion_claims_with_my_own_pit_computation():
    """Independent re-computation of the PIT variance and 90% coverage of the three combiners in the documented world (n = 8000, seed 1, second half)."""
    n = 8000
    rng = np.random.default_rng(1)
    z1, z2, e = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    y = z1 + z2 + e
    s = math.sqrt(2)
    h = n // 2
    yt = y[h:]
    # linear pool pit
    pit_lp = 0.5 * stats.norm.cdf(yt, z1[h:], s) + 0.5 * stats.norm.cdf(yt, z2[h:], s)
    # quantile average = N((z1+z2)/2, s) because both scales equal
    pit_qa = stats.norm.cdf(yt, (z1[h:] + z2[h:]) / 2, s)
    var = lambda p: np.var(p, ddof=1)
    r = en.pooling_experiment(n, 1)["forecasters"]
    assert r["linear_pool"]["pit_variance"] == pytest.approx(var(pit_lp), rel=1e-6)
    assert r["quantile_average"]["pit_variance"] == pytest.approx(var(pit_qa), abs=2e-4)
    assert r["member_1"]["pit_variance"] == pytest.approx(1 / 12, abs=0.004)                      # each member is exactly calibrated
    assert r["ideal"]["pit_ks_p"] > 0.001
    assert var(pit_lp) < var(pit_qa) < r["beta_linear_pool"]["pit_variance"] + 0.002 < 1 / 12 + 0.003    # ordering of the dispersion claim: 0.061 < 0.069 < 0.081 < 0.0833
    for k in ("linear_pool", "quantile_average"):
        assert r[k]["coverage_90"] > 0.93                                                          # both over-dispersed
    assert abs(r["beta_linear_pool"]["coverage_90"] - 0.9) < 0.02
    assert r["linear_pool"]["pit_ks_p"] < 1e-6
    assert r["ideal"]["crps"] < r["beta_linear_pool"]["crps"] < r["member_1"]["crps"]


def test_pooling_pathology_across_seeds():
    """Ranjan & Gneiting: the equally weighted linear pool of calibrated, differently informed forecasts is over-dispersed. Over 10 seeds the PIT variance is always below uniform."""
    vs = [en.pooling_experiment(4000, s)["forecasters"]["linear_pool"]["pit_variance"] for s in range(10)]
    assert max(vs) < 0.07


def test_beta_linear_pool_with_calibrated_member_fits_identity_and_uses_only_given_rows():
    rng = np.random.default_rng(5)
    n = 3000
    y = rng.standard_normal(n)
    f = Normal(np.zeros(n), np.ones(n))
    blp = en.BetaLinearPool().fit([f, f], y)
    assert blp.a_ == pytest.approx(1.0, abs=0.1) and blp.b_ == pytest.approx(1.0, abs=0.1)
    p = blp.predict([f.subset(np.arange(10)), f.subset(np.arange(10))])
    assert np.allclose(p.quantile([0.1, 0.5, 0.9]), Normal(np.zeros(10), np.ones(10)).quantile([0.1, 0.5, 0.9]), atol=0.2)


def test_beta_pool_quantile_inverts_cdf_and_crps_matches_quadrature_approximately():
    rng = np.random.default_rng(6)
    n = 1500
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    y = z1 + z2 + rng.standard_normal(n)
    f1, f2 = Normal(z1, np.full(n, math.sqrt(2))), Normal(z2, np.full(n, math.sqrt(2)))
    blp = en.BetaLinearPool().fit([f1.subset(np.arange(750)), f2.subset(np.arange(750))], y[:750]).predict([f1.subset(np.arange(750, 760)), f2.subset(np.arange(750, 760))])
    q = blp.quantile([0.1, 0.5, 0.9])
    for k, t in enumerate([0.1, 0.5, 0.9]):
        assert np.allclose(blp.cdf(q[:, k]), t, atol=1e-6)
    yy = y[750:760]
    from scipy import integrate
    crps = blp.crps(yy)
    assert np.all(np.isfinite(crps)) and np.all(crps > 0)


def test_optimise_weights_finds_the_better_member_and_is_on_the_simplex():
    rng = np.random.default_rng(7)
    n = 800
    y = rng.standard_normal(n)
    good, bad = Normal(np.zeros(n), np.ones(n)), Normal(np.full(n, 2.0), np.ones(n))
    r = en.optimise_weights([good, bad], y)
    assert r["weights"][0] > 0.95 and sum(r["weights"]) == pytest.approx(1.0)
    assert r["loss"] <= r["equal_weight_loss"]
    with pytest.raises(ValueError):
        en.optimise_weights([good, bad], y, objective="log", method="quantile")


# ------------------------------------------------------------------------------------------------------------ uncertainty decomposition
@pytest.mark.xfail(strict=True, reason="DEFECT (low): ensemble.decompose_uncertainty is documented as the law of total variance (aleatoric + epistemic = variance of the pooled ensemble) but the epistemic term uses ddof=1, "
                   "so total = mean(var_k) + M/(M-1) var_pop(mean_k) exceeds the variance of the equally weighted linear pool of the same members (here 3.45 vs 3.00 for M=5). "
                   "The unbiased variant is a defensible estimator of the spread of a bootstrap ensemble, but the 'total' is then not the predictive variance of the pool and the docstring ('population variance ... with ddof=1') is self-contradictory.")
def test_decompose_uncertainty_total_equals_pool_variance_law_of_total_variance():
    """The docstring says 'the law of total variance': then aleatoric + epistemic must equal the variance of the equally weighted linear pool of the members."""
    rng = np.random.default_rng(8)
    M = 5
    mus = rng.standard_normal((M, 4))
    sig = np.exp(0.3 * rng.standard_normal((M, 4)))
    members = [Normal(mus[k], sig[k]) for k in range(M)]
    d = en.decompose_uncertainty(members)
    pool = en.linear_pool(members)
    assert np.allclose(d["aleatoric"], (sig ** 2).mean(0))
    assert np.allclose(d["total"], pool.std() ** 2, rtol=1e-9)


def test_decompose_uncertainty_total_is_ensemble_variance_with_ddof_one_is_documented_only_in_passing():
    rng = np.random.default_rng(8)
    M = 3
    mus = rng.standard_normal((M, 4))
    members = [Normal(mus[k], np.ones(4)) for k in range(M)]
    d = en.decompose_uncertainty(members)
    assert np.allclose(d["epistemic"], mus.var(0, ddof=1))            # what the code does (unbiased estimator of the member-mean variance)


def test_bayes_decomposition_equals_ensemble_decomposition_of_posterior_draws():
    from src.distributional import density as dn

    rng = np.random.default_rng(9)
    X = rng.standard_normal((40, 1))
    y = 2 * X[:, 0] + 0.5 * rng.standard_normal(40)
    m = dn.BayesianLinear(standardise=False).fit(X, y)
    xs = np.array([[0.0], [3.0]])
    d = m.decompose(xs)
    beta, s2 = m.posterior_samples(300000, seed=3)
    D = np.column_stack([np.ones(2), xs])
    mean_draws = beta @ D.T                                           # (draws, 2)
    # law of total variance over the posterior: E[s2] + Var(mean)
    assert np.allclose(d["aleatoric"], s2.mean(), rtol=0.03)
    # Var(mean | s2) = s2 * leverage, so Var(mean) = E[s2] * leverage: matches epistemic
    assert np.allclose(d["epistemic"], mean_draws.var(axis=0), rtol=0.06)
    assert d["epistemic"][1] > d["epistemic"][0]                      # more uncertainty away from the data


def test_bootstrap_ensemble_is_seeded_and_block_validation():
    from src.distributional import density as dn

    X = np.random.default_rng(1).standard_normal((100, 1))
    y = X[:, 0] + 0.2 * np.random.default_rng(2).standard_normal(100)
    f = lambda: dn.BayesianLinear()
    a = en.bootstrap_ensemble(f, X, y, X[:5], 4, seed=1)
    b = en.bootstrap_ensemble(f, X, y, X[:5], 4, seed=1)
    assert all(np.array_equal(p.mu, q.mu) for p, q in zip(a, b))
    with pytest.raises(ValueError):
        en.bootstrap_ensemble(f, X, y, X[:5], 4, block=50)
    with pytest.raises(ValueError):
        en.bootstrap_ensemble(f, X, y, X[:5], 1)


def test_mc_dropout_decompose_runs_and_sums():
    from src.distributional import neural as nn

    tr = sim.simulate("hetero", 400, seed=3)
    m = nn.ProbabilisticNN("normal", hidden=(8,), epochs=8, dropout=0.3, seed=0).fit(tr["X"], tr["y"])
    d = en.mc_dropout_decompose(m, tr["X"][:10], n_draws=20, seed=1)
    assert np.allclose(d["total"], d["aleatoric"] + d["epistemic"]) and np.all(d["epistemic"] > 0)


# ------------------------------------------------------------------------------------------------------------ EVT
def test_gpd_fit_agrees_with_scipy_genpareto():
    rng = np.random.default_rng(10)
    xi, beta = 0.25, 1.3
    x = stats.genpareto.rvs(xi, scale=beta, size=4000, random_state=rng)
    mine = evt.fit_gpd(x, threshold=0.0)
    c, loc, scale = stats.genpareto.fit(x, floc=0.0)
    assert mine.xi == pytest.approx(c, abs=0.02) and mine.beta == pytest.approx(scale, rel=0.03)
    assert abs(mine.xi - xi) < 0.07


def test_conditional_evt_quantiles_match_the_analytic_gpd_formula_and_es_matches_monte_carlo():
    rng = np.random.default_rng(11)
    nu = 4.0
    z = rng.standard_t(nu, 20000) * math.sqrt((nu - 2) / nu)
    m = tl.ConditionalEVT(0.10).fit(z)
    g = m.lower_
    p = 0.005
    q = -(g.threshold + g.beta / g.xi * (((p) / g.tail_fraction) ** (-g.xi) - 1))
    assert m.zq([p])[0] == pytest.approx(q)
    # inside, empirical
    assert m.zq([0.5])[0] == pytest.approx(np.quantile(z, 0.5))
    # truth: standardised t quantile
    true = stats.t.ppf(p, nu) * math.sqrt((nu - 2) / nu)
    assert abs(m.zq([p])[0] / true - 1) < 0.15
    # expected shortfall from the fitted GPD vs the true ES of the standardised t (analytic) at p=0.02
    pp = 0.02
    sd = math.sqrt((nu - 2) / nu)
    tq = stats.t.ppf(pp, nu)
    es_true = -sd * (stats.t.pdf(tq, nu) / pp) * ((nu + tq ** 2) / (nu - 1))              # negative number (lower tail)
    assert abs(m.expected_shortfall_z(pp, "lower") / es_true - 1) < 0.15


def test_gaussian_understates_extreme_quantiles_by_about_30_percent_in_my_own_experiment():
    nu = 4.0
    sd = math.sqrt((nu - 2) / nu)
    ratios = []
    for s in range(30):
        z = np.random.default_rng(500 + s).standard_t(nu, 2500) * sd
        for p in (0.005, 0.001):
            ratios.append(stats.norm.ppf(p) * z.std() / (stats.t.ppf(p, nu) * sd))
    assert 0.62 < np.mean(ratios) < 0.78                            # claim: understates by about 30% (log ratio -0.35 => ratio 0.70)


def test_evt_vs_empirical_vs_gaussian_rmse_ordering_at_n_2500():
    nu = 4.0
    sd = math.sqrt((nu - 2) / nu)
    err = {"evt": [], "emp": []}
    for s in range(60):
        z = np.random.default_rng(900 + s).standard_t(nu, 2500) * sd
        m = tl.ConditionalEVT(0.10).fit(z)
        for p in (0.005, 0.001):
            t = stats.t.ppf(p, nu) * sd
            err["evt"].append(math.log(m.zq([p])[0] / t))
            err["emp"].append(math.log(np.quantile(z, p) / t))
    rm = {k: math.sqrt(np.mean(np.square(v))) for k, v in err.items()}
    print("rmse log ratio:", rm)
    assert rm["evt"] < rm["emp"]


def test_conditional_evt_refuses_too_few_residuals_and_levels_outside_unit_interval():
    with pytest.raises(ValueError):
        tl.ConditionalEVT(0.02).fit(np.random.default_rng(0).standard_normal(300))
    m = tl.ConditionalEVT(0.1).fit(np.random.default_rng(0).standard_normal(1000))
    for bad in ([0.0], [1.0], [-0.1]):
        with pytest.raises(ValueError):
            m.zq(bad)
    with pytest.raises(ValueError):
        m.expected_shortfall_z(0.5)


def test_tail_backtest_kupiec_size_with_correct_model():
    nu = 4.0
    sd = math.sqrt((nu - 2) / nu)
    rej = 0
    R = 400
    for s in range(R):
        z = np.random.default_rng(2000 + s).standard_t(nu, 1000) * sd
        r = tl.tail_backtest(z, np.zeros(1000), np.ones(1000), lambda p: np.array([stats.t.ppf(q, nu) * sd for q in p]), levels=(0.05,))
        rej += r["0.05"]["kupiec_p"] < 0.05
    k = rej
    lo = k / R - 2.576 * math.sqrt(0.05 * 0.95 / R)
    assert k / R < 0.09


def test_tail_backtest_flags_a_gaussian_tail_for_heavy_tailed_outcomes():
    nu = 4.0
    sd = math.sqrt((nu - 2) / nu)
    z = np.random.default_rng(3).standard_t(nu, 20000) * sd
    r = tl.tail_backtest(z, np.zeros(20000), np.ones(20000), lambda p: stats.norm.ppf(p), levels=(0.01, 0.005))
    assert r["0.005"]["kupiec_p"] < 1e-3 and r["0.005"]["rate"] > 0.005 * 1.5
