"""Ensembles (linear pool vs quantile averaging, the beta-transformed repair), the aleatoric / epistemic decomposition on a known-noise world, tail-aware prediction against known tail quantiles, the
threshold-weighted CRPS, invalid input. All simulated with known truth."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from src.distributional import density as dn
from src.distributional import ensemble as en
from src.distributional import neural as nn
from src.distributional import scoring as sc
from src.distributional import sim, tail as tl
from src.distributional.predictive import MixtureNormal, Normal, QuantileSet, Samples, StudentT


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ pooling
def test_the_linear_pool_of_normals_is_the_exact_mixture_and_the_quantile_average_is_the_average_of_quantiles():
    a, b = Normal([0.0, 1.0], [1.0, 2.0]), Normal([2.0, 1.0], [0.5, 1.0])
    p = en.linear_pool([a, b], [0.3, 0.7])
    assert isinstance(p, MixtureNormal)
    y = np.array([0.4, 0.2])
    assert np.allclose(p.cdf(y), 0.3 * a.cdf(y) + 0.7 * b.cdf(y)) and np.allclose(np.exp(p.logpdf(y)), 0.3 * np.exp(a.logpdf(y)) + 0.7 * np.exp(b.logpdf(y)))
    qa = en.quantile_average([a, b], [0.3, 0.7], levels=[0.1, 0.5, 0.9])
    assert np.allclose(qa.q, 0.3 * a.quantile([0.1, 0.5, 0.9]) + 0.7 * b.quantile([0.1, 0.5, 0.9]))
    one = en.linear_pool([a, a])
    assert np.allclose(one.cdf(y), a.cdf(y)) and np.allclose(en.quantile_average([a, a], levels=[0.2, 0.8]).q, a.quantile([0.2, 0.8]))     # identical members: both pools are the member


def test_pooling_with_other_families_falls_back_to_a_sample_and_says_so():
    p = en.linear_pool([Normal([0.0], [1.0]), StudentT([0.0], [1.0], 5.0)], n_draws=4000)
    assert isinstance(p, Samples) and p.x.shape == (1, 4000)


def test_the_linear_pool_of_calibrated_members_is_overdispersed_the_documented_pathology():
    r = en.pooling_experiment(8000, seed=1)
    f = r["forecasters"]
    u = r["uniform_pit_variance"]
    assert f["member_1"]["pit_ks_p"] > 0.001 and f["member_2"]["pit_ks_p"] > 0.001                              # each member is calibrated
    assert f["linear_pool"]["pit_ks_p"] < 1e-6 and f["linear_pool"]["pit_variance"] < u * 0.85                  # the pool is not: hump-shaped PIT (too wide)
    assert f["linear_pool"]["coverage_90"] > 0.94
    assert f["quantile_average"]["pit_ks_p"] < 1e-3 and f["quantile_average"]["pit_variance"] < u * 0.95       # measured: quantile averaging is over-dispersed here too (less so)
    assert f["quantile_average"]["pit_variance"] > f["linear_pool"]["pit_variance"]
    # but both beat the members on the CRPS (pooling helps accuracy while hurting calibration) and the ideal beats everything
    assert f["linear_pool"]["crps"] < f["member_1"]["crps"] and f["quantile_average"]["crps"] < f["member_1"]["crps"] and f["ideal"]["crps"] < f["quantile_average"]["crps"]
    assert f["ideal"]["pit_ks_p"] > 0.001


def test_the_beta_transformed_pool_restores_calibration_and_improves_the_score():
    r = en.pooling_experiment(8000, seed=2)
    f = r["forecasters"]
    assert r["blp"]["a"] > 1.2 and r["blp"]["b"] > 1.2                                                           # a sharpening transform
    assert f["beta_linear_pool"]["pit_ks_stat"] < f["linear_pool"]["pit_ks_stat"] / 1.8 and abs(f["beta_linear_pool"]["coverage_90"] - 0.9) < 0.02       # measured: the KS distance of the PIT is about halved (0.035 against 0.073 at seed 2); a two-parameter transform cannot make this mixture's PIT exactly uniform
    assert abs(f["beta_linear_pool"]["pit_variance"] - r["uniform_pit_variance"]) / r["uniform_pit_variance"] < 0.08
    assert f["beta_linear_pool"]["log_score"] < f["linear_pool"]["log_score"] - 0.03


def test_the_beta_transform_of_a_calibrated_single_forecast_is_the_identity_up_to_noise():
    rng = np.random.default_rng(3)
    y = rng.standard_normal(4000)
    f = [Normal(np.zeros(4000), np.ones(4000)), Normal(np.zeros(4000), np.ones(4000))]
    m = en.BetaLinearPool().fit(f, y)
    assert abs(m.a_ - 1) < 0.12 and abs(m.b_ - 1) < 0.12


def test_optimised_weights_prefer_the_better_member_and_never_do_worse_than_equal_weights_in_sample():
    rng = np.random.default_rng(4)
    n = 3000
    y = rng.standard_normal(n)
    good, bad = Normal(np.zeros(n), np.ones(n)), Normal(np.full(n, 1.5), np.ones(n))
    for method in ("linear", "quantile"):
        w = en.optimise_weights([good, bad], y, "crps", method)
        assert w["weights"][0] > 0.9 and w["loss"] <= w["equal_weight_loss"] + 1e-9
    assert en.optimise_weights([good, bad], y, "log")["weights"][0] > 0.9


def test_pooling_validates_its_inputs():
    a = Normal([0.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        en.linear_pool([a])
    with pytest.raises(ValueError):
        en.linear_pool([a, Normal([0.0], [1.0])])
    with pytest.raises(ValueError):
        en.linear_pool([a, a], [0.7, 0.7])
    with pytest.raises(ValueError):
        en.optimise_weights([a, a], np.zeros(2))
    with pytest.raises(ValueError):
        en.optimise_weights([a, a], np.zeros(40), "log", "quantile")


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ aleatoric / epistemic
def test_the_decomposition_is_the_law_of_total_variance_exactly():
    rng = np.random.default_rng(5)
    means, var = rng.standard_normal((5, 7)), rng.uniform(0.5, 2.0, (5, 7))
    d = en.decompose_uncertainty([(means[i], var[i]) for i in range(5)])
    assert np.allclose(d["aleatoric"], var.mean(axis=0)) and np.allclose(d["epistemic"], means.var(axis=0)) and np.allclose(d["epistemic_unbiased"], means.var(axis=0, ddof=1))
    assert np.allclose(d["total"], d["aleatoric"] + d["epistemic"]) and np.allclose(d["total_unbiased"], d["aleatoric"] + d["epistemic_unbiased"])
    assert np.allclose(d["epistemic_share"], d["epistemic"] / d["total"])
    # an equal-weight mixture of the members has exactly this variance (population version of the same identity)
    mix = MixtureNormal(np.full((7, 5), 0.2), means.T, np.sqrt(var).T)
    pop = en.decompose_uncertainty([(means[i], var[i]) for i in range(5)])
    assert np.allclose(mix.std() ** 2, pop["total"])                                                              # exact: the variance of the equal-weight pool


def _noise_world(n, seed, lo=-2.0, hi=2.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(lo, hi, n)
    sig = 0.15 + 0.25 * (x > 0)
    return x[:, None], np.sin(1.5 * x) + sig * rng.standard_normal(n)


XS_IN, XS_OUT = np.linspace(-1.5, 1.5, 40), np.linspace(2.3, 3.0, 20)


def _ensemble_decomposition(n, seed=1):
    X, y = _noise_world(n, seed)
    members = en.bootstrap_ensemble(lambda: nn.ProbabilisticNN(epochs=80, seed=3, hidden=(24, 24)), X, y, np.r_[XS_IN, XS_OUT][:, None], n_members=6, seed=2)
    return en.decompose_uncertainty(members)


def test_a_neural_ensemble_recovers_the_known_noise_and_shows_epistemic_uncertainty_where_there_is_no_data():
    d = _ensemble_decomposition(3000)
    truth = (0.15 + 0.25 * (XS_IN > 0)) ** 2
    assert abs(d["aleatoric"][:40].mean() / truth.mean() - 1) < 0.2                                             # the noise level inside the data (0.09 average variance)
    assert np.corrcoef(d["aleatoric"][:40], truth)[0, 1] > 0.8
    assert d["epistemic"][40:].mean() > 4 * d["epistemic"][:40].mean()                                         # far outside the training range the members disagree
    assert d["epistemic_share"][40:].mean() > 2 * d["epistemic_share"][:40].mean()


def test_epistemic_uncertainty_shrinks_with_the_amount_of_data_and_aleatoric_does_not():
    small, large = _ensemble_decomposition(400), _ensemble_decomposition(3000)
    assert large["epistemic"][:40].mean() < 0.6 * small["epistemic"][:40].mean()
    assert abs(large["aleatoric"][:40].mean() / small["aleatoric"][:40].mean() - 1) < 0.35


def test_the_bootstrap_ensemble_matches_the_analytic_bayesian_epistemic_variance_for_a_linear_model():
    rng = np.random.default_rng(6)
    n = 150
    X = rng.standard_normal((n, 2))
    y = 0.5 + X @ [1.0, -0.7] + rng.standard_normal(n)
    xs = np.array([[0.0, 0.0], [1.5, -1.0], [3.0, 3.0]])
    exact = dn.BayesianLinear().fit(X, y).decompose(xs)["epistemic"]

    class OLS:
        def fit(self, X, y):
            self.b = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
            return self

        def predict(self, Xn):
            return Normal(np.column_stack([np.ones(len(Xn)), Xn]) @ self.b, np.ones(len(Xn)))

    d = en.decompose_uncertainty(en.bootstrap_ensemble(OLS, X, y, xs, n_members=30, seed=7))
    assert np.allclose(d["epistemic_unbiased"], exact, rtol=0.6)                                              # the unbiased estimator is the one that estimates the posterior variance                                                         # 30 members: a variance estimate with ~26% relative standard error
    assert d["epistemic"][2] > 5 * d["epistemic"][0]


def test_mc_dropout_returns_a_decomposition_and_the_blocks_bootstrap_validates_its_arguments():
    X, y = _noise_world(800, 8)
    m = nn.ProbabilisticNN(epochs=25, dropout=0.2, seed=4, hidden=(24, 24)).fit(X, y)
    d = en.mc_dropout_decompose(m, np.r_[XS_IN, XS_OUT][:, None], n_draws=20, seed=1)
    assert d["epistemic"].min() >= 0 and np.allclose(d["total"], d["aleatoric"] + d["epistemic"])
    with pytest.raises(ValueError):
        en.bootstrap_ensemble(lambda: None, X, y, X, n_members=1)
    with pytest.raises(ValueError):
        en.bootstrap_ensemble(lambda: None, X, y, X, block=10_000)
    with pytest.raises(ValueError):
        en.decompose_uncertainty([Normal([0.0], [1.0])])


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ tail-aware prediction
def _t_resid(n, seed, nu=4.0):
    return np.random.default_rng(seed).standard_t(nu, n) * math.sqrt((nu - 2) / nu)


def test_evt_extreme_quantiles_beat_the_gaussian_and_are_no_worse_than_the_empirical_ones():
    nu = 4.0
    true = lambda p: stats.t.ppf(p, nu) * math.sqrt((nu - 2) / nu)
    err = {"evt": [], "gauss": [], "emp": []}
    for s in range(30):
        z = _t_resid(2500, s)
        m = tl.ConditionalEVT(0.10).fit(z)
        for p in (0.005, 0.001):
            err["evt"].append(math.log(m.zq([p])[0] / true(p)))
            err["gauss"].append(math.log(stats.norm.ppf(p) * z.std() / true(p)))
            err["emp"].append(math.log(np.quantile(z, p) / true(p)))
    rmse = {k: math.sqrt(np.mean(np.square(v))) for k, v in err.items()}
    assert rmse["gauss"] > 2 * rmse["evt"] and np.mean(err["gauss"]) < -0.25                                    # the Gaussian understates the 0.5% / 0.1% quantile by about 30%
    assert abs(np.mean(err["evt"])) < 0.05 and rmse["evt"] <= rmse["emp"] * 1.05                               # EVT: unbiased; at n = 2500 modestly better than the order statistic


def test_the_fitted_shape_is_near_the_truth_and_the_diagnostics_flag_extrapolation():
    z = _t_resid(8000, 1, nu=4.0)
    m = tl.ConditionalEVT(0.10).fit(z)
    d = m.diagnostics()
    assert abs(d["lower"]["xi"] - 0.25) < 0.12 and abs(d["upper"]["xi"] - 0.25) < 0.12 and d["lower"]["n_exceedances"] >= 700
    assert d["smallest_resolved_level"] == pytest.approx(1 / 8000) and "extrapolations" in d["note"]


def test_the_tail_backtest_is_clean_for_the_right_tail_and_rejects_the_gaussian():
    ev = sim.simulate("student", 6000, seed=2)
    o = ev["oracle"]
    tr = sim.simulate("student", 4000, seed=3)
    z_train = (tr["y"] - tr["oracle"].mu) / tr["oracle"].std()                                                  # residuals of EARLIER forecasts
    m = tl.ConditionalEVT(0.10).fit(z_train)
    sd = o.std()
    evt_res = tl.tail_backtest(ev["y"], o.mu, sd, m.zq, levels=(0.05, 0.01, 0.005), es_z={0.01: m.expected_shortfall_z(0.01)})
    gauss_res = tl.tail_backtest(ev["y"], o.mu, sd, lambda p: stats.norm.ppf(p), levels=(0.05, 0.01, 0.005))
    assert evt_res["0.01"]["kupiec_p"] > 0.001 and evt_res["0.005"]["kupiec_p"] > 0.001
    assert gauss_res["0.005"]["kupiec_p"] < 0.001 and gauss_res["0.005"]["rate"] > 0.008                        # the normal quantile is exceeded about twice as often as promised at 0.5%
    assert evt_res["0.01"]["es_test_p_two_sided"] > 0.001


def test_predict_returns_a_quantile_set_scaled_by_the_forecast_scale_and_refuses_bad_input():
    m = tl.ConditionalEVT().fit(_t_resid(3000, 2))
    q = m.predict([0.0, 1.0], [1.0, 2.0], [0.001, 0.5, 0.999])
    assert isinstance(q, QuantileSet) and np.allclose(q.q[1] - 1.0, 2.0 * (q.q[0] - 0.0))
    with pytest.raises(ValueError):
        tl.ConditionalEVT(0.5)
    with pytest.raises(ValueError):
        tl.ConditionalEVT().fit(_t_resid(150, 3))                                                              # 15 exceedances per tail
    with pytest.raises(ValueError):
        m.zq([0.0])
    with pytest.raises(ValueError):
        m.predict([0.0], [-1.0], [0.5])
    with pytest.raises(ValueError):
        m.expected_shortfall_z(0.5)


def test_the_threshold_weighted_crps_is_the_crps_beyond_the_data_and_is_proper_for_the_tail():
    rng = np.random.default_rng(7)
    y = rng.standard_normal(500)
    x = rng.standard_normal((500, 400))
    assert np.allclose(sc.tw_crps_samples(x, y, threshold=100.0, side="lower"), sc.crps_samples(x, y))
    assert np.allclose(sc.tw_crps_samples(x, y, threshold=-100.0, side="upper"), sc.crps_samples(x, y))
    # proper: with truth N(0, 1), the lower-tail score is minimised near the true scale, and a forecast that is perfect in the body but thin in the tail is punished
    grid = [0.6, 0.8, 1.0, 1.3, 1.7]
    yy = rng.standard_normal(30000)
    vals = []
    for s in grid:
        d = s * rng.standard_normal((30000, 60))
        vals.append(sc.tw_crps_samples(d, yy, -1.0, "lower").mean())
    assert grid[int(np.argmin(vals))] in (0.8, 1.0, 1.3) and min(vals[0], vals[-1]) > min(vals)
    with pytest.raises(ValueError):
        sc.tw_crps_samples(x, y, 0.0, "middle")
