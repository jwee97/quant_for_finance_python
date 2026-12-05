"""Joint return-volatility forecasts and multivariate distribution forecasts: simulated truth, parameter recovery, closed-form densities, scoring rules, point-in-time behaviour, honest negatives."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from src.distributional import joint as jt
from src.distributional import multivariate as mv
from src.distributional import scoring as sc


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ joint return-volatility
def test_gjr_series_has_the_theoretical_unconditional_variance_and_leverage():
    s = jt.gjr_series(60000, seed=1, nu=None)
    p = s["params"]
    theory = p["omega"] / (1 - p["alpha"] - p["gamma"] / 2 - p["beta"])
    assert s["returns"].var() == pytest.approx(theory, rel=0.12)
    # leverage: today's negative shock raises tomorrow's variance more than a positive one of equal size
    e, h = s["e"][:-1], s["h"][1:]
    assert h[e < 0].mean() > h[e > 0].mean()
    with pytest.raises(ValueError):
        jt.gjr_series(100, alpha=0.5, gamma=0.5, beta=0.9)


def test_gjr_paths_continue_the_recursion_exactly_for_a_given_shock_sequence():
    """The oracle simulator and the one-step variance recursion agree: the first simulated step has variance omega + (alpha + gamma 1[e<0]) e^2 + beta h."""
    p = dict(omega=2e-6, alpha=0.03, gamma=0.10, beta=0.90, nu=None, mu=0.0)
    for e_last in (-0.02, 0.02):
        paths = jt.gjr_paths(p, e_last, 1.5e-4, 1, 200000, seed=2)
        expect = p["omega"] + (p["alpha"] + p["gamma"] * (e_last < 0)) * e_last ** 2 + p["beta"] * 1.5e-4
        assert paths[:, 0].var() == pytest.approx(expect, rel=0.02)


def test_the_joint_forecast_has_the_leverage_dependence_of_the_truth_and_independent_margins_do_not():
    s = jt.gjr_series(3000, seed=3, nu=8.0, gamma=0.12)
    r = s["returns"]
    m = jt.JointReturnVol().fit(r[:2500])
    plane = m.forecast(r[:2500], 10, 6000, seed=1)["plane"]
    truth = jt.paths_to_plane(jt.gjr_paths(s["params"], s["e"][2499], s["h"][2499], 10, 6000, seed=2))
    sm, st = jt.summarise(plane), jt.summarise(truth)
    assert st["corr_R_logV"] < -0.05 and sm["corr_R_logV"] < -0.03                           # both negative: the fall-vol link
    assert abs(sm["corr_R_logV"] - st["corr_R_logV"]) < 0.12
    for q in ("0.05", "0.5", "0.95"):
        assert sm["R_quantiles"][q] == pytest.approx(st["R_quantiles"][q], abs=0.02)


def test_the_fit_recovers_the_persistence_and_leverage_sign():
    s = jt.gjr_series(6000, seed=4, nu=7.0)
    d = jt.JointReturnVol().fit(s["returns"]).diagnostics()
    truth = s["params"]
    assert abs(d["persistence"] - (truth["alpha"] + truth["gamma"] / 2 + truth["beta"])) < 0.03
    assert d["params"]["gamma"] > 0.03 and 4.5 < d["params"]["nu"] < 12


def test_walk_forward_joint_beats_the_unconditional_law_in_a_garch_world_and_is_close_to_the_oracle():
    s = jt.gjr_series(2600, seed=5, nu=8.0, gamma=0.12, omega=3e-6, alpha=0.05, beta=0.88)
    r, p = s["returns"], s["params"]
    oracle = lambda t: jt.paths_to_plane(jt.gjr_paths(p, s["e"][t - 1], s["h"][t - 1], 10, 1500, seed=t))
    res = jt.walk_forward(r, horizon=10, window=750, n_origins=40, n_paths=1500, refit_every=10, seed=1, oracle=oracle)
    es, crv = res["energy_score"], res["crps_logV"]
    assert es["oracle"] < es["joint"] < es["unconditional"], es                                  # the volatility clustering is worth modelling, and the truth is better still
    assert crv["joint"] < crv["unconditional"]
    # honest: with 40 origins the difference to the independent-margin version is small and not claimed as significant
    assert abs(es["joint"] - es["independent"]) / es["joint"] < 0.05


def test_walk_forward_joint_is_point_in_time_the_future_may_be_rewritten():
    s = jt.gjr_series(1500, seed=6)
    r = s["returns"]
    a = jt.walk_forward(r, horizon=10, window=750, n_origins=12, n_paths=500, refit_every=4, seed=2)
    r2 = r.copy()
    last_origin = a["origins"][-1]["origin"]
    r2[last_origin + 10:] = np.random.default_rng(0).standard_normal(len(r2) - last_origin - 10) * 0.05          # rewrite everything after the last scored block
    b = jt.walk_forward(r2, horizon=10, window=750, n_origins=12, n_paths=500, refit_every=4, seed=2)
    assert a["energy_score"] == b["energy_score"] and [o["forecast_corr"] for o in a["origins"]] == [o["forecast_corr"] for o in b["origins"]]


def test_joint_inputs_are_validated():
    with pytest.raises(ValueError):
        jt.JointReturnVol("egarch")
    with pytest.raises(ValueError):
        jt.JointReturnVol().fit(np.random.default_rng(0).standard_normal(100))
    r = jt.gjr_series(800, seed=7)["returns"]
    m = jt.JointReturnVol().fit(r)
    with pytest.raises(ValueError):
        m.forecast(r, 2)
    with pytest.raises(ValueError):
        m.forecast(r[:100], 10)
    with pytest.raises(ValueError):
        jt.walk_forward(r, horizon=10, window=500, step=5, n_origins=5)
    with pytest.raises(ValueError):
        jt.walk_forward(r[:272], horizon=10, window=250)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ multivariate densities
def test_the_multivariate_normal_and_t_densities_match_scipy_and_integrate_to_one():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((3, 3))
    S = A @ A.T + np.eye(3)
    mean = np.array([0.1, -0.2, 0.3])
    Y = rng.standard_normal((5, 3))
    assert np.allclose(mv.mvn_logpdf(Y, mean, S), stats.multivariate_normal(mean, S).logpdf(Y))
    assert np.allclose(mv.mvt_logpdf(Y, mean, S, 5.0), stats.multivariate_t(mean, S, df=5.0).logpdf(Y))
    S2, m2 = np.array([[1.0, 0.5], [0.5, 2.0]]), np.zeros(2)
    f = lambda y, x: float(np.exp(mv.mvt_logpdf(np.array([[x, y]]), m2, S2, 4.0)[0]))
    assert integrate.dblquad(f, -60, 60, -60, 60, epsabs=1e-6)[0] == pytest.approx(1.0, abs=2e-3)       # the t's tails are slow: truncation costs ~1e-4 at +-60


def test_the_em_recovers_the_scatter_and_the_degrees_of_freedom():
    rng = np.random.default_rng(1)
    S = np.array([[1.0, 0.6, 0.2], [0.6, 1.5, 0.3], [0.2, 0.3, 0.8]])
    n, nu = 20000, 5.0
    X = rng.multivariate_normal(np.zeros(3), S, n) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
    f = mv.fit_mvt(X)
    assert abs(f["nu"] - nu) / nu < 0.1 and np.abs(f["scatter"] - S).max() < 0.06
    G = rng.multivariate_normal(np.zeros(3), S, n)
    assert mv.fit_mvt(G)["nu"] > 40                                                              # a Gaussian sample: a large nu (the bound is 100)


def test_the_t_sample_has_the_stated_covariance_and_the_gaussian_ewma_weights_sum_correctly():
    F = mv.MultivariateForecast("student_t", np.zeros(2), np.array([[1.0, 0.5], [0.5, 1.0]]), 6.0)
    x = F.sample(400000, seed=1)
    assert np.allclose(np.cov(x, rowvar=False), F.covariance(), atol=0.04)
    R = np.random.default_rng(2).standard_normal((500, 3))
    m, S = mv.ewma_covariance(R, 0.97)
    assert np.allclose(S, np.eye(3), atol=0.25) and S.shape == (3, 3)
    m1, S1 = mv.ewma_covariance(R, 0.9999)
    assert np.allclose(S1, np.cov(R, rowvar=False), atol=0.02)                                    # a decay near one is the sample covariance


def test_horizon_scaling_multiplies_the_mean_and_covariance():
    R = np.random.default_rng(3).standard_normal((200, 3)) * 0.01 + 0.001
    f1, f5 = mv.fit_forecast(R, "gaussian", "sample", 1), mv.fit_forecast(R, "gaussian", "sample", 5)
    assert np.allclose(f5.mean, 5 * f1.mean) and np.allclose(f5.cov, 5 * f1.cov)


def test_mahalanobis_pit_is_uniform_when_the_model_is_true_and_not_when_the_tail_is_ignored():
    rng = np.random.default_rng(4)
    S = np.eye(4)
    n, nu = 4000, 4.0
    Y = rng.multivariate_normal(np.zeros(4), S, n) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
    tf = mv.MultivariateForecast("student_t", np.zeros(4), S, nu)
    gf = mv.MultivariateForecast("gaussian", np.zeros(4), S * nu / (nu - 2.0))
    assert stats.kstest(tf.mahalanobis_pit(Y), "uniform").pvalue > 1e-3
    assert stats.kstest(gf.mahalanobis_pit(Y), "uniform").pvalue < 1e-6


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ multivariate walk-forward
def _t_world(n, d, seed, nu=4.0, rho=0.5):
    rng = np.random.default_rng(seed)
    S = np.full((d, d), rho) + (1 - rho) * np.eye(d)
    return rng.multivariate_normal(np.zeros(d), S, n) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None] * 0.01, S * 1e-4


def test_shrinkage_beats_the_sample_covariance_when_the_window_is_short_and_the_t_beats_the_gaussian_on_heavy_tails():
    R, _ = _t_world(500, 20, 5)
    res = mv.walk_forward(R, window=60, n_draws=100, seed=1, max_origins=300)["models"]
    assert res["gaussian_lw"]["log_score"] < res["gaussian_sample"]["log_score"] - 1.0           # d = 20 with 60 rows: the sample covariance is nearly singular
    R2, _ = _t_world(900, 5, 6)
    r2 = mv.walk_forward(R2, window=250, n_draws=100, seed=1, max_origins=400)["models"]
    assert r2["student_t_lw"]["log_score"] < r2["gaussian_lw"]["log_score"] - 0.02
    assert r2["student_t_lw"]["mahalanobis_pit_ks_p"] > r2["gaussian_lw"]["mahalanobis_pit_ks_p"]


def test_the_variogram_score_separates_the_correlation_structure_that_the_energy_score_barely_sees():
    rng = np.random.default_rng(7)
    d, n = 6, 800
    C = np.full((d, d), 0.8) + 0.2 * np.eye(d)
    Y = rng.multivariate_normal(np.zeros(d), C, n)
    right = mv.MultivariateForecast("gaussian", np.zeros(d), C)
    wrong = mv.MultivariateForecast("gaussian", np.zeros(d), np.eye(d))
    e_r = np.mean([sc.energy_score(right.sample(150, i)[None], Y[i][None])[0] for i in range(n)])
    e_w = np.mean([sc.energy_score(wrong.sample(150, i)[None], Y[i][None])[0] for i in range(n)])
    v_r = np.mean([sc.variogram_score(right.sample(150, i)[None], Y[i][None])[0] for i in range(n)])
    v_w = np.mean([sc.variogram_score(wrong.sample(150, i)[None], Y[i][None])[0] for i in range(n)])
    assert v_r < v_w and (v_w - v_r) / v_r > 2 * (e_w - e_r) / e_r                                 # the relative separation is far larger for the variogram score


def test_multivariate_walk_forward_is_point_in_time():
    R, _ = _t_world(300, 4, 8)
    a = mv.walk_forward(R, window=100, n_draws=50, seed=3, max_origins=100)["models"]["gaussian_lw"]["per_origin_log_score"]
    R2 = R.copy()
    R2[251:] = 9.0                                                                                # rewrite rows after origin 250's realised row
    b = mv.walk_forward(R2, window=100, n_draws=50, seed=3, max_origins=100)["models"]["gaussian_lw"]["per_origin_log_score"]
    assert np.allclose(a[:51], b[:51])                                                           # origins whose window and realised row are <= 250 are untouched


def test_multivariate_inputs_are_validated():
    R = np.random.default_rng(9).standard_normal((100, 3))
    with pytest.raises(ValueError):
        mv.fit_forecast(R[:10], "gaussian")
    with pytest.raises(ValueError):
        mv.fit_forecast(R, "laplace")
    with pytest.raises(ValueError):
        mv.fit_forecast(np.where(R > 2, np.nan, R), "gaussian")
    with pytest.raises(ValueError):
        mv.fit_forecast(R[:, :1], "gaussian")
    with pytest.raises(ValueError):
        mv.estimate_cov(R, "pca")
    with pytest.raises(ValueError):
        mv.ewma_covariance(R, 1.0)
    with pytest.raises(ValueError):
        mv.walk_forward(R, window=50, models=[("x", "gaussian", "pca")])
    with pytest.raises(ValueError):
        dep = R[:60].copy()
        dep[:, 1] = 2.0 * dep[:, 0]                                                                # an exactly dependent column: the covariance is singular
        mv.fit_forecast(dep, "gaussian", "sample")
