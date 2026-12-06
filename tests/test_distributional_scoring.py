"""Scoring rules, PIT diagnostics and coverage tests of ``src/distributional/scoring.py`` against analytical benchmarks, independent quadrature, the existing platform implementations and Monte Carlo
simulations with known truth (rates judged through Wilson intervals). Seeds are fixed."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.distributional import scoring as sc
from src.models.probabilistic import crps_gaussian
from src.risk.var import christoffersen_test, kupiec_test


def _wilson_contains(k, n, p):
    """True unless the 95% Wilson interval of k/n excludes p. A rate that the guarantee says is p is contradicted only when the interval lies entirely on one side."""
    lo, hi = sc.wilson(k, n, 0.99)
    return lo <= p <= hi


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ CRPS closed forms
@pytest.mark.parametrize("y,mu,s", [(0.3, 0.0, 1.0), (-2.0, 0.5, 0.7), (4.0, 0.0, 2.0), (0.01, 0.0, 1.0)])
def test_normal_crps_matches_quadrature_and_the_platform_closed_form(y, mu, s):
    ours = sc.crps_normal([y], mu, s)[0]
    quad = sc.crps_quadrature(lambda x: stats.norm.cdf(x, mu, s), y, mu - 12 * s - abs(y), mu + 12 * s + abs(y))
    assert ours == pytest.approx(quad, abs=1e-7)
    assert ours == pytest.approx(float(crps_gaussian(np.array([y]), np.array([mu]), np.array([s]))[0]), abs=1e-12)


def test_normal_crps_at_the_centre_is_sigma_times_the_known_constant():
    assert sc.crps_normal([0.0], 0.0, 1.0)[0] == pytest.approx((math.sqrt(2.0) - 1.0) / math.sqrt(math.pi), rel=1e-12)
    assert sc.crps_normal([0.0], 0.0, 3.0)[0] == pytest.approx(3.0 * (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi), rel=1e-12)


@pytest.mark.parametrize("nu", [3.0, 5.0, 30.0])
@pytest.mark.parametrize("y", [-1.7, 0.0, 0.6, 4.0])
def test_student_t_crps_matches_quadrature(nu, y):
    mu, s = 0.2, 1.3
    ours = sc.crps_student_t([y], mu, s, nu)[0]
    quad = sc.crps_quadrature(lambda x: stats.t.cdf((x - mu) / s, nu), y, mu - 600.0, mu + 600.0, n=600001)      # tails beyond 600 contribute O(1e-6) for nu >= 3
    assert ours == pytest.approx(quad, abs=3e-5)


def test_student_t_crps_tends_to_the_normal_as_nu_grows():
    y = np.array([-1.0, 0.5, 2.0])
    assert np.allclose(sc.crps_student_t(y, 0.0, 1.0, 1e5), sc.crps_normal(y, 0.0, 1.0), atol=1e-4)


def test_mixture_crps_matches_quadrature_and_reduces_to_the_normal_for_one_component():
    w, m, s = np.array([0.3, 0.7]), np.array([-1.0, 1.5]), np.array([0.5, 1.2])
    for y in (-1.2, 0.4, 3.0):
        ours = sc.crps_mixture_normal([y], w, m, s)[0]
        quad = sc.crps_quadrature(lambda x: (w * stats.norm.cdf((x[:, None] - m) / s)).sum(axis=1), y, -20, 20, n=200001)
        assert ours == pytest.approx(quad, abs=1e-7)
    assert sc.crps_mixture_normal([0.7], [1.0], [0.1], [2.0])[0] == pytest.approx(sc.crps_normal([0.7], 0.1, 2.0)[0], abs=1e-12)


def test_ensemble_crps_converges_to_the_closed_form():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(200)
    draws = rng.standard_normal((200, 4000))
    assert np.abs(sc.crps_samples(draws, y).mean() - sc.crps_normal(y, 0.0, 1.0).mean()) < 0.01


def test_quantile_crps_approximates_the_closed_form_from_a_dense_grid_and_is_coarser_from_a_sparse_one():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(4000)
    dense = np.linspace(0.005, 0.995, 199)
    q = np.tile(stats.norm.ppf(dense), (len(y), 1))
    approx, exact = sc.crps_quantiles(dense, q, y).mean(), sc.crps_normal(y, 0.0, 1.0).mean()
    assert abs(approx - exact) / exact < 0.01
    sparse = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    coarse = sc.crps_quantiles(sparse, np.tile(stats.norm.ppf(sparse), (len(y), 1)), y).mean()
    assert abs(coarse - exact) / exact > abs(approx - exact) / exact                                      # honest: the sparse approximation is worse


def test_pinball_known_values():
    p = sc.pinball([0.1, 0.9], np.array([[0.0, 1.0], [0.0, 1.0]]), [2.0, -1.0])
    assert np.allclose(p, [[0.1 * 2.0, 0.9 * 1.0], [0.9 * 1.0, 0.1 * 2.0]])


def test_interval_score_known_values():
    s = sc.interval_score([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 2.0, -0.5], 0.1)
    assert np.allclose(s, [1.0, 1.0 + 20.0 * 1.0, 1.0 + 20.0 * 0.5])


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ log scores
def test_log_scores_match_the_densities_and_the_mixture_collapses():
    y = np.array([-0.3, 1.1])
    assert np.allclose(sc.log_score_normal(y, 0.2, 1.4), -stats.norm.logpdf(y, 0.2, 1.4))
    assert np.allclose(sc.log_score_student_t(y, 0.2, 1.4, 4.0), -stats.t.logpdf(y, 4.0, 0.2, 1.4))
    assert np.allclose(sc.log_score_mixture_normal(y, [0.5, 0.5], [0.2, 0.2], [1.4, 1.4]), sc.log_score_normal(y, 0.2, 1.4))


def test_kde_log_score_is_close_to_the_true_log_score_for_many_draws():
    rng = np.random.default_rng(2)
    y = rng.standard_normal(300)
    draws = rng.standard_normal((300, 3000))
    assert abs(sc.log_score_samples(draws, y).mean() - sc.log_score_normal(y, 0, 1).mean()) < 0.05


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ multivariate
def _brute_energy(x, y, fair=True):
    n = len(x)
    a = np.mean([np.linalg.norm(xi - y) for xi in x])
    b = sum(np.linalg.norm(x[i] - x[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1) if fair else n * n)
    return a - 0.5 * b


def test_energy_score_equals_a_brute_force_double_loop_and_the_crps_in_one_dimension():
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal((1, 30, 3)), rng.standard_normal((1, 3))
    assert sc.energy_score(x, y)[0] == pytest.approx(_brute_energy(x[0], y[0]), abs=1e-12)
    assert sc.energy_score(x, y, fair=False)[0] == pytest.approx(_brute_energy(x[0], y[0], fair=False), abs=1e-12)
    x1, y1 = rng.standard_normal((5, 40, 1)), rng.standard_normal((5, 1))
    assert np.allclose(sc.energy_score(x1, y1), sc.crps_samples(x1[:, :, 0], y1[:, 0]), atol=1e-12)


def _mv_expected(score, cov_true, cov_fc, n_fc=100, m=1500, seed=0, **kw):
    rng = np.random.default_rng(seed)
    L, Lf = np.linalg.cholesky(cov_true), np.linalg.cholesky(cov_fc)
    y = rng.standard_normal((m, cov_true.shape[0])) @ L.T
    x = rng.standard_normal((m, n_fc, cov_true.shape[0])) @ Lf.T
    return float(score(x, y, **kw).mean())


def test_energy_score_is_proper_the_true_covariance_beats_a_wrong_scale():
    C = np.array([[1.0, 0.6], [0.6, 1.0]])
    true = _mv_expected(sc.energy_score, C, C, seed=4)
    for k in (0.6, 1.5):
        assert true < _mv_expected(sc.energy_score, C, C * k * k, seed=4)


def test_variogram_score_sees_the_wrong_correlation_where_the_true_one_wins():
    C, W = np.array([[1.0, 0.8], [0.8, 1.0]]), np.eye(2)
    assert _mv_expected(sc.variogram_score, C, C, seed=5) < _mv_expected(sc.variogram_score, C, W, seed=5)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ propriety
@pytest.mark.parametrize("score", ["crps", "log", "pinball05", "interval90"])
def test_proper_rules_are_minimised_at_the_true_scale(score):
    r = sc.propriety_curve(score, n=60000, seed=7)
    assert abs(r["argmin"] - 1.0) <= 0.1, r
    i1 = int(np.argmin(np.abs(np.array(r["grid"]) - 1.0)))
    worse = [m for g, m in zip(r["grid"], r["mean"]) if abs(g - 1.0) > 0.45]
    assert min(worse) > r["mean"][i1]


def test_an_improper_rule_is_not_minimised_at_the_truth():
    r = sc.propriety_curve("squared_error_of_sigma", n=60000, seed=7)
    assert abs(r["argmin"] - math.sqrt(2 / math.pi)) <= 0.06 and abs(r["argmin"] - 1.0) > 0.15


def test_the_log_score_punishes_a_thin_tail_more_than_the_crps_does():
    rng = np.random.default_rng(8)
    y = rng.standard_t(3, 20000)
    narrow = (sc.log_score_normal(y, 0, 1).mean(), sc.crps_normal(y, 0, 1).mean())
    t3 = (sc.log_score_student_t(y, 0, 1, 3.0).mean(), sc.crps_student_t(y, 0, 1, 3.0).mean())
    assert narrow[0] - t3[0] > 0.3 and narrow[1] > t3[1]


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ PIT and tests of calibration
def test_pit_of_the_true_model_is_uniform_with_the_nominal_rejection_rate():
    """KS and Berkowitz, 400 replications of n = 300: the rejection rate at 5% must not be contradicted by the Wilson interval."""
    rng = np.random.default_rng(9)
    ks_rej = bk_rej = 0
    reps = 400
    for _ in range(reps):
        y = rng.standard_normal(300)
        d = sc.pit_diagnostics(sc.pit_normal(y, 0.0, 1.0))
        ks_rej += d["ks"]["p_value"] < 0.05
        bk_rej += d["berkowitz"]["p_value"] < 0.05
    assert _wilson_contains(ks_rej, reps, 0.05) and _wilson_contains(bk_rej, reps, 0.05), (ks_rej, bk_rej)


@pytest.mark.parametrize("scale,reading", [(0.6, "too narrow"), (1.7, "too wide")])
def test_pit_detects_a_wrong_scale_and_names_the_direction(scale, reading):
    y = np.random.default_rng(10).standard_normal(600)
    d = sc.pit_diagnostics(sc.pit_normal(y, 0.0, scale))
    assert d["ks"]["p_value"] < 1e-4 and reading in d["shape"]["reading"]


def test_pit_detects_a_bias_and_the_berkowitz_test_a_serial_dependence():
    rng = np.random.default_rng(11)
    y = rng.standard_normal(600)
    assert "biased" in sc.pit_diagnostics(sc.pit_normal(y + 0.4, 0.0, 1.0))["shape"]["reading"]
    z = np.zeros(600)
    for t in range(1, 600):
        z[t] = 0.5 * z[t - 1] + math.sqrt(1 - 0.25) * rng.standard_normal()
    b = sc.berkowitz_test(stats.norm.cdf(z))
    assert b["p_value"] < 1e-6 and 0.3 < b["rho"] < 0.7
    assert sc.berkowitz_test(stats.norm.cdf(rng.standard_normal(600)))["p_value"] > 1e-3


def test_berkowitz_is_small_for_scores_with_exact_null_moments():
    z = stats.norm.ppf((np.arange(500) + 0.5) / 500)
    np.random.default_rng(0).shuffle(z)
    b = sc.berkowitz_test(stats.norm.cdf(z))
    assert b["statistic"] < 8.0                                                                           # a permuted near-perfect sample (the chi-square(3) 99% point is 11.3)


def test_pit_of_a_mixture_forecast_is_uniform_under_its_own_mixture():
    rng = np.random.default_rng(12)
    w, m, s = np.array([0.4, 0.6]), np.array([-1.0, 1.2]), np.array([0.5, 0.8])
    k = rng.random(5000) < w[0]
    y = np.where(k, rng.normal(m[0], s[0], 5000), rng.normal(m[1], s[1], 5000))
    p = sc.pit_mixture_normal(y, w, m, s)
    assert stats.kstest(p, "uniform").pvalue > 0.01


def test_ensemble_pit_matches_the_parametric_pit():
    rng = np.random.default_rng(13)
    y = rng.standard_normal(2000)
    d = rng.standard_normal((2000, 4000))
    assert np.abs(sc.pit_samples(d, y) - sc.pit_normal(y, 0.0, 1.0)).max() < 0.06


def test_thinning_is_reported_and_short_series_say_so():
    d = sc.pit_diagnostics(np.random.default_rng(1).random(100), stride=10)
    assert d["n_all"] == 100 and d["n_tested"] == 10 and "warning" in d and "ks" not in d


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ coverage
def test_kupiec_and_christoffersen_agree_with_the_platform_risk_module():
    rng = np.random.default_rng(14)
    h = (rng.random(400) < 0.08).astype(float)
    k = sc.kupiec(h, 0.05)
    stat, p = kupiec_test(int(h.sum()), 400, 0.95)
    assert k["statistic"] == pytest.approx(stat, rel=1e-9) and k["p_value"] == pytest.approx(p, rel=1e-9)
    h2 = np.r_[np.zeros(100), np.ones(5), np.zeros(100), np.ones(4), np.zeros(91)]
    c = sc.christoffersen(h2)
    s2, p2 = christoffersen_test(pd.Series(h2))
    assert c["statistic"] == pytest.approx(s2, rel=1e-9) and c["p_value"] == pytest.approx(p2, rel=1e-9) and c["p_value"] < 0.001


def test_coverage_of_the_true_interval_has_the_nominal_size_and_a_narrow_one_is_caught():
    rng = np.random.default_rng(15)
    reps, rej_k, rej_c, rej_cc = 300, 0, 0, 0
    z = stats.norm.ppf(0.95)
    for _ in range(reps):
        y = rng.standard_normal(500)
        r = sc.coverage_report(y, -z, z, 0.9)
        rej_k += r["kupiec"]["p_value"] < 0.05
        rej_c += r["christoffersen"]["p_value"] < 0.05
        rej_cc += r["conditional_coverage"]["p_value"] < 0.05
    assert all(_wilson_contains(k, reps, 0.05) for k in (rej_k, rej_c, rej_cc)), (rej_k, rej_c, rej_cc)
    y = rng.standard_normal(1000)
    r = sc.coverage_report(y, -1.0, 1.0, 0.9)
    assert r["coverage"] < 0.75 and r["kupiec"]["p_value"] < 1e-6 and r["coverage_interval"][1] < 0.9


def test_conditional_coverage_catches_clustered_misses_with_the_right_average_coverage():
    """Right on average, wrong when it matters: the volatility switches between regimes, the intervals have a constant width."""
    rng = np.random.default_rng(16)
    n = 3000
    vol = np.exp(np.where(np.arange(n) // 150 % 2 == 0, -0.7, 0.7))
    y = vol * rng.standard_normal(n)
    s = float(np.sqrt((vol ** 2).mean()))
    r = sc.coverage_report(y, -1.645 * s, 1.645 * s, 0.9)
    assert abs(r["coverage"] - 0.9) < 0.06 and r["christoffersen"]["p_value"] < 1e-3
    ok = sc.coverage_report(y, -1.645 * vol, 1.645 * vol, 0.9)
    assert ok["conditional_coverage"]["p_value"] > 0.001


def test_dynamic_quantile_test_has_the_right_size_and_power():
    rng = np.random.default_rng(17)
    reps, rej, rej_const = 250, 0, 0
    for _ in range(reps):
        vol = np.exp(0.5 * rng.standard_normal(600))                                                      # a quantile forecast that varies and is right
        y = vol * rng.standard_normal(600)
        q = vol * stats.norm.ppf(0.05)
        rej += sc.dynamic_quantile_test((y < q).astype(float), q, 0.05)["p_value"] < 0.05
        z = rng.standard_normal(600)
        rej_const += sc.dynamic_quantile_test((z < stats.norm.ppf(0.05)).astype(float), np.full(600, stats.norm.ppf(0.05)), 0.05)["p_value"] < 0.05
    assert _wilson_contains(rej, reps, 0.05) and _wilson_contains(rej_const, reps, 0.05), (rej, rej_const)
    n = 2000
    vol = np.where(np.arange(n) // 100 % 2 == 0, 0.5, 2.0)
    y = vol * rng.standard_normal(n)
    q = np.full(n, 1.2 * stats.norm.ppf(0.05))
    assert sc.dynamic_quantile_test((y < q).astype(float), q, 0.05)["p_value"] < 1e-6


def test_mincer_zarnowitz_recovers_the_slope_and_flags_an_overconfident_forecast():
    rng = np.random.default_rng(18)
    f = rng.standard_normal(3000)
    y = 0.4 * f + rng.standard_normal(3000)                                                               # the forecast claims a coefficient 1, the truth is 0.4
    r = sc.mincer_zarnowitz(y, f)
    assert abs(r["slope"] - 0.4) < 0.08 and r["p_value"] < 1e-6 and abs(r["intercept"]) < 0.1
    y2 = f + rng.standard_normal(3000)
    assert sc.mincer_zarnowitz(y2, f)["p_value"] > 0.001


def test_mincer_zarnowitz_hac_variance_controls_the_size_under_overlap():
    """5-step overlapping sums: the naive Wald test over-rejects the TRUE hypothesis (a, b) = (0, 1); the Newey-West test with lag 2(h-1) = 8 removes most of the distortion but not all of it (`scripts/run_distributional_studies.py` mz_size, 1000 replications: naive 49% at n = 800 and 48% at n = 2500; lag 4: 13.7%; lag 8: 9%; the 200-replication run in this test saw about 45-56% naive)."""
    rng = np.random.default_rng(19)
    reps, rej_naive, rej_hac = 200, 0, 0
    for _ in range(reps):
        e = rng.standard_normal(804)
        f = np.convolve(rng.standard_normal(804), np.ones(5), "valid")[:800]
        y = f + np.convolve(e, np.ones(5), "valid")[:800]                                                 # truth: y = f + overlapping noise, so (0, 1) holds
        rej_naive += sc.mincer_zarnowitz(y, f, 0)["p_value"] < 0.05
        rej_hac += sc.mincer_zarnowitz(y, f, 8)["p_value"] < 0.05
    assert rej_naive / reps > 0.3 and rej_hac / reps < 0.15 and rej_hac < rej_naive / 3, (rej_naive, rej_hac)


def test_variance_calibration_recovers_a_scale_that_is_too_small():
    rng = np.random.default_rng(20)
    sig = np.exp(0.3 * rng.standard_normal(4000))
    y = 1.5 * sig * rng.standard_normal(4000)
    r = sc.variance_calibration(y, np.zeros(4000), sig)
    assert abs(r["slope"] - 2.25) < 0.4 and r["p_value"] < 1e-6


def test_scoreboard_ranks_the_true_model_first_on_every_proper_score():
    rng = np.random.default_rng(21)
    n = 3000
    sig = np.exp(0.4 * rng.standard_normal(n))
    mu = 0.3 * rng.standard_normal(n)
    y = mu + sig * rng.standard_normal(n)
    true = sc.scoreboard(y, mu, sig)
    for other in (sc.scoreboard(y, mu, sig * 1.6), sc.scoreboard(y, np.zeros(n), sig), sc.scoreboard(y, mu, np.full(n, sig.mean()))):
        assert true["crps"] < other["crps"] and true["log_score"] < other["log_score"]
    assert true["pit"]["ks"]["p_value"] > 0.001 and abs(true["coverage"]["0.9"]["coverage"] - 0.9) < 0.03


def test_the_scoreboard_t_family_and_per_forecast_vectors():
    rng = np.random.default_rng(22)
    y = rng.standard_t(4, 1000)
    sb = sc.scoreboard(y, 0.0, 1.0, family="student_t", nu=4.0)
    assert sb["family"] == "student_t" and len(sb["per_forecast"]["crps"]) == 1000 and sb["sharpness"]["mean_sigma"] == pytest.approx(math.sqrt(2.0))
    assert sb["pit"]["ks"]["p_value"] > 1e-3


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ invalid input
@pytest.mark.parametrize("bad", [[1.0, float("nan")], [1.0, float("inf")], [True, False], ["a", "b"], [[1.0], [2.0]]])
def test_vectors_refuse_nan_infinity_booleans_strings_and_ragged_shapes(bad):
    with pytest.raises(ValueError):
        sc.as_vector(bad, "x", min_len=2)


def test_scores_refuse_a_nonpositive_scale_wrong_lengths_and_a_bad_nu():
    with pytest.raises(ValueError):
        sc.crps_normal([0.0, 1.0], 0.0, 0.0)
    with pytest.raises(ValueError):
        sc.crps_normal([0.0, 1.0], [0.0, 1.0, 2.0], 1.0)
    with pytest.raises(ValueError):
        sc.crps_student_t([0.0], 0.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        sc.pinball([0.5, 0.4], np.zeros((1, 2)), [0.0])
    with pytest.raises(ValueError):
        sc.interval_score([1.0], [0.0], [0.5], 0.1)
    with pytest.raises(ValueError):
        sc.coverage_report([0.0] * 30, 0.0, 1.0, 1.5)
    with pytest.raises(ValueError):
        sc.pit_histogram([0.2, 1.4])
    with pytest.raises(ValueError):
        sc.mincer_zarnowitz(np.zeros(30), np.ones(30))
    with pytest.raises(ValueError):
        sc.energy_score(np.zeros((2, 1, 2)), np.zeros((2, 2)))


def test_extreme_values_stay_finite():
    y = np.array([1e8, -1e8, 0.0])
    assert np.isfinite(sc.crps_normal(y, 0.0, 1e-3)).all() and np.isfinite(sc.crps_student_t(y, 0.0, 1e-3, 2.5)).all()
    assert np.isfinite(sc.log_score_normal(y, 0.0, 1.0)).all()
