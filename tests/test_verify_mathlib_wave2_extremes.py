"""Independent verification of src/mathlib/evtmv.py (MASTER_SPEC 17.8): copula samplers against Kendall's tau and exact values, tail-dependence coefficients and the chi / chi-bar measures against closed forms
(Gumbel: chi(q) = 2 - 2^(1/theta) at every level, chi-bar(q) from the exact joint exceedance probability; t: Demarta-McNeil formula; Gaussian: chi-bar -> rho), the Pickands estimators against the logistic
dependence function, and Heffernan-Tawn parameter recovery from the model itself and from copulas with known limits (Gaussian: a = rho^2, b = 1/2 at large thresholds; Gumbel: a = 1, b = 0; independence: a = b = 0)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kendalltau, multivariate_normal, norm
from scipy.stats import t as t_dist

from src.mathlib import evtmv as ev


def test_gumbel_sampler_has_uniform_margins_and_the_exact_kendall_tau_and_theta_one_is_independence():
    for theta in (1.5, 2.5, 4.0):
        U = ev.gumbel_copula_sample(theta, 60000, seed=1)
        assert abs(U.mean() - 0.5) < 0.005 and abs(U.std() - 1 / np.sqrt(12)) < 0.005 and U.min() > 0 and U.max() < 1
        assert kendalltau(U[:20000, 0], U[:20000, 1])[0] == pytest.approx(1 - 1 / theta, abs=0.015)
    I = ev.gumbel_copula_sample(1.0, 20000, seed=2)
    assert abs(np.corrcoef(I.T)[0, 1]) < 0.03
    # exact joint cdf: C(u, v) = exp(-((-ln u)^th + (-ln v)^th)^(1/th)) against the sample
    U = ev.gumbel_copula_sample(2.0, 400000, seed=3)
    for (a, b) in ((0.3, 0.6), (0.8, 0.8), (0.95, 0.9)):
        exact = np.exp(-(((-np.log(a)) ** 2 + (-np.log(b)) ** 2) ** 0.5))
        assert np.mean((U[:, 0] <= a) & (U[:, 1] <= b)) == pytest.approx(exact, abs=4 * np.sqrt(exact * (1 - exact) / 400000))
    with pytest.raises(ValueError):
        ev.gumbel_copula_sample(0.5, 100)


def test_gumbel_chi_is_flat_in_the_level_and_chi_bar_follows_the_exact_finite_level_formula_with_limit_one():
    for theta in (1.5, 2.5, 4.0):
        lam = 2 - 2 ** (1 / theta)
        assert ev.gumbel_tail_dependence(theta) == pytest.approx(lam)
        U = ev.gumbel_copula_sample(theta, 600000, seed=4)
        for q in (0.9, 0.97):
            c = ev.chi_chibar(U[:, 0], U[:, 1], q)
            joint = 1 - 2 * q + q ** (2 ** (1 / theta))                                                          # exact P(U > q, V > q) for the Gumbel copula
            assert c["chi"] == pytest.approx(lam, abs=0.03)                                                     # chi(q) = 2 - 2^(1/theta) exactly at every q
            assert c["chibar"] == pytest.approx(2 * np.log(1 - q) / np.log(joint) - 1, abs=0.03)
        assert 2 * np.log(1 - 1 + 1e-12) / np.log(1 - 2 * (1 - 1e-12) + (1 - 1e-12) ** (2 ** (1 / theta))) - 1 > 0.9      # exact chi-bar(q) -> 1 as q -> 1 (asymptotic dependence)
    emp = [ev.tail_dependence_empirical(U[:, 0], U[:, 1], k) for k in (300, 3000, 30000)]
    assert emp[1] == pytest.approx(lam, abs=0.03) and all(abs(e - lam) < 0.06 for e in emp)


def test_student_t_tail_dependence_matches_the_closed_form_for_small_exceedance_fractions_and_is_symmetric():
    for rho, nu in ((0.5, 4.0), (0.3, 3.0)):
        lam = 2 * t_dist.cdf(-np.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)
        U = ev.t_copula_sample(rho, nu, 1_000_000, seed=2)
        up, lo = ev.tail_dependence_empirical(U[:, 0], U[:, 1], 500), ev.tail_dependence_empirical(U[:, 0], U[:, 1], 500, upper=False)
        assert up == pytest.approx(lam, abs=0.04) and lo == pytest.approx(lam, abs=0.04)                      # finite-k estimates are biased upward; at k/n = 5e-4 within 0.04
        wide = ev.tail_dependence_empirical(U[:, 0], U[:, 1], 50000)
        assert wide > up                                                                                        # the documented finite-k bias: a wider tail window overstates lambda
    with pytest.raises(ValueError):
        ev.t_copula_sample(1.0, 4.0, 10)


def test_gaussian_copula_is_asymptotically_independent_chi_decays_and_chi_bar_approaches_rho_from_the_exact_finite_level_value():
    for rho in (0.3, 0.7):
        U = ev.gaussian_copula_sample(rho, 1_000_000, seed=3)
        chis = []
        for q in (0.95, 0.99):
            c = ev.chi_chibar(U[:, 0], U[:, 1], q)
            z = norm.ppf(q)
            joint = multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([-z, -z])                           # P(Z1 > z, Z2 > z)
            assert c["chibar"] == pytest.approx(2 * np.log(1 - q) / np.log(joint) - 1, abs=0.02)
            assert c["chibar"] < rho + 0.01                                                                     # below the limit rho at finite levels
            chis.append(c["chi"])
        assert chis[1] < chis[0] and chis[1] < 0.3 * rho + 0.1                                                  # chi decays towards 0 (asymptotic independence)
    with pytest.raises(ValueError):
        ev.chi_chibar(U[:2000, 0], U[:2000, 1], 0.9999)                                                           # no joint exceedances: refused, not NaN


def test_pickands_estimators_recover_the_logistic_dependence_function_and_independence_and_respect_the_bounds():
    for theta in (1.5, 2.5, 4.0):
        U = ev.gumbel_copula_sample(theta, 20000, seed=5)
        for m in ("cfg", "pickands"):
            pk = ev.pickands_function(U[:, 0], U[:, 1], method=m)
            t = pk["t"]
            assert np.abs(pk["A"] - ((1 - t) ** theta + t ** theta) ** (1 / theta)).max() < 0.02, (theta, m)
            assert np.all(pk["A"] >= np.maximum(t, 1 - t) - 1e-12) and np.all(pk["A"] <= 1 + 1e-12) and pk["A"][0] == pk["A"][-1] == 1.0
            assert pk["lambda_upper"] == pytest.approx(2 - 2 ** (1 / theta), abs=0.03) and pk["extremal_coefficient"] == pytest.approx(2 ** (1 / theta), abs=0.03)
    I = ev.gumbel_copula_sample(1.0, 20000, seed=6)
    assert np.abs(ev.pickands_function(I[:, 0], I[:, 1])["A"] - 1).max() < 0.03                                 # independence: A = 1
    with pytest.raises(ValueError):
        ev.pickands_function(I[:, 0], I[:, 1], method="nonsense")


def test_heffernan_tawn_fit_recovers_the_parameters_of_its_own_model_and_the_limits_for_known_copulas():
    x, y = ev.simulate_ht_model(0.5, 0.3, 0.0, 0.4, 20000, 2.0, seed=4)
    f = ev.fit_conditional_extremes(x, y, 0.5, margins="given")
    assert f["a"] == pytest.approx(0.5, abs=0.04) and f["b"] == pytest.approx(0.3, abs=0.06) and f["sigma"] == pytest.approx(0.4, abs=0.05) and abs(f["mu"]) < 0.08
    G = ev.gumbel_copula_sample(2.5, 200000, seed=6)
    fg = ev.fit_conditional_extremes(G[:, 0], G[:, 1], 0.95)
    assert fg["a"] > 0.9 and abs(fg["b"]) < 0.3                                                                  # asymptotic dependence: a -> 1, b -> 0
    N = ev.gaussian_copula_sample(0.0, 200000, seed=7)
    fn = ev.fit_conditional_extremes(N[:, 0], N[:, 1], 0.95)
    assert abs(fn["a"]) < 0.06 and abs(fn["b"]) < 0.08                                                           # independence: a = b = 0
    for rho in (0.5, 0.8):
        U = ev.gaussian_copula_sample(rho, 200000, seed=5)
        fr = ev.fit_conditional_extremes(U[:, 0], U[:, 1], 0.95)
        assert fr["a"] == pytest.approx(rho ** 2, abs=0.06)                                                      # a = rho^2 (Heffernan-Tawn; Keef et al. for Laplace margins), finite-threshold bias
        assert 0.15 < fr["b"] < 0.7                                                                             # b -> 1/2 only slowly: measured 0.26 (rho .5) and 0.42 (rho .8) at the 95th percentile of 200000 points
    sim = ev.simulate_conditional_extremes(f, 6.0, n=4000, seed=1)
    assert abs(sim.mean() - (f["a"] * 6.0 + 6.0 ** f["b"] * f["mu"])) < 0.15
    with pytest.raises(ValueError):
        ev.fit_conditional_extremes(x[:100], y[:100], 0.9)
    with pytest.raises(ValueError):
        ev.fit_conditional_extremes(x, y, 0.999999)
