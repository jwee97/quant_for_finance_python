"""Multivariate extremes (src/mathlib/evtmv.py) against known models: the Gumbel-Hougaard copula (Kendall's tau, lambda_U, Pickands function), the Student t copula (existing student_tail_dependence), the Gaussian
copula (asymptotic independence) and the Heffernan-Tawn model (parameter recovery on exact draws and the dependence regimes)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kendalltau

from src.mathlib import evtmv as ev
from src.probability.dynamic_copula import student_tail_dependence


@pytest.mark.parametrize("theta", [1.5, 2.5])
def test_the_gumbel_sampler_has_the_known_kendall_tau_and_tail_dependence(theta):
    C = ev.gumbel_copula_sample(theta, 60000, 1)
    assert C.min() > 0 and C.max() < 1
    assert kendalltau(C[:, 0], C[:, 1])[0] == pytest.approx(1 - 1 / theta, abs=0.01)
    assert np.allclose(np.sort(C[:, 0])[[6000, 30000, 54000]], [0.1, 0.5, 0.9], atol=0.01)            # uniform margins
    lam = ev.gumbel_tail_dependence(theta)
    ests = ev.tail_dependence_curve(C[:, 0], C[:, 1], (300, 1000, 3000))
    assert np.all(np.abs(ests - lam) < 0.05)
    assert ev.tail_dependence_empirical(C[:, 0], C[:, 1], 1000, upper=False) < ev.tail_dependence_empirical(C[:, 0], C[:, 1], 1000)     # the Gumbel copula is upper-tail dependent only: the lower-tail estimate is smaller


def test_independence_and_comonotonicity_are_the_extreme_cases_of_the_estimator():
    r = np.random.default_rng(0)
    u, v = r.uniform(size=20000), r.uniform(size=20000)
    assert ev.tail_dependence_empirical(u, v, 200) == pytest.approx(0.01, abs=0.02)                   # k/n for independent uniforms
    assert ev.tail_dependence_empirical(u, u, 500) == pytest.approx(1.0)
    assert ev.tail_dependence_empirical(u, -u, 500) == 0.0
    with pytest.raises(ValueError):
        ev.tail_dependence_empirical(u, v[:-1], 10)


def test_the_student_t_copula_tail_dependence_matches_the_existing_formula():
    T = ev.t_copula_sample(0.5, 4, 150000, 2)
    ref = float(student_tail_dependence(0.5, 4))
    assert ev.tail_dependence_empirical(T[:, 0], T[:, 1], 500) == pytest.approx(ref, abs=0.04)
    assert ev.tail_dependence_empirical(T[:, 0], T[:, 1], 500, upper=False) == pytest.approx(ref, abs=0.04)   # symmetric: lower equals upper
    G = ev.gaussian_copula_sample(0.5, 150000, 3)
    assert ev.tail_dependence_empirical(G[:, 0], G[:, 1], 150) < ref - 0.05                              # a Gaussian copula with the same correlation has (asymptotically) none


def test_chi_and_chibar_separate_asymptotic_dependence_from_independence():
    C = ev.gumbel_copula_sample(2.5, 100000, 1)
    G = ev.gaussian_copula_sample(0.7, 100000, 3)
    chi_g = [ev.chi_chibar(C[:, 0], C[:, 1], q)["chi"] for q in (0.9, 0.99)]
    chi_n = [ev.chi_chibar(G[:, 0], G[:, 1], q)["chi"] for q in (0.9, 0.95, 0.99)]
    assert chi_g[1] == pytest.approx(ev.gumbel_tail_dependence(2.5), abs=0.04) and abs(chi_g[1] - chi_g[0]) < 0.08           # settles at lambda_U
    assert chi_n[0] > chi_n[1] > chi_n[2]                                                                                   # keeps falling towards 0
    cb_g = [ev.chi_chibar(C[:, 0], C[:, 1], q)["chibar"] for q in (0.9, 0.99)]
    assert cb_g[1] > cb_g[0] and cb_g[1] > 0.8                                                                              # approaches 1 (slowly)
    assert ev.chi_chibar(G[:, 0], G[:, 1], 0.99)["chibar"] < 0.7 < cb_g[1]                                                  # stays well below 1 under asymptotic independence
    with pytest.raises(ValueError):
        ev.chi_chibar(C[:50, 0], C[:50, 1], 0.999)


@pytest.mark.parametrize("method", ["cfg", "pickands"])
def test_the_pickands_estimator_recovers_the_gumbel_dependence_function(method):
    C = ev.gumbel_copula_sample(2.0, 20000, 4)
    t = np.linspace(0, 1, 21)
    est = ev.pickands_function(C[:, 0], C[:, 1], t, method)
    assert est["A"][0] == 1.0 and est["A"][-1] == 1.0 and np.all(est["A"] >= np.maximum(t, 1 - t) - 1e-12) and np.all(est["A"] <= 1.0)
    assert np.max(np.abs(est["A"] - ev.pickands_gumbel(t, 2.0))) < 0.02
    assert est["lambda_upper"] == pytest.approx(ev.gumbel_tail_dependence(2.0), abs=0.03) and est["extremal_coefficient"] == pytest.approx(2 ** 0.5, abs=0.02)
    ind = ev.pickands_function(np.random.default_rng(0).uniform(size=20000), np.random.default_rng(1).uniform(size=20000), t, method)
    assert np.max(np.abs(ind["A"] - 1.0)) < 0.03                                                                              # independence: A = 1
    with pytest.raises(ValueError):
        ev.pickands_function(C[:, 0], C[:, 1], t, "other")


def test_conditional_extremes_recovers_the_parameters_of_the_model_it_assumes():
    for a, b, mu, sd in ((0.6, 0.3, 0.2, 0.5), (0.2, 0.6, -0.3, 0.8), (0.9, 0.1, 0.0, 0.4)):
        x, y = ev.simulate_ht_model(a, b, mu, sd, 100000, 2.0, 4)                           # a and b trade off when X ranges over a short interval: consistent, but needs a large sample
        fit = ev.fit_conditional_extremes(x, y, 0.5, "given")
        assert fit["a"] == pytest.approx(a, abs=0.05) and fit["b"] == pytest.approx(b, abs=0.08), (a, b)
        assert fit["sigma"] == pytest.approx(sd, abs=0.12) and len(fit["residuals"]) == fit["n_exceedances"]
    sim = ev.simulate_conditional_extremes(fit, 6.0, 5000, 1)
    assert np.mean(sim) == pytest.approx(0.9 * 6 + 6 ** 0.1 * 0.0, abs=0.3)                                 # conditional mean a x + x^b mu at x = 6


def test_conditional_extremes_distinguishes_asymptotic_dependence_from_independence():
    C = ev.gumbel_copula_sample(2.0, 50000, 5)
    dep = ev.fit_conditional_extremes(C[:, 0], C[:, 1], 0.9)
    assert dep["a"] > 0.85 and dep["b"] < 0.4                                                                # towards (1, 0): the other variable is extreme as well
    G = ev.gaussian_copula_sample(0.7, 50000, 3)
    gau = ev.fit_conditional_extremes(G[:, 0], G[:, 1], 0.9)
    assert gau["a"] == pytest.approx(0.49, abs=0.08) and 0.2 < gau["b"] < 0.7                                # a = rho^2 and b = 1/2 in the limit (b converges slowly)
    ind = ev.fit_conditional_extremes(np.random.default_rng(0).uniform(size=20000), np.random.default_rng(1).uniform(size=20000), 0.9)
    assert abs(ind["a"]) < 0.15
    with pytest.raises(ValueError):
        ev.fit_conditional_extremes(C[:100, 0], C[:100, 1])
    with pytest.raises(ValueError):
        ev.gumbel_copula_sample(0.5, 10)


def test_the_pickands_estimate_is_convex_between_the_bounds_and_the_convex_minorant_is_the_greatest_one():
    C = ev.gumbel_copula_sample(1.5, 3000, 7)
    t = np.linspace(0, 1, 101)
    for method in ("cfg", "pickands"):
        A = ev.pickands_function(C[:, 0], C[:, 1], t, method)["A"]
        assert np.all(np.diff(A, 2) >= -1e-10) and np.all(A >= np.maximum(t, 1 - t) - 1e-12) and np.all(A <= 1 + 1e-12) and A[0] == 1.0 and A[-1] == 1.0
    a = np.array([1.0, 0.9, 0.95, 0.7, 0.9, 0.85, 1.0])                                           # a non-convex sequence
    tt = np.linspace(0, 1, 7)
    m = ev._convex_minorant(tt, a)
    assert np.all(m <= a + 1e-12) and np.all(np.diff(m, 2) >= -1e-12)
    assert np.allclose(m, [1.0, 0.9, 0.8, 0.7, 0.775, 0.85, 1.0])                                  # the lower convex hull worked out by hand
    assert np.allclose(ev._convex_minorant(tt, np.maximum(tt, 1 - tt)), np.maximum(tt, 1 - tt))      # a convex input is unchanged
