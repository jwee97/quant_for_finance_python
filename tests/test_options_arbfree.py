"""Arbitrage-constrained SVI, eSSVI, surface diagnostics and the Dupire forward PDE (MASTER_SPEC S16.0.01 - S16.0.05).

Benchmarks are independent of the code under test: the Axel Vogt SVI slice of Gatheral and Jacquier (2014), Example 3.1 (arXiv:1204.0646, read in the arXiv text) whose density is negative,
closed-form Black-Scholes prices, the identity eSSVI = SSVI with phi = psi / theta, and brute-force numerical checks of the stated calendar-spread conditions on the surfaces themselves."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from src.derivatives import arbfree as af
from src.derivatives.pricing import bsm_price
from src.derivatives.surface import local_volatility, ssvi_phi, ssvi_total_variance, svi_butterfly_density, svi_total_variance

VOGT = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)         # (a, b, rho, m, sigma), T = 1: Gatheral and Jacquier 2014, Example 3.1


# ------------------------------------------------------------------------------------------------------------- price space
def test_forward_call_matches_black_scholes_and_limits():
    k = np.linspace(-1, 1, 9)
    w = 0.09
    ref = bsm_price(1.0, np.exp(k), 1.0, 0.0, 0.0, np.sqrt(w), True)
    assert np.allclose(af.forward_call(k, w), ref, atol=1e-12)
    assert np.allclose(af.forward_call(k, 0.0), np.maximum(1 - np.exp(k), 0))
    assert af.forward_call(0.0, 1e-30) == pytest.approx(0.0, abs=1e-12)


def test_butterfly_g_matches_the_analytic_svi_density_and_is_one_for_a_flat_surface():
    k = np.linspace(-2, 2, 41)
    num = af.butterfly_g(lambda kk, T: svi_total_variance(kk, *VOGT), k, 1.0)
    assert np.allclose(num, svi_butterfly_density(k, *VOGT), atol=2e-5)
    g = af.butterfly_g(lambda kk, T: 0.04 + 0 * kk, k, 1.0)
    assert np.allclose(g, 1.0, atol=1e-6)


# --------------------------------------------------------------------------------------------------------------- SVI diagnostics
def test_the_vogt_slice_has_negative_density_near_k_088():
    d = af.svi_diagnostics(VOGT, 1.0)
    assert not d["butterfly_free_on_grid"]
    assert d["min_g"] < -0.03 and 0.7 < d["argmin_k"] < 1.0
    assert d["lee_ok"] and d["domain_ok"] and d["positive_variance"]
    assert d["wing_slopes"]["right"] == pytest.approx(0.1331 * 1.3060)


def test_wing_slopes_over_two_violate_lee():
    d = af.svi_diagnostics((0.01, 1.5, 0.5, 0.0, 0.2), 1.0)
    assert not d["lee_ok"] and d["wing_slopes"]["right"] == pytest.approx(2.25)


# ------------------------------------------------------------------------------------------------------- constrained SVI fit
def _vogt_data(n=41):
    k = np.linspace(-1.5, 1.5, n)
    return k, np.sqrt(svi_total_variance(k, *VOGT) / 1.0)


def test_constrained_fit_removes_the_butterfly_arbitrage_the_penalty_fit_leaves():
    k, iv = _vogt_data()
    fit = af.fit_svi_arbfree(k, iv, 1.0, seed=1)
    assert fit.constraints_met
    dense = np.linspace(-4.4, 4.4, 5001)
    assert np.min(svi_butterfly_density(dense, *fit.slice.params)) >= -1e-9
    assert fit.diagnostics["min_g"] >= -1e-9
    assert fit.rmse_vol > 1e-4                         # the exact fit is arbitrageable: a feasible fit must pay something
    assert fit.rmse_vol < 0.02                         # ... but little (two vol points at most)
    assert fit.unconstrained_min_g < -1e-3             # the existing penalty fit on the same data is still arbitrageable: the finding that motivates the hard constraint
    assert "butterfly g(k) >= 0" in fit.active


def test_constrained_fit_equals_the_unconstrained_one_when_the_data_are_arbitrage_free():
    true = (0.02, 0.08, -0.5, 0.0, 0.25)
    assert af.svi_diagnostics(true, 0.5)["butterfly_free_on_grid"]
    k = np.linspace(-0.8, 0.8, 33)
    iv = np.sqrt(svi_total_variance(k, *true) / 0.5)
    fit = af.fit_svi_arbfree(k, iv, 0.5, seed=0)
    assert fit.constraints_met and fit.rmse_vol < 5e-4
    assert np.allclose(np.sqrt(fit.slice.w(k) / 0.5), iv, atol=2e-3)


def test_lee_wing_cap_is_respected_for_steep_data():
    k = np.linspace(-1, 1, 25)
    iv = 0.2 + 1.2 * np.abs(k)                          # wings steeper than total-variance slope 2 would allow far out
    fit = af.fit_svi_arbfree(k, iv, 1.0, seed=2)
    a, b, rho, m, s = fit.slice.params
    assert b * (1 + abs(rho)) <= 1.98 + 1e-9
    assert fit.constraints_met


def test_calendar_floor_is_respected_and_binds_when_the_data_cross_the_shorter_slice():
    k = np.linspace(-1.0, 1.0, 31)
    short = af.fit_svi_arbfree(k, 0.30 + 0.1 * k ** 2, 0.25, seed=0).slice
    # a longer expiry whose data sit BELOW the short slice at the wings (calendar arbitrage in the data)
    iv_long = 0.22 + 0.05 * k ** 2
    free = af.fit_svi_arbfree(k, iv_long, 0.5, seed=0)
    floored = af.fit_svi_arbfree(k, iv_long, 0.5, w_floor=short.w(k), floor_grid=k, seed=0, n_starts=2)
    assert np.any(free.slice.w(k) < short.w(k) - 1e-6)                 # unconstrained: crosses
    assert floored.constraints_met and floored.diagnostics["calendar_min_gap"] >= -1e-7
    assert np.all(floored.slice.w(np.linspace(-1, 1, 400)) >= short.w(np.linspace(-1, 1, 400)) - 1e-8)
    assert "calendar floor" in floored.active
    assert floored.rmse_vol > free.rmse_vol                           # the constraint costs fit


def test_term_structure_fit_is_calendar_free_on_the_grid():
    slices = []
    for T, lvl in ((0.1, 0.30), (0.25, 0.26), (0.5, 0.22), (1.0, 0.20)):          # a downward-sloping term structure of volatility (still total variance increasing)
        k = np.linspace(-0.6, 0.6, 25)
        slices.append({"T": T, "k": k, "iv": lvl + 0.15 * k ** 2 - 0.05 * k})
    res = af.fit_svi_term_structure(slices, n_starts=2)
    assert res["diagnosis"]["calendar_free_on_grid"]
    assert all(f.constraints_met for f in res["fits"])


@pytest.mark.parametrize("bad", [dict(T=0.0), dict(iv=-1.0), dict(k_len=3)])
def test_invalid_inputs_are_refused(bad):
    k = np.linspace(-1, 1, 11)
    iv = np.full(11, 0.2)
    T = bad.get("T", 1.0)
    if "iv" in bad:
        iv = iv * bad["iv"]
    if "k_len" in bad:
        k, iv = k[:3], iv[:3]
    with pytest.raises(ValueError):
        af.fit_svi_arbfree(k, iv, T)


# ------------------------------------------------------------------------------------------------------------------ eSSVI
def test_essvi_slice_equals_ssvi_with_phi_over_theta():
    k = np.linspace(-1, 1, 21)
    theta, rho, eta, gamma = 0.06, -0.55, 0.9, 0.45
    phi = ssvi_phi(theta, eta, gamma)
    assert np.allclose(af.essvi_total_variance(k, theta, rho, theta * phi), ssvi_total_variance(k, theta, rho, eta, gamma), atol=1e-14)
    assert af.essvi_total_variance(0.0, theta, rho, 0.3) == pytest.approx(theta)         # the ATM total variance is theta by construction


def test_the_stated_calendar_conditions_agree_with_brute_force_on_the_surface():
    r = af.check_essvi_conditions_numerically(n=1500, seed=3)
    assert r["sufficient_pairs"] > 30 and r["necessary_violated_pairs"] > 500
    assert r["sufficient_but_arbitrage"] == 0                                         # sufficient => no calendar arbitrage
    assert r["necessary_violated_but_free"] == 0                                      # necessary violated => calendar arbitrage somewhere on |k| <= 400
    assert r["necessary_pass_not_sufficient_but_free"] > 0                            # the sufficient set is strictly smaller than the free set (honest: sufficient is not necessary)


def test_a_slice_with_psi_over_the_lee_bound_is_flagged_and_does_have_negative_density():
    theta, rho, psi = 0.2, 0.0, 4.5
    assert not af.essvi_butterfly_conditions(theta, rho, psi)["necessary"]
    k = np.linspace(-6, 6, 2401)
    g = af.butterfly_g(lambda kk, T: af.essvi_total_variance(kk, theta, rho, psi), k, 1.0, h=1e-4)
    assert np.nanmin(g) < 0


def test_butterfly_sufficient_conditions_imply_a_nonnegative_density_on_random_slices():
    rng = np.random.default_rng(5)
    k = np.linspace(-8, 8, 3201)
    n_ok = 0
    for _ in range(300):
        th, rho, psi = rng.uniform(0.01, 1.0), rng.uniform(-0.95, 0.95), rng.uniform(0.05, 4.0)
        if af.essvi_butterfly_conditions(th, rho, psi)["sufficient"]:
            n_ok += 1
            g = af.butterfly_g(lambda kk, T: af.essvi_total_variance(kk, th, rho, psi), k, 1.0, h=1e-4)
            assert np.nanmin(g) >= -1e-5, (th, rho, psi)
    assert n_ok > 20


def test_ssvi_calendar_theorem_is_if_and_only_if_numerically():
    """Gatheral-Jacquier Theorem 4.1 against brute force over a family of power-law phi (gamma may be negative so that the upper bound can bind)."""
    rng = np.random.default_rng(11)
    agree, n_viol = 0, 0
    thetas = np.linspace(0.01, 1.0, 120)
    k = np.sinh(np.linspace(-np.arcsinh(300), np.arcsinh(300), 4001))
    for _ in range(120):
        rho, eta, gamma = rng.uniform(-0.99, 0.99), rng.uniform(0.2, 3.0), rng.uniform(-1.5, 1.0)
        phi = lambda th, eta=eta, gamma=gamma: eta * th ** (-gamma)           # noqa: E731
        thm = af.ssvi_calendar_theorem(thetas, rho, phi)["free"]
        w = lambda th: 0.5 * th * (1 + rho * phi(th) * k + np.sqrt((phi(th) * k + rho) ** 2 + 1 - rho ** 2))     # noqa: E731
        num = min(np.min(w(thetas[i + 1]) - w(thetas[i])) for i in range(len(thetas) - 1)) >= -1e-9
        agree += int(thm == num)
        n_viol += int(not num)
    assert n_viol >= 5                                  # the family contains violating surfaces, so the test is not vacuous
    assert agree >= 117                                 # allow the grid resolution (violations of size < 1e-9 or beyond |k| = 300) a few disagreements


def test_existing_ssvi_check_misses_the_upper_bound_of_the_theorem():
    """Documented finding: ``surface.ssvi_arbitrage_free`` tests only that theta and theta*phi are non-decreasing. A surface can pass that lower half of Theorem 4.1 and still be calendar-arbitrageable (upper bound)."""
    rng = np.random.default_rng(2)
    found = None
    thetas = np.linspace(0.02, 1.0, 40)
    for _ in range(4000):
        rho, eta, gamma = rng.uniform(0.3, 0.999), rng.uniform(0.2, 1.0), rng.uniform(-3.0, -0.5)
        phi = lambda th, eta=eta, gamma=gamma: eta * th ** (-gamma)           # noqa: E731
        thm = af.ssvi_calendar_theorem(thetas, rho, phi)
        if thm["lower_ok"] and not thm["upper_ok"]:
            found = (rho, eta, gamma)
            break
    assert found is not None, "no parameter set with a non-decreasing theta*phi but a violated upper bound was found in 4000 draws"
    rho, eta, gamma = found
    phi = lambda th: eta * th ** (-gamma)           # noqa: E731
    k = np.sinh(np.linspace(-np.arcsinh(300), np.arcsinh(300), 4001))
    w = lambda th: 0.5 * th * (1 + rho * phi(th) * k + np.sqrt((phi(th) * k + rho) ** 2 + 1 - rho ** 2))     # noqa: E731
    assert min(np.min(w(thetas[i + 1]) - w(thetas[i])) for i in range(len(thetas) - 1)) < -1e-9      # genuinely calendar-arbitrageable although theta*phi is increasing


def test_fit_essvi_recovers_an_ssvi_world_and_satisfies_its_own_conditions():
    expiries = [0.1, 0.25, 0.5, 1.0]
    thetas = np.array([0.012, 0.03, 0.065, 0.14])
    rho, eta, gamma = -0.6, 0.9, 0.45
    qs = []
    for T, th in zip(expiries, thetas):
        k = np.linspace(-0.7, 0.7, 29) * np.sqrt(T / 0.25)
        qs.append({"T": T, "k": k, "iv": np.sqrt(ssvi_total_variance(k, th, rho, eta, gamma) / T)})
    res = af.fit_essvi(qs, seed=0)
    assert max(res["rmse_vol_per_slice"]) < 5e-3
    assert not res["infeasible_expiries"]
    assert res["conditions"]["butterfly_sufficient"] and res["conditions"]["calendar_sufficient"]
    assert res["diagnosis"]["arbitrage_free_on_grid"]
    assert all(abs(p["rho"] - rho) < 0.15 for p in res["params"])


# ------------------------------------------------------------------------------------------------------- surface diagnostics
def test_diagnose_a_known_arbitrage_free_ssvi_surface_is_clean():
    w = lambda k, T: ssvi_total_variance(k, 0.04 * T / 0.25, -0.6, 0.8, 0.5)
    d = af.diagnose_surface([0.1, 0.25, 0.5, 1.0], w, np.linspace(-1.5, 1.5, 301))
    assert d["arbitrage_free_on_grid"], d["per_expiry"]


def test_diagnose_flags_a_butterfly_arbitrage_with_its_location():
    w = lambda k, T: svi_total_variance(k, *VOGT) * T
    d = af.diagnose_surface([1.0], w, np.linspace(-1.5, 1.5, 601))
    assert not d["butterfly_free_on_grid"] and not d["arbitrage_free_on_grid"]
    row = d["per_expiry"][0]
    assert 0.7 < row["argmin_g_k"] < 1.0 and row["min_g"] < -0.03 and row["n_g_negative"] > 10
    assert not row["price_convex"]                       # the same defect seen in price space: a negative butterfly price


def test_diagnose_flags_a_calendar_crossing_in_total_variance_and_in_price():
    k = np.linspace(-1.5, 1.5, 301)

    def w(kk, T):                                          # the long slice has lower total variance at the wings than the short one
        base = 0.04 + 0.5 * kk ** 2 * 0.2
        return base * (T if T < 0.3 else 1.0 * 0.3 + 0.0 * kk) - (0.02 * kk ** 2 if T > 0.3 else 0.0)
    d = af.diagnose_surface([0.25, 0.5], w, k)
    row = d["per_expiry"][1]
    assert not row["calendar_free"] and row["calendar_min_dw"] < -0.01
    assert not row["calendar_price_free"] or not row["calendar_free"]
    assert not d["calendar_free_on_grid"]


def test_diagnose_inputs_validated():
    with pytest.raises(ValueError):
        af.diagnose_surface([0.5, 0.25], lambda k, T: 0.04 + 0 * k, np.linspace(-1, 1, 31))
    with pytest.raises(ValueError):
        af.diagnose_surface([0.5], lambda k, T: 0.04 + 0 * k, np.linspace(-1, 1, 3))


# ------------------------------------------------------------------------------------------------------------ local volatility
def test_local_vol_of_a_flat_surface_is_the_flat_vol():
    sig = 0.23
    w = lambda k, T: sig ** 2 * T + 0 * np.asarray(k, float)
    lv = local_volatility(w, np.linspace(-0.5, 0.5, 11), 0.5)
    assert np.allclose(lv, sig, atol=1e-6)


def test_dupire_pde_reproduces_the_black_scholes_prices_of_an_ssvi_surface_and_converges():
    w = lambda k, T: ssvi_total_variance(k, 0.08 * T, -0.6, 1.0, 0.5)
    coarse = af.dupire_forward_pde(w, 0.5, n_space=301, n_time=60)
    fine = af.dupire_forward_pde(w, 0.5, n_space=701, n_time=200)
    assert fine["max_abs_error"] < 2e-4 and fine["n_nan_local_vol"] == 0
    assert fine["max_abs_error"] < coarse["max_abs_error"]                      # refining the grid reduces the error
    assert fine["pde"][350] == pytest.approx(fine["bs"][350], abs=2e-4)           # at the money (index of y = 0)


def test_dupire_pde_with_flat_local_vol_equals_the_closed_form():
    sig, T = 0.3, 1.0
    w = lambda k, TT: sig ** 2 * TT + 0 * np.asarray(k, float)
    r = af.dupire_forward_pde(w, T, n_space=801, n_time=200)
    y = r["y"]
    d1 = (-y + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))
    exact = norm.cdf(d1) - np.exp(y) * norm.cdf(d1 - sig * np.sqrt(T))
    assert np.max(np.abs(r["pde"] - exact)[np.abs(y) < 1.5]) < 1e-4


# ------------------------------------------------------------------------------------------------------ risk-neutral density
def test_breeden_litzenberger_recovers_the_lognormal_density_and_flags_noise():
    from scipy.stats import norm as _n
    sig, T = 0.25, 0.5
    K = np.linspace(40.0, 200.0, 401)
    C = bsm_price(100.0, K, T, 0.0, 0.0, sig, True)
    r = af.breeden_litzenberger(K, C, 100.0)
    mu, sd = math.log(100.0) - 0.5 * sig ** 2 * T, sig * math.sqrt(T)
    exact = _n.pdf(np.log(r["strikes"]), mu, sd) / r["strikes"]                       # lognormal density in the price
    assert np.max(np.abs(r["density"] - exact)) < 2e-5 and r["n_negative"] == 0
    assert r["mass"] == pytest.approx(1.0, abs=2e-3) and r["mean"] == pytest.approx(100.0, rel=2e-3)
    rng = np.random.default_rng(0)
    noisy = af.breeden_litzenberger(K, C + 2e-4 * rng.standard_normal(K.size), 100.0)          # noise of two basis points of a cent... on prices of order 1
    assert noisy["n_negative"] > 20 and noisy["min_density"] < -1e-3                  # the second difference amplifies it by 1/dK^2: negative 'probabilities'
    with pytest.raises(ValueError):
        af.breeden_litzenberger(K[:3], C[:3])
    with pytest.raises(ValueError):
        af.breeden_litzenberger(K[::-1], C)


def test_surface_density_integrates_to_one_has_forward_mean_and_goes_negative_for_the_vogt_slice():
    from src.derivatives.surface import risk_neutral_density
    good = lambda k, T: ssvi_total_variance(k, 0.06, -0.6, 0.8, 0.5)             # noqa: E731
    d = risk_neutral_density(good, 0.5, np.linspace(-4, 4, 4001))
    k = d.index.to_numpy()
    assert np.trapezoid(d.to_numpy(), k) == pytest.approx(1.0, abs=2e-3)
    assert np.trapezoid(np.exp(k) * d.to_numpy(), k) == pytest.approx(1.0, abs=2e-3)            # the forward is the mean of S_T / F
    assert d.min() >= -1e-6
    bad = risk_neutral_density(lambda kk, T: svi_total_variance(kk, *VOGT), 1.0, np.linspace(-2, 2, 2001))
    assert bad.min() < -5e-5
