"""Stochastic calculus demonstrations (src/mathlib/calculus.py): Girsanov densities and risk-neutral pricing, Feynman-Kac (PDE against closed form and Monte Carlo), Malliavin/likelihood-ratio Greeks against
the analytic Black-Scholes Greeks, and multilevel Monte Carlo (telescoping sum, variance decay, accuracy and cost against standard Monte Carlo)."""

from __future__ import annotations

import numpy as np
import pytest

from src.mathlib import calculus as ca

S0, K, R, SIG, T = 100.0, 100.0, 0.03, 0.2, 1.0


# ------------------------------------------------------------------------------------------------------------------------------------------ Girsanov
def test_the_girsanov_density_has_mean_one_and_turns_the_drifted_motion_into_brownian_motion():
    rng = np.random.default_rng(0)
    theta, t = 0.8, 2.0
    W = np.sqrt(t) * rng.standard_normal(2_000_000)
    Z = ca.girsanov_density(W, theta, t)
    assert Z.mean() == pytest.approx(1.0, abs=4 * Z.std() / np.sqrt(len(Z)))
    Wq = W + theta * t                                                                                # W~ = W + theta t should be N(0, t) under Q: E_P[Z f(W~)] = E[f(N(0,t))]
    assert np.mean(Z * Wq) == pytest.approx(0.0, abs=0.01) and np.mean(Z * Wq ** 2) == pytest.approx(t, rel=0.02) and np.mean(Z * (Wq > 0)) == pytest.approx(0.5, abs=0.003)
    assert np.mean(Z * np.exp(Wq)) == pytest.approx(np.exp(t / 2), rel=0.02)                          # E exp(N(0,t)) = e^{t/2}


def test_the_risk_neutral_price_from_physical_paths_with_the_density_matches_black_scholes():
    exact = ca.bs_call(S0, K, R, SIG, T)
    res = ca.girsanov_price(S0, K, R, 0.12, SIG, T, 600_000, seed=1)
    assert res["theta"] == pytest.approx((0.12 - R) / SIG) and abs(res["price"] - exact) < 4 * res["se"] and abs(res["weight_mean"] - 1) < 4 * res["weight_se"]
    # without the density the physical expectation is a different (wrong) price: the change of measure is not optional
    rng = np.random.default_rng(1)
    W = np.sqrt(T) * rng.standard_normal(600_000)
    naive = np.exp(-R * T) * np.maximum(S0 * np.exp((0.12 - 0.5 * SIG ** 2) * T + SIG * W) - K, 0).mean()
    assert naive > exact + 0.5
    for mu_sim in (-0.1, 0.0, 0.3):                                                                    # any simulating drift gives the same price (importance sampling by a drift change)
        r2 = ca.girsanov_price(S0, K, R, 0.12, SIG, T, 600_000, mu_sim=mu_sim, seed=2)
        assert abs(r2["price"] - exact) < 4.5 * r2["se"]
    dig = ca.girsanov_price(S0, K, R, 0.12, SIG, T, 600_000, payoff="digital", seed=3)
    assert abs(dig["price"] - ca.bs_greeks(S0, K, R, SIG, T)["digital_price"]) < 4 * dig["se"]


def test_a_girsanov_drift_change_cuts_the_variance_of_a_deep_out_of_the_money_call():
    res = ca.girsanov_rare_call(100.0, 170.0, R, SIG, T, 400_000, seed=0)
    assert abs(res["importance"] - res["exact"]) < 4 * res["importance_se"] and abs(res["plain"] - res["exact"]) < 4.5 * res["plain_se"]
    assert res["variance_ratio"] > 20


def test_girsanov_rejects_bad_input():
    with pytest.raises(ValueError):
        ca.girsanov_price(S0, K, R, 0.1, -1.0, T, 1000)
    with pytest.raises(ValueError):
        ca.girsanov_price(S0, K, R, 0.1, SIG, T, 10)


# ------------------------------------------------------------------------------------------------------------------------------------------ Feynman-Kac
def test_the_black_scholes_pde_converges_to_the_closed_form_at_second_order():
    exact = ca.bs_call(S0, K, R, SIG, T)
    errs = [abs(ca.fk_black_scholes(S0, K, R, SIG, T, nx, nt) - exact) for nx, nt in ((100, 50), (200, 100), (400, 200), (800, 400))]
    assert errs[-1] < 1.5e-3 and all(errs[i + 1] < errs[i] for i in range(3))
    assert errs[3] < errs[1] / 6                                                                       # about second order (error / 4 per refinement) despite the kink at the strike


def test_the_pde_and_the_monte_carlo_expectation_agree_with_the_closed_form_for_an_ou_functional():
    x0, kappa, theta, sig, lam, t = 0.5, 1.5, 0.2, 0.4, 0.8, 1.0
    exact = ca.ou_exp_integral_exact(x0, kappa, theta, sig, lam, t)
    assert ca.fk_ou(x0, kappa, theta, sig, lam, t) == pytest.approx(exact, rel=1e-4)
    m, se = ca.mc_ou_exp_integral(x0, kappa, theta, sig, lam, t, 300_000, seed=0)
    assert abs(m - exact) < 4 * se + 1e-4
    assert ca.ou_exp_integral_exact(x0, kappa, theta, sig, 0.0, t) == 1.0                              # no discounting: the expectation is 1
    deterministic = ca.ou_exp_integral_exact(1.0, 2.0, 1.0, 1e-9, 0.5, 2.0)
    assert deterministic == pytest.approx(np.exp(-0.5 * 2.0), rel=1e-6)                                # X stays at its mean 1: exp(-lam * 1 * T)


def test_the_generic_solver_reproduces_the_heat_kernel():
    x = np.linspace(-8, 8, 801)
    u = ca.fk_solve(x, lambda z: 0 * z, lambda z: np.ones_like(z), lambda z: 0 * z, lambda z: np.exp(-z ** 2 / 2), 1.0, 400)          # u_tau = u_xx/2 from a Gaussian: variance 1 + tau
    expected = np.exp(-x ** 2 / (2 * 2.0)) / np.sqrt(2.0)
    assert np.abs(u - expected).max() < 2e-4
    with pytest.raises(ValueError):
        ca.fk_solve(np.array([0.0, 1.0, 3.0, 4.0, 5.0]), lambda z: z, lambda z: z, lambda z: z, lambda z: z, 1.0, 10)


# ------------------------------------------------------------------------------------------------------------------------------------------ Malliavin Greeks
def test_malliavin_weights_recover_the_black_scholes_delta_and_gamma():
    g = ca.greeks_estimators(S0, K, R, SIG, T, 800_000, seed=0)
    ex = g["exact"]
    for name, key in (("call_delta", "malliavin"), ("call_delta", "pathwise"), ("call_delta", "bump_crn"), ("digital_delta", "malliavin"), ("digital_delta", "bump_crn")):
        m, se = g[name][key]
        assert abs(m - ex[name]) < 4.5 * se + 1e-4, (name, key)
    m, se = g["call_gamma"]["malliavin"]
    assert abs(m - ex["call_gamma"]) < 4.5 * se


def test_the_pathwise_estimator_fails_for_a_digital_and_the_weights_are_noisier_for_the_call():
    g = ca.greeks_estimators(S0, K, R, SIG, T, 400_000, seed=3)
    assert g["digital_delta"]["pathwise"] == (0.0, 0.0) and g["exact"]["digital_delta"] > 0.01                                 # unbiasedness is lost entirely: the derivative of an indicator is zero almost everywhere
    assert g["call_delta"]["pathwise"][1] < 0.6 * g["call_delta"]["malliavin"][1]                                              # variance comparison for a Lipschitz payoff
    assert g["digital_delta"]["malliavin"][1] < g["digital_delta"]["bump_crn"][1]                                              # for a discontinuous payoff the weight beats a bump (whose variance grows as the bump shrinks)


def test_greeks_have_the_sign_and_size_conventions():
    ex = ca.bs_greeks(S0, K, R, SIG, T)
    h = 1e-3
    fd_delta = (ca.bs_call(S0 + h, K, R, SIG, T) - ca.bs_call(S0 - h, K, R, SIG, T)) / (2 * h)
    fd_gamma = (ca.bs_call(S0 + h, K, R, SIG, T) - 2 * ca.bs_call(S0, K, R, SIG, T) + ca.bs_call(S0 - h, K, R, SIG, T)) / h ** 2
    assert ex["delta"] == pytest.approx(fd_delta, abs=1e-8) and ex["gamma"] == pytest.approx(fd_gamma, abs=1e-5)


# ------------------------------------------------------------------------------------------------------------------------------------------ multilevel Monte Carlo
def test_the_mlmc_levels_telescope_exactly_for_the_euler_scheme():
    rng = np.random.default_rng(0)
    for l in (1, 2, 3):
        P, Pc = ca.euler_level(l, 400_000, S0, R, SIG, T, K, "identity", rng)
        assert P.mean() == pytest.approx(ca.euler_expectation_identity(S0, R, T, l), abs=4 * P.std() / np.sqrt(len(P)))
        Pc_exact = ca.euler_expectation_identity(S0, R, T, l - 1)                                       # the coarse path of level l is distributed as the level l-1 path
        assert Pc.mean() == pytest.approx(Pc_exact, abs=4 * Pc.std() / np.sqrt(len(Pc)))
        Y = P - Pc
        assert Y.mean() == pytest.approx(ca.euler_expectation_identity(S0, R, T, l) - Pc_exact, abs=4 * Y.std() / np.sqrt(len(Y)))
    total = sum(ca.euler_expectation_identity(S0, R, T, l) - (ca.euler_expectation_identity(S0, R, T, l - 1) if l else 0.0) for l in range(5))
    assert total == pytest.approx(ca.euler_expectation_identity(S0, R, T, 4), rel=1e-14)               # E P_L = E P_0 + sum E (P_l - P_{l-1})


def test_mlmc_variance_decays_like_the_step_size_and_the_estimate_meets_the_accuracy_target():
    res = ca.mlmc(S0, R, SIG, T, K, 0.02, "european", seed=1)
    assert -1.3 < res["var_decay_slope"] < -0.7                                                           # V_l ~ h_l for a Lipschitz payoff and Euler (strong order 1/2)
    exact = ca.bs_call(S0, K, R, SIG, T)
    errs = [ca.mlmc(S0, R, SIG, T, K, 0.02, "european", seed=s)["estimate"] - exact for s in range(12)]
    assert np.sqrt(np.mean(np.square(errs))) < 0.03                                                       # RMSE of the order of eps = 0.02 (the Euler bias of the finest level is part of it)
    assert res["samples"][0] > res["samples"][-1] and res["L"] >= 3 and sum(res["level_means"]) == pytest.approx(res["estimate"])


def test_mlmc_is_cheaper_than_standard_monte_carlo_at_the_same_accuracy_and_the_gain_grows_as_eps_falls():
    gains = [ca.mlmc(S0, R, SIG, T, K, e, "european", seed=0)["speedup"] for e in (0.04, 0.01)]
    assert gains[0] > 1.5 and gains[1] > gains[0]


def test_mlmc_prices_an_asian_option_against_a_fine_standard_monte_carlo():
    res = ca.mlmc(S0, R, SIG, T, K, 0.02, "asian", seed=2)
    rng = np.random.default_rng(5)
    P, _ = ca.euler_level(7, 40_000, S0, R, SIG, T, K, "asian", rng)
    ref, se = P.mean(), P.std() / np.sqrt(len(P))
    assert abs(res["estimate"] - ref) < 4 * np.hypot(se, res["se"]) + 0.03
    assert res["standard_mc_cost_steps"] > res["cost_steps"]


def test_mlmc_rejects_bad_input():
    with pytest.raises(ValueError):
        ca.mlmc(S0, R, SIG, T, K, 0.0)
    with pytest.raises(ValueError):
        ca.euler_level(1, 100, S0, R, SIG, T, K, "bad", np.random.default_rng(0))
