"""Survival and competing risks (known hazards, hand examples, brute-force partial likelihood), sensitivity to unobserved confounding (E-value, exact omitted-variable-bias identity), stochastic programming
(critical fractile, CVaR LP against the empirical tail mean) and Gaussian chance constraints (closed form) in src/mathlib/survival.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from src.mathlib import survival as sv
from src.validation import sequential_sim as sim


def _ok(k, n, bound):
    return sim.wilson(k, n)[1] <= bound


# ------------------------------------------------------------------------------------------------------------------------------------------ Kaplan-Meier
def test_kaplan_meier_on_a_hand_computed_example_with_censoring_and_greenwood_variance():
    km = sv.kaplan_meier([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
    assert np.allclose(km["times"], [1, 2, 3]) and np.allclose(km["survival"], [0.8, 0.6, 0.3]) and np.allclose(km["n_risk"], [5, 4, 2])
    assert km["greenwood_var"][2] == pytest.approx(0.3 ** 2 * (1 / (5 * 4) + 1 / (4 * 3) + 1 / (2 * 1)))
    assert sv.survival_at(km, 0.5) == 1.0 and sv.survival_at(km, 2.5) == pytest.approx(0.6) and sv.survival_at(km, 99) == pytest.approx(0.3)
    na = sv.nelson_aalen([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
    assert np.allclose(na["cumulative_hazard"], np.cumsum([1 / 5, 1 / 4, 1 / 2]))


def test_kaplan_meier_recovers_an_exponential_survival_curve_and_its_interval_covers():
    lam, n_sim, cover = 0.8, 200, 0
    for s in range(n_sim):
        r = np.random.default_rng(s)
        t, c = r.exponential(1 / lam, 150), r.exponential(1.5, 150)
        km = sv.kaplan_meier(np.minimum(t, c), (t <= c).astype(int))
        i = np.searchsorted(km["times"], 1.0, side="right") - 1
        cover += km["lower"][i] <= np.exp(-lam) <= km["upper"][i]
    assert cover / n_sim > 0.9
    t = np.random.default_rng(0).exponential(1 / lam, 20000)
    km = sv.kaplan_meier(t, np.ones(len(t), int))
    assert sv.survival_at(km, 1.0) == pytest.approx(np.exp(-lam), abs=0.01)
    with pytest.raises(ValueError):
        sv.kaplan_meier([1, 2], [1, 0])


# ------------------------------------------------------------------------------------------------------------------------------------------ Cox
def test_the_cox_partial_likelihood_matches_the_brute_force_definition_with_ties_and_its_gradient_is_exact():
    r = np.random.default_rng(0)
    n = 60
    time = np.round(r.exponential(1.0, n), 1) + 0.1                                               # rounding creates many ties
    event = (r.uniform(size=n) < 0.7).astype(float)
    X = r.standard_normal((n, 2))
    for beta in (np.zeros(2), np.array([0.4, -0.7])):
        ll, g, H = sv._cox_terms(beta, time, event, X)
        assert ll == pytest.approx(sv.cox_partial_loglik_bruteforce(beta, time, event, X), abs=1e-9)
        h = 1e-6
        fd = np.array([(sv.cox_partial_loglik_bruteforce(beta + h * e, time, event, X) - sv.cox_partial_loglik_bruteforce(beta - h * e, time, event, X)) / (2 * h) for e in np.eye(2)])
        assert np.allclose(g, fd, atol=1e-5)
        assert np.allclose(H, H.T) and np.linalg.eigvalsh(H).max() < 0


def test_cox_regression_recovers_the_coefficients_of_a_weibull_proportional_hazards_model():
    beta = np.array([0.5, -0.3])
    t, e, X = sv.simulate_cox(4000, beta, seed=1)
    fit = sv.cox_ph(t, e, X)
    assert np.all(np.abs(fit["beta"] - beta) < 3.5 * fit["se"]) and fit["gradient_norm"] < 1e-6 and fit["lr_p"] < 1e-6
    assert fit["hazard_ratio"][0] == pytest.approx(np.exp(0.5), rel=0.1) and fit["p_value"][0] < 1e-6
    base = fit["baseline_cumhaz"]
    assert np.all(np.diff(base) >= 0) and base[-1] > 0


def test_cox_standard_errors_and_the_likelihood_ratio_test_are_calibrated():
    cover = rej = 0
    n_sim = 120
    for s in range(n_sim):
        t, e, X = sv.simulate_cox(300, [0.4], seed=100 + s)
        f = sv.cox_ph(t, e, X)
        cover += abs(f["beta"][0] - 0.4) < 1.96 * f["se"][0]
        t0, e0, X0 = sv.simulate_cox(300, [0.0], seed=500 + s)
        rej += sv.cox_ph(t0, e0, X0)["lr_p"] <= 0.05
    assert cover / n_sim > 0.9 and _ok(rej, n_sim, 0.05)


def test_cox_rejects_bad_input():
    with pytest.raises(ValueError):
        sv.cox_ph([1, 2, 3, 4, 5, 6], [1, 0, 0, 0, 0, 0], np.arange(6.0))
    with pytest.raises(ValueError):
        sv.cox_ph([1, 2, 3, 4, 5, 6], [1] * 6, np.arange(5.0))


# ------------------------------------------------------------------------------------------------------------------------------------------ competing risks
def test_cumulative_incidence_matches_the_closed_form_for_constant_cause_specific_hazards():
    l1, l2 = 0.6, 0.3
    t, c = sv.simulate_competing(40000, l1, l2, 0.2, seed=0)
    ci = sv.cumulative_incidence(t, c)
    for u in (0.5, 1.0, 2.0):
        i = np.searchsorted(ci["times"], u, side="right") - 1
        assert ci["cif"][1][i] == pytest.approx(l1 / (l1 + l2) * (1 - np.exp(-(l1 + l2) * u)), abs=0.01)
        assert ci["cif"][2][i] == pytest.approx(l2 / (l1 + l2) * (1 - np.exp(-(l1 + l2) * u)), abs=0.01)
    assert np.allclose(ci["cif"][1] + ci["cif"][2] + ci["survival"], 1.0, atol=1e-12)                 # the incidences and the event-free probability sum to one
    km1 = sv.kaplan_meier(t, (c == 1).astype(int))                                                    # treating the other cause as censoring overstates the incidence
    assert 1 - sv.survival_at(km1, 2.0) > ci["cif"][1][np.searchsorted(ci["times"], 2.0, side="right") - 1] + 0.02


# ------------------------------------------------------------------------------------------------------------------------------------------ sensitivity
def test_the_e_value_formula_symmetry_and_special_cases():
    assert sv.e_value(2.0)["e_value"] == pytest.approx(2 + np.sqrt(2))
    assert sv.e_value(0.5)["e_value"] == pytest.approx(2 + np.sqrt(2))
    assert sv.e_value(1.0)["e_value"] == pytest.approx(1.0)
    assert sv.e_value(3.9, 1.7)["e_value"] == pytest.approx(3.9 + np.sqrt(3.9 * 2.9))
    assert sv.e_value(1.8, 0.9)["e_value_ci"] == 1.0 and sv.e_value(0.6, 1.1)["e_value_ci"] == 1.0
    v = [sv.e_value(x)["e_value"] for x in (1.1, 1.5, 2, 4)]
    assert v == sorted(v)
    assert sv.rr_from_odds_or_hazard_ratio(4.0, common_outcome=True, kind="odds") == 2.0 and sv.rr_from_odds_or_hazard_ratio(4.0) == 4.0
    with pytest.raises(ValueError):
        sv.e_value(0.0)


def _confounded(n=3000, seed=0):
    r = np.random.default_rng(seed)
    x, z = r.standard_normal(n), r.standard_normal(n)
    d = 0.6 * z + 0.3 * x + r.standard_normal(n)
    y = 1.0 * d + 0.8 * z + 0.5 * x + r.standard_normal(n)
    return x, z, d, y


def test_the_omitted_variable_bias_identity_is_exact_in_sample():
    x, z, d, y = _confounded()
    short, long_ = sv.ols_t(y, d, x), sv.ols_t(y, d, np.column_stack([x, z]))
    def resid(v, cols):
        A = np.column_stack([np.ones(len(v))] + cols)
        return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    rd, rz = resid(d, [x]), resid(z, [x])
    r2d = (rd @ rz) ** 2 / ((rd @ rd) * (rz @ rz))
    ry, rz2 = resid(y, [d, x]), resid(z, [d, x])
    r2y = (ry @ rz2) ** 2 / ((ry @ ry) * (rz2 @ rz2))
    assert abs(short["coef"] - long_["coef"]) == pytest.approx(sv.ovb_bias(short["se"], short["df"], r2y, r2d), abs=1e-10)
    assert abs(short["coef"] - 1.0) > 0.2 and abs(long_["coef"] - 1.0) < 0.1                           # the short regression is confounded; the long one recovers the effect


def test_the_robustness_value_solves_its_defining_equation_and_zeroes_the_estimate():
    x, z, d, y = _confounded(seed=1)
    short = sv.ols_t(y, d, x)
    rv = sv.robustness_value(short["t"], short["df"])
    f2 = short["t"] ** 2 / short["df"]
    assert rv ** 2 / (1 - rv) == pytest.approx(f2, rel=1e-12)
    assert sv.ovb_bias(short["se"], short["df"], rv, rv) == pytest.approx(abs(short["coef"]), rel=1e-10)    # a confounder with partial R^2 = RV on both sides removes exactly the estimate
    assert 0 < sv.robustness_value(short["t"], short["df"], alpha=0.05) < rv and sv.robustness_value(0.5, 100, alpha=0.05) == 0.0
    assert sv.robustness_value(short["t"], short["df"], q=0.5) < rv
    assert sv.partial_r2(y, d, x) == pytest.approx(short["t"] ** 2 / (short["t"] ** 2 + short["df"]))
    with pytest.raises(ValueError):
        sv.robustness_value(2.0, 1)


# ------------------------------------------------------------------------------------------------------------------------------------------ stochastic programming
def test_the_two_stage_newsvendor_lp_equals_the_critical_fractile_solution():
    r = np.random.default_rng(0)
    d = np.sort(r.integers(10, 200, 40).astype(float))
    pi = r.dirichlet(np.ones(40))
    for cost, price, salv in ((4.0, 10.0, 1.0), (6.0, 7.0, 0.0), (2.0, 10.0, 1.5)):
        lp = sv.newsvendor_lp(d, pi, cost, price, salv)
        assert lp["order"] == pytest.approx(sv.critical_fractile(d, pi, cost, price, salv), abs=1e-7)
        xs = np.linspace(0, d.max(), 400)
        profit = lambda x: -cost * x + np.sum(pi * (price * np.minimum(x, d) + salv * np.maximum(x - d, 0)))  # noqa: E731
        assert lp["expected_profit"] == pytest.approx(profit(lp["order"]), abs=1e-7) and lp["expected_profit"] >= max(profit(x) for x in xs) - 1e-7
    with pytest.raises(ValueError):
        sv.newsvendor_lp([1.0, 2.0], [0.5, 0.5], 5.0, 4.0)


def test_the_cvar_lp_matches_the_empirical_tail_mean_and_beats_equal_weights():
    r = np.random.default_rng(1)
    R = r.standard_t(4, (600, 4)) * 0.01 + np.array([0.0006, 0.0004, 0.0008, 0.0002])
    R[:, 3] *= 0.3                                                                                  # a calmer asset
    res = sv.cvar_portfolio_lp(R, 0.95)
    assert res["weights"].sum() == pytest.approx(1.0) and res["weights"].min() >= -1e-9
    assert res["cvar"] == pytest.approx(res["cvar_check"], abs=1e-8)                                   # the LP objective equals the tail mean of the optimal portfolio's losses
    assert res["cvar"] <= sv.empirical_cvar(-R @ np.full(4, 0.25), 0.95) + 1e-9
    floor = sv.cvar_portfolio_lp(R, 0.95, target_return=R.mean(0).max() * 0.9)
    assert floor["mean_return"] >= R.mean(0).max() * 0.9 - 1e-9 and floor["cvar"] >= res["cvar"] - 1e-9
    assert sv.empirical_cvar(np.arange(1.0, 101.0), 0.95) == pytest.approx(np.mean([96, 97, 98, 99, 100]))
    with pytest.raises(ValueError):
        sv.cvar_portfolio_lp(R, 0.95, target_return=1.0)


def test_the_gaussian_chance_constraint_matches_the_closed_form_for_one_risky_asset():
    mu, sig, L, eps = 0.0005, 0.02, 0.03, 0.05
    z = norm.ppf(1 - eps)
    exact_w = L / (z * sig - mu)                                                                      # -w mu + z w sigma <= L
    res = sv.gaussian_chance_portfolio([mu], [[sig ** 2]], L, eps)
    assert res["weights"][0] == pytest.approx(min(exact_w, 1.0), abs=1e-5) and res["var_limit_lhs"] <= L + 1e-8
    r = np.random.default_rng(0)
    losses = -res["weights"][0] * (mu + sig * r.standard_normal(400000))
    assert np.mean(losses > L) == pytest.approx(eps if exact_w < 1 else 0.0, abs=0.003) or exact_w >= 1
    two = sv.gaussian_chance_portfolio([0.001, 0.0006], [[0.0004, 0.0], [0.0, 0.0001]], 0.02, 0.05)
    assert two["var_limit_lhs"] <= 0.02 + 1e-7 and two["weights"].min() >= -1e-9 and two["weights"].sum() <= 1 + 1e-9
    with pytest.raises(ValueError):
        sv.gaussian_chance_portfolio([0.001], [[0.0004]], -1.0, 0.05)


def test_the_cox_separation_warning_follows_the_standardised_coefficient_not_the_raw_size():
    r = np.random.default_rng(5)
    n = 3000
    xs = 0.01 * r.standard_normal(n)                                                              # a covariate in small units: beta = 50 per unit is 0.5 per standard deviation
    T = -np.log(r.uniform(size=n)) / np.exp(50.0 * xs)
    C = r.uniform(0, 3, n)
    f = sv.cox_ph(np.minimum(T, C), (T <= C).astype(int), xs[:, None])
    assert abs(f["beta"][0] - 50.0) < 4 * f["se"][0] and f["warnings"] == []
    f2 = sv.cox_ph(np.minimum(T, C), (T <= C).astype(int), 1e3 * xs[:, None])                     # the same data in large units: beta = 0.05 per unit, still no warning
    assert f2["warnings"] == []
    t = np.sort(r.uniform(1, 2, 200))                                                             # separation: the covariate orders the event times exactly
    f3 = sv.cox_ph(t, np.ones(200, int), (-t)[:, None])
    assert f3["warnings"] and "not identified" in f3["warnings"][0]
