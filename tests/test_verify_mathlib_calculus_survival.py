"""Independent verification (adversarial) of src/mathlib/calculus.py and src/mathlib/survival.py: Black-Scholes by quadrature, Girsanov / Malliavin / Feynman-Kac / MLMC against closed forms, Cox / Kaplan-Meier /
Aalen-Johansen against statsmodels and direct counting, the E-value and the Cinelli-Hazlett robustness value against the published formulas (the robustness value against a port of the reference R code of the
`sensemakr` package, CRAN 0.1.6, function robustness_value.numeric), the omitted-variable-bias identity on fresh data, and the stochastic programmes."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as t_dist
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight

from src.mathlib import calculus as ca
from src.mathlib import survival as sv

S0, K, R, SIG, T = 100.0, 105.0, 0.03, 0.25, 1.5


@pytest.fixture(scope="module")
def exact():
    z = np.linspace(-9, 9, 400001)
    ST = S0 * np.exp((R - 0.5 * SIG ** 2) * T + SIG * np.sqrt(T) * z)
    return float(np.exp(-R * T) * np.trapezoid(np.maximum(ST - K, 0) * norm.pdf(z), z))


# ---------------------------------------------------------------------------------------------------------------------------------------------- stochastic calculus
def test_black_scholes_closed_forms_match_quadrature_and_finite_differences(exact):
    assert ca.bs_call(S0, K, R, SIG, T) == pytest.approx(exact, abs=1e-8)
    g = ca.bs_greeks(S0, K, R, SIG, T)
    assert g["delta"] == pytest.approx((ca.bs_call(S0 + .01, K, R, SIG, T) - ca.bs_call(S0 - .01, K, R, SIG, T)) / .02, abs=1e-6)
    assert g["gamma"] == pytest.approx((ca.bs_call(S0 + .1, K, R, SIG, T) - 2 * ca.bs_call(S0, K, R, SIG, T) + ca.bs_call(S0 - .1, K, R, SIG, T)) / .01, rel=1e-3)
    assert g["vega"] == pytest.approx((ca.bs_call(S0, K, R, SIG + 1e-4, T) - ca.bs_call(S0, K, R, SIG - 1e-4, T)) / 2e-4, rel=1e-5)
    dig = lambda s: np.exp(-R * T) * norm.cdf((np.log(s / K) + (R - 0.5 * SIG ** 2) * T) / (SIG * np.sqrt(T)))  # noqa: E731
    assert g["digital_price"] == pytest.approx(dig(S0), abs=1e-12) and g["digital_delta"] == pytest.approx((dig(S0 + .01) - dig(S0 - .01)) / .02, abs=1e-7)


def test_girsanov_reweighting_prices_correctly_from_any_simulating_drift_and_the_density_has_mean_one(exact):
    for mu, mu_sim in ((0.0, None), (0.1, None), (0.3, None), (0.1, 0.5), (0.1, -0.2)):
        g = ca.girsanov_price(S0, K, R, mu, SIG, T, 400_000, mu_sim=mu_sim, seed=3)
        assert abs(g["price"] - exact) < 4.5 * g["se"], (mu, mu_sim)
        assert abs(g["weight_mean"] - 1) < 5 * g["weight_se"]
    dig = ca.girsanov_price(S0, K, R, 0.1, SIG, T, 400_000, seed=3, payoff="digital")
    assert abs(dig["price"] - ca.bs_greeks(S0, K, R, SIG, T)["digital_price"]) < 4.5 * dig["se"]
    unweighted = np.exp(-R * T) * np.maximum(S0 * np.exp((0.3 - 0.5 * SIG ** 2) * T + SIG * np.sqrt(T) * np.random.default_rng(1).standard_normal(400_000)) - K, 0).mean()
    assert abs(unweighted - exact) > 1.0                                                      # the physical expectation is a different (wrong) number: only the change of measure fixes it
    w = np.random.default_rng(0).normal(0, np.sqrt(T), 600_000)
    z = ca.girsanov_density(w, 0.4, T)
    assert abs(z.mean() - 1) < 5 * z.std() / np.sqrt(len(z)) and abs((z * w).mean() + 0.4 * T) < 5 * (z * w).std() / np.sqrt(len(z))     # E[Z W] = -theta T: W has drift -theta under Q
    with pytest.raises(ValueError):
        ca.girsanov_price(S0, K, R, 0.1, -SIG, T, 1000)
    with pytest.raises(ValueError):
        ca.girsanov_price(S0, K, R, 0.1, SIG, T, 10)


def test_girsanov_importance_sampling_of_a_deep_out_of_the_money_call_is_unbiased_with_a_much_smaller_variance():
    r = ca.girsanov_rare_call(100, 200, R, 0.2, 1.0, 400_000, seed=2)
    assert abs(r["importance"] - r["exact"]) < 4.5 * r["importance_se"] and r["variance_ratio"] > 100


def test_malliavin_weights_are_unbiased_for_call_and_digital_deltas_and_gamma_and_the_pathwise_estimator_fails_for_the_digital():
    g = ca.greeks_estimators(S0, K, R, SIG, T, 1_000_000, seed=1)
    ex = g["exact"]
    for name, est in (("call_delta", "malliavin"), ("call_delta", "pathwise"), ("call_gamma", "malliavin"), ("digital_delta", "malliavin")):
        m, se = g[name][est]
        assert abs(m - ex[name]) < 4.5 * se, (name, est)
    m, se = g["call_delta"]["bump_crn"]
    assert abs(m - ex["call_delta"]) < 4.5 * se
    assert g["digital_delta"]["pathwise"] == (0.0, 0.0) and ex["digital_delta"] > 0.01                   # the pathwise estimate of the digital delta is identically zero: biased
    assert g["call_delta"]["malliavin"][1] > g["call_delta"]["pathwise"][1]                              # the weights cost variance


def test_feynman_kac_pde_prices_the_call_and_the_ornstein_uhlenbeck_functional_and_converges_with_the_grid(exact):
    errs = [abs(ca.fk_black_scholes(S0, K, R, SIG, T, nx, nt) - exact) for nx, nt in ((100, 50), (200, 100), (400, 200), (800, 400))]
    assert errs[0] > errs[1] > errs[2] > errs[3] and errs[3] < 2e-3 and errs[0] / errs[2] > 8
    a = ca.ou_exp_integral_exact(0.5, 1.2, 0.3, 0.4, 0.8, 1.0)
    assert ca.fk_ou(0.5, 1.2, 0.3, 0.4, 0.8, 1.0) == pytest.approx(a, rel=1e-5)
    m, se = ca.mc_ou_exp_integral(0.5, 1.2, 0.3, 0.4, 0.8, 1.0, 200_000)
    assert abs(m - a) < 4.5 * se + 1e-4
    # the closed form itself: E exp(-lam int X) with a Gaussian integral -- check against a brute-force quadrature of the Gaussian
    mean = 0.3 * 1.0 + (0.5 - 0.3) * (1 - np.exp(-1.2)) / 1.2
    var = 0.4 ** 2 / 1.2 ** 2 * (1.0 - 2 * (1 - np.exp(-1.2)) / 1.2 + (1 - np.exp(-2.4)) / 2.4)
    u = np.linspace(mean - 12 * np.sqrt(var), mean + 12 * np.sqrt(var), 200001)
    assert a == pytest.approx(np.trapezoid(np.exp(-0.8 * u) * norm.pdf(u, mean, np.sqrt(var)), u), rel=1e-8)
    with pytest.raises(ValueError):
        ca.fk_solve(np.array([0.0, 1.0, 3.0, 4.0, 5.0]), lambda z: z, lambda z: z + 1, lambda z: z, lambda z: z, 1.0, 10)           # non-uniform grid refused


def test_mlmc_is_consistent_with_the_telescoping_identity_variance_decay_and_the_black_scholes_price(exact):
    res = ca.mlmc(S0, R, SIG, T, K, 0.05, "european", seed=1)
    assert res["estimate"] == pytest.approx(sum(res["level_means"]), abs=1e-12)
    assert abs(res["estimate"] - exact) < 4.5 * res["se"] + 0.05                                  # statistical error plus the Euler bias the algorithm is allowed (eps)
    assert -1.4 < res["var_decay_slope"] < -0.5 and res["speedup"] > 1
    rng = np.random.default_rng(0)
    for l in (0, 2, 4):                                                                          # exact weak error of the Euler scheme for E[S_T] (identity payoff)
        P, _ = ca.euler_level(l, 400_000, S0, R, SIG, T, K, "identity", rng)
        assert abs(P.mean() - ca.euler_expectation_identity(S0, R, T, l)) < 4.5 * P.std() / np.sqrt(len(P))
    P, Pc = ca.euler_level(3, 100_000, S0, R, SIG, T, K, "identity", np.random.default_rng(2))      # coarse and fine share Brownian increments: strongly correlated
    assert np.corrcoef(P, Pc)[0, 1] > 0.95


# ---------------------------------------------------------------------------------------------------------------------------------------------- survival
def test_cox_partial_likelihood_estimates_and_standard_errors_equal_statsmodels_with_and_without_ties():
    t, e, X = sv.simulate_cox(500, [0.5, -0.3], seed=1)
    for times in (t, np.round(t, 1)):
        m = sv.cox_ph(times, e, X)
        ph = PHReg(times, X, status=e, ties="breslow").fit()
        assert np.allclose(m["beta"], ph.params, atol=1e-7) and np.allclose(m["se"], ph.bse, atol=1e-7) and m["loglik"] == pytest.approx(ph.llf, abs=1e-7)
        assert sv.cox_partial_loglik_bruteforce(m["beta"], times, e, X) == pytest.approx(m["loglik"], abs=1e-8)
        assert m["lr_p"] < 1e-6 and np.abs(m["gradient_norm"]) < 1e-6


def test_kaplan_meier_nelson_aalen_and_greenwood_agree_with_statsmodels_and_direct_counting():
    t, e, _ = sv.simulate_cox(400, [0.4], seed=5)
    t = np.round(t, 2)
    km, sf = sv.kaplan_meier(t, e), SurvfuncRight(t, e)
    assert np.allclose(km["survival"], sf.surv_prob, atol=1e-12) and np.allclose(np.sqrt(km["greenwood_var"][:-1]), sf.surv_prob_se[:-1], atol=1e-10)
    ts = np.unique(t[e == 1])
    na = np.cumsum([((t == u) & (e == 1)).sum() / (t >= u).sum() for u in ts])
    assert np.allclose(sv.nelson_aalen(t, e)["cumulative_hazard"], na, atol=1e-12)
    S = km["survival"]
    gw = np.cumsum(km["events"] / (km["n_risk"] * (km["n_risk"] - km["events"])))
    z = norm.ppf(0.975)
    assert np.allclose(km["lower"][:-1], S[:-1] ** np.exp(z * np.sqrt(gw[:-1]) / np.abs(np.log(S[:-1]))), atol=1e-12)
    assert sv.survival_at(km, -1.0) == 1.0 and sv.survival_at(km, 1e9) == S[-1]


def test_aalen_johansen_incidence_equals_direct_counting_sums_with_survival_to_one_and_the_closed_form():
    t, c = sv.simulate_competing(3000, 0.5, 0.3, 0.2, seed=2)
    t = np.round(t, 2)
    ci = sv.cumulative_incidence(t, c)
    S, cif1, cif2 = 1.0, 0.0, 0.0
    rows = []
    for u in ci["times"]:
        n = (t >= u).sum(); d1 = ((t == u) & (c == 1)).sum(); d2 = ((t == u) & (c == 2)).sum()
        cif1 += S * d1 / n; cif2 += S * d2 / n; S *= 1 - (d1 + d2) / n
        rows.append((cif1, cif2, S))
    rows = np.array(rows)
    assert np.allclose(ci["cif"][1], rows[:, 0], atol=1e-12) and np.allclose(ci["cif"][2], rows[:, 1], atol=1e-12)
    assert np.allclose(ci["cif"][1] + ci["cif"][2] + ci["survival"], 1.0, atol=1e-12)
    true = 0.5 / 0.8 * (1 - np.exp(-0.8 * ci["times"]))
    assert np.abs(ci["cif"][1] - true).max() < 0.04
    km1 = sv.kaplan_meier(t, (c == 1).astype(int))                                               # 1 - KM with the other cause censored overstates the incidence at late times
    assert 1 - sv.survival_at(km1, 3.0) > ci["cif"][1][np.searchsorted(ci["times"], 3.0) - 1] + 0.01


# ---------------------------------------------------------------------------------------------------------------------------------------------- sensitivity analysis
def test_e_value_matches_the_published_formula_and_the_worked_example_of_vanderweele_and_ding():
    assert sv.e_value(3.9)["e_value"] == pytest.approx(3.9 + np.sqrt(3.9 * 2.9)) and sv.e_value(3.9)["e_value"] == pytest.approx(7.26, abs=0.01)
    assert sv.e_value(3.9, 1.8)["e_value_ci"] == pytest.approx(3.0, abs=1e-9)                       # RR 3.9 (CI 1.8 to 8.7): E-value 7.3, 3.0 for the limit (formula check; not a replication)
    assert sv.e_value(0.5)["e_value"] == sv.e_value(2.0)["e_value"] and sv.e_value(1.0)["e_value"] == 1.0
    assert sv.e_value(2.0, 0.8)["e_value_ci"] == 1.0 and sv.e_value(0.5, 1.2)["e_value_ci"] == 1.0   # the interval contains the null
    with pytest.raises(ValueError):
        sv.e_value(0.0)


def _rv_sensemakr(t, dof, q=1.0, alpha=0.05):
    """Port of robustness_value.numeric from the CRAN package sensemakr 0.1.6 (R/sensitivity_stats.R), including the 'constraint not binding' extreme-RV branch."""
    fq = q * abs(t / np.sqrt(dof))
    f_crit = abs(t_dist.ppf(alpha / 2, dof - 1)) / np.sqrt(dof - 1)
    fqa = fq - f_crit
    if fqa <= 0:
        return 0.0
    if fq > 1 / f_crit:
        return (fq ** 2 - f_crit ** 2) / (1 + fq ** 2)
    return 2 / (1 + np.sqrt(1 + 4 / fqa ** 2))


@pytest.mark.parametrize("t,df", [(5, 500), (20, 100), (3.0, 50), (1.5, 30), (50, 100)])
def test_robustness_value_matches_the_reference_implementation_where_the_constraint_binds(t, df):
    assert sv.robustness_value(t, df, 1.0, 0.05) == pytest.approx(_rv_sensemakr(t, df), abs=1e-9)
    f = abs(t) / np.sqrt(df)
    assert sv.robustness_value(t, df) == pytest.approx(0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2), abs=1e-12)          # q = 1, no alpha: the paper's closed form


@pytest.mark.xfail(strict=True, reason="DEFECT (low): robustness_value(alpha=...) omits the 'extreme scenario' branch of Cinelli-Hazlett / sensemakr (when f_q > 1/f_crit the reference returns (f_q^2 - f_crit^2)/(1 + f_q^2)); "
                   "e.g. t = 50, df = 40, alpha = 0.05: library 0.98318, reference 0.98260; t = 50, df = 10: 0.99563 against 0.99375. The registry admits the formula was written from recollection.")
@pytest.mark.parametrize("t,df", [(50, 40), (40, 20), (50, 10)])
def test_robustness_value_with_alpha_uses_the_extreme_scenario_branch_when_the_critical_f_is_small(t, df):
    assert sv.robustness_value(t, df, 1.0, 0.05) == pytest.approx(_rv_sensemakr(t, df), abs=1e-9)


@pytest.mark.xfail(strict=True, reason="DEFECT (low-medium): rr_from_odds_or_hazard_ratio(common_outcome=True) applies sqrt() to a hazard ratio; VanderWeele and Ding give sqrt(OR) for odds ratios but "
                   "RR ~ (1 - 0.5^sqrt(HR)) / (1 - 0.5^sqrt(1/HR)) for hazard ratios (HR = 2 gives 1.61, not 1.41); the function cannot tell the two apart, so an HR of a common outcome is mis-converted and its E-value understated.")
def test_hazard_ratio_of_a_common_outcome_uses_the_vanderweele_ding_conversion_not_the_odds_ratio_square_root():
    hr = 2.0
    expected = (1 - 0.5 ** np.sqrt(hr)) / (1 - 0.5 ** np.sqrt(1 / hr))
    assert sv.rr_from_odds_or_hazard_ratio(hr, common_outcome=True) == pytest.approx(expected, abs=1e-3)


def test_omitted_variable_bias_identity_and_the_robustness_value_are_exact_on_fresh_data():
    r = np.random.default_rng(11)
    n = 2500
    x, z = r.standard_normal(n), r.standard_normal(n)
    d = 0.7 * z + 0.3 * x + r.standard_normal(n)
    y = 0.9 * d + 0.8 * z + 0.5 * x + r.standard_normal(n)
    short, long_ = sv.ols_t(y, d, x), sv.ols_t(y, d, np.column_stack([x, z]))

    def resid(v, cols):
        A = np.column_stack([np.ones(len(v))] + cols)
        return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    rd, rz = resid(d, [x]), resid(z, [x])
    ry, rz2 = resid(y, [d, x]), resid(z, [d, x])
    r2d = (rd @ rz) ** 2 / ((rd @ rd) * (rz @ rz))
    r2y = (ry @ rz2) ** 2 / ((ry @ ry) * (rz2 @ rz2))
    assert abs(short["coef"] - long_["coef"]) == pytest.approx(sv.ovb_bias(short["se"], short["df"], r2y, r2d), rel=1e-9)
    rv = sv.robustness_value(short["t"], short["df"])
    assert sv.ovb_bias(short["se"], short["df"], rv, rv) == pytest.approx(abs(short["coef"]), rel=1e-9)           # RV on both sides removes the whole estimate
    assert sv.partial_r2(y, d, x) == pytest.approx(short["t"] ** 2 / (short["t"] ** 2 + short["df"]), rel=1e-9)
    with pytest.raises(ValueError):
        sv.ovb_bias(1.0, 100, 0.5, 1.0)


def test_neyman_orthogonal_score_error_is_second_order_in_the_nuisance_error_and_the_naive_moment_first_order():
    r = np.random.default_rng(3)
    n, th = 400_000, 1.3
    x = r.standard_normal(n)
    m, g = np.tanh(x), np.sin(x) + 0.3 * x
    d = m + r.standard_normal(n)
    y = th * d + g + r.standard_normal(n)
    ell = th * m + g
    h1, h2 = np.cos(x) + 0.2, x ** 2 - 1 + 0.4 * np.sin(2 * x)
    deltas = np.array([0.1, 0.2, 0.4, 0.8])

    def est(dl):
        ry, rd = y - (ell + dl * h1), d - (m + dl * h2)
        return (rd @ ry) / (rd @ rd), (d @ (y - (g + dl * h1))) / (d @ d)
    o0, n0 = est(0.0)
    orth = np.array([est(dl)[0] - o0 for dl in deltas]); naive = np.array([est(dl)[1] - n0 for dl in deltas])
    s = lambda e: np.polyfit(np.log(deltas), np.log(np.abs(e)), 1)[0]  # noqa: E731
    assert 1.6 < s(orth) < 2.4 and 0.8 < s(naive) < 1.2


# ---------------------------------------------------------------------------------------------------------------------------------------------- stochastic programming
def test_newsvendor_lp_equals_the_critical_fractile_for_random_discrete_demands():
    r = np.random.default_rng(0)
    for _ in range(8):
        K_ = int(r.integers(3, 15))
        d = np.sort(r.uniform(5, 100, K_)); p = r.dirichlet(np.ones(K_))
        price, cost, salv = 10.0, r.uniform(2, 8), r.uniform(0, 1.5)
        lp = sv.newsvendor_lp(d, p, cost, price, salv)
        assert lp["order"] == pytest.approx(sv.critical_fractile(d, p, cost, price, salv), abs=1e-6)
        prof = lambda x: -cost * x + np.sum(p * (price * np.minimum(x, d) + salv * np.maximum(x - d, 0)))  # noqa: E731
        grid = np.concatenate([d, np.linspace(0, 100, 401)])
        assert lp["expected_profit"] == pytest.approx(max(prof(x) for x in grid), abs=1e-6)
    with pytest.raises(ValueError):
        sv.newsvendor_lp([1, 2], [0.5, 0.5], 5.0, 4.0)


def test_cvar_portfolio_lp_beats_random_portfolios_and_its_reported_cvar_is_the_empirical_tail_mean():
    r = np.random.default_rng(1)
    R_ = r.standard_t(4, (600, 4)) * 0.01 + np.array([0.0005, 0.0003, 0.0007, 0.0001])
    res = sv.cvar_portfolio_lp(R_, 0.95)
    w = res["weights"]
    assert w.sum() == pytest.approx(1.0) and (w >= -1e-9).all()
    losses = np.sort(-R_ @ w)[::-1]
    k = 600 * 0.05
    tail = (losses[:int(k)].sum() + (k - int(k)) * (losses[int(k)] if k > int(k) else 0)) / k
    assert res["cvar"] == pytest.approx(tail, abs=1e-9)
    for W in r.dirichlet(np.ones(4), 3000):
        assert sv.empirical_cvar(-R_ @ W, 0.95) >= res["cvar"] - 1e-9
    floor = sv.cvar_portfolio_lp(R_, 0.95, target_return=0.0006)
    assert floor["mean_return"] >= 0.0006 - 1e-9 and floor["cvar"] >= res["cvar"] - 1e-9
    with pytest.raises(ValueError):
        sv.cvar_portfolio_lp(R_, 0.95, target_return=0.5)                                       # infeasible floor is reported, not hidden


def test_gaussian_chance_constraint_for_one_asset_matches_its_closed_form_and_binds():
    mu, sd, L, eps = 0.002, 0.03, 0.05, 0.05
    z = norm.ppf(1 - eps)
    res = sv.gaussian_chance_portfolio([mu], [[sd ** 2]], L, eps)
    w_star = min(1.0, L / (z * sd - mu))
    assert res["weights"][0] == pytest.approx(w_star, abs=1e-4) and res["var_limit_lhs"] <= L + 1e-6
    with pytest.raises(ValueError):
        sv.gaussian_chance_portfolio([mu], [[-1.0]], L, eps)
