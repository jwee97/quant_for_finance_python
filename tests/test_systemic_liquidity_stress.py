"""Liquidity-adjusted VaR / ES, the portfolio liquidation horizon (including the verification of the platform's existing ``liquidation_horizon``), reverse stress testing and correlation under stress."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.algo.liquidation import liquidation_horizon, liquidation_profile
from src.systemic import liquidity as lq
from src.systemic import stress as st
from src.systemic.measures import SystemicError


# ------------------------------------------------------------------------------------------------------------------------------ liquidity-adjusted VaR
def test_exogenous_lvar_hand_computation():
    v = np.array([1_000_000.0, -2_000_000.0])
    cov = np.diag([0.01 ** 2, 0.02 ** 2]) + 0.00005
    r = lq.lvar_exogenous(v, cov, [0.002, 0.004], [0.001, 0.002], alpha=0.99, horizon=1)
    z = stats.norm.ppf(0.99)
    sig = math.sqrt(v @ cov @ v)
    assert r["var"] == pytest.approx(z * sig)
    # perfect spread correlation: the paper's additive cost  sum_i |V_i|/2 (mu_i + k sigma_i), k = z
    cost = 0.5 * 1e6 * (0.002 + z * 0.001) + 0.5 * 2e6 * (0.004 + z * 0.002)
    assert r["cost"] == pytest.approx(cost) and r["lvar"] == pytest.approx(r["var"] + cost)
    assert r["es"] == pytest.approx(sig * stats.norm.pdf(z) / 0.01)
    assert r["les_upper_bound"] > r["es"] + r["cost_mean"]


def test_spread_correlation_lowers_the_dispersion_part_only_and_sqrt_time_scales_the_var():
    v, cov = np.array([1e6, 1e6]), np.diag([1e-4, 1e-4])
    full = lq.lvar_exogenous(v, cov, [0.001] * 2, [0.001] * 2, spread_correlation=1.0)
    none = lq.lvar_exogenous(v, cov, [0.001] * 2, [0.001] * 2, spread_correlation=0.0)
    assert none["cost_mean"] == pytest.approx(full["cost_mean"]) and none["cost_dispersion"] == pytest.approx(full["cost_dispersion"] / math.sqrt(2))
    assert lq.lvar_exogenous(v, cov, [0.001] * 2, [0.001] * 2, horizon=10)["var"] == pytest.approx(math.sqrt(10) * full["var"])


def test_lvar_is_never_below_var_and_zero_spreads_give_plain_var():
    v, cov = np.array([5e5, 3e5, 1e6]), np.eye(3) * 4e-4
    r0 = lq.lvar_exogenous(v, cov, 0.0, 0.0)
    assert r0["lvar"] == pytest.approx(r0["var"]) and r0["cost"] == 0.0
    assert lq.lvar_exogenous(v, cov, 0.001, 0.0005)["lvar"] > r0["var"]


@pytest.mark.parametrize("kw", [dict(alpha=0.3), dict(alpha=True), dict(horizon=0), dict(horizon=2.5), dict(spread_correlation=1.5), dict(spread_quantile=-1.0)])
def test_exogenous_lvar_refuses_invalid_settings(kw):
    with pytest.raises(SystemicError):
        lq.lvar_exogenous(np.array([1e6]), np.array([[1e-4]]), 0.001, 0.0005, **kw)


def test_lvar_refuses_non_psd_asymmetric_or_nan_covariance():
    for bad in (np.array([[1e-4, 2e-4], [2e-4, 1e-4]]), np.array([[1e-4, 1e-5], [0.0, 1e-4]]), np.array([[np.nan, 0], [0, 1e-4]])):
        with pytest.raises(SystemicError):
            lq.lvar_exogenous(np.array([1e6, 1e6]), bad, 0.001, 0.0005)


def test_endogenous_lvar_single_asset_closed_form_against_the_platform_cost_model_and_the_ac_variance():
    X, adv, p, sigma = 5_000_000.0, 1_000_000.0, 0.10, 0.012
    r = lq.lvar_endogenous([X], [[sigma ** 2]], [adv], None, 0.99, p, 0.0004)
    rate = p * adv
    n = int(round(X / rate))
    assert r["days"] == n == 50
    # timing risk: Almgren-Chriss variance sigma^2 sum_{k=1}^{N-1} x_k^2 with x_k = X - k rate (units of dollars of value held)
    ac = sigma ** 2 * sum((X - k * rate) ** 2 for k in range(1, n))
    assert r["timing_risk_sd"] == pytest.approx(math.sqrt(ac), rel=1e-12)
    prof = liquidation_profile(pd.Series({"a": X}), pd.Series({"a": adv}), pd.Series({"a": sigma}), spread=0.0004, participation=p)
    assert r["cost"] == pytest.approx(float(prof["dollars"].iloc[0]), rel=1e-12)
    assert r["lvar_endogenous"] == pytest.approx(stats.norm.ppf(0.99) * math.sqrt(ac) + r["cost"])


def test_endogenous_lvar_grows_with_the_volume_haircut_and_the_horizon_lengthens():
    v, cov, adv = [3e6, 2e6], np.diag([1e-4, 2e-4]), [1e6, 1e6]
    a = lq.lvar_endogenous(v, cov, adv, None, 0.99, 0.1, 0.0004)
    b = lq.lvar_endogenous(v, cov, adv, None, 0.99, 0.1, 0.0004, adv_haircut=0.5)
    assert b["days"] >= a["days"] and b["lvar_endogenous"] > a["lvar_endogenous"] and b["cost"] > a["cost"]
    assert lq.lvar_endogenous(v, cov, adv, None, 0.99, 0.1, 0.0004, vol_multiplier=2.0)["timing_risk_quantile"] > a["timing_risk_quantile"]


def test_schedule_refuses_over_long_liquidations_and_unsellable_positions_before_building_the_matrix():
    with pytest.raises(SystemicError, match="days"):
        lq.liquidation_schedule([1e12], [1e3], 0.1)
    with pytest.raises(SystemicError, match="no traded volume"):
        lq.liquidation_schedule([1e6], [0.0], 0.1)
    s = lq.liquidation_schedule([250_000.0, -100_000.0], [1e6, 1e6], 0.1)
    assert s.shape == (3, 2) and np.allclose(s[:, 0], [150_000, 50_000, 0]) and np.allclose(s[:, 1], [0, 0, 0])


# ------------------------------------------------------------------------------------------------------------------------------ the liquidation horizon: verification of the existing row
def _brute_horizon(x, rate, share):
    """Independent: the smallest t on a fine grid refined by bisection with F(t) = sum_i min(x_i, r_i t)."""
    g = share * x.sum()
    lo, hi = 0.0, float(np.max(x[rate > 0] / rate[rate > 0])) * 1.0000001
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.minimum(x, rate * mid).sum() >= g:
            hi = mid
        else:
            lo = mid
    return hi


def test_hand_solved_horizon_three_positions():
    # x = (100, 300, 600), rates (50, 50, 100)/day: exhaustion at 2, 6, 6 days
    h = lq.horizon_exact([100, 300, 600], [500, 500, 1000], 0.1, shares=(0.1, 0.5, 0.9, 1.0))
    # F(t) = min(100,50t) + min(300,50t) + min(600,100t): F(1) = 200, F(2) = 400, F(6) = 1000.  Share .1 -> 100 -> t = 0.5; share .5 -> 500 = 400 + 200 (t-2) ... slope after 2 days is 150
    assert h[0.1] == pytest.approx(0.5) and h[0.5] == pytest.approx(2 + 100 / 150) and h[0.9] == pytest.approx(2 + 500 / 150) and h[1.0] == pytest.approx(6.0)


def test_exact_horizon_equals_independent_bisection_on_random_books_and_the_existing_function():
    rng = np.random.default_rng(0)
    worst_exact, worst_old = 0.0, 0.0
    for _ in range(300):
        n = int(rng.integers(1, 12))
        x = rng.lognormal(12, 1.5, n)
        adv = rng.lognormal(13, 1.2, n)
        p = float(rng.uniform(0.02, 0.5))
        shares = (0.25, 0.5, 0.9, 0.99, 1.0)
        ex = lq.horizon_exact(x, adv, p, shares)
        old = liquidation_horizon(pd.Series(x), pd.Series(adv), participation=p, shares=shares)
        for s in shares:
            ref = _brute_horizon(x, p * adv, s)
            worst_exact = max(worst_exact, abs(ex[s] - ref) / ref)
            worst_old = max(worst_old, abs(old[s] - ref) / ref)
    assert worst_exact < 1e-9 and worst_old < 1e-9, (worst_exact, worst_old)           # the platform's bisection is correct on valid input


def test_horizon_properties_scale_invariance_monotonicity_and_the_full_share_is_the_slowest_position():
    rng = np.random.default_rng(4)
    x, adv = rng.lognormal(12, 1, 6), rng.lognormal(13, 1, 6)
    h = lq.horizon_exact(x, adv, 0.1, (0.2, 0.5, 0.8, 1.0))
    assert list(h.values()) == sorted(h.values())
    assert h[1.0] == pytest.approx(float(np.max(x / (0.1 * adv))))
    h2 = lq.horizon_exact(7 * x, 7 * adv, 0.1, (0.2, 0.5, 0.8, 1.0))
    assert all(h2[s] == pytest.approx(h[s]) for s in h)                                   # doubling both sizes and volumes changes nothing
    h3 = lq.horizon_exact(x, adv / 2, 0.1, (0.5,))
    assert h3[0.5] == pytest.approx(2 * h[0.5])                                             # half the volume, twice the time
    assert lq.horizon_exact([1e6], [1e7], 0.1, (1.0,))[1.0] == pytest.approx(1.0)            # one position: x / (p ADV)
    assert lq.horizon_exact([1e6, 0.0], [1e7, 1.0], 0.1, (1.0,))[1.0] == pytest.approx(1.0)


def test_horizon_infinite_when_a_position_has_no_volume_and_zero_when_the_share_is_zero():
    h = lq.horizon_exact([1e6, 1e6], [1e7, 0.0], 0.1, (0.4, 0.5, 0.6, 1.0, 0.0))
    assert h[0.4] == pytest.approx(0.4 * 2e6 / 1e6) and h[0.5] == pytest.approx(1.0) and math.isinf(h[0.6]) and math.isinf(h[1.0]) and h[0.0] == 0.0
    assert liquidation_horizon(pd.Series([1e6, 1e6]), pd.Series([1e7, 0.0]), shares=(0.6,))[0.6] == math.inf          # the platform agrees


def test_existing_horizon_does_not_validate_participation_above_one_documented_gap():
    """The existing function accepts a participation above 100% of volume; the new functions refuse it. A documented gap of the old code, not changed here (backward compatibility)."""
    old = liquidation_horizon(pd.Series([1e6]), pd.Series([1e6]), participation=5.0, shares=(1.0,))
    assert old[1.0] == pytest.approx(0.2)
    with pytest.raises(SystemicError):
        lq.horizon_exact([1e6], [1e6], 5.0)


def test_compare_with_existing_refuses_nan_and_reports_agreement():
    out = lq.compare_with_existing_horizon([1e6, 2e6, 3e6], [1e7, 1e7, 2e7], 0.1)
    assert out["max_relative_gap"] < 1e-12
    with pytest.raises(SystemicError):
        lq.compare_with_existing_horizon([1e6, np.nan], [1e7, 1e7], 0.1)


def test_participation_limits_haircut_and_impact_budget():
    v, adv = [1e6, 4e6], [1e7, 1e7]
    base = lq.horizon_with_limits(v, adv, [0.1, 0.1], (1.0,))
    capped = lq.horizon_with_limits(v, adv, [0.1, 0.05], (1.0,))
    assert base["horizon_days"][1.0] == pytest.approx(4.0) and capped["horizon_days"][1.0] == pytest.approx(8.0)       # a per-position limit
    stressed = lq.horizon_with_limits(v, adv, 0.1, (1.0,), adv_haircut=0.5)
    assert stressed["horizon_days"][1.0] == pytest.approx(8.0)                                                         # half the volume, twice the days
    sig = [0.01, 0.02]
    eta, beta, spread = 0.142, 0.6, 0.0004
    budget = 5.0                                                                                                      # basis points: above the half-spread (2 bp), below what a 50% participation would cost
    lim = lq.horizon_with_limits(v, adv, 0.5, (1.0,), cost_budget_bps=budget, sigma_daily=sig, spread=spread, eta=eta, beta=beta)
    for pos, s in zip(lim["positions"], sig):
        assert pos["binding"] == "impact_budget"
        assert spread / 2 + eta * s * pos["participation_used"] ** beta == pytest.approx(budget * 1e-4, rel=1e-12)    # the budget is exactly spent
    tight = lq.horizon_with_limits(v, adv, 0.5, (1.0,), cost_budget_bps=1.0, sigma_daily=sig, spread=spread)           # 1 bp is below the half-spread (2 bp)
    assert all(p["binding"] == "unsellable_within_budget" for p in tight["positions"]) and math.isinf(tight["horizon_days"][1.0]) and tight["never_liquidated_value"] == pytest.approx(5e6)
    with pytest.raises(SystemicError):
        lq.horizon_with_limits(v, adv, 0.5, cost_budget_bps=30.0)                                                      # a budget needs the volatilities


# ------------------------------------------------------------------------------------------------------------------------------ reverse stress testing
def _cov(n, seed=1, ridge=1e-5):
    A = np.random.default_rng(seed).standard_normal((n, n))
    return A @ A.T * 1e-4 + ridge * np.eye(n)


def test_reverse_stress_linear_closed_form_properties():
    S, w, L = _cov(4), np.array([1e6, -2e5, 5e5, 3e5]), 5e4
    r = st.reverse_stress_linear(S, w, L)
    s = r["shock"]
    assert -w @ s == pytest.approx(L)                                                                        # the loss is exactly the target
    assert r["mahalanobis"] == pytest.approx(math.sqrt(s @ np.linalg.solve(S, s)))
    assert r["mahalanobis"] == pytest.approx(L / math.sqrt(w @ S @ w))
    # no other shock with the same loss is closer: random shocks rescaled to the target loss
    rng = np.random.default_rng(0)
    Si = np.linalg.inv(S)
    for _ in range(500):
        d = rng.standard_normal(4)
        t = -L / (w @ d)
        c = t * d
        if -w @ c > 0:
            assert math.sqrt(c @ Si @ c) >= r["mahalanobis"] - 1e-9


def test_reverse_stress_one_factor_hand_value_and_gaussian_plausibility():
    r = st.reverse_stress_linear([[0.04 ** 2]], [1e6], 8e4)                                                  # factor sd 4%, loss 80k on 1m: a -8% shock = 2 sd
    assert r["shock"][0] == pytest.approx(-0.08) and r["mahalanobis"] == pytest.approx(2.0) and r["plausibility_direction"] == pytest.approx(stats.norm.sf(2.0))
    assert r["plausibility_radius"] == pytest.approx(stats.chi2.sf(4.0, 1))


def test_reverse_stress_numeric_solver_agrees_with_the_closed_form():
    S, w, L = _cov(5, 2), np.array([1e6, -2e5, 5e5, 3e5, -4e5]), 6e4
    cf = st.reverse_stress_linear(S, w, L)
    nm = st.reverse_stress_linear_numeric(S, w, L)
    assert nm["numeric"]["mahalanobis"] == pytest.approx(cf["mahalanobis"], rel=1e-7)
    assert np.allclose(nm["numeric"]["shock"], cf["shock"], atol=1e-7 * np.abs(cf["shock"]).max())


def test_reverse_stress_with_a_singular_covariance_stays_in_the_range_of_the_covariance():
    S = np.array([[1e-4, 1e-4], [1e-4, 1e-4]])                                                               # perfectly correlated factors
    r = st.reverse_stress_linear(S, [1e6, 0.0], 5e4)
    assert np.allclose(r["shock"], [-0.05, -0.05]) and r["mahalanobis"] == pytest.approx(5.0)
    with pytest.raises(SystemicError, match="no variance"):
        st.reverse_stress_linear(S, [1e6, -1e6], 1e4)                                                        # exposure orthogonal to the range: no shock can lose


def test_reverse_stress_quadratic_matches_an_independent_ray_search_and_reduces_to_linear():
    S = np.array([[4e-4, 1e-4], [1e-4, 9e-4]])
    d = np.array([5e5, -2e5])
    G = np.array([[-2e7, 1e6], [1e6, -1e7]])                                                                 # concave P&L (short gamma): losses accelerate
    L = 4e4
    r = st.reverse_stress_quadratic(S, d, G, L)
    Lc = np.linalg.cholesky(S)
    best = np.inf
    for ang in np.linspace(0, 2 * np.pi, 20001):                                                             # independent global search over directions in whitened coordinates
        e = np.array([math.cos(ang), math.sin(ang)])
        g, H = Lc.T @ d, Lc.T @ G @ Lc
        a, b = 0.5 * e @ H @ e, g @ e                                                                        # pnl(t e) = b t + a t^2 = -L
        roots = np.roots([a, b, L]) if abs(a) > 1e-14 else np.array([-L / b if b != 0 else np.nan])
        pos = [x.real for x in np.atleast_1d(roots) if abs(np.imag(x)) < 1e-12 and x.real > 0]
        if pos:
            best = min(best, min(pos))
    assert r["secular"]["mahalanobis"] == pytest.approx(best, rel=2e-6)
    assert r["numeric"]["mahalanobis"] == pytest.approx(r["secular"]["mahalanobis"], rel=1e-6)
    assert r["loss_achieved"] == pytest.approx(L, rel=1e-9)
    lin = st.reverse_stress_quadratic(S, d, np.zeros((2, 2)), L)
    assert lin["secular"]["mahalanobis"] == pytest.approx(st.reverse_stress_linear(S, d, L)["mahalanobis"], rel=1e-9)
    assert r["secular"]["mahalanobis"] < lin["secular"]["mahalanobis"]                                        # short gamma makes the same loss easier to reach


def test_reverse_stress_unreachable_loss_is_refused_not_invented():
    S, d, G = np.eye(2) * 1e-4, np.array([0.0, 0.0]), np.eye(2) * 1e6                                         # long gamma, no delta: the portfolio can only gain
    with pytest.raises(SystemicError, match="no shock"):
        st.reverse_stress_quadratic(S, d, G, 100.0)


def test_reverse_stress_bounds_bind_and_cost_plausibility():
    S, w, L = np.diag([1e-4, 1e-4]), np.array([1e6, 1e6]), 3e4
    free = st.reverse_stress_linear_numeric(S, w, L)
    capped = st.reverse_stress_linear_numeric(S, w, L, bounds=[0.01, 1.0])                                    # factor 1 may fall at most 1%
    assert abs(capped["numeric"]["shock"][0]) <= 0.01 + 1e-7 and capped["numeric"]["bounds_active"] and capped["numeric"]["mahalanobis"] > free["numeric"]["mahalanobis"]
    assert -w @ capped["numeric"]["shock"] == pytest.approx(L, rel=1e-6)
    with pytest.raises(SystemicError):
        st.reverse_stress_linear_numeric(S, w, 1e9, bounds=[0.01, 0.01])                                       # no shock within the bounds loses 1e9


@pytest.mark.parametrize("loss", [0, -1, True, float("nan"), "5"])
def test_reverse_stress_refuses_a_non_positive_or_non_numeric_loss(loss):
    with pytest.raises(SystemicError):
        st.reverse_stress_linear(np.eye(2), [1, 1], loss)


# ------------------------------------------------------------------------------------------------------------------------------ correlation under stress
def test_truncated_correlation_closed_form_against_simulation():
    rho, q = 0.6, 0.05
    t = st.truncated_correlation_normal(rho, q)
    rng = np.random.default_rng(3)
    z = rng.standard_normal((6_000_000, 2))
    x, y = z[:, 0], rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1]
    sel = x <= np.quantile(x, q)
    assert t["conditional"] == pytest.approx(np.corrcoef(x[sel], y[sel])[0, 1], abs=3e-3)
    assert t["conditional"] < rho                                                                           # selection bias: a CONSTANT correlation looks lower in the tail
    assert st.truncated_correlation_normal(0.0, q)["conditional"] == pytest.approx(0.0)
    vals = [st.truncated_correlation_normal(rho, qq)["conditional"] for qq in (0.5, 0.2, 0.05, 0.01)]
    assert all(a > b for a, b in zip(vals, vals[1:]))                                                         # the deeper the tail the lower


def test_conditional_correlation_finds_no_excess_in_a_constant_correlation_world_and_a_large_one_when_planted():
    rng = np.random.default_rng(7)
    n = 60_000
    z = rng.standard_normal((n, 2))
    x, y = z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]
    r = st.conditional_correlation(x, y, 0.05)
    assert abs(r["fisher_z_excess"]) < 3.5 and r["lower_tail"] < r["unconditional"]
    # plant a crash regime: on the worst 5% of x days the correlation is 0.9 (the same marginal law for x)
    y2 = y.copy()
    lo = x <= np.quantile(x, 0.05)
    y2[lo] = 0.9 * x[lo] / x[lo].std() * 1.0 + math.sqrt(1 - 0.81) * rng.standard_normal(lo.sum())
    r2 = st.conditional_correlation(x, y2, 0.05)
    assert r2["lower_tail"] > r2["gaussian_constant_correlation_null"] + 0.2 and r2["fisher_z_excess"] > 5


def test_forbes_rigobon_adjustment_inverts_the_heteroskedasticity_bias():
    rho, delta = 0.4, 3.0                                                                                    # x variance 4 times higher in the crisis window, constant correlation 0.4
    rho_c = rho * math.sqrt(1 + delta) / math.sqrt(1 + delta * rho ** 2)                                       # the biased crisis-window correlation implied by the one-factor model
    assert st.forbes_rigobon_adjust(rho_c, 1 + delta) == pytest.approx(rho, rel=1e-12)
    rng = np.random.default_rng(5)
    x = rng.standard_normal(2_000_000) * 2.0                          # the crisis window: sd 2 against 1 in the calm window; the relationship y = rho x + eps is unchanged
    y = rho * x + math.sqrt(1 - rho ** 2) * rng.standard_normal(2_000_000)
    assert np.corrcoef(x, y)[0, 1] == pytest.approx(rho_c, abs=2e-3)
    assert st.forbes_rigobon_adjust(0.5, 1.0) == pytest.approx(0.5)


def test_copula_joint_tail_gaussian_independence_and_student_excess():
    ind = st.copula_joint_tail(0.0, 4.0, (0.05, 0.01))
    assert ind["rows"][0]["gaussian"] == pytest.approx(0.05 ** 2, rel=1e-6) and ind["rows"][1]["gaussian"] == pytest.approx(0.01 ** 2, rel=1e-5)
    r = st.copula_joint_tail(0.5, 4.0, (0.05, 0.01, 0.001))
    ratios = [x["ratio"] for x in r["rows"]]
    assert all(x > 1 for x in ratios) and ratios == sorted(ratios)                                             # the t copula's excess grows into the tail
    assert r["gaussian_lower_tail_dependence"] == 0.0 and r["student_lower_tail_dependence"] == pytest.approx(2 * stats.t.cdf(-math.sqrt(5 * 0.5 / 1.5), 5))
    # the conditional probability P(V <= q | U <= q) tends to the tail dependence coefficient (slowly)
    deep = st.copula_joint_tail(0.5, 4.0, (1e-5,))["rows"][0]["student_conditional"]
    assert deep == pytest.approx(r["student_lower_tail_dependence"], rel=0.25)
    with pytest.raises(SystemicError):
        st.copula_joint_tail(1.0, 4.0)


def test_regime_mixture_correlation_exceeds_the_average_and_matches_total_covariance_by_simulation():
    calm = np.array([[1e-4, 0.2e-4], [0.2e-4, 1e-4]])
    crisis = np.array([[9e-4, 6.3e-4], [6.3e-4, 9e-4]])                                                      # three times the volatility and correlation 0.7
    r = st.regime_mixture_correlation([0.8, 0.2], [calm, crisis])
    avg = 0.8 * 0.2 + 0.2 * 0.7
    assert r["average_corr"][0, 1] == pytest.approx(avg) and r["mixture_corr"][0, 1] > avg
    rng = np.random.default_rng(1)
    k = rng.random(2_000_000) < 0.2
    z = rng.standard_normal((2_000_000, 2))
    x = np.where(k[:, None], z @ np.linalg.cholesky(crisis).T, z @ np.linalg.cholesky(calm).T)
    assert np.corrcoef(x.T)[0, 1] == pytest.approx(r["mixture_corr"][0, 1], abs=2e-3)
    assert np.linalg.eigvalsh(r["mixture_cov"]).min() > 0
    with pytest.raises(SystemicError):
        st.regime_mixture_correlation([0.5, 0.6], [calm, crisis])


def test_conditional_correlation_refuses_degenerate_input():
    with pytest.raises(SystemicError):
        st.conditional_correlation(np.zeros(200), np.random.default_rng(0).standard_normal(200))
    with pytest.raises(SystemicError):
        st.conditional_correlation(np.arange(50.0), np.arange(50.0))
