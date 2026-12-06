"""Independent verification of MASTER_SPEC S12.0.05, S12.0.16, S12.0.20 (market liquidity, liquidity-adjusted VaR / ES, liquidation horizon). References are recomputed here: the horizon by bisection on F(t) = sum_i min(x_i, r_i t)
(written independently), LVaR from the Bangia et al. formula on a Monte Carlo of correlated spreads, the endogenous cost from first principles (slices, power-law impact) and the timing risk from the Almgren-Chriss variance."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.algo.liquidation import liquidation_horizon, liquidation_profile
from src.systemic import liquidity as lq


def F(t, x, r):
    return float(np.minimum(x, r * t).sum())


def bisect_horizon(x, r, share):
    target = share * x.sum()
    if np.minimum(x, np.where(r > 0, np.inf, 0.0)).sum() < target * (1 - 1e-12):
        return math.inf
    hi = 1.0
    while F(hi, x, r) < target * (1 - 1e-13):
        hi *= 2
        if hi > 1e18:
            return math.inf
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F(mid, x, r) < target:
            lo = mid
        else:
            hi = mid
    return hi


@pytest.mark.parametrize("seed", range(40))
def test_horizon_exact_equals_bisection_on_the_cumulative_sales_function(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 12))
    x = rng.uniform(1e4, 5e6, n) * (rng.random(n) < 0.85)
    if x.sum() == 0:
        x[0] = 1e5
    adv = rng.uniform(1e5, 5e7, n) * (rng.random(n) < 0.9)
    p = float(rng.uniform(0.02, 0.5))
    shares = (0.25, 0.5, 0.9, 0.99, 1.0)
    out = lq.horizon_exact(x * rng.choice([-1, 1], n), adv, p, shares)
    for s in shares:
        ref = bisect_horizon(x, p * adv, s)
        if math.isinf(ref):
            assert math.isinf(out[s])
        else:
            assert out[s] == pytest.approx(ref, rel=1e-9), (seed, s)


def test_platform_liquidation_horizon_agrees_with_the_exact_inverse_and_the_documented_gap_in_participation_validation():
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(100):
        n = int(rng.integers(2, 10))
        x = rng.uniform(1e4, 5e6, n)
        adv = rng.uniform(1e5, 5e7, n)
        shares = (0.5, 0.9, 0.99)
        old = liquidation_horizon(pd.Series(x), pd.Series(adv), participation=0.1, shares=shares)
        new = lq.horizon_exact(x, adv, 0.1, shares)
        worst = max(worst, max(abs(old[s] - new[s]) / new[s] for s in shares))
    assert worst < 1e-9
    # documented gap in the existing function: 500% participation is accepted; the new functions refuse it
    liquidation_horizon(pd.Series([1e6]), pd.Series([1e6]), participation=5.0, shares=(0.5,))
    with pytest.raises(lq.SystemicError):
        lq.horizon_exact([1e6], [1e6], 5.0)


def test_horizon_edge_cases():
    assert lq.horizon_exact([0.0, 0.0], [1e6, 1e6], 0.1) == {0.5: 0.0, 0.9: 0.0, 0.99: 0.0, 1.0: 0.0}
    out = lq.horizon_exact([1e6, 1e6], [1e7, 0.0], 0.1, (0.4, 0.5, 0.6, 1.0))                  # half the book has no volume
    assert out[0.4] == pytest.approx(0.4 * 2e6 / 1e6) and out[0.5] == pytest.approx(1.0) and math.isinf(out[0.6]) and math.isinf(out[1.0])
    # one position: x / (p adv)
    assert lq.horizon_exact([-3e6], [2e7], 0.1)[1.0] == pytest.approx(1.5)
    with pytest.raises(lq.SystemicError):
        lq.horizon_exact([1e6], [1e6], 0.1, (1.2,))
    with pytest.raises(lq.SystemicError):
        lq.horizon_exact([float("nan")], [1e6], 0.1)
    with pytest.raises(lq.SystemicError):
        lq.horizon_exact([1e6], [-1.0], 0.1)


def test_horizon_with_limits_budget_haircut_and_per_position_limits():
    x = [2e6, 1e6, 5e5]
    adv = [2e7, 1e7, 5e6]
    sig = [0.02, 0.01, 0.03]
    eta, beta, spread = 0.142, 0.6, 0.0004
    base = lq.horizon_with_limits(x, adv, 0.1, (0.5, 1.0))
    assert base["horizon_days"][1.0] == pytest.approx(1.0)                                  # each position is x/(0.1 adv) = 1 day
    hair = lq.horizon_with_limits(x, adv, 0.1, (1.0,), adv_haircut=0.5)
    assert hair["horizon_days"][1.0] == pytest.approx(2.0)
    lim = lq.horizon_with_limits(x, adv, [0.1, 0.05, 0.2], (1.0,))
    assert lim["horizon_days"][1.0] == pytest.approx(max(2e6 / (0.1 * 2e7), 1e6 / (0.05 * 1e7), 5e5 / (0.2 * 5e6)))
    # impact budget: participation p with spread/2 + eta sigma p^beta == budget exactly
    budget_bps = 10.0
    out = lq.horizon_with_limits(x, adv, 0.5, (1.0,), cost_budget_bps=budget_bps, sigma_daily=sig, spread=spread, eta=eta, beta=beta)
    for row, s_ in zip(out["positions"], sig):
        p = row["participation_used"]
        assert row["binding"] == "impact_budget"
        assert spread / 2 + eta * s_ * p ** beta == pytest.approx(budget_bps * 1e-4, rel=1e-12)
        # platform's per-slice cost (spread/2 + temporary) at that rate equals the budget: cross-check with the platform cost model on a position of exactly one day
        prof = liquidation_profile(pd.Series([row["value"]]), pd.Series([row["value"] / p]), pd.Series([s_]), spread=spread, participation=p, eta=eta, beta=beta, gamma=0.0)
        assert prof["spread_bps"].iloc[0] + prof["temporary_bps"].iloc[0] == pytest.approx(budget_bps, rel=1e-9)
    # a budget at or below the half spread cannot be met
    no = lq.horizon_with_limits(x, adv, 0.5, (0.5, 1.0), cost_budget_bps=1.0, sigma_daily=sig, spread=spread)
    assert all(r["binding"] == "unsellable_within_budget" for r in no["positions"]) and math.isinf(no["horizon_days"][1.0]) and no["never_liquidated_value"] == pytest.approx(3.5e6)
    with pytest.raises(lq.SystemicError):
        lq.horizon_with_limits(x, adv, 0.5, cost_budget_bps=10.0)                           # a budget needs sigma_daily


# ------------------------------------------------------------------------------------------------------------------------------------ exogenous LVaR / LES
def test_lvar_exogenous_matches_the_formula_and_a_spread_monte_carlo():
    V = np.array([1e6, 2e6, -5e5])
    cov = np.array([[1, 0.3, 0.2], [0.3, 4, 0.1], [0.2, 0.1, 2.25]]) * 1e-4
    mu, sd = np.array([0.001, 0.002, 0.0015]), np.array([0.0005, 0.001, 0.0007])
    alpha = 0.99
    z = stats.norm.ppf(alpha)
    out = lq.lvar_exogenous(V, cov, mu, sd, alpha, 1)
    var = z * math.sqrt(V @ cov @ V)
    assert out["var"] == pytest.approx(var) and out["es"] == pytest.approx(math.sqrt(V @ cov @ V) * stats.norm.pdf(z) / (1 - alpha))
    col = float((np.abs(V) / 2 * (mu + z * sd)).sum())              # Bangia: spreads perfectly correlated -> additive
    assert out["cost"] == pytest.approx(col) and out["lvar"] == pytest.approx(var + col)
    # horizon scaling: sqrt(T) on the return risk only
    out5 = lq.lvar_exogenous(V, cov, mu, sd, alpha, 5)
    assert out5["var"] == pytest.approx(math.sqrt(5) * var) and out5["cost"] == pytest.approx(col)
    # spread_correlation < 1: dispersion of the sum of spread costs, checked by Monte Carlo on correlated normal spreads
    rho = 0.3
    out_r = lq.lvar_exogenous(V, cov, mu, sd, alpha, 1, spread_correlation=rho)
    C = rho * np.ones((3, 3)) + (1 - rho) * np.eye(3)
    rng = np.random.default_rng(0)
    sp = mu + sd * (rng.standard_normal((2_000_000, 3)) @ np.linalg.cholesky(C).T)
    cost = (np.abs(V) / 2 * sp).sum(axis=1)
    assert out_r["cost"] == pytest.approx(np.quantile(cost, alpha), rel=2e-3)
    assert out_r["cost"] < out["cost"]
    # the ES of the spread cost: mean of the worst (1-alpha) share
    q = np.quantile(cost, alpha)
    assert out_r["cost_es"] == pytest.approx(cost[cost >= q].mean(), rel=3e-3)
    # LES is the sum of two tail expectations: an upper bound on the ES of the sum (checked by simulation of independent return and spread)
    r = rng.multivariate_normal([0, 0, 0], cov, 2_000_000)
    loss = -(r @ V) + cost
    qq = np.quantile(loss, alpha)
    assert loss[loss >= qq].mean() <= out_r["les_upper_bound"] * 1.002


def test_lvar_exogenous_validation():
    V, cov = [1e6, 1e6], np.eye(2) * 1e-4
    for kw in (dict(alpha=0.4), dict(alpha=True), dict(horizon=0), dict(horizon=2.5), dict(horizon=True), dict(spread_correlation=1.5), dict(spread_quantile=-1.0), dict(spread_quantile=float("nan"))):
        with pytest.raises(lq.SystemicError):
            lq.lvar_exogenous(V, cov, 0.001, 0.0005, **kw)
    with pytest.raises(lq.SystemicError):
        lq.lvar_exogenous(V, [[1, 2], [2, 1.0]], 0.001, 0.0005)                      # not PSD
    with pytest.raises(lq.SystemicError):
        lq.lvar_exogenous(V, cov, -0.1, 0.0005)
    with pytest.raises(lq.SystemicError):
        lq.lvar_exogenous([1e6, float("inf")], cov, 0.001, 0.0005)


# ------------------------------------------------------------------------------------------------------------------------------------ endogenous LVaR
def test_lvar_endogenous_single_asset_cost_and_almgren_chriss_timing_risk_from_first_principles():
    X, adv, sig, p = 3.5e6, 1e7, 0.02, 0.1
    spread, eta, beta, gamma = 0.0004, 0.142, 0.6, 0.30
    out = lq.lvar_endogenous([X], [[sig ** 2]], [adv], None, 0.99, p, spread, eta, beta, gamma)
    per = p * adv
    slices = np.array([per, per, per, X - 3 * per])                          # 3.5m at 1m a day: three full days and half a day
    assert out["days"] == 4
    temp = float((slices * eta * sig * (slices / adv) ** beta).sum())
    cost = X * spread / 2 + temp + 0.5 * gamma * sig * X * X / adv
    assert out["cost"] == pytest.approx(cost, rel=1e-12)
    held = X - np.cumsum(slices)                                              # still held at the end of each day: 2.5, 1.5, 0.5, 0 (millions)
    risk_sd = sig * math.sqrt(float((held ** 2).sum()))                         # Almgren-Chriss: sigma^2 sum x_k^2
    assert out["timing_risk_sd"] == pytest.approx(risk_sd, rel=1e-12)
    assert out["timing_risk_quantile"] == pytest.approx(stats.norm.ppf(0.99) * risk_sd, rel=1e-12)
    assert out["lvar_endogenous"] == pytest.approx(cost + stats.norm.ppf(0.99) * risk_sd, rel=1e-12)
    # a volume haircut halves ADV: more days, more cost, more risk
    hair = lq.lvar_endogenous([X], [[sig ** 2]], [adv], None, 0.99, p, spread, eta, beta, gamma, adv_haircut=0.5)
    assert hair["days"] == 7 and hair["cost"] > out["cost"] and hair["timing_risk_sd"] > out["timing_risk_sd"]
    # vol_multiplier scales the risk linearly and the impact coefficient's sigma
    vm = lq.lvar_endogenous([X], [[sig ** 2]], [adv], None, 0.99, p, spread, eta, beta, gamma, vol_multiplier=2.0)
    assert vm["timing_risk_sd"] == pytest.approx(2 * out["timing_risk_sd"], rel=1e-12)


def test_lvar_endogenous_multi_asset_timing_risk_uses_the_full_covariance_with_signed_positions_ignored():
    X = np.array([2e6, -1e6])
    adv = np.array([2e7, 1e7])
    cov = np.array([[4e-4, 1.5e-4], [1.5e-4, 1e-4]])
    out = lq.lvar_endogenous(X, cov, adv, None, 0.99, 0.1)
    sched = lq.liquidation_schedule(X, adv, [0.1, 0.1])
    assert sched.shape == (1, 2) and np.allclose(sched, 0.0)                    # each position sells in one day
    assert out["days"] == 1 and out["timing_risk_sd"] == 0.0
    out2 = lq.lvar_endogenous(X * 3, cov, adv, None, 0.99, 0.1)                     # 3 days for each: held (2,1,0)/3 shares
    held = np.array([[4e6, 2e6], [2e6, 1e6], [0.0, 0.0]])
    assert np.allclose(lq.liquidation_schedule(X * 3, adv, [0.1, 0.1]), held)
    h = np.array([[4e6, 2e6], [2e6, 1e6]])
    sd = math.sqrt(float(sum(r @ cov @ r for r in h)))
    assert out2["timing_risk_sd"] == pytest.approx(sd, rel=1e-12)


def test_liquidation_schedule_caps_and_refusals_before_allocating():
    with pytest.raises(lq.SystemicError):
        lq.liquidation_schedule([1e12], [1e3], [0.01])                          # 1e14 days
    with pytest.raises(lq.SystemicError):
        lq.liquidation_schedule([1e6], [0.0], [0.1])                            # no volume
    with pytest.raises(lq.SystemicError):
        lq.liquidation_schedule([1e6], [1e6], [1.5])
    with pytest.raises(lq.SystemicError):
        lq.lvar_endogenous([1e6], [[1e-4]], [1e6], None, 0.99, 0.1, adv_haircut=0.99)
    with pytest.raises(lq.SystemicError):
        lq.lvar_endogenous([1e6], [[1e-4]], [1e6], None, 0.99, 0.1, vol_multiplier=100)
    # a book that takes exactly MAX_DAYS days is allowed, one more is refused
    sched = lq.liquidation_schedule([lq.MAX_DAYS * 1e5], [1e6], [0.1])
    assert sched.shape[0] == lq.MAX_DAYS
    with pytest.raises(lq.SystemicError):
        lq.liquidation_schedule([(lq.MAX_DAYS + 1) * 1e5], [1e6], [0.1])
