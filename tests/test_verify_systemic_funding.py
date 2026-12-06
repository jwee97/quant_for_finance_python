"""Independent verification of MASTER_SPEC S12.0.04/07/08/09 (funding liquidity, forced liquidation, collateral constraints, cash-flow stress). The margin-call price is checked against the EVENT ENGINE's own behaviour (first close
below P*, forced sale on that close, account back above maintenance), the forced-liquidation algebra against an explicit simulation of the sale, the waterfall against first-principles single-asset solutions and its identities."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from src.cashflow.redemption import redemption_cost
from src.execution_sim import scenarios as sc
from src.systemic import funding as fd

ETA, BETA = 0.142, 0.6


# ------------------------------------------------------------------------------------------------------------------------------------ margin call vs the event engine
@pytest.mark.parametrize("leverage,maintenance,drift", [(1.9, 0.25, -0.02), (1.5, 0.30, -0.015), (1.8, 0.20, -0.03), (1.2, 0.25, -0.05), (1.95, 0.40, -0.01)])
def test_margin_call_price_is_where_the_event_engine_makes_its_first_call(leverage, maintenance, drift):
    cap = 1_000_000.0
    eng = sc.margin_liquidation(leverage=leverage, drift=drift, days=40, maintenance=maintenance, capital=cap)
    units = leverage * cap / 100.0
    fill = 100.0 * math.exp(drift)                        # the engine buys at the next close
    mine = fd.margin_call_price(units, units * fill - cap, maintenance)
    assert mine == pytest.approx(eng["p_star"], rel=1e-9)
    # behavioural check: the engine's first margin call is on the first close below my P*, computed here from the price path, and all its own checks pass
    path = np.array(eng["series"]["price"])
    below = np.where(path < mine)[0]
    assert eng["ok"] and all(c["ok"] for c in eng["checks"])
    assert (eng["margin_calls"] > 0) == (len(below) > 0)
    if len(below):
        first = pd.bdate_range("2024-01-02", periods=40)[below[0]].date()
        assert eng["first_call"] == str(first)


def test_margin_call_price_formula_boundaries():
    assert fd.margin_call_price(10, 0, 0.3) == 0.0
    assert fd.margin_call_price(10, 700, 0.3) == pytest.approx(100.0)
    for bad in (dict(units=0, debt=1, haircut=0.2), dict(units=-1, debt=1, haircut=0.2), dict(units=1, debt=-1, haircut=0.2), dict(units=1, debt=1, haircut=1.0), dict(units=1, debt=1, haircut=-0.1), dict(units=True, debt=1, haircut=0.2),
                dict(units=float("nan"), debt=1, haircut=0.2)):
        with pytest.raises(fd.SystemicError):
            fd.margin_call_price(**bad)


def test_collateral_state_uniform_fall_to_call_is_exact():
    v, h, debt = np.array([100.0, 50.0]), np.array([0.2, 0.3]), 90.0
    s = fd.collateral_state(v, h, debt)
    cap = 0.8 * 100 + 0.7 * 50
    assert s["lending_value"] == pytest.approx(cap) and s["excess"] == pytest.approx(cap - debt) and not s["in_breach"]
    x = s["uniform_fall_to_call"]
    assert x == pytest.approx(1 - debt / cap)
    assert (1 - x) * cap == pytest.approx(debt)                    # after a uniform fall of x the constraint holds with equality
    assert s["loan_to_value"] == pytest.approx(90 / 150)
    # a single-asset per-asset fall: asset j alone falling by f makes excess zero at f = excess / ((1-h_j) v_j)
    for j in range(2):
        f = s["per_asset_call_fall"][j]
        assert f == pytest.approx(min((cap - debt) / ((1 - h[j]) * v[j]), 1.0))
    br = fd.collateral_state(v, h, 500.0)
    assert br["in_breach"] and br["uniform_fall_to_call"] is None


# ------------------------------------------------------------------------------------------------------------------------------------ forced liquidation
@pytest.mark.parametrize("V,D,h,pen", [(100, 90, 0.2, 0.05), (100, 85, 0.3, 0.1), (200, 175, 0.15, 0.02), (100, 95, 0.1, 0.0)])
def test_forced_liquidation_restores_the_constraint_exactly_by_explicit_sale(V, D, h, pen):
    r = fd.forced_liquidation(V, D, h, pen)
    assert r["in_breach"] and r["feasible"]
    s = r["sale"]
    debt_after = D - s * (1 - pen)                 # proceeds repay debt after the price concession
    value_after = V - s
    assert (1 - h) * value_after == pytest.approx(debt_after, rel=1e-12)       # constraint holds with equality
    assert debt_after == pytest.approx(r["debt_after"]) and value_after == pytest.approx(r["value_after"])
    # the minimal sale: selling less leaves a breach
    s2 = 0.99 * s
    assert (1 - h) * (V - s2) < D - s2 * (1 - pen)
    # independent root-finding of the same equation
    root = optimize.brentq(lambda x: (1 - h) * (V - x) - (D - x * (1 - pen)), 0, V)
    assert s == pytest.approx(root, rel=1e-10)


def test_forced_liquidation_infeasible_and_no_breach_cases():
    assert fd.forced_liquidation(100, 70, 0.2, 0.05)["sale"] == 0.0                              # (1-h) V = 80 >= 70
    r = fd.forced_liquidation(100, 97, 0.05, 0.1)                                               # penalty above haircut: each sale widens the shortfall
    assert not r["feasible"] and r["lender_loss"] == pytest.approx(97 - 100 * 0.9)
    # explicit check that a sale with pen >= h indeed worsens the shortfall
    s = 10.0
    assert ((97 - s * 0.9) - 0.95 * (100 - s)) > (97 - 0.95 * 100)
    r2 = fd.forced_liquidation(100, 120, 0.2, 0.05)                                             # even selling everything cannot cover the debt
    assert not r2["feasible"] and r2["sale"] == 100 and r2["lender_loss"] == pytest.approx(120 - 95)


# ------------------------------------------------------------------------------------------------------------------------------------ cash-flow waterfall
def test_waterfall_identities_on_random_funds_and_policies():
    rng = np.random.default_rng(4)
    for k in range(30):
        n = int(rng.integers(1, 6))
        v = rng.uniform(1e5, 5e6, n)
        adv = rng.uniform(1e5, 5e7, n)
        sig = rng.uniform(0.005, 0.04, n)
        dem = rng.uniform(0, 0.4 * v.sum(), int(rng.integers(1, 8)))
        policy = ["pro_rata", "liquid_first"][k % 2]
        r = fd.cashflow_waterfall(v, adv, sig, dem, cash=float(rng.uniform(0, 5e5)), participation=float(rng.uniform(0.02, 0.5)), policy=policy, adv_haircut=float(rng.uniform(0, 0.8)))
        ident = r["identities"]
        assert max(ident.values()) < 1e-6 * v.sum()
        rows = r["days"]
        assert all(x["paid"] <= x["demand"] + 1e-6 and x["shortfall"] >= -1e-6 for x in rows)
        assert r["total_shortfall"] == pytest.approx(sum(x["shortfall"] for x in rows))
        assert all(rows[i]["assets_end"] <= (rows[i - 1]["assets_end"] if i else v.sum()) + 1e-9 for i in range(len(rows)))
        # gross sales never exceed the daily capacity
        cap = 1.0 * np.sum(np.minimum(v, 0.5 * adv))
        assert all(x["sold_gross"] <= float(np.sum(np.minimum(v, np.array(adv) * 0.5))) + 1e-6 for x in rows)


def test_waterfall_single_asset_first_principles():
    X, adv, sig, spread, p = 1e6, 4e6, 0.02, 0.0004, 0.25
    need = 1.5e5
    # cash covers everything: no sale, no cost
    r0 = fd.cashflow_waterfall([X], [adv], [sig], [need], cash=2e5, participation=p, spread=spread)
    assert r0["total_cost"] == 0.0 and r0["survived"] and r0["days"][0]["sold_gross"] == 0.0 and r0["days"][0]["cash_end"] == pytest.approx(5e4)
    # no cash: gross sale g with g (1 - spread/2 - eta sig (g/adv)^beta) = need
    g = optimize.brentq(lambda g: g * (1 - spread / 2 - ETA * sig * (g / adv) ** BETA) - need, 0, X)
    r = fd.cashflow_waterfall([X], [adv], [sig], [need], cash=0.0, participation=p, spread=spread)
    row = r["days"][0]
    assert row["sold_gross"] == pytest.approx(g, rel=1e-9) and row["paid"] == pytest.approx(need, rel=1e-9) and row["shortfall"] == pytest.approx(0, abs=1e-6)
    assert row["sale_cost"] == pytest.approx(g * (spread / 2 + ETA * sig * (g / adv) ** BETA), rel=1e-9)
    # demand beyond the daily capacity: capped at participation x ADV with a shortfall
    big = fd.cashflow_waterfall([X], [adv * 0.5], [sig], [9e5], cash=0.0, participation=p, spread=spread)
    cap = min(X, p * adv * 0.5)
    assert big["days"][0]["sold_gross"] == pytest.approx(cap) and big["days"][0]["shortfall"] > 0 and not big["survived"] and big["first_shortfall_day"] == 1
    # stressed volume halves the capacity
    st = fd.cashflow_waterfall([X], [adv], [sig], [9e5], cash=0.0, participation=p, spread=spread, adv_haircut=0.5)
    assert st["days"][0]["sold_gross"] == pytest.approx(p * adv * 0.5) and st["days"][0]["shortfall"] > 0


def test_waterfall_liquid_first_sells_the_most_liquid_position_first_and_costs_less_than_pro_rata_here():
    v, adv, sig = [1e6, 1e6], [1e6, 1e8], [0.03, 0.01]
    lf = fd.cashflow_waterfall(v, adv, sig, [3e5], participation=0.5, policy="liquid_first", spread=0.0)
    # the whole 3e5 net comes from the liquid asset (capacity 1e6): cost = g eta sig2 (g/adv2)^beta
    g = optimize.brentq(lambda g: g * (1 - ETA * 0.01 * (g / 1e8) ** BETA) - 3e5, 0, 1e6)
    assert lf["days"][0]["sold_gross"] == pytest.approx(g, rel=1e-9)
    assert lf["total_cost"] == pytest.approx(g * ETA * 0.01 * (g / 1e8) ** BETA, rel=1e-9)


@pytest.mark.xfail(strict=True, reason="DEFECT (labelling): cashflow_waterfall policy 'pro_rata' sells a common fraction of each position's DAILY CAPACITY min(held, participation x ADV), not of its value: two equal positions with 1:100 ADV are sold 1:2 (cost 85.0 vs 145.2 for value-proportional); the platform's own pro_rata policy and the docs' wording mean proportional to holdings")
def test_pro_rata_policy_sells_in_proportion_to_position_value_when_no_capacity_binds():
    """The platform's own 'pro_rata' policy (src/cashflow) sells in proportion to holdings. Two equal-value positions, ample capacity: equal dollars from each."""
    v, adv, sig = np.array([1e6, 1e6]), np.array([1e6, 1e8]), np.array([0.02, 0.02])
    need = 3e5
    # expected total cost of selling `need/2` gross-up from each asset (value-proportional), computed from first principles
    def cost_of(sales):
        return float(sum(s * (0.0 + ETA * sg * (s / a) ** BETA) for s, a, sg in zip(sales, adv, sig)))
    g = optimize.brentq(lambda f: sum(f * (1 - ETA * sg * (f / a) ** BETA) for a, sg in zip(adv, sig)) - need, 0, 1e6)    # same gross f from each: net proceeds = need
    r = fd.cashflow_waterfall(v, adv, sig, [need], participation=0.5, policy="pro_rata", spread=0.0)
    assert r["total_cost"] == pytest.approx(cost_of([g, g]), rel=1e-6)


def test_pro_rata_matches_the_platform_redemption_pro_rata_for_the_same_fund():
    w = pd.Series([0.5, 0.5], index=["A", "B"])
    out = redemption_cost(w, 2e6, 0.1, pd.Series([1e6, 1e8], index=["A", "B"]), pd.Series([0.02, 0.02], index=["A", "B"]), policy="pro_rata", participation=0.5, spread=0.0)
    assert out["sales"]["value"].tolist() == pytest.approx([1e5, 1e5])
    r = fd.redemption_event([0.5, 0.5], 2e6, 0.1, [1e6, 1e8], [0.02, 0.02], "pro_rata", 0.0, 0.5, 0.0)
    assert r["raised"] == pytest.approx(out["raised"]) and r["cost_dollars"] == pytest.approx(out["cost_dollars"]) and r["days"] == pytest.approx(out["days"])


@pytest.mark.parametrize("call", [lambda: fd.cashflow_waterfall([1e6], [1e6], [0.01], [-1.0]), lambda: fd.cashflow_waterfall([-1e6], [1e6], [0.01], [1.0]), lambda: fd.cashflow_waterfall([1e6], [0.0], [0.01], [1.0]),
                                  lambda: fd.cashflow_waterfall([1e6], [1e6], [0.01], [1.0], policy="x"), lambda: fd.cashflow_waterfall([1e6], [1e6], [0.01], [1.0], participation=2.0),
                                  lambda: fd.cashflow_waterfall([1e6], [1e6], [0.01], [float("nan")]), lambda: fd.cashflow_waterfall([1e6], [1e6], [0.01], [1.0], adv_haircut=0.99),
                                  lambda: fd.cashflow_waterfall([1e6] * 201, [1e6] * 201, [0.01] * 201, [1.0]), lambda: fd.cashflow_waterfall([1e6], [1e6], [0.01], [1.0] * 501),
                                  lambda: fd.forced_liquidation(-1, 1, 0.2, 0.1), lambda: fd.forced_liquidation(1, 1, 0.2, 1.5), lambda: fd.collateral_state([1.0], [1.0], 1.0), lambda: fd.collateral_state([1.0, 2.0], [0.1], 1.0),
                                  lambda: fd.redemption_event([0.6, 0.6], 1e6, 0.1, [1e6, 1e6], [0.01, 0.01])])
def test_funding_inputs_are_refused(call):
    with pytest.raises(fd.SystemicError):
        call()
