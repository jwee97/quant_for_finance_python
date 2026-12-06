"""Collateral constraints, forced liquidation, funding vs market liquidity, cash-flow waterfall (src/systemic/funding.py) and interbank clearing / Furfine / DebtRank (src/systemic/clearing.py)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.cashflow.redemption import redemption_cost
from src.systemic import clearing as cl
from src.systemic import firesale as fs
from src.systemic import funding as fd
from src.systemic import scenario as sc
from src.systemic.measures import SystemicError


# ------------------------------------------------------------------------------------------------------------------------------ collateral and forced liquidation
def test_margin_call_price_closed_form_and_the_event_engine_agree():
    assert fd.margin_call_price(10, 500, 0.25) == pytest.approx(500 / (0.75 * 10))
    for lev, mnt, drift in ((1.9, 0.25, -0.02), (1.5, 0.30, -0.03), (1.8, 0.20, -0.025)):
        x = sc.engine_crosscheck(lev, mnt, drift)
        assert x["abs_difference"] < 1e-9 and x["engine_checks_ok"] and x["engine_margin_calls"] >= 1, x           # the platform's event engine calls margin exactly at the closed-form price


def test_collateral_state_excess_ltv_and_the_uniform_fall_that_triggers_a_call():
    s = fd.collateral_state([100.0, 50.0], [0.2, 0.3], 90.0)
    assert s["lending_value"] == pytest.approx(80 + 35) and s["excess"] == pytest.approx(25.0) and not s["in_breach"] and s["loan_to_value"] == pytest.approx(0.6)
    x = s["uniform_fall_to_call"]
    assert x == pytest.approx(1 - 90 / 115)
    after = fd.collateral_state([100.0 * (1 - x), 50.0 * (1 - x)], [0.2, 0.3], 90.0)
    assert after["excess"] == pytest.approx(0.0, abs=1e-12)                                                      # at the trigger the constraint holds with equality
    assert fd.collateral_state([100.0], [0.2], 90.0)["in_breach"] and fd.collateral_state([100.0], [0.2], 90.0)["uniform_fall_to_call"] is None


def test_forced_liquidation_restores_the_constraint_exactly_and_the_infeasible_regimes():
    V, D, h, pen = 100.0, 90.0, 0.2, 0.05
    r = fd.forced_liquidation(V, D, h, pen)
    assert r["in_breach"] and r["feasible"] and r["sale"] == pytest.approx((90 - 80) / (0.2 - 0.05))
    after = fd.collateral_state([r["value_after"]], [h], r["debt_after"])
    assert after["excess"] == pytest.approx(0.0, abs=1e-9)                                                     # lending value equals debt after the sale
    assert fd.forced_liquidation(100, 70, 0.2, 0.05)["sale"] == 0.0                                            # no breach, no sale
    spiral = fd.forced_liquidation(100, 96, 0.05, 0.10)                                                         # penalty above haircut: each sale widens the shortfall
    assert not spiral["feasible"] and math.isnan(spiral["sale"]) and spiral["lender_loss"] == pytest.approx(96 - 100 * 0.9)
    wipe = fd.forced_liquidation(100, 120, 0.2, 0.05)                                                           # even selling everything cannot restore it
    assert not wipe["feasible"] and wipe["sale"] == 100 and wipe["lender_loss"] == pytest.approx(120 - 95)


@pytest.mark.parametrize("args", [(0, 1, 0.2), (1, -1, 0.2), (1, 1, 1.0), (True, 1, 0.2), (1, 1, float("nan"))])
def test_collateral_inputs_are_validated(args):
    with pytest.raises(SystemicError):
        fd.margin_call_price(*args)


# ------------------------------------------------------------------------------------------------------------------------------ funding vs market liquidity
def test_funding_vs_market_baseline_is_the_closed_form_and_a_funding_shock_forces_sales_without_a_price_move():
    r = fd.funding_vs_market(10, 100.0, 0.25, 6000.0, -0.03, margin_increase=0.03, depth_factor=0.7)
    cf = fs.mean_field_price(10, 100.0, 0.25, 6000.0, -0.03)
    assert r["drop_baseline"] == pytest.approx(1 - cf["price"], rel=1e-9) and r["B_baseline"] == pytest.approx(cf["B"])
    assert r["drop_funding_only_no_price_shock"] > 0 and r["drop_market_only_no_price_shock"] == pytest.approx(0.0, abs=1e-12)    # a margin rise alone moves the price, a thinner market alone does not
    assert r["drop_funding_shock"] > r["drop_baseline"] and r["drop_market_shock"] > r["drop_baseline"] and r["drop_both"] > max(r["drop_funding_shock"], r["drop_market_shock"])
    assert r["interaction"] > 0                                                                                  # the two channels reinforce each other (more than additive)
    assert r["elasticity_B_wrt_depth"] == -1.0 and r["elasticity_B_wrt_margin"] == pytest.approx(-1 / 0.75)
    with pytest.raises(SystemicError):
        fd.funding_vs_market(10, 100.0, 0.25, 4000.0, -0.05, margin_increase=0.8)


def test_the_margin_elasticity_of_B_is_correct_by_finite_difference():
    B = lambda m: 10 * 100.0 * (1 / m - 1) / 4000.0
    eps = 1e-6
    assert (math.log(B(0.25 + eps)) - math.log(B(0.25 - eps))) / (math.log(0.25 + eps) - math.log(0.25 - eps)) == pytest.approx(-1 / 0.75, rel=1e-5)


# ------------------------------------------------------------------------------------------------------------------------------ cash-flow stress
def _random_fund(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    return rng.lognormal(14, 0.8, n), rng.lognormal(14, 0.8, n), rng.uniform(0.005, 0.03, n), rng.uniform(0.0, 0.15, int(rng.integers(1, 12))) * 3e6, float(rng.uniform(0, 5e5))


@pytest.mark.parametrize("seed", range(12))
def test_cashflow_waterfall_identities_hold_for_random_funds(seed):
    v, adv, sig, dem, cash = _random_fund(seed)
    for policy in ("pro_rata", "liquid_first"):
        r = fd.cashflow_waterfall(v, adv, sig, dem, cash, 0.1, policy, adv_haircut=0.3)
        ids = r["identities"]
        assert max(ids.values()) < 1e-6 * max(1.0, v.sum()), (policy, ids)                                       # demand = paid + shortfall; cash balance; assets conserved
        assert all(d["shortfall"] >= -1e-9 and d["cash_end"] >= -1e-9 and d["assets_end"] >= -1e-9 for d in r["days"])
        assert all(d["sold_gross"] <= 0.1 * 0.7 * adv.sum() + 1e-6 for d in r["days"])                           # the daily participation cap is never exceeded


def test_cashflow_waterfall_hand_example_cash_first_then_costly_sales_and_a_shortfall_when_volume_is_scarce():
    r = fd.cashflow_waterfall([1e6], [1e6], [0.0], [150_000, 150_000], cash=100_000, participation=0.1, spread=0.0)       # no costs: net proceeds equal the gross
    d = r["days"]
    assert d[0]["from_cash"] == 100_000 and d[0]["sold_gross"] == pytest.approx(50_000) and d[0]["shortfall"] == 0
    assert d[1]["sold_gross"] == pytest.approx(100_000) and d[1]["shortfall"] == pytest.approx(50_000)                 # the cap is 10% of 1m a day
    assert not r["survived"] and r["first_shortfall_day"] == 2 and r["total_shortfall"] == pytest.approx(50_000)
    stressed = fd.cashflow_waterfall([1e6], [1e6], [0.0], [150_000, 150_000], cash=100_000, participation=0.1, spread=0.0, adv_haircut=0.5)
    assert stressed["total_shortfall"] > r["total_shortfall"]                                                       # less volume, a larger shortfall


def test_sale_cost_uses_the_platform_temporary_impact_formula():
    v, adv, sig = 1e7, 1e6, 0.02
    r = fd.cashflow_waterfall([v], [adv], [sig], [100_000], cash=0.0, participation=0.5, spread=0.0004)
    d = r["days"][0]
    q = d["sold_gross"]
    assert d["sale_cost"] == pytest.approx(q * (0.0002 + 0.142 * sig * (q / adv) ** 0.6), rel=1e-9) and d["proceeds"] == pytest.approx(100_000, rel=1e-9)


def test_redemption_event_reuses_the_platform_cost_model_exactly():
    w, adv, sig = [0.5, 0.3, 0.2], [2e6, 1e6, 5e5], [0.01, 0.02, 0.03]
    mine = fd.redemption_event(w, 1e7, 0.10, adv, sig, "pro_rata")
    ref = redemption_cost(pd.Series(w, index=["A0", "A1", "A2"]), 1e7, 0.10, pd.Series(adv, index=["A0", "A1", "A2"]), pd.Series(sig, index=["A0", "A1", "A2"]), policy="pro_rata")
    assert mine["cost_dollars"] == pytest.approx(ref["cost_dollars"]) and mine["days"] == pytest.approx(ref["days"]) and mine["raised"] == pytest.approx(ref["raised"])
    with pytest.raises(SystemicError):
        fd.redemption_event([0.5, 0.6], 1e7, 0.1, [1, 1], [0.1, 0.1])


@pytest.mark.parametrize("kw", [dict(participation=0.0), dict(participation=2.0), dict(policy="x"), dict(adv_haircut=1.0), dict(cash=-1.0)])
def test_cashflow_waterfall_refuses_invalid_settings(kw):
    with pytest.raises(SystemicError):
        fd.cashflow_waterfall([1e6], [1e6], [0.01], [1e5], **{"cash": 0.0, **kw})


# ------------------------------------------------------------------------------------------------------------------------------ Eisenberg-Noe clearing
def test_chain_example_hand_solved_with_waves():
    L = np.array([[0, 10.0, 0], [0, 0, 10.0], [0, 0, 0]])                                                         # A owes B 10, B owes C 10
    r = cl.fictitious_default(L, [0, 0, 0], [4.0, 0.0, 0.0])
    assert np.allclose(r["payments"], [4, 4, 0]) and r["defaulted"].tolist() == [True, True, False] and r["wave"].tolist() == [1, 2, 0]
    assert r["primary_defaults"] == [0] and r["contagion_defaults"] == [1] and r["total_shortfall"] == pytest.approx(6 + 6)
    assert np.allclose(r["equity"], [0, 0, 4.0])                                                                  # C holds the 4 it received


def test_fda_equals_the_monotone_iteration_on_random_networks_and_the_vector_is_a_fixed_point():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(3, 10))
        Lm = rng.uniform(0, 10, (n, n)) * (rng.random((n, n)) < 0.5)
        np.fill_diagonal(Lm, 0)
        b, e = rng.uniform(0.5, 6, n), rng.uniform(0, 12, n)
        f = cl.fictitious_default(Lm, b, e)
        it = cl.clearing_iteration(Lm, b, e)
        net = f["network"]
        fixed = np.minimum(net["pbar"], np.maximum(net["e"] + net["A"].T @ f["payments"], 0.0))
        worst = max(worst, np.abs(f["payments"] - it["payments"]).max(), np.abs(f["payments"] - fixed).max())
        assert np.all(f["payments"] <= net["pbar"] + 1e-12) and np.all(f["payments"] >= -1e-12)
    assert worst < 1e-9, worst


def test_uniqueness_conditions_and_the_closed_cycle_counterexample():
    cyc = np.array([[0, 5.0], [5.0, 0]])
    rep = cl.uniqueness_report(cyc, [0, 0], [0, 0])
    assert rep["spectral_radius_A"] == pytest.approx(1.0) and not rep["chain_to_outside_condition"] and not rep["unique"]
    assert np.allclose(rep["greatest"], [5, 5]) and np.allclose(rep["least"], [0, 0])                             # a continuum of clearing vectors: the greatest and the least differ
    ok = cl.uniqueness_report(cyc, [1.0, 0], [0, 0])                                                              # one node also owes outside: every chain reaches the outside
    assert ok["chain_to_outside_condition"] and ok["unique"] and ok["max_gap_greatest_least"] < 1e-9
    rich = cl.uniqueness_report(cyc, [0, 0], [1.0, 2.0])                                                          # positive endowments: the Eisenberg-Noe regularity condition
    assert rich["positive_endowment_condition"] and rich["unique"]


def test_greatest_clearing_vector_dominates_the_least_and_payments_never_exceed_liabilities():
    rng = np.random.default_rng(3)
    for _ in range(60):
        n = 6
        Lm = rng.uniform(0, 5, (n, n)) * (rng.random((n, n)) < 0.6)
        np.fill_diagonal(Lm, 0)
        e = rng.uniform(0, 3, n)
        g = cl.clearing_iteration(Lm, None, e, start="pbar")["payments"]
        l = cl.clearing_iteration(Lm, None, e, start="zero")["payments"]
        assert np.all(g >= l - 1e-10)


def test_rogers_veraart_bankruptcy_costs_closed_form_and_monotonicity():
    L = np.array([[0, 10.0, 0], [0, 0, 10.0], [0, 0, 0]])
    e = [4.0, 0.0, 0.0]
    a, b = 0.9, 0.8
    r = cl.fictitious_default(L, [0, 0, 0], e, a, b)
    pA = a * 4.0                                                                                                  # A defaults: its assets are worth alpha x 4
    pB = b * pA                                                                                                   # B defaults: it holds beta x what A pays
    assert np.allclose(r["payments"], [pA, pB, 0.0]) and np.allclose(r["payments"], cl.clearing_iteration(L, [0, 0, 0], e, a, b)["payments"])
    en = cl.fictitious_default(L, [0, 0, 0], e)
    assert np.allclose(en["payments"], cl.fictitious_default(L, [0, 0, 0], e, 1.0, 1.0)["payments"])
    assert r["total_shortfall"] > en["total_shortfall"]                                                           # bankruptcy costs make the system worse
    with pytest.raises(SystemicError):
        cl.fictitious_default(L, [0, 0, 0], e, 1.2, 1.0)


# ------------------------------------------------------------------------------------------------------------------------------ Glasserman-Young
def _gy_star(peripheral_outside_liabilities=60.0):
    """The star network of Glasserman and Young's Figure 2(a) as the text describes it: the centre has outside assets 150, outside liabilities 100 and owes 10 to each of four peripheral nodes (net
    worth 10, beta = 2/7, lambda = 15); each peripheral node has outside assets 55 and outside liabilities 60 (net worth 5). Reconstructed from the paper's text, not copied from the figure."""
    L = np.zeros((5, 5))
    L[0, 1:] = 10.0
    b = np.array([100.0] + [peripheral_outside_liabilities] * 4)
    c = np.array([150.0] + [55.0] * 4)
    return L, b, c


def test_glasserman_young_star_example_thresholds_from_the_paper_text():
    L, b, c = _gy_star()
    ci = cl.contagion_index(L, b, c)
    assert ci["net_worth"][0] == pytest.approx(10.0) and ci["beta"][0] == pytest.approx(2 / 7) and ci["outside_leverage"][0] == pytest.approx(15.0) and ci["contagion_index"][0] == pytest.approx(40.0)
    assert np.allclose(ci["net_worth"][1:], 5.0)
    below = cl.gy_bound_check(L, b, c, 0, 79.0)
    above = cl.gy_bound_check(L, b, c, 0, 81.0)
    assert below["contagion_defaults"] == [] and above["contagion_defaults"] == [1, 2, 3, 4]                       # the paper: contagion is possible only with a shock greater than 80
    assert above["holds"] and above["lhs_net_worth_of_contagion_defaults"] == pytest.approx(20.0) and above["rhs"] == pytest.approx((2 / 7) * (81 - 10))
    L2, b2, c2 = _gy_star(54.0)                                                                                    # lower the peripheral nodes' outside liabilities by more than 5 each: net worth 11, sum 44 > 40
    assert cl.contagion_index(L2, b2, c2)["net_worth"][1] == pytest.approx(11.0)
    full = cl.gy_bound_check(L2, b2, c2, 0, 150.0)                                                                 # the largest possible shock: all outside assets lost
    assert full["contagion_defaults"] == [] and full["node_defaults"]                                              # contagion is impossible, as the paper's inequality (9) says


def test_gy_inequality_holds_on_random_networks_and_is_not_vacuous():
    rng = np.random.default_rng(1)
    checked = contagious = 0
    for _ in range(600):
        n = int(rng.integers(3, 9))
        Lm = rng.uniform(0.5, 10, (n, n)) * (rng.random((n, n)) < 0.5)
        np.fill_diagonal(Lm, 0)
        b = rng.uniform(1, 10, n)
        pbar = Lm.sum(axis=1) + b
        c = np.maximum((1.02 * pbar - Lm.sum(axis=0)) * rng.uniform(1.0, 1.1, n), 0.05 * pbar)                      # thin buffers: everyone solvent at the start, contagion possible
        if cl.contagion_index(Lm, b, c)["insolvent_at_start"]:
            continue
        i = int(rng.integers(n))
        r = cl.gy_bound_check(Lm, b, c, i, float(rng.uniform(0.6, 1.0) * c[i]))
        checked += 1
        contagious += bool(r["contagion_defaults"])
        assert r["holds"], r
    assert checked > 300 and contagious > 25


def test_gy_check_refuses_insolvent_starts_and_shocks_beyond_the_assets():
    L, b, c = _gy_star()
    with pytest.raises(SystemicError):
        cl.gy_bound_check(L, b, c, 0, 151.0)
    with pytest.raises(SystemicError):
        cl.gy_bound_check(L, b, np.array([100.0, 55, 55, 55, 55]), 0, 10.0)                                       # centre insolvent before the shock


# ------------------------------------------------------------------------------------------------------------------------------ Furfine and DebtRank
def test_furfine_chain_thresholds_rounds_and_lgd():
    E = np.array([[0, 0, 0], [3.0, 0, 0], [0, 3.0, 0]])                                                           # node 1 lent 3 to node 0, node 2 lent 3 to node 1
    r = cl.furfine_cascade(E, [2, 2, 2], [0])
    assert r["failed"].tolist() == [True, True, True] and r["round"].tolist() == [1, 2, 3] and r["cascade_failures"] == [1, 2]
    assert np.allclose(r["loss"], [0, 3, 3])
    assert cl.furfine_cascade(E, [3, 3, 3], [0])["n_failed"] == 1                                                 # a loss equal to capital does not fail the lender (strict inequality)
    assert cl.furfine_cascade(E, [2, 2, 2], [0], lgd=0.5)["n_failed"] == 1 and cl.furfine_cascade(E, [2, 2, 2], [0], lgd=0.5)["loss"][1] == pytest.approx(1.5)      # 1.5 < 2: no failure
    assert cl.furfine_cascade(E, [2, 2, 2], [0], lgd=0.8)["n_failed"] == 3                                        # 2.4 > 2 at every step
    assert cl.furfine_cascade(E, [2, 2, 2], [2])["n_failed"] == 1                                                 # nobody lent to node 2
    allr = cl.furfine_all_single_failures(E, [2, 2, 2])
    assert [x["cascade_size"] for x in allr["nodes"]] == [2, 1, 0] and allr["max_cascade"] == 2


def test_furfine_failure_set_is_monotone_in_the_initial_set_and_capital():
    rng = np.random.default_rng(2)
    for _ in range(80):
        n = 8
        E = rng.uniform(0, 4, (n, n)) * (rng.random((n, n)) < 0.4)
        np.fill_diagonal(E, 0)
        K = rng.uniform(1, 5, n)
        a = cl.furfine_cascade(E, K, [0])["failed"]
        b = cl.furfine_cascade(E, K, [0, 1])["failed"]
        c = cl.furfine_cascade(E, K * 1.3, [0])["failed"]
        assert np.all(b >= a) and np.all(a >= c)


def test_debtrank_chain_closed_form_bounds_and_monotonicity():
    E = np.array([[0, 0, 0], [3.0, 0, 0], [0, 3.0, 0]])
    K = [4.0, 4.0, 4.0]
    r = cl.debtrank(E, K, [1, 0, 0])
    assert np.allclose(r["distress"], [1.0, 0.75, 0.5625])                                                        # h_1 = 3/4 h_0, h_2 = 3/4 h_1
    assert np.all(r["distress"] <= 1.0 + 1e-15) and r["debtrank"] == pytest.approx((0.75 + 0.5625) / 3)
    big = cl.debtrank(E, [1.0, 1.0, 1.0], [1, 0, 0])
    assert np.allclose(big["distress"], [1, 1, 1])                                                                # exposures above capital saturate at 1
    a, b = cl.debtrank(E, K, [0.4, 0, 0]), cl.debtrank(E, K, [0.8, 0, 0])
    assert np.all(b["distress"] >= a["distress"]) and cl.debtrank(E, K, [0, 0, 0])["debtrank"] == 0.0
    cyc = np.array([[0, 2.0], [2.0, 0]])                                                                          # a cycle: increments are passed on once, so distress stays bounded and terminates
    assert np.all(cl.debtrank(cyc, [4.0, 4.0], [1.0, 0.0])["distress"] <= 1.0)


@pytest.mark.parametrize("bad", [dict(liabilities=[[0, -1], [0, 0]]), dict(liabilities=[[1, 0], [0, 0]]), dict(liabilities=[[0, np.nan], [0, 0]]), dict(liabilities=[[0]])])
def test_invalid_networks_are_refused(bad):
    with pytest.raises(SystemicError):
        cl.fictitious_default(bad["liabilities"], None, None)
