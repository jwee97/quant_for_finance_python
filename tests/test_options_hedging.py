"""Delta-gamma-vega hedging, cost-aware hedging and reinforcement-learning hedging (MASTER_SPEC S16.0.19, S16.0.20, S16.0.22).

Independent references: the Taylor orders of a full-revaluation hedge error, the martingale property of a self-financing hedge in a constant-volatility Black-Scholes world (mean error 0), the exact
cost identity, and exact dynamic programming / exact policy evaluation of the finite MDP for the Q-learner."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.derivatives import hedging as hg

BOOK = [{"type": "option", "qty": -1.0, "K": 100.0, "T": 0.25, "call": True}]
H3 = [{"type": "stock"}, {"type": "option", "K": 100.0, "T": 0.5, "call": True}, {"type": "option", "K": 110.0, "T": 1.0, "call": True}]
TARGET = {"K": 100.0, "T": 0.25, "call": True}


# ------------------------------------------------------------------------------------------------------------------ static
def test_solve_neutral_zeroes_the_requested_greeks_and_reports_the_condition_number():
    from src.derivatives.greeks import bsm_greeks
    g = bsm_greeks(100.0, 100.0, 0.25, 0.02, 0.0, 0.2, True)
    book = {"delta": -float(g["delta"]), "gamma": -float(g["gamma"]), "vega": -float(g["vega"])}
    sol = hg.solve_neutral(book, H3, 100.0, 0.02, 0.0, 0.2)
    assert all(abs(v) < 1e-12 for v in sol["residual_greeks"].values())
    assert sol["condition"] > 1
    # an independent check: rebuild the hedged book's Greeks from scratch
    tot = {"delta": book["delta"] + sol["quantities"][0], "gamma": book["gamma"], "vega": book["vega"]}
    for q_, h in zip(sol["quantities"][1:], H3[1:]):
        gg = bsm_greeks(100.0, h["K"], h["T"], 0.02, 0.0, 0.2, True)
        tot["delta"] += q_ * float(gg["delta"]); tot["gamma"] += q_ * float(gg["gamma"]); tot["vega"] += q_ * float(gg["vega"])
    assert all(abs(v) < 1e-10 for v in tot.values())


def test_solve_neutral_refuses_non_square_singular_and_bad_targets():
    book = {"delta": 1.0, "gamma": 1.0, "vega": 1.0}
    with pytest.raises(ValueError):
        hg.solve_neutral(book, H3[:2], 100.0, 0.02, 0.0, 0.2)                              # 3 targets, 2 instruments
    twin = [{"type": "stock"}, {"type": "option", "K": 100.0, "T": 0.5}, {"type": "option", "K": 100.0, "T": 0.5}]
    with pytest.raises(ValueError):
        hg.solve_neutral(book, twin, 100.0, 0.02, 0.0, 0.2)                                # two identical hedges: singular
    with pytest.raises(ValueError):
        hg.solve_neutral({"delta": 1.0, "nonsense": 1.0}, H3[:2], 100.0, 0.02, 0.0, 0.2, ("delta", "nonsense"))


def test_hedge_error_orders_under_full_revaluation():
    levels = {"delta": H3[:1], "delta_gamma": H3[:2], "delta_gamma_vega": H3[:3]}
    pure_spot = hg.static_hedge_errors(BOOK, levels, 100.0, 0.02, 0.0, 0.2, shocks=(0.0025, 0.005, 0.01, 0.02), vol_shock_ratio=0.0)["levels"]
    assert pure_spot["delta"]["order"] == pytest.approx(2.0, abs=0.25)                       # delta hedge: second-order error (the gamma term)
    assert pure_spot["delta_gamma"]["order"] > 2.7                                            # delta-gamma: at least third order (about 4 here: the third derivative nearly vanishes near the money)
    assert pure_spot["delta_gamma"]["errors"][-1] < 0.05 * pure_spot["delta"]["errors"][-1]
    joint = hg.static_hedge_errors(BOOK, levels, 100.0, 0.02, 0.0, 0.2, shocks=(0.005, 0.01, 0.02, 0.04), vol_shock_ratio=0.5)["levels"]
    assert joint["delta"]["order"] < 1.5 and joint["delta_gamma"]["order"] < 1.3                # a volatility move makes the error first order unless vega is hedged
    assert joint["delta_gamma_vega"]["order"] == pytest.approx(2.0, abs=0.3)                  # the vanna / volga cross terms remain
    assert joint["delta_gamma_vega"]["errors"][-1] < 0.25 * joint["delta_gamma"]["errors"][-1]
    for lv in joint.values():
        assert all(abs(v) < 1e-9 for v in lv["residual_greeks"].values())


# ----------------------------------------------------------------------------------------------------------------- dynamic
def _bs_world(**kw):
    base = dict(target=TARGET, hedge_options=H3[1:], n_paths=2500, nu=1e-6, kappa=50.0, seed=7)
    base.update(kw)
    return hg.dynamic_hedge_study(**base)


def test_constant_volatility_hedging_error_has_mean_zero_and_shrinks_with_the_number_of_dates():
    a = _bs_world(steps=21)
    b = _bs_world(steps=84)
    for res in (a, b):
        for lv, r in res["levels"].items():
            assert abs(r["mean"]) < 4 * r["se_mean"] + 2e-3, (lv, r["mean"], r["se_mean"])        # self-financing replication in a Black-Scholes world is fair
    assert a["levels"]["delta"]["std"] / b["levels"]["delta"]["std"] == pytest.approx(2.0, rel=0.25)       # error std ~ 1 / sqrt(dates)
    assert a["levels"]["delta_gamma"]["std"] < 0.9 * a["levels"]["delta"]["std"]              # with constant volatility hedging gamma helps (observed 0.80)


def test_vega_hedging_removes_most_of_the_error_when_volatility_moves_and_gamma_alone_can_hurt():
    res = hg.dynamic_hedge_study(TARGET, H3[1:], n_paths=3000, nu=0.8, kappa=3.0, rho=-0.6, seed=1)["levels"]
    assert res["delta_gamma_vega"]["std"] < 0.25 * res["delta"]["std"]
    assert res["delta_gamma"]["std"] > res["delta"]["std"]                                      # the long-dated gamma hedge adds vega risk: a documented, reproducible finding of this setup


def test_costs_reduce_wealth_by_exactly_the_cost_paid_and_a_no_trade_zone_trades_less():
    free = _bs_world(steps=21, cost_bps=0.0)["levels"]["delta"]
    paid = _bs_world(steps=21, cost_bps=10.0)["levels"]["delta"]
    assert paid["cost_mean"] > 0 and free["cost_mean"] == 0.0
    assert (paid["mean"] - free["mean"]) == pytest.approx(-paid["cost_mean"], rel=0.05, abs=2e-4)       # same paths: the difference is the cost (up to interest on it)
    zone = _bs_world(steps=21, cost_bps=10.0, tolerance=0.4)["levels"]["delta"]
    assert zone["cost_mean"] < 0.7 * paid["cost_mean"] and zone["std"] > paid["std"] * 0.95             # fewer trades, at a price in spread of outcomes


def test_dynamic_study_is_reproducible_and_validates_inputs():
    a = _bs_world(steps=10, seed=3)["levels"]["delta"]["pnl"]
    assert np.array_equal(a, _bs_world(steps=10, seed=3)["levels"]["delta"]["pnl"]) and not np.array_equal(a, _bs_world(steps=10, seed=4)["levels"]["delta"]["pnl"])
    for bad in (dict(horizon=0.5), dict(steps=0), dict(n_paths=10), dict(cost_bps=-1.0), dict(tolerance=-0.1)):
        with pytest.raises(ValueError):
            _bs_world(**bad)
    with pytest.raises(ValueError):
        hg.dynamic_hedge_study(TARGET, H3[1:2], levels=("delta_gamma_vega",), n_paths=200)


# ------------------------------------------------------------------------------------------------------------------- RL / MDP
@pytest.fixture(scope="module")
def mdp():
    return hg.HedgeMDP(N=5, n_nodes=21, n_hold=5, cost=0.002, lam=1.0)


def test_mdp_kernel_and_reward_are_what_they_say(mdp):
    assert np.allclose(mdp.P.sum(axis=1), 1.0)
    j, jn = 10, 12
    h_old, h_new = 0.25, 0.5
    r = float(mdp.reward(1, j, jn, h_old, h_new))
    dW = h_new * (mdp.S[jn] - mdp.S[j]) - (mdp.C[2][jn] - mdp.C[1][j]) - mdp.cost * mdp.S[j] * abs(h_new - h_old)
    assert r == pytest.approx(dW - 0.5 * mdp.lam * dW ** 2, rel=1e-12)
    # the grid's expected log move under mu = 0 is -sigma^2/2 dt: the kernel's mean of S is the martingale to O(grid)
    ES = mdp.P @ mdp.S
    mid = slice(6, 15)
    assert np.allclose(ES[mid] / mdp.S[mid], 1.0, atol=5e-3)


def test_dp_is_optimal_among_policies_and_costs_lower_the_value(mdp):
    dp = mdp.solve_dp()
    j0 = int(np.argmin(np.abs(mdp.x)))
    assert np.allclose(mdp.policy_value(dp["policy"]), dp["V"], atol=1e-10)                      # the DP policy attains the DP value
    rng = np.random.default_rng(0)
    for _ in range(5):
        pol = rng.integers(0, len(mdp.holds), dp["policy"].shape)
        assert np.all(mdp.policy_value(pol) <= dp["V"] + 1e-10)                                  # no policy beats it, anywhere
    dearer = hg.HedgeMDP(N=5, n_nodes=21, n_hold=5, cost=0.01, lam=1.0).solve_dp()
    assert dearer["V"][0][j0, 0] < dp["V"][0][j0, 0]


def test_without_costs_the_optimal_holding_follows_the_black_scholes_delta():
    m = hg.HedgeMDP(N=5, n_nodes=21, n_hold=11, cost=0.0, lam=1.0)
    dp = m.solve_dp()
    j = np.arange(6, 15)
    for t in (0, 2):
        a = dp["policy"][t, j, 0]
        assert np.mean(np.abs(m.holds[a] - m.bs_delta[t, j])) < 0.12


def test_q_learning_learns_the_dp_solution_from_samples_alone(mdp):
    dp = mdp.solve_dp()
    ql = mdp.q_learning(n_rounds=250, batch=3000, seed=1)
    V = ql["Q"].max(axis=3)
    j0 = int(np.argmin(np.abs(mdp.x)))
    assert abs(V[0][j0, 0] - dp["V"][0][j0, 0]) < 0.06 * abs(dp["V"][0][j0, 0])
    gap = dp["V"][:mdp.N] - mdp.policy_value(ql["policy"])[:mdp.N]
    assert gap.min() > -1e-9                                                                     # the learned policy cannot beat the optimum ...
    assert gap[0][j0, 0] < 0.06 * abs(dp["V"][0][j0, 0])                                         # ... and is within a few per cent of it at the start state
    assert ql["visits"].min() > 50                                                               # every cell was visited (the convergence condition)
    again = mdp.q_learning(n_rounds=20, batch=500, seed=3)["Q"]
    assert np.array_equal(again, mdp.q_learning(n_rounds=20, batch=500, seed=3)["Q"])


def test_rl_hedge_report_compares_with_delta_and_no_hedge_on_continuous_paths():
    r = hg.rl_hedge(N=5, n_nodes=21, n_hold=5, n_rounds=120, batch=2000, eval_paths=8000, seed=2)
    assert set(r["rules"]) == {"dp", "q_learning", "delta", "no_hedge"}
    assert r["rules"]["no_hedge"]["std"] > 2.5 * r["rules"]["delta"]["std"]                      # any hedge beats none
    assert r["rules"]["dp"]["certainty_equivalent"] > r["rules"]["no_hedge"]["certainty_equivalent"] + 0.5
    assert abs(r["value_error"]) < 0.1 * abs(r["value_dp"]) + 0.02
    for rule in ("dp", "q_learning", "delta"):
        assert r["rules"][rule]["cost"] > 0


def test_mdp_validates_arguments():
    for kw in (dict(N=1), dict(n_nodes=5), dict(n_hold=2), dict(cost=-1.0), dict(sigma=0.0), dict(T=-1.0)):
        with pytest.raises(ValueError):
            hg.HedgeMDP(**kw)
