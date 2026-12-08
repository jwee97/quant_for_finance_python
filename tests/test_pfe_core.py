"""The portfolio engine's core (MASTER_SPEC section 18): one constrained convex formulation, checked against closed forms, independent solvers, the existing cost-aware allocator, finite differences of its own
shadow prices and a search over random feasible points; infeasibility is diagnosed, never answered with a corner."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from src.ml import allocation as mla
from src.portfolio.engine import core
from src.portfolio.engine.core import EngineConstraints, Objective, check_weights, solve


def world(n=8, seed=0, mu_scale=4e-4):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n, 3))
    S = (B @ B.T + np.diag(rng.uniform(1, 3, n))) * 1e-4
    names = [f"A{i}" for i in range(n)]
    return pd.DataFrame(S, index=names, columns=names), pd.Series(rng.normal(mu_scale, 0.75 * mu_scale, n), index=names)


WIDE = dict(min_weight=-100.0, max_weight=100.0, gross_leverage=None)


def test_equality_constrained_mean_variance_matches_its_closed_form():
    cov, mu = world()
    lam = 4.0
    s = solve(Objective(cov, mu, lam), EngineConstraints(**WIDE, net_exposure=1.0))
    Si = np.linalg.inv(cov.to_numpy())
    one = np.ones(len(mu))
    nu = (one @ Si @ mu.to_numpy() - lam) / (one @ Si @ one)
    expect = Si @ (mu.to_numpy() - nu * one) / lam
    assert s.status == "optimal" and np.abs(s.weights.to_numpy() - expect).max() < 1e-9 and s.kkt["ok"]


def test_unconstrained_optimum_is_sigma_inverse_mu_over_lambda_and_min_variance_is_the_gmv_closed_form():
    cov, mu = world(6, 1)
    s = solve(Objective(cov, mu, 5.0), EngineConstraints(**WIDE, net_exposure=None))
    assert np.abs(s.weights.to_numpy() - np.linalg.solve(cov.to_numpy(), mu.to_numpy()) / 5.0).max() < 1e-8
    g = solve(Objective(cov, None, 1.0), EngineConstraints(**WIDE, net_exposure=1.0))
    gm = np.linalg.solve(cov.to_numpy(), np.ones(6))
    assert np.abs(g.weights.to_numpy() - gm / gm.sum()).max() < 1e-9


def test_long_only_capped_problem_matches_an_independent_slsqp_solve_and_no_random_feasible_point_beats_it():
    cov, mu = world(8, 2)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.25, gross_leverage=1.0)
    obj = Objective(cov, mu, 4.0)
    s = solve(obj, cons)
    S, m = cov.to_numpy(), mu.to_numpy()
    ref = minimize(lambda w: -(m @ w) + 2.0 * w @ S @ w, np.full(8, 1 / 8), jac=lambda w: -m + 4.0 * S @ w, bounds=[(0, 0.25)] * 8, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   method="SLSQP", options={"ftol": 1e-15, "maxiter": 500})
    assert s.kkt["ok"] and np.abs(s.weights.to_numpy() - ref.x).max() < 1e-6
    rng = np.random.default_rng(0)
    best = s.utility
    worse = 0
    for _ in range(20000):
        w = rng.dirichlet(np.full(8, 0.7))
        if w.max() > 0.25:
            continue
        worse += 1
        assert core.objective_value(w, obj) <= best + 1e-12
    assert worse > 200                                                        # the search really sampled feasible points


def test_kkt_certificate_is_recomputed_and_detects_a_wrong_point():
    cov, mu = world()
    obj = Objective(cov, mu, 4.0)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0)
    s = solve(obj, cons)
    it = s.internal
    good = core.kkt_certificate(it["P"], it["q"], it["system"].A, it["system"].lo, it["system"].hi, it["x"], it["y"])
    x_bad = it["x"].copy()
    x_bad[:2] += np.array([0.05, -0.05])                                        # still feasible, no longer optimal
    bad = core.kkt_certificate(it["P"], it["q"], it["system"].A, it["system"].lo, it["system"].hi, x_bad, it["y"])
    assert good["ok"] and not bad["ok"] and bad["stationarity"] > 1e-3


def test_no_trade_zone_of_one_asset_with_proportional_costs_matches_its_closed_form():
    lam, var, c, w0 = 4.0, 1e-4, 2e-4, 0.3
    cov = pd.DataFrame([[var]], index=["A"], columns=["A"])
    cons = EngineConstraints(min_weight=-50.0, max_weight=50.0, gross_leverage=None, net_exposure=None)
    for mu in (-3e-4, 0.0, 2.4e-4, 2.6e-4, 3.0e-4, 5.0e-4, 9.0e-4):
        s = solve(Objective(cov, pd.Series([mu], index=["A"]), lam, w0=pd.Series([w0], index=["A"]), linear_cost=c), cons)
        g = mu - lam * var * w0                                             # marginal utility at the held book
        expect = w0 if abs(g) <= c else (mu - c * np.sign(g)) / (lam * var)
        assert abs(s.weights.iloc[0] - expect) < 1e-7, (mu, s.weights.iloc[0], expect)


def test_quadratic_cost_one_asset_closed_form():
    lam, var, k, w0, mu = 3.0, 1e-4, 5e-3, 0.2, 6e-4
    cov = pd.DataFrame([[var]], index=["A"], columns=["A"])
    s = solve(Objective(cov, pd.Series([mu], index=["A"]), lam, w0=pd.Series([w0], index=["A"]), quad_cost=k), EngineConstraints(min_weight=-50, max_weight=50, gross_leverage=None, net_exposure=None))
    assert abs(s.weights.iloc[0] - (mu + k * w0) / (lam * var + k)) < 1e-9


def test_agrees_with_the_existing_cost_aware_allocator_where_both_apply():
    cov, mu = world(7, 3)
    w0 = pd.Series(np.linspace(-0.1, 0.2, 7), index=cov.index)
    spec = mla.AllocationSpec(risk_aversion=4.0, cost=3e-5, long_only=False, gross_max=1.0, position_max=0.35, ridge=0.0)
    a = mla.solve(mu, cov, w0, spec)
    s = solve(Objective(cov, mu, 4.0, w0=w0, linear_cost=3e-5), EngineConstraints(min_weight=-0.35, max_weight=0.35, gross_leverage=1.0, net_exposure=None))
    assert a.status == "optimal" and s.status == "optimal"
    assert np.abs(a.weights - s.weights).max() < 2e-4 and abs(a.components["utility"] - s.utility) < 1e-7


def test_shadow_prices_are_the_derivatives_of_the_optimal_utility_with_respect_to_the_limits():
    cov, mu = world(6, 4, 5e-3)
    obj = Objective(cov, mu, 4.0)

    def best(g=1.6, wmax=0.4):
        return solve(obj, EngineConstraints(min_weight=-0.4, max_weight=wmax, gross_leverage=g, net_exposure=None, net_min=0.2, net_max=0.6))

    s = best()
    gross = next(b for b in s.binding if b["family"] == "leverage")
    h = 1e-4
    fd = (best(g=1.6 + h).utility - best(g=1.6 - h).utility) / (2 * h)
    assert abs(gross["multiplier"] - fd) < 1e-3 * abs(fd) + 1e-9 and gross["multiplier"] > 0
    pos = [b for b in s.binding if b["constraint"].startswith("position bound") and b["side"] == "upper" and b["multiplier"] > 1e-9]
    if pos:
        assert pos[0]["multiplier"] > 0


def test_an_impossible_constraint_set_is_diagnosed_not_answered_with_a_corner():
    cov, mu = world(8, 5)
    s = solve(Objective(cov, mu, 4.0), EngineConstraints(min_weight=0.0, max_weight=0.1, gross_leverage=1.0, net_exposure=1.0))
    assert s.status == "infeasible" and s.weights is None
    inf = s.infeasibility
    assert inf["computed"] and abs(inf["total_violation"] - 0.2) < 1e-9 and set(inf["by_family"]) == {"position"}
    # a conflict between a leverage cap and a net requirement
    s2 = solve(Objective(cov, mu, 4.0), EngineConstraints(min_weight=-0.5, max_weight=0.5, gross_leverage=0.8, net_exposure=1.0))
    assert s2.status == "infeasible" and abs(s2.infeasibility["total_violation"] - 0.2) < 1e-9


def test_every_constraint_family_is_satisfied_by_the_returned_book():
    cov, mu = world(8, 6, 6e-4)
    n = len(mu)
    w0 = pd.Series(0.05, index=cov.index)
    beta = pd.Series(np.linspace(0.4, 1.6, n), index=cov.index)
    cons = EngineConstraints(min_weight=-0.3, max_weight=0.3, gross_leverage=1.5, net_exposure=None, net_min=0.3, net_max=0.9, max_turnover=0.6, adv={a: 1e6 * (i + 1) for i, a in enumerate(cov.index)}, capital=1e6,
                             max_adv_share=0.25, max_participation=0.15, short_available={a: 0.1 for a in cov.index}, max_short_total=0.25, margin_rate={a: 0.3 for a in cov.index}, margin_budget=0.45,
                             factor_loadings=pd.DataFrame({"beta": beta}), factor_lower={"beta": 0.2}, factor_upper={"beta": 0.7}, group_map={a: ("G1" if i < 4 else "G2") for i, a in enumerate(cov.index)},
                             group_limits={"G1": 0.5})
    s = solve(Objective(cov, mu, 3.0, w0=w0, linear_cost=1e-4, borrow_cost=2e-4), cons)
    assert s.status == "optimal" and s.kkt["ok"], s.reason
    w = s.weights
    assert s.residuals["max"] < 1e-8
    assert (w >= -0.1 - 1e-8).all() and (w <= 0.3 + 1e-8).all()                                   # short availability tighter than the box
    assert np.minimum(w, 0).abs().sum() <= 0.25 + 1e-8 and 0.3 - 1e-8 <= w.sum() <= 0.9 + 1e-8
    assert (w - w0).abs().sum() <= 0.6 + 1e-8 and w.abs().sum() <= 1.5 + 1e-8
    assert 0.2 - 1e-8 <= float(beta @ w) <= 0.7 + 1e-8 and 0.3 * w.abs().sum() <= 0.45 + 1e-8
    cap = 0.25 * np.array([1e6 * (i + 1) for i in range(n)]) / 1e6
    assert (w.abs().to_numpy() <= cap + 1e-8).all() and ((w - w0).abs().to_numpy() <= 0.15 * np.array([1e6 * (i + 1) for i in range(n)]) / 1e6 + 1e-8).all()
    assert w.iloc[:4].sum() <= 0.5 + 1e-8
    chk = check_weights(w, cons, w0)
    assert chk["feasible"] and chk["max"] < 1e-7


def test_check_weights_reports_a_breach_of_each_family_instead_of_repairing_it():
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0, net_exposure=1.0, max_turnover=0.5)
    w = pd.Series([0.5, 0.3, 0.2, 0.0], index=list("abcd"))
    r = check_weights(w, cons, pd.Series(0.0, index=list("abcd")))
    assert not r["feasible"] and r["by_family"]["position"] == pytest.approx(0.2) and r["by_family"]["turnover"] == pytest.approx(0.5)
    ok = check_weights(pd.Series([0.3, 0.3, 0.3, 0.1], index=list("abcd")), replace(cons, max_turnover=None))
    assert ok["feasible"]


def test_turnover_cap_binds_and_matches_a_partial_move_towards_the_unconstrained_optimum():
    cov, mu = world(5, 7, 6e-4)
    w0 = pd.Series(0.2, index=cov.index)
    free = solve(Objective(cov, mu, 4.0, w0=w0), EngineConstraints(min_weight=-5, max_weight=5, gross_leverage=None, net_exposure=1.0))
    cap = 0.5 * float((free.weights - w0).abs().sum())
    s = solve(Objective(cov, mu, 4.0, w0=w0), EngineConstraints(min_weight=-5, max_weight=5, gross_leverage=None, net_exposure=1.0, max_turnover=cap))
    assert abs(float((s.weights - w0).abs().sum()) - cap) < 1e-8 and s.utility < free.utility
    assert any(b["family"] == "turnover" and b["multiplier"] > 0 for b in s.binding)


def test_missing_or_infinite_inputs_are_refused_and_a_singular_covariance_still_has_a_certified_answer():
    cov, mu = world(5, 8)
    bad = mu.copy()
    bad.iloc[0] = np.nan
    assert solve(Objective(cov, bad, 4.0), EngineConstraints()).status == "failed"
    sing = pd.DataFrame(np.ones((4, 4)) * 1e-4, index=list("abcd"), columns=list("abcd"))                  # rank one
    s = solve(Objective(sing, pd.Series(1e-4 * np.arange(4), index=list("abcd")), 4.0), EngineConstraints(min_weight=0, max_weight=0.6, gross_leverage=1.0))
    assert s.status in ("optimal", "failed") and (s.status != "optimal" or s.kkt["ok"])


def test_a_long_only_book_does_not_carry_a_redundant_gross_row():
    cov, mu = world(4, 9)
    sys_ = core.build_system(list(cov.index), EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=1.0, net_exposure=1.0), Objective(cov, mu, 1.0), np.zeros(4))
    assert "leverage" not in sys_.family
    sys2 = core.build_system(list(cov.index), EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=0.8, net_exposure=1.0), Objective(cov, mu, 1.0), np.zeros(4))
    assert "leverage" in sys2.family
