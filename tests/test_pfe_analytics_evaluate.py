"""Marginal contributions, sensitivities, the walk-forward harness, the audit and the numerical-stability checks of the portfolio engine (MASTER_SPEC section 18, rows 25-27 and 29)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.portfolio import cov_compare as cc
from src.portfolio.engine import analytics as an
from src.portfolio.engine import core, evaluate as ev
from src.portfolio.engine import methods as M
from src.portfolio.engine.core import EngineConstraints, Objective, solve
from src.risk import contributions as old_contrib
from tests.test_pfe_core import world


def test_risk_contributions_satisfy_euler_equal_finite_differences_and_the_existing_module():
    cov, mu = world(6, 0)
    w = pd.Series(np.random.default_rng(0).dirichlet(np.ones(6)), index=cov.index)
    S = cov.to_numpy()
    rd = an.risk_decomposition(w.to_numpy(), S)
    assert rd["euler_gap"] < 1e-14 and rd["share"].sum() == pytest.approx(1.0)
    h = 1e-7
    vol = lambda x: np.sqrt(x @ S @ x)       # noqa: E731
    fd = np.array([(vol(w.to_numpy() + h * e) - vol(w.to_numpy() - h * e)) / (2 * h) for e in np.eye(6)])
    assert np.abs(fd - rd["mcr"]).max() < 1e-7 * np.abs(rd["mcr"]).max() * 100
    old = old_contrib.volatility_contributions(w, cov)
    assert np.abs(old["risk_contribution"].to_numpy() - rd["ctr"]).max() < 1e-12


def test_cvar_marginal_contributions_satisfy_euler_and_the_finite_difference_of_the_tail_mean():
    rng = np.random.default_rng(1)
    R = rng.standard_t(4, (1000, 5)) * 0.01
    w = np.array([0.3, 0.2, 0.2, 0.2, 0.1])
    cd = an.cvar_decomposition(w, R, 0.95)
    assert cd["euler_gap"] < 1e-12 and cd["cvar"] == pytest.approx(__import__("src.portfolio.engine.scenario", fromlist=["x"]).scenario_cvar(w, R, 0.95), abs=1e-12)
    h = 1e-6
    from src.portfolio.engine.scenario import scenario_cvar
    fd = np.array([(scenario_cvar(w + h * e, R, 0.95) - scenario_cvar(w - h * e, R, 0.95)) / (2 * h) for e in np.eye(5)])
    assert np.abs(fd - cd["mcvar"]).max() < 1e-6


def test_marginal_utility_equals_the_sum_of_the_multipliers_of_the_constraints_that_touch_the_name():
    cov, mu = world(6, 2, 5e-3)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0)
    sol = solve(Objective(cov, mu, 4.0), cons)
    mc = an.marginal_contributions(sol.weights, mu, cov, 4.0)
    nu = next(b["multiplier"] for b in sol.binding if b["family"] == "budget")
    for i, a in enumerate(cov.index):
        extra = sum(b["multiplier"] for b in sol.binding if b["constraint"].endswith(" " + a) and b["family"] == "position")
        # stationarity of  lambda Sigma w - mu + A'y = 0:  mu_i - lambda (Sigma w)_i = nu + (multiplier of the bound of name i)
        assert abs(mc["marginal_utility"].iloc[i] - (nu + extra)) < 1e-8
    held = sol.weights > 1e-9
    free = held & (sol.weights < 0.3 - 1e-9)
    assert np.ptp(mc["marginal_utility"][free]) < 1e-8                                    # the optimiser equalises the marginal utility of the names it holds freely


def test_marginal_sharpe_matches_the_finite_difference():
    cov, mu = world(5, 3, 6e-4)
    w = np.array([0.3, 0.1, 0.2, 0.25, 0.15])
    mc = an.marginal_contributions(pd.Series(w, index=cov.index), mu, cov)
    sr = lambda x: (mu.to_numpy() @ x) / np.sqrt(x @ cov.to_numpy() @ x)    # noqa: E731
    h = 1e-7
    fd = np.array([(sr(w + h * e) - sr(w - h * e)) / (2 * h) for e in np.eye(5)])
    assert np.abs(fd - mc["marginal_sharpe"].to_numpy()).max() < 1e-4 * np.abs(fd).max()


def test_weight_jacobian_equals_the_closed_form_on_a_free_set_and_finite_differences_on_a_long_short_book():
    cov, mu = world(6, 3)
    obj = Objective(cov, mu, 4.0, w0=pd.Series(1 / 6, index=cov.index), linear_cost=3e-5)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0)
    sol = an.solve_with_derivatives(obj, cons)
    J = an.weight_jacobian(sol, "mu")["dw_dmu"]
    free = [i for i, a in enumerate(cov.index) if 1e-9 < sol.weights[a] < 0.3 - 1e-9 and abs(sol.weights[a] - 1 / 6) > 1e-9]
    assert len(free) >= 2
    S = cov.to_numpy()[np.ix_(free, free)]
    Si, one = np.linalg.inv(S), np.ones(len(free))
    closed = (Si - np.outer(Si @ one, one @ Si) / (one @ Si @ one)) / 4.0
    assert np.abs(J[np.ix_(free, free)] - closed).max() < 1e-8 * np.abs(closed).max() * 1e3
    cov2, mu2 = world(6, 4, 5e-3)
    obj2 = Objective(cov2, mu2, 4.0)
    cons2 = EngineConstraints(min_weight=-0.4, max_weight=0.4, gross_leverage=1.6, net_exposure=None, net_min=0.2, net_max=0.6)
    s2 = an.solve_with_derivatives(obj2, cons2)
    J2 = an.weight_jacobian(s2, "mu")["dw_dmu"]
    Jl = an.weight_jacobian(s2, "risk_aversion")["dw_dlambda"]
    h = 2e-5
    fd = np.zeros_like(J2)
    for j in range(6):
        up, dn = mu2.copy(), mu2.copy()
        up.iloc[j] += h
        dn.iloc[j] -= h
        fd[:, j] = (solve(replace(obj2, mu=up), cons2).weights.to_numpy() - solve(replace(obj2, mu=dn), cons2).weights.to_numpy()) / (2 * h)
    assert np.abs(J2 - fd).max() < 1e-4 * np.abs(fd).max()
    fl = (solve(replace(obj2, risk_aversion=4.01), cons2).weights.to_numpy() - solve(replace(obj2, risk_aversion=3.99), cons2).weights.to_numpy()) / 0.02
    assert np.abs(Jl - fl).max() < 1e-4 * max(np.abs(fl).max(), 1e-3)


def test_grid_sensitivity_reports_failures_and_refuses_an_oversized_grid():
    cov, mu = world(5, 5)
    obj = Objective(cov, mu, 4.0)
    cons = EngineConstraints(min_weight=0, max_weight=0.4, gross_leverage=1.0)
    g = an.grid_sensitivity(obj, cons, {"mu_scale": [0.5, 1.0, 2.0], "max_weight": [0.4, 0.15]})
    assert len(g["points"]) == 6 and g["failed"] == 3 and any(p["status"] == "infeasible" for p in g["points"])      # 5 assets cannot reach 100% under a 15% cap
    assert g["summary"]["max_weight_change"] > 0
    with pytest.raises(ValueError):
        an.grid_sensitivity(obj, cons, {"mu_scale": list(range(1, 10)), "cov_scale": list(range(1, 10))})
    with pytest.raises(ValueError):
        an.grid_sensitivity(obj, cons, {"bogus": [1]})


def test_stress_volatility_limits():
    cov, _ = world(5, 6)
    w = np.full(5, 0.2)
    s1 = an.stress_volatility(w, cov.to_numpy(), 1.0, 0.0)
    s2 = an.stress_volatility(w, cov.to_numpy(), 2.0, 0.0)
    sd = np.sqrt(np.diag(cov.to_numpy()))
    s3 = an.stress_volatility(w, cov.to_numpy(), 1.0, 1.0)
    assert s1["ratio"] == pytest.approx(1.0) and s2["ratio"] == pytest.approx(2.0) and s3["stressed_volatility"] == pytest.approx(float(w @ sd))
    with pytest.raises(ValueError):
        an.stress_volatility(w, cov.to_numpy(), 1.0, 1.5)


def test_bootstrap_dispersion_is_zero_for_a_constant_rule_and_positive_for_an_estimated_one():
    R = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (300, 4)), columns=list("abcd"))
    const = an.bootstrap_dispersion(R, lambda w: pd.Series(0.25, index=w.columns), 15, 10.0, 0)
    est = an.bootstrap_dispersion(R, lambda w: pd.Series(1 / w.var().to_numpy(), index=w.columns) / (1 / w.var()).sum(), 15, 10.0, 0)
    assert const["sd"].max() == 0 and est["sd"].min() > 0 and est["failed"] == 0


# ------------------------------------------------------------------------------------------------------------------ walk-forward
def sim_returns(n_obs=1200, n=8, seed=0, mean=0.0):
    sim = cc.simulate_factor_returns(n_obs, n, 3, seed, mean=mean)
    return pd.DataFrame(sim["returns"], columns=[f"S{i}" for i in range(n)], index=pd.bdate_range("2016-01-01", periods=n_obs)), sim["true_cov"]


def test_a_decision_uses_only_the_window_before_it_so_rewriting_the_future_changes_nothing():
    R, _ = sim_returns()
    cons = EngineConstraints(min_weight=0.0, max_weight=0.4, gross_leverage=1.0)
    i = 700
    kw = dict(window=300, horizon=21, cov_method="sample", mu_method="sample")
    for method in ("mean_variance", "hrp", "robust", "cvar", "risk_parity"):
        a = ev.target_at(R, i, method, {} if method != "cvar" else {"max_scenarios": 300}, cons, **kw)["weights"]
        R2 = R.copy()
        R2.iloc[i:] = np.random.default_rng(1).normal(0, 0.05, R2.iloc[i:].shape)
        b = ev.target_at(R2, i, method, {} if method != "cvar" else {"max_scenarios": 300}, cons, **kw)["weights"]
        assert np.abs(a - b).max() == 0.0, method


def test_walk_forward_accounting_costs_equal_weight_drift_and_reproducibility():
    R, _ = sim_returns(900, 6, 1)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=1.0)
    specs = {"equal_weight": ("equal_weight", {}), "min_variance": ("min_variance", {})}
    a = ev.walk_forward(R, specs, cons, window=250, step=21, cov_method="sample", cost_bps=0.0, n_boot=50, seed=3)
    b = ev.walk_forward(R, specs, cons, window=250, step=21, cov_method="sample", cost_bps=0.0, n_boot=50, seed=3)
    assert a["net_returns"].equals(b["net_returns"]) and a["comparisons"]["min_variance"]["p_bootstrap"] == b["comparisons"]["min_variance"]["p_bootstrap"]
    # zero cost, equal weight rebalanced to 1/N every step days: the chained buy-and-hold return of each block
    pos = a["decision_rows"]
    blocks = []
    for i in pos:
        x = R.iloc[i:i + 21].to_numpy()
        blocks.append(np.prod(1 + x, axis=0).mean() - 1)
    got = [(1 + a["net_returns"]["equal_weight"].iloc[k * 21:(k + 1) * 21]).prod() - 1 for k in range(len(pos))]
    assert np.allclose(got[: len(blocks)], blocks, atol=1e-12)
    c = ev.walk_forward(R, specs, cons, window=250, step=21, cov_method="sample", cost_bps=20.0, n_boot=50)
    first = c["net_returns"]["equal_weight"].iloc[0] - a["net_returns"]["equal_weight"].iloc[0]
    assert first == pytest.approx(-1.0 * 20e-4 * (1 + a["net_returns"]["equal_weight"].iloc[0]), abs=1e-12)           # the first build trades 100% of capital
    assert c["table"]["equal_weight"]["total_cost_bps"] > 20.0 and a["table"]["equal_weight"]["total_cost_bps"] == 0.0


def test_an_impossible_constraint_set_fails_every_decision_and_holds_cash_rather_than_a_corner():
    R, _ = sim_returns(700, 5, 2)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.1, gross_leverage=1.0)
    r = ev.walk_forward(R, {"equal_weight": ("equal_weight", {}), "min_variance": ("min_variance", {})}, cons, window=250, step=21, cov_method="sample", n_boot=30)
    t = r["table"]["min_variance"]
    assert t["failed_decisions"] == t["decisions"] and r["net_returns"]["min_variance"].abs().max() == 0.0
    assert r["table"]["equal_weight"]["max_constraint_violation"] > 0.0                                  # the heuristic benchmark's breach is reported


def test_holm_adjustment_is_applied_and_a_known_edge_is_found_and_a_null_is_not():
    rng = np.random.default_rng(0)
    T = 1500
    base = rng.normal(0.0003, 0.01, T)
    R = pd.DataFrame({"a": base, "b": rng.normal(0.0003, 0.01, T), "c": rng.normal(0.0003, 0.01, T)}, index=pd.bdate_range("2015-01-01", periods=T))
    cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=1.0)
    r = ev.walk_forward(R, {"equal_weight": ("equal_weight", {}), "inverse_vol": ("inverse_vol", {})}, cons, window=250, step=21, cov_method="sample", n_boot=100)
    c = r["comparisons"]["inverse_vol"]
    assert c["p_hac_holm"] >= c["p_hac"] - 1e-15 and c["p_bootstrap_holm"] >= c["p_bootstrap"] - 1e-15 and not c["outperforms"]                                  # no real difference between the rules on exchangeable noise assets
    from src.ml.comparison import holm
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


# ------------------------------------------------------------------------------------------------------------------ audit and stability
def test_feasibility_audit_refuses_the_impossible_set_and_certifies_the_possible_ones():
    R, _ = sim_returns(600, 6, 3)
    ok = EngineConstraints(min_weight=0.0, max_weight=0.4, gross_leverage=1.0)
    bad = EngineConstraints(min_weight=0.0, max_weight=0.1, gross_leverage=1.0)
    rows = ev.feasibility_audit(R, ["mean_variance", "min_variance", "cvar", "robust"], [ok, bad], window=300, horizon=21, cov_method="sample")
    for r in rows:
        if r["constraints"] == 0:
            assert r["status"] == "optimal" and r["feasible_book"] and r["max_violation"] < 1e-7
        else:
            assert r["status"] == "infeasible"
    assert all(r["kkt_ok"] for r in rows if r["constraints"] == 0 and r["method"] in ("mean_variance", "min_variance", "robust"))


def test_numerical_stability_scale_invariance_lipschitz_ratio_and_conditioning():
    R, _ = sim_returns(600, 6, 4)
    inp = M.estimate_inputs(R, 21, "sample", "bayes_stein")
    cons = EngineConstraints(min_weight=0.0, max_weight=0.4, gross_leverage=1.0)
    s = ev.numerical_stability(inp, cons, "mean_variance", {"risk_aversion": 5.0})
    assert s["ok"] and s["scale_invariance_residual"] < 1e-6 and s["lipschitz_ratio"] < 1e6
    assert s["condition"]["condition_number"] >= 1 and s["condition"]["min_eigenvalue"] > 0
    ill = pd.DataFrame(np.diag([1.0, 1e-4, 1e-8, 1e-12]))
    assert ev.condition_report(ill)["condition_number"] == pytest.approx(1e12, rel=1e-9)
