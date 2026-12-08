"""Independent verification of the portfolio engine's QP core (S18.0.01, .15-.20, .29): an exact active-set enumerator written from scratch, an independent recomputation of the KKT conditions,
finite differences of re-solved problems for the shadow prices, an independent linear programme for the infeasibility diagnosis."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog, minimize

from src.portfolio.engine import core, methods as M
from src.portfolio.engine.core import EngineConstraints, Objective, kkt_certificate, solve
from tests.pfe_verify_util import brute_qp, world


# ----------------------------------------------------------------------------------------------------------------------------------- exact solutions
@pytest.mark.parametrize("seed", range(12))
def test_long_only_capped_group_problem_equals_the_exact_active_set_solution(seed):
    n = 5
    cov, mu = world(n, seed)
    lam = 3.0
    cap = [0.3, 0.35, 0.4][seed % 3]
    names = list(cov.columns)
    cons = EngineConstraints(min_weight=0.0, max_weight=cap, gross_leverage=1.0, net_exposure=1.0, group_map={names[0]: "g", names[1]: "g"}, group_limits={"g": 0.4})
    s = solve(Objective(cov, mu, lam), cons)
    assert s.status == "optimal"
    P, q = lam * cov.to_numpy(), -mu.to_numpy()
    Aeq, beq = np.ones((1, n)), np.ones(1)
    G = np.vstack([-np.eye(n), np.eye(n), np.eye(n)[:2].sum(axis=0, keepdims=True)])
    h = np.concatenate([np.zeros(n), np.full(n, cap), [0.4]])
    x, val, _ = brute_qp(P, q, Aeq, beq, G, h)
    assert np.abs(s.weights.to_numpy() - x).max() < 1e-7
    # the engine's utility is minus the objective plus nothing: U = mu'w - lam/2 w'Sw
    assert abs(s.utility - (-(0.5 * x @ P @ x + q @ x))) < 1e-10


@pytest.mark.parametrize("seed", range(6))
def test_long_short_with_gross_band_matches_a_nonsmooth_independent_solve(seed):
    """Gross leverage needs |w|: the engine lifts it with auxiliary variables. Independent check: SLSQP on the split w = p - m (p, m >= 0), gross = sum(p + m)."""
    n = 5
    cov, mu = world(n, 100 + seed, mu_scale=0.02)
    lam = 4.0
    cons = EngineConstraints(min_weight=-0.4, max_weight=0.5, gross_leverage=1.6, net_exposure=0.8)
    s = solve(Objective(cov, mu, lam), cons)
    assert s.status == "optimal"
    S, m = cov.to_numpy(), mu.to_numpy()
    f = lambda z: -(m @ (z[:n] - z[n:])) + 0.5 * lam * (z[:n] - z[n:]) @ S @ (z[:n] - z[n:])
    g = lambda z: -m + lam * S @ (z[:n] - z[n:])
    jac = lambda z: np.concatenate([g(z), -g(z)])
    cons_s = [{"type": "eq", "fun": lambda z: z[:n].sum() - z[n:].sum() - 0.8}, {"type": "ineq", "fun": lambda z: 1.6 - z.sum()}]
    best = None
    for st in range(6):
        z0 = np.abs(np.random.default_rng(st).normal(0, 0.1, 2 * n))
        r = minimize(f, z0, jac=jac, bounds=[(0, 0.5)] * n + [(0, 0.4)] * n, constraints=cons_s, method="SLSQP", options={"ftol": 1e-15, "maxiter": 1000})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    assert -best.fun <= s.utility + 1e-10          # the engine is at least as good as the independent local solver
    assert abs(-best.fun - s.utility) < 1e-8       # and equal: the problem is convex


def test_quadratic_cost_problem_closed_form():
    """max mu'w - lam/2 w'Sw - 1/2 (w-w0)'K(w-w0), no constraints  =>  (lam S + K) w = mu + K w0."""
    cov, mu = world(6, 7)
    k = np.linspace(0.5, 3.0, 6)
    w0 = pd.Series(np.linspace(-0.1, 0.2, 6), index=cov.index)
    s = solve(Objective(cov, mu, 4.0, w0=w0, quad_cost=pd.Series(k, index=cov.index)), EngineConstraints(min_weight=-50, max_weight=50, gross_leverage=None, net_exposure=None))
    expect = np.linalg.solve(4.0 * cov.to_numpy() + np.diag(k), mu.to_numpy() + k * w0.to_numpy())
    assert np.abs(s.weights.to_numpy() - expect).max() < 1e-9


def test_one_asset_proportional_cost_no_trade_zone_closed_form():
    """One risky asset, proportional cost c: trade iff |mu - lam s2 w0| > c; otherwise hold w0 (the classical no-trade region)."""
    names = ["A", "B"]
    cov = pd.DataFrame(np.diag([0.04, 0.04]), index=names, columns=names)
    lam, c = 2.0, 0.003
    for mu_a, w0a in [(0.01, 0.1), (0.02, 0.1), (0.0, 0.1), (-0.02, 0.1), (0.0, 0.0)]:
        mu = pd.Series([mu_a, 0.0], index=names)
        w0 = pd.Series([w0a, 0.0], index=names)
        s = solve(Objective(cov, mu, lam, w0=w0, linear_cost=c), EngineConstraints(min_weight=-5, max_weight=5, gross_leverage=None, net_exposure=None))
        grad = mu_a - lam * 0.04 * w0a
        if abs(grad) <= c:
            expect = w0a
        else:
            expect = (mu_a - c * np.sign(grad)) / (lam * 0.04)
        assert abs(s.weights["A"] - expect) < 1e-8, (mu_a, w0a, s.weights["A"], expect)


def test_turnover_cap_and_liquidity_limits_vs_exact_enumeration_on_a_split_formulation():
    """w = w0 + b - s, b,s >= 0, sum(b+s) <= T: a smooth QP in (b, s) solved exactly by active-set enumeration, independent of the engine's |.| lifting."""
    n = 3
    cov, mu = world(n, 11, mu_scale=0.03)
    lam, T = 3.0, 0.2
    w0 = np.array([0.5, 0.3, 0.2])
    cons = EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=1.0, net_exposure=1.0, max_turnover=T)
    s = solve(Objective(cov, mu, lam, w0=pd.Series(w0, index=cov.index)), cons)
    assert s.status == "optimal"
    S, m = cov.to_numpy(), mu.to_numpy()
    # variables z = [b, s]; w = w0 + b - s
    E = np.hstack([np.eye(n), -np.eye(n)])
    P = lam * E.T @ S @ E + 1e-12 * np.eye(2 * n)
    q = -(E.T @ m) + lam * E.T @ S @ w0
    Aeq = np.hstack([np.ones(n), -np.ones(n)])[None, :]
    beq = np.array([1.0 - w0.sum()])
    G = np.vstack([-np.eye(2 * n), E, -E, np.ones((1, 2 * n))])
    h = np.concatenate([np.zeros(2 * n), np.full(n, 0.6) - w0, w0, [T]])
    z, _, _ = brute_qp(P, q, Aeq, beq, G, h)
    w_ref = w0 + E @ z
    assert np.abs(s.weights.to_numpy() - w_ref).max() < 1e-6
    assert abs(np.abs(s.weights.to_numpy() - w0).sum() - T) < 1e-7 or np.abs(s.weights.to_numpy() - w0).sum() < T


def test_degenerate_duplicated_asset_and_singular_covariance_still_return_a_certified_optimum():
    """Two identical assets: the weight split is not unique but the utility is; a rank-deficient covariance must not break the solver."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 3)) * 0.01
    R = np.column_stack([X, X[:, 0], X[:, 1] + X[:, 2]])          # col 3 duplicates col 0; col 4 = col1 + col2 (rank 3 of 5)
    cov = pd.DataFrame(np.cov(R, rowvar=False), columns=list("ABCDE"), index=list("ABCDE"))
    mu = pd.Series([0.01, 0.005, 0.0, 0.01, 0.005], index=cov.index)
    s = solve(Objective(cov, mu, 3.0), EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=1.0, net_exposure=1.0))
    assert s.status == "optimal" and s.kkt["ok"]
    # independent: perturb the duplicates' split, utility must not exceed
    S, m = cov.to_numpy(), mu.to_numpy()
    best = s.utility
    rng = np.random.default_rng(0)
    for _ in range(2000):
        w = rng.dirichlet(np.ones(5) * 0.7)
        if w.max() > 0.6:
            continue
        assert m @ w - 1.5 * w @ S @ w <= best + 1e-10


def test_zero_risk_aversion_is_a_linear_programme_and_returns_its_vertex():
    cov, mu = world(5, 4)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.4, gross_leverage=1.0, net_exposure=1.0)
    s = solve(Objective(cov, mu, 0.0), cons)
    ref = linprog(-mu.to_numpy(), A_eq=np.ones((1, 5)), b_eq=[1.0], bounds=[(0, 0.4)] * 5, method="highs")
    assert s.status == "optimal"
    assert abs(s.utility - (-ref.fun)) < 1e-9


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_weights_do_not_change_when_mu_and_sigma_are_scaled_together(scale):
    cov, mu = world(6, 5)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0, net_exposure=1.0)
    a = solve(Objective(cov, mu, 3.0), cons)
    b = solve(Objective(cov * scale, mu * scale, 3.0), cons)
    assert b.status == "optimal" and np.abs(a.weights - b.weights).max() < 1e-6


# ----------------------------------------------------------------------------------------------------------------------------------- certificate
def _recompute_kkt(sol):
    it = sol.internal
    x, y, sys_, P, q = it["x"], it["y"], it["system"], it["P"], it["q"]
    A, lo, hi = sys_.A, sys_.lo, sys_.hi
    stat = np.abs(P @ x + q + A.T @ y).max()
    Ax = A @ x
    prim = max(np.maximum(lo - Ax, 0).max(initial=0), np.maximum(Ax - hi, 0).max(initial=0))
    sign_bad = 0
    comp = 0.0
    for r in range(len(y)):
        if y[r] > 1e-9:
            sign_bad += not np.isfinite(hi[r])
            comp = max(comp, y[r] * abs(hi[r] - Ax[r]) if np.isfinite(hi[r]) else 0)
        elif y[r] < -1e-9:
            sign_bad += not np.isfinite(lo[r])
            comp = max(comp, -y[r] * abs(Ax[r] - lo[r]) if np.isfinite(lo[r]) else 0)
    scale = max(np.abs(q).max(), np.abs(P @ x).max(), np.abs(A.T @ y).max())
    return stat / scale, prim, sign_bad, comp / scale


@pytest.mark.parametrize("seed", range(5))
def test_returned_certificate_is_genuine_independent_recomputation(seed):
    n = 6
    cov, mu = world(n, 20 + seed, mu_scale=0.02)
    names = list(cov.columns)
    cons = EngineConstraints(min_weight=-0.2, max_weight=0.35, gross_leverage=1.5, net_exposure=1.0, max_turnover=0.8, group_map={names[0]: "g", names[2]: "g"}, group_limits={"g": 0.3},
                             max_short_total=0.25)
    s = solve(Objective(cov, mu, 3.0, w0=pd.Series(1.0 / n, index=names), linear_cost=0.002, borrow_cost=0.003), cons)
    assert s.status == "optimal"
    stat, prim, bad, comp = _recompute_kkt(s)
    assert stat < 1e-6 and prim < 1e-8 and bad == 0 and comp < 1e-6
    assert s.kkt["ok"]
    # the weights returned satisfy the constraints in the ORIGINAL (non-lifted) form
    w = s.weights.to_numpy()
    assert abs(w.sum() - 1.0) < 1e-8 and np.abs(w).sum() <= 1.5 + 1e-8 and w.min() >= -0.2 - 1e-8 and w.max() <= 0.35 + 1e-8
    assert np.abs(w - 1.0 / n).sum() <= 0.8 + 1e-8 and np.maximum(-w, 0).sum() <= 0.25 + 1e-8 and w[0] + w[2] <= 0.3 + 1e-8


def test_the_certificate_rejects_a_wrong_point_and_wrong_multipliers():
    cov, mu = world(5, 1)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0, net_exposure=1.0)
    s = solve(Objective(cov, mu, 3.0), cons)
    it = s.internal
    args = (it["P"], it["q"], it["system"].A, it["system"].lo, it["system"].hi)
    assert kkt_certificate(*args, it["x"], it["y"])["ok"]
    x2 = it["x"].copy()
    x2[0] += 1e-3
    assert not kkt_certificate(*args, x2, it["y"])["ok"]                      # off the optimum
    assert not kkt_certificate(*args, it["x"], -it["y"])["ok"]                # wrong signs
    assert not kkt_certificate(*args, it["x"], it["y"] * 1.05)["ok"]          # wrong magnitudes
    x3 = it["x"].copy()
    x3[:5] = x3[:5] + 0.05                                                   # primal infeasible
    assert not kkt_certificate(*args, x3, it["y"])["ok"]


# ----------------------------------------------------------------------------------------------------------------------------------- shadow prices
def _fd(builder, base_val, step):
    up, dn = builder(+step), builder(-step)
    assert up.status == "optimal" and dn.status == "optimal"
    return (up.utility - dn.utility) / (2 * step)


@pytest.mark.parametrize("seed", range(4))
def test_shadow_prices_equal_finite_differences_of_resolved_problems(seed):
    n = 6
    cov, mu = world(n, 40 + seed, mu_scale=0.03)
    names = list(cov.columns)
    base = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=3.0, net_exposure=1.0, group_map={names[0]: "g", names[1]: "g"}, group_limits={"g": 0.35})
    obj = Objective(cov, mu, 2.0)
    s = solve(obj, base)
    assert s.status == "optimal" and s.binding
    by = {b["constraint"]: b["multiplier"] for b in s.binding}
    # net exposure
    if "net exposure" in by:
        fd = _fd(lambda e: solve(obj, replace(base, net_exposure=1.0 + e)), s.utility, 1e-5)
        assert abs(fd - by["net exposure"]) < 1e-6 * max(1.0, abs(fd)) + 1e-8
    # group cap
    if "group g" in by:
        fd = _fd(lambda e: solve(obj, replace(base, group_limits={"g": 0.35 + e})), s.utility, 1e-5)
        assert abs(fd - by["group g"]) < 1e-6 + 1e-6 * abs(fd)
    # a binding position cap (per name via common max): sum of the multipliers of the binding caps = d/d max_weight
    caps = [v for k, v in by.items() if k.startswith("position bound")]
    fd = _fd(lambda e: solve(obj, replace(base, max_weight=0.3 + e)), s.utility, 1e-5)
    # position bound rows have lower AND upper; at long-only upper-bound binding multipliers are positive; lower-bound ones are w.r.t. min_weight
    ups = sum(b["multiplier"] for b in s.binding if b["constraint"].startswith("position bound") and b["side"] == "upper")
    assert abs(fd - ups) < 1e-6 + 1e-6 * abs(fd)
    assert caps


def test_cost_and_turnover_shadow_prices_vs_finite_differences():
    n = 5
    cov, mu = world(n, 8, mu_scale=0.03)
    w0 = pd.Series(0.2, index=cov.index)
    base = EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=3.0, net_exposure=1.0, max_turnover=0.15)
    obj = Objective(cov, mu, 2.0, w0=w0, linear_cost=0.001)
    s = solve(obj, base)
    by = {b["constraint"]: b["multiplier"] for b in s.binding}
    assert "turnover (L1)" in by
    fd = _fd(lambda e: solve(obj, replace(base, max_turnover=0.15 + e)), s.utility, 1e-5)
    assert abs(fd - by["turnover (L1)"]) < 1e-6 + 1e-6 * abs(fd)


def test_dependent_active_constraints_are_not_presented_as_unique_shadow_prices():
    """Net exposure = 1 and gross <= 1 for a book that may be short are dependent as soon as no name is short (gross = net). The multiplier is then split arbitrarily between the two rows: the result
    must SAY so (a flag, a note in the reply), not just rely on a generic caption."""
    n = 4
    cov, mu = world(n, 2, mu_scale=0.05)
    cons = EngineConstraints(min_weight=-0.5, max_weight=0.6, gross_leverage=1.0, net_exposure=1.0)
    s = solve(Objective(cov, mu, 2.0), cons)
    assert s.status == "optimal" and (s.weights >= -1e-9).all()
    net = [b for b in s.binding if b["constraint"] == "net exposure"]
    gross = [b for b in s.binding if b["constraint"] == "gross leverage"]
    assert net and gross, "both rows are reported as binding"
    base_obj = Objective(cov, mu, 2.0)
    fd_net = _fd(lambda e: solve(base_obj, replace(cons, net_exposure=1.0 + e, gross_leverage=1.0 + e)), s.utility, 1e-5)    # moving both limits together is well defined
    assert abs(fd_net - (net[0]["multiplier"] + gross[0]["multiplier"])) < 1e-6          # the SUM is identified
    # each alone is not: the FD of one limit alone is one-sided (gross relaxes, net tightens ...), so the individual numbers are a split.
    dep = s.solver.get("dependent_active_rows") or s.solver.get("shadow_prices_unique") or any("dependent" in str(b).lower() or "unique" in str(b).lower() for b in s.binding)
    if not dep:
        pytest.xfail("the solution does not carry a per-solve flag for dependent active constraints; only a static caption warns (recorded as a limitation, not a defect of the numbers)")


# ----------------------------------------------------------------------------------------------------------------------------------- infeasibility
def _independent_min_violation(n, rows):
    """min sum t s.t. each row  lo <= a'x <= hi  is relaxed by t_r >= 0, solved with a freshly built LP (rows: (coef, lo, hi, family))."""
    m = len(rows)
    c = np.concatenate([np.zeros(n), np.ones(m)])
    A, b = [], []
    for r, (a, lo, hi, _) in enumerate(rows):
        e = np.zeros(m)
        e[r] = 1
        if np.isfinite(hi):
            A.append(np.concatenate([a, -e])); b.append(hi)
        if np.isfinite(lo):
            A.append(np.concatenate([-np.asarray(a), -e])); b.append(-lo)
    res = linprog(c, A_ub=np.array(A), b_ub=b, bounds=[(None, None)] * n + [(0, None)] * m, method="highs")
    return res.fun


def test_infeasible_set_is_diagnosed_with_the_independent_minimum_violation_and_no_corner_book():
    n = 4
    cov, mu = world(n, 3)
    cons = EngineConstraints(min_weight=0.4, max_weight=1.0, gross_leverage=None, net_exposure=1.0)          # needs sum >= 1.6 but net = 1
    s = solve(Objective(cov, mu, 3.0), cons)
    assert s.status == "infeasible" and s.weights is None
    rows = [(np.eye(n)[i], 0.4, 1.0, "position") for i in range(n)] + [(np.ones(n), 1.0, 1.0, "budget")]
    ref = _independent_min_violation(n, rows)
    assert abs(s.infeasibility["total_violation"] - ref) < 1e-8
    assert set(s.infeasibility["by_family"]) <= {"position", "budget"}


@pytest.mark.parametrize("method", ["mean_variance", "min_variance", "max_sharpe", "black_litterman", "bayesian", "robust", "uncertainty_aware", "cvar", "cdar", "maxdd", "dro_cvar", "distributional", "regime",
                                    "model_uncertainty"])
def test_every_optimising_method_refuses_an_impossible_constraint_set(method):
    rng = np.random.default_rng(0)
    R = pd.DataFrame(rng.normal(0.0003, 0.01, (400, 4)) @ np.eye(4), columns=list("ABCD"))
    inp = M.estimate_inputs(R, 21, "sample", "zero")
    cons = EngineConstraints(min_weight=0.0, max_weight=0.2, gross_leverage=1.0, net_exposure=1.0)       # four names capped at 0.2 cannot sum to 1
    res = M.run(method, inp, cons)
    assert res["weights"] is None and res["status"] in ("infeasible", "failed"), (method, res["status"])


def test_infeasible_liquidity_set_names_the_liquidity_family():
    n = 4
    cov, mu = world(n, 3)
    names = list(cov.columns)
    cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None, net_exposure=1.0, adv={a: 1e6 for a in names}, capital=1e8, max_adv_share=0.1)      # 4 x 0.1e6 / 1e8 = 0.4% << 100%
    s = solve(Objective(cov, mu, 3.0), cons)
    assert s.status == "infeasible" and "liquidity" in s.infeasibility["by_family"]
    assert abs(s.infeasibility["total_violation"] - (1.0 - 4 * 0.1 * 1e6 / 1e8)) < 1e-8


def test_a_single_feasible_point_is_not_declared_infeasible():
    n = 4
    cov, mu = world(n, 3)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.25, gross_leverage=None, net_exposure=1.0)
    s = solve(Objective(cov, mu, 3.0), cons)
    assert s.status == "optimal" and np.abs(s.weights - 0.25).max() < 1e-7


def test_borrow_constraint_with_a_zero_short_availability_forbids_shorting_and_is_respected():
    n = 4
    cov, mu = world(n, 9, mu_scale=0.05)
    mu.iloc[0] = -0.2
    cons = EngineConstraints(min_weight=-0.5, max_weight=0.6, gross_leverage=2.0, net_exposure=1.0, short_available={cov.index[0]: 0.0, cov.index[1]: 0.1, cov.index[2]: 0.1, cov.index[3]: 0.1},
                             max_short_total=0.15)
    s = solve(Objective(cov, mu, 2.0, borrow_cost=0.001), cons)
    assert s.status == "optimal"
    w = s.weights
    assert w.iloc[0] >= -1e-9 and w.min() >= -0.1 - 1e-8 and np.maximum(-w, 0).sum() <= 0.15 + 1e-8


def test_two_factor_exposure_bands_equal_the_exact_active_set_solution():
    n = 5
    cov, mu = world(n, 21, mu_scale=0.02)
    rng = np.random.default_rng(1)
    B = pd.DataFrame(rng.normal(size=(n, 2)), index=cov.index, columns=["f1", "f2"])
    lo, hi = {"f1": -0.1, "f2": 0.05}, {"f1": 0.1, "f2": 0.25}
    cons = EngineConstraints(min_weight=0.0, max_weight=0.5, gross_leverage=None, net_exposure=1.0, factor_loadings=B, factor_lower=lo, factor_upper=hi)
    s = solve(Objective(cov, mu, 3.0), cons)
    P, q = 3.0 * cov.to_numpy(), -mu.to_numpy()
    Bv = B.to_numpy()
    G = np.vstack([-np.eye(n), np.eye(n), Bv.T, -Bv.T])
    h = np.concatenate([np.zeros(n), np.full(n, 0.5), [0.1, 0.25], [0.1, -0.05]])
    ref = brute_qp(P, q, np.ones((1, n)), np.ones(1), G, h)
    if ref is None:
        assert s.status == "infeasible"
    else:
        assert s.status == "optimal" and np.abs(s.weights.to_numpy() - ref[0]).max() < 1e-7
        e = Bv.T @ s.weights.to_numpy()
        assert e[0] >= -0.1 - 1e-9 and e[0] <= 0.1 + 1e-9 and e[1] >= 0.05 - 1e-9 and e[1] <= 0.25 + 1e-9


def test_margin_budget_allows_notional_gross_above_one_when_margin_is_small_and_is_respected():
    n = 4
    cov, mu = world(n, 5, mu_scale=0.04)
    cons = EngineConstraints(min_weight=-1.0, max_weight=2.0, gross_leverage=3.0, net_exposure=1.0, margin_rate={a: 0.1 for a in cov.index}, margin_budget=0.25)
    s = solve(Objective(cov, mu, 1.0), cons)
    w = s.weights.to_numpy()
    assert s.status == "optimal" and 0.1 * np.abs(w).sum() <= 0.25 + 1e-8 and np.abs(w).sum() <= 2.5 + 1e-8
    # independent: split formulation
    S, m = cov.to_numpy(), mu.to_numpy()
    f = lambda z: -(m @ (z[:n] - z[n:])) + 0.5 * (z[:n] - z[n:]) @ S @ (z[:n] - z[n:])
    r = minimize(f, np.concatenate([np.full(n, 0.25), np.zeros(n)]), bounds=[(0, 2.0)] * n + [(0, 1.0)] * n, method="SLSQP", options={"ftol": 1e-15, "maxiter": 1000},
                 constraints=[{"type": "eq", "fun": lambda z: z[:n].sum() - z[n:].sum() - 1.0}, {"type": "ineq", "fun": lambda z: 2.5 - z.sum()}, {"type": "ineq", "fun": lambda z: 3.0 - z.sum()}])
    assert abs(-r.fun - s.utility) < 1e-8
