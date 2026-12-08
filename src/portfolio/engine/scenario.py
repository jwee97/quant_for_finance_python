"""Scenario-based allocation under the engine's constraints: CVaR, drawdown (CDaR, maximum drawdown) and Wasserstein-robust CVaR, each a linear programme solved exactly by HiGHS.

The existing modules (:mod:`src.portfolio.cvar_optimize`, :mod:`.drawdown`, :mod:`.robust_wasserstein`) solve the same programmes with box bounds only (or a group cap). Here the constraint rows of
:mod:`.core` (leverage, turnover, liquidity, borrow, factor bands, margin, groups, per-name bounds) are shared, so a CVaR book can be held to the same limits as a mean-variance book; the tests check
that on the common subset the optimum equals the existing solvers' to solver tolerance.

**Programmes** (scenario matrix ``R`` of ``S`` rows of period returns, loss ``-R w``, ``beta = 1 - alpha``):

* CVaR (Rockafellar and Uryasev 2000): ``min  z + (1 / (beta S)) sum_s u_s``  with ``u_s >= -r_s'w - z``, ``u >= 0``. At the optimum the objective equals the empirical CVaR of the returned weights, which
  :func:`scenario_cvar` recomputes independently (strong duality; checked).
* CDaR (Chekhlov, Uryasev and Zabarankin 2005): with the uncompounded cumulative return ``y_t = sum_(s<=t) r_s'w`` and its running peak ``m_t = max(0, y_1..y_t)``, the drawdown is ``m_t - y_t`` and
  ``CDaR_alpha = min zeta + (1/(beta T)) sum_t p_t``  with ``p_t >= m_t - y_t - zeta``; the LP carries ``m_t >= y_t``, ``m_t >= m_(t-1)``, ``m_t >= 0`` (minimising pushes ``m`` down to the running maximum).
  ``alpha -> 1`` is the maximum drawdown (``kind='maxdd'``: one variable ``D >= m_t - y_t``). Rows must be in TIME ORDER.
* Wasserstein DRO (Mohajerin Esfahani and Kuhn 2018, Blanchet-Murthy duality; as implemented in :mod:`.robust_wasserstein`): the worst case of the CVaR over a type-1 Wasserstein ball of radius ``eps``
  around the empirical distribution is ``CVaR_emp(w) + eps ||w||_2 / beta`` for a loss linear in the returns; the norm is handled by Kelley cutting planes ``s >= v_k'w`` with ``||v_k|| = 1``.

An optional expected-return term ``- theta * mu'w`` (``theta = 0`` is the pure risk minimiser) and a return floor ``mu'w >= target`` are available; trading costs and borrow costs of :class:`.core.Objective`
enter linearly.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from .core import EngineConstraints, Objective, System, build_system, constraint_residuals, diagnose_infeasibility, feasible_point

KINDS = ("cvar", "cdar", "maxdd", "dro_cvar")


def scenario_cvar(w, scenarios, alpha: float = 0.95) -> float:
    """Empirical CVaR of the loss ``-R w`` at level ``alpha`` in the Rockafellar-Uryasev form (a fractional tail is weighted correctly)."""
    loss = -(np.asarray(scenarios, float) @ np.asarray(w, float))
    beta = 1.0 - alpha
    tau = np.quantile(loss, alpha, method="higher")
    return float(tau + np.maximum(loss - tau, 0.0).sum() / (beta * len(loss)))


def drawdown_path(w, scenarios) -> np.ndarray:
    """``max(0, running max of y) - y`` for the uncompounded cumulative return ``y`` of the weights."""
    y = np.cumsum(np.asarray(scenarios, float) @ np.asarray(w, float))
    return np.maximum.accumulate(np.maximum(y, 0.0)) - y


def scenario_cdar(w, scenarios, alpha: float = 0.95) -> float:
    d = drawdown_path(w, scenarios)
    beta = 1.0 - alpha
    zeta = np.quantile(d, alpha, method="higher")
    return float(zeta + np.maximum(d - zeta, 0.0).sum() / (beta * len(d)))


def _split_rows(sys_: System, extra: int):
    """The system rows as sparse ``A_ub x <= b_ub`` and ``A_eq x = b_eq`` over ``nv + extra`` columns."""
    ub_rows, ub_rhs, eq_rows, eq_rhs = [], [], [], []
    for r in range(len(sys_.lo)):
        lo, hi = sys_.lo[r], sys_.hi[r]
        row = np.concatenate([sys_.A[r], np.zeros(extra)])
        if np.isfinite(lo) and np.isfinite(hi) and abs(hi - lo) < 1e-12:
            eq_rows.append(row)
            eq_rhs.append(lo)
            continue
        if np.isfinite(hi):
            ub_rows.append(row)
            ub_rhs.append(hi)
        if np.isfinite(lo):
            ub_rows.append(-row)
            ub_rhs.append(-lo)
    return ub_rows, ub_rhs, eq_rows, eq_rhs


def solve_scenario(kind: str, scenarios, assets, cons: EngineConstraints | None = None, *, alpha: float = 0.95, mu: pd.Series | None = None, theta: float = 0.0, target_return: float | None = None,
                   w0: pd.Series | None = None, linear_cost: float | pd.Series = 0.0, borrow_cost: float | pd.Series = 0.0, eps: float = 0.0, max_cuts: int = 80, tol: float = 1e-9) -> dict:
    """Solve one scenario programme. ``scenarios``: ``S x n`` period returns (time order for ``cdar`` / ``maxdd``). Returns a dict with ``status`` (``optimal`` / ``infeasible`` / ``failed``), ``weights``,
    the risk value recomputed from the weights (``risk``), the LP objective, the residuals of every constraint family and, for ``dro_cvar``, the worst-case CVaR and the cutting-plane gap."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    t0 = time.perf_counter()
    assets = list(assets)
    n = len(assets)
    R = np.asarray(scenarios, dtype=float)
    if R.ndim != 2 or R.shape[1] != n:
        raise ValueError("scenarios must be a matrix with one column per asset")
    if not np.isfinite(R).all():
        raise ValueError("scenarios contain missing or infinite values")
    S = R.shape[0]
    if S < 30:
        raise ValueError(f"need at least 30 scenario rows, got {S}")
    if not 0.0 < alpha < 1.0 or eps < 0 or theta < 0:
        raise ValueError("alpha must be in (0, 1); eps and theta are not negative")
    cons = cons or EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None)
    w0v = np.zeros(n) if w0 is None else w0.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    obj = Objective(cov=pd.DataFrame(np.eye(n), index=assets, columns=assets), mu=mu, risk_aversion=0.0, w0=pd.Series(w0v, index=assets), linear_cost=linear_cost, borrow_cost=borrow_cost)
    sys_ = build_system(assets, cons, obj, w0v)
    beta = 1.0 - alpha
    nv = sys_.nv
    mu_v = np.zeros(n) if mu is None else mu.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    # base cost on the system variables: costs of trading and borrowing
    c_sys = np.zeros(nv)
    c_sys[:n] -= theta * mu_v
    if "v" in sys_.layout:
        c_sys[sys_.layout["v"]] += obj.vec("linear_cost", assets)
    if "s" in sys_.layout:
        c_sys[sys_.layout["s"]] += obj.vec("borrow_cost", assets)
    # extra variables and rows per kind
    ub_rows, ub_rhs, eq_rows, eq_rhs = [], [], [], []
    if kind in ("cvar", "dro_cvar"):
        extra = 1 + S + (1 if kind == "dro_cvar" else 0)                            # z, u_s, (s)
        c_extra = np.concatenate([[1.0], np.full(S, 1.0 / (beta * S)), [eps / beta] if kind == "dro_cvar" else []])
        A_scen = sparse.hstack([sparse.csr_matrix(-R), sparse.csr_matrix((S, nv - n)), -sparse.csr_matrix(np.ones((S, 1))), -sparse.identity(S, format="csr"),
                                sparse.csr_matrix((S, extra - 1 - S))], format="csr")    # -r'w - z - u <= 0
        bounds_extra = [(None, None)] + [(0, None)] * S + ([(0, None)] if kind == "dro_cvar" else [])
    elif kind == "cdar":
        extra = 1 + S + S + S                                                       # zeta, p_t, m_t, (y_t folded into rows)
        c_extra = np.concatenate([[1.0], np.full(S, 1.0 / (beta * S)), np.zeros(S), np.zeros(S)])
        bounds_extra = [(None, None)] + [(0, None)] * S + [(0, None)] * S + [(None, None)] * S      # y_t is free
    else:
        extra = 1 + S + S                                                           # D, m_t, y_t
        c_extra = np.concatenate([[1.0], np.zeros(S), np.zeros(S)])
        bounds_extra = [(None, None)] + [(0, None)] * S + [(None, None)] * S
    sub_ub, sub_rhs, sub_eq, sub_eqr = _split_rows(sys_, extra)
    ub_rows += sub_ub
    ub_rhs += sub_rhs
    eq_rows += sub_eq
    eq_rhs += sub_eqr
    if target_return is not None:
        row = np.zeros(nv + extra)
        row[:n] = -mu_v
        ub_rows.append(row)
        ub_rhs.append(-float(target_return))
    cost = np.concatenate([c_sys, c_extra])
    A_ub_extra = []
    if kind in ("cdar", "maxdd"):
        cum = np.cumsum(R, axis=0)                                                   # y_t = cum_t' w
        base = nv + 1                                                                # first column after zeta / D
        pcols = base if kind == "cdar" else None
        mc = base + (S if kind == "cdar" else 0)                                     # m_t columns
        yc = mc + S                                                                  # y_t columns
        rows_eq = []
        for t in range(S):                                                           # y_t - cum_t'w = 0
            r = np.zeros(nv + extra)
            r[:n] = -cum[t]
            r[yc + t] = 1.0
            eq_rows.append(r)
            eq_rhs.append(0.0)
        for t in range(S):
            r = np.zeros(nv + extra)                                                  # y_t - m_t <= 0
            r[yc + t] = 1.0
            r[mc + t] = -1.0
            ub_rows.append(r)
            ub_rhs.append(0.0)
            if t > 0:
                r = np.zeros(nv + extra)                                              # m_(t-1) - m_t <= 0
                r[mc + t - 1] = 1.0
                r[mc + t] = -1.0
                ub_rows.append(r)
                ub_rhs.append(0.0)
            r = np.zeros(nv + extra)                                                  # m_t - y_t - zeta - p_t <= 0   (or - D <= 0)
            r[mc + t] = 1.0
            r[yc + t] = -1.0
            r[nv] = -1.0
            if kind == "cdar":
                r[pcols + t] = -1.0
            else:
                r[nv] = -1.0
            ub_rows.append(r)
            ub_rhs.append(0.0)
        if kind == "maxdd":
            pass
        # m_t >= 0 is in the bounds (the starting equity is a peak)
    if not ub_rows and not eq_rows:
        raise ValueError("no constraints")
    A_eq = sparse.csr_matrix(np.array(eq_rows)) if eq_rows else None
    bounds = [(None, None)] * nv + bounds_extra
    ok, _, msg = feasible_point(sys_)
    if not ok:
        return {"status": "infeasible", "weights": None, "reason": "no book satisfies the constraints: " + msg, "infeasibility": diagnose_infeasibility(sys_), "solver": {"method": "highs (feasibility)"}}
    cuts = [np.full(n, 1.0 / np.sqrt(n))]
    gap, res, w = float("inf"), None, None
    for it in range(max_cuts if kind == "dro_cvar" and eps > 0 else 1):
        rows = list(ub_rows)
        rhs = list(ub_rhs)
        if kind == "dro_cvar":
            for v in cuts:
                r = np.zeros(nv + extra)
                r[:n] = v
                r[-1] = -1.0                                                         # v'w - s <= 0
                rows.append(r)
                rhs.append(0.0)
        A = sparse.vstack([sparse.csr_matrix(np.array(rows)), A_scen]).tocsr() if kind in ("cvar", "dro_cvar") else sparse.csr_matrix(np.array(rows))
        b = np.concatenate([np.array(rhs), np.zeros(S)]) if kind in ("cvar", "dro_cvar") else np.array(rhs)
        res = linprog(cost, A_ub=A, b_ub=b, A_eq=A_eq, b_eq=np.array(eq_rhs) if eq_rows else None, bounds=bounds, method="highs")
        if not res.success:
            return {"status": "failed", "weights": None, "reason": f"the linear programme failed: {str(res.message).strip()}", "solver": {"method": "highs", "status": int(res.status)}}
        w = res.x[:n]
        if kind != "dro_cvar" or eps == 0.0:
            gap = 0.0
            break
        s_val, norm = float(res.x[-1]), float(np.linalg.norm(w))
        gap = (norm - s_val) * eps / beta
        if norm - s_val <= tol * max(norm, 1.0):
            break
        cuts.append(w / norm)
    x = res.x[:nv]
    wv = np.where(np.abs(w) < 1e-11, 0.0, w)
    out = {"status": "optimal", "weights": pd.Series(wv, index=assets), "lp_objective": float(res.fun), "residuals": constraint_residuals(sys_, x),
           "solver": {"method": "highs (linear programme)", "kind": kind, "seconds": time.perf_counter() - t0, "scenarios": S, "variables": int(nv + extra), "cuts": len(cuts) if kind == "dro_cvar" else 0}}
    out["cvar"] = scenario_cvar(wv, R, alpha)
    out["cdar"] = scenario_cdar(wv, R, alpha)
    out["max_drawdown"] = float(drawdown_path(wv, R).max())
    out["expected_return"] = float(mu_v @ wv)
    if kind == "dro_cvar":
        out["worst_case_cvar"] = out["cvar"] + eps * float(np.linalg.norm(wv)) / beta
        out["cutting_plane_gap"] = max(float(gap), 0.0)
    return out
