"""Multi-period portfolio optimisation with trading costs (MASTER_SPEC section 18).

**Problem.**  Choose positions ``w_0, ..., w_(T-1)`` (``w_t`` held through period ``t``; ``w_(-1) = w0`` is the book held now) to maximise the total utility

    sum_t [ mu_t'w_t - (lambda/2) w_t'Sigma_t w_t - c'|w_t - w_(t-1)| - (1/2)(w_t - w_(t-1))' K (w_t - w_(t-1)) ]

for a **given path** of period expected returns ``mu_t`` and covariances ``Sigma_t`` (forecasts known at the decision date; the path is the plan, not a prediction that it will be realised). Trading now moves
the starting point of later trades, so a trade that looks too costly for one period alone can pay when the forecast persists, and a trade for a fast-decaying forecast should be smaller than the myopic one.

**Exact solutions.**

* *Quadratic costs, no constraints* (``c = 0``): dynamic programming. With ``V_t(x) = -(1/2) x'A_t x + b_t'x + const`` the value of arriving at period ``t`` holding ``x``, ``M_t = lambda Sigma_t + K + A_(t+1)``,
  ``w_t^*(x) = M_t^-1 (mu_t + b_(t+1) + K x)``, ``A_t = K - K M_t^-1 K`` and ``b_t = K M_t^-1 (mu_t + b_(t+1))`` with ``A_T = 0``, ``b_T = 0``. :func:`lq_dynamic_program` implements this backward
  recursion and the forward pass; the tests compare it with the normal equations of the stacked quadratic programme (an independent solve), and with the hand-derived one-asset, two-period solution.
* *Constraints and/or proportional costs*: the joint problem in ``(w_0..w_(T-1), v_0..v_(T-1))`` with ``v_t >= |w_t - w_(t-1)|`` is one convex quadratic programme with the constraint rows of
  :mod:`.core` repeated in every period and a turnover cap per period (:func:`multiperiod_qp`, solved by the primal-dual interior-point method with a KKT certificate). The participation limit refers to
  ``w_(t-1)`` which is a variable in later periods and is therefore refused here.

**Model-predictive control.**  :func:`mpc_step` solves the joint problem over a horizon ``H`` and returns the first trade only; repeated at each date with new forecasts it is the receding-horizon policy
(re-planning is what makes a plan made on forecasts survive forecast revisions). Its value over the myopic rule is a *model-based* statement; it is measured on simulated worlds with a known alpha process
in ``scripts/run_portfolio_studies.py`` and is not evidence about markets.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ...equity.qp import solve_qp_ipm
from .core import EngineConstraints, Objective, blas_serial, build_system, kkt_certificate


def lq_dynamic_program(mu_path, cov_path, risk_aversion: float, quad_cost, w0) -> dict:
    """Backward recursion of the module notes. ``mu_path`` is ``T x n``; ``cov_path`` a single ``n x n`` matrix or a list of ``T``; ``quad_cost`` the diagonal of ``K`` (vector or scalar) or a full matrix.
    Returns the optimal path (``T x n``), the feedback gains ``K_t, k_t`` (``w_t = G_t w_(t-1) + g_t``) and the optimal total utility."""
    mu = np.asarray(mu_path, dtype=float)
    T, n = mu.shape
    covs = [np.asarray(cov_path, dtype=float)] * T if np.asarray(cov_path).ndim == 2 else [np.asarray(c, dtype=float) for c in cov_path]
    K = np.diag(np.full(n, float(quad_cost))) if np.isscalar(quad_cost) else (np.diag(np.asarray(quad_cost, dtype=float)) if np.asarray(quad_cost).ndim == 1 else np.asarray(quad_cost, dtype=float))
    A, b = np.zeros((n, n)), np.zeros(n)
    G, g = [None] * T, [None] * T
    for t in range(T - 1, -1, -1):
        M = risk_aversion * covs[t] + K + A
        Minv = np.linalg.inv(M)
        G[t] = Minv @ K
        g[t] = Minv @ (mu[t] + b)
        A, b = K - K @ Minv @ K, K @ Minv @ (mu[t] + b)
    w_prev = np.asarray(w0, dtype=float)
    path = []
    for t in range(T):
        w_t = G[t] @ w_prev + g[t]
        path.append(w_t)
        w_prev = w_t
    path = np.array(path)
    return {"weights": path, "gain": G, "intercept": g, "utility": total_utility(path, mu, covs, risk_aversion, K, np.zeros(n), np.asarray(w0, dtype=float))}


def total_utility(path, mu_path, cov_path, risk_aversion: float, quad_cost, linear_cost, w0) -> float:
    """The multi-period objective at a path (``T x n``): a number any other allocator's path can be scored with."""
    W = np.asarray(path, dtype=float)
    mu = np.asarray(mu_path, dtype=float)
    T, n = W.shape
    covs = [np.asarray(cov_path, dtype=float)] * T if np.asarray(cov_path).ndim == 2 else [np.asarray(c, dtype=float) for c in cov_path]
    K = np.diag(np.full(n, float(quad_cost))) if np.isscalar(quad_cost) else (np.diag(np.asarray(quad_cost, dtype=float)) if np.asarray(quad_cost).ndim == 1 else np.asarray(quad_cost, dtype=float))
    c = np.full(n, float(linear_cost)) if np.isscalar(linear_cost) else np.asarray(linear_cost, dtype=float)
    prev = np.asarray(w0, dtype=float)
    total = 0.0
    for t in range(T):
        d = W[t] - prev
        total += float(mu[t] @ W[t] - 0.5 * risk_aversion * W[t] @ covs[t] @ W[t] - c @ np.abs(d) - 0.5 * d @ K @ d)
        prev = W[t]
    return total


def stacked_normal_equations(mu_path, cov_path, risk_aversion: float, quad_cost, w0) -> np.ndarray:
    """The unconstrained joint problem solved directly as one linear system (block tridiagonal Hessian): the independent check of :func:`lq_dynamic_program`."""
    mu = np.asarray(mu_path, dtype=float)
    T, n = mu.shape
    covs = [np.asarray(cov_path, dtype=float)] * T if np.asarray(cov_path).ndim == 2 else [np.asarray(c, dtype=float) for c in cov_path]
    K = np.diag(np.full(n, float(quad_cost))) if np.isscalar(quad_cost) else np.asarray(quad_cost, dtype=float) if np.asarray(quad_cost).ndim == 2 else np.diag(np.asarray(quad_cost, dtype=float))
    H = np.zeros((T * n, T * n))
    rhs = np.zeros(T * n)
    for t in range(T):
        sl = slice(t * n, (t + 1) * n)
        H[sl, sl] += risk_aversion * covs[t] + K
        rhs[sl] += mu[t]
        if t + 1 < T:
            nxt = slice((t + 1) * n, (t + 2) * n)
            H[sl, sl] += K                                               # the next period's cost term (w_(t+1) - w_t) puts K on w_t as well
            H[sl, nxt] -= K
            H[nxt, sl] -= K
    rhs[:n] += K @ np.asarray(w0, dtype=float)
    return np.linalg.solve(H, rhs).reshape(T, n)


def multiperiod_qp(mu_path, cov_path, cons: EngineConstraints | None, *, risk_aversion: float = 5.0, w0: pd.Series, linear_cost: float | pd.Series = 0.0, quad_cost: float | pd.Series = 0.0) -> dict:
    """The joint constrained problem of the module notes as one quadratic programme (interior point, KKT-certified). ``mu_path``: DataFrame ``T x n`` (columns = assets); ``cov_path``: one DataFrame or a
    list of ``T``. Per-period rows: position bounds, net exposure, gross, groups, factor bands, margin, borrow limits, per-period turnover cap."""
    assets = list(mu_path.columns)
    n = len(assets)
    T = len(mu_path)
    if T < 1 or T > 60:
        raise ValueError("the horizon is between 1 and 60 periods")
    cons = cons or EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None)
    if cons.max_participation is not None:
        raise ValueError("a participation limit refers to the book of the previous period, which is a variable here; use the one-period solver or a position-versus-volume limit")
    covs = [cov_path] * T if isinstance(cov_path, pd.DataFrame) else list(cov_path)
    from dataclasses import replace

    base_cons = replace(cons, max_turnover=None)
    c_vec = np.full(n, float(linear_cost)) if np.isscalar(linear_cost) else linear_cost.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    k_vec = np.full(n, float(quad_cost)) if np.isscalar(quad_cost) else quad_cost.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    w0v = w0.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    obj0 = Objective(cov=covs[0], risk_aversion=risk_aversion)
    sys0 = build_system(assets, base_cons, obj0, np.zeros(n))
    m0, nv0 = len(sys0.lo), sys0.nv
    need_v = bool((c_vec > 0).any()) or cons.max_turnover is not None
    per = nv0 + (n if need_v else 0)
    NV = T * per
    rows, lo, hi = [], [], []
    for t in range(T):
        off = t * per
        blk = np.zeros((m0, NV))
        blk[:, off:off + nv0] = sys0.A
        rows.append(blk)
        lo.append(sys0.lo)
        hi.append(sys0.hi)
    fam = [f for _ in range(T) for f in sys0.family]
    if need_v:
        for t in range(T):
            vo = t * per + nv0
            for i in range(n):
                r1, r2 = np.zeros(NV), np.zeros(NV)
                r1[vo + i], r1[t * per + i] = 1.0, -1.0                      # v - w_t + w_(t-1) >= 0
                r2[vo + i], r2[t * per + i] = 1.0, 1.0                       # v + w_t - w_(t-1) >= 0
                if t == 0:
                    lo1, lo2 = -w0v[i], w0v[i]
                else:
                    r1[(t - 1) * per + i] += 1.0
                    r2[(t - 1) * per + i] -= 1.0
                    lo1 = lo2 = 0.0
                rows += [r1[None, :], r2[None, :]]
                lo += [np.array([lo1]), np.array([lo2])]
                hi += [np.array([np.inf]), np.array([np.inf])]
                fam += ["aux", "aux"]
            if cons.max_turnover is not None:
                r = np.zeros(NV)
                r[vo:vo + n] = 1.0
                rows.append(r[None, :])
                lo.append(np.array([-np.inf]))
                hi.append(np.array([float(cons.max_turnover)]))
                fam.append("turnover")
    A, L, U = np.vstack(rows), np.concatenate(lo), np.concatenate(hi)
    # objective
    P = np.zeros((NV, NV))
    q = np.zeros(NV)
    K = np.diag(k_vec)
    for t in range(T):
        sl = slice(t * per, t * per + n)
        P[sl, sl] += risk_aversion * covs[t].to_numpy(dtype=float) + K
        q[sl] -= mu_path.iloc[t].to_numpy(dtype=float)
        if t == 0:
            q[sl] -= K @ w0v
        else:
            prev = slice((t - 1) * per, (t - 1) * per + n)
            P[prev, prev] += K
            P[sl, prev] -= K
            P[prev, sl] -= K
        if need_v:
            q[t * per + nv0:t * per + nv0 + n] += c_vec
    t0 = time.perf_counter()
    ok = True
    # feasibility by LP (same machinery as the single-period solver)
    from scipy.optimize import linprog

    ub, bub, eq, beq = [], [], [], []
    for r in range(len(L)):
        if np.isfinite(L[r]) and np.isfinite(U[r]) and abs(U[r] - L[r]) < 1e-12:
            eq.append(A[r]); beq.append(L[r]); continue
        if np.isfinite(U[r]):
            ub.append(A[r]); bub.append(U[r])
        if np.isfinite(L[r]):
            ub.append(-A[r]); bub.append(-L[r])
    lp = linprog(np.zeros(NV), A_ub=np.array(ub) if ub else None, b_ub=np.array(bub) if ub else None, A_eq=np.array(eq) if eq else None, b_eq=np.array(beq) if eq else None, bounds=[(None, None)] * NV,
                 method="highs")
    if lp.status == 2:
        return {"status": "infeasible", "reason": "no path satisfies the constraints from the current book: " + str(lp.message).strip(), "weights": None}
    with blas_serial(NV, 120):
        res = solve_qp_ipm(P, q, A=A, l=L, u=U, tol=1e-12)
    cert = kkt_certificate(P, q, A, L, U, res.x, res.y) if np.isfinite(res.x).all() else {"ok": False}
    if not res.ok or not cert["ok"]:
        return {"status": "failed", "reason": "the solver did not return a certified point (" + res.status + ")", "weights": None, "kkt": cert}
    x = res.x
    path = np.array([x[t * per:t * per + n] for t in range(T)])
    path[np.abs(path) < 1e-11] = 0.0
    mats = [c.to_numpy(dtype=float) for c in covs]
    util = total_utility(path, mu_path.to_numpy(dtype=float), mats, risk_aversion, k_vec, c_vec, w0v)
    viol = np.maximum(np.maximum(L - A @ x, A @ x - U), 0.0)
    return {"status": "optimal", "weights": pd.DataFrame(path, index=mu_path.index, columns=assets), "utility": util, "kkt": cert, "max_violation": float(viol.max(initial=0.0)),
            "solver": {"method": "interior point (primal-dual)", "iterations": int(res.iterations), "seconds": time.perf_counter() - t0, "variables": int(NV), "rows": int(len(L))}}


def myopic_path(mu_path, cov_path, cons: EngineConstraints | None, *, risk_aversion: float = 5.0, w0: pd.Series, linear_cost=0.0, quad_cost=0.0) -> pd.DataFrame:
    """The one-period-at-a-time policy: each period maximises only its own utility, starting from the previous period's book. Scored with :func:`total_utility` against the joint plan."""
    from .core import solve

    assets = list(mu_path.columns)
    covs = [cov_path] * len(mu_path) if isinstance(cov_path, pd.DataFrame) else list(cov_path)
    prev = w0.reindex(assets).fillna(0.0)
    rows = []
    for t in range(len(mu_path)):
        s = solve(Objective(cov=covs[t], mu=mu_path.iloc[t], risk_aversion=risk_aversion, w0=prev, linear_cost=linear_cost, quad_cost=quad_cost), cons)
        if s.status != "optimal":
            raise ValueError(f"period {t}: {s.reason or s.status}")
        rows.append(s.weights)
        prev = s.weights
    return pd.DataFrame(rows, index=mu_path.index)


def mpc_step(mu_forecast: pd.DataFrame, cov_path, cons: EngineConstraints | None, *, risk_aversion: float, w0: pd.Series, linear_cost=0.0, quad_cost=0.0) -> dict:
    """One receding-horizon decision: solve the joint problem over the forecast path ``mu_forecast`` (``H`` rows) and return only the first period's book."""
    out = multiperiod_qp(mu_forecast, cov_path, cons, risk_aversion=risk_aversion, w0=w0, linear_cost=linear_cost, quad_cost=quad_cost)
    if out["status"] != "optimal":
        return out
    return {**out, "first_period": out["weights"].iloc[0]}
