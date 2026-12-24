"""Marginal contributions and sensitivity analysis of a portfolio (MASTER_SPEC section 18).

**Marginal contribution to risk (MCR).**  For volatility ``sigma = sqrt(w'Sigma w)``: ``MCR_i = d sigma / d w_i = (Sigma w)_i / sigma`` and the contribution ``CTR_i = w_i MCR_i``; by Euler's theorem for a
function that is homogeneous of degree one, ``sum_i CTR_i = sigma`` (checked). For the empirical CVaR of a scenario matrix ``R`` the marginal contribution is the tail mean ``-E[r_i | tail]`` over the worst
``beta`` share of scenarios (with the fractional boundary scenario weighted as in the Rockafellar-Uryasev definition), and it also satisfies Euler's identity.

**Marginal contribution to return (MCRet).**  ``d (mu'w) / d w_i = mu_i`` and the contribution ``mu_i w_i``; the **marginal contribution to utility** ``mu_i - lambda (Sigma w)_i - (trading and borrow
cost slopes)`` is what the optimiser equalises: at an optimum it equals the sum of the multipliers of the constraints that touch name ``i`` (the stationarity condition; checked against the KKT multipliers of
:func:`.core.solve`). ``marginal_sharpe`` is ``d SR / d w_i = (mu_i - SR * MCR_i) / sigma`` for ``SR = mu'w / sigma`` (finite-difference checked).

**Sensitivity of the optimal book.**  At a solution with strictly complementary multipliers and independent active constraints the optimal point of the quadratic programme is a differentiable function of its
inputs and the implicit-function theorem gives the exact derivative from the KKT system of the active rows

    [ P  A_a' ] [dx]   [ -dq ]
    [ A_a  0  ] [dy] = [ db  ]

(:func:`weight_jacobian`: ``dw/d mu``, ``dw/d lambda`` and ``dw/d(limit of a row)``; checked against central finite differences of re-solved problems). Where an active row has a multiplier of zero
(weakly active) the derivative is one-sided and the report says so (``weakly_active``). :func:`grid_sensitivity` re-solves on a predeclared grid of scales and reports failures; :func:`bootstrap_dispersion`
re-estimates the inputs on resampled histories (a stationary bootstrap of rows, to keep some serial dependence) and reports the dispersion of the weights, which is the practical meaning of 'how much does
this book depend on the estimate'; :func:`stress_volatility` evaluates a book under a volatility scale and a correlation shock ``rho -> rho + s (1 - rho)``.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import itertools
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.linalg import lstsq

from .core import EngineConstraints, Objective, Solution, solve


def risk_decomposition(w, cov) -> dict:
    """``sigma``, ``MCR_i``, ``CTR_i`` and shares of volatility; ``sum CTR = sigma`` (Euler)."""
    wv = np.asarray(w, dtype=float)
    S = np.asarray(cov, dtype=float)
    var = float(wv @ S @ wv)
    sigma = float(np.sqrt(max(var, 0.0)))
    if sigma <= 1e-16:
        z = np.zeros_like(wv)
        return {"volatility": 0.0, "mcr": z, "ctr": z, "share": z, "euler_gap": 0.0}
    mcr = (S @ wv) / sigma
    ctr = wv * mcr
    return {"volatility": sigma, "mcr": mcr, "ctr": ctr, "share": ctr / sigma, "euler_gap": float(abs(ctr.sum() - sigma))}


def cvar_decomposition(w, scenarios, alpha: float = 0.95) -> dict:
    """Empirical CVaR of the loss ``-R w``, the marginal contribution of every asset (the tail mean of ``-r_i``) and its contributions; ``sum w_i MCVaR_i = CVaR`` (Euler)."""
    R = np.asarray(scenarios, dtype=float)
    wv = np.asarray(w, dtype=float)
    S = R.shape[0]
    beta = 1.0 - alpha
    k = beta * S
    loss = -(R @ wv)
    order = np.argsort(-loss, kind="stable")
    whole = int(np.floor(k + 1e-12))
    frac = k - whole
    weight = np.zeros(S)
    weight[order[:whole]] = 1.0
    if frac > 1e-12 and whole < S:
        weight[order[whole]] = frac
    weight /= k
    cvar = float(weight @ loss)
    mcvar = -(weight[:, None] * R).sum(axis=0)
    return {"cvar": cvar, "mcvar": mcvar, "contribution": wv * mcvar, "share": wv * mcvar / cvar if abs(cvar) > 1e-16 else np.zeros_like(wv), "euler_gap": float(abs((wv * mcvar).sum() - cvar)),
            "tail_scenarios": float(k)}


def marginal_contributions(w, mu, cov, risk_aversion: float = 0.0, linear_cost_slope=None, borrow_slope=None) -> pd.DataFrame:
    """One table: weight, MCR, risk contribution and share, MCRet (``mu_i``), return contribution, marginal Sharpe and marginal utility ``mu_i - lambda (Sigma w)_i`` (less the cost slopes when given)."""
    names = list(w.index) if isinstance(w, pd.Series) else [f"x{i}" for i in range(len(w))]
    wv = np.asarray(w, dtype=float)
    m = np.asarray(mu, dtype=float)
    S = np.asarray(cov, dtype=float)
    rd = risk_decomposition(wv, S)
    sigma = rd["volatility"]
    ret = float(m @ wv)
    sr = ret / sigma if sigma > 1e-16 else np.nan
    msr = (m - sr * rd["mcr"]) / sigma if sigma > 1e-16 else np.full_like(wv, np.nan)
    mu_util = m - risk_aversion * (S @ wv)
    if linear_cost_slope is not None:
        mu_util = mu_util - np.asarray(linear_cost_slope, dtype=float)
    if borrow_slope is not None:
        mu_util = mu_util + np.asarray(borrow_slope, dtype=float) * (wv < 0)
    return pd.DataFrame({"weight": wv, "mcr": rd["mcr"], "risk_contribution": rd["ctr"], "risk_share": rd["share"], "mcret": m, "return_contribution": m * wv, "marginal_sharpe": msr,
                         "marginal_utility": mu_util}, index=names)


# ------------------------------------------------------------------------------------------------------------------------------------------------
# exact derivative of the optimal book
# ------------------------------------------------------------------------------------------------------------------------------------------------
def weight_jacobian(sol: Solution, wrt: str = "mu", row: int | None = None, tol: float = 1e-7) -> dict:
    """Derivative of the optimal weights with respect to ``mu`` (matrix ``n x n``), ``risk_aversion`` (vector ``n``) or the limit of constraint row ``row`` (vector ``n``; ``row`` indexes the system's rows).
    Needs a solution of :func:`.core.solve`. The active set is the rows with a non-zero multiplier; rows at their bound with a zero multiplier are listed as weakly active (one-sided derivatives)."""
    if sol.status != "optimal" or not sol.internal:
        raise ValueError("a certified solution is needed")
    it = sol.internal
    x, y, sys_, P = it["x"], it["y"], it["system"], it["P"]
    n = len(it["assets"])
    nv = sys_.nv
    ysc = max(np.abs(y).max(initial=0.0), 1e-300)
    strong = np.where(np.abs(y) > 1e-6 * ysc)[0]
    Ax = sys_.A @ x
    at_bound = np.where((np.minimum(sys_.hi - Ax, Ax - sys_.lo) < 1e-9))[0]
    weak = [int(r) for r in at_bound if r not in set(strong.tolist())]
    Aa = sys_.A[strong]
    na = len(strong)
    K = np.block([[P, Aa.T], [Aa, np.zeros((na, na))]]) if na else P.copy()
    if wrt == "mu":
        rhs = np.zeros((nv + na, n))
        rhs[:n, :] = np.eye(n)                                                  # d(-q_w)/d mu = +I   (q_w = -mu)
        key = "dw_dmu"
    elif wrt == "risk_aversion":
        # P_ww = lambda Sigma + K_quad; the lambda part is the risk term: d(P x)/d lambda = Sigma w
        obj: Objective = it.get("objective")
        if obj is None:
            raise ValueError("the risk-aversion derivative needs the covariance: pass it through solve_with_derivatives")
        rhs = np.zeros((nv + na, 1))
        rhs[:n, 0] = -(obj.cov.reindex(index=it["assets"], columns=it["assets"]).to_numpy() @ x[:n])
        key = "dw_dlambda"
    elif wrt == "limit":
        if row is None or row not in set(strong.tolist()):
            raise ValueError("the row must be one of the active (non-zero multiplier) rows")
        rhs = np.zeros((nv + na, 1))
        rhs[nv + int(np.where(strong == row)[0][0]), 0] = 1.0
        key = "dw_dlimit"
    else:
        raise ValueError("wrt must be mu, risk_aversion or limit")
    sol_x, *_ = lstsq(K, rhs)
    jac = sol_x[:n, :]
    return {key: jac if wrt == "mu" else jac[:, 0], "active_rows": [sys_.label[int(r)] for r in strong], "weakly_active": [sys_.label[r] for r in weak], "n_active": int(na),
            "note": "exact for the active set at this solution; one-sided where weakly_active is non-empty"}


def solve_with_derivatives(obj: Objective, cons: EngineConstraints | None = None) -> Solution:
    """:func:`.core.solve` that keeps the objective on the solution, so that :func:`weight_jacobian` can differentiate with respect to the risk aversion."""
    sol = solve(obj, cons)
    if sol.internal:
        sol.internal["objective"] = obj
    return sol


def grid_sensitivity(obj: Objective, cons: EngineConstraints, grid: dict, max_points: int = 64) -> dict:
    """Re-solve on every point of a predeclared grid ``{'mu_scale': [...], 'cov_scale': [...], 'cost_scale': [...], 'risk_aversion': [...], 'max_weight': [...], 'gross': [...]}`` (a missing key stays at
    its base value) and report how far the weights, the volatility and the turnover move. Failures and infeasible points are counted and listed, never dropped."""
    keys = sorted(grid)
    allowed = {"mu_scale", "cov_scale", "cost_scale", "risk_aversion", "max_weight", "gross"}
    if set(keys) - allowed or not keys or any(not isinstance(grid[k], (list, tuple)) or not grid[k] for k in keys):
        raise ValueError(f"the grid maps {sorted(allowed)} to non-empty lists of values")
    pts = [dict(zip(keys, c)) for c in itertools.product(*(grid[k] for k in keys))]
    if len(pts) > max_points:
        raise ValueError(f"{len(pts)} grid points: more than {max_points}")
    base = solve(obj, cons)
    if base.status != "optimal":
        return {"base_status": base.status, "reason": base.reason, "points": [], "failed": 0, "summary": None}
    rows = []
    for pt in pts:
        o = replace(obj, mu=None if obj.mu is None else obj.mu * pt.get("mu_scale", 1.0), cov=obj.cov * pt.get("cov_scale", 1.0), risk_aversion=pt.get("risk_aversion", obj.risk_aversion))
        if "cost_scale" in pt:
            sc = pt["cost_scale"]
            o = replace(o, linear_cost=obj.linear_cost * sc if np.isscalar(obj.linear_cost) else obj.linear_cost * sc, quad_cost=obj.quad_cost * sc, borrow_cost=obj.borrow_cost * sc)
        c = cons
        if "max_weight" in pt:
            c = replace(c, max_weight=pt["max_weight"])
        if "gross" in pt:
            c = replace(c, gross_leverage=pt["gross"])
        s = solve(o, c)
        row = {"point": pt, "status": s.status}
        if s.status == "optimal":
            d = s.weights - base.weights
            row.update(weight_change=float(0.5 * d.abs().sum()), volatility=s.components["volatility"], turnover=s.components["turnover"], utility=s.utility, gross=s.components["gross"])
        else:
            row["reason"] = s.reason
        rows.append(row)
    ok = [r for r in rows if "weight_change" in r]
    ch = np.array([r["weight_change"] for r in ok])
    return {"base_status": "optimal", "grid": {k: list(grid[k]) for k in keys}, "points": rows, "failed": int(len(rows) - len(ok)),
            "summary": None if not len(ok) else {"max_weight_change": float(ch.max()), "median_weight_change": float(np.median(ch)), "volatility_range": [min(r["volatility"] for r in ok), max(r["volatility"] for r in ok)],
                                                 "turnover_range": [min(r["turnover"] for r in ok), max(r["turnover"] for r in ok)]},
            "notes": ["the whole grid is reported; no point is chosen", "weight_change is half the L1 distance to the base book"]}


@checked_counts(non_negative=('n_boot',), whole=('n_boot',))
def bootstrap_dispersion(returns: pd.DataFrame, allocate, n_boot: int = 50, mean_block: float = 10.0, seed: int = 0) -> dict:
    """``allocate(window) -> weights Series`` on ``n_boot`` stationary-bootstrap resamples of the rows (mean block length ``mean_block``): the per-asset mean, standard deviation and 5-95 percentile range of
    the weights, the mean L1 distance between a resampled book and the point-estimate book, and the number of failed solves."""
    clean = returns.dropna(how="any")
    T = len(clean)
    rng = np.random.default_rng(seed)
    point = allocate(clean)
    books, failed = [], 0
    p = 1.0 / max(mean_block, 1.0)
    for _ in range(n_boot):
        idx = np.empty(T, dtype=int)
        i = rng.integers(T)
        for t in range(T):
            idx[t] = i
            i = rng.integers(T) if rng.random() < p else (i + 1) % T
        try:
            b = allocate(clean.iloc[idx].reset_index(drop=True))
            books.append(b.reindex(clean.columns).to_numpy(dtype=float))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            failed += 1
    if not books:
        raise ValueError("no resampled problem could be solved")
    B = np.array(books)
    pt = point.reindex(clean.columns).to_numpy(dtype=float)
    return {"point": point, "mean": pd.Series(B.mean(axis=0), index=clean.columns), "sd": pd.Series(B.std(axis=0, ddof=1) if len(B) > 1 else np.zeros(B.shape[1]), index=clean.columns),
            "p05": pd.Series(np.percentile(B, 5, axis=0), index=clean.columns), "p95": pd.Series(np.percentile(B, 95, axis=0), index=clean.columns),
            "mean_l1_distance_to_point": float(np.abs(B - pt).sum(axis=1).mean()), "n_boot": int(len(B)), "failed": int(failed)}


def stress_volatility(w, cov, vol_scale: float = 1.0, correlation_shock: float = 0.0) -> dict:
    """Volatility of ``w`` when every volatility is multiplied by ``vol_scale`` and every correlation moved to ``rho + s (1 - rho)`` (``s`` in ``[0, 1]``; ``s = 1`` is perfect correlation)."""
    if not 0.0 <= correlation_shock <= 1.0 or vol_scale <= 0:
        raise ValueError("the correlation shock is in [0, 1] and the volatility scale positive")
    S = np.asarray(cov, dtype=float)
    sd = np.sqrt(np.diag(S))
    corr = S / np.outer(sd, sd)
    corr_s = corr + correlation_shock * (1.0 - corr)
    Ss = corr_s * np.outer(vol_scale * sd, vol_scale * sd)
    wv = np.asarray(w, dtype=float)
    base = float(np.sqrt(max(wv @ S @ wv, 0.0)))
    st = float(np.sqrt(max(wv @ Ss @ wv, 0.0)))
    return {"base_volatility": base, "stressed_volatility": st, "ratio": st / base if base > 0 else float("nan")}
