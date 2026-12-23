"""Overlapping portfolios, fire-sale externalities, margin spirals and endogenous impact (MASTER_SPEC S12.0.01-03, S12.0.06, S12.0.17 induced covariance).

MODEL (a leverage-targeting fire-sale model in the spirit of Greenwood, Landier and Thesmar 2015 "Vulnerable banks"; implemented from its mechanism and re-derived here, NOT a replication of the paper).
There are ``n`` leveraged institutions and ``m`` assets. Institution ``i`` holds ``H_ij`` dollars of asset ``j`` (all at the reference price 1), has assets ``A_i = sum_j H_ij``, debt ``Dbt_i``, equity
``E_i = A_i - Dbt_i > 0`` and leverage ``L_i = A_i/E_i``, and **keeps its leverage constant**. After asset returns ``r`` its assets are ``A_i (1 + rho_i)``, ``rho_i = sum_j w_ij r_j`` (``w_ij = H_ij/A_i``), its
equity ``E_i + A_i rho_i``, so to restore ``L_i`` it must SELL

    S_i = A_i (1 + rho_i) - L_i (E_i + A_i rho_i) = - (L_i - 1) A_i rho_i                    (dollars; positive for a loss)

spread over its holdings in proportion to their value (vertical slicing: ``S_i w_ij`` of asset ``j``). Each asset has a MARKET DEPTH ``D_j`` (dollars of net selling that move its price by 100%, i.e. a
linear price impact ``-S/D_j``), so the price impact of everyone's sales is ``-sum_i S_i w_ij / D_j``. Total returns therefore solve the LINEAR system

    r = r0 + B r,     B = diag(1/D) W' diag((L - 1) A) W                                            (asset by asset)

with the first-round (one round of sales) return ``r1 = r0 + B r0`` and the full fixed point ``r* = (I - B)^{-1} r0 = sum_k B^k r0`` which exists and is the limit of the rounds iff the spectral radius
``rho(B) < 1``. ``B`` is similar to a symmetric positive semi-definite matrix, so its eigenvalues are real and non-negative. The institution-level spillover matrix ``T = W diag(1/D) W' diag((L-1)A)`` has the
same non-zero eigenvalues. ``rho(B) >= 1`` is the INSTABILITY regime: the linear rounds diverge, and in the nonlinear model below the system collapses (every institution sells everything).

NONLINEAR EQUILIBRIUM (``equilibrium_fire_sale``). With the exact revaluation (equity ``E_i(P) = sum_j q_ij P_j - Dbt_i``), one-sided sales (an institution only sells; ``S_i = clip(A_i(P) - L_i(P) E_i(P), 0, A_i(P))``,
everything when ``E_i <= 0``) and a price impact on the dollars sold at the clearing price, ``P_j = P^s_j (1 - sum_i S_ij / D_j)`` (``P^s`` the shocked price), the clearing price is a fixed point of a map that is
MONOTONE in ``P`` while institutions are solvent (lower prices mean more selling mean lower prices), so a damped Picard iteration (step 1/2) from ``P^s`` decreases monotonically to the GREATEST fixed point; once an
institution is insolvent it sells everything, the map is no longer monotone and the damping is what makes it converge. It is reported as converged, COLLAPSED if a price reaches ~0, or not converged. The leverage target may tighten with the price drop, ``L_i(P) = 1/(m_i + kappa_i drop_i(P))`` (margin ``m_i = 1/L_i`` rising with the portfolio's drop: the FUNDING-liquidity channel),
which is how margin spirals are modelled (``margin_spiral``).

CLOSED FORMS (the tests' benchmarks). N identical institutions in one asset with margin ``m`` and per-institution assets ``V``: ``B = N V (1/m - 1)/D`` and, with the shocked price ``P^s = 1 + r0``, the clearing price
is ``P = P^s (1 - B)/(1 - B P^s)`` (exists with 0 < P < P^s iff B < 1); the linear approximation is ``r0/(1 - B)``. Two symmetric assets held in equal halves by all institutions: the common mode has
eigenvalue ``b = c/(2D)`` (``c = sum_i (L_i - 1) A_i``) and the antisymmetric mode 0.

ENDOGENOUS IMPACT (``endogenous_impact_single``): if the amplification rises with the drop, ``B(x) = B0 (1 + phi x)`` (depth thins as prices fall), the total drop ``x`` solves ``B0 phi x^2 - (1 - B0) x + x0 = 0``;
the smaller root is the outcome and it exists only for ``x0 <= x0* = (1 - B0)^2/(4 B0 phi)``: beyond that shock there is NO finite fixed point (a tipping point). With a square-root impact the equilibrium has the
closed form ``sqrt(x) = (k + sqrt(k^2 + 4 x0))/2``.

INDUCED COVARIANCE: the amplification ``(I - B)^{-1}`` turns an exogenous shock covariance ``Sigma0`` into ``Sigma = (I-B)^{-1} Sigma0 (I-B)^{-T}``: uncorrelated fundamentals become positively correlated through
common selling (``induced_covariance``).

All depths, leverages and shocks are inputs; none is calibrated to a market here. The outputs are ILLUSTRATIONS OF A MECHANISM, not predictions.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np

from .measures import SystemicError

MAX_N, MAX_M = 2000, 200


def _mat(h, name="holdings") -> np.ndarray:
    a = np.asarray(h, dtype=float)
    if a.ndim != 2 or not (1 <= a.shape[0] <= MAX_N and 1 <= a.shape[1] <= MAX_M and a.size <= 100_000) or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise SystemicError(f"{name} must be a finite non-negative matrix with 1 to {MAX_N} institutions (rows) and 1 to {MAX_M} assets (columns), at most 100,000 entries")
    if np.any(a.sum(axis=1) <= 0):
        raise SystemicError(f"every institution needs a positive total of {name}")
    return a


def _vec(v, n, name, positive=False, nonneg=False):
    a = np.asarray(v, dtype=float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,) or not np.all(np.isfinite(a)) or (positive and not np.all(a > 0)) or (nonneg and not np.all(a >= 0)):
        raise SystemicError(f"{name} must be {'positive ' if positive else 'non-negative ' if nonneg else ''}numbers, one per entry ({n})")
    return a


def system(holdings, debt, depth) -> dict:
    """Validated balance-sheet arrays: ``H`` (dollars), ``A`` assets, ``E`` equity, ``L`` leverage, ``W`` weights, ``D`` depth. Refuses an insolvent or unlevered start (equity <= 0)."""
    H = _mat(holdings)
    n, m = H.shape
    debt = _vec(debt, n, "debt", nonneg=True)
    depth = _vec(depth, m, "depth", positive=True)
    A = H.sum(axis=1)
    E = A - debt
    if np.any(E <= 0):
        raise SystemicError("every institution must start with positive equity (assets above debt)")
    return {"H": H, "debt": debt, "A": A, "E": E, "L": A / E, "W": H / A[:, None], "D": depth, "n": n, "m": m}


# ---------------------------------------------------------------------------------------------------------------------------------------------- overlap networks
def overlap_matrices(holdings) -> dict:
    """Portfolio overlap between institutions: ``min_overlap_ik = sum_j min(w_ij, w_kj)`` (1 = identical portfolios), cosine similarity of the weight vectors, and the asset-to-asset co-holding matrix
    ``C_jl = sum_i A_i w_ij w_il / sum_i A_i`` (how much of the system's assets that hold ``j`` also hold ``l``). Also each asset's ownership concentration (Herfindahl of holders)."""
    H = _mat(holdings)
    A = H.sum(axis=1)
    W = H / A[:, None]
    mn = np.empty((len(W), len(W)))
    for i in range(len(W)):                                                                    # one vectorised row at a time: n x n x m numbers never exist at once
        mn[i] = np.minimum(W[i][None, :], W).sum(axis=1)
    nrm = np.linalg.norm(W, axis=1)
    cos = (W @ W.T) / np.outer(nrm, nrm)
    co = (W * A[:, None]).T @ W / A.sum()
    own = H / H.sum(axis=0, keepdims=True).clip(1e-300)
    return {"min_overlap": mn, "cosine": cos, "asset_coholding": co, "holder_concentration": (own ** 2).sum(axis=0), "weights": W}


# ---------------------------------------------------------------------------------------------------------------------------------------------- linear model
def amplification_matrix(holdings, debt, depth) -> dict:
    """``B`` (assets x assets) and the institution spillover ``T`` (see the module docstring), with the spectral radius and the classification of the regime."""
    s = system(holdings, debt, depth)
    W, A, L, D = s["W"], s["A"], s["L"], s["D"]
    B = (W.T * ((L - 1.0) * A)) @ W / D[:, None]
    T = (W / D) @ W.T * ((L - 1.0) * A)[None, :]
    eig = np.sort(np.linalg.eigvals(B).real)[::-1]
    rho = float(np.max(np.abs(np.linalg.eigvals(B))))
    return {"B": B, "T": T, "spectral_radius": rho, "eigenvalues": eig, "regime": "stable" if rho < 1 - 1e-12 else "critical" if abs(rho - 1) <= 1e-12 else "unstable", "system": s}


def fire_sale_linear(holdings, debt, depth, shock) -> dict:
    """The first-round and fixed-point returns of the linear model, the sales, and the direct / indirect losses of every institution.

    ``shock`` is the vector of exogenous asset returns ``r0`` (negative = a loss). ``total`` is ``(I - B)^{-1} r0`` (``nan`` when the system is not stable: the rounds diverge)."""
    am = amplification_matrix(holdings, debt, depth)
    s, B = am["system"], am["B"]
    r0 = _vec(shock, s["m"], "shock")
    first = r0 + B @ r0
    total = np.linalg.solve(np.eye(s["m"]) - B, r0) if am["regime"] == "stable" else np.full(s["m"], np.nan)
    W, A, L = s["W"], s["A"], s["L"]
    out = {"spectral_radius": am["spectral_radius"], "regime": am["regime"], "shock": r0, "first_round": first, "total": total, "B": B, "T": am["T"], "eigenvalues": am["eigenvalues"]}
    for name, r in (("direct", r0), ("first_round", first), ("total", total)):
        rho_i = W @ r
        out[f"bank_return_{name}"] = rho_i
        out[f"bank_sales_{name}"] = -(L - 1.0) * A * rho_i
    out["amplification"] = (np.abs(total).sum() / np.abs(r0).sum()) if am["regime"] == "stable" and np.abs(r0).sum() > 0 else float("nan")
    out["indirect_loss_total"] = (W @ total - W @ r0) * A if am["regime"] == "stable" else np.full(s["n"], np.nan)           # dollars lost to other institutions' sales
    out["equity_after_linear"] = s["E"] + A * (W @ total) if am["regime"] == "stable" else np.full(s["n"], np.nan)
    return out


def linear_rounds(B, r0, rounds: int = 50) -> np.ndarray:
    """``r^(k+1) = r0 + B r^(k)`` from ``r^(0) = r0``: the rows are the cumulative returns after 0, 1, ..., ``rounds`` rounds of selling (the partial sums ``sum_{k<=K} B^k r0``)."""
    B = np.asarray(B, dtype=float)
    r = np.asarray(r0, dtype=float)
    out = [r.copy()]
    cur = r.copy()
    for _ in range(rounds):
        cur = r + B @ cur
        out.append(cur.copy())
    return np.array(out)


# ---------------------------------------------------------------------------------------------------------------------------------------------- nonlinear equilibrium
@checked_counts(positive=('max_iter',), whole=('max_iter',))
def equilibrium_fire_sale(holdings, debt, depth, shock, margin_sensitivity=None, max_iter: int = 20000, tol: float = 1e-13) -> dict:
    """The nonlinear clearing prices (greatest fixed point) of the leverage-targeting model with exact revaluation, one-sided sales and the funding channel ``margin_sensitivity`` (kappa_i >= 0: margin
    ``m_i + kappa_i drop_i``, ``drop_i`` the institution's portfolio loss as a share of its initial assets). See the module docstring."""
    s = system(holdings, debt, depth)
    n, m = s["n"], s["m"]
    r0 = _vec(shock, m, "shock")
    if np.any(r0 <= -1.0):
        raise SystemicError("a shock of -100% or worse has no price left to clear")
    kappa = _vec(0.0 if margin_sensitivity is None else margin_sensitivity, n, "margin_sensitivity", nonneg=True)
    Ps = 1.0 + r0
    Q = s["H"]                                                                           # units held (reference price 1)
    m0 = 1.0 / s["L"]
    D, Dbt, A0 = s["D"], s["debt"], s["A"]

    def sales(P):
        A = Q @ P
        E = A - Dbt
        drop = np.clip((A0 - A) / A0, 0.0, None)
        L = 1.0 / np.minimum(m0 + kappa * drop, 1.0)
        S = np.where(E > 0, np.clip(A - L * E, 0.0, A), A)
        return S, A, E

    P = Ps.copy()
    it = 0
    converged = False
    for it in range(1, max_iter + 1):
        S, A, E = sales(P)
        f = np.divide(S, A, out=np.zeros(n), where=A > 0)
        sold = (f[:, None] * Q * P[None, :]).sum(axis=0)                                  # dollars sold of each asset at the clearing price
        Pn = Ps * np.clip(1.0 - sold / D, 0.0, None)
        step = 0.5 * (Pn - P)                                                              # damped: keeps the monotone descent where the map is monotone and tames the insolvent branch (everything sold)
        if np.max(np.abs(step)) < tol:
            P, converged = P + step, True
            break
        P = P + step
    S, A, E = sales(P)
    collapsed = bool(np.any(P < 1e-6))
    status = "collapsed" if collapsed else "converged" if converged else "not_converged"
    return {"status": status, "iterations": it, "prices": P, "returns": P - 1.0, "shocked_prices": Ps, "sales": S, "assets_after": A, "equity_after": E, "defaulted": E <= 0, "n_defaulted": int((E <= 0).sum()),
            "sold_by_asset": (np.divide(S, A, out=np.zeros(n), where=A > 0)[:, None] * Q * P[None, :]).sum(axis=0), "equity_loss_share": float(1.0 - np.clip(E, 0, None).sum() / s["E"].sum()),
            "margin_sensitivity": kappa}


def mean_field_price(N: float, V: float, margin: float, depth: float, r0: float) -> dict:
    """The closed form of the one-asset homogeneous case: ``B = N V (1/m - 1)/D`` and ``P = P^s (1 - B)/(1 - B P^s)``, ``P^s = 1 + r0``; also the linear approximation ``r0/(1 - B)``.
    ``exists`` is true iff 0 <= B < 1 (otherwise the system has no interior clearing price: collapse)."""
    if not (N > 0 and V > 0 and 0 < margin < 1 and depth > 0 and -1 < r0 < 0):
        raise SystemicError("N, V, depth positive, margin in (0, 1) and r0 in (-1, 0) are required")
    B = N * V * (1.0 / margin - 1.0) / depth
    Ps = 1.0 + r0
    if B >= 1:
        return {"B": B, "exists": False, "price": float("nan"), "return": float("nan"), "linear_return": float("nan"), "solvent": False}
    P = Ps * (1 - B) / (1 - B * Ps)
    return {"B": B, "exists": True, "price": P, "return": P - 1.0, "linear_return": r0 / (1 - B), "solvent": bool(P > 1.0 - margin)}


def critical_depth(N: float, V: float, margin: float) -> float:
    """The depth below which the LINEAR homogeneous system is unstable: ``B < 1  <=>  D > N V (1/m - 1)``. The nonlinear system loses its solvent clearing price EARLIER, see ``solvency_threshold``."""
    if not (N > 0 and V > 0 and 0 < margin < 1):
        raise SystemicError("N, V positive and margin in (0, 1) are required")
    return N * V * (1.0 / margin - 1.0)


def solvency_threshold(margin: float, r0: float) -> dict:
    """The largest amplification ``B`` for which the homogeneous clearing price keeps the holders SOLVENT: the closed-form price ``P = P^s (1 - B)/(1 - B P^s)`` equals the insolvency price ``1 - m`` (equity
    zero) at ``B* = (P^s - (1 - m))/(P^s m)``, ``P^s = 1 + r0``. Above ``B*`` every holder is insolvent and sells everything (the price is then ``P^s/(1 + P^s N V/D)``). ``B* < 1`` always: the nonlinear
    system collapses before the linear spectral radius reaches one, the sooner the larger the shock. ``B* = 0`` or less means the shock alone makes them insolvent."""
    if not (0 < margin < 1 and -1 < r0 < 0):
        raise SystemicError("margin must be in (0, 1) and r0 in (-1, 0)")
    Ps = 1.0 + r0
    b = (Ps - (1.0 - margin)) / (Ps * margin)
    return {"B_star": max(b, 0.0), "shock_alone_insolvent": bool(Ps <= 1.0 - margin), "depth_factor": None if b <= 0 else 1.0 / b}


# ---------------------------------------------------------------------------------------------------------------------------------------------- margin spiral
def margin_spiral(n_agents: int, position: float, margin: float, depth: float, shock: float, margin_sensitivity: float = 0.0, rounds: int = 25) -> dict:
    """The one-asset margin spiral of ``n_agents`` identical leveraged holders (a position of ``position`` dollars, equity ``margin x position``) after an exogenous price shock ``shock`` < 0.

    Returns the round-by-round path of the iteration ``P_{k+1} = P^s (1 - S(P_k)/D)`` (so the first rounds are the spiral), the converged clearing price from ``equilibrium_fire_sale``, the closed form (when
    ``margin_sensitivity`` = 0), the amplification and the stability condition ``B < 1``. With ``margin_sensitivity`` > 0 margins also RISE as the price falls (funding-liquidity channel): there is no closed
    form, and the spiral can be unstable at a ``B`` below one."""
    if isinstance(n_agents, bool) or not isinstance(n_agents, int) or not 1 <= n_agents <= 1_000_000:
        raise SystemicError("n_agents must be a whole number between 1 and 1,000,000")
    if not (position > 0 and 0 < margin < 1 and depth > 0 and -1 < shock < 0 and margin_sensitivity >= 0 and 1 <= rounds <= 500):
        raise SystemicError("position, depth > 0; margin in (0, 1); shock in (-1, 0); margin_sensitivity >= 0; 1 <= rounds <= 500 are required")
    kappa = margin_sensitivity
    Ps = 1.0 + shock
    V, Dbt = position, position * (1 - margin)

    def need(P):
        A = V * P
        E = A - Dbt
        drop = max((V - A) / V, 0.0)
        mm = min(margin + kappa * drop, 1.0)
        return A if E <= 0 else min(max(A - E / mm, 0.0), A)

    P, path = Ps, [Ps]
    for _ in range(rounds):
        P = max(Ps * (1.0 - n_agents * need(P) / depth), 0.0)
        path.append(P)
    # identical holders: one representative institution holding n_agents times the position has the same sold fraction, so the equilibrium solver sees the same map
    eq = equilibrium_fire_sale([[position * n_agents]], [Dbt * n_agents], [depth], [shock], margin_sensitivity=kappa)
    B = n_agents * position * (1.0 / margin - 1.0) / depth
    cf = mean_field_price(n_agents, position, margin, depth, shock) if kappa == 0 else None
    return {"path": np.array(path), "equilibrium_price": float(eq["prices"][0]), "status": eq["status"], "B": B, "stable_linear": B < 1, "closed_form": cf, "amplification": (1 - eq["prices"][0]) / (-shock),
            "n_defaulted": eq["n_defaulted"], "margin_sensitivity": kappa}


# ---------------------------------------------------------------------------------------------------------------------------------------------- endogenous impact
def endogenous_impact_single(B0: float, phi: float, x0: float) -> dict:
    """The total drop ``x`` of one asset when the amplification rises with the drop, ``B(x) = B0 (1 + phi x)``: the smaller root of ``B0 phi x^2 - (1 - B0) x + x0 = 0``.
    ``exists`` is false beyond the critical shock ``x0* = (1 - B0)^2/(4 B0 phi)`` (no finite fixed point: a tipping point); ``phi = 0`` gives ``x0/(1 - B0)``."""
    if not (0 <= B0 < 1 and phi >= 0 and x0 >= 0):
        raise SystemicError("0 <= B0 < 1, phi >= 0 and x0 >= 0 are required")
    if phi == 0 or B0 == 0:
        return {"exists": True, "drop": x0 / (1 - B0), "critical_shock": float("inf"), "linear_drop": x0 / (1 - B0)}
    crit = (1 - B0) ** 2 / (4 * B0 * phi)
    disc = (1 - B0) ** 2 - 4 * B0 * phi * x0
    if disc < 0:
        return {"exists": False, "drop": float("nan"), "critical_shock": crit, "linear_drop": x0 / (1 - B0)}
    return {"exists": True, "drop": ((1 - B0) - math.sqrt(disc)) / (2 * B0 * phi), "critical_shock": crit, "linear_drop": x0 / (1 - B0)}


def endogenous_impact_sqrt(k: float, x0: float) -> dict:
    """Square-root impact ``x = x0 + k sqrt(x)``: ``sqrt(x) = (k + sqrt(k^2 + 4 x0))/2`` (always exists, unlike the linear-with-feedback case when ``x0 > x0*``)."""
    if not (k >= 0 and x0 >= 0):
        raise SystemicError("k and x0 must be non-negative")
    root = (k + math.sqrt(k * k + 4 * x0)) / 2
    return {"drop": root * root, "linear_drop": x0}


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def endogenous_impact_system(B, x0, phi: float, max_iter: int = 100000, tol: float = 1e-14) -> dict:
    """The multi-asset version ``x = x0 + diag(1 + phi x) B x`` (``x`` the DROPS, ``B`` non-negative) by monotone Picard iteration from ``x0``: converged, or ``diverged`` when a drop exceeds 1 (the price is gone).
    For one asset it reproduces ``endogenous_impact_single``."""
    B, x0 = np.asarray(B, dtype=float), np.asarray(x0, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1] or x0.shape != (B.shape[0],) or np.any(B < 0) or np.any(x0 < 0) or phi < 0 or not np.all(np.isfinite(B)) or not np.all(np.isfinite(x0)):
        raise SystemicError("B must be a square non-negative matrix, x0 a non-negative vector of the same size and phi >= 0")
    x = x0.copy()
    for it in range(1, max_iter + 1):
        xn = x0 + (1.0 + phi * x) * (B @ x)
        if np.any(xn > 1.0) or not np.all(np.isfinite(xn)):
            return {"status": "diverged", "drop": np.full_like(x0, np.nan), "iterations": it}
        if np.max(np.abs(xn - x)) < tol:
            return {"status": "converged", "drop": xn, "iterations": it}
        x = xn
    return {"status": "not_converged", "drop": x, "iterations": max_iter}


def induced_covariance(B, sigma0) -> dict:
    """``Sigma = (I - B)^{-1} Sigma0 (I - B)^{-T}`` with the correlation it implies, for a stable ``B`` (spectral radius < 1). PSD whenever ``Sigma0`` is."""
    B, S0 = np.asarray(B, dtype=float), np.asarray(sigma0, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1] or S0.shape != B.shape or not np.allclose(S0, S0.T, atol=1e-12) or np.linalg.eigvalsh(0.5 * (S0 + S0.T)).min() < -1e-12:
        raise SystemicError("B must be square and sigma0 a symmetric positive semi-definite matrix of the same size")
    if float(np.max(np.abs(np.linalg.eigvals(B)))) >= 1:
        raise SystemicError("the amplification matrix is not stable (spectral radius >= 1): there is no finite induced covariance")
    M = np.linalg.inv(np.eye(len(B)) - B)
    S = M @ S0 @ M.T
    d = np.sqrt(np.diag(S))
    return {"cov": 0.5 * (S + S.T), "corr": S / np.outer(d, d), "corr_before": S0 / np.outer(np.sqrt(np.diag(S0)), np.sqrt(np.diag(S0))), "multiplier": M}
