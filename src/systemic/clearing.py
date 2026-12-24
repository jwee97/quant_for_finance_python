"""Interbank clearing and counterparty exposure propagation (MASTER_SPEC S12.0.10, S12.0.11, S12.0.19).

EISENBERG-NOE CLEARING (Eisenberg and Noe 2001). Nodes ``i = 1..n`` owe ``Lmat_ij`` to node ``j`` (nominal, zero diagonal) and ``b_i`` to the outside, so the total nominal liability is
``pbar_i = sum_j Lmat_ij + b_i``; the relative liabilities are ``a_ij = Lmat_ij / pbar_i``. Node ``i`` holds external assets ``e_i`` (after any shock). A CLEARING VECTOR ``p`` is a fixed point of

    p_i = min( pbar_i , ( e_i + sum_j a_ji p_j )^+ )                                    (payments are pro rata when a node cannot pay in full)

Rogers and Veraart (2013) add bankruptcy costs: a defaulting node's assets are worth only ``alpha e_i + beta sum_j a_ji p_j`` (``alpha, beta`` in [0, 1]; both 1 is Eisenberg-Noe). Computation here is by the
FICTITIOUS DEFAULT ALGORITHM: start with nobody in default, solve the linear system for the payments of the defaulters ``D``, add every node whose assets fall short of its liabilities, repeat (at most ``n``
rounds, the "waves" of Eisenberg and Noe); it returns the GREATEST clearing vector. ``clearing_iteration`` is the independent check: the monotone iteration ``p <- Phi(p)`` from ``pbar`` (greatest) and from
``0`` (least). UNIQUENESS: the clearing vector is unique when every node's chain of obligations reaches a node with outside liabilities (spectral radius of ``A`` below one: the condition used by Glasserman
and Young 2015), or when every ``e_i > 0`` (a strictly positive endowment, a sufficient regularity condition of Eisenberg and Noe); a closed cycle without outside assets or liabilities has a continuum of
clearing vectors (every equal payment), and the greatest and least vectors differ: ``uniqueness_report`` states which condition holds and compares the two vectors.

GLASSERMAN-YOUNG CONTAGION INDEX (Glasserman and Young 2015, Proposition 1, their eq. (10)). Net worth with everyone paying in full is ``w_i = c_i + sum_j pbar_j a_ji - pbar_i`` (``c_i`` the outside
assets); with ``beta_i = (pbar_i - b_i)/pbar_i`` (the share of liabilities owed inside the network) and a shock ``x_i <= c_i`` to node ``i`` alone, when no node starts in default every node ``j != i`` that
defaults through contagion satisfies ``sum_{j in D, j != i} w_j <= beta_i (x_i - w_i)``; so contagion from ``i`` to a set ``D`` is impossible when ``sum_{j in D} w_j > beta_i (c_i - w_i)`` (the "contagion
index" ``beta_i (c_i - w_i)`` is i's borrowing from other nodes in dollars). ``gy_bound_check`` evaluates both sides on a given network and shock; the tests check the inequality over random networks.
This is the paper's proven inequality evaluated on your numbers, not its probability bounds for random shocks.

FURFINE CASCADE (Furfine 2003) and DEBTRANK-STYLE PROPAGATION (in the spirit of Battiston et al. 2012; the algorithm below is defined here and NOT checked against the paper's text). ``E_ij`` is node
``i``'s exposure to ``j`` (what ``i`` loses if ``j`` fails, times the loss given default) and ``K_i`` its capital. Furfine: ``i`` fails if its losses on failed counterparties exceed its capital;
iterate to the fixed point (monotone, at most ``n`` rounds). DebtRank-style: with ``W_ij = min(1, E_ij/K_i)`` the impact of ``j``'s distress ``h_j in [0,1]`` on ``i``, the distress follows
``h(t+1) = min(1, h(t) + W (h(t) - h(t-1)))`` (each distress increment is passed on once), starting from ``h(0) = shock`` and ``h(-1) = 0``... see ``debtrank``.

Everything is computed on inputs you supply (or a simulated network); no network of real institutions is held by the platform, so nothing here is calibrated. A simulated cascade illustrates a mechanism.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np

from .measures import SystemicError

MAX_NODES = 300


def network(liabilities, external_liabilities=None, external_assets=None) -> dict:
    """Validated arrays: ``Lm`` (n x n, zero diagonal), ``b``, ``e``, ``pbar`` and the relative liabilities ``A`` (rows with ``pbar = 0`` are zero)."""
    Lm = np.asarray(liabilities, dtype=float)
    if Lm.ndim != 2 or Lm.shape[0] != Lm.shape[1] or not 2 <= Lm.shape[0] <= MAX_NODES or not np.all(np.isfinite(Lm)) or np.any(Lm < 0):
        raise SystemicError(f"liabilities must be a square non-negative matrix of 2 to {MAX_NODES} nodes")
    if np.any(np.diag(Lm) != 0):
        raise SystemicError("a node cannot owe itself: the diagonal of the liabilities must be zero")
    n = Lm.shape[0]
    b = np.zeros(n) if external_liabilities is None else np.asarray(external_liabilities, dtype=float)
    e = np.zeros(n) if external_assets is None else np.asarray(external_assets, dtype=float)
    for name, v in (("external_liabilities", b), ("external_assets", e)):
        if v.shape != (n,) or not np.all(np.isfinite(v)) or np.any(v < 0):
            raise SystemicError(f"{name} must be {n} non-negative numbers")
    pbar = Lm.sum(axis=1) + b
    A = np.divide(Lm, pbar[:, None], out=np.zeros_like(Lm), where=pbar[:, None] > 0)
    return {"Lm": Lm, "b": b, "e": e, "pbar": pbar, "A": A, "n": n}


def _cost(alpha, beta):
    for name, v in (("alpha", alpha), ("beta", beta)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            raise SystemicError(f"{name} must be between 0 and 1")
    return float(alpha), float(beta)


def fictitious_default(liabilities, external_liabilities=None, external_assets=None, alpha: float = 1.0, beta: float = 1.0) -> dict:
    """The greatest clearing vector by the fictitious default algorithm (see the module docstring); ``alpha = beta = 1`` is Eisenberg-Noe."""
    net = network(liabilities, external_liabilities, external_assets)
    alpha, beta = _cost(alpha, beta)
    n, A, e, pbar = net["n"], net["A"], net["e"], net["pbar"]
    defaulted = np.zeros(n, dtype=bool)
    wave = np.zeros(n, dtype=int)
    p = pbar.copy()
    singular = False
    for rnd in range(1, n + 2):
        assets = e + A.T @ p
        new = (assets < pbar - 1e-12 * np.maximum(pbar, 1.0)) & ~defaulted & (pbar > 0)
        if not new.any():
            break
        defaulted |= new
        wave[new] = rnd
        D, N = np.where(defaulted)[0], np.where(~defaulted)[0]
        M = np.eye(len(D)) - beta * A[np.ix_(D, D)].T
        rhs = alpha * e[D] + beta * (A[np.ix_(N, D)].T @ pbar[N])
        try:
            if abs(np.linalg.det(M)) < 1e-13 and np.linalg.cond(M) > 1e12:
                raise np.linalg.LinAlgError
            pD = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            singular = True
            pD = np.linalg.lstsq(M, rhs, rcond=None)[0]
        p = pbar.copy()
        p[D] = np.clip(pD, 0.0, pbar[D])
    assets = e + A.T @ p
    equity = np.where(defaulted, 0.0, np.maximum(assets - pbar, 0.0))
    first = defaulted & (wave == 1)
    return {"payments": p, "pbar": pbar, "shortfall": pbar - p, "defaulted": defaulted, "wave": wave, "n_defaulted": int(defaulted.sum()), "equity": equity, "total_shortfall": float((pbar - p).sum()),
            "waves": int(wave.max()), "primary_defaults": np.where(first)[0].tolist(), "contagion_defaults": np.where(defaulted & ~first)[0].tolist(), "singular_system": singular, "alpha": alpha, "beta": beta,
            "network": net}


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def clearing_iteration(liabilities, external_liabilities=None, external_assets=None, alpha: float = 1.0, beta: float = 1.0, start: str = "pbar", max_iter: int = 200000, tol: float = 1e-14) -> dict:
    """The monotone iteration ``p <- Phi(p)`` from ``pbar`` (-> greatest clearing vector) or from 0 (-> least) with the Rogers-Veraart ``Phi``: ``pbar_i`` if ``e_i + (A'p)_i >= pbar_i`` else
    ``alpha e_i + beta (A'p)_i`` (``(.)^+`` and ``min(pbar, .)`` for ``alpha = beta = 1``)."""
    net = network(liabilities, external_liabilities, external_assets)
    alpha, beta = _cost(alpha, beta)
    if start not in ("pbar", "zero"):
        raise SystemicError("start must be pbar or zero")
    A, e, pbar = net["A"], net["e"], net["pbar"]
    p = pbar.copy() if start == "pbar" else np.zeros(net["n"])
    for it in range(1, max_iter + 1):
        assets = e + A.T @ p
        pn = np.where(assets >= pbar, pbar, np.minimum(alpha * e + beta * (A.T @ p), pbar))
        pn = np.maximum(pn, 0.0)
        if np.max(np.abs(pn - p)) < tol:
            return {"payments": pn, "iterations": it, "converged": True}
        p = pn
    return {"payments": p, "iterations": max_iter, "converged": False}


def uniqueness_report(liabilities, external_liabilities=None, external_assets=None) -> dict:
    """Which sufficient condition for a unique clearing vector holds, and the greatest and least vectors (Eisenberg-Noe, no bankruptcy costs)."""
    net = network(liabilities, external_liabilities, external_assets)
    rho = float(np.max(np.abs(np.linalg.eigvals(net["A"]))))
    g = clearing_iteration(liabilities, external_liabilities, external_assets, start="pbar")
    l = clearing_iteration(liabilities, external_liabilities, external_assets, start="zero")
    gap = float(np.max(np.abs(g["payments"] - l["payments"])))
    return {"spectral_radius_A": rho, "chain_to_outside_condition": bool(rho < 1 - 1e-12), "positive_endowment_condition": bool(np.all(net["e"] > 0)), "greatest": g["payments"], "least": l["payments"],
            "max_gap_greatest_least": gap, "unique": bool(gap < 1e-9), "converged": bool(g["converged"] and l["converged"])}


def contagion_index(liabilities, external_liabilities, external_assets_after_no_shock) -> dict:
    """The Glasserman-Young quantities per node, from the UNSHOCKED outside assets ``c``: ``pbar``, ``w`` (net worth if all pay in full), ``beta`` (share owed inside), ``lambda = c/w`` and the contagion
    index ``beta (c - w)``. Nodes with ``w <= 0`` are insolvent before any shock (the bound assumes none)."""
    net = network(liabilities, external_liabilities, external_assets_after_no_shock)
    c, pbar, A = net["e"], net["pbar"], net["A"]
    w = c + A.T @ pbar - pbar
    beta = np.divide(pbar - net["b"], pbar, out=np.zeros(net["n"]), where=pbar > 0)
    lam = np.divide(c, w, out=np.full(net["n"], np.nan), where=w > 0)
    return {"net_worth": w, "beta": beta, "outside_leverage": lam, "contagion_index": beta * (c - w), "pbar": pbar, "outside_assets": c, "insolvent_at_start": np.where(w <= 0)[0].tolist(), "network": net}


def gy_bound_check(liabilities, external_liabilities, outside_assets, node: int, shock: float, alpha: float = 1.0, beta_cost: float = 1.0) -> dict:
    """Shock ``shock`` (<= c_i) to node ``node``'s outside assets, clear the network, and evaluate the Glasserman-Young inequality ``sum_{j in D, j != i} w_j <= beta_i (x_i - w_i)`` (with bankruptcy cost
    parameters ``alpha`` and ``beta_cost`` left at 1: the inequality is proved for the Eisenberg-Noe case)."""
    ci = contagion_index(liabilities, external_liabilities, outside_assets)
    n = ci["network"]["n"]
    if isinstance(node, bool) or not isinstance(node, int) or not 0 <= node < n:
        raise SystemicError("node must be a node index")
    c = ci["outside_assets"]
    if not (isinstance(shock, (int, float)) and not isinstance(shock, bool) and 0 <= shock <= c[node]):
        raise SystemicError("the shock must be between 0 and the node's outside assets")
    if ci["insolvent_at_start"]:
        raise SystemicError("the bound assumes no node is insolvent before the shock (net worth positive everywhere)")
    e = c.copy()
    e[node] -= shock
    res = fictitious_default(liabilities, external_liabilities, e, alpha, beta_cost)
    D = [j for j in np.where(res["defaulted"])[0] if j != node]
    lhs = float(ci["net_worth"][D].sum()) if D else 0.0
    rhs = float(ci["beta"][node] * (shock - ci["net_worth"][node]))
    return {"defaulted": np.where(res["defaulted"])[0].tolist(), "contagion_defaults": D, "lhs_net_worth_of_contagion_defaults": lhs, "rhs": rhs, "holds": bool(lhs <= max(rhs, 0.0) + 1e-9 * max(1.0, abs(rhs))),
            "node_defaults": bool(res["defaulted"][node]), "contagion_index": float(ci["contagion_index"][node]), "total_shortfall": res["total_shortfall"]}


# ---------------------------------------------------------------------------------------------------------------------------------------------- counterparty exposure propagation
def _exposures(E, K):
    E = np.asarray(E, dtype=float)
    K = np.asarray(K, dtype=float)
    if E.ndim != 2 or E.shape[0] != E.shape[1] or not 2 <= E.shape[0] <= MAX_NODES or not np.all(np.isfinite(E)) or np.any(E < 0) or np.any(np.diag(E) != 0):
        raise SystemicError(f"exposures must be a square non-negative matrix with a zero diagonal and 2 to {MAX_NODES} nodes (row i = what node i is owed by node j)")
    if K.shape != (E.shape[0],) or not np.all(np.isfinite(K)) or np.any(K <= 0):
        raise SystemicError("capital must be one positive number per node")
    return E, K


def furfine_cascade(exposures, capital, initial_failures, lgd: float = 1.0) -> dict:
    """Furfine's sequential-default cascade: ``i`` fails when ``lgd sum_{j failed} E_ij > K_i``. Returns the failure set, the round of each failure and the losses."""
    E, K = _exposures(exposures, capital)
    if isinstance(lgd, bool) or not isinstance(lgd, (int, float)) or not 0 < lgd <= 1:
        raise SystemicError("lgd must be in (0, 1]")
    n = len(K)
    init = np.asarray(initial_failures, dtype=int)
    if init.ndim != 1 or len(init) < 1 or np.any(init < 0) or np.any(init >= n):
        raise SystemicError("initial_failures must be a list of node indices")
    failed = np.zeros(n, dtype=bool)
    failed[init] = True
    rnd = np.zeros(n, dtype=int)
    rnd[init] = 1
    for r in range(2, n + 2):
        loss = lgd * (E @ failed.astype(float))
        new = (loss > K) & ~failed
        if not new.any():
            break
        failed |= new
        rnd[new] = r
    loss = lgd * (E @ failed.astype(float))
    return {"failed": failed, "round": rnd, "n_failed": int(failed.sum()), "rounds": int(rnd.max()), "loss": loss, "loss_over_capital": loss / K, "cascade_failures": np.where(failed & (rnd > 1))[0].tolist()}


def furfine_all_single_failures(exposures, capital, lgd: float = 1.0) -> dict:
    """The cascade started from each single node: the number of nodes that fail beyond the first. Row ``i`` is the failure of ``i``."""
    E, K = _exposures(exposures, capital)
    out = []
    for i in range(len(K)):
        r = furfine_cascade(E, K, [i], lgd)
        out.append({"node": i, "n_failed": r["n_failed"], "cascade_size": r["n_failed"] - 1, "rounds": r["rounds"]})
    return {"nodes": out, "max_cascade": max(o["cascade_size"] for o in out)}


def debtrank(exposures, capital, shock, weights=None, max_rounds: int = 1000) -> dict:
    """The DebtRank-style propagation defined in the module docstring. ``W_ij = min(1, E_ij/K_i)``; each node passes on only its NEW distress once: ``h(t+1) = min(1, h(t) + W (h(t) - h(t-1)))`` with
    ``h(0) = shock`` (initial relative distress in [0, 1]) and ``h(-1) = 0``. Returns the final distress, the distress added by the network beyond the shock, and the value-weighted ``DebtRank``
    ``sum v_j (h_j(T) - h_j(0))`` (``v`` defaults to the capital shares)."""
    E, K = _exposures(exposures, capital)
    n = len(K)
    h0 = np.asarray(shock, dtype=float)
    if h0.shape != (n,) or not np.all(np.isfinite(h0)) or np.any(h0 < 0) or np.any(h0 > 1):
        raise SystemicError("shock must be one distress level in [0, 1] per node")
    v = K / K.sum() if weights is None else np.asarray(weights, dtype=float)
    if v.shape != (n,) or np.any(v < 0) or v.sum() <= 0:
        raise SystemicError("weights must be non-negative numbers, one per node")
    v = v / v.sum()
    W = np.minimum(1.0, E / K[:, None])
    h_prev, h = np.zeros(n), h0.copy()
    for t in range(max_rounds):
        hn = np.minimum(1.0, h + W @ (h - h_prev))
        if np.max(np.abs(hn - h)) < 1e-15:
            h = hn
            break
        h_prev, h = h, hn
    return {"distress": h, "added_by_network": h - h0, "debtrank": float(v @ (h - h0)), "debtrank_total": float(v @ h), "rounds": t + 1, "W": W}
