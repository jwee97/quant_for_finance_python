"""Simulations with a KNOWN planted truth (every output is SYNTHETIC: it shows recovery of a planted structure, not performance on markets).

``simulate_network_panel``  returns ``r_t = B f_t + e_t`` (``K`` factors) whose residual ``e_t`` has a planted sparse PRECISION matrix (the partial-correlation network) and, optionally, planted graph
                            mean reversion: with ``kappa > 0`` the idiosyncratic price deviation ``d_t = sum_{s<=t} e_s`` is pulled towards its neighbours' average,
                            ``e_{t+1} = -kappa (d_t - A_rw d_t) + eps_{t+1}`` (``A_rw`` the row-normalised planted adjacency, ``eps ~ N(0, sigma^2 P^-1)``): the deviation of an asset from its neighbours predicts
                            its next residual with coefficient ``-kappa``. ``dynamics='spillover'`` instead plants ``e_t = kappa A_rw e_{t-1} + eps_t`` (neighbours' yesterday moves today: the contagion / lead-lag-through-the-graph world). ``kappa = 0`` is the null world: the same network of correlations and no predictability.
``simulate_leadlag``        residuals with planted lagged cross-asset effects ``e_j[t] += a e_i[t - lag]``.
``simulate_cointegrated``   cumulative-residual panel in which planted pairs share a stochastic trend (stationary AR(1) spread).
``recovery_metrics``        precision, recall, F1 of an estimated edge set against the truth, and the AUC of a continuous edge score; ``recovery_study`` repeats a construction over seeds and reports means with
                            t-intervals (and Wilson intervals for pooled edge-level precision / recall).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from src.utils.timeparse import as_timestamp
from scipy import stats as sps


def random_graph(n: int, density: float, rng: np.random.Generator, connected_ring: bool = False) -> np.ndarray:
    a = np.triu(rng.uniform(size=(n, n)) < density, 1)
    if connected_ring:
        for i in range(n):
            a[min(i, (i + 1) % n), max(i, (i + 1) % n)] = True
    a = a | a.T
    np.fill_diagonal(a, False)
    return a


def precision_from_graph(adj: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Diagonally dominant precision matrix with ``-strength`` on the edges (positive definite for any graph); the partial correlation on an edge is ``strength / sqrt(d_i d_j)`` where ``d_i = 1 + strength * degree_i``."""
    deg = adj.sum(axis=1)
    P = -strength * adj.astype(float)
    P[np.diag_indices_from(P)] = 1.0 + strength * deg
    return P


def true_partial_correlation(P: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(P))
    out = -P / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


def simulate_network_panel(n_obs: int = 1000, n_assets: int = 20, n_factors: int = 2, density: float = 0.12, strength: float = 0.6, kappa: float = 0.0, sigma: float = 0.01,
                           dynamics: str = "reversion", factor_vol: float = 0.01, tails: str = "gaussian", nu: float = 5.0, seed: int = 0, start: str = "2015-01-01") -> dict:
    if not (n_obs >= 60 and 4 <= n_assets <= 200 and 0 <= n_factors <= 10 and 0 < density < 1 and strength > 0 and 0 <= kappa < 1 and sigma > 0):
        raise ValueError("invalid simulation settings")
    if dynamics not in ("reversion", "spillover"):
        raise ValueError("dynamics must be 'reversion' or 'spillover'")
    if tails not in ("gaussian", "student") or (tails == "student" and nu <= 2.1):
        raise ValueError("tails must be gaussian or student (nu > 2.1)")
    rng = np.random.default_rng(seed)
    adj = random_graph(n_assets, density, rng, connected_ring=False)
    P = precision_from_graph(adj, strength)
    cov = np.linalg.inv(P)
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n_obs, n_assets))
    if tails == "student":
        z = z / np.sqrt(rng.chisquare(nu, size=(n_obs, 1)) / nu) * np.sqrt((nu - 2.0) / nu)           # unit-variance multivariate t innovations
    eps = sigma * (z @ chol.T)
    deg = adj.sum(axis=1)
    A = adj / np.where(deg > 0, deg, 1.0)[:, None]                                                   # row-normalised; isolated nodes have a zero row
    e = np.zeros((n_obs, n_assets))
    d = np.zeros(n_assets)
    for t in range(n_obs):
        if kappa > 0 and dynamics == "reversion":
            e[t] = -kappa * (d - A @ d) + eps[t]
        elif kappa > 0 and t > 0:
            e[t] = kappa * (A @ e[t - 1]) + eps[t]                                           # spillover: yesterday's neighbour residuals move today's
        else:
            e[t] = eps[t]
        d = d + e[t]
    B = rng.normal(1.0, 0.4, (n_assets, n_factors)) if n_factors else np.zeros((n_assets, 0))
    F = rng.normal(0, factor_vol, (n_obs, n_factors))
    idx = pd.bdate_range(as_timestamp(start, name="start", naive=True, required=True), periods=n_obs)
    names = [f"S{i + 1}" for i in range(n_assets)]
    returns = pd.DataFrame(F @ B.T + e, index=idx, columns=names)
    return {"returns": returns, "factors": pd.DataFrame(F, index=idx, columns=[f"F{k + 1}" for k in range(n_factors)]), "betas": B, "true_adjacency": adj, "true_precision": P,
            "true_partial_correlation": true_partial_correlation(P), "true_residuals": pd.DataFrame(e, index=idx, columns=names), "kappa": kappa, "names": names,
            "label": "SIMULATED (synthetic): planted partial-correlation network" + (f" with graph {dynamics} kappa={kappa:g}" if kappa else " and no predictability"), "dynamics": dynamics,
            "params": {"n_obs": n_obs, "n_assets": n_assets, "n_factors": n_factors, "density": density, "strength": strength, "kappa": kappa, "dynamics": dynamics, "sigma": sigma, "tails": tails, "nu": nu, "seed": seed}}


def simulate_leadlag(n_obs: int = 800, n_assets: int = 10, links: list | None = None, noise: float = 1.0, seed: int = 0, start: str = "2015-01-01") -> dict:
    """``links`` = ``[(i, j, lag, coef)]``: ``x_j[t] += coef * x_i[t - lag]``. Default: three planted links."""
    links = links if links is not None else [(0, 1, 2, 0.5), (3, 4, 1, 0.4), (5, 2, 3, 0.45)]
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, (n_obs + 10, n_assets))
    for t in range(10, n_obs + 10):
        for i, j, lag, a in links:
            if i >= n_assets or j >= n_assets:
                raise ValueError("a link refers to an asset that does not exist")
            x[t, j] += a * x[t - lag, i]
    names = [f"S{i + 1}" for i in range(n_assets)]
    truth = np.zeros((n_assets, n_assets), bool)
    lags = np.zeros((n_assets, n_assets), int)
    for i, j, lag, a in links:
        truth[i, j], lags[i, j] = True, lag
    return {"residuals": pd.DataFrame(x[10:], index=pd.bdate_range(as_timestamp(start, name="start", naive=True, required=True), periods=n_obs), columns=names), "true_edges": truth, "true_lags": lags, "names": names, "links": links,
            "label": "SIMULATED (synthetic): planted lead-lag links"}


def simulate_cointegrated(n_obs: int = 400, n_assets: int = 10, pairs: list | None = None, phi: float = 0.7, seed: int = 0, start: str = "2015-01-01") -> dict:
    """Cumulative residual levels in which each planted pair ``(i, j)`` has ``level_j = 0.9 level_i + u`` with ``u`` an AR(1) with coefficient ``phi``. Returns the residual RETURNS (first differences)."""
    pairs = pairs if pairs is not None else [(0, 1), (2, 3), (4, 5)]
    rng = np.random.default_rng(seed)
    levels = np.cumsum(rng.normal(size=(n_obs, n_assets)), axis=0)
    for i, j in pairs:
        u = np.zeros(n_obs)
        e = rng.normal(0, 0.5, n_obs)
        for t in range(1, n_obs):
            u[t] = phi * u[t - 1] + e[t]
        levels[:, j] = 0.9 * levels[:, i] + u
    names = [f"S{i + 1}" for i in range(n_assets)]
    truth = np.zeros((n_assets, n_assets), bool)
    for i, j in pairs:
        truth[i, j] = truth[j, i] = True
    res = pd.DataFrame(np.diff(levels, axis=0, prepend=0.0), index=pd.bdate_range(as_timestamp(start, name="start", naive=True, required=True), periods=n_obs), columns=names)
    return {"residuals": res, "levels": levels, "true_edges": truth, "names": names, "pairs": pairs, "label": "SIMULATED (synthetic): planted cointegrated pairs"}


# ------------------------------------------------------------------------------------------------------------------------------------ recovery metrics
def recovery_metrics(truth: np.ndarray, est: np.ndarray, score: np.ndarray | None = None, directed: bool = False) -> dict:
    """Edge-set recovery. Undirected: the upper triangle; directed: all off-diagonal ordered pairs. ``score`` (same shape; larger = more edge-like) gives the AUC (needs both classes)."""
    from sklearn.metrics import roc_auc_score

    truth, est = np.asarray(truth, bool), np.asarray(est, bool)
    sel = ~np.eye(len(truth), dtype=bool) if directed else np.triu(np.ones_like(truth, bool), 1)
    t, e = truth[sel], est[sel]
    tp, fp, fn = int((t & e).sum()), int((~t & e).sum()), int((t & ~e).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    auc = float(roc_auc_score(t, np.asarray(score, float)[sel])) if score is not None and 0 < t.sum() < len(t) else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "n_pairs": int(sel.sum()), "n_true": int(t.sum()), "precision": prec, "recall": rec, "f1": f1, "auc": auc}


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def _tint(x) -> dict:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) == 0:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": 0}
    m = float(x.mean())
    if len(x) < 2:
        return {"mean": m, "lower": float("nan"), "upper": float("nan"), "n": 1}
    h = float(sps.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return {"mean": m, "lower": m - h, "upper": m + h, "n": int(len(x))}


@checked_counts(positive=('n_rep',), whole=('n_rep',))
def recovery_study(run_one, n_rep: int = 20, seed: int = 0, directed: bool = False) -> dict:
    """``run_one(seed) -> (truth, estimated_edges, score_or_None)`` repeated ``n_rep`` times. Per-replication means with t-intervals and the pooled edge-level precision / recall with Wilson intervals."""
    rows = []
    for r in range(n_rep):
        truth, est, score = run_one(seed + r)
        rows.append(recovery_metrics(truth, est, score, directed))
    tp, fp, fn = sum(r["tp"] for r in rows), sum(r["fp"] for r in rows), sum(r["fn"] for r in rows)
    return {"n_rep": n_rep, "precision": _tint([r["precision"] for r in rows]), "recall": _tint([r["recall"] for r in rows]), "f1": _tint([r["f1"] for r in rows]), "auc": _tint([r["auc"] for r in rows]),
            "pooled_precision": {"value": tp / (tp + fp) if tp + fp else float("nan"), "wilson": wilson(tp, tp + fp)}, "pooled_recall": {"value": tp / (tp + fn) if tp + fn else float("nan"), "wilson": wilson(tp, tp + fn)},
            "label": "synthetic: recovery of a planted structure"}
