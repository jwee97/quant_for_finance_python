"""Residual networks (MASTER_SPEC 7: dynamic residual correlation networks, partial correlation networks, graphical lasso, dynamic graphical models).

A *graph at date t* is built from the window of residuals ENDING at ``t`` (row ``t`` included: it is known at the close of ``t``); orders based on it are executed after ``t`` by the backtest engine's
lag. ``dynamic_graphs`` builds one graph per step and ``GraphSeries.at(date)`` returns the latest graph dated on or before ``date`` (never a later one).

Edge definitions
* ``correlation_graph``: an edge where the (optionally exponentially weighted) correlation is significantly different from zero by the Fisher-z test, with Benjamini-Hochberg (independent / positively
  dependent tests) or Benjamini-Yekutieli (any dependence) control of the false discovery rate over the N(N-1)/2 pairs. Pair statistics of one window are positively dependent at best; use ``fdr='by'``
  to be safe. The effective sample size of a weighted window is ``(sum w)^2 / sum w^2``. Serial correlation of the residuals makes the Fisher-z p-values optimistic (they assume independent rows).
* ``partial_correlation_graph``: ``rho_ij.rest = -P_ij / sqrt(P_ii P_jj)`` for the precision matrix ``P``.
  ``ols``: ``P = S^-1`` (needs ``T > N + 3``); exact t-test with ``T - N`` degrees of freedom for each partial correlation, then FDR.
  ``ledoit_wolf``: ``P`` from the Ledoit-Wolf shrunk covariance; no p-values, an edge where ``|rho| >= min_abs``.
  ``glasso``: the graphical lasso on the correlation matrix (penalty ``alpha``, off-diagonal only); an edge where the estimated precision is non-zero.
  ``glasso_stable``: stability selection around the graphical lasso (``portfolio.cov_advanced.glasso_stability_selection``): an edge where the subsample selection frequency is at least ``threshold``.
* ``tvgl``: the time-varying graphical lasso of Hallac, Park, Boyd and Leskovec (KDD 2017) by ADMM, with an L1 temporal-fusion penalty on ``Theta_t - Theta_{t-1}``:
  ``min sum_t n_t(-logdet Theta_t + tr(S_t Theta_t)) + lambda sum_t ||Theta_t||_{1,off} + beta sum_{t>=2} ||Theta_t - Theta_{t-1}||_{1,off}``. It is a SMOOTHER when run over all blocks at once
  (block t borrows from t+1): ``tvgl_filtered_graphs`` reruns it on the blocks up to each date and keeps only the last block, which is what a trader could have had.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps
from src.utils.timeparse import as_timestamp

CORR_METHODS = ("sample", "ewma")
PARTIAL_METHODS = ("ols", "ledoit_wolf", "glasso", "glasso_stable")


class GraphError(ValueError):
    """An input the graph builders cannot use."""


@dataclass
class Graph:
    """An undirected graph on named nodes. ``edges`` is the boolean adjacency (no diagonal); ``weights`` is ``|signed|`` on the edges (0 elsewhere); ``signed`` holds the correlation or partial
    correlation behind each edge; ``precision`` (optional) is the standardised precision matrix of the window when the method produces one."""

    edges: np.ndarray
    weights: np.ndarray
    signed: np.ndarray
    names: list
    method: str
    n_obs: float
    precision: np.ndarray | None = None
    pvalues: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def n_edges(self) -> int:
        return int(np.triu(self.edges, 1).sum())

    @property
    def density(self) -> float:
        n = len(self.names)
        return float(self.n_edges / (n * (n - 1) / 2)) if n > 1 else 0.0

    def edge_list(self) -> list:
        iu, ju = np.where(np.triu(self.edges, 1))
        return [{"source": self.names[i], "target": self.names[j], "weight": float(self.signed[i, j])} for i, j in zip(iu, ju)]


def benjamini_hochberg(p, q: float = 0.05, dependence: str = "bh") -> np.ndarray:
    """Boolean rejection vector. ``bh``: Benjamini and Hochberg (1995), valid for independent and positively regression-dependent tests. ``by``: Benjamini and Yekutieli (2001), valid under any dependence
    (the threshold is divided by ``sum_{i<=m} 1/i``). NaN p-values are never rejected and do not count in ``m``."""
    p = np.asarray(p, float)
    out = np.zeros(p.shape, bool)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    if not 0 < q < 1:
        raise GraphError("q must be in (0, 1)")
    c = float(np.sum(1.0 / np.arange(1, m + 1))) if dependence == "by" else 1.0
    if dependence not in ("bh", "by"):
        raise GraphError("dependence must be 'bh' or 'by'")
    order = np.argsort(p[ok])
    ps = p[ok][order]
    below = ps <= q * np.arange(1, m + 1) / (m * c)
    k = int(np.max(np.flatnonzero(below)) + 1) if below.any() else 0
    sel = np.zeros(m, bool)
    sel[order[:k]] = True
    out[ok] = sel
    return out


def _complete(x, min_obs: int):
    a = np.asarray(x, float)
    if a.ndim != 2:
        raise GraphError("a window must be a 2-d array (rows = dates)")
    good = np.isfinite(a).all(axis=0) & (a.std(axis=0) > 0)
    if a.shape[0] < min_obs:
        raise GraphError(f"{a.shape[0]} rows are too few (need {min_obs})")
    return a, good


def _embed(sub_edges, sub_signed, sub_w, good, names, method, n_obs, prec=None, pv=None, info=None) -> Graph:
    """Place a graph on the assets with usable data into the full node set (the others are isolated)."""
    n = len(names)
    idx = np.flatnonzero(good)
    E, S, W = np.zeros((n, n), bool), np.zeros((n, n)), np.zeros((n, n))
    E[np.ix_(idx, idx)], S[np.ix_(idx, idx)], W[np.ix_(idx, idx)] = sub_edges, sub_signed, sub_w
    P = None
    if prec is not None:
        P = np.zeros((n, n))
        P[np.ix_(idx, idx)] = prec
    PV = None
    if pv is not None:
        PV = np.full((n, n), np.nan)
        PV[np.ix_(idx, idx)] = pv
    np.fill_diagonal(E, False)
    return Graph(E, W, S, list(names), method, float(n_obs), P, PV, {**(info or {}), "n_nodes_used": int(good.sum())})


def weighted_correlation(a: np.ndarray, halflife: float | None = None) -> tuple[np.ndarray, float]:
    """Correlation matrix of the rows of ``a`` with exponential weights (newest row weight 1, halving every ``halflife`` rows); ``None`` = equal weights. Returns it and the effective sample size."""
    n = a.shape[0]
    if halflife is None:
        return np.corrcoef(a, rowvar=False), float(n)
    w = 0.5 ** (np.arange(n - 1, -1, -1) / float(halflife))
    w = w / w.sum()
    mu = w @ a
    c = (a - mu).T @ ((a - mu) * w[:, None])
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d), float(1.0 / np.sum(w ** 2))


@checked_counts(non_negative=('min_obs',), whole=('min_obs',))
def correlation_graph(x, names=None, q: float = 0.05, fdr: str = "bh", min_abs: float = 0.0, halflife: float | None = None, min_obs: int = 30) -> Graph:
    """Significant-correlation network of the window ``x`` (rows = dates). See the module docstring for the test and the FDR rule. ``min_abs`` additionally requires ``|rho| >= min_abs`` (an economic
    threshold on top of the statistical one)."""
    a, good = _complete(x, min_obs)
    names = list(names) if names is not None else [f"X{i}" for i in range(a.shape[1])]
    if good.sum() < 2:
        raise GraphError("fewer than two usable columns in the window")
    c, n_eff = weighted_correlation(a[:, good], halflife)
    iu = np.triu_indices(c.shape[0], 1)
    r = np.clip(c[iu], -0.999999, 0.999999)
    z = np.arctanh(r) * np.sqrt(max(n_eff - 3.0, 1.0))
    p = 2.0 * sps.norm.sf(np.abs(z))
    keep = benjamini_hochberg(p, q, fdr) & (np.abs(c[iu]) >= min_abs)
    E = np.zeros_like(c, bool)
    E[iu] = keep
    E = E | E.T
    PV = np.full_like(c, np.nan)
    PV[iu] = p
    PV = np.where(np.isnan(PV), PV.T, PV)
    return _embed(E, np.where(E, c, 0.0), np.where(E, np.abs(c), 0.0), good, names, "correlation" + (f"_ewma{halflife:g}" if halflife else ""), n_eff, None, PV,
                  {"q": q, "fdr": fdr, "min_abs": min_abs, "halflife": halflife, "correlation": c})


def partial_from_precision(P: np.ndarray) -> np.ndarray:
    """``-P_ij / sqrt(P_ii P_jj)`` with a unit diagonal."""
    d = np.sqrt(np.diag(P))
    out = -P / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


@checked_counts(non_negative=('min_obs',), whole=('min_obs',))
def partial_correlation_graph(x, names=None, method: str = "ols", q: float = 0.05, fdr: str = "bh", min_abs: float = 0.05, alpha: float | None = None, threshold: float = 0.7, n_subsamples: int = 40,
                              seed: int = 0, min_obs: int = 40) -> Graph:
    """Partial-correlation (conditional-dependence) network of the window ``x``; the methods are described in the module docstring. ``alpha=None`` picks the glasso penalty by cross-validation on the window."""
    if method not in PARTIAL_METHODS:
        raise GraphError(f"method must be one of {PARTIAL_METHODS}")
    a, good = _complete(x, min_obs)
    names = list(names) if names is not None else [f"X{i}" for i in range(a.shape[1])]
    g = a[:, good]
    t, n = g.shape
    if n < 3:
        raise GraphError("at least three usable columns are needed for partial correlations")
    z = (g - g.mean(axis=0)) / g.std(axis=0, ddof=1)
    iu = np.triu_indices(n, 1)
    info: dict = {"method": method}
    pv = None
    if method == "ols":
        if t <= n + 3:
            raise GraphError(f"the ols partial correlation needs more rows than assets + 3 (have {t} rows, {n} assets); use ledoit_wolf or glasso")
        S = np.corrcoef(z, rowvar=False)
        ev = np.linalg.eigvalsh(S)
        if ev[0] < 1e-8 * ev[-1]:
            raise GraphError("the window's correlation matrix is (numerically) singular, e.g. residuals after principal components were removed; its inverse is meaningless: use ledoit_wolf or glasso")
        P = np.linalg.inv(S)
        pc = partial_from_precision(P)
        df = t - n
        r = np.clip(pc[iu], -0.999999, 0.999999)
        tstat = r * np.sqrt(df / (1.0 - r ** 2))
        p = 2.0 * sps.t.sf(np.abs(tstat), df)
        keep = benjamini_hochberg(p, q, fdr) & (np.abs(pc[iu]) >= min_abs)
        E = np.zeros((n, n), bool)
        E[iu] = keep
        pv = np.full((n, n), np.nan)
        pv[iu] = p
        pv = np.where(np.isnan(pv), pv.T, pv)
        info.update({"q": q, "fdr": fdr, "df": int(df), "min_abs": min_abs})
    elif method == "ledoit_wolf":
        from sklearn.covariance import LedoitWolf

        lw = LedoitWolf().fit(z)
        P = np.linalg.inv(lw.covariance_)
        pc = partial_from_precision(P)
        E = np.zeros((n, n), bool)
        E[iu] = np.abs(pc[iu]) >= min_abs
        info.update({"shrinkage": float(lw.shrinkage_), "min_abs": min_abs})
    else:
        from sklearn.covariance import GraphicalLassoCV, graphical_lasso

        S = np.corrcoef(z, rowvar=False)
        if method == "glasso":
            if alpha is None:
                alpha = float(GraphicalLassoCV(cv=3, max_iter=200).fit(z).alpha_)
            _, P = graphical_lasso(S, alpha=float(alpha), max_iter=500)
            E = (np.abs(P) > 1e-8) & ~np.eye(n, dtype=bool)
            info.update({"alpha": float(alpha)})
        else:
            from ..portfolio import cov_advanced as ca

            est = ca.glasso_stability_selection(g, alpha=alpha, n_subsamples=n_subsamples, threshold=threshold, seed=seed)
            freq = est.info["selection_frequency"]
            E = (freq >= threshold) & ~np.eye(n, dtype=bool)
            P = est.info["precision"]
            sd = np.sqrt(np.diag(est.cov))
            P = P * np.outer(sd, sd)                                                 # standardised scale
            info.update({"alpha": est.info["alpha"], "threshold": threshold, "selection_frequency": freq, "expected_false_edges_bound": est.info["expected_false_edges_bound"]})
        pc = partial_from_precision(P)
    E = E | E.T
    return _embed(E[:n, :n], np.where(E, pc, 0.0), np.where(E, np.abs(pc), 0.0), good, names, f"partial_{method}", t, P, pv, info)


# ------------------------------------------------------------------------------------------------------------------------------------ dynamic graphs
@dataclass
class GraphSeries:
    dates: pd.DatetimeIndex
    positions: list
    graphs: list
    names: list
    method: str
    info: dict = field(default_factory=dict)

    def at(self, date) -> Graph | None:
        """The latest graph dated on or before ``date`` (the only graph a decision at ``date`` may use); ``None`` before the first."""
        i = self.dates.searchsorted(as_timestamp(date), side="right") - 1
        return self.graphs[i] if i >= 0 else None

    def edge_stack(self) -> np.ndarray:
        return np.array([g.edges for g in self.graphs])

    def weight_stack(self) -> np.ndarray:
        return np.array([g.weights for g in self.graphs])


def dynamic_graphs(x: pd.DataFrame, builder, window: int = 120, step: int = 5, first: int | None = None, max_graphs: int = 2000) -> GraphSeries:
    """One graph every ``step`` rows from the window of the last ``window`` rows ending at (and including) that row. ``builder(window_array, names) -> Graph``. A window the builder refuses is skipped
    (and counted in ``info['skipped']``). Output graphs are stamped with the date of the window's last row."""
    if not isinstance(x, pd.DataFrame):
        raise GraphError("x must be a DataFrame")
    if window < 20 or step < 1:
        raise GraphError("window >= 20 and step >= 1")
    start = (window - 1) if first is None else max(first, window - 1)
    pos = list(range(start, len(x), step))
    if len(pos) > max_graphs:
        raise GraphError(f"{len(pos)} graphs requested (cap {max_graphs}): raise step")
    graphs, kept, skipped = [], [], 0
    names = list(x.columns)
    arr = x.to_numpy(float)
    for p in pos:
        try:
            graphs.append(builder(arr[p - window + 1:p + 1], names))
            kept.append(p)
        except GraphError:
            skipped += 1
    if not graphs:
        raise GraphError("no window could be turned into a graph")
    return GraphSeries(x.index[kept], kept, graphs, names, graphs[0].method, {"window": window, "step": step, "skipped": skipped, "convention": "graph stamped t uses rows up to and including t"})


# ------------------------------------------------------------------------------------------------------------------------------------ time-varying graphical lasso
def _soft(a: np.ndarray, tau: float) -> np.ndarray:
    return np.sign(a) * np.maximum(np.abs(a) - tau, 0.0)


def _soft_off(a: np.ndarray, tau: float) -> np.ndarray:
    out = _soft(a, tau)
    np.fill_diagonal(out, np.diag(a))
    return out


def tvgl_objective(theta: np.ndarray, S: np.ndarray, n: np.ndarray, lam: float, beta: float) -> float:
    """The TVGL objective (see the module docstring) of a stack of precision matrices ``theta`` (T x N x N)."""
    val = 0.0
    off = ~np.eye(theta.shape[1], dtype=bool)
    for t in range(len(theta)):
        sign, logdet = np.linalg.slogdet(theta[t])
        if sign <= 0:
            return float("inf")
        val += n[t] * (-logdet + np.trace(S[t] @ theta[t])) + lam * np.abs(theta[t][off]).sum()
        if t:
            val += beta * np.abs((theta[t] - theta[t - 1])[off]).sum()
    return float(val)


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def tvgl(S, n, lam: float, beta: float, rho: float = 1.0, max_iter: int = 2000, tol: float = 1e-6, theta0: np.ndarray | None = None) -> dict:
    """ADMM for the time-varying graphical lasso with an L1 temporal-fusion penalty (Hallac, Park, Boyd, Leskovec 2017; implemented here from the problem statement and the standard ADMM splitting).

    Splitting: ``Theta_t = Z0_t`` (sparsity), and for ``t >= 2`` ``Theta_t = Z1_t``, ``Theta_{t-1} = Z2_t`` with the pair ``(Z1_t, Z2_t)`` carrying the fusion penalty. Updates: ``Theta_t`` solves
    ``rho m Theta - n_t Theta^-1 = rho m A - n_t S_t`` (``m`` consensus terms, ``A`` their average) in closed form by an eigendecomposition; ``Z0`` is the off-diagonal soft threshold at ``lambda / rho``;
    the pair is ``(a + b)/2 +- soft(a - b, 2 beta / rho)/2``. The returned ``theta`` is the sparse variable ``Z0`` (exact zeros). Convergence is measured by the primal and dual residuals;
    ``converged`` is False when ``max_iter`` is reached first (then the solution is approximate and says so)."""
    S = np.asarray(S, float)
    n = np.asarray(n, float)
    T, N, _ = S.shape
    if lam < 0 or beta < 0 or rho <= 0:
        raise GraphError("lam, beta >= 0 and rho > 0")
    Th = np.array([np.linalg.inv(S[t] + 1e-3 * np.eye(N)) for t in range(T)]) if theta0 is None else np.array(theta0, float)
    Z0 = Th.copy()
    Z1, Z2 = Th.copy(), Th.copy()                                                    # index t holds the pair of the fusion term between t-1 and t (t >= 1)
    U0, U1, U2 = np.zeros_like(Th), np.zeros_like(Th), np.zeros_like(Th)
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        for t in range(T):
            terms = [Z0[t] - U0[t]]
            if t >= 1:
                terms.append(Z1[t] - U1[t])
            if t + 1 < T:
                terms.append(Z2[t + 1] - U2[t + 1])
            m = len(terms)
            A = sum(terms) / m
            M = rho * m * A - n[t] * S[t]
            w, V = np.linalg.eigh((M + M.T) / 2)
            d = (w + np.sqrt(w ** 2 + 4.0 * rho * m * n[t])) / (2.0 * rho * m)
            Th[t] = (V * d) @ V.T
        Z0_old, Z1_old, Z2_old = Z0.copy(), Z1.copy(), Z2.copy()
        for t in range(T):
            Z0[t] = _soft_off(Th[t] + U0[t], lam / rho)
        for t in range(1, T):
            a, b = Th[t] + U1[t], Th[t - 1] + U2[t]
            mid, diff = (a + b) / 2.0, _soft_off(a - b, 2.0 * beta / rho)
            np.fill_diagonal(diff, np.diag(a - b))
            Z1[t], Z2[t] = mid + diff / 2.0, mid - diff / 2.0
        U0 += Th - Z0
        U1[1:] += Th[1:] - Z1[1:]
        U2[1:] += Th[:-1] - Z2[1:]
        prim = max(np.abs(Th - Z0).max(), np.abs(Th[1:] - Z1[1:]).max() if T > 1 else 0.0, np.abs(Th[:-1] - Z2[1:]).max() if T > 1 else 0.0)
        dual = rho * max(np.abs(Z0 - Z0_old).max(), np.abs(Z1 - Z1_old).max(), np.abs(Z2 - Z2_old).max())
        if prim < tol and dual < tol:
            converged = True
            break
    Zs = Z0.copy()
    Zs = (Zs + np.transpose(Zs, (0, 2, 1))) / 2.0
    return {"theta": Zs, "theta_smooth": Th.copy(), "iterations": it, "converged": converged, "primal_residual": float(prim), "dual_residual": float(dual), "lam": lam, "beta": beta, "rho": rho}


def tvgl_graphs(x: pd.DataFrame, block: int = 40, lam: float = 0.05, beta: float = 0.1, rho: float = 1.0, max_iter: int = 1500, tol: float = 1e-5, min_obs: int = 20,
                min_abs: float = 1e-6) -> dict:
    """TVGL over consecutive non-overlapping blocks of ``block`` rows, jointly (a SMOOTHER: use only to study the structure of a finished sample). ``lam`` is on the per-observation scale
    (the objective is divided by ``n_t``, so ``lam`` plays the role of scikit-learn's ``alpha``). Data are standardised within each block. Returns the block end dates, the precision stack and the graphs."""
    a = x.to_numpy(float)
    nb = len(a) // block
    if nb < 2:
        raise GraphError("TVGL needs at least two blocks")
    if not np.isfinite(a[: nb * block]).all():
        raise GraphError("TVGL needs complete data (no missing values)")
    S = []
    for b in range(nb):
        w = a[b * block:(b + 1) * block]
        z = (w - w.mean(axis=0)) / w.std(axis=0, ddof=1)
        S.append(np.corrcoef(z, rowvar=False))
    n = np.full(nb, float(block))
    res = tvgl(np.array(S), n, lam * block, beta * block, rho, max_iter, tol)
    names = list(x.columns)
    graphs = []
    for b in range(nb):
        P = res["theta"][b]
        pc = partial_from_precision(P)
        E = (np.abs(P) > min_abs) & ~np.eye(P.shape[0], dtype=bool)
        graphs.append(Graph(E, np.where(E, np.abs(pc), 0.0), np.where(E, pc, 0.0), names, "tvgl_smoothed", float(block), P, None, {"lam": lam, "beta": beta}))
    return {"dates": x.index[[(b + 1) * block - 1 for b in range(nb)]], "graphs": graphs, "result": res, "kind": "smoother (uses later blocks): not point in time"}


@checked_counts(positive=('lookback_blocks',), whole=('lookback_blocks',))
def tvgl_filtered_graphs(x: pd.DataFrame, block: int = 40, lam: float = 0.05, beta: float = 0.1, lookback_blocks: int = 4, rho: float = 1.0, max_iter: int = 800, tol: float = 1e-5,
                         min_abs: float = 1e-6) -> GraphSeries:
    """The point-in-time version: the graph stamped at the end of block ``b`` is the LAST precision of a TVGL run over blocks ``b - lookback + 1 .. b`` only. Costlier (one run per block), exact
    about what was known."""
    a = x.to_numpy(float)
    nb = len(a) // block
    if nb < 2:
        raise GraphError("TVGL needs at least two blocks")
    names = list(x.columns)
    Ss = []
    for b in range(nb):
        w = a[b * block:(b + 1) * block]
        z = (w - w.mean(axis=0)) / w.std(axis=0, ddof=1)
        Ss.append(np.corrcoef(z, rowvar=False))
    graphs, pos = [], []
    for b in range(1, nb):
        lo = max(0, b - lookback_blocks + 1)
        res = tvgl(np.array(Ss[lo:b + 1]), np.full(b + 1 - lo, float(block)), lam * block, beta * block, rho, max_iter, tol)
        P = res["theta"][-1]
        pc = partial_from_precision(P)
        E = (np.abs(P) > min_abs) & ~np.eye(P.shape[0], dtype=bool)
        graphs.append(Graph(E, np.where(E, np.abs(pc), 0.0), np.where(E, pc, 0.0), names, "tvgl_filtered", float(block), P, None, {"converged": res["converged"], "iterations": res["iterations"]}))
        pos.append((b + 1) * block - 1)
    return GraphSeries(x.index[pos], pos, graphs, names, "tvgl_filtered", {"block": block, "lam": lam, "beta": beta, "lookback_blocks": lookback_blocks, "convention": "stamped at the last row of the newest block it uses"})


# ------------------------------------------------------------------------------------------------------------------------------------ builders for dynamic_graphs
def correlation_builder(**kw):
    return lambda a, names: correlation_graph(a, names, **kw)


def partial_builder(**kw):
    return lambda a, names: partial_correlation_graph(a, names, **kw)
