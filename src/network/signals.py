"""Graph-based mean reversion, relative value, centrality and contagion (MASTER_SPEC 7: graph-based mean reversion, graph centrality factors, network contagion factors, network-based relative value signals).

State.  ``residual_state`` is the cumulative residual of each asset over ``horizon`` rows divided by its own residual volatility times ``sqrt(horizon)`` (volatility from the ``vol_window`` rows up to
and including ``t``): how far, in standard deviations, the asset has drifted from its factor-implied path.

Relative-value scores (positive = expected to rise, i.e. LONG; the hypothesis is reversion towards what the neighbours imply, which may be false: the harness in ``compare`` tests it):
* ``neighbour``:  ``score_i = (sum_j W_ij s_j) / (sum_j W_ij) - s_i``  (row-normalised neighbour average minus own state; NaN for an isolated node).
* ``laplacian``:  ``score = (I + lam L)^-1 s - s`` with ``L = D - W``: graph-Laplacian smoothing (Tikhonov regularisation ``min_u ||u - s||^2 + lam u'Lu``); the solution is the smoothest field close to ``s``,
  the score is the part of ``s`` the graph regards as 'noise'. For a constant ``s`` or ``lam = 0`` the score is zero; for ``lam -> inf`` it tends to the component average minus ``s``.
* ``conditional``: ``score_i = E[s_i | s_-i] - s_i`` with ``E[s_i | s_-i] = -sum_{j != i} P_ij s_j / P_ii`` for a Gaussian precision matrix ``P`` (the partial-correlation graph's own regression of an asset on all the others):
  the principled 'neighbour-implied residual'. Exact for Gaussian residuals that are iid in time (the h-day sums then have covariance ``h Sigma`` and the same ``P`` up to scale).
Every score at date ``t`` uses the graph stamped on or before ``t`` (``GraphSeries.at``) and the state at ``t``.

Ornstein-Uhlenbeck scores (Avellaneda and Lee 2010): on each date the cumulative residual of the last ``window`` rows is fitted by an AR(1) ``X_{k+1} = a + b X_k + e`` (the exact discretisation of an OU
process): ``kappa = -ln(b) / dt``, ``m = a / (1 - b)``, ``sigma_eq = sd(e) / sqrt(1 - b^2)``, half-life ``ln 2 / kappa``; the s-score is ``(X_t - m) / sigma_eq``; assets with ``b`` outside ``(0, 1)`` or a half-life outside
the allowed range get NaN (no reversion detected). ``kappa`` is biased upwards in short samples (the known bias of AR(1) coefficients): see the recovery test.

Centrality: degree, strength, eigenvector (L2-normalised Perron vector of the weights), PageRank (damping 0.85, uniform teleport and dangling nodes: checked against networkx), computed on the graph at ``t``. They are
characteristics of the graph, not return forecasts; a long/short of centrality is a hypothesis to be tested, not a result.

Contagion: ``contagion_factor`` propagates today's shocks (z-scored residuals, optionally only the negative ones) along the row-normalised graph: ``c = sum_{h=1..H} alpha^{h-1} A^h s`` (Katz-style multi-hop; for
``H -> inf`` and ``alpha < 1`` ``c = (I - alpha A)^-1 A s``). It is an association with neighbours' recent shocks, not causal transmission.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from .graphs import Graph, GraphError, GraphSeries

ANN = 252.0


@checked_counts(positive=('horizon',), whole=('horizon',))
def residual_state(residuals: pd.DataFrame, horizon: int = 5, vol_window: int = 60) -> pd.DataFrame:
    """The z-scored cumulative residual (see the module docstring). Needs all ``horizon`` residuals in the sum and ``vol_window // 2`` for the volatility."""
    cum = residuals.rolling(horizon, min_periods=horizon).sum()
    vol = residuals.rolling(vol_window, min_periods=max(vol_window // 2, 10)).std(ddof=1)
    return cum / (vol * np.sqrt(horizon)).replace(0.0, np.nan)


def laplacian(W: np.ndarray, normalised: bool = False) -> np.ndarray:
    W = np.asarray(W, float)
    d = W.sum(axis=1)
    if not normalised:
        return np.diag(d) - W
    inv = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
    return np.eye(len(W)) - inv[:, None] * W * inv[None, :]


def laplacian_smooth(s: np.ndarray, W: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """``(I + lam L)^-1 s`` (NaN entries of ``s`` are treated as zero and returned as NaN)."""
    if lam < 0:
        raise GraphError("lam >= 0")
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    out = np.linalg.solve(np.eye(len(s)) + lam * laplacian(W), np.where(ok, s, 0.0))
    return np.where(ok, out, np.nan)


def neighbour_average(s: np.ndarray, W: np.ndarray) -> np.ndarray:
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    Wm = np.asarray(W, float) * ok[None, :]
    deg = Wm.sum(axis=1)
    num = Wm @ np.where(ok, s, 0.0)
    return np.where(deg > 0, num / np.where(deg > 0, deg, 1.0), np.nan)


def conditional_implied(s: np.ndarray, P: np.ndarray) -> np.ndarray:
    """``-sum_{j != i} P_ij s_j / P_ii`` (Gaussian conditional mean given all the others); NaN states are excluded by zero-filling (their own score is NaN)."""
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    z = np.where(ok, s, 0.0)
    P = np.asarray(P, float)
    d = np.diag(P)
    out = -(P @ z - d * z) / np.where(d > 0, d, np.nan)
    return np.where(ok, out, np.nan)


MODES = ("neighbour", "laplacian", "conditional")


def relative_value_scores(state: pd.DataFrame, series: GraphSeries, mode: str = "neighbour", lam: float = 1.0) -> pd.DataFrame:
    """Score of each asset on each date (see the module docstring); dates before the first graph are NaN."""
    if mode not in MODES:
        raise GraphError(f"mode must be one of {MODES}")
    out = np.full(state.shape, np.nan)
    cols = list(state.columns)
    if cols != list(series.names):
        state = state.reindex(columns=series.names)
        cols = list(state.columns)
        out = np.full(state.shape, np.nan)
    arr = state.to_numpy(float)
    gi = series.dates.searchsorted(state.index, side="right") - 1
    for t in range(len(state)):
        if gi[t] < 0 or not np.isfinite(arr[t]).any():
            continue
        g: Graph = series.graphs[gi[t]]
        s = arr[t]
        if mode == "neighbour":
            out[t] = neighbour_average(s, g.weights) - s
        elif mode == "laplacian":
            out[t] = laplacian_smooth(s, g.weights, lam) - s
        else:
            if g.precision is None:
                raise GraphError("the 'conditional' mode needs a graph with a precision matrix (partial-correlation methods)")
            out[t] = conditional_implied(s, g.precision) - s
    return pd.DataFrame(out, index=state.index, columns=cols)


# ------------------------------------------------------------------------------------------------------------------------------------ OU scores
def ou_fit_window(X: np.ndarray, dt: float = 1.0 / ANN) -> dict:
    """AR(1) / OU fit of each column of ``X`` (rows = consecutive levels). Returns arrays ``kappa, m, sigma_eq, b, half_life_periods`` (NaN where ``b`` is outside (0, 1)). Same estimator as ``probability.ou.fit_ou``."""
    y, z = X[1:], X[:-1]
    zc, yc = z - z.mean(axis=0), y - y.mean(axis=0)
    sxx = (zc ** 2).sum(axis=0)
    b = np.where(sxx > 0, (zc * yc).sum(axis=0) / np.where(sxx > 0, sxx, 1.0), np.nan)
    a = y.mean(axis=0) - b * z.mean(axis=0)
    resid = y - a - b * z
    s2 = (resid ** 2).sum(axis=0) / (len(y) - 2)
    ok = (b > 0) & (b < 1)
    bb = np.where(ok, b, np.nan)
    kappa = -np.log(bb) / dt
    df_t = np.where(sxx > 0, (b - 1.0) / np.sqrt(s2 / np.where(sxx > 0, sxx, 1.0)), np.nan)          # Dickey-Fuller t of the window (b - 1 over its standard error)
    return {"kappa": kappa, "m": a / (1.0 - bb), "sigma_eq": np.sqrt(s2 / (1.0 - bb ** 2)), "b": b, "half_life_periods": -np.log(2.0) / np.log(bb), "df_t": df_t}


def ou_scores(residuals: pd.DataFrame, window: int = 60, min_half_life: float = 1.0, max_half_life: float = 30.0, df_critical: float | None = None) -> dict:
    """OU s-scores per date and asset (see the module docstring) on the cumulative residual within each trailing window. Returns ``s_score`` (positive: above its mean, expected to fall), ``kappa`` and
    ``half_life`` (periods). The signal convention is ``-s_score``.

    The reversion gate is a SANITY filter, not a test: ``b`` in (0, 1) and a half-life in range pass about 86% of windows of a pure random walk (measured by ``scripts/measure_network_diagnostics.py``).
    ``df_critical`` (e.g. -2.86, the 5% Dickey-Fuller value for a series with a constant; the Engle-Granger value -3.4 is the right one for a regression residual) additionally requires the window's
    Dickey-Fuller t (``df_t``) to be below it; the pass rate on random walks then falls to about the test's size."""
    if window < 30:
        raise GraphError("window >= 30")
    arr = residuals.to_numpy(float)
    n, N = arr.shape
    s_score, kappa, hl = (np.full((n, N), np.nan) for _ in range(3))
    for t in range(window - 1, n):
        w = arr[t - window + 1:t + 1]
        good = np.isfinite(w).all(axis=0)
        if good.sum() == 0:
            continue
        X = np.cumsum(w[:, good], axis=0)
        f = ou_fit_window(X)
        half = f["half_life_periods"]
        valid = (half >= min_half_life) & (half <= max_half_life)
        if df_critical is not None:
            valid = valid & (f["df_t"] < df_critical)
        sc = (X[-1] - f["m"]) / f["sigma_eq"]
        cols = np.flatnonzero(good)
        s_score[t, cols] = np.where(valid, sc, np.nan)
        kappa[t, cols] = np.where(valid, f["kappa"], np.nan)
        hl[t, cols] = np.where(valid, half, np.nan)
    mk = lambda a: pd.DataFrame(a, index=residuals.index, columns=residuals.columns)
    return {"s_score": mk(s_score), "kappa": mk(kappa), "half_life": mk(hl)}


# ------------------------------------------------------------------------------------------------------------------------------------ centrality
@checked_counts(positive=('max_iter',), whole=('max_iter',))
def centrality(W: np.ndarray, edges: np.ndarray | None = None, damping: float = 0.85, tol: float = 1e-12, max_iter: int = 1000) -> pd.DataFrame:
    """degree, strength, eigenvector and PageRank of each node of the weighted undirected graph ``W`` (see the module docstring)."""
    W = np.asarray(W, float)
    n = len(W)
    E = (W > 0) if edges is None else np.asarray(edges, bool)
    deg = E.sum(axis=1).astype(float)
    strength = W.sum(axis=1)
    if W.any():
        vals, vecs = np.linalg.eigh((W + W.T) / 2.0)
        v = np.abs(vecs[:, -1])
        eig = v / np.linalg.norm(v)
    else:
        eig = np.zeros(n)
    pr = np.full(n, 1.0 / n)
    out_s = W.sum(axis=1)
    for _ in range(max_iter):
        dangling = pr[out_s == 0].sum()
        nxt = (1.0 - damping) / n + damping * (W.T @ (pr / np.where(out_s > 0, out_s, 1.0)) + dangling / n)
        if np.abs(nxt - pr).sum() < tol:
            pr = nxt
            break
        pr = nxt
    return pd.DataFrame({"degree": deg, "strength": strength, "eigenvector": eig, "pagerank": pr})


def centrality_panel(series: GraphSeries, dates: pd.DatetimeIndex, which: str = "strength") -> pd.DataFrame:
    """The chosen centrality of every asset on each of ``dates`` using the graph in force on that date."""
    cache: dict = {}
    out = np.full((len(dates), len(series.names)), np.nan)
    gi = series.dates.searchsorted(dates, side="right") - 1
    for t, k in enumerate(gi):
        if k < 0:
            continue
        if k not in cache:
            g = series.graphs[k]
            cache[k] = centrality(g.weights, g.edges)[which].to_numpy()
        out[t] = cache[k]
    return pd.DataFrame(out, index=dates, columns=series.names)


def cross_sectional_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    mu, sd = frame.mean(axis=1), frame.std(axis=1, ddof=1).replace(0.0, np.nan)
    return frame.sub(mu, axis=0).div(sd, axis=0)


# ------------------------------------------------------------------------------------------------------------------------------------ contagion
def propagate(shock: np.ndarray, W: np.ndarray, alpha: float = 0.5, hops: int = 3, normalise: bool = True) -> np.ndarray:
    """``sum_{h=1..hops} alpha^{h-1} A^h shock`` with ``A`` the row-normalised ``W`` (isolated nodes have a zero row)."""
    if not 0.0 <= alpha < 1.0 or hops < 1:
        raise GraphError("0 <= alpha < 1 and hops >= 1")
    W = np.asarray(W, float)
    A = W / np.where(W.sum(axis=1, keepdims=True) > 0, W.sum(axis=1, keepdims=True), 1.0) if normalise else W
    s = np.nan_to_num(np.asarray(shock, float))
    total, cur = np.zeros_like(s), s
    for h in range(hops):
        cur = A @ cur
        total += alpha ** h * cur
    return total


def contagion_factor(state: pd.DataFrame, series: GraphSeries, alpha: float = 0.5, hops: int = 3, distress_only: bool = False, clip: float = 4.0) -> pd.DataFrame:
    """Neighbour-propagated shocks of every date: the shock of an asset is its state ``s`` clipped to ``[-clip, clip]`` (``min(s, 0)`` with ``distress_only``)."""
    state = state.reindex(columns=series.names)
    arr = state.to_numpy(float)
    out = np.full(arr.shape, np.nan)
    gi = series.dates.searchsorted(state.index, side="right") - 1
    for t in range(len(arr)):
        if gi[t] < 0 or not np.isfinite(arr[t]).any():
            continue
        s = np.clip(arr[t], -clip, clip)
        if distress_only:
            s = np.minimum(s, 0.0)
        out[t] = propagate(s, series.graphs[gi[t]].weights, alpha, hops)
    return pd.DataFrame(out, index=state.index, columns=state.columns)


def connectedness_index(series: GraphSeries) -> pd.Series:
    """Largest eigenvalue of the (symmetric, non-negative) weight matrix divided by the number of nodes, per graph date: a spectral measure of how tightly the residuals are tied together."""
    vals = [float(np.linalg.eigvalsh((g.weights + g.weights.T) / 2.0)[-1]) / len(g.names) for g in series.graphs]
    return pd.Series(vals, index=series.dates, name="connectedness")
