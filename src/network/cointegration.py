"""Residual cointegration networks (MASTER_SPEC 7: residual cointegration networks).

The object tested is the *cumulative residual* of each asset over a window (``cumsum`` of the factor-model residual returns, an I(1) path when the residuals are white): two assets whose idiosyncratic
paths share a stochastic trend are cointegrated, their spread is stationary and reverts.

* ``engle_granger``: the two-step test (Engle and Granger 1987; their paper's details are not re-verified here): OLS of ``y`` on ``[1, x]``, then the Dickey-Fuller t statistic of the residual (no deterministic
  term in the second step) with MacKinnon response-surface p-values and critical values that DO account for the estimated first-step regression (``statsmodels.tsa.adfvalues.mackinnonp / mackinnoncrit``;
  MacKinnon 2010 for the critical values, as implemented by statsmodels: the response-surface coefficients were not re-derived here). Checked equal to ``statsmodels.tsa.stattools.coint``. The test is not
  symmetric in ``(y, x)``; ``cointegration_network`` tests both orientations and Bonferroni-adjusts (``2 min p``).
* ``johansen_pair``: the Johansen (1991) trace test for a pair through ``statsmodels.tsa.vector_ar.vecm.coint_johansen`` with its tabulated 90 / 95 / 99 % critical values (no p-values, so no FDR: a
  decision at a stated level; Johansen's paper details not re-verified here).
* ``cointegration_network``: all pairs, FDR (Benjamini-Hochberg or Benjamini-Yekutieli) over the pair p-values. Edge weight ``1 - p``; ``hedge`` is the OLS slope of the better orientation (``dependent[i, j]`` says which asset is the dependent one);
  ``half_life`` the half-life of the spread by an AR(1) fit.

Limits: tests on a single window have low power for persistent-but-stationary spreads (half-life long compared with the window) and are size-distorted by structural breaks, near-unit-root alternatives and
non-normal tails; the number of pairs grows with N^2, so FDR control matters; cointegration found in a window is not a guarantee about the next window (see ``topology``).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from .graphs import Graph, GraphError, GraphSeries, benjamini_hochberg


def cumulative_levels(residuals) -> np.ndarray:
    """Cumulative sum of residual returns over the window (levels up to an additive constant, which cointegration ignores)."""
    a = np.asarray(residuals, float)
    return np.cumsum(a, axis=0)


def _half_life(spread: np.ndarray) -> float:
    s = spread - spread.mean()
    denom = float(s[:-1] @ s[:-1])
    if denom <= 0:
        return float("nan")
    phi = float(s[:-1] @ s[1:] / denom)
    return float(-np.log(2.0) / np.log(phi)) if 0 < phi < 1 else float("inf")


def engle_granger(y, x, trend: str = "c", maxlag: int | None = 0, autolag: str | None = None) -> dict:
    """Engle-Granger test of ``y`` on ``x`` (see the module docstring). ``maxlag=0`` and ``autolag=None`` give the plain Dickey-Fuller step (the ``statsmodels.coint`` convention with those arguments)."""
    from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
    from statsmodels.tsa.stattools import adfuller

    y, x = np.asarray(y, float), np.asarray(x, float)
    if len(y) != len(x) or len(y) < 30 or not (np.isfinite(y).all() and np.isfinite(x).all()):
        raise GraphError("equal-length, finite series with at least 30 observations")
    if trend not in ("c", "ct", "n"):
        raise GraphError("trend must be 'c', 'ct' or 'n'")
    design = np.column_stack([np.ones(len(x)), x]) if trend != "n" else x[:, None]
    if trend == "ct":
        design = np.column_stack([design, np.arange(len(x))])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ coef
    if maxlag == 0 and autolag is None:                                                     # the plain Dickey-Fuller step (no lagged differences), done directly: identical to statsmodels (tested), ~50x faster
        u0, du = resid[:-1], np.diff(resid)
        g = float(u0 @ du / (u0 @ u0))
        s2 = float(np.sum((du - g * u0) ** 2) / (len(du) - 1))
        stat, n_used = g / np.sqrt(s2 / float(u0 @ u0)), len(du)
    else:
        adf = adfuller(resid, maxlag=maxlag, regression="n", autolag=autolag, result_object=False)
        stat, n_used = float(adf[0]), int(adf[3])
    p = float(mackinnonp(stat, regression=trend, N=2))
    try:
        crit = mackinnoncrit(N=2, regression=trend, nobs=n_used)
        crit_note = None
    except (IndexError, KeyError, ValueError):                                              # MacKinnon tabulates no N = 2 critical values without a constant: critical values NaN
        crit = (float("nan"),) * 3
        crit_note = "no critical values are tabulated for trend 'n' with two series"
    slope = float(coef[1] if trend != "n" else coef[0])
    return {"statistic": stat, "p_value": p, "critical_values": {"1%": float(crit[0]), "5%": float(crit[1]), "10%": float(crit[2])}, "hedge": slope, "half_life": _half_life(resid), "n": len(y), "critical_values_note": crit_note}


def johansen_pair(a, b, det_order: int = 0, k_ar_diff: int = 1, level: float = 0.95) -> dict:
    """Johansen trace test of rank 0 against at least 1 (and 1 against 2) for the pair, at ``level`` (0.90, 0.95 or 0.99, the levels statsmodels tabulates)."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    col = {0.90: 0, 0.95: 1, 0.99: 2}.get(round(level, 2))
    if col is None:
        raise GraphError("level must be 0.90, 0.95 or 0.99")
    data = np.column_stack([np.asarray(a, float), np.asarray(b, float)])
    r = coint_johansen(data, det_order, k_ar_diff)
    trace, crit = np.asarray(r.lr1), np.asarray(r.cvt)[:, col]
    rank = 0 if trace[0] < crit[0] else (1 if trace[1] < crit[1] else 2)
    vec = np.asarray(r.evec)[:, 0]
    return {"trace_statistics": trace.tolist(), "critical_values": crit.tolist(), "level": level, "rank": int(rank), "cointegrating_vector": (vec / vec[0]).tolist(), "eigenvalues": np.asarray(r.eig).tolist()}


def cointegration_graph(levels, names=None, q: float = 0.05, fdr: str = "bh", maxlag: int | None = 0, autolag: str | None = None, trend: str = "c") -> Graph:
    """Pairwise Engle-Granger network of the columns of ``levels`` (a window of cumulative residuals)."""
    a = np.asarray(levels, float)
    if a.ndim != 2 or a.shape[1] < 2:
        raise GraphError("a window with at least two columns is needed")
    T, N = a.shape
    names = list(names) if names is not None else [f"X{i}" for i in range(N)]
    good = np.isfinite(a).all(axis=0) & (a.std(axis=0) > 0)
    idx = np.flatnonzero(good)
    iu = [(i, j) for k, i in enumerate(idx) for j in idx[k + 1:]]
    pv, hedge, hl, stat = np.full((N, N), np.nan), np.zeros((N, N)), np.full((N, N), np.nan), np.zeros((N, N))
    dep = np.full((N, N), -1, int)                                                           # dep[i, j]: the index of the dependent (y) asset in the better orientation
    praw = []
    for i, j in iu:
        r1 = engle_granger(a[:, i], a[:, j], trend, maxlag, autolag)
        r2 = engle_granger(a[:, j], a[:, i], trend, maxlag, autolag)
        best = r1 if r1["p_value"] <= r2["p_value"] else r2
        dep[i, j] = dep[j, i] = i if r1["p_value"] <= r2["p_value"] else j
        p = min(1.0, 2.0 * min(r1["p_value"], r2["p_value"]))
        praw.append(p)
        pv[i, j] = pv[j, i] = p
        hedge[i, j] = hedge[j, i] = best["hedge"]
        hl[i, j] = hl[j, i] = best["half_life"]
        stat[i, j] = stat[j, i] = best["statistic"]
    keep = benjamini_hochberg(np.array(praw), q, fdr) if praw else np.array([], bool)
    E = np.zeros((N, N), bool)
    for (i, j), k in zip(iu, keep):
        E[i, j] = E[j, i] = bool(k)
    W = np.where(E, 1.0 - np.nan_to_num(pv, nan=1.0), 0.0)
    return Graph(E, W, W.copy(), names, "cointegration_engle_granger", float(T), None, pv, {"q": q, "fdr": fdr, "half_life": hl, "hedge": hedge, "dependent": dep, "statistic": stat, "n_pairs_tested": len(iu),
                                                                                              "orientations": "both, Bonferroni x2"})


@checked_counts(positive=('step',), whole=('step',))
def dynamic_cointegration_graphs(residuals: pd.DataFrame, window: int = 252, step: int = 21, **kw) -> GraphSeries:
    """One cointegration graph per ``step`` rows from the cumulative residuals of the last ``window`` rows ending at that row (point in time)."""
    if window < 60:
        raise GraphError("window >= 60")
    arr = residuals.to_numpy(float)
    names = list(residuals.columns)
    pos, graphs = [], []
    for p in range(window - 1, len(arr), step):
        w = arr[p - window + 1:p + 1]
        if not np.isfinite(w).all(axis=0).any():
            continue
        graphs.append(cointegration_graph(cumulative_levels(w), names, **kw))
        pos.append(p)
    if not graphs:
        raise GraphError("no window could be tested")
    return GraphSeries(residuals.index[pos], pos, graphs, names, "cointegration_engle_granger", {"window": window, "step": step})
