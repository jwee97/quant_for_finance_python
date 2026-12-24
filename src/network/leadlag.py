"""Lead-lag networks (MASTER_SPEC 7: lead-lag networks).

A directed edge ``i -> j`` says: the past of ``i`` helps to predict ``j`` (association in the sense of prediction, not causation: a common driver that reaches ``i`` before ``j`` produces the same edge).

* ``lagged_cross_correlation``: ``C_k[i, j] = corr(x_i[t], x_j[t + k])``, ``k = 1..K``. ``lead_lag_network`` tests every ordered pair at every lag with the t-test of a correlation
  (classical ``t = r sqrt((n - 2) / (1 - r^2))`` with ``robust=False``; by default the White-type ``t = r / se`` with ``se^2 = var(z_i[t] z_j[t+k]) / n``, valid under conditional heteroskedasticity, see ``_robust_t``), combines the K lags of a pair by the Sidak rule ``1 - (1 - p_min)^K`` and controls the false discovery rate over the N(N-1) ordered pairs
  (Benjamini-Yekutieli by default: the pair statistics share assets, so independence cannot be assumed). Use RESIDUALS: raw returns share the market and every pair would be 'significant'.
* ``granger_f_test``: pairwise Granger-type F test (Granger 1969: the original paper's details are not re-verified here): does adding ``p`` lags of ``x`` to an AR(``p``) of ``y`` reduce the residual sum of
  squares? ``F = ((RSS_r - RSS_u) / p) / (RSS_u / (n - 2p - 1))``. Checked against ``statsmodels.tsa.stattools.grangercausalitytests``. It is a PAIRWISE test: a third asset that drives both produces edges
  (conditional Granger needs a multivariate model that is high-dimensional here); the FDR rule is as above.
* Asynchronous data: daily bars of assets that close at the same moment are synchronous and the lagged correlation is the right tool; assets whose closes differ (different time zones, stale prices of illiquid
  names) have lead-lag partly from non-synchronicity (Lo and MacKinlay's non-trading effect) rather than information flow. For irregularly observed (tick) data this module offers the Hayashi-Yoshida
  covariation estimator (``hayashi_yoshida``: no synchronisation, hence no Epps-type bias) and a lead-lag contrast over a grid of shifts (``hy_lead_lag``, a NORMALISED variant of the contrast of Hoffmann,
  Rosenbaum and Yoshida 2013; the paper's contrast is the unnormalised covariation). No tick data are held by the platform: both run on arrays you supply or on simulations, and the platform's daily ETF
  panels cannot test them.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps

from .graphs import GraphError, benjamini_hochberg


@dataclass
class DirectedGraph:
    edges: np.ndarray                    # edges[i, j]: i -> j
    weights: np.ndarray                  # |correlation| (or sqrt F-based effect) on the edges
    signed: np.ndarray
    lags: np.ndarray                     # best lag per ordered pair (0 where no edge)
    pvalues: np.ndarray
    names: list
    method: str
    info: dict = field(default_factory=dict)

    @property
    def n_edges(self) -> int:
        return int(self.edges.sum())

    def leader_score(self) -> pd.Series:
        """Out-strength minus in-strength: positive for assets whose past informs others more than others' pasts inform them."""
        return pd.Series(self.weights.sum(axis=1) - self.weights.sum(axis=0), index=self.names, name="leader_score")

    def undirected_weights(self) -> np.ndarray:
        return np.maximum(self.weights, self.weights.T)


@checked_counts(non_negative=('max_lag',), whole=('max_lag',))
def lagged_cross_correlation(x, max_lag: int = 5) -> np.ndarray:
    """``(K, N, N)`` array, element ``[k-1, i, j] = corr(x_i[t], x_j[t + k])`` over the ``T - k`` overlapping rows."""
    a = np.asarray(x, float)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise GraphError("a complete 2-d array is needed")
    T, N = a.shape
    if max_lag < 1 or T < max_lag + 20:
        raise GraphError("max_lag >= 1 and at least max_lag + 20 rows")
    out = np.zeros((max_lag, N, N))
    for k in range(1, max_lag + 1):
        u, v = a[:-k], a[k:]
        uc, vc = u - u.mean(axis=0), v - v.mean(axis=0)
        den = np.sqrt((uc ** 2).sum(axis=0))[:, None] * np.sqrt((vc ** 2).sum(axis=0))[None, :]
        out[k - 1] = (uc.T @ vc) / np.where(den > 0, den, np.nan)
    return out


def _robust_t(a: np.ndarray, max_lag: int) -> np.ndarray:
    """White-type t statistics of the lagged correlations, ``(K, N, N)``: ``t = r / se`` with ``se^2 = var(z_i[t] z_j[t+k]) / n``, ``z`` the standardised overlapping rows. The product ``z_i[t] z_j[t+k]``
    has mean ``r`` and, under 'no lead-lag' (a martingale-difference null: the product is conditionally mean zero), is serially uncorrelated EVEN when the volatility is stochastic and common to all assets;
    its variance is estimated from the data instead of being assumed equal to ``1 - r^2``, so conditional heteroskedasticity no longer inflates the false-edge rate (measured by
    ``scripts/measure_network_diagnostics.py``). It does not repair a conditional MEAN dependence (that is what an edge is) or serial correlation of the squared products under a non-martingale null."""
    T, N = a.shape
    out = np.zeros((max_lag, N, N))
    for k in range(1, max_lag + 1):
        u, v = a[:-k], a[k:]
        n = len(u)
        uc, vc = u - u.mean(axis=0), v - v.mean(axis=0)
        z, w = uc / np.maximum(np.sqrt((uc ** 2).mean(axis=0)), 1e-300), vc / np.maximum(np.sqrt((vc ** 2).mean(axis=0)), 1e-300)
        r = (z.T @ w) / n
        var = ((z ** 2).T @ (w ** 2)) / n - r ** 2                                            # E[(z w)^2] - r^2
        out[k - 1] = r / np.sqrt(np.maximum(var, 1e-12) / (n - 2))
    return out


@checked_counts(non_negative=('max_lag',), whole=('max_lag',))
def lead_lag_network(x, names=None, max_lag: int = 3, q: float = 0.05, fdr: str = "by", min_abs: float = 0.0, robust: bool = True) -> DirectedGraph:
    a = np.asarray(x, float)
    C = lagged_cross_correlation(a, max_lag)
    T, N = a.shape
    names = list(names) if names is not None else [f"X{i}" for i in range(N)]
    n = T - np.arange(1, max_lag + 1)
    r = np.clip(np.nan_to_num(C), -0.999999, 0.999999)
    t = _robust_t(a, max_lag) if robust else r * np.sqrt((n[:, None, None] - 2) / (1.0 - r ** 2))
    p = 2.0 * sps.t.sf(np.abs(t), (n - 2)[:, None, None])
    pmin = p.min(axis=0)
    best = p.argmin(axis=0)
    psid = 1.0 - (1.0 - pmin) ** max_lag
    off = ~np.eye(N, dtype=bool)
    keep = np.zeros((N, N), bool)
    keep[off] = benjamini_hochberg(psid[off], q, fdr)
    ridx = np.take_along_axis(r, best[None], axis=0)[0]
    keep &= np.abs(ridx) >= min_abs
    lags = np.where(keep, best + 1, 0)
    return DirectedGraph(keep, np.where(keep, np.abs(ridx), 0.0), np.where(keep, ridx, 0.0), lags, np.where(off, psid, np.nan), names, "lagged_correlation",
                         {"max_lag": max_lag, "q": q, "fdr": fdr, "robust": robust, "n_ordered_pairs": int(N * (N - 1)), "note": "association, not causation; pairwise; " + ("heteroskedasticity-robust (White-type) t statistics; " if robust else "classical t statistics: valid for iid homoskedastic rows only (a persistent common stochastic volatility inflates the false-edge rate: see the documentation); ") + "serial correlation of residuals makes p-values optimistic"})


def granger_f_test(y, x, p: int = 1) -> dict:
    """Pairwise F test that ``x`` Granger-causes ``y`` (see the module docstring). Intercept in both regressions; ``n - p`` usable rows."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(y)
    if n != len(x) or p < 1 or n < 3 * p + 10:
        raise GraphError("equal lengths, p >= 1 and at least 3p + 10 rows")
    Y = y[p:]
    own = np.column_stack([y[p - k:n - k] for k in range(1, p + 1)])
    other = np.column_stack([x[p - k:n - k] for k in range(1, p + 1)])
    ones = np.ones((n - p, 1))
    Xr, Xu = np.hstack([ones, own]), np.hstack([ones, own, other])
    rss_r = float(np.sum((Y - Xr @ np.linalg.lstsq(Xr, Y, rcond=None)[0]) ** 2))
    bu = np.linalg.lstsq(Xu, Y, rcond=None)[0]
    rss_u = float(np.sum((Y - Xu @ bu) ** 2))
    df2 = n - p - Xu.shape[1]
    f = ((rss_r - rss_u) / p) / (rss_u / df2)
    return {"F": float(f), "p_value": float(sps.f.sf(f, p, df2)), "df": (p, int(df2)), "sum_lag_coefficients": float(bu[1 + p:].sum())}


def granger_network(x, names=None, p: int = 1, q: float = 0.05, fdr: str = "by") -> DirectedGraph:
    a = np.asarray(x, float)
    T, N = a.shape
    if not np.isfinite(a).all():
        raise GraphError("a complete array is needed")
    names = list(names) if names is not None else [f"X{i}" for i in range(N)]
    pv = np.full((N, N), np.nan)
    eff = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                r = granger_f_test(a[:, j], a[:, i], p)                           # i -> j: does i's past help j
                pv[i, j] = r["p_value"]
                eff[i, j] = r["sum_lag_coefficients"]
    off = ~np.eye(N, dtype=bool)
    keep = np.zeros((N, N), bool)
    keep[off] = benjamini_hochberg(pv[off], q, fdr)
    return DirectedGraph(keep, np.where(keep, np.abs(eff), 0.0), np.where(keep, eff, 0.0), np.where(keep, p, 0), pv, names, f"granger_p{p}",
                         {"p": p, "q": q, "fdr": fdr, "n_ordered_pairs": int(N * (N - 1)), "note": "pairwise Granger-type prediction test, not causality; weight is |sum of the x lag coefficients|"})


# ------------------------------------------------------------------------------------------------------------------------------------ asynchronous data
def hayashi_yoshida(tx, px, ty, py) -> float:
    """Hayashi-Yoshida (2005, Bernoulli 11(2):359-379) covariation of two price processes observed at their own, asynchronous, increasing times: the sum over pairs of increments whose observation intervals
    overlap, ``sum_{i,j} dX_i dY_j 1{(t_{i-1}, t_i] meets (s_{j-1}, s_j]}``. No interpolation or previous-tick synchronisation. Unbiased for the integrated covariance of continuous semimartingales
    without microstructure noise (checked by simulation); the noise-free assumption is not credible for tick data."""
    tx, px, ty, py = (np.asarray(v, float) for v in (tx, px, ty, py))
    if len(tx) != len(px) or len(ty) != len(py) or len(tx) < 2 or len(ty) < 2 or np.any(np.diff(tx) <= 0) or np.any(np.diff(ty) <= 0):
        raise GraphError("times must be strictly increasing and match the prices (at least two each)")
    dx, dy = np.diff(px), np.diff(py)
    xs, xe, ys, ye = tx[:-1], tx[1:], ty[:-1], ty[1:]
    cs = np.r_[0.0, np.cumsum(dy)]
    lo = np.searchsorted(ye, xs, side="right")                                           # first Y interval ending after the X interval starts
    hi = np.searchsorted(ys, xe, side="left")                                            # Y intervals starting before the X interval ends
    hi = np.maximum(hi, lo)
    return float(np.sum(dx * (cs[hi] - cs[lo])))


def previous_tick_covariance(tx, px, ty, py, grid) -> float:
    """The classical synchronised estimator: sample both at the grid points by the last observation (previous tick) and sum products of increments. Biased towards zero when the grid is fine compared
    with the sampling intensity (the Epps effect); kept as the comparison for ``hayashi_yoshida``."""
    gx = np.asarray(px)[np.clip(np.searchsorted(tx, grid, side="right") - 1, 0, len(px) - 1)]
    gy = np.asarray(py)[np.clip(np.searchsorted(ty, grid, side="right") - 1, 0, len(py) - 1)]
    return float(np.sum(np.diff(gx) * np.diff(gy)))


def hy_lead_lag(tx, px, ty, py, shifts) -> dict:
    """The Hayashi-Yoshida lead-lag contrast over ``shifts``: for each ``theta`` the normalised covariation of ``X`` and ``Y`` with ``Y``'s times moved by ``-theta``,
    ``|HY_theta| / sqrt(sum dX^2 sum dY^2)``. The shift maximising it estimates how long ``Y`` lags ``X`` (positive: ``X`` leads). Normalised variant of Hoffmann, Rosenbaum and Yoshida (2013)
    Bernoulli 19(2):426-461 (whose contrast is unnormalised); consistency claims in the paper are for their contrast and conditions, not verified here for this variant."""
    tx, px, ty, py = (np.asarray(v, float) for v in (tx, px, ty, py))
    qx, qy = float(np.sum(np.diff(px) ** 2)), float(np.sum(np.diff(py) ** 2))
    shifts = np.asarray(shifts, float)
    vals = np.array([abs(hayashi_yoshida(tx, px, ty - th, py)) / np.sqrt(qx * qy) for th in shifts])
    signed = np.array([hayashi_yoshida(tx, px, ty - th, py) / np.sqrt(qx * qy) for th in shifts])
    return {"shifts": shifts, "contrast": vals, "signed": signed, "theta_hat": float(shifts[int(np.argmax(vals))]), "max_contrast": float(vals.max())}
