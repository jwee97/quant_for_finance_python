"""Structural break detection (MASTER_SPEC section 9): OLS-CUSUM, Page's CUSUM, Chow, sup-F / sup-Wald with critical values by simulation, and Bai-Perron-style dynamic programming.

**Retrospective vs online.** The Chow, sup-F, OLS-CUSUM tests and the dynamic-programming break dates condition on the whole sample (they are *retrospective*: a break date found at the end of
the sample is not something that was known at that date). Page's CUSUM (``page_cusum``) is one-sided in time: the statistic at t uses x_1..x_t only (*online*). Results say which they are.

Model for the tests: y_t = x_t' beta + e_t, e_t ~ iid N(0, s^2) (the finite-sample critical values assume this; the asymptotic ones need only the usual conditions for iid-type errors, not
heteroskedasticity- or autocorrelation-robust ones: with serially correlated or heteroskedastic errors the sizes are wrong, which the docs state).

* **Chow** (known date s): F = [(RSS_r - RSS_u)/p] / [RSS_u/(n - 2p)] ~ F(p, n - 2p) under the null.
* **sup-F** (Quandt 1960; Andrews 1993): max_s F_s over s in [trim n, (1 - trim) n]. Under the null the distribution does not depend on beta or s^2, and for fixed X it is *pivotal*, so the
  finite-sample critical value is obtained by simulating the statistic itself on Gaussian noise with the same design (``supf_critical_value(..., design=X)``). The asymptotic critical value is the
  simulated quantile of sup_{l in [pi, 1-pi]} ||B_p(l)||^2 / (l (1 - l)) with B_p a p-dimensional Brownian bridge (``asymptotic_supf_critical_value``). sup-Wald = n (RSS_r - RSS_u)/RSS_u at the
  maximising date; with p F = Wald asymptotically.
* **OLS-CUSUM** (Ploberger and Kramer 1992): max_t |sum_{i <= t} e_i| / (s sqrt(n)) -> sup |Brownian bridge|, Kolmogorov distribution.
* **Page CUSUM** (Page 1954): S_t = max(0, S_{t-1} + z_t - k) for upward shifts (and the mirror for downward) with standardised z_t from a *given* reference mean and standard deviation.
* **Dynamic programming** (Bai and Perron 1998; the algorithm of Bellman, as in Bai-Perron 2003): the global minimiser of the total sum of squared residuals over all partitions with at most m
  breaks and segments of at least h observations, computed in O(m n^2) from segment costs. Selection by BIC or the LWZ criterion of Liu, Wu and Zidek (1997) as used by Bai and Perron
  (2003). Bai-Perron's sequential supF(l+1 | l) tests are *not* implemented. A ``gaussian`` cost (n_ij log sigma^2_ij) detects shifts in mean and variance for the constant-only model.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

__all__ = ["chow_test", "sup_f_test", "supf_critical_value", "asymptotic_supf_critical_value", "ols_cusum", "page_cusum", "page_cusum_arl", "bai_perron", "segment_costs"]


def _design(y, X):
    y = np.asarray(y, float).ravel()
    if not np.isfinite(y).all():
        raise ValueError("y contains a missing or infinite value")
    if np.ptp(y) <= 1e-12 * max(1.0, float(np.abs(y).max())) if len(y) else False:
        raise ValueError("the series is constant (no variation): a break, instability or segmentation is undefined; refuse rather than normalise rounding noise by a zero scale")
    X = np.ones((len(y), 1)) if X is None else np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    if len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("X must be finite with one row per observation")
    return y, X


def _rss(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return float(r @ r), r


def _split_rss(y, X, lo: int, hi: int):
    """RSS of the two-regime model with the break after observation s (first regime has s observations) for s = lo..hi, via cumulative moments."""
    n, p = X.shape
    XX = np.cumsum(X[:, :, None] * X[:, None, :], axis=0)
    Xy = np.cumsum(X * y[:, None], axis=0)
    yy = np.cumsum(y ** 2)
    s = np.arange(lo, hi + 1)
    def rss(xx, xy, y2):
        sol = np.linalg.solve(xx, xy[..., None])[..., 0]
        return y2 - (xy * sol).sum(-1)
    first = rss(XX[s - 1], Xy[s - 1], yy[s - 1])
    second = rss(XX[-1] - XX[s - 1], Xy[-1] - Xy[s - 1], yy[-1] - yy[s - 1])
    return s, first + second


def _bounds(n, p, trim, min_seg=None):
    h = int(np.ceil(trim * n)) if min_seg is None else int(min_seg)
    h = max(h, p + 1)
    if n < 2 * h + 1:
        raise ValueError(f"{n} observations are too few for a minimum segment of {h}")
    return h, n - h


def chow_test(y, break_index: int, X=None) -> dict:
    """Chow test of equal coefficients before and after ``break_index`` (the first regime is observations 0..break_index-1). Retrospective; the date is taken as known."""
    y, X = _design(y, X)
    n, p = X.shape
    if not p + 1 <= break_index <= n - p - 1:
        raise ValueError("each regime needs more observations than coefficients")
    r, _ = _rss(y, X)
    u = _rss(y[:break_index], X[:break_index])[0] + _rss(y[break_index:], X[break_index:])[0]
    F = ((r - u) / p) / (u / (n - 2 * p))
    return {"F": float(F), "p_value": float(stats.f.sf(F, p, n - 2 * p)), "df": (p, n - 2 * p), "break_index": int(break_index), "kind": "retrospective"}


def sup_f_test(y, X=None, trim: float = 0.15) -> dict:
    """sup-F (and sup-Wald) over candidate break dates with the given trimming; also returns the F path and the arg-max date (retrospective)."""
    y, X = _design(y, X)
    n, p = X.shape
    if not 0.0 < trim < 0.5:
        raise ValueError("trim must be in (0, 0.5)")
    lo, hi = _bounds(n, p, trim)
    r, _ = _rss(y, X)
    s, u = _split_rss(y, X, lo, hi)
    F = ((r - u) / p) / (u / (n - 2 * p))
    wald = n * (r - u) / u
    j = int(np.argmax(F))
    return {"sup_f": float(F[j]), "sup_wald": float(wald[int(np.argmax(wald))]), "break_index": int(s[j]), "f_path": F, "candidates": s, "trim": trim, "p": p, "n": n, "kind": "retrospective"}


def supf_critical_value(n: int, p: int = 1, trim: float = 0.15, level: float = 0.05, reps: int = 3000, seed: int = 0, design=None) -> float:
    """Finite-sample critical value of sup-F by simulating the statistic under the Gaussian null with the given design (default: p iid N(0,1) regressors, or a constant if p = 1 and design is None).

    For a fixed design the null distribution is free of beta and sigma, so this is exact up to Monte Carlo error.
    """
    rng = np.random.default_rng(seed)
    if design is not None:
        X = np.asarray(design, float)
        X = X[:, None] if X.ndim == 1 else X
        n, p = X.shape
        fixed = True
    else:
        X, fixed = None, False
    lo, hi = _bounds(n, p, trim)
    vals = np.empty(reps)
    if (design is None and p == 1) or (design is not None and p == 1 and np.allclose(X, 1.0)):
        e = rng.standard_normal((reps, n))                                                  # constant-only: vectorised over replications
        c = np.cumsum(e, axis=1)
        c2 = np.cumsum(e ** 2, axis=1)
        s = np.arange(lo, hi + 1)
        tot_ss = c2[:, -1] - c[:, -1] ** 2 / n
        a = c2[:, s - 1] - c[:, s - 1] ** 2 / s
        b = (c2[:, -1:] - c2[:, s - 1]) - (c[:, -1:] - c[:, s - 1]) ** 2 / (n - s)
        u = a + b
        vals = (((tot_ss[:, None] - u)) / (u / (n - 2))).max(1)
    else:
        for i in range(reps):
            Xi = X if fixed else np.column_stack([np.ones(n), rng.standard_normal((n, p - 1))]) if p > 1 else np.ones((n, 1))
            e = rng.standard_normal(n)
            r, _ = _rss(e, Xi)
            _, u = _split_rss(e, Xi, lo, hi)
            vals[i] = (((r - u) / p) / (u / (n - 2 * p))).max()
    return float(np.quantile(vals, 1.0 - level))


def asymptotic_supf_critical_value(p: int = 1, trim: float = 0.15, level: float = 0.05, reps: int = 20000, grid: int = 1000, seed: int = 0) -> float:
    """Simulated quantile of sup_{l in [trim, 1-trim]} ||B_p(l)||^2 / (l (1 - l)), the null limit of sup-F * p (= sup-Wald) of Andrews (1993) for pure structural change; B_p is a
    p-dimensional Brownian bridge, discretised on ``grid`` points. The discretisation makes the simulated value slightly small (the sup over a grid underestimates the continuous sup)."""
    rng = np.random.default_rng(seed)
    l = np.arange(1, grid) / grid
    sel = (l >= trim) & (l <= 1 - trim)
    vals = np.empty(reps)
    chunk = 500
    for a in range(0, reps, chunk):
        m = min(chunk, reps - a)
        w = np.cumsum(rng.standard_normal((m, p, grid)), axis=2) / np.sqrt(grid)
        bridge = w[:, :, :-1] - l[None, None, :] * w[:, :, -1:]
        q = (bridge ** 2).sum(1) / (l * (1 - l))[None, :]
        vals[a: a + m] = q[:, sel].max(1)
    return float(np.quantile(vals, 1.0 - level))


def ols_cusum(y, X=None) -> dict:
    """OLS-CUSUM test of parameter constancy: max_t |sum_{i<=t} e_i| / (s sqrt(n)), p-value from the Kolmogorov distribution (asymptotic). Retrospective."""
    y, X = _design(y, X)
    n, p = X.shape
    if n <= p + 5:
        raise ValueError("too few observations")
    rss, e = _rss(y, X)
    s = np.sqrt(rss / (n - p))
    path = np.cumsum(e) / (s * np.sqrt(n))
    stat = float(np.abs(path).max())
    return {"statistic": stat, "p_value": float(stats.kstwobign.sf(stat)), "critical_5pct": float(stats.kstwobign.isf(0.05)), "argmax": int(np.argmax(np.abs(path))), "path": path, "kind": "retrospective"}


def page_cusum(x, mu0: float, sigma0: float, k: float = 0.5, h: float = 5.0) -> dict:
    """Two-sided Page CUSUM on z_t = (x_t - mu0) / sigma0 with allowance k and decision interval h (in standard-deviation units). **Online**: statistic t uses x_1..x_t only; ``alarm`` is the
    first t at which either statistic exceeds h (None if never), ``start`` an estimate of the change time (last time the statistic was zero before the alarm)."""
    x = np.asarray(x, float).ravel()
    if sigma0 <= 0 or k < 0 or h <= 0 or not np.isfinite(x).all():
        raise ValueError("need sigma0 > 0, k >= 0, h > 0 and finite data")
    z = (x - mu0) / sigma0
    up = np.zeros(len(z))
    dn = np.zeros(len(z))
    for t in range(len(z)):
        up[t] = max(0.0, (up[t - 1] if t else 0.0) + z[t] - k)
        dn[t] = max(0.0, (dn[t - 1] if t else 0.0) - z[t] - k)
    hit = np.flatnonzero((up > h) | (dn > h))
    alarm = int(hit[0]) if len(hit) else None
    start = direction = None
    if alarm is not None:
        series = up if up[alarm] > h else dn
        direction = "up" if up[alarm] > h else "down"
        zeros = np.flatnonzero(series[:alarm] == 0)
        start = int(zeros[-1]) + 1 if len(zeros) else 0
    return {"up": up, "down": dn, "alarm": alarm, "estimated_change_index": start, "direction": direction, "kind": "online"}


@checked_counts(finite=("shift",))                                              # a shift may be negative; NaN used to hang the simulation
def page_cusum_arl(k: float, h: float, shift: float = 0.0, reps: int = 400, max_len: int = 20000, seed: int = 0) -> dict:
    """Monte Carlo average run length (steps to the first alarm) of the two-sided Page CUSUM for N(shift, 1) data; ``shift = 0`` is the in-control ARL, ``shift != 0`` the detection delay."""
    rng = np.random.default_rng(seed)
    runs = np.empty(reps)
    for i in range(reps):
        up = dn = 0.0
        t = 0
        while t < max_len:
            z = shift + rng.standard_normal()
            up = max(0.0, up + z - k)
            dn = max(0.0, dn - z - k)
            t += 1
            if up > h or dn > h:
                break
        runs[i] = t
    return {"arl": float(runs.mean()), "se": float(runs.std(ddof=1) / np.sqrt(reps)), "censored": int((runs >= max_len).sum())}


# ------------------------------------------------------------------------------------------------------------------------------------ dynamic programming
def segment_costs(y, X=None, cost: str = "ssr", min_seg: int = 5) -> np.ndarray:
    """C[i, j] = cost of one segment covering observations i..j-1 (inf where it is shorter than ``min_seg``). ``ssr``: OLS residual sum of squares; ``gaussian``: n_ij log(RSS_ij / n_ij) (constant-only)."""
    y, X = _design(y, X)
    n, p = X.shape
    if cost not in ("ssr", "gaussian"):
        raise ValueError("cost must be ssr or gaussian")
    if cost == "gaussian" and p != 1:
        raise ValueError("the gaussian (mean and variance) cost needs the constant-only model")
    h = max(int(min_seg), p + 1)
    C = np.full((n + 1, n + 1), np.inf)
    XX = np.vstack([np.zeros((1, p, p)), np.cumsum(X[:, :, None] * X[:, None, :], axis=0)])
    Xy = np.vstack([np.zeros((1, p)), np.cumsum(X * y[:, None], axis=0)])
    yy = np.concatenate(([0.0], np.cumsum(y ** 2)))
    for i in range(0, n - h + 1):
        j = np.arange(i + h, n + 1)
        xx, xy, y2 = XX[j] - XX[i], Xy[j] - Xy[i], yy[j] - yy[i]
        sol = np.linalg.solve(xx, xy[..., None])[..., 0]
        rss = np.maximum(y2 - (xy * sol).sum(-1), 0.0)
        C[i, j] = rss if cost == "ssr" else (j - i) * np.log(np.maximum(rss, 1e-300) / (j - i))
    return C


@dataclass
class BaiPerronResult:
    n: int
    p: int
    cost: str
    min_seg: int
    max_breaks: int
    breaks: dict                       # m -> list of break indices (the first observation of each new segment)
    total_cost: dict                   # m -> minimal total cost with m breaks
    criteria: dict                     # m -> {"bic": .., "lwz": ..}
    selected: dict                     # {"bic": m, "lwz": m}
    segments: dict = field(default_factory=dict)   # selected-by-BIC segments with their coefficients
    kind: str = "retrospective"


def bai_perron(y, X=None, max_breaks: int = 4, min_seg: int | None = None, cost: str = "ssr", trim: float = 0.1) -> BaiPerronResult:
    """Global optimal segmentation with up to ``max_breaks`` breaks by dynamic programming. ``min_seg`` defaults to ``ceil(trim * n)``. Retrospective (uses the whole sample)."""
    y, X = _design(y, X)
    n, p = X.shape
    h = max(int(np.ceil(trim * n)) if min_seg is None else int(min_seg), p + 1)
    if max_breaks < 0 or n < (max_breaks + 1) * h:
        raise ValueError(f"{n} observations cannot hold {max_breaks + 1} segments of at least {h}")
    C = segment_costs(y, X, cost, h)
    M = int(max_breaks)
    F = np.full((M + 1, n + 1), np.inf)
    arg = np.zeros((M + 1, n + 1), int)
    F[0] = C[0]
    for m in range(1, M + 1):
        for j in range(h * (m + 1), n + 1):
            i = np.arange(h * m, j - h + 1)
            cand = F[m - 1, i] + C[i, j]
            k = int(np.argmin(cand))
            F[m, j], arg[m, j] = cand[k], i[k]
    breaks: dict = {0: []}
    for m in range(1, M + 1):
        b, j = [], n
        for mm in range(m, 0, -1):
            j = arg[mm, j]
            b.append(int(j))
        breaks[m] = sorted(b)
    total = {m: float(F[m, n]) for m in range(M + 1)}
    crit: dict = {}
    for m in range(M + 1):
        k = (m + 1) * p + m
        if cost == "ssr":
            ssr = max(total[m], 1e-300)
            bic = n * np.log(ssr / n) + k * np.log(n)
            lwz = np.log(ssr / (n - k)) + k * 0.299 * np.log(n) ** 2.1 / n
        else:
            bic = total[m] + (2 * (m + 1) + m) * np.log(n)                                    # parameters: a mean and a variance per segment (2 (m + 1)) plus the m break dates = 3 m + 2; cost = -2 log-likelihood up to constants
            lwz = float("nan")
        crit[m] = {"bic": float(bic), "lwz": float(lwz)}
    sel = {"bic": min(crit, key=lambda m: crit[m]["bic"])}
    sel["lwz"] = min(crit, key=lambda m: crit[m]["lwz"]) if cost == "ssr" else None
    edges = [0] + breaks[sel["bic"]] + [n]
    segs = []
    for a, b in zip(edges[:-1], edges[1:]):
        beta, *_ = np.linalg.lstsq(X[a:b], y[a:b], rcond=None)
        r = y[a:b] - X[a:b] @ beta
        segs.append({"start": int(a), "end": int(b), "coef": beta.tolist(), "sd": float(r.std(ddof=0))})
    return BaiPerronResult(n, p, cost, h, M, breaks, total, crit, sel, {"bic": segs})
