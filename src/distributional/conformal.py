"""Conformal prediction for time series and forecast-interval recalibration (S10.0.10, S10.0.11, S10.0.12).

Split conformal (Papadopoulos 2002; Lei et al. 2018). With ``n`` calibration conformity scores ``s_i`` the interval built with the ``ceil((n + 1)(1 - alpha))``-th smallest score ``q`` covers a new point with
probability at least ``1 - alpha`` WHEN the calibration and test points are exchangeable. Scores: ``abs`` (``|y - mid|``, interval ``mid +- q``), ``scaled`` (``|y - mid| / scale``, interval
``mid +- q scale``: locally adaptive) and ``cqr`` (``max(lo - y, y - hi)``, interval ``[lo - q, hi + q]``: conformalised quantile regression, Romano, Patterson and Candes 2019).

Time series are not exchangeable, so the guarantee does not hold and the module says what it offers instead:

``online_conformal(method='split')``     the quantile of the most recent ``window`` scores whose outcomes were KNOWN at the forecast origin (``delay`` periods back at least): no coverage guarantee;
                                         empirical coverage is reported with a Wilson interval.
``method='weighted'``                    the same with weights ``rho^age`` (non-exchangeable conformal prediction, Barber, Candes, Ramdas and Tibshirani 2023: its coverage gap is bounded by the total variation between
                                         recent and old scores' distributions, which is not known; the decay trades bias against variance).
``method='aci'``                         adaptive conformal inference (Gibbs and Candes 2021): ``alpha_{t+1} = alpha_t + gamma (alpha - err_t)``. For ANY sequence of outcomes the long-run average error obeys
                                         ``|mean(err) - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T)`` (Proposition 4.1, verified in the paper's text on arXiv; for a delay above one the bound below is our own extension) provided the interval is the whole line when ``alpha_t <= 0`` and empty when
                                         ``alpha_t >= 1``, as implemented here. That is a guarantee about the AVERAGE over time: coverage during a particular regime, or conditional on the features, is not guaranteed
                                         and the tests show it failing for a stretch after a shift. The bound is checked numerically on adversarial sequences.

Recalibration of a whole predictive distribution (``PITRecalibrator``; the idea of Kuleshov, Fenner and Ermon 2018): fit the empirical distribution ``G`` of the PITs of EARLIER forecasts, then
use ``F^{-1}(G^{-1}(tau))`` as the ``tau``-quantile. If the PITs of the calibration set and the test set have the same law this makes the test PITs uniform; like every post-hoc calibration it assumes the
miscalibration is stable, which is stated, and it is fitted on forecasts whose outcomes were realised before the forecast being recalibrated.
"""

from __future__ import annotations

import math

import numpy as np

from . import scoring as sc

SCORE_TYPES = ("abs", "scaled", "cqr")
METHODS = ("split", "weighted", "aci")


def conformal_quantile(scores, alpha: float, weights=None) -> float:
    """Finite-sample conformal quantile: the ``ceil((n + 1)(1 - alpha))``-th smallest score (``+inf`` when that rank exceeds ``n``). With ``weights`` (non-negative), the ``(1 - alpha)`` quantile of the weighted
    empirical distribution of the scores with the weight of the new point (1, at the largest age-weight convention: the maximum weight) placed at ``+inf`` (Barber et al. 2023)."""
    s = sc.as_vector(scores, "scores", min_len=0, finite=True) if len(np.atleast_1d(scores)) else np.array([])
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    n = len(s)
    if n == 0:
        return float("inf")
    if weights is None:
        k = int(math.ceil((n + 1) * (1.0 - alpha)))
        return float("inf") if k > n else float(np.sort(s)[k - 1])
    w = sc.as_vector(weights, "weights")
    if len(w) != n or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per score, not all zero")
    order = np.argsort(s)
    cw = np.cumsum(w[order]) / (w.sum() + w.max())                                          # the test point's own weight (that of the newest score) sits at +inf
    k = int(np.searchsorted(cw, 1.0 - alpha, side="left"))
    return float("inf") if k >= n else float(s[order][k])


def _scores(kind: str, y, mid, scale, lo, hi) -> np.ndarray:
    if kind == "abs":
        return np.abs(y - mid)
    if kind == "scaled":
        return np.abs(y - mid) / scale
    return np.maximum(lo - y, y - hi)


def _interval(kind: str, q: float, mid, scale, lo, hi):
    if np.isposinf(q):
        return -np.inf, np.inf
    if np.isneginf(q):
        return np.inf, -np.inf                                                               # the empty set
    if kind == "abs":
        return mid - q, mid + q
    if kind == "scaled":
        return mid - q * scale, mid + q * scale
    return lo - q, hi + q


def _check_series(kind, y, mid, scale, lo, hi):
    if kind not in SCORE_TYPES:
        raise ValueError(f"score must be one of {list(SCORE_TYPES)}")
    y = sc.as_vector(y, "y", min_len=30)
    n = len(y)
    if kind in ("abs", "scaled"):
        mid = sc.as_vector(mid, "mid", min_len=n)
        if len(mid) != n:
            raise ValueError("mid must have one value per outcome")
    else:
        lo, hi = sc.as_vector(lo, "lo", min_len=n), sc.as_vector(hi, "hi", min_len=n)
        if len(lo) != n or len(hi) != n or np.any(hi < lo):
            raise ValueError("lo and hi must have one value per outcome with hi >= lo")
        mid = np.zeros(n)
    if kind == "scaled":
        scale = sc.as_vector(scale, "scale", min_len=n)
        if len(scale) != n or np.any(scale <= 0):
            raise ValueError("scale must be positive, one per outcome")
    else:
        scale = np.ones(n)
    return y, mid, scale, (np.zeros(n) if lo is None else lo), (np.zeros(n) if hi is None else hi)


def online_conformal(y, mid=None, alpha: float = 0.1, method: str = "split", score: str = "abs", scale=None, lo=None, hi=None, window: int = 250, min_calibration: int = 30, delay: int = 1,
                     gamma: float = 0.01, decay: float = 0.99) -> dict:
    """Sequential intervals for ``y[t]`` using only scores of outcomes at least ``delay`` periods old (``delay = 1`` for one-step forecasts, the horizon for multi-step ones). Returns the intervals, the miss indicators,
    the ``alpha_t`` path (ACI), the coverage with its Wilson interval, the mean finite width and, for ACI, the bound of Gibbs and Candes and whether it was met."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {list(METHODS)}")
    if not 0.0 < alpha < 1.0 or not (isinstance(window, int) and 10 <= window <= 5000) or not (isinstance(delay, int) and 1 <= delay <= 250) or not (isinstance(min_calibration, int) and 5 <= min_calibration <= window):
        raise ValueError("alpha in (0, 1); window 10..5000; delay 1..250; min_calibration 5..window")
    if not 0.0 < gamma <= 1.0 or not 0.5 <= decay <= 1.0:
        raise ValueError("gamma in (0, 1], decay in [0.5, 1]")
    y, mid, scale, lo, hi = _check_series(score, y, mid, scale, lo, hi)
    n = len(y)
    s_all = _scores(score, y, mid, scale, lo, hi)
    L, H, a_path, err = (np.full(n, np.nan) for _ in range(4))
    a_t = alpha
    a1 = alpha
    for t in range(n):
        end = t - delay + 1                                                                  # scores of outcomes with index < end were known at t
        hist = s_all[max(0, end - window):max(0, end)]
        if len(hist) < min_calibration:
            continue
        if method == "split":
            q = conformal_quantile(hist, alpha)
        elif method == "weighted":
            w = decay ** np.arange(len(hist) - 1, -1, -1)
            q = conformal_quantile(hist, alpha, w)
        else:
            j = t - delay                                                                      # the newest row whose outcome is known at this origin: a multi-step forecast must not learn from a younger one
            if j >= 0 and not np.isnan(err[j]):
                a_t = a_t + gamma * (alpha - err[j])
            a_path[t] = a_t
            q = float("inf") if a_t <= 0 else (float("-inf") if a_t >= 1 else conformal_quantile(hist, a_t))
        L[t], H[t] = _interval(score, q, mid[t], scale[t], lo[t], hi[t])
        err[t] = float(not (L[t] <= y[t] <= H[t]))
    ok = ~np.isnan(err)
    T = int(ok.sum())
    out = {"method": method, "score": score, "alpha": alpha, "n": T, "lower": L, "upper": H, "miss": err, "alpha_path": a_path}
    if T:
        k = int(T - err[ok].sum())
        fin = ok & np.isfinite(H - L)
        out.update({"coverage": k / T, "coverage_interval": list(sc.wilson(k, T)), "mean_width": float((H - L)[fin].mean()) if fin.any() else float("nan"), "n_infinite": int((ok & np.isposinf(H - L)).sum()),
                    "n_empty": int((ok & (H < L)).sum())})
    if method == "aci" and T:
        bound = (max(a1, 1.0 - a1) + gamma) / (gamma * T) if delay == 1 else ((max(a1, 1.0 - a1) + (delay + 1) * gamma) / gamma + delay) / T
        out["aci_bound"] = float(bound)
        out["aci_gap"] = float(abs(err[ok].mean() - alpha))
        out["aci_bound_met"] = bool(out["aci_gap"] <= bound + 1e-12)
        out["guarantee"] = (f"the long-run average miscoverage is within {bound:.4f} of alpha for any sequence of outcomes; it says nothing about coverage in a given regime or given the features"
                            + ("" if delay == 1 else f" (delay {delay}: the bound is our own extension of the paper's, which assumes the outcome is known before the next forecast)"))
    elif method == "weighted":
        out["guarantee"] = "none for a time series; the decay trades bias against variance and the coverage gap depends on how fast the score distribution moves"
    else:
        out["guarantee"] = "none for a time series: finite-sample coverage needs exchangeable calibration and test scores"
    return out


def split_conformal(mid_cal, y_cal, mid_test, alpha: float = 0.1, score: str = "abs", scale_cal=None, scale_test=None, lo_cal=None, hi_cal=None, lo_test=None, hi_test=None) -> dict:
    """One-shot split conformal: calibrate on ``(mid_cal, y_cal)`` and return the intervals for the test rows. EXCHANGEABILITY of calibration and test is assumed (the guarantee is marginal)."""
    y_cal = sc.as_vector(y_cal, "y_cal", min_len=20)
    n = len(y_cal)
    if score == "cqr":
        lo_cal, hi_cal = sc.as_vector(lo_cal, "lo_cal", min_len=n), sc.as_vector(hi_cal, "hi_cal", min_len=n)
        s = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
        lo_test, hi_test = sc.as_vector(lo_test, "lo_test"), sc.as_vector(hi_test, "hi_test")
        q = conformal_quantile(s, alpha)
        return {"q": q, "lower": lo_test - q, "upper": hi_test + q, "n_calibration": n, "alpha": alpha}
    mid_cal, mid_test = sc.as_vector(mid_cal, "mid_cal", min_len=n), sc.as_vector(mid_test, "mid_test")
    if score == "scaled":
        sc_cal, sc_test = sc.as_vector(scale_cal, "scale_cal", min_len=n), sc.as_vector(scale_test, "scale_test", min_len=len(mid_test))
        if np.any(sc_cal <= 0) or np.any(sc_test <= 0):
            raise ValueError("scales must be positive")
        s = np.abs(y_cal - mid_cal) / sc_cal
        q = conformal_quantile(s, alpha)
        return {"q": q, "lower": mid_test - q * sc_test, "upper": mid_test + q * sc_test, "n_calibration": n, "alpha": alpha}
    if score != "abs":
        raise ValueError(f"score must be one of {list(SCORE_TYPES)}")
    q = conformal_quantile(np.abs(y_cal - mid_cal), alpha)
    return {"q": q, "lower": mid_test - q, "upper": mid_test + q, "n_calibration": n, "alpha": alpha}


class PITRecalibrator:
    """Recalibrate a predictive distribution with the empirical law of the PITs of earlier forecasts (see the module docstring). ``fit`` takes the PITs of forecasts whose outcomes were realised BEFORE the
    forecasts to be recalibrated."""

    def __init__(self, min_pits: int = 100):
        if not (isinstance(min_pits, int) and min_pits >= 30):
            raise ValueError("min_pits must be a whole number of at least 30")
        self.min_pits = min_pits

    def fit(self, pits):
        p = sc.as_vector(pits, "pits", min_len=self.min_pits)
        if np.any(p < 0) or np.any(p > 1):
            raise ValueError("PIT values must lie in [0, 1]")
        self.sorted_ = np.sort(p)
        return self

    def map_level(self, tau) -> np.ndarray:
        """``G^{-1}(tau)``: the level of the ORIGINAL forecast that actually holds ``tau`` of the outcomes (linear interpolation of the empirical PIT quantile function, kept inside ``[1e-4, 1 - 1e-4]``)."""
        tau = np.asarray(tau, dtype=float)
        n = len(self.sorted_)
        grid = (np.arange(n) + 0.5) / n
        return np.clip(np.interp(tau, grid, self.sorted_), 1e-4, 1 - 1e-4)

    def quantile(self, pred, levels) -> np.ndarray:
        """Recalibrated quantiles of a ``Predictive``: ``F^{-1}(G^{-1}(tau))``."""
        lv = sc.as_vector(levels, "levels")
        if np.any(lv <= 0) or np.any(lv >= 1):
            raise ValueError("levels must lie inside (0, 1)")
        return pred.quantile(self.map_level(lv))

    def pit(self, pred, y) -> np.ndarray:
        """Recalibrated PIT: ``G(F(y))`` (the empirical CDF of the calibration PITs at the forecast's own PIT)."""
        u = pred.pit(y)
        return np.searchsorted(self.sorted_, u, side="right") / len(self.sorted_)


def calibrate_intervals(y, lower, upper, nominal: float, calib_fraction: float = 0.5) -> dict:
    """Split a sequence of interval forecasts in time: the first ``calib_fraction`` calibrates a stretch factor about the interval's middle (``forecast.scoring.conformal_stretch`` applied to the misses in
    half-widths), the rest is evaluated before and after. Returns the coverage of both versions with Wilson intervals and the stretch (above one: the intervals were too narrow)."""
    from ..forecast import scoring as fs

    y = sc.as_vector(y, "y", min_len=80)
    lo, hi = sc._like(lower, y, "lower"), sc._like(upper, y, "upper")
    if not 0.5 <= nominal < 1.0 or not 0.2 <= calib_fraction <= 0.8:
        raise ValueError("nominal in [0.5, 1) and calib_fraction in [0.2, 0.8]")
    k = int(len(y) * calib_fraction)
    half = np.maximum((hi - lo) / 2.0, 1e-300)
    miss = np.maximum(lo - y, y - hi) / half
    stretch = fs.conformal_stretch(miss[:k], nominal)
    mid = (lo + hi) / 2.0
    new_lo, new_hi = mid - stretch * half, mid + stretch * half
    ev = slice(k, None)
    before = sc.coverage_report(y[ev], lo[ev], hi[ev], nominal)
    after = sc.coverage_report(y[ev], new_lo[ev], new_hi[ev], nominal) if np.isfinite(stretch) else None
    return {"stretch": float(stretch), "n_calibration": k, "n_evaluation": int(len(y) - k), "before": before, "after": after}
