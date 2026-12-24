"""Signal deterioration monitoring (MASTER_SPEC 13): is a signal that used to work still working?

Two detectors watch the date-by-date IC of a signal after a REFERENCE period:

* a one-sided Page CUSUM for a decrease of the mean: with ``z_t = (x_t - m0) / s0`` (reference mean and standard deviation from the burn-in ONLY), ``S_t = max(0, S_(t-1) - z_t - k)`` and an alarm when
  ``S_t > h``. ``k`` is half the standardised shift worth detecting (``k = delta/2`` is the classical choice for a shift of ``delta`` standard deviations) and ``h`` is calibrated to a target in-control
  average run length ARL0 by simulation (:func:`calibrate_h`, common random numbers, bisection); Siegmund's approximation ``ARL0 = (exp(2 k b) - 2 k b - 1) / (2 k^2)`` with ``b = h + 1.166`` (as recalled
  from Siegmund 1985, NOT verified against the book: the test suite compares it with simulation and it is reported as an approximation only) is shown next to it;
* the e-detector of :func:`src.validation.sequential.e_detector` (a Shiryaev-Roberts-type statistic): ``R_t - t`` is a supermartingale under no change, hence ``P(alarm by n) <= alpha n`` and an in-control average
  run length of at least ``1/alpha``, for bounded IC (here the IC is clipped to ``m0 +/- bound``, which the output counts).

Both are only as good as their reference: the burn-in mean and standard deviation are estimated, so the run-length guarantees are approximate to that extent (checked by simulation in the tests and the
studies script). ICs of overlapping forward windows (``horizon > 1``) are autocorrelated, which raises the false-alarm rate of a CUSUM that assumes independence; ``thin = horizon`` keeps every
``horizon``-th IC. An alarm is a statement that the IC's mean is lower than in the reference period, not about why.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from ..validation import sequential as sq


def cusum_path(z, k: float) -> np.ndarray:
    """The CUSUM statistic for a decrease of standardised observations ``z``: ``S_t = max(0, S_(t-1) - z_t - k)``."""
    z = np.asarray(z, dtype=float)
    S = np.zeros(len(z))
    s = 0.0
    for i, v in enumerate(z):
        s = max(0.0, s - v - k)
        S[i] = s
    return S


def _running_max_paths(k: float, n_sim: int, max_n: int, shift: float, seed: int) -> np.ndarray:
    """Running maxima of ``n_sim`` CUSUM paths of N(-shift... ) standardised observations: observations are ``N(-shift, 1)`` for a decrease of ``shift`` standard deviations (``0`` = in control)."""
    rng = np.random.default_rng(seed)
    s = np.zeros(n_sim)
    M = np.zeros((n_sim, max_n), dtype=np.float32)
    mx = np.zeros(n_sim)
    for t in range(max_n):
        z = -shift + rng.standard_normal(n_sim)
        s = np.maximum(0.0, s - z - k)
        mx = np.maximum(mx, s)
        M[:, t] = mx
    return M


def _run_lengths(M: np.ndarray, h: float) -> np.ndarray:
    """First index (1-based) at which each running-max path exceeds ``h``; ``max_n + 1`` where it never does (censored)."""
    hit = M > h
    first = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, M.shape[1] + 1)
    return first


@checked_counts(finite=("shift",))                                              # a shift may be negative (a drop in the mean); NaN or infinity is not a shift
def cusum_arl(k: float, h: float, shift: float = 0.0, n_sim: int = 800, max_n: int = 4000, seed: int = 0) -> dict:
    """Simulated average run length of the CUSUM with reference value ``k`` and threshold ``h`` when the standardised observations have mean ``-shift`` (``shift = 0`` is the in-control ARL0), with a normal
    standard error. Paths still running at ``max_n`` are counted at ``max_n + 1`` (the ARL is then a lower bound, flagged by ``censored``)."""
    rl = _run_lengths(_running_max_paths(k, n_sim, max_n, shift, seed), h).astype(float)
    return {"arl": float(rl.mean()), "se": float(rl.std(ddof=1) / np.sqrt(n_sim)), "censored": float((rl > max_n).mean()), "n_sim": int(n_sim)}


def siegmund_arl(k: float, h: float) -> float:
    """Siegmund's approximation to the in-control ARL of the one-sided normal CUSUM (see the module docstring for its verification status)."""
    b = h + 1.166
    return float((np.exp(2 * k * b) - 2 * k * b - 1) / (2 * k * k))


@checked_counts(finite=('max_n',))
def calibrate_h(k: float, arl0: float, n_sim: int = 800, max_n: int | None = None, seed: int = 0, tol: float = 0.02) -> dict:
    """The threshold ``h`` at which the simulated in-control ARL equals ``arl0`` (bisection with common random numbers). ``max_n`` defaults to ``8 arl0`` so censoring is small."""
    max_n = int(max_n or max(8 * arl0, 500))
    M = _running_max_paths(k, n_sim, max_n, 0.0, seed)
    lo, hi = 0.0, 30.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _run_lengths(M, mid).mean() < arl0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol / 10:
            break
    h = 0.5 * (lo + hi)
    rl = _run_lengths(M, h).astype(float)
    return {"h": float(h), "arl0_simulated": float(rl.mean()), "se": float(rl.std(ddof=1) / np.sqrt(n_sim)), "siegmund_arl0": siegmund_arl(k, h), "censored": float((rl > max_n).mean()), "target": float(arl0)}


def monitor_ic(ic: pd.Series, burn_in: int = 250, delta_sigma: float = 1.0, arl0: float = 500.0, thin: int = 1, bound: float = 0.5, alpha: float = 0.002, delta_ic: float | None = None, h: float | None = None,
               n_sim: int = 600, seed: int = 0) -> dict:
    """Watch an IC series after a burn-in. The reference mean ``m0`` and standard deviation ``s0`` are those of the first ``burn_in`` ICs (after thinning), so they are fixed before anything is monitored.

    ``delta_sigma``: the drop worth detecting, in standard deviations of the IC (``k = delta_sigma / 2``). ``h`` is calibrated to ``arl0`` by simulation unless given. The e-detector watches for a drop of
    ``delta_ic`` (default ``delta_sigma * s0``) with ICs clipped to ``m0 +/- bound``. Returns both statistics, their alarm dates, the CUSUM's estimated change point (the last date its statistic was zero
    before the alarm) and the monitored mean IC."""
    x = ic.dropna()
    x = x.iloc[:: max(int(thin), 1)]
    if len(x) < burn_in + 30:
        raise ValueError(f"need at least {burn_in + 30} ICs after thinning (burn-in {burn_in} plus 30 monitored), got {len(x)}")
    ref = x.iloc[:burn_in]
    m0, s0 = float(ref.mean()), float(ref.std(ddof=1))
    if s0 <= 0:
        raise ValueError("the reference ICs have no variation")
    watch = x.iloc[burn_in:]
    z = (watch.to_numpy() - m0) / s0
    k = delta_sigma / 2.0
    cal = calibrate_h(k, arl0, n_sim=n_sim, seed=seed) if h is None else {"h": float(h), "arl0_simulated": None, "siegmund_arl0": siegmund_arl(k, h), "target": None}
    S = cusum_path(z, k)
    hit = np.nonzero(S > cal["h"])[0]
    ai = int(hit[0]) if len(hit) else None
    change = None
    if ai is not None:
        zeros = np.nonzero(S[:ai] == 0)[0]
        change = int(zeros[-1] + 1) if len(zeros) else 0
    d_ic = float(delta_ic if delta_ic is not None else delta_sigma * s0)
    lo, hi = m0 - bound, m0 + bound
    clipped = int(((watch < lo) | (watch > hi)).sum())
    ed = sq.e_detector(np.clip(watch.to_numpy(), lo, hi), m0, lo, hi, delta=min(d_ic, 0.99 * bound), alpha=alpha, direction="decrease")
    dates = watch.index
    return {"reference": {"mean": m0, "sd": s0, "n": int(burn_in)}, "cusum": {"k": k, "h": cal["h"], "calibration": cal, "path": pd.Series(S, index=dates), "alarm_index": ai, "alarm_date": None if ai is None else dates[ai],
            "estimated_change_date": None if change is None else dates[change]}, "e_detector": {"alarm_index": ed["alarm_index"], "alarm_date": None if ed["alarm_index"] is None else dates[ed["alarm_index"]],
            "estimated_change_date": None if ed["estimated_change_index"] is None else dates[ed["estimated_change_index"]], "statistic": pd.Series(np.asarray(ed["statistic"], float), index=dates), "threshold": float(ed["threshold"]),
            "alpha": float(alpha), "delta": d_ic, "n_clipped": clipped, "guarantee": ed["guarantee"]}, "monitored_mean_ic": float(watch.mean()), "n_monitored": int(len(watch)), "thin": int(thin),
            "ics": watch}
