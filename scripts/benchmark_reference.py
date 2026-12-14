"""Implementations as they were BEFORE an optimisation, kept so that ``scripts/benchmark_methods.py`` can time old against new on the same inputs and ``tests/test_benchmarks.py`` can prove the
new code returns the same numbers. Nothing here is used by the application. Each function names the commit-independent change it predates."""

from __future__ import annotations

import numpy as np

from src.validation.sequential import ConfidenceSequence, _as_bounded, _plugin_moments


# confidence_sequence_betting before the extraction of the accepted hull was vectorised (a Python loop over the reported times)
def confidence_sequence_betting(x, lower: float, upper: float, alpha: float = 0.05, grid: int = 401, every: int = 1, clip: bool = False, cap: float = 0.75, max_cells: float = 4e7,
                                spacing: str = "linear") -> ConfidenceSequence:
    """The hedged-capital confidence sequence for the mean of bounded observations with a constant conditional mean (Waudby-Smith and Ramdas 2024).

    For each candidate mean ``m`` on a grid, a capital process betting that the mean is above ``m`` and one betting that it is below are run and averaged with weights 1/2. The averaged
    process is a test martingale at the true mean, so ``{m : capital_t(m) < 1/alpha}`` contains the truth at every time with probability >= 1 - alpha. Intersecting the sets over time
    keeps the guarantee and tightens them. The returned interval is the hull of the accepted grid points (so its resolution is ``(upper - lower) / grid``).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    x, n_bad = _as_bounded(x, lower, upper, clip)
    xs = (x - lower) / (upper - lower)
    T = len(xs)
    if T == 0:
        raise ValueError("no observations")
    if T * grid > max_cells:
        raise ValueError(f"{T} observations x {grid} grid points is {T * grid:,} cells (limit {int(max_cells):,}); use a smaller grid or analyse a subsample (the confidence sequence stays valid at the retained times only if the bets use every observation, so thin the *output* with every=, not the data)")
    if spacing == "linear":
        ms = np.linspace(0.0, 1.0, grid + 2)[1:-1]
    elif spacing == "log":                                                         # a fixed (data-independent) geometric grid: resolution relative to the value, for quantities near 0 such as a second moment of daily returns
        ms = np.geomspace(1e-7, 1.0 - 1e-7, grid)
    else:
        raise ValueError("spacing must be 'linear' or 'log'")
    mu_prev, var_prev = _plugin_moments(xs)
    den = var_prev[:, None] + (mu_prev[:, None] - ms[None, :]) ** 2
    lam_up = np.clip((mu_prev[:, None] - ms[None, :]) / den, 0.0, cap / ms[None, :])
    lam_dn = np.clip((ms[None, :] - mu_prev[:, None]) / den, 0.0, cap / (1.0 - ms[None, :]))
    d = xs[:, None] - ms[None, :]
    log_up = np.cumsum(np.log1p(lam_up * d), axis=0)
    log_dn = np.cumsum(np.log1p(-lam_dn * d), axis=0)
    log_mix = np.logaddexp(log_up, log_dn) - np.log(2.0)                           # (T, G): hedged capital
    thr = np.log(1.0 / alpha)
    rejected = log_mix >= thr
    rejected_ever = np.maximum.accumulate(rejected, axis=0)                          # intersection over time of the accepted sets
    idx = np.arange(0, T, max(1, every))
    lo = np.full(len(idx), np.nan)
    hi = np.full(len(idx), np.nan)
    for k, t in enumerate(idx):
        acc = np.nonzero(~rejected_ever[t])[0]
        if len(acc):
            lo[k] = ms[acc[0] - 1] if acc[0] > 0 else 0.0                                              # widened to the neighbouring grid point (to the bound at the ends): the hull of the accepted grid points
            hi[k] = ms[acc[-1] + 1] if acc[-1] < len(ms) - 1 else 1.0                                  # alone can miss a mean in the first/last cell or at a bound
    scale = upper - lower
    est = (np.cumsum(x) / np.arange(1, T + 1))[idx]
    notes = [f"Grid of {grid} candidate means on the scaled interval: resolution {(scale / (grid + 1)):.3g} in the units of the data ({spacing} spacing); the interval is widened to the neighbouring grid point at each end.",
             "Valid when the conditional mean is CONSTANT over the sample (i.i.d. or stationary conditional mean). It carries no guarantee for a mean that changes over time (shown by simulation)."]
    if n_bad:
        notes.append(f"{n_bad} observation(s) were clipped to the bounds.")
    return ConfidenceSequence(times=idx + 1, lower=lower + lo * scale, upper=lower + hi * scale, estimate=est, alpha=alpha, method="confidence_sequence_betting", notes=notes)
