"""Thin adapter that gives the experiment layer's evidence step dependence-aware inference (PHASE II P26.00.04).

``src/experiment`` is not edited: its component registry (``experiment.registry``) accepts only components whose ports are research-contract types, and no contract type carries a loss series or an interval, so
registering an inference node would need a new contract/port type (a change to ``research.contracts`` and the registry that this row does not make). The adapter is therefore a plain importable
function set that a programme's evidence step calls; it is NOT yet a DAG node. Recorded as a limitation.

Rules of programme protocol 26.00 enforced here:
  * an interval for a return or IC series is HAC (Newey-West) or a block / stationary bootstrap or subsampling; an i.i.d. interval is REFUSED for a serially correlated series (Ljung-Box, default level 0.01);
  * a forecast comparison is a Diebold-Mariano (HLN) test and needs an explicit forecast ``horizon`` (the HAC lag is derived from it and reported); a Giacomini-White test is one call away (``validation.dm_tests``);
  * panels: cluster- or time-aware panel intervals are NOT provided by this adapter (not implemented); the caller must aggregate to a time series first.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from . import dependent_resampling as dr
from . import dm_tests as dm
from .dm_tests import InferenceError

INTERVALS = ("hac", "stationary", "moving", "circular", "subsampling", "iid")


def series_interval(series, statistic: str = "mean", method: str = "hac", level: float = 0.95, n_boot: int = 999, seed: int = 0, prewhiten: bool = True) -> dict:
    """Interval for a statistic of a return / IC series. ``hac``: the mean with a Newey-West (Bartlett, ``nw94`` lag) standard error and a Student t(n-1) reference (mean only); the others go to
    ``dependent_resampling.dependent_interval``. ``iid`` is accepted only when the series shows no serial correlation.

    ``hac`` is by default PREWHITENED (Andrews-Monahan 1992 [UNVERIFIED REFERENCE]): an AR(1) filter u_t = x_t - phi x_{t-1} (phi = the OLS slope of the demeaned series, clipped to +-0.97), the Newey-West
    variance of u, and the long-run variance of x recovered as LRV(u) / (1 - phi)^2. On AR(1) data with phi = 0.5 the plain Newey-West interval covers about 0.90 (n = 250) against nominal 0.95; the prewhitened
    one covers 0.944 (own-seed study, ``mean_interval_ar1``). ``prewhiten=False`` gives the plain Newey-West interval. No prewhitening is applied when the AR(1) coefficient is not distinguishable from zero
    at about 2 standard errors."""
    if method not in INTERVALS:
        raise InferenceError(f"method must be one of {INTERVALS}")
    if method != "hac":
        return dr.dependent_interval(series, statistic, method, level, n_boot=n_boot, seed=seed)
    if statistic != "mean":
        raise InferenceError("the HAC interval is for the mean; use a bootstrap method for other statistics")
    x = dm.as_vector(series, "series", 30)
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.5 <= level < 1.0:
        raise InferenceError("level must be in [0.5, 1)")
    n = len(x)
    if not isinstance(prewhiten, bool):
        raise InferenceError("prewhiten must be true or false")
    xc = x - x.mean()
    phi = 0.0
    if prewhiten:
        denom = float(xc[:-1] @ xc[:-1])
        phi_hat = float(xc[1:] @ xc[:-1]) / denom if denom > 0 else 0.0
        if abs(phi_hat) > 2.0 / math.sqrt(n):                       # prewhiten only an AR(1) coefficient that is distinguishable from zero
            phi = float(np.clip(phi_hat, -0.97, 0.97))
    z = xc[1:] - phi * xc[:-1] if phi != 0.0 else x
    L, rule = dm.resolve_lag("nw94", 1, len(z), "bartlett")
    v = dm.hac_variance(z, int(L), "bartlett") / (1.0 - phi) ** 2
    if not v > 0:
        raise InferenceError("the long-run variance is zero (a constant series)")
    se = math.sqrt(v / n)
    crit = float(stats.t.ppf(0.5 + level / 2.0, n - 1))
    m = float(x.mean())
    return {"estimate": m, "lower": m - crit * se, "upper": m + crit * se, "method": "hac", "lag": int(L), "lag_rule": rule, "prewhitened": phi != 0.0, "ar1_coefficient": phi, "se": se, "level": level, "n": n, "delegated_to": "validation.dm_tests.hac_variance",
            "ljung_box": dr.ljung_box(x)}


def forecast_comparison(loss_a, loss_b, horizon: int, hln: bool = True) -> dict:
    """Diebold-Mariano comparison with a STATED horizon (no default: the lag follows from it) and the HLN correction applied once."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
        raise InferenceError("horizon must be stated as a whole number of steps")
    return dm.diebold_mariano(loss_a, loss_b, horizon=int(horizon), hln=hln)
