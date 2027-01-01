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
from ..utils.numeric import checked_counts
from .dm_tests import InferenceError

EFFECTIVE_DF_CONSTANT = 0.7     # empirical constants of the effective-df rule (see series_interval), calibrated on seeds 44e6, 49e6 and 53e6 + (n = 50, 100, 250, 500; phi = -0.5 .. 0.8; 5000 to 16000 replications per cell; 450
DF_CAP = 0.4                    # (constant, cap, exponent) triples tried); validated on disjoint seeds, see docs/inference_foundations.md. The reference never has more than 0.4 s degrees of freedom: even for white noise the
DF_EXPONENT = 1.3               # prewhitened long-run variance is ESTIMATED (phi = 0, n = 100: the 95% point of the studentised mean is 2.01, not 1.98); the scale s = n (n / 100)^0.3 grows slightly faster than n
MIN_DF = 3.0                    # floor: a series so persistent that fewer than 3 effective degrees of freedom remain still gets a (very wide) interval, never a normal one
INTERVALS = ("hac", "studentised", "stationary", "moving", "circular", "subsampling", "iid")


@checked_counts(positive=("n_boot",), whole=("n_boot",), error=InferenceError)
def series_interval(series, statistic: str = "mean", method: str = "hac", level: float = 0.95, n_boot: int = 999, seed: int = 0, prewhiten: bool = True) -> dict:
    """Interval for a statistic of a return / IC series. ``hac``: the mean with a Newey-West (Bartlett, ``nw94`` lag) standard error and a Student t(n-1) reference (mean only); the others go to
    ``dependent_resampling.dependent_interval``. ``iid`` is accepted only when the series shows no serial correlation.

    ``hac`` is by default PREWHITENED (Andrews-Monahan 1992 [UNVERIFIED REFERENCE]): an AR(1) filter u_t = x_t - phi x_{t-1} (phi = the OLS slope of the demeaned series with Kendall's small-sample bias correction
    (1 + 3 phi) / n added, clipped to +-0.97), the Bartlett-kernel variance of u at the Andrews (1991) plug-in bandwidth, and the long-run variance of x recovered as LRV(u) / (1 - phi)^2. On AR(1) data with phi = 0.5 the plain Newey-West interval covers about 0.90 (n = 250) against nominal 0.95; the prewhitened one is measured in ``reports/phase2_inference_simulations.json`` (study ``mean_interval_ar1``) and
    in docs/inference_foundations.md. ``prewhiten=False`` gives the plain Newey-West interval.

    Reference distribution (Wave 3h): Student t with ``df = min(0.4 s, max(0.7 s (1 - phi) / (1 + phi), 3))``, ``s = n (n / 100)^0.3`` for the prewhitened interval (``t(n - 1)`` for the plain one). At n = 100 the plain ``t(n - 1)`` reference under-covers
    (phi = 0.5: 0.941, phi = 0.8: 0.928 at 6000 replications) because the prewhitened long-run variance is itself estimated with an error that grows with persistence; the effective-df rule is the small-sample
    (fixed-b-style) remedy. The constants 0.7, 0.4 and 1.3 are EMPIRICAL (calibrated by simulation, not derived); the rule is NOT Kiefer-Vogelsang fixed-b critical values, which were not implemented."""
    if method not in INTERVALS:
        raise InferenceError(f"method must be one of {INTERVALS}")
    if method not in ("hac", "studentised"):
        return dr.dependent_interval(series, statistic, method, level, n_boot=n_boot, seed=seed)
    x = dm.as_vector(series, "series", 30)
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0.5 <= level < 1.0:
        raise InferenceError("level must be in [0.5, 1)")
    n = len(x)
    if not isinstance(prewhiten, bool):
        raise InferenceError("prewhiten must be true or false")
    x, scale = dr.unit_scale(x)             # exact-equality constant test, and the variance is computed on the unit scale (1e-300 and 1e300 series are neither falsely constant nor overflowing); refused first, whatever the statistic
    if statistic != "mean":
        raise InferenceError("the HAC and studentised intervals are for the mean; use a bootstrap method for other statistics")
    if method == "studentised":
        return _studentised_interval(x, level, n_boot, seed, scale)
    phi = 0.0
    if prewhiten:
        v, phi, L = _prewhitened_lrv(x)
        rule = "Andrews (1991) AR(1) plug-in bandwidth for the Bartlett kernel on the prewhitened series"
    else:
        L, rule = dm.resolve_lag("nw94", 1, n, "bartlett")
        v = dm.hac_variance(x, int(L), "bartlett")
    if not v > 0:
        raise InferenceError("the long-run variance is zero (a constant series)")
    se = math.sqrt(v / n)
    df = float(n - 1)
    if prewhiten:                                                               # effective degrees of freedom: the long-run variance of a persistent series is estimated from about n (1 - phi) / (1 + phi) independent pieces of information
        scale_n = n * (n / 100.0) ** (DF_EXPONENT - 1.0)
        df = float(min(DF_CAP * scale_n, max(EFFECTIVE_DF_CONSTANT * scale_n * (1.0 - phi) / (1.0 + phi), MIN_DF)))
    crit = float(stats.t.ppf(0.5 + level / 2.0, df))
    m, lo, hi, se_out = dr.rescale(x.mean(), scale), dr.rescale(x.mean() - crit * se, scale), dr.rescale(x.mean() + crit * se, scale), dr.rescale(se, scale)
    return {"estimate": m, "lower": lo, "upper": hi, "method": "hac", "lag": int(L), "lag_rule": rule, "prewhitened": phi != 0.0, "ar1_coefficient": phi, "t_degrees_of_freedom": df, "se": se_out, "level": level, "n": n, "delegated_to": "validation.dm_tests.hac_variance",
            "ljung_box": dr.ljung_box(x)}


def _prewhitened_lrv(x: np.ndarray, lag: int | None = None) -> tuple[float, float, int]:
    """``(long-run variance of x, AR(1) coefficient, Bartlett lag)`` of the prewhitened estimator described in :func:`series_interval`; ``lag`` fixes the bandwidth (the studentised bootstrap re-uses the observed one)."""
    n = len(x)
    xc = x - x.mean()
    denom = float(xc[:-1] @ xc[:-1])
    phi_hat = float(xc[1:] @ xc[:-1]) / denom if denom > 0 else 0.0
    phi = float(np.clip(phi_hat + (1.0 + 3.0 * phi_hat) / n, -0.97, 0.97))          # the OLS AR(1) coefficient is biased by about -(1 + 3 phi) / n (Kendall 1954); the correction matters at n = 100
    z = xc[1:] - phi * xc[:-1]
    L = _andrews_bartlett_lag(z) if lag is None else int(lag)                       # the prewhitened series is nearly white: a data-driven (usually 0 to 2) bandwidth, not the fixed Newey-West rule
    return dm.hac_variance(z, L, "bartlett") / (1.0 - phi) ** 2, phi, L


def _studentised_interval(x: np.ndarray, level: float, n_boot: int, seed: int, scale: float) -> dict:
    """Studentised (bootstrap-t) stationary-bootstrap interval for the mean (Wave 3h). The pivot is ``(mean* - mean) / se*`` with ``se*`` the PREWHITENED-HAC standard error of each resample at the OBSERVED bandwidth; the
    interval is ``mean -+ q se`` with ``q`` the ``level`` quantile of ``|pivot|``. Resampling is ``dependent_resampling.bootstrap_distribution`` (Politis-White block, stationary bootstrap): no second bootstrap. The
    percentile interval of the same bootstrap covers 0.85 to 0.92 at AR(1) rho = 0.5 against nominal 0.95; this one is measured in study ``mean_interval_ar1_studentised``."""
    n = len(x)                                       # x is already on the unit scale; ``scale`` maps the results back
    v0, phi, L = _prewhitened_lrv(x)
    if not v0 > 0:
        raise InferenceError("the long-run variance is zero (a constant series)")
    se0 = math.sqrt(v0 / n)
    m0 = float(x.mean())
    block = dr.block_length(x, "stationary")

    def pivot(sample: np.ndarray) -> float:
        v, _, _ = _prewhitened_lrv(sample, L)
        return abs(float(sample.mean()) - m0) / math.sqrt(v / n) if v > 0 else float("nan")

    rep = np.asarray(dr.bootstrap_distribution(x, pivot, "stationary", block, n_boot, seed)["replicates"], dtype=float)
    rep = rep[np.isfinite(rep)]
    if len(rep) < 0.9 * n_boot:
        raise InferenceError("more than 10% of the bootstrap resamples had a zero long-run variance: no studentised interval is reported")
    q = float(np.quantile(rep, level))
    lo, hi = dr.rescale(m0 - q * se0, scale), dr.rescale(m0 + q * se0, scale)
    return {"estimate": dr.rescale(m0, scale), "lower": lo, "upper": hi, "method": "studentised", "block": block, "lag": int(L), "ar1_coefficient": phi, "critical_value": q, "se": dr.rescale(se0, scale), "level": level, "n": n, "n_boot": int(n_boot),
            "coverage_label": dr.coverage_label("studentised"), "delegated_to": "dependent_resampling.bootstrap_distribution (stationary bootstrap, Politis-White block) with the prewhitened HAC pivot", "ljung_box": dr.ljung_box(x)}


def _andrews_bartlett_lag(u: np.ndarray) -> int:
    """Andrews (1991) plug-in bandwidth for the Bartlett kernel from an AR(1) fit of ``u``: floor(1.1447 (alpha(1) n)^(1/3)), alpha(1) = 4 rho^2 / (1 - rho^2)^2, capped at n/4."""
    n = len(u)
    uc = u - u.mean()
    den = float(uc @ uc)
    r = float(uc[1:] @ uc[:-1]) / den if den > 0 else 0.0
    r = min(max(r, -0.97), 0.97)
    a1 = 4.0 * r * r / (1.0 - r * r) ** 2
    return int(min(math.floor(1.1447 * (a1 * n) ** (1.0 / 3.0)), n // 4))


def forecast_comparison(loss_a, loss_b, horizon: int, hln: bool = True) -> dict:
    """Diebold-Mariano comparison with a STATED horizon (no default: the lag follows from it) and the HLN correction applied once."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
        raise InferenceError("horizon must be stated as a whole number of steps")
    return dm.diebold_mariano(loss_a, loss_b, horizon=int(horizon), hln=hln)
