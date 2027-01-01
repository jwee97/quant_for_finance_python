"""One interface over the existing dependent-resampling code (PHASE II P28.5.01, consolidation row; also the front door for P28.5.02 and P26.00.04).

NO resampling kernel is written here. Every method delegates:

    ``iid`` / ``moving`` / ``circular`` / ``stationary``   ``probability.resampling`` index generators (and ``stats.inference.bootstrap_ci`` for intervals)
    ``block_length``                                       ``probability.resampling.optimal_block_length`` (Politis-White 2004 with the Patton-Politis-White 2009 correction)
    ``wild``                                               ``probability.resampling.wild_bootstrap_multipliers``
    ``subsampling``                                        ``probability.resampling.subsample_statistics`` / ``subsample_ci``
    ``bootstrap_means`` (stationary)                       ``validation.multiple_testing.bootstrap_means`` (the matrix kernel used by the Reality Check, SPA and the Model Confidence Set)

Not available: the TAPERED block bootstrap (Paparoditis-Politis 2001): there is no implementation in the repository and this row does not add a second bootstrap; requesting it is refused by name.

Two stationary-bootstrap generators exist in the repository (``validation.robustness.stationary_bootstrap_indices``, used by ``bootstrap_means``, and ``probability.resampling.stationary_indices``). Checked
in ``tests/test_inference_resampling.py``: with the same ``numpy`` Generator state they return identical index sets (an earlier version of this note claimed a different draw order; that was wrong). They were
still not merged (that is a refactor of verified Generation-1 code, not part of this row); the interface labels which one it uses.

Serial dependence guard: :func:`require_dependence_aware` refuses an i.i.d. interval for a series with significant serial correlation (Ljung-Box), the rule of programme protocol P26.00.04.

Evidence class: the methods are asymptotic (SIMULATION evidence in ``scripts/run_inference_simulations.py``); nothing here is empirical evidence about markets.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy import stats

from ..probability import resampling as rs
from ..stats import inference as si
from ..utils.numeric import checked_counts
from . import multiple_testing as mt
from .dm_tests import InferenceError, as_vector, explicit_seed

METHODS = ("iid", "moving", "circular", "stationary", "subsampling")
UNAVAILABLE = {"tapered": "the tapered block bootstrap has no implementation in the repository; this interface does not add one", "sieve": "the AR-sieve bootstrap is row P28.5.03, not implemented here"}
STATISTICS = ("mean", "std", "variance", "sharpe")
MAX_N = 200_000
MAX_BOOT = 20_000


def _check_method(method: str) -> None:
    if method in UNAVAILABLE:
        raise InferenceError(f"{method}: {UNAVAILABLE[method]}")
    if method not in METHODS:
        raise InferenceError(f"method must be one of {METHODS}")


def statistic_function(name: str) -> Callable:
    """``mean``, ``std`` / ``variance`` (ddof 1) or the per-period ``sharpe`` (mean / std)."""
    if name == "mean":
        return lambda x: float(np.mean(x))
    if name == "std":
        return lambda x: float(np.std(x, ddof=1))
    if name == "variance":
        return lambda x: float(np.var(x, ddof=1))
    if name == "sharpe":
        return lambda x: float(np.mean(x) / np.std(x, ddof=1)) if np.std(x, ddof=1) > 0 else float("nan")
    raise InferenceError(f"statistic must be one of {STATISTICS}")


@checked_counts(non_negative=("max_lag",), whole=("max_lag",), error=InferenceError)
def ljung_box(x, max_lag: int | None = None) -> dict:
    """Ljung-Box ``Q = n(n+2) sum_{k<=m} rho_k^2 / (n-k)`` against chi-square(m); default ``m = min(10, n // 5)``. A diagnostic of serial correlation in the LEVELS only: it does not see volatility clustering."""
    a = as_vector(x, "series", 10)
    n = len(a)
    m = int(min(10, n // 5)) if max_lag is None else int(max_lag)
    if m < 1 or m >= n:
        raise InferenceError("max_lag must be between 1 and n - 1")
    c = a - a.mean()
    den = float(c @ c)
    if den <= 0:
        return {"statistic": 0.0, "p_value": 1.0, "max_lag": m, "n": n, "constant": True}
    rho = np.array([float(c[k:] @ c[:-k]) / den for k in range(1, m + 1)])
    q = float(n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, m + 1))))
    return {"statistic": q, "p_value": float(stats.chi2.sf(q, m)), "max_lag": m, "n": n, "constant": False, "rho": rho.tolist()}


def require_dependence_aware(x, method: str, level: float = 0.01) -> dict:
    """Refuse the ``iid`` method for a series whose Ljung-Box p-value is below ``level`` (default 0.01); other methods pass. Returns the diagnostic. Not seeing serial correlation is NOT evidence of independence:
    the test has limited power, and a pass is recorded, not certified."""
    lb = ljung_box(x)
    if method == "iid" and lb["p_value"] < level:
        raise InferenceError(f"an i.i.d. interval is refused: the series is serially correlated (Ljung-Box p = {lb['p_value']:.3g} < {level:g} at lag {lb['max_lag']}); use a block method (moving, circular, stationary) or subsampling")
    return lb


@checked_counts(error=InferenceError)
def block_length(x, kind: str = "stationary") -> float:
    """The automatic Politis-White block length (``probability.resampling.optimal_block_length``): the expected length for ``stationary``, the fixed length for ``moving`` / ``circular``."""
    a = as_vector(x, "series", 30)
    if kind not in ("stationary", "circular", "moving"):
        raise InferenceError("kind must be stationary, moving or circular")
    return float(rs.optimal_block_length(a, kind="stationary" if kind == "stationary" else "circular"))


@checked_counts(positive=("n",), whole=("n",), error=InferenceError)
@explicit_seed(InferenceError, allow_generator=True)
def resample_indices(n: int, method: str = "stationary", block: float = 20.0, seed=0) -> np.ndarray:
    """Indices of one resample: delegates to ``probability.resampling.bootstrap_indices`` (iid / moving / circular / stationary). Same seed: identical to that function."""
    _check_method(method)
    if method == "subsampling":
        raise InferenceError("subsampling does not draw a resample of length n; use dependent_interval")
    if n > MAX_N:
        raise InferenceError(f"n is capped at {MAX_N}")
    return rs.bootstrap_indices(int(n), method, float(block), seed)


@checked_counts(positive=("n_boot", "n"), whole=("n_boot", "n", "seed"), non_negative=("seed",), error=InferenceError)
@explicit_seed(InferenceError)
def bootstrap_means(matrix, n_boot: int = 1000, mean_block: float = 21.0, seed: int = 7, n: int | None = None) -> np.ndarray:
    """Stationary-bootstrap means of every column (``(n_boot, K)``): ``validation.multiple_testing.bootstrap_means`` unchanged (the kernel of the Reality Check, SPA and the Model Confidence Set)."""
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise InferenceError("matrix must be a finite two-dimensional array")
    if n_boot > MAX_BOOT:
        raise InferenceError(f"n_boot is capped at {MAX_BOOT}")
    return mt.bootstrap_means(x, n_boot, mean_block, seed)


@checked_counts(positive=("n_boot",), whole=("n_boot", "seed"), non_negative=("seed",), error=InferenceError)
@explicit_seed(InferenceError)
def bootstrap_distribution(data, statistic: str | Callable = "mean", method: str = "stationary", block: float | None = None, n_boot: int = 999, seed: int = 0) -> dict:
    """The bootstrap replicates of ``statistic`` for a dependent series (rows are time). ``block=None`` is the Politis-White length. Replicates come from ``probability.resampling.bootstrap_statistic``
    (iid / moving / circular / stationary)."""
    _check_method(method)
    if method == "subsampling":
        raise InferenceError("subsampling has no bootstrap distribution; use dependent_interval")
    x = as_vector(data, "data", 20)
    if len(x) > MAX_N or n_boot > MAX_BOOT:
        raise InferenceError("data or n_boot exceed the caps")
    fn = statistic_function(statistic) if isinstance(statistic, str) else statistic
    b = float(block) if block is not None else (1.0 if method == "iid" else block_length(x, "stationary" if method == "stationary" else "circular"))
    reps = rs.bootstrap_statistic(x, fn, n_boot, method, b, seed)
    return {"replicates": reps, "block": b, "method": method, "n": len(x), "n_boot": int(n_boot)}


_REPORT = None


def coverage_label(method: str) -> dict | None:
    """The honest label of a block-bootstrap or subsampling interval: its nominal level is NOT demonstrated. The percentile intervals were measured BELOW nominal in every cell of the AR(1) study (``mean_interval_ar1``
    in ``reports/phase2_inference_simulations.json``); the label quotes the saved numbers for rho = 0.5 and 0.8 (none typed here), and a result that carries it must not be described as a 95% interval without them.
    ``None`` for the i.i.d. and the HAC intervals (which have their own statements)."""
    global _REPORT
    if method not in ("stationary", "moving", "circular", "subsampling", "stationary_bootstrap", "moving_block_bootstrap", "circular_block_bootstrap", "studentised"):
        return None
    if method == "studentised":
        return _studentised_label()
    measured = None
    try:
        if _REPORT is None:
            import json
            from pathlib import Path
            _REPORT = json.loads((Path(__file__).resolve().parents[2] / "reports" / "phase2_inference_simulations.json").read_text(encoding="utf-8"))
        summ = _REPORT["studies"]["mean_interval_ar1"]["summary"]
        key = "stationary"
        measured = {f"n={n}, AR(1) rho={r}": summ[f'{{"n": {n}, "rho": {r}}}'][key] for n in (100, 250, 1000) for r in (0.5, 0.8) if f'{{"n": {n}, "rho": {r}}}' in summ}
    except Exception:                                                              # the saved report is optional
        measured = None
    return {"claim": "nominal coverage NOT demonstrated: the percentile block interval under-covers in finite samples",
            "measured_coverage_of_the_stationary_bootstrap_interval_at_nominal_0.95": measured, "source": "reports/phase2_inference_simulations.json, study mean_interval_ar1 (synthetic AR(1), 'simulation recovery under assumed generator')",
            "use": "report it as an approximate interval whose measured coverage is below its nominal level; prefer the HAC interval (series_interval(method='hac')) for the mean"}


def _studentised_label() -> dict:
    """Label of the studentised stationary-bootstrap interval: approximate, measured coverage quoted from the saved study ``mean_interval_ar1_studentised`` (none typed here)."""
    measured = None
    try:
        import json
        from pathlib import Path
        rep = json.loads((Path(__file__).resolve().parents[2] / "reports" / "phase2_inference_simulations.json").read_text(encoding="utf-8"))
        summ = rep["studies"]["mean_interval_ar1_studentised"]["summary"]
        measured = {f"n={json.loads(k)['n']}, AR(1) rho={json.loads(k)['rho']}": v["studentised"] for k, v in summ.items()}
    except Exception:
        measured = None
    return {"claim": "approximate interval: the studentised bootstrap is asymptotically valid; its finite-sample coverage is MEASURED (quoted below), not guaranteed",
            "measured_coverage_at_nominal_0.95": measured, "source": "reports/phase2_inference_simulations.json, study mean_interval_ar1_studentised (synthetic AR(1), 'simulation recovery under assumed generator')"}


def unit_scale(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale-aware handling of a series: ``(x / s, s)`` with ``s = max |x|``. A series is CONSTANT only when all its values are exactly equal (``ptp == 0``), whatever its magnitude; a series of magnitude 1e-300 or 1e300 is not constant, and its
    variance is computed on the unit scale so it neither underflows nor overflows. Statistics are mapped back by :func:`rescale`."""
    if float(np.ptp(x)) == 0.0:
        raise InferenceError("the series is constant: its sampling distribution is degenerate, so no interval is reported (zero width or NaN would read as certainty)")
    s = float(np.max(np.abs(x)))
    if 1e-100 <= s <= 1e100:                     # a series of ordinary magnitude is left untouched (no needless rounding); only extreme scales are normalised
        return x, 1.0
    return x / s, s


def rescale(value: float, s: float, power: int = 1) -> float:
    """Map a statistic computed on the unit scale back: ``value * s**power``; a result that overflows is a typed refusal, never an infinity or a bare numpy warning."""
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            out = float(value) * float(s) ** power
    except OverflowError:
        out = float("inf")
    if not math.isfinite(out):
        raise InferenceError("the interval is not representable in floating point (the series scale is too large for this statistic): rescale the series and report the unit")
    return out


def _need_interval(lo, hi) -> None:
    """A reported interval is finite and has positive width: a NaN or zero-width bootstrap interval is a degenerate statistic, not a result."""
    if not (np.isfinite(lo) and np.isfinite(hi)) or not hi > lo:
        raise InferenceError("the bootstrap interval is degenerate (not finite or zero width): the statistic is undefined or constant over the resamples, so no interval is reported")


@checked_counts(positive=("n_boot",), whole=("n_boot", "seed"), non_negative=("seed",), error=InferenceError)
@explicit_seed(InferenceError)
def dependent_interval(data, statistic: str = "mean", method: str = "stationary", level: float = 0.95, block: float | None = None, n_boot: int = 999, seed: int = 0, guard_iid: bool = True) -> dict:
    """A confidence interval for ``statistic`` of a dependent series. ``iid``, ``moving``, ``circular``, ``stationary``: percentile interval through ``stats.inference.bootstrap_ci``; ``subsampling``:
    Politis-Romano ``subsample_ci`` with rate 1/2 and ``block = floor(n^(2/3))`` unless given. ``guard_iid`` (default) refuses ``iid`` for a serially correlated series (P26.00.04)."""
    _check_method(method)
    if not isinstance(level, (int, float)) or isinstance(level, bool) or not 0.5 <= level < 1.0:
        raise InferenceError("level must be in [0.5, 1)")
    x = as_vector(data, "data", 30)
    if len(x) > MAX_N or n_boot > MAX_BOOT:
        raise InferenceError("data or n_boot exceed the caps")
    fn = statistic_function(statistic)                                           # refuses an unknown statistic first
    x, scale = unit_scale(x)                                                     # all work is done on the unit scale (no underflow or overflow of the variance); results are mapped back
    power = {"mean": 1, "std": 1, "variance": 2, "sharpe": 0}[statistic]
    lb = require_dependence_aware(x, method) if guard_iid else ljung_box(x)
    alpha = 1.0 - float(level)
    est = fn(x)
    if method == "subsampling":
        b = int(block) if block is not None else max(10, int(len(x) ** (2.0 / 3.0)))
        if b >= len(x) or b < 2:
            raise InferenceError("the subsample length must be between 2 and n - 1")
        res = rs.subsample_statistics(x, fn, b, 0.5)
        lo, hi = rs.subsample_ci(res, alpha)
        _need_interval(lo, hi)
        est, lo, hi = rescale(est, scale, power), rescale(lo, scale, power), rescale(hi, scale, power)
        _need_interval(lo, hi)
        return {"estimate": est, "lower": lo, "upper": hi, "method": method, "block": b, "level": level, "n": len(x), "ljung_box": lb, "coverage_label": coverage_label(method), "delegated_to": "probability.resampling.subsample_statistics/subsample_ci"}
    b = float(block) if block is not None else (1.0 if method == "iid" else block_length(x, "stationary" if method == "stationary" else "circular"))
    r = si.bootstrap_ci(x, fn, alpha=alpha, n_boot=n_boot, method="percentile", resample=method, block=b, seed=seed)
    _need_interval(r["lower"], r["upper"])
    est, lo, hi = rescale(est, scale, power), rescale(r["lower"], scale, power), rescale(r["upper"], scale, power)
    _need_interval(lo, hi)
    return {"estimate": est, "lower": lo, "upper": hi, "method": method, "block": b, "level": level, "n": len(x), "n_boot": int(n_boot), "ljung_box": lb, "coverage_label": coverage_label(method),
            "bootstrap_se": None if r.get("bootstrap_se") is None else rescale(r["bootstrap_se"], scale, power), "delegated_to": "stats.inference.bootstrap_ci -> probability.resampling.bootstrap_indices"}


@checked_counts(positive=("n",), whole=("n", "seed"), non_negative=("seed",), error=InferenceError)
@explicit_seed(InferenceError)
def wild_multipliers(n: int, kind: str = "rademacher", seed=0) -> np.ndarray:
    """Delegates to ``probability.resampling.wild_bootstrap_multipliers`` (rademacher, mammen, gaussian)."""
    if n > MAX_N:
        raise InferenceError(f"n is capped at {MAX_N}")
    try:
        return rs.wild_bootstrap_multipliers(int(n), kind, seed)
    except ValueError as exc:
        raise InferenceError(str(exc)) from None


def politis_white_ar1(rho: float, n: int, kind: str = "stationary") -> float:
    """The asymptotic Politis-White optimal block length of an AR(1) with unit innovation variance, in closed form: with ``G = sum |k| gamma_k`` and ``sigma2 = sum gamma_k`` (all lags),
    ``b = (2 G^2 / D)^(1/3) n^(1/3)``, ``D = 2 sigma2^2`` (stationary) or ``(4/3) sigma2^2`` (circular). For AR(1): ``gamma_k = rho^|k| / (1 - rho^2)``, ``sigma2 = 1 / (1 - rho)^2``,
    ``G = 2 rho / ((1 - rho)^2 (1 - rho^2))``. An analytic reference for the estimator (``optimal_block_length``), independent of it."""
    if isinstance(rho, bool) or not isinstance(rho, (int, float)) or not -1.0 < rho < 1.0:
        raise InferenceError("rho must be in (-1, 1)")
    g = 2.0 * rho / ((1.0 - rho) ** 2 * (1.0 - rho ** 2))
    s2 = 1.0 / (1.0 - rho) ** 2
    d = 2.0 * s2 ** 2 if kind == "stationary" else (4.0 / 3.0) * s2 ** 2
    if abs(g) == 0.0:
        return 1.0
    return float(max(1.0, (2.0 * g ** 2 / d) ** (1.0 / 3.0) * n ** (1.0 / 3.0)))
