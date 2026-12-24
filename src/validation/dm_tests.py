"""Forecast-comparison tests on a common HAC core (PHASE_II P28.4.03, P28.4.02): Diebold-Mariano, Harvey-Leybourne-Newbold, Clark-West and Giacomini-White.

One long-run-variance routine (:func:`long_run_covariance`) serves every test here, so a kernel or lag rule is defined exactly once.

Loss differential and statistic
    ``d_t = L(e_{a,t}) - L(e_{b,t})``; a POSITIVE statistic means A has the larger loss (B is better), the convention of ``validation.forecast_tests`` and ``fundamentals.lab.surprise``.
    ``DM = dbar / sqrt(V / n)`` with ``V = gamma_0 + 2 sum_{k>=1} w_k gamma_k`` and ``gamma_k = (1/n) sum_{t>k} (d_t - dbar)(d_{t-k} - dbar)``.

Horizon and lag
    An h-step-ahead forecast error is an MA(h-1) process under the null of an optimal forecast, so ``d_t`` has autocovariances only up to lag ``h - 1``. The default is therefore the rectangular kernel with truncation
    lag ``h - 1`` (Diebold and Mariano 1995), which is unbiased for an MA(h-1) process. A rectangular estimate can be negative in a finite sample; it is then replaced by the Bartlett estimate at the same lag
    and the result says so (``variance_fallback``). ``kernel='bartlett' | 'parzen' | 'qs'`` give positive-semi-definite estimates for any lag; ``lag='nw94'`` is the Newey-West (1994) rule
    ``floor(4 (n/100)^(2/9))`` and ``lag='andrews'`` the Andrews (1991) AR(1) plug-in bandwidth. A lag below ``h - 1`` is refused: it would ignore dependence known to be present.

Harvey-Leybourne-Newbold correction (applied ONCE)
    ``DM_HLN = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)`` referred to Student's t with ``n - 1`` degrees of freedom. ``statistic`` in the result is the statistic that ``p_value`` belongs to; the uncorrected one is
    ``statistic_unadjusted`` and the factor ``hln_factor`` (1.0 when ``hln=False``): nothing is corrected twice. The factor was derived for the rectangular kernel at lag h-1 and the 1/n autocovariance divisor;
    for another kernel it is an approximation (stated in ``assumptions``).

Clark-West (2007)
    For NESTED models (restricted ``f1`` is the null model) ``f_t = (y-f1)^2 - [(y-f2)^2 - (f1-f2)^2]``, one-sided test of ``E f_t = 0`` against ``> 0``, standard normal reference. The naive DM test on the same pair is
    reported for contrast: under the null it is undersized because the larger model's extra parameter noise inflates its MSPE.

Giacomini-White (2006)
    ``Z_t = h_t * d_t`` for instruments ``h_t`` known at the forecast origin (a constant gives the unconditional test); ``W = n Zbar' Omega^{-1} Zbar`` is chi-square(q) under ``H0: E[Z_t] = 0``. The theory
    is for forecasts made with a FINITE estimation window (rolling or fixed): an expanding window is refused.

Evidence class: SIMULATION (the size and power tables of ``scripts/run_inference_simulations.py``) plus analytical identities in the tests. The tests are asymptotic; nothing here is empirical evidence about returns.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

from ..utils.numeric import checked_counts

MAX_N = 5_000_000
MAX_QS_N = 20_000
KERNELS = ("rectangular", "bartlett", "parzen", "qs")
LAG_RULES = ("horizon", "nw94", "andrews")
ALTERNATIVES = ("two-sided", "greater", "less")
LOSSES = ("squared", "absolute")


class InferenceError(ValueError):
    """An input the test cannot use (non-finite, wrong shape, too short, a lag below the overlap)."""


def explicit_seed(error: type[Exception] = InferenceError, allow_generator: bool = False):
    """Decorator: the ``seed`` argument must be given as a whole number (``None`` would draw operating-system entropy, so 'deterministic given the seed' would silently fail; a bool is not a seed).
    A ``numpy.random.Generator`` is accepted only with ``allow_generator``. A seed left at the function's own default is accepted (the defaults are fixed integers)."""
    import functools
    import inspect

    def decorate(func):
        sig = inspect.signature(func)
        label = getattr(func, "__qualname__", "function")

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = sig.bind_partial(*args, **kwargs).arguments
            if "seed" in bound:
                v = bound["seed"]
                if v is None or isinstance(v, (bool, np.bool_)):
                    raise error(f"{label}(seed) must be an explicit whole number (None draws operating-system entropy and a flag is not a seed), got {v!r}")
                if isinstance(v, np.random.Generator):
                    if not allow_generator:
                        raise error(f"{label}(seed) must be a whole number, not a Generator")
                elif not isinstance(v, (int, np.integer)) or v < 0:
                    raise error(f"{label}(seed) must be a non-negative whole number, got {v!r}")
            return func(*args, **kwargs)

        return wrapper

    return decorate


# ------------------------------------------------------------------------------------------------------------------------------ input checks
def as_vector(x: Any, name: str, min_len: int = 2) -> np.ndarray:
    """A finite 1-d float array (a flag, string or object array, NaN or infinity is refused: dropping an entry would break the pairing of two loss series)."""
    if isinstance(x, (str, bytes, bool, np.bool_)):
        raise InferenceError(f"{name} must be a sequence of numbers")
    try:
        a = np.asarray(x)
    except (ValueError, TypeError):
        raise InferenceError(f"{name} must be a sequence of numbers") from None
    if a.dtype == bool or a.dtype.kind not in "iuf":
        raise InferenceError(f"{name} must hold numbers (booleans, strings and objects are refused)")
    a = a.astype(float)
    if a.ndim != 1:
        raise InferenceError(f"{name} must be one-dimensional")
    if len(a) > MAX_N:
        raise InferenceError(f"{name} has {len(a)} entries; the cap is {MAX_N}")
    if len(a) < min_len:
        raise InferenceError(f"{name} needs at least {min_len} observations, got {len(a)}")
    if not np.isfinite(a).all():
        raise InferenceError(f"{name} holds NaN or infinity: remove or repair those observations before testing (they are never dropped silently)")
    return a


def _check_alternative(alternative: str) -> None:
    if alternative not in ALTERNATIVES:
        raise InferenceError(f"alternative must be one of {ALTERNATIVES}")


def _check_kernel(kernel: str) -> None:
    if kernel not in KERNELS:
        raise InferenceError(f"kernel must be one of {KERNELS}")


# ------------------------------------------------------------------------------------------------------------------------------ kernels and lag rules
def kernel_weights(kernel: str, lags: np.ndarray, bandwidth: float) -> np.ndarray:
    """Weights ``w(k)`` of lags ``k = 1, 2, ...``. ``rectangular``: 1 for ``k <= bandwidth``; ``bartlett``: ``max(0, 1 - k/S)``; ``parzen``: 1-6z^2+6z^3 for z<=1/2, 2(1-z)^3 for z<=1 with ``z = k/S``;
    ``qs`` (quadratic spectral, Andrews 1991): ``25/(12 pi^2 x^2) (sin(6 pi x/5)/(6 pi x/5) - cos(6 pi x/5))`` with ``x = k/S``. For the Newey-West convention of an integer lag L the Bartlett and Parzen
    bandwidth is ``S = L + 1``; for ``qs`` ``S`` is the bandwidth itself."""
    _check_kernel(kernel)
    k = np.asarray(lags, dtype=float)
    if kernel == "rectangular":
        return (k <= bandwidth).astype(float)
    if bandwidth <= 0:      # a zero bandwidth keeps only the variance term (no autocovariance weight): avoids 0/0 for qs at h = 1
        return np.zeros_like(k)
    z = k / bandwidth
    if kernel == "bartlett":
        return np.clip(1.0 - z, 0.0, None)
    if kernel == "parzen":
        return np.where(z <= 0.5, 1.0 - 6.0 * z ** 2 + 6.0 * z ** 3, np.where(z <= 1.0, 2.0 * (1.0 - z) ** 3, 0.0))
    x = 6.0 * math.pi * z / 5.0
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 25.0 / (12.0 * math.pi ** 2 * z ** 2) * (np.sin(x) / x - np.cos(x))
    return np.where(z == 0, 1.0, w)


def _ar1_rho(u: np.ndarray) -> float:
    """First-order sample autocorrelation (the AR(1) plug-in of Andrews 1991), shrunk to (-0.97, 0.97) so the formulas stay finite."""
    c = u - u.mean()
    den = float(c[:-1] @ c[:-1])
    return float(np.clip(float(c[1:] @ c[:-1]) / den, -0.97, 0.97)) if den > 0 else 0.0


def andrews_bandwidth(u: np.ndarray, kernel: str = "bartlett") -> float:
    """Andrews (1991) data-dependent bandwidth with an AR(1) plug-in for the first column of ``u``: Bartlett ``1.1447 (alpha1 n)^(1/3)``, Parzen ``2.6614 (alpha2 n)^(1/5)``, QS ``1.3221 (alpha2 n)^(1/5)``,
    ``alpha1 = 4 rho^2 / ((1-rho)^2 (1+rho)^2)``, ``alpha2 = 4 rho^2 / (1-rho)^4``. The constants were cross-read against ``arch.covariance.kernel`` (kernel_const) in the tests; the paper itself is
    an UNVERIFIED REFERENCE here (no network). The result is capped at ``n - 1``."""
    u = np.asarray(u, dtype=float)
    u1 = u if u.ndim == 1 else u[:, 0]
    n = len(u1)
    rho = _ar1_rho(u1)
    a1 = 4.0 * rho ** 2 / ((1.0 - rho) ** 2 * (1.0 + rho) ** 2)
    a2 = 4.0 * rho ** 2 / (1.0 - rho) ** 4
    if kernel == "bartlett":
        s = 1.1447 * (a1 * n) ** (1.0 / 3.0)
    elif kernel == "parzen":
        s = 2.6614 * (a2 * n) ** (1.0 / 5.0)
    elif kernel == "qs":
        s = 1.3221 * (a2 * n) ** (1.0 / 5.0)
    else:
        raise InferenceError("the Andrews rule is defined for bartlett, parzen and qs")
    return float(min(max(s, 1.0), n - 1.0))


def resolve_lag(lag: Any, horizon: int, n: int, kernel: str, u: np.ndarray | None = None) -> tuple[float, str]:
    """The truncation lag (rectangular) or bandwidth (others), and the rule that produced it. ``lag`` is an integer, ``None`` (= ``'horizon'``: ``h - 1``), ``'horizon'``, ``'nw94'`` or ``'andrews'``. An explicit
    lag below ``h - 1`` is refused; a rule is floored at ``h - 1``."""
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise InferenceError(f"horizon must be a whole number of at least 1, got {horizon!r}")
    floor = horizon - 1
    if lag is None or (isinstance(lag, str) and lag == "horizon"):
        L, rule = float(floor), "horizon: h - 1 (the MA(h-1) overlap of h-step forecast errors)"
    elif lag == "nw94":
        L, rule = float(max(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)), floor)), "Newey-West (1994): floor(4 (n/100)^(2/9)), floored at h - 1"
    elif lag == "andrews":
        if kernel == "rectangular":
            raise InferenceError("the Andrews rule needs a smooth kernel (bartlett, parzen or qs)")
        if u is None:
            raise InferenceError("the Andrews rule needs the series")
        L, rule = max(andrews_bandwidth(u, kernel) - (1.0 if kernel in ("bartlett", "parzen") else 0.0), float(floor)), "Andrews (1991) AR(1) plug-in bandwidth, floored at h - 1"
    elif isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer)):
        raise InferenceError(f"lag must be a whole number, 'horizon', 'nw94' or 'andrews', got {lag!r}")
    else:
        if lag < floor:
            raise InferenceError(f"lag {lag} is below horizon - 1 = {floor}: an h-step forecast error has autocorrelation up to lag h - 1, so a shorter lag ignores dependence that is known to exist")
        L, rule = float(lag), "user-specified"
    if L > n - 2:
        raise InferenceError(f"lag {L:g} is too long for {n} observations")
    return L, rule


def _check_bandwidth(lag) -> None:
    """A lag or bandwidth is a finite real number of at least 0 (never a flag, NaN, infinity or a negative count of bars)."""
    if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, float, np.integer, np.floating)) or not math.isfinite(lag) or lag < 0:
        raise InferenceError(f"lag must be a finite number of at least 0, got {lag!r}")


def long_run_covariance(z: np.ndarray, lag: float, kernel: str = "bartlett", center: bool = True) -> np.ndarray:
    """The ``q x q`` long-run covariance ``Gamma_0 + sum_{k>=1} w_k (Gamma_k + Gamma_k')`` of the ROWS of ``z`` (``n x q``; a 1-d array is one column), ``Gamma_k = (1/n) sum_{t>k} z_t z_{t-k}'``, rows centred
    when ``center``. ``lag`` is the truncation lag for ``rectangular`` and the bandwidth ``S`` for the others (integer Newey-West lag ``L`` is ``S = L + 1``: use :func:`hac_variance`). Bartlett, Parzen and QS give
    positive-semi-definite matrices; rectangular may not."""
    _check_kernel(kernel)
    _check_bandwidth(lag)
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    n = len(z)
    if kernel == "qs" and n > MAX_QS_N:
        raise InferenceError(f"the quadratic-spectral kernel sums over every lag: at most {MAX_QS_N} observations")
    if center:
        z = z - z.mean(axis=0)
    out = z.T @ z / n
    kmax = (n - 1 if lag > 0 else 0) if kernel == "qs" else int(min(math.floor(lag if kernel == "rectangular" else lag), n - 1))
    if kernel in ("bartlett", "parzen"):
        kmax = int(min(math.ceil(lag) - 1, n - 1))
    if kmax < 1:
        return out
    ks = np.arange(1, kmax + 1)
    w = kernel_weights(kernel, ks, lag)
    for k, wk in zip(ks, w):
        if wk == 0.0:
            continue
        g = z[k:].T @ z[:-k] / n
        out = out + wk * (g + g.T)
    return out


def hac_variance(d: np.ndarray, lag: int, kernel: str = "bartlett", center: bool = True) -> float:
    """Long-run variance of one series at an integer lag ``L`` in the Newey-West convention (Bartlett weight ``1 - k/(L+1)``; rectangular: ``k <= L``). The one kernel routine of the module."""
    _check_bandwidth(lag)
    bw = float(lag) if kernel == "rectangular" else float(lag) + 1.0
    return float(long_run_covariance(np.asarray(d, dtype=float), bw, kernel, center)[0, 0])


def _lrv_of_mean(d: np.ndarray, horizon: int, lag: Any, kernel: str) -> tuple[float, dict]:
    """Variance of sqrt(n) * mean(d) with the requested kernel and lag; falls back to Bartlett if a rectangular estimate is not positive."""
    n = len(d)
    L, rule = resolve_lag(lag, horizon, n, kernel, d)
    bw = L if kernel == "rectangular" else (L + 1.0 if kernel in ("bartlett", "parzen") else L)
    v = float(long_run_covariance(d, bw, kernel)[0, 0])
    info = {"kernel": kernel, "lag": L if kernel != "qs" else None, "bandwidth": bw, "lag_rule": rule, "variance_fallback": None}
    if kernel == "rectangular" and v <= 0 and L > 0:
        v = float(long_run_covariance(d, L + 1.0, "bartlett")[0, 0])
        info["variance_fallback"] = "the rectangular estimate was not positive; the Bartlett estimate at the same lag was used"
        info["kernel"] = "bartlett (fallback from rectangular)"
    return v, info


def _p_value(stat: float, alternative: str, dist: str, df: float) -> float:
    cdf = (lambda x: stats.norm.cdf(x)) if dist == "normal" else (lambda x: stats.t.cdf(x, df))
    sf = (lambda x: stats.norm.sf(x)) if dist == "normal" else (lambda x: stats.t.sf(x, df))
    if alternative == "two-sided":
        return float(min(1.0, 2.0 * sf(abs(stat))))
    return float(sf(stat) if alternative == "greater" else cdf(stat))


def hln_factor(n: int, horizon: int) -> float:
    """``sqrt((n + 1 - 2h + h(h-1)/n) / n)``, the Harvey-Leybourne-Newbold (1997) small-sample factor; refused when the radicand is not positive (n too small for the horizon)."""
    for nm, v in (("n", n), ("horizon", horizon)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) and not (isinstance(v, float) and math.isfinite(v) and v == int(v)):
            raise InferenceError(f"{nm} must be a finite whole number, got {v!r}")
    n, h = int(n), int(horizon)
    if n < 1 or h < 1:
        raise InferenceError(f"n and horizon must be at least 1, got n = {n}, horizon = {h}")
    r = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if r <= 0:
        raise InferenceError(f"n = {n} is too small for horizon {h}: the Harvey-Leybourne-Newbold factor is not defined")
    return math.sqrt(r)


def loss_differential(actual: Any, forecast_a: Any, forecast_b: Any, loss: str = "squared") -> np.ndarray:
    """``L(y - f_a) - L(y - f_b)`` with ``L`` the squared or absolute error."""
    if loss not in LOSSES:
        raise InferenceError(f"loss must be one of {LOSSES}")
    y, fa, fb = as_vector(actual, "actual"), as_vector(forecast_a, "forecast_a"), as_vector(forecast_b, "forecast_b")
    if not len(y) == len(fa) == len(fb):
        raise InferenceError("actual and the two forecasts must have the same length")
    f = (lambda e: e * e) if loss == "squared" else np.abs
    return f(y - fa) - f(y - fb)


# ------------------------------------------------------------------------------------------------------------------------------ Diebold-Mariano
@checked_counts(positive=("horizon",), whole=("horizon",), error=InferenceError)
def diebold_mariano(loss_a: Any, loss_b: Any, horizon: int = 1, lag: Any = None, kernel: str = "rectangular", hln: bool = True, alternative: str = "two-sided") -> dict:
    """Diebold-Mariano (1995) test of equal expected loss with the Harvey-Leybourne-Newbold (1997) small-sample correction (``hln``, default on, applied once; see the module docstring).

    ``loss_a`` / ``loss_b`` are loss series on the SAME targets (build them with :func:`loss_differential`'s loss). Positive statistic: A has the larger loss. ``horizon`` h sets the HAC lag ``h - 1`` unless
    ``lag`` says otherwise. Returns the statistic that ``p_value`` belongs to, the uncorrected statistic, the HLN factor, the long-run variance and the assumptions."""
    a, b = as_vector(loss_a, "loss_a", 8), as_vector(loss_b, "loss_b", 8)
    if len(a) != len(b):
        raise InferenceError("the two loss series must have the same length")
    _check_alternative(alternative)
    _check_kernel(kernel)
    d = a - b
    n = len(d)
    if n < 2 * horizon + 4:
        raise InferenceError(f"{n} observations are too few for horizon {horizon}")
    dbar = float(d.mean())
    v, info = _lrv_of_mean(d, horizon, lag, kernel)
    out = {"test": "diebold_mariano", "n": n, "horizon": horizon, "mean_loss_difference": dbar, "long_run_variance": v, **info, "hln": bool(hln), "alternative": alternative}
    if not v > 1e-300 or np.ptp(d) <= 1e-12 * max(float(np.abs(d).max()), 1e-300):
        out.update({"statistic": float("nan"), "statistic_unadjusted": float("nan"), "hln_factor": 1.0, "p_value": float("nan"), "degenerate": True,
                    "reason": "the loss differential is constant or has zero long-run variance (identical or perfectly collinear loss series): the statistic is undefined, not large"})
        return out
    raw = dbar / math.sqrt(v / n)
    factor = hln_factor(n, horizon) if hln else 1.0
    stat = raw * factor
    dist, df = ("t", n - 1.0) if hln else ("normal", float("inf"))
    out.update({"statistic_unadjusted": raw, "hln_factor": factor, "statistic": stat, "reference_distribution": "Student t, n-1 df" if hln else "standard normal", "df": df if hln else None,
                "p_value": _p_value(stat, alternative, dist, df), "degenerate": False,
                "assumptions": "covariance-stationary loss differential, forecasts from known models or a finite estimation window, long-run variance consistent at the stated lag; the HLN factor is exact-order for the rectangular kernel at lag h-1 only"})
    return out


# ------------------------------------------------------------------------------------------------------------------------------ Clark-West
@checked_counts(positive=("horizon",), whole=("horizon",), error=InferenceError)
def clark_west(actual: Any, restricted: Any, unrestricted: Any, horizon: int = 1, lag: Any = None, kernel: str = "rectangular", distribution: str = "normal") -> dict:
    """Clark-West (2007) MSPE-adjusted test for NESTED models: H0 the restricted model is the truth, H1 the unrestricted forecasts better (one-sided, ``greater``). ``f_t = (y-f1)^2 - [(y-f2)^2 - (f1-f2)^2]``.
    ``distribution='normal'`` (the paper) or ``'t'`` (n-1 df, a conservative small-sample reference). The naive DM test of the same pair (same lag and kernel, no HLN) is returned in ``naive_dm`` for contrast.
    Not valid when the models are not nested or the unrestricted model's parameters are estimated on a window growing as fast as the sample in a way the paper excludes (see the registry entry)."""
    y, f1, f2 = as_vector(actual, "actual", 8), as_vector(restricted, "restricted", 8), as_vector(unrestricted, "unrestricted", 8)
    if not len(y) == len(f1) == len(f2):
        raise InferenceError("actual, restricted and unrestricted must have the same length")
    if distribution not in ("normal", "t"):
        raise InferenceError("distribution must be 'normal' or 't'")
    _check_kernel(kernel)
    n = len(y)
    if n < 2 * horizon + 4:
        raise InferenceError(f"{n} observations are too few for horizon {horizon}")
    f = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    v, info = _lrv_of_mean(f, horizon, lag, kernel)
    mean = float(f.mean())
    naive = diebold_mariano((y - f1) ** 2, (y - f2) ** 2, horizon=horizon, lag=lag, kernel=kernel, hln=False, alternative="greater")
    out = {"test": "clark_west", "n": n, "horizon": horizon, "mspe_adjusted_difference": mean, "long_run_variance": v, **info, "alternative": "greater", "reference_distribution": distribution,
           "oos_r2": float(1.0 - ((y - f2) ** 2).sum() / ((y - f1) ** 2).sum()) if ((y - f1) ** 2).sum() > 0 else float("nan"),
           "naive_dm": {k: naive[k] for k in ("statistic", "p_value", "mean_loss_difference")}}
    if not v > 1e-300:
        out.update({"statistic": float("nan"), "p_value": float("nan"), "degenerate": True, "reason": "the adjusted loss differential has zero long-run variance (the two forecasts coincide)"})
        return out
    stat = mean / math.sqrt(v / n)
    out.update({"statistic": stat, "p_value": _p_value(stat, "greater", distribution, n - 1.0), "degenerate": False,
                "assumptions": "nested models; H0 the restricted model is the data-generating process; forecasts from a rolling or recursive window of finite relative size; normal approximation is approximate, not exact"})
    return out


# ------------------------------------------------------------------------------------------------------------------------------ Giacomini-White
@checked_counts(positive=("horizon",), whole=("horizon",), error=InferenceError)
def giacomini_white(loss_a: Any, loss_b: Any, instruments: Any = None, horizon: int = 1, lag: Any = None, kernel: str = "bartlett", scheme: str = "rolling", center: bool = False) -> dict:
    """Giacomini-White (2006) conditional predictive ability test. ``instruments``: an ``n x q`` array whose row t holds variables KNOWN AT THE FORECAST ORIGIN that produced loss row t (the caller aligns
    them; a column of ones is added only when ``instruments`` is None, giving the unconditional test). ``W = n Zbar' Omega^{-1} Zbar ~ chi2(q)`` with ``Z_t = h_t d_t``; ``Omega`` is the HAC covariance of ``Z``
    at lag ``h - 1`` (Bartlett by default so that it is positive semi-definite), UNCENTRED as in the paper (the null states ``E Z = 0``; ``center=True`` centres it, which makes a constant instrument reproduce the
    squared DM statistic exactly). ``scheme`` declares how the forecasts were estimated: ``'rolling'`` or ``'fixed'`` (finite window; required by the theory); ``'expanding'`` is refused."""
    if scheme not in ("rolling", "fixed"):
        raise InferenceError("the Giacomini-White theory needs forecasts from a finite (rolling or fixed) estimation window; an expanding window is refused")
    _check_kernel(kernel)
    a, b = as_vector(loss_a, "loss_a", 8), as_vector(loss_b, "loss_b", 8)
    if len(a) != len(b):
        raise InferenceError("the two loss series must have the same length")
    n = len(a)
    d = a - b
    if instruments is None:
        h = np.ones((n, 1))
    else:
        h = np.asarray(instruments)
        if h.dtype == bool or h.dtype.kind not in "iuf":
            raise InferenceError("instruments must hold numbers")
        h = h.astype(float)
        h = h[:, None] if h.ndim == 1 else h
        if h.ndim != 2 or len(h) != n:
            raise InferenceError("instruments must have one row per loss observation")
        if not np.isfinite(h).all():
            raise InferenceError("instruments hold NaN or infinity")
    q = h.shape[1]
    if q > 20 or n < 4 * q + 2 * horizon + 4:
        raise InferenceError(f"{q} instruments need more than {n} observations (at least 4q + 2h + 4); at most 20 instruments")
    z = h * d[:, None]
    L, rule = resolve_lag(lag, horizon, n, kernel, z[:, 0] if q else None)
    bw = L if kernel == "rectangular" else (L + 1.0 if kernel in ("bartlett", "parzen") else L)
    zbar = z.mean(axis=0)
    omega = long_run_covariance(z, bw, kernel, center=center)
    out = {"test": "giacomini_white", "n": n, "q": q, "horizon": horizon, "kernel": kernel, "bandwidth": bw, "lag_rule": rule, "scheme": scheme, "centered": bool(center), "mean_moment": zbar.tolist()}
    try:
        sign, logdet = np.linalg.slogdet(omega)
        rank = np.linalg.matrix_rank(omega)
    except np.linalg.LinAlgError:
        sign, rank = 0, 0
    if rank < q or sign <= 0:
        out.update({"statistic": float("nan"), "p_value": float("nan"), "degenerate": True,
                    "reason": "the long-run covariance of h*d is singular (collinear instruments, identical losses, or a non-positive estimate): the statistic is undefined"})
        return out
    stat = float(n * zbar @ np.linalg.solve(omega, zbar))
    out.update({"statistic": stat, "df": q, "p_value": float(stats.chi2.sf(stat, q)), "reference_distribution": f"chi-square({q})", "degenerate": False, "hln": False,
                "assumptions": "forecasts from a finite estimation window, mixing and moment conditions of Giacomini-White (2006); instruments known at the forecast origin; asymptotic (no small-sample correction applied)"})
    return out
