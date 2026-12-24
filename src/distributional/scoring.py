"""Scoring and calibration of predictive distributions (MASTER_SPEC section 10: S10.0.17 evaluation, S10.0.12 interval calibration).

A forecast that is a distribution is judged by *proper* scoring rules: in expectation, the true distribution scores best, so a forecaster cannot gain by shading a statement (Gneiting and Raftery 2007).
Everything here is a function of plain arrays; nothing reads the platform's data. Lower scores are better throughout.

Scores
------
``crps_normal``, ``crps_student_t``, ``crps_mixture_normal``   closed forms (Gneiting and Raftery 2007; Grimit et al. 2006 for mixtures); ``crps_quadrature`` is the independent numerical check
                                                            ``CRPS(F, y) = integral (F(x) - 1{x >= y})^2 dx``; ``crps_samples`` is the (fair, Ferro 2014) ensemble form reused from ``src.forecast.scoring``;
                                                            ``crps_quantiles`` approximates ``2 * integral_0^1 pinball_tau d tau`` from a finite set of quantile levels (error of either sign depending on the grid: see its docstring) (an approximation: it
                                                            ignores the tails beyond the outer levels, and says so in its docstring and in the payloads that use it).
``pinball``, ``interval_score``                              quantile loss ``(1{y < q} - tau)(q - y)`` and the interval score of Gneiting and Raftery (2007, eq. 43).
``log_score_*``                                              negative log predictive density (a *local* proper rule: it needs the density, and punishes a tail that is too thin without limit).
``energy_score``                                             ``E||X - y|| - 1/2 E||X - X'||`` for a multivariate sample forecast (Gneiting and Raftery 2007); it equals the CRPS when ``d = 1`` and is proper
                                                            for every ``d`` but has a weak power to detect a wrong correlation structure (Pinson and Tastu 2013), which ``variogram_score`` complements.
Calibration
-----------
``pit_*``, ``pit_diagnostics``    probability integral transforms, their histogram with binomial bands, the Kolmogorov-Smirnov test of uniformity and the Berkowitz (2001) likelihood-ratio test
                                  (mean 0, variance 1, no first-order autocorrelation of the normal scores). Both tests assume INDEPENDENT PITs: forecasts whose horizons overlap are dependent, so
                                  ``stride`` thins the origins (one per horizon) and the payload says how many PITs were used.
``coverage_report``               unconditional coverage (Kupiec 1995), independence and conditional coverage (Christoffersen 1998), Wilson intervals.
``dynamic_quantile_test``         the dynamic quantile test of Engle and Manganelli (2004): do the hits of a quantile forecast depend on their past or on the forecast itself?
``mincer_zarnowitz``              the calibration regression ``y = a + b * forecast`` with a Newey-West covariance and the Wald test of ``(a, b) = (0, 1)`` (Mincer and Zarnowitz 1969).
``propriety_curve``               Monte Carlo expected score of a family of Gaussian forecasts under a KNOWN true distribution: the minimiser must be the truth (the definition of a proper rule).

Assumptions that are not hidden: scores are averages over the supplied forecasts; their sampling error is not reported by the functions themselves (use ``skill_test`` for a Diebold-Mariano statistic
with a HAC variance); the tests of calibration hold for one-step-ahead or thinned forecasts.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math
from typing import Callable

import numpy as np
from scipy import integrate, optimize, special, stats

from ..forecast import scoring as _fs
from ..forecast.scoring import crps as crps_samples          # noqa: F401  (ensemble CRPS, fair form by default; verified against the closed form in the tests)

SQRT_PI = math.sqrt(math.pi)
EPS = 1e-12


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- validation
def as_vector(x, name: str, min_len: int = 1, finite: bool = True) -> np.ndarray:
    """A one-dimensional float array; refuses booleans, strings, ragged input and (by default) NaN or infinity."""
    a = np.asarray(x)
    if a.dtype == bool or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be numbers")
    a = a.astype(float)
    if a.ndim == 0:
        a = a.reshape(1)
    if a.ndim != 1 or len(a) < min_len:
        raise ValueError(f"{name} must be a one-dimensional list of at least {min_len} numbers")
    if finite and not np.isfinite(a).all():
        raise ValueError(f"{name} contains a missing or infinite value")
    return a


def _like(a, y, name: str) -> np.ndarray:
    """``a`` broadcast to the length of ``y``."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        return np.full(len(y), float(a))
    if a.shape != y.shape:
        raise ValueError(f"{name} must be one number or one per outcome ({len(y)})")
    return a


def _pos(a: np.ndarray, name: str) -> np.ndarray:
    if not np.all(a > 0):
        raise ValueError(f"{name} must be positive")
    return a


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- CRPS
def crps_normal(y, mu, sigma) -> np.ndarray:
    """``sigma [z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]`` with ``z = (y - mu) / sigma`` (Gneiting and Raftery 2007, eq. 21)."""
    y = as_vector(y, "y")
    mu, sigma = _like(mu, y, "mu"), _pos(_like(sigma, y, "sigma"), "sigma")
    z = (y - mu) / sigma
    return sigma * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / SQRT_PI)


def crps_student_t(y, mu, sigma, nu: float) -> np.ndarray:
    """CRPS of the location-scale Student t with ``nu > 1`` degrees of freedom (Gneiting and Raftery 2007, section on the t; the closed form of the R package scoringRules):

    ``sigma [ z (2 F(z) - 1) + 2 f(z) (nu + z^2) / (nu - 1) - 2 sqrt(nu) B(1/2, nu - 1/2) / ((nu - 1) B(1/2, nu/2)^2) ]``.  Verified against quadrature in the tests."""
    if not (isinstance(nu, (int, float)) and math.isfinite(nu) and nu > 1.0):
        raise ValueError("nu must be a number above 1 (the CRPS needs a finite mean)")
    y = as_vector(y, "y")
    mu, sigma = _like(mu, y, "mu"), _pos(_like(sigma, y, "sigma"), "sigma")
    z = (y - mu) / sigma
    const = 2.0 * math.sqrt(nu) * math.exp(special.betaln(0.5, nu - 0.5) - 2.0 * special.betaln(0.5, nu / 2.0)) / (nu - 1.0)
    return sigma * (z * (2.0 * stats.t.cdf(z, nu) - 1.0) + 2.0 * stats.t.pdf(z, nu) * (nu + z * z) / (nu - 1.0) - const)


def _a(m: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """``A(m, s^2) = E|X - m|`` for ``X ~ N(0, s^2)`` shifted: ``m (2 Phi(m/s) - 1) + 2 s phi(m/s)``."""
    s = np.sqrt(s2)
    return m * (2.0 * stats.norm.cdf(m / s) - 1.0) + 2.0 * s * stats.norm.pdf(m / s)


def crps_mixture_normal(y, weights, means, sigmas) -> np.ndarray:
    """CRPS of a Gaussian mixture (Grimit, Gneiting, Berrocal and Johnson 2006): ``sum_i w_i A(y - mu_i, s_i^2) - 1/2 sum_ij w_i w_j A(mu_i - mu_j, s_i^2 + s_j^2)``.
    ``weights``, ``means``, ``sigmas`` are ``(K,)`` (one mixture for all outcomes) or ``(m, K)``."""
    y = as_vector(y, "y")
    w, mu, s = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (weights, means, sigmas))
    if w.shape != mu.shape or w.shape != s.shape or w.shape[0] not in (1, len(y)):
        raise ValueError("weights, means and sigmas must have the same shape (K,) or (m, K)")
    if np.any(w < 0) or not np.allclose(w.sum(axis=1), 1.0, atol=1e-8) or np.any(s <= 0):
        raise ValueError("mixture weights must be non-negative and sum to one, scales positive")
    w, mu, s = (np.broadcast_to(v, (len(y), v.shape[1])) for v in (w, mu, s))
    out = np.empty(len(y))
    step = max(1, int(2e6 // max(w.shape[1] ** 2, 1)))                                      # rows per chunk: the K x K pair array is kept near 16 MB
    for a in range(0, len(y), step):
        sl = slice(a, a + step)
        first = (w[sl] * _a(y[sl, None] - mu[sl], s[sl] ** 2)).sum(axis=1)
        d = mu[sl, :, None] - mu[sl, None, :]
        v2 = s[sl, :, None] ** 2 + s[sl, None, :] ** 2
        out[sl] = first - 0.5 * (w[sl, :, None] * w[sl, None, :] * _a(d, v2)).sum(axis=(1, 2))
    return out


def crps_quadrature(cdf: Callable[[np.ndarray], np.ndarray], y: float, lo: float, hi: float, n: int = 20001) -> float:
    """``integral (F(x) - 1{x >= y})^2 dx`` by the composite Simpson rule on ``[lo, hi]`` with the kink at ``y`` on a grid node: an INDEPENDENT numerical computation used to check the closed forms.
    ``lo`` and ``hi`` must lie where ``F`` is numerically 0 and 1."""
    if not lo < y < hi:
        raise ValueError("need lo < y < hi")
    n = int(n) | 1
    left, right = np.linspace(lo, y, n), np.linspace(y, hi, n)
    return float(integrate.simpson((cdf(left)) ** 2, x=left) + integrate.simpson((1.0 - cdf(right)) ** 2, x=right))


def _quantile_weights(levels: np.ndarray) -> np.ndarray:
    """Mid-point weights of the levels on ``[0, 1]`` (half the gap to each neighbour; the outer levels reach to 0 and 1)."""
    edges = np.concatenate([[0.0], (levels[1:] + levels[:-1]) / 2.0, [1.0]])
    return np.diff(edges)


def pinball(levels, quantiles, y) -> np.ndarray:
    """Pinball loss ``(m, K)`` of ``K`` quantile forecasts per outcome: ``tau (y - q)`` above the quantile, ``(1 - tau)(q - y)`` below."""
    lv = as_vector(levels, "levels")
    if np.any(lv <= 0) or np.any(lv >= 1) or np.any(np.diff(lv) <= 0):
        raise ValueError("levels must be strictly increasing inside (0, 1)")
    y = as_vector(y, "y")
    q = np.asarray(quantiles, dtype=float)
    if q.ndim == 1 and len(lv) == 1:
        q = q[:, None]
    if q.ndim != 2 or q.shape != (len(y), len(lv)) or not np.isfinite(q).all():
        raise ValueError(f"quantiles must be a finite ({len(y)}, {len(lv)}) array")
    d = y[:, None] - q
    return np.where(d >= 0, lv * d, (lv - 1.0) * d)


def crps_quantiles(levels, quantiles, y) -> np.ndarray:
    """Approximate CRPS from quantile forecasts: ``2 * sum_k w_k pinball_k`` with mid-point weights ``w_k`` on ``[0, 1]`` (``CRPS = 2 integral_0^1 pinball_tau d tau``).
    An APPROXIMATION: the tails beyond the outer levels are weighted as if the outer quantile held there, and the rule is exact only as the grid becomes dense. The SIGN of its error depends on the grid
    (true quantiles of N(0, 1) against N(0, 1) outcomes, exact CRPS 0.5648): 5 levels (0.05 ... 0.95) -3.0%, 7 levels -1.7%, 9 levels (0.1 ... 0.9) +4.7%, 19 levels (0.05 ... 0.95) +1.4%, 39 levels +0.4%, 99 levels
    +0.01%. It is therefore never compared with an exact CRPS: comparisons put both forecasts on the same grid."""
    lv = as_vector(levels, "levels")
    return 2.0 * (pinball(lv, quantiles, y) * _quantile_weights(lv)).sum(axis=1)


def interval_score(lower, upper, y, alpha: float) -> np.ndarray:
    """``(u - l) + (2 / alpha) (l - y)+ + (2 / alpha) (y - u)+`` for the central ``1 - alpha`` interval (Gneiting and Raftery 2007, eq. 43): proper for the pair of ``alpha / 2`` and ``1 - alpha / 2`` quantiles."""
    if not (isinstance(alpha, (int, float)) and 0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")
    y = as_vector(y, "y")
    lo, hi = _like(lower, y, "lower"), _like(upper, y, "upper")
    if np.any(hi < lo):
        raise ValueError("an upper limit is below its lower limit")
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


def tw_crps_samples(samples, y, threshold: float, side: str = "lower", fair: bool = True) -> np.ndarray:
    """Threshold-weighted CRPS of an ensemble with the chaining function ``v(x) = min(x, t)`` (``side='lower'``: only the lower tail below ``t`` matters) or ``max(x, t)`` (``'upper'``):
    ``E|v(X) - v(y)| - 1/2 E|v(X) - v(X')|`` (Gneiting and Ranjan 2011 for the weight function ``1{x <= t}``; the chaining form of Allen 2023 is proper for any increasing ``v``). It scores a forecast ONLY on
    what it says below (above) the threshold: a forecast that is excellent in the body and wrong in the tail is not rewarded by it. Equals the CRPS when ``t`` is beyond every draw and outcome."""
    if side not in ("lower", "upper"):
        raise ValueError("side must be lower or upper")
    x = np.atleast_2d(np.asarray(samples, dtype=float))
    y = as_vector(y, "y")
    if x.shape[0] != len(y) or x.shape[1] < 2 or not np.isfinite(x).all() or not math.isfinite(threshold):
        raise ValueError("samples must be a finite (m, n >= 2) array with one row per outcome, and the threshold finite")
    if side == "lower":
        return _fs.crps(np.minimum(x, threshold), np.minimum(y, threshold), fair=fair)
    return _fs.crps(np.maximum(x, threshold), np.maximum(y, threshold), fair=fair)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- log scores
def log_score_normal(y, mu, sigma) -> np.ndarray:
    y = as_vector(y, "y")
    return -stats.norm.logpdf(y, _like(mu, y, "mu"), _pos(_like(sigma, y, "sigma"), "sigma"))


def log_score_student_t(y, mu, sigma, nu: float) -> np.ndarray:
    if not (isinstance(nu, (int, float)) and math.isfinite(nu) and nu > 0):
        raise ValueError("nu must be positive")
    y = as_vector(y, "y")
    return -stats.t.logpdf(y, nu, _like(mu, y, "mu"), _pos(_like(sigma, y, "sigma"), "sigma"))


def log_score_mixture_normal(y, weights, means, sigmas) -> np.ndarray:
    y = as_vector(y, "y")
    w, mu, s = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (weights, means, sigmas))
    if w.shape != mu.shape or w.shape != s.shape or w.shape[0] not in (1, len(y)) or np.any(w < 0) or not np.allclose(w.sum(axis=1), 1.0, atol=1e-8) or np.any(s <= 0):
        raise ValueError("weights, means and sigmas must share a shape (K,) or (m, K); weights sum to one, scales positive")
    w, mu, s = (np.broadcast_to(v, (len(y), v.shape[1])) for v in (w, mu, s))
    lp = np.log(np.maximum(w, 1e-300)) + stats.norm.logpdf(y[:, None], mu, s)
    return -special.logsumexp(lp, axis=1)


def log_score_samples(samples, y) -> np.ndarray:
    """Negative log of a Gaussian kernel density estimate of each forecast's draws (Silverman bandwidth) at the outcome. A density estimated from draws is itself noisy and biased in the tails: this is a
    DIAGNOSTIC score for sample-based forecasts, not a substitute for the model's own density."""
    x = np.atleast_2d(np.asarray(samples, dtype=float))
    y = as_vector(y, "y")
    if x.shape[0] != len(y) or x.shape[1] < 10 or not np.isfinite(x).all():
        raise ValueError("samples must be a finite (m, n >= 10) array with one row per outcome")
    sd = np.minimum(x.std(axis=1, ddof=1), (np.quantile(x, 0.75, axis=1) - np.quantile(x, 0.25, axis=1)) / 1.349)
    sd = np.where(sd > 0, sd, x.std(axis=1, ddof=1) + EPS)
    bw = 0.9 * sd * x.shape[1] ** -0.2 + EPS
    z = (y[:, None] - x) / bw[:, None]
    return -(special.logsumexp(stats.norm.logpdf(z), axis=1) - np.log(x.shape[1] * bw))


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- multivariate scores
def _samples3(samples, y) -> tuple[np.ndarray, np.ndarray]:
    x, yy = np.asarray(samples, dtype=float), np.asarray(y, dtype=float)
    if yy.ndim == 1:
        yy = yy[None, :]
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or yy.ndim != 2 or x.shape[0] != yy.shape[0] or x.shape[2] != yy.shape[1] or x.shape[1] < 2:
        raise ValueError("samples must be (m, n, d) with n >= 2 and y (m, d)")
    if not (np.isfinite(x).all() and np.isfinite(yy).all()):
        raise ValueError("samples and outcomes must be finite")
    return x, yy


def energy_score(samples, y, fair: bool = True, weights=None) -> np.ndarray:
    """Energy score of an ensemble of ``n`` draws in ``R^d`` per forecast: ``mean_i ||x_i - y|| - 1/(2 n(n-1)) sum_{i != j} ||x_i - x_j||`` (fair form, ``n^2`` for the plain form).
    ``weights`` (``d`` positive numbers) rescale the coordinates first (the units of the assets differ). ``d = 1`` gives the CRPS."""
    x, y = _samples3(samples, y)
    if weights is not None:
        w = as_vector(weights, "weights")
        if len(w) != x.shape[2] or np.any(w <= 0):
            raise ValueError("weights: one positive number per coordinate")
        x, y = x * w, y * w
    m, n, _ = x.shape
    t1 = np.linalg.norm(x - y[:, None, :], axis=2).mean(axis=1)
    diff = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=3).sum(axis=(1, 2))
    return t1 - diff / (2.0 * (n * (n - 1.0) if fair else float(n * n)))


def variogram_score(samples, y, p: float = 0.5, fair: bool = True) -> np.ndarray:
    """Variogram score of order ``p`` (Scheuerer and Hamill 2015): ``sum_{i<j} (|y_i - y_j|^p - mean_k |x_{k,i} - x_{k,j}|^p)^2``, sensitive to the dependence between the coordinates, which the
    energy score barely sees. Proper (not strictly proper, and blind to a constant bias, per the literature) for forecasts with finite moments of order ``2p``; ``fair`` subtracts the sampling variance term so it does not depend on the number of draws."""
    x, y = _samples3(samples, y)
    if not 0.0 < p <= 2.0:
        raise ValueError("p must be in (0, 2]")
    m, n, d = x.shape
    iu = np.triu_indices(d, 1)
    obs = np.abs(y[:, iu[0]] - y[:, iu[1]]) ** p                                          # (m, pairs)
    ens = np.abs(x[:, :, iu[0]] - x[:, :, iu[1]]) ** p                                    # (m, n, pairs)
    mean = ens.mean(axis=1)
    out = (obs - mean) ** 2
    if fair:
        out = out - ens.var(axis=1, ddof=1) / n
    return out.sum(axis=1)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- PIT
def pit_normal(y, mu, sigma) -> np.ndarray:
    y = as_vector(y, "y")
    return stats.norm.cdf((y - _like(mu, y, "mu")) / _pos(_like(sigma, y, "sigma"), "sigma"))


def pit_student_t(y, mu, sigma, nu: float) -> np.ndarray:
    y = as_vector(y, "y")
    return stats.t.cdf((y - _like(mu, y, "mu")) / _pos(_like(sigma, y, "sigma"), "sigma"), nu)


def pit_mixture_normal(y, weights, means, sigmas) -> np.ndarray:
    y = as_vector(y, "y")
    w, mu, s = (np.broadcast_to(np.atleast_2d(np.asarray(v, dtype=float)), (len(y), np.atleast_2d(v).shape[1])) for v in (weights, means, sigmas))
    return np.clip((w * special.ndtr((y[:, None] - mu) / s)).sum(axis=1), 0.0, 1.0)                   # a sum of 60 terms can reach 1 + 2e-16: a CDF is clipped into [0, 1]


def pit_samples(samples, y) -> np.ndarray:
    """Share of the draws below the outcome (ties count half): the ensemble PIT."""
    return _fs.pit(samples, y)


def pit_histogram(pit, bins: int = 10) -> dict:
    """Counts of the PIT values in ``bins`` equal slices of ``[0, 1]`` with the 95% Wilson interval of the share in each (a calibrated forecast gives ``1 / bins`` in each slice)."""
    p = as_vector(pit, "pit", min_len=1)
    if np.any(p < 0) or np.any(p > 1):
        raise ValueError("PIT values must lie in [0, 1]")
    if not (isinstance(bins, int) and 2 <= bins <= 100):
        raise ValueError("bins must be a whole number from 2 to 100")
    counts = np.histogram(p, bins=bins, range=(0.0, 1.0))[0]
    n = len(p)
    z = 1.959963984540054
    share = counts / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"edges": np.linspace(0, 1, bins + 1).tolist(), "counts": counts.tolist(), "share": share.tolist(), "lower": (centre - half).tolist(), "upper": (centre + half).tolist(), "uniform_share": 1.0 / bins, "n": n}


def berkowitz_test(pit, max_lag: int = 1) -> dict:
    """Berkowitz (2001): the normal scores ``z_t = Phi^{-1}(PIT_t)`` of calibrated, independent forecasts are i.i.d. N(0, 1). Likelihood ratio of the exact Gaussian AR(``max_lag``=1) model with free mean,
    variance and autocorrelation against the null (0, 1, 0): chi-square with 3 degrees of freedom. PIT values of exactly 0 or 1 are clipped to ``[1e-6, 1 - 1e-6]`` (reported as ``clipped``)."""
    p = as_vector(pit, "pit", min_len=20)
    if max_lag != 1:
        raise ValueError("only the first-order autoregression is implemented")
    lo, hi = 1e-6, 1.0 - 1e-6
    clipped = int(((p < lo) | (p > hi)).sum())
    z = stats.norm.ppf(np.clip(p, lo, hi))
    n = len(z)

    def nll(theta):
        mu, ls, ra = theta
        s2, rho = math.exp(2.0 * ls), math.tanh(ra)
        v1 = s2 / (1.0 - rho * rho)
        e = z[1:] - mu - rho * (z[:-1] - mu)
        return 0.5 * (math.log(2 * math.pi * v1) + (z[0] - mu) ** 2 / v1) + 0.5 * ((n - 1) * math.log(2 * math.pi * s2) + (e @ e) / s2)

    null = 0.5 * (n * math.log(2 * math.pi) + float(z @ z))
    res = optimize.minimize(nll, np.array([float(z.mean()), math.log(max(float(z.std()), 1e-3)), 0.0]), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000})
    lr = max(2.0 * (null - res.fun), 0.0)
    mu, ls, ra = res.x
    return {"statistic": float(lr), "p_value": float(stats.chi2.sf(lr, 3)), "mean": float(mu), "std": float(math.exp(ls)), "rho": float(math.tanh(ra)), "n": n, "clipped": clipped,
            "note": "assumes independent forecasts (one-step, or thinned to one per horizon)"}


def pit_diagnostics(pit, bins: int = 10, stride: int = 1) -> dict:
    """Histogram with bands, KS and Cramer-von Mises tests of uniformity, the Berkowitz test, the lag-1 autocorrelation of the PITs and of their squared deviations from 1/2 (a calibrated forecast has
    none of either), and a verbal reading of the shape (U: too narrow; hump: too wide; slope: biased). ``stride`` keeps one PIT in ``stride`` before testing (overlapping horizons)."""
    p = as_vector(pit, "pit", min_len=1)
    if not (isinstance(stride, int) and stride >= 1):
        raise ValueError("stride must be a whole number of at least 1")
    t = p[::stride]
    out: dict = {"n_all": int(len(p)), "n_tested": int(len(t)), "stride": stride, "histogram": pit_histogram(p, bins)}
    if len(t) >= 20:
        ks = stats.kstest(t, "uniform")
        cvm = stats.cramervonmises(t, "uniform")
        ac = lambda v: float(np.corrcoef(v[:-1], v[1:])[0, 1]) if np.std(v) > 0 else float("nan")
        out.update({"ks": {"statistic": float(ks.statistic), "p_value": float(ks.pvalue)}, "cramer_von_mises": {"statistic": float(cvm.statistic), "p_value": float(cvm.pvalue)},
                    "berkowitz": berkowitz_test(t), "autocorr_pit": ac(t), "autocorr_pit_deviation_sq": ac((t - 0.5) ** 2)})
    else:
        out["warning"] = f"only {len(t)} PIT values after thinning: the tests need at least 20"
    out["shape"] = pit_shape(p)
    return out


def pit_shape(pit) -> dict:
    """Reading of the PIT histogram: the variance of a uniform is 1/12; a variance above (U shape) means the forecasts were too narrow, below (hump) too wide; the mean shifts when biased."""
    p = as_vector(pit, "pit")
    var, mean = float(p.var(ddof=1)) if len(p) > 1 else float("nan"), float(p.mean())
    se_mean = math.sqrt(max(var, 1e-12) / len(p)) if len(p) > 1 else float("nan")                  # the standard error uses the PITs' own variance: a U-shaped PIT has a noisy mean
    if len(p) < 20:
        verdict = "too few values to read"
    elif abs(mean - 0.5) > 3.0 * se_mean:
        verdict = "biased: the outcomes fell " + ("above" if mean > 0.5 else "below") + " the forecast more often than they should"
    elif var > 1.0 / 12.0 * 1.1:
        verdict = "forecasts too narrow (U-shaped PIT)"
    elif var < 1.0 / 12.0 / 1.1:
        verdict = "forecasts too wide (hump-shaped PIT)"
    else:
        verdict = "no gross departure from uniformity in the first two moments"
    return {"mean": mean, "variance": var, "uniform_variance": 1.0 / 12.0, "reading": verdict}


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- coverage
def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def _xlogy(a, b):
    return float(special.xlogy(a, b))


def kupiec(hits, p: float) -> dict:
    """Kupiec (1995) proportion-of-failures likelihood-ratio test that the hit probability is ``p``; chi-square(1)."""
    h = as_vector(hits, "hits", min_len=1)
    if not np.isin(h, (0.0, 1.0)).all():
        raise ValueError("hits must be 0 or 1")
    n, k = len(h), int(h.sum())
    if not 0.0 < p < 1.0:
        raise ValueError("p must be between 0 and 1")
    ll0 = _xlogy(n - k, 1 - p) + _xlogy(k, p)
    phat = k / n
    ll1 = _xlogy(n - k, 1 - phat) + _xlogy(k, phat)
    lr = max(2.0 * (ll1 - ll0), 0.0)
    return {"statistic": float(lr), "p_value": float(stats.chi2.sf(lr, 1)), "hits": k, "n": n, "rate": phat, "rate_interval": list(wilson(k, n)), "expected": p}


def christoffersen(hits) -> dict:
    """Christoffersen (1998) independence test: first-order Markov alternative against the i.i.d. Bernoulli null of the hits, chi-square(1). NaN when a state never occurs."""
    h = as_vector(hits, "hits", min_len=2)
    if not np.isin(h, (0.0, 1.0)).all():
        raise ValueError("hits must be 0 or 1")
    a, b = h[:-1].astype(int), h[1:].astype(int)
    n00, n01, n10, n11 = (int(((a == i) & (b == j)).sum()) for i in (0, 1) for j in (0, 1))
    if n00 + n01 == 0 or n10 + n11 == 0 or n01 + n11 == 0 or n00 + n10 == 0:
        return {"statistic": float("nan"), "p_value": float("nan"), "n": len(h), "note": "a state never occurs: independence cannot be tested"}
    p01, p11, p = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = _xlogy(n00 + n10, 1 - p) + _xlogy(n01 + n11, p)
    ll1 = _xlogy(n00, 1 - p01) + _xlogy(n01, p01) + _xlogy(n10, 1 - p11) + _xlogy(n11, p11)
    lr = max(2.0 * (ll1 - ll0), 0.0)
    return {"statistic": float(lr), "p_value": float(stats.chi2.sf(lr, 1)), "n": len(h), "p_hit_after_hit": p11, "p_hit_after_miss": p01}


def coverage_report(y, lower, upper, nominal: float, stride: int = 1) -> dict:
    """Empirical coverage of the intervals ``[lower, upper]`` against ``nominal`` with a Wilson interval, Kupiec (unconditional), Christoffersen (independence) and their sum (conditional coverage,
    chi-square(2)), the mean width and the mean interval score. ``stride`` thins overlapping horizons for the tests (the coverage itself uses every forecast)."""
    y = as_vector(y, "y")
    lo, hi = _like(lower, y, "lower"), _like(upper, y, "upper")
    if not 0.0 < nominal < 1.0:
        raise ValueError("nominal must be between 0 and 1")
    if np.any(hi < lo):
        raise ValueError("an upper limit is below its lower limit")
    inside = ((y >= lo) & (y <= hi)).astype(float)
    miss = 1.0 - inside
    t = miss[::max(1, int(stride))]
    out = {"n": len(y), "nominal": nominal, "coverage": float(inside.mean()), "coverage_interval": list(wilson(int(inside.sum()), len(y))), "width": float((hi - lo).mean()),
           "interval_score": float(interval_score(lo, hi, y, 1.0 - nominal).mean()), "stride": int(stride), "n_tested": int(len(t))}
    if len(t) >= 20:
        ku, ch = kupiec(t, 1.0 - nominal), christoffersen(t)
        cc = ku["statistic"] + ch["statistic"] if np.isfinite(ch["statistic"]) else float("nan")
        out.update({"kupiec": ku, "christoffersen": ch, "conditional_coverage": {"statistic": cc, "p_value": float(stats.chi2.sf(cc, 2)) if np.isfinite(cc) else float("nan")}})
    return out


def _is_constant(a: np.ndarray) -> bool:
    return float(np.ptp(a)) <= 1e-9 * max(float(np.abs(a).max()), 1e-300)


def _hac_cov(X: np.ndarray, resid: np.ndarray, lag: int) -> np.ndarray:
    """Newey-West covariance of the OLS coefficients (Bartlett weights, small-sample factor ``n / (n - k)``)."""
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    u = X * resid[:, None]
    s = u.T @ u
    for j in range(1, lag + 1):
        g = u[j:].T @ u[:-j]
        s += (1.0 - j / (lag + 1.0)) * (g + g.T)
    return xtx_inv @ s @ xtx_inv * n / max(n - k, 1)


@checked_counts(non_negative=('lag',), whole=('lag',))
def mincer_zarnowitz(y, forecast, lag: int = 0) -> dict:
    """``y_t = a + b f_t + e_t`` with a Newey-West covariance (``lag``: for forecasts of an ``h``-step overlapping horizon the product of regressor and error has memory up to ``h - 1`` in each factor, so the Bartlett window needs a lag of about ``2 (h - 1)``: in the
    with 1000 replications and nominal 5%: the naive variance rejects a TRUE hypothesis 49% of the time (n = 800; 48% at n = 2500), lag ``h - 1`` = 4 still 13.7%, lag ``2 (h - 1)`` = 8 about 9%: HAC removes most of the distortion, not all of it) and the Wald test of ``(a, b) = (0, 1)``. A forecast with ``b`` well below 1 is over-confident
    about its own variation (the usual finding for return forecasts); ``b`` above 1 is under-confident. The test is of the MEAN forecast only: see ``dynamic_quantile_test`` for quantiles."""
    y, f = as_vector(y, "y", min_len=20), as_vector(forecast, "forecast", min_len=20)
    if len(y) != len(f):
        raise ValueError("y and forecast must have the same length")
    if _is_constant(f):
        raise ValueError("the forecast is constant: its slope is not identified")
    X = np.column_stack([np.ones(len(f)), f])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    cov = _hac_cov(X, r, int(lag))
    d = beta - np.array([0.0, 1.0])
    wald = float(d @ np.linalg.solve(cov, d))
    se = np.sqrt(np.diag(cov))
    return {"intercept": float(beta[0]), "slope": float(beta[1]), "se": [float(se[0]), float(se[1])], "wald": wald, "p_value": float(stats.chi2.sf(wald, 2)), "n": len(y), "lag": int(lag),
            "r2": float(1.0 - r @ r / ((y - y.mean()) @ (y - y.mean())))}


def variance_calibration(y, mean, sigma, lag: int = 0) -> dict:
    """Calibration of the forecast variance: regress the squared error ``(y - mean)^2`` on ``sigma^2``; for a calibrated scale the intercept is 0 and the slope 1 (Mincer-Zarnowitz for the second moment)."""
    y, m, s = as_vector(y, "y", min_len=20), as_vector(mean, "mean", min_len=20), as_vector(sigma, "sigma", min_len=20)
    return mincer_zarnowitz((y - m) ** 2, s ** 2, lag)


@checked_counts(non_negative=('lags',), whole=('lags',))
def dynamic_quantile_test(hits, forecast, tau: float, lags: int = 4) -> dict:
    """Engle and Manganelli (2004): the demeaned hit ``h_t - tau`` of a ``tau``-quantile forecast must be unpredictable from a constant, its own ``lags`` lags and the forecast itself. Wald statistic
    ``b' X'X b / (tau (1 - tau))`` ~ chi-square(lags + 2). Detects clustering of violations and a quantile that is wrong in a way the forecast itself predicts."""
    h = as_vector(hits, "hits", min_len=20 + lags)
    f = as_vector(forecast, "forecast", min_len=20 + lags)
    if len(h) != len(f) or not np.isin(h, (0.0, 1.0)).all() or not 0.0 < tau < 1.0:
        raise ValueError("hits (0/1) and forecast must have the same length and tau must be in (0, 1)")
    d = h - tau
    n = len(d) - lags
    X = np.column_stack([np.ones(n)] + [d[lags - j - 1:len(d) - j - 1] for j in range(lags)] + [f[lags:]])
    if _is_constant(f[lags:]):
        X = X[:, :-1]
    b, *_ = np.linalg.lstsq(X, d[lags:], rcond=None)
    stat = float(b @ (X.T @ X) @ b / (tau * (1 - tau)))
    df = X.shape[1]
    return {"statistic": stat, "p_value": float(stats.chi2.sf(stat, df)), "df": df, "lags": lags, "n": n}


def sharpness(lower, upper, sigma=None) -> dict:
    lo, hi = as_vector(lower, "lower"), as_vector(upper, "upper")
    out = {"mean_width": float((hi - lo).mean()), "median_width": float(np.median(hi - lo))}
    if sigma is not None:
        out["mean_sigma"] = float(as_vector(sigma, "sigma").mean())
    return out


def skill_test(loss_a, loss_b, lag: int = 0) -> dict:
    """Diebold-Mariano test (two-sided) of equal expected loss of two forecasters on the same targets, Newey-West variance with ``lag``; positive ``mean_difference`` = A worse. Reuses
    ``validation.forecast_tests.diebold_mariano``. The sequential (anytime-valid) version is in ``distributional.evidence``."""
    a, b = as_vector(loss_a, "loss_a", min_len=10), as_vector(loss_b, "loss_b", min_len=10)
    if len(a) != len(b):
        raise ValueError("the two loss series must have the same length")
    r = _fs.diebold_mariano(a, b, lag=lag, alternative="two-sided")
    return {"mean_difference": r.get("mean_loss_difference", float("nan")), "statistic": r.get("statistic", float("nan")), "p_value": r.get("p_value", float("nan")), "n": len(a), "lag": lag}


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- propriety
def propriety_curve(score: str, truth: str = "normal", sigma_grid=None, n: int = 40000, seed: int = 0, nu: float = 5.0) -> dict:
    """Expected score of the forecast ``N(0, s^2)`` for a grid of ``s`` when the outcome truly comes from ``truth`` (``normal``: N(0, 1); ``student_t``: t with ``nu`` df scaled to unit variance), by Monte Carlo
    with a fixed seed. For a proper rule the expected score is minimised at the true scale (``s* = 1``); the pinball loss of level 0.05 and the interval score are checked through the quantiles of
    ``N(0, s^2)``. Returns the grid, the means with their standard errors and the argmin. ``score``: ``crps``, ``log``, ``pinball05``, ``interval90``, ``squared_error_of_sigma`` (an IMPROPER rule: the
    squared difference between ``s`` and ``|y|``, included to show what a rule that is not proper looks like: its minimiser is not the true scale)."""
    grid = np.linspace(0.4, 2.0, 33) if sigma_grid is None else as_vector(sigma_grid, "sigma_grid", min_len=3)
    rng = np.random.default_rng(seed)
    if truth == "normal":
        y = rng.standard_normal(n)
        true_s = 1.0
    elif truth == "student_t":
        if nu <= 2:
            raise ValueError("nu must exceed 2 for a unit-variance scaling")
        y = rng.standard_t(nu, n) * math.sqrt((nu - 2.0) / nu)
        true_s = 1.0
    else:
        raise ValueError("truth must be normal or student_t")
    means, ses = [], []
    for s in grid:
        if score == "crps":
            v = crps_normal(y, 0.0, s)
        elif score == "log":
            v = log_score_normal(y, 0.0, s)
        elif score == "pinball05":
            v = pinball([0.05], (s * stats.norm.ppf(0.05) * np.ones(len(y)))[:, None], y)[:, 0]
        elif score == "interval90":
            v = interval_score(s * stats.norm.ppf(0.05), s * stats.norm.ppf(0.95), y, 0.10)
        elif score == "squared_error_of_sigma":
            v = (s - np.abs(y)) ** 2
        else:
            raise ValueError("score must be crps, log, pinball05, interval90 or squared_error_of_sigma")
        means.append(float(v.mean()))
        ses.append(float(v.std(ddof=1) / math.sqrt(len(v))))
    best = int(np.argmin(means))
    return {"score": score, "truth": truth, "grid": grid.tolist(), "mean": means, "se": ses, "argmin": float(grid[best]), "true_scale": true_s, "n": n, "seed": seed}


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- a family-agnostic scoreboard
def scoreboard(y, mu, sigma, family: str = "normal", nu: float | None = None, levels=(0.05, 0.25, 0.5, 0.75, 0.95), stride: int = 1, lag: int = 0) -> dict:
    """Every score and calibration diagnostic for a location-scale forecast (``normal`` or ``student_t``): mean CRPS, mean log score, pinball losses and coverage at the central 50% and 90%, the PIT
    diagnostics, the Mincer-Zarnowitz regressions of the mean and the variance and sharpness. ``sigma`` is the SCALE parameter (for the t, not the standard deviation)."""
    y = as_vector(y, "y", min_len=20)
    mu, sigma = _like(mu, y, "mu"), _pos(_like(sigma, y, "sigma"), "sigma")
    if family == "normal":
        crps, logs, pit = crps_normal(y, mu, sigma), log_score_normal(y, mu, sigma), pit_normal(y, mu, sigma)
        ppf, sd = (lambda p: mu + sigma * stats.norm.ppf(p)), sigma
    elif family == "student_t":
        if nu is None or not nu > 2:
            raise ValueError("student_t needs nu above 2")
        crps, logs, pit = crps_student_t(y, mu, sigma, nu), log_score_student_t(y, mu, sigma, nu), pit_student_t(y, mu, sigma, nu)
        ppf, sd = (lambda p: mu + sigma * stats.t.ppf(p, nu)), sigma * math.sqrt(nu / (nu - 2.0))
    else:
        raise ValueError("family must be normal or student_t")
    lv = list(levels)
    q = np.column_stack([ppf(p) for p in lv])
    pb = pinball(lv, q, y)
    out = {"family": family, "n": len(y), "crps": float(crps.mean()), "log_score": float(logs.mean()), "pinball": {f"{t:g}": float(v) for t, v in zip(lv, pb.mean(axis=0))}, "pit": pit_diagnostics(pit, stride=stride),
           "coverage": {f"{c:g}": coverage_report(y, ppf(0.5 - c / 2.0), ppf(0.5 + c / 2.0), c, stride=stride) for c in (0.5, 0.9)}, "sharpness": sharpness(ppf(0.05), ppf(0.95), sd),
           "per_forecast": {"crps": crps, "log_score": logs, "pit": pit}}
    if not _is_constant(mu):
        out["mincer_zarnowitz_mean"] = mincer_zarnowitz(y, mu, lag)
    out["variance_calibration"] = variance_calibration(y, mu, sd, lag) if not _is_constant(np.asarray(sd) * np.ones(len(y))) else {"note": "constant scale: the variance regression is not identified"}
    return out
