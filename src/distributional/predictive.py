"""One interface for a predictive distribution of a scalar outcome, one row per forecast (``m`` rows).

Every model of this package returns a ``Predictive``; the scoring, the conformal wrappers, the ensembles, the tail repair and the portfolio scenario generator all read this one interface, so a method added
later is scored the same way as the others. The families:

``Normal``, ``StudentT`` (location-scale), ``MixtureNormal`` (``K`` components), ``Samples`` (draws; scores by their ensemble forms), ``QuantileSet`` (``K`` quantile levels; no density).

Conventions: ``y`` is a length-``m`` vector of outcomes (one per row); ``cdf`` / ``pit`` return length ``m``; ``quantile(levels)`` returns ``(m, K)``; ``sample(n, seed)`` returns ``(m, n)`` and is reproducible.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats

from . import scoring as sc


class Predictive:
    family = "abstract"

    def __len__(self) -> int:
        raise NotImplementedError

    def mean(self) -> np.ndarray:
        raise NotImplementedError

    def std(self) -> np.ndarray:
        raise NotImplementedError

    def quantile(self, levels) -> np.ndarray:
        raise NotImplementedError

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        raise NotImplementedError

    def cdf(self, y) -> np.ndarray:
        raise NotImplementedError

    def logpdf(self, y) -> np.ndarray:
        raise NotImplementedError(f"a {self.family} forecast has no density: use the CRPS, the pinball loss or the interval score")

    def crps(self, y) -> np.ndarray:
        raise NotImplementedError

    def interval(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        q = self.quantile([0.5 - level / 2.0, 0.5 + level / 2.0])
        return q[:, 0], q[:, 1]

    def pit(self, y) -> np.ndarray:
        return self.cdf(y)

    def subset(self, idx) -> "Predictive":
        raise NotImplementedError

    def scores(self, y) -> dict:
        """Per-forecast CRPS and (where a density exists) log score."""
        out = {"crps": self.crps(y)}
        try:
            out["log_score"] = -self.logpdf(y)
        except NotImplementedError:
            pass
        return out


def _levels(levels) -> np.ndarray:
    lv = sc.as_vector(levels, "levels")
    if np.any(lv <= 0) or np.any(lv >= 1):
        raise ValueError("levels must lie inside (0, 1)")
    return lv


def _col(a, m: int, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        a = np.full(m, float(a))
    if a.shape != (m,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be {m} finite numbers")
    return a


class Normal(Predictive):
    family = "normal"

    def __init__(self, mu, sigma):
        mu = np.atleast_1d(np.asarray(mu, dtype=float))
        self.mu, self.sigma = _col(mu, len(mu), "mu"), _col(sigma, len(mu), "sigma")
        if np.any(self.sigma <= 0):
            raise ValueError("sigma must be positive")

    def __len__(self):
        return len(self.mu)

    def mean(self):
        return self.mu

    def std(self):
        return self.sigma

    def quantile(self, levels):
        return self.mu[:, None] + self.sigma[:, None] * stats.norm.ppf(_levels(levels))[None, :]

    def sample(self, n, seed=0):
        return self.mu[:, None] + self.sigma[:, None] * np.random.default_rng(seed).standard_normal((len(self), n))

    def cdf(self, y):
        return sc.pit_normal(y, self.mu, self.sigma)

    def logpdf(self, y):
        return -sc.log_score_normal(y, self.mu, self.sigma)

    def crps(self, y):
        return sc.crps_normal(y, self.mu, self.sigma)

    def subset(self, idx):
        return Normal(self.mu[idx], self.sigma[idx])


class StudentT(Predictive):
    family = "student_t"

    def __init__(self, mu, scale, nu):
        mu = np.atleast_1d(np.asarray(mu, dtype=float))
        self.mu, self.scale = _col(mu, len(mu), "mu"), _col(scale, len(mu), "scale")
        self.nu = float(nu)
        if np.any(self.scale <= 0) or not self.nu > 2.0:
            raise ValueError("scale must be positive and nu above 2 (finite variance)")

    def __len__(self):
        return len(self.mu)

    def mean(self):
        return self.mu

    def std(self):
        return self.scale * math.sqrt(self.nu / (self.nu - 2.0))

    def quantile(self, levels):
        return self.mu[:, None] + self.scale[:, None] * stats.t.ppf(_levels(levels), self.nu)[None, :]

    def sample(self, n, seed=0):
        return self.mu[:, None] + self.scale[:, None] * np.random.default_rng(seed).standard_t(self.nu, (len(self), n))

    def cdf(self, y):
        return sc.pit_student_t(y, self.mu, self.scale, self.nu)

    def logpdf(self, y):
        return -sc.log_score_student_t(y, self.mu, self.scale, self.nu)

    def crps(self, y):
        return sc.crps_student_t(y, self.mu, self.scale, self.nu)

    def subset(self, idx):
        return StudentT(self.mu[idx], self.scale[idx], self.nu)


class MixtureNormal(Predictive):
    family = "mixture_normal"

    def __init__(self, weights, means, sigmas):
        w, mu, s = (np.asarray(v, dtype=float) for v in (weights, means, sigmas))
        if w.ndim != 2 or w.shape != mu.shape or w.shape != s.shape:
            raise ValueError("weights, means and sigmas must be (m, K) arrays of the same shape")
        if not (np.isfinite(w).all() and np.isfinite(mu).all() and np.isfinite(s).all()) or np.any(w < 0) or np.any(s <= 0) or not np.allclose(w.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("mixture weights must be finite, non-negative and sum to one; scales positive")
        self.w, self.mu, self.s = w / w.sum(axis=1, keepdims=True), mu, s

    def __len__(self):
        return len(self.w)

    def mean(self):
        return (self.w * self.mu).sum(axis=1)

    def std(self):
        return np.sqrt((self.w * (self.s ** 2 + self.mu ** 2)).sum(axis=1) - self.mean() ** 2)

    def cdf(self, y):
        return sc.pit_mixture_normal(y, self.w, self.mu, self.s)

    def logpdf(self, y):
        return -sc.log_score_mixture_normal(y, self.w, self.mu, self.s)

    def crps(self, y):
        return sc.crps_mixture_normal(y, self.w, self.mu, self.s)

    def quantile(self, levels):
        """Quantiles by bisection on the mixture CDF, vectorised over rows AND levels (chunked so the ``rows x components x levels`` array stays small)."""
        lv = _levels(levels)
        L = len(lv)
        lo0 = (self.mu - 12 * self.s).min(axis=1)
        hi0 = (self.mu + 12 * self.s).max(axis=1)
        out = np.empty((len(self), L))
        step = max(1, int(4e6 // max(self.w.shape[1] * L, 1)))
        for a in range(0, len(self), step):
            sl = slice(a, a + step)
            w, mu, s = self.w[sl, :, None], self.mu[sl, :, None], self.s[sl, :, None]
            lo, hi = np.repeat(lo0[sl, None], L, axis=1), np.repeat(hi0[sl, None], L, axis=1)
            for _ in range(70):
                mid = 0.5 * (lo + hi)
                cdf = (w * stats.norm.cdf((mid[:, None, :] - mu) / s)).sum(axis=1)
                below = cdf < lv[None, :]
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            out[sl] = 0.5 * (lo + hi)
        return out

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        m, K = self.w.shape
        u = rng.random((m, n))
        comp = (u[:, :, None] > np.cumsum(self.w, axis=1)[:, None, :]).sum(axis=2).clip(max=K - 1)
        rows = np.arange(m)[:, None]
        return self.mu[rows, comp] + self.s[rows, comp] * rng.standard_normal((m, n))

    def subset(self, idx):
        return MixtureNormal(self.w[idx], self.mu[idx], self.s[idx])


class Samples(Predictive):
    family = "samples"

    def __init__(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
            raise ValueError("samples must be a finite (m, n >= 2) array")
        self.x = x

    def __len__(self):
        return len(self.x)

    def mean(self):
        return self.x.mean(axis=1)

    def std(self):
        return self.x.std(axis=1, ddof=1)

    def quantile(self, levels):
        return np.quantile(self.x, _levels(levels), axis=1).T

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, self.x.shape[1], (len(self), n))
        return np.take_along_axis(self.x, idx, axis=1)

    def cdf(self, y):
        return sc.pit_samples(self.x, y)

    def logpdf(self, y):
        return -sc.log_score_samples(self.x, y)

    def crps(self, y):
        return sc.crps_samples(self.x, y)

    def subset(self, idx):
        return Samples(self.x[idx])


class QuantileSet(Predictive):
    """``K`` quantile levels per forecast and nothing else. The CDF is the piecewise-linear interpolation of the quantiles inside ``[tau_1, tau_K]``; outside it the PIT is set to half the outer level (a
    deterministic mid-point, so the PIT of a quantile forecast is approximate in the tails). No density: a quantile forecast cannot be scored by the log score."""

    family = "quantiles"

    def __init__(self, levels, values):
        lv = _levels(levels)
        v = np.asarray(values, dtype=float)
        if np.any(np.diff(lv) <= 0):
            raise ValueError("levels must be strictly increasing")
        if v.ndim != 2 or v.shape[1] != len(lv) or not np.isfinite(v).all():
            raise ValueError(f"values must be a finite (m, {len(lv)}) array")
        self.levels = lv
        self.crossed = float((np.diff(v, axis=1) < 0).any(axis=1).mean()) if len(v) else 0.0
        self.q = np.sort(v, axis=1)                                         # the rearrangement of Chernozhukov, Fernandez-Val and Galichon (2010); the share that crossed is kept

    def __len__(self):
        return len(self.q)

    def quantile(self, levels):
        lv = _levels(levels)
        if len(self.levels) == 1:
            raise ValueError("one level cannot be interpolated")
        out = np.empty((len(self), len(lv)))
        for i in range(len(self)):
            out[i] = np.interp(lv, self.levels, self.q[i], left=np.nan, right=np.nan)
        if np.isnan(out).any():
            lo, hi = self.levels[0], self.levels[-1]
            # outside the stated levels the quantile is extrapolated linearly from the outer segment (an assumption, flagged by the caller via ``extrapolates``)
            for i in range(len(self)):
                for k, p in enumerate(lv):
                    if p < lo:
                        out[i, k] = self.q[i, 0] - (lo - p) * (self.q[i, 1] - self.q[i, 0]) / (self.levels[1] - lo)
                    elif p > hi:
                        out[i, k] = self.q[i, -1] + (p - hi) * (self.q[i, -1] - self.q[i, -2]) / (hi - self.levels[-2])
        return out

    def extrapolates(self, levels) -> bool:
        lv = _levels(levels)
        return bool(np.any(lv < self.levels[0]) or np.any(lv > self.levels[-1]))

    def mean(self):
        """The mean is NOT identified by a finite set of quantiles; this is the trapezoid mean of the quantile function between the outer levels plus the outer quantile for the tails: an approximation."""
        w = _quantile_weights(self.levels)
        return (self.q * w).sum(axis=1)

    def std(self):
        w = _quantile_weights(self.levels)
        m = self.mean()
        return np.sqrt((((self.q - m[:, None]) ** 2) * w).sum(axis=1))

    def cdf(self, y):
        y = sc.as_vector(y, "y")
        if len(y) != len(self):
            raise ValueError("one outcome per forecast")
        out = np.empty(len(y))
        lo, hi = self.levels[0], self.levels[-1]
        for i in range(len(y)):
            if y[i] <= self.q[i, 0]:
                out[i] = lo / 2.0
            elif y[i] >= self.q[i, -1]:
                out[i] = 1.0 - (1.0 - hi) / 2.0
            else:
                out[i] = float(np.interp(y[i], self.q[i], self.levels))
        return out

    def crps(self, y):
        return sc.crps_quantiles(self.levels, self.q, y)

    def sample(self, n, seed=0):
        """Inverse-CDF draws through the interpolated quantile function (tails linearly extrapolated from the outer segment)."""
        u = np.random.default_rng(seed).uniform(0.001, 0.999, (len(self), n))
        out = np.empty_like(u)
        for i in range(len(self)):
            out[i] = self.quantile_one(i, u[i])
        return out

    def quantile_one(self, i: int, p: np.ndarray) -> np.ndarray:
        lv, q = self.levels, self.q[i]
        r = np.interp(p, lv, q)
        lo_slope = (q[1] - q[0]) / (lv[1] - lv[0]) if len(lv) > 1 else 0.0
        hi_slope = (q[-1] - q[-2]) / (lv[-1] - lv[-2]) if len(lv) > 1 else 0.0
        r = np.where(p < lv[0], q[0] + (p - lv[0]) * lo_slope, r)
        return np.where(p > lv[-1], q[-1] + (p - lv[-1]) * hi_slope, r)

    def subset(self, idx):
        return QuantileSet(self.levels, self.q[idx])


def _quantile_weights(levels: np.ndarray) -> np.ndarray:
    edges = np.concatenate([[0.0], (levels[1:] + levels[:-1]) / 2.0, [1.0]])
    return np.diff(edges)


def fit_t_scale(y_std_resid) -> float:
    """Maximum-likelihood degrees of freedom of a unit-scale Student t for standardised residuals (bounded to [2.1, 200])."""
    r = sc.as_vector(y_std_resid, "residuals", min_len=30)
    res = optimize.minimize_scalar(lambda lnu: -stats.t.logpdf(r, math.exp(lnu)).sum(), bounds=(math.log(2.1), math.log(200.0)), method="bounded")
    return float(math.exp(res.x))


def fit_t_unit_variance(y_std) -> float:
    """Maximum-likelihood degrees of freedom of a Student t whose VARIANCE is one, for data standardised to unit variance (bounded to [2.1, 200]).

    ``fit_t_scale`` fits a unit-SCALE t (variance nu/(nu-2) > 1) to unit-variance data, which reads the extra spread as thinner tails and biases nu upward (t(3) data gave nu about 8.6). A t with unit variance has scale
    ``sqrt((nu - 2) / nu)``, so the density of ``y`` is ``t.pdf(y / scale, nu) / scale``; this maximises that likelihood."""
    r = sc.as_vector(y_std, "standardised values", min_len=30)

    def nll(lnu: float) -> float:
        nu = math.exp(lnu)
        scale = math.sqrt((nu - 2.0) / nu)
        return -(stats.t.logpdf(r / scale, nu).sum() - len(r) * math.log(scale))

    res = optimize.minimize_scalar(nll, bounds=(math.log(2.1), math.log(200.0)), method="bounded")
    return float(math.exp(res.x))


__all__ = ["Predictive", "Normal", "StudentT", "MixtureNormal", "Samples", "QuantileSet", "fit_t_scale", "fit_t_unit_variance"]
