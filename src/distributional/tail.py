"""Tail-aware prediction (S10.0.15): extreme quantiles and expected shortfall of a conditional forecast from extreme value theory.

Method (McNeil and Frey 2000): given a location-scale model with forecasts ``(mu_t, sigma_t)``, form the standardised residuals ``z_t = (y_t - mu_t) / sigma_t`` of PAST forecasts, fit a generalised Pareto
distribution to the exceedances of ``z`` over a high threshold in each tail (peaks over threshold, Pickands-Balkema-de Haan; the maximum-likelihood fit of ``probability.evt.fit_gpd`` is reused), and
set the forecast quantile ``Q_p = mu_t + sigma_t z_p`` with ``z_p`` from the GPD beyond the threshold and from the empirical residual quantile inside. A forecast that is a normal or a t with a fixed shape
cannot express a tail shape different from its own: this one lets the data speak, at the price of the GPD's estimation error (reported through the standard errors and the exceedance count).

``ConditionalEVT.fit`` must be given residuals of forecasts made BEFORE the ones it is applied to (point in time); ``tail_backtest`` scores out-of-sample quantile forecasts by the Kupiec test and the
McNeil-Frey expected-shortfall residual test (among the exceedances the standardised shortfall residuals have mean zero when the ES forecast is right; one-sided t test, which assumes the exceedance
residuals are independent: a screening test, with low power at the 0.1% level). ``tail_ratio`` compares extreme quantiles of two models with a known truth in simulation.

The tail estimate is only as good as the number of exceedances: with ``n`` residuals and tail fraction ``q`` there are ``n q`` of them (reported), and a quantile level below ``1 / n`` is an extrapolation by
the fitted GPD, not an observed frequency (flagged in the payload).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from ..probability import evt
from . import scoring as sc
from .predictive import QuantileSet


class ConditionalEVT:
    def __init__(self, tail_fraction: float = 0.10, min_exceedances: int = 25):
        if not 0.02 <= tail_fraction <= 0.25:
            raise ValueError("tail_fraction must be between 0.02 and 0.25")
        if not (isinstance(min_exceedances, int) and min_exceedances >= 20):
            raise ValueError("min_exceedances must be a whole number of at least 20")
        self.q, self.min_exc = float(tail_fraction), min_exceedances

    def fit(self, z):
        z = sc.as_vector(z, "standardised residuals", min_len=100)
        n_exc = int(len(z) * self.q)
        if n_exc < self.min_exc:
            raise ValueError(f"only {n_exc} exceedances per tail at tail_fraction {self.q:g}: use more residuals or a larger tail fraction (at least {self.min_exc} are needed)")
        self.z_ = np.sort(z)
        self.n_ = len(z)
        self.lower_ = evt.fit_gpd(-z, quantile=1.0 - self.q)                                 # losses are the NEGATIVE residuals: the lower tail of z
        self.upper_ = evt.fit_gpd(z, quantile=1.0 - self.q)
        return self

    def zq(self, levels) -> np.ndarray:
        """Standardised quantiles ``z_p``: GPD in the tails (``p < q`` or ``p > 1 - q``), empirical (linear interpolation) in between."""
        p = np.atleast_1d(np.asarray(levels, dtype=float))
        if np.any(p <= 0) or np.any(p >= 1):
            raise ValueError("levels must lie inside (0, 1)")
        out = np.quantile(self.z_, p)
        lo, hi = p < self.q, p > 1.0 - self.q
        for i in np.flatnonzero(lo):
            out[i] = -self.lower_.quantile(1.0 - p[i])
        for i in np.flatnonzero(hi):
            out[i] = self.upper_.quantile(p[i])
        return out

    def expected_shortfall_z(self, p: float, side: str = "lower") -> float:
        """``E[z | z <= z_p]`` (lower) or ``E[z | z >= z_p]`` (upper) from the fitted GPD; infinite when the fitted shape is at least one (no finite mean)."""
        inside = (0.0 < p < self.q) if side == "lower" else (1.0 - self.q < p < 1.0)
        if side not in ("lower", "upper") or not inside:
            raise ValueError("the expected shortfall is available inside the fitted tail only")
        if side == "lower":
            es = evt.gpd_var_es(self.lower_, 1.0 - p)["es"]
            return -es
        return evt.gpd_var_es(self.upper_, p)["es"]

    def predict(self, mu, sigma, levels) -> QuantileSet:
        mu, sigma = sc.as_vector(mu, "mu"), sc.as_vector(sigma, "sigma")
        if len(mu) != len(sigma) or np.any(sigma <= 0):
            raise ValueError("mu and sigma must have the same length and sigma be positive")
        lv = np.asarray(levels, dtype=float)
        return QuantileSet(lv, mu[:, None] + sigma[:, None] * self.zq(lv)[None, :])

    def diagnostics(self) -> dict:
        f = lambda g: {"xi": float(g.xi), "xi_se": float(g.xi_se), "beta": float(g.beta), "threshold": float(g.threshold), "n_exceedances": int(g.n_exceed)}
        return {"tail_fraction": self.q, "n_residuals": self.n_, "lower": f(self.lower_), "upper": f(self.upper_), "smallest_resolved_level": 1.0 / self.n_,
                "note": "levels below 1/n are extrapolations of the fitted generalised Pareto, not observed frequencies"}


def tail_backtest(y, mu, sigma, zq, levels=(0.05, 0.01, 0.005), es_z=None, side: str = "lower") -> dict:
    """Out-of-sample check of tail quantiles: for each level the exceedance rate with a Wilson interval and the Kupiec test; when ``es_z`` (a dict level -> standardised expected shortfall) is given, the
    McNeil-Frey residual test: among exceedances the mean of ``(y - mu) / sigma - es_z`` is zero if the shortfall is right. ``zq(levels)`` gives the standardised quantiles of the model under test."""
    y, mu, sigma = sc.as_vector(y, "y", min_len=100), sc.as_vector(mu, "mu"), sc.as_vector(sigma, "sigma")
    if len(mu) != len(y) or len(sigma) != len(y) or np.any(sigma <= 0):
        raise ValueError("y, mu and sigma must have the same length; sigma positive")
    z = (y - mu) / sigma
    out = {}
    for p in levels:
        q = float(np.atleast_1d(zq([p] if side == "lower" else [1.0 - p]))[0])
        hits = (z < q) if side == "lower" else (z > q)
        k = sc.kupiec(hits.astype(float), p)
        row = {"expected_rate": p, "rate": k["rate"], "rate_interval": k["rate_interval"], "exceedances": k["hits"], "kupiec_p": k["p_value"], "resolvable": bool(len(y) * p >= 5)}
        if es_z is not None and p in es_z and hits.sum() >= 5 and math.isfinite(es_z[p]):
            r = z[hits] - es_z[p]
            t = r.mean() / (r.std(ddof=1) / math.sqrt(len(r)) + 1e-300)
            row["es_residual_mean"] = float(r.mean())
            row["es_test_p_two_sided"] = float(2 * stats.t.sf(abs(t), len(r) - 1))
        out[f"{p:g}"] = row
    return out


def tail_ratio(true_q, est_q) -> np.ndarray:
    """``estimated / true`` standardised extreme quantile: 1 is exact; below 1 (in absolute value) the model understates the tail."""
    return np.asarray(est_q, dtype=float) / np.asarray(true_q, dtype=float)
