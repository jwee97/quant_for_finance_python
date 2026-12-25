"""Multivariate distribution forecasting (S10.0.08): the joint law of the next period's return vector.

Forecasters (all estimated from a trailing window of returns known at the origin, so a forecast at ``t`` uses rows ``< t`` only):

``gaussian``     ``N(mean, Sigma)``
``student_t``    multivariate Student t with scatter ``Sigma`` and ``nu`` degrees of freedom, fitted by the EM algorithm for the multivariate t (Liu and Rubin 1995; ``nu`` by a one-dimensional
                 profile-likelihood search), the density of ``t_nu(mean, Sigma)`` being ``Gamma((nu + d)/2) / (Gamma(nu/2) (nu pi)^{d/2} |Sigma|^{1/2}) (1 + m^2 / nu)^{-(nu + d)/2}`` with
                 ``m^2`` the squared Mahalanobis distance.
Covariance estimators: ``sample``, ``ledoit_wolf`` (Ledoit and Wolf 2004, scikit-learn), ``ewma`` (RiskMetrics weights ``lambda^k``, default 0.94). The covariance of the t is the scatter times
``nu / (nu - 2)``, which the sampler and the log score account for.

Scores: the log score (closed-form densities), the energy score and the variogram score of sample forecasts (``scoring``). The energy score is dominated by the margins and barely sees a wrong dependence
(Pinson and Tastu 2013); the variogram score is added for that reason. ``mahalanobis_pit`` is a calibration check of the whole vector: ``m^2 ~ chi2(d)`` under the Gaussian and ``m^2 / d ~ F(d, nu)`` under the t.

Assumption stated, not hidden: the forecast of the ``h``-day return vector scales the one-day mean and covariance by ``h`` and treats days as independent: there is no multivariate volatility dynamics
here beyond the choice of window / EWMA decay. ``walk_forward`` scores one-day-ahead forecasts (``horizon = 1``) unless told otherwise.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
from scipy import optimize, special, stats

from . import scoring as sc

MAX_DIM = 40


def _returns(R, min_rows: int = 30) -> np.ndarray:
    R = np.asarray(R)
    if R.dtype == bool or R.dtype.kind not in "iuf":
        raise ValueError("returns must be numbers")
    R = R.astype(float)
    if R.ndim != 2 or R.shape[0] < min_rows or not 2 <= R.shape[1] <= MAX_DIM or not np.isfinite(R).all():
        raise ValueError(f"returns must be a finite (rows >= {min_rows}, columns 2..{MAX_DIM}) array")
    return R


def ewma_covariance(R: np.ndarray, lam: float = 0.94) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and covariance with weights ``lam^k`` on the observation ``k`` periods ago (the most recent row has weight 1)."""
    if not 0.5 < lam < 1.0:
        raise ValueError("lam must be between 0.5 and 1")
    n = len(R)
    w = lam ** np.arange(n)[::-1]
    w = w / w.sum()
    m = w @ R
    X = R - m
    return m, (X * w[:, None]).T @ X / (1.0 - (w ** 2).sum())


def estimate_cov(R: np.ndarray, method: str, lam: float = 0.94) -> tuple[np.ndarray, np.ndarray]:
    if method == "sample":
        return R.mean(axis=0), np.cov(R, rowvar=False)
    if method == "ledoit_wolf":
        from sklearn.covariance import LedoitWolf

        lw = LedoitWolf().fit(R)
        return R.mean(axis=0), lw.covariance_
    if method == "ewma":
        return ewma_covariance(R, lam)
    raise ValueError("cov must be sample, ledoit_wolf or ewma")


def mvt_logpdf(Y: np.ndarray, mean: np.ndarray, scatter: np.ndarray, nu: float) -> np.ndarray:
    d = len(mean)
    L = np.linalg.cholesky(scatter)
    z = np.linalg.solve(L, (Y - mean).T)
    m2 = (z ** 2).sum(axis=0)
    logdet = 2.0 * np.log(np.diag(L)).sum()
    return special.gammaln((nu + d) / 2) - special.gammaln(nu / 2) - 0.5 * d * math.log(nu * math.pi) - 0.5 * logdet - 0.5 * (nu + d) * np.log1p(m2 / nu)


def mvn_logpdf(Y: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = len(mean)
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (Y - mean).T)
    return -0.5 * d * math.log(2 * math.pi) - np.log(np.diag(L)).sum() - 0.5 * (z ** 2).sum(axis=0)


@checked_counts(positive=('n_iter',), whole=('n_iter',))
def fit_mvt(R: np.ndarray, n_iter: int = 200, tol: float = 1e-8) -> dict:
    """EM for the multivariate t: for fixed ``nu`` the weights are ``w_i = (nu + d) / (nu + m_i^2)``, the location the weighted mean, the scatter the weighted outer products (divided by ``n``);
    ``nu`` maximises the profile log likelihood on ``[2.1, 100]``. Returns ``mean``, ``scatter``, ``nu`` and the log likelihood."""
    R = _returns(R, 20)
    n, d = R.shape
    mean, scatter = R.mean(axis=0), np.cov(R, rowvar=False)

    def em(nu, mean, scatter, iters):
        for _ in range(iters):
            L = np.linalg.cholesky(scatter)
            z = np.linalg.solve(L, (R - mean).T)
            w = (nu + d) / (nu + (z ** 2).sum(axis=0))
            mean_new = (w[:, None] * R).sum(axis=0) / w.sum()
            X = R - mean_new
            scatter_new = (w[:, None] * X).T @ X / n
            done = np.abs(scatter_new - scatter).max() < tol * max(1.0, np.abs(scatter).max())
            mean, scatter = mean_new, scatter_new
            if done:
                break
        return mean, scatter

    state = {"mean": mean, "scatter": scatter}

    def negll(lnu):
        nu = math.exp(lnu)
        m, s = em(nu, state["mean"], state["scatter"], 30)
        state["mean"], state["scatter"] = m, s
        return -float(mvt_logpdf(R, m, s, nu).sum())

    res = optimize.minimize_scalar(negll, bounds=(math.log(2.1), math.log(100.0)), method="bounded", options={"xatol": 1e-3})
    nu = math.exp(res.x)
    mean, scatter = em(nu, state["mean"], state["scatter"], n_iter)
    return {"mean": mean, "scatter": scatter, "nu": float(nu), "loglik": float(mvt_logpdf(R, mean, scatter, nu).sum())}


class MultivariateForecast:
    """A fitted multivariate predictive distribution for the ``horizon``-period return vector."""

    def __init__(self, family: str, mean, cov, nu: float | None = None, horizon: int = 1):
        self.family, self.horizon, self.nu = family, int(horizon), nu
        self.mean = np.asarray(mean, dtype=float) * horizon
        c = np.asarray(cov, dtype=float) * horizon                                       # covariance of the Gaussian, or scatter x nu / (nu - 2) for the t: ``cov`` is the SCATTER for the t
        self.cov = (c + c.T) / 2.0
        try:
            ev = np.linalg.eigvalsh(self.cov)
            if ev[0] <= 1e-10 * ev[-1]:
                raise np.linalg.LinAlgError("ill-conditioned")
            np.linalg.cholesky(self.cov)
        except np.linalg.LinAlgError:
            raise ValueError("the covariance estimate is not positive definite to working precision (too few rows for the dimension, or an exactly dependent series?): use ledoit_wolf or a longer window") from None

    @property
    def dim(self) -> int:
        return len(self.mean)

    def covariance(self) -> np.ndarray:
        return self.cov if self.family == "gaussian" else self.cov * self.nu / (self.nu - 2.0)

    def logpdf(self, Y) -> np.ndarray:
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return mvn_logpdf(Y, self.mean, self.cov) if self.family == "gaussian" else mvt_logpdf(Y, self.mean, self.cov, self.nu)

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(self.cov)
        z = rng.standard_normal((n, self.dim)) @ L.T
        if self.family == "gaussian":
            return self.mean + z
        g = rng.chisquare(self.nu, n) / self.nu
        return self.mean + z / np.sqrt(g)[:, None]

    def mahalanobis_pit(self, Y) -> np.ndarray:
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        L = np.linalg.cholesky(self.cov)
        m2 = (np.linalg.solve(L, (Y - self.mean).T) ** 2).sum(axis=0)
        return stats.chi2.cdf(m2, self.dim) if self.family == "gaussian" else stats.f.cdf(m2 / self.dim, self.dim, self.nu)


def fit_forecast(R, family: str = "gaussian", cov: str = "sample", horizon: int = 1, lam: float = 0.94, zero_mean: bool = False) -> MultivariateForecast:
    """Estimate on the rows of ``R`` (oldest first) and return the forecast of the next ``horizon``-period vector. ``zero_mean`` forces the mean to zero (usually better for daily returns)."""
    R = _returns(R)
    if family not in ("gaussian", "student_t") or not (isinstance(horizon, int) and 1 <= horizon <= 252):
        raise ValueError("family must be gaussian or student_t; horizon a whole number from 1 to 252")
    if family == "gaussian":
        m, S = estimate_cov(R, cov, lam)
        return MultivariateForecast("gaussian", np.zeros_like(m) if zero_mean else m, S, None, horizon)
    if cov == "sample":
        f = fit_mvt(R)
        return MultivariateForecast("student_t", np.zeros(R.shape[1]) if zero_mean else f["mean"], f["scatter"], f["nu"], horizon)
    # a shrunk / weighted covariance with the tail index of the sample t: the Gaussian-scale covariance is divided by nu / (nu - 2) to give a scatter
    f = fit_mvt(R)
    m, S = estimate_cov(R, cov, lam)
    return MultivariateForecast("student_t", np.zeros_like(m) if zero_mean else m, S * (f["nu"] - 2.0) / f["nu"], f["nu"], horizon)


@checked_counts(non_negative=('window',), whole=('window',))
def walk_forward(R, window: int = 120, models=None, n_draws: int = 200, seed: int = 0, zero_mean: bool = True, max_origins: int = 600, p: float = 0.5) -> dict:
    """One-step-ahead walk-forward: at origin ``t`` each model is estimated on ``R[t - window:t]`` and scored on the realised row ``R[t]``. ``models``: list of ``(name, family, cov)``; default compares
    Gaussian with sample / Ledoit-Wolf / EWMA and the t with Ledoit-Wolf. Returns mean log score, energy score, variogram score and Mahalanobis-PIT KS p-values (lower scores are better)."""
    R = _returns(R, window + 20)
    models = models or [("gaussian_sample", "gaussian", "sample"), ("gaussian_lw", "gaussian", "ledoit_wolf"), ("gaussian_ewma", "gaussian", "ewma"), ("student_t_lw", "student_t", "ledoit_wolf")]
    for _, fam, cv in models:
        if fam not in ("gaussian", "student_t") or cv not in ("sample", "ledoit_wolf", "ewma"):
            raise ValueError("models are (name, gaussian|student_t, sample|ledoit_wolf|ewma)")
    origins = np.arange(window, len(R))
    if len(origins) > max_origins:
        origins = origins[-max_origins:]
    acc = {nm: {"log": [], "energy": [], "variogram": [], "pit": []} for nm, _, _ in models}
    skipped = {nm: 0 for nm, _, _ in models}
    for t in origins:
        y = R[t]
        for nm, fam, cv in models:
            try:
                f = fit_forecast(R[t - window:t], fam, cv, zero_mean=zero_mean)
            except ValueError:
                skipped[nm] += 1
                continue
            draws = f.sample(n_draws, seed + int(t))
            acc[nm]["log"].append(-float(f.logpdf(y)[0]))
            acc[nm]["energy"].append(float(sc.energy_score(draws[None], y[None])[0]))
            acc[nm]["variogram"].append(float(sc.variogram_score(draws[None], y[None], p=p)[0]))
            acc[nm]["pit"].append(float(f.mahalanobis_pit(y)[0]))
    out = {"window": window, "n_origins": int(len(origins)), "dimension": R.shape[1], "models": {}, "skipped": skipped}
    for nm, v in acc.items():
        if not v["log"]:
            out["models"][nm] = {"note": "no origin could be scored"}
            continue
        pit = np.array(v["pit"])
        out["models"][nm] = {"log_score": float(np.mean(v["log"])), "energy_score": float(np.mean(v["energy"])), "variogram_score": float(np.mean(v["variogram"])), "n": len(v["log"]),
                             "mahalanobis_pit_ks_p": float(stats.kstest(pit, "uniform").pvalue), "per_origin_log_score": v["log"]}
    out["note"] = "log score needs a density; energy and variogram scores are of 200 draws per forecast (fair form)"
    return out
