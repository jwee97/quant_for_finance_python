"""Task-specific baselines of the time-series forecasting ladder (P29.1.02): drift/mean, AR(p) selected by BIC, ridge AR. All Gaussian, all causal (fit sees only the visible history).

``drift``     constant mean and standard deviation of the last ``days`` daily returns (the "historical mean" baseline; the random walk of ``forecast.baselines`` has mean zero).
``ar_bic``    AR(p) on daily returns fitted by OLS, p in 0..``max_p`` chosen by BIC; Gaussian residuals; iterated forecast with the exact cumulative-variance from psi weights.
``ridge_ar``  ridge-penalised AR(``lags``) on daily returns (penalty fixed, declared tuning budget 0).
Seasonal naive is NOT applicable to daily returns (no seasonal period the platform claims) and is not provided; the omission is stated in the protocol result.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np

from .base import Forecast, ForecastError, Forecaster, History


def _ar_design(r: np.ndarray, p: int):
    n = len(r)
    X = np.column_stack([np.ones(n - p)] + [r[p - j - 1: n - j - 1] for j in range(p)]) if p else np.ones((n, 1))
    return X, r[p:]


def _simulate_ar(const, phi, sigma, r_hist, steps, n, rng):
    p = len(phi)
    out = np.empty((n, steps))
    last = np.tile(r_hist[-p:][::-1], (n, 1)) if p else np.empty((n, 0))
    for s in range(steps):
        y = const + (last @ phi if p else 0.0) + sigma * rng.standard_normal(n)
        out[:, s] = y
        if p:
            last = np.column_stack([y, last[:, :-1]])
    return np.cumsum(out, axis=1)


class DriftMean(Forecaster):
    name = "drift"
    short = "Drift (mean)"
    label = "Constant mean and volatility of the last year"
    family = "baseline"
    text = "The historical mean return carried forward with the last year's volatility."
    assumes = "The recent average return persists."
    fails = "The mean of daily returns is estimated with huge error."
    min_history = 260
    mean_signal = True

    @checked_counts(positive=('days',), whole=('days',))
    def __init__(self, days: int = 252):
        self.days = int(days)

    def fit(self, h, horizons):
        x = h.r[-self.days:]
        if len(x) < 100:
            raise ForecastError("too few days")
        return {"mu": float(x.mean()), "sd": float(x.std(ddof=1))}

    def predict(self, state, h, horizons, n, rng):
        steps = max(horizons)
        return Forecast(np.cumsum(state["mu"] + state["sd"] * rng.standard_normal((n, steps)), axis=1), dict(state))


class ARBic(Forecaster):
    name = "ar_bic"
    short = "AR(p) by BIC"
    label = "AR(p) on returns, p by BIC"
    family = "baseline"
    text = "A linear autoregression of daily returns with the order chosen by BIC (the classical time-series baseline)."
    assumes = "Daily returns have short linear memory."
    fails = "Almost none exists; BIC usually picks p=0."
    min_history = 400
    mean_signal = True

    @checked_counts(positive=('max_p',), whole=('max_p',))
    def __init__(self, max_p: int = 5):
        self.max_p = int(max_p)

    def fit(self, h, horizons):
        r = h.r
        best = None
        n_eff = len(r) - self.max_p
        for p in range(self.max_p + 1):
            X, y = _ar_design(r[self.max_p - p:], p)                       # every order is fitted on the SAME effective sample for a fair BIC
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            rss = float(np.sum((y - X @ beta) ** 2))
            bic = len(y) * np.log(rss / len(y)) + (p + 1) * np.log(len(y))
            if best is None or bic < best[0]:
                best = (bic, p, beta, np.sqrt(rss / (len(y) - p - 1)))
        return {"p": best[1], "const": float(best[2][0]), "phi": best[2][1:], "sigma": float(best[3])}

    @checked_counts(positive=('n',), whole=('n',))
    def predict(self, state, h, horizons, n, rng):
        return Forecast(_simulate_ar(state["const"], state["phi"], state["sigma"], h.r, max(horizons), n, rng), {"p": state["p"]})


class RidgeAR(Forecaster):
    name = "ridge_ar"
    short = "Ridge AR"
    label = "Ridge-penalised AR on returns"
    family = "baseline"
    text = "Ridge regression of the next return on the last returns, fixed penalty."
    assumes = "A shrunk linear predictor is the right complexity."
    fails = "Same as any linear predictor of daily returns."
    min_history = 400
    mean_signal = True

    @checked_counts(positive=('lags',), whole=('lags',))
    def __init__(self, lags: int = 5, penalty: float = 1.0):
        self.lags, self.penalty = int(lags), float(penalty)

    def fit(self, h, horizons):
        r = h.r
        X, y = _ar_design(r, self.lags)
        s = r.std()
        A = X[:, 1:] / s
        A = np.column_stack([np.ones(len(A)), A])
        P = self.penalty * len(y) * np.eye(A.shape[1])
        P[0, 0] = 0.0
        beta = np.linalg.solve(A.T @ A + P, A.T @ y)
        res = y - A @ beta
        return {"const": float(beta[0]), "phi": beta[1:] / s, "sigma": float(res.std(ddof=1))}

    @checked_counts(positive=('n',), whole=('n',))
    def predict(self, state, h, horizons, n, rng):
        return Forecast(_simulate_ar(state["const"], state["phi"], state["sigma"], h.r, max(horizons), n, rng))


TS_BASELINES = {"drift": DriftMean, "ar_bic": ARBic, "ridge_ar": RidgeAR}
