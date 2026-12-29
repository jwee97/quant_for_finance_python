"""ARIMA / ARMA route of the Forecast Lab (PHASE II Wave 4: P29.2.02), mixed into ``TsResearchApi``.

``POST /api/tsresearch/arima``  ``{dgp, n, phi, theta, p, d, q, trend, steps, alpha, lags, missing, seed}``: exact Gaussian maximum-likelihood ARIMA(p, d, q) (Kalman filter in state-space form) on a SIMULATED
series, with parameters, information criteria, the exact filter log-likelihood, residual Ljung-Box, and forecasts with intervals.

Seasonal terms are NOT supported by ``fit_arima`` and are not offered. Missing data, as implemented: leading and trailing missing values are trimmed (``missing: "edges"`` injects some to show it); a
missing value INSIDE the sample is refused (``missing: "interior"`` injects one, so the reply is the refusal): the fit API does not marginalise interior gaps. Every reply says ``source: simulated``, is
exploratory and never promotion eligible; nothing here is a statement about real markets. Strict body (unknown keys refused, duplicate JSON keys refused by the server).
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from ..econometrics.arima import fit_arima
from .api import ApiError
from .payload import clean
from .tsresearch_multi import EVIDENCE, STATUS
from .typed import choice, num, only, whole

ARIMA_DGPS = ("arma", "integrated", "white_noise")
TRUTH_TEXT = {"arma": "stationary ARMA(1,1): y_t = phi y_(t-1) + e_t + theta e_(t-1), unit-variance Gaussian shocks (phi = 0 gives an MA(1), theta = 0 an AR(1))",
              "integrated": "an integrated process: the cumulative sum of the ARMA(1,1) above (ARIMA(1,1,1) with the stated phi and theta)",
              "white_noise": "independent Gaussian noise with unit variance"}


@checked_counts(positive=('n',), whole=('n',))
def simulate_arma(dgp: str, n: int, phi: float, theta: float, seed: int) -> tuple[pd.Series, dict]:
    rng = np.random.default_rng(seed)
    burn = 200
    e = rng.standard_normal(n + burn)
    if dgp == "white_noise":
        y = e[burn:]
        truth = {"dgp": TRUTH_TEXT[dgp], "phi": 0.0, "theta": 0.0, "sigma2": 1.0, "d": 0}
    else:
        y = np.zeros(n + burn)
        for t in range(1, n + burn):
            y[t] = phi * y[t - 1] + e[t] + theta * e[t - 1]
        y = y[burn:]
        d = 0
        if dgp == "integrated":
            y, d = np.cumsum(y), 1
        truth = {"dgp": TRUTH_TEXT[dgp], "phi": phi, "theta": theta, "sigma2": 1.0, "d": d}
    return pd.Series(y, index=pd.bdate_range("2005-01-03", periods=n), name="y"), truth


class ArimaRoutes:
    def arima_post_routes(self) -> dict:
        return {"/api/tsresearch/arima": self.arima}

    def arima(self, body: dict) -> dict:
        only(body, {"dgp", "n", "phi", "theta", "p", "d", "q", "trend", "steps", "alpha", "lags", "missing", "seed"}, "/api/tsresearch/arima")
        dgp = choice(body, "dgp", ARIMA_DGPS, "arma")
        n = whole(body, "n", 400, 100, 1500)
        phi = num(body, "phi", 0.6, -0.9, 0.9)
        theta = num(body, "theta", 0.3, -0.9, 0.9)
        p, d, q = whole(body, "p", 1, 0, 3), whole(body, "d", 0, 0, 2), whole(body, "q", 1, 0, 3)
        trend = choice(body, "trend", ("c", "n"), "c")
        steps = whole(body, "steps", 10, 1, 60)
        alpha = num(body, "alpha", 0.05, 0.01, 0.5)
        lags = whole(body, "lags", 10, 1, 40)
        missing = choice(body, "missing", ("none", "edges", "interior"), "none")
        seed = whole(body, "seed", 0, 0, 2 ** 31 - 1)
        y, truth = simulate_arma(dgp, n, phi, theta, seed)
        if missing == "edges":
            y.iloc[:5] = np.nan
            y.iloc[-3:] = np.nan
        elif missing == "interior":
            y.iloc[n // 2] = np.nan
        try:
            res = fit_arima(y, (p, d, q), trend)
            fc = res.forecast(steps, alpha)
            lb = res.ljung_box(lags)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ApiError(str(exc)) from None
        summ = res.summary()
        out = {"order": [p, d, q], "trend": trend, "nobs": res.nobs, "n_series": n, "n_trimmed_missing": int(n - len(res._y)), "missing": missing,
               "params": [{"name": str(k), "value": float(v)} for k, v in summ.items()], "mean": res.mean, "ar": res.ar, "ma": res.ma, "sigma2": res.sigma2, "loglik": res.loglik, "aic": res.aic, "bic": res.bic,
               "loglik_method": "exact Gaussian likelihood by the Kalman filter on the Harvey state-space form (not a conditional or least-squares approximation)",
               "ljung_box": {"lags": lags, "model_df": len(res.ar) + len(res.ma), "statistic": lb["statistic"], "pvalue": lb["pvalue"]},
               "alpha": alpha, "steps": steps, "forecast": [{"step": int(i), "mean": float(fc.loc[i, "mean"]), "lower": float(fc.loc[i, "lower"]), "upper": float(fc.loc[i, "upper"]), "se": float(fc.loc[i, "se"])} for i in fc.index],
               "last_observed": float(res._y.iloc[-1]), "seasonal": "not supported by fit_arima (no seasonal terms are offered)",
               "missing_data_rule": "leading and trailing missing values are trimmed; a missing value inside the sample is refused",
               "warnings": ([] if (p, q) == (1, 1) and d == truth["d"] or dgp == "white_noise" else ["the fitted order differs from the generating process: the estimates are of a misspecified model"])}
        return clean({**out, "truth": truth, "seed": seed, "status": STATUS, "source": "simulated", "evidence_class": EVIDENCE})
