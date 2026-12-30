"""State-space / Kalman routes of the Forecast Lab (PHASE II Wave 4x: the api/ui part of P29.2.02; the general model-class exposure row P29.2.01 is NOT claimed), mixed into ``TsResearchApi``.

``POST /api/tsresearch/statespace``  ``{model, n, shift, steps, q, missing, seed}`` with ``model`` one of ``local_level``, ``local_linear_trend``, ``time_varying_regression``, ``kalman_hedge_ratio``.
The model is fitted to a SIMULATED series whose generating process is returned (``truth``), so the filtered state can be checked against the truth.

* ``local_level`` / ``local_linear_trend``: maximum likelihood of the variances; ``shift`` adds ``shift * sd(y)`` to the series (the fit is invariant: levels move by the shift, the
  variances, ``q`` and the log-likelihood do not); ``steps`` forecasts. FILTERED states use data up to ``t`` given the fitted variances (the variances are estimated on the WHOLE sample);
  SMOOTHED states use all data and are for description only.
* ``time_varying_regression`` / ``kalman_hedge_ratio``: ``y_t = alpha_t + beta_t x_t + e_t`` with random-walk coefficients. ``q`` (optional) fixes the signal-to-noise ratio; with ``q`` fixed the
  filtered coefficients depend on data up to ``t`` only (``causal_given_q``); with ``q`` null ``q`` is estimated on the whole sample (a hyper-parameter leak, reported as ``causal: false``).

Every reply says ``source: simulated``, is exploratory, never promotion eligible, carries causal flags, and is not a statement about real markets. Strict body (unknown keys refused;
duplicate JSON keys refused by the server); interior missing values are marginalised by the filter (``missing: interior``), edge ones trimmed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..econometrics import statespace as ss
from .api import ApiError
from .payload import clean
from .tsresearch_multi import EVIDENCE, STATUS
from .typed import boolean, choice, num, only, whole

SS_MODELS = ("local_level", "local_linear_trend", "time_varying_regression", "kalman_hedge_ratio")
SS_PROCESS = {"local_level": "level random walk (innovation sd 0.3) observed with noise (sd 1.0)",
              "local_linear_trend": "level and slope random walks (innovation sd 0.3 and 0.02) observed with noise (sd 1.0)",
              "time_varying_regression": "y_t = 0.5 + beta_t x_t + e_t, beta a random walk (innovation sd 0.02) starting at 1.5, x an AR(1) (0.7) series, noise sd 0.5",
              "kalman_hedge_ratio": "pair: y_t = 2 + beta_t x_t + e_t, beta a random walk (innovation sd 0.01) starting at 1.5, x a random walk plus 40, noise sd 1.0"}
PRIOR_NOTE = {"local_level_causal": "prior mean is the FIRST observation and the prior variance is ten million times the observation variance: no whole-sample moment, so given the fitted variances the filtered path at t depends on data up to t only",
              "local_level_default": "prior mean and scale are the WHOLE-sample mean and sd (the filter runs on the centred series): the filtered level at early dates depends at a weight of about one in ten million on later data, so the filtered path is NOT strictly causal",
              "regression": "causal_init with q fixed: a fixed diffuse prior of one million in units of the observation variance, no whole-sample moments; with q estimated the prior uses whole-sample variances"}
CAUSAL_NOTE = {"filtered": "uses data up to t given the fitted parameters", "smoothed": "uses all data: description only, never a trading signal",
               "parameters": "variances (and q when not fixed) are estimated by maximum likelihood on the WHOLE sample: a hyper-parameter leak; refit on the prefix (refit_on_prefix) for a point-in-time series"}
TAIL = 12
ML_BUDGET = {"local_level": 1200, "local_linear_trend": 600, "time_varying_regression": 600, "kalman_hedge_ratio": 600}          # observations allowed when the variances / q are estimated by ML (compute budget; "fixed" = q supplied: n up to the route cap)


def _simulate(model: str, n: int, seed: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    if model == "local_level":
        lvl = np.cumsum(rng.normal(0, 0.3, n))
        return pd.DataFrame({"y": lvl + rng.normal(0, 1.0, n)}, index=idx), {"level": lvl}
    if model == "local_linear_trend":
        slope = np.cumsum(rng.normal(0, 0.02, n))
        lvl = np.cumsum(slope + rng.normal(0, 0.3, n))
        return pd.DataFrame({"y": lvl + rng.normal(0, 1.0, n)}, index=idx), {"level": lvl, "slope": slope}
    if model == "time_varying_regression":
        x = np.zeros(n)
        e = rng.normal(0, 1, n)
        for t in range(1, n):
            x[t] = 0.7 * x[t - 1] + e[t]
        beta = 1.5 + np.cumsum(rng.normal(0, 0.02, n))
        return pd.DataFrame({"y": 0.5 + beta * x + rng.normal(0, 0.5, n), "x": x}, index=idx), {"beta": beta}
    x = np.cumsum(rng.normal(0, 1, n)) + 40
    beta = 1.5 + np.cumsum(rng.normal(0, 0.01, n))
    return pd.DataFrame({"y": 2.0 + beta * x + rng.normal(0, 1.0, n), "x": x}, index=idx), {"beta": beta}


def _tail(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    t = df.iloc[-TAIL:]
    return [{"date": str(i.date()), **{c: float(t.loc[i, c]) for c in cols}} for i in t.index]


def _rmse(est: pd.Series, truth: np.ndarray, index: pd.Index, full_index: pd.Index) -> float:
    tr = pd.Series(truth, index=full_index).reindex(index).to_numpy()
    e = est.to_numpy() - tr
    return float(np.sqrt(np.mean(e[np.isfinite(e)] ** 2)))


class StateSpaceRoutes:
    def statespace_post_routes(self) -> dict:
        return {"/api/tsresearch/statespace": self.statespace}

    def statespace(self, body: dict) -> dict:
        only(body, {"model", "n", "shift", "steps", "q", "causal", "missing", "seed"}, "/api/tsresearch/statespace")
        model = choice(body, "model", SS_MODELS, "local_level")
        n = whole(body, "n", 300, 60, 1200)
        shift = num(body, "shift", 0.0, 0.0, 1e5)
        steps = whole(body, "steps", 5, 1, 30)
        q = num(body, "q", 0.02, 1e-4, 1.0) if "q" in body else None                          # an explicit null / non-number is refused: a request for a fixed q never silently becomes a whole-sample estimate
        causal = boolean(body, "causal", True)
        missing = choice(body, "missing", ("none", "edges", "interior"), "none")
        seed = whole(body, "seed", 0, 0, 2 ** 31 - 1)
        if "causal" in body and model not in ("local_level", "local_linear_trend"):
            raise ApiError("causal is a setting of local_level and local_linear_trend only (the regression and hedge-ratio models are causal exactly when q is supplied)")
        if q is not None and model in ("local_level", "local_linear_trend"):
            raise ApiError("q is a setting of time_varying_regression and kalman_hedge_ratio only; the local level / trend models estimate their variances by maximum likelihood")
        budget = ML_BUDGET.get(model if q is None or model in ("local_level", "local_linear_trend") else "fixed", None)
        if budget is not None and n > budget:
            raise ApiError(f"n = {n} exceeds the compute budget of this configuration ({model}{' with q estimated' if q is None and model not in ('local_level', 'local_linear_trend') else ''}: at most {budget} observations, a maximum-likelihood fit of the variances runs the filter hundreds of times); fix q or reduce n")
        df, tr = _simulate(model, n, seed)
        truth = {"process": SS_PROCESS[model], "seed": seed, **({"slope_sd": 0.02} if model == "local_linear_trend" else {})}
        if missing == "edges":
            df.iloc[:4, 0] = np.nan
            df.iloc[-3:, 0] = np.nan
        elif missing == "interior":
            df.iloc[[n // 3, n // 3 + 1, n // 2], 0] = np.nan
        out: dict = {"model": model, "n_series": n, "missing": missing, "causal": {"flags": CAUSAL_NOTE, "prior": PRIOR_NOTE}}
        try:
            if model in ("local_level", "local_linear_trend"):
                y = df["y"]
                sd = float(y.dropna().std())
                z = y + shift * sd
                r = (ss.local_level if model == "local_level" else ss.local_linear_trend)(z, causal=causal)
                cols = list(r.filtered.columns)
                est = {c: r.filtered[c] - (shift * sd if c == "level" else 0.0) for c in cols}
                sme = {c: r.smoothed[c] - (shift * sd if c == "level" else 0.0) for c in cols}
                fc = r.forecast(steps)
                out.update({"params": {k: float(v) for k, v in r.params.items()}, "signal_to_noise": {k: float(v) for k, v in r.signal_to_noise.items()}, "loglik": float(r.loglik),
                            "shift_in_sd": shift, "shift_note": "the series is shifted by shift * sd(y) before fitting; the reported levels are un-shifted. Invariant up to float64 rounding of y - prior mean: the innovations, their variances and the log-likelihood as functions of the parameters, and the filtered/smoothed levels (they move by the shift). The FITTED variances and q agree to the optimiser tolerance only (flat likelihood ridge), not exactly",
                            "filtered_tail": _tail(pd.DataFrame(est), cols), "smoothed_tail": _tail(pd.DataFrame(sme), cols),
                            "forecast": [{"step": i + 1, "mean": float(m) - shift * sd} for i, m in enumerate(np.atleast_1d(fc))],
                            "forecast_note": "forecast means are of the un-shifted series (the fitted shift is subtracted); the forecast is a pure extrapolation of the filtered state, with no interval offered",
                            "n_used": int(len(r.index)),
                            "rmse_filtered_level_vs_truth": _rmse(est["level"], tr["level"], r.index, df.index), "rmse_smoothed_level_vs_truth": _rmse(sme["level"], tr["level"], r.index, df.index)})
                if "slope" in tr:
                    out["rmse_filtered_slope_vs_truth"] = _rmse(est["slope"], tr["slope"], r.index, df.index)
                out["causal"].update({"filtered": bool(causal), "smoothed": False, "parameters_estimated_on_full_sample": True, "prior_causal": bool(causal), "prior_used": PRIOR_NOTE["local_level_causal" if causal else "local_level_default"]})
                out["causal_prior_requested"] = bool(causal)
            elif model == "time_varying_regression":
                r = ss.time_varying_regression(df["y"], df[["x"]], q=q, fit_q=q is None, causal_init=q is not None)
                f, s = r["filtered"], r["smoothed"]
                out.update({"q": float(r["q"]), "sigma2": float(r["sigma2"]), "loglik": float(r["loglik"]), "q_fixed": q is not None, "causal_init": bool(r["causal_init"]),
                            "filtered_tail": _tail(f, list(f.columns)), "smoothed_tail": _tail(s, list(s.columns)),
                            "rmse_filtered_beta_vs_truth": _rmse(f["x"], tr["beta"], f.index, df.index), "rmse_smoothed_beta_vs_truth": _rmse(s["x"], tr["beta"], s.index, df.index)})
                out["causal"].update({"filtered": q is not None, "smoothed": False, "parameters_estimated_on_full_sample": q is None,
                                      "note": "filtered coefficients are exactly causal only with q fixed (causal_init); with q estimated the hyper-parameters use the whole sample"})
            else:
                h = ss.kalman_hedge_ratio(df["y"], df["x"], q=q)
                tail = pd.DataFrame({"beta": h["beta"], "alpha": h["alpha"], "spread": h["spread"], "zscore": h["zscore"]})
                out.update({"q": float(h["q"]), "sigma2": float(h["sigma2"]), "q_fixed": q is not None, "tail": _tail(tail.fillna(np.nan), ["beta", "alpha", "spread", "zscore"]),
                            "rmse_beta_vs_truth": _rmse(h["beta"], tr["beta"], h["beta"].index, df.index), "spread_note": "spread_t = y_t - alpha_(t-1) - beta_(t-1) x_t uses the PREVIOUS date's coefficients",
                            "zscore_note": "expanding-variance z-score when q is fixed (NaN early), maximum-likelihood variance otherwise"})
                out["causal"].update({"filtered": q is not None, "smoothed": False, "parameters_estimated_on_full_sample": q is None, "causal_given_q": True,
                                      "note": "with q supplied beta and alpha at t depend on data up to t only; with q null the signal-to-noise ratio is a whole-sample estimate (leak): use refit_on_prefix"})
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ApiError(str(exc)) from None
        return clean({**out, "truth": truth, "status": STATUS, "source": "simulated", "evidence_class": EVIDENCE})
