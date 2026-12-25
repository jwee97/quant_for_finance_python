"""Multivariate time-series endpoints of the Forecast Lab (PHASE II Wave 4: P29.2.03 VAR/VECM, P29.3.02 BVAR), mixed into ``TsResearchApi``.

``POST /api/tsresearch/var``       ``{dgp, n, k, p, steps, level, n_boot, bias_correct, orthogonal, seed}``: OLS VAR(p), its bootstrap impulse-response bands (bias-corrected by default), the forecast-error variance decomposition, Granger tests and the order criteria
``POST /api/tsresearch/johansen``  ``{dgp, n, k, k_ar_diff, det_order, drift, dgp_drift, seed}``: the Johansen trace and max-eigenvalue tests with every critical-value table in force and its source
``POST /api/tsresearch/vecm``      ``{dgp, n, k, rank, k_ar_diff, deterministic, seed}``: the Johansen ML vector error-correction model (adjustment speeds, cointegrating vectors, the error-correction term)
``POST /api/tsresearch/bvar``      ``{dgp, n, k, p, lam, theta, decay, sum_coef_mu, co_persistence, random_walk_mean, scale, steps, seed}``: the Minnesota-prior Bayesian VAR point estimate against OLS, with forecasts

Every reply is computed on a SIMULATED panel with a stated generating process (``source: simulated``, evidence class: simulation recovery, not empirical validation), is exploratory and never promotion
eligible, and carries the truth of the process so a reader can check the estimate against it. Bodies are strict (unknown keys refused; duplicate JSON keys are refused by the server), sizes capped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..econometrics import var as ev
from ..econometrics.factor import fit_bvar
from ..stats import timeseries as ts
from .api import ApiError
from .payload import clean
from .typed import boolean, choice, num, only

MULTI_DGPS = ("var1", "cointegrated", "independent_walks")
MAX_N = 1500
EVIDENCE = "simulation recovery on a stated data-generating process (not empirical validation, not prospective)"
STATUS = {"tier": "exploratory", "validation_status": "unvalidated_exploratory", "promotion_eligible": False, "protected_holdout": "not accessed",
          "label": "Exploratory, simulated data: not validated, not promotion eligible, no registered benchmark policy (docs/phase_ii/ts_forecast_policy_proposal.md)."}
TRUTH_TEXT = {"var1": "stationary VAR(1), A = 0.5 I + 0.15 (J - I), correlated innovations (rho 0.3)",
              "cointegrated": "one common random-walk trend, each series = loading x trend + AR(1) noise (0.5): cointegration rank k - 1",
              "independent_walks": "k independent random walks (optionally with drift): cointegration rank 0"}


def simulate_multi(dgp: str, n: int, k: int, seed: int, dgp_drift: float = 0.0) -> tuple[pd.DataFrame, dict]:
    """A dated panel ``y1..yk`` (levels) and the truth of the process that generated it."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    cols = [f"y{i + 1}" for i in range(k)]
    burn = 100
    if dgp == "var1":
        A = 0.5 * np.eye(k) + 0.15 * (np.ones((k, k)) - np.eye(k))
        S = 0.01 * (0.7 * np.eye(k) + 0.3 * np.ones((k, k)))
        e = rng.multivariate_normal(np.zeros(k), S, n + burn)
        y = np.zeros((n + burn, k))
        for t in range(1, n + burn):
            y[t] = A @ y[t - 1] + e[t]
        return pd.DataFrame(y[burn:], index=idx, columns=cols), {"dgp": TRUTH_TEXT[dgp], "A1": A.tolist(), "innovation_cov": S.tolist(), "rank": None}
    if dgp == "cointegrated":
        w = np.cumsum(0.01 * rng.standard_normal(n) + dgp_drift * 0.01)
        load = np.array([1.0, 0.8, 1.2, 0.9][:k])
        u = np.zeros((n, k))
        e = 0.01 * rng.standard_normal((n, k))
        for t in range(1, n):
            u[t] = 0.5 * u[t - 1] + e[t]
        return pd.DataFrame(w[:, None] * load[None, :] + u, index=idx, columns=cols), {"dgp": TRUTH_TEXT[dgp], "loadings": load.tolist(), "rank": k - 1}
    y = np.cumsum(0.01 * rng.standard_normal((n, k)) + dgp_drift * 0.01, axis=0)
    return pd.DataFrame(y, index=idx, columns=cols), {"dgp": TRUTH_TEXT[dgp], "rank": 0, "drift_per_step": dgp_drift * 0.01}


def _arr(a) -> list:
    return np.asarray(a, dtype=float).tolist()


def _frame_rows(df: pd.DataFrame) -> list:
    return [{"name": str(i), **{str(c): float(df.loc[i, c]) for c in df.columns}} for i in df.index]


class MultivariateRoutes:
    def multi_post_routes(self) -> dict:
        return {"/api/tsresearch/var": self.var, "/api/tsresearch/johansen": self.johansen, "/api/tsresearch/vecm": self.vecm, "/api/tsresearch/bvar": self.bvar}

    def _panel(self, body: dict, path: str) -> tuple[pd.DataFrame, dict, int]:
        dgp = choice(body, "dgp", MULTI_DGPS, "var1")
        n = num(body, "n", 400, 120, MAX_N, integer=True)
        k = num(body, "k", 2, 2, 4 if dgp != "cointegrated" else 4, integer=True)
        seed = num(body, "seed", 0, 0, 2 ** 31 - 1, integer=True)
        dd = num(body, "dgp_drift", 0.0, 0.0, 1.0) if "dgp_drift" in body else 0.0
        data, truth = simulate_multi(dgp, n, k, seed, dd)
        return data, truth, seed

    def _wrap(self, out: dict, data: pd.DataFrame, truth: dict, seed: int, extra_warn=()) -> dict:
        return clean({**out, "names": list(data.columns), "n_obs_panel": len(data), "truth": truth, "seed": seed, "status": STATUS, "warnings": list(out.get("warnings", [])) + list(extra_warn),
                      "source": "simulated", "evidence_class": EVIDENCE})

    def var(self, body: dict) -> dict:
        only(body, {"dgp", "n", "k", "p", "steps", "level", "n_boot", "bias_correct", "orthogonal", "seed", "dgp_drift"}, "/api/tsresearch/var")
        p = num(body, "p", 1, 1, 4, integer=True)
        steps = num(body, "steps", 12, 1, 36, integer=True)
        level = num(body, "level", 0.90, 0.50, 0.99)
        n_boot = num(body, "n_boot", 99, 50, 300, integer=True)
        bias_correct = boolean(body, "bias_correct", True)
        orthogonal = boolean(body, "orthogonal", True)
        data, truth, seed = self._panel(body, "/api/tsresearch/var")
        try:
            res = ev.fit_var(data, p)
            band = ev.irf_bootstrap(res, steps, n_boot, level, orthogonal, seed, bias_correct)
            fevd = res.fevd(steps)
            order = ev.select_var_order(data, max_lag=min(6, 2 * p + 2))
            granger = [{"caused": c, "causing": s, **res.granger(c, s)} for c in res.names for s in res.names if s != c]
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ApiError(str(exc)) from None
        warn = [] if res.is_stable() else ["the fitted VAR is not stable (companion root >= 1): impulse responses do not decay and the bootstrap bands are not reliable on this process"]
        out = {"p": p, "nobs": res.nobs, "coefs": _arr(res.coefs), "intercept": _arr(res.intercept), "sigma_u": _arr(res.sigma_u), "aic": res.aic, "bic": res.bic, "hqic": res.hqic, "stable": bool(res.is_stable()),
               "irf": _arr(band["irf"]), "irf_lower": _arr(band["lower"]), "irf_upper": _arr(band["upper"]), "level": band["level"], "n_boot": band["n_boot"], "unstable_draws": band["unstable_draws"],
               "bias_corrected": band["bias_corrected"], "bias_shrink_delta": band["bias_shrink_delta"], "irf_method": band["method"], "orthogonal": orthogonal, "steps": steps,
               "fevd": _arr(fevd), "granger": granger, "order_criteria": [{"lag": int(i), **{c: float(order.loc[i, c]) for c in order.columns}} for i in order.index],
               "note": "Bands are percentile bootstrap bands; their pooled coverage is below nominal in small samples (reports/ts_wave4_simulations.json). Variable order is the causal order under orthogonalisation.",
               "warnings": warn}
        return self._wrap(out, data, truth, seed)

    def johansen(self, body: dict) -> dict:
        only(body, {"dgp", "n", "k", "k_ar_diff", "det_order", "drift", "dgp_drift", "seed"}, "/api/tsresearch/johansen")
        k_ar = num(body, "k_ar_diff", 1, 0, 6, integer=True)
        det_order = body.get("det_order", 0)
        if isinstance(det_order, bool) or det_order not in (-1, 0):
            raise ApiError("det_order must be -1 (no deterministic term) or 0 (unrestricted constant)")
        drift = choice(body, "drift", ("auto", "present", "absent"), "auto")
        data, truth, seed = self._panel(body, "/api/tsresearch/johansen")
        try:
            j = ev.johansen(data, k_ar, det_order, drift)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ApiError(str(exc)) from None
        k = data.shape[1]
        own = det_order == 0 and j["drift_assumed"] == "absent"
        source = ("own simulated driftless table (scripts/gen_johansen_tables.py: n 1500, 10000 replications, seed 20261225, unrestricted constant, m <= 8)" if own
                  else "statsmodels coint_tables (MacKinnon-Haug-Michelis 1999 response surfaces)")
        rows = [{"null_rank_le": i, "eigenvalue": float(j["eigenvalues"][i]), "trace": float(j["trace"][i]), "trace_cv_90": float(j["trace_cv"][i, 0]), "trace_cv_95": float(j["trace_cv"][i, 1]),
                 "trace_cv_99": float(j["trace_cv"][i, 2]), "max_eig": float(j["max_eig"][i]), "max_eig_cv_95": float(j["max_eig_cv"][i, 1]), "reject_trace_5pct": bool(j["trace"][i] > j["trace_cv"][i, 1])} for i in range(k)]
        out = {"rows": rows, "rank": int(j["rank"]), "n_obs": int(j["n_obs"]), "k_ar_diff": k_ar, "det_order": det_order, "drift_option": drift, "drift_assumed": j["drift_assumed"], "drift_test_p": j["drift_test_p"],
               "critical_value_source": source, "has_drift_table": det_order == 0, "has_nodrift_table": j["trace_cv_nodrift"] is not None,
               "trace_cv_95_drift_table": None if j["trace_cv_drift"] is None else _arr(j["trace_cv_drift"][:, 1]), "trace_cv_95_nodrift_table": None if j["trace_cv_nodrift"] is None else _arr(j["trace_cv_nodrift"][:, 1]),
               "beta": _frame_rows(j["beta"]), "warnings": j["warnings"], "rank_rule": "sequential trace test at 5 percent: the first null rank not rejected"}
        return self._wrap(out, data, truth, seed)

    def vecm(self, body: dict) -> dict:
        only(body, {"dgp", "n", "k", "rank", "k_ar_diff", "deterministic", "seed", "dgp_drift"}, "/api/tsresearch/vecm")
        rank = num(body, "rank", 1, 1, 3, integer=True)
        k_ar = num(body, "k_ar_diff", 1, 1, 4, integer=True)
        det = choice(body, "deterministic", ("n", "co", "ci"), "ci")
        data, truth, seed = self._panel(body, "/api/tsresearch/vecm")
        if rank >= data.shape[1]:
            raise ApiError(f"rank must be smaller than the number of series ({data.shape[1]})")
        try:
            m = ev.fit_vecm(data, rank, k_ar, det)
            ect = m.error_correction_term()
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ApiError(str(exc)) from None
        e0 = ect.iloc[:, 0].to_numpy(float)
        adf = ts.adf_test(e0, "c")
        out = {"rank": rank, "k_ar_diff": k_ar, "deterministic": det, "alpha": _frame_rows(m.alpha), "beta": _frame_rows(m.beta), "gamma": _arr(m.gamma), "sigma_u": _arr(m.sigma_u), "loglik": m.loglik,
               "pi": _arr(m.pi), "ect_mean": float(e0.mean()), "ect_std": float(e0.std(ddof=1)), "ect_first_autocorr": float(np.corrcoef(e0[1:], e0[:-1])[0, 1]), "ect_adf_statistic": adf.statistic, "ect_adf_p": adf.pvalue,
               "ect_note": "The ADF p-value on an ESTIMATED error-correction term uses the standard ADF distribution, not the Engle-Granger one: it is descriptive, not a cointegration test (use the Johansen route).",
               "warnings": ["a VECM of a rank the Johansen test does not support is a misspecified model"] if truth.get("rank") is not None and rank != truth["rank"] else []}
        return self._wrap(out, data, truth, seed)

    def bvar(self, body: dict) -> dict:
        only(body, {"dgp", "n", "k", "p", "lam", "theta", "decay", "sum_coef_mu", "co_persistence", "random_walk_mean", "scale", "steps", "seed", "dgp_drift"}, "/api/tsresearch/bvar")
        p = num(body, "p", 2, 1, 4, integer=True)
        lam = num(body, "lam", 0.2, 0.001, 100.0)
        theta = num(body, "theta", 1.0, 0.05, 20.0)
        decay = num(body, "decay", 1.0, 0.0, 4.0)
        smu = num(body, "sum_coef_mu", 0.0, 0.0, 50.0)
        cop = num(body, "co_persistence", 0.0, 0.0, 50.0)
        rw = num(body, "random_walk_mean", 1.0, 0.0, 1.0)
        scale = choice(body, "scale", ("legacy", "ar_residual"), "legacy")
        steps = num(body, "steps", 6, 1, 24, integer=True)
        data, truth, seed = self._panel(body, "/api/tsresearch/bvar")
        try:
            b = fit_bvar(data, p, lam, theta, decay, smu, cop, rw, scale)
            o = ev.fit_var(data, p)
            fc = b.forecast(steps)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ApiError(str(exc)) from None
        shrink = float(np.linalg.norm(b.coefs - o.coefs) / max(np.linalg.norm(o.coefs), 1e-300))
        out = {"p": p, "hyper": {"lam": lam, "theta": theta, "decay": decay, "sum_coef_mu": smu, "co_persistence": cop, "random_walk_mean": rw, "scale": scale}, "nobs": b.nobs, "coefs": _arr(b.coefs), "ols_coefs": _arr(o.coefs),
               "intercept": _arr(b.intercept), "sigma_u": _arr(b.sigma_u), "shrinkage_relative_norm": shrink, "stable": bool(b.is_stable()), "forecast_steps": steps,
               "forecast": [{"step": i + 1, **{str(c): float(fc.iloc[i][c]) for c in fc.columns}} for i in range(len(fc))],
               "posterior_note": "The posterior MEAN (point estimate) is returned. No posterior covariance or credible interval is computed: Sigma is the OLS residual covariance of the real observations. The default scale 'legacy' is not the Banbura-Giannone-Reichlin prior scale; choose 'ar_residual' for that.",
               "warnings": [] if scale == "ar_residual" else ["prior scale 'legacy' is not the BGR prior scale"]}
        return self._wrap(out, data, truth, seed)
