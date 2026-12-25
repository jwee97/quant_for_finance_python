"""Comparing covariance estimators honestly (MASTER_SPEC section 8, last bullet): simulation with a known truth, and a rolling out-of-sample harness.

``compare_covariance_estimators`` walks decision dates ``d`` (every ``step`` rows from ``window`` on). At each date every method is fitted on the ``window`` rows *before* ``d`` (rows ``d - window .. d - 1``: the
close of the previous row is the last information) and its global-minimum-variance (GMV) portfolio is held for the next ``hold`` rows (default ``step``): the realised return of that portfolio uses rows
``d .. d + hold - 1`` that no estimate has seen. Tests rewrite every row from ``d`` on and verify that nothing at or before the decision changes.

Reported per method (all out of sample unless it says 'oracle'):

* **estimation loss against the truth** (only when the true covariance is supplied, i.e. on simulated data): relative Frobenius loss ``||S_hat - S||_F^2 / ||S||_F^2``, Stein's loss
  ``(tr(S_hat^-1 S) - ln det(S_hat^-1 S) - N) / N``, the minimum-variance loss of Ledoit and Wolf ``tr(S_hat^-1 S S_hat^-1) / tr(S_hat^-1)^2 - 1 / tr(S^-1)`` (zero for ``S_hat = S``, minimised by it; the quantity a GMV
  investor pays), and the Frobenius loss relative to the **oracle** rotation-equivariant estimator (sample eigenvectors, eigenvalues ``u_i' S u_i``): a ratio near one means the method gets close to the best that
  any estimator keeping the sample eigenvectors can do;
* **out-of-sample GMV portfolio**: annualised realised volatility, the mean forecast volatility ``sqrt(w' S_hat w)``, the **calibration ratio** realised / forecast variance over each holding period (one is
  calibrated; a mean and an interval), QLIKE of the variance forecast, one-way **turnover** (after the weights drift with the returns of the hold), **effective number of bets** (Meucci 2009: the exponential of the entropy of the
  principal-portfolio risk shares of the estimated covariance), the **diversification ratio** (Choueifaty and Coignard 2008: weighted average volatility over portfolio volatility), ``1 / sum w^2``,
  and **tail risk**: 95% CVaR (expected shortfall) of the daily out-of-sample losses;
* **numerical health**: share of fits that needed a positive-definite repair (and the mean size of the repair), the mean and worst condition number of the estimate (after repair), failures with the first reason;
* **sensitivity to estimation error**: at a few dates the window is bootstrap-resampled (iid rows, ``n_boot`` times), the method refitted, and the mean half-L1 distance of the GMV weights and the relative change in
  the forecast volatility are reported (a stable estimator moves less when the data move a little);
* **paired comparisons with HAC intervals**: the difference of daily squared out-of-sample portfolio returns ``r_A^2 - r_B^2`` against a baseline (default ``sample`` when present), its mean with a Newey-West (Bartlett)
  interval, the same relative to the baseline's mean squared return, and Holm-adjusted p-values over the comparisons made. A squared daily return is a noisy proxy of the variance (and the interval says how noisy). **No
  statement of superiority is made on market data without an interval that excludes zero, and even then it concerns this sample, this window and this universe; with many methods compared the Holm column is the
  one to read.**

Long-only GMV (``long_only=True``) is solved by SLSQP; the unconstrained GMV is ``S^-1 1 / (1' S^-1 1)``. Simulated data are labelled ``synthetic`` by ``data_kind`` in the result; nothing here fetches data.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts, MAX_REPLICATIONS

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import cov_advanced as ca
from . import cov_registry as reg


# ======================================================================================================================================================
# simulation with a known truth
# ======================================================================================================================================================
def simulate_factor_returns(n_obs: int, n_assets: int, n_factors: int = 3, seed: int = 0, tails: str = "gaussian", nu: float = 5.0, factor_strength: float = 1.0, idiosyncratic_sd: tuple = (0.5, 1.5),
                            sparse_pairs: bool = False, scale: float = 0.01, mean: float = 0.0) -> dict:
    """Stationary approximate-factor returns ``r_t = B f_t + e_t`` with a known covariance ``S = B B' + D (+ sparse pair correlations)``, scaled to daily-return units (``scale`` = a typical daily volatility).

    ``tails='student'`` multiplies each date's whole vector by ``sqrt(nu - 2) / sqrt(chi2_nu / nu... )`` normalised so that the covariance stays ``S`` (a multivariate t with ``nu`` degrees of freedom, ``nu > 2``);
    ``sparse_pairs`` makes the residual covariance block diagonal with residual correlation 0.3 inside the pairs ``(0,1), (2,3), ...`` (a block structure POET can exploit); it is added to the factor part, so the truth is positive definite by construction. Returns the data (``returns``: ``n_obs x n_assets``), the true covariance and the population settings. **Synthetic.**"""
    rng = np.random.default_rng(seed)
    b = factor_strength * rng.standard_normal((n_assets, n_factors)) / np.sqrt(max(n_factors, 1))
    d = rng.uniform(idiosyncratic_sd[0], idiosyncratic_sd[1], n_assets) ** 2
    resid = np.diag(d)
    if sparse_pairs:                                                  # residual covariance D: 2 x 2 blocks with correlation 0.3 on the pairs (i, i+1); the factor part B B' is left intact and the entries are ADDED
        for i in range(0, n_assets - 1, 2):
            resid[i, i + 1] = resid[i + 1, i] = 0.3 * np.sqrt(d[i] * d[i + 1])
    s = b @ b.T + resid                                               # positive definite by construction: B B' is PSD and D is block diagonal with positive-definite blocks (|correlation| = 0.3 < 1)
    w, v = np.linalg.eigh(s)
    if w.min() <= 1e-9:
        raise ValueError("the simulated covariance is not positive definite")
    s = s * (scale ** 2 / np.mean(np.diag(s)))
    chol = np.linalg.cholesky(s)
    z = rng.standard_normal((n_obs, n_assets)) @ chol.T
    if tails == "student":
        if nu <= 2:
            raise ValueError("nu must exceed 2")
        z = z * np.sqrt((nu - 2.0) / rng.chisquare(nu, n_obs))[:, None]
    elif tails != "gaussian":
        raise ValueError("tails must be gaussian or student")
    return {"returns": z + mean, "true_cov": s, "n_factors": n_factors, "tails": tails, "nu": nu if tails == "student" else None, "seed": seed, "data_kind": "synthetic",
            "population_eigenvalues": np.sort(np.linalg.eigvalsh(s))[::-1]}


# ======================================================================================================================================================
# losses against a known truth
# ======================================================================================================================================================
def estimation_losses(est: np.ndarray, truth: np.ndarray) -> dict:
    """Relative Frobenius, Stein and minimum-variance losses of an estimate against the true covariance (see the module docstring)."""
    e = np.asarray(est, float)
    s = np.asarray(truth, float)
    n = len(s)
    fro = float(np.sum((e - s) ** 2) / np.sum(s ** 2))
    ei = np.linalg.inv(e)
    m = ei @ s
    sign, logdet = np.linalg.slogdet(m)
    stein = float((np.trace(m) - logdet - n) / n) if sign > 0 else float("nan")
    tr_ei = np.trace(ei)
    mv = float(np.trace(ei @ s @ ei) / tr_ei ** 2 - 1.0 / np.trace(np.linalg.inv(s)))
    return {"frobenius": fro, "stein": stein, "min_variance": mv}


def oracle_frobenius(x: np.ndarray, truth: np.ndarray) -> float:
    """Relative Frobenius loss of the oracle rotation-equivariant estimator ``sum_i (u_i' S u_i) u_i u_i'`` built from the sample eigenvectors of ``x`` (it needs the truth: simulations only)."""
    s_hat = ca.sample_covariance_array(x)
    _, u = np.linalg.eigh(s_hat)
    o = ca.oracle_nonlinear_shrinkage(u, truth)
    return float(np.sum((o - truth) ** 2) / np.sum(truth ** 2))


def _t_interval(v: np.ndarray, level: float = 0.95) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return {"mean": float(v.mean()) if n else None, "lower": None, "upper": None, "n": int(n)}
    se = float(v.std(ddof=1) / np.sqrt(n))
    crit = float(sps.t.ppf(0.5 + level / 2.0, n - 1))
    return {"mean": float(v.mean()), "lower": float(v.mean() - crit * se), "upper": float(v.mean() + crit * se), "n": int(n)}


@checked_counts(finite=('n_rep',), maximum={'n_rep': MAX_REPLICATIONS})
def synthetic_study(methods: list, n_assets: int = 30, n_obs: int = 120, n_rep: int = 20, n_factors: int = 3, tails: str = "gaussian", nu: float = 5.0, factor_strength: float = 1.0, sparse_pairs: bool = False,
                    params: dict | None = None, seed: int = 0, baseline: str = "sample") -> dict:
    """Monte-Carlo study of estimation loss on **simulated** returns with a known covariance: ``n_rep`` independent samples of ``n_obs`` rows, every method fitted on the whole sample, losses against the truth, mean
    and 95% t-interval over replications, the paired loss difference to ``baseline`` with its interval, and the Frobenius loss relative to the oracle. The truth is stationary and (by default) Gaussian: a method
    that wins here has shown that it can recover a *known* structure of this kind, nothing about markets. Labelled synthetic in the result."""
    if n_rep < 2:
        raise ValueError("at least two replications")
    losses = {m: {"frobenius": [], "stein": [], "min_variance": [], "vs_oracle": []} for m in methods}
    health = {m: {"failed": 0, "repaired": 0, "reason": None} for m in methods}
    sample_loss = []
    for r in range(int(n_rep)):
        sim = simulate_factor_returns(n_obs, n_assets, n_factors, seed + r, tails, nu, factor_strength, sparse_pairs=sparse_pairs)
        x, truth = sim["returns"], sim["true_cov"]
        orc = oracle_frobenius(x, truth)
        for m in methods:
            try:
                est, chk = reg.estimate(m, x, (params or {}).get(m))
                l = estimation_losses(est.cov, truth)
            except (ValueError, np.linalg.LinAlgError) as error:
                health[m]["failed"] += 1
                health[m]["reason"] = health[m]["reason"] or str(error)
                for k in losses[m]:
                    losses[m][k].append(np.nan)
                continue
            health[m]["repaired"] += int(chk.repaired)
            for k in ("frobenius", "stein", "min_variance"):
                losses[m][k].append(l[k])
            losses[m]["vs_oracle"].append(l["frobenius"] / orc)
    out = {}
    for m in methods:
        row = {"failed": health[m]["failed"], "repaired": health[m]["repaired"], "failure_reason": health[m]["reason"]}
        for k, v in losses[m].items():
            row[k] = _t_interval(np.array(v))
        if baseline in losses and m != baseline:
            row["paired_vs_baseline"] = {k: _t_interval(np.array(losses[m][k]) - np.array(losses[baseline][k])) for k in ("frobenius", "stein", "min_variance")}
        out[m] = row
    return {"data_kind": "synthetic", "n_assets": n_assets, "n_obs": n_obs, "q": n_assets / n_obs, "n_rep": int(n_rep), "n_factors": n_factors, "tails": tails, "nu": nu if tails == "student" else None,
            "baseline": baseline, "methods": out, "seed": seed,
            "notes": ["simulated returns with a known, stationary covariance: the losses measure recovery of that structure, not performance on markets",
                      "intervals are t-intervals over independent replications; paired differences use the same samples for both methods",
                      "Frobenius loss is relative to ||S||_F^2; Stein and minimum-variance losses are defined in cov_compare.py"]}


# ======================================================================================================================================================
# portfolio construction and diagnostics
# ======================================================================================================================================================
def gmv_weights(cov: np.ndarray, long_only: bool = False) -> np.ndarray:
    n = len(cov)
    if not long_only:
        w = np.linalg.solve(cov, np.ones(n))
        return w / w.sum()
    from scipy.optimize import minimize

    w0 = np.full(n, 1.0 / n)
    res = minimize(lambda w: w @ cov @ w, w0, jac=lambda w: 2.0 * cov @ w, bounds=[(0.0, 1.0)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
                   method="SLSQP", options={"maxiter": 200, "ftol": 1e-12})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def effective_number_of_bets(weights: np.ndarray, cov: np.ndarray) -> float:
    """Meucci's ``exp(-sum p_k ln p_k)`` with ``p_k = (e_k'w)^2 lambda_k / (w' S w)`` the share of the portfolio variance in the ``k``-th principal portfolio of ``S``. Between 1 (one bet) and ``N``."""
    lam, e = np.linalg.eigh(cov)
    c = (e.T @ weights) ** 2 * lam
    p = c / c.sum()
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def diversification_ratio(weights: np.ndarray, cov: np.ndarray) -> float:
    """``sum |w_i| sigma_i / sqrt(w' S w)`` (Choueifaty and Coignard 2008): at least one for a long-only book."""
    return float(np.abs(weights) @ np.sqrt(np.diag(cov)) / np.sqrt(weights @ cov @ weights))


@checked_counts(probability=('level',))
def cvar(losses: np.ndarray, level: float = 0.95) -> dict:
    """Historical CVaR: the mean of the worst ``1 - level`` share of ``losses`` (positive = loss) and the number of observations in that tail."""
    x = np.sort(np.asarray(losses, float))[::-1]
    k = max(int(np.ceil(round((1.0 - level) * len(x), 9))), 1)               # round: 0.05 * 100 is 5.000000000000004 in floating point
    return {"cvar": float(x[:k].mean()), "var": float(x[k - 1]), "n_tail": int(k), "level": level}


def _hac_diff(d: np.ndarray, level: float = 0.95) -> dict:
    from ..ml.inference import long_run_variance, overlap_lags

    d = np.asarray(d, float)
    n = len(d)
    if n < 30:
        return {"mean": float(d.mean()) if n else None, "lower": None, "upper": None, "p_value": None, "n": int(n), "lags": None}
    lags = overlap_lags(n)
    mu = float(d.mean())
    lrv = long_run_variance(d - mu, lags)
    se = float(np.sqrt(max(lrv, 0.0) / n))
    if se <= 0:
        return {"mean": mu, "lower": None, "upper": None, "p_value": None, "n": n, "lags": int(lags)}
    crit = float(sps.t.ppf(0.5 + level / 2.0, n - 1))
    return {"mean": mu, "lower": mu - crit * se, "upper": mu + crit * se, "se": se, "t": mu / se, "p_value": float(2 * sps.t.sf(abs(mu / se), n - 1)), "n": int(n), "lags": int(lags), "level": level}


# ======================================================================================================================================================
# the rolling out-of-sample harness
# ======================================================================================================================================================
def compare_covariance_estimators(returns, methods: list, window: int = 252, step: int = 21, hold: int | None = None, params: dict | None = None, true_cov=None, baseline: str | None = None, perturb: int = 0,
                                  n_perturb_dates: int = 3, long_only: bool = False, seed: int = 0, level: float = 0.95, data_kind: str = "unspecified", max_dates: int | None = None) -> dict:
    """Rolling out-of-sample comparison (see the module docstring). ``returns``: ``T x N`` DataFrame or array of per-period returns, no missing values. ``methods``: names from ``cov_registry``. ``true_cov``: ``N x N``
    array (constant truth) or a callable ``f(d) -> N x N`` giving the truth at decision row ``d`` (enables the loss columns). ``perturb``: bootstrap replicates for the sensitivity columns (0 = skip).
    ``data_kind``: a label carried into the result (``synthetic``, ``historical`` ...). Every method sees identical windows and dates; a method that cannot be fitted at a date is skipped *for that method only*, and the
    count and first reason are reported."""
    x = ca._as_array(returns, 30)
    t, n = x.shape
    names = list(returns.columns) if hasattr(returns, "columns") else [f"a{i}" for i in range(n)]
    hold = int(step if hold is None else hold)
    if window < 40 or step < 1 or hold < 1:
        raise ValueError("window >= 40, step >= 1 and hold >= 1")
    methods = list(dict.fromkeys(methods))
    unknown = [m for m in methods if m not in reg.SPECS]
    if unknown:
        raise ValueError(f"unknown method(s): {unknown}")
    if not methods:
        raise ValueError("choose at least one method")
    dates = [d for d in range(window, t - hold + 1, step)]
    if max_dates:
        dates = dates[-int(max_dates):]
    if len(dates) < 3:
        raise ValueError(f"need at least 3 decision dates: {t} rows, window {window}, hold {hold}, step {step} give {len(dates)}")
    rng = np.random.default_rng(seed)
    pert_dates = set(dates[:: max(len(dates) // max(n_perturb_dates, 1), 1)][:n_perturb_dates]) if perturb else set()
    rec = {m: {"fc_var": [], "real_var": [], "oos": [], "turn": [], "enb": [], "dr": [], "effn": [], "cond": [], "repair": [], "repair_size": [], "fail": 0, "reason": None, "prev": None, "dates": [],
               "loss": {"frobenius": [], "stein": [], "min_variance": [], "vs_oracle": []}, "pw": [], "pv": []} for m in methods}
    for d in dates:
        win = x[d - window:d]
        fut = x[d:d + hold]
        truth = None
        if true_cov is not None:
            truth = np.asarray(true_cov(d) if callable(true_cov) else true_cov, float)
        orc = oracle_frobenius(win, truth) if truth is not None else None
        for m in methods:
            r = rec[m]
            try:
                est, chk = reg.estimate(m, win, (params or {}).get(m))
                w = gmv_weights(est.cov, long_only)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                r["fail"] += 1
                r["reason"] = r["reason"] or str(error)
                r["prev"] = None
                continue
            cov = est.cov
            fv = float(w @ cov @ w)
            rp = fut @ w
            r["dates"].append(d)
            r["fc_var"].append(fv)
            r["real_var"].append(float(np.mean(rp ** 2)))
            r["oos"].append(rp)
            r["enb"].append(effective_number_of_bets(w, cov))
            r["dr"].append(diversification_ratio(w, cov))
            r["effn"].append(float(1.0 / np.sum(w ** 2)))
            r["cond"].append(chk.condition)
            r["repair"].append(int(chk.repaired))
            r["repair_size"].append(chk.repair_relative_change)
            if r["prev"] is not None:
                drift = r["prev"][0] * np.prod(1.0 + r["prev"][1], axis=0)
                drift = drift / drift.sum() if abs(drift.sum()) > 1e-12 else r["prev"][0]
                r["turn"].append(float(0.5 * np.abs(w - drift).sum()))
            r["prev"] = (w, fut)
            if truth is not None:
                l = estimation_losses(cov, truth)
                for k in ("frobenius", "stein", "min_variance"):
                    r["loss"][k].append(l[k])
                r["loss"]["vs_oracle"].append(l["frobenius"] / orc if orc and orc > 0 else np.nan)
            if d in pert_dates:
                wd, vd = [], []
                for _ in range(int(perturb)):
                    boot = win[rng.integers(0, window, window)]
                    try:
                        eb, _ = reg.estimate(m, boot, (params or {}).get(m))
                        wb = gmv_weights(eb.cov, long_only)
                    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                        continue
                    wd.append(0.5 * np.abs(wb - w).sum())
                    vd.append(abs(np.sqrt(wb @ eb.cov @ wb) - np.sqrt(fv)) / np.sqrt(fv))
                if wd:
                    r["pw"].append(float(np.mean(wd)))
                    r["pv"].append(float(np.mean(vd)))
    rows = {}
    series = {}
    ann = np.sqrt(252.0)
    for m in methods:
        r = rec[m]
        k = len(r["dates"])
        row = {"n_dates": k, "failed_dates": r["fail"], "failure_reason": r["reason"]}
        if k == 0:
            rows[m] = row
            continue
        oos = np.concatenate(r["oos"])
        fv, rv = np.array(r["fc_var"]), np.array(r["real_var"])
        ratio = rv / fv
        lr = np.log(np.clip(ratio, 1e-12, None))
        ci = _hac_diff(lr, level)
        row.update({
            "oos_vol_annualised": float(oos.std(ddof=1) * ann), "forecast_vol_annualised": float(np.sqrt(fv.mean()) * ann), "oos_mean_return_daily": float(oos.mean()),
            "calibration_ratio_mean": float(ratio.mean()), "calibration_ratio_median": float(np.median(ratio)),
            "log_calibration": {k2: ci.get(k2) for k2 in ("mean", "lower", "upper")}, "calibration_note": "mean of log(realised / forecast variance) with a HAC interval; zero is calibrated, positive = risk under-forecast",
            "qlike": float(np.mean(ratio - np.log(ratio) - 1.0)), "turnover_one_way": float(np.mean(r["turn"])) if r["turn"] else None, "effective_bets": float(np.mean(r["enb"])), "diversification_ratio": float(np.mean(r["dr"])),
            "effective_n_weights": float(np.mean(r["effn"])), "cvar95_daily": cvar(-oos, 0.95), "worst_day": float(oos.min()), "condition_mean": float(np.mean(r["cond"])), "condition_worst": float(np.max(r["cond"])),
            "repair_rate": float(np.mean(r["repair"])), "repair_size_mean": float(np.mean(r["repair_size"])), "n_oos_days": int(len(oos))})
        if r["loss"]["frobenius"]:
            row["loss"] = {kk: float(np.nanmean(v)) for kk, v in r["loss"].items()}
        if r["pw"]:
            row["sensitivity"] = {"weight_change_half_l1": float(np.mean(r["pw"])), "forecast_vol_relative_change": float(np.mean(r["pv"])), "dates": len(r["pw"]), "bootstrap": int(perturb)}
        rows[m] = row
        series[m] = {"dates": r["dates"], "forecast_vol": (np.sqrt(fv) * ann).tolist(), "realised_vol": (np.sqrt(rv) * ann).tolist(), "oos_returns": oos}
    base = baseline if baseline in rows and rows[baseline].get("n_dates") else (next((m for m in ("sample",) if m in rows and rows[m].get("n_dates")), None))
    comps = {}
    if base is not None:
        b = series[base]["oos_returns"]
        raw = []
        for m in methods:
            if m == base or m not in series or len(series[m]["oos_returns"]) != len(b):
                continue
            dd = series[m]["oos_returns"] ** 2 - b ** 2
            h = _hac_diff(dd, level)
            denom = float(np.mean(b ** 2))
            h["relative_to_baseline"] = {"mean": h["mean"] / denom if h.get("mean") is not None else None,
                                         "lower": h["lower"] / denom if h.get("lower") is not None else None, "upper": h["upper"] / denom if h.get("upper") is not None else None}
            h["interval_excludes_zero"] = bool(h.get("lower") is not None and (h["lower"] > 0 or h["upper"] < 0))
            comps[m] = h
            raw.append((m, h.get("p_value")))
        valid = [(m, p) for m, p in raw if p is not None]
        if valid:
            from ..stats.inference import p_adjust

            adj = p_adjust([p for _, p in valid], "holm")
            for (m, _), a in zip(valid, adj):
                comps[m]["p_value_holm"] = float(a)
    missing = [m for m in methods if m not in series]
    return {"kind": "covariance_comparison", "data_kind": data_kind, "n_rows": int(t), "n_assets": int(n), "assets": names, "window": int(window), "step": int(step), "hold": int(hold), "n_dates": len(dates),
            "first_decision_row": int(dates[0]), "last_decision_row": int(dates[-1]), "portfolio": "long-only global minimum variance" if long_only else "unconstrained global minimum variance", "methods": rows,
            "baseline": base, "paired_vs_baseline": comps, "series": {m: {k: v for k, v in s.items() if k != "oos_returns"} for m, s in series.items()}, "unfitted": missing, "level": level,
            "notes": ["every fit uses only the window of rows before the decision row; the holding period's rows are never seen by the estimate",
                      "paired differences are of daily squared portfolio returns (a noisy proxy of variance) with Newey-West intervals; negative = the method's realised variance is lower than the baseline's",
                      "no superiority is claimed unless the interval excludes zero, and then only for this sample, window and universe; with several methods the Holm-adjusted p-value is the one to read",
                      "calibration ratio = realised / forecast variance of the held portfolio; the forecast is the method's own w'Sw",
                      "the GMV portfolio is a test bench for the covariance, not a recommended strategy; costs are not charged (turnover is reported)"]}
