"""Uncertainty calibration, model disagreement and ensemble diversity (MASTER_SPEC 14).

**Interval calibration.** A forecast interval is calibrated if it contains the outcome as often as it claims. :func:`interval_report` builds point-in-time intervals for out-of-sample forecasts two ways and
reports their coverage: a STATIC Gaussian interval (``pred +/- z sigma`` with ``sigma`` from the first out-of-sample window's residuals only) and a ROLLING conformal interval (the empirical ``1 - alpha``
quantile of the absolute residuals of the last ``window`` dates whose labels had ENDED, ``horizon`` dates before the forecast). Coverage is reported overall and by consecutive blocks of dates, with Wilson
intervals using the number of dates as the (conservative) effective sample, because rows of one date share market-wide shocks. When the world is stable both cover about ``1 - alpha``; after a shift the static
interval's coverage drifts away from its claim while the rolling one follows. For iid Gaussian errors the coverage of ``+/- z_(1-alpha/2) sigma`` is exactly ``1 - alpha`` (checked).

**Disagreement.** The spread of several models' forecasts for the same row (:func:`disagreement`) is the part of the uncertainty the models themselves reveal. It is only informative if it relates to error: the
report gives the rank correlation of disagreement with the absolute error of the ensemble mean and the IC of the ensemble inside low- and high-disagreement terciles.

**Diversity.** For equal weights the squared error of the ensemble mean obeys the exact identity (the ambiguity decomposition of Krogh and Vedelsby 1995)
``(fbar - y)^2 = mean_i (f_i - y)^2 - mean_i (f_i - fbar)^2``: the ensemble beats its average member by exactly the members' spread around the mean. :func:`ensemble_diversity` returns both sides (their
difference is zero to rounding), the average pairwise correlation of the errors, and the variance-reduction factor. For ``M`` equally accurate members with error correlation ``rho`` the ensemble's error
variance is ``sigma^2 (rho + (1 - rho)/M)``: diversity, not the number of members, is what buys accuracy.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from scipy import stats

from ..alphalab.discover import wilson
from . import core as cm
from src.utils.timeparse import as_datetime_index


def _dates_pos(panel: cm.Panel) -> np.ndarray:
    return pd.Series(np.arange(len(panel.dates)), index=panel.dates).reindex(panel.X.index.get_level_values(0)).to_numpy()


@checked_counts(positive=('horizon',), whole=('horizon',))
def interval_report(pred: pd.Series, y: pd.Series, horizon: int = 1, level: float = 0.9, window: int = 126, n_blocks: int = 5, calib_dates: int = 60) -> dict:
    """Coverage of static Gaussian and rolling conformal intervals for out-of-sample forecasts (see the module docstring). The first ``calib_dates`` evaluated dates fix the static sigma and are not scored."""
    df = pd.concat([pred.rename("p"), y.rename("y")], axis=1).dropna()
    e = (df["y"] - df["p"])
    dates = as_datetime_index(sorted(df.index.get_level_values(0).unique()))
    if len(dates) < calib_dates + 4 * n_blocks:
        raise ValueError(f"need at least {calib_dates + 4 * n_blocks} out-of-sample dates")
    ae = e.abs().groupby(level=0).apply(lambda s: s.to_numpy())
    z = float(stats.norm.ppf(0.5 + level / 2))
    sig0 = float(np.sqrt((e[e.index.get_level_values(0).isin(dates[:calib_dates])] ** 2).mean()))
    cover_g, cover_c, width_c, used = [], [], [], []
    for i in range(calib_dates, len(dates)):
        d = dates[i]
        hi = i - int(horizon)                                                                        # residuals of dates whose label window had ended
        lo = max(0, hi - window + 1)
        pool = np.concatenate([ae.iloc[j] for j in range(lo, hi + 1)])
        q = float(np.quantile(pool, level, method="higher"))
        a = ae.iloc[i]
        cover_g.append(float((a <= z * sig0).mean()))
        cover_c.append(float((a <= q).mean()))
        width_c.append(2 * q)
        used.append(d)
    cg, cc = pd.Series(cover_g, index=used), pd.Series(cover_c, index=used)
    blocks = np.array_split(np.arange(len(used)), n_blocks)
    n_eff = len(used)
    wg, wc = wilson(int(round(cg.mean() * n_eff)), n_eff), wilson(int(round(cc.mean() * n_eff)), n_eff)
    return {"level": level, "gaussian": {"coverage": float(cg.mean()), "wilson": wg, "by_block": [float(cg.iloc[b].mean()) for b in blocks], "width": 2 * z * sig0},
            "conformal": {"coverage": float(cc.mean()), "wilson": wc, "by_block": [float(cc.iloc[b].mean()) for b in blocks], "mean_width": float(np.mean(width_c))}, "n_dates": int(n_eff), "sigma_static": sig0,
            "coverage_series": pd.DataFrame({"gaussian": cg, "conformal": cc}), "note": "Wilson intervals use the number of dates as the effective sample size; rows of one date are dependent"}


def pit_uniformity(pred: pd.Series, y: pd.Series, sigma: float) -> dict:
    """Probability integral transform of the outcomes under the predictive law ``N(pred, sigma^2)``: for a calibrated Gaussian forecaster the values are uniform; the Kolmogorov-Smirnov distance and p-value (rows
    treated as independent: optimistic) and the share in the central 50% are reported."""
    ok = pred.notna() & y.notna()
    u = stats.norm.cdf((y[ok] - pred[ok]).to_numpy() / sigma)
    ks = stats.kstest(u, "uniform")
    return {"ks": float(ks.statistic), "p_value": float(ks.pvalue), "central_50_share": float(((u > 0.25) & (u < 0.75)).mean()), "n": int(ok.sum())}


def disagreement(preds: dict, y: pd.Series) -> dict:
    """Disagreement of models: ``spread`` = the cross-model standard deviation of the forecasts of each row. ``corr_with_error`` is the Spearman correlation of the spread with the ensemble mean's absolute error;
    ``ic_by_tercile`` the ensemble's daily IC inside terciles (by date, within each date's cross-section) of the spread; ``pairwise_ic_corr`` the mean cross-sectional rank correlation between each pair of models."""
    P = pd.DataFrame(preds).dropna()
    if P.shape[1] < 2:
        raise ValueError("need at least two models")
    ens = P.mean(axis=1)
    spread = P.std(axis=1, ddof=1)
    yy = y.reindex(P.index)
    err = (yy - ens).abs()
    ok = err.notna()
    rho = float(stats.spearmanr(spread[ok], err[ok]).statistic)
    tercile = spread.groupby(level=0).transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) if len(s) >= 6 else pd.Series(np.nan, index=s.index))
    ic = {int(t): float(cm.daily_ic(ens[tercile == t], yy[tercile == t], min_assets=3).mean()) for t in (0, 1, 2) if (tercile == t).any()}
    names = list(P.columns)
    pc = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pc[f"{a} vs {b}"] = float(cm.daily_ic(P[a], P[b]).mean())
    return {"corr_with_error": rho, "ic_by_tercile": ic, "pairwise_ic_corr": pc, "mean_spread": float(spread.mean()), "n": int(len(P))}


def ensemble_diversity(preds: dict, y: pd.Series, weights=None) -> dict:
    """The ambiguity decomposition of the squared error of the (weighted) ensemble mean, its two sides and their difference; the average pairwise error correlation; the ensemble's and members' mean squared
    errors and the variance-reduction factor ``mean member MSE / ensemble MSE``."""
    P = pd.DataFrame(preds).dropna()
    yy = y.reindex(P.index)
    ok = yy.notna()
    P, yy = P[ok], yy[ok]
    K = P.shape[1]
    if K < 2:
        raise ValueError("need at least two models")
    w = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, float) / np.sum(weights)
    F = P.to_numpy()
    fbar = F @ w
    err_ens = (fbar - yy.to_numpy()) ** 2
    member = (F - yy.to_numpy()[:, None]) ** 2
    amb = (F - fbar[:, None]) ** 2
    lhs = float(err_ens.mean())
    rhs = float((member @ w).mean() - (amb @ w).mean())
    E = F - yy.to_numpy()[:, None]
    C = np.corrcoef(E, rowvar=False)
    mean_corr = float((C.sum() - K) / (K * (K - 1)))
    avg_member = float((member @ w).mean())
    Fc = np.corrcoef(F, rowvar=False)
    return {"mean_forecast_correlation": float((Fc.sum() - K) / (K * (K - 1))), "ensemble_mse": lhs, "mean_member_mse": avg_member, "ambiguity": float((amb @ w).mean()), "identity_gap": float(abs(lhs - rhs)), "mean_error_correlation": mean_corr,
            "variance_reduction": float(avg_member / lhs) if lhs > 0 else float("nan"), "member_mse": {k: float(m) for k, m in zip(P.columns, member.mean(axis=0))}, "n": int(len(P)),
            "ic_ensemble": float(cm.daily_ic(pd.Series(fbar, index=P.index), yy).mean()), "ic_members": {k: float(cm.daily_ic(P[k], yy).mean()) for k in P.columns}}


def equicorrelated_ensemble_mse(sigma2: float, rho: float, M: int) -> float:
    """``sigma^2 (rho + (1 - rho) / M)``: the error variance of the mean of ``M`` unbiased forecasters with equal error variance and pairwise error correlation ``rho``."""
    return float(sigma2 * (rho + (1.0 - rho) / M))
