"""Signal evaluation beyond the basic IC (MASTER_SPEC 13: time-series IC, rank IC, IC information ratio, conditional IC, decay with an uncertainty band).

What already exists and is reused: :func:`src.alphalab.ic.ic_series` / ``ic_summary`` / ``lagged_ic`` / ``fit_decay`` (cross-sectional IC, HAC t, exponential decay fit). This module adds what they lack:

* :func:`time_series_ic` - the correlation over TIME of one asset's signal with its own forward return (timing skill), as opposed to the cross-sectional IC (ranking skill). A signal that only ranks assets
  (a fixed asset effect) has cross-sectional IC and no time-series IC after demeaning; a signal that only times the market has the reverse.
* :func:`rank_ic_report` - Spearman and Pearson IC side by side with HAC inference and the Spearman/Pearson link for the bivariate normal, ``E[rho_S] = (6/pi) arcsin(rho/2)``.
* :func:`ic_information_ratio` - ``IR = mean(IC)/sd(IC)`` with a standard error: for i.i.d. ICs ``se(IR) ~ sqrt((1 + IR^2/2)/n)`` (Lo 2002 form, delta method on a normal sample), inflated by the HAC
  variance ratio when forward windows overlap, and a circular block bootstrap interval.
* :func:`conditional_ic` - the IC split by a conditioning variable that is known at the time (point-in-time: bin edges are expanding quantiles of the PAST values of the state, so no bin ever uses the future),
  plus the regression ``IC_t = a + b z_{t-1}`` with a HAC standard error.
* :func:`decay_report` - the lagged-IC curve, the exponential fit and a circular block bootstrap interval for the half-life.

Everything is a statement about prediction (association between a signal and a later return), not causation.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts, MAX_COUNT, MAX_REPLICATIONS

import numpy as np
import pandas as pd
from scipy import stats

from ..models.regression import cross_sectional_ic
from ..validation import inference_report as inrep
from . import ic as icm


@checked_counts(positive=('block',), whole=('block',))
def block_bootstrap_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap indices of length ``n`` (blocks of ``block`` consecutive positions, wrapping around)."""
    block = int(max(1, min(block, n)))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    return ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]


@checked_counts(non_negative=('lags',), whole=('lags',))
def hac_mean(x, lags: int) -> dict:
    """Mean, Newey-West (Bartlett) standard error with ``lags`` lags, t and two-sided normal p of a series."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}
    se = icm._newey_west_se(x, int(lags))
    m = float(x.mean())
    t = m / se if se > 0 else float("nan")
    return {"n": int(n), "mean": m, "se": float(se), "t": float(t), "p": float(2 * stats.norm.sf(abs(t))) if np.isfinite(t) else float("nan")}


def _corr_cols(a: np.ndarray, b: np.ndarray, min_obs: int) -> np.ndarray:
    """Column-wise Pearson correlation of two equally shaped arrays over the rows where both are finite."""
    out = np.full(a.shape[1], np.nan)
    ok = np.isfinite(a) & np.isfinite(b)
    for j in range(a.shape[1]):
        m = ok[:, j]
        if m.sum() >= min_obs:
            x, y = a[m, j], b[m, j]
            sx, sy = x.std(), y.std()
            if sx > 0 and sy > 0:
                out[j] = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))
    return out


@checked_counts(positive=('horizon',), whole=('horizon',))
@checked_counts(finite=('n_boot',), maximum={'n_boot': MAX_REPLICATIONS})
def time_series_ic(signal: pd.DataFrame, forward: pd.DataFrame, method: str = "pearson", min_obs: int = 60, horizon: int = 1, n_boot: int = 200, seed: int = 0) -> dict:
    """The time-series IC of every asset: ``corr_t(signal[t, i], forward[t, i])``, plus the POOLED within-asset IC (signals and returns demeaned by asset, one correlation over all asset-dates).

    ``per_asset`` has the IC, the number of dates and a t statistic that treats ``n / horizon`` observations as independent (a forward window of ``horizon`` periods makes neighbours overlap). ``mean_ic`` is the
    average over assets; its interval comes from a circular block bootstrap over DATES (blocks of ``max(horizon, 10)``), which keeps the cross-asset dependence a standard error over assets would ignore."""
    if method not in ("pearson", "spearman"):
        raise ValueError("method must be 'pearson' or 'spearman'")
    S, F = signal.align(forward, join="inner")
    A, B = S.to_numpy(dtype=float), F.to_numpy(dtype=float)
    if method == "spearman":
        okm = np.isfinite(A) & np.isfinite(B)
        A = np.where(okm, pd.DataFrame(A).rank().to_numpy(), np.nan)
        B = np.where(okm, pd.DataFrame(B).rank().to_numpy(), np.nan)
    ic = _corr_cols(A, B, min_obs)
    nobs = (np.isfinite(A) & np.isfinite(B)).sum(axis=0)
    neff = np.maximum(nobs / max(int(horizon), 1), 3)
    with np.errstate(all="ignore"):
        tt = ic * np.sqrt((neff - 2) / np.maximum(1 - ic ** 2, 1e-12))
    per = pd.DataFrame({"ic": ic, "n": nobs.astype(int), "t": tt}, index=S.columns).dropna(subset=["ic"])
    if per.empty:
        raise ValueError(f"no asset has {min_obs} dates with both a signal and a return")

    def pooled(ix):
        a = A[ix] - np.nanmean(A[ix], axis=0)
        b = B[ix] - np.nanmean(B[ix], axis=0)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        d = np.sqrt((a * a).mean() * (b * b).mean())
        return float((a * b).mean() / d) if d > 0 else float("nan")

    n = len(S)
    full_ix = np.arange(n)
    rng = np.random.default_rng(seed)
    boots, means = [], []
    for _ in range(int(n_boot)):
        ix = block_bootstrap_indices(n, max(int(horizon), 10), rng)
        boots.append(pooled(ix))
        means.append(float(np.nanmean(_corr_cols(A[ix], B[ix], min_obs))))
    lo_p, hi_p = (np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    lo_m, hi_m = (np.nanpercentile(means, [2.5, 97.5]) if means else (np.nan, np.nan))
    return {"method": method, "per_asset": per, "mean_ic": float(per["ic"].mean()), "mean_ic_ci95": (float(lo_m), float(hi_m)), "share_positive": float((per["ic"] > 0).mean()),
            "pooled_within_ic": pooled(full_ix), "pooled_ci95": (float(lo_p), float(hi_p)), "n_assets": int(len(per)), "n_dates": int(n), "horizon": int(horizon)}


@checked_counts(finite=('horizon',))
def rank_ic_report(signal: pd.DataFrame, forward: pd.DataFrame, horizon: int = 1, min_assets: int = 5, winsor: float = 0.01) -> dict:
    """Spearman (rank) IC and Pearson IC of the same signal, each with the HAC t of its mean (``horizon - 1`` lags), the Pearson IC after winsorising the returns of each date at ``winsor`` and at
    ``1 - winsor``, and the Pearson-to-Spearman ratio. A Spearman IC much larger than the Pearson IC says the information sits in the ranking while a few extreme returns dominate the linear measure."""
    rank = cross_sectional_ic(signal, forward, "spearman", min_assets).dropna()
    pear = cross_sectional_ic(signal, forward, "pearson", min_assets).dropna()
    lo, hi = forward.quantile(winsor, axis=1), forward.quantile(1 - winsor, axis=1)
    wf = forward.clip(lower=lo, upper=hi, axis=0)
    pw = cross_sectional_ic(signal, wf, "pearson", min_assets).dropna()
    lags = max(int(horizon) - 1, 0)
    r, p, w = hac_mean(rank.to_numpy(), lags), hac_mean(pear.to_numpy(), lags), hac_mean(pw.to_numpy(), lags)
    return {"rank_ic": r, "pearson_ic": p, "pearson_ic_winsorised": w, "pearson_over_rank": float(p["mean"] / r["mean"]) if r["mean"] else float("nan"), "n_dates": int(len(rank)), "horizon": int(horizon),
            "series": {"rank": rank, "pearson": pear}}


def spearman_from_pearson(rho: float) -> float:
    """The population Spearman correlation of a bivariate normal with Pearson correlation ``rho``: ``(6/pi) arcsin(rho/2)``."""
    return float(6.0 / np.pi * np.arcsin(rho / 2.0))


@checked_counts(positive=('horizon',), whole=('horizon',))
@checked_counts(finite=('n_boot',), maximum={'n_boot': MAX_REPLICATIONS})
def ic_information_ratio(ic: pd.Series, horizon: int = 1, periods_per_year: float = 252.0, n_boot: int = 300, seed: int = 0) -> dict:
    """``IR = mean(IC) / sd(IC)`` per period and annualised (``sqrt(periods_per_year / horizon)``), with

    * ``se_iid = sqrt((1 + IR^2 / 2) / n)`` (delta method, normal i.i.d. ICs),
    * ``se_hac``: the same scaled by the HAC-to-naive standard-error ratio of the mean (``horizon - 1`` lags), because overlapping forward windows make the effective sample smaller,
    * a circular block bootstrap 95% interval (blocks ``max(horizon, 10)``).

    The IR is a property of the IC series: it is not the Sharpe ratio of a portfolio (that needs the breadth: see :func:`src.alphalab.breadth.fundamental_law`)."""
    x = ic.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 20:
        raise ValueError("at least 20 IC observations are needed for an information ratio with an interval")
    m, sd = float(x.mean()), float(x.std(ddof=1))
    ir = m / sd if sd > 0 else float("nan")
    naive = sd / np.sqrt(n)
    hac = icm._newey_west_se(x, max(int(horizon) - 1, 0))
    infl = hac / naive if naive > 0 else 1.0
    se_iid = float(np.sqrt((1 + ir ** 2 / 2) / n))
    se_hac = se_iid * float(infl)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(int(n_boot)):
        y = x[block_bootstrap_indices(n, max(int(horizon), 10), rng)]
        s = y.std(ddof=1)
        bs.append(y.mean() / s if s > 0 else np.nan)
    ann = float(np.sqrt(periods_per_year / max(int(horizon), 1)))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    out = {"n": int(n), "mean_ic": m, "sd_ic": sd, "ir": ir, "ir_annualised": ir * ann, "se_iid": se_iid, "se_hac": se_hac, "hac_inflation": float(infl), "ci95_hac": (ir - 1.96 * se_hac, ir + 1.96 * se_hac),
           "ci95_bootstrap": (float(lo), float(hi)), "annualisation": ann, "horizon": int(horizon)}
    if np.isfinite(ir) and se_hac > 0 and np.isfinite(lo) and np.isfinite(hi) and lo < hi:                      # P26.00.04: both dependence-aware intervals name their method, lag and block through the shared report builder
        out["inference_report"] = inrep.build_report("alphalab.signal_eval.ic_information_ratio", [
            {"name": "ir_hac", "estimate": ir, "lower": out["ci95_hac"][0], "upper": out["ci95_hac"][1],
             "inference": inrep.inference_stamp("hac", lag=max(int(horizon) - 1, 0), level=0.95, assumptions="delta-method standard error of the IR scaled by the Newey-West to naive ratio of the mean IC (horizon - 1 lags); normal reference, not t")},
            {"name": "ir_block_bootstrap", "estimate": ir, "lower": float(lo), "upper": float(hi),
             "inference": inrep.inference_stamp("circular_block_bootstrap", block=float(max(int(horizon), 10)), level=0.95, assumptions="percentile interval of the IR over circular-block resamples of the IC series")}])
    return out


def expanding_bins(state: pd.Series, n_bins: int = 3, min_history: int = 60) -> pd.Series:
    """Point-in-time bin of a state variable: on each date the bin of ``state[t]`` among the ``n_bins`` quantile bins of the values ``state[:t]`` (strictly before ``t``; the value of date ``t`` itself is the one
    being classified). Dates with fewer than ``min_history`` past values get NaN. Changing any value after ``t`` cannot change the bin of ``t``."""
    x = state.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    for t in range(min_history, len(x)):
        past = x[:t]
        past = past[np.isfinite(past)]
        if len(past) < min_history or not np.isfinite(x[t]):
            continue
        out[t] = int(np.searchsorted(np.quantile(past, qs), x[t], side="right"))
    return pd.Series(out, index=state.index, name="bin")


@checked_counts(non_negative=('lag',), positive=('horizon',), whole=('lag', 'horizon'))
@checked_counts(finite=('lag',), maximum={'lag': MAX_COUNT})
def conditional_ic(ic: pd.Series, state: pd.Series, n_bins: int = 3, horizon: int = 1, lag: int = 1, min_history: int = 60) -> dict:
    """The IC conditional on a state variable known at the time. ``state`` is lagged by ``lag`` dates (default 1: the IC of date ``t`` is attributed to the state observed at ``t - 1``, which is certainly known
    when the signal was acted on) and then binned point-in-time with :func:`expanding_bins`. Returns, per bin, the count, mean IC and HAC t; the top-minus-bottom difference with a HAC t; and the
    regression ``IC_t = a + b z_{t-1}`` (z = the expanding-standardised state) with a HAC standard error for ``b``."""
    s = state.reindex(ic.index).shift(int(lag))
    bins = expanding_bins(s, n_bins, min_history)
    lags = max(int(horizon) - 1, 0)
    rows = {}
    for b in range(n_bins):
        part = ic[bins == b].dropna()
        h = hac_mean(part.to_numpy(), lags)
        rows[b] = {"n": h["n"], "mean_ic": h["mean"], "t": h["t"]}
    table = pd.DataFrame(rows).T.rename_axis("bin")
    top, bot = ic[bins == n_bins - 1].dropna(), ic[bins == 0].dropna()
    diff = float(top.mean() - bot.mean()) if len(top) and len(bot) else float("nan")
    se = float(np.sqrt(icm._newey_west_se(top.to_numpy(), lags) ** 2 + icm._newey_west_se(bot.to_numpy(), lags) ** 2)) if len(top) > 3 and len(bot) > 3 else float("nan")
    # expanding z-score (past mean / sd only)
    x = s.to_numpy(dtype=float)
    z = np.full(len(x), np.nan)
    for t in range(min_history, len(x)):
        past = x[:t][np.isfinite(x[:t])]
        if len(past) >= min_history and np.isfinite(x[t]) and past.std() > 0:
            z[t] = (x[t] - past.mean()) / past.std()
    y = ic.to_numpy(dtype=float)
    ok = np.isfinite(z) & np.isfinite(y)
    reg = {"slope": float("nan"), "se": float("nan"), "t": float("nan"), "n": int(ok.sum())}
    if ok.sum() > 20:
        X = np.column_stack([np.ones(ok.sum()), z[ok]])
        beta = np.linalg.lstsq(X, y[ok], rcond=None)[0]
        e = y[ok] - X @ beta
        # Newey-West sandwich with the same lags
        XtXi = np.linalg.inv(X.T @ X)
        u = X * e[:, None]
        S = u.T @ u
        for k in range(1, lags + 1):
            w = 1 - k / (lags + 1.0)
            G = u[k:].T @ u[:-k]
            S += w * (G + G.T)
        cov = XtXi @ S @ XtXi
        se_b = float(np.sqrt(cov[1, 1]))
        reg = {"intercept": float(beta[0]), "slope": float(beta[1]), "se": se_b, "t": float(beta[1] / se_b) if se_b > 0 else float("nan"), "n": int(ok.sum())}
    return {"bins": table, "top_minus_bottom": {"difference": diff, "se": se, "t": diff / se if se and np.isfinite(se) and se > 0 else float("nan")}, "regression": reg, "n_bins": int(n_bins), "lag": int(lag),
            "note": "bin edges are expanding quantiles of the state's own past (point in time)"}


@checked_counts(positive=('lags',), whole=('lags',))
@checked_counts(finite=('n_boot',), maximum={'n_boot': MAX_REPLICATIONS})
def decay_report(signal: pd.DataFrame, returns: pd.DataFrame, lags=(1, 2, 3, 5, 10, 21), min_assets: int = 5, n_boot: int = 100, seed: int = 0) -> dict:
    """The lagged-IC curve ``IC(k)`` (signal of ``t`` against the one-period return of ``t+k``), its exponential fit (reused from :mod:`src.alphalab.ic`) and a circular block bootstrap over dates for the
    half-life: the curve is re-estimated on resampled dates and refitted; resamples with no significant first lag give no half-life, and their share is reported."""
    lags = sorted(set(int(k) for k in lags))
    base = icm.lagged_ic(signal, returns, lags=lags, min_assets=min_assets)
    fit = icm.fit_decay(base)
    per_lag = {k: cross_sectional_ic(signal, returns.shift(-k), "spearman", min_assets) for k in lags}
    dates = signal.index
    rng = np.random.default_rng(seed)
    half, fails = [], 0
    n = len(dates)
    for _ in range(int(n_boot)):
        ix = block_bootstrap_indices(n, 21, rng)
        rows = {}
        for k in lags:
            s = per_lag[k].reindex(dates).iloc[ix].dropna()
            m = len(s)
            se = float(s.std(ddof=1) / np.sqrt(m)) if m > 2 else np.nan
            rows[k] = {"ic": float(s.mean()) if m else np.nan, "se": se, "t": float(s.mean() / se) if se and se > 0 else np.nan, "n": m}
        f = icm.fit_decay(pd.DataFrame(rows).T)
        if np.isfinite(f["half_life"]) and f["half_life"] < 1e4:
            half.append(f["half_life"])
        else:
            fails += 1
    ci = tuple(float(v) for v in np.percentile(half, [2.5, 97.5])) if len(half) >= 10 else (float("nan"), float("nan"))
    return {"curve": base, "fit": {k: v for k, v in fit.items() if k != "fitted"}, "fitted": fit["fitted"], "half_life_ci95": ci, "bootstrap_share_without_halflife": float(fails / max(int(n_boot), 1)), "n_boot": int(n_boot)}
