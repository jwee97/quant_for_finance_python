"""Nonlinear factor interactions and factor timing (MASTER_SPEC 13).

**Interactions.** Do two signals matter more together than the sum of what each does alone? :func:`interaction_study` answers it on a cross-section of returns three ways that must agree before an
interaction is believed: (1) the Fama-MacBeth coefficient of the product ``a x b`` in a date-by-date regression of the forward return rank on ``a``, ``b`` and ``a x b`` (HAC t of the coefficient's mean);
(2) a dependent double sort: the spread of returns from sorting on ``a`` inside the top and bottom bins of ``b``, and the difference of the two spreads (the interaction contrast), by date with a HAC t;
(3) the interaction contrast's comparison with the main effects. :func:`friedman_h2` is the model-agnostic Friedman-Popescu H statistic (squared): the share of the variance of the joint partial
dependence of two features that is not explained by their separate partial dependences (0 for an additive model, 1 for a pure product).

**Timing.** :func:`factor_timing` asks whether the *return of a factor* (a long-short portfolio) can be forecast from a state variable known at the time, walk-forward: at each refit date the forecasting
regression uses only (state, next return) pairs whose return has already been realised; the out-of-sample R^2 against the expanding historical mean (Campbell and Thompson 2008) and the Clark-West
test (reused from :mod:`src.validation.forecast_tests`) say whether the forecast adds anything, and a timing strategy (position proportional to the forecast over the trailing variance, bounded) is compared with
the static factor net of costs. Most factor timing fails out of sample; the negative control (no predictability) is part of the test suite and the result is reported as it comes.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from scipy import stats

from ..validation.forecast_tests import clark_west, oos_r2
from .signal_eval import hac_mean
from src.utils.timeparse import as_datetime_index


def _rank_z(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank-normalised values (inverse normal of the mid-rank), which are robust to outliers and identical for monotone transforms."""
    r = frame.rank(axis=1)
    n = frame.notna().sum(axis=1)
    u = (r.sub(0.5, axis=0)).div(n, axis=0)
    return pd.DataFrame(stats.norm.ppf(u.clip(1e-6, 1 - 1e-6)), index=frame.index, columns=frame.columns).where(frame.notna())


def interaction_study(a: pd.DataFrame, b: pd.DataFrame, forward: pd.DataFrame, n_bins: int = 3, min_assets: int = 20, horizon: int = 1) -> dict:
    """The interaction of signals ``a`` and ``b`` on the forward return. All three components use one date's cross-section at a time and only the signal values known on that date."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    za, zb, zf = _rank_z(a), _rank_z(b), _rank_z(forward)
    lags = max(int(horizon) - 1, 0)
    coefs, spreads_hi, spreads_lo, ic_hi, ic_lo, dates = [], [], [], [], [], []
    for t in za.index.intersection(zb.index).intersection(zf.index):
        x1, x2, y = za.loc[t].to_numpy(), zb.loc[t].to_numpy(), zf.loc[t].to_numpy()
        ok = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
        if ok.sum() < max(min_assets, 3 * n_bins):
            continue
        x1, x2, y = x1[ok], x2[ok], y[ok]
        X = np.column_stack([np.ones(len(y)), x1, x2, x1 * x2])
        coefs.append(np.linalg.lstsq(X, y, rcond=None)[0])
        # dependent double sort: bins of b first, then bins of a inside the extreme bins of b
        qb = np.quantile(x2, np.linspace(0, 1, n_bins + 1)[1:-1])
        bb = np.searchsorted(qb, x2, side="right")
        res = []
        for side in (n_bins - 1, 0):
            m = bb == side
            xa, yy = x1[m], y[m]
            if m.sum() < 2 * n_bins:
                res.append((np.nan, np.nan))
                continue
            qa = np.quantile(xa, np.linspace(0, 1, n_bins + 1)[1:-1])
            ba = np.searchsorted(qa, xa, side="right")
            top, bot = yy[ba == n_bins - 1], yy[ba == 0]
            res.append((float(top.mean() - bot.mean()) if len(top) and len(bot) else np.nan, float(np.corrcoef(xa, yy)[0, 1]) if xa.std() > 0 and yy.std() > 0 else np.nan))
        spreads_hi.append(res[0][0]); ic_hi.append(res[0][1]); spreads_lo.append(res[1][0]); ic_lo.append(res[1][1]); dates.append(t)
    if len(coefs) < 30:
        raise ValueError(f"only {len(coefs)} dates have a usable cross-section of at least {min_assets} assets: at least 30 are needed")
    if np.isfinite(spreads_hi).sum() < 30 or np.isfinite(spreads_lo).sum() < 30:
        raise ValueError(f"the cross-section is too thin for a dependent double sort in {n_bins} bins: the extreme bin of b needs at least {2 * n_bins} assets, so about {2 * n_bins * n_bins} assets per date; use fewer bins or a larger universe")
    C = np.array(coefs)
    idx = as_datetime_index(dates)
    contrast = pd.Series(np.array(spreads_hi) - np.array(spreads_lo), index=idx)
    fm = {name: hac_mean(C[:, i], lags) for i, name in enumerate(["intercept", "a", "b", "a_x_b"])}
    return {"fama_macbeth": fm, "double_sort": {"spread_a_when_b_high": hac_mean(np.array(spreads_hi), lags), "spread_a_when_b_low": hac_mean(np.array(spreads_lo), lags), "contrast": hac_mean(contrast.to_numpy(), lags),
            "ic_a_when_b_high": float(np.nanmean(ic_hi)) if np.isfinite(ic_hi).any() else float("nan"), "ic_a_when_b_low": float(np.nanmean(ic_lo)) if np.isfinite(ic_lo).any() else float("nan")}, "n_dates": int(len(coefs)), "n_bins": int(n_bins), "horizon": int(horizon),
            "agree": bool(np.sign(fm["a_x_b"]["mean"]) == np.sign(hac_mean(contrast.to_numpy(), lags)["mean"]))}


def friedman_h2(predict, X: np.ndarray, j: int, k: int, n_sub: int = 80, seed: int = 0) -> dict:
    """The squared pairwise H statistic of Friedman and Popescu (2008) for features ``j`` and ``k`` of ``predict`` (a function of an ``n x p`` array), estimated on ``n_sub`` rows of ``X``:
    ``H^2 = sum_i [PD_jk(i) - PD_j(i) - PD_k(i)]^2 / sum_i PD_jk(i)^2`` with each partial dependence centred (average over the other features' empirical distribution). 0 for an additive model; 1 when the
    pair acts only through its interaction. Also returns the single-feature shares ``h_j`` = the variance share of ``PD_j``. Cost: ``n_sub`` calls of ``predict`` on ``n_sub`` rows."""
    X = np.asarray(X, dtype=float)
    if j == k:
        raise ValueError("j and k must differ")
    rng = np.random.default_rng(seed)
    sub = X[rng.choice(len(X), size=min(n_sub, len(X)), replace=False)]
    m = len(sub)

    def pd_at(cols):
        out = np.empty(m)
        for i in range(m):
            Z = sub.copy()
            Z[:, cols] = sub[i, cols]
            out[i] = float(np.mean(predict(Z)))
        return out - out.mean()

    pjk, pj, pk = pd_at([j, k]), pd_at([j]), pd_at([k])
    den = float((pjk ** 2).sum())
    return {"h2": float(((pjk - pj - pk) ** 2).sum() / den) if den > 0 else float("nan"), "pd_variance_share_j": float((pj ** 2).sum() / den) if den > 0 else float("nan"),
            "pd_variance_share_k": float((pk ** 2).sum() / den) if den > 0 else float("nan"), "n_sub": int(m)}


@checked_counts(positive=('refit_every',), whole=('refit_every',))
def factor_timing(factor: pd.Series, state: pd.DataFrame | pd.Series, min_train: int = 250, refit_every: int = 21, expected_sign: dict | None = None, cost_bps: float = 2.0, target_vol_window: int = 63,
                  max_position: float = 2.0, risk_aversion: float = 4.0) -> dict:
    """Walk-forward timing of a factor-return series from lagged states.

    ``factor[t]`` is the factor's return EARNED on date ``t``; ``state.loc[t]`` is known at the close of ``t`` and forecasts ``factor[t+1]``. At a refit date ``s`` the OLS ``factor[u+1] ~ a + b'state[u]`` uses only
    ``u + 1 <= s`` (returns already realised); the forecast for ``s+1 .. s+refit_every`` uses the state of the day before. ``expected_sign`` (state name -> +1 or -1) imposes the Campbell-Thompson
    sign restriction: a fitted slope of the wrong sign is set to zero. The benchmark forecast is the expanding mean of past returns. The position is the mean-variance holding ``forecast / (risk_aversion * trailing variance)`` (trailing
    variance of returns up to the day before) clipped to ``[-max_position, max_position]``; costs are ``cost_bps`` per unit of position change."""
    S = state.to_frame(state.name or "state") if isinstance(state, pd.Series) else state.copy()
    S = S.reindex(factor.index)
    names = list(S.columns)
    r = factor.to_numpy(dtype=float)
    X = S.to_numpy(dtype=float)
    n = len(r)
    if n < min_train + 60:
        raise ValueError(f"need at least {min_train + 60} dates (min_train + 60 evaluation dates), got {n}")
    f_model = np.full(n, np.nan)
    f_bench = np.full(n, np.nan)
    coefs = []
    for s in range(min_train, n - 1, refit_every):
        u = np.arange(0, s)                                                   # pairs (state[u], r[u+1]) with u+1 <= s
        A = np.column_stack([np.ones(len(u)), X[u]])
        y = r[u + 1]
        ok = np.isfinite(A).all(axis=1) & np.isfinite(y)
        if ok.sum() < min_train // 2:
            continue
        beta = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
        if expected_sign:
            for i, nm in enumerate(names):
                if nm in expected_sign and np.sign(beta[i + 1]) != np.sign(expected_sign[nm]):
                    beta[i + 1] = 0.0
        coefs.append((s, beta.copy()))
        for t in range(s, min(s + refit_every, n - 1)):                      # forecast of r[t+1] made at t, with the state at t and the coefficients fixed at s
            xt = X[t]
            if np.isfinite(xt).all():
                f_model[t + 1] = beta[0] + beta[1:] @ xt
            f_bench[t + 1] = float(np.nanmean(r[: t + 1]))
    ev = np.isfinite(f_model) & np.isfinite(f_bench) & np.isfinite(r)
    if ev.sum() < 60:
        raise ValueError("fewer than 60 out-of-sample dates")
    y, fm, fb = r[ev], f_model[ev], f_bench[ev]
    cw = clark_west(y, fb, fm)
    var = pd.Series(r).rolling(target_vol_window, min_periods=20).var().shift(1).to_numpy()      # variance of returns up to the day BEFORE the position's return
    raw = f_model / (risk_aversion * np.where(var > 0, var, np.nan))
    pos = np.clip(raw, -max_position, max_position)
    pos = np.where(np.isfinite(pos), pos, 0.0)
    pos_series = pd.Series(pos, index=factor.index)
    gross = pos_series * pd.Series(r, index=factor.index)                    # the position stored at index t was decided at t-1 (forecast and variance use data up to t-1) and earns r[t]
    turnover = pos_series.diff().abs().fillna(0.0)
    net = gross - turnover * cost_bps * 1e-4
    static = pd.Series(r, index=factor.index)
    m = pd.Series(ev, index=factor.index)

    def sr(x):
        x = x[m].dropna()
        return float(x.mean() / x.std(ddof=1) * np.sqrt(252)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")

    return {"oos_r2": oos_r2(y, fb, fm), "clark_west": cw, "n_oos": int(ev.sum()), "mean_forecast_corr": float(np.corrcoef(fm, y)[0, 1]) if fm.std() > 0 else float("nan"),
            "timing": {"sharpe_gross": sr(gross), "sharpe_net": sr(net), "mean_abs_position": float(np.abs(pos[ev]).mean()), "turnover_per_year": float(turnover[m].mean() * 252)},
            "static": {"sharpe": sr(static)}, "coefficients_last": dict(zip(["intercept"] + names, map(float, coefs[-1][1]))) if coefs else {}, "n_refits": len(coefs),
            "forecasts": pd.DataFrame({"model": f_model, "benchmark": f_bench, "realised": r}, index=factor.index), "position": pos_series, "net_returns": net, "sign_restricted": bool(expected_sign)}
