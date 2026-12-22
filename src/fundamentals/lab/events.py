"""Filing event studies (S15.2.21): abnormal returns around the day a filing became public, with the standardised cross-sectional test.

Method (the standard market-model event study; bibliographic details of the standardised test verified by search: Boehmer, Musumeci and Poulsen 1991, JFE 30(2):253-272). For each event ``i`` with
event day 0 (the first trading day on which the market could react: a filing accepted after the close, or on a non-trading day, is dated the NEXT trading day):

* estimation window: trading days ``[est_start, est_end]`` relative to day 0 (default -250 to -30); OLS ``r_i = a + b r_m + e``, residual variance ``s^2`` with ``L - 2`` degrees of freedom;
* abnormal return ``AR_t = r_{i,t} - a - b r_{m,t}``; cumulative ``CAR`` over the event window (default -1 to +1);
* the forecast-error variance of the CAR for ``T`` days is exact: ``s^2 (T + x' (X'X)^{-1} x)`` with ``x = sum_t (1, r_{m,t})``; ``SCAR = CAR / sd``;
* tests of mean CAR = 0: the plain cross-sectional t, Patell's Z (``sum SCAR / sqrt(N (L-2)/(L-4))``), the BMP statistic ``mean SCAR / (sd(SCAR) / sqrt(N))`` (robust to event-induced variance) and a sign test.

Assumptions and limits: events must not cluster on one calendar day (cross-correlated abnormal returns break all four tests; the result reports the largest cluster); the market model's parameters are
assumed stable between the windows; an event study shows an ASSOCIATION of the filing day with returns, and the abnormal return around the filing is not evidence of an alpha net of costs.
No price data for real filings are bundled, so every example is SIMULATED (a planted abnormal return) or user-supplied.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .book import ts
from src.utils.timeparse import as_datetime_index, as_timestamp

MAX_EVENTS = 5000


class EventError(ValueError):
    pass


def event_day(accepted_at, trading_days: pd.DatetimeIndex, cutoff_hour: int = 16) -> pd.Timestamp:
    """The first trading day on which a filing accepted at ``accepted_at`` could be traded on: the same day if it is a trading day and the time is before ``cutoff_hour``; otherwise the next trading day.
    A date without a time is treated as early in the day (the caller says it is not known)."""
    t = as_timestamp(accepted_at)
    if isinstance(cutoff_hour, bool) or not isinstance(cutoff_hour, int) or not 0 <= cutoff_hour <= 23:
        raise EventError("cutoff_hour must be a whole number from 0 to 23")
    if pd.isna(t):
        raise EventError("accepted_at is not a date")
    day = t.normalize()
    td = as_datetime_index(trading_days)
    after = t.hour >= cutoff_hour and (t.hour or t.minute or t.second)
    if day in td and not after:
        return day
    nxt = td[td > day]
    if len(nxt) == 0:
        raise EventError(f"no trading day after {day.date()} in the price history")
    return nxt[0]


def study(returns: pd.DataFrame, market: pd.Series, events: list[dict], est=(-250, -30), window=(-1, 1), min_est_obs: int = 60, cutoff_hour: int = 16) -> dict:
    """``events``: ``[{ticker, accepted_at | date}]``. Returns the per-event table, the mean CAR and the four tests, and what was skipped (no price history, short estimation window, missing returns)."""
    if not isinstance(events, list) or not 1 <= len(events) <= MAX_EVENTS:
        raise EventError(f"events must be a list of 1 to {MAX_EVENTS}")
    for n, w in (("est", est), ("window", window)):
        if (not isinstance(w, (tuple, list)) or len(w) != 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in w) or w[0] > w[1]):
            raise EventError(f"{n} must be two whole numbers (start, end) with start <= end")
    if est[1] >= window[0]:
        raise EventError("the estimation window must end before the event window starts")
    if window[1] - window[0] > 60:
        raise EventError("the event window may span at most 61 trading days")
    if est[1] - est[0] + 1 < min_est_obs:
        raise EventError(f"the estimation window spans fewer than {min_est_obs} days")
    if not returns.index.equals(market.index):
        raise EventError("returns and market must share one date index")
    idx = returns.index
    rows, skipped = [], []
    for k, e in enumerate(events):
        if not isinstance(e, dict) or "ticker" not in e or ("accepted_at" not in e and "date" not in e):
            raise EventError(f"event {k} needs ticker and accepted_at (or date)")
        tk = str(e["ticker"])
        if tk not in returns.columns:
            skipped.append({"event": k, "ticker": tk, "reason": "no returns for the ticker"})
            continue
        try:
            d0 = event_day(e.get("accepted_at", e.get("date")), idx, cutoff_hour)
        except EventError as err:
            skipped.append({"event": k, "ticker": tk, "reason": str(err)})
            continue
        p0 = idx.get_loc(d0)
        a, b = p0 + est[0], p0 + est[1]
        w0, w1 = p0 + window[0], p0 + window[1]
        if a < 0 or w1 >= len(idx):
            skipped.append({"event": k, "ticker": tk, "reason": "the windows run outside the price history"})
            continue
        y, x = returns[tk].iloc[a:b + 1].to_numpy(), market.iloc[a:b + 1].to_numpy()
        ok = np.isfinite(y) & np.isfinite(x)
        if ok.sum() < min_est_obs:
            skipped.append({"event": k, "ticker": tk, "reason": f"only {int(ok.sum())} usable estimation days"})
            continue
        y, x = y[ok], x[ok]
        X = np.column_stack([np.ones(len(x)), x])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        L = len(y)
        s2 = float(res @ res / (L - 2))
        ye, xe = returns[tk].iloc[w0:w1 + 1].to_numpy(), market.iloc[w0:w1 + 1].to_numpy()
        if not (np.isfinite(ye).all() and np.isfinite(xe).all()):
            skipped.append({"event": k, "ticker": tk, "reason": "missing returns in the event window"})
            continue
        ar = ye - beta[0] - beta[1] * xe
        T = len(ar)
        sx = np.array([T, xe.sum()])
        var = s2 * (T + sx @ np.linalg.inv(X.T @ X) @ sx)
        car = float(ar.sum())
        rows.append({"event": k, "ticker": tk, "event_day": str(d0.date()), "alpha": float(beta[0]), "beta": float(beta[1]), "car": car, "sd": float(math.sqrt(var)), "scar": car / math.sqrt(var), "est_obs": L,
                     "ar": [float(v) for v in ar]})
    if len(rows) < 10:
        raise EventError(f"{len(rows)} usable events; at least 10 are needed" + (f" ({len(skipped)} skipped: first reason: {skipped[0]['reason']})" if skipped else ""))
    df = pd.DataFrame(rows)
    n = len(df)
    car, scar = df["car"].to_numpy(), df["scar"].to_numpy()
    t_cs = float(car.mean() / (car.std(ddof=1) / math.sqrt(n)))
    L_mean = float(df["est_obs"].mean())
    patell = float(scar.sum() / math.sqrt(n * (L_mean - 2) / (L_mean - 4)))
    bmp = float(scar.mean() / (scar.std(ddof=1) / math.sqrt(n)))
    pos = int((car > 0).sum())
    cluster = df["event_day"].value_counts()
    out = {"n_events": n, "n_skipped": len(skipped), "skipped": skipped[:20], "mean_car": float(car.mean()), "median_car": float(np.median(car)), "share_positive": pos / n,
           "tests": {"cross_sectional_t": {"stat": t_cs, "p": float(2 * stats.t.sf(abs(t_cs), n - 1))}, "patell_z": {"stat": patell, "p": float(2 * stats.norm.sf(abs(patell)))},
                     "bmp": {"stat": bmp, "p": float(2 * stats.t.sf(abs(bmp), n - 1))}, "sign": {"stat": pos, "p": float(stats.binomtest(pos, n, 0.5).pvalue)}},
           "largest_cluster": {"day": str(cluster.index[0]), "events": int(cluster.iloc[0]), "share": float(cluster.iloc[0] / n)}, "windows": {"estimation": list(est), "event": list(window)},
           "mean_ar_by_day": [float(v) for v in np.mean([r["ar"] for r in rows], axis=0)], "events_table": [{k: v for k, v in r.items() if k != "ar"} for r in rows[:200]]}
    if out["largest_cluster"]["share"] > 0.2:
        out["warning"] = f"{out['largest_cluster']['share']:.0%} of the events share one day: abnormal returns on a common day are cross-correlated and all four tests over-reject"
    return out


def simulate_panel(n_firms: int = 200, n_days: int = 900, event_effect: float = 0.0, event_days: list[int] | None = None, effect_sd: float = 0.0, seed: int = 0, vol: float = 0.02, event_variance_mult: float = 1.0) -> dict:
    """SIMULATED returns of ``n_firms`` firms (a one-factor market model with betas around 1) and one event per firm on a random day; each event adds ``event_effect`` (+ ``effect_sd`` noise) to the return on day 0 and
    multiplies that day's idiosyncratic variance by ``event_variance_mult``. The truth the tests use."""
    for n, v, lo, hi in (("n_firms", n_firms, 10, 2000), ("n_days", n_days, 400, 5000)):
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise EventError(f"{n} must be a whole number from {lo} to {hi}")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    m = 0.0004 + 0.01 * rng.standard_normal(n_days)
    beta = 1 + 0.3 * rng.standard_normal(n_firms)
    idio = vol * rng.standard_normal((n_days, n_firms))
    ev_idx = rng.integers(300, n_days - 10, n_firms) if event_days is None else np.array(event_days)
    for i, d in enumerate(ev_idx):
        idio[d, i] = idio[d, i] * math.sqrt(event_variance_mult) + event_effect + effect_sd * rng.standard_normal()
    R = pd.DataFrame(m[:, None] * beta[None, :] + idio, index=dates, columns=[f"E{i:04d}" for i in range(n_firms)])
    ev = [{"ticker": R.columns[i], "date": str(dates[d].date())} for i, d in enumerate(ev_idx)]
    return {"returns": R, "market": pd.Series(m, index=dates), "events": ev, "truth": {"event_effect": event_effect}}
