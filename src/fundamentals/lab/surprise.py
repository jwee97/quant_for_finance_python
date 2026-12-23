"""Fundamental nowcasting, fundamental momentum, earnings revisions and surprises in revenue, margins, cash flow and financing (S15.2.05 to S15.2.10).

SURPRISES ARE MODEL-BASED, NOT ANALYST-BASED: the platform holds no analyst forecasts, so a "surprise" here is the standardised unexpected change against a time-series expectation, the seasonal random
walk with drift of Foster (1977) and Bernard and Thomas (1989): ``SUE_t = (d_t - mean(d_{t-w..t-1})) / sd(d_{t-w..t-1})`` with ``d_t = X_t - X_{t-s}`` (s = 4 for quarters, 1 for years, w = 8 by
default). The expectation at ``t`` uses only differences strictly before ``t`` (checked by rewriting the future). A model-based SUE is not the analyst-forecast surprise of the literature and its
sign convention (positive = better than the company's own trend) differs from "beat the consensus".

* :func:`seasonal_sue`, :func:`surprise_panel` (revenue, gross and operating margin, operating cash flow and free cash flow over assets, net income over assets).
* :func:`financing_panel` - net external financing over average assets (net debt issuance + net equity issuance, the latter as the change in equity not explained by income and dividends, so it
  includes other comprehensive income) and its surprise: the residual of net financing on the financing deficit (capital expenditure + change in non-cash working capital + dividends - operating cash flow),
  estimated per fiscal-year cross-section (the pecking-order regression of Shyam-Sunder and Myers 1999 / Frank and Goyal 2003 style; not read here, named from memory).
* :func:`momentum_panel` - changes in ROA, gross margin and asset turnover, revenue-growth acceleration, the nine Piotroski (2000) signals (F-score) and a transparent composite.
* :func:`revisions` - consensus revisions from estimate vintages that the USER supplies (none are held by the platform): percentage change over a look-back and breadth (up minus down over total).
* :func:`nowcast_backtest` - pseudo-real-time nowcast of a quarterly flow from an observable indicator against the seasonal random walk: expanding-window OLS on year-on-year log growth, loss
  differential tested with Diebold-Mariano and the Harvey-Leybourne-Newbold small-sample correction.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
import pandas as pd
from scipy import stats

from .book import StatementBook, ts
from src.utils.timeparse import as_datetime_index, as_timestamp


class SurpriseError(ValueError):
    pass


def _int(name, v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise SurpriseError(f"{name} must be a whole number from {lo} to {hi}")
    return v


@checked_counts(non_negative=('window', 'min_obs'), whole=('window', 'min_obs'))
def seasonal_sue(x: pd.Series, season: int = 4, window: int = 8, min_obs: int = 4) -> pd.DataFrame:
    """Columns ``change`` (d_t), ``expected_change`` (mean of the previous ``window`` changes), ``surprise`` (d_t minus it), ``sd`` and ``sue``. NaN until ``min_obs`` previous changes exist."""
    _int("season", season, 1, 12)
    _int("window", window, 2, 40)
    _int("min_obs", min_obs, 2, window)
    d = x - x.shift(season)
    past = d.shift(1)
    exp = past.rolling(window, min_periods=min_obs).mean()
    sd = past.rolling(window, min_periods=min_obs).std(ddof=1)
    sur = d - exp
    return pd.DataFrame({"value": x, "change": d, "expected_change": exp, "surprise": sur, "sd": sd, "sue": sur / sd.where(sd > 0)})


@checked_counts(non_negative=('window', 'min_obs'), whole=('window', 'min_obs'))
def aligned_sue(x: pd.Series, window: int = 8, min_obs: int = 4, months: int = 12, tol_days: int = 35) -> pd.DataFrame:
    """The SUE of a series indexed by PERIOD END, with the year-ago observation looked up by DATE (the observation ``months`` earlier within ``tol_days``: a 52/53-week year still matches) and not by
    position. A period whose year-ago observation was not filed has NO change and NO surprise (NaN), and it does not enter the expectation of later periods: a two-year change is never read as a
    one-year change. The period right after a gap has no surprise either (its trend estimate is two periods stale: the previous period's change must exist). The expectation at ``t`` uses only changes of periods before ``t``."""
    _int("window", window, 2, 40)
    _int("min_obs", min_obs, 2, window)
    x = x.sort_index()
    idx = as_datetime_index(x.index)
    prior = np.full(len(x), np.nan)
    ends = idx.values
    for k, t in enumerate(idx):
        target = (t - pd.DateOffset(months=months)).to_datetime64()
        j = int(np.argmin(np.abs(ends - target))) if len(ends) else 0
        if abs((ends[j] - target) / np.timedelta64(1, "D")) <= tol_days and ends[j] < t.to_datetime64():
            prior[k] = x.iloc[j]
    d = x - pd.Series(prior, index=x.index)
    past = d.shift(1)
    exp = past.rolling(window, min_periods=min_obs).mean()
    sd = past.rolling(window, min_periods=min_obs).std(ddof=1)
    gap = pd.Series(idx, index=x.index).diff() / pd.Timedelta(days=1)
    recent = past.notna() & (gap <= months * 30.5 + tol_days)                        # the previous period must itself have a change: after a missing year the trend is stale, so no surprise is claimed
    exp, sd = exp.where(recent), sd.where(recent)
    sur = d - exp
    return pd.DataFrame({"value": x, "change": d, "expected_change": exp, "surprise": sur, "sd": sd, "sue": sur / sd.where(sd > 0)})


def quarterly_long(book: StatementBook, day, tickers=None) -> pd.DataFrame:
    """Standalone-quarter rows public on ``day``: the stored Q1-Q4 rows plus (where a quarter is NOT stored) the quarter derived from cumulative figures (Q1, H1, Q3YTD, FY: flows differenced with
    :func:`quarters.decumulate`, public from the latest input's date; balance-sheet items copied from the cumulative period that ends on the same day)."""
    from ..quarters import decumulate
    from . import fiscal
    f = book.as_of(day, ["Q1", "Q2", "Q3", "Q4", "H1", "Q3YTD", "FY"], tickers)
    if f.empty:
        return f
    stored = f[f["fiscal_period"].isin(["Q1", "Q2", "Q3", "Q4"])]
    extra = []
    have = {(r.ticker, r.metric_code, r.period_end) for r in stored.itertuples()}
    from .. import canonical
    for tk, g in f.groupby("ticker"):
        fy = g[g["fiscal_period"] == "FY"]
        if fy.empty:
            continue
        ye = fiscal.year_end_month_of(fy["period_end"])
        from ..importer import periods as ip
        for metric, h in g.groupby("metric_code"):
            kind = canonical.METRICS[metric].kind if metric in canonical.METRICS else "flow"
            cum = {}
            for r in h.itertuples():
                key = {"Q1": "Q1", "H1": "H1", "Q3YTD": "Q3YTD", "FY": "FY"}.get(r.fiscal_period)
                if key is None:
                    continue
                yr = ip.fiscal_year_of(r.period_end.date(), ye)
                cum.setdefault(yr, {})[key] = {"value": float(r.value), "period_end": str(r.period_end.date()), "filing_date": str(r.available_at.date()), "vintage": int(r.vintage)}
            for yr, c in cum.items():
                if kind in ("flow", "per_share"):
                    if "FY" in c and "Q3YTD" in c and "H1" not in c and "Q1" not in c:
                        pass
                    dq = decumulate(c)
                    for name, q in dq.items():
                        if name not in ("Q1", "Q2", "Q3", "Q4") or not q.get("available_from"):
                            continue
                        pe = as_timestamp(q["period_end"])
                        if (tk, metric, pe) in have:
                            continue
                        extra.append({"ticker": tk, "metric_code": metric, "period_end": pe, "fiscal_period": name, "value": q["value"], "available_at": as_timestamp(q["available_from"]), "vintage": 0})
                else:
                    for key, name in (("Q1", "Q1"), ("H1", "Q2"), ("Q3YTD", "Q3"), ("FY", "Q4")):
                        if key in c:
                            pe = as_timestamp(c[key]["period_end"])
                            if (tk, metric, pe) not in have:
                                extra.append({"ticker": tk, "metric_code": metric, "period_end": pe, "fiscal_period": name, "value": c[key]["value"], "available_at": as_timestamp(c[key]["filing_date"]), "vintage": 0})
    out = stored[["ticker", "metric_code", "period_end", "fiscal_period", "value", "available_at", "vintage"]]
    if extra:
        out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    return out.drop_duplicates(["ticker", "metric_code", "period_end"], keep="first").reset_index(drop=True)


SURPRISE_METRICS = {
    "revenue": ("revenue", lambda w: w["revenue"]),
    "gross_margin": ("margin", lambda w: (w["revenue"] - w["cost_of_revenue"]) / w["revenue"]),
    "operating_margin": ("margin", lambda w: w["operating_income"] / w["revenue"]),
    "operating_cash_flow": ("cash flow", lambda w: w["operating_cash_flow"] / w["total_assets"]),
    "free_cash_flow": ("cash flow", lambda w: (w["operating_cash_flow"] - w["capital_expenditure"]) / w["total_assets"]),
    "net_income": ("earnings", lambda w: w["net_income"] / w["total_assets"]),
}


def surprise_panel(book: StatementBook, day, metric: str, basis: str = "annual", tickers=None, window: int = 8, min_obs: int = 4) -> pd.DataFrame:
    """Model-based surprise of ``metric`` for every company-period public on ``day``. ``basis``: ``annual`` (FY rows, season 1) or ``quarterly`` (standalone Q1-Q4 rows, season 4)."""
    if metric not in SURPRISE_METRICS:
        raise SurpriseError(f"metric must be one of {sorted(SURPRISE_METRICS)}")
    if basis not in ("annual", "quarterly"):
        raise SurpriseError("basis must be annual or quarterly")
    if basis == "annual":
        f = book.as_of(day, ["FY"], tickers)
    else:
        f = quarterly_long(book, day, tickers)
    if f.empty:
        raise SurpriseError("no statements of that basis are public on that day")
    w = f.pivot_table(index=["ticker", "period_end"], columns="metric_code", values="value", aggfunc="last")
    av = f.groupby(["ticker", "period_end"])["available_at"].max()
    out = []
    try:
        series = SURPRISE_METRICS[metric][1](w)
    except KeyError as e:
        raise SurpriseError(f"the statements lack {e.args[0]!r}") from None
    for tk, s_ in series.replace([np.inf, -np.inf], np.nan).groupby(level=0):
        s_ = s_.droplevel(0).dropna().sort_index()
        if len(s_) < min_obs + 2:
            continue
        r = aligned_sue(s_, window, min_obs)
        r["ticker"] = tk
        r["available_at"] = av.loc[tk].reindex(r.index)
        out.append(r.reset_index().rename(columns={"index": "period_end"}))
    cols = ["period_end", "value", "change", "expected_change", "surprise", "sd", "sue", "ticker", "available_at"]
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.concat(out, ignore_index=True).dropna(subset=["sue"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------------------------------ financing
def financing_panel(book: StatementBook, day, tickers=None, min_group: int = 15) -> pd.DataFrame:
    p = book.pairs(day, "FY", tickers)
    if p.empty:
        return pd.DataFrame()
    avg = (p["total_assets"] + p["total_assets_p"]) / 2
    div = p["dividends_paid"].fillna(0.0) if "dividends_paid" in p.columns else 0.0
    d_debt = (p["total_debt"] - p["total_debt_p"]) / avg
    d_eq = (p["shareholders_equity"] - p["shareholders_equity_p"] - p["net_income"] + div) / avg
    nwc = lambda s: (p["current_assets" + s] - p["cash_and_equivalents" + s]) - (p["current_liabilities" + s] - p["short_term_debt" + s])
    deficit = (p["capital_expenditure"] + (nwc("") - nwc("_p")) + div - p["operating_cash_flow"]) / avg
    d = pd.DataFrame({"ticker": p["ticker"], "period_end": p["period_end"], "net_debt_issuance": d_debt, "net_equity_issuance": d_eq, "net_external_financing": d_debt + d_eq, "financing_deficit": deficit,
                      "available_at": p["available_at"]}).replace([np.inf, -np.inf], np.nan).dropna()
    parts = []
    for pe, g in d.groupby("period_end"):
        g = g.copy()
        if len(g) >= max(min_group, 5) and g["financing_deficit"].std() > 0:
            b = np.polyfit(g["financing_deficit"], g["net_external_financing"], 1)
            g["expected_financing"] = b[1] + b[0] * g["financing_deficit"]
            g["financing_surprise"] = g["net_external_financing"] - g["expected_financing"]
            g["pecking_order_slope"] = b[0]
        else:
            g["expected_financing"] = g["financing_surprise"] = g["pecking_order_slope"] = np.nan
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------------------------------------------------ momentum
def piotroski(p: pd.DataFrame) -> pd.DataFrame:
    """The nine signals of Piotroski (2000) on a pairs frame: profitability (ROA > 0, CFO > 0, dROA > 0, CFO > net income), leverage and liquidity (leverage fell, current ratio rose, no new shares),
    efficiency (gross margin rose, asset turnover rose). 1 per signal true; missing inputs make the signal missing (the score counts available signals and reports how many)."""
    ta, tap = p["total_assets"], p["total_assets_p"]
    s = pd.DataFrame(index=p.index)
    roa, roap = p["net_income"] / ta, p["net_income_p"] / tap
    s["roa_positive"] = roa > 0
    s["cfo_positive"] = p["operating_cash_flow"] > 0
    s["roa_up"] = roa > roap
    s["cfo_gt_income"] = p["operating_cash_flow"] > p["net_income"]
    s["leverage_down"] = (p["long_term_debt"] / ta) < (p["long_term_debt_p"] / tap)
    s["current_ratio_up"] = (p["current_assets"] / p["current_liabilities"]) > (p["current_assets_p"] / p["current_liabilities_p"])
    s["no_new_shares"] = p["shares_outstanding"] <= p["shares_outstanding_p"] * 1.0000001
    s["gross_margin_up"] = ((p["revenue"] - p["cost_of_revenue"]) / p["revenue"]) > ((p["revenue_p"] - p["cost_of_revenue_p"]) / p["revenue_p"])
    s["turnover_up"] = (p["revenue"] / ta) > (p["revenue_p"] / tap)
    inputs = {"roa_positive": ["net_income", "total_assets"], "cfo_positive": ["operating_cash_flow"], "roa_up": ["net_income", "total_assets"], "cfo_gt_income": ["operating_cash_flow", "net_income"],
              "leverage_down": ["long_term_debt", "total_assets"], "current_ratio_up": ["current_assets", "current_liabilities"], "no_new_shares": ["shares_outstanding"],
              "gross_margin_up": ["revenue", "cost_of_revenue"], "turnover_up": ["revenue", "total_assets"]}
    out = pd.DataFrame(index=p.index)
    avail = pd.DataFrame(index=p.index)
    for k, cols in inputs.items():
        ok = pd.Series(True, index=p.index)
        for c in cols:
            ok &= p[c].notna() & (p[c + "_p"].notna() if c + "_p" in p.columns else True)
        avail[k] = ok
        out[k] = s[k].where(ok).astype(float)
    out["f_score"] = out.sum(axis=1, min_count=1)
    out["signals_available"] = avail.sum(axis=1)
    return out


def momentum_panel(book: StatementBook, day, tickers=None) -> pd.DataFrame:
    p = book.pairs(day, "FY", tickers)
    if p.empty:
        return pd.DataFrame()
    z = lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0.0
    d = pd.DataFrame({"ticker": p["ticker"], "period_end": p["period_end"], "available_at": p["available_at"]})
    d["d_roa"] = p["net_income"] / p["total_assets"] - p["net_income_p"] / p["total_assets_p"]
    d["d_gross_margin"] = (p["revenue"] - p["cost_of_revenue"]) / p["revenue"] - (p["revenue_p"] - p["cost_of_revenue_p"]) / p["revenue_p"]
    d["d_asset_turnover"] = p["revenue"] / p["total_assets"] - p["revenue_p"] / p["total_assets_p"]
    d["revenue_growth"] = p["revenue"] / p["revenue_p"] - 1
    d = d.merge(piotroski(p)[["f_score", "signals_available"]], left_index=True, right_index=True).replace([np.inf, -np.inf], np.nan)
    comp = []
    for pe, g in d.groupby("period_end"):
        c = (z(g["d_roa"]) + z(g["d_gross_margin"]) + z(g["d_asset_turnover"]) + z(g["revenue_growth"])) / 4.0
        comp.append(c)
    d["momentum_composite"] = pd.concat(comp) if comp else np.nan
    d["composite_definition"] = "mean of the same-year cross-sectional z-scores of d_roa, d_gross_margin, d_asset_turnover and revenue_growth"
    return d.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------------------------------ revisions
@checked_counts(positive=('lookback_days',), whole=('lookback_days',))
def revisions(estimates: list[dict], day, lookback_days: int = 90, scale: dict | None = None) -> pd.DataFrame:
    """Consensus revisions from user-supplied vintages ``[{ticker, target_period_end, estimate_date, consensus, n_up?, n_down?}]``: for each target, the latest estimate on or before ``day`` against the
    latest on or before ``day - lookback_days``; revision = difference over ``scale[ticker]`` (default the absolute earlier estimate); breadth = (n_up - n_down)/(n_up + n_down) from the latest record."""
    _int("lookback_days", lookback_days, 7, 730)
    if not isinstance(estimates, list) or not estimates:
        raise SurpriseError("estimates must be a non-empty list")
    rows = []
    for k, r in enumerate(estimates):
        if not isinstance(r, dict) or any(c not in r for c in ("ticker", "target_period_end", "estimate_date", "consensus")):
            raise SurpriseError(f"estimate {k} needs ticker, target_period_end, estimate_date and consensus")
        v = r["consensus"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise SurpriseError(f"estimate {k}: consensus must be a finite number")
        rows.append({"ticker": str(r["ticker"]), "target": ts(r["target_period_end"]), "date": ts(r["estimate_date"]), "consensus": float(v), "n_up": r.get("n_up"), "n_down": r.get("n_down")})
    df = pd.DataFrame(rows)
    d = ts(day)
    out = []
    for (tk, tg), g in df[df["date"] <= d].groupby(["ticker", "target"]):
        g = g.sort_values("date")
        now = g.iloc[-1]
        old = g[g["date"] <= d - pd.Timedelta(days=lookback_days)]
        if old.empty:
            continue
        prev = old.iloc[-1]
        sc = (scale or {}).get(tk) or abs(prev["consensus"])
        rev = (now["consensus"] - prev["consensus"]) / sc if sc else np.nan
        nu, nd = now["n_up"], now["n_down"]
        br = (nu - nd) / (nu + nd) if nu is not None and nd is not None and (nu + nd) > 0 else np.nan
        out.append({"ticker": tk, "target_period_end": str(tg.date()), "consensus_now": float(now["consensus"]), "consensus_before": float(prev["consensus"]), "revision": float(rev), "breadth": br,
                    "as_of_estimate_date": str(now["date"].date())})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------------------------------------ nowcast
def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray) -> dict:
    """One-step (h = 1) Diebold-Mariano test of equal expected loss. ``dm`` is the raw statistic ``mean(d) / sqrt(gamma_0 / n)`` with ``gamma_0`` the variance of the loss differential ``d`` with divisor n;
    ``dm_hln`` is the Harvey-Leybourne-Newbold small-sample correction applied ONCE, ``dm * sqrt((n + 1 - 2h + h(h-1)/n) / n)`` at h = 1, i.e. ``dm * sqrt((n - 1) / n)``, and ``p_value`` is from
    ``dm_hln`` against a Student t with n - 1 degrees of freedom (as R's forecast::dm.test does). Positive: A's loss is larger (B is better)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    if n < 8:
        raise SurpriseError("at least 8 forecast errors are needed")
    g0 = float(np.mean((d - d.mean()) ** 2))
    if g0 <= 0:
        raise SurpriseError("the loss differential has no variance")
    dm = float(d.mean() / math.sqrt(g0 / n))
    hln = dm * math.sqrt((n - 1) / n)
    return {"dm": dm, "dm_hln": float(hln), "p_value": float(2 * stats.t.sf(abs(hln), n - 1)), "n": n, "mean_loss_difference": float(d.mean()), "df": n - 1,
            "formula": "dm_hln = dm * sqrt((n + 1 - 2h + h(h-1)/n)/n) at h = 1; p from Student t with n-1 df"}


@checked_counts(non_negative=('min_train',), whole=('min_train',))
def nowcast_backtest(y: pd.Series, indicator: pd.Series, min_train: int = 12, season: int = 4) -> dict:
    """Pseudo-real-time nowcast of the flow ``y`` (positive, one value per quarter) from ``indicator`` (positive, known before ``y`` is filed). At each quarter t after ``min_train``, using ONLY
    quarters before t (an expanding window): the DRIFT benchmark is the mean of past year-on-year log growth; the OWN-HISTORY benchmark regresses growth on the previous quarter's growth; the NOWCAST
    adds the year-on-year log growth of the indicator. The honest test of the indicator is against the own-history model (the indicator must add to what the company's own past already says):
    ``ratio`` is the RMSE ratio nowcast / own-history and ``dm`` the Diebold-Mariano test of that pair; ``ratio_vs_drift`` and ``dm_vs_drift`` are reported too. Errors are in log points."""
    _int("min_train", min_train, 8, 200)
    if len(y) != len(indicator) or not y.index.equals(indicator.index):
        raise SurpriseError("y and indicator must share one index")
    if (y <= 0).any() or (indicator <= 0).any():
        raise SurpriseError("y and indicator must be positive")
    g = np.log(y).diff(season)
    gi = np.log(indicator).diff(season)
    n = len(y)
    fd, fa, fm, act, idx = [], [], [], [], []
    for t in range(season + min_train, n):
        tr = np.arange(season + 1, t)                                                        # training rows: quarters strictly before t with a lagged growth
        yy = g.iloc[tr].to_numpy()
        lag = g.iloc[tr - 1].to_numpy()
        Xa = np.column_stack([np.ones(len(tr)), lag])
        ba, *_ = np.linalg.lstsq(Xa, yy, rcond=None)
        Xm = np.column_stack([np.ones(len(tr)), gi.iloc[tr].to_numpy(), lag])
        bm, *_ = np.linalg.lstsq(Xm, yy, rcond=None)
        fa.append(float(np.array([1.0, g.iloc[t - 1]]) @ ba))
        fm.append(float(np.array([1.0, gi.iloc[t], g.iloc[t - 1]]) @ bm))
        fd.append(float(g.iloc[season + 1:t].mean()))                                       # drift of past growth
        act.append(float(g.iloc[t]))
        idx.append(y.index[t])
    a = np.array(act)
    e_d, e_a, e_m = a - np.array(fd), a - np.array(fa), a - np.array(fm)
    rm = lambda e: float(np.sqrt((e ** 2).mean()))
    out = {"n_forecasts": len(act), "rmse_drift": rm(e_d), "rmse_own_history": rm(e_a), "rmse_nowcast": rm(e_m), "index": [str(i) for i in idx], "actual": act, "drift": fd, "own_history": fa, "nowcast": fm}
    out["ratio"] = out["rmse_nowcast"] / out["rmse_own_history"]
    out["ratio_vs_drift"] = out["rmse_nowcast"] / out["rmse_drift"]
    out["dm"] = diebold_mariano(e_a ** 2, e_m ** 2)
    out["dm_vs_drift"] = diebold_mariano(e_d ** 2, e_m ** 2)
    out["training"] = "expanding window using only quarters before each nowcast date; the indicator at t is assumed known before y_t is filed"
    return out
