"""Point-in-time currency conversion of financial statements (S15.1.10).

Conventions (the platform's own, :mod:`importer.currency`): a rate is *units of a currency per US dollar*; an amount in currency ``c`` is ``amount / rate_c`` dollars, and ``dollars * rate_t`` in target
currency ``t`` (so any pair is triangulated through the dollar). Translation follows the current-rate method (IAS 21 / ASC 830, functional currency to presentation currency):

* flows (income statement, cash flow statement) and per-share flows at the AVERAGE rate over the period;
* stocks (balance sheet) at the SPOT rate on the period end;
* share counts are not converted.

Consequences that are checked in the tests: the balance sheet identity survives conversion exactly (every balance sheet line is at the one closing rate; the difference between translating net income at
the average rate and equity at the closing rate is the cumulative translation adjustment, reported by :func:`translation_difference`), and a ratio of two flows or two stocks is unchanged by conversion.

Point in time: a spot rate is the last observation on or before the date (never a later one, never extrapolated beyond ``tolerance_days``); the average rate for a period uses only observations inside the
period, which is complete when the period ends, so a converted figure is usable from the day the filing is public (the rate window ends before the filing). A missing rate leaves the figure unconverted and
listed, never guessed.
"""

from __future__ import annotations

from src.utils.numeric import finite_limit

import math

import numpy as np
import pandas as pd

from .. import canonical
from .book import StatementBook, ts
from src.utils.timeparse import as_datetime

TOLERANCE_DAYS = 10
MIN_OBS_AVERAGE = 5


class FxTable:
    def __init__(self, rates: pd.DataFrame):
        """``rates``: columns ``date``, ``currency``, ``per_usd`` (positive), one row per observation. USD itself is 1.0 and need not be listed."""
        need = {"date", "currency", "per_usd"}
        if not need <= set(rates.columns):
            raise ValueError(f"rates need the columns {sorted(need)}")
        r = rates[["date", "currency", "per_usd"]].copy()
        r["date"] = as_datetime(r["date"])
        r["per_usd"] = pd.to_numeric(r["per_usd"], errors="coerce")
        if r["per_usd"].isna().any() or not np.isfinite(r["per_usd"]).all() or (r["per_usd"] <= 0).any():
            raise ValueError("every rate must be a finite positive number")
        self.rates = r.sort_values(["currency", "date"]).reset_index(drop=True)
        self._by = {c: g.set_index("date")["per_usd"] for c, g in self.rates.groupby("currency")}

    @classmethod
    def from_store(cls, store) -> "FxTable":
        f = store.fx()
        if f.empty:
            raise ValueError("the store holds no exchange rates")
        return cls(f.rename(columns={"base": "currency", "rate": "per_usd"})[["date", "currency", "per_usd"]])

    def spot(self, currency: str, day, tolerance_days: int = TOLERANCE_DAYS) -> float:
        if currency == "USD":
            return 1.0
        s = self._by.get(currency)
        if s is None:
            raise ValueError(f"no rates for {currency}")
        tolerance_days = finite_limit(tolerance_days, "tolerance_days", allow_zero=True)
        d = ts(day)
        s = s[s.index <= d]
        if s.empty or (d - s.index[-1]).days > tolerance_days:
            raise ValueError(f"no {currency} rate within {tolerance_days} days on or before {d.date()}")
        return float(s.iloc[-1])

    def average(self, currency: str, start, end, min_obs: int = MIN_OBS_AVERAGE) -> float:
        if currency == "USD":
            return 1.0
        s = self._by.get(currency)
        if s is None:
            raise ValueError(f"no rates for {currency}")
        w = s[(s.index >= ts(start)) & (s.index <= ts(end))]
        if len(w) < min_obs:
            raise ValueError(f"only {len(w)} {currency} observations between {ts(start).date()} and {ts(end).date()} (at least {min_obs} are needed for an average)")
        return float(w.mean())

    def pair_spot(self, src: str, dst: str, day) -> float:
        """Units of ``dst`` per one unit of ``src``."""
        return self.spot(dst, day) / self.spot(src, day)


def convert_amount(value: float, kind: str, src: str, dst: str, fx: FxTable, period_start, period_end) -> tuple[float, float]:
    """``(converted value, rate applied)`` where the rate multiplies the source amount. Kinds: flow, per_share, stock, shares."""
    if kind == "shares" or src == dst:
        return float(value), 1.0
    if kind in ("flow", "per_share"):
        k = fx.average(dst, period_start, period_end) / fx.average(src, period_start, period_end)
    elif kind == "stock":
        k = fx.spot(dst, period_end) / fx.spot(src, period_end)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return float(value) * k, k


def convert_book(book: StatementBook, fx: FxTable, target: str, day, tickers=None, fiscal_periods=("FY",)) -> dict:
    """The statements public on ``day`` converted into ``target``. Returns ``{book, converted, unconverted}``: a new book (currency ``target``, same availability dates, provenance column notes the rate) and a
    list of the (company, period, reason) that could not be converted. Rows already in ``target`` pass through."""
    f = book.as_of(day, fiscal_periods, tickers)
    if f.empty:
        raise ValueError("nothing public to convert on that day")
    if f["currency"].isna().any():
        who = sorted(set(f[f["currency"].isna()]["ticker"]))[:5]
        raise ValueError(f"the reporting currency is not recorded for {', '.join(who)}: record it before converting (nothing is assumed)")
    out, bad, seen = [], [], {}
    for r in f.itertuples():
        months = {"FY": 12, "H1": 6, "H2": 6, "Q1": 3, "Q2": 3, "Q3": 3, "Q4": 3, "Q3YTD": 9}[r.fiscal_period]
        start = r.period_end - pd.DateOffset(months=months) + pd.Timedelta(days=1)
        kind = canonical.METRICS[r.metric_code].kind if r.metric_code in canonical.METRICS else "flow"
        key = (r.ticker, r.period_end, r.fiscal_period, r.currency, kind)
        if key not in seen:
            try:
                seen[key] = convert_amount(1.0, kind, r.currency, target, fx, start, r.period_end)[1]
            except ValueError as e:
                seen[key] = None
                bad.append({"ticker": r.ticker, "period_end": str(r.period_end.date()), "kind": kind, "reason": str(e)})
        k = seen[key]
        if k is None:
            continue
        row = r._asdict()
        row.pop("Index", None)
        row["value"] = float(r.value) * k
        row["currency"] = target
        row["source_ref"] = f"converted from {r.currency} at {k:.8g} ({'average' if kind in ('flow', 'per_share') else 'closing' if kind == 'stock' else 'none'} rate)"
        out.append(row)
    nb = StatementBook(pd.DataFrame(out)) if out else None
    return {"book": nb, "converted": len(out), "unconverted": bad, "target": target}


def translation_difference(net_income_local: float, change_in_equity_local: float, avg_rate_per_usd: float, opening_rate: float, closing_rate: float, target_per_usd: float = 1.0) -> dict:
    """The cumulative-translation-adjustment mechanism for one year in a simple case with no flows other than net income: equity_open + NI = equity_close in local currency. Translating the opening equity at the
    opening rate, net income at the average rate and closing equity at the closing rate leaves a residual: the CTA, equal to the change in value of the opening equity plus the part of net income that
    moved between the average and the closing rate."""
    for n, v in (("avg", avg_rate_per_usd), ("opening", opening_rate), ("closing", closing_rate), ("target", target_per_usd)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{n} rate must be a positive number")
    eq_open_local = change_in_equity_local - net_income_local
    open_t = eq_open_local / opening_rate * target_per_usd
    ni_t = net_income_local / avg_rate_per_usd * target_per_usd
    close_t = change_in_equity_local / closing_rate * target_per_usd
    return {"equity_open": open_t, "net_income": ni_t, "equity_close": close_t, "cta": close_t - open_t - ni_t}


def growth_decomposition(v0: float, v1: float, rate0: float, rate1: float) -> dict:
    """Growth of an amount in presentation currency split into local-currency growth and the currency effect: (1 + reported) = (1 + local)(1 + fx), with rates in presentation-currency units per local unit."""
    for n, v in (("v0", v0), ("v1", v1), ("rate0", rate0), ("rate1", rate1)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{n} must be a positive number")
    local = v1 / v0 - 1
    fx = rate1 / rate0 - 1
    rep = (v1 * rate1) / (v0 * rate0) - 1
    return {"local": local, "fx_effect": fx, "reported": rep, "identity_residual": (1 + local) * (1 + fx) - (1 + rep)}
