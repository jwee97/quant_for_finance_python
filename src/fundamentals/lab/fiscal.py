"""Fiscal period alignment (S15.1.08) and annual / quarterly / interim reporting (S15.1.02).

Companies' fiscal years end in different months; a cross-sectional study must compare like periods. Three tools, all point-in-time:

``align``               a period end -> fiscal year, fiscal quarter, calendar quarter (a 52/53-week year ending a few days before or after a month end belongs to that month: the platform's
                        :func:`importer.periods.nominal_month` rule) with the labelling convention of the fiscal year (named by the year in which it ENDS, the SEC/IFRS usual convention);
``calendarize_*``       flows over a calendar year as the month-weighted sum of the fiscal years that overlap it (each fiscal year's flow assumed uniform across its months: an ASSUMPTION; seasonal
                        businesses break it), stocks at a calendar date by linear interpolation in time between the two bracketing balance sheets. The result is usable only from the day the LATER
                        of the contributing filings was public (a calendar year that ends December 2020 for a March year end needs the statements of March 2021): no look-ahead;
``standalone_quarters`` cumulative year-to-date figures (Q1, H1, nine months Q3YTD, full year FY) differenced into standalone quarters with the platform's :func:`quarters.decumulate`, the date each becomes
                        public (the latest filing among its inputs), and the exact check that the four quarters add to the year. A half-year reporter (H1 and FY only) yields H2 and no quarters.

``reporting_frequency`` reports annual, semi-annual or quarterly by what is held. Interim periods are never annualised here.
"""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from ..importer import periods as ip
from ..quarters import decumulate
from .book import StatementBook, ts
from src.utils.timeparse import as_timestamp


def month_index(year: int, month: int) -> int:
    return year * 12 + month - 1


def align(period_end, year_end_month: int | None = None) -> dict:
    """Fiscal year (named by the year it ends in), fiscal quarter 1-4, calendar quarter and nominal month of a period end. ``year_end_month`` None means a December year end."""
    e = ts(period_end).date()
    if year_end_month is not None and not (isinstance(year_end_month, int) and not isinstance(year_end_month, bool) and 1 <= year_end_month <= 12):
        raise ValueError("year_end_month must be a whole number 1..12")
    y, m = ip.nominal_month(e)
    return {"period_end": str(e), "nominal_month": [y, m], "fiscal_year": ip.fiscal_year_of(e, year_end_month), "fiscal_quarter": ip.fiscal_quarter_of(e, year_end_month),
            "calendar_year": y, "calendar_quarter": (m - 1) // 3 + 1, "year_end_month": year_end_month or 12}


def year_end_month_of(period_ends) -> int:
    """The fiscal year end month of a company: the most common nominal month of its annual period ends."""
    months = [ip.nominal_month(ts(e).date())[1] for e in period_ends]
    if not months:
        raise ValueError("no annual period ends")
    return int(pd.Series(months).mode().iloc[0])


def calendarize_flow(rows: list[dict], cal_year: int) -> dict:
    """``rows``: annual flows ``{period_end, value, available_at}`` of ONE company (twelve months each, ending on a month end). Returns the flow over calendar ``cal_year`` as the month-weighted sum, the weights,
    and ``known_from`` (the latest contributing ``available_at``). Refuses when a contributing fiscal year is not held rather than renormalising."""
    if not rows:
        raise ValueError("no annual rows")
    lo, hi = month_index(cal_year, 1), month_index(cal_year, 12)
    used, total, known = [], 0.0, None
    for r in sorted(rows, key=lambda r: ts(r["period_end"])):
        y, m = ip.nominal_month(ts(r["period_end"]).date())
        end = month_index(y, m)
        start = end - 11
        overlap = max(0, min(end, hi) - max(start, lo) + 1)
        if overlap:
            used.append({"period_end": str(ts(r["period_end"]).date()), "months": overlap, "weight": overlap / 12.0, "value": float(r["value"])})
            total += overlap / 12.0 * float(r["value"])
            known = ts(r["available_at"]) if known is None else max(known, ts(r["available_at"]))
    covered = sum(u["months"] for u in used)
    if covered != 12:
        raise ValueError(f"calendar {cal_year} is covered for {covered} of 12 months by the fiscal years held: a missing neighbouring fiscal year (or a year that is not twelve months) makes the calendar year unavailable")
    return {"cal_year": cal_year, "value": total, "weights": used, "known_from": str(known.date()), "assumption": "each fiscal year's flow is spread uniformly over its twelve months"}


def calendarize_stock(rows: list[dict], at) -> dict:
    """A balance-sheet item at calendar date ``at``, linearly interpolated in time between the two balance sheets that bracket it (exactly the balance when ``at`` is a period end)."""
    d = ts(at)
    pts = sorted(((ts(r["period_end"]), float(r["value"]), ts(r["available_at"])) for r in rows), key=lambda t: t[0])
    for e, v, a in pts:
        if e == d:
            return {"at": str(d.date()), "value": v, "interpolated": False, "known_from": str(a.date())}
    before = [p for p in pts if p[0] < d]
    after = [p for p in pts if p[0] > d]
    if not before or not after:
        raise ValueError("the date is not bracketed by two balance sheets: a stock is not extrapolated")
    (e0, v0, a0), (e1, v1, a1) = before[-1], after[0]
    w = (d - e0).days / (e1 - e0).days
    return {"at": str(d.date()), "value": (1 - w) * v0 + w * v1, "interpolated": True, "weight_on_later": w, "known_from": str(max(a0, a1).date()),
            "assumption": "the item moves linearly between the two balance sheets"}


def calendarize_book(book: StatementBook, day, metric: str, kind: str = "flow", tickers=None, cal_years=None) -> pd.DataFrame:
    """Calendar-year panel (index calendar year, columns tickers) of one metric from the annual statements public on ``day``, plus ``known_from`` per cell. Cells that cannot be built are NaN."""
    if kind not in ("flow", "stock"):
        raise ValueError("kind must be flow or stock")
    f = book.as_of(day, ["FY"], tickers, [metric])
    out, known = {}, {}
    for tk, g in f.groupby("ticker"):
        rows = [{"period_end": r.period_end, "value": r.value, "available_at": r.available_at} for r in g.itertuples()]
        years = sorted({ip.nominal_month(r["period_end"].date())[0] for r in rows})
        want = cal_years if cal_years is not None else range(years[0] - 1, years[-1] + 2)
        for cy in want:
            try:
                if kind == "flow":
                    r = calendarize_flow(rows, cy)
                else:
                    r = calendarize_stock(rows, as_timestamp(year=cy, month=12, day=31))
                out[(cy, tk)], known[(cy, tk)] = r["value"], r["known_from"]
            except ValueError:
                continue
    if not out:
        return pd.DataFrame()
    s = pd.Series(out).unstack()
    s.attrs["known_from"] = pd.Series(known).unstack()
    return s


def standalone_quarters(book: StatementBook, day, ticker: str, metric: str) -> dict:
    """Standalone quarters of one flow from cumulative figures labelled Q1, H1, Q3YTD and FY, per fiscal year, as public on ``day``; each derived quarter carries ``available_from`` and its derivation. Also
    ``closure``: the sum of the quarters against the year, per fiscal year where all four exist."""
    f = book.as_of(day, ["Q1", "H1", "Q3YTD", "FY"], [ticker], [metric])
    if f.empty:
        return {"ticker": ticker, "metric": metric, "years": {}}
    ye = year_end_month_of(f[f["fiscal_period"] == "FY"]["period_end"]) if (f["fiscal_period"] == "FY").any() else None
    years: dict = {}
    for r in f.itertuples():
        fy = ip.fiscal_year_of(r.period_end.date(), ye)
        years.setdefault(fy, {})[r.fiscal_period] = {"value": float(r.value), "period_end": str(r.period_end.date()), "filing_date": str(r.available_at.date()), "vintage": int(r.vintage)}
    out = {}
    for fy, cum in sorted(years.items()):
        q = decumulate(cum)
        entry = {"quarters": q}
        if all(k in q for k in ("Q1", "Q2", "Q3", "Q4")) and "FY" in cum:
            tot = sum(q[k]["value"] for k in ("Q1", "Q2", "Q3", "Q4"))
            entry["closure"] = {"sum_quarters": tot, "year": cum["FY"]["value"], "residual": tot - cum["FY"]["value"]}
        out[fy] = entry
    return {"ticker": ticker, "metric": metric, "year_end_month": ye, "years": out}


def ttm(book: StatementBook, day, ticker: str, metric: str) -> dict:
    """Trailing twelve months as of ``day``: the latest four consecutive standalone quarters whose every input was public by then (never the year-to-date mistaken for a quarter)."""
    sq = standalone_quarters(book, day, ticker, metric)
    pts = []
    for fy, e in sq["years"].items():
        for name, q in e["quarters"].items():
            if name in ("Q1", "Q2", "Q3", "Q4") and q["available_from"]:
                pts.append((q["period_end"], name, q["value"], q["available_from"]))
    pts.sort()
    if len(pts) < 4:
        return {"ticker": ticker, "metric": metric, "value": None, "reason": "fewer than four standalone quarters are public"}
    last = pts[-4:]
    gaps = [(as_timestamp(last[i + 1][0]) - as_timestamp(last[i][0])).days for i in range(3)]
    if any(not 75 <= g <= 110 for g in gaps):
        return {"ticker": ticker, "metric": metric, "value": None, "reason": f"the last four quarters are not consecutive (gaps {gaps} days)"}
    return {"ticker": ticker, "metric": metric, "value": float(sum(p[2] for p in last)), "quarters": [p[0] for p in last], "known_from": max(p[3] for p in last)}


def reporting_frequency(book: StatementBook, ticker: str) -> dict:
    """annual / semi-annual / quarterly, from the period labels held for the company (``H1`` or ``H2`` without ``Q1`` means semi-annual)."""
    held = set(book.frame[book.frame["ticker"] == ticker]["fiscal_period"])
    if not held:
        raise ValueError(f"no periods held for {ticker}")
    if held & {"Q1", "Q2", "Q3", "Q4", "Q3YTD"}:
        kind = "quarterly"
    elif held & {"H1", "H2"}:
        kind = "semi-annual"
    else:
        kind = "annual"
    return {"ticker": ticker, "frequency": kind, "periods_held": sorted(held), "interim_periods_per_year": {"annual": 0, "semi-annual": 1, "quarterly": 3}[kind]}


def month_name(m: int) -> str:
    return calendar.month_abbr[m]
