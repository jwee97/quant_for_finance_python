"""Segment reporting (S15.1.11): a point-in-time segment book, reconciliation to the consolidated statements, concentration and growth with restatement ("recast") handling.

Segment data are not in the platform's canonical store, so segments live in their own book of typed or uploaded records ``{ticker, period_end, segment, kind, metric, value, filed, vintage}``
(``kind``: ``operating``, ``corporate`` or ``eliminations`` rows are summed to the consolidated total; ``geographic`` and ``customer`` are other cuts and are not mixed with operating segments).
``as_of(day)`` keeps the latest vintage public by ``day``: a company that recasts its segments after a reorganisation files the prior years again under a new vintage, so growth rates have two readings
(the prior year as first reported, and as recast in the current filing); :func:`growth` reports both, because the first compares different definitions. Reconciliation: the operating segments plus corporate
and eliminations must equal the consolidated total from the statement book within a tolerance (:func:`reconcile`); a gap is reported, never plugged.

A customer above 10% of revenue is disclosed under SFAS 131 / ASC 280 (confirmed in a secondary source, Cohen and Frazzini 2008's description); :func:`customers` reads such disclosures and measures concentration.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .book import StatementBook, ts
from src.utils.timeparse import as_timestamp

KINDS = ("operating", "corporate", "eliminations", "geographic", "customer")
METRICS = ("revenue", "operating_income", "total_assets", "capital_expenditure", "depreciation_amortization")
CONSOLIDATED_CODE = {"revenue": "revenue", "operating_income": "operating_income", "total_assets": "total_assets", "capital_expenditure": "capital_expenditure",
                     "depreciation_amortization": "depreciation_amortization"}


class SegmentError(ValueError):
    pass


class SegmentBook:
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    @classmethod
    def from_records(cls, records: list[dict]) -> "SegmentBook":
        rows = []
        for k, r in enumerate(records):
            if not isinstance(r, dict):
                raise SegmentError(f"record {k} is not an object")
            for need in ("ticker", "period_end", "segment", "metric", "value", "filed"):
                if need not in r:
                    raise SegmentError(f"record {k} lacks {need!r}")
            kind = r.get("kind", "operating")
            if kind not in KINDS:
                raise SegmentError(f"record {k}: kind must be one of {list(KINDS)}")
            if r["metric"] not in METRICS:
                raise SegmentError(f"record {k}: metric must be one of {list(METRICS)}")
            v = r["value"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise SegmentError(f"record {k}: value must be a finite number")
            end, filed = ts(r["period_end"]), ts(r["filed"])
            if filed < end:
                raise SegmentError(f"record {k}: filed {filed.date()} is before the period end {end.date()}")
            rows.append({"ticker": str(r["ticker"]), "period_end": end, "segment": str(r["segment"]), "kind": kind, "metric": r["metric"], "value": float(v), "available_at": filed + pd.Timedelta(days=1),
                         "vintage": int(r.get("vintage", 0))})
        if not rows:
            raise SegmentError("no records")
        return cls(pd.DataFrame(rows))

    def as_of(self, day, ticker=None) -> pd.DataFrame:
        f = self.frame[self.frame["available_at"] <= ts(day)]
        if ticker is not None:
            f = f[f["ticker"] == ticker]
        if f.empty:
            return f
        f = f.sort_values(["ticker", "period_end", "kind", "segment", "metric", "vintage", "available_at"])
        return f.drop_duplicates(["ticker", "period_end", "kind", "segment", "metric"], keep="last").reset_index(drop=True)


def reconcile(segs: SegmentBook, book: StatementBook, day, ticker: str, period_end, tolerance: float = 0.005) -> dict:
    """Operating segments + corporate + eliminations against the consolidated line, per metric, as public on ``day``. ``status``: pass, fail or not_testable (a side is absent)."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 <= tolerance <= 0.5:
        raise SegmentError("tolerance must be between 0 and 0.5")
    s = segs.as_of(day, ticker)
    s = s[(s["period_end"] == ts(period_end)) & s["kind"].isin(["operating", "corporate", "eliminations"])]
    w = book.wide(day, "FY", [ticker])
    out = []
    for m in METRICS:
        part = s[s["metric"] == m]
        cons = None
        if not w.empty and (ticker, ts(period_end)) in w.index and CONSOLIDATED_CODE[m] in w.columns:
            v = w.loc[(ticker, ts(period_end)), CONSOLIDATED_CODE[m]]
            cons = None if pd.isna(v) else float(v)
        if part.empty or cons is None:
            out.append({"metric": m, "status": "not_testable", "segment_sum": None if part.empty else float(part["value"].sum()), "consolidated": cons})
            continue
        tot = float(part["value"].sum())
        res = tot - cons
        rel = abs(res) / max(abs(cons), 1.0)
        out.append({"metric": m, "status": "pass" if rel <= tolerance else "fail", "segment_sum": tot, "consolidated": cons, "residual": res, "relative": rel, "tolerance": tolerance,
                    "segments": sorted(set(part["segment"]))})
    return {"ticker": ticker, "period_end": str(ts(period_end).date()), "as_of": str(ts(day).date()), "checks": out}


def concentration(segs: SegmentBook, day, ticker: str, period_end, metric: str = "revenue") -> dict:
    """Shares, Herfindahl index, the effective number of segments (1/HHI) and the largest share, for the operating segments (positive values only for shares; negatives are reported separately)."""
    s = segs.as_of(day, ticker)
    s = s[(s["period_end"] == ts(period_end)) & (s["kind"] == "operating") & (s["metric"] == metric)]
    if s.empty:
        raise SegmentError("no operating segments of that metric are public on that day")
    pos = s[s["value"] > 0]
    tot = float(pos["value"].sum())
    if tot <= 0:
        raise SegmentError("the positive segment values sum to zero")
    shares = (pos.set_index("segment")["value"] / tot)
    hhi = float((shares ** 2).sum())
    return {"metric": metric, "shares": {k: float(v) for k, v in shares.items()}, "hhi": hhi, "effective_segments": 1.0 / hhi, "largest": float(shares.max()),
            "negative_segments": {r.segment: float(r.value) for r in s[s["value"] <= 0].itertuples()}}


def growth(segs: SegmentBook, day, ticker: str, segment: str, metric: str = "revenue") -> dict:
    """Year-on-year growth of one segment's latest period public on ``day``: against the prior year AS FIRST REPORTED (vintage 0) and AS RECAST in the latest filing. They differ when segments were re-defined."""
    f = segs.frame[(segs.frame["ticker"] == ticker) & (segs.frame["segment"] == segment) & (segs.frame["metric"] == metric) & (segs.frame["kind"] == "operating") & (segs.frame["available_at"] <= ts(day))]
    if f.empty:
        raise SegmentError("no such segment public on that day")
    ends = sorted(f["period_end"].unique())
    if len(ends) < 2:
        raise SegmentError("two periods are needed")
    cur_end, prev_end = ends[-1], ends[-2]
    cur = f[f["period_end"] == cur_end].sort_values("vintage").iloc[-1]
    prev = f[f["period_end"] == prev_end].sort_values("vintage")
    first, recast = float(prev.iloc[0]["value"]), float(prev.iloc[-1]["value"])
    out = {"current_period": str(as_timestamp(cur_end).date()), "prior_period": str(as_timestamp(prev_end).date()), "current": float(cur["value"]), "prior_as_first_reported": first, "prior_as_recast": recast,
           "recast": bool(len(prev) > 1)}
    out["growth_as_first_reported"] = float(cur["value"]) / first - 1 if first > 0 else None
    out["growth_as_recast"] = float(cur["value"]) / recast - 1 if recast > 0 else None
    return out


def customers(records: list[dict]) -> dict:
    """Customer concentration from disclosed ``[{customer, share}]`` (share of the company's revenue in [0, 1]): total disclosed share, the largest, the HHI over disclosed customers and a note when the disclosed
    shares exceed one (an inconsistent disclosure)."""
    if not isinstance(records, list) or not records:
        raise SegmentError("customers must be a non-empty list of {customer, share}")
    names, sh = [], []
    for r in records:
        if not isinstance(r, dict) or "customer" not in r or "share" not in r:
            raise SegmentError("each customer needs customer and share")
        v = r["share"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= float(v) <= 1:
            raise SegmentError("share must be a number in [0, 1]")
        names.append(str(r["customer"]))
        sh.append(float(v))
    a = np.array(sh)
    return {"customers": dict(zip(names, sh)), "disclosed_share": float(a.sum()), "largest": float(a.max()), "hhi_disclosed": float((a ** 2).sum()), "inconsistent": bool(a.sum() > 1 + 1e-9)}
