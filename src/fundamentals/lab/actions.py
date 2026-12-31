"""Corporate-action reconciliation of fundamentals (S15.1.12): splits against share counts and per-share figures, as known on a date.

A split ratio ``r`` (shares after per share before: 4.0 for a four-for-one) divides every per-share amount and multiplies every share count dated BEFORE the effective date. A per-share figure from a filing
is on the share basis of that filing; to compare it with a later price or a later filing it must be put on the later basis, using only splits that had taken effect by the research date (``as_of``): a split
after ``as_of`` is not known and is ignored (tested by rewriting the future). Tools:

``cumulative_ratio``   product of the split ratios with ``start < effective date <= end``;
``adjust_per_share`` / ``adjust_shares``   restate to the basis of ``as_of``;
``reconcile_shares``   for consecutive annual statements, compare the change in shares outstanding with the splits between the period ends: a change that equals a known split is explained, a change near
                       a usual ratio with no recorded split is a candidate split NOT RECORDED, anything else beyond the buyback/issuance tolerance is unexplained;
``eps_check``          net income / weighted shares against reported EPS (a mismatch beyond tolerance means a unit or a split-basis error);
``market_cap``         unadjusted price times the filing's share count put on the price date's basis: the error the platform's own corporate-action module describes (a close after a split against a pre-split count).
Detection of splits from price data is the existing :func:`src.fundamentals.corporate_actions.detect`; mergers, spin-offs and rights issues change the company, not the share count, and are not handled.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..corporate_actions import USUAL
from .book import StatementBook, ts


class ActionError(ValueError):
    pass


def _splits(splits) -> list[tuple[pd.Timestamp, float]]:
    out = []
    for s in splits or []:
        if not isinstance(s, dict) or "date" not in s or "ratio" not in s:
            raise ActionError("each split needs date and ratio")
        r = s["ratio"]
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0 or r == 1:
            raise ActionError("a split ratio must be a positive number other than 1 (4 for a four-for-one split, 0.1 for a one-for-ten reverse split)")
        out.append((ts(s["date"]), float(r)))
    return sorted(out)


def cumulative_ratio(splits, start, end) -> float:
    a, b = ts(start), ts(end)
    r = 1.0
    for d, x in _splits(splits):
        if a < d <= b:
            r *= x
    return r


def adjust_per_share(value: float, period_end, as_of, splits) -> float:
    """A per-share amount of the period ending ``period_end`` on the share basis at ``as_of`` (splits effective in (period_end, as_of] only)."""
    return float(value) / cumulative_ratio(splits, period_end, as_of)


def adjust_shares(shares: float, period_end, as_of, splits) -> float:
    return float(shares) * cumulative_ratio(splits, period_end, as_of)


def _nearest_usual(x: float) -> float | None:
    best = min(USUAL, key=lambda u: abs(math.log(x / u)))
    return best if abs(math.log(x / best)) <= 0.05 else None


def reconcile_shares(book: StatementBook, day, ticker: str, splits, drift_tolerance: float = 0.10) -> dict:
    """See the module docstring. ``drift_tolerance`` is the largest change in shares outstanding (after removing known splits) treated as ordinary buybacks and issuance."""
    if isinstance(drift_tolerance, bool) or not isinstance(drift_tolerance, (int, float)) or not 0 <= drift_tolerance <= 1:
        raise ActionError("drift_tolerance must be between 0 and 1")
    research_day = ts(day)                                                                              # the gate first: a zone-less clock text is refused, an aware one is converted to UTC
    sp = [s for s in _splits(splits) if s[0] <= research_day]                                               # a split after the research day is not known
    w = book.wide(day, "FY", [ticker])
    if w.empty or "shares_outstanding" not in w.columns:
        raise ActionError("no annual shares outstanding public for that company")
    s = w["shares_outstanding"].droplevel(0).dropna().sort_index()
    rows = []
    for a, b in zip(s.index[:-1], s.index[1:]):
        known = cumulative_ratio([{"date": d, "ratio": r} for d, r in sp], a, b)
        change = float(s[b] / s[a])
        after = change / known
        if abs(known - 1) > 1e-12 and abs(after - 1) <= drift_tolerance:
            status = "explained_by_split"
        elif abs(known - 1) <= 1e-12 and abs(change - 1) <= drift_tolerance:
            status = "no_action"
        else:
            cand = _nearest_usual(change / known) if abs(change / known - 1) > drift_tolerance else None
            status = "possible_unrecorded_split" if cand else "unexplained"
        rows.append({"from": str(a.date()), "to": str(b.date()), "shares_change": change, "known_split_ratio": known, "change_after_known_splits": after, "status": status,
                     "candidate_ratio": _nearest_usual(change / known) if status == "possible_unrecorded_split" else None})
    return {"ticker": ticker, "as_of": str(ts(day).date()), "rows": rows, "unexplained": sum(r["status"] in ("unexplained", "possible_unrecorded_split") for r in rows)}


def eps_check(book: StatementBook, day, ticker: str, tolerance: float = 0.05) -> dict:
    """Net income divided by diluted weighted shares (shares outstanding when the weighted count is absent) against reported diluted EPS, per annual period."""
    w = book.wide(day, "FY", [ticker])
    rows = []
    for (tk, end), r in w.iterrows():
        eps, ni = r.get("eps_diluted"), r.get("net_income_attributable") if pd.notna(r.get("net_income_attributable", np.nan)) else r.get("net_income")
        sh = r.get("weighted_avg_shares_diluted") if pd.notna(r.get("weighted_avg_shares_diluted", np.nan)) else r.get("shares_outstanding")
        if any(pd.isna(x) for x in (eps, ni, sh)) or sh == 0 or eps == 0:
            rows.append({"period_end": str(end.date()), "status": "not_testable"})
            continue
        implied = ni / sh
        rel = abs(implied - eps) / max(abs(eps), 1e-12)
        rows.append({"period_end": str(end.date()), "status": "pass" if rel <= tolerance else "fail", "reported_eps": float(eps), "implied_eps": float(implied), "relative": float(rel)})
    return {"ticker": ticker, "rows": rows}


def market_cap(price: float, price_day, shares: float, shares_period_end, splits) -> dict:
    """Market capitalisation from an UNADJUSTED close and a filing's share count: the count is put on the price date's share basis first."""
    p = ts(price_day)
    if isinstance(price, bool) or not isinstance(price, (int, float)) or not price > 0:
        raise ActionError("price must be positive")
    k = cumulative_ratio(splits, shares_period_end, p)
    return {"market_cap": float(price) * float(shares) * k, "share_basis_ratio": k, "naive_market_cap": float(price) * float(shares), "error_if_ignored": 1.0 - 1.0 / k}
