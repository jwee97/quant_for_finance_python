"""Helpers of the independent verification tests of the Fundamentals Lab (S15). Nothing here imports the lab's own formulas: references are written from scratch."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rec(ticker, end, metric, value, filed, **kw):
    return {"ticker": ticker, "period_end": end, "metric": metric, "value": value, "filed": filed, **kw}


def filing(ticker, end, filed, values: dict, **kw):
    """All the lines of one annual filing as typed records."""
    return [rec(ticker, end, m, v, filed, **kw) for m, v in values.items()]


def auc_pairs(scores, labels) -> float:
    """AUC by brute force over all (positive, negative) pairs; ties count one half."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def beneish_reference(cur: dict, prev: dict, tata: str = "cashflow") -> dict:
    """The eight index variables and the score from the published definitions, written out line by line (Beneish 1999: DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI, TATA)."""
    dsri = (cur["accounts_receivable"] / cur["revenue"]) / (prev["accounts_receivable"] / prev["revenue"])
    gm_c = (cur["revenue"] - cur["cost_of_revenue"]) / cur["revenue"]
    gm_p = (prev["revenue"] - prev["cost_of_revenue"]) / prev["revenue"]
    gmi = gm_p / gm_c
    aq_c = 1 - (cur["current_assets"] + cur["ppe"]) / cur["total_assets"]
    aq_p = 1 - (prev["current_assets"] + prev["ppe"]) / prev["total_assets"]
    aqi = aq_c / aq_p
    sgi = cur["revenue"] / prev["revenue"]
    dep_c = cur["depreciation_amortization"] / (cur["depreciation_amortization"] + cur["ppe"])
    dep_p = prev["depreciation_amortization"] / (prev["depreciation_amortization"] + prev["ppe"])
    depi = dep_p / dep_c
    sgai = (cur["selling_general_admin"] / cur["revenue"]) / (prev["selling_general_admin"] / prev["revenue"])
    lvgi = ((cur["current_liabilities"] + cur["long_term_debt"]) / cur["total_assets"]) / ((prev["current_liabilities"] + prev["long_term_debt"]) / prev["total_assets"])
    if tata == "cashflow":
        ta = (cur["net_income"] - cur["operating_cash_flow"]) / cur["total_assets"]
    else:
        ta = ((cur["current_assets"] - prev["current_assets"]) - (cur["cash_and_equivalents"] - prev["cash_and_equivalents"])
              - ((cur["current_liabilities"] - prev["current_liabilities"]) - (cur["short_term_debt"] - prev["short_term_debt"])) - cur["depreciation_amortization"]) / cur["total_assets"]
    m = -4.84 + 0.920 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi + 0.115 * depi - 0.172 * sgai + 4.679 * ta - 0.327 * lvgi
    return {"DSRI": dsri, "GMI": gmi, "AQI": aqi, "SGI": sgi, "DEPI": depi, "SGAI": sgai, "TATA": ta, "LVGI": lvgi, "m": m}


def balanced_year(scale=1000.0, **over) -> dict:
    """One consistent annual statement set (assets = liabilities + equity; gross profit; pretax - tax = net income; fcf; debt)."""
    v = dict(revenue=scale * 10, cost_of_revenue=scale * 6, gross_profit=scale * 4, selling_general_admin=scale * 1.5, operating_income=scale * 2.2, interest_expense=scale * 0.2,
             income_before_tax=scale * 2.0, income_tax=scale * 0.5, net_income=scale * 1.5, cash_and_equivalents=scale * 2, accounts_receivable=scale * 1.5, inventory=scale * 1,
             current_assets=scale * 5, ppe=scale * 6, total_assets=scale * 12, accounts_payable=scale * 1, current_liabilities=scale * 3, short_term_debt=scale * 1, long_term_debt=scale * 3,
             total_debt=scale * 4, total_liabilities=scale * 7, shareholders_equity=scale * 5, operating_cash_flow=scale * 2.5, capital_expenditure=scale * 1, free_cash_flow=scale * 1.5,
             depreciation_amortization=scale * 0.6, shares_outstanding=scale * 0.1, retained_earnings=scale * 3, dividends_paid=scale * 0.4)
    v.update(over)
    return v
