"""Accounting-standard differences and the comparability adjustments that can be computed from disclosed figures (S15.1.09).

Two parts. (1) :data:`DIFFERENCES`: where US GAAP, IFRS (and K-IFRS and Singapore's SFRS(I), which are IFRS), Japanese GAAP and Chinese Accounting Standards treat a line differently in a way that moves a
ratio, with the metric affected. WRITTEN FROM THE AUTHOR'S GENERAL KNOWLEDGE OF THE STANDARDS: no standard's text was read in this session, so every row says ``verified: false`` and a cell marked
``?`` is not known to the author. (2) Adjustments that put two firms on one basis using figures the filing discloses (they are exact arithmetic on the inputs; whether the inputs are right is the filing's):

* LIFO to FIFO (inventory + LIFO reserve; cost of revenue - change in reserve; pretax + change; equity + reserve (1 - tax); deferred tax liability + reserve * tax): the balance sheet identity is preserved.
* Capitalised development costs to expensed (IFRS to US-GAAP-like): R&D expense + capitalised - amortisation; operating income lower by the same; intangibles lower by the net capitalised balance.
* Operating leases onto the IFRS 16 basis (US GAAP operating leases): EBITDA + operating lease cost; debt + lease liability.
* Cash-flow classification: interest paid and dividends paid shown in operating or financing; operating cash flow restated to the US GAAP convention (interest paid in operating, dividends in financing).

These are first-order analyst adjustments, not a restatement: tax effects other than the LIFO reserve are not modelled, and nothing is guessed when a disclosure is missing (the adjustment is refused).
"""

from __future__ import annotations

import math

DIFFERENCES = [
    {"topic": "Inventory costing", "us_gaap": "LIFO permitted", "ifrs": "LIFO prohibited (IAS 2)", "j_gaap": "?", "cas": "?", "affects": ["inventory", "cost_of_revenue", "gross_profit", "current_ratio"],
     "adjustment": "lifo_to_fifo", "verified": False},
    {"topic": "Development costs", "us_gaap": "R&D expensed (software after feasibility excepted)", "ifrs": "capitalised once the development criteria are met (IAS 38)", "j_gaap": "expensed as incurred",
     "cas": "development phase capitalised when criteria are met", "affects": ["research_and_development", "intangible_assets", "operating_income", "operating_cash_flow", "capital_expenditure"],
     "adjustment": "capitalised_development", "verified": False},
    {"topic": "Leases (lessee)", "us_gaap": "operating leases: one straight-line lease cost in operating expense (ASC 842); finance leases as IFRS 16", "ifrs": "one model: depreciation of the right-of-use asset plus interest (IFRS 16)",
     "j_gaap": "?", "cas": "?", "affects": ["ebitda", "operating_income", "total_debt", "interest_expense"], "adjustment": "operating_lease", "verified": False},
    {"topic": "Reversal of impairment", "us_gaap": "prohibited for assets held and used", "ifrs": "permitted except for goodwill (IAS 36)", "j_gaap": "?", "cas": "long-lived asset impairment may not be reversed",
     "affects": ["net_income", "ppe", "intangible_assets"], "adjustment": None, "verified": False},
    {"topic": "Goodwill", "us_gaap": "not amortised; impairment test", "ifrs": "not amortised; impairment test", "j_gaap": "amortised over a period of up to 20 years", "cas": "not amortised; impairment test",
     "affects": ["net_income", "goodwill", "operating_income"], "adjustment": None, "verified": False},
    {"topic": "Revaluation of property, plant and equipment", "us_gaap": "prohibited", "ifrs": "permitted as an accounting policy choice (IAS 16)", "j_gaap": "?", "cas": "?", "affects": ["ppe", "shareholders_equity"],
     "adjustment": None, "verified": False},
    {"topic": "Interest and dividends paid in the cash flow statement", "us_gaap": "interest paid in operating; dividends paid in financing", "ifrs": "interest and dividends paid: operating or financing (policy choice, IAS 7)",
     "j_gaap": "?", "cas": "?", "affects": ["operating_cash_flow", "financing_cash_flow", "free_cash_flow"], "adjustment": "cash_flow_classification", "verified": False},
    {"topic": "Income statement subtotals", "us_gaap": "no 'extraordinary items' (eliminated in 2015)", "ifrs": "no 'extraordinary items'", "j_gaap": "ordinary income and extraordinary gains/losses are shown", "cas": "?",
     "affects": ["operating_income", "income_before_tax"], "adjustment": None, "verified": False},
]
STANDARD_ALIASES = {"US GAAP": "us_gaap", "IFRS": "ifrs", "K-IFRS": "ifrs", "SFRS(I)": "ifrs", "J-GAAP": "j_gaap", "CAS": "cas", "ASBE": "cas"}


def differences(standards: list[str] | None = None) -> dict:
    """The difference table, optionally restricted to the columns of the standards asked for (``US GAAP``, ``IFRS``, ``K-IFRS``, ``SFRS(I)``, ``J-GAAP``, ``CAS``)."""
    cols = None
    if standards is not None:
        bad = [s for s in standards if s not in STANDARD_ALIASES]
        if bad:
            raise ValueError(f"unknown standard {bad[0]!r}; known: {sorted(STANDARD_ALIASES)}")
        cols = sorted({STANDARD_ALIASES[s] for s in standards})
    rows = []
    for d in DIFFERENCES:
        r = {k: v for k, v in d.items() if cols is None or k in ("topic", "affects", "adjustment", "verified") or k in cols}
        rows.append(r)
    return {"rows": rows, "verified": False, "note": "From general knowledge of the standards; no standard text was read in this session. '?' means not known to the author."}


def _num(name, v, nonneg=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a finite number")
    if nonneg and v < 0:
        raise ValueError(f"{name} must not be negative")
    return float(v)


def lifo_to_fifo(inventory, cost_of_revenue, pretax_income, equity, lifo_reserve, lifo_reserve_prior, tax_rate) -> dict:
    """FIFO-equivalent figures from the LIFO reserve disclosed in the notes. Raises when an input is missing or the reserve is negative."""
    inv, cogs, pti, eq = (_num(n, v) for n, v in (("inventory", inventory), ("cost_of_revenue", cost_of_revenue), ("pretax_income", pretax_income), ("equity", equity)))
    r1, r0, t = _num("lifo_reserve", lifo_reserve, True), _num("lifo_reserve_prior", lifo_reserve_prior, True), _num("tax_rate", tax_rate, True)
    if t > 0.6:
        raise ValueError("tax_rate must be between 0 and 0.6")
    d = r1 - r0
    return {"inventory": inv + r1, "cost_of_revenue": cogs - d, "gross_profit_change": d, "pretax_income": pti + d, "equity": eq + r1 * (1 - t), "deferred_tax_liability_added": r1 * t,
            "assets_added": r1, "balance_check": r1 - (r1 * (1 - t) + r1 * t)}


def capitalised_development(rd_expense, capitalised, amortisation, operating_income, intangibles, net_capitalised_balance) -> dict:
    """IFRS-style statements put on the US-GAAP-like basis in which development is expensed. All inputs from the notes."""
    rd, cap, am, oi, ia, bal = (_num(n, v) for n, v in (("rd_expense", rd_expense), ("capitalised", capitalised), ("amortisation", amortisation), ("operating_income", operating_income),
                                                       ("intangibles", intangibles), ("net_capitalised_balance", net_capitalised_balance)))
    if cap < 0 or am < 0 or bal < 0:
        raise ValueError("capitalised, amortisation and net_capitalised_balance must not be negative")
    delta = cap - am
    return {"research_and_development": rd + delta, "operating_income": oi - delta, "intangible_assets": ia - bal, "investing_outflow_reclassified_to_operating": cap}


def operating_lease(ebitda, operating_lease_cost, total_debt, operating_lease_liability) -> dict:
    """US GAAP operating leases brought onto the IFRS 16 basis: lease cost leaves EBITDA, the liability joins debt."""
    e, c, d, l = (_num(n, v) for n, v in (("ebitda", ebitda), ("operating_lease_cost", operating_lease_cost), ("total_debt", total_debt), ("operating_lease_liability", operating_lease_liability)))
    if c < 0 or l < 0:
        raise ValueError("lease cost and liability must not be negative")
    return {"ebitda": e + c, "total_debt": d + l, "leverage_before": d / e if e > 0 else None, "leverage_after": (d + l) / (e + c) if e + c > 0 else None}


def cash_flow_classification(operating_cash_flow, financing_cash_flow, interest_paid, dividends_paid, interest_in_operating: bool, dividends_in_operating: bool) -> dict:
    """Operating and financing cash flow on the US GAAP convention (interest paid in operating, dividends paid in financing); the sum is unchanged."""
    o, f = _num("operating_cash_flow", operating_cash_flow), _num("financing_cash_flow", financing_cash_flow)
    i, dv = _num("interest_paid", interest_paid, True), _num("dividends_paid", dividends_paid, True)
    if not isinstance(interest_in_operating, bool) or not isinstance(dividends_in_operating, bool):
        raise ValueError("interest_in_operating and dividends_in_operating must be true or false")
    o2, f2 = o, f
    if not interest_in_operating:
        o2 -= i
        f2 += i
    if dividends_in_operating:
        o2 += dv
        f2 -= dv
    return {"operating_cash_flow": o2, "financing_cash_flow": f2, "total_unchanged": (o2 + f2) - (o + f)}
