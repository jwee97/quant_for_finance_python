"""Economic profit, ROIC versus WACC, peer-relative valuation, reverse DCF, sum-of-the-parts and segment-level valuation (S15.2.15 to S15.2.20).

VALUATIONS ARE CONDITIONAL STATEMENTS, NOT FORECASTS: each output is the value implied by the stated inputs (discount rate, growth, multiples) and every such input is the caller's assumption, labelled
as such in the result. Nothing here is calibrated to a market and no claim is made that any of these values predicts a return.

* Invested capital, financing approach: equity + minority interest + preferred + total debt - cash. Operating approach: (current assets - cash) - (current liabilities - short-term debt) + PPE + goodwill +
  intangibles; the two differ by the 'other' net operating items the canonical vocabulary does not hold, reported as ``reconciliation_gap``.
* NOPAT = EBIT (1 - t). ``tax_rate``: a number, or ``effective`` (income tax / pretax income clipped to [0, 0.5], the statutory fallback when pretax income is not positive).
* Economic profit ``EP_t = NOPAT_t - WACC * IC_{t-1}`` and ``ROIC_t = NOPAT_t / IC_{t-1}``, so ``EP_t = (ROIC_t - WACC) * IC_{t-1}`` exactly (checked); invested capital is taken at the START of the year.
* WACC = E/(E+D) ke + D/(E+D) kd (1 - t), ke by CAPM from typed inputs (risk-free rate, beta, equity risk premium) unless given.
* Reverse DCF: the stage-one growth ``g`` of free cash flow for ``N`` years, then a perpetual growth ``g_T``, that equates the DCF to the observed enterprise value (root of a monotone function, bracketed:
  no bracket, no answer). The Gordon limit is checked in the tests.
* Peer-relative valuation: median and trimmed-mean multiples, a leave-one-out regression of ``log multiple`` on growth and margin (the predicted multiple of each peer is made WITHOUT that peer), the
  relative position of the target, and the value the target would have at the peer multiple. Peers with a non-positive denominator are excluded and counted.
* Sum of the parts: segment metric times a low / middle / high multiple, corporate costs capitalised at a multiple, net debt, minorities; the implied conglomerate discount against a market EV.
* Segment-level valuation: the value-driver formula ``V = NOPAT_1 (1 - g / RONIC) / (WACC - g)`` per segment (Miller-Modigliani / McKinsey form; named from memory, not re-read), checked against an explicit
  discounted sum.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize

from .book import StatementBook, ts


class ValuationError(ValueError):
    pass


def _f(name, v, lo=-math.inf, hi=math.inf, strict_lo=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValuationError(f"{name} must be a finite number")
    v = float(v)
    if (v <= lo if strict_lo else v < lo) or v > hi:
        raise ValuationError(f"{name} must be {'above' if strict_lo else 'at least'} {lo:g}" + (f" and at most {hi:g}" if hi < math.inf else ""))
    return v


# ------------------------------------------------------------------------------------------------------------------------------------ WACC, EP, ROIC
def wacc(equity_value, debt_value, tax_rate, cost_of_debt, cost_of_equity=None, risk_free=None, beta=None, equity_risk_premium=None) -> dict:
    e, d = _f("equity_value", equity_value, 0, strict_lo=True), _f("debt_value", debt_value, 0)
    t, kd = _f("tax_rate", tax_rate, 0, 0.6), _f("cost_of_debt", cost_of_debt, 0, 1.0)
    if cost_of_equity is None:
        if None in (risk_free, beta, equity_risk_premium):
            raise ValuationError("give cost_of_equity or all of risk_free, beta and equity_risk_premium")
        ke = _f("risk_free", risk_free, -0.05, 0.5) + _f("beta", beta, -3, 10) * _f("equity_risk_premium", equity_risk_premium, -0.1, 0.5)
        basis = "CAPM: risk_free + beta * equity_risk_premium (typed inputs)"
    else:
        ke, basis = _f("cost_of_equity", cost_of_equity, -0.05, 1.0), "typed cost of equity"
    we = e / (e + d)
    w = we * ke + (1 - we) * kd * (1 - t)
    return {"wacc": w, "cost_of_equity": ke, "weight_equity": we, "after_tax_cost_of_debt": kd * (1 - t), "basis": basis, "assumptions": "all inputs are the caller's; nothing is estimated from data"}


def _tax(row, tax_rate, statutory=0.25):
    if isinstance(tax_rate, (int, float)) and not isinstance(tax_rate, bool):
        return pd.Series(_f("tax_rate", tax_rate, 0, 0.6), index=row.index)
    if tax_rate != "effective":
        raise ValuationError("tax_rate must be a number or 'effective'")
    eff = (row["income_tax"] / row["income_before_tax"]).where(row["income_before_tax"] > 0).clip(0, 0.5)
    return eff.fillna(statutory)


def invested_capital(w: pd.DataFrame) -> pd.DataFrame:
    z = lambda c: w[c].fillna(0.0) if c in w.columns else 0.0
    fin = w["shareholders_equity"] + z("minority_interest") + z("preferred_equity") + w["total_debt"] - w["cash_and_equivalents"]
    out = pd.DataFrame({"ic_financing": fin})
    try:
        op = (w["current_assets"] - w["cash_and_equivalents"]) - (w["current_liabilities"] - w["short_term_debt"]) + w["ppe"] + z("goodwill") + z("intangible_assets")
        out["ic_operating"] = op
        out["reconciliation_gap"] = fin - op
    except KeyError:
        pass
    return out


def economic_profit(book: StatementBook, day, wacc_rate: float, tax_rate="effective", tickers=None) -> pd.DataFrame:
    """Per company-year public on ``day``: NOPAT, beginning invested capital (financing approach), ROIC, the spread to WACC, economic profit, and the identity residual EP - (ROIC - WACC) IC."""
    r = _f("wacc_rate", wacc_rate, 0, 0.5)
    p = book.pairs(day, "FY", tickers)
    if p.empty:
        return pd.DataFrame()
    cur = p[[c for c in p.columns if not c.endswith("_p")]]
    prev = p[[c for c in p.columns if c.endswith("_p")]].rename(columns=lambda c: c[:-2])
    try:
        ic0 = invested_capital(prev)
    except KeyError as e:
        raise ValuationError(f"invested capital needs {e.args[0]}") from None
    try:
        tax = _tax(cur, tax_rate)
        nopat = cur["operating_income"] * (1 - tax)
    except KeyError as e:
        raise ValuationError(f"NOPAT needs {e.args[0]}") from None
    out = pd.DataFrame({"ticker": p["ticker"], "period_end": p["period_end"], "nopat": nopat, "tax_rate_used": tax, "invested_capital_begin": ic0["ic_financing"], "available_at": p["available_at"]})
    out["roic"] = out["nopat"] / out["invested_capital_begin"].where(out["invested_capital_begin"] > 0)
    out["wacc"] = r
    out["spread"] = out["roic"] - r
    out["economic_profit"] = out["nopat"] - r * out["invested_capital_begin"]
    out["identity_residual"] = out["economic_profit"] - out["spread"] * out["invested_capital_begin"]
    out["creates_value"] = out["spread"] > 0
    if "reconciliation_gap" in ic0.columns:
        out["capital_reconciliation_gap"] = ic0["reconciliation_gap"] / ic0["ic_financing"].where(ic0["ic_financing"].abs() > 0)
    return out.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def roic_wacc_sensitivity(nopat: float, invested_capital_begin: float, waccs) -> pd.DataFrame:
    n, ic = _f("nopat", nopat), _f("invested_capital_begin", invested_capital_begin, 0, strict_lo=True)
    ws = [_f("wacc", w, 0, 0.5) for w in waccs]
    return pd.DataFrame({"wacc": ws, "roic": n / ic, "spread": n / ic - np.array(ws), "economic_profit": n - np.array(ws) * ic})


# ------------------------------------------------------------------------------------------------------------------------------------ reverse DCF
def dcf_value(fcf0: float, g: float, r: float, n: int, g_terminal: float) -> float:
    """EV = sum_{t=1..n} fcf0 (1+g)^t / (1+r)^t + fcf0 (1+g)^n (1+g_T) / ((r - g_T) (1+r)^n)."""
    if not r > g_terminal:
        raise ValuationError("the discount rate must exceed the terminal growth rate")
    t = np.arange(1, n + 1)
    stage = fcf0 * np.sum(((1 + g) / (1 + r)) ** t) if n > 0 else 0.0
    tv = fcf0 * (1 + g) ** n * (1 + g_terminal) / ((r - g_terminal) * (1 + r) ** n)
    return float(stage + tv)


def reverse_dcf(enterprise_value: float, fcf0: float, r: float, n: int = 10, g_terminal: float = 0.02, bounds=(-0.5, 1.0)) -> dict:
    ev, f0 = _f("enterprise_value", enterprise_value, 0, strict_lo=True), _f("fcf0", fcf0, 0, strict_lo=True)
    r = _f("discount_rate", r, 0, 0.5)
    gt = _f("g_terminal", g_terminal, -0.05, 0.1)
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 100:
        raise ValuationError("n must be a whole number from 1 to 100")
    if not r > gt:
        raise ValuationError("the discount rate must exceed the terminal growth rate")
    lo, hi = bounds
    fn = lambda g: dcf_value(f0, g, r, n, gt) - ev
    if not (fn(lo) < 0 < fn(hi)):
        raise ValuationError(f"no stage-one growth in [{lo:g}, {hi:g}] reproduces that enterprise value: the market value is outside what this cash flow can justify in that range")
    g = float(optimize.brentq(fn, lo, hi, xtol=1e-14, rtol=1e-14))
    return {"implied_growth": g, "years": n, "terminal_growth": gt, "discount_rate": r, "fcf0": f0, "enterprise_value": ev, "reproduced_value": dcf_value(f0, g, r, n, gt),
            "gordon_growth_equivalent": (ev * r - f0) / (ev + f0), "note": "the growth the market price REQUIRES under these assumptions; it is not a forecast and moves one-for-one with the assumed discount rate"}


def reverse_dcf_from_price(price: float, shares: float, net_debt: float, minority: float, fcf0: float, r: float, n: int = 10, g_terminal: float = 0.02) -> dict:
    ev = _f("price", price, 0, strict_lo=True) * _f("shares", shares, 0, strict_lo=True) + _f("net_debt", net_debt) + _f("minority", minority, 0)
    out = reverse_dcf(ev, fcf0, r, n, g_terminal)
    out["bridge"] = {"market_cap": price * shares, "net_debt": net_debt, "minority": minority}
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ peers
MULTIPLES = {"ev_ebitda": ("ev", "ebitda"), "ev_sales": ("ev", "sales"), "pe": ("market_cap", "net_income"), "pb": ("market_cap", "book_equity")}


def multiples_from_book(book: StatementBook, day, prices: dict, tickers=None) -> pd.DataFrame:
    """Market multiples from statements public on ``day`` and typed prices (price on ``day`` per ticker; shares from the latest annual filing: put on the price date's basis by the caller if a split
    followed). EV = market cap + total debt - cash + minority + preferred. Non-positive denominators give NaN, never a negative multiple."""
    w = book.wide(day, "FY", tickers)
    if w.empty:
        raise ValuationError("nothing public")
    w = w.reset_index().sort_values("period_end").groupby("ticker").tail(1)
    rows = []
    for r in w.to_dict("records"):
        tk = r["ticker"]
        if tk not in prices:
            continue
        px = _f(f"price of {tk}", prices[tk], 0, strict_lo=True)
        sh = r.get("shares_outstanding")
        if sh is None or pd.isna(sh):
            continue
        mc = px * float(sh)
        z = lambda c: 0.0 if pd.isna(r.get(c, np.nan)) else float(r[c])
        missing = [c for c in ("total_debt", "cash_and_equivalents") if pd.isna(r.get(c, np.nan))]
        ev = mc + z("total_debt") - z("cash_and_equivalents") + z("minority_interest") + z("preferred_equity") if not missing else float("nan")      # a missing debt or cash line is NOT zero: no enterprise value, no EV multiple
        ebitda = z("operating_income") + z("depreciation_amortization")
        rows.append({"ticker": tk, "ev": ev, "ev_missing_reason": ("missing " + ", ".join(missing)) if missing else None, "market_cap": mc, "ebitda": ebitda, "sales": z("revenue"), "net_income": z("net_income"),
                     "book_equity": z("shareholders_equity"), "ev_ebitda": ev / ebitda if (ebitda > 0 and not missing) else np.nan, "ev_sales": ev / z("revenue") if (z("revenue") > 0 and not missing) else np.nan,
                     "pe": mc / z("net_income") if z("net_income") > 0 else np.nan, "pb": mc / z("shareholders_equity") if z("shareholders_equity") > 0 else np.nan, "period_end": r["period_end"], "available_at": r["available_at"]})
    return pd.DataFrame(rows)


def peer_relative(peers: list[dict], target: dict, multiple: str = "ev_ebitda", trim: float = 0.1) -> dict:
    """``peers``: ``[{ticker, multiple (the number), growth?, margin?}]``; ``target``: ``{ticker, metric (its denominator: EBITDA, earnings ...), multiple?, growth?, margin?}``. Returns peer statistics, the target's
    value at the median, trimmed-mean and regression multiples, its percentile among peers and a leave-one-out regression check."""
    if multiple not in MULTIPLES:
        raise ValuationError(f"multiple must be one of {sorted(MULTIPLES)}")
    if not isinstance(peers, list) or len(peers) < 3:
        raise ValuationError("at least 3 peers are needed")
    rows, excluded = [], 0
    for k, p in enumerate(peers):
        if not isinstance(p, dict) or "multiple" not in p:
            raise ValuationError(f"peer {k} needs a multiple")
        m = p["multiple"]
        if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m):
            raise ValuationError(f"peer {k}: multiple must be a finite number")
        if m <= 0:
            excluded += 1
            continue
        rows.append({"ticker": str(p.get("ticker", k)), "m": float(m), "growth": p.get("growth"), "margin": p.get("margin")})
    if len(rows) < 3:
        raise ValuationError("fewer than 3 peers have a positive multiple")
    m = np.array([r["m"] for r in rows])
    srt = np.sort(m)
    k = int(math.floor(trim * len(srt)))
    tmean = float(srt[k:len(srt) - k].mean())
    out = {"n_peers": len(rows), "excluded_non_positive": excluded, "median": float(np.median(m)), "trimmed_mean": tmean, "q25": float(np.quantile(m, 0.25)), "q75": float(np.quantile(m, 0.75))}
    denom = target.get("metric")
    if denom is not None:
        d = _f("target metric", denom, 0, strict_lo=True)
        out["value_at_median"], out["value_at_trimmed_mean"] = d * out["median"], d * tmean
    tm = target.get("multiple")
    if tm is not None:
        out["target_multiple"] = float(tm)
        out["target_percentile"] = float((m < tm).mean() + 0.5 * (m == tm).mean())
        out["relative_to_median"] = float(tm / out["median"] - 1)
    ok = [r for r in rows if r["growth"] is not None and r["margin"] is not None and all(isinstance(r[c], (int, float)) and math.isfinite(r[c]) for c in ("growth", "margin"))]
    if len(ok) >= 6:
        X = np.column_stack([np.ones(len(ok)), [r["growth"] for r in ok], [r["margin"] for r in ok]])
        y = np.log([r["m"] for r in ok])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        loo = []
        for i in range(len(ok)):
            keep = np.arange(len(ok)) != i
            b, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            loo.append(float(X[i] @ b))
        loo = np.array(loo)
        res = y - loo
        out["regression"] = {"intercept": float(beta[0]), "growth": float(beta[1]), "margin": float(beta[2]), "n": len(ok), "loo_rmse_log": float(np.sqrt((res ** 2).mean())), "loo_rmse_log_median_model": float(np.sqrt(((y - np.median(y)) ** 2).mean())),
                             "loo_improves_on_median": bool(np.sqrt((res ** 2).mean()) < np.sqrt(((y - np.median(y)) ** 2).mean()))}
        if target.get("growth") is not None and target.get("margin") is not None:
            pred = float(np.exp(beta[0] + beta[1] * float(target["growth"]) + beta[2] * float(target["margin"])))
            out["regression"]["predicted_multiple"] = pred
            if denom is not None:
                out["regression"]["value"] = pred * float(denom)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ SOTP and segments
def sotp(segments: list[dict], net_debt: float, minority: float = 0.0, shares: float | None = None, corporate_cost: float = 0.0, corporate_multiple: float | None = None, market_ev: float | None = None) -> dict:
    """``segments``: ``[{name, metric, low, mid, high}]`` (metric: EBITDA, EBIT, sales ...; multiples applied to it). Corporate costs (a positive number) are capitalised at ``corporate_multiple`` (default the
    metric-weighted mid multiple) and subtracted. Returns low/mid/high enterprise and equity values, the contribution of each segment, and the conglomerate discount against ``market_ev``."""
    if not isinstance(segments, list) or not segments:
        raise ValuationError("segments must be a non-empty list")
    nd, mi, cc = _f("net_debt", net_debt), _f("minority", minority, 0), _f("corporate_cost", corporate_cost, 0)
    rows = []
    for s in segments:
        if not isinstance(s, dict) or any(k not in s for k in ("name", "metric", "low", "mid", "high")):
            raise ValuationError("each segment needs name, metric, low, mid and high")
        lo, mid, hi = (_f(f"{s['name']} {k}", s[k], 0) for k in ("low", "mid", "high"))
        if not lo <= mid <= hi:
            raise ValuationError(f"{s['name']}: multiples must satisfy low <= mid <= high")
        rows.append({"name": str(s["name"]), "metric": _f(f"{s['name']} metric", s["metric"]), "low": lo, "mid": mid, "high": hi})
    tot = sum(abs(r["metric"]) for r in rows)
    wm = sum(r["metric"] * r["mid"] for r in rows) / sum(r["metric"] for r in rows) if sum(r["metric"] for r in rows) else 0.0
    cm = _f("corporate_multiple", corporate_multiple, 0) if corporate_multiple is not None else wm
    out = {"segments": [], "corporate_multiple": cm}
    for case in ("low", "mid", "high"):
        ev = sum(r["metric"] * r[case] for r in rows) - cc * (cm if case == "mid" else cm * (1.1 if case == "low" else 0.9))
        out[f"ev_{case}"] = ev
        out[f"equity_{case}"] = ev - nd - mi
        if shares is not None:
            out[f"per_share_{case}"] = (ev - nd - mi) / _f("shares", shares, 0, strict_lo=True)
    for r in rows:
        out["segments"].append({**r, "ev_mid": r["metric"] * r["mid"], "share_of_gross_mid": r["metric"] * r["mid"] / sum(x["metric"] * x["mid"] for x in rows) if sum(x["metric"] * x["mid"] for x in rows) else None})
    if market_ev is not None:
        me = _f("market_ev", market_ev, 0, strict_lo=True)
        out["conglomerate_discount_mid"] = 1.0 - me / out["ev_mid"] if out["ev_mid"] > 0 else None
        out["market_ev"] = me
    out["assumptions"] = "multiples and the corporate-cost multiple are the caller's assumptions (peer data are not part of the platform); low and high corporate multiples are 1.1x and 0.9x the middle one"
    return out


def value_driver(nopat1: float, growth: float, ronic: float, wacc_rate: float) -> float:
    """V = NOPAT_1 (1 - g / RONIC) / (WACC - g), the perpetuity of free cash flow when growth g is financed by reinvesting g / RONIC of NOPAT."""
    n1, g, ro, w = _f("nopat1", nopat1), _f("growth", growth, -0.5, 0.5), _f("ronic", ronic, 0, strict_lo=True), _f("wacc", wacc_rate, 0, 1)
    if not w > g:
        raise ValuationError("WACC must exceed growth")
    return n1 * (1 - g / ro) / (w - g)


def explicit_value_driver(nopat1: float, growth: float, ronic: float, wacc_rate: float, years: int = 3000) -> float:
    """The same value as a long explicit discounted sum (the check of :func:`value_driver`)."""
    t = np.arange(years)
    return float(np.sum(nopat1 * (1 + growth) ** t * (1 - growth / ronic) / (1 + wacc_rate) ** (t + 1)))


def segment_valuation(segments: list[dict], net_debt: float = 0.0, minority: float = 0.0, shares: float | None = None, consolidated: dict | None = None) -> dict:
    """``segments``: ``[{name, nopat1, growth, ronic, wacc}]`` valued separately by the value-driver formula; the sum and each segment's share; ``consolidated`` (``{nopat1, growth, ronic, wacc}``) values the
    firm as one unit with blended inputs to show the aggregation gap (the segments' own discount rates and growth differ: one blended input set cannot reproduce them in general)."""
    if not isinstance(segments, list) or not segments:
        raise ValuationError("segments must be a non-empty list")
    rows = []
    for s in segments:
        if not isinstance(s, dict) or any(k not in s for k in ("name", "nopat1", "growth", "ronic", "wacc")):
            raise ValuationError("each segment needs name, nopat1, growth, ronic and wacc")
        v = value_driver(s["nopat1"], s["growth"], s["ronic"], s["wacc"])
        rows.append({"name": str(s["name"]), "value": v, "explicit_check": explicit_value_driver(s["nopat1"], s["growth"], s["ronic"], s["wacc"]), "nopat1": float(s["nopat1"]), "growth": float(s["growth"]),
                     "ronic": float(s["ronic"]), "wacc": float(s["wacc"]), "implied_ev_nopat": v / float(s["nopat1"]) if s["nopat1"] else None})
    ev = sum(r["value"] for r in rows)
    for r in rows:
        r["share"] = r["value"] / ev if ev else None
    out = {"segments": rows, "enterprise_value": ev, "equity_value": ev - _f("net_debt", net_debt) - _f("minority", minority, 0)}
    if shares is not None:
        out["per_share"] = out["equity_value"] / _f("shares", shares, 0, strict_lo=True)
    if consolidated is not None:
        c = consolidated
        cv = value_driver(c["nopat1"], c["growth"], c["ronic"], c["wacc"])
        out["consolidated_value"] = cv
        out["aggregation_gap"] = cv / ev - 1 if ev else None
    out["assumptions"] = "growth, return on new invested capital and WACC of each segment are the caller's; no market data enter"
    return out
