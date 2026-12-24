"""Accounting-identity validation (S15.1.15), source-level provenance (S15.1.13) and confidence scores for extracted values (S15.1.14).

Identities, tested on what was public at ``day`` (``book.wide(day)``), each against a stated tolerance relative to total assets (or to the larger side for flows):

``balance_sheet``      assets = liabilities + equity + minority interest + redeemable equity
``gross_profit``       revenue - cost of revenue = gross profit
``pretax_to_net``      income before tax - income tax = net income (net income includes minority interests; discontinued operations make this a WARNING, not an error: tolerance is wider)
``free_cash_flow``     operating cash flow - capital expenditure = free cash flow
``debt``               short-term debt + long-term debt = total debt
``cash_flow_to_cash``  operating + investing + financing cash flow = change in cash between two consecutive annual balance sheets (currency effects explain a small gap; tolerance is wider)
``retained_earnings``  change in retained earnings = net income - dividends (share-based and other equity movements make it approximate: informational)
``quarters_to_year``   Q1 + Q2 + Q3 + Q4 flows = the year (only where all four standalone quarters are public)

A check is ``pass``, ``fail`` or ``not_testable`` (an input line is absent: nothing is assumed). The existing :mod:`src.fundamentals.quality` flags a balance sheet gap above 3% and
:mod:`src.fundamentals.importer.reconcile` reconciles import drafts; this module is the same arithmetic on any point-in-time book with explicit residuals, so it also serves typed and simulated data.

Confidence: :func:`confidence` combines an extraction-method prior, the scanner's own confidence, the identities the value takes part in, agreement of a second source and a person's confirmation as a sum
of log-odds with documented weights. THESE WEIGHTS AND PRIORS ARE HEURISTIC, NOT CALIBRATED ON REAL FILINGS (no labelled benchmark of extraction errors is bundled); :func:`calibration_report` measures
reliability (Brier score, expected calibration error, a monotone recalibration) against labelled correctness the user supplies, and a simulated demonstration is in ``scripts/run_fundamentals_studies.py``.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
import pandas as pd

from .book import StatementBook, ts
from src.utils.timeparse import as_timestamp

TOL = {"balance_sheet": 0.005, "gross_profit": 0.005, "pretax_to_net": 0.03, "free_cash_flow": 0.005, "debt": 0.005, "cash_flow_to_cash": 0.02, "retained_earnings": 0.05, "quarters_to_year": 0.01}
SEVERITY = {"balance_sheet": "error", "gross_profit": "error", "pretax_to_net": "warning", "free_cash_flow": "error", "debt": "error", "cash_flow_to_cash": "warning", "retained_earnings": "info",
            "quarters_to_year": "error"}
INPUTS = {"balance_sheet": ("total_assets", "total_liabilities", "shareholders_equity", "minority_interest", "temporary_equity"), "gross_profit": ("revenue", "cost_of_revenue", "gross_profit"),
          "pretax_to_net": ("income_before_tax", "income_tax", "net_income"), "free_cash_flow": ("operating_cash_flow", "capital_expenditure", "free_cash_flow"),
          "debt": ("short_term_debt", "long_term_debt", "total_debt"), "cash_flow_to_cash": ("operating_cash_flow", "investing_cash_flow", "financing_cash_flow", "cash_and_equivalents"),
          "retained_earnings": ("retained_earnings", "net_income", "dividends_paid"), "quarters_to_year": ()}


def _g(row, code):
    v = row.get(code)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _result(name, ticker, end, available, residual, scale, detail, tol=None):
    tol = TOL[name] if tol is None else tol
    rel = abs(residual) / scale if scale and scale > 0 else float("nan")
    status = "pass" if rel <= tol else "fail"
    return {"check": name, "ticker": ticker, "period_end": str(as_timestamp(end).date()), "status": status, "severity": SEVERITY[name], "residual": float(residual), "relative": float(rel), "tolerance": tol,
            "available_at": str(as_timestamp(available).date()), "detail": detail}


def _skip(name, ticker, end, available, why):
    return {"check": name, "ticker": ticker, "period_end": str(as_timestamp(end).date()), "status": "not_testable", "severity": SEVERITY[name], "residual": None, "relative": None, "tolerance": TOL[name],
            "available_at": str(as_timestamp(available).date()), "detail": why}


def validate(book: StatementBook, day, tickers=None, tolerances: dict | None = None) -> dict:
    """Run every identity on the annual statements public on ``day`` (and the quarters-to-year check on standalone quarters). Returns ``{checks, summary}``."""
    tol = dict(TOL)
    for k, v in (tolerances or {}).items():
        if k not in TOL:
            raise ValueError(f"no identity called {k!r}; the identities are {sorted(TOL)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= float(v) <= 0.5:
            raise ValueError(f"tolerance of {k} must be a number between 0 and 0.5")
        tol[k] = float(v)
    w = book.wide(day, "FY", tickers)
    out = []
    if not w.empty:
        for (tk, end), row in w.iterrows():
            r = row.to_dict()
            av = r["available_at"]
            ta, tl, eq = _g(r, "total_assets"), _g(r, "total_liabilities"), _g(r, "shareholders_equity")
            if None in (ta, tl, eq):
                out.append(_skip("balance_sheet", tk, end, av, "assets, liabilities or equity not held"))
            else:
                res = ta - tl - eq - (_g(r, "minority_interest") or 0.0) - (_g(r, "temporary_equity") or 0.0)
                out.append(_result("balance_sheet", tk, end, av, res, abs(ta), "assets - liabilities - equity - minority - redeemable", tol["balance_sheet"]))
            for name, (a, b, c) in {"gross_profit": ("revenue", "cost_of_revenue", "gross_profit"), "pretax_to_net": ("income_before_tax", "income_tax", "net_income"),
                                    "free_cash_flow": ("operating_cash_flow", "capital_expenditure", "free_cash_flow")}.items():
                x, y, z = _g(r, a), _g(r, b), _g(r, c)
                if None in (x, y, z):
                    out.append(_skip(name, tk, end, av, f"{a}, {b} or {c} not held"))
                else:
                    out.append(_result(name, tk, end, av, x - y - z, max(abs(x), abs(z), 1.0), f"{a} - {b} - {c}", tol[name]))
            s, l, d = _g(r, "short_term_debt"), _g(r, "long_term_debt"), _g(r, "total_debt")
            if None in (s, l, d):
                out.append(_skip("debt", tk, end, av, "short-term, long-term or total debt not held"))
            else:
                out.append(_result("debt", tk, end, av, s + l - d, max(abs(d), 1.0), "short + long - total debt", tol["debt"]))
        # identities across two consecutive annual rows
        for tk, g in w.groupby(level=0):
            g = g.droplevel(0).sort_index()
            ends = list(g.index)
            for i in range(1, len(ends)):
                a, b = ends[i - 1], ends[i]
                if not 330 <= (b - a).days <= 400:
                    continue
                r0, r1 = g.loc[a].to_dict(), g.loc[b].to_dict()
                av = max(r0["available_at"], r1["available_at"])
                c0 = _g(r0, "cash_and_equivalents") if _g(r0, "cash_and_equivalents") is not None else _g(r0, "cash")
                c1 = _g(r1, "cash_and_equivalents") if _g(r1, "cash_and_equivalents") is not None else _g(r1, "cash")
                f = [_g(r1, k) for k in ("operating_cash_flow", "investing_cash_flow", "financing_cash_flow")]
                ta = _g(r1, "total_assets")
                if None in f or c0 is None or c1 is None or not ta:
                    out.append(_skip("cash_flow_to_cash", tk, b, av, "cash flow lines or two consecutive cash balances not held"))
                else:
                    out.append(_result("cash_flow_to_cash", tk, b, av, sum(f) - (c1 - c0), abs(ta), "operating + investing + financing cash flow - change in cash (relative to total assets)", tol["cash_flow_to_cash"]))
                re0, re1, ni = _g(r0, "retained_earnings"), _g(r1, "retained_earnings"), _g(r1, "net_income")
                if None in (re0, re1, ni) or not ta:
                    out.append(_skip("retained_earnings", tk, b, av, "retained earnings or net income not held"))
                else:
                    out.append(_result("retained_earnings", tk, b, av, (re1 - re0) - (ni - (_g(r1, "dividends_paid") or 0.0)), abs(ta), "change in retained earnings - (net income - dividends), relative to total assets", tol["retained_earnings"]))
    out += _quarters_to_year(book, day, tickers, tol["quarters_to_year"])
    summary = {"n": len(out), "pass": sum(c["status"] == "pass" for c in out), "fail": sum(c["status"] == "fail" for c in out), "not_testable": sum(c["status"] == "not_testable" for c in out),
               "by_check": {k: {s: sum(1 for c in out if c["check"] == k and c["status"] == s) for s in ("pass", "fail", "not_testable")} for k in TOL},
               "errors": sum(c["status"] == "fail" and c["severity"] == "error" for c in out)}
    return {"as_of": str(ts(day).date()), "checks": out, "summary": summary, "tolerances": tol}


FLOWS = ("revenue", "net_income", "operating_cash_flow", "cost_of_revenue")


def _quarters_to_year(book, day, tickers, tol) -> list[dict]:
    qf = book.frame[book.frame["fiscal_period"].isin(["Q1", "Q2", "Q3", "Q4"]) & book.frame["metric_code"].isin(FLOWS)]
    out = []
    if qf.empty:
        return out                                                                                    # no standalone quarters held: nothing to close (and no per-company work)
    with_q = set(zip(qf["ticker"], qf["metric_code"]))
    q = book.as_of(day, ["Q1", "Q2", "Q3", "Q4", "FY"], tickers, FLOWS)
    if q.empty:
        return out
    for (tk, metric), g in q.groupby(["ticker", "metric_code"]):
        if (tk, metric) not in with_q:
            continue
        for fy_end in g[g["fiscal_period"] == "FY"]["period_end"].unique():
            fy = g[(g["fiscal_period"] == "FY") & (g["period_end"] == fy_end)]
            qs = g[(g["fiscal_period"].isin(["Q1", "Q2", "Q3", "Q4"])) & (g["period_end"] <= fy_end) & (g["period_end"] > fy_end - pd.Timedelta(days=380))]
            if set(qs["fiscal_period"]) != {"Q1", "Q2", "Q3", "Q4"}:
                continue
            res = float(qs["value"].sum() - fy["value"].iloc[0])
            av = max(qs["available_at"].max(), fy["available_at"].iloc[0])
            r = _result("quarters_to_year", tk, fy_end, av, res, max(abs(fy["value"].iloc[0]), 1.0), f"sum of four standalone quarters of {metric} - the year", tol)
            r["metric"] = metric
            out.append(r)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------- provenance
def provenance_report(book: StatementBook, day, ticker: str, metrics: list[str] | None = None, period_end=None) -> dict:
    """The source of every figure of one company public on ``day``: provider, source field, reference/accession, extraction method, vintage and public date, and what share of figures carry each of them.
    Missing provenance is reported as missing, never filled."""
    f = book.as_of(day, tickers=[ticker], metrics=metrics)
    if period_end is not None:
        f = f[f["period_end"] == ts(period_end)]
    if f.empty:
        return {"ticker": ticker, "figures": [], "coverage": {}, "n": 0}
    cols = ["fiscal_period", "period_end", "metric_code", "value", "currency", "provider", "source_metric", "source_ref", "accession", "extraction_method", "vintage", "available_at", "availability_estimated"]
    fig = f[cols].copy()
    cov = {c: float(fig[c].notna().mean()) for c in ("provider", "source_metric", "source_ref", "accession", "extraction_method")}
    fig["period_end"] = fig["period_end"].dt.strftime("%Y-%m-%d")
    fig["available_at"] = fig["available_at"].dt.strftime("%Y-%m-%d")
    figs = [{k: (None if (isinstance(v, float) and math.isnan(v)) or v is None else v) for k, v in r.items()} for r in fig.to_dict("records")]
    return {"ticker": ticker, "as_of": str(ts(day).date()), "n": len(figs), "coverage": cov, "figures": figs}


def derived_provenance(book: StatementBook, day, ticker: str, period_end, inputs: list[str], formula: str) -> dict:
    """Provenance of a figure computed from stored lines: the formula, each input's value and source, and the day the result could first be known (the latest input)."""
    f = book.as_of(day, tickers=[ticker], metrics=inputs)
    f = f[f["period_end"] == ts(period_end)]
    have = {r.metric_code: r for r in f.itertuples()}
    rows = [{"metric": m, "value": float(have[m].value), "provider": have[m].provider, "source_metric": have[m].source_metric, "vintage": int(have[m].vintage), "available_at": str(have[m].available_at.date())} if m in have
            else {"metric": m, "value": None, "missing": True} for m in inputs]
    avail = max((have[m].available_at for m in have), default=None)
    return {"formula": formula, "ticker": ticker, "period_end": str(ts(period_end).date()), "inputs": rows, "missing": [m for m in inputs if m not in have], "known_from": None if avail is None else str(avail.date())}


# ---------------------------------------------------------------------------------------------------------------------------------- confidence
METHOD_PRIOR = {"xbrl": 0.97, "ixbrl": 0.97, "provider": 0.93, "derived": 0.95, "manual": 0.92, "html_table": 0.90, "pdf_text": 0.80, "pdf_ocr": 0.60, "ai_extract": 0.55, "unknown": 0.70}
WEIGHTS = {"identity_pass": 0.8, "identity_fail": -1.5, "max_identities": 2, "agree": 1.2, "disagree": -2.0, "confirmed": 0.7, "scanner": 0.5}


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def confidence(method: str = "unknown", scanner: float | None = None, identities_passed: int = 0, identities_failed: int = 0, second_source: str = "none", confirmed: bool = False,
               weights: dict | None = None) -> dict:
    """Confidence in [0, 1] that an extracted value is correct, as a sum of log-odds starting from the method's prior. ``second_source``: ``agree``, ``disagree`` or ``none``. Heuristic and uncalibrated:
    see the module docstring. Returns the score and every contribution so the number can be audited."""
    w = {**WEIGHTS, **(weights or {})}
    if method not in METHOD_PRIOR:
        raise ValueError(f"method must be one of {sorted(METHOD_PRIOR)}")
    if second_source not in ("agree", "disagree", "none"):
        raise ValueError("second_source must be agree, disagree or none")
    if scanner is not None and (isinstance(scanner, bool) or not isinstance(scanner, (int, float)) or not 0 <= float(scanner) <= 1):
        raise ValueError("scanner confidence must be a number in [0, 1]")
    for k, v in (("identities_passed", identities_passed), ("identities_failed", identities_failed)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{k} must be a non-negative whole number")
    parts = {"method_prior": _logit(METHOD_PRIOR[method])}
    if scanner is not None:
        parts["scanner"] = w["scanner"] * _logit(float(scanner))
    parts["identities_passed"] = w["identity_pass"] * min(identities_passed, w["max_identities"])
    parts["identities_failed"] = w["identity_fail"] * min(identities_failed, w["max_identities"])
    parts["second_source"] = {"agree": w["agree"], "disagree": w["disagree"], "none": 0.0}[second_source]
    parts["confirmed"] = w["confirmed"] if confirmed else 0.0
    z = sum(parts.values())
    return {"score": 1.0 / (1.0 + math.exp(-z)), "log_odds": z, "contributions": parts, "heuristic": True, "calibrated": False}


def book_confidence(book: StatementBook, day, tickers=None, identity_checks: dict | None = None) -> pd.DataFrame:
    """A confidence score for every annual figure public on ``day`` (vectorised; equal to :func:`confidence` row by row, checked in the tests): method from ``extraction_method`` (or provider), the book's own
    ``confidence`` column as the scanner value, the identities the figure takes part in, and agreement between two providers where both hold the figure."""
    f = book.as_of(day, ["FY"], tickers)
    if f.empty:
        return pd.DataFrame()
    chk = identity_checks or validate(book, day, tickers)
    rows = [(c["ticker"], c["period_end"], m, c["status"]) for c in chk["checks"] if c["status"] in ("pass", "fail") for m in INPUTS[c["check"]]]
    if rows:
        st = pd.DataFrame(rows, columns=["ticker", "pe", "metric_code", "status"])
        cnt = st.groupby(["ticker", "pe", "metric_code"])["status"].value_counts().unstack(fill_value=0)
        for c in ("pass", "fail"):
            if c not in cnt:
                cnt[c] = 0
    else:
        cnt = pd.DataFrame(columns=["pass", "fail"])
    pe = f["period_end"].dt.strftime("%Y-%m-%d")
    key = pd.MultiIndex.from_arrays([f["ticker"], pe, f["metric_code"]])
    passed = pd.Series(cnt["pass"].reindex(key).to_numpy() if len(cnt) else 0, index=f.index).fillna(0).astype(int)
    failed = pd.Series(cnt["fail"].reindex(key).to_numpy() if len(cnt) else 0, index=f.index).fillna(0).astype(int)
    both = book.frame[(book.frame["available_at"] <= ts(day)) & (book.frame["fiscal_period"] == "FY")]
    both = both.assign(_abs=both["value"].abs())
    g = both.groupby(["ticker", "period_end", "metric_code"])
    nprov = g["provider"].nunique()
    agg = g.agg(vmax=("value", "max"), vmin=("value", "min"), amax=("_abs", "max"))
    spread = (agg["vmax"] - agg["vmin"]) / agg["amax"].clip(lower=1e-12)
    k2 = pd.MultiIndex.from_arrays([f["ticker"], f["period_end"], f["metric_code"]])
    np_ = pd.Series(nprov.reindex(k2).to_numpy(), index=f.index)
    sp = pd.Series(spread.reindex(k2).to_numpy(), index=f.index)
    second = pd.Series("none", index=f.index).mask(np_ > 1, np.where(sp <= 0.005, "agree", "disagree"))
    method = pd.Series("unknown", index=f.index)
    method = method.mask(f["source_metric"].astype(str).str.startswith("derived:"), "derived").mask(f["provider"].isin(["sec_edgar", "openfilings"]), "provider").mask(f["extraction_method"].isin(list(METHOD_PRIOR)), f["extraction_method"])
    w = WEIGHTS
    z = method.map({k: _logit(v) for k, v in METHOD_PRIOR.items()}).astype(float)
    sc = f["confidence"].astype(float)
    z = z + (w["scanner"] * np.log(np.clip(sc, 1e-6, 1 - 1e-6) / (1 - np.clip(sc, 1e-6, 1 - 1e-6)))).fillna(0.0)
    z = z + w["identity_pass"] * passed.clip(upper=w["max_identities"]) + w["identity_fail"] * failed.clip(upper=w["max_identities"]) + second.map({"agree": w["agree"], "disagree": w["disagree"], "none": 0.0})
    score = 1.0 / (1.0 + np.exp(-z))
    return pd.DataFrame({"ticker": f["ticker"].to_numpy(), "period_end": pe.to_numpy(), "metric": f["metric_code"].to_numpy(), "value": f["value"].astype(float).to_numpy(), "method": method.to_numpy(), "score": score.to_numpy(),
                         "second_source": second.to_numpy(), "identities_passed": passed.to_numpy(), "identities_failed": failed.to_numpy(), "available_at": f["available_at"].dt.strftime("%Y-%m-%d").to_numpy()})


@checked_counts(positive=('bins',), whole=('bins',))
def calibration_report(scores, correct, bins: int = 10) -> dict:
    """Reliability of confidence scores against labelled correctness (1 = the extracted value was right): per-bin mean score vs observed accuracy, Brier score, expected calibration error and a
    monotone (pool-adjacent-violators) recalibration map. Needs at least 50 labelled values."""
    s, y = np.asarray(scores, float), np.asarray(correct, float)
    if s.shape != y.shape or s.ndim != 1 or len(s) < 50:
        raise ValueError("scores and correct must be equal-length vectors of at least 50 labelled values")
    if not np.all((s >= 0) & (s <= 1)) or not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("scores must lie in [0, 1] and correct must be 0 or 1")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            conf, acc, n = float(s[m].mean()), float(y[m].mean()), int(m.sum())
            table.append({"bin": b, "n": n, "mean_score": conf, "accuracy": acc})
            ece += n / len(s) * abs(conf - acc)
    order = np.argsort(s, kind="stable")
    blocks = [[float(y[i]), 1.0, float(s[i])] for i in order]                                   # PAV: [sum y, count, max score]
    stack = []
    for b in blocks:
        stack.append(b)
        while len(stack) > 1 and stack[-2][0] / stack[-2][1] > stack[-1][0] / stack[-1][1]:
            top = stack.pop()
            stack[-1] = [stack[-1][0] + top[0], stack[-1][1] + top[1], top[2]]
    recal = [{"score_up_to": b[2], "calibrated": b[0] / b[1]} for b in stack]
    return {"n": int(len(s)), "brier": float(np.mean((s - y) ** 2)), "ece": float(ece), "bins": table, "recalibration": recal, "accuracy": float(y.mean()), "mean_score": float(s.mean())}
