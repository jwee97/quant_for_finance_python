"""Accounting anomaly detection, earnings-manipulation indicators, accrual quality and earnings quality (S15.2.01 to S15.2.04).

Everything reads annual statements through ``StatementBook.pairs(day)`` (a company-year with the prior year), so a score at ``day`` uses only filings public by ``day``. These are STATISTICAL SCREENS: a high
score is an association with the pattern of accounting that manipulators have shown, not evidence of manipulation, and not a trading signal until it is tested out of sample with multiple-testing control.

* :func:`benford` - first-digit or first-two-digit distribution against ``log10(1 + 1/d)``: chi-square p-value and the mean absolute deviation (MAD). Nigrini's MAD bands are a rule of thumb that was
  not re-verified here; with fewer than a few hundred numbers neither test has power, which the result reports (``n`` and ``min_n``).
* :func:`ratio_anomalies` - robust (median / MAD, modified z) outliers of the YEAR-ON-YEAR CHANGE of key ratios against the same-year cross-section, converted to two-sided normal p-values and
  controlled by Benjamini-Hochberg across all tests (an outlier is a statement about rarity among peers, not an error).
* :func:`beneish` - the eight-variable M-score of Beneish (1999), coefficients as published (confirmed from secondary sources only; the paper's tables were not read): index variables DSRI, GMI, AQI,
  SGI, DEPI, SGAI, LVGI and total accruals to assets (TATA). TATA defaults to the cash-flow form (net income minus operating cash flow, over assets): the paper's balance-sheet form needs taxes
  payable and current maturities, which the canonical vocabulary lacks (``tata_method="balance_sheet"`` is offered with short-term debt standing in for current maturities and no tax payable). The
  published cutoff -1.78 (a secondary source) is a rule of thumb for non-financial firms. Banks and insurers are refused.
* :func:`sloan_accruals`, :func:`modified_jones`, :func:`dechow_dichev` - the accrual measures of Sloan (1996), Dechow, Sloan and Sweeney (1995) and Dechow and Dichev (2002).
  The cross-sectional modified Jones model is estimated across the companies public at the same fiscal year; it includes any manipulators in the fit (a bias toward absorbing them) and needs
  ``min_group`` companies.
* :func:`earnings_quality` - persistence, predictability, smoothness, cash conversion and accrual ratio per company, and a transparent composite rank (equal weights; direction stated in the output).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .book import StatementBook, ts
from src.utils.timeparse import as_timestamp

BENEISH = {"intercept": -4.84, "DSRI": 0.920, "GMI": 0.528, "AQI": 0.404, "SGI": 0.892, "DEPI": 0.115, "SGAI": -0.172, "TATA": 4.679, "LVGI": -0.327}
BENEISH_CUTOFF = -1.78
FINANCIAL_SECTORS = {"FINANCIALS", "FINANCIAL", "BANKS", "INSURANCE", "FINANCE", "Financial Services", "Financials"}
NIGRINI_MAD_TWO_DIGITS = ((0.0012, "close conformity"), (0.0018, "acceptable conformity"), (0.0022, "marginally acceptable conformity"), (float("inf"), "nonconformity"))
MIN_BENFORD_N = 100


class EarningsError(ValueError):
    pass


def _bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ Benford
def benford(values, digits: int = 1) -> dict:
    """Benford's law test on the leading ``digits`` (1 or 2) digits of the absolute values (zeros and non-finite values dropped)."""
    if digits not in (1, 2) or isinstance(digits, bool):
        raise EarningsError("digits must be 1 or 2")
    v = np.abs(np.asarray(values, float))
    v = v[np.isfinite(v) & (v > 0)]
    n = len(v)
    if n < 10:
        raise EarningsError("at least 10 non-zero numbers are needed")
    lead = np.floor(v / 10.0 ** np.floor(np.log10(v))).astype(int) if digits == 1 else np.floor(v / 10.0 ** (np.floor(np.log10(v)) - 1)).astype(int)
    support = np.arange(1, 10) if digits == 1 else np.arange(10, 100)
    expected = np.log10(1 + 1.0 / support)
    observed = np.array([(lead == d).sum() for d in support]) / n
    chi2 = float(n * np.sum((observed - expected) ** 2 / expected))
    dof = len(support) - 1
    mad = float(np.mean(np.abs(observed - expected)))
    p_value = float(stats.chi2.sf(chi2, dof))
    out = {"n": int(n), "digits": digits, "chi2": chi2, "dof": dof, "p_value": p_value, "mad": mad, "min_n": MIN_BENFORD_N,
           "powered": bool(n >= MIN_BENFORD_N * (1 if digits == 1 else 5)), "observed": {int(d): float(o) for d, o in zip(support, observed)}, "expected": {int(d): float(e) for d, e in zip(support, expected)}}
    # the MAD of a PERFECTLY conforming sample is not zero: E|obs - exp| = sqrt(2 p (1 - p) / (pi n)) per digit, so a fixed MAD band means different things at different n
    exp_mad = float(np.mean(np.sqrt(2 * expected * (1 - expected) / (math.pi * n))))
    out["mad_expected_if_conforming"] = exp_mad
    out["mad_excess_ratio"] = mad / exp_mad
    if digits == 2:
        assessable = exp_mad <= NIGRINI_MAD_TWO_DIGITS[0][0] / 2                                    # the bands can only separate conformity from non-conformity once sampling noise is well below the first edge
        out["nigrini_assessable"] = bool(assessable)
        out["nigrini_basis"] = "MAD band" if assessable else "not assessable"
        if assessable:
            out["nigrini_band"] = next(label for hi, label in NIGRINI_MAD_TWO_DIGITS if mad <= hi)
        elif p_value < 0.001:
            out["nigrini_band"] = "nonconformity"
            out["nigrini_basis"] = "the chi-square test rejects at 0.001; the MAD bands themselves are not assessable at this n"
        else:
            out["nigrini_band"] = "not assessable at this n (even a perfectly conforming sample has a MAD of about %.4f)" % exp_mad
        out["nigrini_note"] = "rule-of-thumb bands for first-two-digit MAD, not re-verified against the source; they are applied only when the sample is large enough that sampling noise is below half of the first edge"
    return out


def book_benford(book: StatementBook, day, tickers=None, digits: int = 1) -> dict:
    """Benford test of all the annual statement figures of each company public on ``day`` (a few dozen lines per year: low power) and of the pooled cross-section."""
    f = book.as_of(day, ["FY"], tickers)
    f = f[~f["metric_code"].isin(["eps_basic", "eps_diluted"])]
    rows = []
    for tk, g in f.groupby("ticker"):
        try:
            r = benford(g["value"].to_numpy(), digits)
            rows.append({"ticker": tk, **{k: r[k] for k in ("n", "chi2", "p_value", "mad", "powered")}})
        except EarningsError:
            continue
    pooled = benford(f["value"].to_numpy(), digits) if len(f) >= 10 else None
    if rows:
        q = _bh(np.array([r["p_value"] for r in rows]))
        for r, x in zip(rows, q):
            r["q_value"] = float(x)
    return {"companies": rows, "pooled": pooled, "note": "A statement has few numbers: a rejection for one company is weak evidence, and the false-discovery adjusted q-values are the ones to read."}


# ------------------------------------------------------------------------------------------------------------------------------------ ratio anomalies
RATIOS = {"days_receivables": lambda d: d["accounts_receivable"] / d["revenue"], "gross_margin": lambda d: d["gross_profit"] / d["revenue"] if "gross_profit" in d else (d["revenue"] - d["cost_of_revenue"]) / d["revenue"],
          "sga_ratio": lambda d: d["selling_general_admin"] / d["revenue"], "asset_turnover": lambda d: d["revenue"] / d["total_assets"], "cfo_to_income": lambda d: d["operating_cash_flow"] / d["net_income"].where(d["net_income"].abs() > 0),
          "depreciation_rate": lambda d: d["depreciation_amortization"] / d["ppe"]}


def ratio_anomalies(book: StatementBook, day, tickers=None, threshold: float = 3.5, fdr: float = 0.10, min_peers: int = 15) -> dict:
    """Year-on-year changes of ratios as robust z-scores within the same fiscal year's cross-section (modified z of Iglewicz and Hoaglin: 0.6745 (x - median) / MAD, flagged at ``threshold``), the two-sided
    normal p-value of each, and Benjamini-Hochberg q-values over every (company, ratio, year) test. Returns the flagged rows (q <= ``fdr`` and |z| >= ``threshold``) and the number of tests."""
    for n, v, lo, hi in (("threshold", threshold, 1.0, 20.0), ("fdr", fdr, 1e-6, 0.5)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise EarningsError(f"{n} must be between {lo:g} and {hi:g}")
    p = book.pairs(day, "FY", tickers)
    if p.empty:
        raise EarningsError("no company-years with a prior year are public on that day")
    rows = []
    for name, fn in RATIOS.items():
        try:
            cur = fn(p)
            prev = fn(p[[c for c in p.columns if c.endswith("_p")]].rename(columns=lambda c: c[:-2]))
        except KeyError:
            continue
        d = (cur - prev).replace([np.inf, -np.inf], np.nan)
        for pe, idx in p.groupby("period_end").groups.items():
            x = d.loc[idx].dropna()
            if len(x) < min_peers:
                continue
            med = float(np.median(x))
            mad = float(np.median(np.abs(x - med)))
            if mad <= 0:
                continue
            z = 0.6745 * (x - med) / mad
            for i, zi in z.items():
                rows.append({"ticker": p.at[i, "ticker"], "period_end": str(as_timestamp(pe).date()), "ratio": name, "change": float(x[i]), "z": float(zi), "p_value": float(2 * stats.norm.sf(abs(zi))),
                             "available_at": str(p.at[i, "available_at"].date())})
    if not rows:
        return {"n_tests": 0, "flagged": [], "note": "no cross-section had enough peers", "min_peers": min_peers}
    q = _bh(np.array([r["p_value"] for r in rows]))
    for r, x in zip(rows, q):
        r["q_value"] = float(x)
    flagged = sorted((r for r in rows if r["q_value"] <= fdr and abs(r["z"]) >= threshold), key=lambda r: -abs(r["z"]))
    return {"n_tests": len(rows), "flagged": flagged, "threshold": threshold, "fdr": fdr, "min_peers": min_peers,
            "note": "An outlier among peers is rare, not wrong. The normal reference for the modified z understates tail probability for fat-tailed ratio changes: q-values are indicative."}


# ------------------------------------------------------------------------------------------------------------------------------------ Beneish
def beneish(book: StatementBook, day, tickers=None, tata_method: str = "cashflow", sectors_excluded=FINANCIAL_SECTORS) -> pd.DataFrame:
    """The M-score of every company-year public on ``day`` (rows without a prior year or with a missing input have ``m_score`` NaN and the missing inputs listed in ``missing``)."""
    if tata_method not in ("cashflow", "balance_sheet"):
        raise EarningsError("tata_method must be cashflow or balance_sheet")
    p = book.pairs(day, "FY", tickers)
    if p.empty:
        return pd.DataFrame()
    need = ["accounts_receivable", "revenue", "current_assets", "ppe", "total_assets", "depreciation_amortization", "selling_general_admin", "current_liabilities", "long_term_debt"]
    need += ["net_income", "operating_cash_flow"] if tata_method == "cashflow" else ["cash_and_equivalents", "short_term_debt"]
    gm_cols = ["gross_profit"] if "gross_profit" in p.columns else ["cost_of_revenue"]
    out = []
    for r in p.to_dict("records"):
        tk = r["ticker"]
        if r.get("sector") in sectors_excluded:
            out.append({"ticker": tk, "period_end": r["period_end"], "m_score": np.nan, "missing": ["financial firm: the model was not built for banks and insurers"]})
            continue
        cols = need + gm_cols
        missing = [c for c in cols if not (pd.notna(r.get(c)) and pd.notna(r.get(c + "_p")))]
        if "net_income" in need and False:
            pass
        if missing:
            out.append({"ticker": tk, "period_end": r["period_end"], "m_score": np.nan, "missing": missing})
            continue
        g = lambda k: float(r[k])
        gp = g("gross_profit") if "gross_profit" in gm_cols else g("revenue") - g("cost_of_revenue")
        gp_p = g("gross_profit_p") if "gross_profit" in gm_cols else g("revenue_p") - g("cost_of_revenue_p")
        try:
            dsri = (g("accounts_receivable") / g("revenue")) / (g("accounts_receivable_p") / g("revenue_p"))
            gmi = (gp_p / g("revenue_p")) / (gp / g("revenue"))
            aqi = (1 - (g("current_assets") + g("ppe")) / g("total_assets")) / (1 - (g("current_assets_p") + g("ppe_p")) / g("total_assets_p"))
            sgi = g("revenue") / g("revenue_p")
            depi = (g("depreciation_amortization_p") / (g("depreciation_amortization_p") + g("ppe_p"))) / (g("depreciation_amortization") / (g("depreciation_amortization") + g("ppe")))
            sgai = (g("selling_general_admin") / g("revenue")) / (g("selling_general_admin_p") / g("revenue_p"))
            lvgi = ((g("current_liabilities") + g("long_term_debt")) / g("total_assets")) / ((g("current_liabilities_p") + g("long_term_debt_p")) / g("total_assets_p"))
            if tata_method == "cashflow":
                tata = (g("net_income") - g("operating_cash_flow")) / g("total_assets")
            else:
                tata = ((g("current_assets") - g("current_assets_p") - (g("cash_and_equivalents") - g("cash_and_equivalents_p"))) - (g("current_liabilities") - g("current_liabilities_p") - (g("short_term_debt") - g("short_term_debt_p")))
                        - g("depreciation_amortization")) / g("total_assets")
        except ZeroDivisionError:
            out.append({"ticker": tk, "period_end": r["period_end"], "m_score": np.nan, "missing": ["a denominator is zero"]})
            continue
        comp = {"DSRI": dsri, "GMI": gmi, "AQI": aqi, "SGI": sgi, "DEPI": depi, "SGAI": sgai, "TATA": tata, "LVGI": lvgi}
        m = BENEISH["intercept"] + sum(BENEISH[k] * v for k, v in comp.items())
        out.append({"ticker": tk, "period_end": r["period_end"], "m_score": float(m), "probability_probit": float(stats.norm.cdf(m)), "flag": bool(m > BENEISH_CUTOFF), **{k: float(v) for k, v in comp.items()}, "missing": [],
                    "available_at": r["available_at"], "tata_method": tata_method})
    df = pd.DataFrame(out)
    if "available_at" in df.columns:
        df["available_at"] = df["available_at"]
    return df


def auc(scores, labels) -> float:
    """Area under the ROC curve (Mann-Whitney), ties count one half."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.all() or (~y).all():
        raise EarningsError("both classes are needed")
    r = stats.rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


# ------------------------------------------------------------------------------------------------------------------------------------ accruals
def sloan_accruals(book: StatementBook, day, tickers=None, method: str = "cashflow") -> pd.DataFrame:
    """Total accruals over average total assets. ``cashflow``: (net income - operating cash flow) / average assets. ``balance_sheet``: ((change in current assets - change in cash) - (change in current
    liabilities - change in short-term debt) - depreciation) / average assets (Sloan 1996 without taxes payable)."""
    if method not in ("cashflow", "balance_sheet"):
        raise EarningsError("method must be cashflow or balance_sheet")
    p = book.pairs(day, "FY", tickers)
    if p.empty:
        return pd.DataFrame()
    avg = (p["total_assets"] + p["total_assets_p"]) / 2
    if method == "cashflow":
        acc = (p["net_income"] - p["operating_cash_flow"]) / avg
    else:
        d = lambda c: p[c] - p[c + "_p"]
        acc = ((d("current_assets") - d("cash_and_equivalents")) - (d("current_liabilities") - d("short_term_debt")) - p["depreciation_amortization"]) / avg
    return pd.DataFrame({"ticker": p["ticker"], "period_end": p["period_end"], "accruals": acc, "available_at": p["available_at"], "method": method}).dropna(subset=["accruals"]).reset_index(drop=True)


def modified_jones(book: StatementBook, day, tickers=None, min_group: int = 15) -> pd.DataFrame:
    """Discretionary accruals (the modified Jones model, estimated cross-sectionally per fiscal year): total accruals over lagged assets regressed on ``1/A_{t-1}``, ``dRev/A_{t-1}`` and ``PPE/A_{t-1}``;
    the residual after replacing dRev by dRev - dAR in the prediction is the discretionary part."""
    p = book.pairs(day, "FY", tickers)
    if p.empty:
        return pd.DataFrame()
    a1 = p["total_assets_p"]
    ta = (p["net_income"] - p["operating_cash_flow"]) / a1
    x1, x2, x3 = 1.0 / a1, (p["revenue"] - p["revenue_p"]) / a1, p["ppe"] / a1
    x2m = (p["revenue"] - p["revenue_p"] - (p["accounts_receivable"] - p["accounts_receivable_p"])) / a1
    d = pd.DataFrame({"ticker": p["ticker"], "period_end": p["period_end"], "ta": ta, "x1": x1, "x2": x2, "x2m": x2m, "x3": x3, "available_at": p["available_at"]}).replace([np.inf, -np.inf], np.nan).dropna()
    out = []
    for pe, g in d.groupby("period_end"):
        if len(g) < max(min_group, 6):
            continue
        X = g[["x1", "x2", "x3"]].to_numpy()
        beta, *_ = np.linalg.lstsq(X, g["ta"].to_numpy(), rcond=None)
        nda = g["x1"] * beta[0] + g["x2m"] * beta[1] + g["x3"] * beta[2]
        res = g["ta"] - nda
        out.append(pd.DataFrame({"ticker": g["ticker"], "period_end": pe, "discretionary_accruals": res, "total_accruals": g["ta"], "available_at": g["available_at"], "n_group": len(g)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ticker", "period_end", "discretionary_accruals", "total_accruals", "available_at", "n_group"])


def dechow_dichev(book: StatementBook, day, ticker: str, min_obs: int = 7) -> dict:
    """Accrual quality of one company: the standard deviation of the residual of change in working capital on last, current and next year's operating cash flow (all scaled by average assets). A larger
    residual means poorer accrual quality. Uses only years public on ``day`` (the 'next year' cash flow of the last two years is not yet known, so the last usable observation is the second to last year)."""
    w = book.wide(day, "FY", [ticker])
    if w.empty:
        raise EarningsError("nothing public for that company")
    w = w.droplevel(0).sort_index()
    need = ["current_assets", "cash_and_equivalents", "current_liabilities", "short_term_debt", "total_assets", "operating_cash_flow"]
    if any(c not in w.columns for c in need):
        raise EarningsError("current assets, cash, current liabilities, short-term debt, total assets and operating cash flow are needed")
    wc = (w["current_assets"] - w["cash_and_equivalents"]) - (w["current_liabilities"] - w["short_term_debt"])
    dwc = wc.diff()
    avg = (w["total_assets"] + w["total_assets"].shift(1)) / 2
    y = (dwc / avg)
    c = w["operating_cash_flow"] / avg
    d = pd.DataFrame({"y": y, "c0": c, "cm": c.shift(1), "cp": c.shift(-1)}).dropna()
    if len(d) < min_obs:
        raise EarningsError(f"{len(d)} usable years; at least {min_obs} are needed")
    X = np.column_stack([np.ones(len(d)), d["cm"], d["c0"], d["cp"]])
    beta, *_ = np.linalg.lstsq(X, d["y"].to_numpy(), rcond=None)
    res = d["y"].to_numpy() - X @ beta
    dof = len(d) - 4
    r2 = 1 - (res ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum()
    return {"ticker": ticker, "n": int(len(d)), "accrual_quality_sd": float(np.sqrt((res ** 2).sum() / dof)), "coefficients": {"const": float(beta[0]), "cfo_prior": float(beta[1]), "cfo_current": float(beta[2]),
            "cfo_next": float(beta[3])}, "r2": float(r2), "years": [str(i.date()) for i in d.index], "direction": "larger = lower accrual quality"}


# ------------------------------------------------------------------------------------------------------------------------------------ earnings quality
def earnings_quality(book: StatementBook, day, tickers=None, min_years: int = 6) -> pd.DataFrame:
    """Per company, from the annual statements public on ``day``: ``persistence`` (the AR(1) slope of net income over assets), ``predictability`` (the residual sd of that regression), ``smoothness`` (sd of
    income over sd of operating cash flow, both over assets: lower means smoothed), ``cash_conversion`` (median operating cash flow over net income where income is positive), ``accrual_ratio`` (mean cash-flow
    accruals over assets), and ``composite``: the equal-weight mean of the cross-sectional z-scores of persistence, -predictability, -smoothness and -accrual_ratio (higher = better). Rows need ``min_years``."""
    f = book.as_of(day, ["FY"], tickers, ["net_income", "operating_cash_flow", "total_assets"])
    rows = []
    for tk, g in f.pivot_table(index=["ticker", "period_end"], columns="metric_code", values="value").groupby(level=0):
        g = g.droplevel(0).sort_index().dropna()
        if len(g) < min_years:
            continue
        roa, cfo = g["net_income"] / g["total_assets"], g["operating_cash_flow"] / g["total_assets"]
        x, y = roa.shift(1).dropna().to_numpy(), roa.iloc[1:].to_numpy()
        if np.var(x) <= 0:
            continue
        slope = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))
        res = y - (y.mean() + slope * (x - x.mean()))
        pos = g[g["net_income"] > 0]
        rows.append({"ticker": tk, "n_years": len(g), "persistence": slope, "predictability": float(res.std(ddof=2)) if len(res) > 2 else np.nan, "smoothness": float(roa.std(ddof=1) / cfo.std(ddof=1)) if cfo.std(ddof=1) > 0 else np.nan,
                     "cash_conversion": float((pos["operating_cash_flow"] / pos["net_income"]).median()) if len(pos) else np.nan, "accrual_ratio": float(((g["net_income"] - g["operating_cash_flow"]) / g["total_assets"]).mean())})
    df = pd.DataFrame(rows)
    if len(df) >= 3:
        z = lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0
        df["composite"] = (z(df["persistence"]) - z(df["predictability"]) - z(df["smoothness"]) - z(df["accrual_ratio"])) / 4.0
        df["composite_direction"] = "higher = better earnings quality (persistent, predictable, unsmoothed, low accruals)"
    return df
