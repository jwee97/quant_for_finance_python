"""Independent verification of the Fundamentals Lab data infrastructure (MASTER_SPEC 15.1): the point-in-time book, identities, provenance, confidence, fiscal alignment, standards, currency,
segments, corporate actions and jurisdictions. References are derived by hand or from the raw SEC files, never from the implementation under test."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fundamentals import canonical
from src.fundamentals.lab import actions, fiscal, fxconv, identities as idn, jurisdictions, segments, standards
from src.fundamentals.lab import earnings, factorlab, surprise, valuation
from src.fundamentals.lab.book import BookError, StatementBook, simulate_world
from tests.fundlab_verify_util import balanced_year, filing, rec, wilson

RAW = Path(__file__).parent / "fixtures" / "sec"


@pytest.fixture(scope="module")
def sec():
    return StatementBook.from_sec_fixtures()


def _raw(ticker):
    with gzip.open(RAW / f"{ticker}.json.gz", "rt", encoding="utf-8") as h:
        return json.load(h)["facts"]


# ---------------------------------------------------------------------------------------------------------------------------------------- real SEC files, read independently
def test_book_values_and_availability_match_the_raw_sec_files(sec):
    """Every figure of the book that comes straight from one us-gaap tag is looked up in the raw company-facts JSON: the value must be one the filer reported for that period end, and the availability
    date must be the day after the EARLIEST filing that carried that value (a later 10-K repeating a prior year is not a new publication)."""
    f = sec.frame
    f = f[f["source_metric"].astype(str).str.startswith("us-gaap:")]
    checked = bad_val = bad_date = 0
    examples = []
    for tk, g in f.groupby("ticker"):
        facts = _raw(tk)["us-gaap"]
        for r in g.itertuples():
            tag = r.source_metric.split(":", 1)[1]
            if tag not in facts:
                continue
            ents = [e for u in facts[tag]["units"].values() for e in u if e["end"] == str(r.period_end.date())]
            match = [e for e in ents if math.isclose(abs(e["val"]), abs(r.value), rel_tol=1e-9)]
            checked += 1
            if not match:
                bad_val += 1
                examples.append((tk, tag, str(r.period_end.date()), r.value, sorted({e["val"] for e in ents})[:3]))
                continue
            first = min(pd.Timestamp(e["filed"]) for e in match) + pd.Timedelta(days=1)
            if r.available_at != first:
                bad_date += 1
                examples.append((tk, tag, str(r.period_end.date()), str(r.available_at.date()), str(first.date())))
    assert checked > 700
    assert bad_val <= 0.02 * checked, examples[:8]
    assert bad_date <= 0.02 * checked, examples[:8]


def test_availability_never_precedes_the_period_end_and_is_never_the_period_end_on_real_filings(sec):
    f = sec.frame
    assert (f["available_at"] > f["period_end"]).all()
    lag = (f["available_at"] - f["period_end"]).dt.days
    assert lag.min() >= 20 and lag.max() < 120                    # real 10-K lags: weeks, never zero
    assert not f["availability_estimated"].any()


def test_real_identity_counts_are_recomputed_independently(sec):
    """Recompute the five identities straight from the long table (no use of validate/wide) and compare the pass/fail/not-testable counts the implementer reports (148 / 5 / 58 of 211)."""
    f = sec.frame
    w = f.pivot_table(index=["ticker", "period_end"], columns="metric_code", values="value")
    out = {"pass": 0, "fail": 0, "nt": 0}
    fails = []

    def judge(res, scale, tol, name, key):
        rel = abs(res) / scale
        if rel <= tol:
            out["pass"] += 1
        else:
            out["fail"] += 1
            fails.append((name, key))

    for key, r in w.iterrows():
        g = lambda c: None if c not in r or pd.isna(r[c]) else float(r[c])
        a, l, e = g("total_assets"), g("total_liabilities"), g("shareholders_equity")
        if None in (a, l, e):
            out["nt"] += 1
        else:
            judge(a - l - e - (g("minority_interest") or 0) - (g("temporary_equity") or 0), a, 0.005, "bs", key)
        for name, (x, y, z, tol) in {"gp": ("revenue", "cost_of_revenue", "gross_profit", 0.005), "pn": ("income_before_tax", "income_tax", "net_income", 0.03), "fcf": ("operating_cash_flow", "capital_expenditure", "free_cash_flow", 0.005)}.items():
            vx, vy, vz = g(x), g(y), g(z)
            if None in (vx, vy, vz):
                out["nt"] += 1
            else:
                judge(vx - vy - vz, max(abs(vx), abs(vz), 1.0), tol, name, key)
        s, lg, d = g("short_term_debt"), g("long_term_debt"), g("total_debt")
        if None in (s, lg, d):
            out["nt"] += 1
        else:
            judge(s + lg - d, max(abs(d), 1.0), 0.005, "debt", key)
    # cash flow to change in cash and retained earnings need two consecutive years
    for tk, g_ in w.groupby(level=0):
        g_ = g_.droplevel(0).sort_index()
        for i in range(1, len(g_)):
            r0, r1 = g_.iloc[i - 1], g_.iloc[i]
            gap = (g_.index[i] - g_.index[i - 1]).days
            if not 330 <= gap <= 400:
                continue
            c0 = r0.get("cash_and_equivalents") if pd.notna(r0.get("cash_and_equivalents")) else r0.get("cash")
            c1 = r1.get("cash_and_equivalents") if pd.notna(r1.get("cash_and_equivalents")) else r1.get("cash")
            cfs = [r1.get(k) for k in ("operating_cash_flow", "investing_cash_flow", "financing_cash_flow")]
            if any(pd.isna(x) for x in cfs) or pd.isna(c0) or pd.isna(c1):
                out["nt"] += 1
            else:
                judge(sum(cfs) - (c1 - c0), float(r1["total_assets"]), 0.02, "cf2cash", (tk, g_.index[i]))
            if any(pd.isna(x) for x in (r0.get("retained_earnings"), r1.get("retained_earnings"), r1.get("net_income"))):
                out["nt"] += 1
            else:
                judge((r1["retained_earnings"] - r0["retained_earnings"]) - (r1["net_income"] - (0 if pd.isna(r1.get("dividends_paid")) else r1["dividends_paid"])), float(r1["total_assets"]), 0.05, "re", (tk, g_.index[i]))
    v = idn.validate(sec, "2040-01-01")["summary"]
    assert (out["pass"], out["fail"], out["nt"]) == (v["pass"], v["fail"], v["not_testable"]) == (148, 5, 58)
    assert sorted(n for n, _ in fails) == ["cf2cash", "pn", "pn", "pn", "pn"]
    assert v["errors"] == 0 and v["by_check"]["balance_sheet"] == {"pass": 31, "fail": 0, "not_testable": 0}


def test_the_walmart_pretax_gap_is_noncontrolling_income_and_the_jpm_cash_gap_is_a_changed_cash_definition(sec):
    """The implementer's explanations of the five warning-level failures, checked against the raw source: Walmart's net income IS the parent's (NetIncomeLoss) so pretax - tax - NI is the income attributable
    to non-controlling interests (it is NEGATIVE in the year Walmart's NCI lost money); JPM's cash line changes tag between 2017 and 2018, which is the cash-flow break."""
    f = sec.frame
    w = f[(f.ticker == "WMT")].pivot_table(index="period_end", columns="metric_code", values="value")
    gap = (w["income_before_tax"] - w["income_tax"] - w["net_income"]).dropna()
    raw = _raw("WMT")["us-gaap"]
    year = lambda e: "start" in e and 350 <= (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days <= 380
    profit = {e["end"]: e["val"] for e in raw["ProfitLoss"]["units"]["USD"] if e["form"] == "10-K" and e["fp"] == "FY" and year(e)}      # consolidated net income (parent + non-controlling)
    parent = {e["end"]: e["val"] for e in raw["NetIncomeLoss"]["units"]["USD"] if e["form"] == "10-K" and e["fp"] == "FY" and year(e)}
    checked = 0
    for end, v in gap.items():
        k = str(end.date())
        if k in profit and k in parent:
            # pretax - tax equals CONSOLIDATED income, and the identity gap is consolidated minus parent income = NCI income
            assert abs((w.loc[end, "income_before_tax"] - w.loc[end, "income_tax"]) - profit[k]) <= 0.002 * abs(profit[k]), k
            assert abs(v - (profit[k] - parent[k])) <= 0.002 * abs(profit[k]), (k, v)
            checked += 1
    assert checked >= 6 and gap.min() < 0 < gap.max()
    jf = f[(f.ticker == "JPM") & (f.metric_code == "cash_and_equivalents")]
    assert jf["source_metric"].nunique() >= 2


def test_provenance_reports_missing_fields_instead_of_filling_them(sec):
    rep = idn.provenance_report(sec, "2040-01-01", "AAPL")
    assert rep["n"] > 300
    assert rep["coverage"]["provider"] == 1.0 and rep["coverage"]["source_metric"] == 1.0
    assert rep["coverage"]["accession"] == 0.0 and rep["coverage"]["extraction_method"] == 0.0            # the SEC provider path stores none: reported as missing
    assert all(x["accession"] is None for x in rep["figures"])
    # a derived figure is known from the day its LATEST input was public
    d = idn.derived_provenance(sec, "2040-01-01", "AAPL", "2023-09-30", ["operating_cash_flow", "capital_expenditure"], "ocf - capex")
    av = sec.as_of("2040-01-01", tickers=["AAPL"], metrics=["operating_cash_flow", "capital_expenditure"])
    av = av[av.period_end == "2023-09-30"]["available_at"].max()
    assert d["known_from"] == str(av.date()) and not d["missing"]
    d2 = idn.derived_provenance(sec, "2040-01-01", "AAPL", "2023-09-30", ["operating_cash_flow", "no_such_line"], "x")
    assert d2["missing"] == ["no_such_line"] and d2["inputs"][1]["value"] is None


# ---------------------------------------------------------------------------------------------------------------------------------------- point in time
def _restated_world():
    b = simulate_world(14, 6, 5)
    f = b.frame.copy()
    # restate total assets and revenue of one year of two companies a year after the filing: vintage 1
    rows = []
    for tk, yr in (("S001", 2013), ("S004", 2012)):
        sel = f[(f.ticker == tk) & (f.period_end.dt.year == yr) & f.metric_code.isin(["revenue", "net_income", "total_assets"])].copy()
        sel["value"] = sel["value"] * 1.07
        sel["vintage"] = 1
        sel["available_at"] = sel["available_at"] + pd.Timedelta(days=400)
        rows.append(sel)
    return StatementBook(pd.concat([f, *rows], ignore_index=True))


def _cut(book, day):
    f = book.frame
    return StatementBook(f[f["available_at"] <= pd.Timestamp(day)].reset_index(drop=True))


def test_rewriting_the_future_changes_nothing_that_is_visible_on_a_day_across_every_measure():
    """A restatement filed later and every filing after a day are deleted: everything computed AS OF that day must be bit-identical, for the book queries and for each research measure that takes a day."""
    full = _restated_world()
    day = pd.Timestamp("2014-01-15")
    cut = _cut(full, day)
    assert len(cut.frame) < len(full.frame)
    pd.testing.assert_frame_equal(full.as_of(day), cut.as_of(day))
    pd.testing.assert_frame_equal(full.wide(day), cut.wide(day))
    pd.testing.assert_frame_equal(full.pairs(day), cut.pairs(day))
    assert full.as_of(day)["vintage"].max() == 0                                          # the later vintage is invisible on that day
    assert full.as_of(day + pd.Timedelta(days=800))["vintage"].max() == 1
    assert idn.validate(full, day)["checks"] == idn.validate(cut, day)["checks"]
    pd.testing.assert_frame_equal(earnings.beneish(full, day), earnings.beneish(cut, day))
    pd.testing.assert_frame_equal(earnings.sloan_accruals(full, day), earnings.sloan_accruals(cut, day))
    pd.testing.assert_frame_equal(earnings.modified_jones(full, day), earnings.modified_jones(cut, day))
    pd.testing.assert_frame_equal(surprise.financing_panel(full, day), surprise.financing_panel(cut, day))
    pd.testing.assert_frame_equal(surprise.momentum_panel(full, day), surprise.momentum_panel(cut, day))
    pd.testing.assert_frame_equal(surprise.surprise_panel(full, day, "revenue", min_obs=2), surprise.surprise_panel(cut, day, "revenue", min_obs=2))
    pd.testing.assert_frame_equal(valuation.economic_profit(full, day, 0.08), valuation.economic_profit(cut, day, 0.08))
    pd.testing.assert_frame_equal(idn.book_confidence(full, day), idn.book_confidence(cut, day))
    e1 = factorlab.factor_events(full, ["roa", "gross_profitability", "f_score"], until=day)
    e2 = factorlab.factor_events(cut, ["roa", "gross_profitability", "f_score"])
    pd.testing.assert_frame_equal(e1.sort_values(["factor", "ticker", "period_end"]).reset_index(drop=True), e2.sort_values(["factor", "ticker", "period_end"]).reset_index(drop=True))


def test_a_restated_value_is_used_only_from_its_own_availability_date_and_the_old_vintage_before():
    r = filing("A", "2020-12-31", "2021-02-20", {"total_assets": 100, "revenue": 50})
    r += [rec("A", "2020-12-31", "total_assets", 130, "2022-03-01", vintage=1), rec("A", "2020-12-31", "total_assets", 150, "2023-03-01", vintage=2)]
    b = StatementBook.from_records(r)
    val = lambda day: float(b.as_of(day, metrics=["total_assets"])["value"].iloc[0])
    assert val("2021-02-21") == 100 and val("2022-03-01") == 100 and val("2022-03-02") == 130
    assert val("2023-03-01") == 130 and val("2023-03-02") == 150
    assert list(b.vintages("A", "total_assets", "2020-12-31")["vintage"]) == [0, 1, 2]
    # a restatement is NOT visible on the day it was filed (usable the next day), and revenue was never restated
    assert float(b.as_of("2030-01-01", metrics=["revenue"])["value"].iloc[0]) == 50


def test_filing_date_period_end_and_knowledge_date_are_three_different_dates():
    b = StatementBook.from_records(filing("A", "2020-12-31", "2021-02-20", {"revenue": 10}))
    row = b.frame.iloc[0]
    assert row["period_end"] == pd.Timestamp("2020-12-31") and row["available_at"] == pd.Timestamp("2021-02-21")
    assert b.as_of("2020-12-31").empty and b.as_of("2021-02-20").empty and len(b.as_of("2021-02-21")) == 1
    # an explicit availability wins over filed + 1; period end + a lag is flagged estimated
    b2 = StatementBook.from_records([{"ticker": "A", "period_end": "2020-12-31", "metric": "revenue", "value": 10, "available_at": "2021-03-05"}])
    assert b2.frame["available_at"].iloc[0] == pd.Timestamp("2021-03-05")
    with pytest.raises(BookError):
        StatementBook.from_records([{"ticker": "A", "period_end": "2020-12-31", "metric": "revenue", "value": 10, "available_at": "2020-12-30"}])


def test_the_platform_store_keeps_restatements_as_later_vintages_and_the_book_reads_them_point_in_time(tmp_path):
    from src.fundamentals.store import CompanyProfile, FundamentalsStore, PeriodStatement
    st = FundamentalsStore(tmp_path / "f.db")
    sid = st.upsert_security(CompanyProfile("manual", "A", "A", name="A", exchange="US", country="US", currency="USD"))
    st.store_financials(sid, "manual", [PeriodStatement("FY", "2020-12-31", {"revenue": 100.0, "total_assets": 500.0}, fiscal_year=2020, filing_date="2021-02-15", reporting_currency="USD")], retrieved="2021-02-16")
    c = st.store_financials(sid, "manual", [PeriodStatement("FY", "2020-12-31", {"revenue": 90.0, "total_assets": 500.0}, fiscal_year=2020, filing_date="2022-02-15", reporting_currency="USD")], retrieved="2022-03-01")
    assert c["vintages"] == 1
    b = StatementBook.from_store(st)
    v = b.vintages("A", "revenue", "2020-12-31")
    assert list(v["vintage"]) == [0, 1] and list(v["value"]) == [100.0, 90.0]
    assert v["available_at"].iloc[0] == pd.Timestamp("2021-02-16")                         # filing date + 1 day
    assert v["available_at"].iloc[1] >= pd.Timestamp("2022-02-16")                         # the day the restatement was first seen, never back-dated to the original filing
    assert float(b.as_of("2021-12-31", metrics=["revenue"])["value"].iloc[0]) == 100.0
    assert float(b.as_of("2022-06-01", metrics=["revenue"])["value"].iloc[0]) == 90.0


def test_pairs_use_the_prior_year_as_known_on_the_day_and_become_available_with_the_later_filing():
    r = filing("A", "2019-12-31", "2020-02-10", balanced_year()) + filing("A", "2020-12-31", "2021-03-01", balanced_year(1100.0))
    b = StatementBook.from_records(r)
    assert b.pairs("2021-02-28").empty                                                    # only one year public
    p = b.pairs("2021-03-02")
    assert len(p) == 1 and p["available_at"].iloc[0] == pd.Timestamp("2021-03-02") and p["revenue_p"].iloc[0] == 10000 and p["revenue"].iloc[0] == 11000


# ---------------------------------------------------------------------------------------------------------------------------------------- identities on hand-built filings
def test_identity_residuals_and_tolerance_boundaries_on_a_hand_built_filing():
    base = balanced_year()
    ok = StatementBook.from_records(filing("A", "2020-12-31", "2021-02-01", base))
    v = idn.validate(ok, "2021-12-31")
    assert v["summary"]["fail"] == 0 and v["summary"]["by_check"]["balance_sheet"]["pass"] == 1
    # break the balance sheet by exactly 0.4% and 0.6% of assets: tolerance is 0.5% of assets
    for gap, status in ((0.004, "pass"), (0.006, "fail")):
        b = dict(base, total_assets=base["total_assets"] * (1 + gap))
        r = idn.validate(StatementBook.from_records(filing("A", "2020-12-31", "2021-02-01", b)), "2021-12-31")["checks"]
        c = next(x for x in r if x["check"] == "balance_sheet")
        assert c["status"] == status and c["residual"] == pytest.approx(base["total_assets"] * gap) and c["relative"] == pytest.approx(gap / (1 + gap))
    # minority and redeemable equity belong to the right hand side
    b = dict(base, shareholders_equity=4000.0, minority_interest=600.0, temporary_equity=400.0)
    c = next(x for x in idn.validate(StatementBook.from_records(filing("A", "2020-12-31", "2021-02-01", b)), "2021-12-31")["checks"] if x["check"] == "balance_sheet")
    assert c["status"] == "pass" and abs(c["residual"]) < 1e-9
    # gross profit, pretax-minus-tax and free cash flow: one planted error each
    for name, field, delta in (("gross_profit", "gross_profit", 100.0), ("pretax_to_net", "net_income", 200.0), ("free_cash_flow", "free_cash_flow", 100.0), ("debt", "total_debt", 100.0)):
        b = dict(base)
        b[field] = base[field] + delta
        c = next(x for x in idn.validate(StatementBook.from_records(filing("A", "2020-12-31", "2021-02-01", b)), "2021-12-31")["checks"] if x["check"] == name)
        assert c["status"] == "fail" and abs(c["residual"]) == pytest.approx(delta)
    # a missing input makes the check untestable, never a pass
    b = {k: v for k, v in base.items() if k != "cost_of_revenue"}
    c = next(x for x in idn.validate(StatementBook.from_records(filing("A", "2020-12-31", "2021-02-01", b)), "2021-12-31")["checks"] if x["check"] == "gross_profit")
    assert c["status"] == "not_testable"


def test_cash_flow_reconciliation_and_quarters_to_year_on_hand_built_data():
    for fin, status, resid in ((-300.0, "pass", 0.0), (100.0, "fail", 400.0)):
        y0, y1 = balanced_year(cash_and_equivalents=2000.0), balanced_year(cash_and_equivalents=2500.0, operating_cash_flow=2000.0, investing_cash_flow=-1200.0, financing_cash_flow=fin)
        b = StatementBook.from_records(filing("A", "2019-12-31", "2020-02-01", y0) + filing("A", "2020-12-31", "2021-02-01", y1))
        c = next(x for x in idn.validate(b, "2021-12-31")["checks"] if x["check"] == "cash_flow_to_cash")
        assert c["status"] == status and c["residual"] == pytest.approx(resid) and c["relative"] == pytest.approx(resid / 12000)        # tolerance 2% of assets
    # four standalone quarters against the year, point in time: the check only exists once the fourth quarter is public
    r = []
    for q, (end, filed, v) in enumerate([("2020-03-31", "2020-05-01", 10), ("2020-06-30", "2020-08-01", 12), ("2020-09-30", "2020-11-01", 14), ("2020-12-31", "2021-02-10", 15)], 1):
        r.append(rec("A", end, "revenue", v, filed, fiscal_period=f"Q{q}"))
    r.append(rec("A", "2020-12-31", "revenue", 51.0, "2021-02-10", fiscal_period="FY"))
    b = StatementBook.from_records(r)
    chk = [x for x in idn.validate(b, "2021-03-01")["checks"] if x["check"] == "quarters_to_year"]
    assert len(chk) == 1 and chk[0]["status"] == "pass" and chk[0]["residual"] == pytest.approx(0.0)
    r[-1] = rec("A", "2020-12-31", "revenue", 60.0, "2021-02-10", fiscal_period="FY")
    chk = [x for x in idn.validate(StatementBook.from_records(r), "2021-03-01")["checks"] if x["check"] == "quarters_to_year"]
    assert chk[0]["status"] == "fail" and chk[0]["residual"] == pytest.approx(-9.0)
    assert not [x for x in idn.validate(b, "2021-01-15")["checks"] if x["check"] == "quarters_to_year"]


def test_the_simulated_world_passes_all_identities_by_construction_and_a_break_is_localised():
    b = simulate_world(20, 8, 9)
    v = idn.validate(b, "2040-01-01")
    assert v["summary"]["fail"] == 0 and v["summary"]["n"] == 20 * 8 * 5 + 2 * 20 * 7            # five per-year identities + two across-year identities
    f = b.frame.copy()
    m = (f.ticker == "S007") & (f.metric_code == "cost_of_revenue") & (f.period_end == pd.Timestamp("2012-12-31"))
    f.loc[m, "value"] *= 1.5
    v2 = idn.validate(StatementBook(f), "2040-01-01")
    failed = [(c["ticker"], c["period_end"], c["check"]) for c in v2["checks"] if c["status"] == "fail"]
    assert failed == [("S007", "2012-12-31", "gross_profit")]


# ---------------------------------------------------------------------------------------------------------------------------------------- confidence
def test_confidence_is_the_documented_sum_of_log_odds_and_moves_the_right_way():
    lg = lambda p: math.log(p / (1 - p))
    c = idn.confidence("pdf_ocr", 0.9, 2, 0, "agree", True)
    z = lg(0.60) + 0.5 * lg(0.9) + 0.8 * 2 + 1.2 + 0.7
    assert c["log_odds"] == pytest.approx(z) and c["score"] == pytest.approx(1 / (1 + math.exp(-z))) and c["heuristic"] and not c["calibrated"]
    base = idn.confidence("html_table")["score"]
    assert idn.confidence("html_table", identities_passed=1)["score"] > base > idn.confidence("html_table", identities_failed=1)["score"]
    assert idn.confidence("html_table", second_source="disagree")["score"] < base < idn.confidence("html_table", second_source="agree")["score"]
    assert idn.confidence("html_table", identities_passed=5)["score"] == idn.confidence("html_table", identities_passed=2)["score"]        # capped
    assert idn.confidence("xbrl")["score"] > idn.confidence("pdf_text")["score"] > idn.confidence("pdf_ocr")["score"]
    for bad in (dict(method="nope"), dict(second_source="x"), dict(scanner=1.5), dict(identities_passed=True), dict(identities_failed=-1)):
        with pytest.raises(ValueError):
            idn.confidence(**bad)


def test_confidence_calibration_report_matches_independent_ece_brier_and_isotonic_fit():
    sk = pytest.importorskip("sklearn.isotonic")
    rng = np.random.default_rng(4)
    s = rng.uniform(0.3, 1.0, 600)
    y = (rng.uniform(size=600) < np.clip(s - 0.1, 0, 1)).astype(float)         # over-confident scores
    rep = idn.calibration_report(s, y, bins=10)
    edges = np.linspace(0, 1, 11)
    ece = 0.0
    for b in range(10):
        m = (s >= edges[b]) & ((s < edges[b + 1]) if b < 9 else (s <= edges[b + 1]))
        if m.any():
            ece += m.mean() * abs(s[m].mean() - y[m].mean())
    assert rep["ece"] == pytest.approx(ece, abs=1e-12) and rep["brier"] == pytest.approx(np.mean((s - y) ** 2))
    iso = sk.IsotonicRegression(increasing=True).fit(s, y)
    for blk in rep["recalibration"]:
        assert iso.predict([blk["score_up_to"]])[0] == pytest.approx(blk["calibrated"], abs=1e-9)
    with pytest.raises(ValueError):
        idn.calibration_report(s[:10], y[:10])


def test_two_providers_that_agree_or_disagree_change_the_book_confidence():
    r = filing("A", "2020-12-31", "2021-02-01", {"revenue": 100.0, "net_income": 10.0})
    r += [rec("A", "2020-12-31", "revenue", 100.2, "2021-02-02", provider="p2"), rec("A", "2020-12-31", "net_income", 25.0, "2021-02-02", provider="p2")]
    c = idn.book_confidence(StatementBook.from_records(r), "2021-12-31").set_index("metric")
    assert c.loc["revenue", "second_source"] == "agree" and c.loc["net_income", "second_source"] == "disagree"
    assert c.loc["revenue", "score"] > c.loc["net_income", "score"]


# ---------------------------------------------------------------------------------------------------------------------------------------- fiscal alignment, quarters, TTM
def test_calendarisation_of_a_march_year_end_by_hand_and_its_availability():
    rows = [{"period_end": "2020-03-31", "value": 1200.0, "available_at": "2020-05-20"}, {"period_end": "2021-03-31", "value": 2400.0, "available_at": "2021-05-20"}]
    r = fiscal.calendarize_flow(rows, 2020)
    assert r["value"] == pytest.approx(3 / 12 * 1200 + 9 / 12 * 2400) and r["known_from"] == "2021-05-20"      # needs the LATER filing: no look-ahead
    with pytest.raises(ValueError):
        fiscal.calendarize_flow(rows, 2021)                                              # April-December 2021 is not covered
    with pytest.raises(ValueError):
        fiscal.calendarize_flow(rows[:1], 2020)
    st = fiscal.calendarize_stock([{"period_end": "2020-03-31", "value": 100.0, "available_at": "2020-05-20"}, {"period_end": "2021-03-31", "value": 200.0, "available_at": "2021-05-20"}], "2020-12-31")
    w = (pd.Timestamp("2020-12-31") - pd.Timestamp("2020-03-31")).days / 365
    assert st["value"] == pytest.approx(100 + 100 * w) and st["known_from"] == "2021-05-20"
    with pytest.raises(ValueError):
        fiscal.calendarize_stock([{"period_end": "2020-03-31", "value": 100.0, "available_at": "2020-05-20"}], "2021-12-31")      # never extrapolated
    # book level: the panel cell for 2020 exists only from the later filing
    b = StatementBook.from_records([rec("M", "2020-03-31", "revenue", 1200.0, "2020-05-19"), rec("M", "2021-03-31", "revenue", 2400.0, "2021-05-19"), rec("M", "2019-03-31", "revenue", 1000.0, "2019-05-19")])
    early = fiscal.calendarize_book(b, "2021-03-01", "revenue", "flow", ["M"], [2019, 2020])
    late = fiscal.calendarize_book(b, "2021-06-01", "revenue", "flow", ["M"], [2019, 2020])
    assert 2020 not in early.index and late.loc[2020, "M"] == pytest.approx(3 / 12 * 1200 + 9 / 12 * 2400)
    assert late.loc[2019, "M"] == pytest.approx(3 / 12 * 1000 + 9 / 12 * 1200)


def test_alignment_of_fiscal_calendars_and_52_53_week_years():
    a = fiscal.align("2020-09-26")                          # a 52-week year ending late September: Apple style
    assert a["fiscal_year"] == 2020 and a["nominal_month"] == [2020, 9] and a["calendar_quarter"] == 3
    assert fiscal.align("2021-01-30")["nominal_month"] == [2021, 1]                          # ends 1 day before a month end: that month
    assert fiscal.align("2020-03-31", 3)["fiscal_year"] == 2020 and fiscal.align("2019-12-31", 3)["fiscal_quarter"] == 3
    assert fiscal.align("2020-12-31", 3)["fiscal_year"] == 2021
    for bad in (0, 13, True, "3"):
        with pytest.raises(ValueError):
            fiscal.align("2020-01-01", bad)


def _cum_book(vintage_h1=None):
    r = [rec("Q", "2020-03-31", "revenue", 10, "2020-04-30", fiscal_period="Q1"), rec("Q", "2020-06-30", "revenue", 25, "2020-07-30", fiscal_period="H1"),
         rec("Q", "2020-09-30", "revenue", 45, "2020-10-30", fiscal_period="Q3YTD"), rec("Q", "2020-12-31", "revenue", 80, "2021-02-15", fiscal_period="FY"),
         rec("Q", "2021-03-31", "revenue", 12, "2021-04-30", fiscal_period="Q1"), rec("Q", "2021-06-30", "revenue", 30, "2021-07-30", fiscal_period="H1")]
    if vintage_h1:
        r.append(rec("Q", "2020-06-30", "revenue", vintage_h1, "2021-06-01", fiscal_period="H1", vintage=1))
    return StatementBook.from_records(r)


def test_standalone_quarters_decumulate_derive_q4_and_respect_availability():
    b = _cum_book()
    q = fiscal.standalone_quarters(b, "2021-03-01", "Q", "revenue")["years"][2020]
    assert [q["quarters"][k]["value"] for k in ("Q1", "Q2", "Q3", "Q4")] == [10, 15, 20, 35]
    assert q["closure"]["residual"] == 0 and q["quarters"]["Q4"]["available_from"] == "2021-02-16"        # Q4 needs the annual filing
    assert q["quarters"]["Q2"]["available_from"] == "2020-07-31"
    early = fiscal.standalone_quarters(b, "2020-12-01", "Q", "revenue")["years"][2020]
    assert "Q4" not in early["quarters"] and "closure" not in early
    assert fiscal.ttm(b, "2020-12-01", "Q", "revenue")["value"] is None                             # only three quarters public
    t = fiscal.ttm(b, "2021-03-01", "Q", "revenue")
    assert t["value"] == 80 and t["known_from"] == "2021-02-16"
    t2 = fiscal.ttm(b, "2021-08-01", "Q", "revenue")                                                # Q2'20..Q1'21 + Q2'21 -> last four: Q3'20, Q4'20, Q1'21, Q2'21
    assert t2["value"] == 20 + 35 + 12 + 18 and t2["quarters"][-1] == "2021-06-30"
    # a restated H1 (vintage 1) changes Q2 and Q3 only from its own date, and never rewrites what the earlier day saw
    r = _cum_book(vintage_h1=28)
    assert fiscal.standalone_quarters(r, "2021-05-30", "Q", "revenue")["years"][2020]["quarters"]["Q2"]["value"] == 15
    assert fiscal.standalone_quarters(r, "2021-06-05", "Q", "revenue")["years"][2020]["quarters"]["Q2"]["value"] == 18


def test_half_year_reporters_get_h2_and_no_quarters_and_frequencies_are_read_from_the_periods():
    r = [rec("H", "2020-06-30", "revenue", 40, "2020-08-30", fiscal_period="H1"), rec("H", "2020-12-31", "revenue", 100, "2021-02-28", fiscal_period="FY")]
    b = StatementBook.from_records(r)
    y = fiscal.standalone_quarters(b, "2021-06-01", "H", "revenue")["years"][2020]
    assert "H2" in y["quarters"] and y["quarters"]["H2"]["value"] == 60 and not {"Q1", "Q2", "Q3", "Q4"} & set(y["quarters"])
    assert fiscal.reporting_frequency(b, "H")["frequency"] == "semi-annual"
    assert fiscal.reporting_frequency(_cum_book(), "Q")["frequency"] == "quarterly"
    assert fiscal.reporting_frequency(StatementBook.from_records(filing("Z", "2020-12-31", "2021-02-01", {"revenue": 1})), "Z")["frequency"] == "annual"
    with pytest.raises(ValueError):
        fiscal.reporting_frequency(b, "NOPE")


# ---------------------------------------------------------------------------------------------------------------------------------------- standards and adjustments
def test_the_difference_table_is_unverified_everywhere_and_unknown_cells_are_marked():
    t = standards.differences()
    assert t["verified"] is False and all(r["verified"] is False for r in t["rows"]) and "no standard text" in t["note"]
    assert any(v == "?" for r in standards.DIFFERENCES for k, v in r.items() if k in ("j_gaap", "cas"))
    assert set(standards.differences(["IFRS", "K-IFRS"])["rows"][0]) >= {"topic", "ifrs", "verified"}
    with pytest.raises(ValueError):
        standards.differences(["GAAP-ish"])


def test_lifo_to_fifo_preserves_the_balance_sheet_identity_by_hand():
    # a balanced LIFO sheet: assets 1000 = liabilities 600 + equity 400; reserve 100 (prior 70), tax 25%
    r = standards.lifo_to_fifo(inventory=300, cost_of_revenue=2000, pretax_income=500, equity=400, lifo_reserve=100, lifo_reserve_prior=70, tax_rate=0.25)
    assert r["inventory"] == 400 and r["cost_of_revenue"] == 1970 and r["pretax_income"] == 530 and r["equity"] == pytest.approx(475) and r["deferred_tax_liability_added"] == pytest.approx(25)
    assert (1000 + 100) == pytest.approx((600 + 25) + 475) and abs(r["balance_check"]) < 1e-12
    for bad in (dict(lifo_reserve=-1), dict(tax_rate=0.9), dict(inventory=True), dict(inventory=float("nan"))):
        kw = dict(inventory=300, cost_of_revenue=2000, pretax_income=500, equity=400, lifo_reserve=100, lifo_reserve_prior=70, tax_rate=0.25) | bad
        with pytest.raises(ValueError):
            standards.lifo_to_fifo(**kw)


def test_leases_development_and_cash_flow_classification_by_hand():
    r = standards.operating_lease(ebitda=500, operating_lease_cost=80, total_debt=1000, operating_lease_liability=400)
    assert r["ebitda"] == 580 and r["total_debt"] == 1400 and r["leverage_before"] == 2.0 and r["leverage_after"] == pytest.approx(1400 / 580)
    d = standards.capitalised_development(rd_expense=100, capitalised=60, amortisation=20, operating_income=300, intangibles=500, net_capitalised_balance=150)
    assert d["operating_income"] == 260 and d["research_and_development"] == 140 and d["intangible_assets"] == 350 and d["investing_outflow_reclassified_to_operating"] == 60
    c = standards.cash_flow_classification(operating_cash_flow=1000, financing_cash_flow=-400, interest_paid=50, dividends_paid=100, interest_in_operating=False, dividends_in_operating=True)
    assert c["operating_cash_flow"] == 1000 - 50 + 100 and c["financing_cash_flow"] == -400 + 50 - 100 and c["total_unchanged"] == 0
    with pytest.raises(ValueError):
        standards.cash_flow_classification(1, 1, 1, 1, "yes", True)


# ---------------------------------------------------------------------------------------------------------------------------------------- currency
def _fx():
    days = pd.bdate_range("2020-01-01", "2021-12-31")
    rng = np.random.default_rng(3)
    eur = 0.9 * np.exp(np.cumsum(0.002 * rng.standard_normal(len(days))))
    return fxconv.FxTable(pd.DataFrame({"date": days, "currency": "EUR", "per_usd": eur})), pd.Series(eur, index=days)


def test_currency_conversion_hand_computed_rates_and_the_balance_sheet_identity_survives():
    fx, eur = _fx()
    v = balanced_year()
    r = filing("E", "2020-12-31", "2021-02-20", v, currency="EUR") + [rec("E", "2020-12-31", "eps_diluted", 1.5, "2021-02-20", currency="EUR"), rec("E", "2020-12-31", "weighted_avg_shares_diluted", 100.0, "2021-02-20", currency="EUR")]
    book = StatementBook.from_records(r)
    out = fxconv.convert_book(book, fx, "USD", "2021-12-31")
    assert out["converted"] == len(r) and not out["unconverted"]
    avg = eur["2020-01-01":"2020-12-31"].mean()           # per USD; the period is 2020-01-01 .. 2020-12-31
    spot = eur[:"2020-12-31"].iloc[-1]
    w = out["book"].wide("2021-12-31").iloc[0]
    assert w["revenue"] == pytest.approx(v["revenue"] / avg * 1.0) and w["net_income"] == pytest.approx(v["net_income"] / avg)
    assert w["total_assets"] == pytest.approx(v["total_assets"] / spot) and w["shareholders_equity"] == pytest.approx(v["shareholders_equity"] / spot)
    assert w["shares_outstanding"] == pytest.approx(v["shares_outstanding"]) and w["weighted_avg_shares_diluted"] == 100.0           # shares are not converted
    assert w["eps_diluted"] == pytest.approx(1.5 / avg)                                                                                # per-share flows at the average rate
    # identity: assets = liabilities + equity exactly (one closing rate), and a ratio of two flows is unchanged
    assert w["total_assets"] - w["total_liabilities"] - w["shareholders_equity"] == pytest.approx(0, abs=1e-9)
    assert w["gross_profit"] / w["revenue"] == pytest.approx(v["gross_profit"] / v["revenue"])
    ok = idn.validate(out["book"], "2021-12-31")
    assert ok["summary"]["by_check"]["balance_sheet"]["pass"] == 1 and ok["summary"]["fail"] == 0
    # availability is unchanged and rows already in the target currency pass through
    assert (out["book"].frame["available_at"] == pd.Timestamp("2021-02-21")).all()


def test_fx_spot_is_the_last_observation_on_or_before_the_date_and_never_a_later_one():
    t = fxconv.FxTable(pd.DataFrame({"date": ["2020-12-18", "2020-12-28", "2021-01-04"], "currency": "EUR", "per_usd": [0.80, 0.90, 1.00]}))
    assert t.spot("EUR", "2020-12-31") == 0.90 and t.spot("EUR", "2020-12-28") == 0.90 and t.spot("EUR", "2021-01-03") == 0.90
    with pytest.raises(ValueError):
        t.spot("EUR", "2020-12-10")                                                       # before any observation
    with pytest.raises(ValueError):
        t.spot("EUR", "2021-01-20")                                                       # 16 days after the last observation: beyond the 10-day tolerance
    assert fxconv.FxTable(pd.DataFrame({"date": ["2020-12-01"], "currency": "EUR", "per_usd": [0.8]})).rates.shape[0] == 1
    with pytest.raises(ValueError):
        fxconv.FxTable(pd.DataFrame({"date": ["2020-12-01"], "currency": "EUR", "per_usd": [0.0]}))
    assert t.pair_spot("EUR", "USD", "2020-12-31") == pytest.approx(1 / 0.90)


def test_a_missing_rate_leaves_the_figure_unconverted_and_listed_not_guessed():
    fx, _ = _fx()
    book = StatementBook.from_records(filing("Y", "2020-12-31", "2021-02-20", {"revenue": 10.0, "total_assets": 20.0}, currency="JPY"))
    out = fxconv.convert_book(book, fx, "USD", "2021-12-31")
    assert out["converted"] == 0 and out["unconverted"] and "JPY" in out["unconverted"][0]["reason"]
    with pytest.raises(ValueError):
        fxconv.convert_book(StatementBook.from_records(filing("Y", "2020-12-31", "2021-02-20", {"revenue": 10.0})), fx, "USD", "2021-12-31")


def test_cta_and_growth_decomposition_closed_forms():
    r = fxconv.translation_difference(net_income_local=50, change_in_equity_local=450, avg_rate_per_usd=0.9, opening_rate=0.88, closing_rate=0.95)
    open_eq, close_eq, ni = 400 / 0.88, 450 / 0.95, 50 / 0.9
    assert r["cta"] == pytest.approx(close_eq - open_eq - ni)
    g = fxconv.growth_decomposition(100, 110, 1.10, 1.21)
    assert g["local"] == pytest.approx(0.10) and g["fx_effect"] == pytest.approx(0.10) and g["reported"] == pytest.approx(1.1 * 1.1 - 1) and abs(g["identity_residual"]) < 1e-12
    for bad in (0, -1, True, float("nan")):
        with pytest.raises(ValueError):
            fxconv.growth_decomposition(100, 110, bad, 1.2)


def test_every_canonical_metric_is_classified_stock_flow_or_shares_as_an_accountant_would():
    """Independent classification of the whole vocabulary: a misfiled line would be translated at the wrong rate."""
    stock = {"cash", "cash_and_equivalents", "accounts_receivable", "inventory", "current_assets", "total_assets", "ppe", "goodwill", "intangible_assets", "accounts_payable", "current_liabilities", "short_term_debt",
             "long_term_debt", "total_debt", "total_liabilities", "shareholders_equity", "minority_interest", "preferred_equity", "temporary_equity", "retained_earnings"}
    shares = {"shares_outstanding", "weighted_avg_shares_diluted"}
    per_share = {"eps_basic", "eps_diluted"}
    for code, m in canonical.METRICS.items():
        want = "stock" if code in stock else "shares" if code in shares else "per_share" if code in per_share else "flow"
        assert m.kind == want, code


# ---------------------------------------------------------------------------------------------------------------------------------------- segments
def _seg_records(filed0="2021-02-20"):
    r = []
    for seg, rev in (("A", 600.0), ("B", 300.0), ("C", 150.0)):
        r.append({"ticker": "X", "period_end": "2020-12-31", "segment": seg, "kind": "operating", "metric": "revenue", "value": rev, "filed": filed0})
    r.append({"ticker": "X", "period_end": "2020-12-31", "segment": "elim", "kind": "eliminations", "metric": "revenue", "value": -50.0, "filed": filed0})
    return r


def test_segment_reconciliation_concentration_and_customer_disclosures_by_hand():
    sb = segments.SegmentBook.from_records(_seg_records())
    book = StatementBook.from_records([rec("X", "2020-12-31", "revenue", 1000.0, "2021-02-20")])
    r = segments.reconcile(sb, book, "2021-06-01", "X", "2020-12-31")
    rev = next(c for c in r["checks"] if c["metric"] == "revenue")
    assert rev["status"] == "pass" and rev["segment_sum"] == 1000.0 and rev["residual"] == 0.0
    off = StatementBook.from_records([rec("X", "2020-12-31", "revenue", 1100.0, "2021-02-20")])
    rev = next(c for c in segments.reconcile(sb, off, "2021-06-01", "X", "2020-12-31")["checks"] if c["metric"] == "revenue")
    assert rev["status"] == "fail" and rev["residual"] == -100.0                                           # a gap is reported, never plugged
    c = segments.concentration(sb, "2021-06-01", "X", "2020-12-31")
    sh = np.array([600, 300, 150]) / 1050
    assert c["hhi"] == pytest.approx((sh ** 2).sum()) and c["effective_segments"] == pytest.approx(1 / (sh ** 2).sum()) and c["largest"] == pytest.approx(600 / 1050)
    cu = segments.customers([{"customer": "a", "share": 0.2}, {"customer": "b", "share": 0.12}])
    assert cu["disclosed_share"] == pytest.approx(0.32) and cu["hhi_disclosed"] == pytest.approx(0.04 + 0.0144) and not cu["inconsistent"]
    assert segments.customers([{"customer": "a", "share": 0.7}, {"customer": "b", "share": 0.5}])["inconsistent"]


def test_segment_growth_as_first_reported_and_as_recast_and_point_in_time():
    r = []
    for end, filed, v, vin in (("2019-12-31", "2020-02-20", 100.0, 0), ("2020-12-31", "2021-02-20", 130.0, 0), ("2019-12-31", "2021-02-20", 120.0, 1)):
        r.append({"ticker": "X", "period_end": end, "segment": "A", "kind": "operating", "metric": "revenue", "value": v, "filed": filed, "vintage": vin})
    sb = segments.SegmentBook.from_records(r)
    g = segments.growth(sb, "2021-06-01", "X", "A")
    assert g["growth_as_first_reported"] == pytest.approx(0.30) and g["growth_as_recast"] == pytest.approx(130 / 120 - 1) and g["recast"]
    with pytest.raises(segments.SegmentError):
        segments.growth(sb, "2020-06-01", "X", "A")                                      # only one period public then
    assert sb.as_of("2020-06-01").shape[0] == 1 and float(sb.as_of("2021-06-01").loc[lambda d: d["period_end"] == pd.Timestamp("2019-12-31"), "value"].iloc[0]) == 120.0
    with pytest.raises(segments.SegmentError):
        segments.SegmentBook.from_records([{"ticker": "X", "period_end": "2020-12-31", "segment": "A", "metric": "revenue", "value": 1.0, "filed": "2020-06-01"}])


# ---------------------------------------------------------------------------------------------------------------------------------------- corporate actions
def test_split_adjustment_uses_only_splits_effective_by_the_research_date():
    sp = [{"date": "2020-08-31", "ratio": 4}, {"date": "2022-03-01", "ratio": 2}]
    assert actions.adjust_per_share(8.0, "2019-12-31", "2021-01-01", sp) == 2.0                    # only the 4:1 is known
    assert actions.adjust_per_share(8.0, "2019-12-31", "2023-01-01", sp) == 1.0                    # both
    assert actions.adjust_per_share(8.0, "2019-12-31", "2020-08-31", sp) == 2.0                    # effective on the day
    assert actions.adjust_per_share(8.0, "2020-12-31", "2021-12-31", sp) == 8.0                    # a figure after the split is already on the new basis
    assert actions.adjust_shares(100, "2019-12-31", "2021-01-01", sp) == 400
    assert actions.cumulative_ratio([{"date": "2021-01-01", "ratio": 0.1}], "2020-01-01", "2022-01-01") == pytest.approx(0.1)           # a reverse split
    for bad in ([{"date": "2020-01-01", "ratio": 1}], [{"date": "2020-01-01", "ratio": 0}], [{"date": "2020-01-01", "ratio": True}], [{"ratio": 2}]):
        with pytest.raises(actions.ActionError):
            actions.adjust_per_share(1.0, "2019-01-01", "2021-01-01", bad)


def test_market_cap_puts_the_filing_share_count_on_the_price_date_basis():
    m = actions.market_cap(price=150.0, price_day="2021-06-01", shares=1000.0, shares_period_end="2020-06-30", splits=[{"date": "2020-08-31", "ratio": 4}])
    assert m["market_cap"] == 150 * 4000 and m["naive_market_cap"] == 150000 and m["error_if_ignored"] == pytest.approx(0.75) and m["share_basis_ratio"] == 4
    assert actions.market_cap(100.0, "2020-07-01", 1000.0, "2020-06-30", [{"date": "2020-08-31", "ratio": 4}])["market_cap"] == 100000   # price before the split


def test_share_count_reconciliation_explains_known_splits_flags_unrecorded_ones_and_ignores_future_splits():
    r = []
    for end, filed, sh in (("2019-12-31", "2020-02-10", 100.0), ("2020-12-31", "2021-02-10", 410.0), ("2021-12-31", "2022-02-10", 805.0), ("2022-12-31", "2023-02-10", 1500.0)):
        r.append(rec("S", end, "shares_outstanding", sh, filed))
    b = StatementBook.from_records(r)
    res = actions.reconcile_shares(b, "2023-06-01", "S", [{"date": "2020-08-31", "ratio": 4}])
    st = [x["status"] for x in res["rows"]]
    assert st == ["explained_by_split", "possible_unrecorded_split", "unexplained"] and res["rows"][1]["candidate_ratio"] == 2
    # the split is not known on 2021-06-01 when the 2020 split is dated later than the research day -> same rows cannot see it
    early = actions.reconcile_shares(b, "2021-06-01", "S", [{"date": "2021-12-01", "ratio": 2}])
    assert early["rows"][0]["known_split_ratio"] == 1.0


def test_eps_check_flags_a_split_basis_error():
    r = filing("E", "2020-12-31", "2021-02-01", {"net_income": 100.0, "shares_outstanding": 50.0, "eps_diluted": 2.0}) + filing("E", "2019-12-31", "2020-02-01", {"net_income": 90.0, "shares_outstanding": 50.0, "eps_diluted": 7.2})
    rows = actions.eps_check(StatementBook.from_records(r), "2021-06-01", "E")["rows"]
    assert [x["status"] for x in rows] == ["fail", "pass"] and rows[0]["implied_eps"] == 1.8


# ---------------------------------------------------------------------------------------------------------------------------------------- jurisdictions
def test_the_five_markets_and_what_a_program_may_do_there():
    m = jurisdictions.support_matrix({})
    by = {r["country"]: r for r in m["markets"]}
    assert set(by) == {"US", "JP", "KR", "SG", "CN"}
    assert by["SG"]["best_access"] == "links_only" and by["CN"]["best_access"] == "links_only"
    assert {by["US"]["best_access"], by["JP"]["best_access"], by["KR"]["best_access"]} == {"api"}
    assert all(r["regime_verified"] is False for r in m["markets"]) and "unverified" in m["note"].lower() or "not verified" in m["note"].lower()
    assert all("no live request" in c["live_check"] for r in m["markets"] for c in r["connectors"])
    plan = jurisdictions.ingestion_plan("SG", "interim", {})
    assert any("no interface for programs" in s for s in plan["steps"]) and any("Report import" in s for s in plan["steps"])
    with pytest.raises(ValueError):
        jurisdictions.ingestion_plan("BR")


def test_links_only_connectors_do_not_search_list_or_crawl_and_only_take_links_on_their_own_host():
    from src.fundamentals.errors import FundamentalsError
    from src.fundamentals.filings import registry

    class Spy:
        calls = 0

        def __call__(self, *a, **k):
            Spy.calls += 1
            raise AssertionError("a links-only connector must not touch the network on its own")

    for name in ("sgx", "cninfo", "sse", "szse"):
        c = registry.make(name, Spy(), {})
        out = c.list_filings({"ticker": "X"}, "2020-01-01", "2021-01-01")
        assert out["filings"] == [] and out["complete"] is False and "restricts automated collection" in out["note"]
        with pytest.raises(FundamentalsError):
            c.get(type("R", (), {"url": "https://evil.example.com/a.pdf", "doc_id": "a", "title": "annual report", "filed_at": None})())
        with pytest.raises(FundamentalsError):
            c.get(type("R", (), {"url": None, "doc_id": "a", "title": "", "filed_at": None})())
    assert Spy.calls == 0


def test_real_apple_four_for_one_split_is_explained_when_recorded_and_flagged_as_unrecorded_when_not(sec):
    """HISTORICAL: Apple's share count in the SEC file jumps from 4.44 billion (FY2019) to 16.98 billion (FY2020), the 4-for-1 split of 31 August 2020. EPS implied by net income and shares matches the reported EPS."""
    with_split = actions.reconcile_shares(sec, "2040-01-01", "AAPL", [{"date": "2020-08-31", "ratio": 4}])
    row = next(r for r in with_split["rows"] if r["to"].startswith("2020-"))
    assert row["status"] == "explained_by_split" and row["known_split_ratio"] == 4.0 and 0.9 < row["change_after_known_splits"] < 1.05
    without = actions.reconcile_shares(sec, "2040-01-01", "AAPL", [])
    row = next(r for r in without["rows"] if r["to"].startswith("2020-"))
    assert row["status"] == "possible_unrecorded_split" and row["candidate_ratio"] == 4
    assert all(r["status"] in ("no_action", "explained_by_split") for r in with_split["rows"])
    eps = actions.eps_check(sec, "2040-01-01", "AAPL")["rows"]
    assert all(r["status"] == "pass" for r in eps if r["status"] != "not_testable") and sum(r["status"] == "pass" for r in eps) >= 8
