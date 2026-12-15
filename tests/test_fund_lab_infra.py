"""Fundamentals Lab expansion, part 15.1: the data infrastructure (statement book, identities, fiscal alignment, standards, currency, segments, corporate actions, provenance, confidence, jurisdictions).

Hand-built filings fixtures with known answers, point-in-time tests that rewrite the future, positive and negative controls, and the four real SEC files bundled for tests (HISTORICAL data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fundamentals.lab import actions, fiscal, fxconv, identities as idn, jurisdictions, segments, standards
from src.fundamentals.lab.book import BookError, StatementBook, simulate_world


def rec(ticker, end, metric, value, filed, **kw):
    return {"ticker": ticker, "period_end": end, "metric": metric, "value": value, "filed": filed, **kw}


def balance(ticker, end, filed, a, l, e, **kw):
    return [rec(ticker, end, "total_assets", a, filed, **kw), rec(ticker, end, "total_liabilities", l, filed, **kw), rec(ticker, end, "shareholders_equity", e, filed, **kw)]


# ------------------------------------------------------------------------------------------------------------------------------------ the book
def test_as_of_rewrites_the_future_a_restatement_filed_later_is_invisible_before_its_date():
    r = balance("A", "2020-12-31", "2021-02-20", 100, 60, 40)
    r += [rec("A", "2020-12-31", "total_assets", 130, "2022-03-01", vintage=1)]                      # restated a year later
    b = StatementBook.from_records(r)
    before = b.as_of("2021-12-31", metrics=["total_assets"])
    after = b.as_of("2022-06-01", metrics=["total_assets"])
    assert float(before["value"].iloc[0]) == 100 and int(before["vintage"].iloc[0]) == 0
    assert float(after["value"].iloc[0]) == 130 and int(after["vintage"].iloc[0]) == 1
    # rewriting the future: dropping everything filed after 2021-12-31 cannot change what was visible on 2021-12-31
    cut = StatementBook.from_records(r[:3])
    pd.testing.assert_frame_equal(cut.as_of("2021-12-31").reset_index(drop=True), b.as_of("2021-12-31").reset_index(drop=True))
    assert b.as_of("2021-02-20").empty                                                                # filed on the 20th: public from the 21st


def test_the_book_refuses_look_ahead_unknown_metrics_missing_dates_and_bad_numbers():
    with pytest.raises(BookError, match="before the period ended"):
        StatementBook.from_records([rec("A", "2020-12-31", "revenue", 1, "2020-06-01")])
    with pytest.raises(BookError, match="unknown metric"):
        StatementBook.from_records([rec("A", "2020-12-31", "revnue", 1, "2021-02-01")])
    with pytest.raises(BookError, match="no public date"):
        StatementBook.from_records([{"ticker": "A", "period_end": "2020-12-31", "metric": "revenue", "value": 1}])
    for bad in (True, "7", float("nan"), float("inf"), None):
        with pytest.raises(BookError):
            StatementBook.from_records([rec("A", "2020-12-31", "revenue", bad, "2021-02-01")])
    est = StatementBook.from_records([{"ticker": "A", "period_end": "2020-12-31", "metric": "revenue", "value": 1}], default_lag_days=90)
    assert bool(est.frame["availability_estimated"].iloc[0]) and est.frame["available_at"].iloc[0] == pd.Timestamp("2021-03-31")


# ------------------------------------------------------------------------------------------------------------------------------------ identities
def test_identities_hold_exactly_on_the_simulated_world_and_a_planted_break_is_found():
    b = simulate_world(12, 6, 3)
    v = idn.validate(b, "2040-01-01")
    assert v["summary"]["fail"] == 0 and v["summary"]["errors"] == 0
    assert v["summary"]["by_check"]["cash_flow_to_cash"]["pass"] == 12 * 5
    bad = b.frame.copy()
    k = (bad["ticker"] == "S002") & (bad["metric_code"] == "total_assets") & (bad["period_end"] == bad["period_end"].max())
    bad.loc[k, "value"] *= 1.10
    v2 = idn.validate(StatementBook(bad), "2040-01-01")
    fails = [c for c in v2["checks"] if c["status"] == "fail"]
    assert {(c["ticker"], c["check"]) for c in fails} == {("S002", "balance_sheet")}
    assert abs(fails[0]["relative"] - 0.0909) < 0.002                                                  # 0.10 A / 1.10 A


def test_identity_tolerances_are_validated_and_a_missing_line_is_not_testable_not_assumed():
    b = StatementBook.from_records(balance("A", "2020-12-31", "2021-02-01", 100, 60, 41))
    v = idn.validate(b, "2021-06-01")
    bs = [c for c in v["checks"] if c["check"] == "balance_sheet"][0]
    assert bs["status"] == "fail" and bs["residual"] == -1.0
    assert idn.validate(b, "2021-06-01", tolerances={"balance_sheet": 0.02})["checks"][0]["status"] == "pass"
    gp = [c for c in v["checks"] if c["check"] == "gross_profit"][0]
    assert gp["status"] == "not_testable"
    for bad in ({"nope": 0.1}, {"balance_sheet": True}, {"balance_sheet": -1}, {"balance_sheet": "x"}):
        with pytest.raises(ValueError):
            idn.validate(b, "2021-06-01", tolerances=bad)


def test_validation_is_point_in_time_a_later_restatement_does_not_repair_or_break_an_earlier_day():
    r = balance("A", "2020-12-31", "2021-02-01", 100, 60, 41) + [rec("A", "2020-12-31", "shareholders_equity", 40, "2022-02-01", vintage=1)]
    b = StatementBook.from_records(r)
    assert idn.validate(b, "2021-06-01", tolerances={})["summary"]["fail"] == 1
    assert idn.validate(b, "2022-06-01")["summary"]["fail"] == 0


def test_quarters_to_year_closes_on_standalone_quarters_and_fails_when_one_is_wrong():
    recs = [rec("A", "2020-12-31", "revenue", 600, "2021-02-15")]
    for q, end, v in (("Q1", "2020-03-31", 100), ("Q2", "2020-06-30", 150), ("Q3", "2020-09-30", 140), ("Q4", "2020-12-31", 210)):
        recs.append(rec("A", end, "revenue", v, "2021-02-15", fiscal_period=q))
    b = StatementBook.from_records(recs)
    c = [x for x in idn.validate(b, "2021-06-01")["checks"] if x["check"] == "quarters_to_year"]
    assert len(c) == 1 and c[0]["status"] == "pass" and abs(c[0]["residual"]) < 1e-9
    recs[4]["value"] = 180
    c2 = [x for x in idn.validate(StatementBook.from_records(recs), "2021-06-01")["checks"] if x["check"] == "quarters_to_year"]
    assert c2[0]["status"] == "fail" and abs(c2[0]["residual"] + 30) < 1e-9


def test_real_sec_filings_satisfy_the_balance_sheet_and_the_documented_gaps_are_not_errors():
    b = StatementBook.from_sec_fixtures()
    v = idn.validate(b, "2030-01-01")
    by = v["summary"]["by_check"]
    assert by["balance_sheet"]["fail"] == 0 and by["balance_sheet"]["pass"] >= 30                    # real filings: the balance sheet closes within half a per cent
    assert by["gross_profit"]["fail"] == 0 and by["free_cash_flow"]["fail"] == 0
    assert v["summary"]["errors"] == 0                                                                # the only failures are warnings: net income attributable to the parent (Walmart) and a bank's cash definition (JPMorgan)
    assert {c["check"] for c in v["checks"] if c["status"] == "fail"} <= {"pretax_to_net", "cash_flow_to_cash"}


# ------------------------------------------------------------------------------------------------------------------------------------ provenance and confidence
def test_provenance_reports_sources_and_missing_fields_and_derived_inputs():
    b = StatementBook.from_sec_fixtures(("AAPL",))
    p = idn.provenance_report(b, "2030-01-01", "AAPL", ["revenue", "net_income"])
    assert p["n"] > 0 and p["coverage"]["provider"] == 1.0 and p["coverage"]["source_metric"] == 1.0
    assert p["coverage"]["accession"] == 0.0                                                          # this source carried no accession: reported as missing, never filled
    assert all(f["source_metric"].startswith(("us-gaap:", "dei:", "derived")) for f in p["figures"])
    d = idn.derived_provenance(b, "2030-01-01", "AAPL", "2019-09-28", ["revenue", "cost_of_revenue", "nonexistent_line"], "revenue - cost_of_revenue")
    assert d["missing"] == ["nonexistent_line"] and d["known_from"] is not None
    early = idn.derived_provenance(b, "2016-01-01", "AAPL", "2019-09-28", ["revenue"], "x")
    assert early["missing"] == ["revenue"] and early["known_from"] is None


def test_confidence_orders_methods_and_responds_to_evidence_and_is_labelled_uncalibrated():
    base = idn.confidence("pdf_ocr")["score"]
    assert idn.confidence("xbrl")["score"] > idn.confidence("html_table")["score"] > idn.confidence("pdf_text")["score"] > base > idn.confidence("ai_extract")["score"]
    assert idn.confidence("pdf_text", identities_passed=1)["score"] > idn.confidence("pdf_text")["score"] > idn.confidence("pdf_text", identities_failed=1)["score"]
    assert idn.confidence("pdf_text", second_source="agree")["score"] > idn.confidence("pdf_text")["score"] > idn.confidence("pdf_text", second_source="disagree")["score"]
    c = idn.confidence("xbrl", scanner=0.9, identities_passed=5, second_source="agree", confirmed=True)
    assert 0 < c["score"] < 1 and c["calibrated"] is False and abs(sum(c["contributions"].values()) - c["log_odds"]) < 1e-12
    assert idn.confidence("pdf_text", scanner=0.95)["score"] > idn.confidence("pdf_text", scanner=0.2)["score"]
    for kw in ({"method": "bogus"}, {"scanner": 1.5}, {"scanner": True}, {"second_source": "x"}, {"identities_failed": -1}, {"identities_passed": True}):
        with pytest.raises(ValueError):
            idn.confidence(**{"method": "xbrl", **kw})


def test_book_confidence_penalises_a_figure_in_a_failed_identity():
    b = StatementBook.from_records(balance("A", "2020-12-31", "2021-02-01", 100, 60, 40, provider="manual") + balance("B", "2020-12-31", "2021-02-01", 100, 60, 50, provider="manual"))
    c = idn.book_confidence(b, "2021-06-01").set_index(["ticker", "metric"])
    assert c.loc[("A", "total_assets"), "score"] > c.loc[("B", "total_assets"), "score"]
    assert c.loc[("A", "total_assets"), "identities_passed"] == 1 and c.loc[("B", "total_assets"), "identities_failed"] == 1


def test_calibration_report_measures_reliability_and_recalibrates_monotonically():
    rng = np.random.default_rng(0)
    s = rng.uniform(0.5, 1.0, 4000)
    y_ok = (rng.uniform(size=4000) < s).astype(float)                                                 # a calibrated scorer
    good = idn.calibration_report(s, y_ok)
    assert good["ece"] < 0.04
    y_bad = (rng.uniform(size=4000) < s * 0.7).astype(float)                                          # an over-confident scorer
    bad = idn.calibration_report(s, y_bad)
    assert bad["ece"] > 0.15 and bad["brier"] > good["brier"]
    cal = [r["calibrated"] for r in bad["recalibration"]]
    assert all(a <= b + 1e-12 for a, b in zip(cal, cal[1:]))
    with pytest.raises(ValueError):
        idn.calibration_report(s[:10], y_ok[:10])
    with pytest.raises(ValueError):
        idn.calibration_report(np.full(60, 1.5), np.ones(60))


# ------------------------------------------------------------------------------------------------------------------------------------ fiscal alignment
def test_align_handles_year_ends_and_52_53_week_years():
    a = fiscal.align("2021-03-31", 3)
    assert (a["fiscal_year"], a["fiscal_quarter"], a["calendar_quarter"]) == (2021, 4, 1)
    a = fiscal.align("2020-09-26", 9)                                                                  # Apple's 52/53-week year ends a few days before the month end: still a September year
    assert a["fiscal_year"] == 2020 and a["fiscal_quarter"] == 4 and a["nominal_month"] == [2020, 9]
    a = fiscal.align("2020-12-31", 3)
    assert (a["fiscal_year"], a["fiscal_quarter"]) == (2021, 3)
    assert fiscal.align("2020-12-31")["fiscal_year"] == 2020
    with pytest.raises(ValueError):
        fiscal.align("2020-12-31", 13)
    with pytest.raises(ValueError):
        fiscal.align("2020-12-31", True)


def test_calendarize_flow_is_the_month_weighted_sum_and_waits_for_the_later_filing():
    rows = [{"period_end": "2020-03-31", "value": 100.0, "available_at": "2020-05-30"}, {"period_end": "2021-03-31", "value": 200.0, "available_at": "2021-05-30"},
            {"period_end": "2019-03-31", "value": 80.0, "available_at": "2019-05-30"}]
    r = fiscal.calendarize_flow(rows, 2020)
    assert abs(r["value"] - (0.25 * 100 + 0.75 * 200)) < 1e-12 and r["known_from"] == "2021-05-30"
    assert abs(sum(w["weight"] for w in r["weights"]) - 1.0) < 1e-12
    with pytest.raises(ValueError, match="missing neighbouring"):
        fiscal.calendarize_flow(rows[:2], 2021)                                                         # the year to March 2022 is not held
    # a December year end calendarises to itself
    assert fiscal.calendarize_flow([{"period_end": "2020-12-31", "value": 7.0, "available_at": "2021-02-01"}], 2020)["value"] == 7.0


def test_calendarize_book_is_point_in_time():
    recs = []
    for y, v in ((2019, 80), (2020, 100), (2021, 200)):
        recs.append(rec("T", f"{y}-03-31", "revenue", v, f"{y}-05-29"))
    b = StatementBook.from_records(recs)
    early = fiscal.calendarize_book(b, "2021-01-01", "revenue", cal_years=[2020])
    late = fiscal.calendarize_book(b, "2021-12-31", "revenue", cal_years=[2020])
    assert early.empty or np.isnan(early.get("T", pd.Series([np.nan])).iloc[0])
    assert abs(float(late["T"].loc[2020]) - 175.0) < 1e-12


def test_calendarize_stock_interpolates_between_balance_sheets_and_never_extrapolates():
    rows = [{"period_end": "2020-03-31", "value": 100.0, "available_at": "2020-05-30"}, {"period_end": "2021-03-31", "value": 200.0, "available_at": "2021-05-30"}]
    s = fiscal.calendarize_stock(rows, "2020-09-30")
    assert s["interpolated"] and abs(s["value"] - (100 + 100 * 183 / 365)) < 1e-9 and s["known_from"] == "2021-05-30"
    assert fiscal.calendarize_stock(rows, "2020-03-31")["value"] == 100.0
    with pytest.raises(ValueError, match="not extrapolated"):
        fiscal.calendarize_stock(rows, "2021-12-31")


def cumulative(ticker="Q"):
    return StatementBook.from_records([rec(ticker, "2020-03-31", "operating_cash_flow", 100, "2020-05-10", fiscal_period="Q1"), rec(ticker, "2020-06-30", "operating_cash_flow", 250, "2020-08-10", fiscal_period="H1"),
                                       rec(ticker, "2020-09-30", "operating_cash_flow", 390, "2020-11-10", fiscal_period="Q3YTD"), rec(ticker, "2020-12-31", "operating_cash_flow", 600, "2021-02-20", fiscal_period="FY")])


def test_standalone_quarters_difference_the_cumulative_figures_and_close_to_the_year():
    r = fiscal.standalone_quarters(cumulative(), "2021-06-01", "Q", "operating_cash_flow")
    q = r["years"][2020]["quarters"]
    assert [q[k]["value"] for k in ("Q1", "Q2", "Q3", "Q4")] == [100, 150, 140, 210]
    assert r["years"][2020]["closure"]["residual"] == 0
    assert q["Q4"]["available_from"] == "2021-02-21" and q["Q2"]["available_from"] == "2020-08-11"
    early = fiscal.standalone_quarters(cumulative(), "2020-12-01", "Q", "operating_cash_flow")["years"][2020]["quarters"]
    assert set(early) == {"Q1", "Q2", "Q3"}                                                            # Q4 needs the annual filing: not public yet
    t = fiscal.ttm(cumulative(), "2021-06-01", "Q", "operating_cash_flow")
    assert t["value"] == 600 and t["known_from"] == "2021-02-21"
    assert fiscal.ttm(cumulative(), "2020-12-01", "Q", "operating_cash_flow")["value"] is None


def test_a_half_year_reporter_yields_the_second_half_and_is_detected_as_semi_annual():
    b = StatementBook.from_records([rec("H", "2020-06-30", "revenue", 40, "2020-08-20", fiscal_period="H1"), rec("H", "2020-12-31", "revenue", 100, "2021-02-20", fiscal_period="FY")])
    q = fiscal.standalone_quarters(b, "2021-06-01", "H", "revenue")["years"][2020]["quarters"]
    assert q["H2"]["value"] == 60 and "Q2" not in q
    assert fiscal.reporting_frequency(b, "H")["frequency"] == "semi-annual"
    assert fiscal.reporting_frequency(cumulative(), "Q")["frequency"] == "quarterly"
    assert fiscal.reporting_frequency(StatementBook.from_records(balance("A", "2020-12-31", "2021-02-01", 1, 1, 0)), "A")["frequency"] == "annual"


# ------------------------------------------------------------------------------------------------------------------------------------ standards
def test_lifo_to_fifo_preserves_the_balance_sheet_identity():
    r = standards.lifo_to_fifo(inventory=500, cost_of_revenue=2000, pretax_income=300, equity=900, lifo_reserve=80, lifo_reserve_prior=50, tax_rate=0.25)
    assert r["inventory"] == 580 and r["cost_of_revenue"] == 1970 and r["pretax_income"] == 330
    assert abs(r["equity"] - (900 + 60)) < 1e-12 and abs(r["deferred_tax_liability_added"] - 20) < 1e-12
    assert abs(r["assets_added"] - (r["equity"] - 900 + r["deferred_tax_liability_added"])) < 1e-12 and r["balance_check"] == 0
    for kw in ({"lifo_reserve": -1}, {"tax_rate": 0.9}, {"inventory": True}, {"equity": float("nan")}):
        with pytest.raises(ValueError):
            standards.lifo_to_fifo(**{**dict(inventory=500, cost_of_revenue=2000, pretax_income=300, equity=900, lifo_reserve=80, lifo_reserve_prior=50, tax_rate=0.25), **kw})


def test_development_lease_and_cash_flow_adjustments_are_exact_arithmetic():
    r = standards.capitalised_development(rd_expense=100, capitalised=40, amortisation=25, operating_income=500, intangibles=900, net_capitalised_balance=120)
    assert r["research_and_development"] == 115 and r["operating_income"] == 485 and r["intangible_assets"] == 780
    r = standards.operating_lease(ebitda=1000, operating_lease_cost=150, total_debt=2000, operating_lease_liability=700)
    assert r["ebitda"] == 1150 and r["total_debt"] == 2700 and abs(r["leverage_before"] - 2.0) < 1e-12 and abs(r["leverage_after"] - 2700 / 1150) < 1e-12
    r = standards.cash_flow_classification(500, -300, 40, 60, interest_in_operating=False, dividends_in_operating=True)
    assert r["operating_cash_flow"] == 500 - 40 + 60 and r["financing_cash_flow"] == -300 + 40 - 60 and r["total_unchanged"] == 0
    with pytest.raises(ValueError):
        standards.cash_flow_classification(500, -300, 40, 60, interest_in_operating="no", dividends_in_operating=True)


def test_the_difference_table_is_marked_unverified_and_filters_by_standard():
    d = standards.differences(["US GAAP", "K-IFRS"])
    assert d["verified"] is False and all(r["verified"] is False for r in d["rows"])
    assert all("j_gaap" not in r and "cas" not in r for r in d["rows"]) and all("us_gaap" in r and "ifrs" in r for r in d["rows"])
    with pytest.raises(ValueError):
        standards.differences(["GAAP"])


# ------------------------------------------------------------------------------------------------------------------------------------ currency
def fx_table():
    days = pd.bdate_range("2019-12-01", "2021-03-31")
    rows = []
    for d in days:
        rows.append({"date": d, "currency": "EUR", "per_usd": 0.9 + 0.1 * (d - days[0]).days / 500.0})        # the euro weakens through time: more euros per dollar
        rows.append({"date": d, "currency": "JPY", "per_usd": 110.0})
    return fxconv.FxTable(pd.DataFrame(rows))


def test_spot_uses_only_the_past_and_the_average_only_the_period():
    fx = fx_table()
    s = fx.spot("EUR", "2020-06-30")
    assert s == fx._by["EUR"].loc[:"2020-06-30"].iloc[-1]
    with pytest.raises(ValueError, match="within 10 days"):
        fx.spot("EUR", "2019-11-15")                                                                    # before the first observation: nothing from the future is used
    a = fx.average("EUR", "2020-01-01", "2020-03-31")
    w = fx._by["EUR"]["2020-01-01":"2020-03-31"]
    assert abs(a - w.mean()) < 1e-15
    with pytest.raises(ValueError, match="at least"):
        fx.average("EUR", "2020-03-01", "2020-03-03")
    assert fx.pair_spot("EUR", "JPY", "2020-06-30") == pytest.approx(110.0 / s)


def test_conversion_flows_at_average_stocks_at_closing_shares_untouched_and_identity_survives():
    fx = fx_table()
    recs = balance("E", "2020-12-31", "2021-02-15", 1000, 600, 400, currency="EUR") + [rec("E", "2020-12-31", "revenue", 500, "2021-02-15", currency="EUR"), rec("E", "2020-12-31", "net_income", 50, "2021-02-15", currency="EUR"),
                                                                                         rec("E", "2020-12-31", "shares_outstanding", 10, "2021-02-15", currency="EUR")]
    b = StatementBook.from_records(recs)
    out = fxconv.convert_book(b, fx, "USD", "2021-03-01")
    w = out["book"].wide("2021-03-01").iloc[0]
    close, avg = fx.spot("EUR", "2020-12-31"), fx.average("EUR", "2020-01-01", "2020-12-31")
    assert w["total_assets"] == pytest.approx(1000 / close) and w["revenue"] == pytest.approx(500 / avg) and w["shares_outstanding"] == 10
    assert abs(w["total_assets"] - w["total_liabilities"] - w["shareholders_equity"]) < 1e-9             # the identity survives exactly
    assert w["net_income"] / w["revenue"] == pytest.approx(0.1)                                           # a ratio of two flows is unchanged
    assert (out["book"].frame["currency"] == "USD").all() and out["unconverted"] == []
    jp = fxconv.convert_book(StatementBook.from_records([rec("J", "2020-12-31", "revenue", 11000, "2021-02-15", currency="JPY")]), fx, "USD", "2021-03-01")
    assert jp["book"].wide("2021-03-01").iloc[0]["revenue"] == pytest.approx(100.0)


def test_conversion_lists_what_it_cannot_convert_and_refuses_an_unrecorded_currency():
    fx = fx_table()
    b = StatementBook.from_records([rec("K", "2020-12-31", "revenue", 5, "2021-02-15", currency="KRW")])
    out = fxconv.convert_book(b, fx, "USD", "2021-03-01")
    assert out["converted"] == 0 and "no rates for KRW" in out["unconverted"][0]["reason"] and out["book"] is None
    with pytest.raises(ValueError, match="not recorded"):
        fxconv.convert_book(StatementBook.from_records([rec("K", "2020-12-31", "revenue", 5, "2021-02-15")]), fx, "USD", "2021-03-01")
    with pytest.raises(ValueError):
        fxconv.FxTable(pd.DataFrame({"date": ["2020-01-01"], "currency": ["EUR"], "per_usd": [0.0]}))


def test_conversion_at_a_day_uses_no_rate_after_the_period():
    base = fx_table()
    fut = base.rates.copy()
    fut.loc[fut["date"] > "2021-01-31", "per_usd"] *= 5.0                                                 # rewrite the future: wildly different rates after the filing
    a = fxconv.convert_book(StatementBook.from_records(balance("E", "2020-12-31", "2021-02-15", 1000, 600, 400, currency="EUR")), base, "USD", "2021-03-01")["book"].wide("2021-03-01")
    b = fxconv.convert_book(StatementBook.from_records(balance("E", "2020-12-31", "2021-02-15", 1000, 600, 400, currency="EUR")), fxconv.FxTable(fut), "USD", "2021-03-01")["book"].wide("2021-03-01")
    assert abs(a["total_assets"].iloc[0] - b["total_assets"].iloc[0]) < 1e-12


def test_translation_difference_and_growth_decomposition_identities():
    r = fxconv.translation_difference(net_income_local=50, change_in_equity_local=450, avg_rate_per_usd=0.9, opening_rate=0.88, closing_rate=0.95)
    assert r["cta"] == pytest.approx(r["equity_close"] - r["equity_open"] - r["net_income"])
    same = fxconv.translation_difference(50, 450, 0.9, 0.9, 0.9)
    assert abs(same["cta"]) < 1e-12                                                                         # constant rate: no translation adjustment
    g = fxconv.growth_decomposition(100, 110, 1.10, 1.21)
    assert g["local"] == pytest.approx(0.10) and g["fx_effect"] == pytest.approx(0.10) and abs(g["identity_residual"]) < 1e-12 and g["reported"] == pytest.approx(0.21)


# ------------------------------------------------------------------------------------------------------------------------------------ segments
def seg_book():
    r = []
    for seg, rev in (("Cloud", 600), ("Devices", 300), ("Services", 100)):
        r.append({"ticker": "G", "period_end": "2020-12-31", "segment": seg, "metric": "revenue", "value": rev, "filed": "2021-02-20"})
        r.append({"ticker": "G", "period_end": "2019-12-31", "segment": seg, "metric": "revenue", "value": rev * 0.9, "filed": "2020-02-20"})
    r.append({"ticker": "G", "period_end": "2020-12-31", "segment": "Elims", "kind": "eliminations", "metric": "revenue", "value": -50, "filed": "2021-02-20"})
    r.append({"ticker": "G", "period_end": "2019-12-31", "segment": "Cloud", "metric": "revenue", "value": 500, "filed": "2021-02-20", "vintage": 1})      # prior year recast in the later filing
    return segments.SegmentBook.from_records(r)


def test_segments_reconcile_to_the_consolidated_statements_and_a_gap_is_reported():
    sb = seg_book()
    b = StatementBook.from_records([rec("G", "2020-12-31", "revenue", 950, "2021-02-20")])
    r = segments.reconcile(sb, b, "2021-06-01", "G", "2020-12-31")
    rev = [c for c in r["checks"] if c["metric"] == "revenue"][0]
    assert rev["status"] == "pass" and rev["segment_sum"] == 950
    bad = segments.reconcile(sb, StatementBook.from_records([rec("G", "2020-12-31", "revenue", 1000, "2021-02-20")]), "2021-06-01", "G", "2020-12-31")
    assert [c for c in bad["checks"] if c["metric"] == "revenue"][0]["status"] == "fail"
    assert [c for c in r["checks"] if c["metric"] == "total_assets"][0]["status"] == "not_testable"
    with pytest.raises(segments.SegmentError):
        segments.reconcile(sb, b, "2021-06-01", "G", "2020-12-31", tolerance=True)


def test_segment_growth_has_two_readings_when_the_prior_year_was_recast_and_is_point_in_time():
    sb = seg_book()
    g = segments.growth(sb, "2021-06-01", "G", "Cloud")
    assert g["recast"] and g["prior_as_first_reported"] == pytest.approx(540) and g["prior_as_recast"] == 500
    assert g["growth_as_first_reported"] == pytest.approx(600 / 540 - 1) and g["growth_as_recast"] == pytest.approx(600 / 500 - 1)
    early = segments.growth(sb, "2021-03-01", "G", "Cloud")                                              # the recast was filed 2021-02-20: visible from the 21st
    assert early["recast"]
    pre = segments.SegmentBook(sb.frame[sb.frame["vintage"] == 0])
    assert not segments.growth(pre, "2021-06-01", "G", "Cloud")["recast"]


def test_segment_concentration_and_customers():
    sb = seg_book()
    c = segments.concentration(sb, "2021-06-01", "G", "2020-12-31")
    assert c["hhi"] == pytest.approx(0.6 ** 2 + 0.3 ** 2 + 0.1 ** 2) and c["effective_segments"] == pytest.approx(1 / 0.46) and c["largest"] == pytest.approx(0.6)
    k = segments.customers([{"customer": "X", "share": 0.2}, {"customer": "Y", "share": 0.12}])
    assert k["disclosed_share"] == pytest.approx(0.32) and k["hhi_disclosed"] == pytest.approx(0.04 + 0.0144) and not k["inconsistent"]
    assert segments.customers([{"customer": "X", "share": 0.7}, {"customer": "Y", "share": 0.5}])["inconsistent"]
    for bad in ([], [{"customer": "X"}], [{"customer": "X", "share": 1.5}], "x"):
        with pytest.raises(segments.SegmentError):
            segments.customers(bad)
    with pytest.raises(segments.SegmentError, match="before the period end"):
        segments.SegmentBook.from_records([{"ticker": "G", "period_end": "2020-12-31", "segment": "a", "metric": "revenue", "value": 1, "filed": "2020-01-01"}])


# ------------------------------------------------------------------------------------------------------------------------------------ corporate actions
SPLIT = [{"date": "2021-06-01", "ratio": 4}]


def share_book(shares):
    r = []
    for y, s in shares.items():
        r += [rec("Z", f"{y}-12-31", "shares_outstanding", s, f"{y + 1}-02-20"), rec("Z", f"{y}-12-31", "net_income", 400, f"{y + 1}-02-20"), rec("Z", f"{y}-12-31", "eps_diluted", 400 / s, f"{y + 1}-02-20")]
    return StatementBook.from_records(r)


def test_per_share_and_share_adjustments_use_only_splits_known_by_the_research_date():
    assert actions.cumulative_ratio(SPLIT, "2020-12-31", "2021-12-31") == 4
    assert actions.cumulative_ratio(SPLIT, "2020-12-31", "2021-05-31") == 1                              # not yet effective
    assert actions.adjust_per_share(8.0, "2020-12-31", "2022-01-01", SPLIT) == 2.0
    assert actions.adjust_shares(100.0, "2020-12-31", "2022-01-01", SPLIT) == 400.0
    assert actions.adjust_per_share(8.0, "2021-12-31", "2022-01-01", SPLIT) == 8.0                       # a period after the split is already on the new basis
    assert actions.cumulative_ratio([{"date": "2021-06-01", "ratio": 4}, {"date": "2021-09-01", "ratio": 0.5}], "2020-12-31", "2021-12-31") == 2
    for bad in ([{"date": "2021-06-01", "ratio": 1}], [{"date": "2021-06-01", "ratio": True}], [{"date": "2021-06-01", "ratio": -2}], [{"ratio": 2}]):
        with pytest.raises(actions.ActionError):
            actions.cumulative_ratio(bad, "2020-01-01", "2022-01-01")


def test_share_reconciliation_explains_known_splits_and_flags_unrecorded_or_unexplained_jumps():
    b = share_book({2019: 100.0, 2020: 98.0, 2021: 4 * 97.0, 2022: 4 * 95.0})
    r = actions.reconcile_shares(b, "2023-06-01", "Z", SPLIT)
    assert [x["status"] for x in r["rows"]] == ["no_action", "explained_by_split", "no_action"] and r["unexplained"] == 0
    miss = actions.reconcile_shares(b, "2023-06-01", "Z", [])
    st = [x["status"] for x in miss["rows"]]
    assert st[1] == "possible_unrecorded_split" and miss["rows"][1]["candidate_ratio"] == pytest.approx(4.0) and miss["unexplained"] == 1
    odd = actions.reconcile_shares(share_book({2019: 100.0, 2020: 163.0}), "2023-06-01", "Z", [])
    assert odd["rows"][0]["status"] == "unexplained"
    # a split dated after the research day is unknown on that day: the jump is then unexplained as of the earlier day
    early = actions.reconcile_shares(b, "2021-04-01", "Z", SPLIT)
    assert early["unexplained"] == 0 and len(early["rows"]) == 1


def test_eps_check_and_market_capitalisation_on_the_price_date_basis():
    ok = actions.eps_check(share_book({2020: 100.0}), "2022-01-01", "Z")
    assert ok["rows"][0]["status"] == "pass"
    wrong = share_book({2020: 100.0}).frame
    wrong.loc[wrong["metric_code"] == "eps_diluted", "value"] = 1.0
    assert actions.eps_check(StatementBook(wrong), "2022-01-01", "Z")["rows"][0]["status"] == "fail"
    m = actions.market_cap(50.0, "2021-12-31", 100.0, "2020-12-31", SPLIT)
    assert m["market_cap"] == 50.0 * 400 and m["naive_market_cap"] == 5000.0 and m["error_if_ignored"] == pytest.approx(0.75)
    assert actions.market_cap(50.0, "2021-03-01", 100.0, "2020-12-31", SPLIT)["share_basis_ratio"] == 1.0


# ------------------------------------------------------------------------------------------------------------------------------------ jurisdictions
def test_support_matrix_is_built_from_the_connector_registry():
    from src.fundamentals.filings import registry
    m = jurisdictions.support_matrix({})
    by = {r["country"]: r for r in m["markets"]}
    assert set(by) == {"US", "JP", "KR", "SG", "CN"}
    for cc, row in by.items():
        assert sorted(c["name"] for c in row["connectors"]) == sorted(registry.for_country(cc))
    assert by["SG"]["best_access"] == "links_only" and by["CN"]["best_access"] == "links_only"
    assert by["JP"]["best_access"] == "api" and by["KR"]["best_access"] == "api" and by["US"]["best_access"] == "api"
    assert not any(c["usable_now"] for c in by["JP"]["connectors"])                                       # no key in the environment: refused rather than attempted
    ok = jurisdictions.support_matrix({"EDINET_API_KEY": "k", "OPENDART_API_KEY": "k"})
    assert any(c["usable_now"] for r in ok["markets"] if r["country"] in ("JP", "KR") for c in r["connectors"])
    assert all(r["regime_verified"] is False for r in m["markets"])
    assert all("no live request" in c["live_check"] for r in m["markets"] for c in r["connectors"])


def test_ingestion_plan_is_validated_and_names_the_key_or_the_manual_route():
    p = jurisdictions.ingestion_plan("JP", "annual", {})
    assert "EDINET_API_KEY" in p["steps"][0]
    s = jurisdictions.ingestion_plan("cn", "interim")
    assert "no interface for programs" in s["steps"][0] and s["best_access"] == "links_only"
    for bad in (("XX", "annual"), ("US", "weekly")):
        with pytest.raises(ValueError):
            jurisdictions.ingestion_plan(*bad)
    cov = jurisdictions.book_coverage(simulate_world(3, 3, 0))
    assert cov["rows"][0]["companies"] == 3


def test_a_parenthesised_inline_fact_that_is_dropped_is_reported_not_silent():
    """Round 2: an inline fact whose displayed number is a parenthesised number inside the tag is not read (the sign attribute, not the parentheses, decides the sign), and the extraction says so."""
    from tests.test_verify_fundlab_reused_import import doc, nf
    from src.fundamentals.importer import xbrl
    r = xbrl.extract(doc(nf("StockholdersEquity", "I23", "USD", "(300)", scale=3) + nf("Revenues", "FY23", "USD", "5")), "a.htm")
    assert "shareholders_equity" not in r["periods"][0]["values"] and r["periods"][0]["values"]["revenue"] == 5.0
    joined = " ".join(r.get("notes", []))
    assert "parenthes" in joined and "StockholdersEquity" in joined and "1 inline fact" in joined
    clean = xbrl.extract(doc(nf("StockholdersEquity", "I23", "USD", "300", scale=3) + nf("Revenues", "FY23", "USD", "5")), "a.htm")
    assert "parenthes" not in " ".join(clean.get("notes", []))
    signed = xbrl.extract(doc(nf("StockholdersEquity", "I23", "USD", "300", scale=3, sign="-") + nf("Revenues", "FY23", "USD", "5")), "a.htm")
    assert signed["periods"][0]["values"]["shareholders_equity"] == -300_000.0 and "parenthes" not in " ".join(signed.get("notes", []))
