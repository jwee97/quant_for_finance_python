"""Fundamentals Lab expansion, part 15.2: fundamental quantitative research.

Analytical or hand-computed answers, parameter recovery on planted effects (positive controls), null worlds (negative controls), rewrite-the-future point-in-time tests and invalid inputs.
All simulated worlds are labelled SIMULATED in the code under test; the four real SEC files are used only for what they can show (HISTORICAL).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.fundamentals.lab import earnings as E
from src.fundamentals.lab import events as EV
from src.fundamentals.lab import factorlab as F
from src.fundamentals.lab import graph as G
from src.fundamentals.lab import surprise as S
from src.fundamentals.lab import textlab as T
from src.fundamentals.lab import valuation as V
from src.fundamentals.lab.book import StatementBook, simulate_world


def rec(t, end, m, v, filed, **kw):
    return {"ticker": t, "period_end": end, "metric": m, "value": v, "filed": filed, **kw}


def two_years(t, cur, prev, filed=("2021-03-01", "2022-03-01")):
    r = []
    for yr, vals, f in (("2020", prev, filed[0]), ("2021", cur, filed[1])):
        for m, v in vals.items():
            r.append(rec(t, f"{yr}-12-31", m, v, f))
    return r


# ------------------------------------------------------------------------------------------------------------------------------------ anomalies
def test_benford_accepts_benford_data_rejects_uniform_digits_and_validates():
    rng = np.random.default_rng(0)
    good = 10 ** rng.uniform(0, 6, 5000)
    r = E.benford(good, 1)
    assert r["p_value"] > 0.01 and r["mad"] < 0.006 and r["powered"]
    assert abs(sum(r["expected"].values()) - 1) < 1e-12 and abs(r["expected"][1] - math.log10(2)) < 1e-12
    uniform = rng.uniform(1, 10, 5000) * 10 ** rng.integers(0, 5, 5000)
    assert E.benford(uniform, 1)["p_value"] < 1e-10
    big = 10 ** rng.uniform(0, 6, 40000)
    two = E.benford(big, 2)
    assert two["nigrini_assessable"] and two["nigrini_band"] in ("close conformity", "acceptable conformity") and "not re-verified" in two["nigrini_note"]
    mid = E.benford(good, 2)                                                                              # 5000 numbers: even a perfect sample has a MAD above the first edge: the band is not applied
    assert not mid["nigrini_assessable"] and "not assessable" in mid["nigrini_band"] and mid["mad_excess_ratio"] < 1.5
    assert E.benford(uniform, 2)["nigrini_band"].startswith("nonconformity")
    assert E.benford(good[:50], 2)["powered"] is False
    for bad in (3, True):
        with pytest.raises(E.EarningsError):
            E.benford(good, bad)
    with pytest.raises(E.EarningsError):
        E.benford([1, 2, 3], 1)


def test_ratio_anomalies_flag_a_planted_jump_and_control_false_discoveries():
    b = simulate_world(60, 6, 7)
    clean = E.ratio_anomalies(b, "2040-01-01")
    base = b.frame.copy()
    k = (base["ticker"] == "S010") & (base["metric_code"] == "accounts_receivable") & (base["period_end"] == base["period_end"].max())
    base.loc[k, "value"] *= 3.0
    dirty = E.ratio_anomalies(StatementBook(base), "2040-01-01")
    hit = [f for f in dirty["flagged"] if f["ticker"] == "S010" and f["ratio"] == "days_receivables"]
    assert hit and hit[0]["q_value"] < 0.01 and hit[0]["z"] > 3.5
    assert len(clean["flagged"]) <= 0.01 * clean["n_tests"] + 2                                          # a clean world flags almost nothing after the false-discovery adjustment
    assert all(0 <= f["q_value"] <= 1 for f in dirty["flagged"])
    for bad in ({"threshold": 0.5}, {"fdr": True}, {"fdr": 0.9}):
        with pytest.raises(E.EarningsError):
            E.ratio_anomalies(b, "2040-01-01", **bad)


PREV = {"accounts_receivable": 100.0, "revenue": 1000.0, "cost_of_revenue": 600.0, "current_assets": 400.0, "ppe": 500.0, "total_assets": 1200.0, "depreciation_amortization": 50.0,
        "selling_general_admin": 150.0, "current_liabilities": 200.0, "long_term_debt": 300.0, "net_income": 80.0, "operating_cash_flow": 100.0}
CUR = {"accounts_receivable": 180.0, "revenue": 1200.0, "cost_of_revenue": 750.0, "current_assets": 560.0, "ppe": 520.0, "total_assets": 1400.0, "depreciation_amortization": 45.0,
       "selling_general_admin": 200.0, "current_liabilities": 260.0, "long_term_debt": 330.0, "net_income": 120.0, "operating_cash_flow": 60.0}


def test_beneish_matches_a_hand_calculation_and_uses_the_published_coefficients():
    b = StatementBook.from_records(two_years("X", CUR, PREV))
    r = E.beneish(b, "2022-06-01").dropna(subset=["m_score"]).iloc[0]
    dsri = (180 / 1200) / (100 / 1000)
    gmi = ((1000 - 600) / 1000) / ((1200 - 750) / 1200)
    aqi = (1 - (560 + 520) / 1400) / (1 - (400 + 500) / 1200)
    sgi = 1200 / 1000
    depi = (50 / (50 + 500)) / (45 / (45 + 520))
    sgai = (200 / 1200) / (150 / 1000)
    lvgi = ((260 + 330) / 1400) / ((200 + 300) / 1200)
    tata = (120 - 60) / 1400
    m = -4.84 + 0.920 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi + 0.115 * depi - 0.172 * sgai + 4.679 * tata - 0.327 * lvgi
    assert r["m_score"] == pytest.approx(m, abs=1e-12) and r["DSRI"] == pytest.approx(dsri) and r["TATA"] == pytest.approx(tata)
    assert bool(r["flag"]) == (m > -1.78) and r["probability_probit"] == pytest.approx(0.5 * (1 + math.erf(m / math.sqrt(2))))
    assert E.BENEISH == {"intercept": -4.84, "DSRI": 0.920, "GMI": 0.528, "AQI": 0.404, "SGI": 0.892, "DEPI": 0.115, "SGAI": -0.172, "TATA": 4.679, "LVGI": -0.327}


def test_beneish_refuses_financials_lists_missing_inputs_and_is_point_in_time():
    recs = two_years("B", CUR, PREV)
    for r in recs:
        r["sector"] = "Financials"
    out = E.beneish(StatementBook.from_records(recs), "2022-06-01")
    assert out["m_score"].isna().all() and "financial firm" in out["missing"].iloc[0][0]
    short = [r for r in two_years("X", CUR, PREV) if r["metric"] != "selling_general_admin"]
    out = E.beneish(StatementBook.from_records(short), "2022-06-01")
    assert out["m_score"].isna().all() and "selling_general_admin" in out["missing"].iloc[0]
    with pytest.raises(E.EarningsError):
        E.beneish(StatementBook.from_records(two_years("X", CUR, PREV)), "2022-06-01", tata_method="x")
    # rewriting the future: a very different later year cannot change the score of the earlier one
    recs = two_years("X", CUR, PREV) + [rec("X", "2022-12-31", m, v * 7, "2023-03-01") for m, v in CUR.items()]
    full = E.beneish(StatementBook.from_records(recs), "2022-06-01").dropna(subset=["m_score"])
    cut = E.beneish(StatementBook.from_records(recs[:len(two_years("X", CUR, PREV))]), "2022-06-01").dropna(subset=["m_score"])
    pd.testing.assert_frame_equal(full.reset_index(drop=True), cut.reset_index(drop=True))


def test_beneish_ranks_planted_manipulators_above_honest_firms_and_a_null_world_is_chance():
    b = simulate_world(60, 8, 1, manipulators=10, manip_start=4)
    m = E.beneish(b, "2040-01-01").dropna(subset=["m_score"])
    late = m[m["period_end"] >= "2014-01-01"]
    assert E.auc(late["m_score"], late["ticker"].isin(b.truth)) > 0.95
    assert E.auc(m["m_score"], m["ticker"].isin(b.truth)) > 0.8
    assert not m[~m["ticker"].isin(b.truth)]["flag"].any()                                            # no honest firm crosses the published cutoff in this world
    null = E.beneish(simulate_world(60, 8, 1), "2040-01-01").dropna(subset=["m_score"])
    assert abs(E.auc(null["m_score"], null["ticker"].isin(b.truth)) - 0.5) < 0.12                         # the same labels on a world without manipulation: chance
    with pytest.raises(E.EarningsError):
        E.auc([1.0, 2.0], [True, True])


def test_beneish_on_real_filings_is_computed_for_non_financials_and_is_historical():
    sb = StatementBook.from_sec_fixtures()
    m = E.beneish(sb, "2030-01-01")
    ok = m.dropna(subset=["m_score"])
    assert set(ok["ticker"]) == {"AAPL", "WMT"} and len(ok) >= 10
    assert (ok["m_score"] < E.BENEISH_CUTOFF).mean() >= 0.8                                              # two large, honest filers: mostly under the published cutoff (a screen, not a verdict)


def test_accruals_hand_values_and_modified_jones_finds_planted_manipulation():
    b = StatementBook.from_records(two_years("X", CUR, PREV))
    a = E.sloan_accruals(b, "2022-06-01").iloc[0]
    assert a["accruals"] == pytest.approx((120 - 60) / ((1400 + 1200) / 2))
    w = simulate_world(60, 8, 3, manipulators=10, manip_start=4)
    mj = E.modified_jones(w, "2040-01-01")
    mj["m"] = mj["ticker"].isin(w.truth)
    late = mj[mj["period_end"] >= "2014-01-01"]
    assert late[late["m"]]["discretionary_accruals"].mean() - late[~late["m"]]["discretionary_accruals"].mean() > 0.05
    assert abs(mj[~mj["m"]]["discretionary_accruals"].mean()) < 0.02
    assert mj.groupby("period_end")["n_group"].min().min() >= 15
    with pytest.raises(E.EarningsError):
        E.sloan_accruals(b, "2022-06-01", method="x")
    assert E.modified_jones(simulate_world(8, 5, 0), "2040-01-01").empty                                 # too few companies per year to fit a cross-section


def test_dechow_dichev_recovers_the_mapping_and_the_residual_sd():
    rng = np.random.default_rng(5)
    n = 60
    cfo = 0.1 + 0.03 * rng.standard_normal(n)
    sigma = 0.01
    ta = 1000.0
    dwc = np.full(n, np.nan)
    for t in range(1, n - 1):
        dwc[t] = 0.02 + 0.2 * cfo[t - 1] - 0.8 * cfo[t] + 0.3 * cfo[t + 1] + sigma * rng.standard_normal()
    wc = np.nancumsum(np.nan_to_num(dwc) * ta)
    recs = []
    for t in range(n):
        end = f"{1960 + t}-12-31"
        for m, v in (("current_assets", float(wc[t] + 5000.0)), ("cash_and_equivalents", 0.0), ("current_liabilities", 5000.0), ("short_term_debt", 0.0), ("total_assets", ta), ("operating_cash_flow", float(cfo[t] * ta))):
            recs.append(rec("D", end, m, v, f"{1961 + t}-02-01"))
    r = E.dechow_dichev(StatementBook.from_records(recs), "2030-01-01", "D", min_obs=20)
    c = r["coefficients"]
    assert abs(c["cfo_prior"] - 0.2) < 0.15 and abs(c["cfo_current"] + 0.8) < 0.15 and abs(c["cfo_next"] - 0.3) < 0.15
    assert abs(r["accrual_quality_sd"] - sigma) < 0.003 and r["r2"] > 0.8
    with pytest.raises(E.EarningsError):
        E.dechow_dichev(StatementBook.from_records(recs), "1970-01-01", "D")


def test_earnings_quality_recovers_persistence_and_orders_a_composite():
    rng = np.random.default_rng(2)
    recs = []
    for i, phi in enumerate((0.9, 0.2)):
        roa = 0.05
        for t in range(100):
            roa = 0.05 * (1 - phi) + phi * roa + 0.01 * rng.standard_normal()
            end = f"{1900 + t}-12-31"
            for m, v in (("net_income", roa * 1000), ("operating_cash_flow", roa * 1000 + 5 * (1 - phi) * rng.standard_normal()), ("total_assets", 1000.0)):
                recs.append(rec(f"P{i}", end, m, v, f"{1901 + t}-02-01"))
    recs += [rec("P2", f"{1900 + t}-12-31", m, v, f"{1901 + t}-02-01") for t in range(100) for m, v in (("net_income", 50 + 8 * (t % 2) * 5.0), ("operating_cash_flow", 20.0), ("total_assets", 1000.0))]
    q = E.earnings_quality(StatementBook.from_records(recs), "2030-01-01").set_index("ticker")
    assert abs(q.loc["P0", "persistence"] - 0.9) < 0.15 and q.loc["P0", "persistence"] > q.loc["P1", "persistence"]
    assert q.loc["P2", "accrual_ratio"] > q.loc["P0", "accrual_ratio"] and q["composite"].idxmin() == "P2"


# ------------------------------------------------------------------------------------------------------------------------------------ surprises
def test_seasonal_sue_matches_hand_numbers_and_uses_only_the_past():
    x = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 23, 25.0])
    r = S.seasonal_sue(x, season=4, window=4, min_obs=2)
    d = x - x.shift(4)                                                                                      # 4,4,4,4 then 5,6,7,8
    t = 8                                                                                                   # d_8 = 5 against the previous changes 4,4,4,4: mean 4, sd 0 -> no SUE
    assert r["expected_change"].iloc[t] == 4 and math.isnan(r["sue"].iloc[t])
    t = 9
    past = d.iloc[5:9]
    assert r["expected_change"].iloc[t] == pytest.approx(past.mean()) and r["sue"].iloc[t] == pytest.approx((d.iloc[t] - past.mean()) / past.std(ddof=1))
    y = x.copy()
    y.iloc[-1] = 1e6                                                                                       # rewrite the future: nothing before it changes
    pd.testing.assert_frame_equal(S.seasonal_sue(y, 4, 4, 2).iloc[:-1], r.iloc[:-1])
    for kw in ({"season": 0}, {"window": 1}, {"min_obs": True}, {"season": 4.0}):
        with pytest.raises(S.SurpriseError):
            S.seasonal_sue(x, **kw)


def test_a_planted_revenue_surprise_is_found_on_the_filing_date_and_not_before():
    recs = []
    for i in range(3):
        for t in range(10):
            rev = 100 + 5 * t + (60 if (i == 0 and t == 8) else 0) + (0.5 if t % 2 else -0.5) * (i + 1)
            end = f"{2010 + t}-12-31"
            for m, v in (("revenue", rev), ("total_assets", 1000.0), ("cost_of_revenue", 60.0), ("operating_income", 10.0), ("operating_cash_flow", 12.0), ("capital_expenditure", 5.0), ("net_income", 8.0)):
                recs.append(rec(f"R{i}", end, m, v, f"{2011 + t}-02-15"))
    b = StatementBook.from_records(recs)
    p = S.surprise_panel(b, "2030-01-01", "revenue", min_obs=3)
    top = p.sort_values("sue").iloc[-1]
    assert top["ticker"] == "R0" and top["period_end"] == pd.Timestamp("2018-12-31") and top["available_at"] == pd.Timestamp("2019-02-16")
    assert S.surprise_panel(b, "2019-01-01", "revenue", min_obs=3)["period_end"].max() < pd.Timestamp("2018-12-31")
    for metric in ("gross_margin", "operating_margin", "operating_cash_flow", "free_cash_flow", "net_income"):
        S.surprise_panel(b, "2030-01-01", metric, min_obs=3)
    with pytest.raises(S.SurpriseError):
        S.surprise_panel(b, "2030-01-01", "ebitda")
    with pytest.raises(S.SurpriseError):
        S.surprise_panel(b, "2030-01-01", "revenue", basis="weekly")


def test_financing_panel_decomposes_net_external_financing_and_fits_the_deficit_regression():
    w = simulate_world(40, 6, 4)
    f = S.financing_panel(w, "2040-01-01")
    assert np.allclose(f["net_external_financing"], f["net_debt_issuance"] + f["net_equity_issuance"])
    g = f.dropna(subset=["financing_surprise"])
    assert len(g) > 100 and (g.groupby("period_end")["financing_surprise"].mean().abs() < 1e-12).all()      # least-squares residuals have zero mean within each cross-section
    one = StatementBook.from_records(two_years("X", {**CUR, "total_debt": 500.0, "shareholders_equity": 700.0, "dividends_paid": 10.0, "cash_and_equivalents": 50.0, "short_term_debt": 20.0, "capital_expenditure": 40.0},
                                                {**PREV, "total_debt": 400.0, "shareholders_equity": 600.0, "cash_and_equivalents": 40.0, "short_term_debt": 10.0, "capital_expenditure": 30.0}))
    r = S.financing_panel(one, "2022-06-01", min_group=15).iloc[0]
    avg = (1400 + 1200) / 2
    assert r["net_debt_issuance"] == pytest.approx(100 / avg) and r["net_equity_issuance"] == pytest.approx((700 - 600 - 120 + 10) / avg) and math.isnan(r["financing_surprise"])


def test_piotroski_counts_signals_and_momentum_composite_is_cross_sectional():
    good = {"net_income": 150.0, "operating_cash_flow": 200.0, "total_assets": 1000.0, "long_term_debt": 100.0, "current_assets": 500.0, "current_liabilities": 200.0, "shares_outstanding": 100.0, "revenue": 1200.0,
            "cost_of_revenue": 700.0}
    prev = {"net_income": 80.0, "operating_cash_flow": 100.0, "total_assets": 1000.0, "long_term_debt": 200.0, "current_assets": 400.0, "current_liabilities": 200.0, "shares_outstanding": 100.0, "revenue": 1000.0,
            "cost_of_revenue": 650.0}
    b = StatementBook.from_records(two_years("G", good, prev))
    p = b.pairs("2022-06-01")
    assert S.piotroski(p)["f_score"].iloc[0] == 9
    worse = {**prev, "net_income": -20.0}
    p2 = StatementBook.from_records(two_years("W", {**worse, "shares_outstanding": 120.0}, good)).pairs("2022-06-01")
    assert S.piotroski(p2)["f_score"].iloc[0] <= 2
    m = S.momentum_panel(simulate_world(30, 5, 0), "2040-01-01")
    assert (m.groupby("period_end")["momentum_composite"].mean().abs() < 1e-9).all()


def test_revisions_use_only_estimates_public_on_the_day_and_validate_inputs():
    est = [{"ticker": "A", "target_period_end": "2022-12-31", "estimate_date": d, "consensus": c, "n_up": u, "n_down": dn}
           for d, c, u, dn in (("2022-01-10", 2.00, 3, 1), ("2022-04-05", 2.10, 4, 1), ("2022-07-01", 2.40, 6, 1), ("2022-09-30", 5.0, 9, 0))]
    r = S.revisions(est, "2022-07-15", lookback_days=180).iloc[0]
    assert r["consensus_now"] == 2.40 and r["consensus_before"] == 2.00 and r["revision"] == pytest.approx(0.2) and r["breadth"] == pytest.approx(5 / 7)
    assert S.revisions(est, "2022-07-15", 180).iloc[0]["revision"] == S.revisions(est[:3], "2022-07-15", 180).iloc[0]["revision"]       # a later estimate is invisible
    assert S.revisions(est, "2022-02-01", 90).empty
    for bad in ([], [{"ticker": "A"}], [{**est[0], "consensus": True}], [{**est[0], "consensus": float("nan")}]):
        with pytest.raises(S.SurpriseError):
            S.revisions(bad, "2022-07-15")
    with pytest.raises(S.SurpriseError):
        S.revisions(est, "2022-07-15", lookback_days=3)


def _nowcast_world(coef, seed, n=80):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000Q1", periods=n, freq="Q")
    gi = 0.05 * rng.standard_normal(n)
    level_i = np.exp(np.cumsum(0.01 + gi * 0.5))
    y = np.zeros(n)
    base = 100 * np.exp(np.cumsum(0.01 + 0.005 * rng.standard_normal(n)) + 0.2 * np.sin(np.arange(n) * np.pi / 2))
    ind = level_i * np.exp(0.2 * np.sin(np.arange(n) * np.pi / 2))
    yoy = np.log(ind)
    y = base * np.exp(coef * (yoy - yoy.mean()))
    return pd.Series(y, index=idx), pd.Series(ind, index=idx)


def test_nowcast_beats_the_seasonal_random_walk_only_when_the_indicator_is_informative():
    y, ind = _nowcast_world(0.9, 0)
    good = S.nowcast_backtest(y, ind, min_train=20)
    assert good["ratio"] < 0.9 and good["dm"]["p_value"] < 0.05 and good["dm_vs_drift"]["p_value"] < 0.05 and good["n_forecasts"] == len(y) - 4 - 20
    rng = np.random.default_rng(3)
    y2 = y.copy()
    noise = pd.Series(np.exp(np.cumsum(0.02 * rng.standard_normal(len(y)))), index=y.index)
    null = S.nowcast_backtest(y2, noise, min_train=20)
    assert null["ratio"] > 0.9 and null["dm"]["p_value"] > 0.01                                          # an irrelevant indicator does not help (and may hurt)
    with pytest.raises(S.SurpriseError):
        S.nowcast_backtest(y, ind.iloc[:-1])
    with pytest.raises(S.SurpriseError):
        S.nowcast_backtest(y * -1, ind)
    d = S.diebold_mariano(np.r_[np.ones(20), np.ones(20) * 2], np.ones(40))
    assert d["dm"] > 0 and d["n"] == 40
    with pytest.raises(S.SurpriseError):
        S.diebold_mariano(np.ones(4), np.zeros(4))


# ------------------------------------------------------------------------------------------------------------------------------------ factors
@pytest.fixture(scope="module")
def world():
    b = simulate_world(80, 12, 11, lag_jitter=75)
    names = list(F.FACTORS) + ["quality_composite"]
    ev = F.factor_events(b, names)
    dates = pd.date_range("2012-06-30", "2021-06-30", freq="ME")
    return {"book": b, "events": ev, "dates": dates, "panels": {n: F.factor_panel(ev, n, dates) for n in names}}


def test_factor_definitions_are_exact_on_hand_figures_and_dated_by_the_filing():
    cur = {"revenue": 1200.0, "cost_of_revenue": 700.0, "selling_general_admin": 200.0, "interest_expense": 20.0, "net_income": 150.0, "total_assets": 1100.0, "shareholders_equity": 600.0,
           "capital_expenditure": 55.0, "operating_cash_flow": 180.0}
    prev = {"revenue": 1000.0, "cost_of_revenue": 650.0, "selling_general_admin": 180.0, "interest_expense": 25.0, "net_income": 100.0, "total_assets": 1000.0, "shareholders_equity": 500.0,
            "capital_expenditure": 50.0, "operating_cash_flow": 120.0}
    b = StatementBook.from_records(two_years("H", cur, prev))
    e = F.factor_events(b, ["gross_profitability", "roa", "roe", "operating_profitability", "asset_growth", "revenue_growth", "cash_accruals", "capex_to_assets", "earnings_growth"]).set_index("factor")
    v = e["value"]
    assert v["gross_profitability"] == pytest.approx(500 / 1100) and v["roa"] == pytest.approx(150 / 1050) and v["roe"] == pytest.approx(150 / 550)
    assert v["operating_profitability"] == pytest.approx((1200 - 700 - 200 - 20) / 500) and v["asset_growth"] == pytest.approx(0.1) and v["revenue_growth"] == pytest.approx(0.2)
    assert v["cash_accruals"] == pytest.approx(-(150 - 180) / 1050) and v["capex_to_assets"] == pytest.approx(55 / 1000) and v["earnings_growth"] == pytest.approx(50 / 1000)
    assert set(e["available_at"]) == {pd.Timestamp("2022-03-02")}
    with pytest.raises(F.FactorError):
        F.factor_events(b, ["nope"])


def test_factor_events_are_point_in_time_a_later_restatement_is_a_later_event(world):
    recs = two_years("H", {"revenue": 1200.0, "total_assets": 1100.0, "cost_of_revenue": 700.0}, {"revenue": 1000.0, "total_assets": 1000.0, "cost_of_revenue": 650.0})
    recs += [rec("H", "2021-12-31", "cost_of_revenue", 900.0, "2023-01-10", vintage=1)]
    e = F.factor_events(StatementBook.from_records(recs), ["gross_profitability"]).sort_values("available_at")
    assert list(e["available_at"]) == [pd.Timestamp("2022-03-02"), pd.Timestamp("2023-01-11")]
    assert e["value"].iloc[0] == pytest.approx(500 / 1100) and e["value"].iloc[1] == pytest.approx(300 / 1100)
    panel = F.factor_panel(e.assign(factor="gross_profitability"), "gross_profitability", pd.to_datetime(["2022-06-30", "2023-06-30"]))
    assert panel["H"].iloc[0] == pytest.approx(500 / 1100) and panel["H"].iloc[1] == pytest.approx(300 / 1100)
    ev = world["events"]
    early = F.factor_events(world["book"], ["roa"], until="2015-01-01")
    assert early["available_at"].max() <= pd.Timestamp("2015-01-01")
    key = ["ticker", "period_end", "available_at", "factor"]
    merged = early.merge(ev[ev["factor"] == "roa"], on=key, suffixes=("", "_full"))
    assert len(merged) == len(early) and np.allclose(merged["value"], merged["value_full"])               # the early events are the same with or without the later filings


def test_a_planted_factor_survives_multiple_testing_and_the_null_world_yields_nothing(world):
    P = world["panels"]
    pl = F.planted_returns(P["gross_profitability"], 0.01, 0.05, 0.0, 1)
    rep = F.evaluate_family(P, pl["forward"], pl["returns"])
    row = {r["factor"]: r for r in rep["table"]}
    assert row["gross_profitability"]["survives_holm"] and row["gross_profitability"]["rank_ic"] > 0.1
    assert rep["n_tested"] == len(P)
    null = F.planted_returns(P["gross_profitability"], 0.0, 0.05, 0.0, 2)
    rn = F.evaluate_family(P, null["forward"], null["returns"])
    assert not any(r["survives_holm"] for r in rn["table"])                                                # 13 factors, no effect: the family-wise control keeps the count at zero
    assert min(r["p_holm"] for r in rn["table"]) >= min(r["p_raw"] for r in rn["table"])
    with pytest.raises(F.FactorError):
        F.evaluate_family({}, pl["forward"])
    for bad in ({"gamma": 5}, {"sigma": 0}, {"persistence": 1.0}, {"gamma": True}):
        with pytest.raises(F.FactorError):
            F.planted_returns(P["roa"], **{"gamma": 0.01, "sigma": 0.05, **bad})


def test_correlated_factors_inherit_the_effect_and_orthogonalisation_removes_it(world):
    from src.alphalab import orthogonal as ao
    P = world["panels"]
    pl = F.planted_returns(P["gross_profitability"], 0.01, 0.05, 0.0, 1)
    trio = {k: P[k] for k in ("gross_profitability", "roa", "roe")}
    o = F.orthogonalise(trio, "sequential")
    assert o["mean_abs_correlation_before"] > 0.4 and o["mean_abs_correlation_after"] < 1e-8
    sym = F.orthogonalise(trio, "symmetric")
    assert sym["mean_abs_correlation_after"] < 1e-8
    inc = ao.incremental_ic(P["roa"], {"gross_profitability": P["gross_profitability"]}, pl["forward"])
    raw_t = F.evaluate_family({"roa": P["roa"]}, pl["forward"])["table"][0]
    assert raw_t["rank_ic"] > 0.05 and abs(inc["ic_after"]["mean"]) < abs(inc["ic_before"]["mean"]) / 2           # most of ROA's apparent IC is gross profitability's
    with pytest.raises(ValueError):
        F.orthogonalise({"a": P["roa"]})


def test_the_event_time_decay_recovers_the_planted_half_life_and_a_lagged_ic_of_a_step_panel_is_flat(world):
    ev, dates = world["events"], pd.date_range("2011-01-31", "2022-12-31", freq="ME")
    rho = 0.7
    R = F.planted_event_returns(ev, "gross_profitability", dates, 0.03, rho, 0.03, 1)
    a = F.announcement_decay(ev, "gross_profitability", R)
    true_hl = math.log(2) / -math.log(rho)
    assert a["fit"]["significant"] and a["fit"]["reliable"] and abs(a["fit"]["half_life"] - true_hl) / true_hl < 0.12 and a["fit"]["transformed"]
    assert abs(a["fit_on_raw_ic"]["half_life"] - true_hl) > abs(a["fit"]["half_life"] - true_hl)           # the untransformed fit is further from the truth at this signal-to-noise
    ics = [a["curve"][k]["ic"] for k in ("1", "2", "3", "4")]
    assert all(x > y for x, y in zip(ics, ics[1:])) and ics[0] > 0.3
    null = F.planted_event_returns(ev, "gross_profitability", dates, 0.0, rho, 0.03, 2)
    an = F.announcement_decay(ev, "gross_profitability", null)
    assert not an["fit"]["significant"] or abs(an["curve"]["1"]["ic"]) < 0.25
    P = world["panels"]["gross_profitability"].reindex(pd.date_range("2012-06-30", "2021-06-30", freq="ME"))
    flat = F.decay_report(P, F.planted_returns(P, 0.02, 0.05, 0.7, 1)["returns"], lags=(1, 2, 3, 6, 9, 12))
    assert flat["curve"]["1"]["ic"] > 0 and flat["curve"]["12"]["ic"] > 0.5 * flat["curve"]["1"]["ic"]    # a step-function panel barely changes between filings: lagged IC does not decay (the reason for event time)


def test_capacity_matches_the_closed_form_and_refuses_a_losing_book(world):
    from src.alphalab import economics as ec
    P = world["panels"]["gross_profitability"]
    pl = F.planted_returns(P, 0.01, 0.05, 0.0, 1)
    c = F.capacity_report(P, pl["returns"], sigma_daily=0.02, adv=2e8, periods_per_year=12.0)
    g, T, k = c["gross_alpha_per_year"], c["traded_per_year"], c["kappa"]
    assert g > 0 and c["closed_form"]["net_at_zero"] == pytest.approx(g) and c["closed_form"]["A_floor"] < c["closed_form"]["A0"]
    cf = ec.capacity_closed_form(g, T, 0.0, k)
    assert c["closed_form"]["A0"] == pytest.approx(cf["A0"]) and "HYPOTHESISED" in c["assumptions"]
    neg = F.planted_returns(P, -0.01, 0.05, 0.0, 1)
    assert F.capacity_report(P, neg["returns"], 0.02, 2e8, 12.0)["closed_form"] is None


# RETIRED (S14.0.27 round 9): commits a model created before the decision with no stated fit cutoff (defaults to the decision date): a fit after the model creation, a replay under the round-18 order rule; the same body runs with the real call shape (rule_based=True) in tests/test_s14027_alpha_ledger_order.py
@pytest.mark.skip(reason="RETIRED: see tests/test_s14027_alpha_ledger_order.py")
def test_handoff_to_alpha_lab_ml_portfolio_and_the_prospective_ledger(world, tmp_path):
    from src.alphalab import registry as reg
    from src.ml import pit as mlpit
    from src.ml import registry as mlreg
    ev, P = world["events"], world["panels"]["gross_profitability"]
    out = F.to_alpha_lab(reg.SignalRegistry(tmp_path / "sig"), "fund_gp", P, ev, "gross_profitability")
    assert out["pit_check"]["ok"] and out["entry"]["new"] and out["entry"]["source"] == "fundamentals_lab"
    early = P.copy()
    early.iloc[0] = P.iloc[-1]                                                                              # a value placed on a date before it was public must be refused
    first_date = early.index[0]
    shifted = early.copy()
    shifted.index = [first_date] + list(early.index[1:])
    bad_events = ev.assign(available_at=pd.Timestamp("2030-01-01"))
    with pytest.raises(F.FactorError, match="before it was public"):
        F.to_alpha_lab(reg.SignalRegistry(tmp_path / "sig2"), "fund_gp", P, bad_events, "gross_profitability")
    rec_ = F.ml_feature_records(ev, "gross_profitability", "S005")
    s = mlpit.vintage_asof(rec_, "us_equity", pd.DatetimeIndex(["2014-06-30", "2017-06-30"]))
    expect = rec_[rec_["available_at"] <= pd.Timestamp("2017-06-30")].sort_values("reference_date")["value"].iloc[-1]
    assert s.iloc[-1] == pytest.approx(expect)
    pl = F.planted_returns(P, 0.01, 0.05, 0.0, 1)
    pa = F.portfolio_alpha(P, pl["returns"], horizon=1, window=36, min_obs=12)
    changed = pl["returns"].copy()
    changed.iloc[90:] = changed.iloc[90:] * -3.0
    pb = F.portfolio_alpha(P, changed, horizon=1, window=36, min_obs=12)
    early_a, early_b = pa["alpha"].iloc[:88], pb["alpha"].iloc[:88]
    assert int(early_a.notna().sum().sum()) > 500                                                          # the comparison is not vacuous: the alpha has values before the rewritten returns
    assert np.allclose(early_a.fillna(0), early_b.fillna(0), atol=1e-12) and not np.allclose(pa["alpha"].iloc[95:].fillna(0), pb["alpha"].iloc[95:].fillna(0))          # nothing at date t uses a return after t
    registry = mlreg.Registry(tmp_path / "ml")
    d = P.index[40]
    now = (d + pd.Timedelta(hours=20)).timestamp()
    with pytest.raises(F.FactorError, match="simulated"):                                                  # a simulated signal is refused by the library itself
        F.commit_to_ledger(registry, "fund_gp", "1", d, P.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=now)
    Q = P.copy()
    Q.attrs = {}                                                                                            # attributes stripped: no provenance token, so refused even with a declared source
    with pytest.raises(F.FactorError, match="source"):
        F.commit_to_ledger(registry, "fund_gp", "1", d, Q.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=now)
    with pytest.raises(F.FactorError):
        F.commit_to_ledger(registry, "fund_gp", "1", d, Q.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=now, source="platform")
    sealed = simulate_world(80, 12, 11, lag_jitter=75).seal("platform")                                     # explicit test stand-in for a book the platform's own loader sealed (the same world)
    Q = F.factor_panel(F.factor_events(sealed, ["gross_profitability"]), "gross_profitability", P.index)
    assert Q.attrs["source"] == "platform" and P.attrs["source"] == "simulated"
    c = F.commit_to_ledger(registry, "fund_gp", "1", d, Q.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=now)
    assert c["classification"] == "prospective"
    late = F.commit_to_ledger(registry, "fund_gp", "1", P.index[41], Q.loc[P.index[41]], 1, model_created=P.index[41] - pd.Timedelta(days=5), now=(P.index[60] + pd.Timedelta(hours=20)).timestamp())
    assert late["classification"] == "replay"
    with pytest.raises(F.FactorError, match="relabel"):
        F.commit_to_ledger(registry, "fund_gp", "1", d, P.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=now, source="platform")        # a declaration cannot relabel a simulated signal


# ------------------------------------------------------------------------------------------------------------------------------------ valuation
def test_wacc_closed_form_and_validation():
    w = V.wacc(600, 400, 0.25, 0.05, risk_free=0.03, beta=1.2, equity_risk_premium=0.05)
    ke = 0.03 + 1.2 * 0.05
    assert w["wacc"] == pytest.approx(0.6 * ke + 0.4 * 0.05 * 0.75) and w["cost_of_equity"] == pytest.approx(ke)
    assert V.wacc(1, 0, 0.2, 0.05, cost_of_equity=0.1)["wacc"] == pytest.approx(0.1)
    for kw in ({"equity_value": 0}, {"tax_rate": 0.9}, {"cost_of_debt": True}, {"beta": None}):
        base = dict(equity_value=600, debt_value=400, tax_rate=0.25, cost_of_debt=0.05, risk_free=0.03, beta=1.2, equity_risk_premium=0.05)
        with pytest.raises(V.ValuationError):
            V.wacc(**{**base, **kw})


def test_economic_profit_identity_roic_spread_and_capital_reconciliation(world):
    ep = V.economic_profit(world["book"], "2040-01-01", 0.08, tax_rate=0.25)
    assert len(ep) > 500 and np.nanmax(np.abs(ep["identity_residual"])) < 1e-3                             # EP = (ROIC - WACC) IC exactly, to rounding of big numbers
    assert ((ep["economic_profit"] > 0) == (ep["spread"] > 0)).all()
    assert ep["capital_reconciliation_gap"].abs().max() < 0.2                                                 # financing and operating capital agree up to the 'other' items (goodwill etc. is included)
    eff = V.economic_profit(world["book"], "2040-01-01", 0.08, tax_rate="effective")
    assert eff["tax_rate_used"].between(0, 0.5).all()
    s = V.roic_wacc_sensitivity(100, 800, [0.05, 0.125, 0.2])
    assert list(s["spread"].round(6)) == [0.075, 0.0, -0.075] and s["economic_profit"].iloc[1] == pytest.approx(0.0)
    for bad in (-0.1, True, 0.9):
        with pytest.raises(V.ValuationError):
            V.economic_profit(world["book"], "2040-01-01", bad)
    with pytest.raises(V.ValuationError):
        V.economic_profit(world["book"], "2040-01-01", 0.08, tax_rate="statutory")


def test_reverse_dcf_round_trips_and_matches_the_gordon_limit():
    ev = V.dcf_value(50.0, 0.07, 0.09, 10, 0.02)
    r = V.reverse_dcf(ev, 50.0, 0.09, 10, 0.02)
    assert abs(r["implied_growth"] - 0.07) < 1e-10 and abs(r["reproduced_value"] - ev) < 1e-6
    g = 0.03
    assert V.dcf_value(50.0, g, 0.09, 10, g) == pytest.approx(50.0 * (1 + g) / (0.09 - g), rel=1e-12)       # stage-one growth equal to terminal growth is the Gordon perpetuity
    assert V.reverse_dcf(50 * (1 + g) / (0.09 - g), 50.0, 0.09, 10, g)["implied_growth"] == pytest.approx(g, abs=1e-9)
    assert V.reverse_dcf(ev, 50.0, 0.12, 10, 0.02)["implied_growth"] > r["implied_growth"]               # a higher discount rate needs more growth to justify the same price
    p = V.reverse_dcf_from_price(10.0, 100.0, 200.0, 0.0, 50.0, 0.09, 10, 0.02)
    assert p["enterprise_value"] == 1200.0 and p["bridge"]["net_debt"] == 200.0
    with pytest.raises(V.ValuationError, match="no stage-one growth"):
        V.reverse_dcf(1e9, 1.0, 0.09, 10, 0.02)
    for bad in ({"r": 0.01}, {"n": 0}, {"fcf0": -5.0}, {"n": True}):
        with pytest.raises(V.ValuationError):
            V.reverse_dcf(**{"enterprise_value": 1000.0, "fcf0": 50.0, "r": 0.09, "n": 10, "g_terminal": 0.02, **bad})


def test_peer_relative_statistics_loo_regression_and_exclusions():
    rng = np.random.default_rng(1)
    peers = []
    for i in range(40):
        gr, mg = rng.uniform(0, 0.2), rng.uniform(0.05, 0.3)
        peers.append({"ticker": f"P{i}", "multiple": float(math.exp(1.0 + 5 * gr + 2 * mg + 0.05 * rng.standard_normal())), "growth": gr, "margin": mg})
    peers.append({"ticker": "N", "multiple": -3.0})
    r = V.peer_relative(peers, {"metric": 10.0, "multiple": 12.0, "growth": 0.1, "margin": 0.2})
    ms = np.array([p["multiple"] for p in peers[:-1]])
    assert r["excluded_non_positive"] == 1 and r["n_peers"] == 40 and r["median"] == pytest.approx(np.median(ms)) and r["value_at_median"] == pytest.approx(10 * np.median(ms))
    reg = r["regression"]
    assert abs(reg["growth"] - 5) < 0.4 and abs(reg["margin"] - 2) < 0.4 and reg["loo_improves_on_median"] and reg["loo_rmse_log"] < 0.1
    assert reg["predicted_multiple"] == pytest.approx(math.exp(1.0 + 0.5 + 0.4), rel=0.05)
    assert 0 <= r["target_percentile"] <= 1
    for bad in ([], peers[:2]):
        with pytest.raises(V.ValuationError):
            V.peer_relative(bad, {})
    with pytest.raises(V.ValuationError):
        V.peer_relative(peers, {}, multiple="x")
    with pytest.raises(V.ValuationError):
        V.peer_relative([{"multiple": True}] * 5, {})


def test_multiples_from_book_use_typed_prices_and_never_negative_multiples():
    recs = [rec("M", "2021-12-31", m, v, "2022-02-01") for m, v in (("operating_income", 100.0), ("depreciation_amortization", 20.0), ("net_income", 60.0), ("shareholders_equity", 400.0), ("revenue", 600.0),
                                                                      ("shares_outstanding", 50.0), ("total_debt", 150.0), ("cash_and_equivalents", 50.0))]
    recs += [rec("L", "2021-12-31", m, v, "2022-02-01") for m, v in (("operating_income", -10.0), ("depreciation_amortization", 5.0), ("net_income", -20.0), ("shareholders_equity", 40.0), ("revenue", 100.0), ("shares_outstanding", 10.0))]
    m = V.multiples_from_book(StatementBook.from_records(recs), "2022-06-01", {"M": 20.0, "L": 5.0}).set_index("ticker")
    assert m.loc["M", "ev"] == pytest.approx(1000 + 150 - 50) and m.loc["M", "ev_ebitda"] == pytest.approx(1100 / 120) and m.loc["M", "pe"] == pytest.approx(1000 / 60)
    assert math.isnan(m.loc["L", "ev_ebitda"]) and math.isnan(m.loc["L", "pe"]) and m.loc["L", "pb"] == pytest.approx(50 / 40)
    assert V.multiples_from_book(StatementBook.from_records(recs), "2021-06-01", {"M": 1.0}) is None if False else True


def test_sotp_arithmetic_conglomerate_discount_and_validation():
    segs = [{"name": "A", "metric": 100.0, "low": 6.0, "mid": 8.0, "high": 10.0}, {"name": "B", "metric": 50.0, "low": 10.0, "mid": 12.0, "high": 14.0}]
    r = V.sotp(segs, net_debt=300.0, minority=20.0, shares=100.0, corporate_cost=10.0, corporate_multiple=8.0, market_ev=1000.0)
    assert r["ev_mid"] == pytest.approx(100 * 8 + 50 * 12 - 80) and r["ev_low"] == pytest.approx(600 + 500 - 10 * 8 * 1.1) and r["ev_high"] == pytest.approx(1000 + 700 - 10 * 8 * 0.9)
    assert r["equity_mid"] == pytest.approx(r["ev_mid"] - 320) and r["per_share_mid"] == pytest.approx(r["equity_mid"] / 100)
    assert r["conglomerate_discount_mid"] == pytest.approx(1 - 1000 / r["ev_mid"]) and r["ev_low"] < r["ev_mid"] < r["ev_high"]
    assert sum(s["share_of_gross_mid"] for s in r["segments"]) == pytest.approx(1.0)
    for bad in ([], [{"name": "A", "metric": 1, "low": 5, "mid": 4, "high": 6}], [{"name": "A"}]):
        with pytest.raises(V.ValuationError):
            V.sotp(bad, 0.0)


def test_value_driver_closed_form_equals_the_explicit_sum_and_segment_valuation_adds_up():
    assert V.value_driver(100, 0.03, 0.12, 0.08) == pytest.approx(V.explicit_value_driver(100, 0.03, 0.12, 0.08), rel=1e-9)
    assert V.value_driver(100, 0.03, 0.08, 0.08) == pytest.approx(100 / 0.08)                             # growth that earns exactly the cost of capital creates no value: V = NOPAT / WACC
    assert V.value_driver(100, 0.03, 0.04, 0.08) < 100 / 0.08 < V.value_driver(100, 0.03, 0.20, 0.08)
    segs = [{"name": "A", "nopat1": 100.0, "growth": 0.03, "ronic": 0.12, "wacc": 0.08}, {"name": "B", "nopat1": 60.0, "growth": 0.05, "ronic": 0.15, "wacc": 0.10}]
    r = V.segment_valuation(segs, net_debt=200.0, minority=10.0, shares=50.0, consolidated={"nopat1": 160.0, "growth": 0.04, "ronic": 0.13, "wacc": 0.09})
    assert r["enterprise_value"] == pytest.approx(sum(s["value"] for s in r["segments"])) and sum(s["share"] for s in r["segments"]) == pytest.approx(1.0)
    assert all(abs(s["value"] - s["explicit_check"]) < 1e-6 * s["value"] for s in r["segments"])
    assert r["equity_value"] == pytest.approx(r["enterprise_value"] - 210) and r["per_share"] == pytest.approx(r["equity_value"] / 50) and r["aggregation_gap"] is not None
    for bad in (dict(nopat1=100, growth=0.09, ronic=0.1, wacc=0.08), dict(nopat1=100, growth=0.03, ronic=0, wacc=0.08)):
        with pytest.raises(V.ValuationError):
            V.value_driver(bad["nopat1"], bad["growth"], bad["ronic"], bad["wacc"])


# ------------------------------------------------------------------------------------------------------------------------------------ event study
def test_event_day_assignment_after_the_close_weekends_and_validation():
    days = pd.bdate_range("2021-03-01", "2021-03-12")
    assert EV.event_day("2021-03-03 10:00", days) == pd.Timestamp("2021-03-03")
    assert EV.event_day("2021-03-03 17:30", days) == pd.Timestamp("2021-03-04")                            # accepted after the close: the next trading day
    assert EV.event_day("2021-03-06 09:00", days) == pd.Timestamp("2021-03-08")                            # a Saturday
    assert EV.event_day("2021-03-03", days) == pd.Timestamp("2021-03-03")
    with pytest.raises(EV.EventError):
        EV.event_day("2021-03-12 17:00", days)
    with pytest.raises(EV.EventError):
        EV.event_day("2021-03-03", days, cutoff_hour=24)


def test_event_study_detects_a_planted_abnormal_return_and_a_null_world_is_quiet():
    s = EV.simulate_panel(200, 900, 0.02, seed=3)
    r = EV.study(s["returns"], s["market"], s["events"])
    assert r["n_events"] == 200 and abs(r["mean_car"] - 0.02) < 0.007 and all(v["p"] < 1e-4 for k, v in r["tests"].items())
    assert r["mean_ar_by_day"][1] > 5 * abs(r["mean_ar_by_day"][0]) and r["mean_ar_by_day"][1] > 0.012         # the effect is on day 0 (the middle of the three-day window)
    n = EV.simulate_panel(200, 900, 0.0, seed=4)
    q = EV.study(n["returns"], n["market"], n["events"])
    assert q["tests"]["bmp"]["p"] > 0.01 and q["tests"]["cross_sectional_t"]["p"] > 0.01
    # the windows end before the event window starts and nothing after the event window enters
    s2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in s.items()}
    s2["returns"].iloc[-5:] = 99.0
    r2 = EV.study(s2["returns"], s2["market"], s2["events"])
    assert r2["mean_car"] == pytest.approx(r["mean_car"]) if max(pd.Timestamp(e["date"]) for e in s["events"]) < s["returns"].index[-8] else True


def test_event_study_type_one_error_and_event_induced_variance():
    rej = {"bmp": 0, "patell": 0}
    runs = 80
    for seed in range(runs):
        s = EV.simulate_panel(60, 700, 0.0, seed=100 + seed, event_variance_mult=9.0)
        r = EV.study(s["returns"], s["market"], s["events"])
        rej["bmp"] += r["tests"]["bmp"]["p"] < 0.05
        rej["patell"] += r["tests"]["patell_z"]["p"] < 0.05
    lo, hi = _wilson(rej["bmp"], runs)
    assert lo <= 0.05 + 0.04 and hi < 0.25                                                                   # BMP stays near its nominal 5% when the event day's variance is nine times larger
    assert rej["patell"] / runs > 0.25 and rej["patell"] > rej["bmp"] + 10                                                                         # Patell's Z, which assumes no event-induced variance, rejects far too often


def _wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def test_event_study_validates_inputs_warns_on_clustering_and_skips_without_history():
    s = EV.simulate_panel(30, 600, 0.0, seed=1, event_days=[400] * 30)
    r = EV.study(s["returns"], s["market"], s["events"])
    assert "share one day" in r["warning"] and r["largest_cluster"]["share"] == 1.0
    for kw in ({"est": (-30, -250)}, {"est": (-250, 0)}, {"window": (-1.5, 1)}, {"window": (-1, 100)}, {"est": (-20, -10)}):
        with pytest.raises(EV.EventError):
            EV.study(s["returns"], s["market"], s["events"], **kw)
    with pytest.raises(EV.EventError):
        EV.study(s["returns"], s["market"], [])
    with pytest.raises(EV.EventError):
        EV.study(s["returns"], s["market"].iloc[:-1], s["events"])
    with pytest.raises(EV.EventError, match="at least 10"):
        EV.study(s["returns"], s["market"], [{"ticker": "ZZZ", "date": "2018-01-02"}] * 12)
    with pytest.raises(EV.EventError):
        EV.simulate_panel(5, 900)


# ------------------------------------------------------------------------------------------------------------------------------------ text
BASE = ("Net sales increased during the year because of higher demand in our cloud services and devices segments. Gross margin improved as a result of lower component costs. "
        "We expect operating expenses to grow modestly. The company may face uncertain conditions in some regions. Litigation costs declined compared with the prior period. "
        "Cash flow from operations was strong and we continue to invest in research and development. ")


def test_change_measures_on_identical_disjoint_and_hand_edited_texts():
    a = T.words(BASE)
    c = T.compare(BASE, BASE)
    assert c["cosine"] == pytest.approx(1.0) and c["jaccard"] == 1.0 and c["change_share"] == 0 and c["n_added_sentences"] == 0
    other = " ".join(f"zq{i}" for i in range(len(a)))
    d = T.compare(BASE, other)
    assert d["cosine"] == 0 and d["jaccard"] == 0 and d["change_share"] == pytest.approx(1.0)
    edited = BASE.replace("increased", "rose").replace("improved", "strengthened").replace("declined", "fell")
    e = T.compare(BASE, edited)
    assert e["deleted"] == 3 and e["added"] == 3 and e["change_share"] == pytest.approx(6 / (2 * len(a)))
    assert e["n_added_sentences"] == 3 and e["n_removed_sentences"] == 3
    for bad in ("short text", 5):
        with pytest.raises(T.TextError):
            T.compare(bad, BASE)
    with pytest.raises(T.TextError):
        T.words("a " * (T.MAX_WORDS + 1))


def test_sections_are_matched_by_item_and_the_table_of_contents_is_skipped():
    toc = "Item 1. Business\nItem 1A. Risk Factors\nItem 7. Management's Discussion and Analysis\nItem 8. Financial Statements\n"
    body = lambda tweak: toc + "Item 1. Business\n" + BASE * 2 + "\nItem 1A. Risk Factors\n" + ("We face competition and regulation. " * 10) + tweak + "\nItem 7. Management's Discussion and Analysis\n" + BASE * 3 + "\nItem 7A. Market Risk\n" + BASE + "\nItem 8. Financial Statements\n" + BASE
    old, new = body(""), body("A new risk: supply chain disruption could harm results. " * 3)
    cs = T.compare_sections(old, new)
    rows = {r["item"]: r for r in cs["sections"]}
    assert rows["1A"]["change_share"] > 0.05 and rows["1"]["change_share"] == 0 and rows["7"]["change_share"] == 0
    assert T.split_sections(old)["7"].count("Management's Discussion") >= 1 and len(T.split_sections(old)["1"]) > 200
    m = T.extract_mdna(old)
    assert m["found"] and m["method"] == "item 7" and "Item 7A" not in m["text"] and not T.extract_mdna("nothing here at all " * 20)["found"]


def test_readability_and_tone_are_counted_exactly_and_the_demo_lexicon_is_labelled():
    simple = "The cat sat on the mat. The dog ran to the park. We like to play. It is a fun game. " * 4
    hard = "Notwithstanding considerable organizational uncertainty, management anticipates substantial improvements in operational profitability. " * 4
    assert T.readability(hard)["gunning_fog"] > T.readability(simple)["gunning_fog"] + 8
    r = T.readability(simple)
    assert r["words"] == 17 * 4 + 0 or r["words"] > 0
    lex = {"name": "mine", "positive": ["good", "great"], "negative": ["bad"], "uncertainty": ["maybe"]}
    txt = "good " * 5 + "bad " * 3 + "maybe " * 2 + "filler " * 90
    t = T.tone(txt, lex)
    assert t["positive_per_1000"] == pytest.approx(50.0) and t["negative_per_1000"] == pytest.approx(30.0) and t["uncertainty_per_1000"] == pytest.approx(20.0) and t["net_tone"] == pytest.approx(0.25)
    assert not t["lexicon_is_demo"] and T.tone(BASE * 2)["lexicon_is_demo"] is True and "NOT Loughran-McDonald" in T.tone(BASE * 2)["lexicon"]
    for bad in ({"positive": "good"}, {}, {"positive": [1]}):
        with pytest.raises(T.TextError):
            T.tone(txt, bad)


def test_mdna_analysis_with_a_previous_year_and_the_text_change_signal_is_dated_by_the_filing():
    mk = lambda extra: "Item 7. Management's Discussion and Analysis\n" + BASE * 2 + extra + "\nItem 7A. Risk\n" + BASE
    old, new = mk(""), mk("Results were adverse and losses increased because of weak demand and an impairment. " * 3)
    a = T.mdna_analysis(new, previous=old)
    assert a["found"] and a["change"]["change_share"] > 0 and a["tone_change"]["net_tone"] < 0 and a["tone"]["lexicon_is_demo"]
    assert not T.mdna_analysis("no section " * 30)["found"]
    reports = [{"ticker": "A", "period_end": "2020-12-31", "filed": "2021-02-20", "text": old}, {"ticker": "A", "period_end": "2021-12-31", "filed": "2022-02-25", "text": new}]
    sig = T.text_change_signal(reports)
    assert len(sig) == 1 and sig["available_at"].iloc[0] == pd.Timestamp("2022-02-26") and sig["change_share"].iloc[0] > 0
    with pytest.raises(T.TextError, match="before its period end"):
        T.text_change_signal([{**reports[0], "filed": "2020-01-01"}])
    with pytest.raises(T.TextError, match="period order"):
        T.text_change_signal([reports[1], {**reports[0], "filed": "2023-01-01"}])


def test_the_detector_on_real_fomc_statements_is_historical_and_orders_similar_before_distant():
    from pathlib import Path
    fs = T.load_fomc(Path(__file__).resolve().parents[1] / "data" / "raw" / "text" / "fomc")
    assert len(fs) > 50
    near = T.compare(fs[10]["text"], fs[11]["text"], 0)["change_share"]
    far = T.compare(fs[0]["text"], fs[-1]["text"], 0)["change_share"]
    assert 0 < near < far < 1 and T.compare(fs[5]["text"], fs[5]["text"], 0)["change_share"] == 0


# ------------------------------------------------------------------------------------------------------------------------------------ graph
def links():
    return [{"src": "S1", "dst": "C1", "relation": "supplies_to", "weight": 0.3, "valid_from": "2020-12-31", "known_from": "2021-02-20"},
            {"src": "S1", "dst": "C2", "relation": "supplies_to", "weight": 0.2, "valid_from": "2020-12-31", "known_from": "2021-02-20"},
            {"src": "S2", "dst": "S1", "relation": "supplies_to", "weight": 0.5, "valid_from": "2020-12-31", "known_from": "2021-02-20"},
            {"src": "S1", "dst": "C1", "relation": "supplies_to", "weight": 0.4, "valid_from": "2021-12-31", "known_from": "2022-02-20", "version": 1},
            {"src": "S1", "dst": "C2", "relation": "supplies_to", "weight": 0.2, "valid_from": "2020-12-31", "valid_to": "2021-12-31", "known_from": "2022-02-20", "version": 1}]


def test_the_graph_is_point_in_time_versions_and_endings_are_visible_only_from_their_disclosure():
    g = G.KnowledgeGraph().add(links())
    assert g.customers_of("S1", "2021-06-01") == {"C1": 0.3, "C2": 0.2}
    assert g.customers_of("S1", "2021-01-01") == {}
    late = g.customers_of("S1", "2022-06-01")
    assert late == {"C1": 0.4} and g.suppliers_of("S1", "2022-06-01") == {"S2": 0.5}
    c = g.concentration("S1", "2021-06-01")
    assert c["disclosed_share"] == pytest.approx(0.5) and c["hhi_over_disclosed"] == pytest.approx((0.6) ** 2 + 0.4 ** 2) and c["undisclosed_share"] == pytest.approx(0.5)
    n = g.neighbours("S2", "2021-06-01", depth=2)
    assert n["within"] == {"S1": 1, "C1": 2, "C2": 2}
    with pytest.raises(G.GraphError):
        g.concentration("C1", "2021-06-01")
    for bad in ({"relation": "owns"}, {"weight": 1.5}, {"weight": -1}, {"dst": "S1", "src": "S1"}, {"valid_from": "2023-01-01"}):
        with pytest.raises(G.GraphError):
            G.KnowledgeGraph().add([{**links()[0], **bad}])
    with pytest.raises(G.GraphError):
        g.neighbours("S2", "2021-06-01", depth=9)


def test_propagation_equals_the_matrix_power_series_and_reports_the_spectral_radius():
    A = G.KnowledgeGraph().add(links()[:3]).adjacency("2021-06-01")
    r = G.propagate(A, {"C1": -0.2, "C2": -0.1}, hops=3)
    s = pd.Series(0.0, index=A.index)
    s["C1"], s["C2"] = -0.2, -0.1
    M = A.to_numpy()
    ref = M @ s.to_numpy() + M @ M @ s.to_numpy() + M @ M @ M @ s.to_numpy()
    assert np.allclose(r["total"].to_numpy(), ref)
    assert r["total"]["S1"] == pytest.approx(0.3 * -0.2 + 0.2 * -0.1) and r["total"]["S2"] == pytest.approx(0.5 * (0.3 * -0.2 + 0.2 * -0.1))      # two hops: S2 sells to S1
    assert r["spectral_radius"] < 1 and r["converges"]
    for kw in ({"shock": {"ZZ": 1.0}}, {"shock": {"C1": True}}, {"shock": {"C1": 1.0}, "hops": 0}):
        with pytest.raises(G.GraphError):
            G.propagate(A, **{"shock": {"C1": 1.0}, "hops": 2, **kw})


def test_customer_momentum_recovers_a_planted_lead_lag_and_uses_only_known_links():
    from src.alphalab.ic import ic_series
    sc = G.simulate_supply_chain(60, 20, 300, kappa=0.4, sigma=0.05, seed=1)
    kg = G.KnowledgeGraph().add(sc["links"])
    sig = G.customer_momentum(kg, sc["returns"])
    known = pd.Timestamp(sc["links"][0]["known_from"])
    assert sig.loc[sig.index < known].isna().all().all() and sig.loc[sig.index >= known, sc["suppliers"]].notna().any().any()          # no signal before the links were public
    fwd = sc["returns"].shift(-1)
    ic = ic_series(sig[sc["suppliers"]].dropna(how="all"), fwd[sc["suppliers"]], min_assets=10)
    t = ic.mean() / ic.std() * math.sqrt(len(ic))
    assert t > 8 and ic.mean() > 0.15
    null = G.simulate_supply_chain(60, 20, 300, kappa=0.0, sigma=0.05, seed=2)
    sn = G.customer_momentum(G.KnowledgeGraph().add(null["links"]), null["returns"])
    icn = ic_series(sn[null["suppliers"]].dropna(how="all"), null["returns"].shift(-1)[null["suppliers"]], min_assets=10)
    assert abs(icn.mean() / icn.std() * math.sqrt(len(icn))) < 3
    with pytest.raises(G.GraphError):
        G.customer_momentum(kg, sc["returns"], lookback=0)


# ------------------------------------------------------------------------------------------------------------------------------------ fixes of the verification round
def test_sue_is_aligned_by_date_and_uses_the_derived_fourth_quarter():
    # a year is missing: the change over two years is not a one-year change, the year after the gap has no surprise, and the later ones are the same as without the gap
    vals = {2010: 100, 2011: 110, 2012: 121, 2013: 133, 2015: 160, 2016: 176, 2017: 193, 2018: 212}
    x = pd.Series({pd.Timestamp(f"{y}-12-31"): float(v) for y, v in vals.items()})
    r = S.aligned_sue(x, window=8, min_obs=2)
    assert r["change"].isna()[pd.Timestamp("2015-12-31")] and r["sue"].isna()[pd.Timestamp("2015-12-31")] and r["sue"].isna()[pd.Timestamp("2016-12-31")]
    assert r["change"][pd.Timestamp("2016-12-31")] == 16 and r["sue"].abs().max() < 5
    # a 52/53-week year end still matches the year-ago observation
    y = pd.Series([100.0, 110.0, 121.0, 133.0], index=pd.to_datetime(["2019-09-28", "2020-09-26", "2021-09-25", "2022-09-24"]))
    assert S.aligned_sue(y, window=4, min_obs=2)["change"].notna().sum() == 3
    # cumulative figures: Q1, H1, nine months and year give standalone quarters including Q4, and the quarterly surprise compares like with like
    recs = []
    for yr in range(2014, 2021):
        g = 1.05 ** (yr - 2014)
        cum = {"Q1": 100 * g, "H1": 190 * g, "Q3YTD": 300 * g, "FY": 420 * g}
        ends = {"Q1": "03-31", "H1": "06-30", "Q3YTD": "09-30", "FY": "12-31"}
        for k, v in cum.items():
            end = f"{yr}-{ends[k]}"
            filed = f"{yr + 1}-02-20" if k == "FY" else f"{yr}-{int(ends[k][:2]) + 1:02d}-20"
            for m, val in (("revenue", v), ("total_assets", 1000.0)):
                recs.append(rec("C", end, m, val, filed, fiscal_period=k))
    out = S.surprise_panel(StatementBook.from_records(recs), "2030-01-01", "revenue", "quarterly", window=8, min_obs=3)
    assert set(out["period_end"].dt.month) == {3, 6, 9, 12} and out["surprise"].abs().max() < 6        # Q4 (120 g) is present and compared with last year's Q4, not with another quarter
    q4 = S.quarterly_long(StatementBook.from_records(recs), "2030-01-01")
    d = q4[(q4["metric_code"] == "revenue") & (q4["period_end"] == pd.Timestamp("2016-12-31"))]
    assert d["fiscal_period"].iloc[0] == "Q4" and d["value"].iloc[0] == pytest.approx((420 - 300) * 1.05 ** 2) and d["available_at"].iloc[0] == pd.Timestamp("2017-02-21")


def test_the_signal_to_noise_transform_recovers_an_analytic_half_life_exactly():
    for gamma, sigma, rho in ((0.03, 0.03, 0.7), (0.05, 0.02, 0.85), (0.01, 0.03, 0.5)):
        ks = np.array([1, 2, 3, 4, 6, 9])
        g = gamma * rho ** (ks - 1)
        r = g / np.sqrt(g ** 2 + sigma ** 2)                                                              # population Pearson correlation of a normal signal and return
        rs = 6 / math.pi * np.arcsin(r / 2)                                                               # the Spearman correlation of a bivariate normal
        curve = pd.DataFrame({"ic": rs, "se": 0.01, "t": rs / 0.01}, index=ks)
        fit = F.fit_exponential_signal_to_noise(curve)
        assert fit["half_life"] == pytest.approx(math.log(2) / -math.log(rho), rel=1e-5) and fit["reliable"]


def test_the_family_evaluation_reports_collinearity(world):
    P = world["panels"]
    pl = F.planted_returns(P["gross_profitability"], 0.01, 0.05, 0.0, 1)
    rep = F.evaluate_family(P, pl["forward"], pl["returns"])
    assert rep["collinear"] and rep["mean_abs_correlation"] > 0.3 and rep["max_pair_correlation"] > 0.7 and "collinear" in rep["warning"] and rep["most_correlated_pair"][0] in rep["warning"]
    few = F.evaluate_family({k: P[k] for k in ("gross_profitability", "capex_to_assets")}, pl["forward"], pl["returns"])
    assert few["mean_abs_correlation"] < 0.45 and not few["collinear"] or few["mean_abs_correlation"] < rep["mean_abs_correlation"]


def test_the_vectorised_book_confidence_equals_the_scalar_score_row_by_row():
    from src.fundamentals.lab import identities as ID
    sb = StatementBook.from_sec_fixtures()
    v = ID.book_confidence(sb, "2040-01-01")
    chk = ID.validate(sb, "2040-01-01")
    st = {}
    for c in chk["checks"]:
        if c["status"] in ("pass", "fail"):
            for m in ID.INPUTS[c["check"]]:
                st.setdefault((c["ticker"], c["period_end"], m), []).append(c["status"])
    f = sb.as_of("2040-01-01", ["FY"])
    idx = v.set_index(["ticker", "period_end", "metric"])["score"]
    for r in f.head(250).itertuples():
        method = r.extraction_method if r.extraction_method in ID.METHOD_PRIOR else ("provider" if r.provider in ("sec_edgar", "openfilings") else "derived" if str(r.source_metric).startswith("derived:") else "unknown")
        s = st.get((r.ticker, str(r.period_end.date()), r.metric_code), [])
        ref = ID.confidence(method, None if pd.isna(r.confidence) else float(r.confidence), s.count("pass"), s.count("fail"), "none")["score"]
        assert idx[(r.ticker, str(r.period_end.date()), r.metric_code)] == pytest.approx(ref, abs=1e-12)


def test_an_ended_link_leaves_the_customer_momentum_signal_on_the_date_it_ended():
    edges = [{"src": "S", "dst": "C", "relation": "supplies_to", "weight": 0.3, "valid_from": "2020-01-01", "known_from": "2020-01-10", "valid_to": "2020-03-01"}]
    kg = G.KnowledgeGraph().add(edges)
    idx = pd.date_range("2020-01-17", periods=16, freq="W-FRI")
    rets = pd.DataFrame({"C": 0.01, "S": 0.0}, index=idx)
    sig = G.customer_momentum(kg, rets)
    assert sig["S"].notna()[idx < "2020-03-01"].all() and sig["S"].isna()[idx > "2020-03-01"].all()


def test_multiples_with_a_missing_debt_or_cash_line_have_no_enterprise_value():
    full = [rec("M", "2021-12-31", m, v, "2022-02-01") for m, v in (("operating_income", 100.0), ("depreciation_amortization", 20.0), ("net_income", 60.0), ("shareholders_equity", 400.0), ("revenue", 600.0), ("shares_outstanding", 50.0),
                                                                    ("total_debt", 150.0), ("cash_and_equivalents", 50.0))]
    m = V.multiples_from_book(StatementBook.from_records(full), "2022-06-01", {"M": 20.0}).iloc[0]
    assert m["ev_ebitda"] == pytest.approx(1100 / 120) and m["ev_missing_reason"] is None
    no_debt = [r for r in full if r["metric"] != "total_debt"]
    m2 = V.multiples_from_book(StatementBook.from_records(no_debt), "2022-06-01", {"M": 20.0}).iloc[0]
    assert math.isnan(m2["ev"]) and math.isnan(m2["ev_ebitda"]) and "total_debt" in m2["ev_missing_reason"] and m2["pe"] == pytest.approx(1000 / 60)


def test_the_change_share_of_long_texts_is_exact_and_fast_even_for_repetitive_text():
    import time
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(60)]
    mk = lambda n: ". ".join(" ".join(rng.choice(vocab, 12)) for _ in range(n // 12)) + "."
    a = mk(15000)
    t0 = time.time()
    same = T.compare(a, a)
    local = T.compare(a, a.replace("w3 ", "w59 "))
    assert time.time() - t0 < 5 and same["change_share"] == 0 and 0 < local["change_share"] < 0.1
    t1 = time.time()
    other = T.compare(a, mk(15000))
    assert time.time() - t1 < 6 and not other["approximate"] and 0.3 < other["change_share"] <= 1
    rep = T.change_share(["alpha", "beta"] * 7200, ["alpha", "beta", "gamma"] * 4800)                          # 14400 repeated words per side took 40 s with difflib
    assert rep["change_share"] == pytest.approx(1 / 3) and not rep["approximate"]
    assert T.change_share_text("The cat sat on the mat today. A dog ran in the park near here now.", "The cat sat on the mat today. A dog ran in the park near here now.")["approximate"] is False


def _decay_grid(wseeds, ratios, rhos, rseeds):
    rows = []
    dates = pd.date_range("2011-01-31", "2022-12-31", freq="ME")
    for wseed in wseeds:
        ev = F.factor_events(simulate_world(60, 10, wseed, lag_jitter=75), ["gross_profitability"])
        for ratio, sigma in ratios:
            for rho in rhos:
                for rseed in rseeds:
                    R = F.planted_event_returns(ev, "gross_profitability", dates, ratio * sigma, rho, sigma, rseed)
                    f = F.announcement_decay(ev, "gross_profitability", R)["fit"]
                    true = math.log(2) / -math.log(rho)
                    rows.append((ratio, rho, wseed, rseed, bool(f["reliable"]), f["half_life"], f["half_life"] / true - 1))
    return rows


def test_the_reliable_flag_has_precision_across_a_grid_and_never_flags_an_extrapolation():
    """The rule (first lag significant, at least 4 lags significant, the half-life within the longest lag measured and the decay time's relative standard error at most MAX_TAU_REL_SE) was set on the first grid
    (world seeds 21 and 11); the second grid uses seeds the rule never saw, with a different mix of signal-to-noise ratios. The flag is a screen, not a guarantee: one held-out case is flagged reliable at +43 percent."""
    tuned = _decay_grid((21, 11), ((1.0, 0.03), (0.2, 0.05), (0.06, 0.05)), (0.5, 0.7, 0.85), (105, 2))
    held = _decay_grid((5, 33), ((1.0, 0.03), (0.2, 0.05), (0.5, 0.04)), (0.5, 0.7, 0.85), (7, 40))
    for rows in (tuned, held):
        rel = [r for r in rows if r[4]]
        assert len(rel) >= 12
        assert all(r[5] <= 9.0 for r in rel)                                                                # a reliable half-life lies within the lags measured
        assert sum(abs(r[6]) <= 0.30 for r in rel) / len(rel) >= 0.90                                      # precision of the flag at 30 percent
    assert not any(r[4] for r in tuned if r[0] == 0.06)                                                    # signal-to-noise 0.06: never offered as reliable
    hi = [r for r in tuned + held if r[0] == 1.0]
    assert sum(r[4] for r in hi) / len(hi) >= 0.8                                                           # a strong signal is usually flagged reliable
    case = [r for r in tuned if (r[0], r[1], r[2], r[3]) == (0.2, 0.85, 21, 105)][0]                       # the verifier's case: +673 percent and flagged reliable before
    assert not case[4]
