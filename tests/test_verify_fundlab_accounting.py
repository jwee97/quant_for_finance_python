"""Independent verification of 15.2 accounting-quality and surprise measures: Benford, ratio anomalies, Beneish, Piotroski, accruals, accrual quality, earnings quality, SUE, financing, momentum, revisions.
Every reference below is a from-scratch re-implementation of the published definition with randomised inputs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.fundamentals.lab import earnings as E
from src.fundamentals.lab import surprise as S
from src.fundamentals.lab.book import StatementBook, simulate_world
from tests.fundlab_verify_util import auc_pairs, balanced_year, beneish_reference, filing, rec, wilson


def _two(tk, prev, cur, sector=None):
    r = filing(tk, "2020-12-31", "2021-02-20", prev) + filing(tk, "2021-12-31", "2022-02-20", cur)
    if sector:
        r = [dict(x, sector=sector) for x in r]
    return r


def _jitter(rng, base, sd=0.12):
    return {k: v * float(np.exp(sd * rng.standard_normal())) for k, v in base.items()}


# ---------------------------------------------------------------------------------------------------------------------------------------- Beneish
def test_beneish_equals_an_independent_implementation_on_random_filings_in_both_accrual_forms():
    rng = np.random.default_rng(11)
    firms = {}
    recs = []
    for i in range(25):
        prev = _jitter(rng, balanced_year(scale=float(rng.uniform(500, 5000))))
        cur = _jitter(rng, prev, 0.10)
        prev["gross_profit"], cur["gross_profit"] = prev["revenue"] - prev["cost_of_revenue"], cur["revenue"] - cur["cost_of_revenue"]
        firms[f"F{i:02d}"] = (prev, cur)
        recs += _two(f"F{i:02d}", prev, cur)
    book = StatementBook.from_records(recs)
    for method in ("cashflow", "balance_sheet"):
        out = E.beneish(book, "2023-01-01", tata_method=method).set_index("ticker")
        for tk, (prev, cur) in firms.items():
            ref = beneish_reference(cur, prev, method)
            row = out.loc[tk]
            for k in ("DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "TATA", "LVGI"):
                assert row[k] == pytest.approx(ref[k], rel=1e-12, abs=1e-12), (tk, k)
            assert row["m_score"] == pytest.approx(ref["m"], abs=1e-12) and bool(row["flag"]) == (ref["m"] > -1.78)
            assert row["probability_probit"] == pytest.approx(stats.norm.cdf(ref["m"]))


def test_beneish_coefficients_cutoff_and_provenance_statements():
    """The coefficients are the widely quoted ones (Beneish 1999, eight-variable model); the docs and the API must say they were confirmed in secondary sources only and that the cutoff is a rule of thumb."""
    assert E.BENEISH == {"intercept": -4.84, "DSRI": 0.920, "GMI": 0.528, "AQI": 0.404, "SGI": 0.892, "DEPI": 0.115, "SGAI": -0.172, "TATA": 4.679, "LVGI": -0.327} and E.BENEISH_CUTOFF == -1.78
    from pathlib import Path
    doc = (Path(__file__).parents[1] / "docs" / "fundamentals_lab.md").read_text()
    assert "Confirmed in secondary" in doc and "tables were not read" in doc
    from src.webapp.fundlab_api import LIMITATIONS, REFERENCES
    assert "secondary sources" in REFERENCES["beneish_1999"]["status"] and "not read" in REFERENCES["beneish_1999"]["status"]
    for k in ("bernard_thomas_1989", "piotroski_2000", "loughran_mcdonald_2011", "dss_1995", "fama_french_2015", "nigrini"):
        assert "NOT verified" in REFERENCES[k]["status"], k
    assert any("cutoff" in x and "unverified" in x for x in LIMITATIONS)


def test_beneish_skips_banks_and_lists_missing_inputs_without_a_score():
    rng = np.random.default_rng(2)
    prev = balanced_year()
    cur = _jitter(rng, prev)
    out = E.beneish(StatementBook.from_records(_two("BK", prev, cur, sector="Financials")), "2023-01-01")
    assert out["m_score"].isna().all() and "financial firm" in out["missing"].iloc[0][0]
    cur2 = {k: v for k, v in cur.items() if k != "selling_general_admin"}
    out = E.beneish(StatementBook.from_records(_two("MM", prev, cur2)), "2023-01-01")
    assert out["m_score"].isna().all() and "selling_general_admin" in out["missing"].iloc[0]
    with pytest.raises(E.EarningsError):
        E.beneish(StatementBook.from_records(_two("MM", prev, cur)), "2023-01-01", tata_method="x")


def test_beneish_separates_planted_manipulators_in_the_simulated_world_with_an_independently_computed_auc():
    """Simulated world, 60 firms x 8 years, 10 planted revenue manipulators (fictitious credit sales). AUC recomputed with a brute-force pair count and scikit-learn; the null world (labels without manipulation) must sit at 0.5."""
    sk = pytest.importorskip("sklearn.metrics")
    all_y, late_y, null_y, fp = [], [], [], []
    for seed in range(4):
        b = simulate_world(60, 8, seed, manipulators=10, manip_start=4)
        m = E.beneish(b, "2040-01-01").dropna(subset=["m_score"])
        lab = m["ticker"].isin(b.truth).to_numpy()
        a = auc_pairs(m["m_score"], lab)
        assert a == pytest.approx(sk.roc_auc_score(lab, m["m_score"]), abs=1e-12) == pytest.approx(E.auc(m["m_score"], lab), abs=1e-12)
        all_y.append(a)
        l = m[m["period_end"] >= "2014-01-01"]
        late_y.append(auc_pairs(l["m_score"], l["ticker"].isin(b.truth)))
        fp.append(float(m[~m["ticker"].isin(b.truth)]["flag"].mean()))
        n = E.beneish(simulate_world(60, 8, seed), "2040-01-01").dropna(subset=["m_score"])
        null_y.append(auc_pairs(n["m_score"], n["ticker"].isin(b.truth)))
    assert 0.75 < np.mean(all_y) < 0.95 and min(all_y) > 0.70                                       # reported: 0.85 (minimum 0.82)
    assert np.mean(late_y) > 0.95                                                                    # once the manipulation has begun
    assert 0.40 < min(null_y) and max(null_y) < 0.62 and abs(np.mean(null_y) - 0.5) < 0.06
    assert max(fp) < 0.02                                                                            # no honest firm crosses the cutoff (a property of this simulated design only)


def test_beneish_on_real_filings_is_labelled_a_screen_and_scores_apple_and_walmart_below_the_cutoff():
    b = StatementBook.from_sec_fixtures()
    m = E.beneish(b, "2040-01-01").dropna(subset=["m_score"])
    assert set(m["ticker"]) <= {"AAPL", "WMT"} and len(m) >= 15
    assert (m["m_score"] < E.BENEISH_CUTOFF).all()


# ---------------------------------------------------------------------------------------------------------------------------------------- Benford / Nigrini
def test_leading_digit_extraction_is_exact_for_awkward_numbers():
    vals = np.array([1.0, 9.999999999, 10.0, 99.99, 100.0, 1000.0, 0.001, 0.00123, 0.0999, 123456789012.0, 999999.0, 1e15, 4.2e-9, -7.5, 2.5e10, 31.4159, 1e5])
    for digits in (1, 2):
        # reference by decimal string: scientific notation with many digits, take the leading characters
        ref = [int("".join(f"{abs(v):.12e}".split("e")[0].split("."))[:digits]) for v in vals]
        got = E.benford(np.concatenate([vals, 10 ** np.random.default_rng(0).uniform(0, 6, 400)]), digits)
        # the observed frequencies of the first 17 values must be consistent with `ref`: recompute the counts without the random tail
        only = E.benford(np.tile(vals, 8), digits)
        cnt = {d: round(only["observed"][d] * only["n"]) for d in only["observed"]}
        exp = {}
        for r in ref:
            exp[r] = exp.get(r, 0) + 8
        assert {d: c for d, c in cnt.items() if c} == exp, (digits, got["n"])


def test_benford_statistics_match_scipy_and_the_mad_definition_and_the_nigrini_bands_are_labelled_unverified():
    rng = np.random.default_rng(1)
    x = 10 ** rng.uniform(0, 5, 4000)
    for digits, support in ((1, np.arange(1, 10)), (2, np.arange(10, 100))):
        r = E.benford(x, digits)
        exp = np.log10(1 + 1 / support)
        lead = np.array([int(f"{v:.12e}".replace(".", "")[:digits]) for v in x])
        obs = np.array([(lead == d).sum() for d in support])
        assert r["chi2"] == pytest.approx(stats.chisquare(obs, exp * len(x)).statistic, rel=1e-9) and r["p_value"] == pytest.approx(stats.chisquare(obs, exp * len(x)).pvalue, rel=1e-6)
        assert r["mad"] == pytest.approx(np.mean(np.abs(obs / len(x) - exp)), abs=1e-12) and r["dof"] == len(support) - 1
    big = E.benford(10 ** rng.uniform(0, 5, 250_000), 2)
    assert big["nigrini_band"] == "close conformity" and "not re-verified" in big["nigrini_note"] and big["mad"] < 0.0012
    uni = np.floor(rng.uniform(10, 100, 4000))                                                       # uniform first-two digits
    assert E.benford(uni, 2)["nigrini_band"] == "nonconformity" and E.benford(uni, 2)["p_value"] < 1e-6
    # published band edges are encoded as the rule of thumb (0.0012, 0.0018, 0.0022)
    assert [h for h, _ in E.NIGRINI_MAD_TWO_DIGITS[:3]] == [0.0012, 0.0018, 0.0022]


def test_benford_test_has_its_nominal_size_on_benford_data():
    rng = np.random.default_rng(99)
    reps, rej = 2000, 0
    for _ in range(reps):
        rej += E.benford(10 ** rng.uniform(0, 5, 300), 1)["p_value"] < 0.05
    lo, hi = wilson(rej, reps)
    assert lo <= 0.05 <= hi, (rej / reps, lo, hi)


def test_ratio_anomalies_hand_computed_modified_z_and_benjamini_hochberg():
    rng = np.random.default_rng(8)
    recs = []
    sga = {}
    for i in range(40):
        base = balanced_year(scale=float(rng.uniform(800, 1500)))
        prev, cur = dict(base), _jitter(rng, base, 0.02)
        if i == 7:
            cur["selling_general_admin"] = prev["selling_general_admin"] * 4.0                       # a planted jump
        recs += _two(f"R{i:02d}", prev, cur)
        sga[f"R{i:02d}"] = cur["selling_general_admin"] / cur["revenue"] - prev["selling_general_admin"] / prev["revenue"]
    b = StatementBook.from_records(recs)
    out = E.ratio_anomalies(b, "2023-01-01", threshold=3.5, fdr=0.10, min_peers=15)
    x = pd.Series(sga)
    med = x.median()
    mad = (x - med).abs().median()
    z = 0.6745 * (x - med) / mad
    flagged = {(r["ticker"], r["ratio"]): r for r in out["flagged"]}
    assert ("R07", "sga_ratio") in flagged and flagged[("R07", "sga_ratio")]["z"] == pytest.approx(z["R07"]) and flagged[("R07", "sga_ratio")]["p_value"] == pytest.approx(2 * stats.norm.sf(abs(z["R07"])))
    # BH over EVERY (company, ratio) test: q_i = min over j >= i of p_(j) n / j
    assert out["n_tests"] >= 40 * 5 and all(r["q_value"] <= 0.10 + 1e-12 for r in out["flagged"])
    with pytest.raises(E.EarningsError):
        E.ratio_anomalies(b, "2023-01-01", threshold=0.5)


# ---------------------------------------------------------------------------------------------------------------------------------------- Piotroski
def _piotroski_reference(cur, prev):
    roa, roa_p = cur["net_income"] / cur["total_assets"], prev["net_income"] / prev["total_assets"]
    return [roa > 0, cur["operating_cash_flow"] > 0, roa > roa_p, cur["operating_cash_flow"] > cur["net_income"], cur["long_term_debt"] / cur["total_assets"] < prev["long_term_debt"] / prev["total_assets"],
            cur["current_assets"] / cur["current_liabilities"] > prev["current_assets"] / prev["current_liabilities"], cur["shares_outstanding"] <= prev["shares_outstanding"],
            (cur["revenue"] - cur["cost_of_revenue"]) / cur["revenue"] > (prev["revenue"] - prev["cost_of_revenue"]) / prev["revenue"], cur["revenue"] / cur["total_assets"] > prev["revenue"] / prev["total_assets"]]


def test_piotroski_f_score_equals_a_nine_signal_reference_and_counts_only_available_signals():
    rng = np.random.default_rng(21)
    recs, ref = [], {}
    for i in range(60):
        prev = _jitter(rng, balanced_year(scale=float(rng.uniform(500, 3000))), 0.3)
        cur = _jitter(rng, prev, 0.25)
        recs += _two(f"P{i:02d}", prev, cur)
        ref[f"P{i:02d}"] = sum(_piotroski_reference(cur, prev))
    b = StatementBook.from_records(recs)
    p = b.pairs("2023-01-01")
    pio = S.piotroski(p)
    got = dict(zip(p["ticker"], pio["f_score"]))
    assert got == {k: float(v) for k, v in ref.items()} and (pio["signals_available"] == 9).all()
    # a missing line removes signals, it does not count them as zero
    r2 = [x for x in recs if not (x["ticker"] == "P00" and x["metric"] == "operating_cash_flow")]
    p2 = StatementBook.from_records(r2).pairs("2023-01-01")
    row = S.piotroski(p2).loc[p2["ticker"] == "P00"].iloc[0]
    assert row["signals_available"] == 7 and row["f_score"] == sum(_piotroski_reference(*(lambda c, pv: (c, pv))(*[dict(x) for x in (_two_vals(recs, "P00"))]))[i] for i in (0, 2, 4, 5, 6, 7, 8))


def _two_vals(recs, tk):
    cur = {r["metric"]: r["value"] for r in recs if r["ticker"] == tk and r["period_end"] == "2021-12-31"}
    prev = {r["metric"]: r["value"] for r in recs if r["ticker"] == tk and r["period_end"] == "2020-12-31"}
    return cur, prev


# ---------------------------------------------------------------------------------------------------------------------------------------- accruals
def test_sloan_accruals_both_forms_by_hand():
    rng = np.random.default_rng(3)
    prev = _jitter(rng, balanced_year())
    cur = _jitter(rng, prev, 0.2)
    b = StatementBook.from_records(_two("A", prev, cur))
    avg = (cur["total_assets"] + prev["total_assets"]) / 2
    cf = E.sloan_accruals(b, "2023-01-01", method="cashflow").iloc[0]["accruals"]
    assert cf == pytest.approx((cur["net_income"] - cur["operating_cash_flow"]) / avg)
    bs = E.sloan_accruals(b, "2023-01-01", method="balance_sheet").iloc[0]["accruals"]
    dca, dcash = cur["current_assets"] - prev["current_assets"], cur["cash_and_equivalents"] - prev["cash_and_equivalents"]
    dcl, dstd = cur["current_liabilities"] - prev["current_liabilities"], cur["short_term_debt"] - prev["short_term_debt"]
    assert bs == pytest.approx(((dca - dcash) - (dcl - dstd) - cur["depreciation_amortization"]) / avg)


def test_modified_jones_matches_an_independent_cross_sectional_regression():
    rng = np.random.default_rng(14)
    recs, rows = [], []
    for i in range(40):
        a1 = float(rng.uniform(800, 3000))
        prev = dict(total_assets=a1, revenue=a1 * 0.9, accounts_receivable=a1 * 0.12, ppe=a1 * 0.5, net_income=a1 * 0.05, operating_cash_flow=a1 * 0.07)
        drev = float(rng.normal(0.05, 0.05)) * prev["revenue"]
        dar = float(rng.normal(0.01, 0.02)) * a1
        cur = dict(total_assets=a1 * 1.05, revenue=prev["revenue"] + drev, accounts_receivable=prev["accounts_receivable"] + dar, ppe=a1 * 0.52, net_income=a1 * 0.06, operating_cash_flow=a1 * float(rng.uniform(0.0, 0.1)))
        recs += _two(f"J{i:02d}", prev, cur)
        rows.append((f"J{i:02d}", (cur["net_income"] - cur["operating_cash_flow"]) / a1, 1 / a1, drev / a1, (drev - dar) / a1, cur["ppe"] / a1))
    d = pd.DataFrame(rows, columns=["t", "ta", "x1", "x2", "x2m", "x3"])
    beta, *_ = np.linalg.lstsq(d[["x1", "x2", "x3"]].to_numpy(), d["ta"].to_numpy(), rcond=None)
    da = d["ta"] - (beta[0] * d["x1"] + beta[1] * d["x2m"] + beta[2] * d["x3"])
    out = E.modified_jones(StatementBook.from_records(recs), "2023-01-01", min_group=15).set_index("ticker")
    assert len(out) == 40 and np.allclose(out.loc[d["t"], "discretionary_accruals"].to_numpy(), da.to_numpy(), atol=1e-12)
    assert E.modified_jones(StatementBook.from_records(recs), "2023-01-01", min_group=50).empty


def test_dechow_dichev_recovers_planted_coefficients_and_matches_an_independent_ols():
    rng = np.random.default_rng(9)
    n, A = 45, 1000.0
    cfo = 100 + 25 * rng.standard_normal(n)                                                        # cash flow level, assets constant: avg assets = A
    b0, b1, b2, b3, sd = 0.01, 0.20, -0.55, 0.12, 0.004
    y = np.full(n, np.nan)
    for t in range(1, n - 1):
        y[t] = b0 + b1 * cfo[t - 1] / A + b2 * cfo[t] / A + b3 * cfo[t + 1] / A + sd * rng.standard_normal()
    wc = np.concatenate([[0.0], np.cumsum(y[1:-1]) * A, [np.nan]])
    wc = np.nan_to_num(wc, nan=0.0)
    wc[-1] = wc[-2] + A * float(y[1])                                                              # the last year's change is unobservable to the regression anyway (no next-year cash flow)
    recs = []
    for t in range(n):
        end = f"{1980 + t}-12-31"
        v = dict(current_assets=1e4 + wc[t], cash_and_equivalents=0.0, current_liabilities=0.0, short_term_debt=0.0, total_assets=A, operating_cash_flow=cfo[t])
        recs += filing("D", end, f"{1981 + t}-02-15", v)
    out = E.dechow_dichev(StatementBook.from_records(recs), "2030-01-01", "D", min_obs=7)
    # independent OLS on the same observations
    dwc = np.diff(1e4 + wc)
    yy = dwc / A
    idx = np.arange(2, n - 1)                                                                       # CFO_{t-1} scaled by ITS year's average assets needs the balance sheet of t-2: the first year is lost
    X = np.column_stack([np.ones(len(idx)), cfo[idx - 1] / A, cfo[idx] / A, cfo[idx + 1] / A])
    beta, *_ = np.linalg.lstsq(X, yy[idx - 1], rcond=None)
    res = yy[idx - 1] - X @ beta
    assert out["n"] == len(idx) and out["accrual_quality_sd"] == pytest.approx(math.sqrt((res ** 2).sum() / (len(idx) - 4)), rel=1e-9)
    c = out["coefficients"]
    assert [c["const"], c["cfo_prior"], c["cfo_current"], c["cfo_next"]] == pytest.approx(list(beta), abs=1e-9)
    assert abs(c["cfo_current"] - b2) < 0.06 and abs(c["cfo_prior"] - b1) < 0.06 and out["accrual_quality_sd"] == pytest.approx(sd, rel=0.35)
    with pytest.raises(E.EarningsError):
        E.dechow_dichev(StatementBook.from_records(recs[: 6 * 6]), "2030-01-01", "D")


@pytest.mark.xfail(strict=True, reason="LIMITATION that misleads: the MAD band is returned (and `powered` is true from n=500) although the MAD of a perfectly Benford sample of ~1000 numbers is about 0.0026, i.e. above the 0.0022 'nonconformity' edge")
def test_a_powered_benford_conforming_sample_is_not_labelled_nonconformity():
    rng = np.random.default_rng(3)
    bands = [E.benford(10 ** rng.uniform(0, 5, 1000), 2) for _ in range(20)]
    assert all(b["powered"] for b in bands)
    assert sum(b["nigrini_band"] == "nonconformity" for b in bands) <= 2


def test_at_statement_sizes_the_mad_band_of_conforming_data_is_nonconformity_but_unpowered():
    rng = np.random.default_rng(4)
    r = [E.benford(10 ** rng.uniform(0, 5, 300), 2) for _ in range(20)]
    assert all(x["nigrini_band"] == "nonconformity" and not x["powered"] for x in r)                  # the flag is the only guard: read it


def test_dechow_dichev_uses_only_years_public_on_the_day():
    rng = np.random.default_rng(10)
    recs = []
    for t in range(20):
        v = dict(current_assets=1e4 + 50 * rng.standard_normal(), cash_and_equivalents=0.0, current_liabilities=0.0, short_term_debt=0.0, total_assets=1000.0, operating_cash_flow=100 + 20 * rng.standard_normal())
        recs += filing("D", f"{2000 + t}-12-31", f"{2001 + t}-02-15", v)
    b = StatementBook.from_records(recs)
    day = "2012-06-01"                                                                              # filings through FY2011 are public
    cut = StatementBook.from_records([r for r in recs if r["filed"] <= "2012-05-30"])
    a, c = E.dechow_dichev(b, day, "D"), E.dechow_dichev(cut, day, "D")
    assert a == c and a["years"][-1] <= "2010-12-31"                                                # the last usable year needs next year's cash flow


def test_earnings_quality_persistence_is_the_ar1_slope_and_the_composite_ranks_correctly():
    rng = np.random.default_rng(6)
    recs, truth = [], {}
    for i in range(12):
        phi = 0.2 + 0.06 * i
        roa = [0.05]
        for _ in range(11):
            roa.append(0.03 * (1 - phi) + phi * roa[-1] + 0.01 * rng.standard_normal())
        for t, r in enumerate(roa):
            recs += filing(f"Q{i:02d}", f"{2005 + t}-12-31", f"{2006 + t}-02-20", dict(net_income=r * 1000, total_assets=1000.0, operating_cash_flow=r * 1000 + 10 * rng.standard_normal()))
        x, y = np.array(roa[:-1]), np.array(roa[1:])
        truth[f"Q{i:02d}"] = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    q = E.earnings_quality(StatementBook.from_records(recs), "2030-01-01", min_years=6).set_index("ticker")
    assert np.allclose(q["persistence"], pd.Series(truth)[q.index], atol=1e-10) and q["n_years"].eq(12).all()
    assert "composite" in q and q["composite"].between(-3, 3).all()
    z = lambda s: (s - s.mean()) / s.std(ddof=0)
    assert np.allclose(q["composite"], (z(q["persistence"]) - z(q["predictability"]) - z(q["smoothness"]) - z(q["accrual_ratio"])) / 4, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------------------------------- surprises
def _annual_book(values: dict[int, float], tk="A", extra=None):
    r = []
    for y, v in values.items():
        r.append(rec(tk, f"{y}-12-31", "revenue", v, f"{y + 1}-02-15"))
        r.append(rec(tk, f"{y}-12-31", "total_assets", 1000.0, f"{y + 1}-02-15"))
    return StatementBook.from_records(r + (extra or []))


def test_surprise_equals_the_hand_definition_and_uses_only_the_past():
    vals = {2010 + i: v for i, v in enumerate([100, 108, 115, 125, 131, 140, 152, 160, 175, 181, 200])}
    out = S.surprise_panel(_annual_book(vals), "2030-01-01", "revenue", "annual", window=5, min_obs=3).set_index("period_end")
    x = pd.Series(vals)
    d = x.diff()
    for y in range(2014, 2021):
        past = d[(d.index < y) & (d.index >= y - 5) & d.notna()]
        if len(past) >= 3:
            sue = (d[y] - past.mean()) / past.std(ddof=1)
            assert out.loc[pd.Timestamp(f"{y}-12-31"), "sue"] == pytest.approx(sue)
    # rewrite the future: a later year changed to nonsense does not change any earlier SUE
    vals2 = dict(vals)
    vals2[2020] = 1e6
    o2 = S.surprise_panel(_annual_book(vals2), "2030-01-01", "revenue", "annual", window=5, min_obs=3).set_index("period_end")
    assert np.allclose(out.loc[:"2019-12-31", "sue"], o2.loc[:"2019-12-31", "sue"])
    # and the filing date, not the period end, is when the surprise becomes available
    assert (out["available_at"] == out.index + pd.Timedelta(days=47)).all()                            # filed 15 February, usable on the 16th


@pytest.mark.xfail(strict=True, reason="DEFECT: surprise_panel differences by POSITION (shift(1) on the held observations): a missing fiscal year makes a two-year change look like a one-year change and produces a spurious surprise")
def test_a_missing_year_must_not_turn_a_two_year_change_into_a_surprise():
    vals = {2010: 100, 2011: 110, 2012: 121, 2013: 133, 2015: 160, 2016: 176, 2017: 193, 2018: 212}              # 2014 not filed; growth is a steady ~10% a year
    out = S.surprise_panel(_annual_book(vals), "2030-01-01", "revenue", "annual", window=8, min_obs=2).set_index("period_end")
    # 2015 relative to 2014 is unknown: either no SUE for 2015/2016 or a correct one; a SUE above 5 from steady 10% growth is the artefact
    assert out["sue"].abs().max() < 5, out[["value", "change", "expected_change", "sue"]]


@pytest.mark.xfail(strict=True, reason="DEFECT: quarterly basis reads the Q1-Q4 rows of the book by position with season 4; a company whose book holds Q1-Q3 only (Q4 is derived, not stored) is compared with the wrong quarter, and standalone_quarters' derived Q4 is never used")
def test_quarterly_surprise_compares_the_same_fiscal_quarter_when_q4_is_not_a_stored_row():
    r = []
    level = {1: 100, 2: 90, 3: 110}                                                                    # seasonal pattern; each year +5%
    for y in range(2015, 2021):
        for q in (1, 2, 3):
            end = {1: "03-31", 2: "06-30", 3: "09-30"}[q]
            r.append(rec("Z", f"{y}-{end}", "revenue", level[q] * 1.05 ** (y - 2015), f"{y}-{int(end[:2]) + 1:02d}-20", fiscal_period=f"Q{q}"))
            r.append(rec("Z", f"{y}-{end}", "total_assets", 1000.0, f"{y}-{int(end[:2]) + 1:02d}-20", fiscal_period=f"Q{q}"))
    out = S.surprise_panel(StatementBook.from_records(r), "2030-01-01", "revenue", "quarterly", window=8, min_obs=4)
    # same-quarter year-on-year growth is a steady 5%: the surprises must be tiny relative to the seasonal swing of 20
    assert out["surprise"].abs().max() < 5, out[["period_end", "value", "change", "surprise"]].head(8)


def test_financing_panel_decomposition_and_cross_sectional_regression_are_exact():
    rng = np.random.default_rng(31)
    recs, ref = [], {}
    for i in range(30):
        prev = _jitter(rng, balanced_year(scale=float(rng.uniform(800, 2500))), 0.1)
        cur = _jitter(rng, prev, 0.12)
        recs += _two(f"N{i:02d}", prev, cur)
        avg = (cur["total_assets"] + prev["total_assets"]) / 2
        d_debt = (cur["total_debt"] - prev["total_debt"]) / avg
        d_eq = (cur["shareholders_equity"] - prev["shareholders_equity"] - cur["net_income"] + cur["dividends_paid"]) / avg
        nwc = lambda v: (v["current_assets"] - v["cash_and_equivalents"]) - (v["current_liabilities"] - v["short_term_debt"])
        deficit = (cur["capital_expenditure"] + nwc(cur) - nwc(prev) + cur["dividends_paid"] - cur["operating_cash_flow"]) / avg
        ref[f"N{i:02d}"] = (d_debt, d_eq, d_debt + d_eq, deficit)
    f = S.financing_panel(StatementBook.from_records(recs), "2023-01-01", min_group=15).set_index("ticker")
    for tk, (dd, de, nf, df) in ref.items():
        assert f.loc[tk, "net_debt_issuance"] == pytest.approx(dd) and f.loc[tk, "net_equity_issuance"] == pytest.approx(de) and f.loc[tk, "net_external_financing"] == pytest.approx(nf) and f.loc[tk, "financing_deficit"] == pytest.approx(df)
    arr = np.array(list(ref.values()))
    slope, icpt = np.polyfit(arr[:, 3], arr[:, 2], 1)
    assert f["pecking_order_slope"].iloc[0] == pytest.approx(slope) and f["expected_financing"].to_numpy() == pytest.approx(icpt + slope * f["financing_deficit"].to_numpy())
    assert f["financing_surprise"].mean() == pytest.approx(0, abs=1e-12)                              # OLS residuals with an intercept
    # when the cross-section is too small there is no regression, only the raw decomposition
    small = S.financing_panel(StatementBook.from_records(recs[: 2 * 37 * 5]), "2023-01-01", min_group=15)
    assert small["financing_surprise"].isna().all()


def test_momentum_composite_is_the_mean_of_cross_sectional_z_scores():
    rng = np.random.default_rng(41)
    recs = []
    for i in range(20):
        prev = _jitter(rng, balanced_year(), 0.2)
        cur = _jitter(rng, prev, 0.2)
        recs += _two(f"M{i:02d}", prev, cur)
    m = S.momentum_panel(StatementBook.from_records(recs), "2023-01-01")
    z = lambda s: (s - s.mean()) / s.std(ddof=0)
    comp = (z(m["d_roa"]) + z(m["d_gross_margin"]) + z(m["d_asset_turnover"]) + z(m["revenue_growth"])) / 4
    assert np.allclose(m["momentum_composite"], comp, atol=1e-12) and m["f_score"].between(0, 9).all()


def test_revisions_use_only_estimates_dated_on_or_before_the_day():
    est = [{"ticker": "A", "target_period_end": "2022-12-31", "estimate_date": "2022-01-10", "consensus": 2.0}, {"ticker": "A", "target_period_end": "2022-12-31", "estimate_date": "2022-07-01", "consensus": 2.4, "n_up": 6, "n_down": 2},
           {"ticker": "A", "target_period_end": "2022-12-31", "estimate_date": "2022-09-01", "consensus": 9.9}]
    r = S.revisions(est, "2022-07-15", lookback_days=90).iloc[0]
    assert r["consensus_now"] == 2.4 and r["consensus_before"] == 2.0 and r["revision"] == pytest.approx(0.2) and r["breadth"] == pytest.approx(0.5) and r["as_of_estimate_date"] == "2022-07-01"
    assert S.revisions(est, "2022-07-15", 90, scale={"A": 4.0}).iloc[0]["revision"] == pytest.approx(0.1)
    assert S.revisions(est, "2022-02-01", lookback_days=90).empty                                      # no estimate old enough
    for bad in ([], [{"ticker": "A"}], [dict(est[0], consensus=True)], [dict(est[0], consensus=float("inf"))]):
        with pytest.raises(S.SurpriseError):
            S.revisions(bad, "2022-07-15")
