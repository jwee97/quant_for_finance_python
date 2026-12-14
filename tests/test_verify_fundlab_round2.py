"""Round-2 independent verification of the S15 fix round: SUE aligned by date, Benford labels, customer-momentum cache, enterprise-value refusal, inline-XBRL sign, ledger source guard, text diff (exact up to 1500 words,
bounded approximation above), sped-up code equal to its definition, the transformed half-life fit and its reliable flag, and the cost contract of /api/fundlab/*. References are independent re-implementations."""

from __future__ import annotations

import difflib
import math
import time

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.fundamentals.lab import earnings as E
from src.fundamentals.lab import factorlab as F
from src.fundamentals.lab import graph as G
from src.fundamentals.lab import identities as idn
from src.fundamentals.lab import surprise as S
from src.fundamentals.lab import textlab as T
from src.fundamentals.lab import valuation as V
from src.fundamentals.lab.book import StatementBook, simulate_world
from src.webapp import fundlab_api as FA
from src.webapp.api import ApiError
from tests.fundlab_verify_util import balanced_year, filing, rec, wilson
from tests.test_fund_api import make_app, post


# ---------------------------------------------------------------------------------------------------------------------------------------- SUE aligned by DATE
def _ref_sue(x: pd.Series, window=8, min_obs=4, months=12, tol=35):
    """Independent reference of the documented semantics: year-ago value by calendar date (nearest within `tol` days, strictly earlier); no change when it is absent; the expectation is the mean (sd) of the changes of the
    previous `window` HELD periods (NaN ignored, at least `min_obs`); no surprise when the previous held period has no change or lies more than a year plus `tol` days back (the period after a gap)."""
    x = x.sort_index()
    ends = list(x.index)
    d = []
    for t in ends:
        target = t - pd.DateOffset(months=months)
        cand = [(abs((e - target).days), k) for k, e in enumerate(ends) if e < t and abs((e - target).days) <= tol]
        d.append(x[t] - x.iloc[min(cand)[1]] if cand else np.nan)
    d = pd.Series(d, index=x.index, dtype=float)
    out = []
    for i, t in enumerate(ends):
        past = d.iloc[max(0, i - window): i].dropna()
        ok = i > 0 and not np.isnan(d.iloc[i - 1]) and (t - ends[i - 1]).days <= months * 30.5 + tol and len(past) >= min_obs and not np.isnan(d.iloc[i])
        if ok and past.std(ddof=1) > 0:
            out.append((d.iloc[i] - past.mean()) / past.std(ddof=1))
        else:
            out.append(np.nan)
    return d, pd.Series(out, index=x.index)


def test_aligned_sue_equals_an_independent_reference_on_random_series_with_random_gaps_and_52_53_week_ends():
    rng = np.random.default_rng(3)
    for trial in range(40):
        years = [y for y in range(2005, 2024) if rng.random() > 0.2]
        ends = [pd.Timestamp(f"{y}-12-31") + pd.Timedelta(days=int(rng.integers(-4, 5))) for y in years]            # 52/53-week jitter around the year end
        x = pd.Series(100 * np.exp(np.cumsum(0.08 + 0.04 * rng.standard_normal(len(ends)))), index=pd.DatetimeIndex(ends))
        got = S.aligned_sue(x, window=6, min_obs=3)
        d, sue = _ref_sue(x, window=6, min_obs=3)
        assert np.allclose(got["change"].to_numpy(float), d.to_numpy(float), equal_nan=True), trial
        assert np.allclose(got["sue"].to_numpy(float), sue.to_numpy(float), equal_nan=True, atol=1e-10), trial


def test_the_period_after_a_missing_year_has_no_surprise_and_the_tolerance_edge_is_35_days():
    vals = {2010: 100, 2011: 110, 2012: 121, 2013: 133, 2015: 160, 2016: 176, 2017: 193, 2018: 212, 2019: 230}
    x = pd.Series({pd.Timestamp(f"{y}-12-31"): float(v) for y, v in vals.items()})
    r = S.aligned_sue(x, window=8, min_obs=2)
    assert np.isnan(r.loc["2015-12-31", "change"]) and np.isnan(r.loc["2015-12-31", "sue"]) and np.isnan(r.loc["2016-12-31", "sue"])        # the missing 2014 and the period right after it
    assert r.loc["2016-12-31", "change"] == 16 and r.loc["2017-12-31", "sue"] == pytest.approx(r.loc["2017-12-31", "sue"]) and not np.isnan(r.loc["2017-12-31", "sue"])
    assert r["sue"].abs().max() < 5
    # the year-ago observation must lie within 35 days of the same date a year earlier
    on = S.aligned_sue(pd.Series([100.0, 110.0], index=pd.to_datetime(["2020-12-31", "2021-12-31"])), 2, 2)
    near = S.aligned_sue(pd.Series([100.0, 110.0], index=pd.to_datetime(["2020-12-31", "2022-01-04"])), 2, 2)                                # 4 days off
    edge = S.aligned_sue(pd.Series([100.0, 110.0], index=pd.to_datetime(["2020-12-31", "2022-02-04"])), 2, 2)                              # 35 days off
    far = S.aligned_sue(pd.Series([100.0, 110.0], index=pd.to_datetime(["2020-12-31", "2022-02-05"])), 2, 2)                               # 36 days off
    assert on["change"].iloc[1] == 10 and near["change"].iloc[1] == 10 and edge["change"].iloc[1] == 10 and np.isnan(far["change"].iloc[1])
    # rewriting the future changes no earlier value, including the NaN pattern
    y = x.copy()
    y.iloc[-1] = 1e6
    pd.testing.assert_frame_equal(S.aligned_sue(y, 8, 2).iloc[:-1], r.iloc[:-1])


def _cum_records(ticker="C", years=range(2014, 2021), growth=1.05, q4_filed="02-20", with_h1=True):
    recs = []
    for yr in years:
        g = growth ** (yr - years[0])
        cum = {"Q1": 100 * g, "H1": 190 * g, "Q3YTD": 300 * g, "FY": 420 * g}
        ends = {"Q1": "03-31", "H1": "06-30", "Q3YTD": "09-30", "FY": "12-31"}
        for k, v in cum.items():
            if k == "H1" and not with_h1:
                continue
            filed = f"{yr + 1}-{q4_filed}" if k == "FY" else f"{yr}-{int(ends[k][:2]) + 1:02d}-20"
            recs.append(rec(ticker, f"{yr}-{ends[k]}", "revenue", v, filed, fiscal_period=k))
            recs.append(rec(ticker, f"{yr}-{ends[k]}", "total_assets", 1000.0, filed, fiscal_period=k))
    return recs


def test_derived_standalone_quarters_q4_is_fy_minus_nine_months_with_public_availability_dates():
    b = StatementBook.from_records(_cum_records())
    q = S.quarterly_long(b, "2030-01-01")
    rev = q[q["metric_code"] == "revenue"].set_index("period_end")
    g = 1.05 ** 2                                                                                         # fiscal 2016
    assert rev.loc["2016-03-31", "value"] == pytest.approx(100 * g) and rev.loc["2016-06-30", "value"] == pytest.approx(90 * g)
    assert rev.loc["2016-09-30", "value"] == pytest.approx(110 * g) and rev.loc["2016-12-31", "value"] == pytest.approx((420 - 300) * g)   # Q4 = FY - nine months
    assert rev.loc["2016-12-31", "available_at"] == pd.Timestamp("2017-02-21") and rev.loc["2016-06-30", "available_at"] == pd.Timestamp("2016-07-21")
    # PIT: before the annual filing there is no Q4 and no Q4 surprise; after it there is
    before = S.quarterly_long(b, "2017-02-15")
    assert not ((before["metric_code"] == "revenue") & (before["period_end"] == "2016-12-31")).any()
    sp_b = S.surprise_panel(b, "2017-02-15", "revenue", "quarterly", window=8, min_obs=3)
    sp_a = S.surprise_panel(b, "2017-02-25", "revenue", "quarterly", window=8, min_obs=3)
    assert pd.Timestamp("2016-12-31") not in set(sp_b["period_end"]) and pd.Timestamp("2016-12-31") in set(sp_a["period_end"])
    # the Q4 SUE equals the hand definition: Q4 change vs the Q4 a year earlier against the previous changes, in date order (stand-alone quarters of steady 5% growth: tiny surprises)
    assert sp_a["surprise"].abs().max() < 6 and set(sp_a["period_end"].dt.month) == {3, 6, 9, 12}
    # a restated FY (vintage 1) changes Q4 only from its own date and never rewrites what the earlier day saw
    r = _cum_records() + [rec("C", "2016-12-31", "revenue", 440 * g, "2018-01-10", fiscal_period="FY", vintage=1)]
    bb = StatementBook.from_records(r)
    old = S.quarterly_long(bb, "2017-06-01").set_index(["metric_code", "period_end"]).loc[("revenue", pd.Timestamp("2016-12-31")), "value"]
    new = S.quarterly_long(bb, "2018-02-01").set_index(["metric_code", "period_end"]).loc[("revenue", pd.Timestamp("2016-12-31")), "value"]
    assert old == pytest.approx(120 * g) and new == pytest.approx(140 * g)
    # stored standalone quarters take precedence over derived ones and a half-year-only reporter yields no spurious Q1/Q3
    h = S.quarterly_long(StatementBook.from_records(_cum_records(with_h1=False)), "2030-01-01")
    assert not ((h["metric_code"] == "revenue") & (h["fiscal_period"] == "Q2")).any()


# ---------------------------------------------------------------------------------------------------------------------------------------- Benford labels
def test_benford_labels_use_the_mad_band_only_when_sampling_noise_allows_and_chi_square_otherwise():
    rng = np.random.default_rng(11)
    first = 0.0012
    for n in (300, 1000, 5000):
        labels = [E.benford(10 ** rng.uniform(0, 5, n), 2) for _ in range(40)]
        assert all(not x["nigrini_assessable"] for x in labels)
        assert sum(x["nigrini_band"].startswith("nonconformity") for x in labels) <= 1                         # only the 0.1 percent chi-square false alarms
    for n in (300, 1000):
        uni = E.benford(np.floor(rng.uniform(10, 100, n)) * 10.0 ** rng.integers(0, 4, n), 2)
        assert uni["nigrini_band"].startswith("nonconformity") and uni["p_value"] < 0.001                      # real nonconformity is still reported at small n, by the chi-square test
    big = E.benford(10 ** rng.uniform(0, 5, 250_000), 2)
    assert big["nigrini_assessable"] and big["nigrini_band"] == "close conformity" and big["nigrini_basis"] == "MAD band"
    # assessable from about 20000 numbers: E[MAD] <= first edge / 2
    exp = lambda n: float(np.mean(np.sqrt(2 * np.log10(1 + 1 / np.arange(10, 100)) * (1 - np.log10(1 + 1 / np.arange(10, 100))) / (math.pi * n))))
    lo, hi = 1000, 200_000
    while hi - lo > 100:                                                                                         # the n at which a conforming sample's expected MAD falls to half the first edge
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if exp(mid) > first / 2 else (lo, mid)
    assert 15_000 < hi < 20_000                                                                                  # "about 20,000 numbers" (17,500 by this formula)
    assert E.benford(10 ** rng.uniform(0, 5, int(hi * 1.05)), 2)["nigrini_assessable"] and not E.benford(10 ** rng.uniform(0, 5, int(hi * 0.95)), 2)["nigrini_assessable"]
    # E|obs - exp| of a conforming sample equals the stated expectation (Monte Carlo)
    n = 1000
    mads = [E.benford(10 ** rng.uniform(0, 5, n), 2)["mad"] for _ in range(300)]
    assert np.mean(mads) == pytest.approx(exp(n), rel=0.05)
    # a mildly non-conforming large sample is placed beyond 'close conformity' by the band
    x = np.concatenate([10 ** rng.uniform(0, 5, 90_000), np.full(10_000, 15.0)])
    mild = E.benford(x, 2)
    assert mild["nigrini_assessable"] and mild["nigrini_band"] in ("marginally acceptable conformity", "nonconformity")
    # one-digit tests never carry a Nigrini band
    assert "nigrini_band" not in E.benford(10 ** rng.uniform(0, 5, 500), 1)


# ---------------------------------------------------------------------------------------------------------------------------------------- customer momentum cache
def test_customer_momentum_equals_a_brute_force_signal_that_rebuilds_the_graph_on_every_date():
    rng = np.random.default_rng(5)
    dates = pd.date_range("2020-01-03", periods=60, freq="W-FRI")
    names = [f"S{i}" for i in range(6)] + [f"C{i}" for i in range(5)]
    R = pd.DataFrame(0.02 * rng.standard_normal((60, len(names))), index=dates, columns=names)
    edges = []
    for s in range(6):
        for c in rng.choice(5, size=2, replace=False):
            kf = dates[int(rng.integers(0, 25))]
            e = {"src": f"S{s}", "dst": f"C{c}", "relation": "supplies_to", "weight": float(rng.uniform(0.1, 0.4)), "valid_from": str(kf.date()), "known_from": str(kf.date())}
            if rng.random() < 0.5:
                e["valid_to"] = str((kf + pd.Timedelta(days=int(rng.integers(20, 250)))).date())
            edges.append(e)
            if rng.random() < 0.4:                                                                             # a later version of the same link (new weight, maybe ended earlier)
                kf2 = kf + pd.Timedelta(days=int(rng.integers(40, 200)))
                e2 = {**e, "weight": float(rng.uniform(0.1, 0.4)), "known_from": str(kf2.date()), "valid_from": str(kf2.date()), "version": 1}
                if rng.random() < 0.5:
                    e2["valid_to"] = str((kf2 + pd.Timedelta(days=int(rng.integers(10, 150)))).date())
                else:
                    e2.pop("valid_to", None)
                edges.append(e2)
    kg = G.KnowledgeGraph().add(edges)
    sig = G.customer_momentum(kg, R)
    ref = pd.DataFrame(np.nan, index=dates, columns=names)
    for d in dates:
        A = kg.adjacency(d)                                                                                  # the as-of graph rebuilt from scratch on every date
        for s in A.index:
            w = A.loc[s]
            w = w[w > 0]
            if len(w) and s in names:
                ref.loc[d, s] = float((w * R.loc[d, w.index]).sum() / w.sum())
    pd.testing.assert_frame_equal(sig, ref, check_exact=False, atol=1e-12, rtol=1e-10)
    assert sig.notna().sum().sum() > 100 and sig.isna().sum().sum() > 100                                      # non-vacuous: links begin and end


# ---------------------------------------------------------------------------------------------------------------------------------------- enterprise value, iXBRL sign, ledger guard
def _mbook(drop=()):
    vals = dict(operating_income=100.0, depreciation_amortization=20.0, net_income=60.0, shareholders_equity=400.0, revenue=600.0, shares_outstanding=50.0, total_debt=150.0, cash_and_equivalents=50.0, minority_interest=10.0)
    return StatementBook.from_records(filing("M", "2021-12-31", "2022-02-01", {k: v for k, v in vals.items() if k not in drop}))


def test_enterprise_value_is_refused_with_a_reason_when_debt_or_cash_is_missing_but_not_for_optional_lines():
    m = V.multiples_from_book(_mbook(), "2022-06-01", {"M": 20.0}).iloc[0]
    assert m["ev"] == pytest.approx(1000 + 150 - 50 + 10) and m["ev_ebitda"] == pytest.approx(1110 / 120) and m["ev_missing_reason"] is None
    for line in ("total_debt", "cash_and_equivalents"):
        r = V.multiples_from_book(_mbook(drop=(line,)), "2022-06-01", {"M": 20.0}).iloc[0]
        assert math.isnan(r["ev"]) and math.isnan(r["ev_ebitda"]) and math.isnan(r["ev_sales"]) and line in r["ev_missing_reason"]
        assert r["pe"] == pytest.approx(1000 / 60) and r["pb"] == pytest.approx(1000 / 400)                      # the equity multiples do not need debt
    r = V.multiples_from_book(_mbook(drop=("minority_interest",)), "2022-06-01", {"M": 20.0}).iloc[0]
    assert r["ev"] == pytest.approx(1100) and r["ev_missing_reason"] is None                                     # minority interest is optional (zero when absent)


def test_inline_xbrl_sign_comes_only_from_the_sign_attribute():
    n = __import__("src.fundamentals.importer.xbrl", fromlist=["_number"])._number
    assert n("(12)", 0, None, None) is None and n("(12)", 0, None, "ixt:num-dot-decimal") is None and n("12", 0, "-", None) == -12.0
    assert n("1,234.5", 3, None, "ixt:num-dot-decimal") == 1_234_500.0 and n("$1,000", 0, None, None) == 1000.0
    assert n("12", 0, None, None) == 12.0                                                                       # no sign attribute: positive


def test_the_ledger_guard_refuses_unlabelled_and_mislabelled_signals_but_a_false_declaration_passes(tmp_path):
    """HONEST FINDING: the source guard is declarative. A simulated signal that carries its provenance (attrs) is refused, an UNLABELLED one is refused, a declaration that contradicts the carried label is refused - but a signal whose
    attrs were stripped and which is then DECLARED source='platform' is accepted as prospective. There is no API or UI route to commit, so only library callers can do this."""
    from src.ml import registry as mlreg
    b = simulate_world(30, 8, 4, lag_jitter=60)
    ev = F.factor_events(b, ["gross_profitability"])
    P = F.factor_panel(ev, "gross_profitability", pd.date_range("2012-06-30", "2019-06-30", freq="ME"))
    assert P.attrs["source"] == "simulated" and ev.attrs["source"] == "simulated"
    d = P.index[30]
    kw = dict(model_created=d - pd.Timedelta(days=5), now=(d + pd.Timedelta(hours=20)).timestamp())
    reg = mlreg.Registry(tmp_path / "ml")
    with pytest.raises(F.FactorError, match="simulated"):
        F.commit_to_ledger(reg, "g", "1", d, P.loc[d], 1, **kw)
    with pytest.raises(F.FactorError, match="relabel"):
        F.commit_to_ledger(reg, "g", "1", d, P.loc[d], 1, source="platform", **kw)
    bare = pd.Series(P.loc[d].to_numpy(), index=P.columns)                                                      # provenance lost
    with pytest.raises(F.FactorError, match="source"):
        F.commit_to_ledger(reg, "g", "1", d, bare, 1, **kw)
    for src in ("user_file", "simulated", "unknown", "demo"):
        with pytest.raises(F.FactorError):
            F.commit_to_ledger(reg, "g", "1", d, bare, 1, source=src, **kw)
    out = F.commit_to_ledger(reg, "g", "1", d, bare, 1, source="platform", **kw)                                # the loophole: a false declaration
    assert out["classification"] == "prospective"
    # a book built from typed records or the simulated generator is never labelled committable
    assert simulate_world(5, 3, 0).source == "simulated" and StatementBook.from_records(filing("A", "2020-12-31", "2021-02-01", {"revenue": 1.0})).source == "user_file"
    assert StatementBook.from_sec_fixtures(("AAPL",)).source == "platform_historical"
    assert set(F.COMMITTABLE_SOURCES) == {"platform", "platform_historical"}


# ---------------------------------------------------------------------------------------------------------------------------------------- text diff
def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[-1]))
        prev = cur
    return prev[-1]


def _exact_share(a, b):
    d = ad = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            d += i2 - i1
        if tag in ("insert", "replace"):
            ad += j2 - j1
    return (d + ad) / (len(a) + len(b))


def test_sentence_aligned_change_share_equals_the_exact_word_diff_on_random_edited_texts_and_never_beats_the_lcs_bound():
    rng = np.random.default_rng(1)
    vocab = [f"w{i}".replace("0", "a").replace("1", "b").replace("2", "c").replace("3", "d").replace("4", "e").replace("5", "f").replace("6", "g").replace("7", "h").replace("8", "i").replace("9", "j") for i in range(400)]
    sent = lambda: " ".join(rng.choice(vocab, int(rng.integers(6, 20)))) + "."
    worst, n = 0.0, 0
    for _ in range(120):
        base = [sent() for _ in range(int(rng.integers(20, 100)))]
        new = list(base)
        for _ in range(int(rng.integers(1, 12))):
            kind, i = rng.choice(["word", "delete", "insert", "swap", "rewrite"]), int(rng.integers(0, len(new)))
            if kind == "word":
                w = new[i].rstrip(".").split()
                w[int(rng.integers(0, len(w)))] = str(rng.choice(vocab))
                new[i] = " ".join(w) + "."
            elif kind == "delete" and len(new) > 5:
                new.pop(i)
            elif kind == "insert":
                new.insert(i, sent())
            elif kind == "swap":
                j = int(rng.integers(0, len(new)))
                new[i], new[j] = new[j], new[i]
            else:
                new[i] = sent()
        a, b = T.words(" ".join(base)), T.words(" ".join(new))
        if len(a) > 1500 or len(b) > 1500:
            continue
        got = T.change_share_text(" ".join(base), " ".join(new))
        m = _lcs(a, b)
        lower = (len(a) - m + len(b) - m) / (len(a) + len(b))
        assert got["change_share"] >= lower - 1e-12 and not got["approximate"]
        worst = max(worst, abs(got["change_share"] - _exact_share(a, b)))
        assert T.compare(" ".join(base), " ".join(new))["change_share"] == got["change_share"]
        n += 1
    assert n > 50 and worst < 0.02                                                                              # equal to the exact word diff to within 2 points (measured: exactly equal on 66 such texts)


def test_the_approximate_path_is_flagged_never_below_the_lcs_bound_and_overstates_by_at_most_the_cut_misalignment():
    rng = np.random.default_rng(2)
    for n, ins in ((3000, 100), (6000, 200), (6000, 600)):
        base = list(rng.choice([f"u{i}x" for i in range(20000)], n))
        pos = int(rng.integers(0, n))
        new = base[:pos] + list(rng.choice([f"v{i}y" for i in range(2000)], ins)) + base[pos:]
        r = T.change_share_text(" ".join(base).replace("0", "a").replace("1", "b").replace("2", "c").replace("3", "d").replace("4", "e").replace("5", "f").replace("6", "g").replace("7", "h").replace("8", "i").replace("9", "j"),
                                " ".join(new).replace("0", "a").replace("1", "b").replace("2", "c").replace("3", "d").replace("4", "e").replace("5", "f").replace("6", "g").replace("7", "h").replace("8", "i").replace("9", "j"))
        true = ins / (len(base) + len(new))
        k = math.ceil(max(len(base), len(new)) / (T.MAX_EXACT_BLOCK * 0.66))
        assert r["approximate"] is True
        assert r["change_share"] >= true - 1e-12                                                                 # never below the true change of a pure insertion
        assert r["change_share"] - true <= 2 * (k - 1) * ins / (len(base) + len(new)) + 0.01, (n, ins, r["change_share"], true)      # the overstatement is bounded by the misalignment at the cuts
    exact = T.change_share(["a"] * 100, ["a"] * 90 + ["b"] * 10)
    assert exact["approximate"] is False
    assert T.change_share(list("abcdefghij" * 200), list("abcdefghij" * 200))["approximate"] is True              # a 2000-word block is above the exact limit: flagged even when identical


@pytest.mark.xfail(strict=True, reason="DEFECT (cost contract): the text routes estimate 0.07 s per 1000 words, but the word diff of HIGHLY REPETITIVE text (a table-like run of the same few tokens) is far slower inside the 1500-word blocks: "
                                      "14400 repeated words per side took 40 s against an estimate of 2.2 s (18x) and 'Alpha beta gamma.' x4800 vs 'Alpha beta delta.' x4800 took 22 s (10x), both within the 15000-word cap and the 6 s synchronous budget")
def test_the_text_cost_estimate_holds_for_highly_repetitive_text():
    app = make_app(__import__("pathlib").Path(__import__("tempfile").mkdtemp()))
    api = FA.FundLabApi(app)
    body = {"kind": "text_change", "old": "alpha beta " * 1800, "new": "alpha beta gamma " * 1200}                    # 3600 words per side
    api._validate("events", body)
    est = api._estimate("events", body)
    t = time.time()
    api._run_events(body)
    actual = time.time() - t
    assert actual <= 2 * max(est, 0.5), (est, actual)


# ---------------------------------------------------------------------------------------------------------------------------------------- sped-up code equals its definition
def test_factor_events_computed_only_for_arriving_companies_equals_the_every_company_every_day_definition():
    b = simulate_world(25, 7, 6, lag_jitter=90)
    names = ["gross_profitability", "roa", "f_score", "cash_accruals", "revenue_growth"]
    got = F.factor_events(b, names)
    fy = b.frame[b.frame["fiscal_period"] == "FY"]
    rows = []
    for d in sorted(fy["available_at"].unique()):
        p = b.pairs(pd.Timestamp(d), "FY")                                                                      # the definition: every company, every distinct filing day
        p = p[p["available_at"] == pd.Timestamp(d)]
        for n in names:
            with np.errstate(all="ignore"):
                v = pd.Series(F.FACTORS[n][1](p), index=p.index).replace([np.inf, -np.inf], np.nan)
            rows.append(pd.DataFrame({"ticker": p["ticker"], "period_end": p["period_end"], "available_at": p["available_at"], "factor": n, "value": v}))
    ref = pd.concat(rows, ignore_index=True).dropna(subset=["value"])
    key = ["factor", "ticker", "period_end"]
    pd.testing.assert_frame_equal(got.sort_values(key).reset_index(drop=True), ref.sort_values(key).reset_index(drop=True), check_exact=False, atol=1e-12)
    assert got["available_at"].nunique() > 30                                                                   # staggered filing days: non-vacuous


def test_vectorised_book_confidence_equals_the_scalar_score_with_two_providers_scanner_values_and_failed_identities():
    rng = np.random.default_rng(8)
    recs = []
    for i in range(12):
        v = balanced_year(scale=float(rng.uniform(500, 3000)))
        if i % 3 == 0:
            v["total_assets"] *= 1.5                                                                             # a broken balance sheet: failed identities
        for k, (m, x) in enumerate(v.items()):
            recs.append(rec(f"F{i}", "2020-12-31", m, x, "2021-02-15", confidence=float(rng.uniform(0.3, 0.99)) if k % 2 == 0 else None, provider="p1",
                            **({"extraction_method": ["xbrl", "pdf_ocr", "html_table"][k % 3]} if k % 4 == 0 else {})))
            if k % 5 == 0:
                recs.append(rec(f"F{i}", "2020-12-31", m, x * (1.0 + (0.0 if k % 10 == 0 else 0.2)), "2021-02-16", provider="p2"))                       # a second source: agrees (k%10==0) or disagrees
    book = StatementBook.from_records(recs)
    v = idn.book_confidence(book, "2022-01-01")
    chk = idn.validate(book, "2022-01-01")
    st = {}
    for c in chk["checks"]:
        if c["status"] in ("pass", "fail"):
            for m in idn.INPUTS[c["check"]]:
                st.setdefault((c["ticker"], c["period_end"], m), []).append(c["status"])
    f = book.as_of("2022-01-01", ["FY"])
    allrows = book.frame[book.frame["fiscal_period"] == "FY"]
    idx = v.set_index(["ticker", "period_end", "metric"])
    seen = {"agree": 0, "disagree": 0, "fail": 0}
    for r in f.itertuples():
        grp = allrows[(allrows.ticker == r.ticker) & (allrows.period_end == r.period_end) & (allrows.metric_code == r.metric_code)]
        second = "none"
        if grp["provider"].nunique() > 1:
            second = "agree" if (grp["value"].max() - grp["value"].min()) / max(grp["value"].abs().max(), 1e-12) <= 0.005 else "disagree"
        method = r.extraction_method if r.extraction_method in idn.METHOD_PRIOR else ("provider" if r.provider in ("sec_edgar", "openfilings") else "unknown")
        s = st.get((r.ticker, str(r.period_end.date()), r.metric_code), [])
        ref = idn.confidence(method, None if pd.isna(r.confidence) else float(r.confidence), s.count("pass"), s.count("fail"), second)["score"]
        row = idx.loc[(r.ticker, str(r.period_end.date()), r.metric_code)]
        assert row["score"] == pytest.approx(ref, abs=1e-12) and row["second_source"] == second
        seen[second] = seen.get(second, 0) + 1
        seen["fail"] += s.count("fail") > 0
    assert seen["agree"] > 3 and seen["disagree"] > 3 and seen["fail"] > 3


def test_quarters_to_year_is_computed_only_for_companies_that_hold_quarters_and_equals_the_definition():
    r = []
    for q, (end, filed, v) in enumerate([("2020-03-31", "2020-05-01", 10), ("2020-06-30", "2020-08-01", 12), ("2020-09-30", "2020-11-01", 14), ("2020-12-31", "2021-02-10", 15)], 1):
        r.append(rec("Q", end, "revenue", v, filed, fiscal_period=f"Q{q}"))
    r.append(rec("Q", "2020-12-31", "revenue", 50.0, "2021-02-10", fiscal_period="FY"))                          # 10+12+14+15 = 51: residual -1
    r += filing("NOQ", "2020-12-31", "2021-02-10", {"revenue": 99.0, "net_income": 9.0})                           # annual only: nothing to close
    chk = [c for c in idn.validate(StatementBook.from_records(r), "2021-06-01")["checks"] if c["check"] == "quarters_to_year"]
    assert len(chk) == 1 and chk[0]["ticker"] == "Q" and chk[0]["residual"] == pytest.approx(1.0) and chk[0]["status"] == "fail" and chk[0]["relative"] == pytest.approx(1 / 50)        # 51 against 50, tolerance 1 percent
    assert not [c for c in idn.validate(StatementBook.from_records(r[5:]), "2021-06-01")["checks"] if c["check"] == "quarters_to_year"]


# ---------------------------------------------------------------------------------------------------------------------------------------- half-life: transformed fit and its reliable flag
@pytest.fixture(scope="module")
def decay_world():
    b = simulate_world(60, 10, 21, lag_jitter=75)
    return F.factor_events(b, ["gross_profitability"]), pd.date_range("2011-01-31", "2022-12-31", freq="ME")


def test_the_rank_to_correlation_map_is_exact_for_a_bivariate_normal_and_the_transformed_curve_is_exactly_exponential():
    rng = np.random.default_rng(0)
    for r in (0.2, 0.5, 0.8):                                                                                   # independent Monte Carlo of the map r = 2 sin(pi rho_s / 6)
        x = rng.standard_normal(400_000)
        y = r * x + math.sqrt(1 - r * r) * rng.standard_normal(400_000)
        rho_s = stats.spearmanr(x, y).statistic
        assert 2 * math.sin(math.pi * rho_s / 6) == pytest.approx(r, abs=0.004)
    for gamma_over_sigma in (0.06, 0.2, 1.0, 3.0):                                                              # analytic recovery of the planted half-life at every signal-to-noise
        for rho in (0.5, 0.7, 0.85):
            ks = np.array([1, 2, 3, 4, 6, 9])
            g = gamma_over_sigma * rho ** (ks - 1)
            rp = g / np.sqrt(1 + g ** 2)
            rs = 6 / math.pi * np.arcsin(rp / 2)
            fit = F.fit_exponential_signal_to_noise(pd.DataFrame({"ic": rs, "se": 0.01, "t": rs / 0.01}, index=ks))
            assert fit["half_life"] == pytest.approx(math.log(2) / -math.log(rho), rel=1e-4)


def test_half_life_re_measured_on_planted_worlds_across_signal_to_noise(decay_world):
    ev, dates = decay_world
    out = []
    for ratio in (0.06, 0.2, 1.0):
        for rho in (0.5, 0.7, 0.85):
            for s in range(4):
                R = F.planted_event_returns(ev, "gross_profitability", dates, min(ratio * 0.05, 1.0), rho, 0.05, 100 + s)
                f = F.announcement_decay(ev, "gross_profitability", R)["fit"]
                true = math.log(2) / -math.log(rho)
                out.append((ratio, rho, bool(f["reliable"]), f["half_life"] / true - 1 if np.isfinite(f["half_life"]) else np.nan))
    df = pd.DataFrame(out, columns=["ratio", "rho", "reliable", "err"])
    hi = df[df.ratio == 1.0]
    assert hi["reliable"].mean() >= 0.8 and hi["err"].abs().max() < 0.25 and abs(hi["err"].mean()) < 0.06       # was +27 to +54 percent before the transform
    assert not df[df.ratio == 0.06]["reliable"].any()                                                           # unreliable where it should be: gamma/sigma 0.06
    rel = df[df.reliable]
    assert (rel["err"].abs() <= 0.30).mean() >= 0.85                                                            # precision of the flag at 30 percent: 93 percent in the larger measurement (50 of 54)


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, the 'reliable' flag is not a guarantee): at gamma/sigma 0.2, rho 0.85 (planted half-life 4.27 months), world seed 21, return seed 105, the fit is flagged reliable with six significant "
                                      "lags yet returns a half-life of 33 months (+673 percent), far beyond the 9-month horizon of the data; a reliable estimate should not extrapolate beyond the largest lag")
def test_a_reliable_half_life_is_not_an_extrapolation_beyond_the_horizon(decay_world):
    ev, dates = decay_world
    R = F.planted_event_returns(ev, "gross_profitability", dates, 0.2 * 0.05, 0.85, 0.05, 105)
    f = F.announcement_decay(ev, "gross_profitability", R)["fit"]
    assert not f["reliable"] or f["half_life"] <= 9.0 * 1.5


# ---------------------------------------------------------------------------------------------------------------------------------------- cost contract
@pytest.fixture(scope="module")
def api_app(tmp_path_factory):
    return make_app(tmp_path_factory.mktemp("vfl_r2_api"))


def _measure(api, path, body):
    api._validate(path, body)
    est = api._estimate(path, body)
    t = time.time()
    getattr(api, "_run_" + path)(body)
    actual = time.time() - t
    api._cache.pop(id(body), None)
    return est, actual


def test_every_route_estimate_is_not_below_the_measured_time_and_not_wildly_pessimistic_at_the_caps(api_app):
    api = FA.FundLabApi(api_app)
    cap = {"n_firms": FA.CAPS["n_firms"], "n_years": FA.CAPS["n_years"], "seed": 1}
    mid = {"n_firms": 60, "n_years": 10, "seed": 1}
    cases = [("infra", {"kind": "identities", **cap}), ("infra", {"kind": "confidence", **cap}), ("infra", {"kind": "summary", **cap}), ("infra", {"kind": "provenance", "ticker": "S000", **cap}),
             ("infra", {"kind": "fiscal", "op": "quarters", "ticker": "S000", "metric": "revenue", **cap}), ("earnings", {"kind": "benford", **cap}), ("earnings", {"kind": "anomalies", **cap}),
             ("earnings", {"kind": "beneish", "manipulators": 20, **cap}), ("earnings", {"kind": "accruals", "method": "modified_jones", **cap}), ("earnings", {"kind": "quality", **cap}),
             ("earnings", {"kind": "dechow_dichev", "ticker": "S000", **cap}), ("signals", {"kind": "surprise", **cap}), ("signals", {"kind": "financing", **cap}), ("signals", {"kind": "momentum", **cap}),
             ("valuation", {"kind": "economic_profit", **cap}), ("factors", {"kind": "evaluate", **mid}), ("factors", {"kind": "decay", **mid}), ("factors", {"kind": "orthogonalise", **mid}),
             ("factors", {"kind": "capacity", **mid}), ("factors", {"kind": "handoff", **mid}), ("events", {"kind": "event_study", "n_firms": 600, "n_days": 3000}),
             ("events", {"kind": "graph", "n_suppliers": 150, "n_customers": 60, "lookback": 12}), ("signals", {"kind": "nowcast", "n_quarters": 400, "min_train": 8})]
    rng = np.random.default_rng(0)
    names = [f"w{i}".translate(str.maketrans("0123456789", "abcdefghij")) for i in range(5000)]
    words = " ".join(rng.choice(names, 14000))
    cases.append(("events", {"kind": "text_change", "old": words, "new": words.replace("a", "b", 2000)}))
    bad = []
    for path, body in cases:
        est, actual = _measure(api, path, body)
        if actual > 2 * max(est, 0.5) or (est > 4 * max(actual, 0.5) and body.get("kind") != "text_change"):         # text: a deliberately conservative estimate (2.1 s against 0.06 s on ordinary prose, still inside the budget)
            bad.append((path, body.get("kind"), round(est, 2), round(actual, 2)))
    assert not bad, bad


def test_typed_records_with_staggered_filing_days_are_estimated_from_the_book_and_run_as_jobs_above_the_budget(api_app, monkeypatch):
    api = FA.FundLabApi(api_app)
    f = simulate_world(30, 8, 3, lag_jitter=90).frame
    recs = [{"ticker": r.ticker, "period_end": str(r.period_end.date()), "metric": r.metric_code, "value": r.value, "available_at": str(r.available_at.date())} for r in f.itertuples()]
    body = {"kind": "evaluate", "source": "user", "records": recs, "gamma": 0.01}
    est, actual = _measure(api, "factors", body)
    assert est > FA.SYNC_SECONDS and actual <= 2 * est and est <= 4 * actual                                     # measured 8.2 s against an estimate of 17.8 s: a job, and an honest one
    started = []
    monkeypatch.setattr(api_app, "submit_task", lambda title, fn: started.append(title) or {"job": "stub"})
    r = post(api_app, "/api/fundlab/factors", **{"kind": "evaluate", "source": "user", "records": recs, "gamma": 0.01})
    assert r == {"job": "stub"} and len(started) == 1 and "~" in started[0]


def test_requests_above_the_job_limit_are_refused_and_requests_between_the_budgets_become_jobs(api_app, monkeypatch):
    started = []
    monkeypatch.setattr(api_app, "submit_task", lambda title, fn: started.append(title) or {"job": "stub"})
    body = {"kind": "evaluate", "n_firms": 60, "n_years": 10, "seed": 1}
    monkeypatch.setattr(FA, "SYNC_SECONDS", 0.5)
    assert post(api_app, "/api/fundlab/factors", **body) == {"job": "stub"}
    monkeypatch.setattr(FA, "JOB_SECONDS", 1.0)
    with pytest.raises(ApiError, match="would take about"):
        post(api_app, "/api/fundlab/factors", **body)
    assert len(started) == 1
    monkeypatch.setattr(FA, "SYNC_SECONDS", 6.0)
    monkeypatch.setattr(FA, "JOB_SECONDS", 240.0)
    r = post(api_app, "/api/fundlab/infra", kind="summary", n_firms=10, n_years=3, seed=1)
    assert r["source"] == "simulated" and len(started) == 1                                                       # a cheap request is answered inline


@pytest.mark.xfail(strict=True, reason="DEFECT (minor, overestimate): the book-conversion estimate (0.67 s per 1000 records) is 12x the measured time (16320 records and 5000 rates: estimate 10.9 s, measured 0.89 s), so a request that runs "
                                      "in under a second is submitted as a job; the estimator should be within 4x")
def test_the_currency_conversion_estimate_is_not_wildly_pessimistic(api_app):
    api = FA.FundLabApi(api_app)
    f3 = simulate_world(60, 8, 5).frame.head(16000)
    brec = [{"ticker": r.ticker, "period_end": str(r.period_end.date()), "metric": r.metric_code, "value": r.value, "filed": str(r.available_at.date()), "currency": "EUR"} for r in f3.itertuples()]
    rates = [{"date": f"2020-{1 + (i // 28) % 12:02d}-{1 + i % 28:02d}", "currency": "EUR", "per_usd": 0.9 + 0.0001 * (i % 100)} for i in range(5000)]
    est, actual = _measure(api, "adjust", {"kind": "currency", "op": "convert", "rates": rates, "book_records": brec})
    assert est <= 4 * max(actual, 0.5), (est, actual)


@pytest.mark.xfail(strict=True, reason="DEFECT (minor): choice settings that are LISTS (factors names, decay horizons, orthogonalisation order) and the contents of typed payloads (nowcast y, estimates, peers, segments, edges, rates) are still validated "
                                      "only inside the run: with the synchronous budget at zero every one of them is accepted at submission as a job and would fail later (the scalar numeric and choice settings are validated at submission)")
def test_list_valued_choice_settings_are_validated_at_submission(api_app, monkeypatch):
    monkeypatch.setattr(FA, "SYNC_SECONDS", 0.0)
    monkeypatch.setattr(api_app, "submit_task", lambda title, fn: {"job": "stub"})
    S2 = {"n_firms": 20, "n_years": 6, "seed": 1}
    for body in ({"kind": "evaluate", "factors": ["not_a_factor"], **S2}, {"kind": "decay", "horizons": [1, 2, "x"], **S2}, {"kind": "orthogonalise", "order": 5, **S2}):
        with pytest.raises(ApiError):
            post(api_app, "/api/fundlab/factors", **body)


def test_choice_settings_are_refused_at_submission_even_when_the_request_would_be_a_job(api_app, monkeypatch):
    monkeypatch.setattr(FA, "SYNC_SECONDS", 0.0)
    started = []
    monkeypatch.setattr(api_app, "submit_task", lambda title, fn: started.append(title) or {"job": "stub"})
    S2 = {"n_firms": 20, "n_years": 6, "seed": 1}
    checked = 0
    for path, choices in FA.FundLabApi.CHOICES.items():
        base = {"infra": {"kind": "summary"}, "earnings": {"kind": "beneish"}, "signals": {"kind": "surprise"}, "factors": {"kind": "evaluate"}, "valuation": {"kind": "economic_profit"}, "events": {"kind": "event_study", "n_firms": 30, "n_days": 500}, "adjust": {"kind": "standards"}}[path]
        for key in choices:
            for bad in (True, 5, None, [], {}, "zzz"):
                with pytest.raises(ApiError):
                    post(api_app, "/api/fundlab/" + path, **{**base, **({} if path in ("events", "adjust") else S2), key: bad})
                checked += 1
    for path, kinds in FA.FundLabApi.KINDS.items():
        for bad in (True, 5, None, "zzz"):
            with pytest.raises(ApiError):
                post(api_app, "/api/fundlab/" + path, kind=bad)
            checked += 1
    assert checked > 120 and not started


def test_the_word_cap_includes_previous_and_is_applied_before_any_work(api_app, monkeypatch):
    called = []
    monkeypatch.setattr(T, "compare", lambda *a, **k: called.append(1) or {})
    monkeypatch.setattr(T, "mdna_analysis", lambda *a, **k: called.append(1) or {})
    ok = "alpha beta gamma delta " * 3000                                                                          # 12000 words
    over = "alpha beta gamma delta " * 3751                                                                        # 15004 words
    for body in ({"kind": "text_change", "old": over, "new": "x"}, {"kind": "text_change", "old": "x", "new": over}, {"kind": "mdna", "text": ok, "previous": over}, {"kind": "mdna", "text": over},
                 {"kind": "mdna", "text": ok, "previous": 5}):
        t = time.time()
        with pytest.raises(ApiError):
            post(api_app, "/api/fundlab/events", **body)
        assert time.time() - t < 2.0
    assert not called
    assert T.count_words(over) == 15004 and T.count_words(ok) == 12000 and FA.WORD_CAP == 15000 == FA.CAPS["text_words"]
