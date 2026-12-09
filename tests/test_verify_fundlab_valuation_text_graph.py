"""Independent verification of 15.2 valuation (economic profit, ROIC vs WACC, peers, reverse DCF, SOTP, segment value), text analysis, knowledge graph and supplier-customer momentum, and the hand-off to the
Alpha Lab, ML, portfolio construction and the prospective ledger."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fundamentals.lab import factorlab as F
from src.fundamentals.lab import graph as G
from src.fundamentals.lab import textlab as T
from src.fundamentals.lab import valuation as V
from src.fundamentals.lab.book import StatementBook, simulate_world
from tests.fundlab_verify_util import balanced_year, filing, rec

ROOT = Path(__file__).parents[1]


# ---------------------------------------------------------------------------------------------------------------------------------------- reverse DCF and value drivers
def _dcf_loop(f0, g, r, n, gt):
    pv, cash = 0.0, f0
    for t in range(1, n + 1):
        cash *= 1 + g
        pv += cash / (1 + r) ** t
    tv = cash * (1 + gt) / (r - gt) / (1 + r) ** n
    return pv + tv


def test_reverse_dcf_round_trips_against_an_explicit_loop_and_the_gordon_limit():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(150):
        g, r, n, gt, f0 = rng.uniform(-0.05, 0.25), rng.uniform(0.05, 0.16), int(rng.integers(1, 40)), rng.uniform(-0.01, 0.04), rng.uniform(5, 500)
        ev = _dcf_loop(f0, g, r, n, gt)
        assert V.dcf_value(f0, g, r, n, gt) == pytest.approx(ev, rel=1e-12)
        out = V.reverse_dcf(ev, f0, r, n, gt)
        worst = max(worst, abs(out["implied_growth"] - g))
        assert _dcf_loop(f0, out["implied_growth"], r, n, gt) == pytest.approx(ev, rel=1e-9)
    assert worst < 1e-8
    # Gordon: when stage-one growth equals the terminal growth the value is f0 (1+g)/(r-g) whatever the horizon
    for n in (1, 5, 30):
        ev = 100 * 1.03 / (0.09 - 0.03)
        assert V.reverse_dcf(ev, 100.0, 0.09, n, 0.03)["implied_growth"] == pytest.approx(0.03, abs=1e-10)
    o = V.reverse_dcf(2000.0, 100.0, 0.09, 10, 0.02)
    assert o["gordon_growth_equivalent"] == pytest.approx((2000 * 0.09 - 100) / (2000 + 100))
    # the implied growth moves monotonically with the price and with the discount rate
    gs = [V.reverse_dcf(ev, 100.0, 0.09, 10, 0.02)["implied_growth"] for ev in (1500, 2000, 2500)]
    assert gs[0] < gs[1] < gs[2]
    assert V.reverse_dcf(2000.0, 100.0, 0.11, 10, 0.02)["implied_growth"] > o["implied_growth"]
    with pytest.raises(V.ValuationError):
        V.reverse_dcf(1e9, 1.0, 0.09, 10, 0.02)                                                  # no stage-one growth in the bracket can justify this
    with pytest.raises(V.ValuationError):
        V.reverse_dcf(1000.0, 100.0, 0.02, 10, 0.02)                                              # r must exceed the terminal growth
    for bad in (dict(n=True), dict(n=0), dict(fcf0=-1.0), dict(enterprise_value=float("nan"))):
        kw = dict(enterprise_value=2000.0, fcf0=100.0, r=0.09, n=10, g_terminal=0.02) | bad
        with pytest.raises(V.ValuationError):
            V.reverse_dcf(kw.pop("enterprise_value"), kw.pop("fcf0"), kw["r"], kw["n"], kw["g_terminal"])


def test_value_driver_formula_equals_an_explicit_sum_and_its_limiting_cases():
    for g, ronic, w in [(0.03, 0.12, 0.08), (0.05, 0.25, 0.09), (-0.02, 0.10, 0.07), (0.0, 0.2, 0.1)]:
        N = 100.0
        explicit = sum(N * (1 + g) ** t * (1 - g / ronic) / (1 + w) ** (t + 1) for t in range(4000))
        assert V.value_driver(N, g, ronic, w) == pytest.approx(explicit, rel=1e-9)
    assert V.value_driver(100.0, 0.04, 0.08, 0.08) == pytest.approx(100 / 0.08)                  # RONIC = WACC: growth adds no value
    assert V.value_driver(100.0, 0.04, 0.20, 0.08) > 100 / 0.08 > V.value_driver(100.0, 0.04, 0.05, 0.08)
    with pytest.raises(V.ValuationError):
        V.value_driver(100.0, 0.09, 0.1, 0.08)
    seg = V.segment_valuation([{"name": "A", "nopat1": 60, "growth": 0.03, "ronic": 0.12, "wacc": 0.08}, {"name": "B", "nopat1": 40, "growth": 0.05, "ronic": 0.2, "wacc": 0.10}], net_debt=300, minority=20, shares=50)
    va, vb = V.value_driver(60, 0.03, 0.12, 0.08), V.value_driver(40, 0.05, 0.2, 0.10)
    assert seg["enterprise_value"] == pytest.approx(va + vb) and seg["equity_value"] == pytest.approx(va + vb - 320) and seg["per_share"] == pytest.approx((va + vb - 320) / 50)
    assert [s["share"] for s in seg["segments"]] == pytest.approx([va / (va + vb), vb / (va + vb)])
    one = V.segment_valuation([{"name": "A", "nopat1": 60, "growth": 0.03, "ronic": 0.12, "wacc": 0.08}], consolidated={"nopat1": 60, "growth": 0.03, "ronic": 0.12, "wacc": 0.08})
    assert one["aggregation_gap"] == pytest.approx(0, abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------------------------------- economic profit, WACC
def test_wacc_and_economic_profit_hand_values_on_a_simulated_world():
    w = V.wacc(equity_value=700, debt_value=300, tax_rate=0.25, cost_of_debt=0.06, risk_free=0.03, beta=1.1, equity_risk_premium=0.055)
    ke = 0.03 + 1.1 * 0.055
    assert w["wacc"] == pytest.approx(0.7 * ke + 0.3 * 0.06 * 0.75) and w["cost_of_equity"] == pytest.approx(ke)
    b = simulate_world(10, 4, 3)
    ep = V.economic_profit(b, "2040-01-01", 0.08, "effective").set_index(["ticker", "period_end"])
    f = b.frame
    tk, end, prev = "S002", pd.Timestamp("2012-12-31"), pd.Timestamp("2011-12-31")
    get = lambda c, e: float(f[(f.ticker == tk) & (f.metric_code == c) & (f.period_end == e)]["value"].iloc[0])
    t_eff = min(max(get("income_tax", end) / get("income_before_tax", end), 0), 0.5)
    nopat = get("operating_income", end) * (1 - t_eff)
    ic0 = get("shareholders_equity", prev) + get("total_debt", prev) - get("cash_and_equivalents", prev)                          # no minority / preferred lines in this world
    row = ep.loc[(tk, end)]
    assert row["nopat"] == pytest.approx(nopat) and row["invested_capital_begin"] == pytest.approx(ic0)
    assert row["economic_profit"] == pytest.approx(nopat - 0.08 * ic0) and row["roic"] == pytest.approx(nopat / ic0) and row["economic_profit"] == pytest.approx((nopat / ic0 - 0.08) * ic0)
    assert bool(row["creates_value"]) == (nopat / ic0 > 0.08) and ep["identity_residual"].abs().max() < 1e-4
    flat = V.economic_profit(b, "2040-01-01", 0.08, 0.30)
    assert (flat["tax_rate_used"] == 0.30).all()
    with pytest.raises(V.ValuationError):
        V.economic_profit(b, "2040-01-01", 0.08, "statutory")


# ---------------------------------------------------------------------------------------------------------------------------------------- peers, SOTP, multiples
def test_peer_statistics_and_the_leave_one_out_regression_equal_independent_computation():
    rng = np.random.default_rng(5)
    n = 14
    growth, margin = rng.uniform(0, 0.2, n), rng.uniform(0.05, 0.3, n)
    mult = np.exp(1.5 + 3.0 * growth + 2.0 * margin + 0.1 * rng.standard_normal(n))
    peers = [{"ticker": f"P{i}", "multiple": float(mult[i]), "growth": float(growth[i]), "margin": float(margin[i])} for i in range(n)] + [{"ticker": "NEG", "multiple": -3.0}]
    tgt = {"metric": 50.0, "multiple": float(np.median(mult)), "growth": 0.10, "margin": 0.2}
    out = V.peer_relative(peers, tgt, "ev_ebitda", trim=0.1)
    assert out["n_peers"] == n and out["excluded_non_positive"] == 1
    assert out["median"] == pytest.approx(np.median(mult)) and out["trimmed_mean"] == pytest.approx(np.sort(mult)[1:-1].mean())
    assert out["value_at_median"] == pytest.approx(50 * np.median(mult))
    X = np.column_stack([np.ones(n), growth, margin])
    y = np.log(mult)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    loo = np.array([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0] for i in range(n)])
    r = out["regression"]
    assert [r["intercept"], r["growth"], r["margin"]] == pytest.approx(list(beta)) and r["loo_rmse_log"] == pytest.approx(np.sqrt(((y - loo) ** 2).mean()))
    assert r["predicted_multiple"] == pytest.approx(math.exp(beta @ [1, 0.10, 0.2])) and r["loo_improves_on_median"]                      # the planted regression structure beats the median model
    assert out["target_percentile"] == pytest.approx((mult < np.median(mult)).mean() + 0.5 * (mult == np.median(mult)).mean())
    with pytest.raises(V.ValuationError):
        V.peer_relative(peers[:2], tgt)


def test_sum_of_the_parts_by_hand_and_the_conglomerate_discount():
    segs = [{"name": "A", "metric": 100.0, "low": 6, "mid": 8, "high": 10}, {"name": "B", "metric": 50.0, "low": 10, "mid": 12, "high": 14}]
    r = V.sotp(segs, net_debt=300, minority=20, shares=40, corporate_cost=10, corporate_multiple=7, market_ev=1000)
    assert r["ev_mid"] == pytest.approx(100 * 8 + 50 * 12 - 70) and r["ev_low"] == pytest.approx(100 * 6 + 50 * 10 - 70 * 1.1) and r["ev_high"] == pytest.approx(100 * 10 + 50 * 14 - 70 * 0.9)
    assert r["equity_mid"] == pytest.approx(r["ev_mid"] - 320) and r["per_share_mid"] == pytest.approx((r["ev_mid"] - 320) / 40)
    assert r["conglomerate_discount_mid"] == pytest.approx(1 - 1000 / r["ev_mid"])
    d = V.sotp(segs, net_debt=0)                                                              # default corporate multiple = metric-weighted mid multiple
    assert d["corporate_multiple"] == pytest.approx((100 * 8 + 50 * 12) / 150)
    with pytest.raises(V.ValuationError):
        V.sotp([{"name": "A", "metric": 1, "low": 9, "mid": 8, "high": 10}], 0)


def test_market_multiples_from_the_book_and_prices_by_hand():
    v = balanced_year()
    b = StatementBook.from_records(filing("A", "2020-12-31", "2021-02-20", v))
    m = V.multiples_from_book(b, "2021-06-01", {"A": 20.0}).iloc[0]
    mc = 20.0 * v["shares_outstanding"]
    ev = mc + v["total_debt"] - v["cash_and_equivalents"]
    ebitda = v["operating_income"] + v["depreciation_amortization"]
    assert m["market_cap"] == pytest.approx(mc) and m["ev"] == pytest.approx(ev) and m["ev_ebitda"] == pytest.approx(ev / ebitda) and m["pe"] == pytest.approx(mc / v["net_income"]) and m["pb"] == pytest.approx(mc / v["shareholders_equity"])
    neg = StatementBook.from_records(filing("B", "2020-12-31", "2021-02-20", balanced_year(net_income=-5.0, operating_income=-9.0, depreciation_amortization=1.0)))
    assert V.multiples_from_book(neg, "2021-06-01", {"B": 10.0}).iloc[0][["pe", "ev_ebitda"]].isna().all()                                 # never a negative multiple


@pytest.mark.xfail(strict=True, reason="DEFECT (minor): a company whose total debt (or cash) is MISSING from the book gets an enterprise value computed as if the line were zero, silently, and a normal-looking EV multiple; "
                                      "the module's own rule is that nothing is filled")
def test_a_missing_debt_line_must_not_produce_an_enterprise_value_multiple():
    v = {k: x for k, x in balanced_year().items() if k != "total_debt"}
    b = StatementBook.from_records(filing("A", "2020-12-31", "2021-02-20", v))
    m = V.multiples_from_book(b, "2021-06-01", {"A": 20.0})
    assert m.empty or math.isnan(float(m.iloc[0]["ev_ebitda"]))


# ---------------------------------------------------------------------------------------------------------------------------------------- text
def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[-1]))
        prev = cur
    return prev[-1]


def test_cosine_jaccard_and_change_share_on_hand_texts():
    a = "the company expects revenue growth in the next year".split()
    b = "the company expects revenue decline in the coming year and beyond".split()
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    cos = sum(ca[k] * cb[k] for k in ca) / math.sqrt(sum(v * v for v in ca.values()) * sum(v * v for v in cb.values()))
    assert T.cosine(a, b) == pytest.approx(cos) and T.jaccard(a, b) == pytest.approx(len(set(a) & set(b)) / len(set(a) | set(b)))
    m = _lcs(a, b)
    cs = T.change_share(a, b)
    assert cs["change_share"] == pytest.approx((len(a) - m + len(b) - m) / (len(a) + len(b))) and cs["words_old"] == len(a) and cs["words_new"] == len(b)
    assert T.change_share(a, a)["change_share"] == 0 and T.change_share(a, ["zz"] * 5)["change_share"] == 1.0 and T.cosine(a, a) == pytest.approx(1.0)


def test_change_share_is_never_below_the_lcs_based_share_and_close_to_it_on_real_fomc_statements():
    fs = T.load_fomc(ROOT / "data" / "raw" / "text" / "fomc")
    assert len(fs) == 171 and fs[0]["date"] < fs[-1]["date"]
    gaps = []
    for i in range(0, 60, 3):
        a, b = T.words(fs[i]["text"]), T.words(fs[i + 1]["text"])
        cs = T.change_share(a, b)["change_share"]
        m = _lcs(a, b)
        lcs_share = (len(a) - m + len(b) - m) / (len(a) + len(b))
        assert cs >= lcs_share - 1e-12                                                          # block matching cannot beat the longest common subsequence
        gaps.append(cs - lcs_share)
    assert np.median(gaps) < 0.05 and max(gaps) < 0.25


def test_mdna_extraction_skips_the_table_of_contents_and_tone_and_fog_equal_hand_counts():
    toc = "PART II\nItem 7. Management's Discussion and Analysis ..... 31\nItem 7A. Quantitative disclosures ..... 40\nItem 8. Financial Statements ..... 41\n"
    body_words = ("Revenue growth was strong and profits improved. We may face adverse litigation risk. Costs could increase and uncertain demand might hurt results. " * 6)
    doc = toc + "\nItem 7. Management's Discussion and Analysis\n" + body_words + "\nItem 7A. Quantitative and Qualitative Disclosures\nmarket risk text here and more words to fill the section nicely enough\nItem 8. Financial Statements\nrest"
    m = T.extract_mdna(doc)
    assert m["found"] and m["method"] == "item 7" and "Revenue growth was strong" in m["text"] and "market risk text" not in m["text"]
    txt = "Revenue improved with strong growth. Losses declined but litigation is possible and results may be uncertain. " * 5
    t = T.tone(txt)
    ws = T.words(txt)
    lex = T.DEMO_LEXICON
    per = lambda cat: 1000 * sum(w in lex[cat] for w in ws) / len(ws)
    assert t["positive_per_1000"] == pytest.approx(per("positive")) and t["negative_per_1000"] == pytest.approx(per("negative")) and t["uncertainty_per_1000"] == pytest.approx(per("uncertainty"))
    assert t["lexicon_is_demo"] is True and t["lexicon"].startswith("DEMO LEXICON") and "NOT Loughran-McDonald" in t["lexicon"]
    # a supplied lexicon replaces the demo one and is not flagged demo
    mine = T.tone(txt, {"positive": ["improved"], "negative": ["losses"], "uncertainty": [], "name": "mine"})
    assert mine["lexicon_is_demo"] is False and mine["positive_per_1000"] == pytest.approx(1000 * 5 / len(ws))
    # Gunning fog by hand on a text with known syllable structure: 4 sentences of 10 words, 3 complex words in each (information, development, organisation: 4, 4, 5 syllables)
    sent = "Information development organisation cat dog sun run big red hat."
    fog = T.readability(" ".join([sent] * 4))
    assert fog["words"] == 40 and fog["sentences"] == 4 and fog["gunning_fog"] == pytest.approx(0.4 * (10 + 100 * 12 / 40))
    with pytest.raises(T.TextError):
        T.tone("too short")
    with pytest.raises(T.TextError):
        T.validate_lexicon({"positive": "improved"})


def test_text_change_signal_is_dated_the_day_after_the_new_report_and_refuses_inconsistent_dates():
    base = "the company expects revenue growth in the next year driven by demand " * 5
    reports = [{"ticker": "A", "period_end": "2019-12-31", "filed": "2020-02-20", "text": base}, {"ticker": "A", "period_end": "2020-12-31", "filed": "2021-02-25", "text": base + " we may face new litigation risk " * 3}]
    s = T.text_change_signal(reports)
    assert len(s) == 1 and s["available_at"].iloc[0] == pd.Timestamp("2021-02-26") and s["period_end"].iloc[0] == pd.Timestamp("2020-12-31") and 0 < s["change_share"].iloc[0] < 0.5
    with pytest.raises(T.TextError):
        T.text_change_signal([dict(reports[0], filed="2019-06-01"), reports[1]])
    with pytest.raises(T.TextError):
        T.text_change_signal([reports[0], dict(reports[1], filed="2020-02-20")])


# ---------------------------------------------------------------------------------------------------------------------------------------- knowledge graph and customer momentum
def test_graph_versions_endings_and_point_in_time_views():
    kg = G.KnowledgeGraph().add([{"src": "S", "dst": "C1", "relation": "supplies_to", "weight": 0.20, "valid_from": "2019-12-31", "known_from": "2020-03-01"},
                                 {"src": "S", "dst": "C1", "relation": "supplies_to", "weight": 0.35, "valid_from": "2020-12-31", "known_from": "2021-03-01", "version": 1},
                                 {"src": "S", "dst": "C2", "relation": "supplies_to", "weight": 0.10, "valid_from": "2019-12-31", "known_from": "2020-03-01", "valid_to": "2020-06-30"}])
    assert kg.customers_of("S", "2020-02-01") == {} and kg.customers_of("S", "2020-04-01") == {"C1": 0.20, "C2": 0.10}
    assert kg.customers_of("S", "2020-09-01") == {"C1": 0.20}                                            # C2 ended on 30 June
    assert kg.customers_of("S", "2021-04-01") == {"C1": 0.35}                                            # the later version replaces the earlier one only from its own date
    assert kg.suppliers_of("C1", "2021-04-01") == {"S": 0.35}
    with pytest.raises(G.GraphError):
        G.KnowledgeGraph().add([{"src": "S", "dst": "C", "relation": "supplies_to", "weight": 1.2, "known_from": "2020-01-01"}])
    with pytest.raises(G.GraphError):
        G.KnowledgeGraph().add([{"src": "S", "dst": "C", "relation": "supplies_to", "valid_from": "2021-01-01", "known_from": "2020-01-01"}])
    with pytest.raises(G.GraphError):
        G.KnowledgeGraph().add([{"src": "S", "dst": "S", "relation": "supplies_to", "known_from": "2020-01-01"}])
    with pytest.raises(G.GraphError):
        G.KnowledgeGraph().add([{"src": "S", "dst": "C", "relation": "friend_of", "known_from": "2020-01-01"}])
    c = kg.concentration("S", "2020-04-01")
    assert c["disclosed_share"] == pytest.approx(0.30) and c["hhi_over_disclosed"] == pytest.approx((2 / 3) ** 2 + (1 / 3) ** 2) and c["undisclosed_share"] == pytest.approx(0.70)


def test_propagation_equals_the_matrix_power_series_and_reports_the_spectral_radius():
    rng = np.random.default_rng(2)
    nodes = [f"N{i}" for i in range(7)]
    A = pd.DataFrame(rng.uniform(0, 0.25, (7, 7)) * (rng.uniform(size=(7, 7)) < 0.5), index=nodes, columns=nodes)
    A = pd.DataFrame(A.to_numpy() * (1 - np.eye(7)), index=nodes, columns=nodes)
    s = {"N0": -0.3, "N3": 0.1}
    out = G.propagate(A, s, hops=4)
    vec = np.zeros(7)
    vec[0], vec[3] = -0.3, 0.1
    M = A.to_numpy()
    ref = sum(np.linalg.matrix_power(M, k) @ vec for k in range(1, 5))
    assert np.allclose(out["total"].to_numpy(), ref, atol=1e-12) and out["spectral_radius"] == pytest.approx(max(abs(np.linalg.eigvals(M)))) and out["converges"] == (out["spectral_radius"] < 1)
    with pytest.raises(G.GraphError):
        G.propagate(A, {"ZZ": 1.0})


def test_customer_momentum_hand_value_and_point_in_time_link_knowledge():
    dates = pd.date_range("2020-01-03", periods=12, freq="W-FRI")
    rng = np.random.default_rng(0)
    R = pd.DataFrame(0.02 * rng.standard_normal((12, 4)), index=dates, columns=["S", "C1", "C2", "S2"])
    kg = G.KnowledgeGraph().add([{"src": "S", "dst": "C1", "relation": "supplies_to", "weight": 0.3, "valid_from": "2020-01-01", "known_from": "2020-01-20"},
                                 {"src": "S", "dst": "C2", "relation": "supplies_to", "weight": 0.1, "valid_from": "2020-01-01", "known_from": "2020-02-20"}])
    sig = G.customer_momentum(kg, R)
    d1, d2 = dates[3], dates[9]                                                                       # d1 after the first disclosure only, d2 after both
    assert sig.loc[dates[1], "S"] != sig.loc[dates[1], "S"]                                           # nothing known on the second date: NaN
    assert sig.loc[d1, "S"] == pytest.approx(R.loc[d1, "C1"])                                         # a single known link: that customer's return
    assert sig.loc[d2, "S"] == pytest.approx((0.3 * R.loc[d2, "C1"] + 0.1 * R.loc[d2, "C2"]) / 0.4)
    assert np.isnan(sig["S2"]).all() and np.isnan(sig["C1"]).all()                                    # no links known for S2; customers are not suppliers here
    cut = G.KnowledgeGraph().add([{"src": "S", "dst": "C1", "relation": "supplies_to", "weight": 0.3, "valid_from": "2020-01-01", "known_from": "2020-01-20"}])
    sig2 = G.customer_momentum(cut, R)
    pd.testing.assert_series_equal(sig.loc[: dates[6], "S"], sig2.loc[: dates[6], "S"])                  # deleting a link disclosed later changes nothing before its date


@pytest.mark.xfail(strict=True, reason="DEFECT: customer_momentum caches the adjacency by (number of known links, latest known_from) and does not refresh it when a link's valid_to passes, so an ended link keeps feeding the signal after "
                                      "KnowledgeGraph.as_of has dropped it (the two views of the same graph disagree)")
def test_a_link_that_has_ended_stops_feeding_the_customer_momentum_signal():
    dates = pd.date_range("2020-01-03", periods=20, freq="W-FRI")
    R = pd.DataFrame(np.random.default_rng(1).normal(size=(20, 2)) * 0.01, index=dates, columns=["S", "C"])
    kg = G.KnowledgeGraph().add([{"src": "S", "dst": "C", "relation": "supplies_to", "weight": 0.3, "valid_from": "2020-01-01", "known_from": "2020-01-01", "valid_to": "2020-03-01"}])
    assert kg.customers_of("S", "2020-06-01") == {}
    sig = G.customer_momentum(kg, R)
    assert sig.loc[dates > pd.Timestamp("2020-03-01"), "S"].isna().all()


def test_the_customer_momentum_signal_recovers_a_planted_loading_and_is_quiet_without_one():
    from src.alphalab.ic import ic_series
    t = {}
    for kappa in (0.4, 0.0):
        ts_ = []
        for seed in range(3):
            sc = G.simulate_supply_chain(60, 20, 300, kappa, 0.05, seed)
            sig = G.customer_momentum(G.KnowledgeGraph().add(sc["links"]), sc["returns"])
            ic = ic_series(sig[sc["suppliers"]].dropna(how="all"), sc["returns"].shift(-1)[sc["suppliers"]], min_assets=10)
            ts_.append(float(ic.mean() / ic.std() * math.sqrt(len(ic))))
        t[kappa] = ts_
    assert min(t[0.4]) > 15 and max(abs(x) for x in t[0.0]) < 3.5                                       # reported: t 33 (32 to 35) and 0.4 (-1.4 to 1.9)


# ---------------------------------------------------------------------------------------------------------------------------------------- hand-off to Alpha Lab, ML, portfolio and the ledger
@pytest.fixture(scope="module")
def hand():
    b = simulate_world(40, 9, 4, lag_jitter=60)
    ev = F.factor_events(b, ["gross_profitability"])
    dates = pd.date_range("2012-06-30", "2019-06-30", freq="ME")
    return {"events": ev, "panel": F.factor_panel(ev, "gross_profitability", dates), "dates": dates}


def test_alpha_lab_registration_requires_a_point_in_time_panel(hand, tmp_path):
    from src.alphalab import registry as reg
    P, ev = hand["panel"], hand["events"]
    out = F.to_alpha_lab(reg.SignalRegistry(tmp_path / "s"), "fund_gp", P, ev, "gross_profitability")
    assert out["pit_check"]["ok"] and out["entry"]["source"] == "fundamentals_lab" and out["entry"]["new"]
    late = ev.assign(available_at=ev["available_at"] + pd.Timedelta(days=3000))                       # the same values claimed to be public much later: the panel then holds values before they were public
    with pytest.raises(F.FactorError, match="before it was public"):
        F.to_alpha_lab(reg.SignalRegistry(tmp_path / "s2"), "fund_gp", P, late, "gross_profitability")


def test_ml_records_join_on_availability_not_on_the_period_end(hand):
    from src.ml import pit as mlpit
    ev = hand["events"]
    tk = ev["ticker"].iloc[0]
    recs = F.ml_feature_records(ev, "gross_profitability", tk)
    assert set(recs.columns) == {"reference_date", "value", "available_at"} and (recs["available_at"] > recs["reference_date"]).all()
    first_pub = recs["available_at"].min()
    ref = recs.sort_values("reference_date").iloc[0]
    days = pd.DatetimeIndex([ref["reference_date"] + pd.Timedelta(days=1), first_pub - pd.Timedelta(days=1), first_pub + pd.Timedelta(days=3)])
    s = mlpit.vintage_asof(recs, "us_equity", days)
    assert np.isnan(s.iloc[0]) and np.isnan(s.iloc[1])                                              # the day after the period end and the day before release: not yet known
    assert s.iloc[2] == pytest.approx(ref["value"])                                                 # known a few days after release
    leaky = mlpit.join_on_reference(recs, pd.DatetimeIndex([ref["reference_date"] + pd.Timedelta(days=1)]))
    assert leaky.notna().all()                                                                      # the naive reference-date join WOULD have used it: the point-in-time join is what differs


def test_portfolio_alpha_never_uses_a_return_after_its_date(hand):
    """Non-vacuous: the alpha only starts after the burn-in (about 70 monthly dates here), so the rewrite of the future starts AFTER that and the compared rows are non-NaN."""
    P = hand["panel"]
    pl = F.planted_returns(P, 0.01, 0.05, 0.0, 1)
    a = F.portfolio_alpha(P, pl["returns"], horizon=1, window=24, min_obs=10)
    live = np.flatnonzero(a["alpha"].notna().sum(axis=1).to_numpy() > 0)
    assert len(live) >= 10
    cut = int(live[0]) + 7
    changed = pl["returns"].copy()
    changed.iloc[cut:] = changed.iloc[cut:] * -5.0 + 0.3
    b = F.portfolio_alpha(P, changed, horizon=1, window=24, min_obs=10)
    before = slice(int(live[0]), cut - 1)                                                              # dates whose information set excludes every rewritten return (one period of slack for the horizon)
    x, y = a["alpha"].iloc[before], b["alpha"].iloc[before]
    assert x.notna().to_numpy().all() and len(x) >= 5
    assert np.allclose(x, y, atol=1e-12)
    assert not np.allclose(a["alpha"].iloc[cut + 3: -1], b["alpha"].iloc[cut + 3: -1])


def test_ledger_commitments_are_prospective_before_the_outcome_and_replays_after(hand, tmp_path):
    from src.ml import registry as mlreg
    P = hand["panel"]
    reg = mlreg.Registry(tmp_path / "ml")
    d = P.index[30]
    c = F.commit_to_ledger(reg, "fund_gp", "1", d, P.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=(d + pd.Timedelta(hours=20)).timestamp())
    assert c["classification"] == "prospective"
    d2 = P.index[31]
    late = F.commit_to_ledger(reg, "fund_gp", "1", d2, P.loc[d2], 1, model_created=d2 - pd.Timedelta(days=5), now=(P.index[50] + pd.Timedelta(hours=20)).timestamp())
    assert late["classification"] == "replay"                                                         # made after its outcome: never counts as prospective evidence


@pytest.mark.xfail(strict=True, reason="GAP: the library hand-off commit_to_ledger has no notion of data source: a signal built from a SIMULATED book is accepted as a prospective commitment. Only the API route is protected (it is a dry "
                                      "run and offers no commit). 'A simulated signal can never enter the ledger' therefore holds at the API, not in the library")
def test_a_simulated_signal_is_refused_by_the_library_hand_off(hand, tmp_path):
    from src.ml import registry as mlreg
    P = hand["panel"]                                                                                    # built from simulate_world: SIMULATED
    d = P.index[30]
    with pytest.raises(Exception):
        F.commit_to_ledger(mlreg.Registry(tmp_path / "ml"), "fund_gp", "1", d, P.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=(d + pd.Timedelta(hours=20)).timestamp())
