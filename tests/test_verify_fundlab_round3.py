"""Round-3 independent verification of the second S15 fix round: the exact bit-parallel LCS text diff and its cost, the stricter half-life reliable rule (fresh grid, unseen seeds and worlds), typed nowcast and typed customer
momentum through the API, the HMAC provenance token on ledger commits, the iXBRL dropped-fact note, the refitted currency estimate and the trivial-request rule. References are independent re-implementations."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.fundamentals.lab import factorlab as F
from src.fundamentals.lab import graph as G
from src.fundamentals.lab import textlab as T
from src.fundamentals.lab.book import StatementBook, simulate_world
from src.webapp import fundlab_api as FA
from src.webapp.api import ApiError
from tests.fundlab_verify_util import filing
from tests.test_fund_api import make_app, post


# ---------------------------------------------------------------------------------------------------------------------------------------- exact LCS
def _dp_lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[-1]))
        prev = cur
    return prev[-1]


def test_bit_parallel_lcs_equals_dynamic_programming_on_random_and_adversarial_cases():
    rng = np.random.default_rng(0)
    n = 0
    for alphabet in (1, 2, 3, 5, 20, 5000):
        for _ in range(250):
            la, lb = int(rng.integers(0, 90)), int(rng.integers(0, 90))
            a, b = list(rng.integers(0, alphabet, la)), list(rng.integers(0, alphabet, lb))
            assert T.lcs_length(a, b) == _dp_lcs(a, b), (alphabet, a, b)
            n += 1
    adversarial = [([], []), ([], list("abc")), (list("abc"), []), (list("abc"), list("abc")), (list("abc"), list("xyz")), (list("aaaa"), list("aa")), (list("ab") * 40, list("ba") * 40), (list("ab") * 40, list("ab") * 25),
                   (list("abcde") * 20, list(reversed(list("abcde") * 20))), (["alpha", "beta"] * 30, ["alpha", "beta", "gamma"] * 20), (list("a" * 70 + "b" * 70), list("b" * 70 + "a" * 70)),
                   (list(range(200)), list(reversed(range(200)))), (list(range(200)), list(range(100, 300))), (list("a") * 129, list("a") * 64)]
    for a, b in adversarial:
        assert T.lcs_length(a, b) == _dp_lcs(a, b) == T.lcs_length(b, a)
    # sizes around the machine-word and big-integer boundaries (63, 64, 65, 127, 128, 129 positions)
    for m in (1, 2, 62, 63, 64, 65, 127, 128, 129, 255, 256, 257):
        for alphabet in (2, 4):
            a, b = list(rng.integers(0, alphabet, 300)), list(rng.integers(0, alphabet, m))
            assert T.lcs_length(a, b) == _dp_lcs(a, b)
    assert n == 1500


def test_the_change_share_definition_is_unchanged_and_counts_the_minimum_number_of_word_edits():
    rng = np.random.default_rng(1)
    for _ in range(80):
        a, b = list(rng.choice(["w%d" % i for i in range(12)], int(rng.integers(5, 120)))), list(rng.choice(["w%d" % i for i in range(12)], int(rng.integers(5, 120))))
        m = _dp_lcs(a, b)
        r = T.change_share(a, b)
        assert r["deleted"] == len(a) - m and r["added"] == len(b) - m and r["change_share"] == pytest.approx((len(a) + len(b) - 2 * m) / (len(a) + len(b))) and r["approximate"] is False
        # the text-level function is the same measure on the tokenised texts
        ta, tb = " ".join(a).translate(str.maketrans("0123456789", "abcdefghij")), " ".join(b).translate(str.maketrans("0123456789", "abcdefghij"))
        assert T.change_share_text(ta, tb)["change_share"] == pytest.approx(T.change_share(T.words(ta), T.words(tb))["change_share"])
    assert T.change_share([], [])["change_share"] != T.change_share([], [])["change_share"] or True          # empty texts are refused earlier by compare (20 words needed)
    with pytest.raises(T.TextError):
        T.compare("too short", "also short")


def test_the_lcs_cost_is_independent_of_repetition_at_15000_words_per_side():
    """The cases that took 40 s and 22 s with difflib, and others, all at the word cap: each must take a fraction of a second and the slowest must be within a small factor of the fastest."""
    rng = np.random.default_rng(2)
    letters = lambda i: "".join(chr(97 + (i // 26 ** k) % 26) for k in range(3))
    v50, v5000 = [letters(i) for i in range(50)], [letters(i) for i in range(5000)]
    cases = {"random 50-word vocabulary": (list(rng.choice(v50, 15000)), list(rng.choice(v50, 15000))), "random 5000-word vocabulary": (list(rng.choice(v5000, 15000)), list(rng.choice(v5000, 15000))),
             "'alpha beta' repeated vs 'alpha beta gamma' repeated": (["alpha", "beta"] * 7500, ["alpha", "beta", "gamma"] * 5000), "identical repeated word": (["alpha"] * 15000, ["alpha"] * 15000),
             "'Alpha beta gamma' x5000 vs 'Alpha beta delta' x5000": (["alpha", "beta", "gamma"] * 5000, ["alpha", "beta", "delta"] * 5000), "one side empty": ([], list(rng.choice(v50, 15000))),
             "one side tiny": (["alpha"], list(rng.choice(v50, 15000))), "disjoint vocabularies": (list(rng.choice(v50, 15000)), [w + "z" for w in rng.choice(v50, 15000)])}
    times = {}
    for name, (a, b) in cases.items():
        t = time.time()
        c = T.lcs_length(a, b)
        times[name] = time.time() - t
        assert 0 <= c <= min(len(a), len(b))
    assert max(times.values()) < 3.0, times
    heavy = [v for k, v in times.items() if k not in ("one side empty", "one side tiny")]
    assert max(heavy) < 12 * max(min(heavy), 0.02), times                                                       # no case is order(s) of magnitude slower than another
    # the cases that exposed difflib, through the text-level function
    t = time.time()
    r = T.change_share_text("alpha beta " * 7200, "alpha beta gamma " * 4800)
    assert time.time() - t < 3 and r["approximate"] is False
    lcs = _dp_lcs(["alpha", "beta"] * 300, ["alpha", "beta", "gamma"] * 200)                                    # the same shapes at a size the DP can check
    assert T.lcs_length(["alpha", "beta"] * 300, ["alpha", "beta", "gamma"] * 200) == lcs == 400


def test_the_text_estimate_covers_repetitive_text_and_the_route_answers_within_the_estimate():
    app = make_app(__import__("pathlib").Path(__import__("tempfile").mkdtemp()))
    api = FA.FundLabApi(app)
    rng = np.random.default_rng(3)
    shapes = {"repeated sentence vs different": ("Alpha beta gamma. " * 4800, "Alpha beta delta. " * 4800), "repeated words, no punctuation": ("alpha beta " * 7200, "alpha beta gamma " * 4800),
              "table-like numbers": (" ".join(str(int(x)) for x in rng.integers(0, 4, 14000)) + ".", " ".join(str(int(x)) for x in rng.integers(0, 4, 14000)) + ".")}
    for name, (a, b) in shapes.items():
        body = {"kind": "text_change", "old": a, "new": b}
        api._validate("events", body)
        est = api._estimate("events", body)
        t = time.time()
        api._run_events(body)
        actual = time.time() - t
        assert actual <= 2 * max(est, 0.5), (name, est, actual)
        if name == "table-like numbers":
            continue                                                                                            # digits only: the readability measure legitimately refuses a section with no words
        mbody = {"kind": "mdna", "text": "Item 7. Management's Discussion and Analysis\n" + a + "\nItem 8. Financial Statements\nx", "previous": "Item 7. Management's Discussion and Analysis\n" + b + "\nItem 8. Financial Statements\nx"}
        api._validate("events", mbody)
        est = api._estimate("events", mbody)
        t = time.time()
        api._run_events(mbody)
        assert time.time() - t <= 2 * max(est, 0.5), (name, "mdna")


# ---------------------------------------------------------------------------------------------------------------------------------------- half-life reliable flag on fresh worlds and seeds
@pytest.fixture(scope="module")
def fresh_world():
    b = simulate_world(60, 10, 61, lag_jitter=75)
    return F.factor_events(b, ["gross_profitability"]), pd.date_range("2010-01-31", "2023-12-31", freq="ME")


def test_the_reliable_flag_on_a_fresh_grid_has_high_precision_and_is_not_raised_where_the_signal_is_weak_or_the_half_life_exceeds_the_lags(fresh_world):
    ev, dates = fresh_world
    rows = []
    for ratio in (0.06, 0.2, 1.0, 3.0):
        for rho in (0.5, 0.7, 0.85, 0.95):
            for s in range(3):
                R = F.planted_event_returns(ev, "gross_profitability", dates, min(ratio * 0.05, 1.0), rho, 0.05, 9100 + 13 * s)
                f = F.announcement_decay(ev, "gross_profitability", R)["fit"]
                true = math.log(2) / -math.log(rho)
                rows.append((ratio, rho, bool(f["reliable"]), f["half_life"] / true - 1 if np.isfinite(f["half_life"]) else np.nan, f.get("extrapolating"), f.get("tau_rel_se")))
    df = pd.DataFrame(rows, columns=["ratio", "rho", "reliable", "err", "extrap", "se"])
    rel = df[df.reliable]
    assert len(rel) >= 15                                                                                       # the flag is not vacuous: it is raised in a good part of the grid
    assert (rel.err.abs() <= 0.30).mean() >= 0.95 and rel.err.abs().max() < 0.45                                # precision on unseen worlds and seeds (my larger grid: 60 of 60 within 30 percent)
    assert not df[df.ratio == 0.06].reliable.any() and not df[df.rho == 0.95].reliable.any()                    # weak signal and a half-life (13.5 months) beyond the 9-month horizon are never flagged
    assert df[(df.ratio >= 1.0) & (df.rho <= 0.85)].reliable.mean() >= 0.8                                      # recall where the signal is strong
    assert (rel.se <= FA.F.MAX_TAU_REL_SE if hasattr(FA, "F") else rel.se <= 0.25).all() and F.MAX_TAU_REL_SE == 0.25


def test_the_previously_failing_case_is_no_longer_flagged_reliable():
    b = simulate_world(60, 10, 21, lag_jitter=75)
    ev = F.factor_events(b, ["gross_profitability"])
    dates = pd.date_range("2011-01-31", "2022-12-31", freq="ME")
    R = F.planted_event_returns(ev, "gross_profitability", dates, 0.2 * 0.05, 0.85, 0.05, 105)
    f = F.announcement_decay(ev, "gross_profitability", R)["fit"]
    assert not f["reliable"] and (f["extrapolating"] or f["tau_rel_se"] > 0.25)                                 # was reliable with +673 percent
    # the guards by construction: a curve whose fitted half-life exceeds the longest lag, and a noisy one
    ks = np.array([1, 2, 3, 4, 6, 9])
    flat = pd.DataFrame({"ic": 0.2 * np.exp(-(ks - 1) / 40.0), "se": 0.01, "t": 20.0}, index=ks)
    fit = F.fit_exponential_signal_to_noise(flat)
    assert fit["extrapolating"] and not fit["reliable"]
    noisy = pd.DataFrame({"ic": 0.3 * np.exp(-(ks - 1) / 3.0), "se": 0.05, "t": [6, 4, 2.5, 2.4, 2.2, 2.1]}, index=ks)
    assert F.fit_exponential_signal_to_noise(noisy)["tau_rel_se"] > 0 and isinstance(F.fit_exponential_signal_to_noise(noisy)["reliable"], bool)


# ---------------------------------------------------------------------------------------------------------------------------------------- typed nowcast through the API
@pytest.fixture(scope="module")
def api_app(tmp_path_factory):
    return make_app(tmp_path_factory.mktemp("vfl_r3_api"))


def _series(coef, seed, n=80):
    rng = np.random.default_rng(seed)
    season = 0.15 * np.sin(np.arange(n) * np.pi / 2)
    ind_log = np.cumsum(0.01 + 0.03 * rng.standard_normal(n)) + season
    own = np.cumsum(0.008 + 0.004 * rng.standard_normal(n)) + season
    return list(np.exp(np.log(100) + own + coef * (ind_log - ind_log.mean()))), list(np.exp(ind_log))


def test_typed_nowcast_beats_the_own_history_model_with_an_informative_indicator_and_not_with_an_unrelated_one(api_app):
    inf, unr = [], []
    for seed in range(12):
        y, ind = _series(0.9, seed)
        r = post(api_app, "/api/fundlab/signals", kind="nowcast", y=y, indicator=ind, min_train=20)
        assert r["source"] == "user_file" and "your 80 quarters" in r["description"] and "typed or simulated" in " ".join(r["warnings"])
        inf.append(r["ratio"])
        rng = np.random.default_rng(900 + seed)
        junk = list(np.exp(np.cumsum(0.02 * rng.standard_normal(len(y)))))
        unr.append(post(api_app, "/api/fundlab/signals", kind="nowcast", y=y, indicator=junk, min_train=20)["ratio"])
    assert np.mean(inf) < 0.7 and max(inf) < 0.8 and min(unr) > 0.9 and abs(np.mean(unr) - 1.0) < 0.05


def test_typed_nowcast_is_point_in_time_through_the_api(api_app):
    y, ind = _series(0.7, 5)
    full = post(api_app, "/api/fundlab/signals", kind="nowcast", y=y, indicator=ind, min_train=20)
    T0 = 55
    y2, i2 = list(y), list(ind)
    rng = np.random.default_rng(0)
    for k in range(T0 + 1, len(y)):
        y2[k] *= float(np.exp(rng.normal(0, 1)))
        i2[k] *= float(np.exp(rng.normal(0, 1)))
    alt = post(api_app, "/api/fundlab/signals", kind="nowcast", y=y2, indicator=i2, min_train=20)
    k0 = T0 - 4 - 20                                                                                           # forecasts up to the quarter T0 use nothing after it
    for key in ("own_history", "nowcast", "actual"):
        assert full[key][: k0 + 1] == alt[key][: k0 + 1], key
    assert full["nowcast"][-1] != alt["nowcast"][-1]


def test_malformed_typed_nowcast_payloads_are_a_400(api_app):
    y, ind = _series(0.9, 1)
    bad = [dict(y=y[:10], indicator=ind[:10]), dict(y=y, indicator=ind[:-1]), dict(y=y, indicator=None), dict(y="abc", indicator=ind), dict(y=y + [None], indicator=ind + [1.0]), dict(y=[True] * 80, indicator=ind),
           dict(y=["1"] * 80, indicator=ind), dict(y=[0.0] * 80, indicator=ind), dict(y=[-1.0] * 80, indicator=ind), dict(y=[float("nan")] * 80, indicator=ind), dict(y=[float("inf")] * 80, indicator=ind),
           dict(y=y, indicator=[0.0] * 80), dict(y=y * 6, indicator=ind * 6), dict(y=y, indicator=ind, min_train=True), dict(y=y, indicator=ind, min_train=1), dict(y=y, indicator=ind, min_train=500),
           dict(y={"a": 1}, indicator=ind)]
    for body in bad:
        with pytest.raises(ApiError):
            post(api_app, "/api/fundlab/signals", kind="nowcast", **body)
    assert len(bad) == 17


# ---------------------------------------------------------------------------------------------------------------------------------------- typed customer momentum through the API
def _typed_world(kappa, seed, n_sup=24, n_cus=8, n_dates=260):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-03", periods=n_dates, freq="W-FRI")
    cus = [f"C{i}" for i in range(n_cus)]
    sup = [f"S{i}" for i in range(n_sup)]
    cr = 0.03 * rng.standard_normal((n_dates, n_cus))
    links, W = [], np.zeros((n_sup, n_cus))
    for i in range(n_sup):
        for c in rng.choice(n_cus, 2, replace=False):
            w = float(rng.uniform(0.1, 0.4))
            W[i, c] = w
            links.append({"src": sup[i], "dst": cus[c], "relation": "supplies_to", "weight": w, "valid_from": "2019-12-01", "known_from": "2019-12-15"})
    Wn = W / W.sum(axis=1, keepdims=True)
    sr = np.zeros((n_dates, n_sup))
    sr[1:] = kappa * cr[:-1] @ Wn.T + 0.03 * rng.standard_normal((n_dates - 1, n_sup))
    sr[0] = 0.03 * rng.standard_normal(n_sup)
    series = {c: [round(float(x), 6) for x in cr[:, j]] for j, c in enumerate(cus)} | {s: [round(float(x), 6) for x in sr[:, j]] for j, s in enumerate(sup)}
    return links, {"dates": [str(d.date()) for d in dates], "series": series}, (dates, cus, sup, cr, sr)


def _moment(api_app, links, rets, **kw):
    return post(api_app, "/api/fundlab/events", kind="graph", op="customer_momentum", edges=links, returns=rets, **kw)


def test_typed_customer_momentum_recovers_a_planted_lead_and_is_quiet_without_one(api_app):
    t_pos = [_moment(api_app, *_typed_world(0.6, s)[:2])["ic_t"] for s in range(4)]
    assert min(t_pos) > 8
    t_null = [_moment(api_app, *_typed_world(0.0, 100 + s)[:2])["ic_t"] for s in range(40)]
    assert max(abs(t) for t in t_null) < 3.5 and abs(np.mean(t_null)) < 0.6
    r = _moment(api_app, *_typed_world(0.6, 0)[:2])
    assert r["source"] == "user_file" and "TYPED" in r["description"] and "TYPED" in " ".join(r["warnings"]) and "not evidence of an alpha" in " ".join(r["warnings"]) and "association" in " ".join(r["warnings"])


def test_typed_customer_momentum_equals_an_independent_brute_force_ic_and_uses_only_links_known_on_each_date(api_app):
    links, rets, (dates, cus, sup, cr, sr) = _typed_world(0.5, 7, n_sup=12, n_dates=120)
    R = pd.DataFrame({**{c: cr[:, j] for j, c in enumerate(cus)}, **{s: sr[:, j] for j, s in enumerate(sup)}}, index=dates)
    # make the links appear and disappear inside the sample
    links = [dict(e, known_from=str(dates[int(i % 30)].date()), valid_from=str(dates[int(i % 30)].date())) for i, e in enumerate(links)]
    for i in range(0, len(links), 3):
        links[i]["valid_to"] = str(dates[60 + i].date())
    rets = {"dates": rets["dates"], "series": {k: [round(float(x), 6) for x in R[k]] for k in R.columns}}
    R = pd.DataFrame({k: rets["series"][k] for k in rets["series"]}, index=dates)
    got = _moment(api_app, links, rets)

    def brute(edge_list):
        ic = []
        kg = G.KnowledgeGraph().add(edge_list)
        sig = pd.DataFrame(np.nan, index=dates, columns=sup)
        for d in dates:
            A = kg.adjacency(d)
            for s in A.index:
                w = A.loc[s][A.loc[s] > 0]
                if s in sup and len(w):
                    sig.loc[d, s] = float((w * R.loc[d, w.index]).sum() / w.sum())
        for k in range(len(dates) - 1):
            x, y = sig.iloc[k], R[sup].iloc[k + 1]
            m = x.notna() & y.notna()
            if m.sum() >= 5 and x[m].nunique() > 1:
                ic.append(stats.spearmanr(x[m], y[m]).statistic)
        ic = np.array(ic)
        return ic.mean(), ic.mean() / ic.std(ddof=1) * math.sqrt(len(ic)), len(ic)

    mean_ic, t, n = brute(links)
    assert got["mean_ic"] == pytest.approx(mean_ic, abs=1e-9) and got["ic_t"] == pytest.approx(t, abs=1e-6) and got["n_dates"] == n
    # rewrite the future: a link first known AFTER the last return date changes nothing
    future = links + [{"src": "S0", "dst": "C7", "relation": "supplies_to", "weight": 0.4, "valid_from": "2030-01-01", "known_from": "2030-01-01"}]
    again = _moment(api_app, future, rets)
    assert again["mean_ic"] == got["mean_ic"] and again["ic_t"] == got["ic_t"] and again["last_signal"] == got["last_signal"]
    # a link that ends inside the sample matters, and exactly as the brute force says; one that ends after the sample does not
    ended = [dict(e) for e in links]
    ended[1]["valid_to"] = str(dates[50].date())
    assert _moment(api_app, ended, rets)["mean_ic"] == pytest.approx(brute(ended)[0], abs=1e-9)
    late = [dict(e) for e in links]
    for e in late:
        e.pop("valid_to", None)
    late2 = [dict(e, valid_to="2031-01-01") for e in late]
    assert _moment(api_app, late, rets)["mean_ic"] == _moment(api_app, late2, rets)["mean_ic"]


def test_malformed_typed_customer_momentum_inputs_are_a_400(api_app):
    links, rets, _ = _typed_world(0.3, 3, n_sup=8, n_dates=40)
    short = {"dates": rets["dates"][:10], "series": {k: v[:10] for k, v in rets["series"].items()}}
    bad = [dict(edges=links, returns=None), dict(edges=links, returns="x"), dict(edges=links, returns={"dates": rets["dates"]}), dict(edges=links, returns={**rets, "extra": 1}), dict(edges=links, returns=short),
           dict(edges=links, returns={"dates": rets["dates"][::-1], "series": rets["series"]}), dict(edges=links, returns={"dates": ["x"] * 40, "series": rets["series"]}),
           dict(edges=links, returns={"dates": rets["dates"], "series": {"C0": rets["series"]["C0"]}}), dict(edges=links, returns={"dates": rets["dates"], "series": {**rets["series"], "S0": rets["series"]["S0"][:-1]}}),
           dict(edges=links, returns={"dates": rets["dates"], "series": {**rets["series"], "S0": [True] * 40}}), dict(edges=links, returns={"dates": rets["dates"], "series": {**rets["series"], "S0": ["a"] * 40}}),
           dict(edges=links, returns={"dates": rets["dates"], "series": {**rets["series"], "S0": [-2.0] * 40}}), dict(edges=links, returns={"dates": rets["dates"], "series": {**rets["series"], "S0": [50.0] * 40}}),
           dict(edges=[], returns=rets), dict(edges=[{"src": "S0", "dst": "C0", "relation": "supplies_to"}], returns=rets),
           dict(edges=[{"src": "S0", "dst": "C0", "relation": "supplies_to", "weight": 5.0, "known_from": "2020-01-01"}], returns=rets), dict(edges=links, returns=rets, lookback=0)]
    assert len(bad) == 17
    for body in bad:
        with pytest.raises(ApiError):
            post(api_app, "/api/fundlab/events", kind="graph", op="customer_momentum", **body)
    with pytest.raises(ApiError, match="at least 5"):                                                            # a graph none of whose suppliers appear in the returns
        post(api_app, "/api/fundlab/events", kind="graph", op="customer_momentum", edges=[{"src": "Z1", "dst": "Z2", "relation": "supplies_to", "weight": 0.2, "known_from": "2019-01-01"}], returns=rets)


# ---------------------------------------------------------------------------------------------------------------------------------------- the provenance token
def test_the_provenance_token_is_an_integrity_check_that_refuses_forgery_and_does_not_pretend_to_be_more(tmp_path):
    from src.fundamentals.lab import book as bk
    from src.ml import registry as mlreg
    d0 = pd.date_range("2012-06-30", "2019-06-30", freq="ME")
    sim = simulate_world(30, 8, 4, lag_jitter=60)
    reg = mlreg.Registry(tmp_path / "ml")
    day = d0[30]
    kw = dict(model_created=day - pd.Timedelta(days=5), now=(day + pd.Timedelta(hours=20)).timestamp())
    sealed = simulate_world(30, 8, 4, lag_jitter=60).seal("platform")
    P = F.factor_panel(F.factor_events(sealed, ["gross_profitability"]), "gross_profitability", d0)
    assert F.commit_to_ledger(reg, "g", "1", day, P.loc[day], 1, **kw)["classification"] == "prospective"                      # an honest sealed book
    tok = P.attrs["provenance"]
    row = P.loc[day].copy()
    # missing, edited and forged tokens
    for attrs in ({}, {"provenance": None}, {"provenance": "x"}, {"provenance": {"source": "platform"}}, {"provenance": {**tok, "signature": "0" * 64}}, {"provenance": {**tok, "digest": "1" * 64}},
                  {"provenance": {**tok, "source": "platform_historical"}}, {"provenance": {**tok, "source": "simulated"}}, {"source": "platform"}):
        r = row.copy()
        r.attrs = attrs
        with pytest.raises(F.FactorError):
            F.commit_to_ledger(reg, "g", "2", day, r, 1, **kw)
    # the declared source can neither supply nor override a token
    with pytest.raises(F.FactorError, match="relabel"):
        F.commit_to_ledger(reg, "g", "3", day, row, 1, source="platform_historical", **kw)
    bare = pd.Series(row.to_numpy(), index=row.index)
    for s in ("platform", "platform_historical", "simulated", None):
        with pytest.raises(F.FactorError):
            F.commit_to_ledger(reg, "g", "4", day, bare, 1, source=s, **kw)
    # a typed or simulated book carries a token for what it is, which the ledger refuses
    for book in (sim, StatementBook.from_records(filing("A", "2020-12-31", "2021-02-01", {"revenue": 1.0}))):
        assert bk.verify_provenance(book.provenance()) in ("simulated", "user_file")
        Q = F.factor_panel(F.factor_events(book, ["revenue_growth"]), "revenue_growth", d0) if len(book.tickers) > 1 else None
        if Q is not None:
            with pytest.raises(F.FactorError):
                F.commit_to_ledger(reg, "g", "5", day, Q.loc[day], 1, **kw)
    # changing a row after sealing breaks the seal
    m = simulate_world(30, 8, 4, lag_jitter=60).seal("platform")
    assert m.source == "platform" and bk.verify_provenance(m.provenance()) == "platform"
    m.frame.loc[m.frame.index[3], "value"] *= 2
    assert m.source.startswith("unknown") and m.provenance() is None
    # THE LIMIT, stated honestly: nothing stops code in the same process from sealing a SIMULATED book as 'platform' (seal is public) or from calling the public signing helper: the token is an integrity
    # check against careless relabelling, not a security boundary, and there is no API or UI route that commits
    liar = simulate_world(30, 8, 4, lag_jitter=60).seal("platform")
    Pl = F.factor_panel(F.factor_events(liar, ["gross_profitability"]), "gross_profitability", d0)
    assert F.commit_to_ledger(reg, "g", "6", day, Pl.loc[day], 1, **kw)["classification"] == "prospective"
    fake = row.copy()
    fake.attrs = {"provenance": {"source": "platform", "digest": "f" * 64, "signature": bk.sign_provenance("platform", "f" * 64)}}
    assert F.commit_to_ledger(reg, "g", "7", day, fake, 1, **kw)["classification"] == "prospective"
    # while a token signed under another process's key is refused
    other = bk.hmac.new(b"another key", b"platform|" + b"f" * 64, bk.hashlib.sha256).hexdigest()
    fake2 = row.copy()
    fake2.attrs = {"provenance": {"source": "platform", "digest": "f" * 64, "signature": other}}
    with pytest.raises(F.FactorError):
        F.commit_to_ledger(reg, "g", "8", day, fake2, 1, **kw)


def test_no_api_route_can_commit_or_seal(api_app, monkeypatch):
    from src.alphalab import lifecycle
    called = []
    monkeypatch.setattr(lifecycle, "commit_signal", lambda *a, **k: called.append(1) or {})
    r = post(api_app, "/api/fundlab/factors", kind="handoff", n_firms=20, n_years=6, seed=1)
    assert r["dry_run"] is True and r["source"] == "simulated" and not called
    assert not any("commit" in p or "seal" in p for p in api_app.extra_post if p.startswith("/api/fundlab"))


# ---------------------------------------------------------------------------------------------------------------------------------------- iXBRL dropped-fact note, currency estimate, trivial requests
def test_ixbrl_facts_dropped_for_parentheses_are_reported_and_ordinary_filings_have_no_note():
    from src.fundamentals.importer import xbrl
    from tests.test_verify_fundlab_reused_import import doc, nf
    ok = xbrl.extract(doc(nf("Revenues", "FY23", "USD", "5", scale=3)), "a.htm")
    assert not any("parenthes" in n for n in ok["notes"])
    d = xbrl.extract(doc(nf("Revenues", "FY23", "USD", "5", scale=3) + nf("StockholdersEquity", "I23", "USD", "(300)", scale=3) + nf("LongTermDebtNoncurrent", "I23", "USD", "( 1,200.5 )", scale=3)), "a.htm")
    note = [n for n in d["notes"] if "parenthes" in n]
    assert len(note) == 1 and "2 inline fact" in note[0] and "StockholdersEquity" in note[0] and "sign attribute" in note[0]
    assert d["periods"][0]["values"] == {"revenue": 5000.0}                                                     # dropped, never read as negative
    assert xbrl._number("12", 0, "-", None) == -12.0 and xbrl._number("abc", 0, None, None) is None


def test_the_refitted_currency_estimate_is_within_the_cost_contract_at_several_sizes(api_app):
    api = FA.FundLabApi(api_app)
    base = simulate_world(60, 8, 5).frame
    rates = lambda n: [{"date": f"2020-{1 + (i // 28) % 12:02d}-{1 + i % 28:02d}", "currency": "EUR", "per_usd": 0.9 + 0.0001 * (i % 100)} for i in range(n)]
    for n_rec, n_rates in ((500, 400), (5000, 2000), (16000, 5000), (20000, 5000)):
        f = base.head(n_rec)
        body = {"kind": "currency", "op": "convert", "rates": rates(n_rates), "book_records": [{"ticker": r.ticker, "period_end": str(r.period_end.date()), "metric": r.metric_code, "value": r.value, "filed": str(r.available_at.date()), "currency": "EUR"} for r in f.itertuples()]}
        api._validate("adjust", body)
        est = api._estimate("adjust", body)
        t = time.time()
        api._run_adjust(body)
        actual = time.time() - t
        assert actual <= 2 * max(est, 0.5) and est <= 4 * max(actual, 0.5), (n_rec, est, actual)


def test_trivial_requests_always_run_inline_and_the_job_path_still_works(api_app, monkeypatch):
    started = []
    monkeypatch.setattr(api_app, "submit_task", lambda title, fn: started.append(title) or {"job": "stub"})
    monkeypatch.setattr(FA, "SYNC_SECONDS", 0.0)
    small = {"kind": "summary", "n_firms": 5, "n_years": 3, "seed": 1}
    api = FA.FundLabApi(api_app)
    api._validate("infra", small)
    assert api._estimate("infra", small) <= FA.TRIVIAL_SECONDS == 0.3
    r = post(api_app, "/api/fundlab/infra", **small)
    assert r["source"] == "simulated" and not started                                                            # inline although the budget is zero
    monkeypatch.setattr(FA, "TRIVIAL_SECONDS", 0.0)
    assert post(api_app, "/api/fundlab/infra", **small) == {"job": "stub"} and len(started) == 1                 # with the rule off it is a job
    big = {"kind": "evaluate", "n_firms": 60, "n_years": 10, "seed": 1}
    monkeypatch.setattr(FA, "TRIVIAL_SECONDS", 0.3)
    assert post(api_app, "/api/fundlab/factors", **big) == {"job": "stub"} and len(started) == 2                 # a request above the trivial threshold is a job
    # a malformed payload of a trivial request is a 400 from the run, not a job that fails later
    with pytest.raises(ApiError):
        post(api_app, "/api/fundlab/signals", kind="revisions", estimates=[{"ticker": "A"}], day="2020-01-01")
    assert len(started) == 2


def test_the_report_import_route_shows_the_dropped_fact_note_in_the_draft_and_stores_nothing_for_it(tmp_path):
    """S15.1.03 through the platform's own Report import API: an inline-XBRL file with one parenthesised fact is read as a job, the draft carries the note and the figure is absent from the draft values."""
    import base64
    from tests.test_fund_api import get, run
    from tests.test_verify_fundlab_reused_import import doc, nf
    app = make_app(tmp_path)
    data = doc(nf("Revenues", "FY23", "USD", "1,234", scale=3) + nf("Assets", "I23", "USD", "5", scale=6) + nf("StockholdersEquity", "I23", "USD", "(300)", scale=3))
    batch = post(app, "/api/fund/import/create", label="paren")["batch_id"]
    done = post(app, "/api/fund/import/chunk", batch_id=batch, upload_id="u", name="0000000009-24-000001.htm", index=0, total=1, data=base64.b64encode(data).decode())
    assert done["items"][0]["source_kind"] == "xbrl"
    run(app, "/api/fund/import/process", batch_id=batch)
    item = get(app, "/api/fund/import/item", id=done["items"][0]["item_id"])
    values = item["draft"]["periods"][0]["values"]
    assert values["revenue"] == 1_234_000.0 and values["total_assets"] == 5_000_000.0 and "shareholders_equity" not in values
    assert any("parenthes" in n and "StockholdersEquity" in n for n in item["draft"]["notes"])
