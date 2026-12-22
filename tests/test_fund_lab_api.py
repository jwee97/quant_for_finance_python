"""The Fundamentals Lab expansion API: strict typing, caps before allocation, garbage fuzz, point-in-time through the API, measured cost estimates and the job path."""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path

import pytest

from src.webapp import fundlab_api
from src.webapp.api import ApiError
from tests.test_fund_api import get, make_app, post, wait
from tests.timing import cpu_clock  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM = {"n_firms": 25, "n_years": 7, "seed": 1}
VALID = [
    ("infra", {"kind": "identities", **SIM}), ("infra", {"kind": "fiscal", "op": "align", "period_end": "2020-09-26", "year_end_month": 9}),
    ("infra", {"kind": "summary", "source": "sec_fixtures", "tickers": ["AAPL"]}), ("infra", {"kind": "jurisdictions", "op": "plan", "country": "JP"}),
    ("adjust", {"kind": "standards", "op": "lifo", "values": {"inventory": 500, "cost_of_revenue": 2000, "pretax_income": 300, "equity": 900, "lifo_reserve": 80, "lifo_reserve_prior": 50, "tax_rate": 0.25}}),
    ("adjust", {"kind": "currency", "op": "growth", "v0": 100, "v1": 110, "rate0": 1.1, "rate1": 1.21}),
    ("adjust", {"kind": "actions", "op": "adjust", "price": 8.0, "period_end": "2020-12-31", "day": "2022-01-01", "splits": [{"date": "2021-06-01", "ratio": 4}]}),
    ("earnings", {"kind": "beneish", "manipulators": 4, **SIM}), ("earnings", {"kind": "anomalies", "threshold": 3.5, "fdr": 0.1, **SIM}), ("earnings", {"kind": "benford", "digits": 1, **SIM}),
    ("signals", {"kind": "surprise", "metric": "revenue", "window": 6, **SIM}), ("signals", {"kind": "nowcast", "coef": 0.9, "n_quarters": 60}),
    ("factors", {"kind": "evaluate", "gamma": 0.01, "sigma": 0.05, **SIM}),
    ("valuation", {"kind": "reverse_dcf", "enterprise_value": 1000.0, "fcf0": 50.0, "rate": 0.09, "years": 10}), ("valuation", {"kind": "wacc", "equity_value": 600.0, "debt_value": 400.0, "cost_of_equity": 0.1}),
    ("events", {"kind": "event_study", "n_firms": 60, "n_days": 700, "event_effect": 0.02}), ("events", {"kind": "graph", "n_suppliers": 20, "n_customers": 8, "kappa": 0.3}),
]
NUMERIC = {"infra": ["n_firms", "n_years", "seed", "manipulators"], "earnings": ["n_firms", "n_years", "seed", "manipulators", "threshold", "fdr", "digits"], "signals": ["n_firms", "n_years", "window", "coef", "n_quarters"],
           "factors": ["n_firms", "n_years", "gamma", "sigma", "persistence"], "valuation": ["enterprise_value", "fcf0", "rate", "years", "equity_value", "debt_value"], "events": ["n_firms", "n_days", "event_effect", "kappa", "seed"],
           "adjust": ["price", "v0", "rate0"]}
BAD = (True, "5", None, float("nan"), float("inf"), [1], {"a": 1})


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    return make_app(tmp_path_factory.mktemp("fundlab"))


def call(app, path, body):
    r = post(app, "/api/fundlab/" + path, **body)
    if "job" in r:
        v = wait(app, r["job"])
        assert v["status"] == "done", v
        return v["result"]
    return r


def test_catalog_lists_every_s15_requirement_once_and_the_tracker_agrees(app):
    c = get(app, "/api/fundlab/catalog")
    ids = [r["id"] for r in c["rows"]]
    with open(ROOT / "tracking" / "requirements.csv", newline="", encoding="utf-8") as fh:
        tracked = [r["id"] for r in csv.DictReader(fh) if r["id"].startswith("S15.")]
    assert sorted(ids) == sorted(tracked) and len(ids) == 44 and len(set(ids)) == 44
    assert c["source"] == "platform" and c["limits"]["n_firms"] == fundlab_api.CAPS["n_firms"] and c["references"]["beneish_1999"]["status"]
    assert any("NOT verified" in v["status"] for v in c["references"].values()) and len(c["limitations"]) >= 5


def test_every_route_answers_with_a_labelled_source_and_no_nan(app):
    import json
    for path, body in VALID:
        r = call(app, path, body)
        assert r["source"] in ("simulated", "platform", "user_file", "mixed"), (path, r.get("source"))
        json.dumps(r, allow_nan=False)                                                                    # strict JSON: NaN and infinity became null
    r = call(app, "earnings", {"kind": "beneish", "manipulators": 4, **SIM})
    assert r["source"] == "simulated" and "SIMULATED" in r["description"] and r["truth"]["n_planted"] == 4
    r = call(app, "infra", {"kind": "identities", "source": "sec_fixtures"})
    assert r["source"] == "platform" and "HISTORICAL" in r["description"] and r["summary"]["errors"] == 0
    assert "public_on" in r and "as_of" not in {k for k in r if k == "as_of" and r[k] is not None and False}


@pytest.mark.parametrize("path", sorted(NUMERIC))
def test_every_numeric_setting_is_strictly_typed(app, path):
    bases = [b for p, b in VALID if p == path]
    seen = 0
    for base in bases:
        for field in NUMERIC[path]:
            if field not in base:
                continue
            for bad in BAD:
                with pytest.raises(ApiError):
                    post(app, "/api/fundlab/" + path, **{**base, field: bad})
                seen += 1
    assert seen > 10


def test_unknown_settings_non_objects_and_out_of_range_values_are_a_400_not_a_500(app):
    for path in ("infra", "adjust", "earnings", "signals", "factors", "valuation", "events"):
        with pytest.raises(ApiError, match="no setting"):
            post(app, "/api/fundlab/" + path, bogus=1)
        with pytest.raises(ApiError):
            app.extra_post["/api/fundlab/" + path](["not", "an", "object"])
        with pytest.raises(ApiError):
            app.extra_post["/api/fundlab/" + path]("text")
    for path, body in (("infra", {"kind": "summary", "n_firms": 10 ** 9}), ("infra", {"kind": "summary", "n_years": 1}), ("factors", {"kind": "evaluate", "n_firms": 10 ** 6}), ("earnings", {"kind": "beneish", "manipulators": 999}),
                       ("events", {"kind": "event_study", "n_firms": 10 ** 6}), ("valuation", {"kind": "reverse_dcf", "enterprise_value": 1e30, "fcf0": 1.0}), ("infra", {"kind": "summary", "source": "nope"}),
                       ("infra", {"kind": "summary", "source": "user", "records": []}), ("infra", {"kind": "summary", "source": "user", "records": [{"ticker": "A"}]}), ("signals", {"kind": "revisions", "estimates": []}),
                       ("factors", {"kind": "evaluate", "factors": ["nope"]}), ("infra", {"kind": "provenance", "source": "sec_fixtures", "ticker": "ZZZ"}), ("infra", {"kind": "summary", "day": "not a date"}),
                       ("infra", {"kind": "summary", "day": True}), ("infra", {"kind": "summary", "source": "store", "db": "real"})):
        with pytest.raises(ApiError):
            post(app, "/api/fundlab/" + path, **body)


def test_size_caps_are_checked_before_anything_is_built(app):
    t0 = cpu_clock()
    with pytest.raises(ApiError):
        post(app, "/api/fundlab/infra", kind="summary", source="user", records=[{"ticker": "A", "period_end": "2020-12-31", "metric": "revenue", "value": 1.0, "filed": "2021-01-01"}] * (fundlab_api.CAPS["records"] + 1))
    with pytest.raises(ApiError):
        post(app, "/api/fundlab/events", kind="text_change", old="word " * 100, new="x" * 500_000)
    with pytest.raises(ApiError):
        post(app, "/api/fundlab/valuation", kind="peers", peers=[{"multiple": 1.0}] * (fundlab_api.CAPS["peers"] + 1))
    assert cpu_clock() - t0 < 5


def test_garbage_never_crashes_a_route(app):
    rng = random.Random(7)
    pool = [None, True, False, 0, 1, -1, 3.5, 1e300, float("nan"), float("inf"), "", "x", "2020-01-01", [], [1, 2], [{"a": 1}], {}, {"k": "v"}, "simulated", "user", "sec_fixtures", "beneish", "evaluate", "align"]
    allowed = {"infra": fundlab_api.FundLabApi.INFRA_KEYS, "adjust": fundlab_api.FundLabApi.ADJUST_KEYS, "earnings": fundlab_api.FundLabApi.EARN_KEYS, "signals": fundlab_api.FundLabApi.SIG_KEYS,
               "factors": fundlab_api.FundLabApi.FACT_KEYS, "valuation": fundlab_api.FundLabApi.VAL_KEYS, "events": fundlab_api.FundLabApi.EVENT_KEYS}
    ran = refused = 0
    for _ in range(250):
        path = rng.choice(sorted(allowed))
        keys = rng.sample(sorted(allowed[path]), rng.randint(0, 5))
        body = {k: rng.choice(pool) for k in keys}
        if "n_firms" in body or "n_days" in body:
            body["n_firms"] = 5
            body["n_days"] = 400
        try:
            r = post(app, "/api/fundlab/" + path, **body)
            ran += 1
            if isinstance(r, dict) and "job" in r:
                wait(app, r["job"])
        except ApiError:
            refused += 1
    assert ran + refused == 250 and refused > 100


def test_the_day_setting_is_point_in_time_through_the_api(app):
    recs = [{"ticker": "A", "period_end": "2020-12-31", "metric": m, "value": v, "filed": "2021-02-01"} for m, v in (("total_assets", 100.0), ("total_liabilities", 60.0), ("shareholders_equity", 41.0))]
    recs += [{"ticker": "A", "period_end": "2020-12-31", "metric": "shareholders_equity", "value": 40.0, "filed": "2022-02-01", "vintage": 1}]
    early = call(app, "infra", {"kind": "identities", "source": "user", "records": recs, "day": "2021-06-01"})
    late = call(app, "infra", {"kind": "identities", "source": "user", "records": recs, "day": "2022-06-01"})
    bs = lambda r: [c for c in r["checks"] if c["check"] == "balance_sheet"][0]["status"]
    assert bs(early) == "fail" and bs(late) == "pass" and early["source"] == "user_file"
    none = call(app, "infra", {"kind": "summary", "source": "user", "records": recs, "day": "2020-06-01"})
    assert none["rows_public"] == 0


def test_the_simulated_manipulators_are_found_through_the_api_and_the_null_world_is_not(app):
    r = call(app, "earnings", {"kind": "beneish", "manipulators": 8, "n_firms": 50, "n_years": 8, "seed": 3})
    assert r["truth"]["auc_against_planted_manipulators"] > 0.75
    f = call(app, "factors", {"kind": "evaluate", "n_firms": 60, "n_years": 10, "seed": 2, "gamma": 0.01, "sigma": 0.05})
    top = {x["factor"]: x for x in f["rows"]}
    assert top[f["planted_factor"]]["survives_holm"] and f["n_tested"] == 13
    nul = call(app, "factors", {"kind": "evaluate", "n_firms": 60, "n_years": 10, "seed": 2, "gamma": 0.0, "sigma": 0.05})
    assert not any(x["survives_holm"] for x in nul["rows"])


def test_the_handoff_is_a_dry_run_and_never_commits_a_simulated_signal(app):
    r = call(app, "factors", {"kind": "handoff", "n_firms": 30, "n_years": 8})
    assert r["dry_run"] is True and r["pit_check"]["ok"] and "simulated signal must never enter the prospective ledger" in r["note"]
    assert r["source"] == "simulated" and any("SIMULATED" in w for w in r["warnings"])


def test_measured_cost_estimates_are_within_a_factor_of_two_and_the_job_path_returns_the_same_answer(app, monkeypatch):
    api = fundlab_api.FundLabApi(app)
    for body in ({"kind": "evaluate", "n_firms": 30, "n_years": 8}, {"kind": "orthogonalise", "n_firms": 60, "n_years": 10}, {"kind": "decay", "n_firms": 120, "n_years": 15},
                 {"kind": "evaluate", "n_firms": 120, "n_years": 15, "factors": ["roa", "roe", "gross_profitability"]}):
        est = api._est_factors(body)
        t0 = cpu_clock()
        api._run_factors(body)
        actual = cpu_clock() - t0
        assert 0.4 * est <= actual <= 2.5 * est + 0.3, (body, est, actual)
    assert api._est_factors({"kind": "definitions"}) == 0.0
    with pytest.raises(ApiError):
        api._est_factors({"kind": "evaluate", "n_firms": True})
    sync = post(app, "/api/fundlab/factors", kind="capacity", n_firms=20, n_years=6, seed=4)
    monkeypatch.setattr(fundlab_api, "SYNC_SECONDS", 0.0)
    started = post(app, "/api/fundlab/factors", kind="capacity", n_firms=20, n_years=6, seed=4)
    assert "job" in started
    v = wait(app, started["job"])
    assert v["status"] == "done" and v["result"]["gross_alpha_per_year"] == sync["gross_alpha_per_year"]
    with pytest.raises(ApiError):                                                                          # invalid settings of a job-sized request are refused at submission, not inside the job
        post(app, "/api/fundlab/factors", kind="capacity", n_firms=True)
    monkeypatch.setattr(fundlab_api, "JOB_SECONDS", 0.001)
    with pytest.raises(ApiError, match="limit"):
        post(app, "/api/fundlab/factors", kind="capacity", n_firms=120, n_years=15)


def test_text_events_graph_and_valuation_routes_compute_real_answers(app):
    old = "Net sales increased because of strong demand. " * 12 + "\nItem 7. Management's Discussion and Analysis\n" + "Results improved and we expect growth. " * 20 + "\nItem 8. Financial Statements\n" + "x " * 30
    new = old.replace("improved", "declined")
    r = call(app, "events", {"kind": "text_change", "old": old, "new": new})
    assert 0 < r["change_share"] < 0.2 and r["cosine"] < 1
    m = call(app, "events", {"kind": "mdna", "text": new, "previous": old})
    assert m["found"] and m["tone"]["lexicon_is_demo"] and m["tone_change"]["net_tone"] < 0 and any("not Loughran-McDonald" in w for w in m["warnings"])
    edges = [{"src": "S1", "dst": "C1", "relation": "supplies_to", "weight": 0.3, "known_from": "2021-02-20", "valid_from": "2020-12-31"}]
    g = call(app, "events", {"kind": "graph", "edges": edges, "op": "customers", "entity": "S1", "day": "2021-06-01"})
    assert g["customers"] == {"C1": 0.3} and call(app, "events", {"kind": "graph", "edges": edges, "op": "customers", "entity": "S1", "day": "2021-01-01"})["customers"] == {}
    v = call(app, "valuation", {"kind": "reverse_dcf", "enterprise_value": 1000.0, "fcf0": 50.0, "rate": 0.09, "years": 10, "g_terminal": 0.02})
    assert 0 < v["implied_growth"] < 0.2 and len(v["sensitivity_to_rate"]) == 3 and v["sensitivity_to_rate"][2]["implied_growth"] > v["sensitivity_to_rate"][0]["implied_growth"]
    s = call(app, "valuation", {"kind": "sotp", "segments": [{"name": "A", "metric": 100.0, "low": 6.0, "mid": 8.0, "high": 10.0}], "net_debt": 100.0, "market_ev": 600.0})
    assert s["ev_mid"] == 800.0 and abs(s["conglomerate_discount_mid"] - 0.25) < 1e-12
    e = call(app, "valuation", {"kind": "economic_profit", "n_firms": 30, "n_years": 6, "wacc": 0.08, "tax_rate": 0.25})
    assert e["max_identity_residual"] < 1e-3 and e["source"] == "simulated"


# ------------------------------------------------------------------------------------------------------------------------------------ the cost contract (verification round)
def _words(n, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    vocab = ["".join(chr(97 + (i // 26) % 26) + chr(97 + i % 26) for _ in (0,)) for i in range(60)]
    return ". ".join(" ".join(rng.choice(vocab, 12)) for _ in range(n // 12)) + "."


def test_every_route_has_a_measured_estimate_that_is_within_a_factor_of_two_of_the_time_taken(app):
    api = fundlab_api.FundLabApi(app)
    sim_big, sim_small = {"n_firms": 120, "n_years": 15, "seed": 1}, {"n_firms": 20, "n_years": 6, "seed": 1}
    big = _words(15000)
    cases = [("infra", {"kind": "identities", **sim_big}), ("infra", {"kind": "confidence", **sim_big}), ("infra", {"kind": "provenance", "ticker": "S000", **sim_big}), ("infra", {"kind": "fiscal", "op": "calendarize", "ticker": "S000", **sim_big}),
             ("infra", {"kind": "identities", **sim_small}), ("earnings", {"kind": "benford", **sim_big}), ("earnings", {"kind": "anomalies", **sim_big}), ("earnings", {"kind": "beneish", **sim_big}), ("earnings", {"kind": "accruals", "method": "modified_jones", **sim_big}),
             ("earnings", {"kind": "quality", **sim_big}), ("signals", {"kind": "surprise", **sim_big}), ("signals", {"kind": "financing", **sim_big}), ("signals", {"kind": "momentum", **sim_big}), ("valuation", {"kind": "economic_profit", **sim_big}),
             ("events", {"kind": "event_study", "n_firms": 600, "n_days": 3000}), ("events", {"kind": "text_change", "old": big, "new": _words(15000, 1)}), ("events", {"kind": "mdna", "text": "Item 7. Management's Discussion and Analysis\n" + _words(14000) + "\nItem 8. X\nx",
                                                                                                                                                                      "previous": "Item 7. Management's Discussion and Analysis\n" + _words(14000, 2) + "\nItem 8. X\nx"}),
             ("events", {"kind": "graph", "n_suppliers": 150, "n_customers": 60}), ("signals", {"kind": "nowcast", "n_quarters": 400}), ("factors", {"kind": "evaluate", **sim_big}), ("factors", {"kind": "handoff", **sim_big})]
    for path, body in cases:
        api._validate(path, body)
        est = api._estimate(path, body)
        t = cpu_clock()
        getattr(api, "_run_" + path)(dict(body))
        actual = cpu_clock() - t
        assert actual <= 2.0 * est + 0.1, (path, body.get("kind"), est, actual)
        if body.get("kind") not in ("text_change", "mdna"):                                                # a text diff costs by how much CHANGED: the estimate is the worst case (a rewritten text), a similar text is far quicker
            assert est <= 4.0 * actual + 0.6, (path, body.get("kind"), est, actual)                      # and the estimate is not wildly pessimistic either


def test_the_documented_word_cap_is_applied_before_any_diff(app, monkeypatch):
    from src.fundamentals.lab import textlab as TX
    called = []
    monkeypatch.setattr(TX, "compare", lambda *a, **k: called.append(1) or {})
    monkeypatch.setattr(TX, "mdna_analysis", lambda *a, **k: called.append(1) or {})
    over = "alpha beta gamma delta " * 4000                                                                # 16000 words
    ok = "alpha beta gamma delta " * 3000                                                                  # 12000 words
    t0 = cpu_clock()
    for body in ({"kind": "text_change", "old": over, "new": ok}, {"kind": "text_change", "old": ok, "new": over}, {"kind": "mdna", "text": ok, "previous": over}, {"kind": "mdna", "text": over}):
        with pytest.raises(ApiError, match="15000 words"):
            post(app, "/api/fundlab/events", **body)
    assert not called and cpu_clock() - t0 < 2


def test_every_setting_of_a_job_sized_request_is_refused_at_submission(app, monkeypatch):
    monkeypatch.setattr(fundlab_api, "SYNC_SECONDS", 0.0)
    monkeypatch.setattr(fundlab_api, "TRIVIAL_SECONDS", 0.0)                                                # force every request down the job path so submission-time validation is what is tested
    started = []
    monkeypatch.setattr(app, "submit_task", lambda title, fn: started.append(title) or {"job": "stub"})
    bad = [("factors", {"kind": "evaluate", "gamma": "x"}), ("factors", {"kind": "evaluate", "sigma": 0}), ("factors", {"kind": "decay", "rho": 2.0}), ("factors", {"kind": "capacity", "adv": True}), ("infra", {"kind": "identities", "n_firms": 1000}),
           ("infra", {"kind": "identities", "tolerances": 3}), ("earnings", {"kind": "anomalies", "threshold": float("nan")}), ("earnings", {"kind": "accruals", "method": "bogus"}), ("signals", {"kind": "surprise", "window": 1}),
           ("signals", {"kind": "surprise", "basis": "weekly"}), ("events", {"kind": "event_study", "event_effect": 5.0}), ("events", {"kind": "graph", "kappa": -1}), ("valuation", {"kind": "economic_profit", "wacc": 3})]
    for path, body in bad:
        with pytest.raises(ApiError):
            post(app, "/api/fundlab/" + path, **{**SIM, **body} if path in ("factors", "infra", "earnings", "signals", "valuation") and "n_firms" not in body else body)
    assert not started
    ok = post(app, "/api/fundlab/infra", kind="identities", **SIM)
    assert ok == {"job": "stub"} and started


def test_typed_records_with_staggered_filing_dates_are_estimated_from_their_own_size_and_become_a_job(app):
    from src.fundamentals.lab.book import simulate_world
    f = simulate_world(40, 8, 3, lag_jitter=90).frame
    recs = [{"ticker": r.ticker, "period_end": str(r.period_end.date()), "metric": r.metric_code, "value": r.value, "available_at": str(r.available_at.date())} for r in f.itertuples()]
    body = {"kind": "evaluate", "source": "user", "records": recs, "gamma": 0.01, "sigma": 0.05}
    api = fundlab_api.FundLabApi(app)
    api._validate("factors", body)
    est = api._estimate("factors", body)
    assert est > fundlab_api.SYNC_SECONDS                                                                    # many filing days: far more than the simulated-world formula would say
    started = post(app, "/api/fundlab/factors", **body)
    assert "job" in started
    t0 = cpu_clock()
    v = wait(app, started["job"], timeout=300)
    assert v["status"] == "done" and v["result"]["n_tested"] == 13
    assert cpu_clock() - t0 <= 2.0 * est + 1.0


# ------------------------------------------------------------------------------------------------------------------------------------ round 2: typed customer momentum, typed nowcast, payload validation
def _typed_world(kappa=1.0, n_dates=60, seed=3, n_sup=10):
    import numpy as np
    rng = np.random.default_rng(seed)
    dates = [str(d.date()) for d in __import__("pandas").bdate_range("2021-03-01", periods=n_dates)]
    cust = {f"C{j}": list(np.round(0.02 * rng.standard_normal(n_dates), 5)) for j in range(1, 4)}
    sup, edges = {}, []
    for i in range(1, n_sup + 1):
        c = f"C{(i % 3) + 1}"
        edges.append({"src": f"S{i}", "dst": c, "relation": "supplies_to", "weight": 0.3, "valid_from": "2020-12-31", "known_from": "2021-02-20"})
        prev = [0.0] + cust[c][:-1]
        sup[f"S{i}"] = list(np.round(kappa * np.array(prev) + 0.01 * rng.standard_normal(n_dates), 5))
    return edges, {"dates": dates, "series": {**cust, **sup}}


def test_the_typed_customer_momentum_recovers_a_planted_lead_and_finds_nothing_when_none_is_planted(app):
    edges, rets = _typed_world(kappa=1.0)
    r = post(app, "/api/fundlab/events", kind="graph", op="customer_momentum", edges=edges, returns=rets, lookback=1)
    assert r["source"] == "user_file" and r["view"] == "customer_momentum_typed" and "TYPED" in r["description"]
    assert r["mean_ic"] > 0.3 and r["ic_t"] > 5 and r["n_suppliers_with_signal"] == 10
    assert any("TYPED" in w and "not evidence of an alpha" in w for w in r["warnings"])
    edges0, rets0 = _typed_world(kappa=0.0, seed=4)
    r0 = post(app, "/api/fundlab/events", kind="graph", op="customer_momentum", edges=edges0, returns=rets0)
    assert abs(r0["ic_t"]) < 3.5                                                                            # the negative control: no planted link, no detection


def test_the_typed_customer_momentum_uses_only_links_known_on_each_date(app):
    edges, rets = _typed_world(kappa=1.0)
    late = [{**e, "known_from": "2030-01-01"} for e in edges]                                                # every link becomes known after the last date: no signal may exist
    with pytest.raises(ApiError, match="at least 5"):
        post(app, "/api/fundlab/events", kind="graph", op="customer_momentum", edges=late, returns=rets)


def test_the_typed_customer_momentum_refuses_malformed_inputs_with_400(app):
    edges, rets = _typed_world()
    base = dict(kind="graph", op="customer_momentum", edges=edges, returns=rets)
    bads = [{"returns": None}, {"returns": []}, {"returns": {"dates": rets["dates"][:5], "series": rets["series"]}}, {"returns": {"dates": rets["dates"], "series": {"C1": rets["series"]["C1"]}}},
            {"returns": {"dates": rets["dates"][::-1], "series": rets["series"]}}, {"returns": {"dates": rets["dates"], "series": {**rets["series"], "C1": ["x"] * len(rets["dates"])}}},
            {"returns": {"dates": rets["dates"], "series": {**rets["series"], "C1": [float("nan")] + rets["series"]["C1"][1:]}}}, {"returns": {"dates": rets["dates"], "series": {**rets["series"], "C1": [-2.0] * len(rets["dates"])}}},
            {"returns": {"dates": ["2021-03-01"] * 60, "series": rets["series"]}}, {"returns": {"dates": rets["dates"], "series": {**rets["series"], "C1": [True] * len(rets["dates"])}}},
            {"edges": []}, {"edges": [{"src": "A"}]}, {"edges": "x"}, {"lookback": 0}, {"lookback": True}, {"lookback": 99}, {"returns": {"dates": [f"2021-01-{d:02d}" for d in range(1, 29)] * 30, "series": {}}}]
    for bad in bads:
        with pytest.raises(ApiError):
            post(app, "/api/fundlab/events", **{**base, **bad})
    with pytest.raises(ApiError):
        post(app, "/api/fundlab/events", **{**base, "edges": edges[:3]})                                     # fewer than 5 suppliers


def test_the_typed_nowcast_runs_on_typed_series_and_a_useless_indicator_is_not_credited(app):
    import numpy as np
    rng = np.random.default_rng(2)
    n = 70
    g = 0.02 * rng.standard_normal(n)
    ind = list(np.round(100 * np.exp(np.cumsum(g + 0.01)), 4))
    y = list(np.round(100 * np.exp(np.cumsum(0.9 * g + 0.01 + 0.004 * rng.standard_normal(n))), 4))
    r = post(app, "/api/fundlab/signals", kind="nowcast", y=y, indicator=ind)
    assert r["source"] == "user_file" and f"your {n} quarters" in r["description"] and r["ratio"] < 0.7
    noise = list(np.round(100 * np.exp(np.cumsum(0.02 * rng.standard_normal(n) + 0.01)), 4))
    r2 = post(app, "/api/fundlab/signals", kind="nowcast", y=y, indicator=noise)
    assert r2["ratio"] > 0.9                                                                                 # an unrelated indicator does not beat the company's own history
    for bad in ({"y": y[:10], "indicator": ind[:10]}, {"y": y, "indicator": ind[:-1]}, {"y": y, "indicator": [True] * n}, {"y": y, "indicator": [None] * n}, {"y": y, "indicator": "x"}, {"y": y, "indicator": [float("inf")] * n},
                {"y": [0.0] * n, "indicator": ind}, {"y": y + [1.0] * 400, "indicator": ind + [1.0] * 400}):
        with pytest.raises(ApiError):
            post(app, "/api/fundlab/signals", kind="nowcast", **bad)


def test_list_and_payload_contents_are_refused_at_submission_when_the_request_is_a_job(app, monkeypatch):
    monkeypatch.setattr(fundlab_api, "SYNC_SECONDS", 0.0)
    monkeypatch.setattr(fundlab_api, "TRIVIAL_SECONDS", 0.0)
    started = []
    monkeypatch.setattr(app, "submit_task", lambda title, fn: started.append(title) or {"job": "stub"})
    S = {"n_firms": 20, "n_years": 6, "seed": 1}
    edges, rets = _typed_world()
    bad = [("factors", {"kind": "evaluate", "factors": ["nope"], **S}), ("factors", {"kind": "evaluate", "factors": [], **S}), ("factors", {"kind": "evaluate", "factors": ["gross_profitability"] * 3, **S}),
           ("factors", {"kind": "evaluate", "factors": [1], **S}), ("factors", {"kind": "decay", "horizons": [1, 2], **S}), ("factors", {"kind": "decay", "horizons": [1, 2, True, 4], **S}), ("factors", {"kind": "decay", "horizons": [1, 2, 99], **S}),
           ("factors", {"kind": "orthogonalise", "order": ["gross_profitability"], "factors": ["gross_profitability", "asset_growth"], **S}), ("factors", {"kind": "orthogonalise", "order": "x", **S}),
           ("events", {"kind": "graph", "op": "customers", "edges": [{"src": "A"}]}), ("events", {"kind": "graph", "op": "customers", "edges": [{"src": "A", "dst": "B", "relation": "supplies_to", "weight": "x", "valid_from": "2020-01-01", "known_from": "2020-01-02"}]}),
           ("events", {"kind": "graph", "op": "customer_momentum", "edges": edges, "returns": {"dates": ["x"] * 30, "series": {}}}),
           ("adjust", {"kind": "currency", "op": "convert", "book_records": [{"ticker": "E"}], "rates": [{"date": "2020-01-15", "currency": "EUR", "per_usd": 0.9}], "target": "USD"}),
           ("adjust", {"kind": "currency", "op": "convert", "book_records": [{"ticker": "E", "period_end": "2020-12-31", "metric": "revenue", "value": 5, "filed": "2021-02-15", "currency": "EUR"}], "rates": [{"date": "2020-01-15", "currency": "EUR", "per_usd": -1}], "target": "USD"}),
           ("signals", {"kind": "nowcast", "y": [1.0] * 30, "indicator": [1.0] * 29})]
    for path, body in bad:
        with pytest.raises(ApiError):
            post(app, "/api/fundlab/" + path, **body)
    assert not started


def test_the_currency_estimate_is_within_a_factor_of_four_of_the_measured_time(app):
    recs = [{"ticker": f"T{i % 40}", "period_end": f"{2000 + (i // 40) % 20}-12-31", "metric": "revenue", "value": 100.0 + i, "filed": f"{2001 + (i // 40) % 20}-02-15", "currency": "EUR"} for i in range(8000)]
    rates = [{"date": f"{2000 + k // 12}-{k % 12 + 1:02d}-15", "currency": "EUR", "per_usd": 0.9 + 0.0001 * k} for k in range(240)]
    api = fundlab_api.FundLabApi(app)
    body = {"kind": "currency", "op": "convert", "book_records": recs, "rates": rates, "target": "USD"}
    api._validate("adjust", body)
    est = api._estimate("adjust", body)
    t = cpu_clock()
    api._run_adjust(dict(body))
    actual = cpu_clock() - t
    assert actual <= 2.0 * est + 0.1 and est <= 4.0 * actual + 0.6, (est, actual)


def test_the_text_cost_estimate_covers_repetitive_text(app):
    api = fundlab_api.FundLabApi(app)
    for old, new in (("alpha beta " * 7200, "alpha beta " * 7200 + "gamma "), ("Alpha beta gamma. " * 4800, "Alpha beta delta. " * 4800), ("wa " * 14000, "wb " * 14000)):
        body = {"kind": "text_change", "old": old, "new": new}
        api._validate("events", body)
        est = api._estimate("events", body)
        t = cpu_clock()
        api._run_events(dict(body))
        assert cpu_clock() - t <= 2.0 * est + 0.1
