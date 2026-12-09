"""Independent verification of /api/fundlab/*: strict JSON typing on every key of every route, a randomised garbage fuzz that must only ever produce a 400, caps before allocation, the job path and the cost estimates, and
the guarantee that no route can commit a signal to the prospective ledger. Heavy valid requests are never executed here (the job submitter is stubbed in the fuzzes)."""

from __future__ import annotations

import json
import math
import random
import time

import numpy as np
import pytest

from src.webapp import fundlab_api as FA
from src.webapp.api import ApiError
from tests.test_fund_api import make_app, post

SIM = {"n_firms": 20, "n_years": 6, "seed": 1}
ROUTES = {"infra": FA.FundLabApi.INFRA_KEYS, "adjust": FA.FundLabApi.ADJUST_KEYS, "earnings": FA.FundLabApi.EARN_KEYS, "signals": FA.FundLabApi.SIG_KEYS, "factors": FA.FundLabApi.FACT_KEYS,
          "valuation": FA.FundLabApi.VAL_KEYS, "events": FA.FundLabApi.EVENT_KEYS}
# keys that are plain numbers on each route (a boolean, string, null, NaN, infinity, list or object must be refused)
NUMERIC = {"infra": ["n_firms", "n_years", "seed", "manipulators", "manip_start", "manip_size", "default_lag_days", "year_end_month", "limit"],
           "adjust": ["price", "shares", "drift_tolerance", "tolerance", "v0", "v1", "rate0", "rate1", "ni", "change_in_equity", "avg", "opening", "closing", "n_firms", "n_years"],
           "earnings": ["n_firms", "n_years", "seed", "manipulators", "manip_start", "manip_size", "digits", "threshold", "fdr", "min_peers", "min_group", "min_obs", "min_years", "limit"],
           "signals": ["n_firms", "n_years", "seed", "window", "min_obs", "min_group", "lookback_days", "min_train", "coef", "n_quarters", "limit"],
           "factors": ["n_firms", "n_years", "seed", "gamma", "sigma", "persistence", "alpha", "n_dates", "rho", "sigma_daily", "adv", "impact", "linear_cost", "limit"],
           "valuation": ["equity_value", "debt_value", "tax_rate", "cost_of_debt", "cost_of_equity", "risk_free", "beta", "equity_risk_premium", "wacc", "nopat", "invested_capital", "enterprise_value", "fcf0", "rate", "years",
                         "g_terminal", "price", "shares", "net_debt", "minority", "corporate_cost", "corporate_multiple", "market_ev", "limit"],
           "events": ["n_firms", "n_days", "event_effect", "seed", "est_start", "est_end", "win_start", "win_end", "event_variance_mult", "cutoff_hour", "depth", "hops", "n_suppliers", "n_customers", "kappa", "lookback"]}
BASE = {"infra": {"kind": "identities", **SIM}, "adjust": {"kind": "currency", "op": "growth", "v0": 100, "v1": 110, "rate0": 1.1, "rate1": 1.21}, "earnings": {"kind": "beneish", **SIM},
        "signals": {"kind": "surprise", **SIM}, "factors": {"kind": "evaluate", **SIM}, "valuation": {"kind": "reverse_dcf", "enterprise_value": 1000.0, "fcf0": 50.0},
        "events": {"kind": "event_study", "n_firms": 30, "n_days": 500}}
BAD = (True, False, "5", "", None, float("nan"), float("inf"), -float("inf"), [1], {"a": 1}, 10 ** 30, -1e308)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    return make_app(tmp_path_factory.mktemp("vfl"))


@pytest.fixture()
def no_jobs(monkeypatch, app):
    """Valid-looking garbage must never start real work: a long request becomes a stub job."""
    started = []
    monkeypatch.setattr(app, "submit_task", lambda title, fn: started.append(title) or {"job": "stub"})
    return started


def only_400(app, path, body):
    """A request may be answered or refused with ApiError (a 400); every other exception would be a 500."""
    try:
        r = post(app, "/api/fundlab/" + path, **body)
    except ApiError:
        return "refused"
    except Exception as e:                                                                    # noqa: BLE001
        pytest.fail(f"/{path} {json.dumps(body, default=str)[:200]} -> {type(e).__name__}: {e}")
    json.dumps(r, allow_nan=False, default=str)
    return "answered"


S2 = {"n_firms": 20, "n_years": 6, "seed": 1}
EDGE = [{"src": "a", "dst": "b", "relation": "supplies_to", "weight": 0.2, "known_from": "2020-01-01"}]
# (route, a valid body that CONSUMES the settings listed, settings that must be strict numbers there)
CASES = [
    ("infra", {"kind": "identities", **S2}, ["n_firms", "n_years", "seed", "manipulators", "manip_start", "manip_size", "limit"]),
    ("infra", {"kind": "summary", "source": "user", "records": [{"ticker": "A", "period_end": "2020-12-31", "metric": "revenue", "value": 1.0}]}, ["default_lag_days"]),
    ("infra", {"kind": "fiscal", "op": "align", "period_end": "2020-09-26"}, ["year_end_month"]),
    ("adjust", {"kind": "currency", "op": "growth", "v0": 100, "v1": 110, "rate0": 1.1, "rate1": 1.21}, ["v0", "v1", "rate0", "rate1"]),
    ("adjust", {"kind": "currency", "op": "translation", "ni": 50, "change_in_equity": 450, "avg": 0.9, "opening": 0.88, "closing": 0.95}, ["ni", "change_in_equity", "avg", "opening", "closing"]),
    ("adjust", {"kind": "actions", "op": "market_cap", "price": 10.0, "price_day": "2021-12-31", "shares": 100.0, "shares_period_end": "2020-12-31"}, ["price", "shares"]),
    ("earnings", {"kind": "beneish", **S2}, ["n_firms", "n_years", "seed", "manipulators", "manip_start", "manip_size", "limit"]),
    ("earnings", {"kind": "anomalies", **S2}, ["threshold", "fdr", "min_peers"]), ("earnings", {"kind": "benford", **S2}, ["digits"]),
    ("earnings", {"kind": "accruals", "method": "modified_jones", **S2}, ["min_group"]), ("earnings", {"kind": "dechow_dichev", "ticker": "S000", **S2}, ["min_obs"]),
    ("earnings", {"kind": "quality", **S2}, ["min_years"]),
    ("signals", {"kind": "surprise", **S2}, ["window", "min_obs"]), ("signals", {"kind": "financing", **S2}, ["min_group"]),
    ("signals", {"kind": "nowcast"}, ["coef", "n_quarters", "min_train", "seed"]),
    ("signals", {"kind": "revisions", "day": "2022-07-15", "estimates": [{"ticker": "A", "target_period_end": "2022-12-31", "estimate_date": "2022-01-10", "consensus": 2.0}]}, ["lookback_days"]),
    ("factors", {"kind": "evaluate", **S2}, ["n_firms", "n_years", "seed", "gamma", "sigma", "persistence", "alpha", "n_dates"]),
    ("factors", {"kind": "decay", **S2}, ["rho"]), ("factors", {"kind": "capacity", **S2}, ["sigma_daily", "adv", "impact", "linear_cost"]),
    ("valuation", {"kind": "reverse_dcf", "enterprise_value": 1000.0, "fcf0": 50.0}, ["enterprise_value", "fcf0", "rate", "years", "g_terminal"]),
    ("valuation", {"kind": "wacc", "equity_value": 600.0, "debt_value": 400.0, "cost_of_equity": 0.1}, ["equity_value", "debt_value", "tax_rate", "cost_of_debt"]),
    ("valuation", {"kind": "wacc", "equity_value": 600.0, "risk_free": 0.03, "beta": 1.0, "equity_risk_premium": 0.05}, ["risk_free", "beta", "equity_risk_premium"]),
    ("valuation", {"kind": "economic_profit", **S2}, ["wacc", "limit"]),
    ("valuation", {"kind": "sotp", "segments": [{"name": "A", "metric": 10, "low": 5, "mid": 6, "high": 7}]}, ["net_debt", "minority", "corporate_cost"]),
    ("events", {"kind": "event_study", "n_firms": 30, "n_days": 500}, ["n_firms", "n_days", "event_effect", "seed", "est_start", "est_end", "win_start", "win_end", "event_variance_mult", "cutoff_hour"]),
    ("events", {"kind": "graph", "n_suppliers": 10, "n_customers": 5}, ["n_suppliers", "n_customers", "kappa", "lookback", "seed"]),
    ("events", {"kind": "graph", "edges": EDGE, "entity": "a", "op": "neighbours"}, ["depth"]),
    ("events", {"kind": "graph", "edges": EDGE, "entity": "a", "op": "propagate", "shock": {"b": 1.0}}, ["hops"]),
]


def test_every_numeric_setting_that_a_request_uses_refuses_non_numbers_and_never_errors(app, no_jobs):
    n = 0
    for path, base, keys in CASES:
        for key in keys:
            assert key in ROUTES[path], (path, key)
            for bad in BAD:
                outcome = only_400(app, path, dict(base) | {key: bad})
                n += 1
                if bad is None and key in ("default_lag_days", "year_end_month", "cost_of_equity", "risk_free", "beta", "equity_risk_premium"):
                    continue                                                                     # an explicit null may mean "not given" for these optional settings
                assert outcome == "refused", (path, base.get("kind"), key, repr(bad))
    assert n > 1000


def test_a_setting_that_the_chosen_analysis_does_not_use_is_silently_ignored_even_when_it_is_junk(app, no_jobs):
    """OBSERVATION (not a failure): a request is validated only for the settings of its own analysis; `rho: true` on an `evaluate` request, for instance, is accepted. Recorded so the contract is explicit."""
    assert only_400(app, "factors", {"kind": "evaluate", **S2, "rho": True}) == "answered"
    assert only_400(app, "earnings", {"kind": "beneish", **S2, "digits": "x"}) == "answered"


@pytest.mark.parametrize("path", sorted(ROUTES))
def test_unknown_settings_and_non_object_bodies_are_refused(app, no_jobs, path):
    assert only_400(app, path, {**BASE[path], "no_such_setting": 1}) == "refused"
    for body in ([], "x", 3, None):
        try:
            app.extra_post["/api/fundlab/" + path](body)
        except ApiError:
            continue
        pytest.fail(f"/{path} accepted a non-object body {body!r}")


def _junk(rng, depth=0):
    kinds = ["int", "float", "str", "bool", "none", "list", "dict", "big", "nan", "date", "kind"]
    k = rng.choice(kinds if depth < 2 else kinds[:6] + ["date", "kind"])
    if k == "int":
        return rng.choice([-1, 0, 1, 2, 3, 7, 30, 400, 10 ** 12])
    if k == "float":
        return rng.choice([0.0, -0.5, 0.05, 0.9, 1.0, 1e-12, 1e300, 123456.789])
    if k == "str":
        return rng.choice(["", "x", "AAPL", "S000", "2020-01-01", "é中", "A" * 5000, "revenue", "1e5"])
    if k == "bool":
        return rng.random() < 0.5
    if k == "none":
        return None
    if k == "list":
        return [_junk(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    if k == "dict":
        return {rng.choice(["a", "ticker", "period_end", "metric", "value", "filed", "date", "ratio", "segment", "src", "dst"]): _junk(rng, depth + 1) for _ in range(rng.randint(0, 4))}
    if k == "big":
        return 10 ** 400 if rng.random() < 0.5 else -(10 ** 400)
    if k == "nan":
        return rng.choice([float("nan"), float("inf")])
    if k == "date":
        return rng.choice(["2020-12-31", "1900-01-01", "2100-12-31", "2020-13-45", "not a date"])
    return rng.choice(["summary", "identities", "evaluate", "beneish", "reverse_dcf", "graph", "text_change", "mdna", "currency", "segments", "actions", "convert", "peers", "nowcast"])


def test_randomised_garbage_over_every_key_of_every_route_only_ever_gives_a_400(app, no_jobs):
    rng = random.Random(20260101)
    counts = {"answered": 0, "refused": 0}
    for _ in range(700):
        path = rng.choice(sorted(ROUTES))
        keys = rng.sample(sorted(ROUTES[path]), rng.randint(1, 5))
        body = {k: _junk(rng) for k in keys}
        if rng.random() < 0.6:
            body["kind"] = rng.choice(["summary", "identities", "confidence", "provenance", "fiscal", "beneish", "benford", "anomalies", "accruals", "dechow_dichev", "quality", "surprise", "financing", "momentum",
                                        "revisions", "nowcast", "evaluate", "orthogonalise", "decay", "capacity", "handoff", "definitions", "wacc", "economic_profit", "reverse_dcf", "peers", "sotp", "segments",
                                        "event_study", "text_change", "mdna", "graph", "standards", "currency", "actions", "jurisdictions"]) if "kind" in ROUTES[path] else None
            if body["kind"] is None:
                del body["kind"]
        counts[only_400(app, path, body)] += 1
    assert counts["refused"] > 300 and counts["answered"] > 5


def test_typed_record_garbage_in_the_records_routes_never_becomes_a_500(app, no_jobs):
    rng = random.Random(7)
    good = {"ticker": "A", "period_end": "2020-12-31", "metric": "revenue", "value": 1.0, "filed": "2021-02-01"}
    for _ in range(300):
        r = dict(good)
        for k in rng.sample(list(good), rng.randint(1, 3)):
            r[k] = _junk(rng, 1)
        recs = [good, r] if rng.random() < 0.8 else [r]
        for path, extra in (("infra", {"kind": "summary"}), ("earnings", {"kind": "beneish"}), ("signals", {"kind": "momentum"}), ("valuation", {"kind": "economic_profit"}),
                            ("adjust", {"kind": "segments", "op": "concentration", "ticker": "A"}), ("adjust", {"kind": "currency", "op": "convert", "rates": [r], "book_records": recs}),
                            ("events", {"kind": "graph", "edges": [r], "entity": "A"})):
            only_400(app, path, {**extra, "source": "user", "records": recs} if path not in ("adjust", "events") else {**extra, "records": recs})


def test_the_numbers_that_come_back_are_strict_json_for_every_valid_request(app):
    for path, body in (("infra", {"kind": "confidence", **SIM}), ("earnings", {"kind": "beneish", "manipulators": 3, **SIM}), ("signals", {"kind": "financing", **SIM}), ("valuation", {"kind": "economic_profit", **SIM}),
                       ("infra", {"kind": "provenance", "ticker": "S000", **SIM})):
        r = post(app, "/api/fundlab/" + path, **body)
        text = json.dumps(r, allow_nan=False)
        assert "NaN" not in text and "Infinity" not in text and r["source"] == "simulated"


# ---------------------------------------------------------------------------------------------------------------------------------------- caps
def test_caps_are_enforced_before_anything_is_built_and_answer_quickly(app, no_jobs):
    one = {"ticker": "A", "period_end": "2020-12-31", "metric": "revenue", "value": 1.0, "filed": "2021-02-01"}
    cases = [("infra", {"kind": "summary", "source": "user", "records": [one] * (FA.CAPS["records"] + 1)}), ("infra", {"kind": "summary", "n_firms": FA.CAPS["n_firms"] + 1}),
             ("infra", {"kind": "summary", "n_years": FA.CAPS["n_years"] + 1}), ("events", {"kind": "event_study", "n_firms": 601}), ("events", {"kind": "event_study", "n_days": 3001}),
             ("events", {"kind": "graph", "n_suppliers": 151}), ("events", {"kind": "text_change", "old": "a " * 200001, "new": "b"}), ("events", {"kind": "graph", "edges": [{"src": "a", "dst": "b", "relation": "supplies_to", "known_from": "2020-01-01"}] * (FA.CAPS["links"] + 1), "entity": "a"}),
             ("adjust", {"kind": "currency", "op": "convert", "rates": [{"date": "2020-01-01", "currency": "EUR", "per_usd": 1.0}] * (FA.CAPS["fx_rows"] + 1), "book_records": [one]}),
             ("signals", {"kind": "revisions", "day": "2020-01-01", "estimates": [{}] * (FA.CAPS["estimates"] + 1)}), ("valuation", {"kind": "peers", "peers": [{"multiple": 1.0}] * (FA.CAPS["peers"] + 1)}),
             ("valuation", {"kind": "sotp", "segments": [{}] * (FA.CAPS["segments"] + 1)}), ("signals", {"kind": "nowcast", "y": [1.0] * 401, "indicator": [1.0] * 401})]
    for path, body in cases:
        t = time.time()
        with pytest.raises(ApiError):
            post(app, "/api/fundlab/" + path, **body)
        assert time.time() - t < 3.0, (path, list(body))


def test_the_documented_text_cap_is_applied_before_the_quadratic_word_diff(app, monkeypatch):
    """CAPS['text_words'] is 15000 in the catalogue, but the route only limits characters (400000) and the library 40000 words; the difflib word diff is super-linear (measured: 2000 words 1 s, 8000 words 25 s,
    20000 words 111 s on a 50-word vocabulary) and the route has no job path or estimate: one request can hold a worker for minutes."""
    from src.fundamentals.lab import textlab as TX
    called = []
    monkeypatch.setattr(TX, "compare", lambda *a, **k: called.append(1) or {"cosine": 1.0})
    big = "alpha beta gamma delta " * 5000                                                                 # 20000 words
    try:
        post(app, "/api/fundlab/events", kind="text_change", old=big, new=big)
    except ApiError:
        pass
    assert not called and FA.CAPS["text_words"] == 15000


test_the_documented_text_cap_is_applied_before_the_quadratic_word_diff = pytest.mark.xfail(strict=True, reason="DEFECT: the 15000-word cap listed in CAPS is not enforced by the text_change route; the word diff is quadratic "
                                                                                                         "and runs synchronously (8000 words ~25 s, 20000 words ~111 s measured)")(test_the_documented_text_cap_is_applied_before_the_quadratic_word_diff)


def test_mdna_with_a_previous_report_hits_the_same_quadratic_word_diff_as_text_change():
    """OBSERVATION with a measurement: the MD&A route is linear in the words of one report (6000 words: 0.03 s) but with `previous` it runs the same difflib diff as text_change (6000 words each: about 15 s measured,
    3000 words: 3.4 s) synchronously. Asserted here at a size that stays cheap: the diff dominates and grows super-linearly."""
    import numpy as np
    from src.fundamentals.lab import textlab as TX
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(50)]
    mk = lambda n: "Item 7. Management's Discussion and Analysis\n" + " ".join(rng.choice(vocab, n)) + ". Closing sentence of the section here.\nItem 8. Financial Statements\nx"
    t = {}
    for n in (600, 2400):
        a, b = mk(n), mk(n)
        t0 = time.time()
        TX.mdna_analysis(b, None, a)
        t[n] = time.time() - t0
    assert t[2400] > 6 * t[600]                                                                        # a fourfold longer text costs more than sixfold: quadratic, not linear


# ---------------------------------------------------------------------------------------------------------------------------------------- the ledger and the job path
def test_no_route_can_commit_to_the_ledger_register_a_signal_or_leave_a_file(app, monkeypatch, tmp_path):
    from src.alphalab import lifecycle, registry
    calls = []
    monkeypatch.setattr(lifecycle, "commit_signal", lambda *a, **k: calls.append("commit") or {})
    monkeypatch.setattr(registry.SignalRegistry, "register", lambda *a, **k: calls.append("register") or {})
    r = post(app, "/api/fundlab/factors", kind="handoff", **SIM)
    assert r["dry_run"] is True and r["pit_check"]["ok"] and r["source"] == "simulated" and "SIMULATED" in r["description"] and "never enter the prospective ledger" in r["note"]
    for k in ("evaluate", "orthogonalise", "capacity", "decay"):
        post(app, "/api/fundlab/factors", kind=k, **SIM)
    assert calls == []


def test_a_long_request_with_an_invalid_secondary_setting_is_refused_at_submission_not_after_a_job_starts(app, monkeypatch):
    """With the synchronous budget forced to zero every request would become a job: an invalid setting that the estimator does not look at (here gamma) must still be a 400 at submission."""
    monkeypatch.setattr(FA, "SYNC_SECONDS", 0.0)
    started = []
    monkeypatch.setattr(app, "submit_task", lambda title, fn: started.append(title) or {"job": "stub"})
    with pytest.raises(ApiError):
        post(app, "/api/fundlab/factors", kind="evaluate", gamma="not a number", **SIM)
    assert not started


test_a_long_request_with_an_invalid_secondary_setting_is_refused_at_submission_not_after_a_job_starts = pytest.mark.xfail(strict=True, reason="DEFECT (minor): _est_factors validates only kind, n_firms, n_years and factors; every other setting "
                                                                                                                              "(gamma, sigma, horizons, rho ...) is validated inside the job, so a request that is long enough to be a job is accepted and fails later")(test_a_long_request_with_an_invalid_secondary_setting_is_refused_at_submission_not_after_a_job_starts)


def test_the_cost_estimate_of_the_factor_route_is_within_a_factor_of_two_of_the_measured_time_on_simulated_worlds(app):
    api = FA.FundLabApi(app)
    for n, y in ((20, 6), (50, 10)):
        body = {"kind": "evaluate", "n_firms": n, "n_years": y, "seed": 2}
        est = api._est_factors(dict(body))
        t = time.time()
        post(app, "/api/fundlab/factors", **body)
        actual = time.time() - t
        assert actual <= 2.0 * max(est, 0.5), (n, y, est, actual)


@pytest.mark.xfail(strict=True, reason="DEFECT: only the factors route has a cost estimate and a job path. infra/identities at the documented caps (120 firms x 15 years) answers synchronously in about 19 s (confidence: about 26 s; text_change "
                                      "6000 words: about 16 s) against the 6 s synchronous budget the module promises; none of these routes can become a job")
def test_infra_identities_at_the_documented_caps_is_a_job_or_answers_within_the_synchronous_budget(app, monkeypatch):
    monkeypatch.setattr(app, "submit_task", lambda title, fn: {"job": "stub"})
    t = time.time()
    r = post(app, "/api/fundlab/infra", kind="identities", n_firms=FA.CAPS["n_firms"], n_years=FA.CAPS["n_years"], seed=1)
    assert "job" in r or time.time() - t <= FA.SYNC_SECONDS * 1.5, time.time() - t


def test_identities_and_beneish_at_moderate_size_answer_quickly(app):
    t = time.time()
    post(app, "/api/fundlab/earnings", kind="beneish", n_firms=60, n_years=10, seed=1)
    assert time.time() - t < 3 * FA.SYNC_SECONDS


@pytest.mark.xfail(strict=True, reason="DEFECT: for any source other than 'simulated' _est_factors assumes a 40 x 10 book (about 0.7 s) whatever was sent; factor_events recomputes the pairs for every distinct filing day, so typed records with "
                                      "staggered filing dates cost far more (measured: 16320 records, 353 filing days: 23.6 s synchronous against an estimate of 0.7 s)")
def test_the_factor_cost_estimate_holds_for_typed_records_with_staggered_filing_dates(app):
    from src.fundamentals.lab.book import simulate_world
    f = simulate_world(30, 8, 3, lag_jitter=90).frame
    recs = [{"ticker": r.ticker, "period_end": str(r.period_end.date()), "metric": r.metric_code, "value": r.value, "available_at": str(r.available_at.date())} for r in f.itertuples()]
    assert len(recs) <= FA.CAPS["records"]
    body = {"kind": "evaluate", "source": "user", "records": recs, "gamma": 0.01, "sigma": 0.05}
    est = FA.FundLabApi(app)._est_factors(dict(body))
    t = time.time()
    r = post(app, "/api/fundlab/factors", **body)
    actual = time.time() - t
    assert "job" in r or actual <= 2.0 * max(est, 0.5), (est, actual)
