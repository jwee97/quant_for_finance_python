"""Independent verification of /api/execsim/*: strict typing, caps, garbage in -> ApiError out (never another exception), JSON safety, protected ML data never read, loopholes of the audit through the API.

The routes are called through the same ``ExecutionApi`` class the server mounts, with a stub app (``submit_task`` records the job) and an ``ml`` object that raises on any use, which proves that no experiment,
segment or saved model is read.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest

from src.webapp.api import ApiError
from src.webapp.execution_api import CAPS, JOB_SECONDS, SYNC_SECONDS, ExecutionApi

P = "/api/execsim/"


class StubApp:
    def __init__(self):
        self.jobs = []

    def submit_task(self, label, fn):
        self.jobs.append((label, fn))
        return {"job": f"job{len(self.jobs)}"}


class ExplodingMl:
    def __getattr__(self, name):
        raise AssertionError(f"the execution API touched ml.{name}: protected ML data must not be read")


@pytest.fixture(scope="module")
def api():
    return ExecutionApi(StubApp(), ExplodingMl())


def call(api, name, body):
    r = api.post_routes()[P + name](body)
    json.dumps(r, allow_nan=False)
    return r


def run(api, name, body):
    """The final payload: a job's function is executed in place."""
    r = call(api, name, body)
    if isinstance(r, dict) and "job" in r and len(r) == 1:
        label, fn = api.app.jobs[-1]
        out = fn(lambda s: None)
        json.dumps(out, allow_nan=False)
        return out
    return r


# ---------------------------------------------------------------------------------------------------------------------------------- audit loopholes through the API
def comps(status="assumed", ev=None):
    return [{"component": c, "status": status, "value": 1, **({"evidence": ev} if ev else {})} for c in ("spread", "impact", "fees", "participation")]


def test_same_close_and_lag_zero_are_refused_whatever_else_is_declared(api):
    for conv in ("same_close_assumed", "arrival_price"):
        r = call(api, "audit", {"fill_convention": conv, "lag_sessions": 5, "components": comps("calibrated", {"sample": "a", "date": "b", "method": "c", "error": 1})})
        assert r["refused_as_realistic"] is True and r["claim_level"] == "optimistic" and r["label"].startswith("OPTIMISTIC")
    for conv in ("next_open", "next_close", "vwap_window", "twap_window", "limit_queue"):
        r = call(api, "audit", {"fill_convention": conv, "lag_sessions": 0, "components": comps()})
        assert r["refused_as_realistic"] is True and r["fill"]["effective"] == "same_close_assumed"
        assert r["plan_preview"]["fill_convention"] == "same_close_assumed"
    # vectorised and adapter: lag 0 / delay 0 refused, partial parameter sets never reach 'modelled'
    assert call(api, "audit", {"source": "vectorized", "signal_lag": 0, "cost_bps": 5})["refused_as_realistic"] is True
    assert call(api, "audit", {"source": "adapter", "delay": 0})["refused_as_realistic"] is True
    assert call(api, "audit", {"source": "adapter", "has_volume": False})["refused_as_realistic"] is True
    assert call(api, "audit", {"source": "adapter", "max_participation": None})["claim_level"] == "modelled"             # no participation cap but the ADV-limit component still counts: documented behaviour


@pytest.mark.xfail(strict=True, reason="DEFECT A1 through the API (medium): five declared components with status 'data' and no evidence or value at all reach claim_level 'calibrated' and refused_as_realistic false "
                   "(the status 'data' needs no provenance). The same five as 'calibrated' without evidence are demoted to 'assumed'.")
def test_data_status_without_evidence_is_not_calibrated_through_the_api(api):
    r = call(api, "audit", {"fill_convention": "next_close", "lag_sessions": 1, "components": [{"component": c, "status": "data"} for c in ("spread", "impact", "fees", "participation")]})
    assert r["claim_level"] != "calibrated"


def test_calibrated_without_evidence_is_demoted_and_warned_through_the_api(api):
    r = call(api, "audit", {"fill_convention": "next_close", "lag_sessions": 1, "components": comps("calibrated", {"sample": "x"})})
    assert r["claim_level"] == "modelled" and any("claimed calibrated" in w for w in r["warnings"])
    full = call(api, "audit", {"fill_convention": "next_close", "lag_sessions": 1, "components": comps("calibrated", {"sample": "s", "date": "d", "method": "m", "error": 0.1})})
    assert full["claim_level"] == "calibrated" and full["refused_as_realistic"] is False


def test_explicit_null_is_refused_everywhere_except_the_documented_nullable_fields(api):
    for name, body, key in (("impact", {"model": "ac"}, "X"), ("impact", {"model": "ac"}, "N"), ("book", {"study": "passive"}, "n_rep"), ("book", {"study": "passive"}, "seed"), ("participation", {"volumes": [1, 2]}, "rate"),
                            ("participation", {"volumes": [1, 2]}, "quantity"), ("settlement", {}, "trade_date"), ("audit", {"source": "vectorized"}, "signal_lag"), ("audit", {"source": "vectorized"}, "cost_bps"),
                            ("scenario", {"name": "short_carry", "params": {}}, "name")):
        b = json.loads(json.dumps(body))
        if "params" in b:
            b["name"] = None
        else:
            b[key] = None
        with pytest.raises(ApiError):
            call(api, name, b)
    # documented nullable: lag_sessions (unknown lag), max_adv_share/adv, lag of a settlement, rules bounds
    call(api, "audit", {"fill_convention": "next_close", "lag_sessions": None, "components": comps()})
    call(api, "participation", {"volumes": [1000.0, 1000.0], "max_adv_share": None, "adv": None})
    call(api, "settlement", {"lag": None})


def test_unknown_lag_is_accepted_for_an_obtainable_convention_documented(api):
    r = call(api, "audit", {"fill_convention": "next_close", "lag_sessions": None, "components": comps()})
    assert r["claim_level"] == "modelled" and r["lag_sessions"] is None


# ---------------------------------------------------------------------------------------------------------------------------------- garbage in: only ApiError ever comes out
GARBAGE = [None, True, False, "x", "", "1", [], [1], {}, {"a": 1}, -1, -1e-9, 0, 1e308, -1e308, float("nan"), float("inf"), float("-inf"), 2 ** 70, 0.5]

VALID = {
    "audit": {"source": "declared", "fill_convention": "next_close", "lag_sessions": 1, "components": [{"component": "spread", "status": "assumed", "value": 2}], "context": {"has_shorts": False}, "data_status": "synthetic"},
    "scenario": {"name": "borrow_availability", "params": {"available": 600.0, "wanted": 1000.0, "existing_short": 100.0}},
    "book": {"study": "market", "n_rep": 5, "size": 3, "warmup": 10.0, "seed": 1, "latency_data": 1.0},
    "impact": {"model": "ac", "X": 1e4, "T": 2.0, "N": 4, "sigma": 0.3, "gamma": 1e-7, "eta": 1e-6, "eps": 0.01, "lam": 1e-6, "n_paths": 1000, "seed": 1},
    "shortfall": {"mode": "fills", "side": 1, "quantity": 100.0, "decision_price": 100.0, "arrival_price": 100.1, "end_price": 101.0, "fees": 1.0, "fills": [{"size": 40.0, "price": 100.2, "mid": 100.1}]},
    "rules": {"template": "us_equity_base", "order": {"side": 1, "quantity": 100.0, "price": 10.01, "order_type": "limit", "ref_price": 10.0}, "round": {"price": 10.126, "direction": "down"},
              "fills": [{"ts": "2024-07-03 15:00", "quantity": 10.0, "price": 50.0, "ref_price": 50.0}]},
    "settlement": {"asset_class": "us_equity", "trade_date": "2024-07-03", "calendar": "US", "trades": [{"date": "2024-07-03", "amount": -1000.0, "currency": "USD"}], "on": "2024-07-04"},
    "participation": {"quantity": 1000.0, "volumes": [1000.0, 2000.0, 1500.0], "rate": 0.1, "lot": 1.0, "share": "total", "max_adv_share": 0.05, "adv": 50000.0, "basis": "concurrent"},
}


def flatten(d, path=()):
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from flatten(v, path + (k,))
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for i, item in enumerate(v):
                yield from flatten(item, path + (k, i))
        else:
            yield path + (k,), v


def with_value(d, path, value):
    out = json.loads(json.dumps(d))
    cur = out
    for p in path[:-1]:
        cur = cur[p]
    cur[path[-1]] = value
    return out


KNOWN_500 = {"rules": {(("fills", 0, "price"), "InvalidOperation")}}


@pytest.mark.xfail(strict=True, reason="DEFECT R1 (low-medium): /api/execsim/rules accepts a fill price of any finite size (no upper cap, unlike the order price which is capped at 1e9); 1e308 reaches decimal arithmetic in rules.on_tick "
                   "and raises decimal.InvalidOperation (DivisionImpossible) which is not an ApiError: a 500 for a typed body. Also reachable through rules.check_fills / on_tick / round_to_tick on huge prices.")
def test_rules_route_huge_fill_price_is_an_api_error(api):
    body = {"template": "us_equity_base", "fills": [{"ts": "2024-07-03 15:00", "quantity": 10.0, "price": 1e308, "ref_price": 50.0}]}
    try:
        api.post_routes()[P + "rules"](body)
    except ApiError:
        return
    except Exception as e:
        pytest.fail(f"{type(e).__name__}")


@pytest.mark.parametrize("name", sorted(VALID))
def test_every_field_of_every_route_survives_garbage_with_only_api_errors(api, name):
    base = VALID[name]
    call(api, name, base) if name != "book" else None
    n_ok = n_err = 0
    bad = []
    for path, _ in flatten(base):
        for g in GARBAGE:
            body = with_value(base, path, g)
            try:
                r = api.post_routes()[P + name](body)
                json.dumps(r, allow_nan=False)
                if isinstance(r, dict) and "job" in r and len(r) == 1:
                    continue
                n_ok += 1
            except ApiError:
                n_err += 1
            except Exception as e:                                                         # any other exception would be a 500 for the user
                bad.append((path, g, type(e).__name__))
    assert n_err > 10
    known = KNOWN_500.get(name, set())
    unexpected = [b for b in bad if (b[0], b[2]) not in known]
    assert not unexpected, unexpected
    if known:
        assert bad, "the known 500 defect no longer reproduces: remove it from KNOWN_500 and the xfail below"


@pytest.mark.parametrize("body", [None, [], "x", 5, [{"a": 1}], True])
@pytest.mark.parametrize("name", ["audit", "scenario", "book", "impact", "shortfall", "rules", "settlement", "participation"])
def test_non_object_bodies_are_refused(api, name, body):
    with pytest.raises(ApiError):
        api.post_routes()[P + name](body)


@pytest.mark.parametrize("name", sorted(VALID))
def test_unknown_keys_are_refused(api, name):
    with pytest.raises(ApiError):
        call(api, name, {**VALID[name], "surprise": 1})


def test_no_nan_in_any_normal_response_and_sources_are_labelled(api):
    for name in sorted(VALID):
        if name == "book":
            continue
        r = call(api, name, VALID[name])
        assert r["source"] in ("platform", "user_file", "simulated") or r.get("sources") is not None or "source" in json.dumps(r)[:400]
    r = call(api, "book", VALID["book"])
    assert r["source"] == "simulated" and "SIMULATED" in json.dumps(r)
    assert call(api, "impact", VALID["impact"])["source"] == "simulated"
    assert call(api, "scenario", VALID["scenario"])["source"] == "simulated"
    assert call(api, "audit", {"source": "vectorized"})["source"] == "platform"
    assert call(api, "audit", VALID["audit"])["source"] == "user_file"
    cat = api.get_routes()[P + "catalog"]({})
    json.dumps(cat, allow_nan=False)
    assert cat["source"] == "platform"


def test_protected_ml_data_is_never_touched(api):
    """ExplodingMl raises on any attribute access: a whole pass over every route (done above and here) never triggers it."""
    for name, body in VALID.items():
        call(api, name, body)
    api.get_routes()[P + "catalog"]({})
    assert api.ml.__class__ is ExplodingMl


# ---------------------------------------------------------------------------------------------------------------------------------- caps
@pytest.mark.parametrize("name,base,key,cap,over", [
    ("impact", {"model": "ac"}, "N", CAPS["N"], CAPS["N"] + 1), ("impact", {"model": "ac"}, "n_paths", CAPS["n_paths"], CAPS["n_paths"] + 1),
    ("impact", {"model": "ow"}, "n", CAPS["ow_n"], CAPS["ow_n"] + 1), ("impact", {"model": "kyle"}, "n", CAPS["kyle_n"], CAPS["kyle_n"] + 1),
    ("book", {"study": "market"}, "n_rep", CAPS["n_rep"], CAPS["n_rep"] + 1), ("book", {"study": "passive", "n_rep": 5}, "horizon", CAPS["horizon"], CAPS["horizon"] + 0.5),
    ("book", {"study": "passive", "n_rep": 5}, "warmup", CAPS["warmup"], CAPS["warmup"] + 0.5), ("book", {"study": "passive", "n_rep": 5}, "latency_data", CAPS["latency"], CAPS["latency"] + 0.5),
])
def test_numeric_caps_are_enforced_one_past_the_cap(api, name, base, key, cap, over):
    with pytest.raises(ApiError):
        api.post_routes()[P + name]({**base, key: over})
    api.post_routes()[P + name]({**base, key: cap}) if name == "impact" and key != "N" and key != "n_paths" else None       # at the cap: accepted (sync or a job)


def test_list_caps(api):
    with pytest.raises(ApiError):
        call(api, "participation", {"volumes": [1.0] * (CAPS["values"] + 1)})
    call(api, "participation", {"volumes": [1000.0] * CAPS["values"], "quantity": 1e6})
    f = {"size": 1.0, "price": 100.0, "mid": 100.0}
    with pytest.raises(ApiError):
        call(api, "shortfall", {"mode": "fills", "fills": [f] * (CAPS["fills"] + 1), "quantity": 1000.0})
    call(api, "shortfall", {"mode": "fills", "fills": [f] * CAPS["fills"], "quantity": 1000.0})
    t = {"date": "2024-06-03", "amount": 1.0, "currency": "USD"}
    with pytest.raises(ApiError):
        call(api, "settlement", {"trades": [t] * (CAPS["trades"] + 1)})
    call(api, "settlement", {"trades": [t] * CAPS["trades"]})
    r = {"ts": "2024-07-03 15:00", "quantity": 10, "price": 50.0}
    with pytest.raises(ApiError):
        call(api, "rules", {"fills": [r] * (CAPS["fills"] + 1)})
    with pytest.raises(ApiError):
        call(api, "book", {"study": "latency", "latencies": [1.0] * 9})
    with pytest.raises(ApiError):
        call(api, "audit", {"components": [{"component": "spread", "status": "assumed"}] * 41})


def test_requests_that_would_exceed_the_time_limit_are_refused_and_long_ones_become_jobs(api):
    with pytest.raises(ApiError) as e:
        call(api, "book", {"study": "latency", "n_rep": CAPS["n_rep"], "latencies": [100.0] * 8})
    assert "would take about" in str(e.value)
    n_jobs = len(api.app.jobs)
    r = call(api, "book", {"study": "passive", "n_rep": 2000, "horizon": 200.0, "warmup": 200.0})
    assert set(r) == {"job"} and len(api.app.jobs) == n_jobs + 1 and "~" in api.app.jobs[-1][0]
    n_jobs = len(api.app.jobs)
    r = call(api, "impact", {"model": "ac", "N": 200, "n_paths": 50000})
    assert set(r) == {"job"} and len(api.app.jobs) == n_jobs + 1
    # a sync request stays under the documented sync limit in reality
    t0 = time.time()
    call(api, "book", {"study": "passive", "n_rep": 100, "horizon": 20.0, "warmup": 50.0})
    assert time.time() - t0 < 10.0
    assert SYNC_SECONDS <= 10.0 and JOB_SECONDS <= 300.0


def test_synchronous_endpoints_at_their_caps_answer_in_seconds(api):
    cases = [("impact", {"model": "ow", "n": CAPS["ow_n"]}), ("impact", {"model": "kyle", "n": CAPS["kyle_n"]}), ("scenario", {"name": "engine_equivalence", "params": {"n": 250, "cost_bps": 50.0}}),
             ("scenario", {"name": "margin_liquidation", "params": {"days": 120}}), ("scenario", {"name": "short_carry", "params": {"days": 500}}),
             ("participation", {"volumes": [1000.0] * CAPS["values"], "quantity": 1e6})]
    for name, body in cases:
        t0 = time.time()
        r = call(api, name, body)
        dt = time.time() - t0
        assert dt < 10.0, (name, body, dt)
        assert not (set(r) == {"job"})


# ---------------------------------------------------------------------------------------------------------------------------------- results come from computations
def test_impact_route_reproduces_the_closed_forms(api):
    r = run(api, "impact", {"model": "ow", "X": 1e5, "T": 1.0, "n": 400, "q": 1e6, "rho": 5.0})
    assert round(r["cost"], 2) == 1428.58 and round(r["continuous"]["cost"], 2) == 1428.57
    assert r["cost_single_block"] == pytest.approx(5000.0)
    r = run(api, "impact", {"model": "kyle", "sigma_v": 1.0, "sigma_u": 2.0, "n": 400000, "seed": 3})
    assert r["lambda"] == 0.25 and abs(r["slope"] - 0.25) < 5 * r["se"]
    r = run(api, "impact", {"model": "ac", "n_paths": 4000, "N": 10})
    assert r["closed_form_vs_linear_solve_max_gap"] < 1e-12
    for k in ("optimal", "twap"):
        s = r["schedules"][k]
        assert s["pathwise_identity_gap"] < 1e-6 and abs(s["z"]) < 4.5
    assert r["schedules"]["optimal"]["exact"]["objective"] <= r["schedules"]["twap"]["exact"]["objective"] + 1e-9


def test_ow_route_with_rho_zero_is_a_clean_error(api):
    with pytest.raises(ApiError):
        call(api, "impact", {"model": "ow", "rho": 0.0})                                       # DEFECT O1 reaches the API as a 400 'Singular matrix' (documented there)


def test_scenario_route_reports_failing_checks_as_warnings_not_errors(api):
    r = call(api, "scenario", {"name": "margin_liquidation", "params": {"leverage": 1.9, "drift": -0.02, "days": 10}})
    assert r["ok"] is False and r["warnings"]                                                   # DEFECT S1 visible at the API: a quiet market is reported as a failed check
    r = call(api, "scenario", {"name": "multi_currency", "params": {"p1": 105.0}})
    assert r["ok"]
    with pytest.raises(ApiError):
        call(api, "scenario", {"name": "multi_currency", "params": {"p1": 100.0}})            # DEFECT S3: KeyError 'mtm' becomes a 400 with the message "'mtm'"


def test_settlement_route_matches_calendar_arithmetic(api):
    r = call(api, "settlement", {"asset_class": "us_equity", "trade_date": "2024-05-31"})
    assert r["lag_business_days"] == 1 and r["settlement_date"] == "2024-06-03" and r["cycle_in_force"] == 1
    r = call(api, "settlement", {"asset_class": "us_equity", "trade_date": "2017-09-01"})
    assert r["lag_business_days"] == 3 and r["settlement_date"] == "2017-09-07"           # Friday + 3 business days skipping Labor Day Monday 4 Sept
    r = call(api, "settlement", {"trade_date": "2024-07-03", "lag": 2})
    assert r["settlement_date"] == "2024-07-08"
    with pytest.raises(ApiError):
        call(api, "settlement", {"trade_date": "1850-01-01"})
    with pytest.raises(ApiError):
        call(api, "settlement", {"trade_date": "not a date"})
    with pytest.raises(ApiError):
        call(api, "settlement", {"trade_date": 20240703})


def test_shortfall_route_sums_exactly_and_refuses_overfill(api):
    r = call(api, "shortfall", VALID["shortfall"])
    assert abs(r["gap"]) < 1e-9 and r["total"] == pytest.approx(sum(r["parts"].values()))
    with pytest.raises(ApiError):
        call(api, "shortfall", {**VALID["shortfall"], "fills": [{"size": 150.0, "price": 100.0, "mid": 100.0}]})
    r = call(api, "shortfall", {**VALID["shortfall"], "fills": []})
    assert r["filled"] == 0.0 and r["total"] == pytest.approx(r["parts"]["opportunity"] + 1.0)


def test_rules_route_custom_rules_validated(api):
    r = call(api, "rules", {"rules": {"name": "x", "tick_table": [[0, 0.05], [100, 0.1]], "lot_size": 10, "band_pct": 0.2, "calendar": "WEEKDAY", "short_sale": "banned"}, "round": {"price": 100.04, "direction": "up"}})
    assert r["round"]["rounded"] == 100.1 and r["round"]["tick"] == 0.1
    for bad in ({"tick_table": []}, {"tick_table": [[1, 0.1]]}, {"tick_table": [[0, 0.1], [0, 0.2]]}, {"tick_table": [[0, -1]]}, {"tick_table": [[0]]}, {"tick_table": [[0, 0.1]], "lot_size": 0},
                {"tick_table": [[0, 0.1]], "band_pct": 2}, {"tick_table": [[0, 0.1]], "calendar": "MARS"}, {"tick_table": [[0, 0.1]], "short_sale": "x"}, {"tick_table": [[0, 0.1]] * 13}):
        with pytest.raises(ApiError):
            call(api, "rules", {"rules": bad})
