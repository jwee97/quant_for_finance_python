"""Independent verification of /api/datacontracts/*: strict typing (bool/str/null/NaN/inf/huge ints), caps before allocation, seeded garbage fuzz on every route, unknown fields, worst-case time, and results equal to the libraries computed independently."""
from __future__ import annotations

import copy
import json
import random
import time
import warnings

import pandas as pd
import pytest

from src.research import units as un
from src.research import universe_pit as up
from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi

warnings.filterwarnings("ignore")
A = DataContractsApi()
PROV = {"source": "platform", "content_hash": "abc", "observed_through": "2030-02-27", "available_through": "2030-02-28"}
GOOD = {
    "validate": {"contract": "AlphaForecast", "record": {"asset": "A", "as_of": "2030-03-01", "horizon_days": 5, "value": 0.01, "unit": "simple_return", "model_version": "m1", "provenance": PROV, "uncertainty_sd": 0.02}},
    "adapt": {"source": "signal", "rows": [{"date": "2020-01-01", "asset": "A", "value": 1.0}, {"date": "2020-01-02", "asset": "A", "value": 2.0}], "as_of": "2020-01-03", "name": "s", "horizon_days": 5, "unit": "rank_score", "scale": "decimal", "model_version": "v"},
    "universe": {"name": "u", "events": [{"security": "A", "kind": "add", "effective": "2010-01-01"}], "coverage": [{"effective": "2000-01-01", "status": "complete"}], "query": {"dates": ["2020-01-01"], "securities": ["A"], "as_known": "final", "strict": True}},
    "fx": {"base": "USD", "rates": [{"currency": "EUR", "valid_time": "2024-03-01", "base_per_unit": 1.1}], "policy": {"mode": "refuse", "fresh_within_hours": 24, "max_age_hours": 120}, "at": "2024-03-01", "positions": [{"symbol": "S", "quantity": 1, "price": 10.0, "currency": "EUR"}], "cash": [{"amount": 5, "currency": "USD"}], "convert": {"amount": 1, "from": "EUR", "to": "USD"}},
    "units": {"value": 1.5, "from": "percent", "to": "bps"},
    "calendar": {"calendar": "US", "start": "2024-01-01", "end": "2024-02-01", "check_dates": ["2024-01-15"], "convention": "following"},
    "provenance": {"a": {"index": ["2020-01-01", "2020-01-02"], "columns": {"x": [1.0, 2.0]}}, "b": {"index": ["2020-01-01", "2020-01-02"], "columns": {"x": [1.0, 2.5]}}},
    "integrity": {"check": "stale_prices", "dates": ["2020-01-01", "2020-01-02", "2020-01-03"], "close": [1.0, 1.0, 1.0], "min_run": 2},
}
CHECKS = ["truncation_invariance", "stale_prices", "closed_market", "missing_data", "overlapping_labels", "alignment", "vintage_use", "corporate_actions", "delisting", "dataset_mutation"]
ATOMS = [None, True, False, 0, -1, 1.5, 1e308, -1e308, 10 ** 400, -10 ** 400, "", "a", "nan", "inf", "2020-01-01", "x" * 600, [], {}, [1, 2, 3], [None], [[1]], {"a": 1}, float("nan"), float("inf"), "2020-13-45", "USD", "EUR", "../../etc/passwd", "\x00", "\u202e"]
SERVER_400 = (ApiError, OverflowError, TypeError, ValueError, KeyError)          # what server._call turns into HTTP 400


def call(route, body):
    return getattr(A, route)(body)


def mutate(node, rng):
    if isinstance(node, dict) and node:
        k = rng.choice(list(node))
        out = dict(node)
        r = rng.random()
        if r < .2:
            del out[k]
        elif r < .35:
            out[rng.choice(["zz", "check", "contract", "__proto__"])] = rng.choice(ATOMS)
        else:
            out[k] = mutate(out[k], rng)
        return out
    if isinstance(node, list) and node and rng.random() < .6:
        i = rng.randrange(len(node))
        out = list(node)
        out[i] = mutate(out[i], rng)
        return out
    return rng.choice(ATOMS)


@pytest.mark.parametrize("route", list(GOOD))
def test_good_requests_work_and_are_strict_json(route):
    out = call(route, GOOD[route])
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("route", list(GOOD))
def test_unknown_top_level_field_is_refused(route):
    with pytest.raises(ApiError):
        call(route, {**GOOD[route], "zz_unknown": 1})


@pytest.mark.parametrize("route", list(GOOD))
def test_non_object_bodies_refused_by_route_guard(route):
    for body in (None, [], "x", 1, True):
        with pytest.raises(ApiError):
            A.post_routes()[f"/api/datacontracts/{route}"](body)


def test_garbage_fuzz_never_raises_outside_the_server_400_set_and_replies_are_strict_json():
    rng = random.Random(20261222)
    bad = {}
    for n in range(2500):
        route = rng.choice(list(GOOD))
        body = GOOD[route]
        if route == "integrity" and rng.random() < .5:
            body = {**body, "check": rng.choice(CHECKS)}
        b = mutate(copy.deepcopy(body), rng)
        if not isinstance(b, dict):
            continue
        try:
            json.dumps(call(route, b), allow_nan=False)
        except SERVER_400:
            pass
        except Exception as e:                                                              # would be HTTP 500
            bad.setdefault((route, type(e).__name__, str(e)[:80]), json.dumps(b, default=str)[:200])
    assert not bad, bad


def test_units_huge_int_is_clean():
    with pytest.raises(ApiError):
        A.units({"value": 10 ** 400, "from": "percent", "to": "bps"})


@pytest.mark.xfail(strict=True, reason="DEFECT: identifier fields of the contracts are not type-checked: AlphaForecast accepts asset=5, asset=3.5, asset=['A'] and model_version=7 and echoes them back as valid")
@pytest.mark.parametrize("field,value", [("asset", 5), ("asset", 3.5), ("asset", ["A"]), ("model_version", 7)])
def test_string_identifiers_must_be_strings(field, value):
    b = copy.deepcopy(GOOD["validate"])
    b["record"][field] = value
    with pytest.raises(ApiError):
        A.validate(b)


@pytest.mark.xfail(strict=True, reason="DEFECT (low): numbers with 400 digits reach float() in fx/provenance/integrity/adapt/validate and raise OverflowError; the HTTP layer maps it to 400 but the typed validators do not refuse them with a clean ApiError")
@pytest.mark.parametrize("route,path", [("provenance", ["a", "columns", "x", 0]), ("fx", ["positions", 0, "quantity"]), ("validate", ["record", "value"]), ("integrity", ["close", 0]), ("adapt", ["rows", 0, "value"])])
def test_huge_ints_give_a_clean_apierror(route, path):
    b = copy.deepcopy(GOOD[route])
    node = b
    for p in path[:-1]:
        node = node[p]
    node[path[-1]] = 10 ** 400
    with pytest.raises(ApiError):
        call(route, b)


@pytest.mark.parametrize("bad", [True, "1", None, float("nan"), float("inf"), [1], {"a": 1}, "1.5"])
def test_units_value_strict_typing(bad):
    with pytest.raises(ApiError):
        A.units({"value": bad, "from": "percent", "to": "bps"})


@pytest.mark.parametrize("bad", [True, 1, None, ["percent"], "PERCENT", "ppm"])
def test_units_scale_strict_typing(bad):
    with pytest.raises(ApiError):
        A.units({"value": 1.0, "from": bad, "to": "bps"})


def test_fx_typing_and_policy_required():
    base = copy.deepcopy(GOOD["fx"])
    for mut in (lambda b: b.pop("policy"), lambda b: b["policy"].update(mode="guess"), lambda b: b["rates"][0].update(base_per_unit=True), lambda b: b["rates"][0].update(base_per_unit="1.1"),
                lambda b: b["rates"][0].update(base_per_unit=0), lambda b: b["rates"][0].update(currency=True), lambda b: b["rates"][0].update(currency="eur"), lambda b: b["positions"][0].update(quantity=True),
                lambda b: b["positions"][0].update(multiplier=0), lambda b: b.update(at=None), lambda b: b.update(at=True), lambda b: b["convert"].update(to=1), lambda b: b["rates"][0].update(available_at="2020-01-01"),
                lambda b: b.update(base=True), lambda b: b["rates"].append({"currency": "USD", "valid_time": "2024-03-01", "base_per_unit": 1.0})):
        b = copy.deepcopy(base)
        mut(b)
        with pytest.raises(ApiError):
            A.fx(b)


def test_fx_future_rate_not_used_and_stale_policy_matches_library():
    b = copy.deepcopy(GOOD["fx"])
    b["rates"].append({"currency": "EUR", "valid_time": "2024-03-01", "base_per_unit": 9.0, "available_at": "2024-03-02"})
    r = A.fx(b)
    assert r["conversion"]["rate"] == pytest.approx(1.1) and r["valuation"]["total"] == pytest.approx(5 + 11.0)
    b["at"] = "2024-03-04"
    with pytest.raises(ApiError):
        A.fx(b)                                                    # refuse: rate is 3 days old... but a later one is public; EUR 9.0 describes 03-01 with availability 03-02: latest described is the same time -> latest available wins
    # note: the call above raises only when the stale policy refuses; verified below against the library
    book = un.FxRateBook("USD")
    book.add("EUR", "2024-03-01", 1.1)
    book.add("EUR", "2024-03-01", 9.0, "2024-03-02")
    with pytest.raises(un.FxUnavailable):
        book.convert(un.Money(1, "EUR"), "USD", "2024-03-04", un.StalePolicy("refuse", pd.Timedelta(hours=24), pd.Timedelta(hours=120)))


def test_universe_route_equals_library_and_strict_refusal_is_400():
    ev = [{"security": "A", "kind": "add", "effective": "2010-01-01"}, {"security": "A", "kind": "delist", "effective": "2015-01-01", "known": "2015-02-01"}, {"security": "B", "kind": "add", "effective": "2012-01-01"}]
    body = {"name": "u", "events": ev, "coverage": [{"effective": "2000-01-01", "status": "complete"}], "query": {"dates": ["2014-12-31", "2015-01-15", "2015-03-01"], "securities": ["A", "B", "C"], "as_known": "decision", "strict": False}}
    r = A.universe(body)
    u = up.PitUniverse("u")
    u.declare_coverage("2000-01-01", "complete")
    for e in ev:
        u.record(e["security"], e["kind"], e["effective"], e.get("known"))
    el, _ = u.eligible(pd.DatetimeIndex(body["query"]["dates"]), ["A", "B", "C"], as_known="decision")
    for row, (d, vals) in zip(r["rows"], el.iterrows()):
        assert row["date"] == str(d.date()) and [row["A"], row["B"], row["C"]] == [bool(x) for x in vals]
    assert r["rows"][1]["A"] is True and r["rows"][2]["A"] is False        # the delisting was only known on 2015-02-01
    body["coverage"] = []
    body["query"]["strict"] = True
    with pytest.raises(ApiError):
        A.universe(body)


def test_universe_caps_before_allocation_and_worst_case_time():
    big = copy.deepcopy(GOOD["universe"])
    big["events"] = [{"security": "A", "kind": "add", "effective": "2010-01-01"}] * 2001
    with pytest.raises(ApiError):
        A.universe(big)
    big = copy.deepcopy(GOOD["universe"])
    big["query"]["dates"] = ["2020-01-01"] * 401
    with pytest.raises(ApiError):
        A.universe(big)
    big = copy.deepcopy(GOOD["universe"])
    big["query"]["securities"] = [f"S{i}" for i in range(61)]
    with pytest.raises(ApiError):
        A.universe(big)
    worst = copy.deepcopy(GOOD["universe"])
    worst["events"] = [{"security": f"S{i % 60}", "kind": ["add", "remove"][i % 2], "effective": str((pd.Timestamp("2000-01-01") + pd.Timedelta(days=i)).date())} for i in range(2000)]
    worst["query"] = {"dates": [str((pd.Timestamp("2000-01-01") + pd.Timedelta(days=5 * i)).date()) for i in range(400)], "securities": [f"S{i}" for i in range(60)], "as_known": "decision", "strict": False}
    t0 = time.time()
    A.universe(worst)
    assert time.time() - t0 < 30


def test_other_caps_before_allocation():
    cases = [("provenance", {"a": {"index": ["2020-01-01"] * 5001, "columns": {"x": [1.0] * 5001}}}), ("provenance", {"a": {"index": ["2020-01-01"] * 1500, "columns": {str(i): [1.0] * 1500 for i in range(30)}}}),
             ("calendar", {"calendar": "US", "start": "1900-01-01", "end": "2100-01-01"}), ("calendar", {**GOOD["calendar"], "check_dates": ["2024-01-02"] * 201}),
             ("adapt", {**GOOD["adapt"], "rows": GOOD["adapt"]["rows"] * 2600}), ("fx", {**GOOD["fx"], "rates": GOOD["fx"]["rates"] * 2001}),
             ("integrity", {"check": "overlapping_labels", "lag": 1, "horizon": 5, "train_start": 0, "train_end": 10 ** 9, "test_start": 10 ** 9 + 5, "test_end": 10 ** 9 + 10}),
             ("integrity", {"check": "stale_prices", "dates": ["2020-01-01"] * 5001, "close": [1.0] * 5001})]
    for route, body in cases:
        t0 = time.time()
        with pytest.raises(ApiError):
            call(route, body)
        assert time.time() - t0 < 5


def test_validate_strict_typing_of_records():
    base = GOOD["validate"]
    for k, v in [("value", True), ("value", "0.01"), ("value", None), ("value", float("nan")), ("horizon_days", True), ("asset", None), ("as_of", None), ("as_of", 20200101), ("unit", None), ("provenance", None), ("provenance", [])]:
        b = copy.deepcopy(base)
        b["record"][k] = v
        with pytest.raises(ApiError):
            A.validate(b)
    b = copy.deepcopy(base)
    b["record"]["provenance"]["zz"] = 1
    with pytest.raises(ApiError):
        A.validate(b)
    b = copy.deepcopy(base)
    b["contract"] = ["AlphaForecast"]
    with pytest.raises(ApiError):
        A.validate(b)


def test_provenance_hash_route_bit_sensitivity_and_future_independence():
    a = {"index": ["2020-01-01", "2020-01-02"], "columns": {"x": [1.0, 2.0]}}
    b = {"index": ["2020-01-01", "2020-01-02"], "columns": {"x": [1.0, 2.0000000000000004]}}
    r = A.provenance({"a": a, "b": b})
    assert r["identical"] is False and r["differences"][0]["date"] == "2020-01-02"
    assert A.provenance({"a": a, "b": copy.deepcopy(a)})["identical"] is True
    c = {"index": ["2020-01-02", "2020-01-01"], "columns": {"x": [2.0, 1.0]}}
    assert A.provenance({"a": a, "b": c})["identical"] is False


def test_calendar_route_matches_library_and_sessions_follow_dst():
    r = A.calendar({"calendar": "US", "start": "2024-03-04", "end": "2024-03-15", "check_dates": ["2024-03-09"]})
    assert r["sessions_first_10"][0]["open_utc"].endswith("14:30:00") and r["sessions_first_10"][5]["open_utc"].endswith("13:30:00")
    assert r["checks"][0]["is_business_day"] is False and r["checks"][0]["next"] == "2024-03-11"
    for bad in ({"calendar": True}, {"calendar": "MARS"}, {"calendar": "US", "start": "2024-02-01", "end": "2024-01-01"}):
        with pytest.raises(ApiError):
            A.calendar({**{"start": "2024-01-01", "end": "2024-02-01"}, **bad})


def test_controls_route_reports_all_caught_and_deterministic():
    r1, r2 = A.controls({}), A.controls({})
    assert r1["all_caught_as_designed"] and r1["rows"] == r2["rows"] and r1["source"] == "simulated"
    with pytest.raises(ApiError):
        A.controls({"x": 1})
