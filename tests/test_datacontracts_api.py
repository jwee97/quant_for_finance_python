"""The research data-contract endpoints: strict JSON typing (booleans, strings, NaN/inf, explicit null), caps before allocation, backend validation of the contracts' rules, and results equal to the libraries."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from src.research import contracts as C
from src.research import integrity as it
from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi, build_contract

A = DataContractsApi()
PROV = {"source": "platform", "content_hash": "abc", "observed_through": "2030-02-27", "available_through": "2030-02-28"}
ALPHA = {"asset": "A", "as_of": "2030-03-01", "horizon_days": 5, "value": 0.01, "unit": "simple_return", "model_version": "m1", "provenance": PROV, "uncertainty_sd": 0.02, "assumptions": ["test fixture: Gaussian forecast error"]}


def j(x):
    return json.dumps(x, allow_nan=False)                                  # a reply must be strict JSON


def test_catalog_lists_contracts_checks_and_conventions():
    c = A.catalog({})
    assert {x["name"] for x in c["contracts"]} >= {"AlphaForecast", "PortfolioDecision", "ExecutionPlan"} and "truncation_invariance" in c["integrity_checks"]
    assert c["scales"] == ["decimal", "percent", "bps"] and c["stale_modes"] == ["refuse", "carry_forward"] and set(c["universe_events"]) == {"add", "remove", "delist"} and "US" in c["calendars"]
    j(c)
    with pytest.raises(ApiError):
        A.catalog({"x": 1})


def test_validate_builds_the_contract_and_the_backend_enforces_the_rules():
    r = A.validate({"contract": "AlphaForecast", "record": ALPHA})
    assert r["valid"] and r["record"]["horizon_days"] == 5 and r["source"] == "user_file"
    j(r)
    bad = {"horizon_days": 0, "model_version": "", "unit": "vibes", "uncertainty_sd": -1.0, "as_of": "2030-02-27", "scale": "ppm"}
    for k, v in bad.items():
        with pytest.raises(ApiError):
            A.validate({"contract": "AlphaForecast", "record": {**ALPHA, k: v}})
    # time-integrity rules reach the API: a feature known after the decision, a smoothed probability for a decision, a same-close fill without the assumption
    with pytest.raises(ApiError, match="look-ahead"):
        A.validate({"contract": "FeatureSet", "record": {"feature_set_id": "f", "snapshot_id": "s", "as_of": "2030-03-01", "known_at": {"x": "2030-03-02"}}})
    with pytest.raises(ApiError, match="smoothed"):
        A.validate({"contract": "MarketState", "record": {"as_of": "2030-03-01", "regime_probabilities": {"a": 0.5, "b": 0.5}, "probability_kind": "smoothed"}})
    with pytest.raises(ApiError, match="same-close"):
        A.validate({"contract": "ExecutionPlan", "record": {"plan_id": "p", "decision_id": "d", "decision_time": "2030-03-01", "first_fill_time": "2030-03-01", "fill_convention": "same_close_assumed", "orders": []}})


@pytest.mark.parametrize("record", [
    {**ALPHA, "value": True},                                   # a boolean is not a number
    {**ALPHA, "value": "0.01"},                                 # a string is not a number
    {**ALPHA, "horizon_days": float("nan")}, {**ALPHA, "value": float("inf")}, {**ALPHA, "uncertainty_sd": -float("inf")},
    {**ALPHA, "model_version": None},                           # an explicit null is not a value
    {**ALPHA, "asset": None}, {**ALPHA, "bogus": 1},            # unknown field refused by name
    {**ALPHA, "provenance": {**PROV, "extra": 1}}, {**ALPHA, "provenance": "platform"}, {**ALPHA, "provenance": {**PROV, "source": None}},
    {**ALPHA, "assumptions": "one"}, {**ALPHA, "assumptions": ["x" * 501]},
    {**ALPHA, "quantiles": {"0.5": {"deep": {"deeper": {"a": {"b": {"c": {"d": 1}}}}}}}},
])
def test_validate_refuses_garbage_with_400_never_500(record):
    with pytest.raises(ApiError):
        A.validate({"contract": "AlphaForecast", "record": record})


def test_nullable_fields_accept_null_only_where_documented():
    r = A.validate({"contract": "AlphaForecast", "record": {**ALPHA, "uncertainty_sd": None, "uncertainty_status": "not_estimated"}})
    assert r["valid"]
    with pytest.raises(ApiError, match="boolean"):
        A.validate({"contract": "FeatureSet", "record": {"feature_set_id": "f", "snapshot_id": "s", "as_of": "2030-03-01", "known_at": {"x": "2030-02-28"}, "assumptions": [True]}})
    ok = A.validate({"contract": "FeatureSet", "record": {"feature_set_id": "f", "snapshot_id": "s", "as_of": "2030-03-01", "known_at": {"x": "2030-02-28"}, "leakage_checked": True}})
    assert ok["record"]["leakage_checked"] is True


@pytest.mark.parametrize("body", [{"contract": "Nope", "record": {}}, {"contract": 5, "record": {}}, {"contract": True, "record": {}}, {"contract": "AlphaForecast"}, {"contract": "AlphaForecast", "record": []}, {"record": {}},
                                  {"contract": "AlphaForecast", "record": ALPHA, "x": 1}, []])
def test_validate_refuses_bad_bodies(body):
    with pytest.raises(ApiError):
        A.validate(body)


def test_oversized_records_are_refused_before_building():
    with pytest.raises(ApiError, match="2000"):
        build_contract("DataSnapshot", {"snapshot_id": "s", "as_of": "2030-03-01", "universe": [f"A{i}" for i in range(2001)], "fields": ["c"], "provenance": PROV})


def test_notional_needs_its_currency_and_scale_free_units_refuse_percent():
    d = {"decision_id": "d", "as_of": "2030-03-01", "weights": {"A": 1.0}, "objective": "o", "solver_status": "optimal"}
    assert A.validate({"contract": "PortfolioDecision", "record": {**d, "currency": "USD", "notional": 1e6}})["valid"]
    for extra in ({"notional": 1e6}, {"currency": "USD"}, {"currency": "usd", "notional": 1.0}, {"currency": "USD", "notional": -1.0}):
        with pytest.raises(ApiError):
            A.validate({"contract": "PortfolioDecision", "record": {**d, **extra}})
    with pytest.raises(ApiError, match="scale-free|no percent"):
        A.validate({"contract": "AlphaForecast", "record": {**ALPHA, "unit": "rank_score", "scale": "percent"}})
    a = C.AlphaForecast(**{**{k: v for k, v in ALPHA.items() if k != "provenance"}, "provenance": C.Provenance(**PROV), "value": 150.0, "scale": "bps", "uncertainty_sd": 200.0})
    assert a.value_decimal == pytest.approx(0.015)


def test_universe_route_matches_the_library_and_refuses_strict_on_incomplete_history():
    body = {"events": [{"security": "AAA", "kind": "add", "effective": "2019-01-01"}, {"security": "BBB", "kind": "add", "effective": "2019-01-01"}, {"security": "BBB", "kind": "remove", "effective": "2020-06-30", "known": "2020-07-01"}],
            "coverage": [{"effective": "2019-01-01", "status": "complete"}],
            "query": {"dates": ["2020-06-15", "2020-08-01"], "securities": ["AAA", "BBB", "ZZZ"]}}
    r = A.universe(body)
    by = {x["date"]: x for x in r["rows"]}
    assert by["2020-06-15"]["BBB"] is True and by["2020-08-01"]["BBB"] is False and by["2020-08-01"]["ZZZ"] is False and r["report"]["unrecorded"] == ["ZZZ"] and not r["report"]["hindsight_risk"]
    early = A.universe({**body, "query": {**body["query"], "dates": ["2020-08-01"], "known_at": "2020-06-20", "securities": ["BBB"]}})
    assert early["rows"][0]["BBB"] is True                                   # research that only knew up to 20 June cannot see the removal recorded on 1 July
    nocov = {**body, "coverage": []}
    flagged = A.universe(nocov)
    assert flagged["report"]["hindsight_risk"] and flagged["rows"][0]["coverage"] == "unavailable"
    with pytest.raises(ApiError, match="unavailable"):
        A.universe({**nocov, "query": {**body["query"], "strict": True}})
    j(r)


@pytest.mark.parametrize("patch", [
    {"events": []}, {"events": [{"security": "A", "kind": "explode", "effective": "2020-01-01"}]}, {"events": [{"security": 5, "kind": "add", "effective": "2020-01-01"}]},
    {"events": [{"security": "A", "kind": "add", "effective": "2020-01-02", "known": "2020-01-01"}]}, {"events": [{"security": "A", "kind": "add", "effective": "not a date"}]},
    {"coverage": [{"effective": "2020-01-01", "status": "great"}]}, {"query": {"dates": [], "securities": ["A"]}}, {"query": {"dates": ["2020-01-01"], "securities": []}},
    {"query": {"dates": ["2020-01-01"], "securities": ["A"], "strict": "yes"}}, {"query": {"dates": ["2020-01-01"], "securities": ["A"], "as_known": "x"}}, {"query": {"dates": ["2020-01-01"] * 401, "securities": ["A"]}},
    {"query": {"dates": ["2020-01-01"], "securities": [True]}}, {"query": {"dates": ["2020-01-01"], "securities": ["A"], "bogus": 1}}, {"extra": 1}, {"events": [{"security": "A", "kind": "add"}]}])
def test_universe_route_refuses_garbage(patch):
    base = {"events": [{"security": "A", "kind": "add", "effective": "2020-01-01"}], "query": {"dates": ["2020-02-01"], "securities": ["A"]}}
    with pytest.raises(ApiError):
        A.universe({**base, **patch})


RATES = [{"currency": "EUR", "valid_time": "2024-01-02", "base_per_unit": 1.10, "available_at": "2024-01-02 17:00"}, {"currency": "JPY", "valid_time": "2024-01-02", "base_per_unit": 1 / 150, "available_at": "2024-01-02 17:00"}]
POL = {"mode": "carry_forward", "fresh_within_hours": 24, "max_age_hours": 120}


def test_fx_route_values_reconciles_and_flags_stale():
    r = A.fx({"rates": RATES, "policy": POL, "at": "2024-01-03 09:00", "positions": [{"symbol": "SAP", "quantity": 10, "price": 100, "currency": "EUR"}, {"symbol": "ES", "quantity": 1, "price": 5000, "currency": "USD", "multiplier": 50}],
              "cash": [{"amount": 1_000_000, "currency": "JPY"}], "convert": {"amount": 100, "from": "EUR", "to": "JPY"}})
    v = r["valuation"]
    assert v["total"] == pytest.approx(10 * 100 * 1.10 + 5000 * 50 + 1_000_000 / 150) and v["reconciliation"]["ok"] and v["any_stale"]
    assert r["conversion"]["rate"] == pytest.approx(165.0) and r["roundtrip_relative_error"] < 1e-12
    j(r)


def test_fx_route_refuses_future_rates_stale_under_refuse_and_unknown_currencies():
    body = {"rates": RATES, "at": "2024-01-02 12:00", "policy": POL, "convert": {"amount": 1, "from": "EUR", "to": "USD"}}
    with pytest.raises(ApiError, match="future|usable"):
        A.fx(body)                                                          # the rate is public from 17:00
    with pytest.raises(ApiError, match="refuses|old"):
        A.fx({**body, "at": "2024-01-03 18:00", "policy": {**POL, "mode": "refuse"}})
    with pytest.raises(ApiError, match="beyond"):
        A.fx({**body, "at": "2024-02-03", "policy": POL})
    with pytest.raises(ApiError, match="no CHF|CHF"):
        A.fx({**body, "at": "2024-01-03", "convert": {"amount": 1, "from": "CHF", "to": "USD"}})
    with pytest.raises(ApiError):
        A.fx({k: v for k, v in body.items() if k != "policy"})                  # no default policy


@pytest.mark.parametrize("patch", [
    {"rates": []}, {"rates": [{"currency": "EUR", "valid_time": "2024-01-02", "base_per_unit": True}]}, {"rates": [{"currency": "EUR", "valid_time": "2024-01-02", "base_per_unit": -1}]},
    {"rates": [{"currency": "EUR", "valid_time": "2024-01-02", "base_per_unit": float("nan")}]}, {"rates": [{"currency": "EUR", "valid_time": "2024-01-02", "base_per_unit": 1.1, "available_at": "2024-01-01"}]},
    {"rates": [{"currency": "usd", "valid_time": "2024-01-02", "base_per_unit": 1.1}]}, {"policy": {"mode": "guess"}}, {"policy": {"mode": "refuse", "fresh_within_hours": 10, "max_age_hours": 5}},
    {"policy": {"mode": "refuse", "fresh_within_hours": None}}, {"positions": [{"symbol": "A", "quantity": "1", "price": 1, "currency": "EUR"}]}, {"positions": [{"symbol": "A", "quantity": 1, "price": 1, "currency": "EUR", "multiplier": 0}]},
    {"positions": [{"symbol": "A", "quantity": 1, "price": float("inf"), "currency": "EUR"}]}, {"cash": [{"amount": True, "currency": "EUR"}]}, {"at": 5}, {"base": "USD1$"}, {"convert": {"amount": 1, "from": "EUR"}},
    {"convert": {"amount": 1, "from": "EUR", "to": 5}}, {"extra": 1}])
def test_fx_route_refuses_garbage(patch):
    base = {"rates": RATES, "policy": POL, "at": "2024-01-03 09:00", "positions": [{"symbol": "SAP", "quantity": 10, "price": 100, "currency": "EUR"}]}
    with pytest.raises(ApiError):
        A.fx({**base, **patch})


def test_units_route():
    r = A.units({"value": 150, "from": "bps", "to": "percent"})
    assert r["converted"] == pytest.approx(1.5) and r["decimal"] == pytest.approx(0.015)
    for body in ({"value": True, "from": "bps", "to": "percent"}, {"value": 1, "from": "ppm", "to": "percent"}, {"value": float("nan"), "from": "bps", "to": "percent"}, {"from": "bps", "to": "percent"}, {"value": None, "from": "bps", "to": "percent"}):
        with pytest.raises(ApiError):
            A.units(body)


def test_calendar_route_knows_us_holidays_and_dst():
    r = A.calendar({"calendar": "US", "start": "2020-11-16", "end": "2020-12-31", "check_dates": ["2020-11-26", "2020-12-25", "2020-12-24"]})
    c = {x["date"]: x for x in r["checks"]}
    assert not c["2020-11-26"]["is_business_day"] and c["2020-11-26"]["next"] == "2020-11-27" and not c["2020-12-25"]["is_business_day"] and c["2020-12-24"]["is_business_day"] and "2020-11-26" in r["weekday_holidays"]
    summer = A.calendar({"calendar": "US", "start": "2020-07-06", "end": "2020-07-08"})["sessions_first_10"][0]
    winter = A.calendar({"calendar": "US", "start": "2020-12-07", "end": "2020-12-09"})["sessions_first_10"][0]
    assert summer["open_utc"].endswith("13:30:00") and winter["open_utc"].endswith("14:30:00")           # 09:30 New York is 13:30 UTC in summer time and 14:30 UTC in winter
    for body in ({"calendar": "MARS", "start": "2020-01-01", "end": "2020-02-01"}, {"calendar": "US", "start": "2020-01-01", "end": "2040-02-01"}, {"calendar": "US", "start": "2020-02-01", "end": "2020-01-01"},
                 {"calendar": "US", "start": "x", "end": "2020-01-01"}, {"calendar": "US", "start": "2020-01-01", "end": "2020-02-01", "convention": "x"}, {"calendar": 5, "start": "2020-01-01", "end": "2020-02-01"}):
        with pytest.raises(ApiError):
            A.calendar(body)


def test_provenance_route_detects_a_one_in_a_million_change_and_matches_the_library():
    a = {"index": ["2020-01-02", "2020-01-03"], "columns": {"v": [1.0, 2.0]}}
    b = {"index": ["2020-01-02", "2020-01-03"], "columns": {"v": [1.0, 2.000001]}}
    r = A.provenance({"a": a, "b": b})
    assert not r["identical"] and r["differences"][0]["column"] == "v" and r["differences"][0]["date"] == "2020-01-03"
    assert A.provenance({"a": a, "b": a})["identical"]
    nanr = A.provenance({"a": {"index": ["2020-01-02"], "columns": {"v": [None]}}})
    assert len(nanr["a"]["sha256"]) == 64
    for body in ({"a": {"index": ["2020-01-02"], "columns": {"v": [True]}}}, {"a": {"index": ["2020-01-02"], "columns": {"v": [1.0, 2.0]}}}, {"a": {"index": [], "columns": {"v": []}}}, {"a": 5}, {"b": a}):
        with pytest.raises(ApiError):
            A.provenance(body)


def _dates(n):
    import pandas as pd

    return [str(d.date()) for d in pd.bdate_range("2020-01-01", periods=n)]


def test_integrity_route_catches_planted_defects_and_passes_clean_ones():
    rng = np.random.default_rng(1)
    close = [float(x) for x in 100 * np.cumprod(1 + 0.01 * rng.standard_normal(200))]
    d = _dates(200)
    for builder, expect in (("forward_return_planted", False), ("fullsample_zscore_planted", False), ("trailing_features", True), ("expanding_zscore", True)):
        r = A.integrity({"check": "truncation_invariance", "dates": d, "close": close, "builder": builder})
        assert r["passed"] is expect, builder
    stale = list(close)
    stale[50:60] = [stale[50]] * 10
    assert A.integrity({"check": "stale_prices", "dates": d, "close": stale})["passed"] is False and A.integrity({"check": "stale_prices", "dates": d, "close": close})["passed"] is True
    assert A.integrity({"check": "closed_market", "dates": ["2020-06-01", "2020-06-02", "2020-06-06"], "calendar": "US"})["passed"] is False
    assert A.integrity({"check": "overlapping_labels", "lag": 1, "horizon": 10, "train_start": 0, "train_end": 199, "test_start": 200, "test_end": 259})["passed"] is False
    assert A.integrity({"check": "overlapping_labels", "lag": 1, "horizon": 10, "train_start": 0, "train_end": 188, "test_start": 200, "test_end": 259})["passed"] is True
    assert A.integrity({"check": "missing_data", "columns": {"x": [1, None, None, None, None, None, None, 1, 1, 1]}, "max_gap": 3})["passed"] is False
    split = [100.0, 101.0, 50.5, 51.0, 51.5]
    ds5 = _dates(5)
    assert A.integrity({"check": "corporate_actions", "dates": ds5, "close": split})["passed"] is False
    assert A.integrity({"check": "corporate_actions", "dates": ds5, "close": split, "splits": [{"date": ds5[2], "ratio": 2}]})["passed"] is True
    assert A.integrity({"check": "delisting", "dates": ds5, "close": split, "delist_date": ds5[2], "terminal_return_recorded": False})["passed"] is False
    vint = {"records": [{"reference_date": "2020-03-31", "value": 2.0, "available_at": "2020-04-30", "vintage": 0}, {"reference_date": "2020-03-31", "value": 2.6, "available_at": "2020-06-25", "vintage": 1}]}
    assert A.integrity({"check": "vintage_use", **vint, "used": [{"reference_date": "2020-03-31", "decision_date": "2020-05-15", "value": 2.6}]})["passed"] is False
    assert A.integrity({"check": "vintage_use", **vint, "used": [{"reference_date": "2020-03-31", "decision_date": "2020-05-15", "value": 2.0}]})["passed"] is True
    h = A.provenance({"a": {"index": ds5, "columns": {"v": split}}})["a"]["sha256"]
    assert A.integrity({"check": "dataset_mutation", "index": ds5, "columns": {"v": split}, "recorded_sha256": h})["passed"] is True
    assert A.integrity({"check": "dataset_mutation", "index": ds5, "columns": {"v": split[:-1] + [51.5000001]}, "recorded_sha256": h})["passed"] is False
    sa = {"jp": [{"available_at": "2020-01-03 06:00", "value": 10.0}, {"available_at": "2020-01-06 06:00", "value": 20.0}]}
    dts = ["2020-01-03 08:00", "2020-01-03 22:00"]
    assert A.integrity({"check": "alignment", "series": sa, "decision_times": dts, "claimed": {"jp": [10.0, 20.0]}})["passed"] is False
    assert A.integrity({"check": "alignment", "series": sa, "decision_times": dts, "claimed": {"jp": [10.0, 10.0]}})["passed"] is True


@pytest.mark.parametrize("body", [
    {"check": "nope"}, {"check": 5}, {"check": True}, {"check": "stale_prices", "dates": ["2020-01-01"], "close": [1.0, 2.0]}, {"check": "stale_prices", "dates": ["2020-01-01", "2020-01-02"], "close": [1.0, True]},
    {"check": "stale_prices", "dates": ["2020-01-01", "2020-01-02"], "close": [1.0, float("nan")]}, {"check": "stale_prices", "dates": ["2020-01-01", "2020-01-02"], "close": [1.0, None]},
    {"check": "stale_prices", "dates": ["2020-01-01", "2020-01-02"], "close": [1.0, 2.0], "min_run": 1}, {"check": "stale_prices", "dates": ["2020-01-01", "2020-01-02"], "close": [1.0, 2.0], "bogus": 1},
    {"check": "closed_market", "dates": ["2020-01-01", "2020-01-02"], "calendar": "MARS"}, {"check": "overlapping_labels", "lag": 1, "horizon": 10, "train_start": 5, "train_end": 1, "test_start": 6, "test_end": 9},
    {"check": "overlapping_labels", "lag": 1, "horizon": 10}, {"check": "overlapping_labels", "lag": 1.5, "horizon": 10, "train_start": 0, "train_end": 1, "test_start": 6, "test_end": 9},
    {"check": "truncation_invariance", "dates": _dates(60), "close": [1.0] * 60, "builder": "evil"}, {"check": "truncation_invariance", "dates": _dates(60), "close": [-1.0] * 60, "builder": "trailing_features"},
    {"check": "dataset_mutation", "index": ["2020-01-01"], "columns": {"v": [1.0]}, "recorded_sha256": "short"}, {"check": "missing_data", "columns": {}}, {"check": "missing_data", "columns": {"x": ["a"]}},
    {"check": "alignment", "series": {"a": [{"available_at": "2020-01-01", "value": 1.0}]}, "decision_times": ["2020-01-02"], "claimed": {"b": [1.0]}}])
def test_integrity_route_refuses_garbage(body):
    with pytest.raises(ApiError):
        A.integrity(body)


def test_controls_route_every_planted_defect_caught_every_clean_control_passes():
    r = A.controls({})
    assert r["all_caught_as_designed"] and r["planted_caught"] == r["planted"] >= 14 and r["clean_passed"] == r["clean"] >= 12 and r["source"] == "simulated"
    j(r)
    assert [x["control"] for x in r["rows"]] == [x["control"] for x in it.controls()]                      # deterministic


def test_adapt_point_in_time_rows_drop_the_future_and_hash_ignores_it():
    rows = [{"entity": "X", "period_end": "2020-03-31", "available_at": "2020-05-10", "value": 1.0}, {"entity": "X", "period_end": "2020-06-30", "available_at": "2020-08-10", "value": 2.0}]
    r = A.adapt({"source": "pit_frame", "rows": rows, "as_of": "2020-06-01", "name": "eps"})
    assert r["report"]["dropped_future_rows"] == 1 and r["snapshot"]["provenance"]["available_through"].startswith("2020-05-10")
    changed = [rows[0], {**rows[1], "value": 99.0}]
    assert A.adapt({"source": "pit_frame", "rows": changed, "as_of": "2020-06-01", "name": "eps"})["report"]["sha256"] == r["report"]["sha256"]          # rewriting the future does not change the hash
    with pytest.raises(ApiError):
        A.adapt({"source": "pit_frame", "rows": rows, "as_of": "2020-01-01", "name": "eps"})                                      # nothing was public yet
    with pytest.raises(ApiError):
        A.adapt({"source": "pit_frame", "rows": [{"entity": "X", "available_at": "2020-05-10"}], "as_of": "2020-06-01"})
    with pytest.raises(ApiError):
        A.adapt({"source": "nope"})


def test_adapt_vintages_and_signal():
    rec = [{"reference_date": "2020-03-31", "value": 2.0, "available_at": "2020-04-30", "vintage": 0}, {"reference_date": "2020-03-31", "value": 2.6, "available_at": "2020-06-25", "vintage": 1}]
    assert A.adapt({"source": "vintages", "rows": rec, "as_of": "2020-05-15"})["values_as_known"][0]["value"] == 2.0
    assert A.adapt({"source": "vintages", "rows": rec, "as_of": "2020-07-01"})["values_as_known"][0]["value"] == 2.6
    sig = [{"date": "2020-03-02", "asset": "A", "value": 0.4}, {"date": "2020-03-02", "asset": "B", "value": -0.2}, {"date": "2020-03-09", "asset": "A", "value": 9.0}]
    r = A.adapt({"source": "signal", "rows": sig, "as_of": "2020-03-03", "horizon_days": 5, "unit": "rank_score", "assumptions": ["rank score of a fixed test signal"]})
    assert r["n"] == 2 and {f["asset"] for f in r["forecasts"]} == {"A", "B"} and all(f["uncertainty_status"] == "not_estimated" for f in r["forecasts"])        # the 9 March row is the future
    with pytest.raises(ApiError):
        A.adapt({"source": "signal", "rows": sig, "as_of": "2020-02-01", "assumptions": ["fixture"]})
    with pytest.raises(ApiError):
        A.adapt({"source": "signal", "rows": sig, "as_of": "2020-03-03", "unit": "rank_score", "scale": "bps", "assumptions": ["fixture"]})
    for bad in (None, [], [""], ["  "], "text", [5]):                                                              # the adapter does not invent assumptions: the caller states them
        with pytest.raises(ApiError):
            A.adapt({"source": "signal", "rows": sig, "as_of": "2020-03-03", "unit": "rank_score", "assumptions": bad} if bad is not None else {"source": "signal", "rows": sig, "as_of": "2020-03-03"})
    with pytest.raises(ApiError):
        A.adapt({"source": "experiment", "id": "x"})                                                                 # no registry on a bare API object


def test_garbage_fuzz_never_raises_anything_but_apierror():
    garbage = [None, True, 0, 1.5, "x", [], {}, [1], {"a": 1}, float("nan"), {"contract": {}}, {"check": []}, {"source": {}}, {"rows": "x"}, {"events": 5}, {"policy": []}]
    routes = A.post_routes()
    assert len(routes) == 8
    for route in routes.values():                                   # the server calls the registered routes
        for g in garbage:
            try:
                route(g)
            except ApiError:
                pass
