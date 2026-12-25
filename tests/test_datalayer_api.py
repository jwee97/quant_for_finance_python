"""The research data layer's endpoints: validated requests, results equal to the library, provenance labels, refusal of look-ahead and of unsafe input."""
from __future__ import annotations

import json

import pytest

from src.webapp.api import ApiError
from src.webapp.datalayer_api import DataLayerApi

A = DataLayerApi()
REC = [{"entity": "US", "valid_time": "2020-03-31", "known_time": "2020-04-30", "value": 100.0},
       {"entity": "US", "valid_time": "2020-03-31", "known_time": "2020-05-30", "value": 102.0},
       {"entity": "US", "valid_time": "2020-03-31", "known_time": "2020-06-25", "value": 104.0}]


def test_catalog_states_conventions():
    c = A.catalog({})
    assert "delisting_policies" in c and "reinvested" in c["adjustment_convention"] and "heuristic" in c["quality_definition"]
    with pytest.raises(ApiError):
        A.catalog({"x": 1})


def test_bitemporal_as_of_history_snapshot():
    r = A.bitemporal({"records": REC, "query": {"kind": "as_of", "known_at": "2020-05-31"}})
    assert [x["value"] for x in r["rows"]] == [102.0] and r["source"] == "user_file"
    h = A.bitemporal({"records": REC, "query": {"kind": "history", "entity": "US", "valid_time": "2020-03-31"}})
    assert [x["value"] for x in h["revisions"]] == [100.0, 102.0, 104.0]
    s1 = A.bitemporal({"records": REC, "query": {"kind": "snapshot", "known_at": "2020-05-31"}})
    s2 = A.bitemporal({"records": REC + [{"entity": "US", "valid_time": "2020-03-31", "known_time": "2021-01-01", "value": 1.0}], "query": {"kind": "snapshot", "known_at": "2020-05-31"}})
    assert s1["sha256"] == s2["sha256"]


@pytest.mark.parametrize("body", [
    {"records": REC, "query": {"kind": "oops"}},
    {"records": REC, "query": {"kind": "as_of"}},
    {"records": [{"entity": "US", "valid_time": "2020-03-31", "known_time": "2020-03-01", "value": 1}], "query": {"kind": "as_of", "known_at": "2020-05-31"}},
    {"records": [{"entity": "US", "valid_time": "x"}], "query": {"kind": "as_of", "known_at": "2020-05-31"}},
    {"records": [{"entity": "US", "valid_time": "2020-03-31", "known_time": "2020-04-01", "value": True}], "query": {"kind": "as_of", "known_at": "2020-05-31"}},
    {"records": [], "query": {"kind": "as_of", "known_at": "2020-05-31"}},
    {"records": REC, "query": "as_of"}, {"records": REC, "query": {"kind": "as_of", "known_at": "2020-05-31"}, "extra": 1}])
def test_bitemporal_refuses_bad_requests(body):
    with pytest.raises(ApiError):
        A.bitemporal(body)


def test_adjust_matches_library_identity_and_known_at():
    body = {"dates": ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"], "close": [100, 101, 51, 51.5, 52], "actions": [{"ex_date": "2020-01-06", "kind": "split", "value": 2}, {"ex_date": "2020-01-08", "kind": "dividend", "value": 1.0}]}
    r = A.adjust(body)
    rows = {x["date"]: x for x in r["rows"]}
    assert rows["2020-01-06"]["total_return"] == pytest.approx(2 * 51 / 101 - 1, rel=1e-9)
    assert rows["2020-01-08"]["total_return"] == pytest.approx((52 + 1.0) / 51.5 - 1, rel=1e-9)
    early = A.adjust(body | {"known_at": "2020-01-07"})
    assert early["rows"][-1]["adjusted"] == 51.5 and len(early["rows"]) == 4


@pytest.mark.parametrize("body", [
    {"dates": ["2020-01-02"], "close": [1.0]}, {"dates": ["2020-01-02", "2020-01-02"], "close": [1, 2]}, {"dates": ["2020-01-02", "2020-01-03"], "close": [1, "a"]},
    {"dates": ["2020-01-02", "2020-01-03"], "close": [1, float("nan")]}, {"dates": ["2020-01-02", "2020-01-03"], "close": [1, 2], "actions": [{"ex_date": "2020-01-03", "kind": "merger", "value": 1}]},
    {"dates": ["2020-01-02", "2020-01-03"], "close": [1, 2], "actions": "split"}, {"dates": ["2020-01-02", "2020-01-03"], "close": [1, 2], "bogus": 1},
    {"dates": ["2020-01-02", "2020-01-03"], "close": [1, True]}, {"dates": ["a", "b"], "close": [1, 2]}])
def test_adjust_refuses_bad_requests(body):
    with pytest.raises(ApiError):
        A.adjust(body)


def test_delisting_requires_explicit_policy():
    base = {"dates": ["2020-01-02", "2020-01-03"], "returns": [0.01, -0.02], "delist_date": "2020-01-03"}
    with pytest.raises(ApiError):
        A.delisting(base)                                                       # no default treatment
    with pytest.raises(ApiError):
        A.delisting(base | {"policy": "supplied"})
    r = A.delisting(base | {"policy": "performance_loss"})
    assert r["terminal_return"] == -0.30 and "ASSUMPTION" in r["assumption"]
    s = A.delisting(base | {"policy": "supplied", "delist_return": -0.5})
    assert s["returns"][-1]["return"] == pytest.approx(0.98 * 0.5 - 1)
    with pytest.raises(ApiError):
        A.delisting(base | {"policy": "supplied", "delist_return": "x"})


def test_align_and_quality():
    r = A.align({"series": {"us": [{"available_at": "2020-01-02 21:00", "value": 1}, {"available_at": "2020-01-03 21:00", "value": 2}]}, "decision_times": ["2020-01-03 08:00", "2020-01-03 22:00"]})
    assert [x["us"] for x in r["rows"]] == [1.0, 2.0]
    for bad in ({"series": {}, "decision_times": ["2020-01-03"]}, {"series": {"a": [{"available_at": "2020-01-02"}]}, "decision_times": ["2020-01-03"]},
                {"series": {"a": [{"available_at": "2020-01-02", "value": 1}]}, "decision_times": []}, {"series": {"a": [{"available_at": "2020-01-02", "value": 1}]}, "decision_times": ["2020-01-03"], "max_age_hours": -1}):
        with pytest.raises(ApiError):
            A.align(bad)
    dates = [str(d.date()) for d in __import__("pandas").bdate_range("2020-01-01", periods=60)]
    q = A.quality({"dates": dates, "close": [100 + 0.1 * i for i in range(60)]})
    assert 0 < q["score"] <= 100 and "definition" in q
    with pytest.raises(ApiError):
        A.quality({"dates": dates, "close": [1.0] * 60, "asset_class": "bond"})


def test_replies_are_json_safe():
    r = A.bitemporal({"records": REC + [{"entity": "US", "valid_time": "2020-06-30", "known_time": "2020-07-30", "value": None}], "query": {"kind": "as_of", "known_at": "2020-12-31"}})
    json.dumps(r, allow_nan=False)


# ----------------------------------------------------------------------------------------------- pipeline and stream
CHAIN = [{"stage": "data", "artifact_id": "d", "as_of": "2030-01-01"}, {"stage": "features", "artifact_id": "f", "as_of": "2030-01-01 12:00", "parents": ["d"]},
         {"stage": "forecasts", "artifact_id": "p", "as_of": "2030-01-02", "parents": ["f"]}, {"stage": "outcomes", "artifact_id": "o", "as_of": "2030-01-09", "parents": ["p"]}]


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (its CHAIN fixture feeds the zone-less clock '2030-01-01 12:00'). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_verify_phase2_section5r17_legacy.py; skip is applied by tests/retired_round17.txt.
def test_pipeline_route_validates_and_names_problems():
    ok = A.pipeline({"decision_time": "2030-01-02", "records": CHAIN})
    assert ok["problems"] == [] and ok["present"] == ["data", "features", "forecasts", "outcomes"] and ok["complete"] is False and "alpha_combination" in ok["skipped"]
    bad = A.pipeline({"decision_time": "2030-01-02", "records": CHAIN[:1] + [{**CHAIN[1], "as_of": "2030-01-05"}]})
    assert any("look-ahead" in p for p in bad["problems"])
    pro = A.pipeline({"decision_time": "2030-01-02", "mode": "prospective", "records": CHAIN})
    assert any("no recorded_at" in p for p in pro["problems"])


@pytest.mark.parametrize("body", [
    {"decision_time": "2030-01-02", "records": [{"stage": "nope", "artifact_id": "x", "as_of": "2030-01-01"}]},
    {"decision_time": "2030-01-02", "records": [{"stage": "data", "artifact_id": "x"}]},
    {"decision_time": "2030-01-02", "records": [{"stage": "features", "artifact_id": "x", "as_of": "2030-01-01", "parents": ["ghost"]}]},
    {"decision_time": "2030-01-02", "records": [{"stage": "data", "artifact_id": "x", "as_of": "2030-01-01", "parents": "y"}]},
    {"decision_time": "2030-01-02", "mode": "live", "records": CHAIN}, {"records": CHAIN}, {"decision_time": "2030-01-02", "records": []},
    {"decision_time": "2030-01-02", "records": CHAIN + CHAIN[:1]}])
def test_pipeline_route_refuses_bad_records(body):
    with pytest.raises(ApiError):
        A.pipeline(body)


def test_stream_route_matches_the_incremental_evaluator_and_refuses_out_of_bounds():
    import numpy as np

    from src.research import pipeline as P
    x = [float(v) for v in np.clip(np.random.default_rng(1).normal(0.03, 0.03, 120), -0.2, 0.2)]
    r = A.stream({"values": x, "lower": -0.2, "upper": 0.2})
    ev = P.StreamEvaluator(-0.2, 0.2, grid=101)
    for v in x[:60]:
        o = ev.append(v)
    assert r["path"][59]["final_e"] == pytest.approx(o["final_e"], rel=1e-9) and r["final"]["step"] == 120
    for bad in ({"values": x + [0.9], "lower": -0.2, "upper": 0.2}, {"values": x, "lower": 0.2, "upper": -0.2}, {"values": x, "lower": -0.2}, {"values": x, "lower": -0.2, "upper": 0.2, "alpha": 2},
                {"values": [0.1], "lower": -0.2, "upper": 0.2}, {"values": x, "lower": -0.2, "upper": 0.2, "extra": 1}):
        with pytest.raises(ApiError):
            A.stream(bad)
