"""Section 5 round-3: API caps and a leaf-by-leaf garbage fuzz of every datacontracts and data-layer route. The server maps ApiError and (OverflowError, TypeError, ValueError, KeyError) to HTTP 400 and
everything else to 500, so a 'clean' result here is one of those five families; anything else is a 500 defect. Every call is also timed (the brief requires a request to answer in seconds)."""
from __future__ import annotations

import copy
import json
import time

import numpy as np
import pytest

from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi
from src.webapp.datalayer_api import DataLayerApi

DC, DL = DataContractsApi(), DataLayerApi()
FOUR_HUNDRED = "9" * 400
CLEAN = (ApiError, OverflowError, TypeError, ValueError, KeyError)
PROV = {"source": "simulated"}
D = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
LONG = [f"2020-{m:02d}-{d:02d}" for m in (1, 2, 3) for d in range(1, 28)]
BIZ = [str(x.date()) for x in __import__("pandas").bdate_range("2020-01-01", periods=70)]
PX = [100.0 + i * 0.5 for i in range(70)]
ALPHA = {"asset": "A", "as_of": "2030-03-01", "horizon_days": 5, "value": 0.01, "unit": "simple_return", "model_version": "m1", "provenance": PROV, "uncertainty_sd": 0.02, "assumptions": ["a stated assumption"]}

SEEDS = {
    ("dc", "validate", "alpha"): {"contract": "AlphaForecast", "record": ALPHA},
    ("dc", "validate", "dist"): {"contract": "DistributionForecast", "record": {"asset": "A", "as_of": "2030-03-01", "horizon_days": 5, "model_version": "m", "provenance": PROV, "levels": [0.1, 0.9], "values": [-1.0, 1.0], "assumptions": ["a"]}},
    ("dc", "validate", "risk"): {"contract": "RiskForecast", "record": {"as_of": "2030-03-01", "horizon_days": 1, "volatility": 0.1, "model_version": "r", "provenance": PROV, "var": {"0.95": 0.02}, "es": {"0.95": 0.03}, "assumptions": ["a"]}},
    ("dc", "validate", "evidence"): {"contract": "ResearchEvidence", "record": {"claim": "c", "kind": "historical", "method": "m", "statistic": {"e": 3.0}, "assumptions": ["a"], "n_observations": 10, "as_of": "2030-03-01", "provenance": PROV}},
    ("dc", "validate", "decision"): {"contract": "PortfolioDecision", "record": {"decision_id": "d", "as_of": "2030-03-01", "weights": {"A": 1.0}, "objective": "o", "solver_status": "optimal", "constraints": {"long_only": True}}},
    ("dc", "validate", "artifact"): {"contract": "ModelArtifact", "record": {"artifact_id": "m", "kind": "k", "version": "v", "fit_cutoff": "2030-01-01", "config_hash": "h"}},
    ("dc", "adapt", "pit"): {"source": "pit_frame", "rows": [{"entity": "A", "available_at": "2020-01-01", "value": 1.0}, {"entity": "A", "available_at": "2020-01-05", "value": 2.0}], "as_of": "2020-01-03", "name": "s"},
    ("dc", "adapt", "vint"): {"source": "vintages", "rows": [{"reference_date": "2019-12-31", "available_at": "2020-01-02", "value": 1.0}], "as_of": "2020-01-03", "name": "s"},
    ("dc", "adapt", "signal"): {"source": "signal", "rows": [{"date": "2020-01-01", "asset": "A", "value": 0.1}, {"date": "2020-01-01", "asset": "B", "value": 0.3}], "as_of": "2020-01-03", "horizon_days": 5, "assumptions": ["score is a rank"]},
    ("dc", "universe", "u"): {"name": "u", "events": [{"security": "A", "kind": "add", "effective": "2010-01-01"}, {"security": "A", "kind": "remove", "effective": "2015-01-01", "known": "2015-02-01"}],
                              "coverage": [{"effective": "2005-01-01", "status": "complete"}], "query": {"dates": ["2012-01-01", "2016-01-01"], "securities": ["A"], "as_known": "decision", "strict": False}},
    ("dc", "fx", "fx"): {"base": "USD", "rates": [{"currency": "EUR", "valid_time": "2024-03-01", "base_per_unit": 1.1}], "policy": {"mode": "refuse", "fresh_within_hours": 24, "max_age_hours": 120}, "at": "2024-03-01",
                         "positions": [{"symbol": "X", "quantity": 2, "price": 10.0, "currency": "EUR"}], "cash": [{"amount": 5, "currency": "USD"}], "convert": {"amount": 100, "from": "EUR", "to": "USD"}},
    ("dc", "units", "u"): {"value": 1.5, "from": "percent", "to": "bps"},
    ("dc", "calendar", "c"): {"calendar": "US", "start": "2024-01-01", "end": "2024-02-01", "check_dates": ["2024-01-15"], "convention": "following"},
    ("dc", "provenance", "p"): {"a": {"index": D, "columns": {"x": [1.0, 2.0, 3.0, 4.0, 5.0]}}, "b": {"index": D, "columns": {"x": [1.0, 2.0, 3.0, 4.0, 6.0]}}},
    ("dc", "integrity", "trunc"): {"check": "truncation_invariance", "dates": BIZ, "close": PX, "builder": "trailing_features"},
    ("dc", "integrity", "stale"): {"check": "stale_prices", "dates": D, "close": [1.0, 1.0, 1.0, 1.0, 2.0], "min_run": 3},
    ("dc", "integrity", "closed"): {"check": "closed_market", "dates": D, "calendar": "US"},
    ("dc", "integrity", "missing"): {"check": "missing_data", "columns": {"a": [1.0, None, 3.0]}, "max_share": 0.1, "max_gap": 2},
    ("dc", "integrity", "overlap"): {"check": "overlapping_labels", "lag": 1, "horizon": 5, "train_start": 0, "train_end": 50, "test_start": 55, "test_end": 80, "embargo": 2},
    ("dc", "integrity", "align"): {"check": "alignment", "series": {"s": [{"available_at": "2020-01-01", "value": 1.0}]}, "decision_times": ["2020-01-02"], "claimed": {"s": [1.0]}},
    ("dc", "integrity", "vintage"): {"check": "vintage_use", "records": [{"reference_date": "2019-12-31", "value": 1.0, "available_at": "2020-01-02"}], "used": [{"reference_date": "2019-12-31", "decision_date": "2020-01-05", "value": 1.0}]},
    ("dc", "integrity", "corp"): {"check": "corporate_actions", "dates": BIZ[:10], "close": PX[:10], "splits": [{"date": BIZ[5], "ratio": 2.0}]},
    ("dc", "integrity", "delist"): {"check": "delisting", "dates": D, "close": [1.0, 1.1, 1.2, 1.3, 1.4], "delist_date": "2020-01-07", "terminal_return_recorded": False},
    ("dc", "integrity", "mut"): {"check": "dataset_mutation", "index": D, "columns": {"x": [1.0, 2.0, 3.0, 4.0, 5.0]}, "recorded_sha256": "0" * 64},
    ("dl", "bitemporal", "asof"): {"series": "s", "records": [{"entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0}], "query": {"kind": "as_of", "known_at": "2020-02-01", "entity": "e"}},
    ("dl", "bitemporal", "hist"): {"records": [{"entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0}], "query": {"kind": "history", "entity": "e", "valid_time": "2020-01-01"}},
    ("dl", "bitemporal", "snap"): {"records": [{"entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0}], "query": {"kind": "snapshot", "known_at": "2020-02-01"}},
    ("dl", "adjust", "a"): {"dates": D, "close": [10.0, 11.0, 5.5, 5.6, 5.7], "actions": [{"ex_date": "2020-01-03", "kind": "split", "value": 2.0}], "known_at": "2020-01-06"},
    ("dl", "delisting", "d"): {"dates": D, "returns": [0.1, 0.1, 0.1, 0.1, 0.1], "delist_date": "2020-01-06", "policy": "zero_optimistic"},
    ("dl", "align", "a"): {"series": {"s": [{"available_at": "2020-01-01", "value": 1.0}]}, "decision_times": ["2020-01-02"], "max_age_hours": 100},
    ("dl", "quality", "q"): {"dates": D, "close": [1.0, 1.1, 1.2, 1.3, 1.4], "asset_class": "equity"},
    ("dl", "pipeline", "p"): {"run_id": "r", "decision_time": "2020-01-01", "mode": "prospective", "records": [{"stage": "data", "artifact_id": "d", "as_of": "2020-01-01", "recorded_at": "2020-01-01 10:00"}]},
    ("dl", "stream", "s"): {"values": [0.1, 0.2, 0.3, 0.4], "lower": -1.0, "upper": 1.0, "null_mean": 0.0, "alpha": 0.05},
}


def _call(key, body):
    if key[0] == "dc":
        return DC.post_routes()[f"/api/datacontracts/{key[1]}"](copy.deepcopy(body))        # through the route guard, as the server calls it
    return getattr(DL, key[1])(copy.deepcopy(body))


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
@pytest.mark.parametrize("key", list(SEEDS), ids=lambda k: "/".join(k))
def test_every_seed_is_a_valid_request(key):
    out = _call(key, SEEDS[key])
    assert isinstance(out, dict)
    json.dumps(out, allow_nan=False)                 # a response never carries NaN/inf (it would not be JSON)


def _leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, path + (k,))
        yield ("DICT", path)
    elif isinstance(node, list):
        for i, v in enumerate(node[:3]):
            yield from _leaves(v, path + (i,))
        yield ("LIST", path)
    else:
        yield ("LEAF", path)


def _set(node, path, value):
    if not path:
        return value
    node = copy.deepcopy(node)
    cur = node
    for p in path[:-1]:
        cur = cur[p]
    cur[path[-1]] = value
    return node


GARBAGE = [True, False, None, "x", "", " ", float("nan"), float("inf"), -float("inf"), 10**400 if False else int(FOUR_HUNDRED), FOUR_HUNDRED, [], {}, [[]], {"a": 1}, 1e308, -1, 0, "0001-01-01", "9999-12-31", "2030-02-30", 20300228, 1.5e18, "\x00", "é" * 300]


def _mutations(body):
    for kind, path in _leaves(body):
        if kind == "DICT":
            yield path + ("__unknown__",), "unknown_field", {**_get(body, path), "__unknown__": 1}, path
        for g in GARBAGE:
            if not path and kind == "LEAF":
                continue                                        # the server itself refuses a non-object body before any route runs
            if kind == "LEAF" or g in ([], {}, None, "x", True):
                yield path, g, _set(body, path, g)


def _get(body, path):
    cur = body
    for p in path:
        cur = cur[p]
    return cur


KNOWN_500 = {("dc", "integrity", "corp"): {(("splits", 0, "ratio"), 0)}}


def test_a_zero_split_ratio_is_a_400():
    body = copy.deepcopy(SEEDS[("dc", "integrity", "corp")])
    body["splits"][0]["ratio"] = 0
    try:
        _call(("dc", "integrity", "corp"), body)
    except CLEAN:
        return
    except BaseException as error:        # noqa: BLE001
        pytest.fail(f"{type(error).__name__}: {error}")


@pytest.mark.parametrize("key", list(SEEDS), ids=lambda k: "/".join(k))
def test_leaf_by_leaf_garbage_never_gives_a_500_and_is_fast(key):
    body = SEEDS[key]
    bad, slow, n = [], [], 0
    for item in _mutations(body):
        if item[1] == "unknown_field":
            _, _, sub, parent = item
            mutated = _set(body, parent, sub) if parent else sub
            label = ("unknown", parent)
        else:
            path, g, mutated = item
            label = (path, g if not isinstance(g, str) or len(g) < 20 else g[:20] + "...")
        n += 1
        t0 = time.time()
        try:
            _call(key, mutated)
        except CLEAN:
            pass
        except BaseException as error:               # noqa: BLE001
            bad.append((label, f"{type(error).__name__}: {str(error)[:100]}"))
        dt = time.time() - t0
        if dt > 3.0:
            slow.append((label, round(dt, 1)))
    assert n > 0
    bad = [b for b in bad if b[0] not in KNOWN_500.get(key, ())]            # pinned separately below as a strict xfail with its minimal repro
    assert not bad, f"{len(bad)} of {n} mutations would be HTTP 500: {bad[:6]}"
    assert not slow, f"slow (>3 s) mutations: {slow[:6]}"


# ------------------------------------------------------------------------------------------------------------------------------ range and cost caps
@pytest.mark.parametrize("bad", ["1699-12-31", "0001-01-01", "2251-01-01", "9999-12-31", "1677-09-21", "2262-04-12", "-0001-01-01"])
def test_dates_outside_1700_2250_are_a_400_on_every_date_position(bad):
    with pytest.raises(CLEAN):
        DC.calendar({"calendar": "US", "start": bad, "end": "2024-02-01"})
    with pytest.raises(CLEAN):
        DC.calendar({"calendar": "US", "start": "2024-01-01", "end": "2024-02-01", "check_dates": [bad]})
    with pytest.raises(CLEAN):
        DC.universe({"name": "u", "events": [{"security": "A", "kind": "add", "effective": bad}], "query": {"dates": ["2020-01-01"], "securities": ["A"]}})
    with pytest.raises(CLEAN):
        DC.adapt({**SEEDS[("dc", "adapt", "pit")], "as_of": bad})
    with pytest.raises(CLEAN):
        DC.fx({**SEEDS[("dc", "fx", "fx")], "at": bad})
    with pytest.raises(CLEAN):
        DC.integrity({**SEEDS[("dc", "integrity", "delist")], "delist_date": bad})
    body = {"dates": [bad, "2020-01-03", "2020-01-06"], "close": [1.0, 1.1, 1.2], "asset_class": "equity"}
    t0 = time.time()
    try:
        DL.quality(body)
    except CLEAN:
        pass
    assert time.time() - t0 < 2.0


@pytest.mark.parametrize("year", [1700, 1701, 2249, 2250])
def test_the_boundary_years_are_accepted_by_the_calendar_route(year):
    out = DC.calendar({"calendar": "US", "start": f"{year}-06-01", "end": f"{year}-06-30", "check_dates": [f"{year}-06-15"]})
    assert out


def test_the_quality_span_cap_is_measured_not_guessed_and_a_just_under_cap_series_is_fast():
    from src.research import datalayer as dl

    cap = dl.MAX_QUALITY_SPAN_YEARS
    assert 0 < cap <= 100 and dl.QUALITY_SECONDS_PER_YEAR > 0
    import pandas as pd

    start = pd.Timestamp("2020-01-01") - pd.DateOffset(years=int(cap) - 1)
    body = {"dates": [str(start.date()), "2019-12-31", "2020-01-02"], "close": [1.0, 1.1, 1.2], "asset_class": "equity"}
    t0 = time.time()
    DL.quality(body)
    assert time.time() - t0 < 5.0
    over = {"dates": [str((pd.Timestamp("2020-01-01") - pd.DateOffset(years=int(cap) + 2)).date()), "2019-12-31", "2020-01-02"], "close": [1.0, 1.1, 1.2]}
    t0 = time.time()
    with pytest.raises(ApiError, match="spans"):
        DL.quality(over)
    assert time.time() - t0 < 1.0


def test_the_documented_per_year_cost_is_within_a_factor_of_three_of_what_is_measured_now():
    import pandas as pd

    from src.research import datalayer as dl

    n = 20
    start = pd.Timestamp("2020-01-01") - pd.DateOffset(years=n)
    frame = pd.DataFrame({"close": [1.0, 1.1, 1.2]}, index=pd.to_datetime([start, "2019-12-31", "2020-01-02"]))
    t0 = time.perf_counter()
    dl.quality_score(frame, "s")
    per_year = (time.perf_counter() - t0) / n
    assert per_year < 3 * dl.QUALITY_SECONDS_PER_YEAR, (per_year, dl.QUALITY_SECONDS_PER_YEAR)
    assert dl.MAX_QUALITY_SPAN_YEARS * dl.QUALITY_SECONDS_PER_YEAR < 5.0


def test_non_dict_bodies_and_unknown_top_level_fields_are_400_through_the_route_guard():
    for path, fn in DC.post_routes().items():
        with pytest.raises(ApiError):
            fn([1, 2])
        with pytest.raises(ApiError):
            fn("x")
        with pytest.raises(CLEAN):
            fn({"__unknown__": 1})


# ------------------------------------------------------------------------------------------------------------------------------ numbers in EVERY date position of EVERY seed (not only the positions the fixer listed)
import re as _re

_DATE = _re.compile(r"^\d{4}-\d{2}-\d{2}")


def _date_leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _date_leaves(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node[:3]):
            yield from _date_leaves(v, path + (i,))
    elif isinstance(node, str) and _DATE.match(node):
        yield path


NUMERIC_DATE_CASES = [(key, path) for key in SEEDS for path in _date_leaves(SEEDS[key])]


@pytest.mark.parametrize("key,path", NUMERIC_DATE_CASES, ids=lambda x: "/".join(x) if isinstance(x, tuple) and all(isinstance(i, str) for i in x) else str(x))
def test_a_number_in_any_date_position_of_any_route_is_refused_not_read_as_1970(key, path):
    for number in (20300228, 20300228.0, 1.5e18, 0, True):
        mutated = _set(SEEDS[key], path, number)
        # a date LIST position (every element of a list of dates) is mutated one element at a time
        try:
            out = _call(key, mutated)
        except CLEAN:
            continue
        pytest.fail(f"{key} {path}: the number {number!r} was accepted as a date (response keys {sorted(out)[:5]})")
