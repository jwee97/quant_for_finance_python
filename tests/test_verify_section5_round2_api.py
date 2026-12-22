"""Round-2 independent API fuzz over EVERY section-5 route (datacontracts x8 and data layer x7 + catalog): seeded garbage mutations of good bodies. Allowed outcomes: a reply that is strict JSON,
or an exception in the set the server maps to HTTP 400 (ApiError, OverflowError, TypeError, ValueError, KeyError). Anything else (IndexError, AttributeError, RecursionError, ZeroDivisionError, MemoryError,
...) would be an HTTP 500 / dropped connection. Also counts how many 400s are CLEAN (ApiError) vs mapped by the catch-all, as an observation."""
from __future__ import annotations

import copy
import json
import random
import time
import warnings
import zlib

import pytest

from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi
from src.webapp.datalayer_api import DataLayerApi
from tests.test_verify_section5_api import ATOMS, GOOD as GOOD_DC, mutate

warnings.filterwarnings("ignore")
DC, DL = DataContractsApi(), DataLayerApi()
REC = [{"entity": "US", "valid_time": "2020-03-31", "known_time": "2020-04-30", "value": 100.0}, {"entity": "US", "valid_time": "2020-03-31", "known_time": "2020-05-30", "value": 102.0}]
CHAIN = [{"stage": "data", "artifact_id": "d", "as_of": "2030-01-01"}, {"stage": "features", "artifact_id": "f", "as_of": "2030-01-01 12:00", "parents": ["d"]},
         {"stage": "forecasts", "artifact_id": "p", "as_of": "2030-01-02", "parents": ["f"]}, {"stage": "outcomes", "artifact_id": "o", "as_of": "2030-01-09", "parents": ["p"]}]
GOOD_DL = {
    "bitemporal": {"records": REC, "query": {"kind": "as_of", "known_at": "2020-05-31"}},
    "adjust": {"dates": ["2020-01-02", "2020-01-03", "2020-01-06"], "close": [100.0, 50.0, 51.0], "actions": [{"ex_date": "2020-01-03", "kind": "split", "value": 2.0}], "known_at": "2020-01-07"},
    "delisting": {"dates": ["2020-01-02", "2020-01-03", "2020-01-06"], "returns": [0.01, -0.02, 0.0], "delist_date": "2020-01-06", "policy": "performance_loss"},
    "align": {"series": {"US": [{"valid_time": "2020-01-02", "available_at": "2020-01-02 21:00", "value": 1.0}]}, "decision_times": ["2020-01-03"], "max_age_hours": 48},
    "quality": {"dates": ["2020-01-02", "2020-01-03", "2020-01-06"], "close": [1.0, 1.1, 1.2], "asset_class": "equity"},
    "pipeline": {"decision_time": "2030-01-02", "mode": "prospective", "records": CHAIN},
    "stream": {"values": [0.01, -0.01, 0.02, 0.0], "lower": -0.2, "upper": 0.2},
}
OK_EXC = (ApiError, OverflowError, TypeError, ValueError, KeyError)
NEST = lambda n: [[[]]] if n < 1 else [NEST(n - 1)]  # noqa: E731
EXTRA = ATOMS + [10 ** 5000, -10 ** 5000, 1e-320, 5e-324, "9" * 400, [0] * 3000, {"k" + str(i): i for i in range(3000)}, "1677-09-21", "\ud83d\ude00", "0.95", {"0.95": 1}, NEST(40)]


def _routes():
    return [(DC, r) for r in GOOD_DC] + [(DL, r) for r in GOOD_DL]


def _fuzz(api, route, good, n, seed):
    rng = random.Random(seed)
    clean = other = 0
    for _ in range(n):
        body = copy.deepcopy(good)
        for _k in range(rng.choice([1, 1, 2, 3])):
            body = mutate_extra(body, rng)
        t0 = time.time()
        try:
            out = getattr(api, route)(copy.deepcopy(body))
            json.dumps(out, allow_nan=False)                                  # a reply must be strict JSON (no NaN / Infinity)
        except ApiError:
            clean += 1
        except OK_EXC:
            other += 1
        assert time.time() - t0 < 10, (route, "too slow for one request")
    return clean, other


def mutate_extra(node, rng):
    import tests.test_verify_section5_api as base
    saved = base.ATOMS
    try:
        base.ATOMS = EXTRA
        return base.mutate(node, rng)
    finally:
        base.ATOMS = saved


@pytest.mark.parametrize("api,route", _routes(), ids=lambda x: x if isinstance(x, str) else "")
def test_garbage_fuzz_every_route_stays_inside_the_400_contract(api, route):
    good = (GOOD_DC if api is DC else GOOD_DL)[route]
    json.dumps(getattr(api, route)(copy.deepcopy(good)), allow_nan=False)    # the good body works and is strict JSON
    clean, other = _fuzz(api, route, good, 400, seed=zlib.crc32(route.encode()) % 1000 + 17)
    assert clean + other > 0
    # observation, not an assertion: ``other`` are errors mapped to 400 by the server's catch-all rather than a typed ApiError


def test_catalog_and_unknown_fields():
    assert DL.catalog({})
    for route in GOOD_DL:
        b = copy.deepcopy(GOOD_DL[route])
        b["__zz"] = 1
        with pytest.raises(ApiError):
            getattr(DL, route)(b)
    for route in GOOD_DC:
        b = copy.deepcopy(GOOD_DC[route])
        b["__zz"] = 1
        with pytest.raises(ApiError):
            getattr(DC, route)(b)


@pytest.mark.parametrize("bad", [None, [], "x", 5, True])
def test_non_object_bodies_through_the_route_guard(bad):
    for path, fn in DC.post_routes().items():
        with pytest.raises(ApiError):
            fn(bad)


def test_new_level_keys_cannot_be_used_to_smuggle_through_other_contracts():
    """The level-key coercion is limited to RiskForecast var/es: a numeric-looking key elsewhere (MarketState regime probabilities, PortfolioDecision weights) stays a string label."""
    out = DC.validate({"contract": "MarketState", "record": {"as_of": "2030-03-01", "regime_probabilities": {"0.7": 0.7, "0.3": 0.3}, "probability_kind": "filtered"}})
    assert set(out["record"]["regime_probabilities"]) == {"0.7", "0.3"}


PINNED = {"calendar": {"calendar": "US", "start": "2024-01-01", "end": "2024-02-01", "check_dates": ["0001-01-01"], "convention": "following"}}


@pytest.mark.xfail(strict=True, reason="DEFECT (low): /api/datacontracts/calendar with a check date before year 1678 raises NotImplementedError ('date not yet supported on Timestamps outside the range of Python's standard library'), which the server does not map to a 400 (it is outside ApiError/OverflowError/TypeError/ValueError/KeyError), so the client gets a 500. Found by the round-2 fuzz (seeded). The same body with year 0 gives a clean ValueError")
def test_calendar_extreme_check_date_is_a_clean_400():
    with pytest.raises((ApiError, OverflowError, TypeError, ValueError, KeyError)):
        DC.calendar(copy.deepcopy(PINNED["calendar"]))


@pytest.mark.xfail(strict=True, reason="DEFECT (low): /api/data/layer/quality is not cost-capped by the date SPAN: a 3-row request whose first date is 0001-01-01 spends ~8-11 s CPU (a business-day calendar over two millennia) while the sizes caps assume 'answers in seconds'; the brief requires a request to answer in seconds. A span cap (or a date range refusal) is the fix")
def test_quality_with_a_two_thousand_year_span_answers_fast():
    body = {"dates": ["0001-01-01", "2020-01-03", "2020-01-06"], "close": [1.0, 1.1, 1.2], "asset_class": "equity"}
    t0 = time.time()
    try:
        DL.quality(body)
    except (ApiError, ValueError):
        pass
    assert time.time() - t0 < 2.0
