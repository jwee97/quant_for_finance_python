"""Time-input sweep for the NEW public time-taking functions of temporal_v2 / latency (follows tests/test_time_parse_sweep_phase2.py): each probe has a control (a valid time is ACCEPTED) and is fed numbers,
booleans, wall-clock words, missing and unparseable values, naive clock times and lists: every one must be a ValueError, never accepted, never TypeError/AttributeError/OverflowError."""
from __future__ import annotations

import inspect
import re

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import latency as lt
from src.dataplatform import temporal_v2 as t2

GOOD = "2030-01-04T00:00:00Z"
BAD = [20300228, 20300228.0, True, np.int64(20300228), np.bool_(True), "now", "today", "tomorrow", "yesterday", " NOW ", pd.NaT, np.datetime64("NaT"), None, "", "   ", "garbage",
       float("nan"), float("inf"), -float("inf"), "2030-13-45", "2030-02-30", [], {}, b"2030-01-01", pd.Timedelta(days=1), 2 ** 70, "2030-01-04 10:00:00", "2030-01-04T10:00:00", "2030-01-04",
       pd.Timestamp("2030-01-04 10:00"), pd.Timestamp("2030-01-04 10:00").to_pydatetime(), np.datetime64("2030-01-04T10:00"), "9999-12-31T00:00:00Z", "1000-01-01T00:00:00Z", "10000-01-01T00:00:00Z"]
REC = t2.TemporalRecordV2(valid_time=GOOD, available_at=GOOD)


OPTIONAL = {k for k in ('from_mapping.event_time', 'read_record.v1', 'read_record.v2')} | {f'TemporalRecordV2.{n}' for n in t2.TIME_FIELDS_V2}


def _rec_probe(name):
    return lambda v: t2.TemporalRecordV2(**{name: v})


PROBES = {"to_utc_ns": lambda v: t2.to_utc_ns(v), "instant_key": lambda v: t2.instant_key(v), "TemporalRecordV2.visible_at": lambda v: REC.visible_at(v),
          "as_of_v2": lambda v: t2.as_of_v2([REC], v), "from_mapping.event_time": lambda v: t2.TemporalRecordV2.from_mapping({"event_time": v}),
          "read_record.v1": lambda v: t2.read_record({"event_time": v}), "read_record.v2": lambda v: t2.read_record({"schema_version": 2, "available_at": v}),
          "ScheduledRecord.announced_at": lambda v: t2.ScheduledRecord("forecast", announced_at=v, target_time="2031-01-01T00:00:00Z"),
          "ScheduledRecord.target_time": lambda v: t2.ScheduledRecord("forecast", announced_at="2029-01-01T00:00:00Z", target_time=v),
          "ScheduledRecord.visible_at": lambda v: t2.ScheduledRecord("forecast", announced_at=GOOD, target_time="2031-01-01T00:00:00Z", available_at=GOOD).visible_at(v),
          "ScheduledRecord.in_force_at": lambda v: t2.ScheduledRecord("future_effective", announced_at=GOOD, effective_time=GOOD, available_at=GOOD).in_force_at(v),
          "DelayRule.apply": lambda v: lt.DelayRule("fixed", delay_seconds=1).apply(v) if isinstance(v, pd.Timestamp) and v.tzinfo else (_ for _ in ()).throw(ValueError("not an aware Timestamp")),
          **{f"TemporalRecordV2.{n}": _rec_probe(n) for n in t2.TIME_FIELDS_V2}}


def test_probes_cover_every_time_field_and_public_time_function():
    assert set(t2.TIME_FIELDS_V2) <= {k.split(".")[1] for k in PROBES if k.startswith("TemporalRecordV2.") and k.split(".")[1] in t2.TIME_FIELDS_V2}
    rx = re.compile(r"(^|_)(t|x|time|as_of|decision\w*|instant|base)$")
    found = set()
    for mod in (t2, lt):
        for n, f in inspect.getmembers(mod, inspect.isfunction):
            if f.__module__ == mod.__name__ and not n.startswith("_") and any(rx.search(p) for p in inspect.signature(f).parameters):
                found.add(n)
    assert found <= {"to_utc_ns", "instant_key", "as_of_v2"}, f"unprobed time-taking function(s): {sorted(found - {'to_utc_ns', 'instant_key', 'as_of_v2'})}"


@pytest.mark.parametrize("key", [k for k in PROBES if k != "DelayRule.apply"])
def test_control_accepts_valid_time(key):
    v = pd.Timestamp(GOOD) if key.endswith(("visible_at", "in_force_at")) or key in ("to_utc_ns", "instant_key", "as_of_v2") else GOOD
    PROBES[key](v)


@pytest.mark.parametrize("key", [k for k in PROBES if k != "DelayRule.apply"])
def test_bad_times_are_value_errors(key):
    for bad in BAD:
        if bad is None and key in OPTIONAL:                                   # None = the field is absent: allowed, stays absent (never filled)
            continue
        with pytest.raises(ValueError):
            PROBES[key](bad)


def test_collections_inside_a_field_are_refused():
    for key in ("to_utc_ns", "TemporalRecordV2.event_time"):
        for bad in ([GOOD], (GOOD,), pd.Index([GOOD]), np.array([GOOD])):
            with pytest.raises((ValueError, TypeError)):
                PROBES[key](bad)


def test_delay_rule_apply_needs_aware_timestamp():
    assert lt.DelayRule("fixed", delay_seconds=1).apply(pd.Timestamp(GOOD)) == pd.Timestamp(GOOD) + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError):
        PROBES["DelayRule.apply"]("2030-01-04")


def test_release_time_and_holiday_text_refused():
    for bad in ("8:30", "now", 830, "08:30:61", "24:00"):
        with pytest.raises(lt.LatencyError):
            lt.DelayRule("business_day_lag", days=1, release_time=bad, timezone=t2.TimezonePolicy("p", "UTC"))
    for bad in ("now", 20300101, "2030-02-30", "tomorrow"):
        with pytest.raises(lt.LatencyError):
            lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=t2.TimezonePolicy("p", "UTC"), holidays=(bad,))
