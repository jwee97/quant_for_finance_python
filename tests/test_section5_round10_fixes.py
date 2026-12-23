"""Round-10 fixes: the shared helpers, the record decorator, the function-level instant/duration/count fixes, and a DIFFERENTIAL check that every legitimate input still gives exactly what the pre-round tip gave
(``tests/time_round10_tip_battery.json`` was recorded by running the same battery on the tip before this round)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils.numeric import finite_limit, positive_int
from src.utils.timefields import time_fields
from src.utils.timeparse import as_timestamp, format_time, ns_clamped, parse_clock, parse_duration, parse_time


def _battery() -> dict:
    out = {}
    legit = ["2030-02-28", "2030-02-28 16:00", "2030-02-28T16:00:00Z", pd.Timestamp("2030-02-28 16:00"), dt.datetime(2030,2,28,16), dt.date(2030,2,28), np.datetime64("2030-02-28T16:00"), np.str_("2030-02-28"), pd.Timestamp("2030-02-28 17:00", tz="Europe/Paris")]
    def R(f):
        try: return str(f())
        except Exception as e: return "ERR:"+type(e).__name__
    for i, v in enumerate(legit):
        out[f"parse_time{i}"] = R(lambda: parse_time(v, "t"))
        out[f"as_ts{i}"] = R(lambda: as_timestamp(v, naive=True, required=True))
    for d in ["1D", "90min", "2h", "1 day", "0:30:00", "PT1H", pd.Timedelta(hours=3), dt.timedelta(minutes=5), np.timedelta64(5, "m"), "3d 4h", 3600.0, "1D"]:
        out[f"dur_{d!r}"] = R(lambda: parse_duration(d, "d"))
    from src.instruments.calendars import get_calendar
    cal = get_calendar("US") if True else None
    out["addbd"] = R(lambda: cal.add_business_days(pd.Timestamp("2030-02-28"), 5))
    out["bd"] = R(lambda: len(cal.business_days("2030-01-01", "2030-12-31")))
    from src.swaps.schedules import unadjusted_dates
    try: out["sched"] = R(lambda: [str(x) for x in unadjusted_dates(pd.Timestamp("2030-01-15"), pd.Timestamp("2035-01-15"), "6M")])
    except Exception as e: out["sched"] = "ERR"+str(e)[:40]
    from src.assets.rates import cashflow_schedule
    out["cf"] = R(lambda: cashflow_schedule(5, 0.04, 2)[0].tolist())
    from src.assets.futures import contract_calendar
    out["cc"] = R(lambda: contract_calendar("2030-01-01", "2030-12-31", rule="third_friday").to_dict("list"))
    from src.marketdata.storage import _bound
    out["bound"] = [R(lambda: _bound(x, "end", d, e)) for x in ("2030-01-01", "2030-01-01 12:00", pd.Timestamp("2030-01-01"), dt.date(2030,1,1), "2030-01-01T12:00:00Z") for d in (True, False) for e in (True, False)]
    from src.research.datalayer import _iso
    out["iso"] = R(lambda: _iso("2030-01-01 10:00"))
    from src.utils.cancellation import every
    out["every"] = R(lambda: callable(every(100, 5)))
    from src.forecast.scoring import stride_for
    out["stride"] = R(lambda: [stride_for(5, 1), stride_for(10, 3), stride_for(1, 1)])
    return out

def test_every_legitimate_input_of_the_battery_gives_what_the_pre_round_tip_gave():
    expected = json.loads((Path(__file__).with_name("time_round10_tip_battery.json")).read_text())
    got = json.loads(json.dumps(_battery(), default=str))
    assert {k: v for k, v in got.items() if v != expected.get(k)} == {}
    assert set(got) == set(expected)


def test_parse_clock_accepts_a_wall_clock_and_refuses_the_rest():
    assert parse_clock("10:30", "t") == pd.Timedelta(hours=10, minutes=30)
    assert parse_clock("23:59:59", "t") == pd.Timedelta(hours=23, minutes=59, seconds=59)
    for bad in ("25:00", "10:60", "garbage", "", None, float("nan"), True, 1030, "10:30:61", pd.NaT):
        with pytest.raises(ValueError):
            parse_clock(bad, "t")


def test_format_time_pads_the_year_and_ns_clamped_saturates():
    assert format_time(pd.Timestamp("2030-01-02 03:04"), "%Y-%m-%d") == "2030-01-02"
    assert format_time(pd.Timestamp("0500-01-02"), "%Y-%m-%d") == "0500-01-02"
    far = pd.Timestamp("2300-01-01")
    assert ns_clamped(pd.Timestamp("2030-01-01")) == pd.Timestamp("2030-01-01").value
    assert ns_clamped(far) > ns_clamped(pd.Timestamp("2200-01-01")) or ns_clamped(far) == np.iinfo(np.int64).max


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "5", 2.5, 0, -1, None])
def test_positive_int_refuses_what_is_not_a_positive_whole_number(bad):
    with pytest.raises(ValueError):
        positive_int(bad, "step")


def test_positive_int_returns_an_int():
    assert positive_int(5, "n") == 5 and isinstance(positive_int(5.0, "n"), int) and positive_int(0, "n", low=0) == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, True, "x"])
def test_finite_limit_refuses_nan_inf_negative_and_flags(bad):
    with pytest.raises(ValueError):
        finite_limit(bad, "tolerance")


def test_the_record_decorator_refuses_a_bad_time_when_the_record_is_built_and_leaves_good_values_unchanged():
    from dataclasses import dataclass

    @time_fields(instants=("ts",), optional=("until",), durations=("age",), limits=("tol",), collections=("days",))
    @dataclass
    class Rec:
        ts: object
        until: object = None
        age: object = "1D"
        tol: float = 0.0
        days: object = None

    r = Rec("2030-01-02", None, "2D", 1.0, ["2030-01-02"])
    assert r.ts == "2030-01-02" and r.age == "2D"                                  # the stored values are not rewritten
    for kw in ({"ts": pd.NaT}, {"ts": ""}, {"ts": "garbage"}, {"ts": 20300228}, {"until": "now"}, {"age": "garbage"}, {"tol": float("nan")}, {"days": ["2030-01-02", pd.NaT]}):
        with pytest.raises(ValueError):
            Rec(**{"ts": "2030-01-02", **kw})


def test_a_function_level_instant_is_refused_when_missing_or_unreadable():
    from src.assets.futures import contract_calendar
    from src.assets.futures_analytics import calendar_roll_date

    for bad in (pd.NaT, "", "garbage", float("nan")):
        with pytest.raises(ValueError):
            contract_calendar(bad, "2030-12-31")
        with pytest.raises(ValueError):
            calendar_roll_date(bad, 5)
    assert len(contract_calendar(pd.Timestamp("2030-01-01", tz="Asia/Tokyo"), "2030-12-31")) > 0           # aware instant: converted, not a raw TypeError


def test_counts_and_steps_are_refused_by_name():
    from src.assets.rates import cashflow_schedule
    from src.forecast.scoring import stride_for
    from src.utils.cancellation import every

    for bad in (0, float("inf"), float("nan"), -1):
        with pytest.raises(ValueError):
            cashflow_schedule(5, 0.04, bad)
        with pytest.raises(ValueError):
            stride_for(5, bad)
    with pytest.raises(ValueError):
        every(10, float("inf"))


def test_the_engine_config_and_schedule_refuse_bad_times_when_built():
    from src.engine.engine import EngineConfig
    from src.engine.strategy import Schedule

    for kw in ({"latency": "garbage"}, {"max_mark_age": float("nan")}, {"snapshot_time": "25:00"}, {"start": pd.NaT}):
        with pytest.raises(ValueError):
            EngineConfig(**{"start": "2030-01-01", "end": "2030-06-01", **kw})
    for kw in ({"time": "garbage"}, {"every": "0D"}, {"every": "garbage"}):
        with pytest.raises(ValueError):
            Schedule(freq="every", **kw)
