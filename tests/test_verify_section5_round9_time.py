"""Section 5 round-9 independent verification (time contract after the round-8 fix).

Written by the round-9 verifier, who did not write the fix. Sections:
A. Evidence that passes: the round-8 fix against pandas on generated valid dates (no false refusal), durations (negative / zero / 'D HH:MM:SS' / NaT / numeric) at every entry, release / listing / clock /
   provenance missing instants, ISO intervals with '/', keyword bypasses of the text checks, and 800+ API-route probes (no 500, only the two defects below accepted).
B. Strict xfail pins for defects found with inputs the earlier rounds did not use (each reason names the finding and its severity). A fix turns a pin into XPASS = failure, so the pin has to be removed.
   Check the pins fail on the tip with `pytest --runxfail` (they do: 33 failures = 33 pin cases) and that nothing else in this file fails."""
from __future__ import annotations

import datetime as dt
import random
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)                    # noqa: E731


# ============================================================================================================================ A. evidence that passes
_FMT = ["%Y%m%d", "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y%m%dT%H%M", "%Y%m%dT%H%M%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y", "%Y-%m", "%Y%m%d%H%M", "%Y%m%d%H%M%S", "%d %b %Y", "%b %d, %Y", "%m/%d/%Y",
        "%d/%m/%Y", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S+00:00", "%Y%m%d %H%M%S", "%YQ1", "%Y-%m-%d %I:%M %p", "%B %Y"]


# RETIRED (round 16, independent verifier): the round-15 parser refuses an AMBIGUOUS slash date ('%m/%d/%Y', '%d/%m/%Y', '%m/%d/%y', '%d/%m/%y' forms), a legitimate premise change (owner directive: reject ambiguous input at strict boundaries); replacement tests with the same intent and the new behaviour are in tests/test_verify_phase2_section5r16_replacements.py. The assertions below are untouched.
@pytest.mark.skip(reason="RETIRED: the round-15 parser refuses an AMBIGUOUS slash date ('%m/%d/%Y', '%d/%m/%Y', '%m/%d/%y', '%d/%m/%y' forms), a legitimate premise change (owner directive: reject ambiguous input at strict boundaries)")
def test_parse_time_matches_pandas_on_500_generated_valid_dates_and_refuses_only_the_documented_forms():
    from src.utils import timeparse as tp

    rng = random.Random(9)
    for i in range(500):
        d = dt.datetime(1700, 1, 1) + dt.timedelta(days=rng.randint(0, 549 * 365)) if i % 3 else dt.datetime(2000, 1, 1) + dt.timedelta(minutes=rng.randint(0, 40 * 365 * 1440))
        s = d.strftime(_FMT[i % len(_FMT)])
        ref = pd.Timestamp(s)
        ref = ref.tz_convert('UTC').tz_localize(None) if ref.tzinfo is not None else ref
        assert tp.parse_time(s) == ref, s


@pytest.mark.parametrize("s,ok", [("20300228", True), ("2030", True), ("1999", True), ("20300228T1600", True), ("2030-02-28", True), ("1700", True), ("2250", True), ("17000101", True), ("22501231", True),
                                  ("20300228160000", True), ("1030", False), ("2359", False), ("0930", False), ("2251", False), ("1699", False), ("0001", False), ("203002", False), ("2030022", False),
                                  ("20300228160", False), ("22510101", False), ("16990101", False)])
def test_digit_only_rule_edges(s, ok):
    from src.utils import timeparse as tp

    if ok:
        assert tp.parse_time(s) == pd.Timestamp(s)
    else:
        with pytest.raises(ValueError):
            tp.parse_time(s)


@pytest.mark.parametrize("x", ["-1D", "-1h", "-1ns", "-1us", "-0.0001s", "-1 00:00:00", "-1 12:00:00", "-PT1H", pd.Timedelta(-1, "ns"), np.timedelta64(-1, "D"), dt.timedelta(microseconds=-1)], ids=repr)
def test_negative_durations_are_refused_everywhere_a_duration_is_read(x):
    from src.engine.broker import ReplayFeed
    from src.engine.marks import MarkProvider
    from src.marketdata.contracts import DataContract
    from src.marketdata.schema import normalise_events
    from src.marketdata.store import PointInTimeStore
    from src.research import datalayer as dl
    from src.research.units import StalePolicy
    from src.utils.timeparse import parse_duration

    ev = pd.DataFrame({"timestamp": ["2030-01-02"], "instrument_id": ["A"], "event_type": ["bar"], "close": [1.0]})
    ok = normalise_events(ev, lag="0s")
    calls = [lambda: parse_duration(x), lambda: DataContract(publication_lag={"bar": x}), lambda: normalise_events(ev, lag=x), lambda: normalise_events(ev, lag={"bar": x}),
             lambda: PointInTimeStore(ok, max_age=x), lambda: PointInTimeStore(ok).latest("A", "bar", "2030-01-05", max_age=x), lambda: MarkProvider(PointInTimeStore(ok), None, max_age=x),
             lambda: ReplayFeed(ok, "2030-01-01", "2030-01-05", step=x), lambda: ReplayFeed(ok, "2030-01-01", "2030-01-05", offset=x), lambda: dl.align_asof({"x": pd.DataFrame({"available_at": ["2030-01-01"], "value": [1.0]})}, ["2030-01-02"], x),
             lambda: StalePolicy("refuse", x, pd.Timedelta(days=5))]
    for c in calls:
        with pytest.raises(ValueError):
            c()
    assert parse_duration(x, allow_negative=True) < pd.Timedelta(0)


@pytest.mark.parametrize("x,expected", [("1 00:00:00", pd.Timedelta(days=1)), ("2 03:04:05.5", pd.Timedelta(days=2, hours=3, minutes=4, seconds=5.5)), ("0s", pd.Timedelta(0)), ("-0s", pd.Timedelta(0)),
                                        ("1 day 00:00:00", pd.Timedelta(days=1)), ("PT1H", pd.Timedelta(hours=1)), ("+1D", pd.Timedelta(days=1)), (np.timedelta64(5, "D"), pd.Timedelta(days=5))])
def test_valid_durations_still_read_correctly(x, expected):
    from src.utils.timeparse import parse_duration

    assert parse_duration(x) == expected


@pytest.mark.parametrize("x", [pd.NaT, None, "", "nan", "NaT", 1, 1.5, True, np.int64(5), np.float64(1), b"1D", "inf", "1e3", "now", "1B", "1M", "1 month"], ids=repr)
def test_missing_numeric_and_unreadable_durations_are_refused(x):
    from src.utils.timeparse import parse_duration

    with pytest.raises(ValueError):
        parse_duration(x)


def test_missing_release_and_clock_instants_are_refused_in_every_container():
    from datetime import time

    from src.engine import events
    from src.ml import sessions as se

    D = pd.date_range("2030-01-02", periods=3)
    for d in [[pd.NaT], ["2030-01-02", None], ["2030-01-02", ""], [np.nan, "2030-01-02"], pd.DatetimeIndex(["2030-01-02", pd.NaT]), pd.Series(["2030-01-02", pd.NaT]), np.array(["2030-01-02", "NaT"], dtype="datetime64[ns]")]:
        with pytest.raises(ValueError):
            se.release_instant(d, time(8, 30), "America/New_York")
    rel = pd.DatetimeIndex(["2030-01-02 13:30", "2030-01-03 13:30", pd.NaT], tz="UTC")
    for r in (rel, [pd.NaT] * 3, ["2030-01-02", "NaT", None], np.array([np.nan] * 3)):
        with pytest.raises(ValueError):
            se.release_known(r, "us_equity", D)
        with pytest.raises(ValueError):
            se.known_on(r, pd.Series([1.0, 2.0, 3.0]), "us_equity", D)
    assert se.release_known(pd.DatetimeIndex(["2030-01-02 13:30"] * 3, tz="UTC"), "us_equity", D).all()
    for m in (pd.NaT, np.datetime64("NaT"), float("nan"), None, "", "NaT", 0, "now", "10:30", "1030", "2030-01-01/2030-02-01"):
        with pytest.raises(ValueError):
            events.SimulationClock("2030-01-01").advance(m)
        with pytest.raises(ValueError):
            events.EventLog().add(m, "k")
    a, b, c = events.EventLog(), events.EventLog(), events.EventLog()
    a.add(pd.Timestamp("2030-01-01 10:00"), "k", "x")
    b.add("2030-01-01 10:00", "k", "x")
    c.add(pd.Timestamp("2030-01-01 19:00", tz="Asia/Tokyo"), "k", "x")
    assert a.digest == b.digest == c.digest


def test_provenance_future_missing_and_aware_times():
    from src.assets import provenance as prov

    def b(**kw):
        return prov.build(parts={"a": "downloaded"}, **({"now": "2030-01-02"} | kw))

    for kw in ({"observed_at": pd.NaT}, {"observed_at": ""}, {"observed_at": float("nan")}, {"now": pd.NaT}, {"now": "now"}, {"as_of": ""}, {"as_of": pd.NaT}, {"observed_at": "1030"}):
        with pytest.raises(ValueError):
            b(**kw)
    for fut in ({"observed_at": "2999-01-01"}, {"as_of": "2999-01-01"}):
        r = b(**fut)
        assert r["freshness"] == "unknown" and r["age_hours"] is None and any("after the moment" in w for w in r["warnings"])
    assert b(observed_at="2030-01-01 12:00+05:00", now="2030-01-01 13:00")["age_hours"] == 6.0


def test_iso_slash_intervals_calendar_and_keyword_bypasses():
    from src.instruments import calendars as cal
    from src.utils import timeparse as tp

    for s in ["2030-01-01/2030-02-01", "2030-01/2030-02", "2030-01-01T00:00/P1D", "2030-01-01//2030-02-01", "2030-01-01 / 2030-02-01", "2030-01-01T10:00Z/2030-01-02T10:00Z", "2030-01-01/"]:
        with pytest.raises(ValueError):
            tp.parse_time(s)
    c = cal.get_calendar("US")
    for m in ("is_business_day", "next_business_day", "previous_business_day", "adjust", "session_bounds"):
        for v in (pd.NaT, None, "", float("nan"), "now", 20300102, "1030", "10:30", np.datetime64("NaT")):
            with pytest.raises(ValueError):
                getattr(c, m)(v)
    for call in (lambda: tp.as_timestamp("now", unit="s"), lambda: tp.as_timestamp(ts_input="1030"), lambda: tp.as_timestamp("10:30", tz="UTC"), lambda: tp.as_datetime(["now"], format="ISO8601"),
                 lambda: tp.as_datetime(["now"], format="mixed"), lambda: tp.as_datetime(["now"], errors="coerce"), lambda: tp.as_datetime(pd.Series(["10:30"], dtype="string")), lambda: tp.as_datetime(iter(["now"])),
                 lambda: tp.as_datetime(pd.Series(pd.Categorical(["now"]))), lambda: tp.as_datetime(np.array(["now"], dtype=object))):
        with pytest.raises(ValueError):
            call()
    assert tp.from_epoch(1893456000, "s") == pd.Timestamp("2030-01-01")
    with pytest.raises(ValueError):
        tp.from_epoch(1893456000000, "s")


def test_universe_history_rule_and_no_platform_path_builds_it_from_a_missing_listing_date():
    import subprocess

    from src.marketdata import contracts as mc

    for missing in (None, "", pd.NaT):
        with pytest.raises(ValueError):
            mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A", "B"], "listed": ["2020-01-01", missing], "delisted": [None, None]}))
    assert mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A", "B"], "listed": ["2020-01-01", "1900-01-01"], "delisted": [None, "2025-01-01"]})).members("2021-01-01") == ["A", "B"]
    out = subprocess.run(["git", "grep", "-n", "UniverseHistory(", "--", "src"], capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parent.parent)).stdout
    assert "UniverseHistory(" not in out.replace("class UniverseHistory", ""), out        # only the class definition lives in src: no real reader constructs it from a table, so the new refusal reaches no platform path


def test_api_routes_refuse_bad_times_with_a_400_never_a_500():
    import copy

    from src.webapp.api import ApiError
    from src.webapp.datacontracts_api import DataContractsApi
    from src.webapp.datalayer_api import DataLayerApi

    dc, dl = DataContractsApi(), DataLayerApi()
    bad = ["now", "today", "1030", "0930", "10:30", "2030-01-01/2030-02-01", "", 20300101, True, float("nan"), "NaT", "2030-02-30", "jan 5", "5", [], {}, "2030-01-01 now"]
    cases = [
        (dc.calendar, {"calendar": "US", "start": "2030-01-01", "end": "2030-02-01", "check_dates": ["2030-01-05"]}, [("start",), ("end",), ("check_dates", 0)]),
        (dc.provenance, {"a": {"index": ["2030-01-01", "2030-01-02"], "columns": {"x": [1.0, 2.0]}}}, [("a", "index", 0)]),
        (dc.adapt, {"source": "pit_frame", "as_of": "2030-02-10", "name": "s", "rows": [{"entity": "A", "available_at": "2030-02-01", "value": 1.0, "period_end": "2030-01-31"}]}, [("as_of",), ("rows", 0, "available_at"), ("rows", 0, "period_end")]),
        (dc.universe, {"name": "u", "events": [{"security": "A", "kind": "add", "effective": "2020-01-01", "known": "2020-01-02"}], "query": {"dates": ["2030-01-02"], "securities": ["A"], "known_at": "2030-02-01"}},
         [("events", 0, "effective"), ("events", 0, "known"), ("query", "dates", 0), ("query", "known_at")]),
        (dl.bitemporal, {"records": [{"entity": "A", "valid_time": "2030-01-01", "known_time": "2030-01-05", "value": 1.0}], "query": {"kind": "as_of", "entity": "A", "known_at": "2030-02-01"}}, [("records", 0, "valid_time"), ("records", 0, "known_time"), ("query", "known_at")]),
        (dl.align, {"series": {"s": [{"available_at": "2030-01-01", "value": 1.0}]}, "decision_times": ["2030-01-02"], "max_age_hours": 48}, [("series", "s", 0, "available_at"), ("decision_times", 0)]),
        (dl.pipeline, {"decision_time": "2030-01-05", "records": [{"stage": "data", "artifact_id": "d1", "as_of": "2030-01-01", "recorded_at": "2030-01-02"}]}, [("decision_time",), ("records", 0, "as_of")]),
    ]
    n = 0
    for fn, base, paths in cases:
        fn(copy.deepcopy(base))
        for path in paths:
            for v in bad:
                b = copy.deepcopy(base)
                o = b
                for p in path[:-1]:
                    o = o[p]
                o[path[-1]] = v
                with pytest.raises(ApiError):
                    fn(b)
                n += 1
    assert n >= 300


# ============================================================================================================================ B. pins: defects found in round 9
@pytest.mark.parametrize("text", ["2030-01-01--2030-02-01", "2030-1-1/2030-2-1", "2030-1-1/", "2030-01-01..2030-02-01", "2030-01-01 - 2030-02-01"], ids=repr)
def test_other_interval_spellings_are_not_an_instant(text):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        tp.parse_time(text)


def test_a_route_refuses_the_double_dash_interval():
    from src.webapp.api import ApiError
    from src.webapp.datalayer_api import DataLayerApi

    body = {"records": [{"entity": "A", "valid_time": "2030-01-01", "known_time": "2030-01-05", "value": 1.0}], "query": {"kind": "as_of", "entity": "A", "known_at": "2030-01-01--2030-02-01"}}
    with pytest.raises(ApiError):
        DataLayerApi().bitemporal(body)


@pytest.mark.parametrize("call", [lambda tp: tp.as_datetime(["now"], format="%Y%m%d"), lambda tp: tp.as_datetime("now", format="%Y%m%d"), lambda tp: tp.as_datetime(pd.Series(["now", "2030-01-01"]), format="%Y-%m-%d"),
                                  lambda tp: tp.as_datetime("today", format="%Y-%m-%d"), lambda tp: tp.as_datetime(["now"], format=" mixed")], ids=["list now %Y%m%d", "scalar now", "Series now", "scalar today", "' mixed' with a space"])
def test_a_stated_format_does_not_let_the_wall_clock_words_through(call):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        call(tp)


@pytest.mark.parametrize("call", [lambda tp: tp.as_timestamp(20300228, None), lambda tp: tp.as_timestamp(20300228, "s"), lambda tp: tp.as_timestamp(20300228, nanosecond=0)],
                         ids=["number + None", "number + 's' positional", "number + nanosecond="])
def test_a_number_is_refused_whatever_else_is_passed(call):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        call(tp)


@pytest.mark.parametrize("x", ["1,5D", "1,5s", "1 24:00:00", "1 99:99:99", "0 00:75:00", "1MS"], ids=repr)
def test_a_silently_misread_duration_is_refused(x):
    from src.utils.timeparse import parse_duration

    with pytest.raises(ValueError):
        parse_duration(x)


def test_a_zero_replay_step_is_refused():
    from src.engine.broker import ReplayFeed

    ev = pd.DataFrame({"available_at": pd.to_datetime(["2030-01-02 10:00"])})
    with pytest.raises(ValueError):
        ReplayFeed(ev, "2030-01-02", "2030-01-10", step="0s")


def test_a_nan_max_age_hours_is_refused():
    from src.ml import sessions as se

    with pytest.raises(ValueError):
        se.validate_settings({"max_age_hours": float("nan")})
    frame = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.to_datetime(["2030-01-02", "2030-01-03"]))
    with pytest.raises(ValueError):
        se.asof_panel(frame, "us_equity", "us_equity", dates=["2030-02-01"], max_age_hours=float("nan"))


def test_asof_panel_does_not_depend_on_the_row_order_of_the_frame():
    from src.ml import sessions as se

    d = pd.date_range("2030-01-02", periods=4)
    fr = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]}, index=d)
    v, a = se.asof_panel(fr, "us_equity", "us_equity")
    v2, a2 = se.asof_panel(fr.iloc[::-1], "us_equity", "us_equity")
    assert v2.sort_index().equals(v) and a2.sort_index().equals(a)


@pytest.mark.parametrize("delisted", ["2019-01-01", "2020-01-01"], ids=["before listing", "same day"])
def test_a_delisting_on_or_before_the_listing_is_refused(delisted):
    from src.marketdata import contracts as mc

    with pytest.raises(ValueError):
        mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A"], "listed": ["2020-01-01"], "delisted": [delisted]}))


def test_time_series_refuses_a_nat_in_a_datetime_series_unless_allowed():
    from src.utils import timeparse as tp

    s = pd.Series(pd.to_datetime(["2030-01-02", None]))
    with pytest.raises(ValueError):
        tp.time_series(s)
    assert tp.time_series(s, allow_missing=True).isna().tolist() == [False, True]


def test_time_series_converts_an_arrow_backed_aware_series_to_naive_utc():
    pytest.importorskip("pyarrow")
    from src.utils import timeparse as tp

    s = pd.Series(pd.to_datetime(["2030-01-02"]).tz_localize("Asia/Tokyo")).astype("timestamp[us, tz=Asia/Tokyo][pyarrow]")
    out = tp.time_series(s)
    assert out.iloc[0] == pd.Timestamp("2030-01-01 15:00:00") and pd.Timestamp(out.iloc[0]).tzinfo is None


def _table_frame(frame: pd.DataFrame, name: str = "t"):
    import pathlib
    import tempfile

    from src.framework.experiments import ExperimentManager

    class Cfg:
        root = pathlib.Path(tempfile.mkdtemp())

        def get(self, k, d=None):
            return d

    m = ExperimentManager(Cfg())
    with m._connect() as con:
        con.execute("INSERT INTO run_tables VALUES (?,?,?)", ("r", name, frame.reset_index().to_json(orient="records", date_format="iso")))
    return m.table_of("r", name)


def test_table_of_still_converts_a_datetime_named_column():
    out = _table_frame(pd.DataFrame({"datetime": pd.date_range("2030-01-02", periods=2), "x": [1, 2]}))
    assert pd.api.types.is_datetime64_any_dtype(out["datetime"])


def test_table_of_does_not_start_converting_date_suffixed_columns():
    out = _table_frame(pd.DataFrame({"filing_date": pd.date_range("2030-01-02", periods=2), "x": [1, 2]}))
    assert out["filing_date"].dtype == object or str(out["filing_date"].dtype) == "str"


def test_table_of_returns_text_that_only_starts_like_a_date():
    out = _table_frame(pd.DataFrame({"date": ["2030-01-02 now", "2030-01-03"], "x": [1, 2]}))
    assert out["date"].tolist() == ["2030-01-02 now", "2030-01-03"]


def test_a_zero_max_age_is_a_limit_not_no_limit():
    from src.engine.data import PITData
    from src.marketdata.schema import normalise_events
    from src.marketdata.store import PointInTimeStore

    st = PointInTimeStore(normalise_events(pd.DataFrame({"timestamp": ["2030-01-02"], "instrument_id": ["A"], "event_type": ["bar"], "close": [10.0]}), lag="0s"))
    d = PITData(st, None, lambda: pd.Timestamp("2030-01-12"), max_age=None)
    assert d.price("A", max_age="0s") is None
    assert d.price("A", max_age=pd.Timedelta(0)) is None


def test_a_calendar_with_no_business_day_is_refused():
    from src.instruments.calendars import TradingCalendar

    with pytest.raises(ValueError):
        TradingCalendar(name="X", weekmask=(False,) * 7)


def test_the_audit_route_validates_a_present_latency_whatever_the_fill_policy():
    from src.webapp.api import ApiError
    from src.webapp.execution_api import ExecutionApi

    class App:
        root = "."

    route = ExecutionApi(App(), None).post_routes()["/api/execsim/audit"]
    for lat in ("-1D", "nan", "now"):
        with pytest.raises(ApiError):
            route({"source": "event_engine", "fill_policy": "next_event", "latency": lat})
