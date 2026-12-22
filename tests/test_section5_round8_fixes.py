"""Section 5 round-8 fixes (the fixer's own tests; the verifier's pins are in test_verify_section5_round8_time.py).

Negative durations, 'D HH:MM:SS', missing release dates, digit-only and interval text, unit/format/ts_input bypasses, aware series, missing listing dates, the engine clock, provenance freshness, from_epoch range,
calendar methods on a missing day, the stored-table reader, and the new guard forms (each with a clean control)."""
from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest

from src.utils import timeparse as tp

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------------------------------------------------------ D1 / D3 durations
@pytest.mark.parametrize("bad", ["-1D", "-1s", "-1 days", pd.Timedelta(days=-1), dt.timedelta(seconds=-1), np.timedelta64(-1, "h")], ids=repr)
def test_a_negative_duration_is_refused_unless_stated(bad):
    with pytest.raises(ValueError):
        tp.parse_duration(bad)
    assert tp.parse_duration(bad, allow_negative=True) < pd.Timedelta(0)


def test_zero_and_positive_durations_are_unchanged():
    assert tp.parse_duration("0s") == pd.Timedelta(0) and tp.parse_duration("1D") == pd.Timedelta(days=1)


@pytest.mark.parametrize("field", ["max_gap", "max_age"])
def test_every_duration_entry_refuses_a_negative(field):
    from src.engine.engine import EngineConfig
    from src.execution_sim.assumptions import from_engine_config
    from src.marketdata.contracts import DataContract
    from src.marketdata.schema import normalise_events

    with pytest.raises(ValueError):
        DataContract(**{field: "-1h"})
    with pytest.raises(ValueError):
        DataContract(publication_lag={"bar": "-1D"})
    with pytest.raises(ValueError):
        from_engine_config(EngineConfig(fill_policy="latency", latency="-1s"))
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2030-01-02 16:00"]), "instrument_id": ["A"], "event_type": ["bar"], "value": [1.0]})
    with pytest.raises(ValueError):
        normalise_events(df, lag={"bar": "-1D"})


@pytest.mark.parametrize("text,expected", [("1 00:00:00", pd.Timedelta(days=1)), ("2 12:30:15", pd.Timedelta(days=2, hours=12, minutes=30, seconds=15)), ("0 06:00:00", pd.Timedelta(hours=6)),
                                           ("1 days 04:00:00", pd.Timedelta(days=1, hours=4)), ("1 day 04:00:00", pd.Timedelta(days=1, hours=4)), ("3 00:00:01.5", pd.Timedelta(days=3, seconds=1.5)), ("04:00:00", pd.Timedelta(hours=4))])
def test_the_day_hms_form_is_read_correctly(text, expected):
    assert tp.parse_duration(text) == expected


def test_a_negative_day_hms_form_is_signed_as_a_whole():
    assert tp.parse_duration("-1 04:00:00", allow_negative=True) == -pd.Timedelta(days=1, hours=4)


# ------------------------------------------------------------------------------------------------------------------ D2 release dates, D4 align_asof
@pytest.mark.parametrize("missing", [pd.NaT, "", None], ids=repr)
def test_a_missing_release_date_is_refused_everywhere(missing):
    from src.ml import sessions as se

    with pytest.raises(ValueError):
        se.release_instant(["2030-01-02", missing], dt.time(8, 30), "America/New_York")
    rel = pd.DatetimeIndex([pd.Timestamp("2030-01-02 13:30", tz="UTC"), pd.NaT])
    with pytest.raises(ValueError):
        se.release_known(rel, "us_equity", pd.DatetimeIndex(["2030-01-03", "2030-01-03"]))
    with pytest.raises(ValueError):
        se.known_on(rel, pd.Series([1.0, 2.0]), "us_equity", pd.DatetimeIndex(["2030-01-03"]))


def test_a_real_release_date_still_works():
    from src.ml import sessions as se

    rel = se.release_instant(["2030-01-02"], dt.time(8, 30), "America/New_York")
    assert rel[0] == pd.Timestamp("2030-01-02 13:30", tz="UTC")
    assert bool(se.release_known(rel, "us_equity", pd.DatetimeIndex(["2030-01-04"]))[0])
    assert not bool(se.release_known(rel, "us_equity", pd.DatetimeIndex(["2030-01-01"]))[0])


@pytest.mark.parametrize("bad", [pd.NaT, "", -1, "-1D", True, 5])
def test_align_asof_refuses_a_bad_max_age(bad):
    from src.research import datalayer as dl

    s = {"s": pd.DataFrame({"available_at": pd.to_datetime(["2030-01-01"]), "value": [1.0]})}
    with pytest.raises(ValueError):
        dl.align_asof(s, pd.to_datetime(["2030-03-05"]), max_age=bad)


def test_align_asof_accepts_a_timedelta_or_text_max_age_and_masks_stale_values():
    from src.research import datalayer as dl

    s = {"s": pd.DataFrame({"available_at": pd.to_datetime(["2030-01-01"]), "value": [1.0]})}
    d = pd.to_datetime(["2030-01-02", "2030-03-05"])
    for age in (pd.Timedelta(days=5), "5D"):
        out = dl.align_asof(s, d, max_age=age)
        assert out["s"].notna().tolist() == [True, False]


# ------------------------------------------------------------------------------------------------------------------ D5 provenance
@pytest.mark.parametrize("field", ["observed_at", "now"])
@pytest.mark.parametrize("missing", [pd.NaT, "", float("nan")], ids=repr)
def test_provenance_refuses_a_missing_observed_at_or_now(field, missing):
    from src.assets import provenance as prov

    kw = {"observed_at": "2020-01-01", "now": pd.Timestamp("2030-06-01")}
    kw[field] = missing
    with pytest.raises(ValueError):
        prov.build({"price": "downloaded"}, **kw)


def test_a_future_observation_is_not_fresh_and_a_past_one_is_unchanged():
    from src.assets import provenance as prov

    now = pd.Timestamp("2030-06-01 12:00")
    fut = prov.build({"price": "downloaded"}, observed_at="2030-06-02", now=now)
    assert fut["freshness"] == "unknown" and fut["age_hours"] is None and any("after" in w for w in fut["warnings"])
    fut2 = prov.build({"price": "downloaded"}, as_of="2031-01-01", now=now)
    assert fut2["freshness"] == "unknown"
    ok = prov.build({"price": "downloaded"}, observed_at="2030-06-01 11:00", now=now)
    assert ok["freshness"] == "fresh" and ok["age_hours"] == 1.0
    old = prov.build({"price": "downloaded"}, observed_at="2030-01-01", now=now)
    assert old["freshness"] == "stale"
    aware = prov.build({"price": "downloaded"}, observed_at=pd.Timestamp("2030-06-01 07:00", tz="America/New_York"), now=now)
    assert aware["age_hours"] == 1.0


# ------------------------------------------------------------------------------------------------------------------ D6 / D7 / D8 text
@pytest.mark.parametrize("text", ["0930", "1030", "2359", "103000", "093000", "123456", "12", "5", "123", "00000101", "30000101", "2030022", "1234567"])
def test_digit_only_text_is_read_only_as_a_year_or_a_compact_date(text):
    for f in (tp.parse_time, tp.as_timestamp, tp.as_datetime):
        with pytest.raises(ValueError):
            f(text)
    with pytest.raises(ValueError):
        tp.as_datetime([text])


@pytest.mark.parametrize("text,expected", [("2030", "2030-01-01"), ("1999", "1999-01-01"), ("20300228", "2030-02-28"), ("203002281030", "2030-02-28 10:30"), ("20300228103000", "2030-02-28 10:30:00")])
def test_a_year_and_compact_dates_are_still_read(text, expected):
    assert tp.parse_time(text) == pd.Timestamp(expected)
    assert tp.as_datetime(text) == pd.Timestamp(expected)
    assert tp.as_datetime([text])[0] == pd.Timestamp(expected)


def test_a_route_refuses_a_digit_only_time_of_day():
    from src.webapp.datalayer_api import DataLayerApi

    body = {"records": [{"entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0}], "query": {"kind": "snapshot", "known_at": "103000"}}
    with pytest.raises((ValueError, KeyError, TypeError)):
        DataLayerApi().bitemporal(body)


@pytest.mark.parametrize("text", ["2030-01-01/2030-02-01", "2030-01-01T00:00Z/P1D", "2030-01-01 / 2030-02-01", "2030-01/2030-02"])
def test_an_iso_interval_is_refused(text):
    for f in (tp.parse_time, tp.as_timestamp, tp.as_datetime):
        with pytest.raises(ValueError):
            f(text)


def test_slash_dates_are_not_intervals():
    assert tp.parse_time("2030/02/28") == pd.Timestamp("2030-02-28") and tp.parse_time("02/28/2030") == pd.Timestamp("2030-02-28")


@pytest.mark.parametrize("call", [lambda: tp.as_timestamp("now", unit="s"), lambda: tp.as_timestamp("10:30", unit="ns"), lambda: tp.as_timestamp("103000", unit="s"), lambda: tp.as_datetime("today", unit="s"),
                                  lambda: tp.as_datetime(["now"], unit="s"), lambda: tp.as_datetime(["now"], format="mixed"), lambda: tp.as_datetime(["10:30"], format="ISO8601"), lambda: tp.as_datetime_index(["now"], unit="s"),
                                  lambda: tp.as_timestamp(ts_input="now"), lambda: tp.as_timestamp(ts_input="10:30"), lambda: tp.as_timestamp(ts_input=20300228), lambda: tp.as_timestamp(ts_input="2030-01-01/2030-02-01")])
def test_the_text_checks_apply_to_every_keyword_form(call):
    with pytest.raises(ValueError):
        call()


def test_a_stated_unit_or_a_real_format_still_reads_what_it_states():
    assert tp.as_timestamp(1_893_456_000, unit="s") == pd.Timestamp("2030-01-01")
    assert tp.as_timestamp(ts_input="2030-01-01") == pd.Timestamp("2030-01-01")
    assert tp.as_datetime([1_893_456_000, 1_893_542_400], unit="s")[1] == pd.Timestamp("2030-01-02")
    assert tp.as_datetime(pd.Series([1_893_456_000]), unit="s")[0] == pd.Timestamp("2030-01-01")
    assert tp.as_datetime("10:30", format="%H:%M").hour == 10
    assert tp.as_datetime(["20300228"], format="%Y%m%d")[0] == pd.Timestamp("2030-02-28")
    assert tp.as_datetime(["2030-01-01", "2030-01-02T10:00:00"], format="mixed")[1] == pd.Timestamp("2030-01-02 10:00")


# ------------------------------------------------------------------------------------------------------------------ D9 / D10 / D11
@pytest.mark.parametrize("missing", [None, "", pd.NaT, float("nan")], ids=repr)
def test_a_missing_listing_date_is_refused_but_a_missing_delisting_date_is_not(missing):
    from src.marketdata import contracts as mc

    with pytest.raises(ValueError, match="listing date"):
        mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A", "B"], "listed": ["2020-01-01", missing], "delisted": [None, None]}))
    uh = mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A", "B"], "listed": ["2020-01-01", "1900-01-01"], "delisted": [missing, "2025-01-01"]}))
    assert uh.members("2021-01-01") == ["A", "B"] and uh.members("2026-01-01") == ["A"]


def test_time_series_converts_an_aware_series_and_keeps_a_naive_one():
    s = pd.Series(pd.date_range("2030-11-03 00:00", periods=3, freq="h", tz="America/New_York"), index=[5, 6, 7])
    out = tp.time_series(s)
    assert out.dt.tz is None and out.iloc[0] == pd.Timestamp("2030-11-03 04:00") and list(out.index) == [5, 6, 7]
    naive = pd.Series(pd.to_datetime(["2030-01-01"]))
    assert tp.time_series(naive).equals(naive)


@pytest.mark.parametrize("missing", [pd.NaT, "", None], ids=repr)
def test_the_engine_clock_and_event_log_refuse_a_missing_instant(missing):
    from src.engine import events

    with pytest.raises(ValueError):
        events.SimulationClock(missing if missing is not None else "")
    c = events.SimulationClock(pd.Timestamp("2030-01-01"))
    with pytest.raises(ValueError):
        c.advance(missing)
    assert c.now == pd.Timestamp("2030-01-01")
    with pytest.raises(ValueError):
        events.EventLog().add(missing, "k")
    c.advance(pd.Timestamp("2030-01-02", tz="UTC"))
    assert c.now == pd.Timestamp("2030-01-02")
    with pytest.raises(RuntimeError):
        c.advance("2030-01-01")


def test_event_log_digest_is_unchanged_for_valid_instants():
    import hashlib

    from src.engine import events

    log = events.EventLog(keep_records=True)
    log.add("2030-01-02 10:00", "fill", "x")
    log.add(pd.Timestamp("2030-01-02 10:00", tz="UTC"), "fill", "x")
    ns = pd.Timestamp("2030-01-02 10:00").value
    h = hashlib.sha256()
    for _ in range(2):
        h.update(f"{ns}|fill|x".encode())
    assert log.digest == h.hexdigest() and log.records[0][0] == log.records[1][0]


# ------------------------------------------------------------------------------------------------------------------ from_epoch, calendars, stored table
def test_from_epoch_refuses_an_implausible_year_unless_a_range_is_stated():
    assert tp.from_epoch(1_893_456_000, "s").year == 2030
    with pytest.raises(ValueError):
        tp.from_epoch(1_893_456_000_000, "s")                                  # milliseconds read as seconds: the year 61,000
    assert tp.from_epoch(1_893_456_000, "ms", years=(1970, 1970)).year == 1970
    assert tp.from_epoch(-2_208_988_800, "s", years=(1800, 1950)).year == 1900


@pytest.mark.parametrize("missing", [pd.NaT, "", None], ids=repr)
def test_calendar_methods_refuse_a_missing_day_with_a_value_error(missing):
    from src.instruments import calendars as cal

    c = cal.get_calendar("US")
    for f in (c.is_business_day, c.next_business_day, c.previous_business_day, c.adjust, lambda d: c.add_business_days(d, 1), c.session_bounds):
        with pytest.raises(ValueError):
            f(missing)
    with pytest.raises(ValueError):
        c.business_days(missing, "2030-01-10")
    with pytest.raises(ValueError):
        c.business_days_between("2030-01-02", missing)
    assert c.is_business_day("2030-01-02") and not c.is_business_day("2030-01-05")


def test_the_stored_table_reader_parses_iso_time_columns_through_the_shared_parser_and_leaves_other_text(tmp_path):
    import sqlite3

    from src.framework import experiments as exp

    store = exp.ExperimentManager.__new__(exp.ExperimentManager)
    db = tmp_path / "x.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE run_tables (run_id TEXT, name TEXT, json TEXT)")
    good = pd.DataFrame({"date": pd.to_datetime(["2030-01-02"]), "value": [1.0], "label": ["a"]}).to_json(orient="records", date_format="iso")
    bad = '[{"date": "now", "value": 1.0}]'
    con.execute("INSERT INTO run_tables VALUES ('r','good',?)", (good,))
    con.execute("INSERT INTO run_tables VALUES ('r','bad',?)", (bad,))
    con.commit()
    store._connect = lambda: sqlite3.connect(db)
    out = store.table_of("r", "good")
    assert out["date"].iloc[0] == pd.Timestamp("2030-01-02") and out["label"].iloc[0] == "a"
    assert store.table_of("r", "bad")["date"].iloc[0] == "now"                  # not ISO text: stays text, never read through a guessing parser (the wall clock)
    assert store.table_of("r", "none").empty
