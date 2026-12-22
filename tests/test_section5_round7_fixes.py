"""Section 5 round-7 fixes (the fixer's own tests; the verifier's pins are in test_verify_section5_round7_time.py).

* D4 a time of day without a date and a date without a year are refused by every parser entry, while every valid ISO / compact / long-form date still reads exactly as pandas reads it (differential test).
* D1 every duration goes through ``parse_duration`` (DataContract.publication_lag, EngineConfig latencies and mark age).
* D2/D5 a missing instant is refused where the answer would otherwise be 'the latest' or 'nobody'. D6 an aware instant is converted to naive UTC. D7 read_bars bound rounding and NaT in collections.
* the new primitives ``from_epoch`` / ``parse_formatted`` / ``local_epoch``."""
from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest

from src.utils import timeparse as tp

warnings.filterwarnings("ignore")

VALID = ["2030-02-28", "2030-02-28 16:00", "2030-02-28T16:00:00", "2030-02-28T16:00:00Z", "2030-02-28 16:00:00.123456", "20300228", "2030", "2030-02", "2030Q1", "2030/02/28", "02/28/2030", "28.02.2030",
         "Feb 28, 2030", "28 Feb 2030", "Feb 2030", "15:00 2030-01-02", "2030-02-28T16:00:00+09:00", "  2030-02-28 "]
INCOMPLETE = ["10:30", "10:30:15", "12:00:00", "5pm", "jan 5", "Jan 5", "Dec 25", "03-04", "12/25", "jan", "Mon"]


@pytest.mark.parametrize("text", VALID)
def test_every_valid_text_reads_exactly_as_pandas_reads_it(text):
    ref = pd.Timestamp(text)
    assert tp.as_timestamp(text) == ref
    assert tp.as_timestamp(np.str_(text)) == ref
    assert tp.as_datetime(text) == ref
    assert tp.parse_time(text) == (ref.tz_convert("UTC").tz_localize(None) if ref.tzinfo is not None else ref)
    assert not tp.is_incomplete_time_text(text)


@pytest.mark.parametrize("text", INCOMPLETE)
def test_a_time_of_day_or_a_yearless_date_is_refused_by_every_entry(text):
    assert tp.is_incomplete_time_text(text)
    for f in (tp.parse_time, tp.as_timestamp, tp.as_datetime, tp.require_timestamp, tp.date_label):
        with pytest.raises(ValueError):
            f(text)
    for f in (tp.time_index, tp.as_datetime_index, tp.time_list):
        with pytest.raises(ValueError):
            f([text])
    with pytest.raises(ValueError):
        tp.as_datetime(pd.Series([text]))
    with pytest.raises(ValueError):
        tp.as_datetime(pd.Series(["2030-01-02", text], dtype="string"))
    with pytest.raises(ValueError):
        tp.time_series(pd.Series(["2030-01-02", text]))


def test_a_stated_format_still_reads_a_time_of_day():
    assert tp.as_datetime("10:30", format="%H:%M").hour == 10                       # the caller states how the text is read
    assert tp.parse_formatted("10:30", "%H:%M").hour == 10


@pytest.mark.parametrize("value", [pd.Timestamp("2030-02-28"), dt.datetime(2030, 2, 28, 16), dt.date(2030, 2, 28), np.datetime64("2030-02-28"), np.datetime64("2030-02-28T16:00"), pd.Timestamp("2030-02-28", tz="UTC")])
def test_non_text_inputs_are_unchanged(value):
    assert tp.as_timestamp(value) == pd.Timestamp(value)
    assert tp.parse_time(value) == (pd.Timestamp(value).tz_localize(None) if pd.Timestamp(value).tzinfo is not None else pd.Timestamp(value))


def test_provenance_blocks_refuse_incomplete_dates_and_keep_iso():
    from src.assets import provenance as prov

    for bad in ("10:30", "jan 5"):
        with pytest.raises(ValueError):
            prov.build({"x": "platform"}, as_of=bad)
    assert prov.build({"x": "platform"}, as_of="2030-02-28")["as_of"].startswith("2030-02-28")


# ---------------------------------------------------------------------------------------------------------------- D1 durations
@pytest.mark.parametrize("lag", [1, 86400, 1.5, np.int64(5), True, "86400", "", None, "now"])
def test_publication_lag_must_carry_a_unit(lag):
    from src.marketdata.contracts import DataContract

    with pytest.raises(ValueError):
        DataContract(publication_lag={"bar": lag})


@pytest.mark.parametrize("lag,expected", [("1D", "2030-01-03 16:00"), ("6h", "2030-01-02 22:00"), (pd.Timedelta(days=1), "2030-01-03 16:00"), (dt.timedelta(minutes=30), "2030-01-02 16:30"), ("0s", "2030-01-02 16:00")])
def test_publication_lag_with_a_unit_moves_available_at(lag, expected):
    from src.marketdata.contracts import DataContract, apply_contract

    f = pd.DataFrame({"timestamp": ["2030-01-02 16:00"], "instrument_id": ["A"], "event_type": ["bar"], "close": [1.0]})
    df, _ = apply_contract(f, DataContract(publication_lag={"bar": lag}))
    assert df["available_at"].iloc[0] == pd.Timestamp(expected)
    assert DataContract().lag_for("anything") == pd.Timedelta(0)


@pytest.mark.parametrize("field", ["max_gap", "max_age"])
def test_contract_max_gap_and_max_age_refuse_a_bare_number(field):
    from src.marketdata.contracts import DataContract

    with pytest.raises(ValueError):
        DataContract(**{field: 3600})
    DataContract(**{field: "1h"})


def test_engine_config_latencies_and_mark_age_are_durations():
    from src.engine.engine import EngineConfig
    from src.execution_sim.assumptions import from_engine_config

    for bad in (86400, 1, 1.5):
        with pytest.raises(ValueError):
            from_engine_config(EngineConfig(fill_policy="latency", latency=bad))
    rep = from_engine_config(EngineConfig(fill_policy="latency", latency="1D"))
    assert rep is not None


# ---------------------------------------------------------------------------------------------------------------- D2 / D5 / D6
@pytest.mark.parametrize("missing", [pd.NaT, "", None, "now", 20300101, True])
def test_fx_book_refuses_a_missing_or_bad_instant_for_the_base_and_other_currencies(missing):
    from src.ml import realism as R

    B = R.FXBook("USD")
    B.set_series("EUR", pd.Series([1.1, 1.2], index=pd.to_datetime(["2030-01-01", "2030-01-10"])))
    for ccy in ("EUR", "USD"):
        with pytest.raises(ValueError):
            B.rate_at(ccy, missing)
    with pytest.raises(ValueError):
        B.convert(10.0, "EUR", missing)
    with pytest.raises(ValueError):
        B.exposures({"EUR": 1.0}, missing)


def test_fx_book_valid_and_aware_instants():
    from src.ml import realism as R

    B = R.FXBook("USD")
    B.set_series("EUR", pd.Series([1.1, 1.2], index=pd.to_datetime(["2030-01-01", "2030-01-10"])))
    assert B.rate_at("EUR", "2030-01-05") == 1.1 and B.rate_at("EUR", np.str_("2030-01-10")) == 1.2
    assert B.rate_at("EUR", dt.date(2030, 1, 10)) == 1.2 and B.rate_at("EUR", pd.Timestamp("2030-01-10 09:00", tz="America/New_York")) == 1.2
    assert B.rate_at("EUR", pd.Timestamp("2030-01-09 23:00", tz="America/New_York")) == 1.2                       # 04:00 UTC on the 10th
    assert B.rate_at("EUR", pd.Timestamp("2030-01-09 18:00", tz="America/New_York")) == 1.1                       # 23:00 UTC on the 9th: before the second rate


def _uh():
    from src.marketdata import contracts as mc

    return mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A", "B"], "listed": ["2020-01-01", "2020-01-01"], "delisted": [None, "2025-01-01"]}))


@pytest.mark.parametrize("missing", [pd.NaT, "", None, "now", 20300101])
def test_universe_history_refuses_a_missing_or_bad_instant(missing):
    uh = _uh()
    with pytest.raises(ValueError):
        uh.members(missing)
    with pytest.raises(ValueError):
        uh.survivors_only_bias(missing)


def test_universe_history_valid_and_aware_instants():
    uh = _uh()
    assert uh.members("2024-06-01") == ["A", "B"] and uh.members("2026-01-01") == ["A"]
    assert uh.members(pd.Timestamp("2024-06-01", tz="Asia/Tokyo")) == ["A", "B"]
    assert uh.members(np.datetime64("2026-01-01")) == ["A"]
    assert uh.survivors_only_bias("2024-06-01") == 0.5
    aware = pd.DataFrame({"instrument_id": ["A"], "listed": pd.to_datetime(["2020-01-01"]).tz_localize("UTC"), "delisted": [None]})
    from src.marketdata import contracts as mc

    assert mc.UniverseHistory(aware).members("2021-01-01") == ["A"]


def test_aware_instants_are_converted_not_a_raw_type_error():
    from src.instruments import rates
    from src.ml import sessions as se

    aware = pd.Timestamp("2030-02-28 10:00", tz="America/New_York")
    swap = rates.make_irs("USD", aware, "2035-01-02", 0.03)
    assert swap.effective_date == pd.Timestamp("2030-02-28 15:00") and swap.effective_date.tzinfo is None
    assert "20300228" in swap.instrument_id
    out = se.release_instant([aware], dt.time(8, 30), "America/New_York")
    assert out[0] == pd.Timestamp("2030-02-28 13:30", tz="UTC")
    naive = se.release_instant(["2030-02-28"], dt.time(8, 30), "America/New_York")
    assert naive[0] == out[0]


def test_replay_and_polling_feeds_refuse_missing_times_and_convert_aware_ones():
    from src.engine import broker as eb

    ev = pd.DataFrame({"available_at": pd.to_datetime(["2030-01-02 10:00"])})
    feed = eb.ReplayFeed(ev, pd.Timestamp("2030-01-02 00:00", tz="UTC"), "2030-01-03")
    assert feed.start == pd.Timestamp("2030-01-02") and feed.start.tzinfo is None and list(feed)
    for bad in (pd.NaT, "", None):
        with pytest.raises(ValueError):
            eb.ReplayFeed(ev, bad, "2030-01-03")
        with pytest.raises(ValueError):
            eb.ReplayFeed(ev, "2030-01-02", bad)
        with pytest.raises(ValueError):
            eb.PollingFeed(type("A", (), {"poll": lambda s, t: None})(), ["2030-01-02", bad])
    got = [t for t, _ in eb.PollingFeed(type("A", (), {"poll": lambda s, t: None})(), ["2030-01-02", pd.Timestamp("2030-01-03 09:00", tz="UTC")])]
    assert got == [pd.Timestamp("2030-01-02"), pd.Timestamp("2030-01-03 09:00")]


# ---------------------------------------------------------------------------------------------------------------- D7
def _store(tmp):
    from src.marketdata.storage import MarketStore

    st = MarketStore(tmp)
    idx = pd.date_range("2030-03-09 20:00", "2030-03-11 04:00", freq="h", name="ts")
    key = st.key("p", "stocks", "X", "hour")
    st.upsert_bars(key, pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(len(idx)) * 1.0, "volume": 1.0}, index=idx))
    return st, key, idx


def _naive(i):
    return i.tz_convert("UTC").tz_localize(None) if getattr(i, "tz", None) is not None else i


def test_read_bars_start_rounds_up_and_end_rounds_down_to_the_millisecond(tmp_path):
    st, key, idx = _store(tmp_path)
    assert _naive(st.read_bars(key, start=pd.Timestamp("2030-03-10 12:00:00.000500")).index).min() == pd.Timestamp("2030-03-10 13:00")
    assert _naive(st.read_bars(key, start=pd.Timestamp("2030-03-10 12:00:00.000000")).index).min() == pd.Timestamp("2030-03-10 12:00")
    assert _naive(st.read_bars(key, end=pd.Timestamp("2030-03-10 12:00:00.000500")).index).max() == pd.Timestamp("2030-03-10 12:00")
    assert _naive(st.read_bars(key, end=pd.Timestamp("2030-03-10 11:59:59.999500")).index).max() == pd.Timestamp("2030-03-10 11:00")


def test_read_bars_a_datetime64_day_end_means_the_whole_day_like_a_string_or_date(tmp_path):
    st, key, idx = _store(tmp_path)
    ref = list(st.read_bars(key, end="2030-03-10").index)
    for v in (dt.date(2030, 3, 10), np.datetime64("2030-03-10"), np.datetime64("2030-03-10", "D"), np.str_("2030-03-10")):
        assert list(st.read_bars(key, end=v).index) == ref, repr(v)
    assert max(_naive(st.read_bars(key, end="2030-03-10").index)) == pd.Timestamp("2030-03-10 23:00")
    assert max(_naive(st.read_bars(key, end=np.datetime64("2030-03-10T00:00")).index)) == pd.Timestamp("2030-03-10 00:00")       # a datetime64 with a time is an instant


def test_nat_in_a_collection_is_refused_where_a_real_time_is_required():
    from src.assets import common as ac
    from src.ml import delay_report as dr
    from src.utils import dates as du

    idx = pd.bdate_range("2030-01-02", periods=40)
    with_nat = pd.DatetimeIndex([idx[3], pd.NaT])
    with pytest.raises(ValueError):
        du.rebalance_dates(idx.append(pd.DatetimeIndex([pd.NaT])), "monthly")
    with pytest.raises(ValueError):
        du.rebalance_dates(idx.tz_localize("UTC").append(pd.DatetimeIndex([pd.NaT], tz="UTC")), "monthly")
    with pytest.raises(ValueError):
        dr.timing(idx, with_nat, 1)
    with pytest.raises(ValueError):
        ac.date_strings(with_nat)
    with pytest.raises(ValueError):
        tp.time_index(["2030-01-02", None], required=True)
    with pytest.raises(ValueError):
        tp.as_datetime_index(["2030-01-02", None], required=True)
    assert len(du.rebalance_dates(idx, "monthly")) == 2 and dr.timing(idx, idx[:3], 1)["decisions"] == 3
    assert ac.date_strings(idx[:2]) == ["2030-01-02", "2030-01-03"]
    assert tp.time_index(["2030-01-02", None]).hasnans                                                           # the default is unchanged


# ---------------------------------------------------------------------------------------------------------------- new primitives
def test_from_epoch():
    assert tp.from_epoch(1_893_456_000, "s") == pd.Timestamp("2030-01-01")
    assert tp.from_epoch(1_893_456_000_000.0, "ms") == pd.Timestamp("2030-01-01")
    assert tp.from_epoch(1_893_456_000, "s", utc=True).tzinfo is not None
    assert tp.from_epoch(np.int64(1_893_456_000), "s") == pd.Timestamp("2030-01-01")
    for bad in (True, np.bool_(True), None, float("nan"), float("inf"), "1893456000", pd.NaT, [1]):
        with pytest.raises(ValueError):
            tp.from_epoch(bad, "s")
    with pytest.raises(ValueError):
        tp.from_epoch(1.0, "days")
    with pytest.raises(ValueError):
        tp.from_epoch(1e30, "s")


def test_parse_formatted_and_local_epoch():
    assert tp.parse_formatted("28FEB30", "%d%b%y") == pd.Timestamp("2030-02-28")
    assert tp.parse_formatted("2030-02-28T16:00:00Z", "%Y-%m-%dT%H:%M:%SZ") == pd.Timestamp("2030-02-28 16:00")
    for bad in ("2030-02-28", 20300228, None, True):
        with pytest.raises(ValueError):
            tp.parse_formatted(bad, "%d%b%y")
    import time

    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(1_893_456_000))
    assert tp.local_epoch(stamp, "%Y-%m-%d %H:%M:%S") == 1_893_456_000
    for bad in ("x", 5, None):
        with pytest.raises(ValueError):
            tp.local_epoch(bad, "%Y-%m-%d %H:%M:%S")
