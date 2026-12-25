"""Section 5, round-6 fixes (time contract): durations, required instants, tz-aware drop-ins, read_csv_times, MarketStore bounds, PitStore, bitemporal sub-millisecond order, rebalance_dates on an aware index.

Each fix is tested for the refusal AND for the unchanged answer on valid input (a differential check: ISO string, Timestamp, datetime and date must agree)."""
from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest

from src.utils import timeparse as tp

warnings.filterwarnings("ignore")
AWARE = pd.Timestamp("2030-02-28 10:00", tz="America/New_York")


# ----------------------------------------------------------------------------------------------------------------------------- parse_duration
@pytest.mark.parametrize("bad", [1, 1.5, 86400, np.int64(5), True, np.bool_(True), "5", "1.5", "now", "today", pd.NaT, None, "", "  ", "abc"])
def test_parse_duration_refuses_numbers_flags_words_and_missing(bad):
    with pytest.raises(tp.TimeInputError):
        tp.parse_duration(bad, "lag")


@pytest.mark.parametrize("good,ns", [("1D", 86400e9), ("6h", 6 * 3600e9), ("0s", 0), ("1 day", 86400e9), (pd.Timedelta(hours=1), 3600e9), (dt.timedelta(minutes=2), 120e9), (np.timedelta64(3, "s"), 3e9), ("23:59:59", 86399e9)])
def test_parse_duration_accepts_units_and_timedeltas(good, ns):
    assert tp.parse_duration(good).value == ns


def test_parse_duration_error_type_is_the_callers():
    class MyError(ValueError):
        pass

    with pytest.raises(MyError, match="lag"):
        tp.parse_duration(1, "lag", MyError)


# ----------------------------------------------------------------------------------------------------------------------------- as_timestamp(naive=, required=)
def test_as_timestamp_naive_converts_aware_to_naive_utc_and_default_is_unchanged():
    assert tp.as_timestamp(AWARE, naive=True) == pd.Timestamp("2030-02-28 15:00") and tp.as_timestamp(AWARE, naive=True).tzinfo is None
    assert tp.as_timestamp(AWARE).tzinfo is not None                                   # the drop-in default keeps pandas semantics
    for v in ("2030-02-28", dt.datetime(2030, 2, 28, 10), dt.date(2030, 2, 28), pd.Timestamp("2030-02-28 10:00"), np.datetime64("2030-02-28")):
        assert tp.as_timestamp(v, naive=True) == pd.Timestamp(v)


@pytest.mark.parametrize("bad", [pd.NaT, np.datetime64("NaT"), "", "  ", None])
def test_as_timestamp_required_refuses_missing(bad):
    with pytest.raises(tp.TimeInputError):
        tp.as_timestamp(bad, required=True)
    with pytest.raises(tp.TimeInputError):
        tp.require_timestamp(bad)
    if bad is not None and bad != "  ":
        assert tp.as_timestamp(bad) is pd.NaT or pd.isna(tp.as_timestamp(bad))          # without required=True the old behaviour is unchanged


def test_as_datetime_and_index_naive_option():
    idx = pd.date_range("2030-01-01", periods=2, tz="America/New_York")
    assert tp.as_datetime_index(idx, naive=True).tz is None and tp.as_datetime_index(idx).tz is not None
    assert tp.as_datetime_index(idx, naive=True)[0] == pd.Timestamp("2030-01-01 05:00")
    assert tp.as_datetime(AWARE, naive=True) == pd.Timestamp("2030-02-28 15:00")
    s = tp.as_datetime(pd.Series(["2030-01-01T00:00:00-05:00"]), utc=True, naive=True)
    assert s.dt.tz is None and s[0] == pd.Timestamp("2030-01-01 05:00")


# ----------------------------------------------------------------------------------------------------------------------------- durations in the market-data layer
_EV = pd.DataFrame({"timestamp": ["2030-01-02"], "instrument_id": ["A"], "event_type": ["bar"], "close": [1.0]})


@pytest.mark.parametrize("lag", [1, 86400, 1.5, True, pd.NaT, "now", "5", {"bar": 1}])
def test_events_lag_refuses_a_bare_number_even_when_no_availability_is_missing(lag):
    from src.marketdata.schema import normalise_events

    ev = _EV.assign(available_at="2030-01-03")
    with pytest.raises(ValueError):
        normalise_events(ev, lag=lag)
    with pytest.raises(ValueError):
        normalise_events(_EV, lag=lag)


def test_events_lag_valid_forms_agree():
    from src.marketdata.schema import normalise_events

    a = normalise_events(_EV, lag="1D")["available_at"].iloc[0]
    assert a == normalise_events(_EV, lag=pd.Timedelta(days=1))["available_at"].iloc[0] == normalise_events(_EV, lag={"bar": "24h"})["available_at"].iloc[0] == pd.Timestamp("2030-01-03")
    assert normalise_events(_EV, lag={"other": "1D"})["available_at"].iloc[0] == pd.Timestamp("2030-01-02")           # an event type with no rule: no delay, as before


def test_point_in_time_store_max_age_and_ts_parse_before_lookup():
    from src.marketdata.schema import normalise_events
    from src.marketdata.store import PointInTimeStore

    ev = normalise_events(_EV, lag="0s")
    for bad in (1, 3600.0, True, pd.NaT):
        with pytest.raises(ValueError):
            PointInTimeStore(ev, max_age=bad)
    s = PointInTimeStore(ev, max_age="2D")
    with pytest.raises(ValueError):
        s.latest("A", "bar", "2030-01-03", max_age=5)
    for bad in (20300228, True, "now", pd.NaT, None, ""):
        for call in (lambda b: s.latest("UNKNOWN", "bar", b), lambda b: s.history("UNKNOWN", "bar", "close", b), lambda b: s.fixing("UNKNOWN", "2030-01-02", b), lambda b: s.price("UNKNOWN", b)):
            with pytest.raises(ValueError):
                call(bad)
    t_str, t_ts, t_dt = "2030-01-03", pd.Timestamp("2030-01-03"), dt.datetime(2030, 1, 3)
    assert s.latest("A", "bar", t_str).timestamp == s.latest("A", "bar", t_ts).timestamp == s.latest("A", "bar", t_dt).timestamp == s.latest("A", "bar", pd.Timestamp("2030-01-02 19:00", tz="America/New_York")).timestamp
    assert s.latest("A", "bar", pd.Timestamp("2030-01-10")) is None                                   # older than max_age


def test_lob_adapter_durations():
    from src.marketdata.adapters import events_from_lob

    book = pd.DataFrame({"bid": [1.0, 1.1], "ask": [1.01, 1.11], "bid_size": [1.0, 1.0], "ask_size": [1.0, 1.0]})
    for arg in ("step", "lag"):
        for bad in (1, 1.5, True, pd.NaT):
            with pytest.raises(ValueError):
                events_from_lob(book, "A", **{arg: bad})
    ev = events_from_lob(book, "A", step="2s", lag=pd.Timedelta(seconds=1))
    assert (ev["available_at"] - ev["timestamp"]).eq(pd.Timedelta(seconds=1)).all() and ev["timestamp"].diff().iloc[1] == pd.Timedelta(seconds=2)


def test_stale_policy_accepts_units_and_refuses_numbers_with_a_unit_error():
    from src.research import units as un

    p = un.StalePolicy("refuse", "1D", pd.Timedelta(days=5))
    assert p.fresh_within == pd.Timedelta(days=1) and p.max_age == pd.Timedelta(days=5)
    for bad in (1, 5.0, True, pd.NaT):
        with pytest.raises(un.UnitError):
            un.StalePolicy("refuse", bad, pd.Timedelta(days=5))
        with pytest.raises(un.UnitError):
            un.StalePolicy("refuse", pd.Timedelta(0), bad)
    with pytest.raises(un.UnitError):
        un.StalePolicy("refuse", "5D", "1D")


def test_engine_durations_refuse_bare_numbers():
    from src.engine.marks import MarkProvider

    for bad in (1, 3600.0, True):
        with pytest.raises(ValueError):
            MarkProvider(None, None, max_age=bad)
    assert MarkProvider(None, None, max_age="1h").max_age == pd.Timedelta(hours=1)


# ----------------------------------------------------------------------------------------------------------------------------- MarketStore.read_bars
def _store(tmp, timespan="day"):
    from src.marketdata.storage import MarketStore

    st = MarketStore(tmp)
    if timespan == "day":
        idx = pd.bdate_range("2029-12-20", periods=40, name="date")
    else:
        idx = pd.date_range("2030-01-02 14:30", periods=6, freq="h", name="timestamp")
    key = st.key("massive", "stocks", "XYZ", timespan)
    st.upsert_bars(key, pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(len(idx)) + 1.0, "volume": 1.0}, index=idx))
    return st, key


@pytest.mark.parametrize("timespan", ["day", "hour"])
@pytest.mark.parametrize("which", ["start", "end"])
@pytest.mark.parametrize("bad", [20300101, 20300101.0, True, "now", "today", pd.NaT, np.datetime64("NaT")])
def test_read_bars_refuses_numbers_flags_words_and_nat(tmp_path, timespan, which, bad):
    st, key = _store(tmp_path, timespan)
    with pytest.raises(ValueError):
        st.read_bars(key, **{which: bad})


def test_read_bars_daily_bounds_are_inclusive_and_type_independent(tmp_path):
    st, key = _store(tmp_path)
    forms = ["2030-01-02", np.str_("2030-01-02"), pd.Timestamp("2030-01-02"), dt.datetime(2030, 1, 2), dt.date(2030, 1, 2), "2030-01-02T00:00:00Z", "2030-01-02 10:00"]
    lens = {len(st.read_bars(key, start=f)) for f in forms}
    assert lens == {31}, lens
    ends = {len(st.read_bars(key, start="2030-01-02", end=f)) for f in forms}
    assert len(ends) == 1 and ends.pop() == 1                                          # [Jan 2, Jan 2]: the end day is included whatever the type
    assert len(st.read_bars(key, start="", end=None)) == 40 and len(st.read_bars(key, start=None, end="")) == 40      # '' / None: unbounded (the HTTP default)
    assert len(st.read_bars(key, start=AWARE.tz_convert("Asia/Tokyo"), end="2031-01-01")) == len(st.read_bars(key, start="2030-02-28", end="2031-01-01"))


def test_read_bars_intraday_bounds_use_the_stored_form(tmp_path):
    st, key = _store(tmp_path, "hour")                                                  # 14:30 ... 19:30 on 2030-01-02
    assert len(st.read_bars(key, start="2030-01-02 16:30")) == 4 and len(st.read_bars(key, start=pd.Timestamp("2030-01-02 16:30"))) == 4
    assert len(st.read_bars(key, end="2030-01-02 16:30")) == 3
    assert len(st.read_bars(key, end="2030-01-02")) == 6 and len(st.read_bars(key, end=dt.date(2030, 1, 2))) == 6        # a bare date end includes that whole day
    assert len(st.read_bars(key, end=pd.Timestamp("2030-01-02"))) == 0                                                  # a Timestamp is an exact instant
    assert len(st.read_bars(key, start=pd.Timestamp("2030-01-02 11:30", tz="America/New_York"))) == 4                   # 16:30 UTC


# ----------------------------------------------------------------------------------------------------------------------------- required instants
@pytest.mark.parametrize("nat", [pd.NaT, np.datetime64("NaT"), ""])
def test_required_instants_refuse_nat_and_blank(nat):
    from src.assets import provenance as prov
    from src.instruments.futures import Future
    from src.ledger.ledger import Ledger
    from src.swaps.schedules import generate_schedule, unadjusted_dates

    with pytest.raises(ValueError):
        prov.build({"x": "platform"}, as_of=nat)
    with pytest.raises(ValueError):
        prov.build({"x": "unavailable"}, as_of=nat)
    L = Ledger(registry=None)
    with pytest.raises(ValueError):
        L.deposit(nat, "USD", 5.0)
    with pytest.raises(ValueError):
        Ledger(registry=None, start=nat)
    with pytest.raises(ValueError):
        Future(instrument_id="CLZ30", asset_class="future", instrument_type="future", expiry=nat, contract_multiplier=1000.0, currency="USD")
    for fn in (unadjusted_dates, lambda *a: generate_schedule(a[0], a[1], a[2], "ACT/360")):
        with pytest.raises(ValueError):
            fn("2030-01-02", nat, "6M")
        with pytest.raises(ValueError):
            fn(nat, "2032-01-02", "6M")


def test_ledger_split_ratio_and_valid_dates():
    from tests.test_time_parse_sweep import _ledger_with_position

    for bad in (0.0, -2.0):
        with pytest.raises(ValueError):
            _ledger_with_position().split("2030-01-02", "STK", bad)
    led = _ledger_with_position()
    led.split("2030-01-02", "STK", 2.0)
    assert led.positions["STK"].quantity == 200.0


def test_swap_schedule_is_the_same_for_every_valid_form_of_a_date():
    from src.swaps.schedules import unadjusted_dates

    ref = unadjusted_dates("2030-01-02", "2032-01-02", "6M")
    for e, m in ((pd.Timestamp("2030-01-02"), pd.Timestamp("2032-01-02")), (dt.date(2030, 1, 2), dt.date(2032, 1, 2)), (np.str_("2030-01-02"), "2032-01-02")):
        assert unadjusted_dates(e, m, "6M") == ref
    aware_e, aware_m = pd.Timestamp("2030-01-02", tz="UTC"), pd.Timestamp("2032-01-02", tz="UTC")
    assert unadjusted_dates(aware_e, aware_m, "6M") == ref                              # aware input is naive UTC


def test_provenance_and_screen_accept_every_valid_form():
    from src.assets import provenance as prov

    a = prov.build({"x": "platform"}, as_of="2030-02-28", now="2030-03-01")
    for v in (pd.Timestamp("2030-02-28"), dt.date(2030, 2, 28), np.str_("2030-02-28"), pd.Timestamp("2030-02-28", tz="UTC")):
        assert prov.build({"x": "platform"}, as_of=v, now="2030-03-01") == a
    assert prov.build({"x": "platform"}, now="2030-03-01")["as_of"] is None


# ----------------------------------------------------------------------------------------------------------------------------- timeline
def test_timeline_parses_and_orders_its_instants():
    from src.ml.realism import Timeline

    t = Timeline("2030-01-02", pd.Timestamp("2030-01-02"), dt.datetime(2030, 1, 3), "close", "orders are sent after the decision close")
    assert t.decision_at == pd.Timestamp("2030-01-02") and t.filled_at == pd.Timestamp("2030-01-03")
    kw = dict(decision_at="2030-01-02", submitted_at="2030-01-02", filled_at="2030-01-03", price_source="close", cutoff="c")
    for f in ("decision_at", "submitted_at", "filled_at"):
        for bad in (20300228, True, "now", pd.NaT, ""):
            with pytest.raises(ValueError):
                Timeline(**{**kw, f: bad})
    with pytest.raises(ValueError):
        Timeline(**{**kw, "filled_at": "2030-01-01"})                                    # filled before it was decided
    with pytest.raises(ValueError):
        Timeline(**{**kw, "cutoff": ""})
    aware = Timeline(**{**kw, "decision_at": pd.Timestamp("2030-01-01 19:00", tz="America/New_York")})
    assert aware.decision_at == pd.Timestamp("2030-01-02") and aware.decision_at.tzinfo is None


# ----------------------------------------------------------------------------------------------------------------------------- datalayer
# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_bitemporal_known_time_is_never_early_below_a_millisecond():
    from src.research import datalayer as dl

    s = dl.BitemporalStore()
    s.append("px", "A", "2030-01-02", pd.Timestamp("2030-01-02 12:00:00.000900"), 1.0)
    assert s.as_of("px", "A", pd.Timestamp("2030-01-02 12:00:00.000100")).empty
    assert s.as_of("px", "A", pd.Timestamp("2030-01-02 12:00:00.000899")).empty             # conservative: a fact is dated at most 1 ms LATE, never early
    assert len(s.as_of("px", "A", pd.Timestamp("2030-01-02 12:00:00.001"))) == 1
    s.append("px", "A", "2030-01-02", "2030-01-02 13:00", 2.0)                                # a whole-millisecond instant is stored exactly
    assert len(s.as_of("px", "A", "2030-01-02 13:00")) == 1 and s.as_of("px", "A", "2030-01-02 13:00")["value"].iloc[0] == 2.0


def test_dataset_verify_reports_a_destroyed_footer(tmp_path):
    from src.research import datalayer as dl

    v = dl.DatasetVersions(tmp_path)
    m = v.commit("d", pd.DataFrame({"a": [1.0, 2.0]}))
    path = tmp_path / "d" / m["version"] / "data.parquet"
    path.chmod(0o644)
    path.write_bytes(b"not a parquet file at all")
    r = v.verify("d", m["version"])
    assert not r["ok"] and any("differ" in p for p in r["problems"]) and any("cannot be read" in p for p in r["problems"])


# ----------------------------------------------------------------------------------------------------------------------------- aware input
def test_rebalance_dates_on_an_aware_index_keeps_the_zone_and_the_wall_clock_periods():
    from src.utils.dates import rebalance_dates

    idx = pd.date_range("2030-01-31 20:00", periods=4, freq="D", tz="America/New_York")         # 2030-01-31 20:00 NY = 2030-02-01 01:00 UTC
    marks = rebalance_dates(idx, "monthly")
    assert marks.tz is not None and [str(m)[:10] for m in marks] == ["2030-01-31", "2030-02-03"]          # January ends on the 31st in New York (not on the 1st as in UTC)
    df = pd.DataFrame({"a": 1.0}, index=idx)
    assert len(df.loc[marks]) == 2
    assert list(rebalance_dates(idx.tz_localize(None), "monthly")) == list(marks.tz_localize(None))
    assert rebalance_dates(idx, "daily").equals(idx)


@pytest.mark.parametrize("fn", ["screen_run", "price_hashes", "calendar_days", "leakage", "settlement"])
def test_aware_instants_are_naive_utc_not_a_raw_type_error(fn):
    if fn == "screen_run":
        import tests.test_time_parse_sweep as S
        from src.fundamentals import screen

        ctx = S.cached("screen_ctx", S._screen_ctx)
        aware = pd.Timestamp(ctx.dates[-1]).tz_localize("UTC")
        assert screen.run(ctx, S.SCREEN_RULES, aware) == screen.run(ctx, S.SCREEN_RULES, pd.Timestamp(ctx.dates[-1]))
    elif fn == "price_hashes":
        from src.mllab.gate import price_hashes

        px = pd.DataFrame({"A": np.arange(10.0)}, index=pd.bdate_range("2030-01-01", periods=10))
        assert price_hashes(px, ["A"], start=pd.Timestamp("2030-01-03", tz="UTC")) == price_hashes(px, ["A"], start="2030-01-03")
    elif fn == "calendar_days":
        from src.instruments.calendars import get_calendar

        cal = get_calendar("US")
        assert list(cal.business_days(pd.Timestamp("2030-01-02", tz="UTC"), pd.Timestamp("2030-01-10", tz="UTC"))) == list(cal.business_days("2030-01-02", "2030-01-10"))
    elif fn == "leakage":
        from src.validation.leakage import check_no_lookahead  # noqa: F401  (aware split dates are probed by tests/test_verify_section5_round6_time.py)
    else:
        from src.execution_sim.settlement import settlement_lag

        assert settlement_lag("us_equity", pd.Timestamp("2030-01-02", tz="UTC")) == settlement_lag("us_equity", "2030-01-02")


# ----------------------------------------------------------------------------------------------------------------------------- read_csv_times
def test_read_csv_times_refuses_wall_clock_cells_and_reads_valid_files_like_read_csv(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("date,close\n2030-01-02,1.0\n2030-01-03,2.0\n,3.0\n")
    ref = pd.read_csv(f, parse_dates=["date"])
    got = tp.read_csv_times(f, ["date"])
    assert got["date"].isna().tolist() == ref["date"].isna().tolist() and got["date"].dropna().tolist() == ref["date"].dropna().tolist() and got["close"].tolist() == ref["close"].tolist()
    g = tmp_path / "b.csv"
    g.write_text("date,close\n2030-01-02,1.0\ntoday,2.0\n")
    with pytest.raises(ValueError):
        tp.read_csv_times(g, ["date"])
    h = tmp_path / "c.csv"
    h.write_text("date,close\n20300102,1.0\n20300103,2.0\n")
    assert list(tp.read_csv_times(h, "date")["date"]) == [pd.Timestamp("2030-01-02"), pd.Timestamp("2030-01-03")]
    idx = tp.read_csv_times(f, ["date"], index_col="date", usecols=["date", "close"])
    assert isinstance(idx.index, pd.DatetimeIndex) and idx.index.name == "date"
    k = tmp_path / "d.csv"
    k.write_text("date,close\nnow,1.0\n")
    with pytest.raises(ValueError):
        tp.read_csv_times(k, ["date"], index_col="date")
    with pytest.raises(ValueError):
        tp.read_csv_times(tmp_path / "e.csv" if (tmp_path / "e.csv").write_text("date,v\nnot a date,1\n") else None, ["date"])


def test_no_src_module_reads_dates_with_read_csv_parse_dates():
    import ast

    from tests.test_time_parse_guard import ROOT

    bad = []
    for p in sorted((ROOT / "src").rglob("*.py")):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and any(k.arg == "parse_dates" for k in n.keywords) and p.name != "timeparse.py":
                bad.append(f"{p.name}:{n.lineno}")
    assert not bad, bad
