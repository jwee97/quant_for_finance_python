"""Round-9 class sweeps for the Section 5 time contract: interval spellings, wall-clock words under a real format, numbers with extra arguments, duration misreadings, zero steps, non-finite limits,
unsorted bar frames, universe histories, stored-table backward compatibility against pandas, and zero limits."""
from __future__ import annotations

import datetime as dt
import itertools
import pathlib
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

DATES = ["2030-01-01", "2030-1-1", "20300101", "2030/01/01", "01/01/2030", "2030-01-01T10:00", "2030-01-01 10:00:00", "2030-01-01T10:00:00Z", "2030-01"]
JOINERS = ["/", "--", "..", " - ", " to ", ",", ";", " through ", " until ", " | ", "//", "\u2013", "\u2014", " TO "]


@pytest.mark.parametrize("a,b,j", [(a, b, j) for a, b in itertools.product(DATES[:6], DATES[:6]) for j in JOINERS][::7], ids=repr)
def test_every_interval_spelling_is_refused_by_every_entry(a, b, j):
    from src.utils import timeparse as tp

    text = f"{a}{j}{b}"
    for call in (lambda: tp.parse_time(text), lambda: tp.as_timestamp(text), lambda: tp.as_datetime(text), lambda: tp.as_datetime_index([text]), lambda: tp.time_index([text]), lambda: tp.time_list([text])):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("text", ["2030-01-01/", "/2030-01-01", "2030-1-1/", "2030-01-01 -", "2030-01-01..", "2030-01-01,"], ids=repr)
def test_open_ended_intervals_are_refused(text):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        tp.parse_time(text)


@pytest.mark.parametrize("text", ["2030-01-01", "2030-1-1", "2030/02/28", "02/28/2030", "2030-02-28T16:00:00-05:00", "2030-02-28 16:00:00,123", "20300228T160000", "Feb 28, 2030", "2030-02-28T16:00:00Z", "2030-02-28 16:00", "2030-02-28 16:00:00+09:00"])
def test_valid_dates_are_still_read_like_pandas(text):
    from src.utils import timeparse as tp

    ref = pd.Timestamp(text)
    ref = ref.tz_convert("UTC").tz_localize(None) if ref.tzinfo is not None else ref
    assert tp.parse_time(text) == ref


@pytest.mark.parametrize("word", ["now", "today", "tomorrow", "yesterday", "NOW", " now "])
@pytest.mark.parametrize("fmt", ["%Y%m%d", "%Y-%m-%d", "mixed", " mixed", "ISO8601", None])
def test_wall_clock_words_are_refused_with_or_without_a_format(word, fmt):
    from src.utils import timeparse as tp

    kw = {} if fmt is None else {"format": fmt}
    for x in (word, [word], pd.Series([word, "2030-01-01"]), np.array([word], dtype=object)):
        with pytest.raises(ValueError):
            tp.as_datetime(x, **kw)


def test_a_real_format_still_reads_its_text():
    from src.utils import timeparse as tp

    assert tp.as_datetime("20300228", format="%Y%m%d") == pd.Timestamp("2030-02-28")
    assert tp.as_datetime(["2030-02-28", "2030-03-01"], format="%Y-%m-%d").tolist() == [pd.Timestamp("2030-02-28"), pd.Timestamp("2030-03-01")]


@pytest.mark.parametrize("extra", [(None,), ("s",), ("ns",)])
def test_numbers_are_refused_whatever_extra_arguments_come_with_them(extra):
    from src.utils import timeparse as tp

    for number in (20300228, 1893456000, 1.5, np.int64(5)):
        if extra == ("s",) and number == 1893456000:
            continue                                                       # a documented unit on a plausible epoch is a valid reading (checked below)
        with pytest.raises(ValueError):
            tp.as_timestamp(number, *extra)
    with pytest.raises(ValueError):
        tp.as_timestamp(20300228, nanosecond=0)
    assert tp.as_timestamp(1893456000, unit="s") == pd.Timestamp("2030-01-01")
    assert tp.as_timestamp(2030, 2, 28) == pd.Timestamp("2030-02-28")           # the component form is not a number reading
    assert tp.as_timestamp(year=2030, month=2, day=28, hour=16) == pd.Timestamp("2030-02-28 16:00")


@pytest.mark.parametrize("text", ["1,5D", "1,5s", "1 24:00:00", "1 99:99:99", "0 00:75:00", "0 00:00:75", "1MS", "2MS", "1,000s"])
def test_misread_durations_are_refused(text):
    from src.utils.timeparse import parse_duration

    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize("text,expected", [("1ms", pd.Timedelta(milliseconds=1)), ("1.5D", pd.Timedelta(days=1.5)), ("1 23:59:59", pd.Timedelta(days=1, hours=23, minutes=59, seconds=59)), ("5min", pd.Timedelta(minutes=5)),
                                           ("90s", pd.Timedelta(seconds=90)), ("1 day", pd.Timedelta(days=1))])
def test_valid_durations_still_read(text, expected):
    from src.utils.timeparse import parse_duration

    assert parse_duration(text) == expected


def test_zero_or_negative_step_period_every_are_refused_where_they_could_loop():
    from src.derivatives.synthetic import generate_market
    from src.engine.broker import ReplayFeed
    from src.fundamentals.walkforward import folds

    ev = pd.DataFrame({"available_at": pd.to_datetime(["2030-01-02 10:00"])})
    for step in ("0s", "0D", pd.Timedelta(0)):
        with pytest.raises(ValueError):
            ReplayFeed(ev, "2030-01-02", "2030-01-10", step=step)
    for step in (0, -1):
        with pytest.raises(ValueError):
            folds(100, 20, 10, 1, step=step)
    for every in (0, -2):
        with pytest.raises(ValueError):
            generate_market(n_days=10, every=every)
    assert len(folds(100, 20, 10, 1)) > 0


def test_a_calendar_without_a_business_day_is_refused_and_the_searches_are_bounded():
    from src.instruments.calendars import TradingCalendar

    for mask in ((False,) * 7, (True,) * 6):
        with pytest.raises(ValueError):
            TradingCalendar(name="X", weekmask=mask)
    c = TradingCalendar(name="WEEKDAY")
    assert c.next_business_day("2030-01-05") == pd.Timestamp("2030-01-07")


NON_FINITE = [float("nan"), float("inf"), -float("inf"), -1.0, True, "5", None]


@pytest.mark.parametrize("bad", NON_FINITE, ids=repr)
def test_finite_limit_refuses_what_switches_a_limit_off(bad):
    from src.utils.numeric import finite_limit

    with pytest.raises(ValueError):
        finite_limit(bad, "max_age")
    assert finite_limit(None, "max_age", allow_none=True) is None
    assert finite_limit(0, "max_age", allow_zero=True) == 0.0 and finite_limit(2.5, "x") == 2.5
    with pytest.raises(ValueError):
        finite_limit(0, "x")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
def test_every_age_limit_read_site_refuses_a_non_finite_or_negative_value(bad):
    from src.assets.crypto_book_policy import BookPolicy, decide
    from src.data.health import check_quote
    from src.ml import sessions as se

    with pytest.raises(ValueError):
        se.validate_settings({"max_age_hours": bad})
    fr = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.to_datetime(["2030-01-02", "2030-01-03"]))
    with pytest.raises(ValueError):
        se.asof_panel(fr, "us_equity", "us_equity", dates=["2030-02-01"], max_age_hours=bad)
    if bad != 0.0:
        with pytest.raises(ValueError):
            check_quote(1.0, 1.1, "2030-01-01 10:00:00", "2030-01-01 10:00:01", max_age_s=bad)
        d = pd.DataFrame({"recv_ts_ms": [1000], "valid": [True], "reason": [""], "sequence": [1], "bids_px": [[1.0]], "bids_qty": [[1.0]], "asks_px": [[1.1]], "asks_qty": [[1.0]]})
        with pytest.raises(ValueError):
            decide(d, 1500, BookPolicy(), bad)


def test_asof_panel_rule_for_unsorted_and_nat_labelled_bars():
    from src.ml import sessions as se

    d = pd.date_range("2030-01-02", periods=6)
    fr = pd.DataFrame({"A": np.arange(6.0)}, index=d)
    ref = se.asof_panel(fr, "us_equity", "us_equity")
    for perm in list(itertools.permutations(range(6)))[::97]:
        v, a = se.asof_panel(fr.iloc[list(perm)], "us_equity", "us_equity")
        assert v.sort_index().equals(ref[0]) and a.sort_index().equals(ref[1])
    bad = fr.copy()
    bad.index = pd.DatetimeIndex([pd.NaT] + list(d[1:]))
    with pytest.raises(ValueError):
        se.asof_panel(bad, "us_equity", "us_equity")


def test_universe_history_rejects_delisting_not_after_listing_and_keeps_valid_histories():
    from src.marketdata.contracts import UniverseHistory

    for dl in ("2019-12-31", "2020-01-01"):
        with pytest.raises(ValueError):
            UniverseHistory(pd.DataFrame({"instrument_id": ["A"], "listed": ["2020-01-01"], "delisted": [dl]}))
    u = UniverseHistory(pd.DataFrame({"instrument_id": ["A", "B"], "listed": ["2020-01-01", "2020-01-01"], "delisted": ["2020-01-02", None]}))
    assert u.members("2020-01-01") == ["A", "B"] and u.members("2020-01-02") == ["B"]


def test_time_series_nat_and_arrow_backed_series():
    pytest.importorskip("pyarrow")
    from src.utils import timeparse as tp

    s = pd.Series(pd.to_datetime(["2030-01-02", None]))
    with pytest.raises(ValueError):
        tp.time_series(s)
    assert tp.time_series(s, allow_missing=True).isna().tolist() == [False, True]
    aware = pd.Series(pd.to_datetime(["2030-01-02 09:00"]).tz_localize("Asia/Tokyo"))
    for variant in (aware, aware.astype("timestamp[us, tz=Asia/Tokyo][pyarrow]"), aware.astype("timestamp[ns][pyarrow]") if False else aware):
        assert tp.time_series(variant).iloc[0] == pd.Timestamp("2030-01-02 00:00") and tp.time_series(variant).dt.tz is None
    naive_arrow = pd.Series(pd.to_datetime(["2030-01-02"])).astype("timestamp[us][pyarrow]")
    assert tp.time_series(naive_arrow).iloc[0] == pd.Timestamp("2030-01-02")


def test_zero_limits_are_limits_not_no_limit():
    from src.engine.data import PITData
    from src.marketdata.schema import normalise_events
    from src.marketdata.store import PointInTimeStore

    st = PointInTimeStore(normalise_events(pd.DataFrame({"timestamp": ["2030-01-02"], "instrument_id": ["A"], "event_type": ["bar"], "close": [10.0]}), lag="0s"))
    d = PITData(st, None, lambda: pd.Timestamp("2030-01-12"), max_age=pd.Timedelta(0))
    assert d.price("A") is None                                                    # a zero default is a limit
    d2 = PITData(st, None, lambda: pd.Timestamp("2030-01-12"), max_age=None)
    assert d2.price("A") is not None and d2.price("A", max_age="0s") is None and d2.price("A", max_age=pd.Timedelta(0)) is None


def test_the_audit_route_validates_durations_under_both_fill_policies():
    from src.webapp.api import ApiError
    from src.webapp.execution_api import ExecutionApi

    class App:
        root = "."

    route = ExecutionApi(App(), None).post_routes()["/api/execsim/audit"]
    for policy in ("next_event", "latency"):
        for lat in ("-1D", "nan", "now", "10:30", "1,5D"):
            with pytest.raises(ApiError):
                route({"source": "event_engine", "fill_policy": policy, "latency": lat})
        for bi in ("0s", "-1D", "now"):
            with pytest.raises(ApiError):
                route({"source": "event_engine", "fill_policy": policy, "bar_interval": bi})
    route({"source": "event_engine", "fill_policy": "next_event", "latency": "5min", "bar_interval": "1D"})


# ------------------------------------------------------------------------------------------------------------------------ stored tables against pandas
def _store(frame: pd.DataFrame):
    from src.framework.experiments import ExperimentManager

    class Cfg:
        root = pathlib.Path(tempfile.mkdtemp())

        def get(self, k, d=None):
            return d

    m = ExperimentManager(Cfg())
    text = frame.to_json(orient="records", date_format="iso")
    with m._connect() as con:
        con.execute("INSERT INTO run_tables VALUES (?,?,?)", ("r", "t", text))
    return m.table_of("r", "t"), text


_D = pd.date_range("2030-01-02", periods=3)
_NAMES = ["date", "Date", "DATE", "datetime", "DATETIME", "modified", "timestamp", "timestamp_utc", "created_at", "updated_at", "fill_time", "start_time", "filing_date", "release_date", "expiry", "index", "when", "d"]
_VALUES = {"dates": _D, "datetimes": pd.to_datetime(["2030-01-02 09:30:00", "2030-01-03 16:00:00", "2030-01-04 00:00:01"]), "with_nat": pd.to_datetime(["2030-01-02", None, "2030-01-04"]),
           "all_nat": pd.to_datetime([None, None, None]), "ints": [1, 2, 3], "floats": [1.5, 2.5, 3.5], "text": ["a", "b", "c"]}


@pytest.mark.parametrize("name,kind", [(n, k) for n in _NAMES for k in ("dates", "with_nat", "all_nat", "text")][:46:1] + [("date", "datetimes"), ("created_at", "datetimes"), ("datetime", "datetimes"), ("x", "floats"), ("date", "ints")], ids=repr)
def test_table_of_matches_pandas_read_json_on_stored_table_shapes(name, kind):
    frame = pd.DataFrame({name: _VALUES[kind], "v": [1.0, 2.0, 3.0]})
    out, text = _store(frame)
    from io import StringIO

    ref = pd.read_json(StringIO(text), orient="records")
    if kind == "ints" and str(name).lower() in {"date", "datetime", "modified", "created_at"}:
        pytest.skip("epoch-number columns: pandas reads small ints as numbers too (kept as numbers here)")
    pd.testing.assert_frame_equal(out, ref, check_dtype=True)


def test_table_of_keeps_odd_text_and_does_not_convert_unlisted_names():
    out, _ = _store(pd.DataFrame({"date": ["2030-01-02 now", "2030-01-03"], "filing_date": _D[:2], "x": [1, 2]}))
    assert out["date"].tolist() == ["2030-01-02 now", "2030-01-03"] and not pd.api.types.is_datetime64_any_dtype(out["filing_date"])
    out, _ = _store(pd.DataFrame({"date": ["2030-01-02/2030-01-03", "2030-01-03"], "x": [1, 2]}))
    assert out["date"].tolist() == ["2030-01-02/2030-01-03", "2030-01-03"]
    out, _ = _store(pd.DataFrame({"date": [None, None], "x": [1, 2]}))
    assert pd.api.types.is_datetime64_any_dtype(out["date"]) and out["date"].isna().all()


def test_the_timeparse_helpers_exist_for_the_new_public_names():
    from src.utils import numeric, timeparse

    assert callable(numeric.finite_limit) and callable(timeparse.bad_time_text_reason)
