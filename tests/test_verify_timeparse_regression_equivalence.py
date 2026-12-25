"""Independent audit of the repository-wide time-parse rewrite (commit a1d068a, 1,003 call sites in 233 modules).

Method: every drop-in (``as_timestamp``, ``as_datetime``, ``as_datetime_index``, ``as_datetime64``) is compared with the pandas / numpy call it replaced, over ISO strings, Timestamps, datetime / date, np.datetime64 of
several units, timezone-aware values, NaT / None, pandas Index / Series / arrays, text, np.str_ and integer nanoseconds with ``unit='ns'``. The documented, intended differences are asserted here as passing tests (so a
later change of them is noticed); the real defects found are pinned as strict xfails in ``test_verify_timeparse_regression_defects.py``.

Intended differences (all by design, see src/utils/timeparse.py): a number or boolean (scalar or collection) without ``unit=`` / ``format=`` is refused, 'now' / 'today' / 'tomorrow' / 'yesterday' are refused, np.str_ is
read as text, the exception for an unreadable value is a ValueError subclass (``TimeInputError``) where pandas raised a TypeError.
"""
from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest

from src.utils import timeparse as tp

warnings.simplefilter("ignore")
UTC = dt.timezone.utc
M5 = dt.timezone(dt.timedelta(hours=-5))

SCALARS = [
    "2020-01-02", "2020-01-02 10:30:00", "2020-01-02T10:30:00+01:00", "20200102", pytest.param("01/02/2020", marks=pytest.mark.skip(reason="RETIRED (round 16): the ambiguous slash date is refused since round 15, where pandas reads it month-first; see tests/test_verify_phase2_section5r16_replacements.py")), "NaT", " 2020-01-02 ",
    dt.datetime(2020, 1, 2, 3), dt.date(2020, 1, 2), pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-02", tz=M5), pd.NaT, None,
    np.datetime64("2020-01-02"), np.datetime64("2020-01-02T01", "h"), np.datetime64("2020-01-02", "s"), np.datetime64("2020-01-02", "ms"), np.datetime64("2020-01", "M"),
    dt.datetime(2020, 1, 2, tzinfo=UTC),
]


def _same(a, b) -> bool:
    if a is pd.NaT or b is pd.NaT:
        return a is b
    if isinstance(a, (pd.Index, pd.Series)):
        return type(a) is type(b) and a.equals(b) and a.dtype == b.dtype and a.name == b.name
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and bool(((a == b) | (np.isnat(a) & np.isnat(b))).all())
    if isinstance(a, pd.Timestamp):
        return isinstance(b, pd.Timestamp) and a == b and a.tz == b.tz and a.unit == b.unit
    return a == b


@pytest.mark.parametrize("x", SCALARS, ids=lambda v: repr(v)[:40])
@pytest.mark.parametrize("kw", [{}, {"tz": "UTC"}], ids=["plain", "tz"])
def test_as_timestamp_equals_pd_timestamp_on_every_representation(x, kw):
    try:
        want = pd.Timestamp(x, **kw)
    except Exception as exc:                                         # noqa: BLE001  (pandas refuses tz= on an aware value: the drop-in must refuse it too, with the same exception class)
        with pytest.raises(type(exc)):
            tp.as_timestamp(x, **kw)
        return
    assert _same(tp.as_timestamp(x, **kw), want)


@pytest.mark.parametrize("x", SCALARS, ids=lambda v: repr(v)[:40])
@pytest.mark.parametrize("kw", [{}, {"errors": "coerce"}, {"utc": True}, {"dayfirst": True}, {"format": "mixed"}], ids=str)
def test_as_datetime_equals_to_datetime_on_scalars(x, kw):
    try:
        want = pd.to_datetime(x, **kw)
    except Exception as exc:                                         # noqa: BLE001
        with pytest.raises(type(exc)):
            tp.as_datetime(x, **kw)
        return
    assert _same(tp.as_datetime(x, **kw), want)


def _collections():
    base = ["2020-01-02", "2020-01-03"]
    return {
        "list_str": base, "tuple_str": tuple(base), "arr_str": np.array(base), "arr_obj": np.array(base, dtype=object), "Index_str": pd.Index(base),
        "Series_str": pd.Series(base, name="n", index=[5, 6]), "Series_string_dtype": pd.Series(base, dtype="string"),
        "list_ts": [pd.Timestamp(b) for b in base], "DTI": pd.DatetimeIndex(base, name="x"), "DTI_tz": pd.DatetimeIndex(base, tz=M5),
        "Series_dt": pd.Series(pd.to_datetime(base)), "arr_ns": np.array(base, dtype="datetime64[ns]"), "arr_D": np.array(base, dtype="datetime64[D]"),
        "list_date": [dt.date(2020, 1, 2), dt.date(2020, 1, 3)], "list_none": ["2020-01-02", None], "list_nan": ["2020-01-02", float("nan")],
        "Series_nan": pd.Series(["2020-01-02", np.nan]), "list_nat": ["2020-01-02", pd.NaT], "all_nan_float": np.array([np.nan, np.nan]), "Series_all_nan": pd.Series([np.nan, np.nan]),
        "empty_list": [], "empty_obj_index": pd.Index([], dtype=object), "Series_tz": pd.Series(pd.to_datetime(base).tz_localize("UTC")),
        "DataFrame_parts": pd.DataFrame({"year": [2020], "month": [1], "day": [2]}), "PeriodIndex": pd.period_range("2020-01", periods=2, freq="M"),
    }


COLS = _collections()
KW = [{}, {"errors": "coerce"}, {"utc": True}, {"dayfirst": True}, {"format": "%Y-%m-%d"}, {"unit": "s"}, {"unit": "ns"}]


@pytest.mark.parametrize("name", sorted(COLS))
@pytest.mark.parametrize("kw", KW, ids=str)
def test_as_datetime_equals_to_datetime_on_collections(name, kw):
    def run(f):
        try:
            return "ok", f(COLS[name].copy() if hasattr(COLS[name], "copy") else COLS[name], **kw)
        except Exception as exc:                                     # noqa: BLE001
            return "err", type(exc)
    a, b = run(pd.to_datetime), run(tp.as_datetime)
    assert a[0] == b[0], (name, kw, a, b)
    if a[0] == "ok":
        assert _same(a[1], b[1])


@pytest.mark.parametrize("name", sorted(COLS))
@pytest.mark.parametrize("kw", [{}, {"name": "nm"}, {"tz": "UTC"}, {"freq": "D"}, {"dtype": "datetime64[ns]"}], ids=str)
def test_as_datetime_index_equals_datetime_index_on_collections(name, kw):
    def run(f):
        try:
            return "ok", f(COLS[name].copy() if hasattr(COLS[name], "copy") else COLS[name], **kw)
        except Exception as exc:                                     # noqa: BLE001
            return "err", type(exc)
    a, b = run(pd.DatetimeIndex), run(tp.as_datetime_index)
    assert a[0] == b[0], (name, kw, a, b)
    if a[0] == "ok":
        assert _same(a[1], b[1])


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s", "D", "M", "h"])
@pytest.mark.parametrize("x", ["2020-01-02", dt.datetime(2020, 1, 2, 3, 4), dt.date(2020, 1, 2), np.datetime64("2020-01-02T03:04"), pd.Timestamp("2020-01-02 03:04")], ids=lambda v: repr(v)[:30])
def test_as_datetime64_scalar_equals_numpy(x, unit):
    assert tp.as_datetime64(x, unit) == np.datetime64(x if not isinstance(x, pd.Timestamp) else x.to_datetime64(), unit)
    assert tp.as_datetime64(x, unit).dtype == np.datetime64(x if not isinstance(x, pd.Timestamp) else x.to_datetime64(), unit).dtype


@pytest.mark.parametrize("unit", ["ns", "D", "s", "M", "us"])
@pytest.mark.parametrize("name", ["list_str", "arr_str", "Index_str", "Series_str", "list_ts", "DTI", "arr_ns", "arr_D", "list_date", "Series_dt", "list_none", "list_nat"])
def test_as_datetime64_collection_equals_astype(name, unit):
    v = COLS[name]
    try:
        want = np.asarray(v).astype(f"datetime64[{unit}]")
    except Exception:                                                # noqa: BLE001  (numpy cannot read None / NaT objects: the drop-in is more permissive, never less)
        got = tp.as_datetime64(v, unit)
        assert got.dtype == np.dtype(f"datetime64[{unit}]")
        return
    got = tp.as_datetime64(v, unit)
    assert got.dtype == want.dtype and bool(((got == want) | (np.isnat(got) & np.isnat(want))).all())


# ----------------------------------------------------------------------------------------------------------------------------------- intended differences, asserted so a change is noticed
@pytest.mark.parametrize("x", [20200102, 1.5e9, 0, True, np.int64(5), 1_600_000_000_000_000_000])
def test_numbers_and_booleans_are_refused_everywhere_by_design(x):
    for f in (tp.as_timestamp, tp.as_datetime):
        with pytest.raises(tp.TimeInputError):
            f(x)
    with pytest.raises(tp.TimeInputError):
        tp.as_datetime64(x)


def test_numbers_are_read_when_the_caller_states_the_unit():
    assert tp.as_timestamp(1_600_000_000_000_000_000, unit="ns") == pd.Timestamp(1_600_000_000_000_000_000, unit="ns")
    assert _same(tp.as_datetime(pd.Series([1.6e9]), unit="s"), pd.to_datetime(pd.Series([1.6e9]), unit="s"))
    assert tp.as_timestamp(year=2020, month=1, day=2) == pd.Timestamp(year=2020, month=1, day=2)
    assert tp.as_timestamp(2020, 1, 2) == pd.Timestamp(2020, 1, 2)


@pytest.mark.parametrize("word", ["now", "Today", " tomorrow ", "YESTERDAY"])
def test_wall_clock_words_are_refused_scalar_and_in_collections(word):
    with pytest.raises(tp.TimeInputError):
        tp.as_timestamp(word)
    with pytest.raises(tp.TimeInputError):
        tp.as_datetime([word, "2020-01-01"])
    with pytest.raises(tp.TimeInputError):
        tp.as_datetime_index(pd.Series([word, "2020-01-01"]))
    with pytest.raises(tp.TimeInputError):
        tp.as_datetime64(np.array([word, "2020-01-01"]))


def test_np_str_is_read_as_text():
    assert tp.as_timestamp(np.str_("2020-01-02")) == pd.Timestamp("2020-01-02")
    assert list(tp.as_datetime_index([np.str_("2020-01-02")], tz="UTC")) == [pd.Timestamp("2020-01-02", tz="UTC")]


def test_exception_type_for_unreadable_input_changes_from_typeerror_to_valueerror():
    with pytest.raises(TypeError):
        pd.Timestamp(b"2020-01-02")
    with pytest.raises(ValueError):                                  # TimeInputError is a ValueError: code that caught TypeError for this would no longer catch it
        tp.as_timestamp(b"2020-01-02")
    assert not issubclass(tp.TimeInputError, TypeError)


def test_timezone_is_kept_by_the_drop_ins_and_removed_by_the_strict_family():
    aware = pd.Timestamp("2020-01-02 10:00", tz=M5)
    assert tp.as_timestamp(aware).tz == aware.tz
    assert tp.parse_time(aware) == pd.Timestamp("2020-01-02 15:00") and tp.parse_time(aware).tz is None


# RETIRED (round 16, independent verifier): the third assertion (as_datetime64('01/02/2020') reads month-first) is refused since round 15; replacement tests with the same intent and the new behaviour are in tests/test_verify_phase2_section5r16_replacements.py. The assertions below are untouched.
@pytest.mark.skip(reason="RETIRED: ambiguous slash date refused since round 15 (third assertion)")
def test_numpy_reads_a_yyyymmdd_string_as_a_year_the_drop_in_as_a_date():
    assert str(np.datetime64("20200102", "D")).startswith("20200102-")      # the pre-rewrite call: year 20,200,102
    assert str(tp.as_datetime64("20200102", "D")) == "2020-01-02"
    assert str(tp.as_datetime64("01/02/2020", "D")) == "2020-01-02"         # numpy refused it; the drop-in reads it month-first (more permissive, ambiguous with day-first)


# ------------------------------------------------------------------------------------------------------ options added after the first audit (naive=, required=, parse_duration, require_timestamp, read_csv_times)
AWARE = [pd.Timestamp("2020-01-02 10:00", tz=M5), pd.DatetimeIndex(["2020-01-02 10:00"], tz=M5), pd.Series(pd.to_datetime(["2020-01-02 10:00"]).tz_localize(M5))]


@pytest.mark.parametrize("fn", [tp.as_timestamp, tp.as_datetime, tp.as_datetime_index], ids=lambda f: f.__name__)
@pytest.mark.parametrize("x", SCALARS, ids=lambda v: repr(v)[:40])
def test_naive_false_is_the_default_and_changes_nothing(fn, x):
    if fn is tp.as_datetime_index:
        x = [x]
    try:
        a = fn(x)
    except Exception as exc:                                         # noqa: BLE001
        with pytest.raises(type(exc)):
            fn(x, naive=False)
        return
    assert _same(a, fn(x, naive=False))


def test_naive_true_converts_aware_input_to_naive_utc_and_leaves_naive_input_alone():
    assert tp.as_timestamp(AWARE[0], naive=True) == pd.Timestamp("2020-01-02 15:00") and tp.as_timestamp(AWARE[0], naive=True).tz is None
    assert tp.as_datetime(AWARE[1], naive=True)[0] == pd.Timestamp("2020-01-02 15:00") and tp.as_datetime(AWARE[1], naive=True).tz is None
    assert tp.as_datetime(AWARE[2], naive=True).iloc[0] == pd.Timestamp("2020-01-02 15:00") and tp.as_datetime(AWARE[2], naive=True).dt.tz is None
    assert tp.as_datetime_index(AWARE[1], naive=True).tz is None
    assert tp.as_timestamp("2020-01-02 10:00", naive=True) == pd.Timestamp("2020-01-02 10:00")
    assert tp.as_timestamp("2020-01-02T10:00:00+01:00", naive=True) == pd.Timestamp("2020-01-02 09:00")
    assert tp.as_timestamp(pd.NaT, naive=True) is pd.NaT


@pytest.mark.parametrize("missing", [None, "", "  ", pd.NaT, float("nan"), np.float64("nan"), "NaT"])
def test_required_refuses_every_missing_form(missing):
    with pytest.raises(tp.TimeInputError):
        tp.as_timestamp(missing, required=True)
    with pytest.raises(tp.TimeInputError):
        tp.require_timestamp(missing)


def test_required_keeps_numbers_and_wall_clock_refusals_and_accepts_real_instants():
    for bad in (20200102, True, "now"):
        with pytest.raises(tp.TimeInputError):
            tp.as_timestamp(bad, required=True)
    assert tp.as_timestamp("2020-01-02", required=True) == pd.Timestamp("2020-01-02")
    assert tp.require_timestamp(AWARE[0]) == pd.Timestamp("2020-01-02 15:00")                  # strict family: naive UTC


@pytest.mark.parametrize("good,want", [("1D", pd.Timedelta(days=1)), ("6h", pd.Timedelta(hours=6)), ("30min", pd.Timedelta(minutes=30)), ("0s", pd.Timedelta(0)), ("1 day", pd.Timedelta(days=1)),
                                      (pd.Timedelta(hours=2), pd.Timedelta(hours=2)), (dt.timedelta(days=3), pd.Timedelta(days=3)), (np.timedelta64(5, "D"), pd.Timedelta(days=5)), (" 2h ", pd.Timedelta(hours=2))])
def test_parse_duration_reads_explicit_units_exactly_like_pandas(good, want):
    assert tp.parse_duration(good) == want


@pytest.mark.parametrize("bad", [1, 1.5, 0, True, np.int64(1), np.float64(2.0), "1", "0", "2.5", "-3", None, "", pd.NaT, "now", "Today", "garbage", [1]])
def test_parse_duration_refuses_bare_numbers_missing_values_and_wall_clock_words(bad):
    with pytest.raises(tp.TimeInputError):
        tp.parse_duration(bad)


def test_parse_duration_refusal_is_the_point_a_bare_number_would_be_a_nanosecond():
    assert pd.Timedelta(1) == pd.Timedelta(nanoseconds=1)
    with pytest.raises(ValueError):
        tp.parse_duration(1)


def test_read_csv_times_equals_parse_dates_on_good_files_and_refuses_the_wall_clock(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("date,x\n2020-01-02,1\n2020-01-03,2\n,3\n")
    got = tp.read_csv_times(f, ["date"])
    want = pd.read_csv(f, parse_dates=["date"])
    assert got["date"].isna().tolist() == want["date"].isna().tolist() == [False, False, True]
    assert got["date"].iloc[:2].tolist() == want["date"].iloc[:2].tolist() and got["x"].tolist() == [1, 2, 3]
    compact = tmp_path / "b.csv"
    compact.write_text("date,x\n20200102,1\n20200103,2\n")
    assert tp.read_csv_times(compact, "date")["date"].tolist() == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    for word in ("now", "today"):
        bad = tmp_path / f"{word}.csv"
        bad.write_text(f"date,x\n{word},1\n")
        with pytest.raises(tp.TimeInputError):
            tp.read_csv_times(bad, ["date"])
        assert pd.read_csv(bad, parse_dates=["date"])["date"].iloc[0] != pd.Timestamp("2020-01-02")     # pandas itself would read the wall clock or leave text
    idx = tmp_path / "c.csv"
    idx.write_text("date,x\n2020-01-02,1\n2020-01-03,2\n")
    assert tp.read_csv_times(idx, ["date"], index_col="date").index.tolist() == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    with pytest.raises(ValueError):
        tp.read_csv_times(idx, ["nope"])


def test_the_three_fixed_defects_do_not_loosen_any_refusal():
    for f in (tp.as_datetime, tp.as_datetime_index):
        for bad in ([1, 2], np.array([1.0, 2.0]), pd.Series([True, False]), (d for d in [1, 2]), iter(["now"])):
            with pytest.raises(tp.TimeInputError):
                f(bad)
    with pytest.raises(tp.TimeInputError):
        tp.as_timestamp(1.0)
    assert tp.as_datetime(pd.Series([], dtype=float)).empty and tp.as_datetime_index(np.array([], dtype="int64")).empty
    assert tp.as_timestamp(float("nan")) is pd.NaT and tp.as_datetime(np.float64("nan")) is pd.NaT
