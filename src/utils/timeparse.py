"""The ONE place that turns user, frame or API input into timestamps.

``pd.Timestamp(20300228)`` is 1970-01-01 00:00:00.020300228 (pandas reads a number as nanoseconds since the epoch), ``pd.Timestamp('now')`` reads the wall clock, and ``pd.Timestamp(np.str_('2030-01-02'))``
raises a raw ``TypeError``. Every look-ahead guard that compares against such an instant passes silently, so this module refuses numbers, booleans and the relative words at every entry and gives a clear
``ValueError``-family error. Timezone-aware input is converted to UTC and made naive, so naive and aware times compare.

It sits in the foundation layer (it imports only numpy and pandas) so research, ml, data and webapp can all use it without an upward import. ``research.contracts`` re-exports it. A repository guard
(``tests/test_time_parse_guard.py``) fails when a module in the guarded packages calls ``pd.Timestamp`` / ``pd.to_datetime`` / ``pd.DatetimeIndex`` / ``np.datetime64`` on a non-literal value outside this
module unless the call is listed, with a reason, in ``tests/time_parse_allowlist.txt``."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

NUMERIC_TIME_MESSAGE = "a number is not a timestamp (pandas would read it as nanoseconds since 1970): give an ISO date string such as '2030-02-28', a datetime, a date or a pandas Timestamp"
RELATIVE_TIME_WORDS = ("now", "today", "tomorrow", "yesterday")


class TimeInputError(ValueError):
    """A value that is not an explicit, reproducible point in time."""


def is_numeric_time(x) -> bool:
    """True for a bool/int/float (also numpy numbers): never a timestamp."""
    return isinstance(x, (bool, int, float, np.number, np.bool_))


def is_relative_word(x) -> bool:
    return isinstance(x, str) and x.strip().lower() in RELATIVE_TIME_WORDS


def _wall_clock_message(name: str, x) -> str:
    return f"{name}: {x!r} reads the wall clock, so the record would differ every time it is read (not point-in-time, not reproducible): give an explicit date"


def parse_time(x, name: str = "timestamp", error: type[Exception] = TimeInputError) -> pd.Timestamp:
    """One time as a naive-UTC ``pd.Timestamp``. Refused with ``error`` (a ValueError subclass): numbers and booleans, 'now'/'today'/'tomorrow'/'yesterday', missing values, anything pandas cannot read."""
    if is_numeric_time(x):
        raise error(f"{name}: {NUMERIC_TIME_MESSAGE}, got {x!r}")
    if isinstance(x, str):
        x = str(x)                                                   # np.str_ is a str subclass pandas rejects
        if is_relative_word(x):
            raise error(_wall_clock_message(name, x))
    try:
        out = pd.Timestamp(x)
    except Exception as exc:                                         # noqa: BLE001  (pandas raises ValueError, TypeError, OverflowError, OutOfBoundsDatetime...)
        raise error(f"{name} is not a timestamp: {x!r}") from exc
    if pd.isna(out):
        raise error(f"{name} is missing")
    return out.tz_convert("UTC").tz_localize(None) if out.tzinfo is not None else out


def parse_optional_time(x, name: str = "timestamp", error: type[Exception] = TimeInputError):
    """:func:`parse_time`, with ``None`` kept as ``None`` ('open ended')."""
    return None if x is None else parse_time(x, name, error)


def date_label(x, name: str = "date", error: type[Exception] = TimeInputError) -> str:
    """``YYYY-MM-DD`` of a time (through :func:`parse_time`)."""
    return str(parse_time(x, name, error).date())


def time_index(idx, name: str = "index", error: type[Exception] = TimeInputError) -> pd.DatetimeIndex:
    """An index / column / list of times as a DatetimeIndex. A NUMERIC one (yyyymmdd), a boolean one and one holding 'now'-like words are refused, np.str_ elements are read as strings."""
    if isinstance(idx, pd.DatetimeIndex):
        return idx
    if isinstance(idx, (str, bytes)) or not hasattr(idx, "__iter__"):
        raise error(f"{name} must be a sequence of times, got {idx!r}")
    values = pd.Index(idx)
    if pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
        raise error(f"{name} holds numbers: {NUMERIC_TIME_MESSAGE}")
    if not pd.api.types.is_datetime64_any_dtype(values):                   # object or string dtype (pandas 3 infers a str dtype for text)
        if any(is_numeric_time(x) for x in values):
            raise error(f"{name} holds numbers: {NUMERIC_TIME_MESSAGE}")
        if any(is_relative_word(x) for x in values):
            raise error(_wall_clock_message(name, "now/today/tomorrow/yesterday"))
        values = pd.Index([str(x) if isinstance(x, str) else x for x in values], dtype=object)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)                 # "could not infer format": the elements are parsed one by one, which is intended
            out = pd.DatetimeIndex(pd.to_datetime(values))
    except Exception as exc:                                         # noqa: BLE001
        raise error(f"{name} holds values that are not timestamps ({exc})") from exc
    return out


def time_series(col, name: str = "column", error: type[Exception] = TimeInputError, allow_missing: bool = False) -> pd.Series:
    """A datetime64 Series (same index) from a column of times, element by element with :func:`parse_time`; already-datetime dtypes pass unchanged."""
    s = col if isinstance(col, pd.Series) else pd.Series(list(col))
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    out = [pd.NaT if (allow_missing and (x is None or (isinstance(x, float) and x != x))) else parse_time(x, name, error) for x in s]
    return pd.Series(pd.to_datetime(out), index=s.index)


def time_list(values, name: str = "times", error: type[Exception] = TimeInputError, utc: bool = False) -> pd.DatetimeIndex:
    """A DatetimeIndex from a list of times, element by element with :func:`parse_time` (a bare string, a number or a 'now'-like word is refused). ``utc=True`` makes it timezone-aware UTC."""
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise error(f"{name} must be a list of times, got {values!r}")
    out = pd.DatetimeIndex([parse_time(x, name, error) for x in values])
    return out.tz_localize("UTC") if utc else out
