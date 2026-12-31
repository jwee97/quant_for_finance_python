"""The ONE place that turns user, frame or API input into timestamps.

``pd.Timestamp(20300228)`` is 1970-01-01 00:00:00.020300228 (pandas reads a number as nanoseconds since the epoch), ``pd.Timestamp('now')`` reads the wall clock, and ``pd.Timestamp(np.str_('2030-01-02'))``
raises a raw ``TypeError``. Every look-ahead guard that compares against such an instant passes silently, so this module refuses numbers, booleans and the relative words at every entry and gives a clear
``ValueError``-family error. Timezone-aware input is converted to UTC and made naive, so naive and aware times compare.

It sits in the foundation layer (it imports only numpy and pandas) so research, ml, data and webapp can all use it without an upward import. ``research.contracts`` re-exports it. A repository guard
(``tests/test_time_parse_guard.py``) fails when a module in the guarded packages calls ``pd.Timestamp`` / ``pd.to_datetime`` / ``pd.DatetimeIndex`` / ``np.datetime64`` on a non-literal value outside this
module unless the call is listed, with a reason, in ``tests/time_parse_allowlist.txt``.

Contract for timezone-aware input: the STRICT family converts to naive UTC; the drop-ins keep pandas semantics (the zone is kept) unless the call states ``naive=True`` (code that compares with naive frame indexes does).
A REQUIRED instant uses ``required=True`` / :func:`require_timestamp` (None, '' and NaT are refused); a DURATION (an availability lag, a maximum age) uses :func:`parse_duration` (a bare number is refused).

Two families. ``parse_time`` / ``time_index`` / ``time_series`` / ``time_list`` are STRICT: they refuse missing values too and return naive UTC (a timezone-aware input is converted, scalar AND index alike, so a frame
index and a scalar from this module always compare). ``as_timestamp`` / ``as_datetime`` / ``as_datetime_index`` are the DROP-IN replacements for ``pd.Timestamp`` / ``pd.to_datetime`` / ``pd.DatetimeIndex`` used where
existing code relies on pandas semantics (NaT stays NaT, a timezone is kept): they refuse only what is never a timestamp (numbers, booleans, 'now'-like words) and otherwise delegate to pandas unchanged."""
from __future__ import annotations

import contextlib
import contextvars
import re
import warnings
from datetime import datetime as _datetime

import numpy as np
import pandas as pd
from dateutil import parser as _dateutil_parser

NUMERIC_TIME_MESSAGE = "a number is not a timestamp (pandas would read it as nanoseconds since 1970): give an ISO date string such as '2030-02-28', a datetime, a date or a pandas Timestamp"
RELATIVE_TIME_WORDS = ("now", "today", "tomorrow", "yesterday")


_ISO_LEADING = re.compile(r"\s*(\d{4}[-/.]?\d|\d{8})")                    # a text that STARTS with a four-digit year (2030-02-28, 2030/02/28, 20300228, 2030Q1, 2030): the year is stated
_DEFAULT_A, _DEFAULT_B = _datetime(1904, 3, 3), _datetime(2012, 7, 7)       # two different defaults: a component the text does not state follows the default
INCOMPLETE_TIME_MESSAGE = ("has no year (a time of day such as '10:30' or a date such as 'jan 5'): pandas would fill the missing part from the wall clock (today) or from year 1, so the instant would differ every time "
                           "it is read (not point-in-time, not reproducible): give a full date such as '2030-02-28' or '2030-02-28 10:30'")


def is_incomplete_time_text(x: object) -> bool:
    """True for a text that does not state a year: a time of day without a date ('10:30', '5pm', '12:00:00'; pandas fills TODAY) or a date without a year ('jan 5', '03-04', '12/25'; pandas fills YEAR 1). Detected by
    parsing with two different default dates: a year that follows the default was not in the text. A text that starts with a four-digit year, and one the parser cannot read at all (left to pandas to refuse or read), is not flagged."""
    if not isinstance(x, str) or not x.strip() or _ISO_LEADING.match(x):
        return False
    try:
        a, b = _dateutil_parser.parse(x, default=_DEFAULT_A), _dateutil_parser.parse(x, default=_DEFAULT_B)
    except (ValueError, OverflowError, TypeError):                         # not readable by dateutil (pandas may still read it: '2030Q1' style forms): judged by the result below
        return False
    return a.year != b.year


_DIGITS_ONLY = re.compile(r"\d+")
_DATE_TOKEN = re.compile(r"\d{4}-\d{1,2}(?:-\d{1,2})?|\d{4}/\d{1,2}/\d{1,2}|\d{4}\.\d{1,2}\.\d{1,2}|(?<!\d)\d{8}(?!\d)|(?<!\d)\d{1,2}/\d{1,2}/\d{4}(?!\d)")
_RANGE_MARKS = re.compile(r"/|--|\.\.|;|\||\s-\s|\s+(?:to|through|until|and)\s+|[\u2013\u2014]", re.I)      # what can join two instants (an interval, a list) or leave one end open
_JUMP_WORD_EDGE = re.compile(r"(\s+(and|of|th|st|nd|rd|ad|at|on|m|t)\s*$)|(^\s*(and|of|th|st|nd|rd|ad|at|on|m|t)\s+\d)", re.I)      # dateutil skips these 'jump' words silently: '2030-01-01 and' would read as 2030-01-01
_CLOCK_ONLY = re.compile(r"[+-]?(\d+):(\d{1,2})(?::(\d{1,2})(\.\d+)?)?")
_NUMBER_GAP_NUMBER = re.compile(r"\d\s+[\d.]")                                   # two numbers separated by a space: pandas reads '1 30min' as 130 minutes
PLAUSIBLE_YEARS = (1700, 2250)                                              # a year outside this range written as text or computed from an epoch is almost certainly a misread number


# A numeric date whose FIRST field is not a four-digit year, in ANY separator style ('/', '-', '.', ',', blanks, tabs, doubled or padded separators): the day/month order is then a guess that depends on the VALUE
# (pandas reads '03-04-2020' month-first but '13-02-2020' day-first, and '03,04,2020' as 2020-03-01). The strict boundary accepts ISO 8601 (year first) or a date whose order cannot be mistaken.
_SEP = r"(?:\s*[/.,\-]+\s*|\s+)"
_AMBIGUOUS_SLASH = re.compile(rf"^\s*(\d{{1,2}}){_SEP}(\d{{1,2}}){_SEP}(\d{{2,4}})(?=$|[T\s]\d{{1,2}}:|\s*[ap]m\b|\s*$)", re.I)
_EXPLICIT_ORDER: contextvars.ContextVar[bool] = contextvars.ContextVar("timeparse_explicit_order", default=False)
_COERCE: contextvars.ContextVar[bool] = contextvars.ContextVar("timeparse_coerce", default=False)           # errors="coerce": a text outside the grammar becomes NaT instead of raising


@contextlib.contextmanager
def explicit_order(kw: dict):
    """Inside a call that states the order itself (``format=`` that is a real format, ``dayfirst=True`` or ``yearfirst=True``) an ambiguous numeric date is unambiguous."""
    fmt = kw.get("format")
    stated = (isinstance(fmt, str) and fmt.strip().lower() not in ("mixed", "iso8601", "")) or bool(kw.get("dayfirst")) or bool(kw.get("yearfirst"))
    tok = _EXPLICIT_ORDER.set(stated or _EXPLICIT_ORDER.get())
    tok2 = _COERCE.set(kw.get("errors") == "coerce" or _COERCE.get())
    try:
        yield
    finally:
        _COERCE.reset(tok2)
        _EXPLICIT_ORDER.reset(tok)


def bad_time_text_reason(x: object) -> str | None:
    """Why a TEXT is not an explicit instant, or None: no year (a time of day, a date without a year), digit-only text that is not a compact date or a year (``'0930'`` and ``'103000'`` are times of day that pandas reads
    as the year 930 and the date 2000-10-30), or an ISO interval ('a/b'). Digit-only text is accepted only as a 4-digit year, a compact ``YYYYMMDD`` / ``YYYYMMDDHHMM`` / ``YYYYMMDDHHMMSS`` whose year lies in
    ``PLAUSIBLE_YEARS``."""
    if not isinstance(x, str) or not x.strip():
        return None
    t = x.strip()
    if _DIGITS_ONLY.fullmatch(t):
        if len(t) in (4, 8, 12, 14) and PLAUSIBLE_YEARS[0] <= int(t[:4]) <= PLAUSIBLE_YEARS[1]:
            return None
        return (f"digit-only text {t!r} is not a date: only a 4-digit year ({PLAUSIBLE_YEARS[0]}-{PLAUSIBLE_YEARS[1]}) or a compact YYYYMMDD[HHMM[SS]] is read (pandas reads '0930' as the year 930 and '103000' as 2000-10-30, "
                "a time of day taken for a date): write the date with separators, such as '2030-02-28 10:30'")
    if _DATE_TOKEN.search(t):                                                 # a date written with any spelling of an interval ('a/b', 'a--b', 'a..b', 'a - b', 'a to b', 'a,b', non-padded, open ended) is not one instant
        tokens = [m for m in _DATE_TOKEN.finditer(t)]
        rest = _DATE_TOKEN.sub(" ", t)
        if len(tokens) >= 2 or _RANGE_MARKS.search(rest) or re.search(r"(^\s*[-,;|])|([-,;|]\s*$)", rest):
            return f"{t!r} is an interval or a list of dates (a/b, a--b, a..b, a - b, a to b, a,b), not one instant: give the start or the end"
    m = None if _EXPLICIT_ORDER.get() else _AMBIGUOUS_SLASH.match(t)
    if m and int(m.group(1)) <= 12 and int(m.group(2)) <= 12 and m.group(1) != m.group(2):
        return (f"{t!r} is an ambiguous slash date (day-first or month-first: pandas would read it month-first only while no field exceeds 12, so the order depends on the VALUE): write it as ISO 8601 "
                "(YYYY-MM-DD) or give an explicit format")
    if _JUMP_WORD_EDGE.search(t):
        return f"{t!r} has a stray word ('and', 'of', 'th', ...) that the parser would skip silently: write the date alone"
    if is_incomplete_time_text(t):
        return INCOMPLETE_TIME_MESSAGE
    return None


# ------------------------------------------------------------------------------------------------------------------------------ the ONE allowlist grammar of time TEXT
# Round 17: seven rounds of refusing ambiguous forms one by one never converged (a denylist cannot be complete). A text is read ONLY if it matches this grammar; everything else raises with a message that
# points at the explicit route (``as_timestamp(text, format=...)`` / ``dayfirst=True``). Every entry point (parse_time, as_timestamp, as_datetime, as_datetime_index, time_index, time_series, time_list and
# the strict gate ``refuse_naive_clock_time``) goes through :func:`canon_time_text`, which returns ONE canonical ISO string, so no two entry points can read the same text as different instants.
#   1. ISO date                 YYYY-MM-DD
#   2. ISO datetime             YYYY-MM-DD[T ]HH:MM[:SS[.f]] with an optional zone Z / +HH:MM / +HHMM (a zone-less clock time is read here as naive and REFUSED by the strict gate)
#   3. compact date             YYYYMMDD (a 12- or 14-digit compact clock text is NOT accepted)
#   4. English month names      '12 October 2023', 'October 12, 2023', an optional weekday, ordinal suffix, ' HH:MM[:SS]' and an attached zone
#   5. unambiguous numeric date DD/MM/YYYY or MM/DD/YYYY (also with - or .; one separator, a four-digit year, no clock) ONLY when the order cannot be mistaken: one field is above 12, or both are equal
_MONTHS = {m: i + 1 for i, names in enumerate([("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
                                              ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"), ("dec", "december")]) for m in names}
_ZONE = r"(Z|[+-]\d{2}:?\d{2})"
_CLOCK = r"(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?"
_RE_ISO = re.compile(rf"(\d{{4}})-(\d{{2}})-(\d{{2}})(?:[T ](\d{{2}}):(\d{{2}})(?::(\d{{2}})(?:\.(\d{{1,9}}))?)?{_ZONE}?)?")
_RE_COMPACT = re.compile(r"(\d{4})(\d{2})(\d{2})")
_WEEKDAY = r"(?:(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)[a-z]*,? )?"
_MONTH = "(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_RE_DMY = re.compile(rf"{_WEEKDAY}(\d{{1,2}})(?:st|nd|rd|th)? {_MONTH},? (\d{{4}})(?: {_CLOCK}{_ZONE}?)?", re.I)
_RE_MDY = re.compile(rf"{_WEEKDAY}{_MONTH} (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})(?: {_CLOCK}{_ZONE}?)?", re.I)
_RE_NUMERIC = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4})")
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_MISSING_TEXT = ("", "nat", "nan", "none")
GRAMMAR_HELP = ("accepted: ISO 8601 '2020-03-10', '2020-03-10T10:30:00Z' / '2020-03-10 10:30:00+01:00', compact '20200310', or an unambiguous '10 March 2020' / 'March 10, 2020' (optionally ' 10:30' + zone); "
                "for any other layout state the order yourself: as_timestamp(text, format='%d/%m/%Y') or as_datetime(text, dayfirst=True)")


def _zone(z: str | None) -> str:
    if z is None:
        return ""
    if z == "Z":
        return "+00:00"
    z = z[0] + z[1:].replace(":", "")
    return f"{z[0]}{z[1:3]}:{z[3:5]}"


def _canonical(y, mo, d, hh=None, mi=None, ss=None, frac=None, zone=None, weekday=None) -> str:
    if int(y) < 1:
        raise OverflowError("year 0 does not exist")
    day = _datetime(int(y), int(mo), int(d), int(hh or 0), int(mi or 0), int(ss or 0))                      # a real calendar date and clock (ValueError otherwise)
    if weekday is not None and _WEEKDAYS.index(weekday.lower()[:3]) != day.weekday():
        raise OverflowError(f"the weekday {weekday!r} does not match that date ({_WEEKDAYS[day.weekday()]})")
    out = f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
    if hh is not None:
        off = _zone(zone)
        if off and int(off[1:3]) > 23:
            raise ValueError("zone offset")
        out += f"T{int(hh):02d}:{int(mi):02d}:{int(ss or 0):02d}" + (f".{frac}" if frac else "") + off
    return out


_COARSE_UNITS = ("Y", "M", "W")


def refuse_coarse_numpy(x: object, name: str, error: type[Exception]) -> object:
    """One primitive for every time gate: a numpy datetime64 whose unit is a year, a month or a week states only a PERIOD ('2020-03'), not an instant; reading it as the first instant of the period is the
    same incomplete-time guess the text grammar refuses. Scalars, arrays and datetime64 Series / Index of those units are refused; day precision and finer are unchanged."""
    dtype = getattr(x, "dtype", None)
    if isinstance(x, np.datetime64):
        unit = np.datetime_data(x.dtype)[0]
    elif isinstance(dtype, np.dtype) and dtype.kind == "M":
        unit = np.datetime_data(dtype)[0]
    elif isinstance(dtype, pd.api.extensions.ExtensionDtype) or dtype is None:
        return x
    else:
        return x
    if unit in _COARSE_UNITS:
        raise error(f"{name}: a numpy datetime64 with unit '{unit}' states a period, not an instant (it would become the first instant of the period); give a day or an instant, e.g. '2020-03-01'")
    return x


def canon_time_text(x: str, name: str = "timestamp", error: type[Exception] | None = None) -> str:
    """The canonical ISO form of a time TEXT, or ``error``: the one reader every entry point uses. Inside a call that states the order itself (a real ``format=``, ``dayfirst=``) the text is left to pandas."""
    error = error or TimeInputError
    t = str(x).strip()
    if t.startswith("1677-09-21") and re.match(r"1677-09-21[T ]00:12:43\.145224192", t):                   # the instant whose nanosecond count is pandas' NaT sentinel: pandas would read the TEXT as a missing time
        raise error(f"{name}: {t!r} is the instant pandas uses as its missing-time marker (-2**63 ns); it cannot be told apart from NaT and is refused")
    if not t.isascii():
        raise (UnreadableTimeText if error is TimeInputError else error)(f"{name}: {t!r} holds non-ASCII characters (digits of another script look like digits but are different text); {GRAMMAR_HELP}")
    if t.lower() in _MISSING_TEXT:
        return str(x)
    if _EXPLICIT_ORDER.get():
        refuse_incomplete_time_text(t, name, error)
        return str(x)
    reason = bad_time_text_reason(t)                                                           # a precise message for the known bad shapes first (no year, interval, ambiguous numeric date)
    if reason is not None:                                                                      # an ambiguous or incomplete text is refused even under errors='coerce' (a guess is never a missing value)
        raise error(f"{name}: {t!r} {reason}" if reason is INCOMPLETE_TIME_MESSAGE else f"{name}: {reason}")
    try:
        m = _RE_ISO.fullmatch(t)
        if m:
            y, mo, d, hh, mi, ss, frac, zone = m.groups()
            return _canonical(y, mo, d, hh, mi, ss, frac, zone)
        m = _RE_COMPACT.fullmatch(t)
        if m and PLAUSIBLE_YEARS[0] <= int(m.group(1)) <= PLAUSIBLE_YEARS[1]:
            return _canonical(*m.groups())
        m = _RE_NUMERIC.fullmatch(t)
        if m:
            a, _sep, b, y = m.groups()
            if int(a) > 12 and int(b) <= 12:
                return _canonical(y, b, a)
            if int(b) > 12 and int(a) <= 12:
                return _canonical(y, a, b)
            if a == b:
                return _canonical(y, a, b)
        m = _RE_DMY.fullmatch(t)
        if m:
            wd, d, mon, y, hh, mi, ss, frac, zone = m.groups()
            return _canonical(y, _MONTHS[mon.lower()], d, hh, mi, ss, frac, zone, wd)
        m = _RE_MDY.fullmatch(t)
        if m:
            wd, mon, d, y, hh, mi, ss, frac, zone = m.groups()
            return _canonical(y, _MONTHS[mon.lower()], d, hh, mi, ss, frac, zone, wd)
    except OverflowError as exc:                                                             # year 0, or a weekday that contradicts the date: refused, never guessed
        raise error(f"{name}: {t!r}: {exc}") from None
    except ValueError:                                                                       # shaped like a date but not a real one ('2030-02-30'): pandas raises (or coerces) with its own error
        return str(x)
    if _COERCE.get():
        return "NaT"
    raise (UnreadableTimeText if error is TimeInputError else error)(f"{name}: {t!r} is not an accepted time text ({GRAMMAR_HELP})")


def refuse_incomplete_time_text(x: object, name: str, error: type[Exception]) -> None:
    reason = bad_time_text_reason(x)
    if reason is not None:
        raise error(f"{name}: {x!r} {reason}" if reason is INCOMPLETE_TIME_MESSAGE else f"{name}: {reason}")


_ZONE_TAIL = re.compile(r"(Z|UTC|[+-]\d{2}:?\d{2})$", re.I)


def refuse_naive_clock_time(x: object, name: str, error: type[Exception]) -> object:
    refuse_coarse_numpy(x, name, error)
    """For a store whose times decide what was KNOWN when: a clock time without a zone has no instant (reading it as UTC silently shifts it by the zone offset, which can make a datum look known hours earlier than it
    was), so it is refused. A date-only text, a text or datetime with an explicit zone, and a naive datetime at midnight are unchanged. Returns ``x`` (a string is stripped)."""
    if isinstance(x, str):
        c = canon_time_text(x, name, error)                                  # the same grammar as every parse entry point: compact 202003101030, '10 Mar 2020 10pm', '2020-03-10 10h' are not accepted texts
        if "T" in c and not re.search(r"(\+|-)\d{2}:\d{2}$", c):
            raise error(f"{name}: a clock time needs an explicit zone (got {x!r})")
        return c
    if isinstance(x, np.datetime64) and not np.isnat(x):
        t = pd.Timestamp(x)
        if t.hour or t.minute or t.second or t.microsecond or t.nanosecond:
            raise error(f"{name}: a naive numpy datetime64 with a clock time has no zone (got {x!r})")
    if isinstance(x, _datetime) and x.tzinfo is None and (x.hour or x.minute or x.second or x.microsecond or getattr(x, "nanosecond", 0)):
        raise error(f"{name}: a naive datetime with a clock time has no zone (got {x!r})")
    return x


def refuse_naive_clock_text(x: object, name: str, error: type[Exception]) -> object:
    """The gate for a caller whose OWN clock is a naive Timestamp object (the engine, the replay): a zone-less clock TEXT is refused (it is what a user types), a Timestamp / datetime object is unchanged."""
    return refuse_naive_clock_time(x, name, error) if isinstance(x, str) else x


def utc_clock_timestamp(x: object, name: str, error: type[Exception], naive_clock: str = "refuse") -> pd.Timestamp:
    """The instant ``x`` as a naive-UTC Timestamp for a reader that works on a naive-UTC clock: a zone-less clock TEXT is refused (``naive_clock='utc'`` is the explicit legacy policy that reads it as UTC), a zone-aware
    value (text, datetime, Timestamp) is CONVERTED to UTC before the zone is dropped (``2023-02-10T00:30:00+05:00`` is 2023-02-09 19:30, never 2023-02-10 00:30); a date-only text is midnight UTC. ``error`` is raised
    for anything that is not a time."""
    if naive_clock not in ("refuse", "utc"):
        raise error("naive_clock must be 'refuse' or 'utc'")
    if naive_clock == "refuse":
        refuse_naive_clock_text(x, name, error)
    try:
        t = as_timestamp(x, name=name, required=True)
    except error:
        raise
    except Exception as exc:
        raise error(f"{name}: {exc}") from None
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def refuse_naive_clock_times(values: object, name: str, error: type[Exception]) -> object:
    """The vector form of :func:`refuse_naive_clock_time`: every element is judged by the same grammar and rules. A naive datetime-typed collection holding a clock time, and any text without an explicit zone
    that carries a clock, is refused; a zone-aware collection, dates at midnight and date-only texts pass. Returns ``values`` unchanged. ``None`` and a scalar are judged by the scalar gate."""
    if values is None:
        return values
    refuse_coarse_numpy(values, name, error)
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        return refuse_naive_clock_time(values, name, error)
    if hasattr(values, "dtype") and pd.api.types.is_datetime64_any_dtype(values.dtype):
        arr = pd.DatetimeIndex(values)
        if arr.tz is None and len(arr) and bool(((arr - arr.normalize()) != pd.Timedelta(0)).any()):
            raise error(f"{name}: a naive datetime collection with a clock time has no zone")
        return values
    for e in list(values):
        if e is None or (isinstance(e, float) and e != e) or e is pd.NaT:
            continue
        refuse_naive_clock_time(e, name, error)
    return values


def _refuse_incomplete_in(values, name: str, error: type[Exception]) -> None:
    """The same refusal for the text elements of a collection (each distinct text once)."""
    seen = set()
    for e in values:
        if isinstance(e, str) and e not in seen:
            seen.add(e)
            refuse_incomplete_time_text(e, name, error)


class TimeInputError(ValueError):
    """A value that is not an explicit, reproducible point in time."""


class UnreadableTimeText(TimeInputError):
    """A text outside the allowlist grammar (not an ISO date/datetime, a compact date or an unambiguous month-name date)."""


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
    refuse_coarse_numpy(x, name, error)
    if isinstance(x, str):
        x = str(x)                                                   # np.str_ is a str subclass pandas rejects
        if is_relative_word(x):
            raise error(_wall_clock_message(name, x))
        x = canon_time_text(x, name, error)                           # the ONE grammar (allowlist): every entry point reads the canonical ISO text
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


def _is_missing_float(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and x != x)


def time_index(idx, name: str = "index", error: type[Exception] = TimeInputError, required: bool = False) -> pd.DatetimeIndex:
    """An index / column / list of times as a DatetimeIndex (``required=True`` refuses a missing entry: NaT / None / ''). A NUMERIC one (yyyymmdd), a boolean one and one holding 'now'-like words are refused, np.str_ elements are read as strings."""
    if isinstance(idx, pd.DatetimeIndex):
        out = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
        if required and out.hasnans:
            raise error(f"{name} holds a missing time (NaT)")
        return out
    if isinstance(idx, (str, bytes)) or not hasattr(idx, "__iter__"):
        raise error(f"{name} must be a sequence of times, got {idx!r}")
    refuse_coarse_numpy(idx, name, error)
    if isinstance(idx, (list, tuple)):
        for e in idx:
            refuse_coarse_numpy(e, name, error)
    values = pd.Index(idx)
    if pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
        raise error(f"{name} holds numbers: {NUMERIC_TIME_MESSAGE}")
    if not pd.api.types.is_datetime64_any_dtype(values):                   # object or string dtype (pandas 3 infers a str dtype for text)
        if any(is_numeric_time(x) and not _is_missing_float(x) for x in values):               # a float NaN / None in a text column is a MISSING entry (NaT), not a number
            raise error(f"{name} holds numbers: {NUMERIC_TIME_MESSAGE}")
        if any(is_relative_word(x) for x in values):
            raise error(_wall_clock_message(name, "now/today/tomorrow/yesterday"))
        values = pd.Index([str(x) if isinstance(x, str) else x for x in values], dtype=object)
        cmap = {u: canon_time_text(u, name, error) for u in set(e for e in values if isinstance(e, str))}
        values = pd.Index([cmap[e] if isinstance(e, str) else e for e in values], dtype=object)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)                 # "could not infer format": the elements are parsed one by one, which is intended
            out = pd.DatetimeIndex(pd.to_datetime(values))
    except Exception as exc:                                         # noqa: BLE001
        raise error(f"{name} holds values that are not timestamps ({exc})") from exc
    if required and out.hasnans:
        raise error(f"{name} holds a missing time (NaT)")
    return out.tz_convert("UTC").tz_localize(None) if out.tz is not None else out


def time_series(col, name: str = "column", error: type[Exception] = TimeInputError, allow_missing: bool = False) -> pd.Series:
    """A datetime64 Series (same index) from a column of times, element by element with :func:`parse_time`; already-datetime dtypes pass unchanged."""
    s = col if isinstance(col, pd.Series) else pd.Series(list(col))
    if pd.api.types.is_datetime64_any_dtype(s):
        if isinstance(s.dtype, pd.ArrowDtype):                          # a pyarrow-backed series (timestamp[us, tz=...][pyarrow]) is read as its numpy equivalent, then converted like any other
            arrow = s.dtype.pyarrow_dtype
            s = s.astype(f"datetime64[{arrow.unit}, {arrow.tz}]" if arrow.tz else f"datetime64[{arrow.unit}]")
        if not allow_missing and bool(s.isna().any()):
            raise error(f"{name} holds a missing time (NaT)")
        return _to_naive_utc(s)                                       # an aware series becomes naive UTC like every other strict entry
    out = [pd.NaT if (allow_missing and (x is None or (isinstance(x, float) and x != x))) else parse_time(x, name, error) for x in s]
    return pd.Series(pd.to_datetime(out), index=s.index)


def time_list(values, name: str = "times", error: type[Exception] = TimeInputError, utc: bool = False) -> pd.DatetimeIndex:
    """A DatetimeIndex from a list of times, element by element with :func:`parse_time` (a bare string, a number or a 'now'-like word is refused). ``utc=True`` makes it timezone-aware UTC."""
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise error(f"{name} must be a list of times, got {values!r}")
    out = pd.DatetimeIndex([parse_time(x, name, error) for x in values])
    return out.tz_localize("UTC") if utc else out


# ------------------------------------------------------------------------------------------------------------------------------ drop-in guards (pandas semantics kept: NaT stays NaT, a timezone is kept)
_COMPONENTS = {"year", "month", "day", "hour", "minute", "second", "microsecond", "nanosecond", "tzinfo", "fold"}


def _refuse_wall_clock_words(x, name: str, error: type[Exception]) -> None:
    """The wall-clock words ('now', 'today', ...) are read by pandas as the CURRENT time whatever ``format=`` is stated: refused in a scalar or in the text of a collection, even with a real format."""
    if isinstance(x, str):
        if is_relative_word(x):
            raise error(_wall_clock_message(name, x))
    elif isinstance(x, (pd.Series, pd.Index, np.ndarray, list, tuple)) and not (hasattr(x, "dtype") and (pd.api.types.is_numeric_dtype(x.dtype) or pd.api.types.is_datetime64_any_dtype(x.dtype))):
        for e in pd.unique(pd.Series(list(x), dtype=object).dropna()):
            if is_relative_word(e):
                raise error(_wall_clock_message(name, e))


def _guard_scalar(x, name: str, error: type[Exception], numbers_ok: bool = False):
    refuse_coarse_numpy(x, name, error)
    if isinstance(x, (float, np.floating)) and x != x:                  # a float NaN is a MISSING value (pandas reads it as NaT), the same as in a collection; required=True refuses the resulting NaT
        return x
    if is_numeric_time(x) and not numbers_ok:
        raise error(f"{name}: {NUMERIC_TIME_MESSAGE}, got {x!r}")
    if isinstance(x, str):
        if is_relative_word(x):
            raise error(_wall_clock_message(name, x))
        return canon_time_text(x, name, error)                       # the ONE grammar; np.str_ becomes a plain str
    return x


def _canon_collection(x, name: str, error: type[Exception]):
    """A string-typed collection with every text replaced by its canonical ISO form (each distinct text once); the same type comes back."""
    ser = pd.Series(x)
    cmap = {u: canon_time_text(u, name, error) for u in pd.unique(ser.dropna().astype(str))}
    out = ser.map(lambda v: cmap.get(v, v) if isinstance(v, str) else v)
    if isinstance(x, pd.Index):
        return pd.Index(out.to_numpy(dtype=object), name=x.name)
    if isinstance(x, pd.Series):
        return pd.Series(out.to_numpy(dtype=object), index=x.index, name=x.name)
    return out.to_numpy(dtype=object)


def _guard_values(x, name: str, error: type[Exception], numbers_ok: bool = False):
    """Refuse a numeric / boolean / 'now'-like collection (an Index, Series, array or list); a datetime-typed one, a DataFrame (column assembly) and a dict pass."""
    if isinstance(x, pd.DataFrame) or isinstance(x, dict) or x is None:
        return x
    if isinstance(x, (str, bytes)) or not hasattr(x, "__iter__"):
        return _guard_scalar(x, name, error, numbers_ok)
    if isinstance(x, np.ndarray) and x.ndim > 1:                                                    # a 2-D array is judged element by element (pandas reads it as one flat collection)
        _guard_values(x.ravel(), name, error, numbers_ok)
        return x
    if hasattr(x, "dtype") and not isinstance(x, (list, tuple)):
        dt = x.dtype
        refuse_coarse_numpy(x, name, error)
        if pd.api.types.is_bool_dtype(dt) or pd.api.types.is_numeric_dtype(dt):
            if numbers_ok:                                                # the caller states the unit
                return x
            if hasattr(x, "__len__") and len(x) == 0:                                              # an EMPTY numeric array holds no number: pandas reads it as an empty datetime array
                return x
            if pd.api.types.is_float_dtype(dt) and len(x) and bool(pd.isna(x).all()):             # an all-missing float column (an empty CSV column) is missing data, not numbers: pandas reads it as NaT
                return x
            raise error(f"{name} holds numbers: {NUMERIC_TIME_MESSAGE}")
        if pd.api.types.is_datetime64_any_dtype(dt):
            return x
        if isinstance(dt, pd.StringDtype) or str(dt) == "str":                                    # a real string dtype: only the relative words need a look (vectorised, no Python loop)
            if len(x) and bool(pd.Series(x).str.strip().str.lower().isin(RELATIVE_TIME_WORDS).any()):
                raise error(_wall_clock_message(name, "now/today/tomorrow/yesterday"))
            return _canon_collection(x, name, error)
        items = list(x) if not (hasattr(x, "__len__") and len(x) > 2_000_000) else []
    else:
        items = list(x)
    once = iter(x) is x                                                                           # a generator / map is consumed by list(): hand pandas the materialised list
    out, changed = [], False
    for e in items:
        if isinstance(e, np.datetime64):
            refuse_coarse_numpy(e, name, error)
        if is_numeric_time(e) and not _is_missing_float(e) and not numbers_ok:
            raise error(f"{name} holds numbers: {NUMERIC_TIME_MESSAGE}")
        if isinstance(e, str):
            if is_relative_word(e):
                raise error(_wall_clock_message(name, "now/today/tomorrow/yesterday"))
            if type(e) is not str:
                changed = True
                e = str(e)
        out.append(e)
    cmap = {u: canon_time_text(u, name, error) for u in set(e for e in out if isinstance(e, str))}
    if any(k != v for k, v in cmap.items()):
        out, changed = [cmap[e] if isinstance(e, str) else e for e in out], True
    if once:
        return out
    if changed:
        return pd.Index(out, dtype=object) if isinstance(x, pd.Index) else (pd.Series(out, index=x.index) if isinstance(x, pd.Series) else out)
    return x


def _to_naive_utc(x):
    """A timezone-aware Timestamp / DatetimeIndex / Series as naive UTC; anything else unchanged."""
    if isinstance(x, pd.Timestamp):
        return x.tz_convert("UTC").tz_localize(None) if x.tzinfo is not None else x
    if isinstance(x, pd.DatetimeIndex):
        return x.tz_convert("UTC").tz_localize(None) if x.tz is not None else x
    if isinstance(x, pd.Series) and isinstance(x.dtype, pd.DatetimeTZDtype):
        return x.dt.tz_convert("UTC").dt.tz_localize(None)
    return x


def as_timestamp(*args, name: str = "timestamp", error: type[Exception] = TimeInputError, naive: bool = False, required: bool = False, **kw) -> pd.Timestamp:
    """Drop-in for ``pd.Timestamp(x)``: a number, a boolean and 'now'/'today'/'tomorrow'/'yesterday' are refused with ``error`` (ValueError family), np.str_ is read as a string, everything else is pandas unchanged
    (NaT stays NaT, a timezone is kept). The component form ``as_timestamp(year, month, day)`` / ``as_timestamp(year=..., month=..., day=...)`` is passed through.

    ``naive=True`` converts a timezone-aware result to naive UTC (the contract of the strict family, for code that compares with naive frame indexes); ``required=True`` refuses a missing value (None, '', NaT) as well
    (a required instant must never silently become 'no date'). Both default to False so existing drop-in calls behave exactly as before."""
    if not args and "ts_input" in kw:                                  # the keyword spelling of the first argument is the same argument
        args = (kw.pop("ts_input"),)
    if required and (len(args) == 1 and not (_COMPONENTS & set(kw))):
        if args[0] is None or (isinstance(args[0], str) and not args[0].strip()):
            raise error(f"{name} is missing")
    component_form = "year" in kw or (len(args) >= 3 and all(isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.bool_)) for a in args[:3]))        # Timestamp(2030, 2, 28) / Timestamp(year=2030, ...)
    if args and not component_form:
        with explicit_order(kw):
            args = (_guard_scalar(args[0], name, error, numbers_ok=kw.get("unit") is not None), *args[1:])       # the first argument is guarded whatever else is passed; a stated unit reads a number; the text checks (wall-clock words, no year, digit-only, intervals) always apply
    try:
        stated = {k: kw.pop(k) for k in ("format", "dayfirst", "yearfirst") if k in kw}       # pd.Timestamp has no such keywords: the stated order is read through pd.to_datetime (one scalar)
        out = pd.Timestamp(pd.to_datetime(args[0], **stated)) if stated and args else pd.Timestamp(*args, **kw)
    except TimeInputError:
        raise
    except Exception as exc:                                         # noqa: BLE001
        if isinstance(exc, ValueError):
            raise
        raise error(f"{name} is not a timestamp: {args[:1]!r} ({exc})") from exc
    if required and pd.isna(out):
        raise error(f"{name} is missing")
    return _to_naive_utc(out) if naive else out


def require_timestamp(x, name: str = "timestamp", error: type[Exception] = TimeInputError) -> pd.Timestamp:
    """A REQUIRED instant as a naive-UTC Timestamp: :func:`parse_time` under the drop-in's name (refuses numbers, booleans, 'now'-like words and a missing value: None, '', NaT)."""
    return parse_time(x, name, error)


_DURATION_MESSAGE = "a bare number is not a duration (pandas would read it as nanoseconds): give a pandas Timedelta, a datetime.timedelta or a string with a unit such as '1D', '6h', '30min'"


_DAY_HMS = re.compile(r"([+-]?\d+)\s+(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)")
_MONTH_START = re.compile(r"(?<![A-Za-z])MS(?![A-Za-z])")                                                  # 'MS' is month-start in a pandas offset and milliseconds in a Timedelta: ambiguous, so refused ('ms' is milliseconds)


def parse_duration(x, name: str = "duration", error: type[Exception] = TimeInputError, allow_negative: bool = False) -> pd.Timedelta:
    """A duration as a ``pd.Timedelta``. Accepts a Timedelta, a ``datetime.timedelta`` / ``np.timedelta64`` and a string WITH a unit ('1D', '6h', '0s', '1 day'); refuses numbers and booleans (``pd.Timedelta(1)`` is
    one NANOSECOND, so a lag of 1 (a day?) would be no delay at all: look-ahead), 'now'-like words, NaT, None and the empty string. A NEGATIVE duration is refused unless ``allow_negative=True``
    (a publication lag, a maximum age or a latency below zero would make data available before it happened). The ``'D HH:MM:SS'`` form is read here (pandas 3 reads ``'1 00:00:00'`` as 4 days 04:00)."""
    if is_numeric_time(x) and not isinstance(x, np.timedelta64):          # np.timedelta64 is a numpy "number" but carries its unit
        raise error(f"{name}: {_DURATION_MESSAGE}, got {x!r}")
    if isinstance(x, np.timedelta64) and np.datetime_data(x.dtype)[0] == "generic":        # np.timedelta64(86400) has no unit: a bare number (pandas reads it as nanoseconds)
        raise error(f"{name}: {_DURATION_MESSAGE}, got a timedelta64 without a unit ({x!r})")
    if x is None or x is pd.NaT or (isinstance(x, str) and not x.strip()):
        raise error(f"{name} is missing")
    if isinstance(x, str):
        x = str(x).strip()
        if is_relative_word(x):
            raise error(_wall_clock_message(name, x))
        if x.lstrip("+-").replace(".", "", 1).isdigit():
            raise error(f"{name}: {_DURATION_MESSAGE}, got {x!r}")
        if "," in x:
            raise error(f"{name}: {x!r} contains a comma (pandas would drop it: '1,5D' is 15 days); write the number with a decimal point")
        if _MONTH_START.search(x):
            raise error(f"{name}: {x!r} uses 'MS' (month start or milliseconds?): write 'ms' for milliseconds")
        clock = _CLOCK_ONLY.fullmatch(x)
        if clock and not (int(clock.group(2)) < 60 and (clock.group(3) is None or int(clock.group(3)) < 60)):
            raise error(f"{name}: {x!r} is not a valid HH:MM:SS duration (minutes and seconds below 60; pandas would carry them over)")
        if _NUMBER_GAP_NUMBER.search(x) and not _DAY_HMS.fullmatch(x):
            raise error(f"{name}: {x!r} has two numbers separated by a space (pandas reads '1 30min' as 130 minutes): write one number with its unit")
    try:
        m = _DAY_HMS.fullmatch(x) if isinstance(x, str) else None
        if m and not (int(m.group(2)) < 24 and int(m.group(3)) < 60 and float(m.group(4)) < 60):
            raise error(f"{name}: {x!r} is not a valid 'D HH:MM:SS' duration (hours below 24, minutes and seconds below 60)")
        if m:
            days = int(m.group(1))
            sign = -1 if m.group(1).startswith("-") else 1
            out = pd.Timedelta(days=days) + sign * pd.Timedelta(hours=int(m.group(2)), minutes=int(m.group(3)), seconds=float(m.group(4)))
        else:
            out = pd.Timedelta(x)
    except Exception as exc:                                         # noqa: BLE001
        raise error(f"{name} is not a duration: {x!r}") from exc
    if pd.isna(out):
        raise error(f"{name} is missing")
    if out < pd.Timedelta(0) and not allow_negative:
        raise error(f"{name}: a negative duration ({x!r}) is refused (a lag, an age or a latency below zero would make data available before it happened); pass allow_negative=True where a signed offset is meant")
    return out


def as_datetime(arg, *args, name: str = "timestamp", error: type[Exception] = TimeInputError, naive: bool = False, **kw):
    """Drop-in for ``pd.to_datetime(x, ...)``: refuses a numeric/boolean scalar or collection and 'now'-like words unless the caller states how a number is read (a non-None ``unit=`` or ``format=``);
    ``unit=None`` / ``format=None`` are NOT such a statement. Otherwise pandas unchanged; ``naive=True`` converts a timezone-aware result to naive UTC."""
    fmt = kw.get("format")
    if fmt is None or (isinstance(fmt, str) and fmt.strip().lower() in ("mixed", "iso8601")):          # 'mixed' / 'ISO8601' are no stated reading of the text: a REAL format is
        with explicit_order(kw):
            arg = _guard_values(arg, name, error, numbers_ok=kw.get("unit") is not None)
    elif not hasattr(arg, "__next__"):
        _refuse_wall_clock_words(arg, name, error)                                                   # a real format still reads 'now' as the wall clock
    if isinstance(arg, np.datetime64) and np.isnat(arg):                                              # a unit-less NaT: pandas raises a raw TypeError ('must have a unit specified')
        arg = pd.NaT
    out = pd.to_datetime(arg, *args, **kw)
    return _to_naive_utc(out) if naive else out


def as_datetime_index(data=None, *args, what: str = "index", error: type[Exception] = TimeInputError, naive: bool = False, required: bool = False, **kw) -> pd.DatetimeIndex:
    """Drop-in for ``pd.DatetimeIndex(x, ...)`` with the same refusals as :func:`as_datetime` (``what`` names the argument in the message; pandas' own ``name=`` is passed through)."""
    if data is not None and (isinstance(data, (str, bytes)) or not hasattr(data, "__iter__")):
        _guard_scalar(data, what, error)                                  # a number / 'now' is refused as such; any other scalar is simply not a collection (pandas would raise a raw TypeError)
        raise error(f"{what} must be a collection of times, got {data!r}")
    with explicit_order(kw):
        data = _guard_values(data, what, error, numbers_ok=kw.get("unit") is not None)
    stated = {k: kw.pop(k) for k in ("format", "dayfirst", "yearfirst") if k in kw}
    out = pd.DatetimeIndex(pd.to_datetime(list(data) if not isinstance(data, (pd.Index, pd.Series, np.ndarray)) else data, **stated), *args, **kw) if stated else pd.DatetimeIndex(data, *args, **kw)
    if required and out.hasnans:
        raise error(f"{what} holds a missing time (NaT)")
    return _to_naive_utc(out) if naive else out


def read_csv_times(source, time_columns, name: str | None = None, error: type[Exception] = TimeInputError, **kw) -> pd.DataFrame:
    """``pd.read_csv(source, parse_dates=time_columns, **kw)`` that does not read the wall clock: the time columns are read as TEXT and then converted with :func:`as_datetime`, so a 'now' / 'today' cell is refused with
    ``error`` instead of becoming today's date, and an unreadable cell raises instead of leaving a text column. A compact ``20300102`` column is read as that date (as ``parse_dates`` does). A column that is an
    ``index_col`` is converted as the index. Missing cells stay NaT."""
    cols = [time_columns] if isinstance(time_columns, str) else list(time_columns)
    dtype = kw.pop("dtype", None)
    dtype = {**dtype, **{c: str for c in cols}} if isinstance(dtype, dict) else {c: str for c in cols}
    df = pd.read_csv(source, dtype=dtype, **kw)
    for c in cols:
        label = f"{name or 'csv'}:{c}"
        if c in df.columns:
            df[c] = as_datetime(df[c], name=label, error=error)
        elif df.index.name == c:
            idx = as_datetime(pd.Series(df.index), name=label, error=error)
            df.index = pd.DatetimeIndex(idx, name=c)
        else:
            raise ValueError(f"{label}: the file has no column {c!r} (parse_dates would raise too)")
    return df


def as_datetime64(x, unit: str = "ns", name: str = "timestamp", error: type[Exception] = TimeInputError):
    """Drop-in for ``np.datetime64(x, unit)`` and ``np.asarray(x).astype('datetime64[unit]')``: a number, a boolean and 'now'-like words (scalar or inside a collection) are refused with ``error`` instead of being read as
    an offset from the epoch; a scalar gives ``np.datetime64``, a collection a ``datetime64[unit]`` ndarray. Missing entries stay NaT."""
    if isinstance(x, (str, bytes)) or not hasattr(x, "__iter__") or isinstance(x, np.ndarray) and x.ndim == 0:
        t = as_timestamp(x, name=name, error=error)
        return np.datetime64("NaT", unit) if pd.isna(t) else np.datetime64(t.to_datetime64(), unit)
    x = _guard_values(x, name, error)
    arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
    if arr.dtype.kind == "M":
        return arr.astype(f"datetime64[{unit}]")
    return as_datetime_index(arr, what=name, error=error).to_numpy().astype(f"datetime64[{unit}]")


# ------------------------------------------------------------------------------------------------------------------------------ epochs and fixed-format text (the stdlib readers, with the same refusals)
_EPOCH_UNITS = ("s", "ms", "us", "ns")


def from_epoch(x: object, unit: str, name: str = "epoch", error: type[Exception] = TimeInputError, utc: bool = False, years: tuple[int, int] = PLAUSIBLE_YEARS) -> pd.Timestamp:
    """A provider epoch (seconds, milliseconds ... since 1970-01-01 UTC) as a naive-UTC Timestamp (``utc=True``: timezone-aware UTC). The unit is a REQUIRED argument (the provider's documented one), a boolean, a
    missing or non-finite number and a non-number are refused. Replaces ``datetime.fromtimestamp`` (which reads the machine's zone when no tz is given) and ``pd.Timestamp(number)`` (nanoseconds)."""
    if unit not in _EPOCH_UNITS:
        raise error(f"{name}: the unit must be one of {_EPOCH_UNITS}, got {unit!r}")
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) or not np.isfinite(float(x)):
        raise error(f"{name}: an epoch must be a finite number of {unit}, got {x!r}")
    try:
        out = pd.Timestamp(float(x) if unit != "ns" else int(x), unit=unit, tz="UTC")
    except Exception as exc:                                         # noqa: BLE001  (OutOfBoundsDatetime, OverflowError)
        raise error(f"{name}: {x!r} {unit} is not a representable time ({exc})") from exc
    if not years[0] <= out.year <= years[1]:                          # a milliseconds value read as seconds (or the reverse) lands centuries away: refused unless the caller states a wider range
        raise error(f"{name}: {x!r} {unit} is the year {out.year}, outside the plausible range {years[0]}-{years[1]} (the wrong unit?); pass years=(lo, hi) to state a wider range")
    return out if utc else out.tz_localize(None)


def parse_formatted(text: object, fmt: str, name: str = "timestamp", error: type[Exception] = TimeInputError) -> pd.Timestamp:
    """TEXT in a fixed ``strptime`` format as a naive Timestamp (a number, a flag or text that does not match the format is refused with ``error``). Replaces ``datetime.strptime`` on stored or provider text."""
    if not isinstance(text, str):
        raise error(f"{name}: expected text in the format {fmt!r}, got {text!r}")
    try:
        return pd.Timestamp(_datetime.strptime(str(text), fmt))
    except ValueError as exc:
        raise error(f"{name}: {text!r} does not match the format {fmt!r}") from exc


def local_epoch(text: object, fmt: str, name: str = "timestamp", error: type[Exception] = TimeInputError) -> float:
    """Seconds since the epoch of fixed-format TEXT that was written in the machine's LOCAL time (``time.strftime`` without a zone): the inverse of the platform's own local-time stamps, for ages and freshness
    checks only. Not for research instants (use :func:`parse_time`)."""
    import time as _time

    if not isinstance(text, str):
        raise error(f"{name}: expected text in the format {fmt!r}, got {text!r}")
    try:
        return _time.mktime(_time.strptime(text, fmt))
    except (ValueError, OverflowError) as exc:
        raise error(f"{name}: {text!r} does not match the format {fmt!r}") from exc


def format_time(t: pd.Timestamp, fmt: str = "%Y-%m-%dT%H:%M:%S.%f") -> str:
    """``strftime`` with the year ALWAYS four digits: glibc prints ``%Y`` of year 500 as ``'500'``, which sorts after ``'2030'`` as text, so a text bound or key built with it compares as the wrong time (look-ahead)."""
    return t.strftime(fmt.replace("%Y", f"{int(t.year):04d}"))


def ns_clamped(t: pd.Timestamp) -> int:
    """Integer nanoseconds since 1970 of a parsed instant; an instant outside the 64-bit range (before 1677 or after 2262, which ``parse_time`` reads fine) saturates at the ends: a query in the far future sees
    everything stored, one in the far past sees nothing, rather than raising a raw OverflowError."""
    try:
        return int(t.value)
    except OverflowError:
        return -(2 ** 63) + 1 if t.year < 1970 else 2 ** 63 - 1


_CLOCK = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")


def parse_clock(x: object, name: str = "clock time", error: type[Exception] = TimeInputError) -> pd.Timedelta:
    """A time of day written ``'HH:MM'`` or ``'HH:MM:SS'`` (hours below 24, minutes and seconds below 60) as the offset from midnight; anything else (a number, NaT, '', a date, '25:00') is refused."""
    if not isinstance(x, str) or not (m := _CLOCK.fullmatch(x.strip())):
        raise error(f"{name} must be a time of day such as '16:30' or '16:30:15', got {x!r}")
    h, mi, sec = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    if h > 23 or mi > 59 or sec > 59:
        raise error(f"{name} {x!r} is not a valid time of day (hour 0-23, minute and second 0-59)")
    return pd.Timedelta(hours=h, minutes=mi, seconds=sec)

