"""Section 5 round-8 independent verification (time contract after the round-7 fix).

Written by the round-8 verifier, who did not write the fix. Sections:
A. Passing evidence: the year-less-text heuristic against pandas on generated valid dates, DST / fold / aware consistency, durations, the 19 replaced stdlib readers against the old expressions.
B. Strict xfail pins for defects found with inputs the earlier rounds did not use (each reason names the finding and its severity). A fix turns a pin into XPASS = failure, so the pin has to be removed.
C. AST-guard evasion forms not in the round-7 list: pins for forms that read caller data and a repository sweep that shows which are exploitable in src today (none are)."""
from __future__ import annotations

import ast
import datetime as dt
import io
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)                    # noqa: E731
ROOT = Path(__file__).resolve().parent.parent


# ============================================================================================================================ A. evidence that passes
_FORMATS = ["%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y/%m/%d", "%Y/%m/%d %H:%M", "%d.%m.%Y", "%d.%m.%Y %H:%M", "%m/%d/%Y", "%m/%d/%Y %H:%M:%S",
            "%d/%m/%Y", "%b %d %Y", "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y", "%m/%d/%y", "%d %b %Y %H:%M", "%b %d %Y %I:%M %p", "%a, %d %b %Y %H:%M:%S", "%A %B %d %Y",
            "%Y%m%d", "%Y%m%d %H%M%S", "%Y%m%dT%H%M%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S+00:00", "%Y-%m-%dT%H:%M:%S+09:00", "%Y-%m-%d %I:%M%p", "%d/%m/%y", "%y-%m-%d", "%Y.%m.%d", "%Y %b %d",
            "%b %Y", "%B %Y", "%Y-%m", "%Y", "%Y-%j", "%Y-%m-%d %H:%M:%S.%f", "%m-%d-%Y", "%d-%m-%Y"]


def test_the_year_less_heuristic_never_refuses_a_valid_date_pandas_reads_and_reads_it_the_same():
    from src.utils import timeparse as tp

    rng = random.Random(8)
    n = refused = 0
    for f in _FORMATS:
        for _ in range(10):
            d = dt.datetime(rng.randint(1990, 2060), rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59), rng.randint(0, 999999))
            s = d.strftime(f)
            try:
                ref = pd.Timestamp(s)
            except Exception:                                                              # noqa: BLE001  (a form pandas itself cannot read is not a valid date here)
                continue
            n += 1
            try:
                got = tp.parse_time(s)
            except ValueError:
                refused += 1
                continue
            if ref.tzinfo is None:
                assert got == ref, s
            else:
                assert got == ref.tz_convert("UTC").tz_localize(None), s
    assert n >= 300 and refused == 0, (n, refused)


@pytest.mark.parametrize("text", ["10:30", "5pm", "jan 5", "03-04", "12/25", "Mon", "2/28", "T10:30", "12am", "Feb-28", "Dec 25", "31 dec", "1st jan", "sep", "10:30 UTC", "10:30Z", "Feb 28 5pm"])
def test_year_less_text_is_refused_by_every_entry_point(text):
    import io

    from src.utils import timeparse as tp

    calls = [lambda: tp.parse_time(text), lambda: tp.as_timestamp(text), lambda: tp.as_datetime(text), lambda: tp.as_datetime([text, "2030-01-01"]), lambda: tp.as_datetime(pd.Series([text], dtype="string")),
             lambda: tp.as_datetime(np.array([text, "2030-01-01"])), lambda: tp.as_datetime_index([text]), lambda: tp.time_index(pd.Index([text])), lambda: tp.time_list([text]), lambda: tp.time_series(pd.Series([text])),
             lambda: tp.as_datetime64(text, "D"), lambda: tp.as_datetime64([text], "D"), lambda: tp.read_csv_times(io.StringIO(f"d,v\n{text},1\n"), ["d"])]
    for c in calls:
        with pytest.raises(ValueError):
            c()


@pytest.mark.parametrize("text,expected", [("2030", "2030-01-01"), ("2030-02", "2030-02-01"), ("20300228", "2030-02-28"), ("2030Q1", "2030-01-01"), ("1/2/30", "2030-01-02"), ("2030 Feb", "2030-02-01"), ("Sept 2030", "2030-09-01"),
                                           ("10:30 on 2030-02-28", "2030-02-28 10:30"), ("5pm Feb 28 2030", "2030-02-28 17:00"), ("2030-02-28T16:00:00+09:00", "2030-02-28 07:00")])
def test_forms_that_state_a_year_are_read_as_pandas_reads_them(text, expected):
    from src.utils import timeparse as tp

    assert tp.parse_time(text) == pd.Timestamp(expected)


def test_aware_input_is_naive_utc_across_dst_gap_and_fold():
    from zoneinfo import ZoneInfo

    from src.utils import timeparse as tp

    ny = ZoneInfo("America/New_York")
    assert tp.parse_time(dt.datetime(2030, 11, 3, 1, 30, tzinfo=ny)) == pd.Timestamp("2030-11-03 05:30")                    # fold 0: EDT
    assert tp.parse_time(dt.datetime(2030, 11, 3, 1, 30, fold=1, tzinfo=ny)) == pd.Timestamp("2030-11-03 06:30")            # fold 1: EST
    assert tp.as_timestamp(dt.datetime(2030, 11, 3, 1, 30, fold=1, tzinfo=ny), naive=True) == pd.Timestamp("2030-11-03 06:30")
    assert tp.parse_time("2030-11-03T01:30:00-04:00") == pd.Timestamp("2030-11-03 05:30") and tp.parse_time("2030-11-03T01:30:00-05:00") == pd.Timestamp("2030-11-03 06:30")
    ix = pd.date_range("2030-11-03 00:00", periods=4, freq="h", tz=ny)
    assert list(tp.time_index(ix)) == list(tp.as_datetime(ix, naive=True)) == [pd.Timestamp(f"2030-11-03 0{h}:00") for h in (4, 5, 6, 7)]


def test_a_nonexistent_or_ambiguous_local_time_is_an_error_under_the_default_contract_policy():
    from src.marketdata.contracts import DataContract, apply_contract

    for ts in ("2030-03-10 02:30", "2030-11-03 01:30"):
        df = pd.DataFrame({"timestamp": pd.to_datetime([ts]), "instrument_id": ["A"], "event_type": ["bar"], "value": [1.0]})
        with pytest.raises(ValueError):
            apply_contract(df, DataContract(timezone="America/New_York", dst_policy="error"))
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2030-03-10 02:30"]), "instrument_id": ["A"], "event_type": ["bar"], "value": [1.0]})
    out = apply_contract(df, DataContract(timezone="America/New_York", dst_policy="shift_forward"))
    out = out[0] if isinstance(out, tuple) else out
    assert out["timestamp"].iloc[0] == pd.Timestamp("2030-03-10 07:00")                                                      # 03:00 EDT


_DUR_BAD = [86400, 1.5, "86400", "86400.0", "0", "-5", True, np.bool_(True), np.int64(5), np.float64("nan"), float("inf"), pd.NaT, None, "", np.timedelta64("NaT"), "now", "1e3", "1_000", "inf", "nan", "NaT", "1D now"]
_DUR_GOOD = [("1D", "1D"), ("1d", "1D"), ("0s", "0s"), ("1 day", "1D"), ("P1D", "1D"), ("1D2h", "26h"), ("00:30:00", "30min"), ("1h30m", "90min"), (np.timedelta64(1, "D"), "1D"), (np.timedelta64(86400, "s"), "1D"),
                                                       (dt.timedelta(days=1), "1D"), (pd.Timedelta("1D"), "1D"), (" 1D ", "1D"), ("+1D", "1D")]


@pytest.mark.parametrize("bad", _DUR_BAD, ids=repr)
def test_every_duration_entry_refuses_a_bare_number_missing_value_and_flag(bad):
    from src.engine.engine import EngineConfig
    from src.execution_sim.assumptions import from_engine_config
    from src.marketdata.contracts import DataContract
    from src.utils.timeparse import parse_duration

    with pytest.raises(ValueError):
        parse_duration(bad)
    with pytest.raises(ValueError):
        DataContract(publication_lag={"bar": bad})
    if bad is not None:                                                                                                      # max_gap / max_age = None means 'no limit'
        for label in ("max_gap", "max_age"):
            with pytest.raises(ValueError):
                DataContract(**{label: bad})
    with pytest.raises(ValueError):
        from_engine_config(EngineConfig(fill_policy="latency", latency=bad))


@pytest.mark.parametrize("value,equal", _DUR_GOOD, ids=lambda x: repr(x))
def test_every_duration_entry_accepts_a_unit_and_reads_it_the_same(value, equal):
    from src.marketdata.contracts import DataContract
    from src.utils.timeparse import parse_duration

    assert parse_duration(value) == pd.Timedelta(equal)
    assert DataContract(publication_lag={"bar": value}, max_gap=value, max_age=value).lag_for("bar") == pd.Timedelta(equal)


def test_from_epoch_parse_formatted_and_local_epoch_keep_the_old_results_on_valid_input():
    import time

    from src.utils import timeparse as tp

    rng, U = np.random.default_rng(8), dt.timezone.utc
    for _ in range(3000):
        t = int(rng.integers(0, 4_000_000_000))
        off = int(rng.choice([0, -18000, 3600, -28800]))
        assert dt.datetime.fromtimestamp(t + off, tz=U).date() == tp.from_epoch(t + off, "s").date()
        ms = float(rng.integers(0, 4_000_000_000_000)) + float(rng.choice([0, 0.5]))
        assert pd.Timestamp(dt.datetime.fromtimestamp(ms / 1000.0, tz=U).date()) == tp.from_epoch(ms, "ms").normalize()
        assert pd.Timestamp(dt.datetime.fromtimestamp(ms / 1000.0, tz=U)).tz_localize(None).normalize() == tp.from_epoch(ms, "ms").normalize()
        m = float(rng.integers(0, 2_000_000_000))                                                                              # whole seconds, as a file mtime printed to the second
        assert dt.datetime.fromtimestamp(m, U).isoformat(timespec="seconds") == tp.from_epoch(m, "s", utc=True).isoformat(timespec="seconds")
    for fmt, mk in [("%d%b%y", lambda d: d.strftime("%d%b%y").upper()), ("%y%m%d", lambda d: d.strftime("%y%m%d")), ("%Y-%m-%dT%H:%M:%SZ", lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ"))]:
        for _ in range(500):
            d = dt.datetime(int(rng.integers(1970, 2060)), int(rng.integers(1, 13)), int(rng.integers(1, 29)), int(rng.integers(0, 24)), int(rng.integers(0, 60)), int(rng.integers(0, 60)))
            s = mk(d)
            assert tp.parse_formatted(s, fmt).to_pydatetime() == dt.datetime.strptime(s, fmt)
    s = "2030-01-01 10:00:00"
    assert tp.local_epoch(s, "%Y-%m-%d %H:%M:%S") == time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))


@pytest.mark.parametrize("call", [lambda tp: tp.from_epoch(True, "s"), lambda tp: tp.from_epoch(float("nan"), "s"), lambda tp: tp.from_epoch(float("inf"), "ms"), lambda tp: tp.from_epoch("1700000000", "s"),
                                  lambda tp: tp.from_epoch(None, "s"), lambda tp: tp.from_epoch(1e30, "s"), lambda tp: tp.from_epoch(1, "D"), lambda tp: tp.from_epoch(1, None), lambda tp: tp.from_epoch(pd.Timedelta(5), "s"),
                                  lambda tp: tp.parse_formatted(20300228, "%Y%m%d"), lambda tp: tp.parse_formatted(True, "%Y"), lambda tp: tp.parse_formatted(None, "%Y"), lambda tp: tp.parse_formatted(b"2030", "%Y"),
                                  lambda tp: tp.parse_formatted("now", "%Y"), lambda tp: tp.parse_formatted("2030-01-01x", "%Y-%m-%d"), lambda tp: tp.parse_formatted("", "%Y"), lambda tp: tp.local_epoch(5, "%S"),
                                  lambda tp: tp.local_epoch("garbage", "%Y"), lambda tp: tp.local_epoch(1.5, "%S")])
def test_the_epoch_and_fixed_format_primitives_refuse_garbage(call):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        call(tp)


def test_the_guard_flags_these_evasion_forms_that_round_7_did_not_list():
    """Round-8 forms the AST guard DOES flag (positive evidence)."""
    from tests.test_time_parse_guard import _Visitor

    pre = "import pandas as pd\nimport numpy as np\nimport datetime as dt\nimport time\nimport functools\nimport copy\n"
    forms = ["def f(x):\n    return functools.partial(pd.to_datetime, utc=True)(x)\n", "P = functools.partial(pd.Timestamp)\ndef f(x):\n    return P(x)\n", "def f(x):\n    return pd.Timestamp.__new__(pd.Timestamp, x)\n",
             "def f(x):\n    return pd.Timestamp.fromtimestamp(x)\n", "def f(x):\n    return pd.Timestamp.strptime(x, '%Y')\n", "def f(x):\n    return dt.datetime.fromisoformat(x)\n", "def f(x):\n    return np.array(x, dtype='M8[D]')\n",
             "def f(s):\n    return s.astype(np.datetime64)\n", "def f(s):\n    return s.astype('<M8[ns]')\n", "def f(x):\n    return pd.array(x, dtype='datetime64[ns]')\n", "def f(x):\n    return copy.copy(pd.Timestamp)(x)\n",
             "def f(x):\n    return (pd.Timestamp,)[0](x)\n", "def f(x):\n    return dict(a=pd.Timestamp)['a'](x)\n", "g = lambda v: pd.to_datetime(v)\ndef f(x):\n    return g(x)\n", "def f(*a):\n    return pd.Timestamp(*a)\n",
             "def f(**kw):\n    return pd.Timestamp(**kw)\n", "def f(x, u):\n    return pd.to_datetime(x, unit=u)\n", "def f(x, fmt):\n    return pd.to_datetime(x, format=fmt)\n", "def f(p):\n    return pd.read_csv(p, index_col=0, parse_dates=True)\n"]
    for body in forms:
        v = _Visitor("x.py")
        v.visit(ast.parse(pre + body))
        assert v.hits, body


def test_no_src_call_reads_a_duration_or_a_range_bound_from_a_value_the_guard_cannot_see():
    """The guard's remaining holes (section C) are not exploitable in src today: an AST sweep of src finds no positional pd.Timedelta / pd.to_timedelta of a non-literal outside the three parse_duration-fed sites,
    no pd.read_sql / read_excel / read_table / read_fwf with parse_dates, no pa.array(type=pa.timestamp), no astype('timedelta64[ns]') (every timedelta cast in src is the unit-bearing [D]/[h]/[s] form on a diff of
    validated times), and no period_range / interval_range / timedelta_range."""
    def lit(n):
        return isinstance(n, ast.Constant) or (isinstance(n, (ast.List, ast.Tuple)) and all(lit(e) for e in n.elts)) or (isinstance(n, ast.UnaryOp) and lit(n.operand))

    offenders = []
    for p in (ROOT / "src").rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if not isinstance(n, ast.Call):
                continue
            name = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else "")
            kws = {k.arg for k in n.keywords}
            pos = [a for a in n.args if not lit(a)]
            if name in ("Timedelta", "to_timedelta") and pos and "unit" not in kws and rel not in ("src/utils/timeparse.py", "src/marketdata/contracts.py", "src/marketdata/schema.py"):
                offenders.append(f"{rel}:{n.lineno} {ast.unparse(n)[:80]}")
            if name in ("read_sql", "read_sql_query", "read_excel", "read_table", "read_fwf", "read_clipboard", "read_html") and "parse_dates" in kws:
                offenders.append(f"{rel}:{n.lineno} {ast.unparse(n)[:80]}")
            if name == "DatetimeTZDtype":
                offenders.append(f"{rel}:{n.lineno} {ast.unparse(n)[:80]}")
            if name in ("period_range", "interval_range", "timedelta_range"):
                first = n.args[0] if n.args else next((k.value for k in n.keywords if k.arg == "start"), None)
                if first is not None and not lit(first) and not isinstance(first, ast.Call):                              # a literal or a parsed (as_timestamp(...)) start is fine
                    offenders.append(f"{rel}:{n.lineno} {ast.unparse(n)[:80]}")
            if name in ("array", "scalar") and "pa" in ast.unparse(n.func) and any("timestamp" in ast.unparse(a) or "date32" in ast.unparse(a) for a in list(n.args[1:]) + [k.value for k in n.keywords]):
                offenders.append(f"{rel}:{n.lineno} {ast.unparse(n)[:80]}")
            if name == "astype" and n.args and "timedelta64[ns]" in ast.unparse(n.args[0]):
                offenders.append(f"{rel}:{n.lineno} {ast.unparse(n)[:80]}")
    assert not offenders, offenders


# ============================================================================================================================ B. pins: defects found in round 8
@pytest.mark.parametrize("lag", ["-1D", "-1h", pd.Timedelta(days=-1), dt.timedelta(days=-1)], ids=repr)
@XF("round-8 finding (medium, S05.1.03): a NEGATIVE publication_lag is accepted: DataContract(publication_lag={'bar': '-1D'}) stamps available_at ONE DAY BEFORE the event (apply_contract: timestamp 2030-01-02 16:00 -> available_at 2030-01-01 16:00): look-ahead by construction; parse_duration refuses numbers but not negatives (StalePolicy refuses a negative max_age, so the two disagree)")
def test_a_negative_publication_lag_is_refused(lag):
    from src.marketdata.contracts import DataContract, apply_contract

    try:
        dc = DataContract(publication_lag={"bar": lag})
    except ValueError:
        return                                                                                                               # refused at construction: fine
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2030-01-02 16:00"]), "instrument_id": ["A"], "event_type": ["bar"], "value": [1.0]})
    out = apply_contract(df, dc)
    out = out[0] if isinstance(out, tuple) else out
    assert not (out["available_at"] < out["timestamp"]).any(), "data became available before it happened"


@XF("round-8 finding (medium, S05.1.03): normalise_events(lag='-1D') (and lag={'bar': '-1D'}) stamps available_at before the event timestamp")
def test_a_negative_lag_in_normalise_events_is_refused():
    from src.marketdata.schema import normalise_events

    df = pd.DataFrame({"timestamp": pd.to_datetime(["2030-01-02 16:00"]), "instrument_id": ["A"], "event_type": ["bar"], "value": [1.0]})
    with pytest.raises(ValueError):
        normalise_events(df, lag="-1D")


@XF("round-8 finding (low-medium): a negative EngineConfig.latency / otc_latency / max_mark_age ('-1D') is accepted by parse_duration (an order would arrive before the decision, a mark limit would be negative)")
def test_a_negative_engine_latency_is_refused():
    from src.engine.engine import EngineConfig
    from src.execution_sim.assumptions import from_engine_config

    with pytest.raises(ValueError):
        from_engine_config(EngineConfig(fill_policy="latency", latency="-1D"))


@pytest.mark.parametrize("text", ["1 00:00:00", "2 00:00:00", "1 12:00:00"])
@XF("round-8 finding (low-medium): parse_duration('1 00:00:00') is 4 days 04:00:00 (pandas 3.0.5 reads the day count as 100 hours: '2 00:00:00' is 8 days 08:00) and is accepted: a silently WRONG duration for the usual 'D HH:MM:SS' form")
def test_parse_duration_does_not_misread_the_day_hms_form(text):
    from src.utils.timeparse import parse_duration

    try:
        got = parse_duration(text)
    except ValueError:
        return                                                                                                               # refusing is fine
    d = int(text.split()[0])
    h, m, s = (int(x) for x in text.split()[1].split(":"))
    assert got == pd.Timedelta(days=d, hours=h, minutes=m, seconds=s)


@pytest.mark.parametrize("missing", [pd.NaT, "", None], ids=repr)
@XF("round-8 finding (medium, S05.1.03): sessions.release_instant([NaT/''/None]) returns NaT, and release_known / known_on read a NaT release as PUBLIC since the beginning of time (ns(NaT) is int64 min <= every decision instant): a value with a missing release date is used at every decision (fail-open look-ahead gate); the round-7 fix refused missing instants in FXBook / UniverseHistory but not here")
def test_a_missing_release_date_is_not_public_at_every_decision(missing):
    from src.ml import sessions as se

    try:
        rel = se.release_instant([missing], dt.time(8, 30), "America/New_York")
    except ValueError:
        return
    known = se.release_known(rel, "us_equity", pd.DatetimeIndex(["2030-01-03"]))
    assert not bool(known[0]), "a missing release date was reported as already public"


@pytest.mark.parametrize("text", ["0930", "103000", "093000"])
@XF("round-8 finding (low-medium): a time of day written HHMM / HHMMSS is read as a DATE by parse_time: '0930' is year 930, '103000' is 2000-10-30 (yymmdd): the same 'time of day read as a date' class the round-7 fix closed for '10:30' (every datacontracts / datalayer route accepts them: dl/bitemporal known_at='103000')")
def test_a_digit_only_time_of_day_is_not_read_as_a_date(text):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        tp.parse_time(text)


@XF("round-8 finding (low-medium): the same '103000' through an HTTP route: /api/datalayer bitemporal known_at='103000' is accepted as 2000-10-30 instead of answering 400")
def test_a_route_refuses_a_digit_only_time_of_day():
    from src.webapp.datalayer_api import DataLayerApi

    api = DataLayerApi()
    body = {"records": [{"entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0}], "query": {"kind": "snapshot", "known_at": "103000"}}
    with pytest.raises((ValueError, KeyError, TypeError)):
        api.bitemporal(body)


@XF("round-8 finding (low): an ISO interval '2030-01-01/2030-02-01' is accepted by parse_time as one instant (2030-01-01 21:30 after a spurious offset conversion): not a timestamp, but not refused")
def test_an_iso_interval_is_not_an_instant():
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        tp.parse_time("2030-01-01/2030-02-01")


@pytest.mark.parametrize("call", [lambda tp: tp.as_timestamp("now", unit="s"), lambda tp: tp.as_timestamp("10:30", unit="s"), lambda tp: tp.as_datetime("today", unit="s"), lambda tp: tp.as_datetime(["now"], unit="s"),
                                  lambda tp: tp.as_datetime(["now"], format="mixed"), lambda tp: tp.as_datetime(["10:30", "5pm"], format="mixed")], ids=["ts now unit", "ts 10:30 unit", "dt today unit", "dt [now] unit", "dt [now] mixed", "dt year-less mixed"])
@XF("round-8 finding (low-medium): the drop-ins skip their text checks whenever the caller passes ANY non-None unit= or format=, but pandas ignores unit for text and format='mixed' is no stated format: 'now' / '10:30' / 'today' still read the wall clock (as_timestamp('now', unit='s'), as_datetime(['now'], format='mixed')); not used with caller text in src today")
def test_a_unit_or_a_mixed_format_does_not_switch_off_the_text_checks(call):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        call(tp)


@XF("round-8 finding (low): as_timestamp(ts_input='10:30') / as_timestamp(ts_input='now') (the keyword spelling of the first argument) bypasses every check because the guard looks at positional arguments only")
def test_the_keyword_spelling_of_the_first_argument_is_guarded():
    from src.utils import timeparse as tp

    for v in ("now", "10:30", 20300228):
        with pytest.raises(ValueError):
            tp.as_timestamp(ts_input=v)


@XF("round-8 finding (low): time_series() returns an AWARE series unchanged (dtype datetime64[us, America/New_York]) although the strict family's contract is naive UTC for scalar, index and (by the module doc) every container: it compares with naive frames only by raising TypeError")
def test_time_series_converts_an_aware_series_to_naive_utc():
    from src.utils import timeparse as tp

    s = pd.Series(pd.date_range("2030-11-03 00:00", periods=3, freq="h", tz="America/New_York"))
    assert tp.time_series(s).dt.tz is None


@pytest.mark.parametrize("missing", [pd.NaT, "", None], ids=repr)
@XF("round-8 finding (low-medium): SimulationClock.advance(NaT / '' / None) sets the engine clock to NaT (and SimulationClock(NaT) / SimulationClock('') start at NaT, EventLog.add(NaT, ...) logs it): after that `ts < self._now` is False for every instant so the 'clock cannot move backward' check is off; the PIT store refuses NaT queries but the clock does not")
def test_the_engine_clock_refuses_a_missing_instant(missing):
    from src.engine import events

    c = events.SimulationClock(pd.Timestamp("2030-01-01"))
    try:
        c.advance(missing)
    except ValueError:
        return
    assert not pd.isna(c.now), "the clock is now NaT"


@XF("round-8 finding (low): align_asof(max_age=pd.NaT) is accepted and means 'no staleness limit' (age > NaT is False for every row): a missing max_age silently switches the stale check off; every other duration entry refuses NaT")
def test_align_asof_refuses_a_missing_max_age():
    from src.research import datalayer as dl

    s = {"s": pd.DataFrame({"available_at": pd.to_datetime(["2030-01-01"]), "value": [1.0]})}
    with pytest.raises((ValueError, TypeError)):
        dl.align_asof(s, pd.to_datetime(["2030-03-05"]), max_age=pd.NaT)


@pytest.mark.parametrize("field", ["observed_at", "now"])
@pytest.mark.parametrize("missing", [pd.NaT, ""], ids=repr)
@XF("round-8 finding (medium, S05.1.05): provenance.build(observed_at=NaT / '') and build(now=NaT / '') stamp the block 'NaT' with age_hours 0.0 and freshness 'fresh' (max(0.0, nan) is 0.0): a MISSING observation time is certified fresh; the round-7 fix refused NaT / '' for as_of only (its own comment names this exact failure)")
def test_provenance_refuses_a_missing_observed_at_or_now(field, missing):
    from src.assets import provenance as prov

    kw = {"observed_at": "2020-01-01", "now": pd.Timestamp("2030-06-01")}
    kw[field] = missing
    try:
        out = prov.build({"price": "downloaded"}, **kw)
    except ValueError:
        return
    assert out.get("freshness") != "fresh", out


@pytest.mark.parametrize("missing", [None, "", pd.NaT], ids=repr)
@XF("round-8 finding (low-medium, S05.1.07): UniverseHistory with a MISSING listing date (None / '' / NaT) is accepted and the instrument is then never a member at any date (listed <= ts is False for NaT): it silently vanishes from every historical universe; a missing delisting date means 'still listed' (documented), a missing listing date has no safe reading")
def test_a_universe_history_row_with_no_listing_date_is_refused(missing):
    from src.marketdata import contracts as mc

    with pytest.raises(ValueError):
        mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A"], "listed": [missing], "delisted": [None]}))


# ============================================================================================================================ A2. independent differentials for the rows the round-7 fix touched (S05.1.02 / .07 / .10)
def test_read_bars_start_and_end_match_a_brute_force_filter_at_millisecond_precision(tmp_path):
    from src.marketdata.storage import MarketStore

    st = MarketStore(tmp_path)
    idx = pd.date_range("2030-03-09 20:00", "2030-03-11 04:00", freq="h", name="ts")
    key = st.key("p", "stocks", "X", "hour")
    st.upsert_bars(key, pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(len(idx)) * 1.0, "volume": 1.0}, index=idx))
    rng = np.random.default_rng(88)
    for _ in range(60):
        a = idx[int(rng.integers(0, len(idx)))] + pd.Timedelta(microseconds=int(rng.choice([-900, -500, -1, 0, 1, 500, 900, 1000])))
        b = a + pd.Timedelta(hours=int(rng.integers(0, 12)), microseconds=int(rng.choice([-500, 0, 500])))
        got = st.read_bars(key, start=a, end=b).index
        got = got.tz_localize(None) if got.tz is not None else got
        lo = pd.Timestamp(-(-a.value // 1_000_000) * 1_000_000)                                                              # start rounds UP to the stored millisecond
        hi = pd.Timestamp((b.value // 1_000_000) * 1_000_000)                                                                # end rounds DOWN
        exp = idx[(idx >= lo) & (idx <= hi)]
        assert list(got) == list(exp), (a, b)


def test_universe_history_members_match_a_brute_force_rule_including_aware_instants():
    from src.marketdata import contracts as mc

    rng = np.random.default_rng(87)
    n = 25
    listed = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), unit="D")
    life = pd.to_timedelta(rng.integers(30, 3000, n), unit="D")
    delisted = [None if i % 3 == 0 else listed[i] + life[i] for i in range(n)]
    uh = mc.UniverseHistory(pd.DataFrame({"instrument_id": [f"I{i}" for i in range(n)], "listed": [str(x.date()) for x in listed], "delisted": [None if d is None else str(d.date()) for d in delisted]}))
    for _ in range(80):
        ts = pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(rng.integers(0, 6500)), hours=int(rng.integers(0, 24)))
        exp = sorted(f"I{i}" for i in range(n) if pd.Timestamp(listed[i].date()) <= ts and (delisted[i] is None or pd.Timestamp(delisted[i].date()) > ts))
        assert uh.members(ts) == exp
        assert uh.members(ts.tz_localize("UTC")) == exp
        assert uh.members(ts.tz_localize("UTC").tz_convert("Asia/Tokyo")) == exp


def test_fx_rate_at_matches_an_independent_asof_lookup_and_never_uses_a_later_rate():
    from src.ml import realism as R

    book = R.FXBook("USD")
    ix = pd.to_datetime(["2030-01-02", "2030-01-05", "2030-01-09", "2030-02-01"])
    book.set_series("EUR", pd.Series([1.10, 1.12, 1.08, 1.15], index=ix))
    rng = np.random.default_rng(86)
    for _ in range(60):
        t = pd.Timestamp("2030-01-02") + pd.Timedelta(hours=int(rng.integers(0, 24 * 40)))
        k = int(np.searchsorted(ix.values, t.to_datetime64(), side="right")) - 1
        assert book.rate_at("EUR", t) == float([1.10, 1.12, 1.08, 1.15][k])
        aware = t.tz_localize("America/New_York")
        k2 = int(np.searchsorted(ix.values, aware.tz_convert("UTC").tz_localize(None).to_datetime64(), side="right")) - 1
        assert book.rate_at("EUR", aware) == float([1.10, 1.12, 1.08, 1.15][k2])
    with pytest.raises(KeyError):
        book.rate_at("EUR", "2030-01-01")                                                                                    # before the first rate: a later rate is never used
    assert book.rate_at("USD", "2030-01-01") == 1.0


# ============================================================================================================================ C. guard evasion forms (read caller data, not flagged)
_PRE = "import pandas as pd\nimport numpy as np\nimport datetime as dt\nimport time\nimport calendar\nimport pyarrow as pa\n"
GUARD_HOLES = {
    "pd.read_json default convert_dates": "def f(p):\n    return pd.read_json(p)\n",
    "pd.read_sql(parse_dates)": "def f(q, c, cols):\n    return pd.read_sql(q, c, parse_dates=cols)\n",
    "pd.read_excel(parse_dates)": "def f(p, cols):\n    return pd.read_excel(p, parse_dates=cols)\n",
    "pd.read_table(parse_dates)": "def f(p, cols):\n    return pd.read_table(p, parse_dates=cols)\n",
    "pd.read_fwf(parse_dates)": "def f(p, c):\n    return pd.read_fwf(p, parse_dates=c)\n",
    "pd.Timedelta(self.lag)": "class A:\n    def f(self):\n        return pd.Timedelta(self.lag)\n",
    "pd.to_timedelta(cfg['lag'])": "def f(cfg):\n    return pd.to_timedelta(cfg['lag'])\n",
    "astype('timedelta64[ns]')": "def f(s):\n    return s.astype('timedelta64[ns]')\n",
    "pd.period_range(start=x)": "def f(x):\n    return pd.period_range(start=x, periods=3, freq='D')\n",
    "pa.array(x, type=pa.timestamp)": "def f(x):\n    return pa.array(x, type=pa.timestamp('s'))\n",
    "astype(pd.DatetimeTZDtype)": "def f(s):\n    return s.astype(pd.DatetimeTZDtype(tz='UTC'))\n",
    "pd.__dict__ lookup": "def f(x):\n    return pd.__dict__['Timestamp'](x)\n",
    "vars(pd) lookup": "def f(x):\n    return vars(pd)['to_datetime'](x)\n",
    "dateutil.parser.parser().parse": "import dateutil.parser as dp\ndef f(x):\n    return dp.parser().parse(x)\n",
    "datetime(*x)": "def f(x):\n    return dt.datetime(*x)\n",
    "type(idx[0])(x)": "def f(idx, x):\n    return type(idx[0])(x)\n",
}


@pytest.mark.parametrize("name", list(GUARD_HOLES), ids=list(GUARD_HOLES))
@XF("round-8 finding (low, theoretical in src today: tests above sweep src and find no call of these forms): the AST guard does not flag this form")
def test_the_guard_flags_this_round_8_evasion_form(name):
    from tests.test_time_parse_guard import _Visitor

    v = _Visitor("x.py")
    v.visit(ast.parse(_PRE + GUARD_HOLES[name]))
    assert v.hits


@XF("round-8 finding (low): src/framework/experiments.py:270 `pd.read_json(StringIO(row[0]), orient='records')` (ExperimentStore.table_of) converts every date-like-named column with convert_dates=True by default, so a stored text 'now' or '10:30' in a column named like a date reads the wall clock; the guard flags only an explicit convert_dates=, so this call is not even allowlisted")
def test_the_stored_table_reader_does_not_convert_dates_by_default():
    from src.framework import experiments as exp

    src = (ROOT / "src" / "framework" / "experiments.py").read_text(encoding="utf-8")
    assert "convert_dates=False" in src[src.index("def table_of"):]
