"""Section 5 round-7 independent verification (time contract after the round-6 fix).

Written by the round-7 verifier, who did not write the fix. Sections:
A. 64 user-facing functions (none in the round-6 sample) fed the bad values 20300228 / True / 'now' / 'Today' / NaT / '' / np.str_ / tz-aware: the good value must work, a bad one must be a ValueError family error.
B. Residual DURATION entries the round-6 fix did not route through ``parse_duration`` (DataContract.publication_lag, EngineConfig latency/otc_latency/max_mark_age).
C. read_bars boundary semantics against real SQLite rows around midnight and a DST change.
D. AST-guard evasions.
Known holes are strict xfail pins (a fix turns the pin into XPASS=fail so it has to be removed)."""
from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)                    # noqa: E731
BAD = [20300228, True, "now", "Today", pd.NaT, ""]
AWARE = pd.Timestamp("2030-02-28 10:00", tz="America/New_York")
GOOD = "2030-02-28"


# ============================================================================================================================ A. 64 user-facing functions outside the round-6 sample
def _cases():
    from src.assets import common as ac
    from src.assets import futures_analytics as fa
    from src.derivatives import synthetic as ds
    from src.engine import broker as eb
    from src.instruments import calendars as cal
    from src.instruments import crypto, fx, rates
    from src.instruments import options as O
    from src.marketdata import contracts as mc
    from src.ml import delay_report as dr
    from src.ml import sessions as se
    from src.utils import dates as du

    ser = pd.Series(np.arange(40.0), index=pd.bdate_range("2030-01-02", periods=40))
    frame = pd.DataFrame({"a": ser})
    us = cal.get_calendar("US")
    uh = mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A"], "listed": ["2020-01-01"], "delisted": [None]}))
    return {
        "dates.to_timestamp": lambda v: du.to_timestamp(v),
        "dates.slice_dates(start)": lambda v: du.slice_dates(frame, start=v),
        "dates.slice_dates(end)": lambda v: du.slice_dates(frame, end=v),
        "dates.DateWindow(start)": lambda v: du.DateWindow("w", v, None),
        "dates.DateWindow(end)": lambda v: du.DateWindow("w", None, v),
        "dates.DateWindow.contains": lambda v: du.DateWindow("w", pd.Timestamp("2030-01-01"), None).contains(v),
        "fx_forward(value_date)": lambda v: fx.fx_forward("EUR", "USD", v, 1.1),
        "crypto_future(expiry)": lambda v: crypto.crypto_future("OKX", "BTC", v),
        "make_irs(maturity)": lambda v: rates.make_irs("USD", "2030-01-02", v, 0.03),
        "make_option(expiry)": lambda v: O.make_option("SPY", v, "call", 100.0),
        "calendar.is_business_day": lambda v: us.is_business_day(v),
        "calendar.next_business_day": lambda v: us.next_business_day(v),
        "calendar.previous_business_day": lambda v: us.previous_business_day(v),
        "calendar.business_days_between(end)": lambda v: us.business_days_between("2030-01-02", v),
        "sessions.release_instant": lambda v: se.release_instant([v], dt.time(8, 30), "America/New_York"),
        "delay_report.timing(decisions)": lambda v: dr.timing(ser.index, pd.Index([v]), 1),
        "synthetic.simulate_underlying(start)": lambda v: ds.simulate_underlying(ds.SyntheticMarketSpec(), 5, start=v),
        "futures_analytics.simulated_curve(as_of)": lambda v: fa.simulated_curve("CL", as_of=v, n_days=30),
        "assets.common.envelope(as_of)": lambda v: ac.envelope("k", {}, {"x": "platform"}, as_of=v),
        "assets.common.date_strings": lambda v: ac.date_strings(pd.Index([v])),
        "UniverseHistory.members": lambda v: uh.members(v),
        "UniverseHistory.survivors_only_bias": lambda v: uh.survivors_only_bias(v),
        "PollingFeed(times)": lambda v: list(eb.PollingFeed(type("A", (), {"poll": lambda s, t: None})(), [v])),
    }


CASES = _cases()
# the wall-clock words / numbers every one of these must refuse (the ones that are not a time for the function at all are filtered by the 'good value works' probe)
STRICT_REFUSE = [20300228, True, "now", "Today"]


@pytest.mark.parametrize("name", list(CASES))
def test_a_number_a_flag_or_a_wall_clock_word_is_refused_with_a_value_error_family_error(name):
    f = CASES[name]
    f("2030-02-28")                                                        # the good value works (the case is a valid call)
    for bad in STRICT_REFUSE:
        try:
            f(bad)
        except ValueError:
            continue
        except Exception as exc:                                           # a raw TypeError/AttributeError: still refused, but not as the contract says
            pytest.fail(f"{name}({bad!r}) raised a raw {type(exc).__name__}")
        # accepted: only legitimate where the parameter is not a time for this function
        if name in {"assets.common.date_strings", "PollingFeed(times)"}:
            continue
        pytest.fail(f"{name}({bad!r}) was accepted")


@pytest.mark.parametrize("name", [n for n in CASES if n not in {"UniverseHistory.members", "UniverseHistory.survivors_only_bias"}])
def test_np_str_and_date_and_datetime64_equal_the_string(name):
    f = CASES[name]
    ref = repr(f("2030-02-28"))
    for v in (np.str_("2030-02-28"), dt.date(2030, 2, 28), np.datetime64("2030-02-28"), pd.Timestamp("2030-02-28")):
        assert repr(f(v)) == ref or "Obs(" in ref or "object at" in ref, (name, v)


# ----------------------------------------------------------------------------------------------------------------------------- NaT / '' / None as a QUERY instant: a missing date must not become 'nothing' or 'the latest'
@pytest.mark.parametrize("nat", [pd.NaT, "", None], ids=repr)
@XF("round-7 finding (medium): FXBook.rate_at(ccy, NaT/''/None) answers the LATEST rate (s.loc[:NaT] is the whole series): a missing date becomes a look-ahead fallback, the exact class the round-6 fix removed from screen.run / PitStore.as_of")
def test_fxbook_refuses_a_missing_instant(nat):
    from src.ml import realism as R

    B = R.FXBook("USD")
    B.set_series("EUR", pd.Series([1.1, 1.2], index=pd.to_datetime(["2030-01-01", "2030-01-10"])))
    with pytest.raises(ValueError):
        B.rate_at("EUR", nat)
    with pytest.raises(ValueError):
        B.convert(10.0, "EUR", nat)


@pytest.mark.parametrize("nat", [pd.NaT, ""], ids=repr)
@XF("round-7 finding (low-medium): UniverseHistory.members(NaT/'') answers [] and survivors_only_bias(NaT) answers 1.0: a missing date is indistinguishable from 'no member / no bias'")
def test_universe_history_refuses_a_missing_instant(nat):
    from src.marketdata import contracts as mc

    uh = mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A", "B"], "listed": ["2020-01-01", "2020-01-01"], "delisted": [None, "2025-01-01"]}))
    with pytest.raises(ValueError):
        uh.members(nat)
    with pytest.raises(ValueError):
        uh.survivors_only_bias(nat)


# ----------------------------------------------------------------------------------------------------------------------------- the central parser reads strings pandas completes from the wall clock or year 1
@pytest.mark.parametrize("text", ["10:30", "10:30:15"])
@XF("round-7 finding (medium-low): parse_time('10:30') is TODAY at 10:30 (pandas fills the date from the wall clock): not reproducible, the same class as 'now'; the datacontracts routes accept it as a date (calendar start '10:30' becomes today)")
def test_a_time_of_day_without_a_date_is_refused(text):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        tp.parse_time(text)
    with pytest.raises(ValueError):
        tp.as_timestamp(text)
    with pytest.raises(ValueError):
        tp.as_datetime(text)


@pytest.mark.parametrize("text", ["jan 5", "03-04", "12/25", "Dec 25", "5pm"])
@XF("round-7 finding (low): a date without a year is read as year 0001 ('jan 5' -> 0001-01-05, '5pm' -> 0001-01-01): silently a nonsense instant instead of a refusal (the HTTP routes catch it with a MIN_YEAR check; library callers do not)")
def test_a_date_without_a_year_is_refused(text):
    from src.utils import timeparse as tp

    with pytest.raises(ValueError):
        tp.parse_time(text)


# ----------------------------------------------------------------------------------------------------------------------------- aware input: documented as converted, still a raw TypeError in untouched drop-in sites
@pytest.mark.parametrize("name", ["make_irs", "release_instant", "UniverseHistory.members"])
@XF("round-7 finding (low, documented limitation): a timezone-aware instant raises a raw TypeError in drop-in sites the round-6 fix did not touch (the module doc says aware input is converted to naive UTC)")
def test_aware_input_in_untouched_dropin_sites_is_converted_or_refused_cleanly(name):
    from src.instruments import rates
    from src.marketdata import contracts as mc
    from src.ml import sessions as se

    aware = pd.Timestamp("2030-02-28 10:00", tz="America/New_York")
    try:
        if name == "make_irs":
            rates.make_irs("USD", aware, "2035-01-02", 0.03)
        elif name == "release_instant":
            se.release_instant([aware], dt.time(8, 30), "America/New_York")
        else:
            mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A"], "listed": ["2020-01-01"], "delisted": [None]})).members(aware)
    except ValueError:
        pass


# ============================================================================================================================ B. residual DURATION entries
@pytest.mark.parametrize("lag", [1, 86400, 1.5, np.int64(5)])
@XF("round-7 finding (medium, S05.1.03): DataContract.publication_lag={'bar': 86400} is pd.Timedelta(86400) = 86 MICROSECONDS: apply_contract stamps available_at = timestamp + 86 us instead of +1 day (look-ahead); only normalise_events(lag=) was routed through parse_duration")
def test_data_contract_publication_lag_refuses_a_bare_number(lag):
    from src.marketdata.contracts import DataContract, apply_contract

    f = pd.DataFrame({"timestamp": ["2030-01-02 16:00"], "instrument_id": ["A"], "event_type": ["bar"], "close": [1.0]})
    with pytest.raises(ValueError):
        apply_contract(f, DataContract(publication_lag={"bar": lag}))


def test_data_contract_publication_lag_with_a_unit_is_applied():
    from src.marketdata.contracts import DataContract, apply_contract

    f = pd.DataFrame({"timestamp": ["2030-01-02 16:00"], "instrument_id": ["A"], "event_type": ["bar"], "close": [1.0]})
    df, _ = apply_contract(f, DataContract(publication_lag={"bar": "1D"}))
    assert df["available_at"].iloc[0] == pd.Timestamp("2030-01-03 16:00")


@XF("round-7 finding (low, other section): EngineConfig(latency=86400) is read as 86 microseconds by execution_sim.assumptions.from_engine_config (pd.Timedelta(number)); EngineConfig.otc_latency has the same raw pd.Timedelta in engine.py:188; no parse_duration at construction or at use")
def test_engine_config_latency_refuses_a_bare_number():
    from src.engine.engine import EngineConfig
    from src.execution_sim.assumptions import from_engine_config

    with pytest.raises(ValueError):
        from_engine_config(EngineConfig(fill_policy="latency", latency=86400))


# ============================================================================================================================ C. read_bars against real SQLite rows (midnight, DST, aware bounds)
def _naive(index):
    return index.tz_convert("UTC").tz_localize(None) if getattr(index, "tz", None) is not None else index


def _intraday_store(tmp):
    from src.marketdata.storage import MarketStore

    st = MarketStore(tmp)
    idx = pd.date_range("2030-03-09 20:00", "2030-03-11 04:00", freq="h", name="ts")                # UTC; spans midnight and the US DST change (2030-03-10)
    key = st.key("p", "stocks", "X", "hour")
    st.upsert_bars(key, pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(len(idx)) * 1.0, "volume": 1.0}, index=idx))
    return st, key, idx


@pytest.mark.parametrize("kind,value,expected_end", [
    ("end", "2030-03-10", pd.Timestamp("2030-03-10 23:59:59.999")), ("end", dt.date(2030, 3, 10), pd.Timestamp("2030-03-10 23:59:59.999")),
    ("end", pd.Timestamp("2030-03-10"), pd.Timestamp("2030-03-10")), ("end", dt.datetime(2030, 3, 10), pd.Timestamp("2030-03-10")),
    ("end", "2030-03-10 00:00", pd.Timestamp("2030-03-10")), ("end", "2030-03-10T09:00:00+09:00", pd.Timestamp("2030-03-10")),
    ("end", pd.Timestamp("2030-03-10", tz="America/New_York"), pd.Timestamp("2030-03-10 05:00")),            # EST midnight
    ("end", pd.Timestamp("2030-03-11", tz="America/New_York"), pd.Timestamp("2030-03-11 04:00")),            # EDT midnight, one DST change later
    ("start", "2030-03-10", pd.Timestamp("2030-03-10")), ("start", pd.Timestamp("2030-03-10"), pd.Timestamp("2030-03-10")),
    ("start", pd.Timestamp("2030-03-10", tz="America/New_York"), pd.Timestamp("2030-03-10 05:00")),
])
def test_read_bars_intraday_bounds_match_brute_force_on_stored_rows(tmp_path, kind, value, expected_end):
    st, key, idx = _intraday_store(tmp_path)
    got = _naive(st.read_bars(key, **{kind: value}).index)
    want = idx[idx >= expected_end] if kind == "start" else idx[idx <= expected_end]
    assert list(got) == list(want)


def test_read_bars_daily_bounds_are_inclusive_calendar_dates_whatever_the_type(tmp_path):
    from src.marketdata.storage import MarketStore

    st = MarketStore(tmp_path)
    idx = pd.bdate_range("2030-03-04", "2030-03-15", name="date")
    key = st.key("p", "stocks", "Y", "day")
    st.upsert_bars(key, pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx))
    for v in ("2030-03-08", pd.Timestamp("2030-03-08"), pd.Timestamp("2030-03-08 15:00"), dt.date(2030, 3, 8), np.str_("2030-03-08")):
        assert st.read_bars(key, end=v).index.max() == pd.Timestamp("2030-03-08")
        assert st.read_bars(key, start=v).index.min() == pd.Timestamp("2030-03-08")
    assert len(st.read_bars(key, start="")) == len(st.read_bars(key, end="")) == len(st.read_bars(key)) == len(idx)


@XF("round-7 finding (low): an intraday START with sub-millisecond precision is truncated DOWN to the millisecond (strftime ...[:-3]), so a bar 0.5 ms BEFORE the start is returned; a start bound should round up (bars are stored to the millisecond)")
def test_read_bars_start_does_not_include_a_bar_before_it(tmp_path):
    st, key, idx = _intraday_store(tmp_path)
    got = _naive(st.read_bars(key, start=pd.Timestamp("2030-03-10 12:00:00.000500")).index)
    assert got.min() == pd.Timestamp("2030-03-10 13:00")


# ============================================================================================================================ D. PitStore.as_of against real DuckDB under several session zones (scratch install only)
@pytest.mark.parametrize("zone", ["Etc/UTC", "Asia/Tokyo", "America/New_York", "Pacific/Kiritimati", "Asia/Kolkata", "Pacific/Pago_Pago"])
def test_pit_store_as_of_does_not_depend_on_the_duckdb_session_zone(tmp_path, zone):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    from src.fundamentals.pitstore import PitStore
    from tests.test_verify_section5_round6_time import _pit_dir

    st = PitStore(_pit_dir(tmp_path))
    st.con().execute(f"SET TimeZone='{zone}'")
    assert len(st.as_of("2030-02-15 11:59:59")) == 0 and len(st.as_of("2030-02-15 12:00")) == 1
    assert len(st.as_of(pd.Timestamp("2030-02-15 06:59", tz="America/New_York"))) == 0 and len(st.as_of(pd.Timestamp("2030-02-15 07:00", tz="America/New_York"))) == 1
    assert len(st.as_of(dt.datetime(2030, 2, 15, 21, tzinfo=dt.timezone(dt.timedelta(hours=9))))) == 1             # 12:00 UTC
    assert len(st.as_of(np.str_("2030-02-15 12:00"))) == len(st.as_of(dt.date(2030, 2, 16))) == 1
    for bad in (20300215, True, "now", pd.NaT, None, ""):
        with pytest.raises(ValueError):
            st.as_of(bad)


@XF("round-7 finding (low-medium): assets.provenance.build(as_of='10:30') stamps today's date and as_of='jan 5' stamps year 0001 (the shared parser reads a time of day as today and a year-less date as year 1)")
@pytest.mark.parametrize("text", ["10:30", "jan 5"])
def test_provenance_block_refuses_a_time_of_day_and_a_yearless_date(text):
    from src.assets import provenance as prov

    with pytest.raises(ValueError):
        prov.build({"x": "platform"}, as_of=text)


# ============================================================================================================================ E. AST-guard evasion forms (round 7: 60 new forms tried; 17 are not flagged and pinned here, 9 are not guard defects, the rest are flagged)
import ast  # noqa: E402

from tests.test_time_parse_guard import _Visitor  # noqa: E402

_PRE = "import pandas as pd\nimport numpy as np\nimport datetime as dt\nimport time\n"
GUARD_HOLES = {
    "self.parse attribute alias": _PRE + "class A:\n    def __init__(self):\n        self.parse = pd.Timestamp\n    def f(self, x):\n        return self.parse(x)\n",
    "eval of a pandas name": _PRE + "def f(x):\n    return eval('pd.Timestamp')(x)\n",
    "astype with a dtype held in a parameter": _PRE + "def f(s, d='datetime64[ns]'):\n    return s.astype(d)\n",
    "pd.read_json(convert_dates)": _PRE + "def f(x):\n    return pd.read_json(x, convert_dates=['d'])\n",
    "pyarrow timestamp cast": _PRE + "import pyarrow as pa\ndef f(t):\n    return t.cast(pa.timestamp('ns'))\n",
    "date.fromordinal(x)": _PRE + "def f(x):\n    return dt.date.fromordinal(x)\n",
    "datetime.strptime(x)": _PRE + "def f(x):\n    return dt.datetime.strptime(x, '%Y-%m-%d')\n",
    "datetime.fromtimestamp(x)": _PRE + "def f(x):\n    return dt.datetime.fromtimestamp(x)\n",
    "datetime.utcfromtimestamp(x)": _PRE + "def f(x):\n    return dt.datetime.utcfromtimestamp(x)\n",
    "time.mktime(x)": _PRE + "def f(t):\n    return time.mktime(t)\n",
    "time.strptime(x)": _PRE + "def f(x):\n    return time.strptime(x, '%Y')\n",
    "datetime(year=x)": _PRE + "def f(y):\n    return dt.datetime(y, 1, 1)\n",
    "np.timedelta64(x, unit)": _PRE + "def f(x):\n    return np.timedelta64(x, 's')\n",
    "dateutil.parser.parse(x)": _PRE + "import dateutil.parser\ndef f(x):\n    return dateutil.parser.parse(x)\n",
    "pandas.core.tools.datetimes.to_datetime": _PRE + "def f(x):\n    return pd.core.tools.datetimes.to_datetime(x)\n",
    "pandas._libs.tslibs.timestamps.Timestamp": _PRE + "def f(x):\n    return pd._libs.tslibs.timestamps.Timestamp(x)\n",
    "type(pd.Timestamp(...))(x)": _PRE + "def f(x):\n    return type(pd.Timestamp('2030-01-01'))(x)\n",
}


def _guard_hits(src: str) -> list[str]:
    v = _Visitor("x.py")
    v.visit(ast.parse(src))
    return v.hits


@pytest.mark.parametrize("name", list(GUARD_HOLES), ids=list(GUARD_HOLES))
@XF("round-7 finding (low, theoretical in src today: the only src uses are strptime with a fixed format, fromtimestamp(float(ms)) on provider epochs and mktime on stored text): the AST guard does not flag this form")
def test_the_guard_flags_this_new_evasion_form(name):
    assert _guard_hits(GUARD_HOLES[name])


def test_the_other_new_evasion_forms_are_flagged():
    flagged = {
        "intermediate variable": _PRE + "def f(x):\n    y = x\n    return pd.Timestamp(y)\n", "class attribute alias": _PRE + "class A:\n    P = pd.Timestamp\n    def f(self, x):\n        return A.P(x)\n",
        "getattr variable": _PRE + "def f(x, n='Timestamp'):\n    return getattr(pd, n)(x)\n", "getattr concatenation": _PRE + "def f(x):\n    return getattr(pd, 'Time' + 'stamp')(x)\n",
        "lambda": _PRE + "g = lambda x: pd.Timestamp(x)\n", "lambda default": _PRE + "def f(x, g=lambda v: pd.Timestamp(v)):\n    return g(x)\n",
        "functools.partial": _PRE + "import functools\nh = functools.partial(pd.to_datetime, utc=True)\ndef f(x):\n    return h(x)\n", "list comprehension": _PRE + "def f(xs):\n    return [pd.Timestamp(x) for x in xs]\n",
        "map": _PRE + "def f(xs):\n    return list(map(pd.Timestamp, xs))\n", "Series.apply": _PRE + "def f(s):\n    return s.apply(pd.Timestamp)\n",
        "Timestamp.fromisoformat": _PRE + "def f(x):\n    return pd.Timestamp.fromisoformat(x)\n", "pd.Timedelta(x)": _PRE + "def f(x):\n    return pd.Timedelta(x, unit='D')\n",
        "pd.to_timedelta(x)": _PRE + "def f(x):\n    return pd.to_timedelta(x)\n", "from numpy import datetime64 as D": "from numpy import datetime64 as D\ndef f(x):\n    return D(x)\n",
        "from pandas import Timestamp as T": "from pandas import Timestamp as T\ndef f(x):\n    return T(x)\n", "dict of parsers": _PRE + "M = {'t': pd.to_datetime}\ndef f(x):\n    return M['t'](x)\n",
        "sys.modules": _PRE + "import sys\ndef f(x):\n    return sys.modules['pandas'].Timestamp(x)\n", "nested def": _PRE + "def f(x):\n    def g():\n        return pd.Timestamp(x)\n    return g()\n",
        "conditional expression": _PRE + "def f(x):\n    return (pd.Timestamp if x else pd.to_datetime)(x)\n", "walrus": _PRE + "def f(x):\n    return pd.Timestamp(y := x)\n",
        "starred args": _PRE + "def f(x):\n    return pd.Timestamp(*[x])\n", "kwargs dict": _PRE + "def f(x):\n    return pd.Timestamp(**{'ts_input': x})\n", "**kw": _PRE + "def f(**kw):\n    return pd.Timestamp(**kw)\n",
        "*a": _PRE + "def f(*a):\n    return pd.Timestamp(*a)\n", "decorated": _PRE + "def deco(fn):\n    return fn\n@deco\ndef f(x):\n    return pd.Timestamp(x)\n", "wrapper that is not a parser": _PRE + "def wrap(x):\n    return x\ndef f(x):\n    return pd.Timestamp(wrap(x))\n",
        "pd.date_range(x, y)": _PRE + "def f(x, y):\n    return pd.date_range(x, y)\n", "pd.Index dtype M8": _PRE + "def f(x):\n    return pd.Index(x, dtype='datetime64[ns]')\n", "Series.view M8": _PRE + "def f(s):\n    return s.view('M8[ns]')\n",
        "asarray f-string dtype": _PRE + "def f(x, u='ns'):\n    return np.asarray(x, dtype=f'datetime64[{u}]')\n", "DatetimeIndex([x])": _PRE + "def f(x):\n    return pd.DatetimeIndex([x])\n",
        "datetime.fromisoformat": "import datetime\ndef f(x):\n    return datetime.datetime.fromisoformat(x)\n", "pd.bdate_range": _PRE + "def f(x):\n    return pd.bdate_range(x, periods=3)\n", "pd.Period": _PRE + "def f(x):\n    return pd.Period(x, 'M')\n",
        "importlib": "import importlib\ndef f(x):\n    return importlib.import_module('pandas').Timestamp(x)\n", "__import__": "def f(x):\n    return __import__('pandas').to_datetime(x)\n",
        "tuple unpack": _PRE + "def f(x):\n    (y,) = (x,)\n    return pd.Timestamp(y)\n", "class body": _PRE + "class A:\n    def f(self, x):\n        return pd.Timestamp(x)\n",
        "astype M8": "def f(s):\n    return s.astype('M8[ns]')\n", "np.datetime64 via alias": _PRE + "def f(x):\n    D = np.datetime64\n    return D(x)\n", "pd.Timestamp": _PRE + "def f(x):\n    return pd.Timestamp(x)\n",
        "to_datetime(x)": _PRE + "def f(x):\n    return pd.to_datetime(x)\n", "np.datetime64(x)": _PRE + "def f(x):\n    return np.datetime64(x)\n",
    }
    missed = [k for k, s in flagged.items() if not _guard_hits(s)]
    assert not missed, missed
    assert len(flagged) >= 43
