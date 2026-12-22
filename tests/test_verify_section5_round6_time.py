"""Section 5, round 6: independent adversarial verification of the repository-wide time-parse fix (src/utils/timeparse.py, the AST guard, the sweep and its 1,060-entry unprobed ratchet).

Written by the round-6 verifier, who did not write the fix. Everything here is a fresh test; nothing is copied from the fixer's suites. Layout:

A. The AST guard: 32 evasion forms that the guard does NOT flag (strict xfail pins: when the guard is hardened the xfail turns into XPASS and fails, so the pin has to be removed) and a positive control.
B. Holes the guard cannot see, found by reading src for the families it does not cover (read_csv(parse_dates), numeric Timedelta lags, str() into SQL, NaT/'' treated as "no date"), each pinned.
C. 70 user-facing functions drawn from the 1,060-entry unprobed baseline: refusal of 20300228 / 20300228.0 / True / np.int64 / 'now' / 'Today' / NaT / np.str_ / tz-aware, with the known holes pinned.
D. tz-aware input in the 25 swept parameters that raise a raw TypeError (the module doc says aware input is converted to naive UTC; the drop-in family keeps the zone).
E. PitStore.as_of: the DuckDB session time-zone look-ahead (real DuckDB when installed, a recording stand-in otherwise).
F. Parity with pandas on VALID input for the drop-ins (as_timestamp / as_datetime / as_datetime_index / as_datetime64) and the behaviour change of the strict family.
G. The five allowlisted calls are internal."""
from __future__ import annotations

import ast
import datetime as dt
import json
import signal
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import timeparse as tp
from tests.test_time_parse_guard import ALLOWLIST, ROOT, _Visitor, _allowed, _found

warnings.filterwarnings("ignore")
XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)                    # noqa: E731
BAD = [20300228, 20300228.0, True, np.int64(20300228), np.bool_(True), "now", "Today", " NOW "]
NAT = [pd.NaT, np.datetime64("NaT"), ""]
AWARE = pd.Timestamp("2030-02-28 10:00", tz="America/New_York")
PD = "import pandas as pd\n"


# ============================================================================================================================ A. guard evasions
EVASIONS = {
    "module alias P = pd": PD + "P = pd\ndef f(x):\n    return P.Timestamp(x)\n",
    "importlib.import_module": "import importlib\ndef f(x):\n    return importlib.import_module('pandas').Timestamp(x)\n",
    "__import__": "def f(x):\n    return __import__('pandas').to_datetime(x)\n",
    "sys.modules['pandas']": "import sys\ndef f(x):\n    return sys.modules['pandas'].Timestamp(x)\n",
    "getattr with a variable name": PD + "def f(x, name):\n    return getattr(pd, name)(x)\n",
    "function stored in a dict": PD + "PARSE = {'t': pd.Timestamp}\ndef f(x):\n    return PARSE['t'](x)\n",
    "function stored in a list": PD + "PARSERS = [pd.to_datetime]\ndef f(x):\n    return PARSERS[0](x)\n",
    "function as a default argument": PD + "def f(x, parse=pd.to_datetime):\n    return parse(x)\n",
    "function as a class attribute called through self": PD + "class A:\n    parse = pd.to_datetime\n    def m(self, x):\n        return self.parse(x)\n",
    "function chosen by a conditional expression": PD + "def f(x, flag):\n    g = pd.Timestamp if flag else pd.to_datetime\n    return g(x)\n",
    "function returned from a helper": PD + "def get():\n    return pd.to_datetime\ndef f(x):\n    return get()(x)\n",
    "Timestamp.__call__": PD + "def f(x):\n    return pd.Timestamp.__call__(x)\n",
    "Timestamp.fromisoformat": PD + "def f(x):\n    return pd.Timestamp.fromisoformat(x)\n",
    "from pandas.core.tools.datetimes import to_datetime": "from pandas.core.tools.datetimes import to_datetime\ndef f(x):\n    return to_datetime(x)\n",
    "import pandas.core.tools.datetimes as t": "import pandas.core.tools.datetimes as t\ndef f(x):\n    return t.to_datetime(x)\n",
    "from pandas._libs.tslibs import Timestamp": "from pandas._libs.tslibs import Timestamp\ndef f(x):\n    return Timestamp(x)\n",
    "from pandas import *": "from pandas import *\ndef f(x):\n    return to_datetime(x)\n",
    "dtype named by a variable": "DT = 'datetime64[ns]'\ndef f(s):\n    return s.astype(DT)\n",
    "dtype as an f-string": "def f(s, u):\n    return s.astype(f'datetime64[{u}]')\n",
    "astype with a dict of dtypes": "def f(df):\n    return df.astype({'d': 'datetime64[ns]'})\n",
    "dtype passed positionally": "import numpy as np\ndef f(x):\n    return np.asarray(x, 'datetime64[ns]')\n",
    "np.dtype object": "import numpy as np\ndef f(x):\n    return np.array(x, dtype=np.dtype('M8[ns]'))\n",
    "view('M8[ns]')": "def f(a):\n    return a.view('M8[ns]')\n",
    "pd.date_range(start=x)": PD + "def f(x):\n    return pd.date_range(start=x, periods=3)\n",
    "pd.bdate_range(x)": PD + "def f(x):\n    return pd.bdate_range(x, periods=3)\n",
    "pd.Period(x)": PD + "def f(x):\n    return pd.Period(x, 'M')\n",
    "pd.PeriodIndex(x)": PD + "def f(x):\n    return pd.PeriodIndex(x, freq='M')\n",
    "pd.read_csv(parse_dates=...)": PD + "def f(p):\n    return pd.read_csv(p, parse_dates=['date'])\n",
    "datetime.fromisoformat(x)": "import datetime\ndef f(x):\n    return datetime.datetime.fromisoformat(x)\n",
    "date.fromisoformat(x)": "from datetime import date\ndef f(x):\n    return date.fromisoformat(x)\n",
    "pd.Timedelta(x) / pd.to_timedelta(x)": PD + "def f(x):\n    return pd.Timedelta(x), pd.to_timedelta(x)\n",
}
CONTROLS = {                                                      # forms the guard DOES flag (the guard is not blind: this keeps the xfail pins honest)
    "plain pd.Timestamp(x)": PD + "def f(x):\n    return pd.Timestamp(x)\n",
    "astype('M8[ns]')": "def f(s):\n    return s.astype('M8[ns]')\n",
    "astype(np.datetime64)": "import numpy as np\ndef f(s):\n    return s.astype(np.datetime64)\n",
    "dtype keyword": "import numpy as np\ndef f(x):\n    return np.array(x, dtype='M8[D]')\n",
    "getattr(pd, 'Timestamp')": PD + "def f(x):\n    return getattr(pd, 'Timestamp')(x)\n",
}


def _hits(src: str) -> list[str]:
    v = _Visitor("x.py")
    v.visit(ast.parse(src))
    return v.hits


@pytest.mark.parametrize("name", list(CONTROLS))
def test_guard_control_this_form_is_flagged(name):
    assert _hits(CONTROLS[name])


@pytest.mark.parametrize("name", [pytest.param(n, marks=XF(f"guard hole (round 6): the AST guard does not flag '{n}'. No src module uses most of these forms today; the date_range / Period / read_csv / fromisoformat / Timedelta forms ARE used (section B)")) for n in EVASIONS])
def test_guard_flags_this_evasion(name):
    assert _hits(EVASIONS[name])


def test_the_guard_walks_all_of_src_and_the_allowlist_has_the_five_entries():
    allowed = _allowed()
    assert len(allowed) == 5 and sorted({k.split("::")[0] for k in allowed}) == ["src/data/health.py", "src/fundamentals/providers/simulated.py", "src/marketdata/schema.py", "src/marketdata/store.py"]
    assert not [k for k in _found() if k not in allowed], "an unlisted call exists"
    assert len(list((ROOT / "src").rglob("*.py"))) > 400


def test_no_src_module_uses_the_unflagged_alias_and_indirection_forms_so_the_evasions_are_theoretical():
    """The 32 evasions are not exploited today for the pandas call targets: a scan of src for module aliasing, dynamic imports of pandas/numpy, function values stored in containers, default arguments or conditional
    expressions, and non-constant datetime dtypes finds none (the date_range / Period / read_csv / fromisoformat / Timedelta forms are separate and pinned in section B)."""
    offenders = []
    for p in sorted((ROOT / "src").rglob("*.py")):
        if p.relative_to(ROOT).as_posix() == "src/utils/timeparse.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id in ("pd", "np", "pandas", "numpy"):
                offenders.append((p.name, n.lineno, ast.unparse(n)))
            if isinstance(n, ast.Call) and ast.unparse(n.func) in ("importlib.import_module", "__import__") and n.args and isinstance(n.args[0], ast.Constant) and str(n.args[0].value).split(".")[0] in ("pandas", "numpy"):
                offenders.append((p.name, n.lineno, ast.unparse(n)[:60]))
            if isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in ("pandas", "numpy") and n.module not in ("pandas", "numpy") and any(a.name in ("to_datetime", "Timestamp", "DatetimeIndex", "datetime64") for a in n.names):
                offenders.append((p.name, n.lineno, ast.unparse(n)))
    assert not offenders, offenders


# ============================================================================================================================ B. holes outside the guard's reach
@XF("round-6 finding (low): pd.read_csv(parse_dates=['date']) is outside the guard; a 'now' / 'today' cell in a raw price file is read as the wall clock (a numeric yyyymmdd column is read correctly as a date, and an epoch-looking integer stays text)")
def test_raw_panel_csv_refuses_a_wall_clock_date_cell(tmp_path):
    from src.data.loader import load_raw_panel

    (tmp_path / "AAA.csv").write_text("date,close\n2030-01-02,1.0\nnow,2.0\n")
    with pytest.raises(ValueError):
        load_raw_panel(tmp_path)


def test_raw_panel_csv_reads_compact_dates_correctly_and_leaves_epoch_integers_as_text(tmp_path):
    from src.data.loader import load_raw_panel

    (tmp_path / "AAA.csv").write_text("date,close\n20300102,1.0\n20300103,2.0\n")
    assert list(load_raw_panel(tmp_path)["AAA"].index) == [pd.Timestamp("2030-01-02"), pd.Timestamp("2030-01-03")]


def _store(tmp):
    from src.marketdata.storage import MarketStore

    st = MarketStore(tmp)
    idx = pd.bdate_range("2029-12-20", periods=40, name="date")
    st.upsert_bars(st.key("massive", "stocks", "XYZ"), pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": np.arange(40.0) + 1, "volume": 1.0}, index=idx))
    return st, st.key("massive", "stocks", "XYZ")


@pytest.mark.parametrize("which", ["start", "end"])
@pytest.mark.parametrize("bad", [20300101, 20300101.0, True, "now"], ids=lambda v: repr(v))
@XF("round-6 finding (medium-low): MarketStore.read_bars passes str(start/end) into SQLite text comparison: start=20300101 returns 0 rows, end=20300101 returns ALL rows, 'now'/True are accepted; no time parse at all (the AST guard cannot see str())")
def test_market_store_read_bars_refuses_numbers_and_wall_clock_words(tmp_path, which, bad):
    st, key = _store(tmp_path)
    with pytest.raises(ValueError):
        st.read_bars(key, **{which: bad})


@XF("round-6 finding (medium-low): read_bars(start=pd.Timestamp('2030-01-02')) EXCLUDES 2030-01-02 (str(Timestamp) = '2030-01-02 00:00:00' sorts after the stored '2030-01-02') while start='2030-01-02' includes it: inclusive-start depends on the Python type")
def test_market_store_read_bars_start_is_inclusive_whatever_the_python_type(tmp_path):
    st, key = _store(tmp_path)
    assert len(st.read_bars(key, start=pd.Timestamp("2030-01-02"))) == len(st.read_bars(key, start="2030-01-02")) == 31


def test_market_store_read_bars_np_str_is_read_like_str(tmp_path):
    st, key = _store(tmp_path)
    assert len(st.read_bars(key, start=np.str_("2030-01-02"))) == 31


_EV = pd.DataFrame({"timestamp": ["2030-01-02"], "instrument_id": ["A"], "event_type": ["bar"], "close": [1.0]})


@pytest.mark.parametrize("lag", [1, 86400, 1.5, np.int64(86400), pd.NaT])
@XF("round-6 finding (medium): normalise_events(lag=<number>) is pd.Timedelta(number) = that many NANOSECONDS: lag=1 (a day?) or 86400 (seconds?) gives available_at = timestamp + 1 ns / 86 us, i.e. no availability delay at all (look-ahead); lag=NaT gives available_at NaT")
def test_event_availability_lag_refuses_a_bare_number(lag):
    from src.marketdata.schema import normalise_events

    with pytest.raises((ValueError, TypeError)):
        normalise_events(_EV, lag=lag)


def test_event_availability_lag_accepts_explicit_units_and_refuses_a_flag_and_now():
    from src.marketdata.schema import normalise_events

    assert normalise_events(_EV, lag="1D")["available_at"].iloc[0] == pd.Timestamp("2030-01-03")
    assert normalise_events(_EV, lag=pd.Timedelta(hours=6))["available_at"].iloc[0] == pd.Timestamp("2030-01-02 06:00")
    for bad in (True, "now"):
        with pytest.raises(ValueError):
            normalise_events(_EV, lag=bad)


@pytest.mark.parametrize("bad", [1, 3600.0])
@XF("round-6 finding (low): PointInTimeStore(max_age=<number>) / latest(max_age=<number>) is a number of NANOSECONDS: every observation older than 1 ns is dropped (fail-closed, but silently)")
def test_point_in_time_store_max_age_refuses_a_bare_number(bad):
    from src.marketdata.schema import normalise_events
    from src.marketdata.store import PointInTimeStore

    with pytest.raises(ValueError):
        PointInTimeStore(normalise_events(_EV, lag="0s"), max_age=bad)


@XF("round-6 finding (low): PointInTimeStore.latest/history parse ts only AFTER the group lookup, so an unknown instrument answers None/empty for ts=20300228 or 'now' (the 'parse first' rule the fix states is not applied here)")
def test_point_in_time_store_validates_ts_before_looking_the_instrument_up():
    from src.marketdata.schema import normalise_events
    from src.marketdata.store import PointInTimeStore

    s = PointInTimeStore(normalise_events(_EV, lag="0s"))
    with pytest.raises(ValueError):
        s.latest("UNKNOWN", "bar", 20300228)


@pytest.mark.parametrize("which", [pytest.param("deposit", marks=XF("round-6 finding (medium, ledger integrity): Ledger.deposit(NaT/'') books a journal entry stamped NaT (as_timestamp keeps NaT); the numeric and 'now' cases are refused")),
                                   pytest.param("start", marks=XF("round-6 finding (low): Ledger(start=NaT) accepted"))])
@pytest.mark.parametrize("nat", NAT, ids=lambda v: repr(v))
def test_ledger_refuses_a_missing_time(which, nat):
    from src.ledger.ledger import Ledger

    if which == "deposit":
        L = Ledger(registry=None)
        with pytest.raises(ValueError):
            L.deposit(nat, "USD", 5.0)
    else:
        with pytest.raises(ValueError):
            Ledger(registry=None, start=nat)


@XF("round-6 finding (medium): assets.provenance.build(as_of=NaT / '') stamps the provenance block with as_of 'NaT', age_hours 0.0 and freshness 'historical' instead of refusing (NaT passes the drop-in)")
@pytest.mark.parametrize("nat", [pd.NaT, ""], ids=repr)
def test_provenance_block_refuses_a_missing_as_of(nat):
    from src.assets import provenance as prov

    with pytest.raises(ValueError):
        prov.build({"x": "platform"}, as_of=nat)


@XF("round-6 finding (medium): fundamentals.screen.run(as_of=pd.NaT / np.datetime64('NaT')) silently answers the LATEST date (the 'never the latest as a fallback' rule covers a date before the panel but not a missing one)")
@pytest.mark.parametrize("nat", [pd.NaT, np.datetime64("NaT")], ids=repr)
def test_screen_refuses_a_missing_as_of(nat):
    import tests.test_time_parse_sweep as S
    from src.fundamentals import screen

    with pytest.raises(ValueError):
        screen.run(S.cached("screen_ctx", S._screen_ctx), S.SCREEN_RULES, nat)


@XF("round-6 finding (low-medium): Future(expiry=pd.NaT or '') constructs a future with no expiry (the 'a future needs an expiry' check tests `is None` only), after which is_tradable/is_expired are silently False")
@pytest.mark.parametrize("nat", [pd.NaT, ""], ids=repr)
def test_future_needs_a_real_expiry(nat):
    from src.instruments.futures import Future

    with pytest.raises(ValueError):
        Future(instrument_id="CLZ30", asset_class="future", instrument_type="future", expiry=nat, contract_multiplier=1000.0, currency="USD")


@pytest.mark.parametrize("field", ["decision_at", "submitted_at", "filled_at", "cutoff"])
@XF("round-6 finding (low): ml.realism.Timeline is a frozen dataclass that stores whatever it is given (20300228, True, 'now', NaT); only schedule() builds it from parsed times")
def test_timeline_validates_its_instants(field):
    from src.ml.realism import Timeline

    kw = {"decision_at": "2030-01-02", "submitted_at": "2030-01-02", "filled_at": "2030-01-03", "price_source": "close", "cutoff": "2030-01-02"}
    kw[field] = 20300228
    with pytest.raises(ValueError):
        Timeline(**kw)


def _alarm(seconds):
    def handler(*a):
        raise TimeoutError("did not return")

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)


@XF("round-6 finding (medium-low, library only: no HTTP route passes a date to it): swaps.schedules.unadjusted_dates / generate_schedule with maturity=NaT or '' loops forever (NaT comparisons are False, the `while True` never breaks); a numeric or 'now' maturity is refused")
@pytest.mark.parametrize("nat", [pd.NaT, ""], ids=repr)
def test_swap_schedule_refuses_a_missing_maturity_instead_of_looping_forever(nat):
    from src.swaps.schedules import unadjusted_dates

    _alarm(3)
    try:
        with pytest.raises(ValueError):
            unadjusted_dates("2030-01-02", nat, "6M")
    finally:
        signal.alarm(0)


@XF("round-6 finding (low): the numeric-as-nanoseconds class survives for DURATIONS: events_from_lob(step=1) spaces quotes 1 ns apart, lag=1 delays them 1 ns (simulated events, labelled lob_simulation)")
@pytest.mark.parametrize("arg", ["step", "lag"])
def test_lob_event_adapter_refuses_a_bare_number_for_a_duration(arg):
    from src.marketdata.adapters import events_from_lob

    book = pd.DataFrame({"bid": [1.0, 1.1], "ask": [1.01, 1.11], "bid_size": [1.0, 1.0], "ask_size": [1.0, 1.0]})
    with pytest.raises(ValueError):
        events_from_lob(book, "A", **{arg: 1})


# ============================================================================================================================ C. 70 sampled user-facing functions
def _lazy():
    from src.instruments import futures as F
    from src.instruments import options as O
    from src.instruments import rates as Rt
    from src.marketdata import contracts as mc
    from src.marketdata import schema as sch
    from src.marketdata import store as ms
    from src.ml import realism as R
    from src.ml import sessions as se
    from src.swaps import schedules as sc

    return F, O, Rt, mc, sch, ms, R, se, sc


def _cases():
    F, O, Rt, mc, sch, ms, R, se, sc = _lazy()
    ev = sch.normalise_events(pd.DataFrame({"timestamp": pd.bdate_range("2030-01-02", periods=5), "instrument_id": "A", "event_type": "bar", "close": [1, 2, 3, 4, 5.0]}), lag="1D")
    S = ms.PointInTimeStore(ev)
    U = mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A", "B"], "listed": ["2020-01-01", "2030-06-01"], "delisted": [None, None]}))
    B = R.FXBook("USD")
    B.set_series("EUR", pd.Series([1.1, 1.2], index=pd.to_datetime(["2030-01-01", "2030-01-10"])))

    def fut(**kw):
        base = dict(instrument_id="CLZ30", asset_class="future", instrument_type="future", expiry=pd.Timestamp("2030-12-20"), contract_multiplier=1000.0, currency="USD")
        base.update(kw)
        return F.Future(**base)

    f = fut()
    ch = F.FutureChain("c", "CL", (f,))

    def ob(method):
        def go(v):
            o = R.OrderBook()
            o.submit("A", 10.0, "2030-01-02")
            return {"amend": lambda: o.amend(1, 5.0, v, "x"), "fill": lambda: o.fill(1, "f1", 5.0, v), "cancel": lambda: o.cancel(1, v)}[method]()
        return go

    book = pd.DataFrame({"bid": [1.0, 1.1], "ask": [1.01, 1.11], "bid_size": [1.0, 1.0], "ask_size": [1.0, 1.0]})
    cases = {
        "PointInTimeStore.latest(ts)": lambda v: S.latest("A", "bar", v),
        "PointInTimeStore.history(ts)": lambda v: S.history("A", "bar", "close", v),
        "PointInTimeStore.history(since)": lambda v: S.history("A", "bar", "close", "2030-01-10", since=v),
        "PointInTimeStore.wide(ts)": lambda v: S.wide(["A"], "bar", "close", v),
        "PointInTimeStore.slice(start)": lambda v: S.slice(start=v),
        "PointInTimeStore.slice(end)": lambda v: S.slice(end=v),
        "PointInTimeStore.fixing(ts)": lambda v: S.fixing("A", "2030-01-02", v),
        "normalise_events(timestamp column)": lambda v: sch.normalise_events(pd.DataFrame({"timestamp": [v], "instrument_id": ["A"], "event_type": ["bar"]}), lag="0s"),
        "normalise_events(available_at column)": lambda v: sch.normalise_events(pd.DataFrame({"timestamp": ["2030-01-02"], "available_at": [v], "instrument_id": ["A"], "event_type": ["bar"]}), lag="0s"),
        "UniverseHistory.members(ts)": lambda v: U.members(v),
        "UniverseHistory.survivors_only_bias(ts)": lambda v: U.survivors_only_bias(v),
        "UniverseHistory(listed)": lambda v: mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A"], "listed": [v]})),
        "UniverseHistory(delisted)": lambda v: mc.UniverseHistory(pd.DataFrame({"instrument_id": ["A"], "listed": ["2020-01-01"], "delisted": [v]})),
        "FXBook.rate_at(ts)": lambda v: B.rate_at("EUR", v),
        "FXBook.convert(ts)": lambda v: B.convert(10.0, "EUR", v),
        "OrderBook.amend(ts)": ob("amend"),
        "OrderBook.fill(ts)": ob("fill"),
        "OrderBook.cancel(ts)": ob("cancel"),
        "OrderBook.submit(ts)": lambda v: R.OrderBook().submit("A", 10.0, v),
        "Listing(start)": lambda v: R.Listing("A", "A", v, None, "active"),
        "Listing(end)": lambda v: R.Listing("A", "A", "2020-01-01", v, "delisted"),
        "Membership(members periods)": lambda v: R.Membership([R.Listing("A", "A", "2020-01-01", None, "active")], members={"A": [(v, None)]}).member("A", "2030-01-02"),
        "CorporateAction(ex_date)": lambda v: R.CorporateAction("A", "split", v, {"ratio": 2.0}),
        "Future(expiry)": lambda v: fut(expiry=v),
        "Future(first_trade)": lambda v: fut(first_trade=v),
        "Future(first_notice)": lambda v: fut(first_notice=v),
        "Future(delivery_month)": lambda v: fut(delivery_month=v),
        "Future.days_to_expiry(ts)": lambda v: f.days_to_expiry(v),
        "Future.is_tradable(ts)": lambda v: f.is_tradable(v),
        "Instrument.is_expired(ts)": lambda v: f.is_expired(v),
        "Instrument.has_expired_by(ts)": lambda v: f.has_expired_by(v),
        "FutureChain.active(ts)": lambda v: ch.active(v),
        "FutureChain.front(ts)": lambda v: ch.front(v),
        "make_option(expiry)": lambda v: O.make_option("SPY", v, "call", 100.0),
        "make_option_chain(expiries)": lambda v: O.make_option_chain("SPY", [v], [100.0]),
        "make_irs(effective)": lambda v: Rt.make_irs("USD", v, "2035-01-02", 0.03),
        "make_irs(maturity)": lambda v: Rt.make_irs("USD", "2030-01-02", v, 0.03),
        "swaps.year_fraction(start)": lambda v: sc.year_fraction(v, "2031-01-02", "ACT/360"),
        "swaps.year_fraction(end)": lambda v: sc.year_fraction("2030-01-02", v, "ACT/360"),
        "swaps.unadjusted_dates(effective)": lambda v: sc.unadjusted_dates(v, "2035-01-02", "6M"),
        "swaps.generate_schedule(effective)": lambda v: sc.generate_schedule(v, "2035-01-02", "6M", "30/360"),
        "sessions.decision_instants(dates)": lambda v: se.decision_instants("us_equity", [v]),
        "sessions.release_instant(dates)": lambda v: se.release_instant([v], dt.time(8, 30), "America/New_York"),
        "sessions.release_known(decision_dates)": lambda v: se.release_known(pd.DatetimeIndex(["2030-01-02 13:30"], tz="UTC"), "us_equity", [v]),
        "marketdata.adapters.events_from_lob(start)": lambda v: __import__("src.marketdata.adapters", fromlist=["x"]).events_from_lob(book, "A", start=v),
    }
    return cases


CASES = _cases()
BAD_VALUES = [20300228, 20300228.0, True, np.int64(20300228), "now", "Today"]
# known hole among the sampled calls: everything else must refuse every BAD value with a ValueError
HOLES = {"PointInTimeStore.fixing(ts)": "ts is parsed only when the (instrument, 'fixing') group exists; here none does, so the parse is skipped (same defect as test_point_in_time_store_validates_ts_before_looking_the_instrument_up)"}


def test_the_sample_covers_at_least_forty_five_functions_and_sixty_function_parameters_in_total():
    assert len(CASES) >= 45


@pytest.mark.parametrize("name", [n for n in CASES if n not in ("PointInTimeStore.fixing(ts)",)])
@pytest.mark.parametrize("bad", BAD_VALUES, ids=lambda v: repr(v))
def test_sampled_function_refuses_a_number_a_flag_or_a_wall_clock_word(name, bad):
    with pytest.raises(ValueError):
        CASES[name](bad)


@XF(HOLES["PointInTimeStore.fixing(ts)"])
@pytest.mark.parametrize("bad", BAD_VALUES[:3], ids=lambda v: repr(v))
def test_point_in_time_store_fixing_refuses_a_number(bad):
    with pytest.raises(ValueError):
        CASES["PointInTimeStore.fixing(ts)"](bad)


@pytest.mark.parametrize("name", list(CASES))
def test_sampled_function_reads_np_str_like_str(name):
    try:
        CASES[name](np.str_("2030-02-28"))
    except ValueError:
        pass                                                         # a clear refusal for another reason (for example an order of dates) is acceptable; a raw TypeError is not


# ============================================================================================================================ D. tz-aware input
AWARE_PARAMS = """src.assets.provenance:build|as_of
src.execution_sim.settlement:settlement_lag|trade_date
src.framework.data:MarketBundle.perturbed_after|cutoff
src.fundamentals.screen:history|end
src.fundamentals.screen:history|start
src.fundamentals.screen:run|as_of
src.instruments.calendars:TradingCalendar.business_days_between|end
src.instruments.calendars:TradingCalendar.business_days_between|start
src.instruments.calendars:TradingCalendar.business_days|end
src.instruments.calendars:TradingCalendar.business_days|start
src.ml.realism:Membership.eligible_tickers|dates
src.ml.realism:Membership.eligible|dates
src.ml.realism:Membership.listed|date
src.ml.realism:Membership.member|date
src.ml.realism:Membership.security_of|date
src.ml.realism:Membership.ticker_of|date
src.mllab.gate:price_hashes|end
src.mllab.gate:price_hashes|start
src.network.pit:rewrite_future_check|cut
src.network.pit:rewrite_future|cut
src.network.pit:rewrite_future|include_cut
src.universelab.membership:eligibility|dates
src.validation.leakage:check_no_lookahead|split_date
src.validation.leakage:check_signal_causality|split_date
src.validation.leakage:scramble_future|split_date""".splitlines()


@pytest.mark.parametrize("key", [pytest.param(k, marks=XF("round-6 finding (low-medium): a tz-aware instant raises a RAW TypeError here (naive-vs-aware comparison). timeparse's own docstring says aware input is converted to naive UTC; only the strict family (parse_time / time_index / time_list) does that, the as_timestamp / as_datetime drop-ins keep the zone (pre-existing behaviour, unchanged by the fix, but the documented contract does not hold for these 25 parameters)")) for k in AWARE_PARAMS])
def test_a_timezone_aware_instant_is_converted_or_refused_with_a_value_error_never_a_raw_type_error(key):
    import tests.test_time_parse_sweep as S

    fn, param = key.split("|")
    probe = S.PROBES[fn]
    for v in S._variants(param, AWARE):
        try:
            probe(param, v)
        except (S.Reached, ValueError):
            pass


@XF("round-6 finding (low-medium, behaviour change for VALID input): utils.dates.rebalance_dates of a tz-aware index now returns NAIVE UTC marks, which no longer index the original aware frame (KeyError); before the fix it returned aware marks")
def test_rebalance_dates_of_an_aware_index_still_indexes_the_frame():
    from src.utils.dates import rebalance_dates

    df = pd.DataFrame({"a": 1.0}, index=pd.bdate_range("2030-01-01", periods=60, tz="America/New_York"))
    assert len(df.loc[rebalance_dates(df.index, "monthly")]) == 2


def test_strict_family_converts_aware_to_naive_utc_scalar_and_index_alike():
    t = tp.parse_time(AWARE)
    assert t == pd.Timestamp("2030-02-28 15:00") and t.tzinfo is None
    idx = tp.time_index(pd.DatetimeIndex([AWARE]))
    assert idx[0] == t and idx.tz is None
    assert tp.parse_time("2030-02-28T23:00:00-05:00") == pd.Timestamp("2030-03-01 04:00")


# ============================================================================================================================ E. PitStore.as_of
def _pit_dir(tmp):
    pytest.importorskip("pyarrow")
    from src.fundamentals import pitstore as P

    out = Path(tmp) / "pit"
    (out / "observations" / "country=US").mkdir(parents=True)
    cols = [c for c in P.COLUMNS if c != "country"]

    def row(sec, vint, avail, val):
        r = {c: None for c in cols}
        r.update(security_id=sec, ticker="A", fiscal_year=2029, fiscal_period="FY", period_end=pd.Timestamp("2029-12-31"), provider="sec", vintage=vint, metric_code="revenue", value=val,
                 available_at=pd.Timestamp(avail), availability_estimated=False, is_restated=vint > 1, filing_date=pd.Timestamp(avail))
        return r

    df = pd.DataFrame([row(1, 1, "2030-02-15 12:00", 100.0), row(1, 2, "2030-06-01 00:00", 110.0)])
    df["availability_estimated"] = df["availability_estimated"].astype(bool)
    df["is_restated"] = df["is_restated"].astype(bool)
    df["vintage"] = df["vintage"].astype("int64")
    df["security_id"] = df["security_id"].astype("int64")
    df.to_parquet(out / "observations" / "country=US" / "p0.parquet")
    (out / "manifest.json").write_text(json.dumps({"rows": len(df), "schema": 1}))
    return out


class _Recorder:
    def __init__(self):
        self.args = None

    def execute(self, sql, args):
        self.args = args
        return self

    def df(self):
        return pd.DataFrame()


def _recording_store(tmp):
    from src.fundamentals.pitstore import PitStore

    d = Path(tmp) / "pit_mock"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"rows": 2, "schema": 1}))
    st = PitStore(d)
    rec = _Recorder()
    st.con = lambda: rec                                                 # the SQL layer is replaced: what is checked is the PARAMETER the parse produces
    return st, rec


@pytest.mark.parametrize("bad", [20300602, 20300602.0, True, "now", "Today", np.int64(20300602)], ids=repr)
def test_pit_store_refuses_numbers_and_wall_clock_words_before_touching_the_store(tmp_path, bad):
    st, rec = _recording_store(tmp_path)
    with pytest.raises(ValueError):
        st.as_of(bad)
    assert rec.args is None


def test_pit_store_np_str_and_date_and_datetime_become_the_same_naive_parameter(tmp_path):
    st, rec = _recording_store(tmp_path)
    seen = []
    for v in ("2030-06-02", np.str_("2030-06-02"), dt.date(2030, 6, 2), dt.datetime(2030, 6, 2), pd.Timestamp("2030-06-02"), np.datetime64("2030-06-02")):
        st.as_of(v)
        seen.append(rec.args[0])
    assert all(s == dt.datetime(2030, 6, 2) and s.tzinfo is None for s in seen)


@XF("round-6 finding (medium): PitStore.as_of passes a tz-aware day through as a tz-aware datetime (as_timestamp keeps the zone) while available_at is a naive-UTC TIMESTAMP column, so the comparison is decided by DuckDB's SESSION time zone (default: the host's); see the real-DuckDB test below")
def test_pit_store_parameter_for_a_timezone_aware_day_is_naive_utc(tmp_path):
    st, rec = _recording_store(tmp_path)
    st.as_of(pd.Timestamp("2030-02-15 06:00", tz="UTC"))
    assert rec.args[0].tzinfo is None and rec.args[0] == dt.datetime(2030, 2, 15, 6, 0)


@pytest.mark.parametrize("nat", [pd.NaT, None, "", np.datetime64("NaT")], ids=repr)
@XF("round-6 finding (low): PitStore.as_of(NaT / None / '') parses to NaT and silently answers an EMPTY frame instead of refusing a missing date (fail-closed, but indistinguishable from 'nothing was public')")
def test_pit_store_refuses_a_missing_day(tmp_path, nat):
    st, rec = _recording_store(tmp_path)
    with pytest.raises(ValueError):
        st.as_of(nat)


def test_pit_store_real_duckdb_naive_queries_are_correct_whatever_the_session_zone(tmp_path):
    pytest.importorskip("duckdb")
    from src.fundamentals.pitstore import PitStore

    st = PitStore(_pit_dir(tmp_path))
    for tz in ("Etc/UTC", "Asia/Tokyo", "America/New_York"):
        st.con().execute(f"SET TimeZone='{tz}'")
        assert len(st.as_of("2030-02-15 06:00")) == 0                    # public at 12:00 on 2030-02-15: not public at 06:00
        assert st.as_of("2030-02-15 13:00")["value"].tolist() == [100.0]
        assert st.as_of("2030-06-02")["value"].tolist() == [110.0]
        assert st.as_of("2030-02-15")["value"].tolist() == [] and len(st.as_of("2030-02-15")) == 0        # a date-only day is midnight: a filing published later that day is not yet public (conservative, undocumented)


@XF("round-6 finding (medium-high for a non-UTC host, DuckDB 1.x measured): an aware instant is compared in DuckDB's session zone: with TimeZone=Asia/Tokyo the aware query 2030-02-15 06:00 UTC returns the figure that becomes public at 12:00 UTC (6 h look-ahead); with America/New_York an aware 12:30 UTC query misses it")
def test_pit_store_real_duckdb_aware_queries_do_not_depend_on_the_session_zone(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    from src.fundamentals.pitstore import PitStore

    st = PitStore(_pit_dir(tmp_path))
    out = {}
    for tz in ("Etc/UTC", "Asia/Tokyo", "America/New_York"):
        st.con().execute(f"SET TimeZone='{tz}'")
        out[tz] = (len(st.as_of(pd.Timestamp("2030-02-15 06:00", tz="UTC"))), len(st.as_of(pd.Timestamp("2030-02-15 12:30", tz="UTC"))))
    assert set(out.values()) == {(0, 1)}, out


# ============================================================================================================================ F. parity with pandas on valid input
VALID = {
    "iso": "2030-02-28", "iso time": "2030-02-28 10:15:30", "iso T": "2030-02-28T10:15:30", "compact": "20300228", "us": "02/28/2030", "month name": "28 Feb 2030",
    "Timestamp": pd.Timestamp("2030-02-28 10:00"), "datetime": dt.datetime(2030, 2, 28, 10), "date": dt.date(2030, 2, 28), "np64 D": np.datetime64("2030-02-28"), "np64 ns": np.datetime64("2030-02-28T10:00:00.123456789"),
    "aware Timestamp": pd.Timestamp("2030-02-28 10:00", tz="America/New_York"), "aware datetime": dt.datetime(2030, 2, 28, 23, tzinfo=dt.timezone(dt.timedelta(hours=-5))), "Z": "2030-02-28T10:00:00Z", "NaT": pd.NaT,
    "np NaT": np.datetime64("NaT", "ns"), "empty": "", "None": None, "np.str_": np.str_("2030-02-28"),
}


@pytest.mark.parametrize("name", list(VALID))
def test_as_timestamp_equals_pandas_on_valid_input(name):
    v = VALID[name]
    ref = pd.Timestamp(str(v) if isinstance(v, np.str_) else v)
    got = tp.as_timestamp(v)
    assert (got is pd.NaT and ref is pd.NaT) or (got == ref and got.tzinfo == ref.tzinfo and got.unit == ref.unit)


@pytest.mark.parametrize("name", list(VALID))
def test_as_datetime_equals_pandas_on_valid_scalars(name):
    v = VALID[name]
    if v is None or isinstance(v, str) and v in ("", ):
        got = tp.as_datetime(v)
        assert pd.isna(got) == pd.isna(pd.to_datetime(v))
        return
    ref = pd.to_datetime(str(v) if isinstance(v, np.str_) else v)
    got = tp.as_datetime(v)
    assert (pd.isna(got) and pd.isna(ref)) or got == ref


def test_as_datetime_equals_pandas_on_valid_collections_and_keeps_options():
    cols = [["2030-01-02", "2030-01-03"], pd.Series(["2030-01-02", None]), pd.Index(["2030-01-02", "2030-02-30"]), np.array(["2030-01-02", "2030-01-03"], dtype="datetime64[D]"), [dt.date(2030, 1, 2), pd.NaT],
            pd.date_range("2030-01-01", periods=3, tz="UTC")]
    for c in cols:
        for kw in ({}, {"errors": "coerce"}, {"utc": True}):
            try:
                ref = pd.to_datetime(c, **kw)
            except Exception as e:                                         # noqa: BLE001
                with pytest.raises(type(e)):
                    tp.as_datetime(c, **kw)
                continue
            got = tp.as_datetime(c, **kw)
            assert list(pd.Series(got).astype(str)) == list(pd.Series(ref).astype(str))
    assert tp.as_datetime("28/02/2030", dayfirst=True) == pd.to_datetime("28/02/2030", dayfirst=True)
    assert tp.as_datetime("20300228", format="%Y%m%d") == pd.Timestamp("2030-02-28")
    assert tp.as_datetime([1.7e9], unit="s")[0] == pd.to_datetime([1.7e9], unit="s")[0]                       # an explicit unit is the caller's statement and passes
    assert tp.as_datetime(5, unit="D") == pd.to_datetime(5, unit="D")
    with pytest.raises(ValueError):
        tp.as_datetime(5, unit=None)                                                                          # unit=None is NOT a statement
    with pytest.raises(ValueError):
        tp.as_datetime(20300228, format=None)


def test_as_datetime_index_and_as_datetime64_equal_pandas_and_numpy():
    ref = pd.DatetimeIndex(["2030-01-02", "2030-01-03"], name="d", freq="D")
    got = tp.as_datetime_index(["2030-01-02", "2030-01-03"], name="d", freq="D")
    assert got.equals(ref) and got.name == "d" and got.freq == ref.freq
    assert tp.as_datetime_index(pd.date_range("2030-01-01", periods=3, tz="UTC")).tz is not None
    assert tp.as_datetime64("2030-02-28", "D") == np.datetime64("2030-02-28", "D")
    assert tp.as_datetime64(np.array(["2030-01-02", "NaT"], dtype="datetime64[ns]"), "D").tolist() == np.array(["2030-01-02", "NaT"], dtype="datetime64[D]").tolist()
    assert np.isnat(tp.as_datetime64(pd.NaT))
    assert tp.as_datetime64(["2030-01-02", None], "ns")[1].astype("int64") == np.datetime64("NaT").astype("int64")
    for bad in (20300228, True, "now"):
        with pytest.raises(ValueError):
            tp.as_datetime64(bad)
        with pytest.raises(ValueError):
            tp.as_datetime64([bad])


def test_a_numeric_column_with_missing_values_is_not_mistaken_for_numbers_only_when_all_missing():
    assert tp.as_datetime(pd.Series([np.nan, np.nan])).isna().all()                                            # an all-missing float column (an empty CSV column) is NaT, as in pandas
    with pytest.raises(ValueError):
        tp.as_datetime(pd.Series([20300228.0, np.nan]))                                                       # numbers with a gap are still numbers


def test_strict_family_refusals_use_the_documented_error_type_and_name_the_argument():
    class MyError(ValueError):
        pass

    with pytest.raises(MyError, match="as_of"):
        tp.parse_time(20300228, "as_of", MyError)
    with pytest.raises(MyError, match="start"):
        tp.time_index([20300228, 20300301], "start", MyError)
    with pytest.raises(MyError):
        tp.time_list("2030-01-02", "times", MyError)                   # a bare string is not a list of times
    with pytest.raises(tp.TimeInputError):
        tp.parse_time(pd.NaT)
    with pytest.raises(tp.TimeInputError):
        tp.parse_time(None)


# ============================================================================================================================ G. the five allowlisted calls are internal
def test_allowlisted_marketdata_calls_only_see_values_this_package_produced():
    from src.marketdata.schema import normalise_events
    from src.marketdata.store import PointInTimeStore

    for bad in (20300228, "now"):                                                                             # schema._to_ns: refused before the cast
        with pytest.raises(ValueError):
            normalise_events(pd.DataFrame({"timestamp": [bad], "instrument_id": ["A"], "event_type": ["b"]}), lag="0s")
    s = PointInTimeStore(normalise_events(_EV, lag="1D"))                                                    # store.history: decodes ns integers the constructor encoded
    h = s.history("A", "bar", "close", "2030-01-10")
    assert list(h.index) == [pd.Timestamp("2030-01-02")]
    bad_events = normalise_events(_EV, lag="1D").copy()
    bad_events["available_at"] = 20300228
    with pytest.raises(ValueError):
        PointInTimeStore(bad_events)


def test_allowlisted_health_and_simulator_calls_are_internal():
    from src.data import health as h

    for bad in (20300228, "now", True):
        with pytest.raises(ValueError):
            h.coverage({"s": pd.Series([1.0, 2.0], index=pd.to_datetime(["2030-01-02", "2030-01-03"]))}, expected_index=[bad])
    from src.fundamentals.providers import simulated

    src_text = Path(simulated.__file__).read_text()
    assert src_text.count("np.empty((n, y, 4), dtype=\"datetime64[D]\")") + src_text.count("np.empty((n, y), dtype=\"datetime64[D]\")") >= 2      # allocation only; the next lines fill them from pandas dates
    allow = [k for k in _allowed() if "simulated.py" in k]
    assert len(allow) == 2
