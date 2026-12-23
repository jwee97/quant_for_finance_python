"""Section 5 round-10 independent verification (S05.1.03 / S05.1.05 / S05.1.07 after the round-9 class fixes, commit 535f544).

Written by the round-10 verifier, who did not write the fix. Sections:
A. Evidence that passes: the 33 round-9 pins are gone with only their decorators removed (checked by diff, not here); future-data mutation tests (rewrite everything after the as-of date and prove the
   answer before it is unchanged) for BitemporalStore, PitUniverse, PointInTimeStore and the DuckDB PitStore (under three process time zones); MarketStore.read_bars time-zone independence.
B. Strict xfail pins for the defects found with NEW probes (each reason names the finding and its severity). A fix turns a pin into XPASS = failure, so the pin has to be removed with the fix.
   Check the pins fail on the tip with `pytest --runxfail` and that nothing else in this file fails."""
from __future__ import annotations

import datetime as dt
import os
import signal
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)                    # noqa: E731
ROOT = Path(__file__).resolve().parent.parent


# ============================================================================================================================ A. evidence that passes
def _events(n=8, start="2030-01-01", lag_days=1):
    ts = pd.date_range(start, periods=n)
    from src.marketdata.store import COLUMNS

    ev = pd.DataFrame({"timestamp": ts, "available_at": ts + pd.Timedelta(days=lag_days), "instrument_id": "X", "event_type": "bar", "close": np.arange(n) + 1.0, "revision": 0})
    for c in COLUMNS:
        if c not in ev:
            ev[c] = None if c in ("source", "vendor_timestamp", "curve_values", "reference_values") else np.nan
    ev["source"] = "s"
    return ev[COLUMNS]


def test_point_in_time_store_answers_before_the_cutoff_do_not_change_when_the_future_is_rewritten():
    from src.marketdata.store import PointInTimeStore

    ev = _events()
    a = PointInTimeStore(ev)
    mutated = ev.copy()
    late = mutated["available_at"] > pd.Timestamp("2030-01-05")
    mutated.loc[late, "close"] = 9999.0
    mutated.loc[late, "timestamp"] = mutated.loc[late, "timestamp"] + pd.Timedelta(days=30)
    b = PointInTimeStore(mutated)
    for ts in pd.date_range("2030-01-01", "2030-01-05", freq="12h"):
        la, lb = a.latest("X", "bar", ts), b.latest("X", "bar", ts)
        assert (la is None) == (lb is None) and (la is None or la.close == lb.close)
        assert a.history("X", "bar", "close", ts).equals(b.history("X", "bar", "close", ts))


def test_bitemporal_store_snapshot_hash_before_the_cutoff_is_unchanged_by_later_revisions_and_later_valid_times():
    from src.research.datalayer import BitemporalStore

    s = BitemporalStore()
    for i, v in enumerate((1.0, 2.0, 3.0)):
        s.append("x", "A", f"2030-01-0{i + 1}", f"2030-01-0{i + 2}", v)
    before = {k: s.snapshot("x", k)["sha256"] for k in ("2030-01-02", "2030-01-03", "2030-01-04")}
    s.append("x", "A", "2030-01-02", "2031-01-01", 99.0)                      # a late restatement of an old value
    s.append("x", "A", "2032-01-01", "2032-01-02", 5.0)                       # a later valid time
    assert before == {k: s.snapshot("x", k)["sha256"] for k in before}
    assert s.as_of("x", None, "2031-06-01")["value"].tolist() == [1.0, 99.0, 3.0]


def test_pit_universe_decision_reading_before_the_cutoff_is_unchanged_by_late_knowledge_and_future_events():
    from src.research.universe_pit import PitUniverse

    def build(extra):
        u = PitUniverse("t")
        u.declare_coverage("2020-01-01", "complete")
        u.record("AAA", "add", "2020-01-01")
        u.record("BBB", "add", "2020-06-01")
        u.record("AAA", "delist", "2021-06-01")
        if extra:
            u.record("BBB", "remove", "2020-03-01", known="2030-01-01")          # known 10 years late and retro-dated before BBB was added
            u.record("CCC", "add", "2025-01-01")
            u.record("AAA", "add", "2020-01-01", known="2031-01-01")             # a correction recorded much later
        return u

    dates = pd.DatetimeIndex(list(pd.date_range("2020-01-01", "2021-12-31", freq="30D")) + [pd.Timestamp("2020-12-01"), pd.Timestamp("2021-12-01")]).sort_values()
    a, _ = build(False).eligible(dates, ["AAA", "BBB", "CCC"], as_known="decision")
    b, _ = build(True).eligible(dates, ["AAA", "BBB", "CCC"], as_known="decision")
    assert a.equals(b)
    assert not a.loc["2021-12-01", "AAA"] and a.loc["2020-12-01", "AAA"]


def test_pit_universe_incomplete_history_is_flagged_never_inferred_from_the_present():
    from src.research.universe_pit import PitUniverse, UniverseHistoryError

    u = PitUniverse("t")
    u.record_snapshot(["AAA", "BBB"], "2024-01-01")                          # a snapshot of TODAY's constituents says nothing about 2015
    frame, rep = u.eligible(pd.date_range("2015-01-01", periods=3), ["AAA", "BBB"])
    assert not frame.to_numpy().any() and rep["hindsight_risk"] and rep["complete_for_all_dates"] is False
    with pytest.raises(UniverseHistoryError):
        u.eligible(pd.date_range("2015-01-01", periods=3), ["AAA"], strict=True)


def test_pit_store_duckdb_answer_does_not_depend_on_the_process_time_zone(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    from tests.test_verify_section5_round6_time import _pit_dir

    d = _pit_dir(tmp_path)
    code = textwrap.dedent(f"""
        import warnings; warnings.simplefilter('ignore')
        from src.fundamentals.pitstore import PitStore
        import pandas as pd
        st = PitStore({str(d)!r})
        print([len(st.as_of('2030-02-15 06:00')), st.as_of('2030-02-15 13:00')['value'].tolist(), st.as_of(pd.Timestamp('2030-02-15 06:00', tz='Asia/Tokyo'))['value'].tolist(), st.as_of('2030-06-02')['value'].tolist()])
    """)
    outs = {}
    for tz in ("UTC", "Asia/Tokyo", "America/New_York"):
        env = {**os.environ, "TZ": tz, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120)
        assert r.returncode == 0, r.stderr[-400:]
        outs[tz] = r.stdout.strip().splitlines()[-1]
    assert len(set(outs.values())) == 1, outs


def test_market_store_read_bars_does_not_depend_on_the_process_time_zone(tmp_path):
    code = textwrap.dedent(f"""
        import warnings; warnings.simplefilter('ignore')
        import numpy as np, pandas as pd
        from src.marketdata.storage import MarketStore
        st = MarketStore({str(tmp_path)!r})
        idx = pd.date_range('2030-01-01', periods=72, freq='h', tz='UTC')
        f = pd.DataFrame({{'open': 1.0, 'high': 1.0, 'low': 1.0, 'close': np.arange(72) * 1.0, 'volume': 1.0}}, index=idx)
        k = st.key('p', 'equity', 'X', 'hour', 1); st.upsert_bars(k, f)
        r = [len(st.read_bars(k, start=a, end=b)) for a, b in (('2030-01-01T05:00', '2030-01-02'), (pd.Timestamp('2030-01-01 05:00', tz='Asia/Tokyo'), None), (None, pd.Timestamp('2030-01-01 19:00', tz='America/New_York')))]
        print(r)
    """)
    outs = {}
    for tz in ("UTC", "Asia/Tokyo", "America/New_York"):
        env = {**os.environ, "TZ": tz, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120)
        assert r.returncode == 0, r.stderr[-400:]
        outs[tz] = r.stdout.strip().splitlines()[-1]
    assert len(set(outs.values())) == 1, outs


# ============================================================================================================================ B. strict pins
SMALL_YEARS = ["0500-01-01", "0099-01-01", "0999-12-31"]


@XF("round-10 finding (medium, S05.1.03/.05): BitemporalStore stores and compares times as TEXT built with strftime('%Y'), which is NOT zero-padded on Linux for years below 1000 ('0500' -> '500'), so '500-01-01T..' sorts AFTER "
    "'2030-..': as_of(known_at='0500-01-01') returns the value known only in June 2030 (look-ahead), valid_from='0500-01-01' returns nothing; years 0100-0199 and above 1000 are right. parse_time accepts the year, nothing refuses it")
@pytest.mark.parametrize("year_text", SMALL_YEARS)
def test_bitemporal_as_of_with_a_three_digit_year_does_not_return_data_known_later(year_text):
    from src.research.datalayer import BitemporalStore

    s = BitemporalStore()
    s.append("x", "A", "2030-01-01", "2030-01-02", 1.0)
    s.append("x", "A", "2030-01-01", "2030-06-01", 2.0)
    assert s.as_of("x", None, year_text).empty and s.all_revisions("x", None, year_text).empty and s.snapshot("x", year_text)["rows"] == 0


@XF("round-10 finding (medium, S05.1.03): MarketStore._bound formats an intraday bound with strftime('%Y') (unpadded below year 1000): read_bars(start='0500-01-01') on hourly bars returns NO rows (the bound sorts after "
    "every 20xx stamp) and read_bars(end='0500-01-01') returns EVERY row (all of them 'before year 500': look-ahead); daily bars are right (str(date))")
def test_market_store_intraday_bounds_with_a_three_digit_year(tmp_path):
    from src.marketdata.storage import MarketStore

    st = MarketStore(tmp_path)
    idx = pd.date_range("2030-01-01", periods=48, freq="h", tz="UTC")
    st.upsert_bars(st.key("p", "equity", "X", "hour", 1), pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx))
    k = st.key("p", "equity", "X", "hour", 1)
    assert len(st.read_bars(k, start="0500-01-01")) == 48 and len(st.read_bars(k, end="0500-01-01")) == 0


@XF("round-10 finding (low, S05.1.03): MarketStore.read_bars END of intraday bars: only a 10-character string counts as 'a bare date' (whole day included), so end='2030-01-01' returns 24 hourly bars but end='20300101', "
    "'2030-1-1', '2030-01' and '2030' return only the midnight bar; the same date, four spellings, two answers (conservative, not a look-ahead, but the documented rule is 'a bare date string names the whole day')")
@pytest.mark.parametrize("spelling", ["20300101", "2030-1-1"])
def test_market_store_end_bare_date_spellings_agree(tmp_path, spelling):
    from src.marketdata.storage import MarketStore

    st = MarketStore(tmp_path)
    idx = pd.date_range("2030-01-01", periods=48, freq="h", tz="UTC")
    k = st.key("p", "equity", "X", "hour", 1)
    st.upsert_bars(k, pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx))
    assert len(st.read_bars(k, end=spelling)) == len(st.read_bars(k, end="2030-01-01")) == 24


@XF("round-10 finding (medium, S05.1.07): the BitemporalStore small-year text comparison reaches the universe: PitUniverse.eligible(known_at='0500-01-01') (or '0999-12-31') answers with a security whose membership was "
    "KNOWN only in 2025 (an add dated 2020-06-01 recorded 2025-01-01 is a member 'as known in year 500'), the as-known universe is defeated; known_at='2021-01-01' is right")
@pytest.mark.parametrize("year_text", ["0500-01-01", "0999-12-31"])
def test_pit_universe_known_at_with_a_three_digit_year_does_not_show_later_knowledge(year_text):
    from src.research.universe_pit import PitUniverse

    u = PitUniverse("t")
    u.declare_coverage("2020-01-01", "complete")
    u.record("AAA", "add", "2020-01-01")
    u.record("BBB", "add", "2020-06-01", known="2025-01-01")
    frame, _ = u.eligible(pd.DatetimeIndex(["2021-01-01"]), ["AAA", "BBB"], known_at=year_text)
    assert frame.iloc[0].to_dict() == {"AAA": False, "BBB": False} or not frame.loc["2021-01-01", "BBB"]


def _registry():
    from src.instruments.options import make_option
    from src.instruments.registry import InstrumentRegistry

    return InstrumentRegistry([make_option("AAA", "2020-06-21", "call", 100.0), make_option("AAA", "2031-06-21", "call", 100.0)])


@XF("round-10 finding (medium, S05.1.03): InstrumentRegistry.active(NaT / None / '') returns EVERY instrument including the one that expired in 2020 (NaT > expiry is False for all), expiring(NaT, ..) silently returns []; the "
    "round-7 rule 'a missing instant is refused where it used to mean everything' was applied to FXBook and UniverseHistory but not here")
@pytest.mark.parametrize("missing", [pd.NaT, None, ""], ids=repr)
def test_registry_active_refuses_a_missing_instant(missing):
    reg = _registry()
    with pytest.raises(ValueError):
        reg.active(missing)


@XF("round-10 finding (medium, S05.1.03): Instrument.is_expired / has_expired_by / Option.time_to_expiry accept NaT / None / '' / NaN: is_expired(NaT) is False ('still alive'), time_to_expiry(NaT) is NaN, so a missing "
    "decision instant reads as 'the contract is live'; Future.is_tradable / days_to_expiry / FutureChain.active share the as_timestamp(ts) without required=True")
@pytest.mark.parametrize("missing", [pd.NaT, None, ""], ids=repr)
def test_instrument_expiry_predicates_refuse_a_missing_instant(missing):
    from src.instruments.options import make_option

    o = make_option("AAA", "2020-06-21", "call", 100.0)
    for call in (o.is_expired, o.has_expired_by, o.time_to_expiry):
        with pytest.raises(ValueError):
            call(missing)


@XF("round-10 finding (low-medium, S05.1.03): a timezone-aware instant raises a raw TypeError ('Cannot compare tz-naive and tz-aware timestamps') from Instrument.is_expired / has_expired_by / time_to_expiry and "
    "InstrumentRegistry.active / expiring, although the contract says aware input is converted to its naive-UTC equivalent (25 other parameters were fixed in round 6)")
def test_instrument_expiry_predicates_accept_an_aware_instant_as_its_naive_utc_equivalent():
    from src.instruments.options import make_option

    o = make_option("AAA", "2030-06-21", "call", 100.0)
    aware = pd.Timestamp("2030-06-21 05:00", tz="Asia/Tokyo")                  # 2030-06-20 20:00 UTC
    assert o.is_expired(aware) == o.is_expired(pd.Timestamp("2030-06-20 20:00"))
    assert _registry().active(aware) == _registry().active(pd.Timestamp("2030-06-20 20:00"))


@XF("round-10 finding (HIGH, S05.1.03/S05.1.05, same class as the round-7 FXBook fix): SignalRegistry.as_of(name, NaT / None / '') returns the LATEST cross-section: k.loc[:as_timestamp(date)] with NaT is the whole "
    "series (look-ahead of the entire history); a timezone-aware date raises a raw TypeError")
@pytest.mark.parametrize("missing", [pd.NaT, None, ""], ids=repr)
def test_signal_registry_as_of_refuses_a_missing_date(tmp_path, missing):
    from src.alphalab.registry import SignalRegistry

    r = SignalRegistry(tmp_path)
    r.register("s", pd.DataFrame(np.arange(10.0).reshape(5, 2), index=pd.date_range("2030-01-01", periods=5), columns=["A", "B"]))
    with pytest.raises(ValueError):
        r.as_of("s", missing)


@XF("round-10 finding (HIGH, S05.1.03 / research-integrity control): ml.explainability.feature_ic guards the protected test/forward outcomes by requiring `until` (or an evaluation context), but "
    "`wide_y.loc[: as_timestamp(until)]` with until=NaT / '' / NaN is the WHOLE series, so the diagnostic reads every date with no HoldoutAccessError and no access-ledger entry (1049 of 1049 dates measured on a synthetic bundle; "
    "no real holdout was touched)")
@pytest.mark.parametrize("missing", [pd.NaT, "", float("nan")], ids=repr)
def test_feature_ic_refuses_a_missing_until(missing, tmp_path):
    from src.ml import experiments as xe, explainability as xp, registry as rg, research_controls as rc
    from tests.ml_helpers import make_bundle
    from tests.test_ml_holdout_controls import BASE

    reg = rg.Registry(tmp_path / "ml")
    dev = xe.run_experiment(BASE, bundle=make_bundle(6, 1300, seed=21, alpha=1.0), registry=reg, explain=False, robustness=False, stop_after="validation")
    with pytest.raises((ValueError, rc.HoldoutAccessError)):
        xp.feature_ic(dev.dataset, until=missing)


@XF("round-10 finding (medium, S05.1.03): EventQueue.push(NaT / None / '' / NaN, ...) stores as_timestamp(ts).value = NaT.value = -9223372036854775808: the event is scheduled before everything else and is processed FIRST; "
    "the engine event queue is the one place whose ordering IS the point-in-time contract (SimulationClock and EventLog.add were fixed in round 8, the queue was not)")
@pytest.mark.parametrize("missing", [pd.NaT, None, ""], ids=repr)
def test_event_queue_push_refuses_a_missing_instant(missing):
    from src.engine.events import EventQueue

    q = EventQueue()
    q.push("2030-06-01", "market")
    with pytest.raises(ValueError):
        q.push(missing, "market")
    assert len(q) == 1


@XF("round-10 finding (medium, S05.1.03): fundamentals.security_master._day is a hand-written reader (`str(d)[:10] if d else today`) outside the shared parser: resolve(as_of='now' / NaT / True / 'garbage' / 20300228) "
    "is answered (as a text comparison: 'now' and 'garbage' sort after every date, so the security resolves to its LATEST name), an interval '2021-01-04/2030-01-01' is read as its first date, '2020-01-01 and' is read; "
    "rename_ticker(effective=20220609) stores the compact text '20220609' as valid_from (sorts after every ISO date)")
@pytest.mark.parametrize("bad", ["now", pd.NaT, True, "garbage", 20300228, "2021-01-04/2030-01-01"], ids=repr)
def test_security_master_resolve_refuses_a_bad_as_of(tmp_path, bad):
    from src.fundamentals import security_master as sm
    from src.fundamentals.providers.base import CompanyProfile
    from src.fundamentals.store import FundamentalsStore

    s = FundamentalsStore(tmp_path / "f.db")
    s.upsert_security(CompanyProfile("manual", "NASDAQ:FB", "FB", "FB Inc", exchange="NASDAQ", market="US", country="US", currency="USD"))
    sid = int(s.securities().iloc[0]["security_id"])
    sm.rename_ticker(s, sid, "META", "2022-06-09")
    with pytest.raises(ValueError):
        sm.resolve(s, "FB", as_of=bad)


@XF("round-10 finding (HIGH, S05.1.05/S15 point-in-time): FundamentalsStore.custom_observations(as_of=..) compares the RAW text `avail > as_of`: as_of='garbage', 'now', '' and a non-padded '2030-5-1' (May 1, before the "
    "2030-05-15 filing) return the figure that was public only on 2030-05-15 (look-ahead); a Timestamp / NaT / int raises a raw TypeError instead of being parsed")
@pytest.mark.parametrize("as_of", ["garbage", "now", "2030-5-1"], ids=repr)
def test_custom_observations_as_of_is_parsed_not_compared_as_text(tmp_path, as_of):
    from src.fundamentals.providers.base import CompanyProfile
    from src.fundamentals.store import FundamentalsStore

    s = FundamentalsStore(tmp_path / "f.db")
    s.upsert_security(CompanyProfile("manual", "NASDAQ:A", "A", "A Inc", exchange="NASDAQ", market="US", country="US", currency="USD"))
    sid = int(s.securities().iloc[0]["security_id"])
    with s.db.transaction() as c:
        c.execute("INSERT INTO custom_observations (security_id, metric_code, label, value, period_end, filing_date, confirmed_at, created_at) VALUES (?,?,?,?,?,?,?,?)", (sid, "m", "l", 1.0, "2030-03-31", "2030-05-15", "x", "x"))
    try:
        got = s.custom_observations(as_of=as_of)
    except ValueError:
        return                                                         # refusing is a fix; returning the figure is the look-ahead
    assert got == []


@XF("round-10 finding (low-medium, S05.1.03): PointInTimeStore.latest / history / price / slice with a year outside the nanosecond range ('2300-01-01', '1500-01-01', '0500-01-01') raise a raw OverflowError "
    "('Cannot convert Timestamp to nanoseconds without overflow'), not the ValueError family of the contract (parse_time accepts such years); an HTTP route using them answers 500 instead of 400")
@pytest.mark.parametrize("year_text", ["2300-01-01", "1500-01-01"])
def test_point_in_time_store_far_years_are_answered_or_refused_with_a_value_error(year_text):
    from src.marketdata.store import PointInTimeStore

    s = PointInTimeStore(_events())
    try:
        r = s.latest("X", "bar", year_text)
    except ValueError:
        return
    assert (r is not None) == (year_text > "2030")


@XF("round-10 finding (low-medium, S05.1.03): PointInTimeStore.history(n=0) returns EVERY observation (`not len(obs) <= n` then `order[-0:]` is the whole array), n=-3 returns the LAST 3 and n=-1 all but the first: a zero "
    "or negative limit is read as a different limit (the round-9 class 'a zero limit is a limit, not no limit' fixed for ages and tolerances); n=True is read as 1")
@pytest.mark.parametrize("n", [0, -3])
def test_history_zero_or_negative_n_is_not_a_different_limit(n):
    from src.marketdata.store import PointInTimeStore

    s = PointInTimeStore(_events())
    try:
        got = s.history("X", "bar", "close", "2030-01-10", n=n)
    except ValueError:
        return
    assert len(got) == 0


@XF("round-10 finding (low, S05.1.03): PointInTimeStore.history parses `since` AFTER the instrument lookup (latest/history/price/fixing parse `ts` first, round 6): history('UNKNOWN', .., since='garbage') and any call whose "
    "ts precedes the first event return an empty Series instead of refusing the bad `since`; the same call for a known instrument refuses a number or NaT")
def test_history_validates_since_before_the_lookup():
    from src.marketdata.store import PointInTimeStore

    s = PointInTimeStore(_events())
    with pytest.raises(ValueError):
        s.history("UNKNOWN", "bar", "close", "2030-01-10", since="garbage")
    with pytest.raises(ValueError):
        s.history("X", "bar", "close", "2029-01-01", since="garbage")


def _ledger():
    from src.instruments.registry import InstrumentRegistry
    from src.ledger.ledger import Ledger

    return Ledger(InstrumentRegistry([]), "USD", {"USD": 1000.0}, start="2030-01-01")


@XF("round-10 finding (medium, S05.1.05 lineage / journal): Ledger._post adds the cash movement to self.cash BEFORE it validates `ts` (as_timestamp(ts, required=True) is the line after): post_cashflow(ts='garbage' / NaT / 'now') "
    "raises, but cash has already moved (1000 -> 1005) and no journal entry exists, so cash no longer equals the sum of the journal (the accounting identity the ledger enforces)")
@pytest.mark.parametrize("bad", ["garbage", pd.NaT, "now"], ids=repr)
def test_ledger_post_cashflow_with_a_bad_time_leaves_the_ledger_unchanged(bad):
    led = _ledger()
    before = (dict(led.cash), len(led.journal), led.ts)
    with pytest.raises(ValueError):
        led.post_cashflow(bad, "interest", "USD", 5.0)
    assert (dict(led.cash), len(led.journal), led.ts) == before


@XF("round-10 finding (low-medium, S05.1.05): the ledger stores a timezone-AWARE timestamp as given (journal entry ts '2030-01-02 00:00:00+09:00' next to naive ones, Ledger.ts becomes aware), so a journal mixes aware and "
    "naive instants and to_frame().ts is an object column; the contract says aware input is converted to naive UTC (observation: the journal also accepts a ts EARLIER than the previous entry, 2020 after 2030, which only "
    "SimulationClock refuses; not pinned)")
def test_ledger_journal_instants_are_naive_utc():
    led = _ledger()
    led.post_cashflow(pd.Timestamp("2030-01-02", tz="Asia/Tokyo"), "interest", "USD", 5.0)
    assert all(e.ts.tzinfo is None for e in led.journal) and led.journal[-1].ts == pd.Timestamp("2030-01-01 15:00")


@pytest.mark.parametrize("text,seconds", [("1 30min", 90 * 60), ("1 5D", 86400), ("2 30m", 120 * 60)])
@XF("round-10 finding (low-medium, S05.1.03): parse_duration reads whitespace between two numbers as a thousands separator: '1 30min' is 130 minutes (2:10:00), '1 5D' is 15 days, '2 30m' is 230 minutes: a "
    "lag written as 'one 30-minute' is silently ten times wrong (the round-9 class 'a silently misread duration'; '1 000s' is 1000 s)")
def test_parse_duration_refuses_two_numbers_separated_by_a_space(text, seconds):
    from src.utils.timeparse import parse_duration

    try:
        got = parse_duration(text)
    except ValueError:
        return
    assert got.total_seconds() == seconds, f"{text!r} read as {got}"


@pytest.mark.parametrize("text", ["99:99:99", "00:75:00", "00:00:75", "1:75:00"])
@XF("round-10 finding (low, S05.1.03): the round-9 fix range-checks only the 'D HH:MM:SS' form; the bare 'HH:MM:SS' form still goes to pandas, which accepts minutes and seconds above 59: '00:75:00' is 1:15:00, "
    "'99:99:99' is 4 days 04:40:39, '1:75:00' is 2:15:00 (the same class as the pinned '1 99:99:99', one spelling away)")
def test_parse_duration_range_checks_the_bare_clock_form(text):
    from src.utils.timeparse import parse_duration

    with pytest.raises(ValueError):
        parse_duration(text)


@XF("round-10 finding (low-medium, S05.1.03): parse_duration(np.timedelta64(1)) (a GENERIC-unit timedelta64, which is a bare number) is read as ONE NANOSECOND: the round-6 rule 'a bare number is refused because "
    "pd.Timedelta(1) is one nanosecond, so lag=1 meant no delay (look-ahead)' is bypassed by np.timedelta64(86400) (86 microseconds); DataContract.publication_lag and every lag/age entry go through this function")
def test_parse_duration_refuses_a_generic_unit_timedelta64():
    from src.utils.timeparse import parse_duration

    with pytest.raises(ValueError):
        parse_duration(np.timedelta64(86400))


@XF("round-10 finding (low, S05.1.03): trailing garbage that dateutil treats as a 'jump' word is accepted by every parse entry: parse_time('2030-01-01 and' / '2030-01-01 of' / '2030-01-01 th' / '2030-01-01 ad') is "
    "2030-01-01 while '2030-01-01x' and '2030-01-01 garbage' are refused; the bare word 'and' even passes the interval check (it only catches two dates)")
@pytest.mark.parametrize("text", ["2030-01-01 and", "2030-01-01 of", "2030-01-01 th"])
def test_parse_time_refuses_trailing_jump_words(text):
    from src.utils.timeparse import parse_time

    with pytest.raises(ValueError):
        parse_time(text)


@XF("round-10 finding (low, S05.1.03): as_datetime_index(np.array([['now']])) (a 2-D string array) skips every guard and returns the WALL CLOCK; [['today','2030-01-01']] and [['10:30']] (today at 10:30) and "
    "[['2030-01-01/2030-02-01']] (2030-01-01 20:30 at offset -01:00) are likewise read; time_index / time_list / as_datetime refuse the same array")
@pytest.mark.parametrize("value", [[["now"]], [["10:30"]], [["2030-01-01/2030-02-01"]]], ids=repr)
def test_as_datetime_index_refuses_a_two_dimensional_text_array(value):
    from src.utils.timeparse import as_datetime_index

    with pytest.raises(ValueError):
        as_datetime_index(np.array(value))


class _Alarm(Exception):
    pass


@XF("round-10 finding (low, S05.1.03): TradingCalendar.add_business_days(day, n) has no cap on n: n=10**9 spins for minutes (measured > 30 s) in a Python loop instead of refusing; business_days(start, end) with end='9999-12-31' "
    "takes 24 s and returns 2,000,689 days; only the HTTP calendar route caps the span (3660 days). The round-9 fix bounded the SEARCH for one business day (ten years), not the count requested")
def test_add_business_days_refuses_an_absurd_count_quickly():
    from src.instruments.calendars import get_calendar

    def boom(*_):
        raise _Alarm()

    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(8)
    try:
        with pytest.raises(ValueError):
            get_calendar("US").add_business_days("2030-01-02", 10**9)
    except _Alarm:
        pytest.fail("add_business_days(n=10**9) did not return within 8 s")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
