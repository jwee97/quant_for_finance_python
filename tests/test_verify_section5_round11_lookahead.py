"""Section 5 round-11 independent verification (S05.1.03 observation / availability timestamps, S05.1.05 provenance and lineage, S05.1.07 historical universe membership).

The round-10 fix closed 57 pins by CLASS (shared helpers + an automatic probe). This file attacks what the class fix left unassessed: the automatic probe never probes integer ``lag`` / ``embargo`` / ``delay`` /
``horizon`` parameters (they are 'bar counts'), skips 957 of 1309 callables, and the parsers/guards look at pandas/numpy calls only. Written WITHOUT reusing the fixer's tests.

Part A passes (evidence): the previous verifier's 57 strict pins are decorator-only flipped; future-data mutation tests and process-time-zone independence of the stores; the holdout guard fails closed on missing cuts.
Part B holds strict ``xfail`` pins, one per defect found. Each was confirmed to FAIL for the stated reason (``pytest --runxfail``). When a fix lands, the pin XPASSes (strict) and must be flipped to a normal test.
Synthetic data only: no real holdout segment is read anywhere."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)                    # noqa: E731


# ============================================================================================================================ A. evidence that passes
def test_the_round10_pin_file_differs_from_the_verifier_commit_only_by_the_xfail_decorators():
    """The fixer flipped the previous verifier's strict pins; verify the flip is decorator-only (no assertion, parameter or fixture changed)."""
    f = "tests/test_verify_section5_round10_time.py"
    try:
        old = subprocess.run(["git", "show", f"720158e:{f}"], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("commit 720158e is not available in this clone")

    def strip(src):
        tree, removed = ast.parse(src), 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                keep = []
                for d in node.decorator_list:
                    if ast.unparse(d).startswith("XF("):
                        removed += 1
                        continue
                    keep.append(d)
                node.decorator_list = keep
        return ast.dump(tree), removed

    a, n_old = strip(old)
    b, n_new = strip((ROOT / f).read_text())
    assert n_old == 23 and n_new == 0 and a == b


def _events(n=8, start="2030-01-01", lag_days=1):
    from src.marketdata.store import COLUMNS
    ts = pd.date_range(start, periods=n)
    ev = pd.DataFrame({"timestamp": ts, "available_at": ts + pd.Timedelta(days=lag_days), "instrument_id": "X", "event_type": "bar", "close": np.arange(n) + 1.0, "revision": 0})
    for c in COLUMNS:
        if c not in ev:
            ev[c] = None if c in ("source", "vendor_timestamp", "curve_values", "reference_values") else np.nan
    ev["source"] = "s"
    return ev[COLUMNS]


def test_market_store_read_bars_before_the_cutoff_is_unchanged_when_later_bars_are_rewritten(tmp_path):
    from src.marketdata.storage import MarketStore

    def build(root, tail):
        st = MarketStore(root)
        idx = pd.date_range("2030-01-01", periods=96, freq="h", tz="UTC")
        close = np.arange(96) * 1.0
        close[48:] = tail
        k = st.key("p", "equity", "X", "hour", 1)
        st.upsert_bars(k, pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": close, "volume": 1.0}, index=idx))
        return st, k

    (a, ka), (b, kb) = build(tmp_path / "a", np.arange(48) * 1.0 + 48), build(tmp_path / "b", 9999.0)
    for end in ("2030-01-02 23:00", "2030-01-02", pd.Timestamp("2030-01-02 12:00", tz="Asia/Tokyo")):
        assert a.read_bars(ka, end=end).equals(b.read_bars(kb, end=end))


def test_security_master_resolution_before_a_rename_is_unchanged_by_the_later_rename(tmp_path):
    from src.fundamentals import security_master as sm
    from src.fundamentals.providers.base import CompanyProfile
    from src.fundamentals.store import FundamentalsStore

    def build(p, rename):
        s = FundamentalsStore(p)
        s.upsert_security(CompanyProfile("manual", "NASDAQ:FB", "FB", "FB Inc", exchange="NASDAQ", market="US", country="US", currency="USD"))
        sid = int(s.securities().iloc[0]["security_id"])
        if rename:
            sm.rename_ticker(s, sid, "META", "2022-06-09")
        return s

    a, b = build(tmp_path / "a.db", False), build(tmp_path / "b.db", True)
    for day in ("2019-01-02", "2022-06-08"):
        assert sm.resolve(a, "FB", as_of=day) == sm.resolve(b, "FB", as_of=day)
    assert sm.resolve(b, "META", as_of="2022-06-08")["security_id"] is None                       # the future name does not exist yet
    assert sm.resolve(b, "META", as_of="2022-06-09")["security_id"] is not None


def test_pit_store_and_bitemporal_store_do_not_depend_on_the_process_time_zone():
    code = textwrap.dedent("""
        import warnings; warnings.simplefilter('ignore')
        import pandas as pd
        from tests.test_verify_section5_round11_lookahead import _events
        from src.marketdata.store import PointInTimeStore
        from src.research.datalayer import BitemporalStore
        s = PointInTimeStore(_events())
        out = [s.latest('X', 'bar', q).close if s.latest('X', 'bar', q) is not None else None for q in ('2030-01-03', pd.Timestamp('2030-01-03 06:00', tz='Asia/Tokyo'), pd.Timestamp('2030-01-02 23:00', tz='America/New_York'))]
        b = BitemporalStore(); b.append('x', 'A', '2030-01-01', '2030-01-02', 1.0); b.append('x', 'A', '2030-01-01', '2030-06-01', 2.0)
        out += [b.as_of('x', None, k)['value'].tolist() for k in ('2030-03-01', pd.Timestamp('2030-06-01 08:00', tz='Asia/Tokyo'))]
        print(out)
    """)
    outs = {}
    for tz in ("UTC", "Asia/Tokyo", "America/New_York"):
        env = {**os.environ, "TZ": tz, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120)
        assert r.returncode == 0, r.stderr[-400:]
        outs[tz] = r.stdout.strip().splitlines()[-1]
    assert len(set(outs.values())) == 1, outs


def test_a_python_datetime_in_an_ambiguous_local_hour_is_read_by_its_fold():
    import datetime as dt
    import zoneinfo
    from src.utils.timeparse import as_timestamp
    z = zoneinfo.ZoneInfo("America/New_York")
    assert as_timestamp(dt.datetime(2030, 11, 3, 1, 30, tzinfo=z, fold=0), naive=True) == pd.Timestamp("2030-11-03 05:30")
    assert as_timestamp(dt.datetime(2030, 11, 3, 1, 30, tzinfo=z, fold=1), naive=True) == pd.Timestamp("2030-11-03 06:30")


@pytest.mark.parametrize("bad", [pd.NaT, "", float("nan"), "now", "garbage", True, 20300228, np.datetime64("NaT")], ids=repr)
def test_feature_ic_fails_closed_on_every_missing_or_unreadable_cut(bad, _dev):
    from src.ml import explainability as xp, research_controls as rc
    with pytest.raises(rc.HoldoutAccessError):
        xp.feature_ic(_dev.dataset, until=bad)


@pytest.fixture(scope="module")
def _dev(tmp_path_factory):
    from src.ml import experiments as xe, registry as rg
    from tests.ml_helpers import make_bundle
    from tests.test_ml_holdout_controls import BASE
    reg = rg.Registry(tmp_path_factory.mktemp("ml") / "ml")
    return xe.run_experiment(BASE, bundle=make_bundle(6, 1300, seed=21, alpha=1.0), registry=reg, explain=False, robustness=False, stop_after="validation")


@pytest.fixture(scope="module")
def _world(tmp_path_factory):
    from src.fundamentals.service import FundamentalsService
    svc = FundamentalsService(tmp_path_factory.mktemp("fund"))
    svc.load_simulated(n_companies=12, start_year=2012, end_year=2016, seed=5)
    return svc


# ============================================================================================================================ B. strict pins (one per defect)
# ---- B1 purge / embargo / label arithmetic accepts a negative count (a LOOK-AHEAD in the function whose job is to prevent it)
@pytest.mark.parametrize("kw", [{"embargo": -5}, {"horizon": -3}, {"lag": -3}], ids=lambda k: next(iter(k)))
@XF("round-11 finding (HIGH, S05.1.03 / purge): ml.intervals.eligible_for_fit(positions, lag, horizon, decision_pos, embargo) takes plain ints: embargo=-5 makes rows eligible for a fit whose labels END AFTER the decision "
    "(17 eligible with embargo 0, 22 with embargo -5; horizon=-3 gives 23, lag=-3 gives 21). Rows 18..22 have label_end 20..24 > decision_pos 20: a fit at position 20 trains on outcomes that are not yet realised. "
    "The round-10 probe never reaches it: 'lag', 'embargo' and an int 'horizon' are skipped as bar counts")
def test_eligible_for_fit_refuses_a_negative_count(kw):
    from src.ml.intervals import eligible_for_fit
    args = {"lag": 1, "horizon": 3, "embargo": 0, **kw}
    with pytest.raises(ValueError):
        eligible_for_fit(np.arange(30), args["lag"], args["horizon"], 20, embargo=args["embargo"])


@XF("round-11 finding (HIGH, S05.1.03): alphalab.ic.known_at(ic, horizon) = ic.shift(int(horizon)); a NEGATIVE horizon shifts the IC series BACKWARDS, so row t holds the IC of t+3: known_at(ic, -3).iloc[0] == 3.0 "
    "(the value of the future). The docstring says 'row t holds only what was known at t'; the probe skips it as a bar count")
def test_known_at_refuses_a_negative_horizon():
    from src.alphalab.ic import known_at
    with pytest.raises(ValueError):
        known_at(pd.Series(np.arange(10.0)), -3)


@pytest.mark.parametrize("lag,h", [(-1, 5), (1, -5)], ids=["lag=-1", "h=-5"])
@XF("round-11 finding (HIGH, S05.1.03 / label construction): ml.targets.forward_return(prices, h, lag) accepts lag=-1 (the label starts at the close BEFORE the decision: it contains the return of the decision day, "
    "already known) and h=-5 (a backward return mislabelled 'forward'); both return a normal frame")
def test_forward_return_refuses_a_negative_lag_or_horizon(lag, h):
    from src.ml.targets import forward_return
    px = pd.DataFrame({"A": np.arange(100, 140.0)}, index=pd.bdate_range("2030-01-02", periods=40))
    with pytest.raises(ValueError):
        forward_return(px, h, lag)


@pytest.mark.parametrize("where", ["alphalab.calibrate:forward_residual", "engine.strategies.ml:labels", "portfolio.engine.alpha:forward_returns", "signals.alpha_engine:forward_returns"])
@XF("round-11 finding (medium, S05.1.03 / label construction): four more 'forward' label builders accept horizon=-2 and return a BACKWARD window (portfolio.engine.alpha.forward_returns(R, -2) is NaN at the "
    "start and holds past returns at the end) with no refusal")
def test_forward_label_builders_refuse_a_negative_horizon(where):
    import importlib
    mod, fn = where.split(":")
    f = getattr(importlib.import_module("src." + mod), fn)
    idx = pd.bdate_range("2030-01-02", periods=120)
    rets = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (120, 3)), index=idx, columns=list("ABC"))
    arg = (1 + rets).cumprod()["A"] * 100 if fn == "labels" else rets
    with pytest.raises(ValueError):
        f(arg, -2)


@XF("round-11 finding (medium, S05.1.03 / purge): ops.cv.purged_kfold(n, n_splits, horizon, embargo) accepts horizon=-5 (and 0): the purge is switched off and 20 training rows whose 5-bar label overlaps the "
    "test fold are kept; a negative horizon is not a different horizon, it is an error")
def test_purged_kfold_refuses_a_negative_horizon():
    from src.ops.cv import purged_kfold
    with pytest.raises(ValueError):
        list(purged_kfold(100, 5, -5, 0))


@XF("round-11 finding (medium, S05.1.03): strategies.ml.MLRidge / MLTrees(embargo=-1) are built (and strategies.time_series.Momentum(skip=-1), CrossSectionalMomentum(skip=-1) ...): a negative embargo lets "
    "training rows whose labels end after the refit start into the fit (origin_pos + h + embargo <= start); constructors check nothing")
def test_strategy_constructors_refuse_a_negative_embargo():
    from src.strategies.ml import MLRidge
    with pytest.raises(ValueError):
        MLRidge(embargo=-1)


@XF("round-11 finding (medium, S05.1.03): fundamentals ResearchContext(store, entry_lag=-1) is not refused at all: the forward return of a signal then starts the day BEFORE the signal date "
    "(`entry = ctx.pos + ctx.entry_lag`), overlapping the returns the signal was computed from (documented rule: a signal is entered a day AFTER its date)")
def test_research_context_refuses_a_negative_entry_lag(_world):
    from src.fundamentals.research import ResearchContext, UniverseSpec
    try:
        ResearchContext(_world.store, UniverseSpec(), entry_lag=-1)
    except Exception as exc:                                                    # noqa: BLE001
        assert isinstance(exc, ValueError) and not type(exc).__name__ == "FundamentalsError", "the refusal comes from something else (store empty), not from entry_lag"
        return
    pytest.fail("entry_lag=-1 accepted")


# ---- B2 a missing instant is accepted (fail-open / silently empty) where the project's own round-7 rule says refuse
@pytest.mark.parametrize("bad", [pd.NaT, None, "", float("nan")], ids=repr)
@XF("round-11 finding (medium, S05.1.03 / fail-open): engine.orders.validate_order(order, inst, pos, ts) with ts NaT / None / '' / NaN returns '' (ACCEPTED) for an instrument that expired on 2030-01-10; with a "
    "real ts it returns 'X expired on 2030-01-10'. as_timestamp(ts) is not required=True, NaT > expiry is False, so every date check is skipped and the order passes")
def test_validate_order_refuses_a_missing_ts_instead_of_accepting_an_order_for_an_expired_instrument(bad):
    from src.engine.orders import Order, validate_order
    from src.instruments.base import Instrument
    inst = Instrument(instrument_id="X", expiry="2030-01-10")
    assert validate_order(Order("X", 10), inst, 0.0, "2030-02-01").startswith("X expired")
    try:
        got = validate_order(Order("X", 10), inst, 0.0, bad)
    except ValueError:
        return
    assert got != "", "an order for an expired instrument was accepted because its time was missing"


@pytest.mark.parametrize("bad", [pd.NaT, "", "garbage"], ids=repr)
@XF("round-11 finding (medium, S05.1.03): ml.monitoring.is_rebalance_day(date, 'monthly') with date=NaT returns True ('trade today': (NaT + BDay).month != NaT.month is True) and with '' / 'garbage' raises a raw "
    "TypeError (can only concatenate str, not BusinessDay); a missing date must not be a rebalance day")
def test_is_rebalance_day_refuses_a_missing_or_unreadable_date(bad):
    from src.ml.monitoring import is_rebalance_day
    with pytest.raises(ValueError):
        is_rebalance_day(bad, "monthly")


@pytest.mark.parametrize("bad", [pd.NaT, "", "garbage", "now"], ids=repr)
@XF("round-11 finding (medium, S05.1.05 lineage / journal): ml.realism.OrderBook.fill / amend / cancel -> _move() uses as_timestamp(ts, naive=True) without required=True: fill(.., ts=NaT / '') appends "
    "(NaT, 'partial', '') to the order history and changes the state; submit() requires the time, the transitions do not (same class as the round-10 Ledger._post fix)")
def test_order_book_fill_refuses_a_missing_time_and_leaves_the_order_unchanged(bad):
    from src.ml.realism import OrderBook
    b = OrderBook()
    o = b.submit("S", 10.0, "2030-01-01")
    before = (o.state, o.filled, list(o.history), set(o.fill_ids))
    with pytest.raises(ValueError):
        b.fill(o.order_id, "f1", 4.0, bad)
    assert (o.state, o.filled, list(o.history), set(o.fill_ids)) == before


@pytest.mark.parametrize("bad", [pd.NaT, None, "", float("nan")], ids=repr)
@pytest.mark.parametrize("method", ["member", "ticker_of", "security_of", "listed"])
@XF("round-11 finding (medium, S05.1.07): ml.realism.Membership.member / ticker_of / security_of / listed(.., date=NaT / None / '' / NaN) answer False / None ('nobody was a member') for a missing date, "
    "the very case the round-7 rule and UniverseHistory.members (which refuses it: 'a missing date must not read as nobody was a member') settled; the historical-universe query in the same package does not follow it")
def test_membership_refuses_a_missing_date(method, bad):
    from src.ml import realism as R
    m = R.Membership([R.Listing("S1", "AAA", pd.Timestamp("2030-01-01"), None)], "partial", {"S1": [(pd.Timestamp("2030-01-01"), pd.Timestamp("2030-06-01"))]})
    arg = "AAA" if method == "security_of" else "S1"
    with pytest.raises(ValueError):
        getattr(m, method)(arg, bad)


@XF("round-11 finding (low, S05.1.03): PaperBroker.fills(since=NaT / '' / NaN) returns an EMPTY frame (as_timestamp without required, `ts > NaT` is False) while since=None returns all fills: a missing bound is "
    "neither refused nor 'no bound'")
def test_paper_broker_fills_refuses_a_missing_since():
    from src.engine.broker import PaperBroker

    class L:
        def fills_frame(self):
            return pd.DataFrame({"ts": pd.to_datetime(["2030-01-02", "2030-06-01"]), "q": [1, 2]})

    class E:
        ledger = L()

    with pytest.raises(ValueError):
        PaperBroker(E()).fills(since=pd.NaT)


@XF("round-11 finding (low, S05.1.07): network.similarity.labels_as_of(dated, day=NaT / None / '') returns an EMPTY label set (no label 'in force') instead of refusing the missing day")
def test_labels_as_of_refuses_a_missing_day():
    from src.network.similarity import labels_as_of
    df = pd.DataFrame({"asset": ["x", "x"], "effective_from": pd.to_datetime(["2030-01-01", "2030-06-01"]), "label": ["a", "b"]})
    with pytest.raises(ValueError):
        labels_as_of(df, pd.NaT)


@XF("round-11 finding (low, S05.1.03): derivatives.synthetic.expiry_calendar(date=None / '' / NaN / np.datetime64('NaT')) raises a raw AttributeError ('NoneType' object has no attribute 'year') instead of the shared refusal")
def test_expiry_calendar_refuses_a_missing_date_with_a_value_error():
    from src.derivatives.synthetic import SyntheticMarketSpec, expiry_calendar
    with pytest.raises(ValueError):
        expiry_calendar(None, SyntheticMarketSpec())


@XF("round-11 finding (low, S05.1.03): store.appdb.AppDb.cache_put(.., ttl=nan) is accepted and the entry NEVER expires (expiry = now + nan, `expires < now` is False): cache_get returns it after any delay, "
    "while ttl=0.01 expires and ttl=-5 is dead on arrival")
def test_cache_put_refuses_a_nan_ttl(tmp_path):
    from src.store.appdb import AppDb
    d = AppDb(tmp_path / "a.db")
    with pytest.raises(ValueError):
        d.cache_put("k", "kk", "v", {"a": 1}, ttl=float("nan"))


# ---- B3 text dates in the fundamentals availability chain (the round-10 custom_observations class, other sinks)
def _cum(h1_filing):
    return {"Q1": {"value": 100, "period_end": "2023-03-31", "filing_date": "2023-05-05"}, "H1": {"value": 250, "period_end": "2023-06-30", "filing_date": h1_filing},
            "Q3YTD": {"value": 390, "period_end": "2023-09-30", "filing_date": "2023-11-03"}, "FY": {"value": 600, "period_end": "2023-12-31", "filing_date": "2024-02-20"}}


@XF("round-11 finding (HIGH, S05.1.03/.05 point-in-time): fundamentals.quarters.decumulate takes max() of the filing dates AS TEXT: with the H1 filing written '2023-8-4' (unpadded) the derived Q3 "
    "(Q3YTD filed 2023-11-03 less H1) gets available_from '2023-8-4' (text max picks '8' > '1'): the quarter is stamped public three months BEFORE its own input was filed, and derive(write=True) stores it so "
    "(ttm / panel then use it). '20230804' and 'garbage' are carried the same way (no parse, no refusal)")
def test_decumulate_orders_filing_dates_as_instants_not_as_text():
    from src.fundamentals import quarters
    try:
        q = quarters.decumulate(_cum("2023-8-4"))
    except ValueError:
        return
    assert pd.Timestamp(q["Q3"]["available_from"]) >= pd.Timestamp("2023-11-03"), q["Q3"]["available_from"]


@pytest.mark.parametrize("bad", ["garbage", "now", "2023-5-5", "20230505"], ids=repr)
@XF("round-11 finding (medium, S05.1.05): fundamentals.quarters.save_cumulative(.., period_end, filing_date) INSERTs the raw text into ytd_observations (garbage, 'now', '2023-5-5', '20230505' are stored "
    "as the availability date); derive(write=True) then copies it into financial_periods.filing_date and PeriodTables later fails far from the cause (ValueError: time data 'garbage' does not match format). "
    "A fix may refuse the value or store it as ISO text; it may not store it as written")
def test_save_cumulative_refuses_or_normalises_an_unreadable_filing_date(bad, tmp_path):
    from src.fundamentals import quarters
    from src.fundamentals.providers.base import CompanyProfile
    from src.fundamentals.store import FundamentalsStore
    s = FundamentalsStore(tmp_path / "f.db")
    s.upsert_security(CompanyProfile("manual", "us:Q", "QQQ", "Q Inc", exchange="US", market="US", country="US", currency="USD"))
    sid = int(s.securities().iloc[0]["security_id"])
    try:
        quarters.save_cumulative(s, sid, "revenue", 2023, "Q1", "2023-03-31", 10, "USD", bad)
    except ValueError:
        return
    with s.db.transaction() as c:
        stored = c.execute("SELECT filing_date FROM ytd_observations").fetchone()[0]
    assert stored == "2023-05-05" and bad in ("2023-5-5", "20230505"), f"stored as written: {stored!r}"


@pytest.mark.parametrize("day", ["1990-01-01", "0500-01-01", pd.NaT], ids=repr)
@XF("round-11 finding (HIGH, S05.1.03/.05 look-ahead, an evasion of the parse guard): fundamentals.lineage.valuation_inputs(ctx, sid, date) does `ctx.dates[ctx.dates.get_indexer([as_timestamp(date)], method='pad')[0]]`; "
    "a date BEFORE the first panel date (or NaT) gives index -1 = the LAST date: valuation_inputs(ctx, sid, '1990-01-01') answers with the 2017-12-29 price and market capitalisation. screen.run refuses the same case "
    "('the latest date is never used as a fallback')")
def test_valuation_inputs_never_falls_back_to_the_latest_date(day, _world):
    from src.fundamentals import lineage
    from src.fundamentals.research import ResearchContext, UniverseSpec
    ctx = ResearchContext(_world.store, UniverseSpec())
    ctx.market_cap()
    sid = ctx.ids[0]
    assert ctx.dates[0] > pd.Timestamp("2000-01-01")
    last = lineage.valuation_inputs(ctx, sid, str(ctx.dates[-1])[:10])
    try:
        got = lineage.valuation_inputs(ctx, sid, day)
    except ValueError:
        return
    assert got["date"] != last["date"] and not got.get("available"), f"answered with the latest date {got['date']}"


# ---- B4 holdout guard: present but not bounded
@XF("round-11 finding (medium, S05.1.05 / holdout): ml.explainability.feature_ic(ds, until=...) refuses a MISSING cut but accepts ANY date: until='2300-01-01' (or the last dataset date) reads the reserved "
    "test and forward outcomes of a development-only dataset without an evaluation context; the feature ranking changes (validation end 2018-10-09 vs far future: different top features, synthetic bundle). "
    "The guard checks that a cut exists, not that it lies inside the development period")
def test_feature_ic_until_beyond_the_validation_end_is_refused_or_clamped(_dev):
    from src.ml import explainability as xp, research_controls as rc
    seg = _dev.report["segments"]["plan"]
    vend = seg["validation"]["end"]
    ref = xp.feature_ic(_dev.dataset, until=vend)
    try:
        late = xp.feature_ic(_dev.dataset, until="2300-01-01")
    except (rc.HoldoutAccessError, ValueError):
        return
    assert late.equals(ref), "until beyond the development period reads protected outcomes"


# ---- B5 records validated field by field, never jointly
@XF("round-11 finding (medium, S05.1.03 / temporal validation): validation.walk_forward.Fold(0, train_start, train_end, test_start, test_end) is built with train_end 2022-12-31 AFTER test_start 2022-01-01 "
    "(overlapping train and test); @time_fields checks that each field is an instant, never their order, while ml.realism.Timeline does refuse the unordered case")
def test_fold_refuses_a_train_window_that_reaches_into_the_test_window():
    from src.validation.walk_forward import Fold
    T = pd.Timestamp
    with pytest.raises(ValueError):
        Fold(0, T("2020-01-01"), T("2022-12-31"), T("2022-01-01"), T("2023-12-31"))


@XF("round-11 finding (low-medium, S05.1.03): derivatives.backtest.StrategyContext(date=2030-01-03, history=<series through 2030-01-10>) is accepted although the field is documented 'underlying close up to and "
    "including date'; the record validates `date` alone, so a context can hand a strategy 7 days of the future")
def test_strategy_context_refuses_a_history_that_extends_beyond_its_date():
    from src.derivatives.backtest import StrategyContext
    h = pd.Series(np.arange(10.0), index=pd.date_range("2030-01-01", periods=10))
    with pytest.raises(ValueError):
        StrategyContext(pd.Timestamp("2030-01-03"), pd.DataFrame(), 1.0, h, {}, 0.0, 1.0, 1.0, {})


# ---- B6 time zone of the clock that signs tokens
@XF("round-11 finding (low-medium, S05.1.03; security-relevant): webapp.authz._utc_text(now) does `t.astimezone(timezone.utc)`: for a NAIVE datetime Python assumes the PROCESS local zone, so the same naive `now` "
    "gives 2030-01-01T12:00:00Z under TZ=UTC and 2030-01-01T03:00:00Z under TZ=Asia/Tokyo; issue_token / verify_token (token expiry) built from a naive now are zone dependent. Every other time entry refuses or fixes "
    "naive/aware; this clock does not (the server passes an aware now: an internal misuse, not a remote one)")
def test_the_token_clock_refuses_a_naive_datetime_or_is_zone_independent():
    code = "import datetime as d; from src.webapp.authz import _utc_text; print(_utc_text(d.datetime(2030,1,1,12,0)))"
    outs = set()
    for tz in ("UTC", "Asia/Tokyo"):
        env = {**os.environ, "TZ": tz, "PYTHONPATH": str(ROOT)}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=60)
        outs.add(r.stdout.strip() if r.returncode == 0 else "REFUSED")
    assert outs == {"REFUSED"} or len(outs) == 1, outs
