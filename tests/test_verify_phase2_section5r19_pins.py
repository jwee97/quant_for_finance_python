"""Section 5 round 19 (independent verifier): strict-xfail pins for defects found by a fresh attack that reuses no earlier harness. Each pin is a defect that is still present on this tree and
flips (XPASS strict = failure of the suite) the day it is fixed; controls (no xfail) show the same operation works with an explicit zone, so a pin cannot pass by refusing everything.

Principle being applied (the one round 18 itself states): a zone-less CLOCK time handed to a point-in-time read or to a vector stamp is read as UTC and can make a datum look known hours earlier
than it was (a Tokyo 10:00 is 01:00 UTC). Round 18 gated that for BitemporalStore reads, FeatureStore, PitUniverse.known_at, align_asof, DuckDB PitStore and the bitemporal route. These are the
remaining instants of the same kind. Synthetic data only."""
from __future__ import annotations

import threading
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.simplefilter("ignore")

ZL = "2024-01-02 10:00"                       # a zone-less clock time
ZONED = "2024-01-02T10:00:00Z"


def _xf(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


# ---------------------------------------------------------------------------------------------------------------------------------------------- FX at (S05.1.10 + S05.1.03)
def _book():
    from src.research import units as U
    b = U.FxRateBook("USD")
    b.add("EUR", "2024-01-02T00:00:00Z", 1.1, "2024-01-02T09:00:00Z")
    return U, b


def test_control_fx_conversion_with_an_explicit_zone_reads_the_rate_public_at_that_instant():
    U, b = _book()
    pol = U.StalePolicy("refuse")
    assert b.convert(U.Money(100, "EUR"), "USD", ZONED, pol).amount_out == pytest.approx(110.0)
    with pytest.raises(U.FxUnavailable):                                  # 08:00Z is before the 09:00Z availability
        b.convert(U.Money(100, "EUR"), "USD", "2024-01-02T08:00:00Z", pol)


@pytest.mark.parametrize("method", ["convert", "rate", "to_base", "amount_to_base", "base_rate", "converter"])
@pytest.mark.parametrize("at", [ZL, pd.Timestamp(ZL), np.datetime64("2024-01-02T10:00")])
def test_pin_a_zone_less_clock_valuation_instant_is_refused_by_every_fx_read(method, at):
    U, b = _book()
    pol = U.StalePolicy("refuse")
    call = {"convert": lambda: b.convert(U.Money(100, "EUR"), "USD", at, pol), "rate": lambda: b.rate("EUR", "USD", at, pol), "to_base": lambda: b.to_base(U.Money(100, "EUR"), at, pol),
            "amount_to_base": lambda: b.amount_to_base(100, "EUR", at, pol), "base_rate": lambda: b.base_rate("EUR", at, pol), "converter": lambda: b.converter(at, pol)}[method]
    with pytest.raises(ValueError):
        call()


def test_pin_the_fx_route_refuses_a_zone_less_clock_valuation_instant():
    from src.webapp.api import ApiError
    from src.webapp.datacontracts_api import DataContractsApi
    body = {"base": "USD", "rates": [{"currency": "EUR", "valid_time": "2024-01-02T00:00:00Z", "base_per_unit": 1.1, "available_at": "2024-01-02T09:00:00Z"}],
            "policy": {"mode": "refuse", "fresh_within_hours": 24, "max_age_hours": 120}, "convert": {"amount": 100, "from": "EUR", "to": "USD"}}
    assert DataContractsApi().fx({**body, "at": ZONED})["conversion"]["amount_out"] == pytest.approx(110.0)                 # control: the zoned form works
    with pytest.raises(ApiError):
        DataContractsApi().fx({**body, "at": ZL})


# ---------------------------------------------------------------------------------------------------------------------------------------------- BitemporalStore.history valid_time
def test_pin_history_refuses_a_zone_less_clock_valid_time():
    from src.research import datalayer as dl
    s = dl.BitemporalStore()
    s.append("x", "e", ZONED, "2024-01-02T11:00:00Z", 1.0)
    assert len(s.history("x", "e", ZONED)) == 1                                                                   # control
    with pytest.raises(dl.DataLayerError):
        s.history("x", "e", ZL)


def test_pin_the_bitemporal_route_history_refuses_a_zone_less_clock_valid_time():
    from src.webapp.api import ApiError
    from src.webapp.datalayer_api import DataLayerApi
    rec = [{"entity": "US", "valid_time": ZONED, "known_time": "2024-01-02T11:00:00Z", "value": 1}]
    A = DataLayerApi()
    assert len(A.bitemporal({"records": rec, "query": {"kind": "history", "entity": "US", "valid_time": ZONED}})["revisions"]) == 1
    with pytest.raises(ApiError):
        A.bitemporal({"records": rec, "query": {"kind": "history", "entity": "US", "valid_time": ZL}})


# ---------------------------------------------------------------------------------------------------------------------------------------------- adjust_prices
def _close_and_actions(recorded_at):
    close = pd.Series([10.0, 11.0, 12.0], index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    act = pd.DataFrame({"ex_date": ["2024-01-02"], "kind": ["split"], "value": [2.0], "recorded_at": [recorded_at]})
    return close, act


def test_pin_adjust_prices_refuses_a_zone_less_clock_known_at():
    from src.research import datalayer as dl
    close, act = _close_and_actions("2024-01-02T09:00:00Z")
    assert dl.adjust_prices(close, act, "2024-01-02T10:00:00Z")["factor"].tolist() == [0.5, 1.0]                  # control (zoned works)
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(close, act, ZL)


def test_pin_adjust_prices_refuses_a_zone_less_clock_recorded_at_column():
    from src.research import datalayer as dl
    close, act = _close_and_actions("2024-01-02T09:00:00Z")
    assert dl.adjust_prices(close, act, "2024-01-03T00:00:00Z")["factor"].tolist() == [0.5, 1.0, 1.0]            # control
    close, act = _close_and_actions(ZL)
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(close, act, "2024-01-03T00:00:00Z")


def test_pin_the_adjust_route_refuses_a_zone_less_clock_known_at():
    from src.webapp.api import ApiError
    from src.webapp.datalayer_api import DataLayerApi
    body = {"dates": ["2024-01-01", "2024-01-02", "2024-01-03"], "close": [10, 11, 12], "actions": [{"ex_date": "2024-01-02", "kind": "split", "value": 2}]}
    A = DataLayerApi()
    assert A.adjust({**body, "known_at": ZONED})["rows"][0]["factor"] == 0.5
    with pytest.raises(ApiError):
        A.adjust({**body, "known_at": ZL})


# ---------------------------------------------------------------------------------------------------------------------------------------------- PitUniverse decision dates
def _universe():
    from src.research.universe_pit import PitUniverse
    u = PitUniverse("u")
    u.record("BBB", "add", "2016-01-01T00:00:00Z", "2016-01-05T15:00:00Z")
    u.declare_coverage("2010-01-01T00:00:00Z", "complete")
    return u


def test_control_decision_mode_membership_with_an_explicit_zone_follows_the_instant():
    u = _universe()
    assert bool(u.eligible(["2016-01-05T14:59:00Z"], ["BBB"], as_known="decision")[0].iloc[0, 0]) is False
    assert bool(u.eligible(["2016-01-05T15:00:00Z"], ["BBB"], as_known="decision")[0].iloc[0, 0]) is True


@pytest.mark.parametrize("dates", [["2016-01-05 10:00"], pd.DatetimeIndex(["2016-01-05 10:00"])])
def test_pin_decision_mode_refuses_zone_less_clock_dates(dates):
    u = _universe()
    with pytest.raises(ValueError):
        u.eligible(dates, ["BBB"], as_known="decision")
    with pytest.raises(ValueError):
        u.coverage_on(dates, as_known="decision")


# ---------------------------------------------------------------------------------------------------------------------------------------------- universe route: explicit zone known_at
def _uni_body(known_at):
    return {"events": [{"security": "AAA", "kind": "add", "effective": "2010-01-01"}, {"security": "AAA", "kind": "remove", "effective": "2015-06-01", "known": "2015-06-10"}],
            "query": {"dates": ["2015-06-05"], "securities": ["AAA"], "known_at": known_at}}


def test_control_the_universe_route_accepts_a_date_known_at_and_refuses_a_zone_less_clock_one_as_a_400():
    from src.webapp.api import ApiError
    from src.webapp.datacontracts_api import DataContractsApi
    r = DataContractsApi().universe(_uni_body("2015-06-05"))
    assert r["kind"] == "datacontracts_universe"
    with pytest.raises(Exception):
        DataContractsApi().universe(_uni_body("2015-06-05 10:00"))


@pytest.mark.parametrize("known_at", ["2015-06-05T10:00:00Z", "2015-06-05T10:00:00+09:00"])
def test_pin_the_universe_route_accepts_a_time_of_day_known_at_that_carries_a_zone(known_at):
    from src.webapp.datacontracts_api import DataContractsApi
    r = DataContractsApi().universe(_uni_body(known_at))
    assert r["kind"] == "datacontracts_universe"


# ---------------------------------------------------------------------------------------------------------------------------------------------- PointInTimeStore (engine decision-time read)
def _events():
    from src.marketdata.events import COLUMNS
    ev = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-02 09:00", "2024-01-02 09:00"]), "available_at": pd.to_datetime(["2024-01-02 10:00", "2024-01-02 12:00"]),
                       "instrument_id": ["A", "A"], "event_type": ["bar", "bar"], "close": [1.0, 2.0], "revision": [0, 1]})
    for c in COLUMNS:
        if c not in ev:
            ev[c] = np.nan if c not in ("vendor_timestamp", "curve_values", "reference_values", "source") else None
    return ev


@pytest.mark.parametrize("method", ["latest", "history"])
def test_pin_point_in_time_store_refuses_a_zone_less_clock_decision_time(method):
    from src.marketdata.store import PointInTimeStore
    st = PointInTimeStore(_events())
    assert st.latest("A", "bar", "2024-01-02T11:00:00Z").close == 1.0                                                  # control
    f = (lambda: st.latest("A", "bar", "2024-01-02 11:00")) if method == "latest" else (lambda: st.history("A", "bar", "close", "2024-01-02 11:00"))
    with pytest.raises(ValueError):
        f()


# ---------------------------------------------------------------------------------------------------------------------------------------------- MarketStore.read_bars
def test_pin_read_bars_refuses_a_zone_less_clock_bound_on_intraday_bars(tmp_path):
    from src.marketdata.storage import MarketStore
    ms = MarketStore(tmp_path)
    k = ms.key("p", "equity", "X", "minute")
    idx = pd.DatetimeIndex(["2024-01-02 10:00", "2024-01-02 11:00"]).tz_localize("UTC")
    ms.upsert_bars(k, pd.DataFrame({"close": [1.0, 2.0]}, index=idx))
    assert len(ms.read_bars(k, start="2024-01-02T10:30:00Z")) == 1                                                    # control
    with pytest.raises(ValueError):
        ms.read_bars(k, start=ZL)
    with pytest.raises(ValueError):
        ms.read_bars(k, end=ZL)


# ---------------------------------------------------------------------------------------------------------------------------------------------- quality_score as_of
def test_pin_quality_score_refuses_a_zone_less_clock_as_of():
    from src.research import datalayer as dl
    fr = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    dl.quality_score(fr, "x", as_of=ZONED)                                                                            # control
    with pytest.raises(dl.DataLayerError):
        dl.quality_score(fr, "x", as_of=ZL)


# ---------------------------------------------------------------------------------------------------------------------------------------------- DuckDB PitStore under threads
def test_pin_a_shared_pit_store_gives_every_thread_its_own_answer():
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import tempfile
    from tests.test_verify_section5_round6_time import _pit_dir
    from src.fundamentals.pitstore import PitStore
    d = _pit_dir(tempfile.mkdtemp())
    exp = {"2030-02-15T06:00:00Z": [], "2030-02-15T13:00:00Z": [100.0], "2030-06-02T00:00:00Z": [110.0]}
    bad: list = []

    def run(store):
        try:
            for _ in range(40):
                for k, v in exp.items():
                    got = store.as_of(k)["value"].tolist()
                    if got != v:
                        bad.append((k, got))
                        return
        except Exception as e:   # noqa: BLE001
            bad.append(type(e).__name__)

    own = [threading.Thread(target=lambda: run(PitStore(d))) for _ in range(6)]                                         # control: one store per thread is correct
    [t.start() for t in own]
    [t.join() for t in own]
    assert not bad, bad
    shared = PitStore(d)
    ts = [threading.Thread(target=run, args=(shared,)) for _ in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not bad, bad[:3]


# ---------------------------------------------------------------------------------------------------------------------------------------------- dataset identity and datetime resolution (pandas 3)
def test_pin_a_committed_version_with_a_second_resolution_datetime_column_verifies_and_loads(tmp_path):
    from src.research import datalayer as dl
    v = dl.DatasetVersions(tmp_path)
    base = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00", "2024-01-03 10:00"]), "a": [1.0, 2.0]})
    ok = base.copy()
    ok["t"] = ok["t"].astype("datetime64[ms]")
    m = v.commit("ctl", ok, known_at="2024-01-05T00:00:00Z")
    assert v.verify("ctl", m["version"])["ok"]                                                                       # control: ms round-trips
    f = base.copy()
    f["t"] = f["t"].astype("datetime64[s]")
    m = v.commit("sec", f, known_at="2024-01-05T00:00:00Z")
    assert v.verify("sec", m["version"])["ok"]
    assert len(v.load("sec", m["version"])) == 2


def test_pin_the_content_hash_of_a_datetime_column_does_not_depend_on_its_resolution():
    from src.ml.provenance import frame_hash
    base = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00", "2024-01-03 10:00"]), "a": [1.0, 2.0]})
    hs = set()
    for u in ("ns", "us", "ms", "s"):
        f = base.copy()
        f["t"] = f["t"].astype(f"datetime64[{u}]")
        hs.add(frame_hash(f)["sha256"])
    assert len(hs) == 1, hs


def test_control_the_content_hash_of_a_datetime_index_does_not_depend_on_its_resolution_and_distinct_instants_stay_distinct():
    from src.ml.provenance import frame_hash
    base = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    hs = set()
    for u in ("ns", "us", "ms", "s"):
        f = base.copy()
        f.index = f.index.astype(f"datetime64[{u}]")
        hs.add(frame_hash(f)["sha256"])
    assert len(hs) == 1
    a = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00:00.000000001"]), "a": [1.0]})
    b = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00:00.000000002"]), "a": [1.0]})
    assert frame_hash(a)["sha256"] != frame_hash(b)["sha256"]


def test_pin_a_time_text_is_never_silently_read_as_missing():
    from src.utils import timeparse as tp
    text = "2024-01-02T10:00:00Z"
    assert not pd.isna(tp.time_index([text])[0])                                                                       # control
    sentinel = "1677-09-21T00:12:43.145224192Z"
    for f in (lambda: tp.as_datetime(sentinel), lambda: tp.time_index([sentinel])[0]):
        try:
            r = f()
        except ValueError:
            continue
        assert not pd.isna(r), "stated instant read as NaT"


# ---------------------------------------------------------------------------------------------------------------------------------------------- contract as_of
@pytest.mark.parametrize("kind", ["DataSnapshot", "AlphaForecast"])
def test_pin_a_contract_as_of_refuses_a_zone_less_clock_time(kind):
    from src.research import contracts as C
    P = C.Provenance(source="platform", content_hash="abc", available_through="2024-01-05T12:00:00Z")

    def make(as_of):
        if kind == "DataSnapshot":
            return C.DataSnapshot(snapshot_id="s", as_of=as_of, universe=("X",), fields=("c",), provenance=P)
        return C.AlphaForecast(asset="A", as_of=as_of, horizon_days=5, value=0.01, unit="simple_return", model_version="m", provenance=P, uncertainty_sd=0.02, assumptions=("x",))
    assert make("2024-01-05T12:00:00Z")                                                                               # control: explicit zone accepted
    with pytest.raises(C.ContractError):
        make("2024-01-05 20:00")                                                                  # a zone-less clock time: not an instant


# ---------------------------------------------------------------------------------------------------------------------------------------------- dataset-name validator
@pytest.mark.parametrize("name", ["x" * 300, 5, b"x"])
def test_pin_the_dataset_name_validator_gives_a_domain_error_for_overlong_and_non_string_names(tmp_path, name):
    from src.research import datalayer as dl
    v = dl.DatasetVersions(tmp_path)
    frame = pd.DataFrame({"a": [1.0]})
    assert v.commit("x" * 100, frame, known_at="2024-01-05T00:00:00Z")["name"] == "x" * 100                          # control: a long but legal identifier works
    with pytest.raises(dl.DataLayerError):
        v.commit(name, frame, known_at="2024-01-05T00:00:00Z")


# ---------------------------------------------------------------------------------------------------------------------------------------------- align_asof and datetime resolution
@pytest.mark.parametrize("unit", ["ns", "ms", "s"])
def test_pin_align_asof_gives_the_same_answer_whatever_the_datetime_unit_of_the_availability_column(unit):
    from src.research import datalayer as dl
    av = pd.to_datetime(["2024-01-02T10:00:00Z", "2024-01-02T12:00:00Z"])
    ref = dl.align_asof({"a": pd.DataFrame({"available_at": av, "value": [1.0, 2.0]})}, ["2024-01-02T11:00:00Z", "2024-01-03T00:00:00Z"])
    assert ref["a"].tolist() == [1.0, 2.0]                                                                             # control (matching units)
    got = dl.align_asof({"a": pd.DataFrame({"available_at": av.astype(f"datetime64[{unit}, UTC]"), "value": [1.0, 2.0]})}, ["2024-01-02T11:00:00Z", "2024-01-03T00:00:00Z"])
    assert got["a"].tolist() == [1.0, 2.0]
