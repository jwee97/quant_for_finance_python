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


@_xf("READ-GAP (FX): FxRateBook.convert / rate / to_base / amount_to_base / base_rate / converter take the valuation instant `at` and answer from the rates PUBLIC at it, so `at` decides look-ahead exactly like a "
     "known_at. A zone-less clock time ('2024-01-02 10:00') is accepted and read as UTC; for a Tokyo user 10:00 is 01:00Z and the 09:00Z rate would be used 8 hours before it existed. The write side "
     "(FxRateBook.add valid_time / available_at) refuses the same text; the read side does not. POST /api/datacontracts/fx `at` inherits it.")
@pytest.mark.parametrize("method", ["convert", "rate", "to_base", "amount_to_base", "base_rate", "converter"])
@pytest.mark.parametrize("at", [ZL, pd.Timestamp(ZL), np.datetime64("2024-01-02T10:00")])
def test_pin_a_zone_less_clock_valuation_instant_is_refused_by_every_fx_read(method, at):
    U, b = _book()
    pol = U.StalePolicy("refuse")
    call = {"convert": lambda: b.convert(U.Money(100, "EUR"), "USD", at, pol), "rate": lambda: b.rate("EUR", "USD", at, pol), "to_base": lambda: b.to_base(U.Money(100, "EUR"), at, pol),
            "amount_to_base": lambda: b.amount_to_base(100, "EUR", at, pol), "base_rate": lambda: b.base_rate("EUR", at, pol), "converter": lambda: b.converter(at, pol)}[method]
    with pytest.raises(ValueError):
        call()


@_xf("READ-GAP (FX route): POST /api/datacontracts/fx `at` is parsed by _date (any clock text) and handed to the unguarded library read, so a zone-less '2024-01-02 10:00' is a 200 that values the "
     "portfolio at 10:00 UTC. Same text as available_at is a 400.")
def test_pin_the_fx_route_refuses_a_zone_less_clock_valuation_instant():
    from src.webapp.api import ApiError
    from src.webapp.datacontracts_api import DataContractsApi
    body = {"base": "USD", "rates": [{"currency": "EUR", "valid_time": "2024-01-02T00:00:00Z", "base_per_unit": 1.1, "available_at": "2024-01-02T09:00:00Z"}],
            "policy": {"mode": "refuse", "fresh_within_hours": 24, "max_age_hours": 120}, "convert": {"amount": 100, "from": "EUR", "to": "USD"}}
    assert DataContractsApi().fx({**body, "at": ZONED})["conversion"]["amount_out"] == pytest.approx(110.0)                 # control: the zoned form works
    with pytest.raises(ApiError):
        DataContractsApi().fx({**body, "at": ZL})


# ---------------------------------------------------------------------------------------------------------------------------------------------- BitemporalStore.history valid_time
@_xf("READ-GAP: BitemporalStore.history(series, entity, valid_time) is the one public read left out of the round-18 read gate. A zone-less clock valid_time is read as UTC (the same argument of "
     "append() is refused with 'valid_time: ... has no zone', and valid_from / valid_to of as_of are refused). It returns the revisions of the wrong period or none, silently. The bitemporal "
     "route's history query inherits it.")
def test_pin_history_refuses_a_zone_less_clock_valid_time():
    from src.research import datalayer as dl
    s = dl.BitemporalStore()
    s.append("x", "e", ZONED, "2024-01-02T11:00:00Z", 1.0)
    assert len(s.history("x", "e", ZONED)) == 1                                                                   # control
    with pytest.raises(dl.DataLayerError):
        s.history("x", "e", ZL)


@_xf("READ-GAP (API): the history query of POST /api/data/layer/bitemporal accepts a zone-less clock valid_time (200) although append refuses it.")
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


@_xf("READ-GAP: adjust_prices(known_at=...) 'the adjustment a researcher had on that day' takes a zone-less clock known_at ('2024-01-02 10:00') and reads it as UTC; it decides which corporate actions "
     "are visible (ex_date and recorded_at <= known_at), i.e. look-ahead, and is not gated like every other known_at. POST /api/data/layer/adjust inherits it.")
def test_pin_adjust_prices_refuses_a_zone_less_clock_known_at():
    from src.research import datalayer as dl
    close, act = _close_and_actions("2024-01-02T09:00:00Z")
    assert dl.adjust_prices(close, act, "2024-01-02T10:00:00Z")["factor"].tolist() == [0.5, 1.0]                  # control (zoned works)
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(close, act, ZL)


@_xf("VECTOR-GAP: the `recorded_at` column of the corporate-action frame is the knowledge time of each action (an action counts only when recorded_at <= known_at). A zone-less clock "
     "'2024-01-02 10:00' in it is read as UTC with no refusal, unlike the available_at column of align_asof. A wrong zone makes an action look known hours earlier than it was.")
def test_pin_adjust_prices_refuses_a_zone_less_clock_recorded_at_column():
    from src.research import datalayer as dl
    close, act = _close_and_actions("2024-01-02T09:00:00Z")
    assert dl.adjust_prices(close, act, "2024-01-03T00:00:00Z")["factor"].tolist() == [0.5, 1.0, 1.0]            # control
    close, act = _close_and_actions(ZL)
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(close, act, "2024-01-03T00:00:00Z")


@_xf("READ-GAP (API): POST /api/data/layer/adjust accepts a zone-less clock known_at (200).")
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


@_xf("READ-GAP: PitUniverse.eligible / coverage_on gate known_at (round 18) but not the DATES. In as_known='decision' mode each date is the decision INSTANT: a record counts when known <= that instant. "
     "A zone-less clock date ('2016-01-05 10:00' as text, a naive intraday DatetimeIndex) is read as UTC, so a Tokyo 10:00 (= 01:00Z) is read 9 hours late and a security announced at 08:00Z is a member "
     "of a decision taken at 01:00Z. POST /api/datacontracts/universe query.dates inherits it. (A date alone is unaffected.)")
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


@_xf("API-REFUSES-THE-DOCUMENTED-FORM: the universe card labels known_at '(a time of day needs a zone: Z or +00:00)', but POST /api/datacontracts/universe parses known_at with _date, which returns a NAIVE "
     "Timestamp, and the library gate then refuses that as 'a naive datetime with a clock time has no zone' - for '2015-06-05T10:00:00Z' and '+09:00' as well. A time-of-day knowledge limit with an explicit "
     "zone cannot be used at all, and the refusal text blames a zone the user gave (an unmapped DataLayerError, not the route's own 400 wording).")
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


@_xf("READ-GAP: marketdata.store.PointInTimeStore.latest / history take the decision instant `ts` (the engine's no-look-ahead read) through parse_time only: a zone-less clock time ('2024-01-02 11:00') is "
     "read as UTC with no refusal, unlike BitemporalStore.as_of and the DuckDB PitStore.as_of. A zone-less Tokyo 11:00 (= 02:00Z) would see the 10:00Z revision.")
@pytest.mark.parametrize("method", ["latest", "history"])
def test_pin_point_in_time_store_refuses_a_zone_less_clock_decision_time(method):
    from src.marketdata.store import PointInTimeStore
    st = PointInTimeStore(_events())
    assert st.latest("A", "bar", "2024-01-02T11:00:00Z").close == 1.0                                                  # control
    f = (lambda: st.latest("A", "bar", "2024-01-02 11:00")) if method == "latest" else (lambda: st.history("A", "bar", "close", "2024-01-02 11:00"))
    with pytest.raises(ValueError):
        f()


# ---------------------------------------------------------------------------------------------------------------------------------------------- MarketStore.read_bars
@_xf("READ-GAP: MarketStore.read_bars(start, end) for an INTRADAY key reads a zone-less clock bound ('2024-01-02 10:00') as UTC, silently (a Tokyo user's end='16:00' includes 9 hours of future bars). "
     "The bound decides which observations a backtest sees, like every read the round-18 gate covers.")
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
@_xf("READ-GAP: quality_score(as_of=...) takes a zone-less clock as_of ('2024-01-02 10:00') as UTC; the freshness verdict is then relative to the wrong instant.")
def test_pin_quality_score_refuses_a_zone_less_clock_as_of():
    from src.research import datalayer as dl
    fr = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    dl.quality_score(fr, "x", as_of=ZONED)                                                                            # control
    with pytest.raises(dl.DataLayerError):
        dl.quality_score(fr, "x", as_of=ZL)


# ---------------------------------------------------------------------------------------------------------------------------------------------- DuckDB PitStore under threads
@_xf("CONCURRENCY (silent wrong answer): ONE fundamentals.PitStore shared by threads returns ANOTHER thread's rows (a 2030-02-15T06:00Z query - when nothing is public - returned the 110.0 figure that is "
     "public only from 2030-06-01) or raises ResourceInUseException / TypeError, because every call shares one non-thread-safe DuckDB connection (`self._con.execute(sql).df()`). A point-in-time store "
     "that can answer with later-vintage data under concurrent use is a look-ahead path. Needs a lock or a cursor per call. Per-thread stores are correct (control).")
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
@_xf("IMMUTABLE-VERSION-UNREADABLE: DatasetVersions.commit accepts a frame whose datetime COLUMN has second resolution (numpy datetime64[s], a normal dtype in pandas 3) and returns a manifest, but "
     "verify() reports 'content hash differs from the manifest' and load() raises 'failed its integrity check' for the version it just committed: the hash is taken before the frame is written "
     "and the stored file does not round-trip to the same hash. ns, us and ms columns, and every index unit, round-trip. A committed version that cannot be read back is a broken immutable-version "
     "guarantee (S05.1.04/.05).")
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


@_xf("IDENTITY-DEPENDS-ON-REPRESENTATION: the same instants held in a datetime64 column of unit ns, us, ms or s get FOUR different content hashes (frame_hash of the column differs, while the same instants in "
     "an INDEX hash identically), so DatasetVersions.commit makes four versions of one dataset. In pandas 3 pd.to_datetime(text) infers us for plain text and ns for nine-digit fractions, so the "
     "version identity depends on how a frame was parsed, and a provenance content_hash computed on one route will not match the other (a false 'dataset mutated').")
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


@_xf("TEXT-READ-AS-MISSING: the text '1677-09-21T00:12:43.145224192Z' (the instant whose nanosecond count is pandas' NaT sentinel) is refused by parse_time and time_list, but as_datetime and time_index "
     "return NaT for it, i.e. a stated time silently becomes a MISSING time (time_index without required=True keeps NaT as a legal value). A stated instant must be read or refused, never missing.")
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
@_xf("GATE-GAP (contracts): Provenance.observed_through / available_through are gated (round 18) but the OTHER side of the same look-ahead comparison, the contracts' own `as_of` (DataSnapshot, "
     "AlphaForecast, ...), is not: a zone-less clock as_of ('2024-01-05 12:00') is read as UTC. A Tokyo forecast stamped '2024-01-05 20:00' (= 11:00Z, BEFORE the data's 12:00Z availability) is read "
     "as 20:00Z and ACCEPTED, so the look-ahead check passes the very leak it exists to catch. POST /api/datacontracts/validate inherits it.")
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
@_xf("RAW-ERRORS: the round-18 dataset-name validator refuses '..', 'a/b', '' and non-identifier text with DataLayerError, but a 300-character identifier passes it and dies in the file system "
     "(OSError 'File name too long'), and a non-string name (5, b'x') dies with a raw TypeError ('argument of type int is not iterable'). Each should be the domain error every other bad name gets.")
@pytest.mark.parametrize("name", ["x" * 300, 5, b"x"])
def test_pin_the_dataset_name_validator_gives_a_domain_error_for_overlong_and_non_string_names(tmp_path, name):
    from src.research import datalayer as dl
    v = dl.DatasetVersions(tmp_path)
    frame = pd.DataFrame({"a": [1.0]})
    assert v.commit("x" * 100, frame, known_at="2024-01-05T00:00:00Z")["name"] == "x" * 100                          # control: a long but legal identifier works
    with pytest.raises(dl.DataLayerError):
        v.commit(name, frame, known_at="2024-01-05T00:00:00Z")


# ---------------------------------------------------------------------------------------------------------------------------------------------- align_asof and datetime resolution
@_xf("RESOLUTION-DEPENDENT: align_asof, the cross-market availability alignment behind POST /api/data/layer/align, raises pandas' MergeError ('incompatible merge keys datetime64[us, UTC] and "
     "datetime64[ns, UTC]') whenever the availability column's datetime unit differs from the decision times' unit (it works only when both are the same: 4 of 16 unit pairs). A frame read from "
     "parquet or numpy at ns (pandas 2 default, every numpy datetime64[ns] array) cannot be aligned to decision times given as text (us), and an EMPTY decision list fails the same way. A merge key must be "
     "normalised to one unit before the merge; the answer must not depend on the unit.")
@pytest.mark.parametrize("unit", ["ns", "ms", "s"])
def test_pin_align_asof_gives_the_same_answer_whatever_the_datetime_unit_of_the_availability_column(unit):
    from src.research import datalayer as dl
    av = pd.to_datetime(["2024-01-02T10:00:00Z", "2024-01-02T12:00:00Z"])
    ref = dl.align_asof({"a": pd.DataFrame({"available_at": av, "value": [1.0, 2.0]})}, ["2024-01-02T11:00:00Z", "2024-01-03T00:00:00Z"])
    assert ref["a"].tolist() == [1.0, 2.0]                                                                             # control (matching units)
    got = dl.align_asof({"a": pd.DataFrame({"available_at": av.astype(f"datetime64[{unit}, UTC]"), "value": [1.0, 2.0]})}, ["2024-01-02T11:00:00Z", "2024-01-03T00:00:00Z"])
    assert got["a"].tolist() == [1.0, 2.0]
