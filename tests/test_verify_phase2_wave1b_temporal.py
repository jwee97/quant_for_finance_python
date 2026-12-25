"""Independent verification (wave 1b) of the canonical temporal contract (ADR-0001, P24.08.01/P24.02.02/P24.05.01 prerequisite) and its read-only bridges.

Written from docs/temporal_contract.md and the row criteria, not from the implementers' tests. Every check has its own reference implementation here.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import random
import subprocess
import sys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.dataplatform import temporal as T
from src.dataplatform.temporal import RAWSTORE, STRICT, TemporalError, TemporalRecord, as_of, normalise_utc, replay_views
from src.research import temporal_bridge as B
from src.research.datalayer import BitemporalStore

ROOT = Path(__file__).resolve().parents[1]
BASE = pd.Timestamp("2026-01-05T00:00:00Z")
PROFILE = settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))


def ts(h: float) -> pd.Timestamp:
    return BASE + pd.Timedelta(hours=h)


# ---------------------------------------------------------------------------------------------------------------- ordering table (written from the doc, section 2)
TABLE = [("event_time", "publication_time"), ("publication_time", "receipt_time"), ("publication_time", "available_time"), ("receipt_time", "known_time"),
         ("receipt_time", "ingestion_time"), ("publication_time", "revision_time")]
RAW_TABLE = [("publication_time", "receipt_time"), ("publication_time", "available_time"), ("receipt_time", "ingestion_time")]


@pytest.mark.parametrize("earlier,later", TABLE)
def test_strict_profile_refuses_each_inverted_pair_and_accepts_equal_and_ordered(earlier, later):
    ok = TemporalRecord(**{earlier: ts(1), later: ts(2)})
    assert ok.violations(STRICT) == []
    assert TemporalRecord(**{earlier: ts(1), later: ts(1)}).violations(STRICT) == []        # non-strict
    bad = TemporalRecord(**{earlier: ts(2), later: ts(1)})
    assert len(bad.violations(STRICT)) == 1
    with pytest.raises(TemporalError):
        bad.validate(STRICT)
    # one millisecond is enough
    assert TemporalRecord(**{earlier: ts(1) + pd.Timedelta(milliseconds=1), later: ts(1)}).violations(STRICT)


def test_known_le_available_only_with_a_declared_latency_policy():
    r = dict(known_time=ts(5), available_time=ts(4))
    assert TemporalRecord(**r).violations(STRICT) == []
    assert TemporalRecord(**r, latency_policy="available = known").violations(STRICT)
    assert TemporalRecord(known_time=ts(4), available_time=ts(5), latency_policy="x").violations(STRICT) == []


def test_absent_fields_are_not_checked_and_never_filled():
    r = TemporalRecord(event_time=ts(1))
    assert r.violations(STRICT) == [] and r.carried() == ("event_time",)
    assert r.publication_time is None and r.available_time is None
    r2 = r.replace(publication_time=ts(3))
    assert r2.available_time is None and r2.receipt_time is None and r2.known_time is None
    assert not r2.visible_at(ts(100))                         # fail closed: no available_time -> never visible


def test_valid_interval_rules():
    assert TemporalRecord(valid_time=ts(1), valid_end=ts(2)).violations(STRICT) == []
    assert TemporalRecord(valid_time=ts(1), valid_end=ts(1)).violations(STRICT)
    assert TemporalRecord(valid_time=ts(2), valid_end=ts(1)).violations(STRICT)
    assert TemporalRecord(valid_end=ts(1)).violations(STRICT)


@pytest.mark.parametrize("earlier,later", RAW_TABLE)
def test_rawstore_profile_enforces_exactly_its_three_pairs(earlier, later):
    assert TemporalRecord(**{earlier: ts(2), later: ts(1)}).violations(RAWSTORE)
    assert not TemporalRecord(**{earlier: ts(1), later: ts(2)}).violations(RAWSTORE)
    others = [p for p in TABLE if p not in RAW_TABLE]
    for a, b in others:                                       # the strict-only pairs are NOT checked by the rawstore profile
        assert TemporalRecord(**{a: ts(2), b: ts(1)}).violations(RAWSTORE) == []


# ---------------------------------------------------------------------------------------------------------------- normaliser, zones, DST
@pytest.mark.parametrize("naive", ["2026-01-05 10:00:00", "2026-01-05T10:00:00", pd.Timestamp("2026-01-05 10:00"), dt.datetime(2026, 1, 5, 10), dt.date(2026, 1, 5), np.datetime64("2026-01-05T10:00")])
def test_naive_input_is_refused_by_default(naive):
    with pytest.raises(TemporalError):
        normalise_utc(naive, "x")
    with pytest.raises(TemporalError):
        TemporalRecord(event_time=naive)


@pytest.mark.parametrize("bad", [20260105, 1.5e18, True, None, float("nan"), pd.NaT, "now", "today", "10:30", "jan 5", ""])
def test_numbers_words_and_missing_are_refused(bad):
    with pytest.raises(TemporalError):
        normalise_utc(bad, "x")


def test_naive_utc_escape_hatch_reads_as_utc_only_when_asked():
    assert normalise_utc("2026-01-05 10:00", "x", naive="utc") == pd.Timestamp("2026-01-05T10:00Z")
    with pytest.raises(ValueError):
        normalise_utc("2026-01-05T10:00Z", "x", naive="bogus")


def test_dst_fall_back_and_spring_forward_are_distinct_real_instants():
    # America/New_York 2026-11-01: 01:30 happens twice (EDT -04:00 then EST -05:00): one hour apart in UTC.
    a = normalise_utc("2026-11-01T01:30:00-04:00", "x")
    b = normalise_utc("2026-11-01T01:30:00-05:00", "x")
    assert (b - a) == pd.Timedelta(hours=1) and a == pd.Timestamp("2026-11-01T05:30Z")
    ny_a = pd.Timestamp("2026-11-01 01:30", tz="America/New_York").tz_convert("UTC") if False else pd.Timestamp("2026-11-01 01:30").tz_localize("America/New_York", ambiguous=True)
    ny_b = pd.Timestamp("2026-11-01 01:30").tz_localize("America/New_York", ambiguous=False)
    assert normalise_utc(ny_a) == a and normalise_utc(ny_b) == b
    # spring forward 2026-03-08: 02:30 does not exist; 01:59:59-05:00 and 03:00:00-04:00 are one second apart
    x = normalise_utc("2026-03-08T01:59:59-05:00", "x")
    y = normalise_utc("2026-03-08T03:00:00-04:00", "x")
    assert (y - x) == pd.Timedelta(seconds=1)
    # exotic zones and whole-hour/half-hour offsets
    assert normalise_utc("2026-01-05T10:00:00+05:30", "x") == pd.Timestamp("2026-01-05T04:30Z")
    assert normalise_utc(pd.Timestamp("2026-01-05 10:00", tz="Asia/Kolkata"), "x") == pd.Timestamp("2026-01-05T04:30Z")
    assert normalise_utc("2026-01-05T10:00:00+0000", "x") == pd.Timestamp("2026-01-05T10:00Z")
    assert str(normalise_utc(pd.Timestamp("2026-01-05 10:00", tz="Europe/Paris")).tz) == "UTC"


def test_a_zone_abbreviation_text_is_never_silently_read_as_utc():
    # 'EST' is not an offset the parser can honour; the safe outcomes are refusal or a CORRECT instant, never 10:00 UTC
    try:
        got = normalise_utc("2026-01-05 10:00:00 EST", "x")
    except (TemporalError, ValueError):
        return
    assert got == pd.Timestamp("2026-01-05T15:00Z")


def test_record_construction_normalises_aware_input_to_utc_and_roundtrips():
    r = TemporalRecord(event_time=pd.Timestamp("2026-01-05 10:00", tz="Asia/Tokyo"), revision_id=3)
    assert r.event_time == pd.Timestamp("2026-01-05T01:00Z") and str(r.event_time.tz) == "UTC"
    assert TemporalRecord.from_mapping(r.as_dict()) == r
    with pytest.raises(TemporalError):
        TemporalRecord.from_mapping({"event_tyme": "2026-01-05T00:00Z"})
    for bad in (True, 1.5, [1]):
        with pytest.raises(TemporalError):
            TemporalRecord(revision_id=bad)
    with pytest.raises(TemporalError):
        TemporalRecord(latency_policy="  ")
    with pytest.raises(TemporalError):
        r.replace(available_time=pd.Timestamp("2026-01-05 10:00"))                  # replace() cannot smuggle a naive time in


# ---------------------------------------------------------------------------------------------------------------- as_of reference and delayed / revised visibility
def ref_as_of(recs, t, key):
    """Independent reference: candidates = available <= t; winner per key = max (available, revision_time or -inf, position)."""
    best = {}
    for i, r in enumerate(recs):
        if r.available_time is None or r.available_time > t:
            continue
        rank = (r.available_time.value, r.revision_time.value if r.revision_time is not None else -2**63, i)
        k = key(r)
        if k not in best or rank > best[k][0]:
            best[k] = (rank, r)
    return {k: v[1] for k, v in best.items()}


def make_stream(rng: random.Random, n: int, keys: int = 4, latency_policy: str | None = "available = known"):
    """Records satisfying STRICT: event <= publication <= receipt <= known <= available (latency policy declared), random revisions."""
    out = []
    for i in range(n):
        ev = rng.randint(0, 200)
        pub = ev + rng.randint(0, 30)
        rec = pub + rng.randint(0, 20)
        kn = rec + rng.randint(0, 10)
        av = kn + rng.randint(0, 40)
        out.append(TemporalRecord(event_time=ts(ev), valid_time=ts(rng.randint(0, keys - 1) * 24), publication_time=ts(pub), receipt_time=ts(rec), known_time=ts(kn), available_time=ts(av),
                                  revision_time=ts(pub + rng.randint(0, 5)) if rng.random() < 0.7 else None, revision_id=i, latency_policy=latency_policy))
    return out


def test_delayed_publication_is_invisible_between_event_and_availability_and_revision_visible_only_from_its_time():
    first = TemporalRecord(valid_time=ts(0), event_time=ts(0), publication_time=ts(10), available_time=ts(12), revision_id=0, revision_time=ts(10))
    rev = TemporalRecord(valid_time=ts(0), event_time=ts(0), publication_time=ts(10), available_time=ts(50), revision_id=1, revision_time=ts(49))
    for t_, expect in [(0, None), (5, None), (11.999, None), (12, first), (30, first), (49.999, first), (50, rev), (500, rev)]:
        v = as_of([first, rev], ts(t_))
        assert (v.get(ts(0)) is expect) or (expect is None and ts(0) not in v), t_
    # input order must not matter for who wins
    assert as_of([rev, first], ts(30))[ts(0)] is first and as_of([rev, first], ts(60))[ts(0)] is rev
    # a record with no available_time is never visible
    ghost = TemporalRecord(valid_time=ts(1), event_time=ts(1))
    assert as_of([ghost], ts(1e6)) == {}


def test_as_of_equals_independent_reference_on_random_streams_and_grids():
    rng = random.Random(7)
    key = lambda r: r.valid_time
    for _ in range(40):
        recs = make_stream(rng, 40)
        for t_ in [rng.uniform(-5, 320) for _ in range(25)]:
            got, want = as_of(recs, ts(t_)), ref_as_of(recs, ts(t_), key)
            assert got.keys() == want.keys() and all(got[k] is want[k] for k in got), t_


def test_a_later_vintage_never_changes_an_earlier_decision_time():
    rng = random.Random(11)
    recs = make_stream(rng, 60)
    for cut in range(0, 60, 7):
        for t_ in (10.0, 80.0, 150.0):
            full = as_of(recs, ts(t_))
            sub = as_of([r for r in recs if r.available_time <= ts(t_)], ts(t_))
            assert full.keys() == sub.keys() and all(full[k] is sub[k] for k in full)


def test_invalid_records_are_refused_not_skipped_and_none_key_is_refused():
    bad = TemporalRecord(event_time=ts(5), publication_time=ts(1), valid_time=ts(0), available_time=ts(6))
    with pytest.raises(TemporalError):
        as_of([bad], ts(10))
    with pytest.raises(TemporalError):
        as_of(["not a record"], ts(10))
    nokey = TemporalRecord(available_time=ts(1))
    with pytest.raises(TemporalError):
        as_of([nokey], ts(2))
    assert as_of([nokey], ts(0)) == {}                           # not visible yet: never placed
    with pytest.raises(TemporalError):
        as_of([], pd.Timestamp("2026-01-01"))                    # naive decision time refused


def test_same_available_time_tie_goes_to_later_position_and_revision_time_outranks_position():
    a = TemporalRecord(valid_time=ts(0), available_time=ts(1), revision_id=0)
    b = TemporalRecord(valid_time=ts(0), available_time=ts(1), revision_id=1)
    assert as_of([a, b], ts(2))[ts(0)] is b and as_of([b, a], ts(2))[ts(0)] is a
    c = TemporalRecord(valid_time=ts(0), available_time=ts(1), revision_time=ts(0.5), revision_id=2)
    d = TemporalRecord(valid_time=ts(0), available_time=ts(1), revision_time=ts(0.2), revision_id=3)
    assert as_of([c, d], ts(2))[ts(0)] is c


# ---------------------------------------------------------------------------------------------------------------- replay == batch at every step
def test_replay_equals_batch_prefix_view_at_every_step_and_equals_full_view_under_strict():
    rng = random.Random(3)
    key = lambda r: r.valid_time
    for _ in range(25):
        recs = make_stream(rng, 45)
        order = sorted(range(len(recs)), key=lambda i: (recs[i].receipt_time, i))
        seen = set()
        steps = list(replay_views(recs))
        assert len(steps) == len(recs)
        for (t_, rec, view), i in zip(steps, order):
            assert rec is recs[i] and t_ == recs[i].receipt_time
            seen.add(i)
            # records with the same receipt time but later in order are not yet received at THIS step
            prefix = [r if j in seen else None for j, r in enumerate(recs)]
            batch = ref_as_of([r for r in prefix if r is not None], t_, key)
            # position-sensitive ties: compare on rank-equivalent identity (value equality of the winner's ordering keys)
            assert view.keys() == batch.keys()
            for k in view:
                a, b = view[k], batch[k]
                assert (a.available_time, a.revision_time) == (b.available_time, b.revision_time)
            last_of_group = (j := order.index(i)) == len(order) - 1 or recs[order[j + 1]].receipt_time != t_
            if last_of_group:                              # all records stamped t_ have been received: prefix view == view over ALL records (doc section 3)
                full = as_of(recs, t_)
                assert full.keys() == view.keys()
                for k in full:
                    assert (full[k].available_time, full[k].revision_time) == (view[k].available_time, view[k].revision_time)


@given(st.lists(st.tuples(st.integers(0, 60), st.integers(0, 20), st.integers(0, 20), st.integers(0, 40), st.integers(0, 3)), min_size=1, max_size=18))
@PROFILE
def test_property_replay_matches_batch(items):
    recs = []
    for i, (ev, a, b, c, k) in enumerate(items):
        pub, rec_, kn, av = ev + a, ev + a + b, ev + a + b, ev + a + b + c
        recs.append(TemporalRecord(event_time=ts(ev), valid_time=ts(k * 24), publication_time=ts(pub), receipt_time=ts(rec_), known_time=ts(kn), available_time=ts(av), revision_id=i, latency_policy="p"))
    seen: list = []
    order = sorted(range(len(recs)), key=lambda i: (recs[i].receipt_time, i))
    for (t_, rec, view), i in zip(replay_views(recs), order):
        seen.append(i)
        want = ref_as_of([recs[j] for j in sorted(seen)], t_, lambda r: r.valid_time)
        assert view.keys() == want.keys()
        for k in view:
            assert view[k].available_time == want[k].available_time


def test_replay_requires_receipt_time_and_check_revision_chain():
    with pytest.raises(TemporalError):
        list(replay_views([TemporalRecord(valid_time=ts(0), available_time=ts(1))]))
    ok = [TemporalRecord(revision_id=0, revision_time=ts(1), available_time=ts(2)), TemporalRecord(revision_id=1, revision_time=ts(3), available_time=ts(4))]
    T.check_revision_chain(ok)
    for bad in ([TemporalRecord(revision_time=ts(1))], [ok[0], ok[0]], [ok[1], ok[0]], [ok[0], TemporalRecord(revision_id=1, revision_time=ts(3), available_time=ts(1))]):
        with pytest.raises(TemporalError):
            T.check_revision_chain(bad)


# ---------------------------------------------------------------------------------------------------------------- RAWSTORE profile: behaviour preserved (differential vs 16d55c5)
def _old_rawstore(tmp_path):
    src = subprocess.run(["git", "show", "16d55c5:src/dataplatform/rawstore.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    p = tmp_path / "old_rawstore.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("src.dataplatform._old_rawstore", p)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "src.dataplatform"
    sys.modules["src.dataplatform._old_rawstore"] = mod
    spec.loader.exec_module(mod)
    return mod


def _outcome(fn, *a):
    try:
        return ("ok", fn(*a))
    except Exception as e:                                           # noqa: BLE001
        return ("err", type(e).__name__, str(e))


def _gen_cases(n: int, seed: int = 5):
    rng = random.Random(seed)
    fields = ["event_time", "valid_time", "publication_time", "known_time", "available_at", "ingestion_time", "revision"]
    zones = ["Z", "+00:00", "+05:30", "-04:00", "", "+0000"]

    def when():
        base = dt.datetime(2026, 1, 1) + dt.timedelta(seconds=rng.choice([0, 1, 3600, 86400, 7 * 86400]) + rng.choice([0, 0, 0.001, 0.0005, 0.123456]))
        kind = rng.random()
        if kind < 0.45:
            return base.strftime("%Y-%m-%dT%H:%M:%S.%f") + rng.choice(zones)
        if kind < 0.6:
            return base.strftime("%Y-%m-%d")
        if kind < 0.7:
            return pd.Timestamp(base)
        if kind < 0.8:
            return pd.Timestamp(base, tz="America/New_York")
        if kind < 0.85:
            return base
        if kind < 0.9:
            return rng.choice([20260101, 1.5, True, "now", "10:30", "", "garbage"])
        return base.replace(tzinfo=dt.timezone.utc)

    cases = []
    for _ in range(n):
        t = {}
        for f in rng.sample(fields, rng.randint(0, 5)):
            if f == "revision":
                t[f] = rng.choice([0, 1, "as_filed", True, 1.5, None, [1]])
            else:
                t[f] = when() if rng.random() < 0.93 else None
        if rng.random() < 0.05:
            t["bogus"] = "2026-01-01"
        recv = when()
        cases.append((t or (None if rng.random() < 0.5 else {}), recv))
    # targeted order violations on both sides of equality
    for d in (-1, 0, 1):
        for a, b in (("publication_time", "retrieved"), ("publication_time", "available_at"), ("retrieved", "ingestion_time")):
            t0 = dt.datetime(2026, 1, 1, 12)
            vals = {"publication_time": t0, "retrieved": t0, "available_at": t0, "ingestion_time": t0}
            vals[b] = t0 + dt.timedelta(milliseconds=d)
            t = {"publication_time": vals["publication_time"].isoformat() + "Z", "available_at": vals["available_at"].isoformat() + "Z", "ingestion_time": vals["ingestion_time"].isoformat() + "Z"}
            cases.append((t, vals["retrieved"].isoformat() + "Z"))
    return cases


def test_rawstore_profile_preserves_old_behaviour_on_hundreds_of_inputs_including_messages(tmp_path):
    from src.dataplatform import rawstore as new
    old = _old_rawstore(tmp_path)
    cases = _gen_cases(700)
    n_ok = n_err = 0
    for t, recv in cases:
        # `received` is parsed in put(); replicate it with each module's own parse
        def run(mod):
            def f():
                from src.utils.timeparse import parse_time
                r = parse_time(recv, "retrieved_at", mod.RawStoreError)
                return mod.RawStore._temporal(t, r)
            return _outcome(f)
        a, b = run(old), run(new)
        assert a == b, (t, recv, a, b)
        n_ok += a[0] == "ok"
        n_err += a[0] == "err"
    assert n_ok > 100 and n_err > 100 and len(cases) >= 700


# ---------------------------------------------------------------------------------------------------------------- bridges: read-only and parity
def test_bitemporal_bridge_parity_with_store_as_of_on_a_seeded_random_grid():
    rng = random.Random(21)
    for trial in range(8):
        store = BitemporalStore()
        for _ in range(60):
            v = rng.randint(0, 9) * 24
            k = v + rng.choice([0, 1, 2, 5, 24, 48, 100]) + rng.randint(0, 3) * 12      # back-dated and equal known_times arise
            store.append("S", "E", ts(v), ts(k), rng.randint(-1000, 1000) / 7.0)
        horizon = ts(500)
        recs = B.bitemporal_records(store, "S", "E", horizon)
        full = store.all_revisions("S", "E", horizon)
        assert len(recs) == len(full) == 60
        for t_ in [rng.uniform(-3, 400) for _ in range(40)]:
            when = ts(t_)
            want = store.as_of("S", "E", when)
            # the store's rows are ordered known_time, id; as_of() over records known at `horizon` filtered at `when` by the contract:
            view = as_of(recs, when)
            assert len(view) == len(want), (trial, t_)
            for row in want.itertuples():
                rec = view[row.valid_time]
                assert rec.known_time == row.known_time and rec.revision_id == row.revision


# RETIRED (round 16, independent verifier): since commit df3296f temporal_bridge.py holds the deliberate strict_append writer (red already at 50d9ac6, not caused by Section 5); the read-only functions are re-tested; replacement tests with the same intent and the new behaviour are in tests/test_verify_phase2_section5r16_replacements.py. The assertions below are untouched.
@pytest.mark.skip(reason="RETIRED: temporal_bridge.strict_append is a deliberate writer added in df3296f; read-only functions re-tested in the replacement")
def test_bridges_are_read_only_on_the_store_and_do_not_call_a_writer(tmp_path):
    db = tmp_path / "bt.sqlite"
    s = BitemporalStore(db)
    s.append("S", "E", ts(0), ts(1), 1.0)
    s.append("S", "E", ts(0), ts(5), 2.0)
    before = db.read_bytes()
    recs = B.bitemporal_records(s, "S", "E", ts(10))
    B.to_bitemporal_row(recs[0])
    assert db.read_bytes() == before and len(s.all_revisions("S", "E", ts(100))) == 2
    src = (ROOT / "src/research/temporal_bridge.py").read_text(encoding="utf-8")
    for needle in (".append(", "INSERT", "UPDATE", "DELETE", ".execute(", "upsert", "to_csv", "write_text", "open("):
        assert needle not in src.replace("`", ""), needle


def test_bridges_refuse_rather_than_guess_and_round_trip():
    with pytest.raises(TemporalError):
        B.from_engine_event_row({"timestamp": "2026-01-01"})                                         # no available_at: not defaulted
    with pytest.raises(TemporalError):
        B.from_engine_event_row({"available_at": "2026-01-01"})
    row = {"timestamp": pd.Timestamp("2026-01-01 09:30"), "available_at": pd.Timestamp("2026-01-01 09:31"), "revision": np.int64(2), "vendor_timestamp": pd.Timestamp("2026-01-01 09:30:05")}
    rec = B.from_engine_event_row(row)
    assert rec.carried() == ("event_time", "available_time", "revision_id") and rec.publication_time is None and rec.receipt_time is None   # vendor_timestamp not mapped
    back = B.to_engine_event_row(rec)
    assert back == {"timestamp": row["timestamp"], "available_at": row["available_at"], "revision": 2} and back["timestamp"].tzinfo is None
    with pytest.raises(TemporalError):
        B.to_engine_event_row(rec.replace(publication_time=ts(0)))                                    # would drop a field silently
    with pytest.raises(TemporalError):
        B.to_engine_event_row(TemporalRecord(event_time=ts(0)))
    frame = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"]), "available_at": pd.to_datetime(["2026-01-01 01:00", "2026-01-02 01:00"])})
    assert [r.available_time for r in B.from_engine_events(frame)] == [pd.Timestamp("2026-01-01T01:00Z"), pd.Timestamp("2026-01-02T01:00Z")]
    # bitemporal
    r = B.from_bitemporal_row({"valid_time": "2026-01-01", "known_time": "2026-01-03", "revision": 1})
    assert r.available_time == r.known_time and r.latency_policy and r.event_time is None
    assert B.from_bitemporal_row({"valid_time": "2026-01-01", "known_time": "2026-01-03"}, point_observation=True).event_time == pd.Timestamp("2026-01-01T00:00Z")
    with pytest.raises(TemporalError):
        B.to_bitemporal_row(r.replace(available_time=r.known_time + pd.Timedelta(hours=1)))
    with pytest.raises(TemporalError):
        B.to_bitemporal_row(r.replace(publication_time=ts(-9999)))
    with pytest.raises(TemporalError):
        B.from_bitemporal_row({"valid_time": "2026-01-01"})


def test_engine_event_available_time_only_for_market_events():
    from src.engine.events import Event
    mk = Event(int(pd.Timestamp("2026-01-01T10:00").value), 0, 0, "market", {})
    assert B.engine_event_available_time(mk) == pd.Timestamp("2026-01-01T10:00Z")
    for kind in ("fill", "order", "timer"):
        with pytest.raises(TemporalError):
            B.engine_event_available_time(Event(1, 0, 1, kind, {}))
