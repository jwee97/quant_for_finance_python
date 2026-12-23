"""Canonical temporal contract (ADR-0001): normaliser, ordering tables, no defaulting, delayed publication, revisions, DST, replay, property tests, mutation controls, raw-store equivalence."""
from __future__ import annotations

import datetime as dt
import zoneinfo

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.dataplatform import registry
from src.dataplatform.rawstore import RawStore, RawStoreError
from src.dataplatform.temporal import (INVARIANTS, RAWSTORE, STRICT, TIME_FIELDS, TemporalError, TemporalRecord, as_of, check_revision_chain, iso_ms, normalise_utc, receipt_order, replay_views)

PROFILE = settings(max_examples=60, derandomize=True, deadline=None, database=None)
BASE = "2026-12-01T00:00:00Z"


def T(h: float) -> str:
    return (pd.Timestamp(BASE) + pd.Timedelta(hours=h)).isoformat()


def rec(**kw) -> TemporalRecord:
    return TemporalRecord(**{k: (T(v) if k in TIME_FIELDS else v) for k, v in kw.items()})


# ------------------------------------------------------------------------------------------------------------- normaliser
def test_aware_input_is_converted_to_utc_and_equal_instants_compare_equal():
    a = normalise_utc("2026-12-23T12:00:00+02:00", "x")
    b = normalise_utc(dt.datetime(2026, 12, 23, 5, 0, tzinfo=zoneinfo.ZoneInfo("America/New_York")), "x")
    assert str(a.tzinfo) == "UTC" and a == b == normalise_utc("2026-12-23T10:00:00Z", "x")


@pytest.mark.parametrize("bad", ["2026-12-23", "2026-12-23T10:00:00", dt.datetime(2026, 12, 23, 10), pd.Timestamp("2026-12-23 10:00")])
def test_naive_input_is_refused_with_the_contracts_error(bad):
    with pytest.raises(TemporalError, match="no timezone"):
        normalise_utc(bad, "t")
    with pytest.raises(TemporalError):
        TemporalRecord(event_time=bad)


@pytest.mark.parametrize("bad", [20261223, True, "now", "yesterday", "10:30", None, float("nan"), pd.NaT, ""])
def test_numbers_relative_words_incomplete_text_and_missing_are_refused(bad):
    with pytest.raises(ValueError):
        normalise_utc(bad, "t")


def test_naive_utc_escape_hatch_is_explicit_and_reads_the_text_as_utc():
    assert normalise_utc("2026-12-23 10:00", "t", naive="utc") == normalise_utc("2026-12-23T10:00:00Z", "t")
    with pytest.raises(ValueError):
        normalise_utc("2026-12-23", "t", naive="local")


def test_dst_transitions_give_distinct_unambiguous_instants():
    ny = zoneinfo.ZoneInfo("America/New_York")
    first = normalise_utc(dt.datetime(2026, 11, 1, 1, 30, tzinfo=ny, fold=0), "t")      # 01:30 EDT
    second = normalise_utc(dt.datetime(2026, 11, 1, 1, 30, tzinfo=ny, fold=1), "t")     # 01:30 EST, an hour later
    assert second - first == pd.Timedelta(hours=1) and str(first) == "2026-11-01 05:30:00+00:00"
    before, after = normalise_utc("2026-03-08T01:59:59-05:00", "t"), normalise_utc("2026-03-08T03:00:00-04:00", "t")
    assert after - before == pd.Timedelta(seconds=1)                                    # the spring-forward gap is one second of real time
    r = TemporalRecord(event_time=first, publication_time=second)                       # the ambiguous wall time cannot be mistaken for its twin
    assert r.violations() == [] and TemporalRecord(event_time=second, publication_time=first).violations()


# ------------------------------------------------------------------------------------------------------------- ordering tables
ORDER_CASES = {                                                                          # invariant id -> (fields forming a valid record, the same with the two instants swapped)
    "event_le_publication": ("event_time", "publication_time"), "publication_le_receipt": ("publication_time", "receipt_time"), "publication_le_available": ("publication_time", "available_time"),
    "receipt_le_known": ("receipt_time", "known_time"), "receipt_le_ingestion": ("receipt_time", "ingestion_time"), "publication_le_revision": ("publication_time", "revision_time"),
    "known_le_available": ("known_time", "available_time")}


def test_every_invariant_has_a_case_and_the_table_is_complete():
    assert set(ORDER_CASES) == set(INVARIANTS)


@pytest.mark.parametrize("iid", sorted(ORDER_CASES))
def test_each_ordering_allows_earlier_and_equal_and_refuses_later(iid):
    a, b = ORDER_CASES[iid]
    extra = {"latency_policy": "known to usable: test policy"} if iid == "known_le_available" else {}
    assert rec(**{a: 1, b: 2}, **extra).violations() == []
    assert rec(**{a: 2, b: 2}, **extra).violations() == []                                # non-strict
    bad = rec(**{a: 3, b: 2}, **extra)
    msg = bad.violations()
    assert len(msg) == 1 and b in msg[0] and a in msg[0]
    with pytest.raises(TemporalError):
        bad.validate()
    with pytest.raises(TemporalError):
        TemporalRecord.checked(**{k: v for k, v in bad.as_dict().items() if v is not None})


def test_known_before_available_is_only_checked_when_a_latency_policy_is_declared():
    assert rec(known_time=5, available_time=2).violations() == []                         # no policy: no claimed relation
    assert rec(known_time=5, available_time=2, latency_policy="available = known - 3h").violations()


def test_validity_interval_is_half_open_and_nonempty_and_needs_a_start():
    assert rec(valid_time=1, valid_end=2).violations() == []
    assert rec(valid_time=1, valid_end=1).violations() and rec(valid_time=2, valid_end=1).violations()
    assert rec(valid_end=2).violations()
    assert rec(valid_time=1).violations() == []                                           # a point


def test_a_missing_field_is_absent_never_copied_from_another():
    r = rec(event_time=1, publication_time=2)
    assert r.carried() == ("event_time", "publication_time")
    assert r.available_time is None and r.known_time is None and r.receipt_time is None and r.valid_time is None
    assert not r.visible_at(T(100))                                                       # no availability: never usable, however late the decision
    assert as_of([r], T(100)) == {}
    assert r.replace(event_time=None).event_time is None                                  # replace does not refill either
    with pytest.raises(TemporalError):
        TemporalRecord.from_mapping({"event_time": T(0), "evnt_time": T(1)})


def test_round_trip_through_as_dict_and_unknown_revision_types_refused():
    r = rec(event_time=0, valid_time=0, publication_time=1, receipt_time=2, known_time=2, available_time=3, revision_time=1, ingestion_time=4, revision_id="as_filed", latency_policy="p")
    assert TemporalRecord.from_mapping(r.as_dict()) == r
    for bad in (True, 1.5, b"x"):
        with pytest.raises(TemporalError):
            TemporalRecord(revision_id=bad)
    with pytest.raises(TemporalError):
        TemporalRecord(latency_policy=" ")


# ------------------------------------------------------------------------------------------------------------- delayed publication and revisions
def test_delayed_publication_is_invisible_between_event_and_availability():
    r = rec(event_time=0, valid_time=0, publication_time=24, receipt_time=25, known_time=25, available_time=26, latency_policy="p")
    for h in (0, 1, 24, 25, 25.999):
        assert as_of([r], T(h)) == {} and not r.visible_at(T(h))
    for h in (26, 27, 1000):
        assert list(as_of([r], T(h)).values()) == [r]


def test_a_revision_is_visible_only_from_its_availability_and_never_changes_the_past():
    v0 = rec(valid_time=0, publication_time=10, receipt_time=10, known_time=10, available_time=10, revision_id=0, latency_policy="p")
    v1 = rec(valid_time=0, publication_time=10, revision_time=40, receipt_time=40, known_time=40, available_time=40, revision_id=1, latency_policy="p")
    v2 = rec(valid_time=0, publication_time=10, revision_time=60, receipt_time=60, known_time=60, available_time=60, revision_id=2, latency_policy="p")
    chain = [v0, v1, v2]
    check_revision_chain(chain)
    expect = [(9.99, None), (10, 0), (39.99, 0), (40, 1), (59.99, 1), (60, 2), (900, 2)]
    for h, rid in expect:
        view = as_of(chain, T(h))
        assert (None if not view else view[pd.Timestamp(T(0))].revision_id) == rid
    # a revision appended later does not change any earlier view
    before = {h: as_of([v0, v1], T(h)) for h, _ in expect}
    assert all(as_of(chain, T(h)) == before[h] for h, _ in expect if h < 60)


def test_revision_chain_refuses_missing_duplicate_and_backward_revisions():
    a = rec(valid_time=0, revision_time=10, available_time=10, revision_id=0)
    with pytest.raises(TemporalError, match="revision_id"):
        check_revision_chain([a, a.replace(revision_id=None)])
    with pytest.raises(TemporalError, match="repeats"):
        check_revision_chain([a, a])
    with pytest.raises(TemporalError, match="before its predecessor"):
        check_revision_chain([a, rec(valid_time=0, revision_time=5, available_time=20, revision_id=1)])
    with pytest.raises(TemporalError, match="before its predecessor"):
        check_revision_chain([a, rec(valid_time=0, revision_time=20, available_time=5, revision_id=1)])


def test_as_of_refuses_invalid_records_and_naive_decision_times_instead_of_skipping_them():
    bad = rec(valid_time=0, event_time=9, publication_time=1, available_time=3)
    with pytest.raises(TemporalError):
        as_of([bad], T(10))
    with pytest.raises(TemporalError, match="no timezone"):
        as_of([], "2026-12-03")
    with pytest.raises(TemporalError, match="key"):
        as_of([rec(available_time=1)], T(2))                                              # visible but nothing says what it is a value of


# ------------------------------------------------------------------------------------------------------------- replay
def _series():
    """Out-of-order receipts: value 0 revised twice, value 1 published late, one datum received long before it is available."""
    kw = {"latency_policy": "p"}
    return [rec(valid_time=0, receipt_time=10, known_time=10, available_time=10, revision_id=0, **kw),
            rec(valid_time=1, receipt_time=50, known_time=50, available_time=50, revision_id=0, **kw),
            rec(valid_time=0, receipt_time=30, known_time=30, available_time=30, revision_time=30, revision_id=1, **kw),
            rec(valid_time=2, receipt_time=20, known_time=20, available_time=70, revision_id=0, **kw),
            rec(valid_time=0, receipt_time=60, known_time=60, available_time=60, revision_time=60, revision_id=2, **kw)]


def test_historical_replay_in_receipt_order_reproduces_the_batch_view_at_every_step():
    recs = _series()
    steps = list(replay_views(recs))
    assert [r.receipt_time for _, r, _ in steps] == sorted(r.receipt_time for r in recs)
    for t, _, view in steps:
        assert view == as_of(recs, t)                                                     # streaming == batch over everything (a later receipt is never available earlier)
    assert [r.revision_id for r in as_of(recs, T(65)).values()] == [2, 0]                  # value 2 is received at 20 but available only from 70
    assert pd.Timestamp(T(2)) not in as_of(recs, T(65))
    order = [p for p, _ in receipt_order(recs)]
    assert order == [0, 3, 2, 1, 4]


def test_replay_requires_receipt_time_and_refuses_invalid_records():
    with pytest.raises(TemporalError, match="receipt_time"):
        list(replay_views([rec(valid_time=0, available_time=1)]))
    with pytest.raises(TemporalError):
        list(replay_views([rec(valid_time=0, receipt_time=5, publication_time=9)]))


# ------------------------------------------------------------------------------------------------------------- property tests (bounded, deterministic profile)
@st.composite
def records(draw):
    """Valid STRICT records with a declared latency policy: strictly increasing instants event < publication <= receipt <= known <= available; one key per valid_time slot, several revisions."""
    n = draw(st.integers(1, 12))
    out, used = [], set()
    for i in range(n):
        slot = draw(st.integers(0, 3))
        gaps = [draw(st.integers(0, 30)) for _ in range(4)]
        ev = draw(st.integers(0, 50))
        pub, rcv, avail = ev + gaps[0], ev + gaps[0] + gaps[1], ev + gaps[0] + gaps[1] + gaps[2]
        # unique availability so that tie-breaking by position cannot depend on input order
        avail = avail * 100 + i
        if avail in used:
            avail += 1000
        used.add(avail)
        kw = dict(valid_time=T(slot * 1000), event_time=T(slot * 1000), publication_time=T(max(pub, 0) + slot * 1000), receipt_time=T(rcv + slot * 1000), known_time=T(rcv + slot * 1000),
                  available_time=T(avail / 100 + slot * 1000), revision_id=i, latency_policy="p")
        out.append(TemporalRecord(**kw))
    return out


def _valid(recs):
    return [r for r in recs if not r.violations()]


@PROFILE
@given(records(), st.integers(0, 4200))
def test_property_view_is_truncation_invariant_and_ignores_the_future(recs, h):
    recs = _valid(recs)
    t = T(h / 4)
    view = as_of(recs, t)
    visible = [r for r in recs if r.available_time <= pd.Timestamp(t)]
    assert view == as_of(visible, t)                                                      # dropping every record not yet available changes nothing
    future = [r.replace(revision_id=-1) for r in recs if r.available_time > pd.Timestamp(t)]
    now = [r for r in recs if r.available_time <= pd.Timestamp(t)]
    assert {k: v.revision_id for k, v in as_of(now + future, t).items()} == {k: v.revision_id for k, v in view.items()}   # rewriting the future cannot move the past
    assert all(v.available_time <= pd.Timestamp(t) for v in view.values())


@PROFILE
@given(records(), st.randoms(use_true_random=False))
def test_property_view_does_not_depend_on_input_order_and_is_monotone_in_time(recs, rnd):
    recs = _valid(recs)
    shuffled = list(recs)
    rnd.shuffle(shuffled)
    for h in (0, 20, 45, 80):
        a, b = as_of(recs, T(h)), as_of(shuffled, T(h))
        assert {k: v.revision_id for k, v in a.items()} == {k: v.revision_id for k, v in b.items()}
    seen = set()
    for h in range(0, 4200, 300):                                                         # once a key is visible it stays visible
        keys = set(as_of(recs, T(h / 4)))
        assert seen <= keys
        seen = keys


@PROFILE
@given(records())
def test_property_replay_equals_batch_view_at_every_step_and_no_future_receipt_leaks(recs):
    recs = _valid(recs)
    for t, _, view in replay_views(recs):
        batch = as_of(recs, t)
        assert {k: v.revision_id for k, v in view.items()} == {k: v.revision_id for k, v in batch.items()}
        prefix = [r for r in recs if r.receipt_time <= t]
        assert {k: v.revision_id for k, v in batch.items()} == {k: v.revision_id for k, v in as_of(prefix, t).items()}


@PROFILE
@given(st.lists(st.integers(0, 100), min_size=2, max_size=2, unique=True), st.sampled_from(sorted(ORDER_CASES)))
def test_property_every_ordering_refused_when_reversed(pair, iid):
    lo, hi = sorted(pair)
    a, b = ORDER_CASES[iid]
    extra = {"latency_policy": "p"} if iid == "known_le_available" else {}
    assert rec(**{a: lo, b: hi}, **extra).violations() == [] and len(rec(**{a: hi, b: lo}, **extra).violations()) == 1


# ------------------------------------------------------------------------------------------------------------- mutation controls
def test_swapping_event_time_and_available_time_is_detected():
    good = rec(event_time=0, publication_time=24, receipt_time=25, known_time=25, available_time=26, valid_time=0, latency_policy="p")
    assert good.violations() == []
    swapped = good.replace(event_time=good.available_time, available_time=good.event_time)
    assert swapped.violations()                                                           # event after publication AND availability before publication
    with pytest.raises(TemporalError):
        as_of([swapped], T(30))


def test_a_naive_implementation_that_reads_event_time_as_availability_leaks_and_the_contract_does_not():
    r = rec(event_time=0, valid_time=0, publication_time=24, receipt_time=25, known_time=25, available_time=26, latency_policy="p")

    def naive_visible(rec_, t):                                                           # the mutation: availability read from the event time
        return rec_.event_time <= pd.Timestamp(t)
    t = T(10)
    assert naive_visible(r, t) and not r.visible_at(t) and as_of([r], t) == {}            # at least one test (this) fails if the roles are swapped


# ------------------------------------------------------------------------------------------------------------- raw store uses the contract unchanged
SIM = dict(provider="simulated", dataset="fundamentals", endpoint="sim://fundamentals", retrieved_at="2026-12-23T10:00:00Z")


def test_rawstore_temporal_output_and_refusal_wording_are_unchanged(tmp_path):
    assert registry.get(SIM["provider"], SIM["dataset"])
    s = RawStore(tmp_path)
    t = {"event_time": "2026-12-01", "valid_time": "2026-09-30", "publication_time": "2026-12-20T09:00:00+01:00", "known_time": "2026-12-20T09:00:00Z", "available_at": "2026-12-20T09:05:00Z", "revision": "as_filed",
         "ingestion_time": "2026-12-23T10:00:05Z"}
    out = s.put(b"x", **SIM, temporal=t).temporal
    assert out == {"event_time": "2026-12-01T00:00:00.000Z", "valid_time": "2026-09-30T00:00:00.000Z", "publication_time": "2026-12-20T08:00:00.000Z", "known_time": "2026-12-20T09:00:00.000Z",
                   "available_at": "2026-12-20T09:05:00.000Z", "revision": "as_filed", "ingestion_time": "2026-12-23T10:00:05.000Z"}
    cases = {"retrieved_at is before publication_time: a response cannot be received before it was published": {"publication_time": "2026-12-24"},
             "available_at is before publication_time": {"publication_time": "2026-12-20", "available_at": "2026-12-19"},
             "ingestion_time is before retrieved_at: the platform cannot write a response before it received it": {"ingestion_time": "2026-12-23T09:00:00Z"}}
    for message, bad in cases.items():
        with pytest.raises(RawStoreError) as e:
            s.put(b"y", **SIM, temporal=bad)
        assert str(e.value) == message
    assert RAWSTORE.messages.keys() == {"publication_le_receipt", "publication_le_available", "receipt_le_ingestion"}


def test_rawstore_profile_does_not_apply_the_stricter_contract_orderings(tmp_path):
    """The raw store's ``known_time`` is source-side knowability (before our receipt), which STRICT's receipt_le_known would refuse: the documented reason for the separate profile."""
    s = RawStore(tmp_path)
    t = {"known_time": "2026-12-20T09:00:00Z"}
    assert s.put(b"x", **SIM, temporal=t).temporal["known_time"].startswith("2026-12-20")
    assert TemporalRecord(receipt_time="2026-12-23T10:00:00Z", known_time="2026-12-20T09:00:00Z").violations(STRICT)
    assert iso_ms(normalise_utc("2026-12-20T09:00:00.1239Z", "t")) == "2026-12-20T09:00:00.123Z"
