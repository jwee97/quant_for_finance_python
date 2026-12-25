"""Bridge adapters (ADR-0001): engine event frames / engine events and BitemporalStore rows onto the canonical temporal contract. Read-only views; the engine and the store are untouched."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.dataplatform.temporal import TemporalError, TemporalRecord, as_of, replay_views
from src.engine.events import EventQueue
from src.marketdata.schema import normalise_events
from src.research import temporal_bridge as tb
from src.research.datalayer import BitemporalStore


def U(text: str) -> pd.Timestamp:
    return pd.Timestamp(text).tz_localize("UTC")


# ------------------------------------------------------------------------------------------------------------- engine
def _events():
    return normalise_events(pd.DataFrame({"timestamp": ["2026-12-01 21:00", "2026-12-02 21:00"], "instrument_id": ["A", "A"], "event_type": ["bar", "bar"], "close": [1.0, 2.0],
                                          "available_at": ["2026-12-01 21:05", "2026-12-02 22:00"]}))


def test_engine_frame_maps_event_and_availability_and_round_trips():
    ev = _events()
    recs = tb.from_engine_events(ev)
    assert recs[0].event_time == U("2026-12-01 21:00") and recs[0].available_time == U("2026-12-01 21:05")
    assert recs[0].carried() == ("event_time", "available_time", "revision_id")      # the canonical frame has a revision column; nothing else invented: no publication, receipt, known, ingestion
    for r, row in zip(recs, ev.to_dict("records")):
        back = tb.to_engine_event_row(r)
        assert back["timestamp"] == row["timestamp"] and back["available_at"] == row["available_at"] and back["revision"] == row["revision"]
    bare = tb.from_engine_event_row({"timestamp": "2026-12-01 21:00", "available_at": "2026-12-01 21:05"})
    assert bare.carried() == ("event_time", "available_time") and "revision" not in tb.to_engine_event_row(bare)


def test_engine_frame_revision_maps_to_revision_id_and_vendor_timestamp_is_not_mapped():
    ev = _events().assign(revision=[0, 1], vendor_timestamp=pd.to_datetime(["2026-12-01 21:01", "2026-12-02 21:01"]))
    recs = tb.from_engine_events(ev)
    assert [r.revision_id for r in recs] == [0, 1] and all(r.publication_time is None and r.receipt_time is None for r in recs)
    assert type(recs[0].revision_id) is int and tb.to_engine_event_row(recs[1])["revision"] == 1


def test_engine_adapter_refuses_missing_availability_and_unrepresentable_fields_instead_of_guessing():
    with pytest.raises(TemporalError, match="available_at"):
        tb.from_engine_event_row({"timestamp": "2026-12-01 21:00"})
    with pytest.raises(TemporalError, match="available_at"):
        tb.from_engine_event_row({"timestamp": "2026-12-01 21:00", "available_at": pd.NaT})
    with pytest.raises(TemporalError, match="timestamp"):
        tb.from_engine_event_row({"available_at": "2026-12-01 21:00"})
    with pytest.raises(TemporalError, match="cannot carry"):
        tb.to_engine_event_row(TemporalRecord(event_time="2026-12-01T00:00:00Z", available_time="2026-12-01T01:00:00Z", publication_time="2026-12-01T00:30:00Z"))
    with pytest.raises(TemporalError):
        tb.to_engine_event_row(TemporalRecord(event_time="2026-12-01T00:00:00Z"))
    with pytest.raises(TemporalError):                                                # a boolean is not a revision
        tb.from_engine_event_row({"timestamp": "2026-12-01 21:00", "available_at": "2026-12-01 21:00", "revision": True})


def test_engine_event_adapter_accepts_market_events_only_and_does_not_change_the_queue():
    q = EventQueue()
    m = q.push("2026-12-01 21:05", "market", {"row": 0})
    c = q.push("2026-12-01 21:05", "close")
    assert tb.engine_event_available_time(m) == U("2026-12-01 21:05")
    with pytest.raises(TemporalError, match="not a data event"):
        tb.engine_event_available_time(c)
    assert len(q) == 2 and q.peek() is m


def test_engine_replay_order_sees_a_datum_only_from_its_availability():
    recs = tb.from_engine_events(_events())
    assert as_of(recs, "2026-12-01T21:04:59Z") == {} and len(as_of(recs, "2026-12-01T21:05:00Z")) == 1
    assert len(as_of(recs, "2026-12-02T21:30:00Z", key=lambda r: r.event_time)) == 1      # the second bar (event 21:00) is available only from 22:00


# ------------------------------------------------------------------------------------------------------------- bitemporal store
def _store():
    s = BitemporalStore()
    s.append("cpi", "US", "2026-09-30", "2026-10-15 12:30", 100.0)                      # first release
    s.append("cpi", "US", "2026-09-30", "2026-11-15 12:30", 101.0)                      # revision
    s.append("cpi", "US", "2026-09-30", "2026-12-15 12:30", 99.5)                       # second revision
    s.append("cpi", "US", "2026-10-31", "2026-11-14 12:30", 102.0)
    return s


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_contract_view_over_the_store_equals_store_as_of_at_every_grid_time():
    s = _store()
    grid = pd.date_range("2026-10-01", "2026-12-31", freq="12h", tz="UTC")
    records_all = tb.bitemporal_records(s, "cpi", "US", "2027-01-01")
    values = {(r.valid_time, r.revision_id): v for r, v in zip(records_all, s.all_revisions("cpi", "US", "2027-01-01")["value"])}
    for t in grid:
        store_view = s.as_of("cpi", "US", t)
        mine = as_of(records_all, t)
        assert set(mine) == set(store_view["valid_time"])
        for _, row in store_view.iterrows():
            r = mine[row["valid_time"]]
            assert r.known_time == row["known_time"] and r.revision_id == row["revision"] and values[(r.valid_time, r.revision_id)] == row["value"]


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_store_revision_is_visible_only_from_its_known_time():
    recs = tb.bitemporal_records(_store(), "cpi", "US", "2027-01-01")
    key = pd.Timestamp("2026-09-30", tz="UTC")
    rid = lambda t: (as_of(recs, t).get(key) or TemporalRecord()).revision_id                       # noqa: E731
    assert rid("2026-10-15T12:29:59Z") is None and rid("2026-10-15T12:30:00Z") == 0
    assert rid("2026-11-15T12:29:59Z") == 0 and rid("2026-11-15T12:30:00Z") == 1 and rid("2026-12-15T12:30:00Z") == 2


def test_bitemporal_adapter_states_its_assumption_and_refuses_what_the_store_has_no_column_for():
    r = tb.from_bitemporal_row({"valid_time": "2026-09-30", "known_time": "2026-10-15 12:30", "revision": np.int64(1)})
    assert r.available_time == r.known_time and r.latency_policy == tb.BITEMPORAL_LATENCY_POLICY and r.event_time is None and type(r.revision_id) is int
    assert tb.from_bitemporal_row({"valid_time": "2026-09-30", "known_time": "2026-10-15 12:30"}, point_observation=True).event_time == r.valid_time
    assert tb.to_bitemporal_row(r) == {"valid_time": r.valid_time, "known_time": r.known_time, "revision": 1}
    with pytest.raises(TemporalError, match="cannot carry"):
        tb.to_bitemporal_row(r.replace(publication_time="2026-10-15T00:00:00Z"))
    with pytest.raises(TemporalError, match="separate availability"):
        tb.to_bitemporal_row(r.replace(available_time="2026-10-16T00:00:00Z"))
    with pytest.raises(TemporalError, match="needs valid_time"):
        tb.to_bitemporal_row(TemporalRecord(known_time="2026-10-15T00:00:00Z"))
    with pytest.raises(TemporalError, match="known_time"):
        tb.from_bitemporal_row({"valid_time": "2026-09-30"})


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_bridge_is_read_only_and_replay_of_store_rows_matches_batch_views():
    s = _store()
    before = s.all_revisions("cpi", "US", "2027-01-01")
    recs = tb.bitemporal_records(s, "cpi", "US", "2027-01-01")
    after = s.all_revisions("cpi", "US", "2027-01-01")
    assert before.equals(after) and len(recs) == 4
    # the store has no receipt time: replay is refused rather than receipt being taken from known_time
    with pytest.raises(TemporalError, match="receipt_time"):
        list(replay_views(recs))
    stamped = [r.replace(receipt_time=r.known_time) for r in recs]                         # an explicit, caller-stated assumption
    for t, _, view in replay_views(stamped):
        assert {k: v.revision_id for k, v in view.items()} == {k: v.revision_id for k, v in as_of(stamped, t).items()}
