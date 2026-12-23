"""Temporal contract v2: field set, estimates, observed vs scheduled types, naive-time rejection, timezone policy, v1 migration."""
from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.dataplatform import temporal as v1
from src.dataplatform import temporal_v2 as t2
from src.dataplatform.temporal import TemporalError

PROFILE = settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
Z = "2030-03-04T12:00:00Z"
NY = t2.TimezonePolicy("ny_legacy", "America/New_York")


def ts(h):
    return pd.Timestamp("2030-03-04", tz="UTC") + pd.Timedelta(hours=h)


# ---- naive rejection and timezone policy
@pytest.mark.parametrize("bad", ["2030-03-04 10:00:00", "2030-03-04T10:00:00", "2030-03-04", pd.Timestamp("2030-03-04 10:00"), pd.Timestamp("2030-03-04 10:00").to_pydatetime()])
def test_naive_is_rejected_with_clear_error(bad):
    with pytest.raises(TemporalError, match="no timezone"):
        t2.to_utc_ns(bad)
    with pytest.raises(TemporalError, match="no timezone"):
        t2.TemporalRecordV2(event_time=bad)


@pytest.mark.parametrize("bad", [None, pd.NaT, "", 20300101, True, "now", "garbage", float("nan"), "0001-01-01T00:00:00Z", "3000-01-01T00:00:00Z"])
def test_unusable_instants_refused(bad):
    with pytest.raises(ValueError):
        t2.to_utc_ns(bad)


def test_aware_converted_to_utc_ns():
    a = t2.to_utc_ns("2030-03-04T07:00:00-05:00")
    assert a == pd.Timestamp("2030-03-04T12:00:00Z") and str(a.tz) == "UTC" and a.unit == "ns"


def test_policy_reads_naive_as_local_and_rejects_dst_ambiguity():
    assert t2.to_utc_ns("2030-03-04 07:00", policy=NY) == pd.Timestamp("2030-03-04T12:00:00Z")
    assert t2.to_utc_ns("2030-07-04 07:00", policy=NY) == pd.Timestamp("2030-07-04T11:00:00Z")       # no silent UTC
    with pytest.raises(TemporalError, match="ambiguous"):
        t2.to_utc_ns("2030-11-03 01:30", policy=NY)
    with pytest.raises(TemporalError, match="does not exist"):
        t2.to_utc_ns("2030-03-10 02:30", policy=NY)


def test_policy_disambiguation_is_explicit():
    e = t2.TimezonePolicy("e", "America/New_York", ambiguous="earlier", nonexistent="shift_forward")
    l = t2.TimezonePolicy("l", "America/New_York", ambiguous="later")
    assert t2.to_utc_ns("2030-11-03 01:30", policy=e) == pd.Timestamp("2030-11-03T05:30:00Z")
    assert t2.to_utc_ns("2030-11-03 01:30", policy=l) == pd.Timestamp("2030-11-03T06:30:00Z")
    assert t2.to_utc_ns("2030-03-10 02:30", policy=e) == pd.Timestamp("2030-03-10T07:00:00Z")


@pytest.mark.parametrize("zone", ["EST", "UTC+5", "Mars/Olympus", "", "America/New_York/x"])
def test_policy_refuses_non_iana_zone(zone):
    with pytest.raises(TemporalError):
        t2.TimezonePolicy("p", zone)


def test_aware_input_ignores_policy():
    assert t2.to_utc_ns("2030-03-04T12:00:00Z", policy=NY) == pd.Timestamp(Z)


# ---- identity of instants
@PROFILE
@given(a=st.integers(0, 10**18), b=st.integers(0, 10**18))
def test_instant_key_injective(a, b):
    ta, tb = pd.Timestamp(a, unit="ns", tz="UTC"), pd.Timestamp(b, unit="ns", tz="UTC")
    assert (t2.instant_key(ta) == t2.instant_key(tb)) == (a == b)


def test_instant_key_unit_and_zone_independent_and_naive_refused():
    a = pd.Timestamp("2030-03-04T12:00:00Z").as_unit("s")
    b = pd.Timestamp("2030-03-04T07:00:00-05:00").as_unit("ns")
    assert t2.instant_key(a) == t2.instant_key(b) == "2030-03-04T12:00:00.000000000Z"
    assert t2.instant_key(pd.Timestamp("2030-03-04T12:00:00.000000001Z")) != t2.instant_key(a)
    with pytest.raises(TemporalError):
        t2.instant_key(pd.Timestamp("2030-03-04 12:00:00"))


# ---- records: missing stays missing, estimates
def test_nothing_required_and_nothing_filled():
    r = t2.TemporalRecordV2(event_time=Z)
    assert r.carried() == ("event_time",) and r.status("available_at") == "missing" and not r.visible_at("2031-01-01T00:00:00Z")


def test_receipt_and_ingestion_never_estimated():
    for f in ("received_at", "ingested_at"):
        with pytest.raises(TemporalError, match="never estimated"):
            t2.TemporalRecordV2(**{f: Z}, estimates=(t2.Estimate(f, "guess"),))
    with pytest.raises(TemporalError):
        t2.Estimate("received_at", "x")


def test_estimate_requires_value_and_method_and_is_labelled():
    with pytest.raises(TemporalError, match="absent field stays absent"):
        t2.TemporalRecordV2(estimates=(t2.Estimate("available_at", "m"),))
    with pytest.raises(TemporalError):
        t2.Estimate("available_at", " ")
    r = t2.TemporalRecordV2(available_at=Z, estimates=(t2.Estimate("available_at", "rule:x"),))
    assert r.status("available_at") == "estimated" and r.status("event_time") == "missing"
    assert t2.TemporalRecordV2(available_at=Z).status("available_at") == "observed"
    with pytest.raises(TemporalError):
        t2.TemporalRecordV2(available_at=Z, estimates=(t2.Estimate("available_at", "a"), t2.Estimate("available_at", "b")))


# ---- ordering invariants (observed only)
@pytest.mark.parametrize("early,late", [("event_time", "source_known_at"), ("event_time", "source_published_at"), ("source_known_at", "available_at"), ("source_published_at", "available_at"),
                                        ("source_published_at", "received_at"), ("source_known_at", "received_at"), ("received_at", "ingested_at"), ("source_published_at", "revision_time"),
                                        ("available_at", "decision_time")])
def test_each_observed_invariant_is_enforced(early, late):
    ok = t2.TemporalRecordV2(**{early: ts(1), late: ts(2)}).validate()
    assert ok
    with pytest.raises(TemporalError, match=late):
        t2.TemporalRecordV2(**{early: ts(2), late: ts(1)}).validate()


def test_received_after_available_is_legal_backfill():
    t2.TemporalRecordV2(available_at=ts(1), received_at=ts(9), ingested_at=ts(10)).validate()


def test_valid_interval():
    with pytest.raises(TemporalError):
        t2.TemporalRecordV2(valid_time=ts(2), valid_end=ts(2)).validate()
    with pytest.raises(TemporalError):
        t2.TemporalRecordV2(valid_end=ts(2)).validate()


@PROFILE
@given(st.lists(st.integers(0, 50), min_size=4, max_size=4))
def test_sorted_chain_always_valid_and_view_monotone(hours):
    a, b, c, d = sorted(hours)
    r = t2.TemporalRecordV2(event_time=ts(a), source_published_at=ts(b), received_at=ts(c), ingested_at=ts(d), available_at=ts(d)).validate()
    assert not r.visible_at(ts(d) - pd.Timedelta(1, "ns")) and r.visible_at(ts(d))


def test_mutation_swapping_event_and_available_is_caught():
    with pytest.raises(TemporalError):
        t2.TemporalRecordV2(event_time=ts(5), available_at=ts(1), source_published_at=ts(2)).validate()


# ---- scheduled records
def test_scheduled_types_have_their_own_constraints():
    s = t2.ScheduledRecord("scheduled_announcement", announced_at=ts(1), scheduled_for=ts(100), available_at=ts(1))
    assert s.visible_at(ts(2)) and not s.in_force_at(ts(200))
    f = t2.ScheduledRecord("future_effective", announced_at=ts(1), effective_time=ts(50), available_at=ts(1))
    assert f.visible_at(ts(2)) and not f.in_force_at(ts(10)) and f.in_force_at(ts(50))
    t2.ScheduledRecord("future_effective", announced_at=ts(5), effective_time=ts(1), available_at=ts(5))   # retroactive is legal
    with pytest.raises(TemporalError):
        t2.ScheduledRecord("scheduled_announcement", announced_at=ts(5), scheduled_for=ts(1))
    with pytest.raises(TemporalError):
        t2.ScheduledRecord("forecast", announced_at=ts(5), target_time=ts(5))
    with pytest.raises(TemporalError):
        t2.ScheduledRecord("forecast", announced_at=ts(5), target_time=ts(9), scheduled_for=ts(9))
    with pytest.raises(TemporalError):
        t2.ScheduledRecord("forecast", target_time=ts(9))
    with pytest.raises(TypeError):
        t2.ScheduledRecord("forecast", announced_at=ts(5), target_time=ts(9), event_time=ts(9))   # no event_time field: a scheduled item is not an observation


def test_observed_type_refuses_forward_dated_publication_that_scheduled_allows():
    with pytest.raises(TemporalError):
        t2.TemporalRecordV2(event_time=ts(10), source_published_at=ts(1)).validate()
    t2.ScheduledRecord("scheduled_announcement", announced_at=ts(1), scheduled_for=ts(10))


# ---- serialisation and migration
def test_roundtrip_v2_and_schedule():
    r = t2.TemporalRecordV2(event_time=Z, available_at="2030-03-05T00:00:00Z", estimates=(t2.Estimate("available_at", "m", ("event_time",), "n"),), revision_id=3)
    d = r.as_dict()
    assert d["schema_version"] == 2 and t2.read_record(d) == r and t2.read_record(t2.read_record(d).as_dict()) == r
    s = t2.ScheduledRecord("forecast", announced_at=ts(1), target_time=ts(9))
    assert t2.read_record(s.as_dict()) == s


def test_future_or_unknown_version_refused():
    for v in (0, 3, "2", True, None):
        with pytest.raises(TemporalError):
            t2.read_record({"schema_version": v})
    with pytest.raises(TemporalError):
        t2.read_record({"schema_version": 2, "bogus": 1})


def test_v1_known_time_split_requires_statement():
    old = v1.TemporalRecord(event_time=ts(0), publication_time=ts(1), receipt_time=ts(2), known_time=ts(3), available_time=ts(4), ingestion_time=ts(5), revision_id=1)
    with pytest.raises(TemporalError, match="ambiguous"):
        t2.from_v1(old)
    with pytest.raises(TemporalError):
        t2.from_v1(old, known_time_as="nonsense")
    a = t2.from_v1(old, known_time_as="source_known_at")
    assert (a.source_published_at, a.received_at, a.ingested_at, a.source_known_at, a.available_at) == (ts(1), ts(2), ts(5), ts(3), ts(4))
    assert a.status("available_at") == "observed"
    with pytest.raises(TemporalError):
        t2.from_v1(old, known_time_as="available_at")                            # a different available_time exists: the two meanings differ


def test_v1_bitemporal_meaning_marks_availability_estimated():
    old = v1.TemporalRecord(valid_time=ts(0), known_time=ts(3), available_time=ts(3), latency_policy="available_time = known_time (assumed)")
    a = t2.from_v1(old, known_time_as="available_at")
    assert a.available_at == ts(3) and a.status("available_at") == "estimated" and a.latency_policy.legacy_unstructured and a.source_known_at is None


def test_read_v1_mapping_and_stored_data_not_rewritten():
    d = old = v1.TemporalRecord(publication_time=ts(1), receipt_time=ts(2), available_time=ts(3)).as_dict()
    before = dict(d)
    r = t2.read_record(d)                                                       # no known_time: no statement needed
    assert r.received_at == ts(2) and d == before and old == before
    with pytest.raises(TemporalError, match="ambiguous"):
        t2.read_record({"known_time": Z})
    assert t2.read_record({"known_time": Z}, known_time_as="source_known_at").source_known_at == pd.Timestamp(Z)
    with pytest.raises(TemporalError, match="no timezone"):
        t2.read_record({"known_time": "2030-03-04 10:00"}, known_time_as="source_known_at")
    got = t2.read_record({"event_time": "2030-03-04 07:00"}, tz_policy=NY)
    assert got.event_time == pd.Timestamp(Z)


def test_v1_module_unchanged_semantics():
    assert "known_time" in v1.TIME_FIELDS and v1.TemporalRecord(known_time=Z).known_time == pd.Timestamp(Z)


def test_as_of_v2_matches_rule_and_revisions_never_change_past():
    revs = [t2.TemporalRecordV2(valid_time=ts(0), available_at=ts(h), revision_id=i, revision_time=ts(h)) for i, h in enumerate((1, 5, 9))]
    for h, want in ((0, None), (1, 0), (4, 0), (5, 1), (100, 2)):
        v = t2.as_of_v2(revs, ts(h))
        assert (v[ts(0)].revision_id if v else None) == want
    t2.check_revision_chain_v2(revs)
    with pytest.raises(TemporalError):
        t2.check_revision_chain_v2(revs[::-1])


# ---- strict boundary in front of the revision store
def test_strict_append_rejects_naive_and_applies_declared_policy(tmp_path):
    from src.dataplatform.revisions import RevisionStore
    from src.research.temporal_bridge import strict_append

    st_ = RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    with pytest.raises(TemporalError, match="no timezone"):
        strict_append(st_, "EURUSD", "2030-01-02T00:00:00Z", "2030-01-03 10:00:00", 1.1)
    assert st_.count() == 0                                                              # nothing was written
    r = strict_append(st_, "EURUSD", "2030-01-02T00:00:00Z", "2030-01-03T10:00:00-05:00", 1.1)
    assert r.known_time == "2030-01-03T15:00:00.000Z"
    r2 = strict_append(st_, "EURUSD", "2030-01-02T00:00:00Z", "2030-01-04 10:00", 1.2, tz_policy=NY)
    assert r2.known_time == "2030-01-04T15:00:00.000Z"
    with pytest.raises(TemporalError, match="ambiguous"):
        strict_append(st_, "EURUSD", "2030-11-02T00:00:00Z", "2030-11-03 01:30", 1.3, tz_policy=NY)
