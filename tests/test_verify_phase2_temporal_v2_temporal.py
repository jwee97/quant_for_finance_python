"""INDEPENDENT VERIFICATION of src/dataplatform/temporal_v2.py (eight-field contract, estimates, scheduled records, v1 migration, DST, instant_key) and research.temporal_bridge.strict_append.

Written by a verifier who wrote none of the code. Controls pass; defects are strict xfail pins (each fails for its stated reason under --runxfail). Synthetic data only; no network.
"""
from __future__ import annotations

import copy
import itertools
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.dataplatform import revisions as drv
from src.dataplatform import temporal_v2 as tv
from src.dataplatform.temporal import TemporalError, TemporalRecord
from src.research.temporal_bridge import strict_append

BOUNDED = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow], derandomize=True)
Z = lambda s: pd.Timestamp(s, tz="UTC")                                           # noqa: E731


# ------------------------------------------------------------------------------------------------------------------ ordering invariants of the OBSERVED record
CHAIN = [("event_time", "source_known_at"), ("event_time", "source_published_at"), ("source_known_at", "available_at"), ("source_published_at", "available_at"), ("source_published_at", "received_at"),
         ("source_known_at", "received_at"), ("received_at", "ingested_at"), ("source_published_at", "revision_time"), ("available_at", "decision_time")]


@pytest.mark.parametrize("earlier,later", CHAIN)
def test_each_documented_ordering_invariant_is_enforced_and_equality_is_allowed(earlier, later):
    ok = tv.TemporalRecordV2(**{earlier: "2024-01-02T00:00:00Z", later: "2024-01-02T00:00:00Z"}).validate()                  # equality is legal
    assert ok is not None
    tv.TemporalRecordV2(**{earlier: "2024-01-02T00:00:00Z", later: "2024-01-03T00:00:00Z"}).validate()
    with pytest.raises(TemporalError, match=later):
        tv.TemporalRecordV2(**{earlier: "2024-01-02T00:00:00Z", later: "2024-01-01T23:59:59.999999999Z"}).validate()


def test_the_invariant_table_is_exactly_the_documented_nine_and_nothing_else():
    assert sorted((i.earlier, i.later) for i in tv.INVARIANTS_V2.values()) == sorted(CHAIN)


def test_received_before_available_is_not_required_backfill_is_legal():
    tv.TemporalRecordV2(source_published_at="2010-01-01T00:00:00Z", available_at="2010-01-02T00:00:00Z", received_at="2026-01-01T00:00:00Z").validate()


def test_validity_interval_rules():
    with pytest.raises(TemporalError, match="valid_end without valid_time"):
        tv.TemporalRecordV2(valid_end="2024-01-02T00:00:00Z").validate()
    with pytest.raises(TemporalError, match="non-empty"):
        tv.TemporalRecordV2(valid_time="2024-01-02T00:00:00Z", valid_end="2024-01-02T00:00:00Z").validate()
    tv.TemporalRecordV2(valid_time="2024-01-02T00:00:00Z", valid_end="2024-01-02T00:00:00.000000001Z").validate()


def test_construction_does_not_check_order_but_as_of_does():
    bad = tv.TemporalRecordV2(event_time="2024-01-03T00:00:00Z", source_published_at="2024-01-02T00:00:00Z", available_at="2024-01-04T00:00:00Z")
    with pytest.raises(TemporalError):
        tv.as_of_v2([bad], "2024-02-01T00:00:00Z")


# ------------------------------------------------------------------------------------------------------------------ missing stays missing, estimates, never-estimated
def test_missing_fields_stay_missing_through_construction_serialisation_and_migration():
    r = tv.TemporalRecordV2(event_time="2024-01-01T00:00:00Z")
    assert r.carried() == ("event_time",)
    d = r.as_dict()
    assert all(d[n] is None for n in tv.TIME_FIELDS_V2 if n != "event_time")
    assert tv.TemporalRecordV2.from_mapping(d) == r
    v1 = TemporalRecord(event_time="2024-01-01T00:00:00Z")
    m = tv.from_v1(v1)
    assert m.carried() == ("event_time",) and m.status("received_at") == "missing" and m.status("ingested_at") == "missing" and m.estimates == ()
    assert tv.read_record(v1.as_dict()).carried() == ("event_time",)


def test_no_receipt_or_ingestion_time_is_ever_defaulted_from_another_field():
    r = tv.TemporalRecordV2(event_time="2024-01-01T00:00:00Z", source_published_at="2024-01-01T01:00:00Z", source_known_at="2024-01-01T01:00:00Z", available_at="2024-01-01T02:00:00Z")
    assert r.received_at is None and r.ingested_at is None
    assert tv.TemporalRecordV2.from_mapping({"available_at": "2024-01-01T02:00:00Z"}).received_at is None
    assert tv.ScheduledRecord("forecast", announced_at="2024-01-01T00:00:00Z", target_time="2024-02-01T00:00:00Z").received_at is None


@pytest.mark.parametrize("name", ["received_at", "ingested_at"])
def test_received_and_ingested_can_never_be_estimated_by_any_route(name):
    with pytest.raises(TemporalError, match="never estimated"):
        tv.Estimate(name, "m")
    with pytest.raises(TemporalError, match="never estimated"):
        tv.TemporalRecordV2.from_mapping({name: "2024-01-01T00:00:00Z", "estimates": [{"field": name, "method": "m"}]})
    with pytest.raises(TemporalError):
        tv.TemporalRecordV2(**{name: "2024-01-01T00:00:00Z"}, estimates=[{"field": name, "method": "m"}])
    with pytest.raises(TemporalError):
        tv.ScheduledRecord("forecast", announced_at="2024-01-01T00:00:00Z", target_time="2024-02-01T00:00:00Z", received_at="2024-01-01T00:00:00Z", estimates=[{"field": name, "method": "m"}])


def test_an_estimate_for_an_absent_field_is_refused_and_estimated_status_is_never_observed():
    with pytest.raises(TemporalError, match="absent field stays absent"):
        tv.TemporalRecordV2(estimates=[tv.Estimate("available_at", "m")])
    r = tv.TemporalRecordV2(available_at="2024-01-01T00:00:00Z", estimates=[tv.Estimate("available_at", "m")])
    assert r.status("available_at") == "estimated" and r.status("event_time") == "missing"
    with pytest.raises(TemporalError):
        r.status("nope")
    with pytest.raises(TemporalError, match="twice"):
        tv.TemporalRecordV2(available_at="2024-01-01T00:00:00Z", estimates=[tv.Estimate("available_at", "m"), tv.Estimate("available_at", "n")])


def test_estimate_basis_and_method_validation():
    with pytest.raises(TemporalError):
        tv.Estimate("available_at", "  ")
    with pytest.raises(TemporalError):
        tv.Estimate("available_at", "m", basis=("available_at",))
    with pytest.raises(TemporalError):
        tv.Estimate("available_at", "m", basis=("bogus",))
    with pytest.raises(TemporalError):
        tv.Estimate("bogus", "m")


def test_estimates_survive_a_round_trip_and_are_sorted_deterministically():
    r = tv.TemporalRecordV2(source_published_at="2024-01-01T00:00:00Z", available_at="2024-01-02T00:00:00Z", valid_time="2024-01-01T00:00:00Z",
                            estimates=[tv.Estimate("valid_time", "m2"), tv.Estimate("available_at", "m1", ("source_published_at",))])
    assert [e.field for e in r.estimates] == ["available_at", "valid_time"]
    assert tv.TemporalRecordV2.from_mapping(r.as_dict()) == r


def test_visible_at_fails_closed_without_available_at_and_is_inclusive():
    assert not tv.TemporalRecordV2(event_time="2024-01-01T00:00:00Z").visible_at("2030-01-01T00:00:00Z")
    r = tv.TemporalRecordV2(available_at="2024-01-02T00:00:00Z")
    assert r.visible_at("2024-01-02T00:00:00Z") and not r.visible_at("2024-01-01T23:59:59.999999999Z")
    with pytest.raises(TemporalError):
        r.visible_at("2024-01-02")                                                                                      # naive decision time refused


# ------------------------------------------------------------------------------------------------------------------ scheduled records are a separate type
def test_scheduled_record_has_no_event_time_and_allows_future_effective_information():
    assert "event_time" not in {f.name for f in __import__("dataclasses").fields(tv.ScheduledRecord)}
    fe = tv.ScheduledRecord("future_effective", announced_at="2024-01-01T00:00:00Z", available_at="2024-01-01T00:00:00Z", effective_time="2024-06-01T00:00:00Z")
    assert not fe.in_force_at("2024-05-31T23:59:59Z") and fe.in_force_at("2024-06-01T00:00:00Z")
    retro = tv.ScheduledRecord("future_effective", announced_at="2024-06-01T00:00:00Z", available_at="2024-06-01T00:00:00Z", effective_time="2024-01-01T00:00:00Z")      # retroactive: legal
    assert retro.in_force_at("2024-06-01T00:00:00Z") and not retro.in_force_at("2024-05-31T00:00:00Z")                                                               # not in force before it is available


@pytest.mark.parametrize("kw,match", [
    (dict(kind="scheduled_announcement", announced_at="2024-02-01T00:00:00Z", scheduled_for="2024-01-01T00:00:00Z"), "looks forward"),
    (dict(kind="forecast", announced_at="2024-02-01T00:00:00Z", target_time="2024-02-01T00:00:00Z"), "not after announced_at"),
    (dict(kind="forecast", announced_at="2024-02-01T00:00:00Z", target_time="2024-03-01T00:00:00Z", available_at="2024-01-31T00:00:00Z"), "available_at is before announced_at"),
    (dict(kind="forecast", announced_at="2024-02-01T00:00:00Z", target_time="2024-03-01T00:00:00Z", received_at="2024-03-01T00:00:00Z", ingested_at="2024-02-15T00:00:00Z"), "ingested_at is before received_at"),
    (dict(kind="forecast", announced_at="2024-02-01T00:00:00Z", target_time="2024-03-01T00:00:00Z", effective_time="2024-03-01T00:00:00Z"), "does not carry effective_time"),
    (dict(kind="future_effective", announced_at="2024-02-01T00:00:00Z"), "states effective_time"),
    (dict(kind="weird", announced_at="2024-02-01T00:00:00Z"), "kind must be"),
])
def test_scheduled_record_constraints(kw, match):
    with pytest.raises(TemporalError, match=match):
        tv.ScheduledRecord(**kw)


def test_scheduled_record_round_trip_dispatch_and_type_confusion_is_refused():
    s = tv.ScheduledRecord("forecast", announced_at="2024-01-01T00:00:00Z", target_time="2024-02-01T00:00:00Z", available_at="2024-01-01T00:00:00Z")
    d = s.as_dict()
    assert d["record_type"] == tv.SCHEDULED and tv.read_record(d) == s
    with pytest.raises(TemporalError):
        tv.TemporalRecordV2.from_mapping(d)                                                                                # a scheduled mapping is not an observed record
    o = tv.TemporalRecordV2(event_time="2024-01-01T00:00:00Z").as_dict()
    with pytest.raises(TemporalError):
        tv.ScheduledRecord.from_mapping(o)
    with pytest.raises(TemporalError, match="unknown"):
        tv.TemporalRecordV2.from_mapping({"event_time": "2024-01-01T00:00:00Z", "zzz": 1})
    with pytest.raises(TemporalError):
        tv.as_of_v2([s], "2024-01-01T00:00:00Z")                                                                           # as_of_v2 takes observed records only


# ------------------------------------------------------------------------------------------------------------------ v1 migration
V1_KNOWN = TemporalRecord(event_time="2024-01-01T00:00:00Z", publication_time="2024-01-01T01:00:00Z", receipt_time="2024-01-01T02:00:00Z", known_time="2024-01-01T03:00:00Z", ingestion_time="2024-01-01T04:00:00Z")


def test_v1_known_time_must_be_stated_and_the_reader_never_guesses():
    with pytest.raises(TemporalError, match="ambiguous"):
        tv.from_v1(V1_KNOWN)
    with pytest.raises(TemporalError, match="ambiguous"):
        tv.read_record(V1_KNOWN.as_dict())
    with pytest.raises(TemporalError):
        tv.from_v1(V1_KNOWN, known_time_as="whatever")
    with pytest.raises(TemporalError):
        tv.from_v1(V1_KNOWN, known_time_as="known_time")


def test_v1_migration_renames_and_labels_and_does_not_mutate_or_write_anything():
    stored = V1_KNOWN.as_dict()
    before = copy.deepcopy(stored)
    a = tv.read_record(stored, known_time_as="source_known_at")
    assert stored == before and a.source_known_at == V1_KNOWN.known_time and a.available_at is None and a.estimates == ()
    assert (a.source_published_at, a.received_at, a.ingested_at) == (V1_KNOWN.publication_time, V1_KNOWN.receipt_time, V1_KNOWN.ingestion_time)
    b = tv.read_record(stored, known_time_as="available_at")
    assert b.available_at == V1_KNOWN.known_time and b.status("available_at") == "estimated" and b.source_known_at is None
    assert V1_KNOWN.as_dict() == before
    for rec in (a, b):                                                                                            # idempotent: reading the serialisation of a read gives an equal record
        assert tv.read_record(rec.as_dict()) == rec and tv.read_record(tv.read_record(rec.as_dict()).as_dict()) == rec


def test_v1_available_time_conflicting_with_known_time_as_available_is_refused():
    v1 = TemporalRecord(known_time="2024-01-01T03:00:00Z", available_time="2024-01-01T05:00:00Z")
    with pytest.raises(TemporalError, match="different available_time"):
        tv.from_v1(v1, known_time_as="available_at")
    assert tv.from_v1(v1, known_time_as="source_known_at").available_at == v1.available_time


def test_v1_legacy_text_policy_becomes_legacy_and_marks_availability_estimated():
    v1 = TemporalRecord(event_time="2024-01-01T00:00:00Z", known_time="2024-01-02T00:00:00Z", available_time="2024-01-02T00:00:00Z", latency_policy="available_time = known_time (x)")
    r = tv.from_v1(v1, known_time_as="source_known_at")
    assert r.latency_policy.legacy_unstructured and r.status("available_at") == "estimated"


@pytest.mark.parametrize("bad", [0, 3, 99, "2", True, None, 2.5, [], "v2"])
def test_unknown_or_malformed_schema_versions_are_refused_by_name(bad):
    if bad is None:                                                                                                  # an explicit null is not "absent": the reader must not read it as v1
        with pytest.raises(TemporalError):
            tv.read_record({"schema_version": None, "event_time": "2024-01-01T00:00:00Z"})
        return
    with pytest.raises((TemporalError,)):
        tv.read_record({"schema_version": bad, "event_time": "2024-01-01T00:00:00Z"})


def test_read_record_refuses_non_mapping_and_naive_text_without_a_declared_policy():
    for bad in (None, [], "x", 5):
        with pytest.raises(TemporalError):
            tv.read_record(bad)
    with pytest.raises(TemporalError, match="no timezone"):
        tv.read_record({"event_time": "2024-01-01 00:00:00"})
    assert tv.read_record({"event_time": "2024-01-01 00:00:00"}, tz_policy=tv.TimezonePolicy("ny", "America/New_York")).event_time == Z("2024-01-01T05:00:00")


@pytest.mark.xfail(strict=True, reason="PIN P24.11.01: DatasetVersions-based manifests (research.datalayer.experiment_manifest) carry no schema_version (criterion: 'the DatasetVersions manifest gains schema_version')")
def test_pin_dataset_manifest_carries_a_schema_version(tmp_path):
    from src.research import datalayer as dl
    vs = dl.DatasetVersions(tmp_path / "v")
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True))
    info = vs.commit("px", df, known_at="2024-01-05", source="simulated")
    m = vs.manifest("px", info["version"] if isinstance(info, dict) else info)
    assert "schema_version" in m, sorted(m)


def test_gap_p24_08_01_no_revised_data_label_is_written_by_any_manifest():
    """Documented gap (not a pin: no API exists to attach it): the row requires 'a model trained with latest-vintage data is labelled revised-data in its manifest'."""
    import src.experiment.run_manifest as rm
    import inspect
    assert "revised" not in inspect.getsource(rm).lower()


# ------------------------------------------------------------------------------------------------------------------ DST and naive input
NY = lambda a="reject", n="reject": tv.TimezonePolicy("p", "America/New_York", a, n)                              # noqa: E731
GAPS = [("Europe/London", "2024-03-31 01:30"), ("America/New_York", "2024-03-10 02:30"), ("Australia/Lord_Howe", "2024-10-06 02:15"), ("Pacific/Apia", "2011-12-30 12:00")]
FOLDS = [("Europe/London", "2024-10-27 01:30"), ("America/New_York", "2024-11-03 01:30"), ("Australia/Lord_Howe", "2024-04-07 01:45")]
GAP_END_UTC = {"Europe/London": "2024-03-31T01:00:00Z", "America/New_York": "2024-03-10T07:00:00Z", "Australia/Lord_Howe": "2024-10-05T16:00:00Z", "Pacific/Apia": "2011-12-30T10:00:00Z"}


@pytest.mark.parametrize("zone,local", GAPS)
def test_nonexistent_local_time_refused_unless_disambiguated(zone, local):
    with pytest.raises(TemporalError, match="does not exist"):
        tv.to_utc_ns(local, policy=tv.TimezonePolicy("p", zone))
    with pytest.raises(TemporalError):
        tv.to_utc_ns(pd.Timestamp(local), policy=tv.TimezonePolicy("p", zone, "earlier", "reject"))               # fold choice does not unlock a gap


@pytest.mark.parametrize("zone,local", FOLDS)
def test_ambiguous_local_time_refused_unless_disambiguated_and_choices_differ_by_the_fold_length(zone, local):
    with pytest.raises(TemporalError, match="ambiguous"):
        tv.to_utc_ns(local, policy=tv.TimezonePolicy("p", zone))
    e = tv.to_utc_ns(local, policy=tv.TimezonePolicy("p", zone, "earlier"))
    l = tv.to_utc_ns(local, policy=tv.TimezonePolicy("p", zone, "later"))
    assert l - e == (pd.Timedelta(minutes=30) if zone == "Australia/Lord_Howe" else pd.Timedelta(hours=1)) and e < l
    with pytest.raises(TemporalError):
        tv.to_utc_ns(local, policy=tv.TimezonePolicy("p", zone, "reject", "shift_forward"))                           # gap choice does not unlock a fold


@pytest.mark.parametrize("zone,local", GAPS)
@pytest.mark.parametrize("unit", ["us", "ns"])
def test_shift_forward_gives_the_first_valid_instant_after_the_gap(zone, local, unit):
    if zone == "Pacific/Apia":
        pytest.xfail("see the strict pin test_pin_shift_forward_apia_lands_before_the_gap")
    got = tv.to_utc_ns(pd.Timestamp(local).as_unit(unit), policy=tv.TimezonePolicy("p", zone, nonexistent="shift_forward"))
    assert got == Z(GAP_END_UTC[zone]).as_unit("ns")


@pytest.mark.xfail(strict=True, reason="PIN T1: TimezonePolicy(nonexistent='shift_forward') on Pacific/Apia's skipped day 2011-12-30 returns 2011-12-29T23:00Z, ELEVEN HOURS BEFORE the gap ends (documented: 'first valid instant after the gap')")
def test_pin_shift_forward_apia_lands_before_the_gap():
    got = tv.to_utc_ns("2011-12-30 12:00", policy=tv.TimezonePolicy("p", "Pacific/Apia", nonexistent="shift_forward"))
    assert got == Z("2011-12-30T10:00:00")


@pytest.mark.xfail(strict=True, reason="PIN T2: nonexistent='shift_backward' is resolution dependent: the same wall-clock text read as microseconds vs nanoseconds gives instants 999 ns apart (pandas shifts by one input unit)")
def test_pin_shift_backward_does_not_depend_on_the_input_resolution():
    p = tv.TimezonePolicy("p", "Europe/London", nonexistent="shift_backward")
    a = tv.to_utc_ns("2024-03-31 01:30", policy=p)
    b = tv.to_utc_ns(pd.Timestamp("2024-03-31 01:30").as_unit("ns"), policy=p)
    assert a == b


def test_year_and_range_edges_and_unusable_instants_are_refused_not_wrapped():
    assert tv.instant_key("2262-04-11T23:47:16.854775807Z") == "2262-04-11T23:47:16.854775807Z"
    assert tv.instant_key("1677-09-21T00:12:43.145224193Z") == "1677-09-21T00:12:43.145224193Z"
    for bad in ("2262-04-11T23:47:16.854775808Z", "1677-09-21T00:12:43.145224192Z", "2016-12-31T23:59:60Z", "2024-02-30T00:00:00Z", "2024-01-01T00:00:00+25:00", "", "NaT", "now", "2024", 20240101, 1.5, True, None, float("nan")):
        with pytest.raises(TemporalError):
            tv.to_utc_ns(bad)
    assert tv.to_utc_ns("2038-01-19T03:14:08Z") == Z("2038-01-19T03:14:08")


def test_naive_input_is_rejected_in_every_form_at_to_utc_ns():
    import numpy as np
    for naive in ("2024-01-01", "2024-01-01 12:00", "2024-01-01T12:00:00", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01").to_pydatetime(), np.datetime64("2024-01-01")):
        with pytest.raises(TemporalError, match="no timezone"):
            tv.to_utc_ns(naive)
    with pytest.raises(TemporalError):
        tv.TemporalRecordV2(event_time="2024-01-01 12:00")
    with pytest.raises(TemporalError):
        tv.ScheduledRecord("forecast", announced_at="2024-01-01 00:00", target_time="2024-02-01T00:00:00Z")


@pytest.mark.parametrize("bad", [dict(zone="EST"), dict(zone="+05:00"), dict(zone="Not/AZone"), dict(zone=5), dict(zone="UTC", ambiguous="x"), dict(zone="UTC", nonexistent="x"), dict(zone="")])
def test_timezone_policy_refuses_abbreviations_offsets_and_unknown_choices(bad):
    with pytest.raises(TemporalError):
        tv.TimezonePolicy("p", **bad)
    with pytest.raises(TemporalError):
        tv.TimezonePolicy("bad name!", "UTC")


def test_policy_must_be_a_timezonepolicy_and_aware_input_ignores_it():
    with pytest.raises(TemporalError):
        tv.to_utc_ns("2024-01-01 00:00", policy="America/New_York")
    assert tv.to_utc_ns("2024-01-01T00:00:00+05:30", policy=NY()) == Z("2023-12-31T18:30:00")


# ------------------------------------------------------------------------------------------------------------------ instant_key injectivity (property tests)
def _independent_key(ns: int) -> str:
    sec, frac = divmod(ns, 10 ** 9)
    base = pd.Timestamp(sec, unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%S")
    return f"{base}.{frac:09d}Z"


NS = st.integers(min_value=-(2 ** 63) + 1, max_value=2 ** 63 - 1)


@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow], derandomize=True)
@given(NS)
def test_instant_key_matches_an_independent_formatter_for_1000_random_instants(ns):
    t = pd.Timestamp(ns, unit="ns", tz="UTC")
    assert tv.instant_key(t) == _independent_key(ns)


@BOUNDED
@given(NS, NS)
def test_instant_key_is_injective_and_order_preserving(a, b):
    ka, kb = tv.instant_key(pd.Timestamp(a, unit="ns", tz="UTC")), tv.instant_key(pd.Timestamp(b, unit="ns", tz="UTC"))
    assert (ka == kb) == (a == b) and (ka < kb) == (a < b)                                                        # fixed width, zero padded, years >= 1677: text order == instant order


@BOUNDED
@given(st.integers(-(2 ** 62), 2 ** 62), st.sampled_from(["us", "ns", "ms", "s"]), st.sampled_from([0, 330, -480, 345, 840, -720]))
def test_equal_instants_in_any_storage_unit_or_offset_have_one_key(ns, unit, off_min):
    t = pd.Timestamp(ns, unit="ns", tz="UTC")
    t_unit = t.floor("s" if unit == "s" else {"ms": "ms", "us": "us", "ns": "ns"}[unit]).as_unit(unit)
    local = t_unit.tz_convert(__import__("datetime").timezone(__import__("datetime").timedelta(minutes=off_min)))
    assert tv.instant_key(local) == tv.instant_key(t_unit)


def test_aware_naive_with_policy_and_utc_text_agree_and_distinct_instants_do_not_collide():
    p = tv.TimezonePolicy("p", "Asia/Kolkata")
    k1 = tv.instant_key(tv.to_utc_ns("2024-06-01 12:00", policy=p))
    assert k1 == tv.instant_key("2024-06-01T12:00:00+05:30") == tv.instant_key("2024-06-01T06:30:00Z")
    keys = {tv.instant_key(Z("2024-01-01") + pd.Timedelta(nanoseconds=i)) for i in range(1000)}
    assert len(keys) == 1000
    assert tv.instant_key("2024-01-01T00:00:00.1Z") != tv.instant_key("2024-01-01T00:00:00.100000001Z")


@BOUNDED
@given(st.lists(NS, min_size=1, max_size=8))
def test_record_round_trip_preserves_every_field_exactly(ns_list):
    names = list(tv.TIME_FIELDS_V2)[:len(ns_list)]
    sel = {n: pd.Timestamp(v, unit="ns", tz="UTC") for n, v in zip(names, ns_list)}
    r = tv.TemporalRecordV2(**sel)
    assert tv.TemporalRecordV2.from_mapping(r.as_dict()) == r
    assert {n: getattr(r, n).value for n in sel} == {n: v for n, v in zip(names, ns_list)}


# ------------------------------------------------------------------------------------------------------------------ as_of_v2 against a reference implementation (planted revision sequence)
@BOUNDED
@given(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 40), st.integers(0, 40)), min_size=1, max_size=14), st.integers(0, 45))
def test_as_of_v2_equals_a_dict_of_lists_reference_for_planted_revisions(rows, t):
    base = Z("2024-01-01")
    recs = [tv.TemporalRecordV2(valid_time=base + pd.Timedelta(days=k), available_at=base + pd.Timedelta(days=a), revision_time=base + pd.Timedelta(days=rev), revision_id=i)
            for i, (k, a, rev) in enumerate(rows)]
    got = tv.as_of_v2(recs, base + pd.Timedelta(days=t))
    ref: dict = {}
    for i, (k, a, rev) in enumerate(rows):
        if a <= t:
            ref.setdefault(k, []).append((a, rev, i))
    assert {key.normalize() for key in got} == {base + pd.Timedelta(days=k) for k in ref}
    for k, lst in ref.items():
        assert got[base + pd.Timedelta(days=k)].revision_id == max(lst)[2]


def test_first_release_and_latest_series_are_both_retrievable_through_the_store(tmp_path):
    s = drv.RevisionStore(str(tmp_path / "raw"), "ecb", "euro_fx_reference_rates")
    for kt, v in (("2024-01-02T00:00:00Z", 1.0), ("2024-01-05T00:00:00Z", 1.1), ("2024-01-09T00:00:00Z", 1.2)):
        s.append("EURUSD", "2024-01-01T00:00:00Z", kt, v)
    assert [r.value for r in s.first_release("EURUSD")] == [1.0]
    assert [r.value for r in s.as_of("2030-01-01T00:00:00Z", "EURUSD")] == [1.2]
    for t, want in (("2024-01-01T23:59:59Z", []), ("2024-01-02T00:00:00Z", [1.0]), ("2024-01-04T23:59:59Z", [1.0]), ("2024-01-05T00:00:00Z", [1.1]), ("2024-01-09T00:00:00Z", [1.2])):
        assert [r.value for r in s.as_of(t, "EURUSD")] == want


# ------------------------------------------------------------------------------------------------------------------ strict_append vs RevisionStore.append
def _store(tmp: Path) -> drv.RevisionStore:
    return drv.RevisionStore(str(tmp / "raw"), "ecb", "euro_fx_reference_rates")


def _state(s: drv.RevisionStore):
    return [(k, [(r.valid_time, r.known_time, r.seq, r.value, r.body_sha256) for r in v]) for k, v in sorted(s.chains().items())]


@BOUNDED
@given(st.lists(st.tuples(st.integers(0, 5), st.integers(0, 30), st.floats(0.5, 2.0, allow_nan=False)), min_size=1, max_size=8))
def test_strict_append_equals_store_append_on_valid_aware_inputs(items):
    with tempfile.TemporaryDirectory() as d:
        a, b = _store(Path(d) / "a"), _store(Path(d) / "b")
        base = Z("2024-01-01")
        for v, k, val in sorted(items, key=lambda x: (x[0], x[1])):
            vt, kt = (base + pd.Timedelta(days=v)).isoformat(), (base + pd.Timedelta(days=30 + k)).isoformat()
            try:
                ra = a.append("EURUSD", vt, kt, val)
            except Exception as exc:                                                                              # noqa: BLE001
                with pytest.raises(type(exc)):
                    strict_append(b, "EURUSD", vt, kt, val)
                continue
            rb = strict_append(b, "EURUSD", vt, kt, val)
            assert (ra.valid_time, ra.known_time, ra.value, ra.seq, ra.body_sha256) == (rb.valid_time, rb.known_time, rb.value, rb.seq, rb.body_sha256)
        assert _state(a) == _state(b)


def test_strict_append_refuses_naive_times_before_touching_the_store(tmp_path):
    s = _store(tmp_path)
    s.append("EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.0)
    before = _state(s)
    for vt, kt in (("2024-01-04", "2024-01-05T00:00:00Z"), ("2024-01-04T00:00:00Z", "2024-01-05"), (pd.Timestamp("2024-01-04"), "2024-01-05T00:00:00Z")):
        with pytest.raises(TemporalError, match="no timezone"):
            strict_append(s, "EURUSD", vt, kt, 1.0)
    with pytest.raises(TemporalError):
        strict_append(s, "EURUSD", "2024-01-04T00:00:00Z", "2024-01-05T00:00:00Z", 1.0, received_at="2024-01-06 00:00")
    assert _state(s) == before
    s.append("EURUSD", "2024-01-04", "2024-01-05", 1.0)                                                           # the legacy store still reads naive as UTC (documented, unchanged)
    assert any(k[1].startswith("2024-01-04") for k, _ in _state(s))


def test_strict_append_refuses_out_of_order_exactly_like_the_store(tmp_path):
    a, b = _store(tmp_path / "a"), _store(tmp_path / "b")
    for s in (a, b):
        s.append("EURUSD", "2024-01-02T00:00:00Z", "2024-01-10T00:00:00Z", 1.0)
    with pytest.raises(Exception) as ea:
        a.append("EURUSD", "2024-01-02T00:00:00Z", "2024-01-09T00:00:00Z", 1.1)
    with pytest.raises(type(ea.value)):
        strict_append(b, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-09T00:00:00Z", 1.1)
    assert _state(a) == _state(b)


def test_strict_append_with_a_policy_resolves_wall_clock_and_rejects_fold_and_gap(tmp_path):
    s = _store(tmp_path)
    p = tv.TimezonePolicy("ny", "America/New_York")
    r = strict_append(s, "EURUSD", "2024-06-03 09:00", "2024-06-03 10:00", 1.0, tz_policy=p)
    assert r.valid_time.startswith("2024-06-03T13:00:00") and r.known_time.startswith("2024-06-03T14:00:00")
    for vt in ("2024-03-10 02:30", "2024-11-03 01:30"):
        with pytest.raises(TemporalError):
            strict_append(s, "EURUSD", vt, "2025-01-01T00:00:00Z", 1.0, tz_policy=p)
    r2 = strict_append(s, "EURUSD", "2024-11-03 01:30", "2025-01-01T00:00:00Z", 1.0, tz_policy=tv.TimezonePolicy("ny", "America/New_York", "later"))
    assert r2.valid_time.startswith("2024-11-03T06:30:00")


@pytest.mark.xfail(strict=True, reason="PIN R1: strict_append without received_at passes None to RevisionStore.append, which stores retrieved_at := known_time in the raw fetch record, i.e. it FABRICATES a receipt time (owner directive: never fabricate receipt times; missing stays missing)")
def test_pin_strict_append_does_not_fabricate_a_receipt_time(tmp_path):
    import json as _json
    s = _store(tmp_path)
    try:
        r = strict_append(s, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1)
    except TemporalError:
        return                                                                                                       # refusing is an acceptable answer
    rec = _json.loads(next(Path(tmp_path).rglob(f"{r.fetch_id}.json")).read_text())
    assert rec.get("retrieved_at") != r.known_time, f"receipt time was set to the known_time {r.known_time}"


def test_strict_append_to_utc_ns_boundary_matches_pandas_isoformat_for_ns_precision(tmp_path):
    s = _store(tmp_path)
    with pytest.raises(Exception):                                                                                # the store refuses sub-millisecond text; the strict boundary must not make that silent
        strict_append(s, "EURUSD", "2024-01-02T00:00:00.000000001Z", "2024-01-03T00:00:00Z", 1.0)
    assert _state(s) == []


def test_sanity_tools_available():
    assert list(itertools.islice(tv.TIME_FIELDS_V2, 3)) == ["event_time", "valid_time", "valid_end"]
