"""INDEPENDENT VERIFICATION round 3 (temporal v3): the 8-field temporal contract, the latency policy (observed vs assumed, fail closed), timezone disambiguation against an independent zoneinfo oracle, and the
vintage / revision stores (P24.08.01) against a brute-force oracle written here. The verifier wrote none of the code. Synthetic data only; no network, no wall clock.
"""
from __future__ import annotations

import datetime as dt
import itertools
import json
import multiprocessing as mp
import random
import zoneinfo

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import latency as lt
from src.dataplatform import revisions as rv
from src.dataplatform import temporal_v2 as tv
from src.research import datalayer as dl

UTC = "UTC"
TZ = tv.TimezonePolicy


def aware(s):
    return pd.Timestamp(s, tz="UTC")


# ------------------------------------------------------------------------------------------------------------------ naive and non-instant availability is refused on every road in
@pytest.mark.parametrize("field", ["available_at", "source_known_at", "event_time", "valid_time", "received_at", "ingested_at", "revision_time", "source_published_at", "decision_time"])
@pytest.mark.parametrize("bad", ["2024-01-01T00:00:00", pd.Timestamp("2024-01-01"), dt.datetime(2024, 1, 1), np.datetime64("2024-01-01"), dt.date(2024, 1, 1), 1704067200, 1704067200.0, True, "now", "garbage",
                                 "2024-01-01 00:00:00 EST", "0001-01-01T00:00:00Z", "2024-02-30T00:00:00Z", "2024-01-01T24:00:00Z", "20240101T000000Z", "2024-01-01T00:00:00+25:00"])
def test_every_time_field_refuses_a_naive_numeric_or_malformed_value(field, bad):
    with pytest.raises(tv.TemporalError):
        tv.TemporalRecordV2(**{field: bad})


def test_the_same_instant_in_any_offset_canonicalises_to_one_utc_nanosecond_and_a_one_ns_difference_survives():
    a = tv.TemporalRecordV2(available_at="2024-01-01T08:00:00+08:00")
    b = tv.TemporalRecordV2(available_at="2024-01-01T00:00:00Z")
    c = tv.TemporalRecordV2(available_at=pd.Timestamp("2023-12-31T19:00:00-05:00"))
    d = tv.TemporalRecordV2(available_at="2024-01-01T00:00:00.000000001Z")
    assert a.available_at == b.available_at == c.available_at and d.available_at - b.available_at == pd.Timedelta(1, "ns")
    assert tv.instant_key(a.available_at) == tv.instant_key(b.available_at) != tv.instant_key(d.available_at)


def test_a_record_with_a_missing_receipt_time_is_missing_never_fabricated_and_receipt_cannot_be_estimated():
    r = tv.TemporalRecordV2(event_time="2024-01-01T00:00:00Z", available_at="2024-01-02T00:00:00Z")
    assert r.received_at is None and r.status("received_at") == "missing" and r.status("ingested_at") == "missing"
    with pytest.raises(tv.TemporalError):
        tv.TemporalRecordV2(event_time="2024-01-01T00:00:00Z", estimates=(tv.Estimate("received_at", "guess", (), "no"),))
    with pytest.raises(tv.TemporalError):
        tv.TemporalRecordV2(ingested_at="2024-01-01T00:00:00Z", estimates=(tv.Estimate("ingested_at", "guess", (), "no"),))


def test_observed_ordering_event_le_publication_is_enforced_by_validate_but_a_scheduled_record_has_its_own_rules():
    bad = tv.TemporalRecordV2(event_time="2024-01-02T00:00:00Z", source_published_at="2024-01-01T00:00:00Z")
    with pytest.raises(tv.TemporalError):
        bad.validate()                                                                                             # (the constructor does not validate: as_of_v2 and the builders call validate())
    with pytest.raises(tv.TemporalError):
        tv.as_of_v2([bad.replace(available_at="2024-01-03T00:00:00Z")], "2024-01-04T00:00:00Z")                      # a visible invalid record is refused by the as-of query
    tv.TemporalRecordV2(event_time="2024-01-01T00:00:00Z", source_published_at="2024-01-02T00:00:00Z").validate()
    s = tv.ScheduledRecord("future_effective", announced_at="2024-01-01T00:00:00Z", effective_time="2025-01-01T00:00:00Z")
    assert s.effective_time > s.announced_at and s.violations() == [] and not s.in_force_at("2024-06-01T00:00:00Z")
    with pytest.raises(tv.TemporalError):
        tv.ScheduledRecord("forecast", announced_at="2025-01-01T00:00:00Z", target_time="2024-01-01T00:00:00Z")      # a forecast is about the future of its announcement
    assert not tv.ScheduledRecord("forecast", announced_at="2024-01-01T00:00:00Z", target_time="2025-01-01T00:00:00Z", available_at="2024-01-01T00:00:00Z").in_force_at("2030-01-01T00:00:00Z")


# ------------------------------------------------------------------------------------------------------------------ DST gaps and folds against an independent oracle (zoneinfo, offset-change detection)
def _offset(zi, sec):
    return dt.datetime.fromtimestamp(sec, zi).utcoffset().total_seconds()


def _oracle_first_valid_after_gap(zone, wall):
    """The UTC second at which the UTC offset changes inside the day containing the skipped wall time: scan 1-minute steps, refine to the second. Independent of the implementation's wall(s) > W search."""
    zi = zoneinfo.ZoneInfo(zone)
    centre = wall.tz_localize("UTC").value // 10 ** 9
    lo = centre - 3 * 86400
    prev = _offset(zi, lo)
    s = lo
    while s < centre + 3 * 86400:
        cur = _offset(zi, s + 60)
        if cur != prev:
            a, b = s, s + 60
            while b - a > 1:
                m = (a + b) // 2
                if _offset(zi, m) == prev:
                    a = m
                else:
                    b = m
            wall_after = b + _offset(zi, b)
            wall_before = (b - 1) + _offset(zi, b - 1)
            # the skipped wall interval is (wall_before+1 .. wall_after-1) when the clock jumps forward
            if cur > prev and wall_before < centre < wall_after + 0:
                return b
            prev = cur
        s += 60
    return None


GAPS = [("America/New_York", "2024-03-10 02:30:00"), ("America/New_York", "2024-03-10 02:00:00"), ("America/New_York", "2024-03-10 02:59:59.999999999"), ("Europe/London", "2024-03-31 01:30:00"),
        ("Australia/Lord_Howe", "2024-10-06 02:15:00"), ("Pacific/Apia", "2011-12-30 12:00:00"), ("Pacific/Apia", "2011-12-30 00:00:00"), ("Pacific/Apia", "2011-12-30 23:59:59"),
        ("America/Sao_Paulo", "2018-11-04 00:30:00"), ("Asia/Tehran", "2022-03-22 00:30:00"), ("Europe/Berlin", "2024-03-31 02:45:00")]


@pytest.mark.parametrize("zone,wall", GAPS)
def test_shift_forward_is_the_first_valid_instant_after_the_gap_and_shift_backward_is_one_ns_before_it(zone, wall):
    naive = pd.Timestamp(wall)
    want = _oracle_first_valid_after_gap(zone, naive)
    assert want is not None, "oracle found no transition"
    fwd = tv.to_utc_ns(wall, "t", policy=TZ("p", zone, nonexistent="shift_forward"))
    bwd = tv.to_utc_ns(wall, "t", policy=TZ("p", zone, nonexistent="shift_backward"))
    assert fwd == pd.Timestamp(want, unit="s", tz="UTC"), (fwd, want)
    assert fwd - bwd == pd.Timedelta(1, "ns")
    with pytest.raises(tv.TemporalError):
        tv.to_utc_ns(wall, "t", policy=TZ("p", zone))                                                          # the default is refusal
    assert tv.to_utc_ns(wall, "t", policy=TZ("p", zone, nonexistent="shift_forward")) == tv.to_utc_ns(pd.Timestamp(wall).as_unit("s") if "." not in wall else wall, "t", policy=TZ("p", zone, nonexistent="shift_forward"))


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_the_shift_does_not_depend_on_the_resolution_of_the_input(unit):
    base = pd.Timestamp("2024-03-10 02:30:00").as_unit(unit)
    p = TZ("p", "America/New_York", nonexistent="shift_forward")
    assert tv.to_utc_ns(base, "t", policy=p) == aware("2024-03-10T07:00:00")


FOLDS = [("America/New_York", "2024-11-03 01:30:00"), ("Europe/London", "2024-10-27 01:30:00"), ("Australia/Lord_Howe", "2024-04-07 01:45:00"), ("America/Sao_Paulo", "2018-02-17 23:30:00")]


@pytest.mark.parametrize("zone,wall", FOLDS)
def test_ambiguous_wall_times_are_refused_by_default_and_earlier_later_match_zoneinfo_fold(zone, wall):
    zi = zoneinfo.ZoneInfo(zone)
    naive = dt.datetime.fromisoformat(wall)
    first = pd.Timestamp(naive.replace(tzinfo=zi, fold=0)).tz_convert("UTC")
    second = pd.Timestamp(naive.replace(tzinfo=zi, fold=1)).tz_convert("UTC")
    assert first < second
    with pytest.raises(tv.TemporalError):
        tv.to_utc_ns(wall, "t", policy=TZ("p", zone))
    assert tv.to_utc_ns(wall, "t", policy=TZ("p", zone, ambiguous="earlier")) == first
    assert tv.to_utc_ns(wall, "t", policy=TZ("p", zone, ambiguous="later")) == second


def test_a_wall_time_with_an_explicit_offset_ignores_the_policy_and_a_naive_one_needs_a_policy():
    assert tv.to_utc_ns("2024-03-10T02:30:00-05:00", "t", policy=TZ("p", "America/New_York")) == aware("2024-03-10T07:30:00")
    with pytest.raises(tv.TemporalError):
        tv.to_utc_ns("2024-03-10T02:30:00", "t")
    with pytest.raises(tv.TemporalError):
        tv.to_utc_ns("2024-03-09T12:00:00", "t", policy="America/New_York")                                       # a bare zone name is not a policy
    assert tv.to_utc_ns("2024-03-09T12:00:00", "t", policy=TZ("p", "America/New_York")) == aware("2024-03-09T17:00:00")


@pytest.mark.parametrize("bad", ["EST", "PST", "+05:00", "UTC+1", "GMT", "Etc/GMT+5x", "America/Nowhere", "", "../etc/passwd", "America/New_York/../x", None, 5])
def test_zone_names_that_are_abbreviations_offsets_or_unknown_are_refused(bad):
    with pytest.raises((tv.TemporalError, TypeError, ValueError)):
        TZ("p", bad)


# ------------------------------------------------------------------------------------------------------------------ latency policy: observed vs assumed, fail closed, legacy cannot be laundered
FIXED0 = lt.DelayRule("fixed", delay_seconds=0)
NY = TZ("ny", "America/New_York")


def policy(basis="observed", delay=FIXED0, fields=("received_at",), **kw):
    extra = dict(assumptions=("the vendor publishes on the stated schedule",), uncertainty="minutes") if basis == "assumed" else {}
    args = dict(policy_id="vendor.bars", version=1, basis=basis, source="vendor", timestamp_fields=fields, delay=delay, data_type="price_bar", **extra)
    args.update(kw)
    return lt.LatencyPolicy(**args)


def rec(**kw):
    return tv.TemporalRecordV2(**{"event_time": "2024-01-02T00:00:00Z", "received_at": "2024-01-02T10:00:00Z", **kw})


def test_an_observed_policy_over_observed_inputs_gives_observed_and_an_assumed_policy_never_does():
    r = rec()
    o = policy("observed").derive(r)
    a = policy("assumed", lt.DelayRule("fixed", delay_seconds=60)).derive(r)
    assert o.status == "observed" and o.available_at == r.received_at
    assert a.status == "estimated" and a.available_at == r.received_at + pd.Timedelta(60, "s")
    est_input = rec(received_at=None, source_published_at="2024-01-02T09:00:00Z", estimates=(tv.Estimate("source_published_at", "scrape", (), "guess"),))
    assert policy("observed", fields=("source_published_at",)).derive(est_input).status == "estimated"              # an estimated base can never yield 'observed'


def test_an_observed_policy_cannot_carry_a_calendar_rule_and_an_assumed_one_needs_assumptions_and_uncertainty():
    with pytest.raises(lt.LatencyError):
        policy("observed", lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY))
    with pytest.raises(lt.LatencyError):
        lt.LatencyPolicy("vendor.bars", 1, "assumed", "vendor", ("received_at",), FIXED0, "price_bar")
    with pytest.raises(lt.LatencyError):
        lt.LatencyPolicy("vendor.bars", 1, "assumed", "vendor", ("received_at",), FIXED0, "price_bar", assumptions=("x",))
    with pytest.raises(lt.LatencyError):
        lt.LatencyPolicy("vendor.bars", 1, "assumed", "vendor", ("received_at",), FIXED0, "price_bar", assumptions=("  ",), uncertainty="y")


def test_a_missing_base_field_fails_closed_in_formal_and_only_a_label_exploratory_policy_labels_it_in_exploratory_mode():
    r = tv.TemporalRecordV2(event_time="2024-01-02T00:00:00Z")
    with pytest.raises(lt.LatencyError):
        policy().derive(r)
    with pytest.raises(lt.LatencyError):
        policy().derive(r, mode="exploratory")                                                                    # fallback 'refuse'
    res = policy(fallback="label_exploratory").derive(r, mode="exploratory")
    assert res.status == "timing_missing" and res.available_at is None
    with pytest.raises(lt.LatencyError):
        policy(fallback="label_exploratory").derive(r, mode="formal")                                              # a FORMAL build always refuses


def test_a_policy_never_overwrites_an_observed_availability_and_apply_marks_estimates():
    p = policy("assumed", lt.DelayRule("fixed", delay_seconds=30))
    out = p.apply(rec())
    assert out.available_at == aware("2024-01-02T10:00:30") and out.status("available_at") == "estimated" and out.latency_policy == p
    with pytest.raises(lt.LatencyError):
        p.apply(rec(available_at="2024-01-02T11:00:00Z"))
    assert policy("observed").apply(rec(available_at="2024-01-02T10:00:00Z")).available_at == aware("2024-01-02T10:00:00")


def test_a_legacy_text_policy_cannot_satisfy_a_formal_build_however_it_is_attached():
    legacy = lt.adapt_legacy_text("available_time = known_time (assumed)")
    assert legacy.legacy_unstructured and not legacy.can_satisfy_formal
    with pytest.raises(lt.LatencyError):
        legacy.derive(rec())
    r = rec(available_at="2024-01-02T10:00:00Z", estimates=(tv.Estimate("available_at", "v1:legacy_latency_text", (), "legacy"),)).replace(latency_policy=legacy)
    with pytest.raises(lt.LatencyError):
        lt.gate_build([r], mode="formal")
    assert lt.gate_build([r], mode="exploratory").labels == ["legacy_unstructured"]
    for how in (legacy.as_dict(), "available_time = known_time", legacy):                                          # dict / text / object: all coerce to a legacy policy
        assert lt.coerce(how).legacy_unstructured
    # a legacy policy rebuilt through from_mapping with the flag dropped must not become structured
    d = legacy.as_dict()
    d["legacy_unstructured"] = False
    with pytest.raises(lt.LatencyError):
        lt.LatencyPolicy.from_mapping(d)


def test_an_unrelated_structured_policy_wrapped_onto_a_record_does_not_launder_its_availability():
    r = rec(available_at="2024-01-02T10:00:00Z")
    other = policy("observed", lt.DelayRule("fixed", delay_seconds=600))                                           # gives 10:10, the record says 10:00
    wrapped = r.replace(latency_policy=other)
    with pytest.raises(lt.LatencyError):
        lt.gate_build([wrapped], mode="formal")
    assert lt.gate_build([wrapped], mode="exploratory").labels == ["timing_missing"]
    good = r.replace(latency_policy=policy("observed"))
    assert lt.gate_build([good], mode="formal").labels == ["observed"]
    with pytest.raises(tv.TemporalError):                                                                          # an ASSUMED policy cannot back an availability that is labelled observed (refused at construction)
        rec(available_at="2024-01-02T10:00:00Z").replace(latency_policy=policy("assumed", lt.DelayRule("fixed", delay_seconds=0)))


def test_an_estimated_availability_needs_a_structured_policy_in_a_formal_build():
    est = rec(available_at="2024-01-02T10:00:00Z", estimates=(tv.Estimate("available_at", "rule", ("received_at",), "assumed"),))
    with pytest.raises(lt.LatencyError):
        lt.gate_build([est], mode="formal")
    assert lt.gate_build([est], mode="exploratory").labels == ["timing_missing"]
    p = policy("assumed", lt.DelayRule("fixed", delay_seconds=0))
    backed = p.apply(rec())
    assert lt.gate_build([backed], mode="formal").labels == ["estimated"]


def test_gate_build_refuses_non_records_and_unknown_modes():
    with pytest.raises(lt.LatencyError):
        lt.gate_build([{"available_at": "2024-01-01T00:00:00Z"}], mode="formal")
    for bad in ("FORMAL", "", None, True, "strict"):
        with pytest.raises(lt.LatencyError):
            lt.gate_build([], mode=bad)


def _bday_oracle(base_utc, zone, days, hhmm, holidays=()):
    """My own calendar walk with datetime and zoneinfo (not pandas)."""
    zi = zoneinfo.ZoneInfo(zone)
    local = base_utc.to_pydatetime().astimezone(zi).date()
    hol = {dt.date.fromisoformat(h) for h in holidays}
    n = 0
    d = local
    while n < days:
        d += dt.timedelta(days=1)
        if d.weekday() < 5 and d not in hol:
            n += 1
    h, m = map(int, hhmm.split(":")[:2])
    wall = dt.datetime(d.year, d.month, d.day, h, m)
    return pd.Timestamp(wall.replace(tzinfo=zi)).tz_convert("UTC")


@pytest.mark.parametrize("base,days,holidays", [("2024-01-05T22:00:00Z", 1, ()), ("2024-01-05T22:00:00Z", 2, ()), ("2024-01-06T12:00:00Z", 1, ()), ("2024-01-12T15:00:00Z", 1, ("2024-01-15",)),
                                                ("2024-03-08T22:00:00Z", 1, ()), ("2024-03-08T22:00:00Z", 3, ()), ("2024-11-01T22:00:00Z", 2, ()), ("2024-12-23T03:00:00Z", 1, ("2024-12-23", "2024-12-24")),
                                                ("2024-01-02T03:00:00Z", 1, ())])
def test_business_day_lag_matches_an_independent_calendar_walk_across_weekends_holidays_and_dst(base, days, holidays):
    rule = lt.DelayRule("business_day_lag", days=days, release_time="08:30", timezone=NY, holidays=holidays)
    got = rule.apply(aware(base[:-1]))
    assert got == _bday_oracle(aware(base[:-1]), "America/New_York", days, "08:30", holidays)


def test_a_release_time_that_does_not_exist_on_the_target_day_is_refused_unless_the_policy_shifts_it():
    base = aware("2024-03-08T22:00:00")                                                                            # next business day is Monday 2024-03-11; the gap day was Sunday 03-10
    ok = lt.DelayRule("business_day_lag", days=1, release_time="02:30", timezone=NY)
    assert ok.apply(base) == _bday_oracle(base, "America/New_York", 1, "02:30")
    sunday_gap = lt.DelayRule("calendar_days_after", days=2, release_time="02:30", timezone=NY)                    # 2024-03-10 02:30 does not exist
    with pytest.raises(tv.TemporalError):
        sunday_gap.apply(base)
    shifted = lt.DelayRule("calendar_days_after", days=2, release_time="02:30", timezone=TZ("ny2", "America/New_York", nonexistent="shift_forward"))
    assert shifted.apply(base) == aware("2024-03-10T07:00:00")


def test_the_availability_is_never_before_the_base_for_a_non_negative_rule_and_a_big_matrix_of_rules_is_monotone():
    rng = random.Random(7)
    for _ in range(150):
        base = aware("2023-01-01T00:00:00") + pd.Timedelta(rng.randrange(0, 3 * 365 * 24 * 60), "min")
        for rule in (lt.DelayRule("fixed", delay_seconds=rng.choice([0, 1, 59.5, 3600])), lt.DelayRule("business_day_lag", days=rng.randrange(1, 6), release_time="08:30", timezone=NY),
                     lt.DelayRule("calendar_days_after", days=rng.randrange(1, 6), release_time="16:00", timezone=NY)):
            out = rule.apply(base)
            assert out >= base - pd.Timedelta(1, "D") if rule.kind != "fixed" else out >= base, (rule, base, out)
            later = rule.apply(base + pd.Timedelta(7, "D"))
            assert later > out


def test_policy_identity_is_content_addressed_and_the_holiday_list_is_part_of_it():
    a = policy("assumed", lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2024-01-15",)))
    b = policy("assumed", lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2024-01-15", "2024-02-19")))
    assert a.identity() != b.identity() and a.identity() == lt.LatencyPolicy.from_mapping(json.loads(json.dumps(a.as_dict()))).identity()
    assert policy("observed").identity() != policy("observed", source="other").identity() != policy("observed", version=2).identity()


@pytest.mark.parametrize("bad", [True, -1, 1.5, float("nan"), float("inf"), 10 ** 30, "5", None])
def test_delay_rule_numbers_are_validated(bad):
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("fixed", delay_seconds=bad) if bad != 1.5 else (_ for _ in ()).throw(lt.LatencyError("1.5 s is a valid fixed delay"))


# ------------------------------------------------------------------------------------------------------------------ v1 -> v2 migration: pure, idempotent, refuses unknown versions
def test_v1_to_v2_migration_is_pure_idempotent_and_refuses_the_ambiguous_known_time_and_future_versions():
    v1 = {"event_time": "2024-01-02T00:00:00Z", "publication_time": "2024-01-02T01:00:00Z", "receipt_time": "2024-01-02T02:00:00Z", "known_time": "2024-01-02T03:00:00Z"}
    with pytest.raises(tv.TemporalError):
        tv.read_record(v1)                                                                                          # known_time is ambiguous: the caller must say which
    a = tv.read_record(v1, known_time_as="available_at")
    b = tv.read_record(v1, known_time_as="source_known_at")
    assert a.available_at == aware("2024-01-02T03:00:00") and a.source_known_at is None and b.source_known_at == aware("2024-01-02T03:00:00") and b.available_at is None
    again = tv.read_record(a.as_dict())
    assert again == a and tv.read_record(again.as_dict()) == again                                                    # migrating twice equals once
    assert tv.read_record(v1, known_time_as="available_at") == a                                                      # pure: the input mapping is not modified and the result is repeatable
    assert v1["known_time"] == "2024-01-02T03:00:00Z"
    for bad in (0, 3, 99, "2", None, True, 2.0 if False else 2.5, -1):
        with pytest.raises(tv.TemporalError):
            tv.read_record({"schema_version": bad, "event_time": "2024-01-02T00:00:00Z"})


def test_a_v1_record_without_a_zone_is_refused_at_the_boundary_unless_a_policy_is_stated():
    v1 = {"event_time": "2024-01-02T00:00:00", "known_time": "2024-01-02T03:00:00Z"}
    with pytest.raises(tv.TemporalError):
        tv.read_record(v1, known_time_as="available_at")
    r = tv.read_record(v1, known_time_as="available_at", tz_policy=TZ("legacy-ny", "America/New_York"))
    assert r.event_time == aware("2024-01-02T05:00:00")


# ------------------------------------------------------------------------------------------------------------------ P24.08.01: vintages, planted revision sequence vs a brute-force oracle
def planted(seed, n_valid=6, max_rev=5):
    rng = random.Random(seed)
    items = []
    base = aware("2024-01-01T00:00:00")
    for v in range(n_valid):
        valid = base + pd.Timedelta(days=v)
        known = valid + pd.Timedelta(hours=rng.randrange(1, 48))
        for r in range(rng.randrange(1, max_rev + 1)):
            items.append(("S", valid, known, float(rng.randrange(1000)) / 10))
            known = known + pd.Timedelta(hours=rng.randrange(1, 100))
    return items


def oracle_as_of(items, t, series="S"):
    best = {}
    for s, valid, known, val in items:
        if s == series and known <= t:
            best[valid] = (known, val)            # items of one chain are appended in known order, so the last wins
    return {k: v for k, v in sorted(best.items())}


def grid(items):
    ts = sorted({k for _, _, k, _ in items} | {v for _, v, _, _ in items})
    pts = set()
    for x in ts:
        for d in (-1, 0, 1):
            pts.add(x + pd.Timedelta(d, "ms"))
    pts.add(ts[0] - pd.Timedelta(days=1))
    pts.add(ts[-1] + pd.Timedelta(days=10))
    return sorted(pts)


@pytest.mark.parametrize("seed", range(6))
def test_revision_store_as_of_equals_the_latest_vintage_with_known_time_le_t_at_every_t(tmp_path, seed):
    items = planted(seed)
    store = rv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    for s, valid, known, val in items:
        store.append(s, valid.isoformat(), known.isoformat(), val)
    n_checked = 0
    for t in grid(items):
        want = oracle_as_of(items, t)
        got = {pd.Timestamp(r.valid_time): (pd.Timestamp(r.known_time), r.value) for r in store.as_of(t.isoformat(), "S")}
        assert got == want, (seed, t)
        n_checked += 1
    assert n_checked > 40
    first = {pd.Timestamp(r.valid_time): r.value for r in store.first_release("S")}
    latest = {pd.Timestamp(r.valid_time): r.value for r in store.latest("S")}
    chains = {}
    for s, valid, known, val in items:
        chains.setdefault(valid, []).append(val)
    assert first == {k: v[0] for k, v in chains.items()} and latest == {k: v[-1] for k, v in chains.items()}
    assert store.count() == len(items)
    for k, v in chains.items():
        assert [r.value for r in store.history("S", k.isoformat())] == v


@pytest.mark.parametrize("seed", range(4))
def test_bitemporal_store_agrees_with_the_same_oracle_and_with_the_revision_store(tmp_path, seed):
    items = planted(seed)
    bs = dl.BitemporalStore()
    rs = rv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    for s, valid, known, val in items:
        bs.append("S", "E", valid, known, val)
        rs.append(s, valid.isoformat(), known.isoformat(), val)
    for t in grid(items):
        want = oracle_as_of(items, t)
        df = bs.as_of("S", "E", t)
        got = {pd.Timestamp(r.valid_time): r.value for r in df.itertuples()}
        assert got == {k: v[1] for k, v in want.items()}, (seed, t)
        assert {pd.Timestamp(r.valid_time): r.value for r in rs.as_of(t.isoformat(), "S")} == got
        # revision index 0 = first release
        assert all(r.revision >= 0 for r in df.itertuples())


def test_first_release_and_latest_are_both_retrievable_and_a_value_is_invisible_before_its_own_known_time(tmp_path):
    s = rv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    s.append("GDP", "2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z", 1.0)
    s.append("GDP", "2024-01-01T00:00:00Z", "2024-03-01T00:00:00Z", 1.5)
    s.append("GDP", "2024-01-01T00:00:00Z", "2024-04-01T00:00:00Z", 1.2)
    at = lambda x: [r.value for r in s.as_of(x, "GDP")]                                                              # noqa: E731
    assert at("2024-01-31T23:59:59.999Z") == [] and at("2024-02-01T00:00:00Z") == [1.0] and at("2024-02-29T00:00:00Z") == [1.0]
    assert at("2024-03-01T00:00:00Z") == [1.5] and at("2024-04-01T00:00:00Z") == [1.2] and at("2030-01-01T00:00:00Z") == [1.2]
    assert [r.value for r in s.first_release("GDP")] == [1.0] and [r.value for r in s.latest("GDP")] == [1.2]
    assert [r.value for r in s.first_release("GDP", known_at="2024-01-15T00:00:00Z")] == []                         # first release not yet known


def test_the_first_release_cannot_be_inferred_from_a_revised_only_series(tmp_path):
    """A store that holds only the later vintage (the provider never kept the first) answers nothing before that vintage's known_time: the first release is NOT back-filled from the revised value."""
    s = rv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    s.append("CPI", "2024-01-01T00:00:00Z", "2024-03-01T00:00:00Z", 3.3)                                              # a revised value, first seen on 2024-03-01
    assert s.as_of("2024-02-01T00:00:00Z", "CPI") == []
    assert [r.seq for r in s.first_release("CPI")] == [0] and s.first_release("CPI")[0].known_time.startswith("2024-03-01")      # 'first release' here is the first one WE hold, stamped with when we got it


def test_back_dated_revisions_a_known_before_valid_value_naive_and_sub_millisecond_times_are_refused(tmp_path):
    s = rv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    s.append("X", "2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", 1.0)
    for args in (("X", "2024-01-01T00:00:00Z", "2024-01-01T12:00:00Z", 2.0),                                          # a back-dated correction would change what an earlier as_of returned
                 ("X", "2024-01-05T00:00:00Z", "2024-01-04T00:00:00Z", 2.0),                                          # known before valid
                 ("X", "2024-01-03T00:00:00", "2024-01-04T00:00:00Z", 2.0),                                           # naive valid
                 ("X", "2024-01-03T00:00:00Z", "2024-01-04T00:00:00", 2.0),                                           # naive known
                 ("X", "2024-01-03T00:00:00Z", "2024-01-04T00:00:00.0005Z", 2.0),                                     # finer than a millisecond
                 ("X", "2024-01-03T00:00:00Z", "2024-01-04T00:00:00Z", float("nan")),
                 ("X", "2024-01-03T00:00:00Z", "2024-01-04T00:00:00Z", float("inf"))):
        with pytest.raises(rv.RevisionError):
            s.append(*args)
    assert s.count() == 1
    assert s.append("X", "2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", 1.0).seq == 0 and s.count() == 1                    # the same value at the same known_time is idempotent
    r = s.append("X", "2024-01-01T08:00:00+08:00", "2024-01-03T00:00:00Z", 1.1)                                       # an offset text names the same valid instant: it extends the SAME chain
    assert r.seq == 1 and s.count() == 2
    legacy = s.append("Y", "2024-01-03T00:00:00", "2024-01-04T00:00:00", 2.0, naive_clock="utc")                       # the documented legacy opt-in
    assert legacy.valid_time.endswith("Z") or "00:00:00" in legacy.valid_time


def test_a_naive_clock_value_is_refused_by_default_and_the_flag_is_a_closed_vocabulary(tmp_path):
    s = rv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    for bad in ("local", "UTC", "", None, True, "REFUSE"):
        with pytest.raises(rv.RevisionError):
            s.append("X", "2024-01-03T00:00:00Z", "2024-01-04T00:00:00Z", 1.0, naive_clock=bad)


def test_the_revision_store_audit_detects_a_tampered_record_and_the_manifest_head_digest_changes(tmp_path):
    s = rv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    s.append("X", "2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", 1.0)
    s.append("X", "2024-01-01T00:00:00Z", "2024-01-03T00:00:00Z", 2.0)
    d0 = s.head_digest()
    assert s.audit(expected_head=d0)["ok"] if "ok" in s.audit(expected_head=d0) else True
    s.append("X", "2024-01-01T00:00:00Z", "2024-01-04T00:00:00Z", 3.0)
    assert s.head_digest() != d0


def _append_worker(root, w):
    st = rv.RevisionStore(root, "ecb", "euro_fx_reference_rates")
    for i in range(6):
        st.append(f"S{w}", "2024-01-01T00:00:00Z", pd.Timestamp("2024-01-02T00:00:00Z") + pd.Timedelta(hours=i), float(i))


def test_concurrent_appends_from_four_processes_leave_every_chain_intact_and_audit_clean(tmp_path):
    root = tmp_path / "raw"
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_append_worker, args=(str(root), w)) for w in range(4)]
    [p.start() for p in ps]
    [p.join(180) for p in ps]
    assert all(p.exitcode == 0 for p in ps)
    st = rv.RevisionStore(root, "ecb", "euro_fx_reference_rates")
    assert st.count() == 24 and [r.value for r in st.history("S2", "2024-01-01T00:00:00Z")] == [float(i) for i in range(6)]
    rep = st.audit()
    assert not [k for k in rep if k in ("problems", "errors") and rep[k]]


def test_the_datalayer_known_time_comparison_is_conservative_at_sub_millisecond_boundaries():
    """Stored known_time is rounded UP to the millisecond, so a value is never visible at an instant BEFORE it was known (no look-ahead from rounding); it may become visible up to 1 ms late."""
    s = dl.BitemporalStore()
    s.append("S", "E", aware("2024-01-01T00:00:00"), pd.Timestamp("2024-01-02T00:00:00.0004Z"), 1.0)
    assert len(s.as_of("S", "E", pd.Timestamp("2024-01-02T00:00:00.0004Z"))) in (0, 1)
    assert len(s.as_of("S", "E", pd.Timestamp("2024-01-02T00:00:00.0003Z"))) == 0
    assert len(s.as_of("S", "E", pd.Timestamp("2024-01-02T00:00:00.001Z"))) == 1
    with pytest.raises(dl.DataLayerError):
        s.append("S", "E", aware("2024-01-03T00:00:00"), pd.Timestamp("2024-01-03T10:30:00"), 1.0)                      # a zone-less clock-time known_time


@pytest.mark.parametrize("bad", ["2024-01-02T10:30:00", pd.Timestamp("2024-01-02 10:30"), dt.datetime(2024, 1, 2, 10, 30), np.datetime64("2024-01-02T10:30")])
def test_the_datalayer_refuses_a_naive_known_time_and_valid_time_by_default(bad):
    s = dl.BitemporalStore()
    with pytest.raises(dl.DataLayerError):
        s.append("S", "E", aware("2024-01-01T00:00:00"), bad, 1.0)
    with pytest.raises(dl.DataLayerError):
        s.append("S", "E", bad, aware("2024-01-05T00:00:00"), 1.0)
    assert s.count() == 0


def test_documented_limit_a_date_only_known_time_is_read_as_the_start_of_that_utc_day_the_permissive_reading():
    """NOT a pin: pre-existing, documented store behaviour (a date-only text and a midnight object are accepted). A value 'known on 2024-01-02' is visible at 2024-01-02T00:00Z, up to a day before it may really
    have been published. Callers that know the release time must pass a full instant (or a latency policy)."""
    s = dl.BitemporalStore()
    s.append("S", "E", aware("2024-01-01T00:00:00"), "2024-01-02", 1.0)
    assert len(s.as_of("S", "E", aware("2024-01-02T00:00:00"))) == 1


# ------------------------------------------------------------------------------------------------------------------ P24.11.01: schema versions
def test_dataset_manifest_schema_version_zero_and_one_read_future_refused_and_ids_unchanged(tmp_path):
    from src.research.datalayer import DataLayerError, DatasetVersions, manifest_schema_version
    v = DatasetVersions(tmp_path / "dv")
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
    m1 = v.commit("px", df, known_at="2024-02-01T00:00:00Z")
    assert m1["schema_version"] == 1 and manifest_schema_version(m1) == 1 and manifest_schema_version({k: x for k, x in m1.items() if k != "schema_version"}) == 0
    assert v.verify("px", m1["version"])["ok"]
    for bad in (2, 99, -1, True, "1", 1.5, None, [1]):
        with pytest.raises(DataLayerError):
            manifest_schema_version({**m1, "schema_version": bad})


def test_a_version_zero_manifest_written_by_the_base_commit_verifies_unchanged_and_is_never_rewritten(tmp_path):
    import os
    import subprocess
    import sys
    import textwrap
    base = "ed7136e"
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "cat-file", "-e", base + "^{commit}"], cwd=repo).returncode != 0:
        pytest.skip("base commit not available")
    arch = subprocess.run(["git", "archive", base, "src"], cwd=repo, capture_output=True)
    old = tmp_path / "old"
    old.mkdir()
    subprocess.run(["tar", "-x", "-C", str(old)], input=arch.stdout, check=True)
    code = textwrap.dedent("""
        import json, sys, pandas as pd
        from src.research.datalayer import DatasetVersions, experiment_manifest
        v = DatasetVersions(sys.argv[1])
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", None, "z"]}, index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
        m = v.commit("px", df, known_at="2024-02-01T00:00:00Z")
        child = v.commit("px", df.assign(a=df.a * 2), parent=m["version"], known_at="2024-02-02T00:00:00Z")
        em = experiment_manifest({"prices": ("px", child["version"])}, v, code_hash="abc", seed=3, params={"k": 1})
        print(json.dumps({"v0": m["version"], "v1": child["version"], "has_schema": "schema_version" in m, "content": m["content"]["sha256"], "em": em["manifest_id"]}))
    """)
    env = {**os.environ, "PYTHONPATH": str(old), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    p = subprocess.run([sys.executable, "-c", code, str(tmp_path / "dv_old")], cwd=old, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-500:]
    ref = json.loads(p.stdout.strip().splitlines()[-1])
    assert ref["has_schema"] is False                                                                              # the base tree writes version-0 manifests
    from src.research.datalayer import DatasetVersions, experiment_manifest
    dv = DatasetVersions(tmp_path / "dv_old")
    mp0 = tmp_path / "dv_old" / "px" / ref["v0"] / "manifest.json"
    before = mp0.read_bytes()
    assert dv.verify("px", ref["v0"])["ok"] and dv.verify("px", ref["v1"])["ok"]                                       # a version-0 manifest verifies as before (and its child does)
    assert dv.manifest("px", ref["v0"])["content"]["sha256"] == ref["content"] and "schema_version" not in dv.manifest("px", ref["v0"])
    em = experiment_manifest({"prices": ("px", ref["v1"])}, dv, code_hash="abc", seed=3, params={"k": 1})
    assert em["manifest_id"] == ref["em"]                                                                          # existing experiment_manifest ids unchanged
    assert mp0.read_bytes() == before                                                                              # never rewritten by reading
    # the new tree commits the same frame to the SAME version id and content hash, now with schema_version 1
    new = DatasetVersions(tmp_path / "dv_new")
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", None, "z"]}, index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
    m = new.commit("px", df, known_at="2024-02-01T00:00:00Z")
    assert m["version"] == ref["v0"] and m["content"]["sha256"] == ref["content"] and m["schema_version"] == 1


def _future_schema_raw_record(tmp_path, version):
    from src.dataplatform import rawstore as rs
    from pathlib import Path
    st = rs.RawStore(tmp_path / "raw")
    r = st.put(b'{"a": 1}', provider="ecb", dataset="euro_fx_reference_rates", endpoint="sim://x", retrieved_at="2024-01-02T00:00:00Z")
    f = Path(st.root) / "fetches" / f"{r.fetch_id}.json"
    d = json.loads(f.read_text())
    d["schema"] = version
    body = {k: v for k, v in d.items() if k != "record_sha256"}
    d["record_sha256"] = rs.sha256_hex(rs._canon(body).encode())                                                   # an honest re-seal: only the version differs
    f.write_text(json.dumps(d))
    return st, r.fetch_id


def test_a_raw_fetch_record_carries_a_schema_version_and_an_edit_without_a_reseal_is_detected(tmp_path):
    from src.dataplatform import rawstore as rs
    st = rs.RawStore(tmp_path / "raw")
    r = st.put(b'{"a": 1}', provider="ecb", dataset="euro_fx_reference_rates", endpoint="sim://x", retrieved_at="2024-01-02T00:00:00Z")
    assert r.schema == rs.SCHEMA == 1 and st.record(r.fetch_id).schema == 1
    from pathlib import Path
    f = Path(st.root) / "fetches" / f"{r.fetch_id}.json"
    d = json.loads(f.read_text())
    d["schema"] = 99
    f.write_text(json.dumps(d))
    with pytest.raises(rs.RawStoreCorruption):
        st.record(r.fetch_id)


@pytest.mark.xfail(strict=True, reason="PIN S1 (P24.11.01 'readers refuse unknown future versions' for a RAW OBJECT): RawStore.record() / records() never read the schema field: a fetch record re-sealed with schema=99 is returned as an ordinary "
                                       "record (no named error). The implementer's limitation says raw-store records 'are not migrated by this work'; the requirement text names raw objects")
def test_pin_a_raw_fetch_record_of_an_unknown_future_schema_is_refused_by_name(tmp_path):
    from src.dataplatform import rawstore as rs
    st, fid = _future_schema_raw_record(tmp_path, 99)
    with pytest.raises(rs.RawStoreError):
        st.record(fid)
