"""INDEPENDENT VERIFICATION of src/dataplatform/latency.py (structured latency policy, derivation, fail-closed gate, legacy adapter). Verifier wrote none of the code."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import zoneinfo

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.dataplatform import latency as lt
from src.dataplatform import temporal_v2 as tv
from src.dataplatform.temporal import TemporalError

NYP = tv.TimezonePolicy("ny", "America/New_York")
Z = lambda s: pd.Timestamp(s, tz="UTC")                                                                           # noqa: E731
BOUNDED = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow], derandomize=True)


def pol(**k):
    d = dict(policy_id="macro.v1", version=1, basis="assumed", source="provider doc 2026", timestamp_fields=("source_published_at",),
             delay=lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NYP, holidays=("2024-07-04",)), data_type="macro_release", assumptions=("released 08:30 local",), uncertainty="+-1h")
    d.update(k)
    return lt.LatencyPolicy(**d)


def rec(**k):
    return tv.TemporalRecordV2(**k)


# ------------------------------------------------------------------------------------------------------------------ structured validation
@pytest.mark.parametrize("kw", [dict(delay_seconds=True), dict(delay_seconds=-1), dict(delay_seconds=-0.001), dict(delay_seconds=float("nan")), dict(delay_seconds=float("inf")), dict(delay_seconds="5"),
                                dict(delay_seconds=None), dict(delay_seconds=3660 * 86400 + 1), dict(delay_seconds=1e30)])
def test_fixed_delay_refuses_bad_seconds(kw):
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("fixed", **kw)


def test_fixed_delay_accepts_zero_and_the_maximum_and_nothing_else():
    lt.DelayRule("fixed", delay_seconds=0)
    lt.DelayRule("fixed", delay_seconds=3660 * 86400)
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("fixed", delay_seconds=1, days=1)
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("fixed", delay_seconds=1, holidays=("2024-01-01",))


@pytest.mark.parametrize("days", [True, False, 0, -1, 1.0, 1.5, "1", None, 3661, 10 ** 9, float("nan")])
def test_business_day_lag_refuses_bad_day_counts_including_bool(days):
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("business_day_lag", days=days, release_time="08:30", timezone=NYP)


def test_calendar_days_after_accepts_zero_but_not_bool_or_negative():
    lt.DelayRule("calendar_days_after", days=0, release_time="08:30", timezone=NYP)
    for d in (True, -1, 1.0):
        with pytest.raises(lt.LatencyError):
            lt.DelayRule("calendar_days_after", days=d, release_time="08:30", timezone=NYP)
    with pytest.raises(lt.LatencyError, match="holidays apply"):
        lt.DelayRule("calendar_days_after", days=1, release_time="08:30", timezone=NYP, holidays=("2024-01-01",))


@pytest.mark.parametrize("rt", [None, "", "8:30", "24:00", "08:60", "08:30:60", "08:30:00:00", "0830", 830, "08:30 ", "٠٨:٣٠"])
def test_release_time_must_be_a_strict_clock_text(rt):
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("business_day_lag", days=1, release_time=rt, timezone=NYP)


def test_calendar_rules_need_a_timezone_policy_and_unknown_kinds_are_refused():
    for tzv in (None, "America/New_York", {"name": "x", "zone": "UTC"}):
        with pytest.raises(lt.LatencyError):
            lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=tzv)
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("weekly", days=1)
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NYP, delay_seconds=3)


@pytest.mark.parametrize("hol", ["2024-13-01", "2024-02-30", "yesterday", "", 20240704, None, ("2024-01-01",)])
def test_holidays_must_be_iso_date_texts(hol):
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NYP, holidays=(hol,))


def test_holiday_list_is_part_of_identity_and_normalised():
    a = lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NYP, holidays=("2024-07-04", "2024-01-01", "2024-07-04"))
    b = lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NYP, holidays=("2024-01-01", "2024-07-04"))
    c = lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NYP, holidays=("2024-01-01",))
    assert a.holidays == b.holidays == ("2024-01-01", "2024-07-04")
    assert pol(delay=a).identity() == pol(delay=b).identity() != pol(delay=c).identity()


@pytest.mark.parametrize("kw", [dict(policy_id="X"), dict(policy_id="ab"), dict(policy_id=5), dict(version=0), dict(version=True), dict(version=1.0), dict(basis="guess"), dict(source=""), dict(source=None),
                                dict(timestamp_fields=()), dict(timestamp_fields=("available_at",)), dict(timestamp_fields=("decision_time",)), dict(timestamp_fields=("event_time", "event_time")),
                                dict(timestamp_fields=("bogus",)), dict(timestamp_fields="source_published_at"), dict(delay=None), dict(delay="fixed"), dict(data_type="x"), dict(fallback="ignore"),
                                dict(assumptions=()), dict(assumptions=("",)), dict(assumptions=(5,)), dict(uncertainty=""), dict(uncertainty="  ")])
def test_policy_validation_matrix(kw):
    with pytest.raises(lt.LatencyError):
        pol(**kw)


def test_observed_policy_must_be_a_fixed_recorded_delay_and_needs_no_assumptions():
    lt.LatencyPolicy("push.v1", 1, "observed", "own receipt log", ("received_at",), lt.DelayRule("fixed", delay_seconds=0), "price_bar")
    with pytest.raises(lt.LatencyError, match="OBSERVED"):
        pol(basis="observed")


def test_from_mapping_round_trip_is_identity_preserving_and_rejects_unknown_keys_at_every_level():
    p = pol()
    d = json.loads(json.dumps(p.as_dict()))
    assert lt.LatencyPolicy.from_mapping(d) == p and lt.LatencyPolicy.from_mapping(d).identity() == p.identity()
    assert p.identity().startswith("latency-v1:") and len(p.identity()) == len("latency-v1:") + 64
    for mutate in (lambda x: x.update(extra=1), lambda x: x["delay"].update(extra=1), lambda x: x["delay"]["timezone"].update(extra=1), lambda x: x.update(schema=2)):
        e = json.loads(json.dumps(d))
        mutate(e)
        with pytest.raises((lt.LatencyError, TemporalError, TypeError)):
            lt.LatencyPolicy.from_mapping(e)


def test_identity_changes_with_every_field():
    base = pol().identity()
    variants = [pol(version=2), pol(source="other"), pol(policy_id="macro.v2"), pol(timestamp_fields=("event_time",)), pol(data_type="event"), pol(assumptions=("other",)), pol(uncertainty="+-2h"), pol(fallback="label_exploratory"),
                pol(delay=lt.DelayRule("business_day_lag", days=2, release_time="08:30", timezone=NYP, holidays=("2024-07-04",))),
                pol(delay=lt.DelayRule("business_day_lag", days=1, release_time="08:31", timezone=NYP, holidays=("2024-07-04",))),
                pol(delay=lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=tv.TimezonePolicy("ny", "America/New_York", "earlier"), holidays=("2024-07-04",))),
                pol(delay=lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=tv.TimezonePolicy("ny", "America/Chicago"), holidays=("2024-07-04",)))]
    ids = {v.identity() for v in variants}
    assert base not in ids and len(ids) == len(variants)


def test_no_json_loader_exists_in_the_module_so_duplicate_keys_cannot_be_checked_here():
    """Limitation, recorded: latency has no text loader; a caller using json.loads silently keeps the LAST of duplicate keys before from_mapping sees a dict."""
    import inspect
    assert "loads" not in inspect.getsource(lt).replace("loads_", "")
    d = json.loads('{"policy_id":"a.b.c","policy_id":"x.y.z"}')
    assert d["policy_id"] == "x.y.z"


# ------------------------------------------------------------------------------------------------------------------ derivation vs an independent business-day computation
def own_available(base_utc: pd.Timestamp, days: int, holidays: list, hhmm="08:30", zone="America/New_York") -> pd.Timestamp:
    z = zoneinfo.ZoneInfo(zone)
    local_date = base_utc.tz_convert(z).date()
    d0 = np.busday_offset(np.datetime64(local_date), days, roll="backward", holidays=[np.datetime64(h) for h in holidays])
    d = pd.Timestamp(str(d0)).date()
    h, m = map(int, hhmm.split(":"))
    return pd.Timestamp(dt.datetime(d.year, d.month, d.day, h, m, tzinfo=z)).tz_convert("UTC").as_unit("ns")


HOL = ["2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25"]


@BOUNDED
@given(st.integers(0, 366 * 86400), st.integers(1, 12), st.lists(st.sampled_from(HOL), max_size=6, unique=True))
def test_business_day_lag_equals_an_independent_numpy_computation_across_weekends_holidays_and_dst(offset_s, days, hols):
    base = Z("2024-01-01") + pd.Timedelta(seconds=offset_s)
    p = pol(delay=lt.DelayRule("business_day_lag", days=days, release_time="08:30", timezone=NYP, holidays=tuple(hols)))
    got = p.derive(rec(source_published_at=base))
    assert got.available_at == own_available(base, days, hols) and got.status == "estimated" and got.base == base


def test_business_day_lag_concrete_cases_weekend_holiday_and_local_date_boundary():
    p = pol()
    d = lambda t: p.derive(rec(source_published_at=t)).available_at                                               # noqa: E731
    assert d("2024-07-05T21:00:00Z") == Z("2024-07-08T12:30:00")                                                  # Friday after close -> Monday 08:30 EDT
    assert d("2024-07-03T12:00:00Z") == Z("2024-07-05T12:30:00")                                                  # Wednesday -> skip the 4 July holiday
    assert d("2024-07-04T02:00:00Z") == Z("2024-07-05T12:30:00")                                                  # 22:00 local on 3 July (UTC date is the 4th): local date counts
    assert d("2024-11-01T21:00:00Z") == Z("2024-11-04T13:30:00")                                                  # across the November DST end: 08:30 EST = 13:30Z


def test_calendar_days_after_zero_days_and_gap_release_time():
    p = pol(delay=lt.DelayRule("calendar_days_after", days=0, release_time="23:00", timezone=NYP))
    assert p.derive(rec(source_published_at="2024-06-03T12:00:00Z")).available_at == Z("2024-06-04T03:00:00")
    with pytest.raises(lt.LatencyError, match="precedes"):
        pol(delay=lt.DelayRule("calendar_days_after", days=0, release_time="08:30", timezone=NYP)).derive(rec(source_published_at="2024-06-03T20:00:00Z"))
    gap = pol(delay=lt.DelayRule("calendar_days_after", days=1, release_time="02:30", timezone=NYP))
    with pytest.raises(lt.LatencyError, match="does not exist"):
        gap.derive(rec(source_published_at="2024-03-09T20:00:00Z"))                                                  # the release time falls into the 10 March gap: refused, not shifted
    fold = pol(delay=lt.DelayRule("calendar_days_after", days=1, release_time="01:30", timezone=NYP))
    with pytest.raises(lt.LatencyError, match="ambiguous"):
        fold.derive(rec(source_published_at="2024-11-02T20:00:00Z"))
    ok = pol(delay=lt.DelayRule("calendar_days_after", days=1, release_time="01:30", timezone=tv.TimezonePolicy("ny", "America/New_York", "later")))
    assert ok.derive(rec(source_published_at="2024-11-02T20:00:00Z")).available_at == Z("2024-11-03T06:30:00")


def test_fixed_delay_is_elapsed_time_across_a_dst_change():
    p = pol(basis="observed", assumptions=(), uncertainty="", delay=lt.DelayRule("fixed", delay_seconds=3600 * 24))
    assert p.derive(rec(source_published_at="2024-03-09T12:00:00Z")).available_at == Z("2024-03-10T12:00:00")
    q = pol(basis="observed", assumptions=(), uncertainty="", delay=lt.DelayRule("fixed", delay_seconds=0.5))
    assert q.derive(rec(source_published_at="2024-01-01T00:00:00Z")).available_at == Z("2024-01-01T00:00:00.5")


def test_the_latest_of_several_base_fields_is_the_base():
    p = pol(timestamp_fields=("event_time", "source_published_at"), basis="observed", assumptions=(), uncertainty="", delay=lt.DelayRule("fixed", delay_seconds=60))
    r = rec(event_time="2024-01-01T00:00:00Z", source_published_at="2024-01-01T05:00:00Z")
    assert p.derive(r).available_at == Z("2024-01-01T05:01:00") and p.derive(r).base == Z("2024-01-01T05:00:00")


# ------------------------------------------------------------------------------------------------------------------ labelling: observed vs estimated, apply
def test_status_observed_only_when_policy_and_inputs_are_observed():
    obs = pol(basis="observed", assumptions=(), uncertainty="", timestamp_fields=("received_at",), delay=lt.DelayRule("fixed", delay_seconds=0))
    assert obs.derive(rec(received_at="2024-01-01T00:00:00Z")).status == "observed"
    est_in = rec(source_published_at="2024-01-01T00:00:00Z", estimates=[tv.Estimate("source_published_at", "m")])
    p2 = pol(basis="observed", assumptions=(), uncertainty="", delay=lt.DelayRule("fixed", delay_seconds=0))
    assert p2.derive(est_in).status == "estimated"                                                                  # estimated input -> estimated output
    assert pol().derive(rec(source_published_at="2024-01-01T00:00:00Z")).status == "estimated"                        # assumed policy -> never observed


def test_apply_fills_a_gap_labels_it_estimated_and_never_overwrites_an_observation():
    r = rec(event_time="2024-01-01T00:00:00Z", source_published_at="2024-01-02T14:00:00Z")
    out = pol().apply(r)
    assert out.available_at == Z("2024-01-03T13:30:00") and out.status("available_at") == "estimated" and out.latency_policy == pol()
    assert [e.field for e in out.estimates] == ["available_at"] and "latency_policy:macro.v1:v1" == out.estimates[0].method
    assert r.available_at is None                                                                                  # the input record is untouched
    with pytest.raises(lt.LatencyError, match="overwrite"):
        pol().apply(rec(source_published_at="2024-01-02T14:00:00Z", available_at="2024-01-02T15:00:00Z"))
    same = pol().apply(out)
    assert same.available_at == out.available_at


def test_an_assumed_policy_cannot_label_availability_observed():
    with pytest.raises(TemporalError, match="Estimate"):
        rec(source_published_at="2024-01-01T00:00:00Z", available_at="2024-01-02T00:00:00Z", latency_policy=pol())
    with pytest.raises(TemporalError):
        rec(source_published_at="2024-01-01T00:00:00Z", available_at="2024-01-02T00:00:00Z", latency_policy="available_time = known_time")                 # bare text refused
    with pytest.raises(TemporalError):
        rec(latency_policy=object())


# ------------------------------------------------------------------------------------------------------------------ fail-closed gate
def test_formal_gate_refuses_missing_timing_and_exploratory_labels_and_warns_without_inventing():
    missing = [rec(event_time="2024-01-01T00:00:00Z")]
    with pytest.raises(lt.LatencyError, match="formal point-in-time build refused"):
        lt.gate_build(missing)
    with pytest.raises(lt.LatencyError):
        lt.gate_build(missing, mode="formal")
    rep = lt.gate_build(missing, mode="exploratory")
    assert rep.labels == ["timing_missing"] and rep.warnings and not rep.ok and rep.as_dict()["ok"] is False
    assert missing[0].available_at is None
    with pytest.raises(lt.LatencyError):
        lt.gate_build(missing, mode="bogus")
    with pytest.raises(lt.LatencyError):
        lt.gate_build([object()])


def test_formal_gate_accepts_observed_and_policy_backed_estimates_only():
    obs = rec(available_at="2024-01-02T00:00:00Z")
    est = pol().apply(rec(source_published_at="2024-01-02T14:00:00Z"))
    rep = lt.gate_build([obs, est])
    assert rep.labels == ["observed", "estimated"] and rep.ok and rep.as_dict()["estimated"] == 1
    bare_est = rec(available_at="2024-01-02T00:00:00Z", estimates=[tv.Estimate("available_at", "x")])
    with pytest.raises(lt.LatencyError):
        lt.gate_build([bare_est])
    assert lt.gate_build([bare_est], mode="exploratory").labels == ["timing_missing"]
    assert lt.gate_build([bare_est], require_policy_for_estimates=False).labels == ["estimated"]                  # caller-chosen relaxation exists; recorded as a limitation


def test_fallback_label_exploratory_never_relaxes_a_formal_build():
    p = pol(fallback="label_exploratory")
    r = rec(event_time="2024-01-01T00:00:00Z")
    with pytest.raises(lt.LatencyError):
        p.derive(r, mode="formal")
    res = p.derive(r, mode="exploratory")
    assert res.available_at is None and res.status == "timing_missing" and res.warnings
    with pytest.raises(lt.LatencyError):
        pol(fallback="refuse").derive(r, mode="exploratory")
    assert p.apply(r, mode="exploratory").available_at is None


# ------------------------------------------------------------------------------------------------------------------ legacy text can never satisfy a formal claim
LEGACY = "available_time = known_time (BitemporalStore has no separate latency)"


def _legacy_record():
    lp = lt.adapt_legacy_text(LEGACY)
    return rec(event_time="2024-01-01T00:00:00Z", available_at="2024-01-02T00:00:00Z", estimates=[tv.Estimate("available_at", "v1:legacy")], latency_policy=lp)


def test_legacy_policy_is_text_only_cannot_derive_and_is_refused_by_the_formal_gate():
    lp = lt.adapt_legacy_text(LEGACY)
    assert lp.legacy_unstructured and not lp.can_satisfy_formal and lp.delay is None and lp.timestamp_fields == () and lp.legacy_text == LEGACY
    with pytest.raises(lt.LatencyError, match="legacy_unstructured"):
        lp.derive(rec(event_time="2024-01-01T00:00:00Z"), mode="formal")
    assert lp.derive(rec(event_time="2024-01-01T00:00:00Z"), mode="exploratory").status == "legacy_unstructured"
    with pytest.raises(lt.LatencyError, match="legacy"):
        lt.gate_build([_legacy_record()])
    assert lt.gate_build([_legacy_record()], mode="exploratory").labels == ["legacy_unstructured"]
    for bad in ("", "  ", None, 5):
        with pytest.raises(lt.LatencyError):
            lt.adapt_legacy_text(bad)
    assert lt.coerce(LEGACY).legacy_unstructured


def test_legacy_status_survives_serialisation_and_deserialisation():
    r = _legacy_record()
    r2 = tv.TemporalRecordV2.from_mapping(json.loads(json.dumps(r.as_dict())))
    assert r2 == r and r2.latency_policy.legacy_unstructured
    with pytest.raises(lt.LatencyError):
        lt.gate_build([r2])
    assert tv.read_record(r.as_dict()).latency_policy.legacy_unstructured


def test_legacy_cannot_be_relabelled_by_flag_edit_or_dataclass_replace():
    lp = lt.adapt_legacy_text(LEGACY)
    d = lp.as_dict()
    d["legacy_unstructured"] = False
    with pytest.raises(lt.LatencyError):
        lt.LatencyPolicy.from_mapping(d)                                                                              # no delay rule, no fields: not a structured policy
    with pytest.raises(lt.LatencyError):
        dataclasses.replace(lp, legacy_unstructured=False)
    d2 = dict(lp.as_dict(), delay=pol().delay.as_dict(), timestamp_fields=["source_published_at"], legacy_unstructured=True)
    with pytest.raises(lt.LatencyError):
        lt.LatencyPolicy.from_mapping(d2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        lp.legacy_unstructured = False                                                                                # type: ignore[misc]
    assert lt.gate_build([_legacy_record().replace(latency_policy=None)], mode="exploratory").labels == ["timing_missing"]      # dropping the policy cannot restore 'estimated'


def test_dropping_policy_and_estimate_labels_by_hand_is_possible_and_recorded_as_a_limitation():
    """An in-process caller who removes BOTH the Estimate and the policy gets an 'observed' availability: the records carry no signature. Documented limitation, not a defect pin."""
    r = _legacy_record().replace(latency_policy=None, estimates=())
    assert lt.gate_build([r]).labels == ["observed"]


@pytest.mark.xfail(strict=True, reason="PIN L1: gate_build accepts an availability backed by ANY structured policy even if that policy does not reproduce it: re-wrapping a legacy-labelled record with an unrelated policy passes a FORMAL build")
def test_pin_formal_gate_rejects_an_availability_the_attached_policy_does_not_reproduce():
    r = _legacy_record()
    unrelated = pol(timestamp_fields=("event_time",), delay=lt.DelayRule("fixed", delay_seconds=0), basis="observed", assumptions=(), uncertainty="")      # derive(event) = 2024-01-01 != available_at
    assert unrelated.derive(r).available_at != r.available_at
    laundered = r.replace(latency_policy=unrelated)
    with pytest.raises(lt.LatencyError):
        lt.gate_build([laundered])


@pytest.mark.xfail(strict=True, reason="PIN L2: the structured policy near the nanosecond range edge raises pandas OutOfBoundsDatetime instead of LatencyError (typed refusal contract of derive)")
def test_pin_overflow_near_the_range_edge_is_a_latency_error():
    p = pol(basis="observed", assumptions=(), uncertainty="", delay=lt.DelayRule("fixed", delay_seconds=3660 * 86400))
    with pytest.raises(lt.LatencyError):
        p.derive(rec(source_published_at="2262-01-01T00:00:00Z"))


@pytest.mark.xfail(strict=True, reason="PIN L2b: business-day rule overflow near 2262 also leaks OutOfBoundsDatetime")
def test_pin_business_day_overflow_near_the_range_edge_is_a_latency_error():
    with pytest.raises(lt.LatencyError):
        pol(delay=lt.DelayRule("business_day_lag", days=3660, release_time="08:30", timezone=NYP)).derive(rec(source_published_at="2262-04-01T00:00:00Z"))


def test_calendar_usage_policy_carries_its_own_holiday_list_and_does_not_consult_the_platform_calendars():
    """The platform has instrument calendars (src/instruments/calendars); the latency rule deliberately does not: the holidays are part of the policy and its identity ('no hidden calendar')."""
    import inspect
    src = inspect.getsource(lt)
    assert "instruments" not in src and "calendars" not in src.replace("calendar_days_after", "").replace("calendar rule", "").replace("a calendar", "")
    p_with, p_without = pol(), pol(delay=lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NYP))
    t = rec(source_published_at="2024-07-03T12:00:00Z")
    assert p_with.derive(t).available_at != p_without.derive(t).available_at                                          # a missing holiday silently changes the result: the list is the caller's responsibility
