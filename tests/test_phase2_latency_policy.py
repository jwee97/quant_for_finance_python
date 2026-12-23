"""Structured latency policy: validation, derivation, observed vs estimated labelling, legacy adapter, fail-closed formal gate."""
from __future__ import annotations

import pandas as pd
import pytest

from src.dataplatform import latency as lt
from src.dataplatform import temporal_v2 as t2
from src.dataplatform.latency import DelayRule, LatencyError, LatencyPolicy

NY = t2.TimezonePolicy("ny", "America/New_York")


def pol(**kw):
    base = dict(policy_id="macro.cpi", version=1, basis="assumed", source="agency release calendar", timestamp_fields=("source_published_at",),
                delay=DelayRule("fixed", delay_seconds=3600), data_type="macro_release", assumptions=("released 08:30 local",), uncertainty="minutes")
    base.update(kw)
    return LatencyPolicy(**base)


def rec(**kw):
    kw.setdefault("source_published_at", "2030-03-01T00:00:00Z")
    return t2.TemporalRecordV2(**kw)


# ---- validation
@pytest.mark.parametrize("kw", [dict(policy_id="X"), dict(version=0), dict(version=True), dict(basis="guess"), dict(source=" "), dict(timestamp_fields=()), dict(timestamp_fields=("available_at",)),
                                dict(timestamp_fields=("nope",)), dict(timestamp_fields=("event_time", "event_time")), dict(delay=None), dict(data_type="x"), dict(fallback="x"),
                                dict(assumptions=()), dict(uncertainty=""), dict(assumptions=("",))])
def test_invalid_policy_refused(kw):
    with pytest.raises(LatencyError):
        pol(**kw)


@pytest.mark.parametrize("d", [-1, float("nan"), float("inf"), True, "5", 10 ** 12])
def test_fixed_delay_validation(d):
    with pytest.raises(LatencyError):
        DelayRule("fixed", delay_seconds=d)


def test_rule_validation():
    for kw in (dict(kind="business_day_lag", days=0, release_time="08:30", timezone=NY), dict(kind="business_day_lag", days=1, release_time="25:00", timezone=NY),
               dict(kind="business_day_lag", days=1, release_time="08:30"), dict(kind="calendar_days_after", days=1, release_time="08:30", timezone=NY, holidays=("2030-01-01",)),
               dict(kind="business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2030-13-01",)), dict(kind="fixed", delay_seconds=1, days=1), dict(kind="x")):
        with pytest.raises(LatencyError):
            DelayRule(**kw)


def test_observed_basis_must_be_fixed_delay():
    with pytest.raises(LatencyError):
        pol(basis="observed", delay=DelayRule("calendar_days_after", days=1, release_time="08:30", timezone=NY))
    assert pol(basis="observed", assumptions=(), uncertainty="")


# ---- derivation
def test_fixed_delay_and_estimated_label():
    p = pol()
    out = p.apply(rec())
    assert out.available_at == pd.Timestamp("2030-03-01T01:00:00Z") and out.status("available_at") == "estimated" and out.latency_policy == p
    assert out.estimates[0].method == "latency_policy:macro.cpi:v1"


def test_observed_basis_with_observed_inputs_is_observed_but_estimated_input_taints():
    p = pol(basis="observed", assumptions=(), uncertainty="", delay=DelayRule("fixed", delay_seconds=0), timestamp_fields=("received_at",))
    assert p.derive(t2.TemporalRecordV2(received_at="2030-03-01T00:00:00Z")).status == "observed"
    est = t2.TemporalRecordV2(source_published_at="2030-03-01T00:00:00Z", received_at="2030-03-01T00:00:00Z")
    assert p.apply(est).status("available_at") == "observed"
    p2 = pol(basis="observed", assumptions=(), uncertainty="", delay=DelayRule("fixed", delay_seconds=0), timestamp_fields=("source_published_at",))
    tainted = t2.TemporalRecordV2(source_published_at="2030-03-01T00:00:00Z", estimates=(t2.Estimate("source_published_at", "guess"),))
    assert p2.derive(tainted).status == "estimated"


def test_assumed_availability_cannot_be_labelled_observed():
    p = pol()
    with pytest.raises(t2.TemporalError, match="Estimate"):
        t2.TemporalRecordV2(available_at="2030-03-01T01:00:00Z", latency_policy=p)


def test_policy_does_not_overwrite_an_observation():
    with pytest.raises(LatencyError, match="overwrite"):
        pol().apply(rec(available_at="2030-03-02T00:00:00Z"))
    same = rec(available_at="2030-03-01T01:00:00Z")
    assert pol().apply(same).available_at == same.available_at


def test_business_day_lag_skips_weekend_and_holiday_and_handles_dst():
    r = DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2030-03-04",))
    fri = pd.Timestamp("2030-03-01T15:00:00Z")                                    # Friday
    assert r.apply(fri) == pd.Timestamp("2030-03-05T13:30:00Z")                    # Mon holiday -> Tue 08:30 EST
    sat = pd.Timestamp("2030-03-02T15:00:00Z")
    assert DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY).apply(sat) == pd.Timestamp("2030-03-04T13:30:00Z")
    thu = pd.Timestamp("2030-03-07T15:00:00Z")
    assert DelayRule("business_day_lag", days=2, release_time="08:30", timezone=NY).apply(thu) == pd.Timestamp("2030-03-11T12:30:00Z")   # EDT after 10 March
    # a release time inside the DST gap is refused unless the zone policy shifts it
    gap = DelayRule("calendar_days_after", days=1, release_time="02:30", timezone=NY)
    with pytest.raises(LatencyError):
        gap.apply(pd.Timestamp("2030-03-09T12:00:00Z"))


def test_calendar_zero_day_rule_cannot_precede_base():
    r = DelayRule("calendar_days_after", days=0, release_time="01:00", timezone=NY)
    with pytest.raises(LatencyError, match="precedes"):
        r.apply(pd.Timestamp("2030-03-01T20:00:00Z"))


def test_latest_of_several_fields_is_the_base():
    p = pol(timestamp_fields=("source_published_at", "received_at"))
    r = rec(received_at="2030-03-02T00:00:00Z")
    assert p.derive(r).available_at == pd.Timestamp("2030-03-02T01:00:00Z")


# ---- missing timing
def test_missing_timing_formal_refuses_exploratory_labels_never_invents():
    p = pol(fallback="label_exploratory")
    r = t2.TemporalRecordV2(event_time="2030-03-01T00:00:00Z")
    with pytest.raises(LatencyError, match="none is invented"):
        p.derive(r, mode="formal")
    res = p.derive(r, mode="exploratory")
    assert res.available_at is None and res.status == "timing_missing" and res.warnings
    assert p.apply(r, mode="exploratory").available_at is None
    with pytest.raises(LatencyError):
        pol(fallback="refuse").derive(r, mode="exploratory")


# ---- legacy
def test_legacy_text_adapter_never_satisfies_formal():
    p = lt.adapt_legacy_text("available_time = known_time (BitemporalStore has no separate latency; ADR-0001)")
    assert p.legacy_unstructured and not p.can_satisfy_formal and p.legacy_text.startswith("available_time")
    with pytest.raises(LatencyError, match="legacy"):
        p.derive(rec(), mode="formal")
    assert p.derive(rec(), mode="exploratory").status == "legacy_unstructured"
    for bad in ("", "  ", None, 3):
        with pytest.raises(LatencyError):
            lt.adapt_legacy_text(bad)
    assert lt.coerce("text").legacy_unstructured and lt.coerce(pol()).policy_id == "macro.cpi" and lt.coerce(pol().as_dict()) == pol()
    with pytest.raises(LatencyError):
        lt.coerce(5)


def test_string_policy_refused_on_record():
    with pytest.raises(t2.TemporalError, match="structured"):
        t2.TemporalRecordV2(latency_policy="free text")


def test_gate_build_fail_closed():
    ok = pol().apply(rec())
    obs = t2.TemporalRecordV2(available_at="2030-03-01T00:00:00Z")
    legacy = t2.TemporalRecordV2(available_at="2030-03-01T00:00:00Z", estimates=(t2.Estimate("available_at", "x"),), latency_policy=lt.adapt_legacy_text("assumed same time"))
    missing = rec()
    unbacked = t2.TemporalRecordV2(available_at="2030-03-01T00:00:00Z", estimates=(t2.Estimate("available_at", "x"),))
    assert lt.gate_build([ok, obs], mode="formal").labels == ["estimated", "observed"]
    for bad in (legacy, missing, unbacked):
        with pytest.raises(LatencyError, match="formal point-in-time build refused"):
            lt.gate_build([ok, bad], mode="formal")
        rep = lt.gate_build([ok, bad], mode="exploratory")
        assert not rep.ok and rep.warnings and rep.labels[0] == "estimated"
    assert lt.gate_build([legacy], mode="exploratory").labels == ["legacy_unstructured"]
    with pytest.raises(LatencyError):
        lt.gate_build([ok], mode="bogus")
    with pytest.raises(LatencyError):
        lt.gate_build([object()])


# ---- identity and serialisation
def test_identity_changes_with_every_field_and_roundtrips():
    p = pol()
    assert LatencyPolicy.from_mapping(p.as_dict()) == p and p.identity() == pol().identity() and p.identity().startswith("latency-v1:")
    for kw in (dict(version=2), dict(source="other"), dict(assumptions=("x",)), dict(uncertainty="hours"), dict(timestamp_fields=("received_at",)), dict(data_type="event"),
               dict(delay=DelayRule("fixed", delay_seconds=1)), dict(fallback="label_exploratory"), dict(policy_id="macro.ppi")):
        assert pol(**kw).identity() != p.identity(), kw
    h1 = pol(delay=DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2030-01-01",)))
    h2 = pol(delay=DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2030-01-02",)))
    assert h1.identity() != h2.identity() and LatencyPolicy.from_mapping(h1.as_dict()) == h1
    r = pol().apply(rec())
    assert t2.read_record(r.as_dict()) == r
    with pytest.raises(LatencyError):
        LatencyPolicy.from_mapping({**p.as_dict(), "extra": 1})
