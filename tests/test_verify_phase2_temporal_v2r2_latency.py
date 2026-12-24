"""INDEPENDENT RE-VERIFICATION round 2 of src/dataplatform/latency.py: laundering attempts against gate_build (L1), range and typed-refusal probes (L2/A1/A2/A3) and the DST release-time rule.

The verifier wrote none of the code. Controls pass; defects are strict xfail pins. Synthetic data only; no network.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import latency as lt
from src.dataplatform import temporal_v2 as tv

NY = tv.TimezonePolicy("ny", "America/New_York")
Z = lambda s: pd.Timestamp(s, tz="UTC")                                                                       # noqa: E731


def fixed(seconds=3600, basis="observed", fields=("source_published_at",), pid="vendor.delay", version=1, **kw):
    assumptions = ("the vendor posts one hour after publication",) if basis == "assumed" else ()
    return lt.LatencyPolicy(pid, version, basis, "vendor feed", fields, lt.DelayRule("fixed", delay_seconds=seconds), "macro_release", assumptions, "one hour, +/- 10 minutes" if basis == "assumed" else "", **kw)


def calendar(kind="business_day_lag", days=1, release="08:30", tz=NY, holidays=(), pid="macro.cal"):
    return lt.LatencyPolicy(pid, 1, "assumed", "statistical agency calendar", ("source_published_at",), lt.DelayRule(kind, days=days, release_time=release, timezone=tz, holidays=holidays), "macro_release",
                            ("the agency releases at the stated local time",), "release times can slip by minutes")


def rec(**kw):
    kw.setdefault("source_published_at", Z("2024-01-02T12:00:00"))
    return tv.TemporalRecordV2(**kw)


# ------------------------------------------------------------------------------------------------------------------ DelayRule.apply: what is an instant
@pytest.mark.parametrize("rule", [lt.DelayRule("fixed", delay_seconds=60), lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY),
                                   lt.DelayRule("calendar_days_after", days=0, release_time="23:00", timezone=NY)], ids=["fixed", "business_day", "calendar"])
@pytest.mark.parametrize("bad", [None, pd.NaT, float("nan"), "", " ", True, False, 0, 1, 1.5, "2024-01-01T00:00:00Z", pd.Timestamp("2024-01-01"), dt.datetime(2024, 1, 1), dt.date(2024, 1, 1),
                                 np.datetime64("2024-01-01T00:00:00"), np.datetime64("NaT"), object(), b"2024", ["2024-01-01"]])
def test_apply_refuses_every_non_instant_with_a_latency_error(rule, bad):
    with pytest.raises(lt.LatencyError):
        rule.apply(bad)


@pytest.mark.parametrize("rule", [lt.DelayRule("fixed", delay_seconds=60), lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY)])
def test_apply_accepts_aware_pandas_and_stdlib_datetimes_equally(rule):
    a = rule.apply(Z("2024-01-02T00:00:00"))
    assert a == rule.apply(dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)) == rule.apply(pd.Timestamp("2024-01-01T19:00:00-05:00"))
    assert a.tzinfo is not None and a.unit == "ns"


@pytest.mark.parametrize("base", ["2262-04-11T23:47:16Z", "2262-04-11T23:47:16.854775807Z"])
def test_a_result_past_the_nanosecond_range_is_a_latency_error(base):
    for rule in (lt.DelayRule("fixed", delay_seconds=60), lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY), lt.DelayRule("calendar_days_after", days=3, release_time="08:30", timezone=NY)):
        with pytest.raises(lt.LatencyError):
            rule.apply(pd.Timestamp(base))


@pytest.mark.xfail(strict=True, reason="PIN D1c (consequence of D1): DelayRule.apply(datetime(1, 1, 1, tzinfo=utc)) raises pandas OutOfBoundsDatetime instead of LatencyError (to_utc_ns leaks it before the apply guard)")
def test_pin_apply_of_an_aware_instant_outside_the_nanosecond_range_is_a_latency_error():
    rule = lt.DelayRule("fixed", delay_seconds=60)
    try:
        rule.apply(dt.datetime(1, 1, 1, tzinfo=dt.timezone.utc))
    except lt.LatencyError:
        return
    except BaseException as exc:                                                                              # noqa: BLE001
        pytest.fail(f"{type(exc).__name__} leaked")
    pytest.fail("accepted")


def test_a_business_day_rule_in_the_historic_lmt_era_uses_the_tz_database_not_a_modern_offset():
    """America/New_York before 1883 was on local mean time (-4:56:02): the release instant is computed from the tz database by an independent stdlib walk over local dates."""
    from zoneinfo import ZoneInfo
    z = ZoneInfo("America/New_York")
    base = dt.datetime(1677, 9, 22, tzinfo=dt.timezone.utc)
    day = base.astimezone(z).date()
    day += dt.timedelta(days=1)
    while day.weekday() >= 5:
        day += dt.timedelta(days=1)
    want = dt.datetime(day.year, day.month, day.day, 8, 30, tzinfo=z).astimezone(dt.timezone.utc)
    assert want.utcoffset() == dt.timedelta(0) and dt.datetime(day.year, day.month, day.day, 8, 30, tzinfo=z).utcoffset() == -dt.timedelta(hours=4, minutes=56, seconds=2)
    assert lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY).apply(pd.Timestamp(base)) == pd.Timestamp(want)


def test_a_release_time_inside_a_dst_gap_is_refused_unless_the_policy_shifts_it_and_the_shift_is_the_end_of_the_gap():
    base = Z("2024-03-30T12:00:00")                                                                              # Saturday; +1 calendar day is Sunday 2024-03-31
    for tz_name, rel, end in (("Europe/London", "01:30", Z("2024-03-31T01:00:00")), ("America/New_York", "02:30", None)):
        with pytest.raises(lt.LatencyError, match="does not exist"):
            lt.DelayRule("calendar_days_after", days=1, release_time=rel, timezone=tv.TimezonePolicy("p", tz_name)).apply(base) if tz_name == "Europe/London" else \
                lt.DelayRule("calendar_days_after", days=1, release_time=rel, timezone=tv.TimezonePolicy("p", tz_name)).apply(Z("2024-03-09T12:00:00"))
    got = lt.DelayRule("calendar_days_after", days=1, release_time="01:30", timezone=tv.TimezonePolicy("p", "Europe/London", nonexistent="shift_forward")).apply(base)
    assert got == Z("2024-03-31T01:00:00")


def test_a_zero_day_rule_whose_release_time_precedes_the_base_is_refused():
    with pytest.raises(lt.LatencyError, match="precedes"):
        lt.DelayRule("calendar_days_after", days=0, release_time="08:30", timezone=NY).apply(Z("2024-01-02T20:00:00"))


# ------------------------------------------------------------------------------------------------------------------ AvailabilityResult
@pytest.mark.parametrize("bad", [True, False, 1, 1.5, "2024-01-01T00:00:00Z", pd.NaT, np.datetime64("2024-01-01"), dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc), dt.date(2024, 1, 1), pd.Timestamp("2024-01-01"), b"x", [1]])
@pytest.mark.parametrize("field", ["available_at", "base"])
def test_availability_result_refuses_a_non_instant(bad, field):
    kw = {"available_at": Z("2024-01-01"), "base": None, "status": "estimated", "policy_identity": "latency-v1:x"}
    kw[field] = bad
    with pytest.raises(lt.LatencyError):
        lt.AvailabilityResult(**kw)


def test_availability_result_accepts_none_only_for_a_missing_status_and_checks_status_words():
    assert lt.AvailabilityResult(None, "timing_missing", "latency-v1:x").available_at is None
    with pytest.raises(lt.LatencyError):
        lt.AvailabilityResult(None, "estimated", "latency-v1:x")
    for st in ("Observed", "", None, 1, "ok"):
        with pytest.raises(lt.LatencyError):
            lt.AvailabilityResult(Z("2024-01-01"), st, "latency-v1:x")
    with pytest.raises(lt.LatencyError):
        lt.AvailabilityResult(Z("2024-01-01"), "estimated", "")


# ------------------------------------------------------------------------------------------------------------------ L1: laundering attempts against the formal gate
def _estimated_record(policy=None):
    policy = policy or calendar()
    return policy.apply(rec())


def test_control_a_record_availability_that_its_assumed_policy_reproduces_passes_the_formal_gate_as_estimated():
    r = _estimated_record()
    rep = lt.gate_build([r], mode="formal")
    assert rep.labels == ["estimated"] and rep.ok and r.status("available_at") == "estimated"


def test_l1_swapping_in_an_unrelated_structured_policy_is_refused_in_formal_and_labelled_in_exploratory():
    r = _estimated_record()
    other = calendar(days=2, pid="other.cal")
    swapped = r.replace(latency_policy=other)
    with pytest.raises(lt.LatencyError, match="does not reproduce"):
        lt.gate_build([swapped], mode="formal")
    rep = lt.gate_build([swapped], mode="exploratory")
    assert rep.labels == ["timing_missing"] and rep.warnings


def test_l1_the_same_policy_id_with_another_delay_does_not_reproduce():
    a = calendar(days=1)
    b = calendar(days=2)                                                                                           # same id, same version, different rule: a different identity
    assert a.identity() != b.identity()
    with pytest.raises(lt.LatencyError):
        lt.gate_build([a.apply(rec()).replace(latency_policy=b)], mode="formal")


def test_l1_changing_a_holiday_list_changes_the_identity_and_the_reproduction():
    a, b = calendar(holidays=()), calendar(holidays=("2024-01-03",))
    r = rec(source_published_at=Z("2024-01-02T22:00:00"))
    assert a.apply(r).available_at != b.apply(r).available_at and a.identity() != b.identity()
    with pytest.raises(lt.LatencyError):
        lt.gate_build([a.apply(r).replace(latency_policy=b)], mode="formal")


def test_l1_dropping_the_estimate_label_of_an_assumed_availability_is_refused_at_construction():
    r = _estimated_record()
    with pytest.raises(tv.TemporalError, match="ASSUMED"):
        r.replace(estimates=())


def test_l1_an_observed_label_over_an_assumed_derivation_is_refused_when_an_assumed_policy_is_attached():
    r = _estimated_record(fixed(basis="assumed"))
    with pytest.raises(tv.TemporalError):
        tv.TemporalRecordV2(source_published_at=r.source_published_at, available_at=r.available_at, latency_policy=fixed(basis="assumed"))


def test_l1_a_legacy_text_policy_never_satisfies_the_formal_gate_whatever_the_availability_says():
    est = tv.Estimate("available_at", "v1:legacy_latency_text", (), "unstructured text")
    legacy = rec(available_at=Z("2024-01-02T13:00:00"), estimates=(est,), latency_policy=lt.adapt_legacy_text("available_time = known_time (assumed)"))
    with pytest.raises(tv.TemporalError):                                                                         # a legacy text is an ASSUMED basis: an unlabelled availability under it cannot even be built
        rec(available_at=Z("2024-01-02T13:00:00"), latency_policy=lt.adapt_legacy_text("available_time = known_time (assumed)"))
    with pytest.raises(lt.LatencyError, match="legacy"):
        lt.gate_build([legacy], mode="formal")
    assert lt.gate_build([legacy], mode="exploratory").labels == ["legacy_unstructured"]


def test_l1_dropping_the_policy_but_keeping_the_estimate_is_refused():
    r = _estimated_record()
    with pytest.raises(lt.LatencyError, match="no structured latency policy"):
        lt.gate_build([r.replace(latency_policy=None)], mode="formal")


def test_l1_a_policy_whose_base_field_is_estimated_cannot_certify_an_observed_availability():
    p = fixed(seconds=0, basis="observed", fields=("source_published_at",))
    est = tv.Estimate("source_published_at", "scraped_page_date", (), "the page date")
    r = rec(source_published_at=Z("2024-01-02T12:00:00"), available_at=Z("2024-01-02T12:00:00"), estimates=(est,), latency_policy=p)
    assert r.status("available_at") == "observed" and r.status("source_published_at") == "estimated"
    with pytest.raises(lt.LatencyError, match="labelled observed"):
        lt.gate_build([r], mode="formal")


def test_l1_a_policy_needing_a_field_the_record_lacks_cannot_back_an_availability():
    p = fixed(fields=("source_published_at", "received_at"))
    r = rec(available_at=Z("2024-01-02T13:00:00"), latency_policy=p)
    with pytest.raises(lt.LatencyError):
        lt.gate_build([r], mode="formal")


def test_l1_re_deriving_through_apply_never_overwrites_a_different_observed_availability():
    r = rec(available_at=Z("2024-01-02T20:00:00"))
    with pytest.raises(lt.LatencyError, match="does not overwrite"):
        fixed(basis="assumed").apply(r)


def test_documented_limitation_an_observed_basis_policy_is_a_self_declaration_and_a_fixed_delay_can_be_reverse_engineered():
    """NOT a pin: gate_build checks consistency between a record and the policy ATTACHED to it, not whether the observation happened. A caller who computes an availability by a calendar rule and then attaches an
    ``observed``-basis fixed delay equal to the difference passes a FORMAL build as 'observed'. The only cure is a receipt/observation record outside this module; recorded in the row's limitations."""
    est = _estimated_record(calendar())
    delay = (est.available_at - est.source_published_at).total_seconds()
    laundered = rec(available_at=est.available_at, latency_policy=fixed(seconds=delay, basis="observed"))
    assert laundered.status("available_at") == "observed"
    assert lt.gate_build([laundered], mode="formal").labels == ["observed"]


def test_documented_limitation_a_bare_observed_availability_without_any_policy_is_accepted_by_design():
    assert lt.gate_build([rec(available_at=Z("2024-01-02T13:00:00"))], mode="formal").labels == ["observed"]


def test_gate_build_refuses_a_non_record_and_a_bad_mode():
    with pytest.raises(lt.LatencyError):
        lt.gate_build([{"available_at": "x"}])
    with pytest.raises(lt.LatencyError):
        lt.gate_build([rec()], mode="strict")
    with pytest.raises(lt.LatencyError):
        lt.gate_build([_estimated_record()], mode="FORMAL")


def test_exploratory_mode_labels_but_never_fills_in_anything():
    r = rec()
    rep = lt.gate_build([r, _estimated_record(), r.replace(available_at=Z("2024-01-03"))], mode="exploratory")
    assert rep.labels == ["timing_missing", "estimated", "observed"] and not rep.ok and len(rep.warnings) == 1
    assert r.available_at is None


# ------------------------------------------------------------------------------------------------------------------ policy construction
@pytest.mark.parametrize("make", [
    lambda: lt.LatencyPolicy("ab", 1, "observed", "s", ("event_time",), lt.DelayRule("fixed", delay_seconds=1), "event"),                      # id too short
    lambda: lt.LatencyPolicy("ok.id", 0, "observed", "s", ("event_time",), lt.DelayRule("fixed", delay_seconds=1), "event"),
    lambda: lt.LatencyPolicy("ok.id", True, "observed", "s", ("event_time",), lt.DelayRule("fixed", delay_seconds=1), "event"),
    lambda: lt.LatencyPolicy("ok.id", 1, "guessed", "s", ("event_time",), lt.DelayRule("fixed", delay_seconds=1), "event"),
    lambda: lt.LatencyPolicy("ok.id", 1, "assumed", "s", ("event_time",), lt.DelayRule("fixed", delay_seconds=1), "event"),                          # assumed without assumptions
    lambda: lt.LatencyPolicy("ok.id", 1, "observed", "s", ("available_at",), lt.DelayRule("fixed", delay_seconds=1), "event"),                     # cannot be based on itself
    lambda: lt.LatencyPolicy("ok.id", 1, "observed", "s", ("event_time", "event_time"), lt.DelayRule("fixed", delay_seconds=1), "event"),
    lambda: lt.LatencyPolicy("ok.id", 1, "observed", "", ("event_time",), lt.DelayRule("fixed", delay_seconds=1), "event"),
    lambda: lt.LatencyPolicy("ok.id", 1, "observed", "s", ("event_time",), lt.DelayRule("fixed", delay_seconds=1), "weather"),
    lambda: lt.DelayRule("fixed", delay_seconds=-1), lambda: lt.DelayRule("fixed", delay_seconds=float("nan")), lambda: lt.DelayRule("fixed", delay_seconds=float("inf")),
    lambda: lt.DelayRule("fixed", delay_seconds=True), lambda: lt.DelayRule("fixed", delay_seconds=3660 * 86400 + 1),
    lambda: lt.DelayRule("business_day_lag", days=0, release_time="08:30", timezone=NY), lambda: lt.DelayRule("business_day_lag", days=1, release_time="8:30", timezone=NY),
    lambda: lt.DelayRule("business_day_lag", days=1, release_time="24:00", timezone=NY), lambda: lt.DelayRule("business_day_lag", days=1, release_time="08:30"),
    lambda: lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2024-02-30",)), lambda: lt.DelayRule("calendar_days_after", days=1, release_time="08:30", timezone=NY, holidays=("2024-01-01",)),
    lambda: lt.DelayRule("lunar", days=1),
])
def test_invalid_policies_and_rules_are_refused(make):
    with pytest.raises(lt.LatencyError):
        make()


def test_the_policy_round_trips_and_its_identity_changes_with_every_field():
    p = calendar(holidays=("2024-01-01",))
    q = lt.LatencyPolicy.from_mapping(p.as_dict())
    assert q == p and q.identity() == p.identity() and p.identity().startswith("latency-v1:")
    for mutate in (lambda d: d.update(version=2), lambda d: d.update(source="other"), lambda d: d.update(uncertainty="x"), lambda d: d.update(assumptions=["a", "b"]), lambda d: d["delay"].update(days=2),
                   lambda d: d["delay"].update(release_time="08:31"), lambda d: d["delay"]["timezone"].update(zone="Europe/London"), lambda d: d["delay"].update(holidays=[]), lambda d: d.update(fallback="label_exploratory")):
        d = p.as_dict()
        mutate(d)
        assert lt.LatencyPolicy.from_mapping(d).identity() != p.identity()
    d = p.as_dict()
    d["surprise"] = 1
    with pytest.raises(lt.LatencyError):
        lt.LatencyPolicy.from_mapping(d)


@pytest.mark.parametrize("text", ["20240101", "2024-W01-1", "2024W011"])
@pytest.mark.xfail(strict=True, reason="PIN D2: DelayRule holidays are parsed with date.fromisoformat, which also accepts the basic format 20240101 and ISO week dates 2024-W01-1, although the documentation says 'ISO dates YYYY-MM-DD'; the use of fromisoformat in src/dataplatform also turns tests/test_verify_phase2_dataplatform_registry.py (shared-time-parser guard) red at the tip")
def test_pin_a_holiday_is_exactly_yyyy_mm_dd(text):
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=(text,))


def test_a_holiday_in_the_extended_format_is_accepted_and_sorted_deduplicated():
    r = lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=("2024-01-02", "2024-01-01", "2024-01-02"))
    assert r.holidays == ("2024-01-01", "2024-01-02")
    for bad in ("2024-1-1", " 2024-01-01", "2024-01-01 ", "01/01/2024", 20240101, None, "", "2024-13-01"):
        with pytest.raises(lt.LatencyError):
            lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=NY, holidays=(bad,))
