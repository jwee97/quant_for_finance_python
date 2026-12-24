"""Section 5 round 15 (independent verifier): fresh fixtures for S05.1.07 (historical universe membership) and the interplay with the round-14 time guards. Synthetic data only.

Controls are ordinary assertions (behaviour the row requires); the single pin is a strict xfail that fails under --runxfail for the stated reason."""
from __future__ import annotations

import pandas as pd
import pytest

from src.research import universe_pit as up

U = up.UniverseHistoryError


def _elig(u, day, sec="AAA", **kw):
    frame, report = u.eligible([day], [sec], **kw)
    return bool(frame.iloc[0, 0]), report


def test_effective_dated_add_remove_readd_boundaries():
    u = up.PitUniverse()
    u.record("aaa", "add", "2020-01-01")
    u.record("AAA", "remove", "2020-06-01")
    u.record("AAA", "add", "2021-01-04")
    assert _elig(u, "2019-12-31")[0] is False
    assert _elig(u, "2020-01-01")[0] is True
    assert _elig(u, "2020-05-31")[0] is True
    assert _elig(u, "2020-06-01")[0] is False                         # a removal is effective from its own date: the day is not a member day
    assert _elig(u, "2020-12-31")[0] is False
    assert _elig(u, "2021-01-04")[0] is True


def test_delisting_is_dated_and_reaches_the_membership_status():
    u = up.PitUniverse()
    u.record("AAA", "add", "2020-01-01")
    u.record("AAA", "delist", "2020-09-15")
    assert pd.Timestamp(u.delisted_on("AAA")) == pd.Timestamp("2020-09-15")
    assert _elig(u, "2020-09-14")[0] is True and _elig(u, "2020-09-15")[0] is False
    m = u.to_membership(coverage="complete")
    assert [(l.start, l.end, l.status) for l in m.listings] == [(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-09-15"), "delisted")]


def test_present_day_constituents_are_never_used_to_infer_the_past():
    u = up.PitUniverse()
    u.record_snapshot(["AAA", "BBB"], "2024-01-02")                  # only today's list is known
    assert _elig(u, "2023-06-01")[0] is False                        # not a member before it was recorded as one
    ok, rep = _elig(u, "2024-01-02")
    assert ok is True and rep["hindsight_risk"] is True and rep["complete_for_all_dates"] is False and rep["first_uncovered_date"] == "2024-01-02"
    with pytest.raises(U):
        u.eligible(["2023-06-01"], ["AAA"], strict=True)             # no complete declaration: the strict reading refuses
    assert list(u.coverage_on(["2023-06-01", "2024-06-01"])) == ["unavailable", "unavailable"]


def test_coverage_declarations_classify_complete_incomplete_unavailable_by_date():
    u = up.PitUniverse()
    u.record("AAA", "add", "2015-01-01")
    u.declare_coverage("2018-01-01", "incomplete")
    u.declare_coverage("2020-01-01", "complete")
    u.declare_coverage("2022-01-01", "unavailable")
    assert list(u.coverage_on(["2017-12-31", "2018-01-01", "2020-01-01", "2022-01-01"])) == ["unavailable", "incomplete", "complete", "unavailable"]
    with pytest.raises(U):
        u.eligible(["2019-01-01"], ["AAA"], strict=True)
    frame, rep = u.eligible(["2020-02-03", "2021-05-05"], ["AAA"], strict=True)
    assert frame.all().all() and rep["complete_for_all_dates"] is True


def test_decision_view_does_not_let_a_late_correction_rewrite_what_was_believed():
    u = up.PitUniverse()
    u.record("AAA", "add", "2020-01-01")
    u.record("AAA", "remove", "2020-06-01", known="2020-07-01")      # the removal became known a month later
    assert _elig(u, "2020-06-15", as_known="final")[0] is False
    assert _elig(u, "2020-06-15", as_known="decision")[0] is True     # at the time it was still believed a member
    assert _elig(u, "2020-07-02", as_known="decision")[0] is False
    assert _elig(u, "2020-06-15", known_at="2020-06-20")[0] is True   # as known at 2020-06-20 the removal does not exist yet


def test_a_removal_cannot_be_known_before_it_is_effective():
    u = up.PitUniverse()
    with pytest.raises(U):
        u.record("AAA", "add", "2020-02-01", known="2020-01-01")


def test_timezone_aware_effective_dates_are_converted_to_utc():
    u = up.PitUniverse()
    u.record("AAA", "add", "2020-01-02T03:00:00+05:00")              # 2020-01-01 22:00 UTC
    assert _elig(u, "2020-01-01")[0] is False and _elig(u, "2020-01-02")[0] is True
    assert pd.Timestamp(u.history("AAA").iloc[0]["effective"]) == pd.Timestamp("2020-01-01 22:00:00")


@pytest.mark.parametrize("value", [pd.Timestamp.max, "2262-04-11T23:47:16.854775807Z"])
def test_the_end_of_the_representable_range_is_a_domain_error_for_universe_writes(value):
    u = up.PitUniverse()
    for call in (lambda: u.record("AAA", "add", value), lambda: u.record("AAA", "add", "2020-01-01", known=value), lambda: u.declare_coverage(value, "complete")):
        with pytest.raises(U):
            call()


@pytest.mark.parametrize("value", [20200101, True, float("nan"), float("inf"), pd.NaT, "now", "today", b"2020-01-01", "2020-13-45", "1e3", "NaT"])
def test_hostile_time_values_are_refused_at_every_universe_entry(value):
    u = up.PitUniverse()
    u.record("AAA", "add", "2020-01-01")
    for call in (lambda: u.record("BBB", "add", value), lambda: u.record("BBB", "add", "2020-01-01", known=value), lambda: u.declare_coverage(value, "complete"),
                 lambda: u.eligible([value], ["AAA"]), lambda: u.eligible(["2020-02-01"], ["AAA"], known_at=value), lambda: u.history("AAA", known_at=value), lambda: u.delisted_on("AAA", known_at=value),
                 lambda: u.coverage_on(["2020-02-01"], known_at=value), lambda: u.to_membership(known_at=value)):
        with pytest.raises((ValueError, TypeError)):
            call()


@pytest.mark.xfail(strict=True, reason="HIDDEN-REMOVAL: a removal effective 2020-06-01 but recorded with known='2262-06-01' is invisible to the default (final) view because FOREVER='2262-01-01' is documented as 'later than any "
                   "knowledge time that can be stored' and is not (eligible() says the security is still a member in 2021); the write should be refused or visible")
def test_pin_a_removal_known_after_the_forever_sentinel_is_not_silently_hidden_from_the_final_view():
    u = up.PitUniverse()
    u.record("AAA", "add", "2020-01-01")
    try:
        u.record("AAA", "remove", "2020-06-01", known="2262-06-01")
    except (U, ValueError):
        return                                                       # refusing the write is an acceptable fix
    assert _elig(u, "2021-01-01")[0] is False
