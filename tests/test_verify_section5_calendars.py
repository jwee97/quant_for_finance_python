"""Independent verification of S5.1.09 (exchange calendars and trading sessions) against independently known NYSE / TARGET / UK closures and time-zone arithmetic."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.instruments.calendars import get_calendar, easter_sunday

T = pd.Timestamp

NYSE = {
    2019: ["2019-01-01", "2019-01-21", "2019-02-18", "2019-04-19", "2019-05-27", "2019-07-04", "2019-09-02", "2019-11-28", "2019-12-25"],
    2020: ["2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25", "2020-07-03", "2020-09-07", "2020-11-26", "2020-12-25"],
    2021: ["2021-01-01", "2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31", "2021-07-05", "2021-09-06", "2021-11-25", "2021-12-24"],
    2022: ["2022-01-17", "2022-02-21", "2022-04-15", "2022-05-30", "2022-06-20", "2022-07-04", "2022-09-05", "2022-11-24", "2022-12-26"],
    2023: ["2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25"],
    2024: ["2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25"],
}


@pytest.mark.parametrize("year", sorted(NYSE))
def test_nyse_weekday_closures_match_independent_list(year):
    cal = get_calendar("US")
    closed = [str(d.date()) for d in pd.date_range(f"{year}-01-01", f"{year}-12-31") if d.weekday() < 5 and not cal.is_business_day(d)]
    assert closed == NYSE[year]
    assert len(cal.business_days(f"{year}-01-01", f"{year}-12-31")) == len(pd.bdate_range(f"{year}-01-01", f"{year}-12-31")) - len(NYSE[year])


def test_juneteenth_only_from_2022_and_new_year_saturday_not_moved_back():
    cal = get_calendar("US")
    assert cal.is_business_day("2021-06-18") and cal.is_business_day("2021-12-31") and cal.is_business_day("2022-06-17") is True
    assert not cal.is_business_day("2022-06-20") and not cal.is_business_day("2023-06-19")


def test_target_closures_2019_2024_and_no_weekend_substitution():
    cal = get_calendar("TARGET")
    for y in range(2019, 2025):
        e = easter_sunday(y)
        want = {dt.date(y, 1, 1), dt.date(y, 5, 1), dt.date(y, 12, 25), dt.date(y, 12, 26), e - dt.timedelta(days=2), e + dt.timedelta(days=1)}
        got = {d.date() for d in pd.date_range(f"{y}-01-01", f"{y}-12-31") if d.weekday() < 5 and not cal.is_business_day(d)}
        assert got == {d for d in want if d.weekday() < 5}
    assert easter_sunday(2024) == dt.date(2024, 3, 31) and easter_sunday(2019) == dt.date(2019, 4, 21) and easter_sunday(2038) == dt.date(2038, 4, 25)
    assert cal.is_business_day("2022-10-03") and cal.is_business_day("2022-12-23")


def test_session_bounds_dst_us():
    cal = get_calendar("US")
    assert cal.session_bounds("2024-03-08") == (T("2024-03-08 14:30"), T("2024-03-08 21:00"))      # EST
    assert cal.session_bounds("2024-03-11") == (T("2024-03-11 13:30"), T("2024-03-11 20:00"))      # first Monday after DST start (10 Mar)
    assert cal.session_bounds("2024-11-01") == (T("2024-11-01 13:30"), T("2024-11-01 20:00"))
    assert cal.session_bounds("2024-11-04") == (T("2024-11-04 14:30"), T("2024-11-04 21:00"))
    assert cal.session_bounds("2025-03-07") == (T("2025-03-07 14:30"), T("2025-03-07 21:00"))


def test_session_bounds_target_berlin_and_london_and_overlap_in_dst_mismatch_weeks():
    t, g = get_calendar("TARGET"), get_calendar("GBLO")
    assert t.session_bounds("2024-01-15") == (T("2024-01-15 08:00"), T("2024-01-15 16:00"))        # CET
    assert t.session_bounds("2024-07-15") == (T("2024-07-15 07:00"), T("2024-07-15 15:00"))        # CEST
    assert t.session_bounds("2024-03-28") == (T("2024-03-28 08:00"), T("2024-03-28 16:00"))        # EU DST starts 31 Mar
    assert t.session_bounds("2024-04-02") == (T("2024-04-02 07:00"), T("2024-04-02 15:00"))
    assert g.session_bounds("2024-07-15") == (T("2024-07-15 07:00"), T("2024-07-15 15:30"))        # BST
    assert g.session_bounds("2024-03-27") == (T("2024-03-27 08:00"), T("2024-03-27 16:30"))
    us = get_calendar("US").session_bounds("2024-03-27")      # US already on EDT, London still on GMT
    assert us[0] == T("2024-03-27 13:30") and g.session_bounds("2024-03-27")[1] == T("2024-03-27 16:30")


def test_every_calendar_session_zone_exists_and_24x7_is_the_utc_day():
    for n in ("US", "TARGET", "GBLO", "24x7"):
        s = get_calendar(n).session
        assert s is not None
        ZoneInfo(s.tz)
        o, c = get_calendar(n).session_bounds("2024-06-03")
        assert o < c
    assert get_calendar("24x7").session_bounds("2024-06-03") == (T("2024-06-03"), T("2024-06-04"))
    assert ZoneInfo("Europe/Berlin")
    with pytest.raises(Exception):
        ZoneInfo("Europe/Frankfurt")                      # the zone that the earlier code named does not exist


def test_joint_calendar_is_union_of_closures_and_has_a_defined_session():
    j = get_calendar("US+TARGET")
    assert not j.is_business_day("2024-03-29") and not j.is_business_day("2024-07-04") and not j.is_business_day("2024-05-01") and j.is_business_day("2024-05-02")
    o, c = j.session_bounds("2024-05-02")
    assert o < c


def test_adjust_conventions_and_business_day_arithmetic_independent():
    us = get_calendar("US")
    assert us.adjust("2024-03-30", "following") == T("2024-04-01") and us.adjust("2024-03-30") == T("2024-03-28")      # modified following refuses to cross the month end
    assert us.adjust("2024-03-30", "preceding") == T("2024-03-28")
    assert us.adjust("2024-06-30", "modified_following") == T("2024-06-28")             # Sunday 30 Jun: following would cross the month end
    assert us.add_business_days("2024-07-03", 1) == T("2024-07-05") and us.add_business_days("2024-07-05", -1) == T("2024-07-03")
    assert us.business_days_between("2024-07-03", "2024-07-08") == 2


@pytest.mark.xfail(strict=True, reason="LIMITATION (documented in the API note): ad-hoc exchange closures are not modelled; NYSE was closed 2012-10-29 and 2012-10-30 (Sandy) and on 2025-01-09 (national day of mourning)")
@pytest.mark.parametrize("day", ["2012-10-29", "2025-01-09", "2018-12-05"])
def test_special_nyse_closures(day):
    assert not get_calendar("US").is_business_day(day)


@pytest.mark.xfail(strict=True, reason="LIMITATION (documented): early closes are not modelled; NYSE closed at 13:00 ET on 2024-11-29 (18:00 UTC)")
def test_early_close_session_bounds():
    assert get_calendar("US").session_bounds("2024-11-29")[1] == T("2024-11-29 18:00")


@pytest.mark.xfail(strict=True, reason="LIMITATION: the GBLO rule calendar ignores one-off UK bank holiday moves (2022: Spring bank holiday moved to 2 June, Platinum Jubilee 3 June, 19 Sep funeral; 2020 early May holiday moved to 8 May)")
@pytest.mark.parametrize("day", ["2022-06-02", "2022-09-19", "2020-05-08"])
def test_uk_one_off_bank_holidays(day):
    assert not get_calendar("GBLO").is_business_day(day)


def test_uk_regular_bank_holidays_2024():
    g = get_calendar("GBLO")
    closed = [str(d.date()) for d in pd.date_range("2024-01-01", "2024-12-31") if d.weekday() < 5 and not g.is_business_day(d)]
    assert closed == ["2024-01-01", "2024-03-29", "2024-04-01", "2024-05-06", "2024-05-27", "2024-08-26", "2024-12-25", "2024-12-26"]


def test_unknown_calendar_and_garbage_dates():
    with pytest.raises(KeyError):
        get_calendar("MARS")
    with pytest.raises(Exception):
        get_calendar("US").is_business_day("not a date")
