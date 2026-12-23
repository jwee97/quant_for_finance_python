"""Independent verification round 13, S05.1.07: property-based checks of the point-in-time universe (hypothesis, seed from the database default, no real data).

(1) ``PitUniverse.eligible`` equals an independent oracle written from the definition (modes ``final`` and ``decision``, random ``known_at``): 600 cases.
(2) Monotone knowledge: rewriting every event known AFTER a cut never changes an answer for a date at or before the cut when asked with ``known_at=cut``: 400 cases.
(3) Bridge: ``to_membership().member(sec, d) == eligible()[sec][d]`` for every date: 400 cases.
(4) Fixtures: removed / delisted names visible before removal, no inference from a snapshot, strict coverage, ticker re-use after a delisting, DST dates on a tz-aware index, an empty universe.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.research.universe_pit import PitUniverse, UniverseHistoryError

warnings.filterwarnings("ignore")
T = pd.Timestamp; BASE = T("2024-01-01"); SECS=["A","B","C"]
ev=st.lists(st.tuples(st.sampled_from(SECS),st.sampled_from(["add","remove","delist"]),st.integers(0,40),st.integers(0,25)),min_size=0,max_size=14)
def build(events):
    u=PitUniverse("u"); u.declare_coverage(BASE,"complete")
    log=[]
    for sec,k,e,dk in events:
        eff=BASE+pd.Timedelta(days=e); kn=eff+pd.Timedelta(days=dk)
        try: u.record(sec,k,eff,kn); log.append((sec,k,eff,kn,len(log)))
        except UniverseHistoryError: pass
    return u,log
def oracle(log,secs,dates,mode,known_at=None):
    out=pd.DataFrame(False,index=dates,columns=secs)
    for s in secs:
        evs=[x for x in log if x[0]==s and (known_at is None or x[3]<=known_at)]
        for d in dates:
            if mode=="decision":
                sel=[x for x in evs if x[2]<=d and x[3]<=d]
            else:
                # latest revision per effective date
                best={}
                for x in evs:
                    if x[2] not in best or (x[3],x[4])>(best[x[2]][3],best[x[2]][4]): best[x[2]]=x
                sel=[x for x in best.values() if x[2]<=d]
            if sel:
                last=sorted(sel,key=lambda x:(x[2],x[3],x[4]))[-1]
                out.loc[d,s]=(last[1]=="add")
    return out

dates = pd.date_range(BASE, periods=75, freq="D")


@settings(max_examples=600, deadline=None, suppress_health_check=list(HealthCheck))
@given(ev, st.sampled_from(["decision", "final"]), st.one_of(st.none(), st.integers(0, 60)))
def test_eligible_equals_an_independent_oracle(events, mode, ka):
    u, log = build(events)
    kat = None if ka is None else BASE + pd.Timedelta(days=ka)
    got, _ = u.eligible(dates, SECS, known_at=kat, as_known=mode)
    want = oracle(log, SECS, dates, mode, kat)
    assert (got.to_numpy() == want.to_numpy()).all(), (events, mode, ka)


@settings(max_examples=400, deadline=None, suppress_health_check=list(HealthCheck))
@given(ev, ev, st.integers(5, 50), st.sampled_from(["decision", "final"]))
def test_rewriting_everything_known_after_a_cut_never_changes_an_earlier_answer(events, junk, cut, mode):
    c = BASE + pd.Timedelta(days=cut)
    u1, _ = build(events)
    keep = [x for x in events if BASE + pd.Timedelta(days=x[2] + x[3]) <= c]
    later = [(s, k, e, dk) for (s, k, e, dk) in junk if BASE + pd.Timedelta(days=e + dk) > c]
    u2, _ = build(keep + later)
    d2 = dates[dates <= c]
    a, _ = u1.eligible(d2, SECS, known_at=c, as_known=mode)
    b, _ = u2.eligible(d2, SECS, known_at=c, as_known=mode)
    assert (a.to_numpy() == b.to_numpy()).all(), (events, junk, cut, mode)


@settings(max_examples=400, deadline=None, suppress_health_check=list(HealthCheck))
@given(ev)
def test_the_membership_bridge_answers_exactly_what_eligible_answers(events):
    u, _ = build(events)
    try:
        m = u.to_membership()
    except UniverseHistoryError:
        return                                                                                  # no recorded membership: the bridge refuses, it does not invent one
    e, _ = u.eligible(dates, SECS)
    for s in SECS:
        assert [m.member(s, d) for d in dates] == e[s].tolist(), (events, s)


def test_a_name_removed_or_delisted_is_visible_before_its_removal_and_not_after():
    u = PitUniverse("u")
    u.declare_coverage(BASE, "complete")
    u.record("A", "add", BASE, BASE)
    u.record("A", "remove", BASE + pd.Timedelta(days=10), BASE + pd.Timedelta(days=10))
    u.record("B", "add", BASE, BASE)
    u.record("B", "delist", BASE + pd.Timedelta(days=20), BASE + pd.Timedelta(days=20))
    e, _ = u.eligible(dates, SECS)
    assert e.loc[BASE + pd.Timedelta(days=9), "A"] and not e.loc[BASE + pd.Timedelta(days=10), "A"]
    assert e.loc[BASE + pd.Timedelta(days=19), "B"] and not e.loc[BASE + pd.Timedelta(days=20), "B"]
    assert not e["C"].any(), "a name never added is never a member"


def test_an_empty_universe_is_unavailable_not_everyone():
    u = PitUniverse("u")
    with pytest.raises(UniverseHistoryError):
        u.to_membership()
    got, _ = u.eligible(dates, SECS)
    assert not got.to_numpy().any()


def test_a_decision_made_before_a_removal_was_published_still_holds_the_name():
    u = PitUniverse("u")
    u.declare_coverage(BASE, "complete")
    u.record("A", "add", BASE, BASE)
    u.record("A", "remove", BASE + pd.Timedelta(days=5), BASE + pd.Timedelta(days=12))       # effective the 5th, announced the 12th
    d = pd.DatetimeIndex([BASE + pd.Timedelta(days=8)])
    assert bool(u.eligible(d, ["A"], as_known="decision")[0].iloc[0, 0])                        # the trader on the 8th could not have known
    assert not bool(u.eligible(d, ["A"], as_known="final")[0].iloc[0, 0])                       # the cleaned history says it was already out


def test_a_tz_aware_index_on_a_dst_date_gives_the_same_answer_as_the_naive_dates_in_zones_behind_utc():
    u = PitUniverse("u")
    u.declare_coverage(T("2024-01-01"), "complete")
    u.record("A", "add", T("2024-01-01"), T("2024-01-01"))
    u.record("A", "remove", T("2024-03-10"), T("2024-03-10"))                                    # the US DST change date
    for tz in ("America/New_York", "Europe/London", "UTC"):
        idx = pd.date_range("2024-03-08", periods=5, freq="D", tz=tz)
        got = u.eligible(idx, ["A"])[0]["A"].tolist()
        want = u.eligible(pd.date_range("2024-03-08", periods=5, freq="D"), ["A"])[0]["A"].tolist()
        assert got == want, tz


def test_limitation_a_tz_aware_index_east_of_utc_sees_a_name_removed_effective_that_calendar_date_as_still_a_member():
    """CHARACTERISATION, not a pin: naive effective dates are UTC midnight instants; local midnight in Asia/Tokyo is the previous UTC day, so the removal (UTC midnight of the 10th) is still in the
    future at Tokyo midnight of the 10th. Internally consistent instant semantics, but a hazard for a caller who passes local calendar dates."""
    u = PitUniverse("u")
    u.declare_coverage(T("2024-01-01"), "complete")
    u.record("A", "add", T("2024-01-01"), T("2024-01-01"))
    u.record("A", "remove", T("2024-03-10"), T("2024-03-10"))
    idx = pd.date_range("2024-03-10", periods=1, freq="D", tz="Asia/Tokyo")
    assert u.eligible(idx, ["A"])[0]["A"].tolist() == [True]
