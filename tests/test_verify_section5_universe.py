"""Independent verification of S5.1.07 (historical universe membership): a brute-force reference model, rewrite-the-future invariance, corrections, re-additions, coverage and strict refusal, bridges to ml.realism.Membership and universelab. Strict xfail pins a defect."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

from src.research.universe_pit import PitUniverse, UniverseHistoryError
from src.universelab import membership as mb

D = pd.Timestamp


def ref_member(events, sec, day, known_at=None, decision=False):
    """Independent reference: latest event by (effective, known, insertion) with effective <= day [and known <= day if decision] and known <= known_at, collapsing nothing."""
    best = None
    for i, (s, kind, eff, kn) in enumerate(events):
        if s != sec or eff > day or (decision and kn > day) or (known_at is not None and kn > known_at):
            continue
        key = (eff, kn, i)
        if best is None or key > best[0]:
            best = (key, kind)
    return best is not None and best[1] == "add"


def build(events, cov=("2000-01-01", "complete")):
    u = PitUniverse("t")
    if cov:
        u.declare_coverage(cov[0], cov[1])
    for s, k, e, kn in events:
        u.record(s, k, e, kn)
    return u


def test_removed_asset_is_visible_before_removal_and_not_after():
    u = build([("AAA", "add", D("2010-01-04"), D("2010-01-04")), ("DEAD", "add", D("2010-01-04"), D("2010-01-04")), ("DEAD", "delist", D("2015-03-02"), D("2015-03-02"))])
    dates = pd.DatetimeIndex(["2014-12-31", "2015-03-01", "2015-03-02", "2016-01-01"])
    el, rep = u.eligible(dates, ["AAA", "DEAD"], strict=True)
    assert el["DEAD"].tolist() == [True, True, False, False] and el["AAA"].all()
    assert rep["complete_for_all_dates"] and not rep["hindsight_risk"]


def test_known_date_vs_effective_date_decision_mode():
    # DEAD removed effective 2015-03-02 but only PUBLISHED on 2015-06-01: a decision on 2015-04-01 could not have known
    u = build([("DEAD", "add", D("2010-01-04"), D("2010-01-04")), ("DEAD", "remove", D("2015-03-02"), D("2015-06-01"))])
    d = pd.DatetimeIndex(["2015-04-01"])
    assert bool(u.eligible(d, ["DEAD"], as_known="decision")[0].iat[0, 0]) is True
    assert bool(u.eligible(d, ["DEAD"], as_known="final")[0].iat[0, 0]) is False
    assert bool(u.eligible(d, ["DEAD"], known_at="2015-04-01", as_known="final")[0].iat[0, 0]) is True


def test_random_histories_equal_independent_reference():
    rng = random.Random(11)
    secs = list("ABCDEF")
    for trial in range(40):
        ev = []
        for _ in range(rng.randint(3, 25)):
            eff = D("2010-01-01") + pd.Timedelta(days=rng.randint(0, 2000))
            kn = eff + pd.Timedelta(days=rng.choice([0, 0, 1, 30, 400]))
            ev.append((rng.choice(secs), rng.choice(["add", "remove", "delist"]), eff, kn))
        # avoid exact-duplicate (eff, known) pairs of one security: tie order is insertion order in both model and store
        u = build(ev)
        dates = pd.DatetimeIndex([D("2009-06-01") + pd.Timedelta(days=int(x)) for x in rng.sample(range(0, 3000), 30)]).sort_values()
        for ka in (None, D("2012-01-01"), D("2014-06-01")):
            el, _ = u.eligible(dates, secs, known_at=ka, as_known="final")
            for s in secs:
                for d in dates:
                    assert bool(el.loc[d, s]) == ref_member(ev, s, d, ka, False), (trial, ka, s, d)


@pytest.mark.parametrize("seed", range(8))
def test_rewrite_the_future_leaves_earlier_results_bit_identical(seed):
    rng = random.Random(seed)
    T = D("2014-01-01")
    secs = list("ABCDE")
    past, fut = [], []
    for _ in range(20):
        eff = D("2010-01-01") + pd.Timedelta(days=rng.randint(0, 1400))
        kn = eff + pd.Timedelta(days=rng.choice([0, 3, 40]))
        (past if kn <= T else fut).append((rng.choice(secs), rng.choice(["add", "remove", "delist"]), eff, kn))
    dates = pd.date_range("2010-01-01", T, freq="9D")
    for k in range(5):
        mutated = [(rng.choice(secs), rng.choice(["add", "remove", "delist"]), T + pd.Timedelta(days=rng.randint(1, 900)), T + pd.Timedelta(days=rng.randint(1000, 1900))) for _ in range(12)]
        alt = build(past + mutated).eligible(dates, secs, as_known="decision")[0]
        # the strict statement: with known_at fixed at T, results for dates <= T do not depend on anything known after T
        a1 = build(past + fut).eligible(dates, secs, known_at=T, as_known="final")[0]
        a2 = build(past + mutated).eligible(dates, secs, known_at=T, as_known="final")[0]
        assert a1.equals(a2)
        d1 = build(past + fut).eligible(dates, secs, as_known="decision")[0]
        d2 = build(past + mutated).eligible(dates, secs, as_known="decision")[0]
        assert d1.equals(d2), "decision-mode membership on dates <= T changed when only facts known after T were rewritten"


@pytest.mark.xfail(strict=True, reason="DEFECT: BitemporalStore.as_of keeps only the latest revision per (entity, valid_time), so a correction known later erases the originally-known event and as_known='decision' misreports what was known at the decision date (PitUniverse.eligible/coverage_on)")
def test_decision_mode_ignores_facts_known_later_even_for_same_effective_date_correction():
    """The documented correction mechanism (new row, same effective date, later known date) must not erase what WAS known earlier."""
    u = build([("X", "add", D("2020-01-01"), D("2020-01-01")), ("X", "remove", D("2020-01-01"), D("2021-01-01"))])      # the add was an error, found a year later
    d = pd.DatetimeIndex(["2020-06-01"])
    assert bool(u.eligible(d, ["X"], as_known="decision")[0].iat[0, 0]) is True            # at the time everyone believed X was a member
    assert bool(u.eligible(d, ["X"], as_known="final")[0].iat[0, 0]) is False


@pytest.mark.xfail(strict=True, reason="DEFECT: BitemporalStore.as_of keeps only the latest revision per (entity, valid_time), so a correction known later erases the originally-known event and as_known='decision' misreports what was known at the decision date (PitUniverse.eligible/coverage_on)")
def test_decision_mode_with_explicit_known_at_after_the_date_keeps_superseded_revision():
    u = build([("X", "add", D("2020-01-01"), D("2020-01-01")), ("X", "remove", D("2020-01-01"), D("2021-01-01"))])
    d = pd.DatetimeIndex(["2020-06-01"])
    assert bool(u.eligible(d, ["X"], known_at="2022-01-01", as_known="decision")[0].iat[0, 0]) is True


@pytest.mark.xfail(strict=True, reason="DEFECT: BitemporalStore.as_of keeps only the latest revision per (entity, valid_time), so a correction known later erases the originally-known event and as_known='decision' misreports what was known at the decision date (PitUniverse.eligible/coverage_on)")
def test_coverage_decision_mode_keeps_superseded_declaration():
    u = PitUniverse("c")
    u.declare_coverage("2010-01-01", "complete", known="2010-01-01")
    u.declare_coverage("2010-01-01", "incomplete", known="2012-01-01")      # discovered later that the history was not complete
    cov = u.coverage_on(pd.DatetimeIndex(["2011-01-01"]), as_known="decision")
    assert cov.iat[0] == "complete"


def test_readd_and_delist_then_readd():
    u = build([("R", "add", D("2010-01-01"), D("2010-01-01")), ("R", "remove", D("2011-01-01"), D("2011-01-01")), ("R", "add", D("2012-01-01"), D("2012-01-01")),
               ("R", "delist", D("2013-01-01"), D("2013-01-01"))])
    d = pd.DatetimeIndex(["2010-06-01", "2011-06-01", "2012-06-01", "2013-06-01"])
    assert u.eligible(d, ["R"])[0]["R"].tolist() == [True, False, True, False]
    m = u.to_membership()
    # bridge: ml.realism.Membership reproduces the same table
    em = m.eligible_tickers(d, ["R"])
    assert em["R"].tolist() == [True, False, True, False]
    assert u.delisted_on("R") == D("2013-01-01")


def test_same_effective_and_known_tie_goes_to_insertion_order_consistently():
    u = PitUniverse("tie")
    u.declare_coverage("2000-01-01", "complete")
    u.record("T", "add", "2020-01-01")
    u.record("T", "remove", "2020-01-01")
    d = pd.DatetimeIndex(["2020-02-01"])
    assert bool(u.eligible(d, ["T"])[0].iat[0, 0]) is False
    u.record("U", "add", "2019-01-01")
    assert u.to_membership().eligible_tickers(d, ["T", "U"]).iloc[0].tolist() == [False, True]      # a zero-length listing is dropped


def test_unavailable_incomplete_and_strict_refusal():
    u = PitUniverse("c")
    u.record("A", "add", "2010-01-01")
    d = pd.DatetimeIndex(["2010-06-01"])
    el, rep = u.eligible(d, ["A"])
    assert rep["hindsight_risk"] and rep["coverage"] == {"unavailable": 1}
    with pytest.raises(UniverseHistoryError, match="unavailable"):
        u.eligible(d, ["A"], strict=True)
    u.declare_coverage("2010-01-01", "incomplete")
    with pytest.raises(UniverseHistoryError, match="incomplete"):
        u.eligible(d, ["A"], strict=True)
    u.declare_coverage("2011-01-01", "complete")
    with pytest.raises(UniverseHistoryError):
        u.eligible(pd.DatetimeIndex(["2010-06-01", "2011-06-01"]), ["A"], strict=True)         # one uncovered date refuses the whole query
    u.eligible(pd.DatetimeIndex(["2011-06-01"]), ["A"], strict=True)
    # dates before the first declaration are unavailable, not complete
    assert u.coverage_on(pd.DatetimeIndex(["2005-01-01"])).iat[0] == "unavailable"


def test_empty_universe_and_unknown_security_never_invent_members():
    u = PitUniverse("e")
    u.declare_coverage("2000-01-01", "complete")
    el, rep = u.eligible(pd.DatetimeIndex(["2020-01-01"]), ["ZZZ"])
    assert not el.to_numpy().any() and rep["unrecorded"] == ["ZZZ"]
    with pytest.raises(UniverseHistoryError):
        u.to_membership()
    assert not hasattr(PitUniverse, "from_current") and not hasattr(PitUniverse, "from_constituents")


def test_snapshot_removes_absent_members_and_is_idempotent():
    u = PitUniverse("s")
    u.declare_coverage("2000-01-01", "complete")
    assert u.record_snapshot(["A", "B", "C"], "2020-01-01") == {"added": ["A", "B", "C"], "removed": []}
    assert u.record_snapshot(["A", "C", "D"], "2021-01-01") == {"added": ["D"], "removed": ["B"]}
    assert u.record_snapshot(["A", "C", "D"], "2021-06-01") == {"added": [], "removed": []}
    el = u.eligible(pd.DatetimeIndex(["2020-06-01", "2021-02-01"]), ["A", "B", "C", "D"])[0]
    assert el.loc["2020-06-01"].tolist() == [True, True, True, False] and el.loc["2021-02-01"].tolist() == [True, False, True, True]


def test_known_before_effective_and_garbage_refused():
    u = PitUniverse("g")
    with pytest.raises(UniverseHistoryError):
        u.record("A", "add", "2020-01-01", "2019-01-01")
    with pytest.raises(UniverseHistoryError):
        u.record("", "add", "2020-01-01")
    with pytest.raises(UniverseHistoryError):
        u.record("A", "ADD", "2020-01-01")
    with pytest.raises(UniverseHistoryError):
        u.declare_coverage("2020-01-01", "kinda")
    with pytest.raises(UniverseHistoryError):
        u.eligible(pd.DatetimeIndex(["2020-01-01"]), ["A"], as_known="whenever")


def test_ticker_change_has_no_identity_link_documented_gap():
    """FB -> META: the universe has no alias table; a ticker change must be recorded as remove + add of different identifiers, so the continuity of the security is not represented."""
    u = build([("FB", "add", D("2013-12-23"), D("2013-12-23")), ("FB", "remove", D("2022-06-09"), D("2022-06-09")), ("META", "add", D("2022-06-09"), D("2022-06-09"))])
    el = u.eligible(pd.DatetimeIndex(["2022-06-08", "2022-06-09"]), ["FB", "META"])[0]
    assert el["FB"].tolist() == [True, False] and el["META"].tolist() == [False, True]


@pytest.mark.xfail(strict=True, reason="DEFECT: universelab.study.run_study has no known_at/as_known parameters, so a PitUniverse study always reads the FINAL (hindsight-corrected) membership, never membership as known at each decision")
def test_run_study_can_request_decision_time_membership():
    import inspect

    from src.universelab import study

    sig = inspect.signature(study.run_study)
    assert "as_known" in sig.parameters or "known_at" in sig.parameters


def test_universelab_eligibility_bridge_strict_and_hindsight():
    u = build([("A", "add", D("2010-01-01"), D("2010-01-01"))], cov=None)
    d = pd.date_range("2010-02-01", periods=3)
    with pytest.raises(mb.MembershipError):
        mb.eligibility(d, ["A"], u, strict=True)
    el, info = mb.eligibility(d, ["A"], u)
    assert info["hindsight"] is True and info["coverage"] == "partial"
    el, info = mb.eligibility(d, ["A"], None)
    assert info["hindsight"] is True and info["basis"] == "current_constituents"
    with pytest.raises(mb.MembershipError):
        mb.eligibility(d, ["A"], None, strict=True)
    u.declare_coverage("2000-01-01", "complete")
    el, info = mb.eligibility(d, ["A"], u, strict=True)
    assert info["hindsight"] is False and bool(el["A"].all())


def test_to_membership_coverage_label_and_known_cut():
    u = build([("A", "add", D("2010-01-01"), D("2010-01-01")), ("A", "remove", D("2012-01-01"), D("2013-01-01"))])
    m_known = u.to_membership(known_at="2012-06-01")                   # the removal was not yet public
    assert m_known.eligible_tickers(pd.DatetimeIndex(["2012-06-01"]), ["A"])["A"].tolist() == [True]
    m_final = u.to_membership()
    assert m_final.eligible_tickers(pd.DatetimeIndex(["2012-06-01"]), ["A"])["A"].tolist() == [False]
    u2 = build([("A", "add", D("2010-01-01"), D("2010-01-01"))], cov=None)
    assert u2.to_membership().coverage == "none"


def test_to_membership_ml_realism_agrees_with_eligible_on_random_histories():
    rng = random.Random(3)
    secs = list("ABCD")
    for _ in range(25):
        ev = []
        for s in secs:   # alternate add/remove/add... strictly increasing dates so the sequential listing model is well defined
            t = D("2010-01-01")
            kinds = ["add", "remove", "add", "delist"][: rng.randint(1, 4)]
            for k in kinds:
                t = t + pd.Timedelta(days=rng.randint(5, 400))
                ev.append((s, k, t, t))
        u = build(ev)
        d = pd.date_range("2009-12-01", "2016-01-01", freq="17D")
        a = u.eligible(d, secs)[0]
        b = u.to_membership().eligible_tickers(d, secs)
        assert (a.to_numpy() == b[secs].to_numpy()).all()
