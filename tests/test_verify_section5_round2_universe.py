"""Round-2 independent verification of S5.1.07 / S5.1.02 (bitemporal membership): a brute-force belief-state model written from scratch (not the round-1 reference), >=200 random histories with
corrections, late announcements and re-adds, rewrite-the-future invariance, all_revisions vs a Python model, unaffected existing BitemporalStore readers, run_study/known_at plumbing."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

from src.research.datalayer import BitemporalStore
from src.research.universe_pit import PitUniverse, UniverseHistoryError
from src.universelab import membership as mb

D = pd.Timestamp
KINDS = ["add", "remove", "delist"]


def belief_on(events, sec, day, known_cap=None):
    """Belief-state model: the researcher on ``day`` holds, for each effective date of ``sec``, the LAST-RECORDED revision known by ``day`` (and by ``known_cap``); membership is the state of
    the latest effective date <= day. Revisions with equal known time: later insertion wins."""
    held = {}
    for i, (s, kind, eff, kn) in enumerate(events):
        if s != sec or kn > day or (known_cap is not None and kn > known_cap):
            continue
        cur = held.get(eff)
        if cur is None or (kn, i) >= (cur[0], cur[1]):
            held[eff] = (kn, i, kind)
    live = [e for e in held if e <= day]
    return bool(live) and held[max(live)][2] == "add"


def final_on(events, sec, day, known_cap=None):
    held = {}
    for i, (s, kind, eff, kn) in enumerate(events):
        if s != sec or (known_cap is not None and kn > known_cap):
            continue
        cur = held.get(eff)
        if cur is None or (kn, i) >= (cur[0], cur[1]):
            held[eff] = (kn, i, kind)
    live = [e for e in held if e <= day]
    return bool(live) and held[max(live)][2] == "add"


def random_history(rng, n_sec=4, n_ev=14):
    base = D("2015-01-01")
    secs = [f"S{i}" for i in range(n_sec)]
    ev = []
    for _ in range(n_ev):
        eff = base + pd.Timedelta(days=rng.randrange(0, 400))
        kn = eff + pd.Timedelta(days=rng.choice([0, 0, 0, 1, 3, 30, 200]))         # late announcements / corrections
        ev.append((rng.choice(secs), rng.choice(KINDS[:2] if rng.random() < .85 else KINDS), eff, kn))
    # explicit corrections of an existing effective date (same eff, later known)
    for _ in range(rng.randrange(0, 4)):
        s, k, eff, kn = rng.choice(ev)
        ev.append((s, rng.choice(KINDS[:2]), eff, kn + pd.Timedelta(days=rng.randrange(1, 300))))
    rng.shuffle(ev)                                                                  # insertion order independent of known order
    return secs, ev


def make(events):
    u = PitUniverse("r2")
    u.declare_coverage("2000-01-01", "complete")
    for s, k, e, kn in events:
        u.record(s, k, e, kn)
    return u


DATES = pd.date_range("2015-01-01", periods=30, freq="17D")


@pytest.mark.parametrize("seed", range(220))
def test_decision_and_final_modes_equal_the_belief_state_model(seed):
    rng = random.Random(7000 + seed)
    secs, ev = random_history(rng)
    u = make(ev)
    cap = None if rng.random() < .5 else D("2015-01-01") + pd.Timedelta(days=rng.randrange(0, 700))
    kw = {} if cap is None else {"known_at": cap}
    dec, _ = u.eligible(DATES, secs, as_known="decision", **kw)
    fin, _ = u.eligible(DATES, secs, as_known="final", **kw)
    for s in secs:
        for d in DATES:
            assert bool(dec.at[d, s]) == belief_on(ev, s, d, cap), ("decision", seed, s, d)
            assert bool(fin.at[d, s]) == final_on(ev, s, d, cap), ("final", seed, s, d)


@pytest.mark.parametrize("seed", range(40))
def test_rewrite_the_future_leaves_earlier_decision_results_bit_identical(seed):
    rng = random.Random(9100 + seed)
    secs, ev = random_history(rng)
    T = D("2015-01-01") + pd.Timedelta(days=rng.randrange(60, 300))
    early = [e for e in ev if e[3] <= T]
    late = [e for e in ev if e[3] > T]
    rewritten = [(s, rng.choice(KINDS[:2]), eff, kn) for (s, k, eff, kn) in late]          # change every fact known after T
    extra = [(rng.choice(secs), rng.choice(KINDS[:2]), T + pd.Timedelta(days=1 + i), T + pd.Timedelta(days=1 + i + rng.randrange(0, 50))) for i in range(5)]
    a, b = make(early + late), make(early + rewritten + extra)
    d = DATES[DATES <= T]
    assert a.eligible(d, secs, as_known="decision")[0].equals(b.eligible(d, secs, as_known="decision")[0])
    assert a.coverage_on(d, as_known="decision").equals(b.coverage_on(d, as_known="decision"))
    # and a read capped at T is identical in final mode as well
    assert a.eligible(d, secs, known_at=T, as_known="final")[0].equals(b.eligible(d, secs, known_at=T, as_known="final")[0])


def test_late_announcement_is_not_used_early_and_a_readd_is_seen_when_known():
    u = make([("X", "add", D("2020-01-01"), D("2020-01-01")), ("X", "remove", D("2020-03-01"), D("2020-03-20")),      # removal announced 19 days late
              ("X", "add", D("2020-03-01"), D("2020-06-01"))])                                                      # correction of the removal: it was a mistake, re-add
    d = pd.DatetimeIndex(["2020-03-10", "2020-03-25", "2020-06-02"])
    assert u.eligible(d, ["X"], as_known="decision")[0]["X"].tolist() == [True, False, True]
    assert u.eligible(d, ["X"], as_known="final")[0]["X"].tolist() == [True, True, True]


def test_coverage_declaration_correction_is_not_erased_in_decision_mode():
    u = PitUniverse("c")
    u.declare_coverage("2010-01-01", "complete", known="2010-01-01")
    u.declare_coverage("2010-01-01", "incomplete", known="2012-01-01")                 # found to be survivor-only later
    d = pd.DatetimeIndex(["2011-06-01", "2013-01-01"])
    assert u.coverage_on(d, as_known="decision").tolist() == ["complete", "incomplete"]
    assert u.coverage_on(d, as_known="final").tolist() == ["incomplete", "incomplete"]
    assert u.coverage_on(d, known_at="2030-01-01", as_known="decision").tolist() == ["complete", "incomplete"]


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
@pytest.mark.parametrize("seed", range(30))
def test_all_revisions_equals_a_python_model_and_as_of_is_unchanged(seed):
    rng = random.Random(500 + seed)
    st = BitemporalStore()
    rows = []
    for _ in range(40):
        ent = rng.choice("AB")
        v = D("2020-01-01") + pd.Timedelta(days=rng.randrange(0, 10))
        k = v + pd.Timedelta(hours=rng.choice([0, 0, 5, 24, 100]))
        val = float(rng.randrange(-3, 4))
        i = st.append("s", ent, v, k, val)
        rows.append((i, ent, v, k, val))
    cap = D("2020-01-01") + pd.Timedelta(days=rng.randrange(0, 14))
    for ent_filter in (None, "A"):
        got = st.all_revisions("s", ent_filter, cap)
        want = sorted([(e, v, k, i, val) for (i, e, v, k, val) in rows if k <= cap and (ent_filter is None or e == ent_filter)])
        assert [(r.entity, r.valid_time.tz_convert(None), r.known_time.tz_convert(None), r.id, r.value) for r in got.itertuples()] == want
        # revision counter = rank among the (entity, valid_time) group, oldest first
        for (e, v), g in got.groupby(["entity", "valid_time"]):
            assert g["revision"].tolist() == list(range(len(g)))
        # as_of is exactly the last row of every group of all_revisions (the old behaviour)
        a = st.as_of("s", ent_filter, cap)
        last = got.groupby(["entity", "valid_time"]).tail(1).reset_index(drop=True)
        assert a["value"].tolist() == last["value"].tolist() and a["known_time"].tolist() == last["known_time"].tolist()
    assert st.all_revisions("s", "ZZ", cap).empty and list(st.all_revisions("s", "ZZ", cap).columns) == ["id", "entity", "valid_time", "known_time", "value", "revision"]


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_all_revisions_respects_the_known_cap_to_the_second_and_is_read_only():
    st = BitemporalStore()
    st.append("s", "A", "2020-01-01", "2020-01-01 00:00:00", 1.0)
    st.append("s", "A", "2020-01-01", "2020-01-02 12:00:00", 2.0)
    assert st.all_revisions("s", "A", "2020-01-02 11:59:59")["value"].tolist() == [1.0]
    assert st.all_revisions("s", "A", "2020-01-02 12:00:00")["value"].tolist() == [1.0, 2.0]
    n = st.count()
    st.all_revisions("s", None, "2030-01-01")
    assert st.count() == n
    with pytest.raises(Exception):
        st._db.execute("UPDATE obs SET value=9 WHERE id=1")           # append-only triggers still hold


def test_membership_error_for_valid_time_only_tables_and_passthrough_for_pit():
    from src.ml.realism import Listing, Membership

    table = Membership([Listing("X", "X", D("2019-01-01"), None, "active")], coverage="complete")
    d = pd.DatetimeIndex(["2020-06-01"])
    for kw in ({"as_known": "decision"}, {"known_at": "2020-01-01"}):
        with pytest.raises(mb.MembershipError):
            mb.eligibility(d, ["X"], table, **kw)
    el0, info0 = mb.eligibility(d, ["X"], None, as_known="decision")          # NOTE (observation): no table at all ignores as_known but is labelled hindsight, so it is not silent
    assert info0["hindsight"] is True and info0["basis"] == "current_constituents"
    assert mb.eligibility(d, ["X"], table)[0].iat[0, 0]
    u = make([("X", "add", D("2020-01-01"), D("2020-01-01")), ("X", "remove", D("2020-01-01"), D("2021-01-01"))])
    el, info = mb.eligibility(d, ["X"], u, as_known="decision")
    assert bool(el.iat[0, 0]) and info["as_known"] == "decision"
    el, info = mb.eligibility(d, ["X"], u, known_at="2020-06-01")
    assert bool(el.iat[0, 0])
    with pytest.raises(UniverseHistoryError):
        u.eligible(d, ["X"], as_known="bogus")


def test_run_study_forwards_known_at_and_as_known(monkeypatch):
    from src.universelab import study

    seen = {}

    def fake(dates, tickers, membership, **kw):
        seen.update(kw)
        raise RuntimeError("stop")
    monkeypatch.setattr(study.mb, "eligibility", fake)
    px = pd.DataFrame(1.0 + np.arange(30)[:, None] * 0.01 * np.ones((1, 3)), index=pd.bdate_range("2020-01-01", periods=30), columns=list("ABC"))
    with pytest.raises(RuntimeError):
        study.run_study(px, [], ["equal"], [5], membership=object(), known_at="2020-02-01", as_known="decision", strict_membership=True)
    assert seen == {"strict": True, "known_at": "2020-02-01", "as_known": "decision"}


def test_run_study_end_to_end_decision_membership_changes_the_eligible_set():
    """A real run (small): the decision-time reading excludes a name the final reading includes only through a later correction; the report states which reading was used."""
    from src.universelab import study

    idx = pd.bdate_range("2019-01-01", periods=900)
    rng = np.random.default_rng(1)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .01, (900, 6)), axis=0)), index=idx, columns=list("ABCDEF"))
    u = PitUniverse("e2e")
    u.declare_coverage("2000-01-01", "complete")
    for s_ in "ABCDE":
        u.record(s_, "add", "2018-01-01")
    u.record("F", "remove", "2018-01-01", "2018-01-01")
    u.record("F", "add", "2018-01-01", "2020-09-01")                      # a late correction: F was a member all along (known 2020-09-01)
    d = px.pct_change().iloc[1:].index
    dec = mb.eligibility(d, list("ABCDEF"), u, as_known="decision")[0]
    fin = mb.eligibility(d, list("ABCDEF"), u, as_known="final")[0]
    assert not dec.loc[:"2020-08-28", "F"].any() and dec.loc["2020-09-02":, "F"].all()
    assert fin["F"].all()
    kw = dict(folds=2, min_train_days=200, embargo=2, step=21, bootstrap=20)
    r_dec = study.run_study(px, [{"kind": "all"}], ["equal_weight"], [60], membership=u, as_known="decision", **kw)
    r_fin = study.run_study(px, [{"kind": "all"}], ["equal_weight"], [60], membership=u, as_known="final", **kw)
    assert r_dec["eligibility"]["as_known"] == "decision" and r_fin["eligibility"]["as_known"] == "final"
    assert r_dec["eligibility"]["hindsight"] is False
    assert r_dec["oos"] != r_fin["oos"]                                    # the reading is not cosmetic: the realised OOS series differs
