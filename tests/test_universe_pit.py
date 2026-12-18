"""Historical universe membership (S5.1.07): bitemporal effective/known dates, completeness per period, no survivorship, no future constituents, strict refusal, and the integration with the universe study and the ML
simulation's ``Membership``."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research import integrity as it
from src.research import universe_pit as up
from src.universelab import membership as mb, study


def fixture(coverage="complete"):
    u = up.PitUniverse("fx")
    if coverage:
        u.declare_coverage("2019-01-01", coverage)
    for s in ("AAA", "BBB", "CCC"):
        u.record(s, "add", "2019-01-01")
    u.record("BBB", "remove", "2020-06-30", "2020-07-01")                       # dropped from the index; recorded the next day
    u.record("CCC", "delist", "2021-03-01")
    u.record("DDD", "add", "2020-09-01", "2020-09-03")                           # a future constituent: joins in September 2020
    return u


def test_a_removed_asset_is_visible_before_its_removal_and_invisible_after():
    u = fixture()
    d = pd.DatetimeIndex(["2020-06-15", "2020-06-30", "2020-07-01", "2020-12-01"])
    el, rep = u.eligible(d, ["AAA", "BBB", "CCC", "DDD"])
    assert el["BBB"].tolist() == [True, False, False, False]                  # effective on 30 June (valid time): out from that date
    assert el["DDD"].tolist() == [False, False, False, True] and el["CCC"].all() and el["AAA"].all()
    assert rep["complete_for_all_dates"] and not rep["hindsight_risk"]


def test_a_future_constituent_does_not_leak_into_earlier_dates():
    u = fixture()
    el, _ = u.eligible(pd.DatetimeIndex(["2020-08-31", "2020-09-01", "2020-09-02", "2020-09-03"]), ["DDD"])
    assert el["DDD"].tolist() == [False, True, True, True]                       # effective 1 Sept
    dec, _ = u.eligible(pd.DatetimeIndex(["2020-08-31", "2020-09-01", "2020-09-02", "2020-09-03"]), ["DDD"], as_known="decision")
    assert dec["DDD"].tolist() == [False, False, False, True]                    # a researcher on 1 Sept did not yet know: recorded on 3 Sept


def test_research_conducted_before_a_removal_was_recorded_cannot_see_it():
    u = fixture()
    on = pd.DatetimeIndex(["2020-08-01"])
    assert u.eligible(on, ["BBB"], known_at="2020-06-20")[0]["BBB"].tolist() == [True]       # knowledge as of 20 June: the removal (known 1 July) is invisible
    assert u.eligible(on, ["BBB"], known_at="2020-07-01")[0]["BBB"].tolist() == [False]
    assert u.eligible(on, ["BBB"])[0]["BBB"].tolist() == [False]


def test_rewriting_the_future_does_not_change_what_earlier_research_saw():
    a, b = fixture(), fixture()
    b.record("AAA", "remove", "2022-01-03")
    b.record("EEE", "add", "2022-02-01")
    d = pd.date_range("2019-06-03", "2021-12-31", freq="W-MON")
    ea, _ = a.eligible(d, ["AAA", "BBB", "CCC", "DDD"], known_at="2021-12-31")
    eb, _ = b.eligible(d, ["AAA", "BBB", "CCC", "DDD"], known_at="2021-12-31")
    assert ea.equals(eb)                                                         # events effective after the queried dates cannot alter them
    ea2, _ = a.eligible(d, ["AAA", "BBB", "CCC", "DDD"], as_known="decision")
    eb2, _ = b.eligible(d, ["AAA", "BBB", "CCC", "DDD"], as_known="decision")
    assert ea2.equals(eb2)


def test_a_correction_is_a_new_row_and_the_original_stays_visible_to_earlier_knowledge():
    u = fixture()
    n = u.n_events()
    u.record("BBB", "add", "2020-06-30", "2020-09-15", note="correction: the removal was an error")           # same effective date, later knowledge
    assert u.n_events() == n + 1
    on = pd.DatetimeIndex(["2020-08-01"])
    assert u.eligible(on, ["BBB"], known_at="2020-08-30")[0]["BBB"].tolist() == [False]
    assert u.eligible(on, ["BBB"], known_at="2020-10-01")[0]["BBB"].tolist() == [True]
    with pytest.raises(Exception, match="append-only"):
        u.store._db.execute("UPDATE obs SET value=1")


def test_coverage_is_classified_per_period_and_strict_research_is_refused():
    u = up.PitUniverse("cov")
    for s in ("A", "B"):
        u.record(s, "add", "2015-01-01")
    d = pd.DatetimeIndex(["2016-01-04", "2018-01-02", "2020-01-02"])
    assert u.coverage_on(d).tolist() == ["unavailable"] * 3                      # never inferred
    u.declare_coverage("2015-01-01", "incomplete", note="survivor-only table")
    u.declare_coverage("2018-01-01", "complete")
    assert u.coverage_on(d).tolist() == ["incomplete", "complete", "complete"]
    el, rep = u.eligible(d, ["A", "B"])
    assert rep["hindsight_risk"] and rep["first_uncovered_date"] == "2016-01-04" and rep["limitation"] and rep["coverage"] == {"incomplete": 1, "complete": 2}
    with pytest.raises(up.UniverseHistoryError, match="'incomplete' on 2016-01-04"):
        u.eligible(d, ["A", "B"], strict=True)
    ok, rep2 = u.eligible(d[1:], ["A", "B"], strict=True)
    assert rep2["complete_for_all_dates"] and ok.all().all()
    assert u.coverage_on(d, known_at="2017-12-31").tolist() == ["incomplete", "incomplete", "incomplete"]       # the complete declaration was recorded later
    assert u.coverage_on(["2018-01-02"], as_known="decision").tolist() == ["complete"]


def test_there_is_no_way_to_build_history_from_todays_constituents():
    u = up.PitUniverse("empty")
    el, rep = u.eligible(pd.DatetimeIndex(["2020-01-02"]), ["AAPL"])
    assert not el.iloc[0, 0] and rep["unrecorded"] == ["AAPL"] and rep["hindsight_risk"] and rep["coverage"] == {"unavailable": 1}
    with pytest.raises(up.UniverseHistoryError):
        u.eligible(pd.DatetimeIndex(["2020-01-02"]), ["AAPL"], strict=True)
    with pytest.raises(up.UniverseHistoryError):
        u.to_membership()
    assert not [m for m in dir(up.PitUniverse) if "current" in m.lower() or "today" in m.lower()]


def test_snapshots_imply_removals_only_when_complete_lists_are_asserted():
    u = up.PitUniverse("snap")
    r1 = u.record_snapshot(["A", "B", "C"], "2020-01-02")
    assert r1 == {"added": ["A", "B", "C"], "removed": []}
    r2 = u.record_snapshot(["A", "C", "D"], "2020-04-01")
    assert r2 == {"added": ["D"], "removed": ["B"]}
    el, _ = u.eligible(pd.DatetimeIndex(["2020-03-01", "2020-05-01"]), ["A", "B", "C", "D"])
    assert el.loc["2020-03-01"].tolist() == [True, True, True, False] and el.loc["2020-05-01"].tolist() == [True, False, True, True]
    with pytest.raises(up.UniverseHistoryError):
        u.record_snapshot([], "2020-06-01")


def test_input_validation():
    u = up.PitUniverse("v")
    for args in (("A", "explode", "2020-01-01"), ("", "add", "2020-01-01"), ("__coverage__", "add", "2020-01-01"), ("A", "add", "2020-02-01", "2020-01-01")):
        with pytest.raises(up.UniverseHistoryError):
            u.record(*args)
    with pytest.raises(up.UniverseHistoryError):
        u.declare_coverage("2020-01-01", "perfect")
    with pytest.raises(up.UniverseHistoryError):
        u.eligible([], ["A"])
    with pytest.raises(up.UniverseHistoryError):
        u.eligible(["2020-01-01"], ["A"], as_known="x")
    with pytest.raises(up.UniverseHistoryError):
        up.PitUniverse(" ")


def test_delisting_date_feeds_the_delisting_policy():
    from src.research.datalayer import apply_delisting

    u = fixture()
    dd = u.delisted_on("CCC")
    assert dd == pd.Timestamp("2021-03-01") and u.delisted_on("AAA") is None and u.delisted_on("CCC", known_at="2021-01-01") is None
    r = pd.Series(0.001, index=pd.bdate_range("2021-02-22", "2021-03-05"))
    out = apply_delisting(r, dd, "performance_loss")
    assert out["terminal_return"] == pytest.approx(-0.30)


def test_the_membership_bridge_gives_the_ml_simulation_the_same_answer_and_the_right_coverage():
    u = fixture()
    m = u.to_membership()
    d = pd.DatetimeIndex(["2020-06-15", "2020-08-01", "2021-04-01"])
    ref, _ = u.eligible(d, ["AAA", "BBB", "CCC", "DDD"])
    got = m.eligible_tickers(d, ["AAA", "BBB", "CCC", "DDD"])
    assert (got.to_numpy() == ref.to_numpy()).all() and m.coverage == "complete"
    assert fixture("incomplete").to_membership().coverage == "partial" and fixture(None).to_membership().coverage == "none"


def test_the_universe_study_workflow_routes_through_the_bitemporal_universe_with_a_strict_mode():
    rng = np.random.default_rng(3)
    n, k = 900, 8
    idx = pd.bdate_range("2016-01-04", periods=n)
    names = [f"S{i}" for i in range(k)]
    R = pd.DataFrame(0.004 * rng.normal(0, 1, (n, 1)) + 0.01 * rng.normal(0, 1, (n, k)), idx, names)
    px = (1 + R).cumprod() * 50
    u = up.PitUniverse("study")
    for s in names:
        u.record(s, "add", "2016-01-01")
    u.record("S7", "delist", idx[500])
    elig, info = mb.eligibility(R.index, names, u)
    assert info["basis"] == "point_in_time_bitemporal" and info["hindsight"] is True and info["coverage"] == "partial" and not elig["S7"].iloc[600] and elig["S7"].iloc[100]
    with pytest.raises(mb.MembershipError, match="unavailable"):
        mb.eligibility(R.index, names, u, strict=True)
    with pytest.raises(mb.MembershipError, match="strict membership"):
        mb.eligibility(R.index, names, None, strict=True)
    u.declare_coverage("2016-01-01", "complete")
    elig2, info2 = mb.eligibility(R.index, names, u, strict=True)
    assert info2["hindsight"] is False and info2["coverage"] == "complete" and elig2.equals(elig)
    # the study itself: strict refuses without a history, and runs (and labels eligibility) with a complete one
    kw = dict(folds=2, min_train_days=300, bootstrap=20)
    with pytest.raises(mb.MembershipError):
        study.run_study(px, [{"kind": "all"}], ["equal_weight"], [126], strict_membership=True, **kw)
    s = study.run_study(px, [{"kind": "all"}], ["equal_weight"], [126], membership=u, strict_membership=True, **kw)
    assert s["eligibility"]["basis"] == "point_in_time_bitemporal" and s["eligibility"]["coverage"] == "complete"
    s0 = study.run_study(px, [{"kind": "all"}], ["equal_weight"], [126], **kw)
    assert s0["eligibility"]["hindsight"] is True                                                           # the default keeps the earlier behaviour: flagged, not refused


def test_survivorship_check_uses_the_recorded_history():
    u = fixture()
    idx = pd.bdate_range("2019-01-01", "2021-06-30")
    panel = pd.DataFrame({s: np.linspace(100, 120, len(idx)) for s in ("AAA", "BBB", "CCC", "DDD")}, index=idx)
    assert not it.survivorship(panel.drop(columns=["BBB", "CCC"]), u)["passed"]                              # the removed and delisted names were dropped from the panel
    assert it.survivorship(panel, u)["passed"]
