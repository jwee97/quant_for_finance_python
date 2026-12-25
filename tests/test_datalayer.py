"""Tests of the research data layer (src/research/datalayer.py): bitemporal storage, immutability, point-in-time adjustment identities, delisting, alignment, quality."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.research import datalayer as dl
from src.research.contracts import DataSnapshot


# ----------------------------------------------------------------------------------------------- bitemporal
def make_store():
    s = dl.BitemporalStore()
    s.append("gdp", "US", "2020-03-31", "2020-04-30", 100.0, "advance")
    s.append("gdp", "US", "2020-03-31", "2020-05-30", 102.0, "second")
    s.append("gdp", "US", "2020-03-31", "2020-06-25", 104.0, "third")
    s.append("gdp", "US", "2020-06-30", "2020-07-30", 90.0, "advance")
    return s


def test_as_of_returns_value_known_then_not_the_final_one():
    s = make_store()
    a = s.as_of("gdp", "US", "2020-05-01")
    assert list(a["value"]) == [100.0]                                    # the advance estimate, not today's 104
    b = s.as_of("gdp", "US", "2020-06-01").set_index("valid_time")["value"]
    assert b.iloc[0] == 102.0
    c = s.as_of("gdp", "US", "2021-01-01")
    assert list(c["value"]) == [104.0, 90.0] and list(c["revision"]) == [2, 0]


def test_nothing_known_before_first_release():
    assert s_empty(make_store().as_of("gdp", "US", "2020-04-29 23:59"))


def s_empty(df):
    return len(df) == 0


def test_value_cannot_be_known_before_its_period():
    s = dl.BitemporalStore()
    with pytest.raises(dl.DataLayerError):
        s.append("x", "A", "2020-02-01", "2020-01-31", 1.0)


def test_non_finite_refused():
    with pytest.raises(dl.DataLayerError):
        dl.BitemporalStore().append("x", "A", "2020-01-01", "2020-01-02", float("nan"))


def test_append_only_triggers_refuse_update_and_delete():
    s = make_store()
    with pytest.raises(sqlite3.DatabaseError):
        s._db.execute("UPDATE obs SET value=1")
    with pytest.raises(sqlite3.DatabaseError):
        s._db.execute("DELETE FROM obs")
    assert s.count() == 4


def test_snapshot_hash_is_stable_under_later_revisions_and_changes_with_revision_visible():
    s = make_store()
    a = s.snapshot("gdp", "2020-06-01")
    s.append("gdp", "US", "2020-03-31", "2020-09-01", 99.0, "benchmark revision")
    b = s.snapshot("gdp", "2020-06-01")
    assert a["sha256"] == b["sha256"] and a["rows"] == b["rows"]            # the past is immutable
    c = s.snapshot("gdp", "2020-10-01")
    assert c["sha256"] != a["sha256"]


def test_history_and_revisions():
    s = make_store()
    h = s.history("gdp", "US", "2020-03-31")
    assert list(h["value"]) == [100.0, 102.0, 104.0] and h["known_time"].is_monotonic_increasing
    r = s.revisions("gdp", "2020-05-01", "2020-12-31")
    assert sorted(r["value"]) == [102.0, 104.0]


def test_same_known_time_later_insert_wins():
    s = dl.BitemporalStore()
    s.append("x", "A", "2020-01-01", "2020-01-05", 1.0)
    s.append("x", "A", "2020-01-01", "2020-01-05", 2.0)
    assert s.as_of("x", "A", "2020-01-06")["value"].iloc[0] == 2.0


def test_persistent_store_roundtrip(tmp_path):
    p = tmp_path / "b.sqlite"
    s = dl.BitemporalStore(p)
    s.append("x", "A", "2020-01-01", "2020-01-02", 3.0)
    del s
    assert dl.BitemporalStore(p).as_of("x", "A", "2020-02-01")["value"].iloc[0] == 3.0


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_feature_store_reads_only_what_was_known():
    f = dl.FeatureStore()
    f.put("mom", "v1", "AAA", "2020-01-10", "2020-01-10 21:00", 0.5)
    f.put("mom", "v1", "AAA", "2020-01-10", "2020-01-13", 0.4)         # late correction
    m, known = f.matrix({"mom": "v1"}, "2020-01-11", ["AAA", "BBB"])
    assert m.loc["AAA", "mom"] == 0.5 and np.isnan(m.loc["BBB", "mom"])
    m2, _ = f.matrix({"mom": "v1"}, "2020-01-14", ["AAA"])
    assert m2.loc["AAA", "mom"] == 0.4
    # a different version is a different feature
    assert f.matrix({"mom": "v2"}, "2020-01-14")[0].empty


# ----------------------------------------------------------------------------------------------- versions
# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_versions_are_content_addressed_immutable_and_verifiable(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2020-01-01", periods=3))
    m1 = v.commit("px", df, known_at="2020-01-05")
    assert v.commit("px", df, known_at="2020-01-05")["version"] == m1["version"]   # idempotent
    m2 = v.commit("px", df.assign(a=[1.0, 2.0, 4.0]), parent=m1["version"])
    assert m2["version"] != m1["version"] and v.verify("px", m1["version"])["ok"]
    assert [x["version"] for x in v.lineage("px", m2["version"])] == [m2["version"], m1["version"]]
    pd.testing.assert_frame_equal(v.load("px", m1["version"]), df, check_freq=False)
    assert len(v.versions("px")) == 2


def test_tampering_is_detected(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    df = pd.DataFrame({"a": [1.0, 2.0]})
    m = v.commit("px", df)
    p = tmp_path / "px" / m["version"] / "data.parquet"
    p.chmod(0o644)
    pd.DataFrame({"a": [1.0, 99.0]}).to_parquet(p)
    out = v.verify("px", m["version"])
    assert not out["ok"] and out["problems"]
    with pytest.raises(dl.DataLayerError):
        v.load("px", m["version"])


def test_unknown_parent_and_bad_name_refused(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    with pytest.raises(dl.DataLayerError):
        v.commit("px", pd.DataFrame({"a": [1.0]}), parent="deadbeef")
    with pytest.raises(dl.DataLayerError):
        v.commit("../x", pd.DataFrame({"a": [1.0]}))


def test_experiment_manifest_equal_inputs_equal_id(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    m = v.commit("px", pd.DataFrame({"a": [1.0, 2.0]}), known_at="2020-01-02")
    a = dl.experiment_manifest({"prices": ("px", m["version"])}, v, code_hash="c", seed=1, params={"k": 2})
    b = dl.experiment_manifest({"prices": ("px", m["version"])}, v, code_hash="c", seed=1, params={"k": 2})
    c = dl.experiment_manifest({"prices": ("px", m["version"])}, v, code_hash="c", seed=2, params={"k": 2})
    assert a["manifest_id"] == b["manifest_id"] != c["manifest_id"]


def test_snapshot_contract_view_and_lookahead_refusal(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    m = v.commit("px", pd.DataFrame({"a": [1.0, 2.0]}), known_at="2020-01-02")
    s = dl.snapshot_contract("px", m["version"], v, "2020-01-03", ["AAA"], ["a"])
    assert isinstance(s, DataSnapshot) and s.provenance.content_hash == m["content"]["sha256"]
    with pytest.raises(ValueError):
        dl.snapshot_contract("px", m["version"], v, "2020-01-01", ["AAA"], ["a"])        # decision before the data was available


# ----------------------------------------------------------------------------------------------- corporate actions
def prices():
    idx = pd.bdate_range("2020-01-01", periods=10)
    return pd.Series([100.0, 101, 102, 51.5, 52, 53, 52.5, 54, 55, 56], index=idx)


ACT = pd.DataFrame({"ex_date": ["2020-01-06", "2020-01-10"], "kind": ["split", "dividend"], "value": [2.0, 0.5]})


def test_adjusted_return_equals_total_return_across_actions():
    c = prices()
    out = dl.adjust_prices(c, ACT)
    split_day = pd.Timestamp("2020-01-06")
    prev = c.index[c.index.get_loc(split_day) - 1]
    assert out.loc[split_day, "total_return"] == pytest.approx(2.0 * c[split_day] / c[prev] - 1, rel=1e-12)
    dd = pd.Timestamp("2020-01-10")
    prev = c.index[c.index.get_loc(dd) - 1]
    assert out.loc[dd, "total_return"] == pytest.approx((c[dd] + 0.5) / c[prev] - 1, rel=1e-12)
    # unaffected days: plain returns
    other = pd.Timestamp("2020-01-08")
    assert out.loc[other, "total_return"] == pytest.approx(c[other] / c[c.index[c.index.get_loc(other) - 1]] - 1)
    assert out["adjusted"].iloc[-1] == c.iloc[-1]                                      # last price is on the actual scale


def test_adjustment_is_point_in_time():
    c = prices()
    early = dl.adjust_prices(c, ACT, known_at="2020-01-08")
    assert early["adjusted"].iloc[-1] == c.loc["2020-01-08"]                          # the dividend of 2020-01-10 did not exist yet
    full = dl.adjust_prices(c, ACT)
    assert early["adjusted"].iloc[0] != full["adjusted"].iloc[0]                       # today's history differs from the history of that day
    late = ACT.assign(recorded_at=["2020-01-20", "2020-01-20"])
    unseen = dl.adjust_prices(c, late, known_at="2020-01-10")
    assert (unseen["factor"] == 1.0).all()                                             # recorded after known_at: unseen


def test_actions_validation():
    c = prices()
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(c, pd.DataFrame({"ex_date": ["2020-01-06"], "kind": ["merger"], "value": [1.0]}))
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(c, pd.DataFrame({"ex_date": ["2020-01-06"], "kind": ["split"], "value": [0.0]}))
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(c.where(c.index != c.index[3]), None)                          # a missing price
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(c, pd.DataFrame({"ex_date": [c.index[0]], "kind": ["split"], "value": [2.0]}))


# ----------------------------------------------------------------------------------------------- delisting
def test_delisting_policies_are_explicit():
    r = pd.Series([0.01, -0.02, 0.0], index=pd.bdate_range("2020-01-01", periods=3))
    with pytest.raises(dl.DataLayerError):
        dl.apply_delisting(r, "2020-01-03", "supplied")
    a = dl.apply_delisting(r, "2020-01-03", "supplied", -0.5)
    assert a["returns"].iloc[-1] == pytest.approx(-0.5) and "supplied" in a["assumption"]
    b = dl.apply_delisting(r, "2020-01-06", "performance_loss")
    assert len(b["returns"]) == 4 and b["returns"].iloc[-1] == -0.30 and "ASSUMPTION" in b["assumption"]
    c = dl.apply_delisting(r, "2020-01-02", "zero_optimistic")
    assert len(c["returns"]) == 2 and "OPTIMISTIC" in c["assumption"]
    with pytest.raises(dl.DataLayerError):
        dl.apply_delisting(r, "2020-01-03", "ignore")
    with pytest.raises(dl.DataLayerError):
        dl.apply_delisting(r, "2020-01-03", "supplied", -1.5)


def test_delisting_return_compounds_with_the_day_return():
    r = pd.Series([0.10], index=pd.DatetimeIndex(["2020-01-02"]))
    out = dl.apply_delisting(r, "2020-01-02", "supplied", -0.5)
    assert out["returns"].iloc[0] == pytest.approx(1.1 * 0.5 - 1)


# ----------------------------------------------------------------------------------------------- alignment and quality
def test_align_asof_uses_availability_not_calendar_day():
    us = pd.DataFrame({"available_at": ["2020-01-02 21:00", "2020-01-03 21:00"], "value": [1.0, 2.0]})
    jp = pd.DataFrame({"available_at": ["2020-01-03 06:00", "2020-01-04 06:00"], "value": [10.0, 20.0]})
    out = dl.align_asof({"us": us, "jp": jp}, ["2020-01-03 08:00", "2020-01-03 22:00"])
    assert out["us"].tolist() == [1.0, 2.0] and out["jp"].tolist() == [10.0, 10.0]
    assert out["us_age_hours"].iloc[0] == pytest.approx(11.0)
    stale = dl.align_asof({"us": us}, ["2020-01-10"], max_age=pd.Timedelta(days=2))
    assert np.isnan(stale["us"].iloc[0])


def test_quality_score_penalises_defects():
    idx = pd.bdate_range("2020-01-01", periods=120)
    rng = np.random.default_rng(0)
    good = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 120)))}, index=idx)
    g = dl.quality_score(good, "good")
    gap = good.drop(good.index[30:50])
    b = dl.quality_score(gap, "gap")
    assert g.score > b.score and 0 <= b.score <= 100
    assert dl.quality_score(good.iloc[0:0], "empty").score == 0
    assert "heuristic" in g.as_dict()["definition"]
