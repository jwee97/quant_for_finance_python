"""Section 5 round 14 (independent verifier): end-to-end tests of the literal acceptance criteria of S05.1.03 (observation timestamps and availability timestamps), S05.1.05 (data provenance and lineage)
and S05.1.07 (historical universe membership). Synthetic data only, no network. Written fresh; nothing is copied from the fixer's suites."""
from __future__ import annotations

import json
from pathlib import Path
import os
import stat

import numpy as np
import pandas as pd
import pytest

from src.research import datalayer as dl
from src.research import pipeline as pl
from src.research import universe_pit as up
from src.research import contracts as C
from src.webapp.api import ApiError
from src.webapp.datacontracts_api import DataContractsApi

API = DataContractsApi()


# ======================================================================================================================== S05.1.03
def _store():
    s = dl.BitemporalStore()
    s.append("gdp", "US", "2024-03-31", "2024-04-25", 1.0, source="advance")                  # delayed publication: the quarter ended 03-31, published 04-25
    s.append("gdp", "US", "2024-03-31", "2024-05-30", 1.2, source="second estimate")
    s.append("gdp", "US", "2024-03-31", "2024-06-27", 1.4, source="third estimate")
    s.append("gdp", "US", "2024-06-30", "2024-07-25", 2.0)
    return s


def test_a_value_is_invisible_before_its_publication_and_each_revision_only_from_its_own_known_time():
    s = _store()
    assert s.as_of("gdp", "US", "2024-04-10").empty                                              # the quarter has ended but nothing was published
    assert s.as_of("gdp", "US", "2024-04-25")["value"].tolist() == [1.0]                          # published the day
    assert s.as_of("gdp", "US", "2024-04-24T23:59:59Z").empty
    assert s.as_of("gdp", "US", "2024-06-01")["value"].tolist() == [1.2]
    assert s.as_of("gdp", "US", "2024-08-01").set_index("valid_time")["value"].tolist() == [1.4, 2.0]
    assert s.as_of("gdp", "US", "2024-08-01")["revision"].tolist() == [2, 0]
    h = s.history("gdp", "US", "2024-03-31")
    assert h["value"].tolist() == [1.0, 1.2, 1.4] and h["known_time"].is_monotonic_increasing


def test_a_snapshot_taken_earlier_does_not_change_when_a_revision_arrives_later():
    s = _store()
    before = s.snapshot("gdp", "2024-06-01")
    s.append("gdp", "US", "2024-03-31", "2024-12-01", 9.9, source="annual revision")
    after = s.snapshot("gdp", "2024-06-01")
    assert before["sha256"] == after["sha256"] and before["rows"] == after["rows"] == 1
    assert s.snapshot("gdp", "2025-01-01")["sha256"] != before["sha256"]


def test_known_before_valid_is_refused_and_the_store_is_append_only():
    s = dl.BitemporalStore()
    with pytest.raises(dl.DataLayerError):
        s.append("x", "A", "2024-03-31", "2024-03-30", 1.0)
    s.append("x", "A", "2024-03-31", "2024-03-31", 1.0)
    for sql in ("UPDATE obs SET value=2", "DELETE FROM obs"):
        with pytest.raises(Exception, match="append-only"):
            s._db.execute(sql)                                                                    # noqa: SLF001
    with pytest.raises(dl.DataLayerError):
        s.append("x", "A", "2024-04-30", "2024-04-30", float("nan"))
    with pytest.raises(dl.DataLayerError):
        s.append("x", "A", "2024-04-30", "2024-04-30", float("inf"))


def test_aware_times_are_converted_to_the_same_instant_across_zones_and_dst():
    s = dl.BitemporalStore()
    s.append("x", "A", "2024-03-09T12:00:00-05:00", "2024-03-10T01:30:00-05:00", 1.0)             # the instant 06:30Z, an hour before the US spring-forward
    s.append("x", "A", "2024-03-09T12:00:00-05:00", "2024-03-10T03:30:00-04:00", 2.0)             # 07:30Z: the same wall-clock hour label would be ambiguous, the instants are not
    assert s.as_of("x", "A", "2024-03-10T06:29:59Z").empty
    assert s.as_of("x", "A", "2024-03-10T06:30:00Z")["value"].tolist() == [1.0]
    assert s.as_of("x", "A", "2024-03-10T07:29:59Z")["value"].tolist() == [1.0]
    assert s.as_of("x", "A", "2024-03-10T07:30:00Z")["value"].tolist() == [2.0]
    assert s.as_of("x", "A", "2024-03-10T02:45:00-05:00")["value"].tolist() == [2.0]               # a wall time that does not exist in New York is still a well-defined instant with an explicit offset


@pytest.mark.parametrize("bad", [20240102, 20240102.0, True, "now", "today", float("nan"), pd.NaT, None, "garbage", "2024-13-45"])
def test_numbers_flags_wall_clock_words_and_garbage_are_refused_as_times(bad):
    s = dl.BitemporalStore()
    with pytest.raises((dl.DataLayerError, ValueError, TypeError)):
        s.append("x", "A", bad, "2024-04-30", 1.0)
    with pytest.raises((dl.DataLayerError, ValueError, TypeError)):
        s.as_of("x", "A", bad)


def test_the_strict_research_boundary_refuses_a_tz_naive_and_a_dst_ambiguous_time_while_the_legacy_store_reads_naive_as_utc():
    from src.dataplatform import revisions as drv
    from src.research.temporal_bridge import strict_append
    import tempfile
    store = drv.RevisionStore(tempfile.mkdtemp() + "/raw", "ecb", "euro_fx_reference_rates")
    ok = strict_append(store, "EURUSD", valid_time="2030-01-02T00:00:00Z", known_time="2030-01-03T00:00:00Z", value=1.1, received_at=None)
    assert ok is not None
    for naive in ("2030-01-02 00:00:00", "2030-11-03 01:30:00"):
        with pytest.raises((ValueError, TypeError)):
            strict_append(store, "EURUSD", valid_time=naive, known_time="2030-11-04T00:00:00Z", value=1.1, received_at=None)
    # the legacy store reads a naive string as UTC and says so (documented): the same instant as the explicit Z
    s = dl.BitemporalStore()
    s.append("x", "A", "2024-03-31", "2024-04-01 00:00:00", 1.0)
    assert s.as_of("x", "A", "2024-04-01T00:00:00Z")["value"].tolist() == [1.0]


def test_a_closed_market_decision_uses_the_last_known_bar_and_a_max_age_refuses_a_stale_one():
    fri = pd.Timestamp("2024-03-08 21:00", tz="UTC")                                              # Friday close, known at the close
    s = pd.DataFrame({"available_at": [pd.Timestamp("2024-03-07 21:00", tz="UTC"), fri], "value": [100.0, 101.0]})
    sat = pd.Timestamp("2024-03-09 12:00", tz="UTC")
    mon = pd.Timestamp("2024-03-11 12:00", tz="UTC")
    out = dl.align_asof({"A": s}, [sat, mon])
    assert out["A"].tolist() == [101.0, 101.0]                                                      # the weekend and Monday morning read Friday's bar, never a later one
    stale = dl.align_asof({"A": s}, [sat, mon], max_age=pd.Timedelta("20h"))
    assert stale["A"].iloc[0] == 101.0 and np.isnan(stale["A"].iloc[1])                             # 63 h later it is too old to be used


def test_cross_market_alignment_never_reads_a_series_value_known_after_the_decision():
    tokyo = pd.DataFrame({"available_at": pd.to_datetime(["2024-03-11 06:00", "2024-03-12 06:00"], utc=True), "value": [10.0, 20.0]})
    ny = pd.DataFrame({"available_at": pd.to_datetime(["2024-03-11 20:00", "2024-03-12 20:00"], utc=True), "value": [1.0, 2.0]})
    d = [pd.Timestamp("2024-03-11 20:00", tz="UTC"), pd.Timestamp("2024-03-12 05:00", tz="UTC")]
    out = dl.align_asof({"TKY": tokyo, "NYC": ny}, d)
    assert out["TKY"].tolist() == [10.0, 10.0] and out["NYC"].tolist() == [1.0, 1.0]
    # a value whose known time is AFTER the decision is not used even though its valid time is before
    late = pd.DataFrame({"available_at": pd.to_datetime(["2024-03-11 22:00"], utc=True), "value": [7.0]})
    got = dl.align_asof({"L": late}, [pd.Timestamp("2024-03-11 20:00", tz="UTC")])
    assert got["L"].isna().all()


def test_the_feature_store_matrix_uses_only_what_was_known_at_the_decision_time():
    fs = dl.FeatureStore()
    fs.put("mom", "v1", "A", "2024-03-01", "2024-03-01", 1.0)
    fs.put("mom", "v1", "A", "2024-03-04", "2024-03-06", 2.0)                                    # valid on the 4th, published on the 6th
    m, _ = fs.matrix({"mom": "v1"}, "2024-03-05")
    assert list(m["mom"]) == [1.0] or m["mom"].iloc[0] == 1.0
    m2, _ = fs.matrix({"mom": "v1"}, "2024-03-06")
    assert m2["mom"].iloc[0] == 2.0


def test_a_pipeline_run_flags_a_stage_dated_after_the_decision():
    run = pl.PipelineRun("r", "2024-03-05", mode="batch")
    run.add("data", "d", "2024-03-04", content={"x": 1})
    run.add("features", "f", "2024-03-06", parents=("d",), content={"x": 1})                       # describes the 6th for a decision on the 5th
    assert any("look-ahead" in p for p in run.problems())


@pytest.mark.xfail(strict=True, reason="PIPELINE-RECORDED-BEFORE-AS-OF: PipelineRun.add builds StageRecord under the _BUILT_BY_RUN exemption, so a DATA stage recorded (2024-03-01) three days before the instant it describes (2024-03-04) "
                                       "is accepted and PipelineRun.problems() is empty in batch mode: an availability contradiction (the round-13 swap pin only covers StageRecord built directly)")
def test_a_data_stage_recorded_before_its_own_as_of_is_a_problem():
    r2 = pl.PipelineRun("r2", "2024-03-05", mode="batch")
    r2.add("data", "d", "2024-03-04", content={"x": 1}, recorded_at="2024-03-01")                  # recorded three days BEFORE the moment the data is as of
    assert r2.problems(), "a stage recorded before the instant its data describes is an availability contradiction"


# ======================================================================================================================== S05.1.05
def _versions(tmp_path):
    v = dl.DatasetVersions(tmp_path / "ds")
    f1 = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2024-01-01", periods=3))
    m1 = v.commit("px", f1, known_at="2024-01-05")
    f2 = f1.assign(a=f1["a"] * 2)
    m2 = v.commit("px", f2, parent=m1["version"], known_at="2024-01-06")
    f3 = f2.assign(b=1.0)
    m3 = v.commit("px", f3, parent=m2["version"], known_at="2024-01-07")
    return v, (m1, m2, m3), (f1, f2, f3)


def test_a_mutated_dataset_has_a_different_identity_and_the_same_content_the_same_one(tmp_path):
    v, (m1, m2, m3), (f1, f2, f3) = _versions(tmp_path)
    assert len({m1["version"], m2["version"], m3["version"]}) == 3
    again = v.commit("px", f1, known_at="2024-01-05")
    assert again["version"] == m1["version"]
    tweaked = f1.copy()
    tweaked.iloc[0, 0] = np.nextafter(1.0, 2.0)                                                     # one bit
    assert v.commit("px", tweaked, known_at="2024-01-05")["version"] != m1["version"]
    assert v.commit("px", f1, parent=m1["version"], known_at="2024-01-05")["version"] != m1["version"]    # same bytes, different parent: a different identity


def test_a_tampered_file_manifest_or_ancestor_fails_verification_and_load_refuses(tmp_path):
    v, (m1, m2, m3), _ = _versions(tmp_path)
    assert v.verify("px", m3["version"])["ok"]
    d1 = v.root / "px" / m1["version"]
    os.chmod(d1 / "data.parquet", stat.S_IRUSR | stat.S_IWUSR)
    raw = bytearray((d1 / "data.parquet").read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    (d1 / "data.parquet").write_bytes(bytes(raw))
    assert not v.verify("px", m1["version"])["ok"]
    r = v.verify("px", m3["version"])
    assert not r["ok"] and any("ancestor" in p for p in r["problems"])                               # a child whose grandparent was altered does not verify
    with pytest.raises(dl.DataLayerError):
        v.load("px", m3["version"])


def test_a_resealed_manifest_with_a_different_source_or_known_at_is_caught(tmp_path):
    v, (m1, m2, m3), _ = _versions(tmp_path)
    p = v.root / "px" / m2["version"] / "manifest.json"
    os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    m = json.loads(p.read_text())
    m["source"] = "vendor_x"
    p.write_text(json.dumps(m))                                                                       # the seal is NOT recomputed
    assert not v.verify("px", m2["version"])["ok"]
    m["manifest_sha256"] = v._seal(m)                                                                 # noqa: SLF001  (a lazy attacker recomputes the seal)
    p.write_text(json.dumps(m))
    # DOCUMENTED LIMITATION (asserted so that a change is noticed): the seal is a self-hash, so a consistent rewrite of a manifest (fields changed AND the seal recomputed) verifies; a child commits only to its
    # parent's version id (content + parent), not to the parent's seal, so the descendant verifies too. Detecting this needs an external anchor (the experiment manifest records sha256 + known_at of what was used).
    assert v.verify("px", m2["version"])["ok"] and v.verify("px", m3["version"])["ok"] and v.manifest("px", m2["version"])["source"] == "vendor_x"


def test_the_lineage_walks_from_the_child_to_the_first_ancestor_and_the_experiment_manifest_changes_with_any_input(tmp_path):
    v, (m1, m2, m3), _ = _versions(tmp_path)
    lin = v.lineage("px", m3["version"])
    assert [x["version"] for x in lin] == [m3["version"], m2["version"], m1["version"]] and lin[-1]["parent"] is None
    e1 = dl.experiment_manifest({"px": ("px", m3["version"])}, v, code_hash="c1", seed=1, params={"k": 1})
    assert dl.experiment_manifest({"px": ("px", m3["version"])}, v, code_hash="c1", seed=1, params={"k": 1})["manifest_id"] == e1["manifest_id"]
    for kw in ({"code_hash": "c2"}, {"seed": 2}, {"params": {"k": 2}}):
        args = {"code_hash": "c1", "seed": 1, "params": {"k": 1}} | kw
        assert dl.experiment_manifest({"px": ("px", m3["version"])}, v, **args)["manifest_id"] != e1["manifest_id"]
    assert dl.experiment_manifest({"px": ("px", m2["version"])}, v, code_hash="c1", seed=1, params={"k": 1})["manifest_id"] != e1["manifest_id"]
    snap = dl.snapshot_contract("px", m3["version"], v, "2024-02-01", ["A"], ["a"])
    assert snap.provenance.lineage == (m3["version"], m2["version"], m1["version"]) and snap.provenance.content_hash == m3["content"]["sha256"]
    with pytest.raises(C.ContractError):
        dl.snapshot_contract("px", m3["version"], v, "2024-01-02", ["A"], ["a"])                       # a snapshot dated before the data became available


def test_a_manifest_refuses_a_dataset_that_does_not_verify_and_a_provenance_with_observation_after_availability(tmp_path):
    v, (m1, m2, m3), _ = _versions(tmp_path)
    d3 = v.root / "px" / m3["version"] / "data.parquet"
    os.chmod(d3, stat.S_IRUSR | stat.S_IWUSR)
    d3.write_bytes(d3.read_bytes()[:-8] + b"\x00" * 8)
    with pytest.raises(dl.DataLayerError):
        dl.experiment_manifest({"px": ("px", m3["version"])}, v)
    with pytest.raises(C.ContractError):
        C.Provenance(source="platform", observed_through="2024-03-02", available_through="2024-03-01")


def test_the_pipeline_lineage_runs_from_a_signal_back_to_the_dataset_and_changes_when_the_data_changes():
    def build(content):
        run = pl.PipelineRun("run", "2024-03-05", mode="batch")
        run.add("data", "ds@v1", "2024-03-04", content=content)
        run.add("features", "feat", "2024-03-04", parents=("ds@v1",), content={"f": 1})
        run.add("forecasts", "sig", "2024-03-05", parents=("feat",), content={"A": 0.01})
        return run
    r = build({"sha": "aaa"})
    assert r.lineage("sig") == ["feat", "ds@v1"] and r.problems() == []
    assert build({"sha": "aab"}).digest() != r.digest() and build({"sha": "aaa"}).digest() == r.digest()
    with pytest.raises(pl.PipelineError):
        r.add("evidence", "orphan", "2024-03-05", parents=("missing",))
    with pytest.raises(pl.PipelineError):
        r.add("data", "late", "2024-03-05", parents=("sig",))                                         # a parent must be at an EARLIER stage
    with pytest.raises(AttributeError):
        r.decision_time = pd.Timestamp("2030-01-01")


def test_the_provenance_route_detects_one_changed_cell_and_refuses_ragged_input():
    a = {"index": ["2024-01-01", "2024-01-02"], "columns": {"x": [1.0, 2.0]}}
    b = {"index": ["2024-01-01", "2024-01-02"], "columns": {"x": [1.0, 2.0000001]}}
    r = API.provenance({"a": a, "b": b})
    assert r["identical"] is False and r["differences"][0]["date"] == "2024-01-02"
    assert API.provenance({"a": a, "b": a})["identical"] is True
    for bad in ({"a": {"index": ["2024-01-01"], "columns": {"x": [1.0, 2.0]}}}, {"a": a, "zzz": 1}, {"a": {"index": ["not a date"], "columns": {"x": [1.0]}}}, {"a": {"index": [], "columns": {"x": []}}}):
        with pytest.raises(ApiError):
            API.provenance(bad)


# ======================================================================================================================== S05.1.07
def _u():
    u = up.PitUniverse("t")
    u.declare_coverage("2020-01-01", "complete", "2020-01-01")
    u.record("AAA", "add", "2020-01-01")
    u.record("BBB", "add", "2020-01-01")
    u.record("CCC", "add", "2021-06-01", known="2021-06-01")                       # joins later: a FUTURE constituent for any earlier date
    u.record("BBB", "remove", "2021-01-04", known="2021-01-04")
    u.record("AAA", "delist", "2022-03-01", known="2022-03-01")
    return u


def test_membership_is_effective_dated_no_future_constituent_and_removal_is_not_visible_before_it_happens():
    u = _u()
    d = pd.to_datetime(["2020-06-01", "2021-01-01", "2021-01-04", "2021-06-01", "2022-03-01", "2022-06-01"])
    el, rep = u.eligible(d, ["AAA", "BBB", "CCC"], strict=True)
    assert el["AAA"].tolist() == [True, True, True, True, False, False]
    assert el["BBB"].tolist() == [True, True, False, False, False, False]                          # still a member the day before it is removed, gone from the removal date
    assert el["CCC"].tolist() == [False, False, False, True, True, True]                           # not a member before it joined, whatever the present-day list says
    assert rep["complete_for_all_dates"] and not rep["hindsight_risk"]
    assert u.delisted_on("AAA") == pd.Timestamp("2022-03-01") and u.delisted_on("BBB") is None


def test_a_removal_recorded_late_is_invisible_to_the_decision_reading_of_the_days_before_it_was_known():
    u = _u()
    u.record("DDD", "add", "2020-01-01")
    u.record("DDD", "remove", "2020-03-02", known="2020-09-01")                                    # removed in March, recorded in September
    d = pd.to_datetime(["2020-04-01", "2020-10-01"])
    fin, _ = u.eligible(d, ["DDD"], as_known="final")
    dec, _ = u.eligible(d, ["DDD"], as_known="decision")
    assert fin["DDD"].tolist() == [False, False]                                                    # with hindsight it left in March
    assert dec["DDD"].tolist() == [True, False]                                                     # the researcher of April did not know yet
    early, _ = u.eligible(d, ["DDD"], known_at="2020-06-01")
    assert early["DDD"].tolist() == [True, True]                                                    # knowledge capped before September: the removal does not exist


def test_an_incomplete_or_undeclared_history_is_classified_flagged_or_refused_never_inferred():
    u = up.PitUniverse("inc")
    u.record("AAA", "add", "2020-01-01")
    d = pd.to_datetime(["2020-02-03"])
    el, rep = u.eligible(d, ["AAA", "ZZZ"])
    assert rep["hindsight_risk"] and rep["coverage"] == {"unavailable": 1} and rep["unrecorded"] == ["ZZZ"] and not el["ZZZ"].iloc[0]
    with pytest.raises(up.UniverseHistoryError):
        u.eligible(d, ["AAA"], strict=True)
    u.declare_coverage("2020-01-01", "incomplete")
    _, rep2 = u.eligible(d, ["AAA"])
    assert rep2["coverage"] == {"incomplete": 1} and rep2["hindsight_risk"]
    with pytest.raises(up.UniverseHistoryError):
        u.eligible(d, ["AAA"], strict=True)
    u.declare_coverage("2020-01-01", "complete", known="2020-12-31")                              # declared complete, but only known at the end of 2020
    assert u.eligible(d, ["AAA"], as_known="decision")[1]["coverage"] == {"incomplete": 1}           # the researcher of Feb 2020 had only the 'incomplete' declaration: the later 'complete' one (known 2020-12-31) is not read back into February
    assert u.eligible(d, ["AAA"], as_known="final")[1]["coverage"] == {"complete": 1}
    empty = up.PitUniverse("empty")
    with pytest.raises(up.UniverseHistoryError):
        empty.to_membership()
    assert empty.eligible(d, ["AAA"])[1]["coverage"] == {"unavailable": 1}                          # an empty universe is 'unavailable', not 'everything'


def test_a_snapshot_implies_removals_only_for_names_that_were_members_and_never_creates_history_from_today():
    u = up.PitUniverse("snap")
    u.declare_coverage("2020-01-01", "complete")
    r1 = u.record_snapshot(["AAA", "BBB"], "2020-01-01")
    r2 = u.record_snapshot(["AAA", "CCC"], "2021-01-01")
    assert r1 == {"added": ["AAA", "BBB"], "removed": []} and r2 == {"added": ["CCC"], "removed": ["BBB"]}
    el, _ = u.eligible(pd.to_datetime(["2020-06-01", "2021-06-01"]), ["AAA", "BBB", "CCC"], strict=True)
    assert el.to_dict("list") == {"AAA": [True, True], "BBB": [True, False], "CCC": [False, True]}
    with pytest.raises(up.UniverseHistoryError):
        u.record_snapshot([], "2022-01-01")
    assert not hasattr(up.PitUniverse, "from_constituents") and not hasattr(up.PitUniverse, "from_today")


def test_the_universe_bridges_to_the_existing_membership_classes_with_the_delisting_status():
    u = _u()
    m = u.to_membership()
    assert m.coverage == "complete"
    from src.universelab import membership as um
    el, info = um.eligibility(pd.to_datetime(["2020-06-01", "2021-06-01", "2022-06-01"]), ["AAA", "BBB", "CCC"], u, strict=True)
    assert info["basis"] == "point_in_time_bitemporal" and not info["hindsight"] and el["AAA"].tolist() == [True, True, False]
    assert [(l.ticker, l.status) for l in m.listings if l.ticker == "AAA"] == [("AAA", "delisted")]
    with pytest.raises(um.MembershipError):
        um.eligibility(pd.to_datetime(["2020-06-01"]), ["AAA"], None, strict=True)                    # no table: today's names would be the universe: refused


@pytest.mark.parametrize("patch", [
    {"events": [{"security": "A", "kind": "add", "effective": "2030-13-01"}]}, {"events": [{"security": "A", "kind": "add", "effective": 20300101}]}, {"events": [{"security": "A", "kind": "add", "effective": True}]},
    {"events": [{"security": "A", "kind": "teleport", "effective": "2030-01-01"}]}, {"events": [{"security": "A", "kind": "add", "effective": "2030-02-01", "known": "2030-01-01"}]},
    {"events": [{"security": "A", "kind": "add", "effective": "2030-01-01", "extra": 1}]}, {"events": []}, {"bogus": 1}, {"name": ""},
    {"query": {"dates": ["2030-01-02"] * 401, "securities": ["A"]}}, {"query": {"dates": ["2030-01-02"], "securities": ["A"] * 61}}, {"query": {"dates": ["2030-01-02"], "securities": ["A"], "strict": "yes"}},
    {"query": {"dates": ["2030-01-02"], "securities": ["A"], "known_at": "9999-12-31"}}, {"query": {"dates": ["10000-01-01"], "securities": ["A"]}}, {"query": {"dates": ["0001-01-01"], "securities": ["A"]}},
])
def test_the_universe_route_refuses_garbage_with_a_400_never_a_500(patch):
    base = {"name": "u", "events": [{"security": "A", "kind": "add", "effective": "2030-01-01"}], "coverage": [{"effective": "2030-01-01", "status": "complete"}], "query": {"dates": ["2030-01-02"], "securities": ["A"]}}
    with pytest.raises(ApiError):
        API.universe({**base, **patch})


def test_the_universe_route_matches_the_library_on_a_valid_request_and_refuses_strict_without_coverage():
    body = {"name": "u", "events": [{"security": "A", "kind": "add", "effective": "2030-01-01"}, {"security": "A", "kind": "remove", "effective": "2030-03-01"}],
            "coverage": [{"effective": "2030-01-01", "status": "complete"}], "query": {"dates": ["2030-02-01", "2030-03-01"], "securities": ["A"], "strict": True}}
    r = API.universe(body)
    got = {row["date"]: row["A"] for row in r["rows"]} if "rows" in r else {row["date"]: row["A"] for row in r["data"]["rows"]}
    assert got == {"2030-02-01": True, "2030-03-01": False}
    no_cov = {**body, "coverage": []}
    with pytest.raises(ApiError):
        API.universe(no_cov)


# ======================================================================================================================== positive controls: differential against 7824925
def test_seventy_four_legitimate_and_default_argument_calls_give_the_results_they_gave_at_ed7136e():
    """tests/verify_r14_controls_baseline_ed7136e.json was produced by tests/verify_r14_controls.py on a checkout of ed7136e (before the round-13 fix); none of the calls is from the fixer's battery. 5 of the 74 are DEFAULT-ARGUMENT calls with the automatic block-length rule (bootstrap_ci moving/circular on white noise): at e5a8e3e (before commit 3fb210f) these two raise 'must be a whole number', so this battery detects the regression the lead found."""
    from tests import verify_r14_controls as vc
    base = json.loads((Path(__file__).with_name("verify_r14_controls_baseline_ed7136e.json")).read_text())
    now = vc.run()
    assert len(base) >= 74 and set(base) == set(now)
    assert not [k for k, v in now.items() if str(v).startswith("ERR")], "a legitimate call is refused now"
    assert {k: (base[k], now[k]) for k in base if base[k] != now[k]} == {}
