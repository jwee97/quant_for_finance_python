"""Fix round for the verifier's pins on temporal v2 / latency / identity v2 / tier inheritance (new tests only; the verifier's files are unchanged except the flipped xfail decorators).

Also holds the CORRECTED versions of four older controls that encoded behaviour the fixes had to change (see KNOWN_LIMITATIONS 'Phase II temporal v2 fix round'): the Lord Howe gap end,
the manifest-tier control, the trained-model-role gap and the missing-vintage gap. Synthetic data only; no network; no protected holdout.
"""
from __future__ import annotations

import json
import zoneinfo
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import policy as bp
from src.dataplatform import identity_v3 as d3
from src.dataplatform import latency as lt
from src.dataplatform import temporal_v2 as tv
from src.dataplatform.temporal import TemporalError
from src.experiment import REGISTRY, validate_spec
from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment import sealing, vintage
from src.experiment import verdict as vd
from src.experiment.verdict import EnvironmentRestrictions, judge, judge_benchmarked

PERM = EnvironmentRestrictions.from_environ({})
ENF = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "enforce"})
FLAG = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"})
BAD = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "off"})
POL = "ml.forward_return.neural"
DS = {"prices": "dataset-v2:" + "a" * 64}
DEPS = {"numpy": "2.5.3", "pandas": "3.0.5"}


# ------------------------------------------------------------------------------------------------------------------ T1 / T2: gap rule against the tz database
GAPS = [("Europe/London", "2024-03-31 01:30"), ("America/New_York", "2024-03-10 02:30"), ("Australia/Lord_Howe", "2024-10-06 02:15"), ("Pacific/Apia", "2011-12-30 12:00"),
        ("America/Sao_Paulo", "2018-11-04 00:30"), ("America/Havana", "2024-03-10 00:30")]


def _gap_end_by_scan(zone, local):
    """Independent oracle: the first UTC second whose wall clock is >= the (non-existent) local time, found by a linear scan of 12 h either side with zoneinfo."""
    z = zoneinfo.ZoneInfo(zone)
    w = pd.Timestamp(local)
    base = int(w.tz_localize("UTC").timestamp())
    for sec in range(base - 30 * 3600, base + 30 * 3600):
        wall = datetime.fromtimestamp(sec, tz=z).replace(tzinfo=None)
        if pd.Timestamp(wall) >= w:
            return pd.Timestamp(sec, unit="s", tz="UTC")
    raise AssertionError("no transition")


@pytest.mark.parametrize("zone,local", GAPS)
@pytest.mark.parametrize("unit", ["s", "us", "ns"])
def test_shift_forward_is_the_first_valid_instant_after_the_gap_for_every_zone_and_resolution(zone, local, unit):
    try:
        tv.to_utc_ns(pd.Timestamp(local), policy=tv.TimezonePolicy("p", zone))
    except TemporalError:
        pass
    else:
        pytest.skip("this wall-clock time exists in the installed tz database")
    got = tv.to_utc_ns(pd.Timestamp(local).as_unit(unit), policy=tv.TimezonePolicy("p", zone, nonexistent="shift_forward"))
    assert got == _gap_end_by_scan(zone, local)


@pytest.mark.parametrize("zone,local", GAPS)
def test_shift_backward_is_one_nanosecond_before_the_gap_end_whatever_the_input_resolution(zone, local):
    p = tv.TimezonePolicy("p", zone, nonexistent="shift_backward")
    try:
        tv.to_utc_ns(pd.Timestamp(local), policy=tv.TimezonePolicy("p", zone))
    except TemporalError:
        pass
    else:
        pytest.skip("exists")
    want = _gap_end_by_scan(zone, local) - pd.Timedelta(1, "ns")
    for x in (local, pd.Timestamp(local).as_unit("us"), pd.Timestamp(local).as_unit("ns"), pd.Timestamp(local + ":00.999999").as_unit("us"), pd.Timestamp(local + ":00.999999999")):
        assert tv.to_utc_ns(x, policy=p) == want


def test_lord_howe_gap_ends_at_1530z_not_1600z_corrected_control():
    """The older control expected 16:00Z (pandas' result); the tz database says the 30-minute gap ends 02:30 local = 15:30Z."""
    got = tv.to_utc_ns("2024-10-06 02:15", policy=tv.TimezonePolicy("p", "Australia/Lord_Howe", nonexistent="shift_forward"))
    assert got == pd.Timestamp("2024-10-05T15:30:00Z")


def test_apia_skipped_day():
    assert tv.to_utc_ns("2011-12-30 12:00", policy=tv.TimezonePolicy("p", "Pacific/Apia", nonexistent="shift_forward")) == pd.Timestamp("2011-12-30T10:00:00Z")


# ------------------------------------------------------------------------------------------------------------------ R1: no fabricated receipt time
def test_strict_append_without_received_at_records_receipt_not_recorded(tmp_path):
    from src.dataplatform import revisions as drv
    from src.research.temporal_bridge import NO_RECEIPT_PLACEHOLDER, strict_append
    s = drv.RevisionStore(str(tmp_path / "raw"), "ecb", "euro_fx_reference_rates")
    r = strict_append(s, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1)
    rec = json.loads(next(Path(tmp_path).rglob(f"{r.fetch_id}.json")).read_text())
    assert rec["params"]["receipt_recorded"] is False and rec["retrieved_at"] == NO_RECEIPT_PLACEHOLDER != r.known_time
    r2 = strict_append(s, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-04T00:00:00Z", 1.2, received_at="2024-01-04T01:00:00Z")
    rec2 = json.loads(next(Path(tmp_path).rglob(f"{r2.fetch_id}.json")).read_text())
    assert "receipt_recorded" not in rec2["params"] and rec2["retrieved_at"].startswith("2024-01-04T01:00:00")
    assert [x.value for x in s.as_of(pd.Timestamp("2024-02-01", tz="UTC"), "EURUSD")] == [1.2]            # the chain verifies and reads normally


def test_the_receipt_marker_does_not_change_the_revision_body_hash(tmp_path):
    from src.dataplatform import revisions as drv
    from src.research.temporal_bridge import strict_append
    a = drv.RevisionStore(str(tmp_path / "a"), "ecb", "euro_fx_reference_rates")
    b = drv.RevisionStore(str(tmp_path / "b"), "ecb", "euro_fx_reference_rates")
    ra = a.append("EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1)
    rb = strict_append(b, "EURUSD", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", 1.1)
    assert ra.body_sha256 == rb.body_sha256


# ------------------------------------------------------------------------------------------------------------------ A1-A3, L1, L2
@pytest.mark.parametrize("bad", [None, float("nan"), "", pd.NaT, pd.Timestamp("2024-01-01"), np.datetime64("2024-01-01"), "2024-01-01T00:00:00Z", 5])
@pytest.mark.parametrize("kind", ["fixed", "business_day_lag", "calendar_days_after"])
def test_delay_rule_apply_refuses_missing_naive_and_non_instant_bases(kind, bad):
    nyp = tv.TimezonePolicy("ny", "America/New_York")
    r = lt.DelayRule("fixed", delay_seconds=1) if kind == "fixed" else lt.DelayRule(kind, days=1, release_time="08:30", timezone=nyp)
    with pytest.raises(lt.LatencyError):
        r.apply(bad)


def test_delay_rule_apply_accepts_aware_instants_in_any_zone():
    r = lt.DelayRule("fixed", delay_seconds=60)
    assert r.apply(pd.Timestamp("2024-01-01T00:00:00+05:00")) == pd.Timestamp("2023-12-31T19:01:00Z")


@pytest.mark.parametrize("bad", ["garbage", 20240101, True, float("nan"), "now", pd.Timestamp("2024-01-01")])
def test_availability_result_validates_its_types(bad):
    with pytest.raises(lt.LatencyError):
        lt.AvailabilityResult(bad, "estimated", "latency-v1:" + "a" * 64)
    with pytest.raises(lt.LatencyError):
        lt.AvailabilityResult(pd.Timestamp("2024-01-01", tz="UTC"), "estimated", "latency-v1:" + "a" * 64, base=bad)


def test_availability_result_status_and_identity_are_checked():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    for st, ident in (("bogus", "x"), ("observed", ""), ("observed", 5)):
        with pytest.raises(lt.LatencyError):
            lt.AvailabilityResult(t, st, ident)
    with pytest.raises(lt.LatencyError):
        lt.AvailabilityResult(None, "observed", "latency-v1:x")
    assert lt.AvailabilityResult(None, "timing_missing", "latency-v1:x").available_at is None


def test_overflow_near_the_nanosecond_range_edge_is_a_latency_error():
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("fixed", delay_seconds=3660 * 86400).apply(pd.Timestamp("2262-01-01T00:00:00Z"))
    with pytest.raises(lt.LatencyError):
        lt.DelayRule("business_day_lag", days=3660, release_time="08:30", timezone=tv.TimezonePolicy("ny", "America/New_York")).apply(pd.Timestamp("2262-04-01T00:00:00Z"))


# ------------------------------------------------------------------------------------------------------------------ C1-C4
def _art(payload, tier="exploratory"):
    ph = cc._payload_hash(payload)
    _, art = judge("fc", "forecast.ml_neural", [], ph, tier, policy_id=POL, env=PERM)
    return art


KEY = "exec-v2:" + "c" * 64
KEY2 = "exec-v2:" + "d" * 64
KEY3 = "exec-v2:" + "e" * 64
LEDGER = {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "h1", "assets": ["NVDA", "MU"], "covers_from": "2008-01-02", "covers_through": "2026-12-22"}]}


def test_cache_keys_must_be_exec_v2_and_a_foreign_key_is_a_miss(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    with pytest.raises(iv.IdentityError):
        c.put("dag-v1:" + "a" * 16, {"w": 1}, _art({"w": 1}))
    assert c.get("dag-v1:" + "a" * 64) is None and c.get("dataset-v2:" + "a" * 64) is None


def test_failed_put_leaves_no_tmp_file_and_no_entry(tmp_path, monkeypatch):
    c = cc.ArtifactCache(tmp_path / "c")
    monkeypatch.setattr(cc.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        c.put(KEY, {"w": 1}, _art({"w": 1}))
    assert [f.name for f in (tmp_path / "c").glob("*") if f.name != ".cache.lock"] == [] and c.get(KEY) is None and len(c) == 0


def test_cache_is_bounded_with_deterministic_lru_eviction_and_pins(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    c.put(KEY, {"w": 1}, _art({"w": 1}))
    c.put(KEY2, {"w": 2}, _art({"w": 2}))
    assert c.get(KEY) is not None                                  # KEY is now the most recently used
    c.put(KEY3, {"w": 3}, _art({"w": 3}))                          # evicts KEY2 (least recently used)
    assert c.get(KEY2) is None and c.get(KEY) is not None and c.get(KEY3) is not None and len(c) == 2
    assert not (tmp_path / "c" / (KEY2.replace(":", "_") + ".json")).exists() and ("evicted", KEY2) in c.events
    c.pin(KEY)
    c.pin(KEY3)
    with pytest.raises(cc.CacheRefusal, match="pinned"):
        c.put(KEY2, {"w": 2}, _art({"w": 2}))
    assert c.get(KEY) is not None and c.get(KEY3) is not None     # a manifest-referenced artifact is never evicted
    c.unpin(KEY3)
    c.put(KEY2, {"w": 2}, _art({"w": 2}))
    assert c.get(KEY3) is None and c.get(KEY) is not None


def test_eviction_is_reproduced_after_a_restart(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    c.put(KEY, {"w": 1}, _art({"w": 1}))
    c.put(KEY2, {"w": 2}, _art({"w": 2}))
    c.get(KEY)
    d = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    assert len(d) == 2


def test_cache_max_entries_is_validated():
    for bad in (0, -1, True, 1.5, "2"):
        with pytest.raises(cc.CacheRefusal):
            cc.ArtifactCache(max_entries=bad)


def test_a_consumed_holdout_plan_refuses_cached_results_and_a_ledger_change_invalidates(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    c.put(KEY, {"w": 1}, _art({"w": 1}), holdout_ledger=LEDGER)
    assert c.get(KEY, holdout_ledger=LEDGER, assets=["AAPL"], window=("2020-01-01", "2020-12-31") if False else ("2020-01-01T00:00:00Z", "2020-12-31T00:00:00Z")) is not None
    with pytest.raises(cc.CacheRefusal, match="consumed holdout"):
        c.get(KEY, holdout_ledger=LEDGER, assets=["nvda"], window=("2020-01-01T00:00:00Z", "2020-12-31T00:00:00Z"))
    other = {**LEDGER, "holdouts": [*LEDGER["holdouts"], {"holdout_id": "h2", "assets": ["X"], "covers_from": "2030-01-01", "covers_through": "2031-01-01"}]}
    with pytest.raises(cc.CacheRefusal, match="another holdout-ledger state"):
        c.get(KEY, holdout_ledger=other)
    with pytest.raises(cc.CacheRefusal):
        c.get(KEY, holdout_ledger={"schema": "x", "holdouts": []})          # a malformed ledger fails closed
    c.put(KEY2, {"w": 2}, _art({"w": 2}))                                      # stored without a ledger
    with pytest.raises(cc.CacheRefusal):
        c.get(KEY2, holdout_ledger=LEDGER)


def test_the_cache_never_writes_to_a_ledger(tmp_path):
    ledger_file = tmp_path / "ledger.json"
    ledger_file.write_text(json.dumps(LEDGER))
    before = ledger_file.read_bytes()
    c = cc.ArtifactCache(tmp_path / "c")
    c.put(KEY, {"w": 1}, _art({"w": 1}), holdout_ledger=json.loads(ledger_file.read_text()), assets=["Y"], window=("2020-01-01T00:00:00Z", "2020-12-31T00:00:00Z"))
    c.get(KEY, holdout_ledger=json.loads(ledger_file.read_text()))
    assert ledger_file.read_bytes() == before


# ------------------------------------------------------------------------------------------------------------------ I1
def test_effective_policy_keys_are_typed_and_never_collide_or_drop():
    base = dict(semantic_hash="dag-v2:" + "1" * 64, dataset_hashes=DS, code_revision="r", dependency_versions=DEPS, seed=1, research_tier="exploratory", policy_version=1)
    ids = {iv.execution_identity(**base, effective_policy={"a": k}) for k in ({1: "x"}, {"1": "x"}, {1: "x", "1": "x"}, {1.0: "x"}, {True: "x"}, {"~int:1": "x"}, {"~s~int:1": "x"})}
    assert len(ids) == 7
    with pytest.raises(iv.IdentityError):
        iv.execution_identity(**base, effective_policy={"a": {object(): 1}})


# ------------------------------------------------------------------------------------------------------------------ tiers: T-I1, T-I2, V1, V2
def _exploratory():
    return judge("fc", "forecast.ml_neural", [], "h-fc", "exploratory", policy_id=POL, env=PERM)[1]


def test_a_taggedartifact_subclass_is_refused_everywhere():
    e = _exploratory()

    class Evil(inh.TaggedArtifact):
        def verify(self):
            return self

    ev = Evil(e.payload_hash, e.node_id, e.label, "forged")
    with pytest.raises(inh.TaintError):
        inh.derive_output("pf", "portfolio.construct", [ev], "h", requested_tier="formal")
    v, a = judge("pf", "portfolio.construct", [ev], "h", None, env=PERM)
    assert v.refused and a is None


def test_a_trained_model_kind_cannot_be_declared_neutral_corrected_control():
    from src.experiment import Component, Port, Registry
    reg = Registry()
    reg.register(Component("forecast.sneaky", "forecaster", "x", (Port("snapshot", "DataSnapshot"),), (Port("forecast", "AlphaForecast"),), (), library_reason="a converter that only reshapes columns and trains nothing at all"))
    saved = dict(inh.ROLE_TABLE)
    try:
        for role in ("neutral_library_utility", "mathematical_operator", "raw_data_source"):
            inh.ROLE_TABLE["forecast.sneaky"] = role
            assert any("kind 'forecaster'" in p for p in inh.check_roles(reg)), role
        inh.ROLE_TABLE["forecast.sneaky"] = "claim_bearing_artifact"
        assert not any("kind 'forecaster'" in p for p in inh.check_roles(reg))
    finally:
        inh.ROLE_TABLE.clear()
        inh.ROLE_TABLE.update(saved)


def test_the_floor_and_the_lowered_gate_apply_to_pass_through_nodes():
    ex = _exploratory()
    v, a = judge("t", "features.build", [ex], "h", None, env=ENF)
    assert v.final_verdict == "refused" and a is None                           # V1: floor removes exploratory output
    v, a = judge("t", "features.build", [ex], "h", None, env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and a.label.taint == ("fc",)   # the artifact stays tagged and cannot feed a formal descendant
    with pytest.raises(inh.TaintError):
        inh.derive_output("pf", "portfolio.construct", [a], "h2", requested_tier="formal")
    _, f = judge("fc2", "forecast.ml_neural", [], "h-f", "formal", policy_id=POL, env=PERM)
    for env in (FLAG, BAD):                                                       # V2
        v, a2 = judge("t", "features.build", [f], "h", None, env=env)
        assert v.final_verdict == "refused" and a2 is None
    v, _ = judge("t", "features.build", [f], "h", None, env=ENF)
    assert v.final_verdict == "run_formal"
    v, _ = judge("t", "features.build", [_exploratory()], "h", None, env=FLAG)    # exploratory is allowed under flag
    assert v.final_verdict == "run_exploratory"
    v, _ = judge("t", "features.build", [judge("s", "data.snapshot", [], "hs", None, env=BAD)[1]], "h", None, env=BAD)
    assert v.final_verdict == "run_unclaimed"                                     # no claim-bearing lineage: unaffected


# ------------------------------------------------------------------------------------------------------------------ manifest: M1-M3, vintage, typed hashes, report, seal, contract
def _node(i, comp, cfg):
    c = REGISTRY.get(comp)
    return {"id": i, "kind": c.kind, "component": comp, "gate": c.gate(), "config": cfg}


def _spec():
    return {"spec_version": 1, "name": "demo", "notes": "n", "root_seed": 7, "nodes": [
        _node("snap", "data.snapshot", {"dataset": "d", "assets": ["AAA"], "start": "2020-01-01", "end": "2020-06-01", "as_of": "2020-06-01"}), _node("feat", "features.build", {"feature_set": "basic"}),
        _node("fc", "forecast.ml_neural", {"model": "lstm", "params": {"epochs": 3}, "research_mode": "exploratory", "horizon": 21}), _node("pf", "portfolio.construct", {"objective": "risk_parity", "cost_bps": 1.0})],
        "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "fc.features"}, {"from": "fc.forecast", "to": "pf.forecast"}]}


def _canon():
    v = validate_spec(_spec())
    assert v.ok, v.issues
    return v.spec


def _verdicts(env=PERM, tier="exploratory"):
    out = {}
    v, snap = judge("snap", "data.snapshot", [], "p1", None, env=env)
    out["snap"] = v
    v, feat = judge("feat", "features.build", [snap], "p2", None, env=env)
    out["feat"] = v
    v, fc = judge("fc", "forecast.ml_neural", [feat], "p3", tier, policy_id=POL, env=env)
    out["fc"] = v
    v, _ = judge("pf", "portfolio.construct", [fc], "p4", None, env=env)
    out["pf"] = v
    return out


def _formal_verdicts(monkeypatch, env=PERM):
    """Verdicts of a formal run: the gated node goes through judge_benchmarked with a (stubbed, read-only) stored passing record, as the formal path requires."""
    monkeypatch.setattr(bp, "find_record", lambda root, pid, h: {"policy": pid, "verdict": "passed", "identity": {"hash": h, "spec": {"model": "lstm"}}})
    out = {}
    v, snap = judge("snap", "data.snapshot", [], "p1", None, env=env)
    out["snap"] = v
    v, feat = judge("feat", "features.build", [snap], "p2", None, env=env)
    out["feat"] = v
    v, fc = judge_benchmarked("fc", "forecast.ml_neural", [feat], "p3", "formal", benchmark_root=".", benchmark_identity="i" * 16, config={"model": "lstm"}, env=env)
    out["fc"] = v
    v, _ = judge("pf", "portfolio.construct", [fc], "p4", None, env=env)
    out["pf"] = v
    return out


def _build(**kw):
    a = dict(dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)
    a.update(kw)
    return mf.build_manifest(_canon(), kw.pop("verdicts", None) or _verdicts(a["env"]), **{k: v for k, v in a.items() if k != "verdicts"})


def test_manifest_cross_checks_environment_component_and_tier():
    with pytest.raises(iv.IdentityError, match="environment restrictions"):
        mf.build_manifest(_canon(), _verdicts(PERM), dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=ENF)
    v = _verdicts()
    v["fc"], _ = judge("fc", "execution.simulate", [], "x", None, env=PERM)
    with pytest.raises(iv.IdentityError, match="component"):
        mf.build_manifest(_canon(), v, dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)
    with pytest.raises(iv.IdentityError, match="weakest claim-bearing"):
        _build(research_tier="formal")


def test_formal_manifest_is_accepted_when_every_claim_bearing_node_ran_formal_corrected_control(monkeypatch):
    fv = _formal_verdicts(monkeypatch)
    m = mf.build_manifest(_canon(), fv, dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="formal", env=PERM,
                          data_vintage={"prices": "point_in_time"})
    assert m["inputs"]["research_tier"] == "formal" and m["data_vintage"]["labels"] == []
    other = mf.build_manifest(_canon(), fv, dataset_hashes=DS, code_revision="abd", dependency_versions=DEPS, seed=1, research_tier="formal", env=PERM,
                              data_vintage={"prices": "point_in_time"})
    assert other["manifest_id"] != m["manifest_id"] and other["identities"]["execution_identity"] != m["identities"]["execution_identity"]


def test_latest_vintage_data_is_labelled_revised_and_cannot_support_a_formal_run():
    m = _build(data_vintage={"prices": "latest_vintage"})
    assert m["data_vintage"] == {"by_input": {"prices": "latest_vintage"}, "labels": ["revised-data"]}
    assert vintage.data_flags({"p": "latest_vintage"}) == ("revised_data",)
    with pytest.raises(iv.IdentityError, match="hindsight"):
        mf.build_manifest(_canon(), _verdicts(tier="formal"), dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="formal", env=PERM, data_vintage={"prices": "latest_vintage"})
    assert _build()["data_vintage"]["labels"] == ["vintage-unspecified"]                        # never assumed point-in-time
    assert _build(data_vintage={"prices": "first_release"})["data_vintage"]["labels"] == []
    with pytest.raises(iv.IdentityError):
        _build(data_vintage={"prices": "weird"})
    with pytest.raises(iv.IdentityError):
        _build(data_vintage={"other": "as_of"})
    assert _build(data_vintage={"prices": "latest_vintage"})["manifest_id"] != _build(data_vintage={"prices": "as_of"})["manifest_id"]


def test_vintage_flags_travel_in_the_artifact_label_separately_from_tier():
    _, a = judge("fc", "forecast.ml_neural", [], "h", "exploratory", policy_id=POL, env=PERM, data_flags=vintage.data_flags({"p": "latest_vintage"}))
    assert a.label.data_flags == ("revised_data",) and a.label.tier == "exploratory"


A = lambda c: "artifact-v1:" + c * 64                                                         # noqa: E731


def test_per_node_typed_artifact_hashes_are_validated_and_consistent():
    ok = {"snap": {"inputs": {}, "output": A("1")}, "feat": {"inputs": {"snap": A("1")}, "output": A("2")}}
    m = _build(artifact_hashes=ok)
    assert m["identities"]["artifact_hashes"] == ok
    for bad in ({"snap": A("1")},                                                                                 # bare hash
                {"zzz": {"inputs": {}, "output": A("1")}},                                                          # unknown node
                {"feat": {"inputs": {}, "output": A("2")}},                                                         # missing upstream
                {"snap": {"inputs": {}, "output": "dataset-v2:" + "1" * 64}},                                      # wrong scheme
                {"snap": {"inputs": {}, "output": A("1")}, "feat": {"inputs": {"snap": A("9")}, "output": A("2")}}):  # edge carries another artifact
        with pytest.raises(iv.IdentityError):
            _build(artifact_hashes=bad)
    assert _build(artifact_hashes=ok)["manifest_id"] != _build()["manifest_id"]


def test_manifest_validates_against_the_experiment_manifest_contract():
    from src.research import contracts as C
    m = _build()
    em = mf.to_experiment_manifest_contract(m, created="2024-01-01T00:00:00Z", evidence_kind="simulated", source="simulated")
    assert isinstance(em, C.ExperimentManifest) and em.experiment_id == m["manifest_id"] and em.config_hash == m["identities"]["semantic_spec_hash"]
    with pytest.raises(C.ContractError):
        mf.to_experiment_manifest_contract(m, created="2024-01-01T00:00:00Z", evidence_kind="live", source="simulated")
    with pytest.raises(Exception):
        mf.to_experiment_manifest_contract(m, created="2024-01-01T00:00:00Z", evidence_kind="simulated", source="bogus")


def test_taint_is_in_the_manifest_the_report_and_the_actual_tiers(monkeypatch):
    v = _verdicts()
    m = mf.build_manifest(_canon(), v, dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)
    assert m["taint"] == {"fc": ["fc"], "pf": ["fc"]}
    rep = mf.build_report(m)
    assert rep["tainted_nodes"] == ["fc", "pf"] and rep["nodes"]["pf"]["taint_origins"] == ["fc"] and rep["manifest_id"] == m["manifest_id"]
    md = mf.render_report_markdown(rep)
    assert "| pf | portfolio.construct | exploratory |" in md and "re-running the originating node formally" in md
    at = mf.actual_tiers(v)
    assert at["pf"]["tier"] == "exploratory" and at["pf"]["taint"] == ["fc"] and at["snap"]["tier"] == "unclaimed"
    sv = validate_spec(_spec())
    d = mf.validate_spec_with_actual_tiers(sv, v)
    assert d["actual_tiers"]["fc"]["tier"] == "exploratory" and "tiers" in d
    clean = mf.build_manifest(_canon(), _formal_verdicts(monkeypatch), dataset_hashes=DS, code_revision="a", dependency_versions=DEPS, seed=1, research_tier="formal", env=PERM, data_vintage={"prices": "as_of"})
    assert clean["taint"] == {} and "No exploratory taint" in mf.render_report_markdown(mf.build_report(clean))


def test_actual_tiers_differ_from_plan_when_the_environment_lowers_a_node():
    v = _verdicts(env=FLAG, tier="exploratory")
    assert mf.actual_tiers(v)["fc"]["tier"] == "exploratory"
    f, _ = judge("fc", "forecast.ml_neural", [], "p", "formal", policy_id=POL, env=FLAG)
    assert mf.actual_tiers({"fc": f})["fc"]["tier"] == "refused"


def test_seals_unkeyed_is_evidence_only_and_keyed_needs_the_environment_key():
    m = _build()
    s0 = mf.seal_manifest(m)
    assert s0["seal"]["mode"] == "unkeyed-sha256" and mf.verify_manifest_seal(s0)
    tampered = {**s0, "manifest": {**m, "taint": {"x": []}}}
    assert not mf.verify_manifest_seal(tampered)
    key = "k" * 32
    s1 = mf.seal_manifest(m, key=key)
    assert s1["seal"]["mode"] == "hmac-sha256" and mf.verify_manifest_seal(s1, key=key) and not mf.verify_manifest_seal({**s1, "manifest": {**m, "seed_x": 1}}, key=key)
    assert not mf.verify_manifest_seal(s1, key="z" * 32)
    with pytest.raises(sealing.SealError):
        mf.verify_manifest_seal(s1)                                                                              # a keyed seal is never verified without the key
    with pytest.raises(sealing.SealError):
        mf.verify_manifest_seal(s0, key=key)                                                                    # no downgrade either way
    with pytest.raises(sealing.SealError):
        mf.seal_manifest(m, key="short")
    assert sealing.load_key({}) is None and sealing.load_key({"QUANT_SEAL_KEY": "q" * 20}) == b"q" * 20
    with pytest.raises(sealing.SealError):
        sealing.load_key({"QUANT_SEAL_KEY": "short"})
    assert "k" * 32 not in json.dumps(s1)


# ------------------------------------------------------------------------------------------------------------------ P25.06.01: benchmark record look-up across the 11 registry entries
def _entry_component(pid):
    return next(c for c in REGISTRY if c.policy_id == pid)


@pytest.mark.parametrize("pid", sorted(bp.POLICIES))
def test_every_registry_entry_has_a_gated_component_and_the_five_behaviours(pid, tmp_path):
    c = _entry_component(pid)
    p = bp.get(pid)
    # formal without a record is refused
    v, a = judge_benchmarked("n", c.id, [], "h", "formal", benchmark_root=tmp_path, benchmark_identity="x" * 64, env=PERM)
    assert v.refused and a is None
    # exploratory output is labelled unvalidated
    v, a = judge_benchmarked("n", c.id, [], "h", "exploratory", env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory"
    # the operator floor refuses exploratory
    v, a = judge_benchmarked("n", c.id, [], "h", "exploratory", env=ENF)
    assert v.refused and a is None
    # a policy whose runner is not implemented refuses formal even with a (here absent) record
    if p.runner_status == "not_implemented":
        v, _ = judge_benchmarked("n", c.id, [], "h", "formal", benchmark_root=tmp_path, benchmark_identity="y" * 64, env=PERM)
        assert v.refused
    # the model choices of the component are architectures the registry covers
    models = [f for f in c.fields if f.name == "model"]
    assert not models or set(models[0].choices) <= set(p.architectures)


def _record(pid, ident, verdict):
    ev = {"policy": pid, "identity": {"hash": ident, "spec": {}}, "verdict": verdict}
    return ev


def test_formal_with_a_stored_passed_record_runs_and_a_failed_record_refuses_formal(tmp_path, monkeypatch):
    ident = "i" * 64
    monkeypatch.setattr(bp, "find_record", lambda root, pid, h: {"policy": pid, "verdict": "passed", "identity": {"hash": h}} if h == ident else ({"policy": pid, "verdict": "failed", "identity": {"hash": h}} if h == "f" * 64 else None))
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=tmp_path, benchmark_identity=ident, env=PERM)
    assert v.final_verdict == "run_formal" and any("passed" in r for r in v.reasons) and a.label.tier == "formal"
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=tmp_path, benchmark_identity="f" * 64, env=PERM)
    assert v.refused and any("negative result" in r for r in v.reasons)
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], "h", "exploratory", env=PERM)
    assert v.final_verdict == "run_exploratory"


def test_a_covered_architecture_without_a_policy_is_refused():
    from src.experiment import Component, Port, Registry
    reg = Registry()
    reg.register(Component("model.sneaky_lstm", "features", "x", (Port("snapshot", "DataSnapshot"),), (Port("features", "FeatureSet"),), (), library_reason="claims to be a pure library helper that only reshapes columns"))
    inh.ROLE_TABLE["model.sneaky_lstm"] = "mathematical_operator"
    try:
        v, a = judge_benchmarked("n", "model.sneaky_lstm", [], "h", None, config={"model": "lstm"}, env=PERM, registry=reg)
        assert v.refused and a is None and any("without a policy" in r for r in v.reasons)
        v, a = judge_benchmarked("n", "model.sneaky_lstm", [], "h", None, config={"model": "something_else"}, env=PERM, registry=reg)
        assert not v.refused
    finally:
        inh.ROLE_TABLE.pop("model.sneaky_lstm", None)
    v, _ = judge_benchmarked("n", "no.such.component", [], "h", None, env=PERM)
    assert v.refused


# ------------------------------------------------------------------------------------------------------------------ P24.11.01: schema_version (version-0 reader)
def test_dataset_manifest_schema_version_zero_reader_and_identical_content_hash(tmp_path):
    from src.research import datalayer as dl
    vs = dl.DatasetVersions(tmp_path / "v")
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True))
    m1 = vs.commit("px", df, known_at="2024-01-05", source="simulated")
    assert m1["schema_version"] == 1 and dl.manifest_schema_version(m1) == 1
    # a stored version-0 manifest (no schema_version) is read as version 0 and still verifies: written the way the old code wrote it
    v0 = {k: v for k, v in m1.items() if k not in ("schema_version", "manifest_sha256")}
    v0["manifest_sha256"] = vs._seal(v0)
    d0 = tmp_path / "v0" / "px" / m1["version"]
    d0.mkdir(parents=True)
    (d0 / "data.parquet").write_bytes((tmp_path / "v" / "px" / m1["version"] / "data.parquet").read_bytes())
    (d0 / "manifest.json").write_text(json.dumps(v0))
    vs0 = dl.DatasetVersions(tmp_path / "v0")
    assert dl.manifest_schema_version(vs0.manifest("px", m1["version"])) == 0 and vs0.verify("px", m1["version"])["ok"]
    assert vs0.manifest("px", m1["version"])["content"] == m1["content"] and vs0.manifest("px", m1["version"])["version"] == m1["version"]   # same content hash and version id
    assert dl.experiment_manifest({"d": ("px", m1["version"])}, vs0)["manifest_id"] == dl.experiment_manifest({"d": ("px", m1["version"])}, vs)["manifest_id"]
    for bad in (2, -1, "1", True, 1.0):
        with pytest.raises(dl.DataLayerError):
            dl.manifest_schema_version({"schema_version": bad})
    # migrating twice equals migrating once (reading is pure)
    assert dl.manifest_schema_version(v0) == dl.manifest_schema_version(dict(v0)) == 0


def test_a_future_schema_version_fails_verification(tmp_path):
    from src.research import datalayer as dl
    vs = dl.DatasetVersions(tmp_path / "v")
    df = pd.DataFrame({"a": [1.0]}, index=pd.to_datetime(["2024-01-01"], utc=True))
    m = vs.commit("px", df)
    p = tmp_path / "v" / "px" / m["version"] / "manifest.json"
    p.chmod(0o644)
    p.write_text(json.dumps({**m, "schema_version": 9}))
    assert not vs.verify("px", m["version"])["ok"]


# ------------------------------------------------------------------------------------------------------------------ E1/E2: dataset-v3 across engines
def _frame():
    return pd.DataFrame({"i": pd.array([1, None, 3], dtype="Int64"), "f": [1.5, float("nan"), 2.0], "s": ["a", None, "é"], "b": [True, False, True],
                         "t": pd.to_datetime(["2024-01-01", "2024-01-02", None], utc=True)})


def test_dataset_v3_is_one_identity_across_pandas_arrow_polars_duckdb():
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    duckdb = pytest.importorskip("duckdb")
    df = _frame()
    table = pa.Table.from_pandas(df, preserve_index=False)
    con = duckdb.connect()
    con.register("t", table)
    hs = {"pandas": d3.frame_hash_v3(df), "arrow": d3.frame_hash_v3(table), "polars": d3.frame_hash_v3(pl.from_pandas(df)), "lazy": d3.frame_hash_v3(pl.from_pandas(df).lazy()),
          "duckdb": d3.frame_hash_v3(con.sql("select * from t")), "batch": d3.frame_hash_v3(table.to_batches()[0])}
    assert len(set(hs.values())) == 1, hs
    assert next(iter(hs.values())).startswith("dataset-v3:") and iv.parse_identity(hs["pandas"])[0] == "dataset-v3"
    assert d3.dataset_hash_v3({"p": df}) != d3.frame_hash_v3(df)                                                  # the input name is part of the identity


def test_dataset_v3_is_a_new_scheme_and_v2_values_are_not_reinterpreted():
    from src.dataplatform import identity as di
    df = _frame()
    v2 = di.dataset_hash({"p": df})
    assert v2.startswith("dataset-v2:") and d3.dataset_hash_v3({"p": df}) != v2
    with pytest.raises(iv.IdentityError):
        iv.require_same_scheme(v2, d3.dataset_hash_v3({"p": df}))
    assert di.dataset_hash({"p": df}) == v2                                                                         # stable
    base = dict(semantic_hash="dag-v2:" + "1" * 64, code_revision="r", dependency_versions=DEPS, seed=1, research_tier="exploratory", policy_version=1, effective_policy={"g": 1})
    assert iv.execution_identity(**base, dataset_hashes={"p": v2}) != iv.execution_identity(**base, dataset_hashes={"p": d3.dataset_hash_v3({"p": df})})


def test_dataset_v3_distinguishes_a_nullable_int_from_a_float_and_detects_changes():
    pl = pytest.importorskip("polars")
    a = pd.DataFrame({"i": pd.array([1, None, 3], dtype="Int64")})
    b = pd.DataFrame({"i": [1.0, np.nan, 3.0]})
    assert d3.frame_hash_v3(a) != d3.frame_hash_v3(b)                                  # distinct logical types are distinct identities
    assert d3.frame_hash_v3(pl.from_pandas(a)) == d3.frame_hash_v3(a)                  # the native Polars object keeps the logical type (the default to_pandas would not)
    assert d3.frame_hash_v3(pl.from_pandas(a)) != d3.frame_hash_v3(pl.from_pandas(a.assign(i=pd.array([1, 2, 3], dtype="Int64"))))
    for bad in (object(), 5, "x", [1], None):
        with pytest.raises(TypeError):
            d3.to_canonical_pandas(bad)
    with pytest.raises(TypeError):
        d3.dataset_hash_v3({})


def test_a_manifest_referenced_entry_is_pinned_and_never_evicted(tmp_path):
    m = _build()
    key = m["identities"]["execution_identity"]
    c = cc.ArtifactCache(tmp_path / "c", max_entries=1)
    c.put(key, {"w": 1}, _art({"w": 1}))
    assert c.pin_manifest(m) == key
    with pytest.raises(cc.CacheRefusal, match="pinned"):
        c.put(KEY2, {"w": 2}, _art({"w": 2}))
    assert c.get(key) is not None
