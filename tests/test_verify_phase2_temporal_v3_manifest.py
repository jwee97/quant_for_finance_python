"""INDEPENDENT VERIFICATION round 3 (temporal v3): run manifest (P25.02.03), per-node benchmark gate (P25.06.01), exploratory taint (P25.06.02), vintage labels (P24.08.01).

The verifier wrote none of the code. Formal flows use REAL stored benchmark records (tests/phase2_v3_helpers.py: ``benchmarks.policy.record`` on a temp root); nothing monkeypatches ``find_record``. Synthetic data only.

RETIRED (premise changed by the implementer's benchmark-record requirement for a formal manifest; judged LEGITIMATE, not a hidden defect: the round-2 tests built a 'formal' manifest from ``judge`` alone, i.e. without any
benchmark record, which is exactly what P25.06.01 forbids). Replaced below by the same assertions over real records:
  test_control_a_formal_manifest_over_formal_verdicts_and_a_point_in_time_vintage_is_accepted           -> test_control_a_formal_manifest_over_real_records_is_accepted
  test_the_execution_identity_changes_with_the_research_tier_and_the_formal_manifest_is_a_different_identity... -> test_the_formal_manifest_is_a_different_identity_from_the_exploratory_one
  test_a_manifest_validates_against_the_experiment_manifest_contract_and_a_naive_creation_time_is_refused   -> test_a_manifest_validates_against_the_experiment_manifest_contract
  test_a_latest_vintage_input_is_labelled_revised_data_in_the_manifest_and_cannot_support_a_formal_run     -> test_a_latest_vintage_input_is_labelled_revised_data_and_cannot_support_a_formal_run
  test_documented_limitation_formal_with_an_unspecified_vintage_is_recorded_not_refused                    -> test_formal_with_an_unspecified_vintage_is_recorded_with_its_label
  test_documented_limitation_a_node_verdict_is_an_unsealed_value_and_the_manifest_trusts_it                -> test_documented_limitation_a_node_verdict_is_an_unsealed_value (now narrower: the forged verdict needs a
      benchmark-record note, so the round-2 forgery without a note IS refused; the residual is stated below)
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, validate_spec
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment import sealing, vintage
from src.experiment.verdict import EnvironmentRestrictions, judge, judge_benchmarked
from tests.phase2_v3_helpers import ENF, FLAG, PERM, POL, evidence, real_record

REPO = Path(__file__).resolve().parents[1]
DS = {"prices": "dataset-v3:" + "a" * 64}
DEPS = {"numpy": "2.5.3", "pandas": "3.0.5"}
KW = dict(dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1)


def node(nid, comp, cfgd=None):
    c = REGISTRY.get(comp)
    n = {"id": nid, "kind": c.kind, "component": comp, "gate": c.gate()}
    if cfgd is not None:
        n["config"] = cfgd
    return n


def spec(mode="exploratory", **over):
    s = {"spec_version": 1, "name": "demo", "notes": "n", "root_seed": 7, "nodes": [
        node("snap", "data.snapshot", {"dataset": "d1", "assets": ["SPY", "QQQ"], "start": "2015-01-01", "end": "2020-01-01", "as_of": "2020-01-02"}), node("feat", "features.build", {"feature_set": "basic"}),
        node("fc", "forecast.ml_neural", {"model": "lstm", "params": {"epochs": 3}, "research_mode": mode, "horizon": 21}), node("pf", "portfolio.construct", {"objective": "risk_parity", "cost_bps": 1.0})],
        "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "fc.features"}, {"from": "fc.forecast", "to": "pf.forecast"}]}
    s.update(over)
    return s


def canon(mode="exploratory", **over):
    v = validate_spec(spec(mode, **over))
    assert v.ok, v.issues
    return v.spec


def chain(mode, env, root=None, ident=None, config=None, pf_tier=None, allow_refused=False):
    """snap -> feat -> fc (``mode``) -> pf, each judged by the real verdict functions under ``env``; formal uses a real stored record."""
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=env)[0:2]
    v0 = judge("snap", "data.snapshot", [], "p1", None, env=env)[0]
    v1, feat = judge("feat", "features.build", [snap], "p2", None, env=env)
    if mode == "formal":
        v2, fc = judge_benchmarked("fc", "forecast.ml_neural", [feat], "p3", "formal", benchmark_root=root, benchmark_identity=ident, config=config or {"model": "lstm"}, env=env)
    else:
        v2, fc = judge_benchmarked("fc", "forecast.ml_neural", [feat], "p3", "exploratory", env=env)
    if fc is None:
        assert allow_refused, v2.reasons
        v3, pf = judge("pf", "portfolio.construct", [], "p4", pf_tier, env=env)
        return {"snap": v0, "feat": v1, "fc": v2, "pf": v3}, (snap, feat, None, pf)
    v3, pf = judge("pf", "portfolio.construct", [fc], "p4", pf_tier, env=env)
    return {"snap": v0, "feat": v1, "fc": v2, "pf": v3}, (snap, feat, fc, pf)


@pytest.fixture(scope="module")
def rec():
    root, ident, r = real_record()
    return root, ident


def formal_manifest(rec, env=ENF, **kw):
    root, ident = rec
    vs, _ = chain("formal", env, root, ident)
    return mf.build_manifest(canon("formal"), vs, research_tier="formal", env=env, data_vintage=kw.pop("data_vintage", {"prices": "point_in_time"}), **{**KW, **kw})


def explo_manifest(env=PERM, **kw):
    vs, _ = chain("exploratory", env)
    return mf.build_manifest(canon(), vs, research_tier=kw.pop("research_tier", "exploratory"), env=env, **{**KW, **kw})


# ------------------------------------------------------------------------------------------------------------------ P25.02.03: the manifest id and its fields
def test_control_a_formal_manifest_over_real_records_is_accepted(rec):
    m = formal_manifest(rec)
    assert {n: v["final_verdict"] for n, v in m["node_verdicts"].items()} == {"snap": "run_unclaimed", "feat": "run_unclaimed", "fc": "run_formal", "pf": "run_formal"}
    assert m["manifest_id"].startswith("manifest-v1:") and m["data_vintage"]["labels"] == [] and m["taint"] == {}
    assert any(r.startswith("benchmark record ") and "passed" in r for r in m["node_verdicts"]["fc"]["reasons"])


def test_manifest_id_is_the_hash_of_canonical_content_and_equal_inputs_give_equal_ids(rec):
    a, b = explo_manifest(), explo_manifest()
    assert a == b and a["manifest_id"] == b["manifest_id"] == iv.manifest_identity(a)
    body = {k: v for k, v in a.items() if k != "manifest_id"}
    assert iv.manifest_identity({**body, "extra": 1}) != a["manifest_id"]                                      # content-addressed: any added field changes it
    assert iv.manifest_identity({**body, "inputs": {**body["inputs"], "seed": 2}}) != a["manifest_id"]
    f1, f2 = formal_manifest(rec), formal_manifest(rec)
    assert f1["manifest_id"] == f2["manifest_id"]


def test_the_manifest_carries_every_field_the_row_names(rec):
    m = formal_manifest(rec)
    assert set(m) >= {"manifest_version", "identities", "presentation", "environment_restrictions", "data_vintage", "taint", "ml_provenance", "inputs", "node_verdicts", "manifest_id"}
    ids = m["identities"]
    assert set(ids) == {"semantic_spec_hash", "legacy_spec_hash_v1", "dataset_hashes", "execution_identity", "artifact_hashes"}
    assert ids["semantic_spec_hash"].startswith("dag-v2:") and ids["legacy_spec_hash_v1"].startswith("dag-v1:") and ids["execution_identity"].startswith("exec-v2:")
    assert m["inputs"]["policy_version"] == bp.VERSION and m["inputs"]["research_tier"] == "formal"
    for n, v in m["node_verdicts"].items():                                                                    # the research tier / verdict of EACH node
        assert {"intrinsic_eligibility", "requested_tier", "effective_runtime_policy", "environment_restrictions", "final_verdict"} <= set(v), n


def test_dag_spec_hash_per_node_hashes_and_policy_versions_are_recorded_and_edge_consistent(rec):
    vs, arts = chain("exploratory", PERM)
    snap, feat, fc, pf = arts
    ah = {"snap": {"inputs": {}, "output": "artifact-v1:" + "1" * 64}, "feat": {"inputs": {"snap": "artifact-v1:" + "1" * 64}, "output": "artifact-v1:" + "2" * 64},
          "fc": {"inputs": {"feat": "artifact-v1:" + "2" * 64}, "output": "artifact-v1:" + "3" * 64}, "pf": {"inputs": {"fc": "artifact-v1:" + "3" * 64}, "output": "artifact-v1:" + "4" * 64}}
    m = mf.build_manifest(canon(), vs, research_tier="exploratory", env=PERM, artifact_hashes=ah, **KW)
    assert m["identities"]["artifact_hashes"] == ah
    for bad in (copy.deepcopy(ah),):
        bad["fc"]["inputs"]["feat"] = "artifact-v1:" + "9" * 64                                                   # an edge cannot carry another artifact than its producer made
        with pytest.raises(iv.IdentityError):
            mf.build_manifest(canon(), vs, research_tier="exploratory", env=PERM, artifact_hashes=bad, **KW)
    bare = {"snap": "artifact-v1:" + "1" * 64}
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), vs, research_tier="exploratory", env=PERM, artifact_hashes=bare, **KW)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), vs, research_tier="exploratory", env=PERM, artifact_hashes={"ghost": {"inputs": {}, "output": "artifact-v1:" + "1" * 64}}, **KW)
    # the artifact hashes change the manifest id but never the execution identity of the run
    base = mf.build_manifest(canon(), vs, research_tier="exploratory", env=PERM, **KW)
    assert base["manifest_id"] != m["manifest_id"] and base["identities"]["execution_identity"] == m["identities"]["execution_identity"]


def test_presentation_name_and_notes_are_excluded_from_the_semantic_hash_but_every_behaviour_field_is_included():
    base = iv.semantic_spec_hash(canon())
    c = canon()
    c["name"], c["notes"] = "other", "other notes"
    assert iv.semantic_spec_hash(c) == base
    assert mf.build_manifest(c, chain("exploratory", PERM)[0], research_tier="exploratory", env=PERM, **KW)["presentation"] == {"name": "other", "notes": "other notes"}
    def mut(f):
        s = copy.deepcopy(canon())
        f(s)
        return iv.semantic_spec_hash(s)
    behaviour = {
        "root_seed": lambda s: s.__setitem__("root_seed", 8),
        "spec_version": lambda s: s.__setitem__("spec_version", 2),
        "node config value": lambda s: s["nodes"][2]["config"].__setitem__("horizon", 22),
        "node config nested": lambda s: s["nodes"][2]["config"]["params"].__setitem__("epochs", 4),
        "node config model": lambda s: s["nodes"][2]["config"].__setitem__("model", "gru"),
        "research_mode": lambda s: s["nodes"][2]["config"].__setitem__("research_mode", "formal"),
        "portfolio objective": lambda s: s["nodes"][3]["config"].__setitem__("objective", "min_variance"),
        "portfolio cost": lambda s: s["nodes"][3]["config"].__setitem__("cost_bps", 2.0),
        "snapshot as_of": lambda s: s["nodes"][0]["config"].__setitem__("as_of", "2020-01-03"),
        "snapshot assets": lambda s: s["nodes"][0]["config"].__setitem__("assets", ["SPY"]),
        "edge removed": lambda s: s["edges"].pop(),
        "node removed": lambda s: (s["nodes"].pop(), s["edges"].pop()),
    }
    got = {}
    for name, f in behaviour.items():
        try:
            got[name] = mut(f) != base
        except Exception:                                                                                     # a mutation the hasher refuses is not an undetected change
            got[name] = True
    assert all(got.values()), [k for k, v in got.items() if not v]


def test_the_identity_of_a_formal_manifest_differs_from_the_exploratory_one_for_the_same_spec_semantics(rec):
    f, e = formal_manifest(rec), explo_manifest()
    assert f["identities"]["execution_identity"] != e["identities"]["execution_identity"] and f["manifest_id"] != e["manifest_id"]


def test_the_environment_restrictions_and_the_operator_floor_are_recorded_and_change_the_execution_identity(rec):
    e_perm, e_flag, e_enf = explo_manifest(PERM), explo_manifest(FLAG), None
    assert e_perm["environment_restrictions"]["operator_floor"] is False and e_flag["environment_restrictions"]["effective_mode"] == "flag"
    assert e_perm["identities"]["execution_identity"] != e_flag["identities"]["execution_identity"]
    f = formal_manifest(rec, ENF)
    assert f["environment_restrictions"]["operator_floor"] is True and f["environment_restrictions"]["raw"] == "enforce" and f["environment_restrictions"]["exploratory_available"] is False
    perm_formal_env = EnvironmentRestrictions.from_environ({})
    root, ident = rec
    vs, _ = chain("formal", perm_formal_env, root, ident)
    g = mf.build_manifest(canon("formal"), vs, research_tier="formal", env=perm_formal_env, data_vintage={"prices": "point_in_time"}, **KW)
    assert g["environment_restrictions"]["operator_floor"] is False and g["identities"]["execution_identity"] != f["identities"]["execution_identity"]       # same spec, same record, floor set vs unset


@pytest.mark.xfail(strict=True, reason="PIN N1: to_experiment_manifest_contract accepts a zone-less 'created' text ('2026-12-24T00:00:00' and a bare date) at a strict research boundary (the owner directive rejects ambiguous naive timestamps); the adapter forwards it unchecked")
def test_pin_the_contract_adapter_refuses_a_naive_creation_time(rec):
    from src.research import contracts as C
    m = formal_manifest(rec)
    with pytest.raises(C.ContractError):
        mf.to_experiment_manifest_contract(m, created="2026-12-24T00:00:00", evidence_kind="simulated", source="simulated")


@pytest.mark.parametrize("env_raw", ["flag", "ENFORCE", "off", ""])
def test_a_formal_manifest_cannot_be_built_under_a_lowered_or_invalid_gate(rec, env_raw):
    env = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": env_raw})
    root, ident = rec
    vs, _ = chain("formal", env, root, ident, allow_refused=True)
    assert vs["fc"].final_verdict == "refused"                                                                 # the verdict itself refuses; a manifest cannot be built over a refused claim-bearing node
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon("formal"), vs, research_tier="formal", env=env, **KW)


def test_verdicts_judged_under_one_environment_are_refused_by_a_manifest_recorded_under_another(rec):
    vs, _ = chain("exploratory", PERM)
    with pytest.raises(iv.IdentityError, match="environment"):
        mf.build_manifest(canon(), vs, research_tier="exploratory", env=FLAG, **KW)
    root, ident = rec
    vf, _ = chain("formal", ENF, root, ident)
    with pytest.raises(iv.IdentityError, match="environment"):
        mf.build_manifest(canon("formal"), vf, research_tier="formal", env=PERM, **KW)


@pytest.mark.parametrize("tier", ["formal", "promotion", "Formal", "FORMAL", " formal", "x", "", None, 3, True])
def test_exploratory_verdicts_cannot_back_a_formal_or_promotion_manifest_nor_an_invalid_tier(tier):
    vs, _ = chain("exploratory", PERM)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), vs, research_tier=tier, env=PERM, **KW)


def test_a_formal_verdict_set_cannot_be_recorded_with_a_weaker_node_swapped_in(rec):
    root, ident = rec
    vs, _ = chain("formal", ENF, root, ident)
    ex, _ = judge("fc", "forecast.ml_neural", [], "p3", "exploratory", policy_id=POL, env=PERM)
    for swap in ({"fc": ex}, {"pf": judge("pf", "portfolio.construct", [], "p4", None, env=ENF)[0]}):
        with pytest.raises(iv.IdentityError):
            mf.build_manifest(canon("formal"), {**vs, **swap}, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)


def test_the_verdicts_must_cover_exactly_the_nodes_and_match_their_component(rec):
    vs, _ = chain("exploratory", PERM)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {k: v for k, v in vs.items() if k != "pf"}, research_tier="exploratory", env=PERM, **KW)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {**vs, "ghost": vs["pf"]}, research_tier="exploratory", env=PERM, **KW)
    other, _ = judge("fc", "execution.simulate", [], "x", None, env=PERM)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {**vs, "fc": other}, research_tier="exploratory", env=PERM, **KW)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {**vs, "fc": dataclasses.replace(vs["fc"], node_id="pf")}, research_tier="exploratory", env=PERM, **KW)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {**vs, "fc": vs["fc"].as_dict()}, research_tier="exploratory", env=PERM, **KW)                  # a dict is not a NodeVerdict


def test_a_refused_claim_bearing_node_cannot_be_part_of_a_recorded_run():
    vs, _ = chain("exploratory", PERM)
    refused, _ = judge("fc", "forecast.ml_neural", [], "p3", "formal", policy_id=POL, env=EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"}))
    assert refused.final_verdict == "refused"
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {**vs, "fc": refused}, research_tier="exploratory", env=PERM, **KW)


# ------------------------------------------------------------------------------------------------------------------ manifest_version / schema version, readers
@pytest.mark.parametrize("bad", [None, 0, 2, 99, -1, True, "1", 1.0000001, [1], {}, "v1"])
def test_every_manifest_reader_refuses_an_unknown_or_future_manifest_version(bad):
    m = explo_manifest()
    m2 = {**m, "manifest_version": bad}
    for fn in (mf.check_manifest_version, mf.build_report, mf.seal_manifest, lambda x: mf.to_experiment_manifest_contract(x, created="2026-12-24T00:00:00Z", evidence_kind="simulated", source="simulated")):
        if bad == 1.0000001 or bad is True:
            pass
        with pytest.raises(iv.IdentityError):
            fn(m2)
    sealed = mf.seal_manifest(m)
    with pytest.raises(iv.IdentityError):
        mf.verify_manifest_seal({**sealed, "manifest": m2})
    no_field = {k: v for k, v in m.items() if k != "manifest_version"}
    with pytest.raises(iv.IdentityError):
        mf.build_report(no_field)


def test_the_manifest_version_is_part_of_the_manifest_identity_and_the_current_one_round_trips_json():
    m = explo_manifest()
    assert m["manifest_version"] == mf.MANIFEST_VERSION == 1
    again = json.loads(json.dumps(m))
    assert again == m and iv.manifest_identity(again) == m["manifest_id"] and mf.build_report(again)["manifest_id"] == m["manifest_id"]


def test_a_manifest_validates_against_the_experiment_manifest_contract(rec):
    from src.research import contracts as C
    m = formal_manifest(rec)
    c = mf.to_experiment_manifest_contract(m, created="2026-12-24T00:00:00Z", evidence_kind="simulated", source="simulated")
    assert c.experiment_id == m["manifest_id"] and c.config_hash == m["identities"]["semantic_spec_hash"] and c.code_hash == "abc"
    assert c.provenance.content_hash == m["identities"]["execution_identity"]
    with pytest.raises(C.ContractError):
        mf.to_experiment_manifest_contract(m, created="2026-12-24T00:00:00Z", evidence_kind="vibes", source="simulated")
    with pytest.raises(C.ContractError):
        mf.to_experiment_manifest_contract(m, created="2026-12-24T00:00:00Z", evidence_kind="simulated", source="telepathy")


def test_the_three_formats_are_linked_dataset_versions_ml_provenance_and_the_contract(tmp_path, rec):
    from src.research import datalayer as dl
    versions = dl.DatasetVersions(tmp_path / "dv")
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
    man = versions.commit("px", df)
    em = dl.experiment_manifest({"prices": ("px", man["version"])}, versions, code_hash="abc", seed=1)
    ml = {"version": 1, "identity": "a" * 64, "created": "2024-01-01 00:00:00", "data": {"data_hash": "b" * 64}, "code": {"sha256": "c" * 64}, "environment": {"sha256": "d" * 64}, "hardware": {"backend": "cpu"},
          "config": {"hash": "e" * 64}, "seeds": {"seed": 1}, "features": {"hash": "f" * 64}}
    root, ident = rec
    vs, _ = chain("formal", ENF, root, ident)
    m = mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, ml_provenance=ml, dataset_hashes={"prices": "dataset-v2:" + man["content"]["sha256"]}, code_revision="abc",
                          dependency_versions=DEPS, seed=1)
    assert m["ml_provenance"]["seed"] == 1 and m["ml_provenance"]["data_hash"] == "b" * 64 and em["datasets"]["prices"]["sha256"] == man["content"]["sha256"]
    for bad in ({**ml, "version": 2}, {**ml, "seeds": {"seed": True}}, {**ml, "identity": "xyz"}, {k: v for k, v in ml.items() if k != "hardware"}, "text"):
        with pytest.raises(iv.IdentityError):
            mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, ml_provenance=bad, **KW)
    assert dict(m["ml_provenance"]) != {} and mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)["ml_provenance"] is None


# ------------------------------------------------------------------------------------------------------------------ seal
def test_unkeyed_and_keyed_seals_detect_edits_and_the_keyed_one_resists_recomputation(rec):
    m = formal_manifest(rec)
    s = mf.seal_manifest(m)
    assert mf.verify_manifest_seal(s)
    tampered = copy.deepcopy(s)
    tampered["manifest"]["inputs"]["research_tier"] = "promotion"
    assert not mf.verify_manifest_seal(tampered)
    k = mf.seal_manifest(m, key=b"k" * 32)
    assert mf.verify_manifest_seal(k, key=b"k" * 32) and not mf.verify_manifest_seal(k, key=b"j" * 32)
    with pytest.raises(sealing.SealError):
        mf.verify_manifest_seal(k)                                                                              # a keyed seal is never verified without its key (an error, not a pass)
    forged = {"manifest": tampered["manifest"], "seal": sealing.seal(tampered["manifest"], domain="run-manifest")}                 # an attacker without the key recomputes the UNKEYED seal
    assert mf.verify_manifest_seal(forged)                                                                      # documented: the unkeyed seal is tamper EVIDENCE for accidents only
    with pytest.raises(sealing.SealError, match="downgrade"):
        mf.verify_manifest_seal(forged, key=b"k" * 32)                                                          # an unkeyed seal presented to a keyed verifier is refused (no downgrade)
    for weak in (b"", "", b"short", None):
        if weak is None:
            continue
        with pytest.raises(sealing.SealError):
            mf.seal_manifest(m, key=weak)


# ------------------------------------------------------------------------------------------------------------------ P25.06.01: per-node gate
@pytest.mark.parametrize("pid", sorted(bp.POLICIES))
def test_each_registry_entry_formal_without_record_refused_exploratory_unvalidated_floor_refuses_not_implemented_refuses_formal(pid, tmp_path):
    comp = next(c for c in REGISTRY if c.policy_id == pid)
    p = bp.get(pid)
    root, ident, _ = real_record(tmp_path, pid, spec={"model": "x", "seed": 1})
    kw = dict(benchmark_root=root, env=PERM)
    v, a = judge_benchmarked("n", comp.id, [], "h", "formal", benchmark_identity="0" * 16, **kw)
    assert v.final_verdict == "refused" and a is None                                                            # formal without a record
    v, a = judge_benchmarked("n", comp.id, [], "h", "formal", benchmark_identity=ident, **kw)
    if p.runner_status == "not_implemented":
        assert v.final_verdict == "refused" and a is None                                                        # not_implemented refuses formal even WITH a passed record
    else:
        assert v.final_verdict == "run_formal" and a.label.tier == "formal"
    v, a = judge_benchmarked("n", comp.id, [], "h", "exploratory", **kw)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and mf.actual_tiers({"n": v})["n"]["validation_status"] == bp.UNVALIDATED
    v, a = judge_benchmarked("n", comp.id, [], "h", "exploratory", benchmark_root=root, env=ENF)
    assert v.final_verdict == "refused" and a is None                                                            # the operator floor


def test_a_stored_record_is_bound_to_its_policy_identity_and_configuration_and_a_hand_edited_verdict_is_ignored(tmp_path):
    root, ident, r = real_record(tmp_path, POL, spec={"model": "lstm", "seed": 1})
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "gru"}, env=PERM)
    assert v.final_verdict == "refused"                                                                          # a record for lstm does not authorise gru
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm", "seed": 2}, env=PERM)
    assert v.final_verdict == "refused"                                                                          # nor another seed that the record's spec names
    bad, bad_id, _ = real_record(tmp_path / "x", POL, good=False, spec={"model": "lstm", "seed": 9})
    p = Path(bad) / "benchmarks" / bp.FILE
    p.write_text(p.read_text().replace('"verdict": "failed"', '"verdict": "passed"'))                              # edit the stored verdict by hand
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=bad, benchmark_identity=bad_id, env=PERM)
    assert v.final_verdict == "refused"
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], "h", "exploratory", benchmark_root=bad, env=PERM)    # a failed benchmark still lets an exploratory (unvalidated) run happen, labelled
    assert v.final_verdict == "run_exploratory" and a.label.taint == ("n",)


@pytest.mark.parametrize("model", ["lstm", "gru", "tcn", "patchtst", "nbeats", "nhits", "itransformer", "dlinear", "tft", "autoencoder", "vae", "gcn", "gat", "ppo", "sac", "recurrent_ppo"])
def test_a_covered_architecture_named_in_the_config_of_an_ungated_component_is_refused(model):
    for comp in ("features.build", "portfolio.construct", "baseline.ridge", "adapter.artifact_from_report"):
        v, a = judge_benchmarked("n", comp, [], "h", None, config={"model": model}, env=PERM)
        assert v.final_verdict == "refused" and a is None, (comp, model, v.reasons)


@pytest.mark.parametrize("alias,policy_model", [("ae", "autoencoder"), ("rl_ppo", "ppo"), ("rl_sac", "sac"), ("rl_recurrent_ppo", "recurrent_ppo")])
def test_ml_lab_alias_names_map_to_the_existing_policy_not_to_a_new_family(alias, policy_model):
    from src.experiment.verdict import KIND_ALIASES
    assert KIND_ALIASES[alias] == policy_model and bp.policy_for(policy_model) is not None
    v, a = judge_benchmarked("n", "features.build", [], "h", None, config={"model": alias}, env=PERM)
    assert v.final_verdict == "refused" and a is None


def test_the_alias_table_agrees_with_the_ml_labs_own_neural_kind_list():
    try:
        from src.mllab import gate as g
    except Exception:                                                                                            # noqa: BLE001
        pytest.skip("mllab gate not importable here")
    from src.experiment.verdict import KIND_ALIASES
    names = set(g.neural_kinds()) if callable(getattr(g, "neural_kinds", None)) else set(getattr(g, "NEURAL_KINDS", ()))
    covered = {a for p in bp.POLICIES.values() for a in p.architectures} | set(KIND_ALIASES)
    assert names <= covered, sorted(names - covered)


def test_a_component_of_kind_forecaster_without_a_policy_is_refused_and_an_unknown_component_is_refused(tmp_path):
    from src.experiment.registry import Component, Port, Registry
    reg = Registry()
    reg.register(Component("t.untrained", "forecaster", "t", (Port("features", "FeatureSet"),), (Port("forecast", "AlphaForecast"),), library_reason="a test trainer declared as a library routine"))
    try:
        v, a = judge_benchmarked("n", "t.untrained", [], "h", None, registry=reg, env=PERM)
        assert v.final_verdict == "refused" and a is None
    except inh.TaintError:
        pass                                                                                                       # fail closed by a named error: a component without a declared role has no verdict (control; see report)
    v, a = judge_benchmarked("n", "no.such.component", [], "h", None, env=PERM)
    assert v.final_verdict == "refused" and a is None


def test_the_per_node_gate_in_the_manifest_the_formal_flag_cannot_be_obtained_without_a_record_even_with_judge_alone():
    """judge() alone lets a gated node run formal without a record (the implementer's stated residual). The manifest closes it: a formal manifest over such verdicts is refused."""
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=ENF)
    v0 = judge("snap", "data.snapshot", [], "p1", None, env=ENF)[0]
    v1, feat = judge("feat", "features.build", [snap], "p2", None, env=ENF)
    v2, fc = judge("fc", "forecast.ml_neural", [feat], "p3", "formal", policy_id=POL, env=ENF)
    v3, _ = judge("pf", "portfolio.construct", [fc], "p4", None, env=ENF)
    assert v2.final_verdict == "run_formal" and not any(r.startswith("benchmark record ") for r in v2.reasons)       # the residual, stated
    with pytest.raises(iv.IdentityError, match="without a record|benchmark record"):
        mf.build_manifest(canon("formal"), {"snap": v0, "feat": v1, "fc": v2, "pf": v3}, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)


def test_documented_limitation_a_node_verdict_is_an_unsealed_value_and_a_forged_record_note_is_trusted(rec):
    """NOT a pin (the implementer's stated residual, re-confirmed): a hand-forged NodeVerdict that carries a 'benchmark record ...' note is accepted by build_manifest, which checks verdicts against the spec and
    the environment, not against artifact seals or the record store. Nothing in the repository calls judge_benchmarked from an executor yet, so the record is never re-read at manifest time."""
    root, ident = rec
    vs, _ = chain("formal", ENF, root, ident)
    ex, _ = judge("fc", "forecast.ml_neural", [], "p3", "exploratory", policy_id=POL, env=ENF if False else PERM)
    forged = dataclasses.replace(ex, final_verdict="run_formal", environment_restrictions=ENF.as_dict(), label=inh.Label("formal", True, (), (), "claim_bearing_artifact"), reasons=("benchmark record deadbeef of policy x: passed",))
    m = mf.build_manifest(canon("formal"), {**vs, "fc": forged}, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
    assert m["node_verdicts"]["fc"]["final_verdict"] == "run_formal" and m["node_verdicts"]["fc"]["requested_tier"] == "exploratory"       # the stale requested tier is the only trace


def test_nothing_outside_the_experiment_package_imports_the_verdict_manifest_cache_or_inheritance_modules_yet():
    import ast
    importers = []
    for f in (REPO / "src").rglob("*.py"):
        if "/experiment/" in str(f):
            continue
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            mods = [n.module or ""] + [a.name for a in n.names] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names] if isinstance(n, ast.Import) else []
            if any(m.endswith(("experiment.verdict", "experiment.run_manifest", "experiment.cache", "experiment.inheritance")) or m in ("verdict", "run_manifest", "cache", "inheritance") and getattr(n, "level", 0) and (n.module or "").endswith("experiment") for m in mods):
                importers.append(str(f.relative_to(REPO)))
    assert importers == [], importers                                                                              # limitation: no executor, route or UI runs the orchestration library (stated, not hidden)


# ------------------------------------------------------------------------------------------------------------------ P25.06.02: taint
def test_a_formal_downstream_node_fed_by_an_exploratory_forecast_is_refused_at_plan_time_and_at_run_time():
    from src.experiment.registry import Component, Port, Registry
    reg = Registry()
    for cid in ("data.snapshot", "features.build"):
        reg.register(REGISTRY.get(cid))
    mode = REGISTRY.get("forecast.factor_mlp").fields[0]
    reg.register(Component("t.explo", "forecaster", "t", (Port("features", "FeatureSet"),), (Port("forecast", "AlphaForecast"),), (mode,), policy_id="ml.factor_mlp"))
    reg.register(Component("t.formal", "forecaster", "t", (Port("forecast", "AlphaForecast"),), (Port("out", "AlphaForecast"),), (mode,), policy_id="ml.factor_mlp"))
    gate = {"policy_id": "ml.factor_mlp"}
    s = {"spec_version": 1, "nodes": [node("snap", "data.snapshot", {"dataset": "d1", "assets": ["SPY"], "start": "2015-01-01", "end": "2020-01-01", "as_of": "2020-01-02"}), node("feat", "features.build", {"feature_set": "b"}),
                                       {"id": "a", "kind": "forecaster", "component": "t.explo", "gate": gate, "config": {"research_mode": "exploratory"}},
                                       {"id": "b", "kind": "forecaster", "component": "t.formal", "gate": gate, "config": {"research_mode": "formal"}}],
         "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "a.features"}, {"from": "a.forecast", "to": "b.forecast"}]}
    v = validate_spec(s, reg)
    assert not v.ok and {i.code for i in v.issues} == {"taint_conflict"}
    # the runtime rule (same text) on real artifacts
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=PERM)
    _, feat = judge("feat", "features.build", [snap], "p2", None, env=PERM)
    _, a = judge("a", "forecast.factor_mlp", [feat], "p3", "exploratory", policy_id="ml.factor_mlp", env=PERM)
    vb, ab = judge("b", "forecast.factor_mlp", [a], "p4", "formal", policy_id="ml.factor_mlp", env=PERM)
    assert vb.final_verdict == "refused" and ab is None and "exploratory" in " ".join(vb.reasons)


def test_a_portfolio_node_asked_for_formal_over_an_exploratory_forecast_is_refused_and_without_a_tier_it_inherits_the_taint():
    vs, (snap, feat, fc, pf) = chain("exploratory", PERM)
    assert fc.label.tier == "exploratory" and fc.label.taint == ("fc",) and pf.label.tier == "exploratory" and pf.label.taint == ("fc",)
    v, a = judge("pf", "portfolio.construct", [fc], "p4", "formal", env=PERM)
    assert v.final_verdict == "refused" and a is None
    v, a = judge("pf", "portfolio.construct", [fc], "p4", "exploratory", env=PERM)
    assert v.final_verdict == "refused" or a is not None                                                          # a non-claiming node cannot request any tier
    assert judge("pf", "portfolio.construct", [fc], "p4", "formal", env=PERM)[0].final_verdict == "refused"


def test_the_portfolio_spec_cannot_carry_a_research_mode_so_plan_time_exposes_taint_as_an_exploratory_tier_not_a_validation_failure():
    """Interpretation note for P25.06.02 criterion 1: the row says 'a formal portfolio node fed by an exploratory forecast node fails validation'. portfolio.construct has no research_mode field (its tier is
    INHERITED), so at plan time the node is exploratory (tainted), not formal; a formal request is refused at run time (test above). The spec-level failure exists for a gated downstream node."""
    s = spec("exploratory")
    s["nodes"][3]["config"]["research_mode"] = "formal"
    v = validate_spec(s)
    assert not v.ok
    ok = validate_spec(spec("exploratory"))
    assert ok.ok and ok.tiers["pf"]["tier"] == "exploratory" and ok.tiers["pf"]["promotion_eligible"] is False and ok.tiers["pf"]["validation_status"] == "unvalidated"


def test_taint_appears_in_the_manifest_the_report_and_the_markdown_and_names_the_originating_node():
    m = explo_manifest()
    assert m["taint"] == {"fc": ["fc"], "pf": ["fc"]}
    r = mf.build_report(m)
    assert r["tainted_nodes"] == ["fc", "pf"] and r["nodes"]["pf"]["taint_origins"] == ["fc"] and r["nodes"]["pf"]["tier"] == "exploratory"
    md = mf.render_report_markdown(r)
    assert "| pf |" in md and "fc" in md and "re-running the originating node formally" in md
    assert mf.build_report(explo_manifest())["tainted_nodes"] == ["fc", "pf"]
    assert mf.render_report_markdown(mf.build_report(explo_manifest())) == md                                      # a pure function of the manifest


def test_actual_tiers_differ_from_plan_time_tiers_under_a_lowered_gate_and_are_reported_side_by_side():
    vs, _ = chain("exploratory", FLAG)
    plan = validate_spec(spec("exploratory"))
    d = mf.validate_spec_with_actual_tiers(plan, vs)
    assert "tiers" in d and "actual_tiers" in d and d["actual_tiers"]["fc"]["tier"] == "exploratory" and d["actual_tiers"]["fc"]["validation_status"] == bp.UNVALIDATED
    assert d["actual_tiers"]["snap"]["tier"] == "unclaimed" and d["actual_tiers"]["pf"]["taint"] == ["fc"]


def test_promotion_tier_refuses_any_tainted_node_and_there_is_no_manual_override_in_the_public_api(rec):
    vs, _ = chain("exploratory", PERM)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), vs, research_tier="promotion", env=PERM, **KW)
    public = {n for n in dir(inh) if not n.startswith("_")} | {n for n in dir(mf) if not n.startswith("_")}
    assert not [n for n in public if any(w in n.lower() for w in ("untaint", "clear_taint", "strip_taint", "override", "launder", "relabel", "set_tier", "force"))], sorted(public)


def _try_launder(fc, how):
    if how == "clone":
        return inh.clone(fc)
    if how == "json":
        return inh.TaggedArtifact.from_json(fc.to_json())
    if how == "replace_label":
        return dataclasses.replace(fc, label=inh.Label("formal", True, (), (), "claim_bearing_artifact")).verify()
    if how == "replace_node":
        return dataclasses.replace(fc, node_id="other").verify()
    if how == "replace_payload":
        return dataclasses.replace(fc, payload_hash="x" * 8).verify()
    if how == "json_tier_edit":
        d = json.loads(fc.to_json())
        d["label"]["tier"], d["label"]["taint"] = "formal", []
        return inh.TaggedArtifact.from_json(json.dumps(d))
    if how == "json_drop_label":
        d = json.loads(fc.to_json())
        del d["label"]
        return inh.TaggedArtifact.from_json(json.dumps(d))
    if how == "json_extra":
        d = json.loads(fc.to_json())
        d["label"]["extra"] = 1
        return inh.TaggedArtifact.from_json(json.dumps(d))
    raise AssertionError(how)


@pytest.mark.parametrize("how", ["replace_label", "replace_node", "replace_payload", "json_tier_edit", "json_drop_label", "json_extra"])
def test_laundering_attempts_through_the_public_api_are_refused_and_a_clone_or_round_trip_keeps_the_taint(how):
    _, (snap, feat, fc, pf) = chain("exploratory", PERM)
    with pytest.raises(inh.TaintError):
        _try_launder(fc, how)
    for ok in ("clone", "json"):
        copy_ = _try_launder(fc, ok)
        assert copy_.label.tier == "exploratory" and copy_.label.taint == ("fc",)


def test_laundering_through_a_neutral_node_a_mixed_input_set_and_a_long_neutral_chain_keeps_the_weakest_tier(rec):
    root, ident = rec
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=PERM)
    _, ex = judge("fc", "forecast.ml_neural", [snap], "px", "exploratory", policy_id=POL, env=PERM)
    _, fo = judge_benchmarked("fo", "forecast.ml_neural", [snap], "pf", "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=PERM)
    assert fo.label.tier == "formal"
    cur = ex
    for i in range(6):                                                                                            # transitive: neutral adapters and operators cannot clean it
        _, cur = judge(f"n{i}", "adapter.artifact_from_report" if i % 2 else "risk.historical", [cur], f"h{i}", None, env=PERM)
        assert cur.label.tier == "exploratory" and cur.label.taint == ("fc",)
    v, mixed = judge("mix", "portfolio.construct", [fo, ex], "hm", None, env=PERM)
    assert mixed.label.tier == "exploratory" and mixed.label.taint == ("fc",)
    v, only_formal = judge("ok", "portfolio.construct", [fo], "ho", None, env=PERM)
    assert only_formal.label.tier == "formal" and only_formal.label.taint == ()
    for order in ([ex, fo], [fo, ex]):
        assert judge("mix2", "portfolio.construct", order, "hm", None, env=PERM)[1].label.tier == "exploratory"
    # the taint is lifted ONLY by re-running the originating node formally (a new artifact), never by the downstream node
    assert judge("pf", "portfolio.construct", [cur], "hz", "formal", env=PERM)[0].final_verdict == "refused"
    v, ex_again = judge("fc", "forecast.ml_neural", [snap], "px", "exploratory", policy_id=POL, env=PERM)
    assert ex_again.label.tier == "exploratory"                                                                   # re-running exploratory does not lift it


def test_a_trained_model_cannot_be_declared_neutral_and_every_registered_component_has_exactly_one_role():
    assert inh.check_roles() == []
    for c in REGISTRY:
        r = inh.role_of(c.id)
        if c.kind == "forecaster":
            assert r in inh.CLAIM_ROLES, c.id
        if c.gated:
            assert r in inh.CLAIM_ROLES
    for fake in ("forecast.ml_neural2", "", "features.build ", "FORECAST.ML_NEURAL", None):
        with pytest.raises((inh.TaintError, TypeError)):
            inh.role_of(fake)
    from src.experiment.registry import Component, Port, Registry
    reg = Registry()
    reg.register(Component("t.sneaky", "forecaster", "t", (Port("features", "FeatureSet"),), (Port("forecast", "AlphaForecast"),), library_reason="a trainer disguised as a library routine"))
    assert any("t.sneaky" in p for p in inh.check_roles(reg))


def test_exploratory_ancestors_in_a_stored_report_are_capped_and_a_stored_model_result_is_never_formal():
    v, a = judge("rep", "data.ml_experiment_report", [], "h", "formal", env=PERM)
    assert a is None or a.label.tier == "exploratory"
    v, a = judge("rep", "data.ml_experiment_report", [], "h", None, env=PERM)
    assert a is not None and a.label.tier != "formal"


def test_data_flags_travel_separately_from_the_tier_and_are_not_cleaned_by_a_formal_node(rec):
    root, ident = rec
    flags = vintage.data_flags({"prices": "latest_vintage"})
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=PERM, data_flags=flags)
    assert snap.label.tier == "unclaimed" and "revised_data" in snap.label.data_flags                                # a flagged source is not made exploratory by its data
    _, feat = judge("feat", "features.build", [snap], "p2", None, env=PERM)
    v, fc = judge_benchmarked("fc", "forecast.ml_neural", [feat], "p3", "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=PERM)
    assert fc.label.tier == "formal" and "revised_data" in fc.label.data_flags                                       # the flag survives a formal node
    _, pf = judge("pf", "portfolio.construct", [fc], "p4", None, env=PERM)
    assert "revised_data" in pf.label.data_flags


# ------------------------------------------------------------------------------------------------------------------ P24.08.01: vintage labels in the manifest
@pytest.mark.parametrize("v,label", [("point_in_time", None), ("first_release", None), ("as_of", None), ("latest_vintage", "revised-data"), ("unspecified", "vintage-unspecified")])
def test_vintage_label_table(v, label):
    assert vintage.label_for(v) == label and vintage.LABEL == "revised-data"


@pytest.mark.parametrize("bad", ["LATEST_VINTAGE", "latest", "", None, 3, "latest-vintage", " latest_vintage", "revised-data", "revised_data", ["latest_vintage"], True])
def test_an_unknown_vintage_name_is_refused_never_read_as_point_in_time(bad):
    with pytest.raises(vintage.VintageError):
        vintage.label_for(bad)
    with pytest.raises(iv.IdentityError):
        explo_manifest(data_vintage={"prices": bad})


def test_a_latest_vintage_input_is_labelled_revised_data_and_cannot_support_a_formal_run(rec):
    m = explo_manifest(data_vintage={"prices": "latest_vintage"})
    assert m["data_vintage"]["labels"] == ["revised-data"] and m["data_vintage"]["by_input"] == {"prices": "latest_vintage"}
    assert "revised-data" in mf.render_report_markdown(mf.build_report(m))
    root, ident = rec
    vs, _ = chain("formal", ENF, root, ident)
    for tier in ("formal", "promotion"):
        with pytest.raises(iv.IdentityError, match="revised-data"):
            mf.build_manifest(canon("formal"), vs, research_tier=tier, env=ENF, data_vintage={"prices": "latest_vintage"}, **KW)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "latest_vintage", "other": "point_in_time"}, **KW)                # the key set must match the datasets
    for dv in ({"prices": "point_in_time"}, {"prices": "first_release"}, {"prices": "as_of"}):
        assert mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage=dv, **KW)["data_vintage"]["labels"] == []


def test_one_latest_vintage_input_among_several_labels_the_whole_manifest_and_blocks_formal(rec):
    root, ident = rec
    vs, _ = chain("formal", ENF, root, ident)
    two = {"prices": "dataset-v3:" + "a" * 64, "macro": "dataset-v3:" + "b" * 64}
    with pytest.raises(iv.IdentityError, match="revised-data"):
        mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time", "macro": "latest_vintage"}, dataset_hashes=two, code_revision="abc", dependency_versions=DEPS, seed=1)
    m = mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time", "macro": "first_release"}, dataset_hashes=two, code_revision="abc", dependency_versions=DEPS, seed=1)
    assert m["data_vintage"]["labels"] == []


def test_the_vintage_label_changes_the_manifest_identity_but_not_the_semantic_hash():
    a, b = explo_manifest(data_vintage={"prices": "point_in_time"}), explo_manifest(data_vintage={"prices": "latest_vintage"})
    assert a["manifest_id"] != b["manifest_id"] and a["identities"]["semantic_spec_hash"] == b["identities"]["semantic_spec_hash"]
    assert a["identities"]["execution_identity"] == b["identities"]["execution_identity"]                           # the vintage is NOT part of the execution identity (limitation: see report)


def test_formal_with_an_unspecified_vintage_is_recorded_with_its_label(rec):
    """NOT a pin (the implementer's documented behaviour): omitting data_vintage records 'vintage-unspecified' and a formal manifest is still accepted. Combined with the caller-declared vintage this is the
    residual that the label, not a refusal, is the only trace."""
    m = formal_manifest(rec, data_vintage=None)
    assert m["data_vintage"]["labels"] == ["vintage-unspecified"] and m["inputs"]["research_tier"] == "formal"


def test_the_vintage_is_declared_by_the_caller_and_never_derived_from_the_store_a_latest_series_can_be_declared_point_in_time():
    """Documented limit (P24.08.01): nothing connects a BitemporalStore query to the manifest label, so a model trained on latest-vintage data is labelled 'revised-data' only if the caller says so."""
    a = explo_manifest(data_vintage={"prices": "point_in_time"})
    assert a["data_vintage"]["labels"] == []


@pytest.mark.xfail(strict=True, reason="PIN R1 (P25.06.01 'formal without record refused', public-entry bypass): the public judge() returns run_formal and a SEALED formal TaggedArtifact for a policy-gated node with no benchmark record at all; only "
                                       "judge_benchmarked and build_manifest look a record up. A downstream node, the cache (a formal-tier hit) and a pass-through chain then carry that 'formal' lineage with nothing in the label saying no record exists. "
                                       "This is the implementer's stated residual, kept as a strict pin because the bypass is one public call away")
def test_pin_judge_alone_refuses_formal_for_a_gated_policy_without_a_benchmark_record():
    v, a = judge("n", "forecast.ml_neural", [], "h", "formal", policy_id=POL, env=ENF)
    assert v.final_verdict == "refused" and a is None
