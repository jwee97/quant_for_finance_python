"""INDEPENDENT VERIFICATION round 6 (P25.06.01): explicit exploratory resolution of untiered gated nodes, transitive ``untiered_lineage`` flag, trivial seal keys, retirement re-pins.
The verifier wrote none of the code. Synthetic data; real stored benchmark records on temp roots; no network; no holdout.

Strict-xfail pins (PIN T6-*) record defects found at the tip under test; when the code is fixed they XPASS (strict) and the decorator must be removed by the next verifier, never the assertion edited.
Strict-xfail RESIDUAL tests (R6-*) record documented limits that are NOT verdict-driving."""
from __future__ import annotations

import dataclasses
import hashlib
import hmac
import itertools
import os
import pathlib
import re

import numpy as np
import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, validate_spec
from src.experiment import cache as cc
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment.nodes import judge_spec
from src.experiment.verdict import (EnvironmentRestrictions, VerdictSealError, _verdict_bytes, judge, judge_benchmarked, seal_verdict, verify_verdict_seal)
from src.ml.deep import integrity
from tests.phase2_v3_helpers import ENF, FLAG, PERM, POL, real_record
from tests.test_verify_phase2_temporal_v3_manifest import KW, canon, chain, node, rec  # noqa: F401  (rec is a fixture)

REPO = pathlib.Path(__file__).resolve().parents[1]
VARIED = "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41"
ENVS = {"enforce": ENF, "unset": PERM, "flag": FLAG}
GATED = sorted((c, REGISTRY.get(c).policy_id) for c in REGISTRY.ids() if REGISTRY.get(c).gated)
NEUTRAL = ["features.build", "risk.historical", "adapter.artifact_from_report", "adapter.manifest_from_experiment"]


def h(c):
    return "artifact-v1:" + c * 64


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()


def legacy_untiered(env=ENF, node_id="lg"):
    v, a = judge(node_id, "portfolio.construct", [], h("a"), None, env=env)
    assert v.final_verdict == "run_unclaimed" and a.label.tier == "unclaimed" and a.label.role == "claim_bearing_artifact" and inh.UNTIERED_FLAG in a.label.data_flags
    return a


# ------------------------------------------------------------------------------------------------ T5-V1 (retained pin, decorator removed by the implementer: run it again here, unedited)
@pytest.mark.parametrize("env_name", list(ENVS))
@pytest.mark.parametrize("comp,pid", GATED)
def test_every_gated_component_without_a_tier_gets_the_explicit_exploratory_status_or_a_refusal(comp, pid, env_name):
    env = ENVS[env_name]
    v, a = judge_benchmarked("n", comp, [], h("a"), None, env=env)
    v2, a2 = judge_benchmarked("n", comp, [], h("a"), "exploratory", env=env)
    assert v.final_verdict == v2.final_verdict
    assert v.final_verdict in ("refused", "run_exploratory") and v.seal is None
    assert any("explicit exploratory status" in r for r in v.reasons)
    if env_name == "enforce":
        assert v.refused and a is None
    else:
        assert a.label.tier == "exploratory" and comp.split(".")[0] and "n" in a.label.taint and a.label == a2.label
    # judge() (not benchmarked) agrees
    v3, a3 = judge("n", comp, [], h("a"), None, env=env)
    assert v3.final_verdict == v.final_verdict


@pytest.mark.parametrize("env_name", list(ENVS))
@pytest.mark.parametrize("comp,pid", GATED)
def test_every_gated_component_formal_without_a_record_is_refused_and_exploratory_is_unvalidated_and_floor_refuses(comp, pid, env_name):
    env = ENVS[env_name]
    for kw in ({}, {"benchmark_root": "/nonexistent", "benchmark_identity": "x"}):
        v, a = judge_benchmarked("n", comp, [], h("a"), "formal", env=env, **kw)
        assert v.refused and a is None and v.seal is None
    v, a = judge_benchmarked("n", comp, [], h("a"), "exploratory", env=env)
    if env_name == "enforce":
        assert v.refused
    else:
        assert v.final_verdict == "run_exploratory" and mf.actual_tiers({"n": v})["n"]["validation_status"] == bp.UNVALIDATED


@pytest.mark.parametrize("comp,pid", GATED)
def test_not_implemented_policies_refuse_formal_even_with_a_stored_passing_record(comp, pid):
    root, ident, _ = real_record(pid=pid, spec={"model": bp.get(pid).architectures[0], "seed": 1})
    v, a = judge_benchmarked("n", comp, [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": bp.get(pid).architectures[0]}, env=ENF)
    if bp.get(pid).runner_status == "not_implemented":
        assert v.refused and a is None and v.seal is None
    else:
        assert v.final_verdict == "run_formal" and verify_verdict_seal(v)


def test_the_coverage_of_the_registry_is_complete():
    assert sorted(p for _, p in GATED) == sorted(bp.POLICIES) and len(GATED) == 11


# ------------------------------------------------------------------------------------------------ requested_tier matrix on gated and ungated nodes
class _Sub(str):
    pass


class _Once(str):
    n = 0

    def __eq__(self, o):
        _Once.n += 1
        return _Once.n == 1 and str.__eq__(self, o)
    __hash__ = str.__hash__


TIER_VALUES = [None, "", "None", "none", "formal ", "  FORMAL", " FORMAL", "Formal", "exploratory ", "EXPLORATORY", "\uff46ormal", "formal\u200b", "formal\x00", True, False, 0, 1, np.str_("formal"), np.str_("exploratory"),
               np.bool_(True), b"formal", ["formal"], ("formal",), _Sub("formal"), _Sub("exploratory"), _Once("formal"), np.float64(1), float("nan"), "library", "promotion"]
GARBAGE_ENVS = {"ENFORCE": "ENFORCE", "empty": "", "space": "enforce ", "off": "off", "1": "1"}


@pytest.mark.parametrize("comp", ["forecast.ml_neural", "forecast.tsfm", "portfolio.construct", "baseline.naive", "features.build", "data.snapshot", "data.ml_experiment_report"])
@pytest.mark.parametrize("fn", [judge, judge_benchmarked])
def test_tier_value_matrix_never_gives_a_gated_node_formal_or_unclaimed_and_never_certifies_under_a_lowered_or_invalid_gate(comp, fn):
    gated = REGISTRY.get(comp).gated
    envs = {**ENVS, **{k: EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": v}) for k, v in GARBAGE_ENVS.items()}}
    for en, env in envs.items():
        for val in TIER_VALUES:
            _Once.n = 0
            v, a = fn("n", comp, [], h("a"), val, env=env)
            if gated:
                assert v.final_verdict != "run_formal" and v.final_verdict != "run_unclaimed", (en, repr(val), v.final_verdict)
            if v.final_verdict == "run_formal":
                assert en in ("enforce", "unset") and verify_verdict_seal(v)
            if en in GARBAGE_ENVS:
                assert v.final_verdict in ("refused", "run_unclaimed") and (v.final_verdict == "run_unclaimed") == (not REGISTRY.get(comp).gated and inh.role_of(comp) not in inh.CLAIM_ROLES and val is None), (en, repr(val), v.final_verdict)
            if en == "enforce" and gated:
                assert v.final_verdict == "refused"
            if a is not None:
                assert {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict] == a.label.tier or comp == "data.ml_experiment_report"


def test_unknown_or_malformed_policy_ids_never_produce_a_verdict_and_never_unlock_a_gated_node():
    for pid in ("nope", "", 5, ["x"]):
        for tier in (None, "formal", "exploratory"):
            for comp in ("forecast.ml_neural", "forecast.graph"):
                try:
                    v, a = judge("n", comp, [], h("a"), tier, policy_id=pid, env=PERM)
                except (ValueError, TypeError):
                    continue                                                                         # an exception is a refusal that produces no verdict and no artifact
                assert v.final_verdict != "run_formal" and a is None or v.final_verdict == "run_exploratory"
    v, a = judge("n", "forecast.graph", [], h("a"), "formal", policy_id="ml.forward_return.neural", env=ENF)    # a caller-supplied implemented policy cannot unlock a not_implemented component
    assert v.refused and a is None


def test_a_node_id_colliding_with_a_taint_id_or_the_untiered_flag_name_changes_nothing():
    _, ex = judge_benchmarked("fc", "forecast.ml_neural", [], h("e"), "exploratory", env=PERM)
    for nid in ("fc", inh.UNTIERED_FLAG, "formal", "exploratory", "unclaimed"):
        v, a = judge(nid, "portfolio.construct", [ex], h("d"), "formal", env=PERM)
        assert v.refused and a is None
        v, a = judge(nid, "portfolio.construct", [ex], h("d"), None, env=PERM)
        assert a.label.tier == "exploratory" and a.label.taint == ("fc",)
    lg = legacy_untiered(PERM, node_id=inh.UNTIERED_FLAG)
    assert inh.UNTIERED_FLAG in lg.label.data_flags
    v, a = judge("x", "portfolio.construct", [lg, ex], h("d"), "formal", env=PERM)
    assert v.refused and a is None


# ------------------------------------------------------------------------------------------------ T5-V2 original attack in every form still reachable
@pytest.mark.parametrize("kind", NEUTRAL)
@pytest.mark.parametrize("depth", [1, 2, 3, 6])
@pytest.mark.parametrize("env_name", ["enforce", "unset"])
def test_a_legacy_ungated_unclaimed_claim_bearing_producer_never_reaches_a_formal_consumer_through_neutral_nodes(kind, depth, env_name):
    env = ENVS[env_name]
    cur = legacy_untiered(env)
    for d in range(depth):
        v, cur = judge(f"m{d}", kind, [cur], h(str(d)), None, env=env)
        assert cur is not None and inh.UNTIERED_FLAG in cur.label.data_flags
    for tier in ("formal",):
        v2, a2 = judge("pf", "portfolio.construct", [cur], h("f"), tier, env=env)
        assert v2.refused and a2 is None and v2.seal is None
    # round trips do not clean it
    for art in (inh.TaggedArtifact.from_json(cur.to_json()), inh.clone(cur)):
        v2, a2 = judge("pf", "portfolio.construct", [art], h("f"), "formal", env=env)
        assert v2.refused and a2 is None


@pytest.mark.parametrize("comp,pid", GATED)
@pytest.mark.parametrize("kind", NEUTRAL[:3])
def test_an_implicitly_exploratory_gated_node_never_reaches_a_formal_consumer_through_neutral_nodes(comp, pid, kind):
    v, cur = judge_benchmarked("fc", comp, [], h("a"), None, env=PERM)
    assert cur.label.tier == "exploratory"
    for d in range(3):
        v, cur = judge(f"m{d}", kind, [cur], h(str(d)), None, env=PERM)
        assert cur.label.tier == "exploratory" and "fc" in cur.label.taint
    for env in (PERM, ENF, FLAG):
        v2, a2 = judge("pf", "portfolio.construct", [cur], h("f"), "formal", env=env)
        assert v2.refused and a2 is None and v2.seal is None
    v3, a3 = judge("pf", "portfolio.construct", [cur], h("f"), None, env=ENF)            # the floor refuses the exploratory lineage
    assert v3.refused


def test_a_gated_formal_request_over_an_untiered_input_is_refused_even_with_a_valid_record(rec):
    root, ident = rec
    lg = legacy_untiered(ENF)
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [lg], h("c"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    assert v.refused and a is None and v.seal is None
    _, snap = judge("snap", "data.snapshot", [], h("0"), None, env=ENF)
    _, feat = judge("feat", "features.build", [lg], h("1"), None, env=ENF)
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [snap, feat], h("c"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    assert v.refused and a is None
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [snap], h("c"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)    # control
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)


def test_a_formal_gated_lineage_through_neutral_nodes_still_reaches_a_formal_consumer_positive_control(rec):
    root, ident = rec
    _, snap = judge("snap", "data.snapshot", [], h("0"), None, env=ENF)
    v, fc = judge_benchmarked("fc", "forecast.ml_neural", [snap], h("c"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    cur = fc
    for kind in NEUTRAL[:3]:
        _, cur = judge("m" + kind, kind, [cur], h("m"), None, env=ENF)
        assert inh.UNTIERED_FLAG not in cur.label.data_flags and cur.label.tier == "formal"
    v, a = judge("pf", "portfolio.construct", [cur], h("f"), "formal", env=ENF)
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)


def test_a_legacy_label_with_role_claim_bearing_and_not_claim_bearing_is_refused_for_formal_without_the_flag():
    """A hand-built legacy label (valid unkeyed seal) without the data flag: judge() still refuses formal over it (role rule)."""
    lab = inh.Label("unclaimed", False, (), (), "claim_bearing_artifact")
    art = inh.TaggedArtifact(h("a"), "old", lab, inh._seal(h("a"), "old", lab))
    v, a = judge("pf", "portfolio.construct", [art], h("d"), "formal", env=ENF)
    assert v.refused and a is None
    # derive_output adds the flag so a neutral node downstream is flagged too
    _, nb = judge("m", "features.build", [art], h("m"), None, env=ENF)
    assert inh.UNTIERED_FLAG in nb.label.data_flags
    v, a = judge("pf", "portfolio.construct", [nb], h("d"), "formal", env=ENF)
    assert v.refused and a is None


def test_the_manifest_refuses_formal_and_promotion_over_a_flagged_node_and_over_an_untiered_gated_trainer(rec):
    root, ident = rec
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=ENF)
    v_snap = judge("snap", "data.snapshot", [], "p1", None, env=ENF)[0]
    v_feat, feat = judge("feat", "features.build", [snap], "p2", None, env=ENF)
    v_fc, fcart = judge_benchmarked("fc", "forecast.ml_neural", [feat], "p3", "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    v_pf, _ = judge("pf", "portfolio.construct", [fcart], "p4", "formal", env=ENF)
    ok = {"snap": v_snap, "feat": v_feat, "fc": v_fc, "pf": v_pf}
    for tier in ("formal", "promotion"):
        mf.build_manifest(canon("formal"), ok, research_tier=tier, env=ENF, data_vintage={"prices": "point_in_time"}, **KW)             # control
    flagged = dataclasses.replace(v_feat, label=inh.Label("unclaimed", False, (), (inh.UNTIERED_FLAG,), v_feat.label.role))
    for tier in ("formal", "promotion"):
        with pytest.raises(Exception, match="untiered_lineage"):
            mf.build_manifest(canon("formal"), {**ok, "feat": flagged}, research_tier=tier, env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
    vs, _ = chain("exploratory", PERM)                                            # an implicitly exploratory trainer cannot support a formal manifest either
    with pytest.raises(Exception, match="not run_formal"):
        mf.build_manifest(canon("exploratory"), vs, research_tier="formal", env=PERM, data_vintage={"prices": "point_in_time"}, **KW)


def test_the_flag_is_not_removable_by_a_caller_and_data_flags_only_add():
    lg = legacy_untiered(PERM)
    _, n = judge("m", "features.build", [lg], h("m"), None, env=PERM, data_flags=("synthetic",))
    assert inh.UNTIERED_FLAG in n.label.data_flags and "synthetic" in n.label.data_flags
    v, a = judge("m", "features.build", [lg.to_json()], h("m"), None, env=PERM)             # a serialised artifact is not a labelled artifact
    assert v.refused and a is None
    lab = dataclasses.replace(lg.label, data_flags=())
    forged = inh.TaggedArtifact(lg.payload_hash, lg.node_id, lab, lg.seal)         # label swapped, seal kept
    v, a = judge("pf", "portfolio.construct", [forged], h("d"), "formal", env=PERM)
    assert v.refused and a is None


def test_the_cache_round_trip_keeps_exploratory_status_and_the_flag(tmp_path):
    payload = {"w": [1.0, 2.0]}
    ph = cc._payload_hash(payload)
    from tests.test_verify_phase2_temporal_v3_cache import BASE
    from src.experiment import identity_v2 as iv
    key = iv.execution_identity(**BASE)
    v, fc = judge_benchmarked("fc", "forecast.ml_neural", [], ph, None, env=PERM)
    v2, lg = judge("lg", "portfolio.construct", [], ph, None, env=PERM)
    for root in (None, tmp_path / "c"):
        c = cc.ArtifactCache(root)
        for art in (fc, lg):
            k = c.put(key, payload, art)
            _, got = c.get(k, env=PERM)
            assert got.label == art.label
            v3, a3 = judge("pf", "portfolio.construct", [got], h("d"), "formal", env=PERM)
            assert v3.refused and a3 is None


def test_a_stored_report_neutral_chain_and_baselines_never_reach_formal_consumers():
    for comp in ("data.ml_experiment_report", "baseline.naive", "baseline.ridge", "baseline.persistence"):
        for tier in (None, "exploratory", "formal"):
            v, a = judge("rep", comp, [], h("a"), tier, env=PERM)
            if a is None:
                continue
            cur = a
            for kind in NEUTRAL[:3]:
                _, cur = judge("m", kind, [cur], h("m"), None, env=PERM)
                assert cur is None or cur.label.tier in ("exploratory", "formal", "unclaimed")
            if cur is None:
                continue
            assert cur.label.tier == "exploratory"
            v2, a2 = judge("pf", "portfolio.construct", [cur], h("f"), "formal", env=PERM)
            assert v2.refused and a2 is None


def test_a_component_missing_from_the_registry_never_gets_a_verdict_or_an_artifact():
    with pytest.raises(inh.TaintError):
        judge("x", "forecast.not_registered", [], h("a"), "formal", env=PERM)
    v, a = judge_benchmarked("x", "forecast.not_registered", [], h("a"), "formal", env=PERM)
    assert v.refused and a is None
    v, a = judge_benchmarked("x", "forecast.not_registered", [], h("a"), None, env=PERM)
    assert v.refused and a is None
    cs = canon("exploratory")
    cs2 = {**cs, "nodes": [dict(n, component="forecast.not_registered") if n["id"] == "fc" else n for n in cs["nodes"]]}
    vs, arts = judge_spec(cs2, payload_hashes={n["id"]: h("a") for n in cs["nodes"]}, env=PERM)
    assert vs["fc"].refused and arts["fc"] is None and vs["pf"].refused


def test_judge_spec_judge_and_judge_benchmarked_agree_node_by_node(rec):
    root, ident = rec
    for mode, env in (("exploratory", PERM), ("exploratory", ENF), ("formal", ENF), ("formal", PERM), ("formal", FLAG)):
        cs = canon(mode)
        ph = {n["id"]: h("a") for n in cs["nodes"]}
        vs, arts = judge_spec(cs, payload_hashes=ph, benchmark_root=root, benchmark_identities={"fc": ident}, env=env)
        for nid, v in vs.items():
            assert (v.final_verdict == "refused") == (arts[nid] is None)
            if arts[nid] is not None:
                assert {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict] == arts[nid].label.tier
        if mode == "formal" and env is ENF:
            assert vs["fc"].final_verdict == "run_formal" and vs["pf"].final_verdict == "run_formal"
        if mode == "exploratory" and env is ENF:
            assert vs["fc"].refused and vs["pf"].refused
        # the same nodes judged by hand
        _, snap = judge("snap", "data.snapshot", [], ph["snap"], None, env=env)
        assert vs["snap"].final_verdict == judge("snap", "data.snapshot", [], ph["snap"], None, env=env)[0].final_verdict


def test_a_stored_report_under_a_lowered_gate_is_refused_for_formal_control():
    v, a = judge("rep", "data.ml_experiment_report", [], h("a"), "formal", env=FLAG)
    assert v.refused and a is None


def test_the_node_matrix_has_no_verdict_label_disagreement_except_the_stored_report_pin():
    """Every registered component x tier x environment x single input: the verdict's final tier equals the artifact's label tier (data.ml_experiment_report excluded; see PIN T6-V1)."""
    pool = {}
    for en, env in ENVS.items():
        for comp in REGISTRY.ids():
            for t in (None, "formal", "exploratory"):
                v, a = judge(f"x{comp}{t}", comp, [], h("c"), t, env=env)
                if a is not None:
                    pool[(en, comp, t)] = a
    bad = []
    for (en, pc, pt), art in pool.items():
        env = ENVS[en]
        for comp in REGISTRY.ids():
            if comp == "data.ml_experiment_report":
                continue
            for t in (None, "formal", "exploratory"):
                try:
                    v, a = judge("n", comp, [art], h("d"), t, env=env)
                except inh.TaintError:
                    continue
                if a is not None and {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict] != a.label.tier:
                    bad.append((en, pc, pt, comp, t, v.final_verdict, a.label.tier))
    assert not bad, bad[:5]


# ------------------------------------------------------------------------------------------------ PINS
STORED = "data.ml_experiment_report"


@pytest.mark.xfail(strict=True, reason="PIN T6-V1: the stored-report component (data.ml_experiment_report, role claim_bearing_artifact, STORED_CLAIM_CEILING exploratory) gets a SEALED run_formal verdict for requested_tier='formal' (and run_formal / run_unclaimed for "
                                       "None) while derive_output labels its artifact EXPLORATORY and tainted by its own id: the verdict and the label it was judged with disagree. _judge applies the exploratory ceiling to baselines (inh.baseline_ceiling) "
                                       "but never to STORED_CLAIM_CEILING. Consequence: under the operator floor (enforce) an exploratory (unvalidated) stored model result is produced with a run_formal verdict that the floor should have refused, "
                                       "and build_manifest(research_tier='formal') accepts it (manifest says formal, taint recorded, actual_tiers says exploratory/unvalidated). Expected: a stored report can be at most exploratory in the verdict too "
                                       "(refused under the floor, run_exploratory otherwise, never run_formal).")
@pytest.mark.parametrize("env_name,tier", [("enforce", "formal"), ("unset", "formal"), ("enforce", None), ("unset", None), ("flag", None)])
def test_pin_a_stored_report_verdict_agrees_with_the_exploratory_label_it_is_given(env_name, tier):
    v, a = judge("rep", STORED, [], h("a"), tier, env=ENVS[env_name])
    if a is not None:
        assert {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict] == a.label.tier, (v.final_verdict, a.label.tier)
    assert v.final_verdict != "run_formal"


@pytest.mark.xfail(strict=True, reason="PIN T6-V1 (manifest face): a research_tier='formal' manifest is built over a sealed run_formal verdict of the stored-report node whose label is exploratory/tainted (taint recorded in the manifest, actual tier exploratory). "
                                       "The manifest invariant 'the run tier cannot exceed its weakest claim-bearing node' is checked on the verdict, not on the label.")
@pytest.mark.parametrize("env", [ENF, PERM], ids=["enforce", "unset"])
def test_pin_a_formal_manifest_cannot_rest_on_an_exploratory_labelled_stored_report(env):
    raw = {"spec_version": 1, "name": "d", "notes": "n", "root_seed": 7, "nodes": [node("rep", STORED, {"run_id": "r1"})], "edges": []}
    cs = validate_spec(raw).spec
    v, a = judge("rep", STORED, [], "p1", "formal", env=env)
    assert a.label.tier == "exploratory"
    with pytest.raises(Exception):
        mf.build_manifest(cs, {"rep": v}, research_tier="formal", env=env, data_vintage={"prices": "point_in_time"}, **KW)


# ------------------------------------------------------------------------------------------------ keys
def test_no_environment_bypass_of_the_trivial_key_refusal_exists_in_src_scripts_conftest_or_docs_code():
    hits = []
    for root in ("src", "scripts", "tests/conftest.py", "app.py", "config"):
        p = REPO / root
        files = [p] if p.is_file() else list(p.rglob("*.py")) if p.exists() else []
        for f in files:
            if "ALLOW_TRIVIAL" in f.read_text(errors="ignore") or "TRIVIAL_SEAL" in f.read_text(errors="ignore"):
                hits.append(str(f))
    assert not hits, hits
    from src.experiment import verdict
    assert not [n for n in dir(verdict) if "TRIVIAL" in n.upper() and n.isupper()]
    assert not [n for n in dir(integrity) if "TRIVIAL" in n.upper() or "ALLOW" in n.upper()]


@pytest.mark.parametrize("name", ["QUANT_ALLOW_TRIVIAL_SEAL_KEY", "QUANT_ALLOW_WEAK_KEY", "QUANT_INSECURE_SEAL", "QUANT_SEAL_ALLOW_TRIVIAL"])
@pytest.mark.parametrize("val", ["1", "true", "yes", "on", "True", "YES", "enabled"])
@pytest.mark.parametrize("key", ["ab" * 32, "z" * 32, "abcd" * 16])
def test_no_environment_value_makes_a_trivial_key_acceptable(monkeypatch, name, val, key):
    monkeypatch.setenv(name, val)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", key)
    integrity._cache.clear()
    v, a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.refused and a is None and v.seal is None
    with pytest.raises(VerdictSealError):
        seal_verdict(dataclasses.replace(v, final_verdict="run_formal", seal=None))


REFUSED_KEYS = ["z" * 32, "ab" * 32, "ab" * 33, "abcd" * 16, "wxyz" * 8, "00" * 32, "a" * 64, "0123" * 16, "abcdefgh" * 4, "abcdefg" * 5, "abcdef" * 6, "abcde" * 7, "é" * 16 + "x", "z" * 31 + "y", "a" * 30 + "bc", "\n" * 32,
                "ab" * 100_000, "abcdefgh" * 8, "  " + "ab" * 32 + "  "]
ACCEPTED_KEYS = [VARIED, "abcdefghijklmnopqrstuvwxyz012345", "0123456789abcdef" * 2 + "fedcba9876543210" * 2, "correct horse battery staple-9 ok"]


@pytest.mark.parametrize("val", REFUSED_KEYS)
def test_refused_key_patterns_give_no_seal_and_formal_is_refused(monkeypatch, val):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    integrity._cache.clear()
    v, a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.refused and a is None and v.seal is None


@pytest.mark.parametrize("val", ACCEPTED_KEYS)
def test_a_varied_key_of_at_least_32_bytes_and_4_distinct_values_seals_and_a_forged_seal_does_not_verify(monkeypatch, val):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    integrity._cache.clear()
    v, a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)
    assert not verify_verdict_seal(dataclasses.replace(v, reasons=(*v.reasons, "x")))
    for k in (b"", b"\x00", b"ab" * 16, bytes(range(32)), VARIED.encode()):
        assert not verify_verdict_seal(dataclasses.replace(v, seal=hmac.new(k, _verdict_bytes(v), hashlib.sha256).hexdigest())) or integrity.key() == k
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "5d0e9a41b7c3f286e1a40d9c73b52f68a0e1d47c9b35f2806a1e4d7c0b93f5a2")
    integrity._cache.clear()
    assert not verify_verdict_seal(v)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab")
    integrity._cache.clear()
    assert not verify_verdict_seal(v)                                                         # False, never an exception


def test_the_thirty_one_and_thirty_two_byte_boundary_by_behaviour(monkeypatch):
    base = bytes.fromhex(VARIED)
    for n, ok in ((31, False), (32, True), (33, True)):
        monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", (base + b"\x5a")[:n].hex())
        integrity._cache.clear()
        v, a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
        assert (v.final_verdict == "run_formal") is ok, n
        if not ok:
            assert v.refused and v.seal is None
            with pytest.raises(VerdictSealError):
                seal_verdict(dataclasses.replace(v, final_verdict="run_formal", seal=None))


def test_the_integrity_key_floor_is_32_bytes_and_4_distinct_values_in_the_lower_primitive_too(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    integrity._cache.clear()
    with pytest.raises(integrity.KeyUnavailable):
        integrity.sign_durable(b"x")
    for val in ("z" * 31 + "y", "é" * 16 + "x", "ab" * 32, "abc" * 11):                                  # < 4 distinct values or trivial
        monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
        integrity._cache.clear()
        with pytest.raises(integrity.KeyUnavailable):
            integrity.sign_durable(b"x")
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()
    assert integrity.sign_durable(b"x")
    good, _ = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    integrity._cache.clear()
    assert not verify_verdict_seal(good)


def test_no_path_in_experiment_seals_a_verdict_under_a_short_key_and_no_lower_primitive_signs_either(monkeypatch, tmp_path):
    """Re-pin of the retired round-5 test (its last line asserted the lower primitive had no floor; ml.deep.integrity now has one, so the residual is gone and the stronger statement is asserted)."""
    good, _ = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert good.final_verdict == "run_formal"
    root, ident, _ = real_record()
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    integrity._cache.clear()
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    assert v.refused and v.seal is None and a is None
    with pytest.raises(VerdictSealError):
        seal_verdict(dataclasses.replace(good, seal=None))
    with pytest.raises(integrity.KeyUnavailable):
        integrity.sign_durable(_verdict_bytes(good))
    assert not verify_verdict_seal(good)


def test_a_short_env_key_does_not_fall_back_to_a_good_key_file_and_the_file_key_is_used_when_no_env_key(monkeypatch, tmp_path):
    p = tmp_path / "k"
    p.write_text("5d0e9a41b7c3f286e1a40d9c73b52f68a0e1d47c9b35f2806a1e4d7c0b93f5a2")
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    integrity._cache.clear()
    assert judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)[0].refused
    monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY")
    integrity._cache.clear()
    v, _ = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()
    assert not verify_verdict_seal(v)                                                          # the env key takes precedence over the file key


@pytest.mark.parametrize("content", ["", "00", "ab" * 15, "ab" * 16, "\n", "ab" * 32, "cd" * 32, "z" * 40])
def test_a_short_or_trivial_key_file_gives_no_seal(monkeypatch, tmp_path, content):
    p = tmp_path / "k"
    p.write_text(content)
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY")
    integrity._cache.clear()
    v, a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.refused and a is None and v.seal is None


# ------------------------------------------------------------------------------------------------ RESIDUALS (not verdict-driving; documented, stated in the report)
@pytest.mark.xfail(strict=True, reason="RESIDUAL R6-K1: the seal-key pattern test is not an entropy test. It refuses one repeated byte and a repeated unit of <= 8 bytes whose length is a multiple of the unit, and the integrity floor adds >= 4 distinct byte values; a "
                                       "9-byte unit repeated, a 4-byte unit repeated plus one extra byte, sequential bytes (bytes(range(32))) and dictionary-word keys pass both floors and seal. The default key (32 random bytes in the key file) "
                                       "is unaffected; only an operator who chooses a guessable key is exposed. The row's literal criteria do not mention key strength.")
@pytest.mark.parametrize("val", ["abcdefghi" * 4, "abcd" * 8 + "e", bytes(range(1, 33)).hex(), "passwordpasswordpasswordpassword1", "\ufeff" + "ab" * 32, "xyz" + "ab" * 32])
def test_residual_low_entropy_keys_that_pass_both_floors_are_refused(monkeypatch, val):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    integrity._cache.clear()
    v, a = judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)
    assert v.refused and a is None and v.seal is None


@pytest.mark.xfail(strict=True, reason="RESIDUAL R6-S1 (documented earlier, not new): the artifact label seal is an UNKEYED sha256; anyone able to run inh._seal can hand-set a label (here: drop the untiered flag and the claim-bearing role) and the forged artifact is accepted "
                                       "by judge() for a formal consumer. The control is that labels are derived by derive_output; an in-process caller can forge.")
def test_residual_a_hand_set_label_with_a_recomputed_seal_is_refused():
    lg = legacy_untiered(ENF)
    lab = inh.Label("unclaimed", False, (), (), "neutral_library_utility")
    forged = inh.TaggedArtifact(lg.payload_hash, "lg", lab, inh._seal(lg.payload_hash, "lg", lab))
    v, a = judge("pf", "portfolio.construct", [forged], h("d"), "formal", env=ENF)
    assert v.refused and a is None


@pytest.mark.xfail(strict=True, reason="RESIDUAL R6-P1: judge_benchmarked resolves the policy of the node's COMPONENT and binds a record by model name, but does not check that policy_for(config['model']) equals that policy: a record of ml.forward_return.neural whose spec "
                                       "names 'chronos' or 'mdn' gives a sealed run_formal for forecast.ml_neural configured for that model. Unreachable through validate_spec (the model choice list of each component is closed) and needs a mismatched "
                                       "record on the store; reachable by a direct judge_benchmarked call with a free config.")
@pytest.mark.parametrize("model", ["chronos", "mdn"])
def test_residual_a_node_whose_config_model_belongs_to_another_policy_is_refused(model):
    root, ident, _ = real_record(spec={"model": model, "seed": 1})
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": model}, env=ENF)
    assert v.refused and a is None
