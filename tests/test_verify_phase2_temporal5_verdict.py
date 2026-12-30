"""INDEPENDENT VERIFICATION round 5 (P25.06.01): lineage guard for untiered gated nodes, verdict seal key floor, round-4 held-over claims.
The verifier wrote none of the code. Synthetic data; real stored benchmark records on temp roots; no network; no holdout.

Strict-xfail pins (PIN T5-*) record defects found at the tip under test; when the code is fixed they XPASS (strict) and the decorator must be removed by the next verifier, never the assertion edited."""
from __future__ import annotations

import dataclasses
import hashlib
import hmac
import itertools

import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY
from src.experiment import cache as cc
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment.nodes import judge_spec
from src.experiment.verdict import (MIN_SEAL_KEY_BYTES, EnvironmentRestrictions, VerdictSealError, _verdict_bytes, judge, judge_benchmarked, seal_verdict, verify_verdict_seal)
from src.ml.deep import integrity
from tests.phase2_v3_helpers import ENF, FLAG, PERM, POL, real_record
from tests.test_verify_phase2_temporal_v3_manifest import KW, canon, chain, rec  # noqa: F401  (rec is a fixture)

H = "artifact-v1:" + "a" * 64


def h(c):
    return "artifact-v1:" + c * 64


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 32)
    integrity._cache.clear()


def untiered(env=ENF, node="fc"):
    v, a = judge_benchmarked(node, "forecast.ml_neural", [], h("a"), None, env=env)
    assert not v.refused and a is not None and a.label.tier == "unclaimed" and v.final_verdict == "run_unclaimed", (v.final_verdict, v.reasons)
    return a


# ------------------------------------------------------------------------------------------------ PINS
@pytest.mark.xfail(strict=True, reason="PIN T5-V1: P25.06.01 says every node that trains an architecture covered by the registry 'obtains the formal verdict or the explicit exploratory status before running'. A policy-gated trainer judged with "
                                       "requested_tier=None (judge and judge_benchmarked, any environment except an invalid gate) gets final_verdict 'run_unclaimed' / label tier 'unclaimed' claim_bearing False: permission to run with NEITHER a formal "
                                       "verdict NOR an exploratory status; its output carries the same label as raw data. Words unmet: 'obtains the formal verdict OR the explicit exploratory status'. Expected: refused (a tier is required) or an explicit exploratory verdict")
@pytest.mark.parametrize("env", [ENF, PERM, FLAG], ids=["enforce", "unset", "flag"])
def test_pin_a_gated_trainer_without_a_tier_gets_neither_a_formal_verdict_nor_an_exploratory_status(env):
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], h("a"), None, env=env)
    assert v.refused or v.final_verdict in ("run_exploratory", "run_formal"), (v.final_verdict, v.reasons)
    if a is not None:
        assert a.label.tier in ("exploratory", "formal"), a.label


@pytest.mark.xfail(strict=True, reason="PIN T5-V2: the round-5 lineage guard only looks at DIRECT inputs whose label role is claim_bearing_artifact and not claim_bearing. One neutral utility / mathematical operator between the untiered gated trainer and the "
                                       "formal consumer (depth 1..6) passes the untiered state as a role-'neutral' unclaimed label, so judge('portfolio.construct',[neutral],'formal') returns a SEALED run_formal verdict and a formal artifact with no "
                                       "benchmark record anywhere in its lineage: the T4-V1 laundering path is still open one node deeper (the fixer's 'closing the laundering path' claim is false). build_manifest still catches it (trainer verdict is run_unclaimed)")
@pytest.mark.parametrize("kind", ["features.build", "risk.historical", "adapter.artifact_from_report"])
@pytest.mark.parametrize("depth", [1, 2, 3, 6])
def test_pin_a_neutral_node_between_an_untiered_trainer_and_a_formal_consumer_launders_the_label(kind, depth):
    cur = untiered()
    for d in range(depth):
        v, cur = judge(f"m{d}", kind, [cur], h(str(d)), None, env=ENF)
        assert cur is not None
    v2, a2 = judge("pf", "portfolio.construct", [cur], h("f"), "formal", env=ENF)
    assert v2.refused and a2 is None and v2.seal is None, (v2.final_verdict, v2.seal)


# ------------------------------------------------------------------------------------------------ lineage guard (controls)
def test_control_direct_formal_consumer_of_an_untiered_trainer_is_refused_with_a_named_reason():
    fc = untiered()
    v, a = judge("pf", "portfolio.construct", [fc], h("d"), "formal", env=ENF)
    assert v.refused and a is None and v.seal is None and "no tier" in " ".join(v.reasons)


@pytest.mark.parametrize("env", [ENF, PERM], ids=["enforce", "unset"])
def test_control_the_guard_is_independent_of_the_environment(env):
    fc = untiered(env)
    v, a = judge("pf", "portfolio.construct", [fc], h("d"), "formal", env=env)
    assert v.refused and a is None


@pytest.mark.parametrize("order", ["fc_first", "fc_last", "duplicate"])
def test_control_mixed_inputs_and_order_do_not_matter(order):
    fc = untiered()
    _, snap = judge("snap", "data.snapshot", [], h("0"), None, env=ENF)
    ins = {"fc_first": [fc, snap], "fc_last": [snap, fc], "duplicate": [fc, fc]}[order]
    v, a = judge("pf", "portfolio.construct", ins, h("d"), "formal", env=ENF)
    assert v.refused and a is None


def test_control_a_diamond_with_one_untiered_parent_is_refused(rec):
    root, ident = rec
    fc = untiered()
    _, snap = judge("snap", "data.snapshot", [], h("0"), None, env=ENF)
    v, ok = judge_benchmarked("fc2", "forecast.ml_neural", [snap], h("c"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    assert ok is not None and ok.label.tier == "formal"
    v, a = judge("pf", "portfolio.construct", [ok, fc], h("d"), "formal", env=ENF)
    assert v.refused and a is None
    v, a = judge("pf", "portfolio.construct", [ok], h("d"), "formal", env=ENF)               # control: the formal parent alone is fine
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)


def test_control_untiered_plus_exploratory_ancestor_never_formal():
    fc = untiered(PERM)
    v, ex = judge_benchmarked("ex", "forecast.ml_neural", [], h("e"), "exploratory", env=PERM)
    assert ex.label.tier == "exploratory"
    v, a = judge("pf", "portfolio.construct", [ex, fc], h("d"), "formal", env=PERM)
    assert v.refused and a is None
    v, a = judge("pf", "portfolio.construct", [ex, fc], h("d"), None, env=PERM)
    assert a.label.tier == "exploratory"                                                           # the exploratory taint survives the untiered sibling


def test_control_untiered_claim_bearing_chain_stays_unclaimed_not_formal():
    fc = untiered()
    v, p1 = judge("p1", "portfolio.construct", [fc], h("b"), None, env=ENF)
    assert v.final_verdict == "run_unclaimed" and p1.label.tier == "unclaimed"
    v, p2 = judge("p2", "portfolio.construct", [p1], h("c"), "formal", env=ENF)
    assert v.refused and p2 is None


def test_control_serialisation_clone_and_node_id_collision_keep_the_no_tier_taint():
    fc = untiered()
    for art in (inh.TaggedArtifact.from_json(fc.to_json()), inh.clone(fc)):
        v, a = judge("pf", "portfolio.construct", [art], h("d"), "formal", env=ENF)
        assert v.refused and a is None
    v, a = judge("fc", "portfolio.construct", [fc], h("d"), "formal", env=ENF)                      # the consumer reuses the producer's node id
    assert v.refused and a is None


def test_control_forged_labels_and_dict_inputs_are_refused():
    fc = untiered()
    forged = inh.TaggedArtifact(fc.payload_hash, fc.node_id, inh.Label("formal", True, (), (), "claim_bearing_artifact"), fc.seal)       # label swapped, seal kept
    v, a = judge("pf", "portfolio.construct", [forged], h("d"), "formal", env=ENF)
    assert v.refused and a is None
    for bad in (fc.to_json(), {"payload_hash": fc.payload_hash, "node_id": "fc", "label": fc.label.as_dict(), "seal": fc.seal}):
        v, a = judge("pf", "portfolio.construct", [bad], h("d"), "formal", env=ENF)
        assert v.refused and a is None
    with pytest.raises(inh.TaintError):
        inh.derive_output("pf", "portfolio.construct", [fc.to_json()], h("d"), requested_tier="formal")


def test_control_cache_round_trip_preserves_the_no_tier_taint(tmp_path):
    payload = {"w": [1.0, 2.0]}
    ph = cc._payload_hash(payload)
    v, fc = judge_benchmarked("fc", "forecast.ml_neural", [], ph, None, env=ENF)
    for root in (None, tmp_path / "c"):
        c = cc.ArtifactCache(root)
        key = c.put(next_key(), payload, fc)
        got, art = c.get(key, env=ENF)
        assert art.label == fc.label and art.label.tier == "unclaimed" and art.label.role == "claim_bearing_artifact"
        v2, a2 = judge("pf", "portfolio.construct", [art], h("d"), "formal", env=ENF)
        assert v2.refused and a2 is None


def next_key():
    from tests.test_verify_phase2_temporal_v3_cache import BASE
    from src.experiment import identity_v2 as iv
    return iv.execution_identity(**BASE)


def test_control_judge_spec_never_runs_a_gated_node_without_an_explicit_tier(rec):
    """In the spec path research_mode defaults to 'formal' (registry), so a gated node always carries an explicit tier: with no record it is refused, never run_unclaimed."""
    from src.experiment import validate_spec
    from tests.test_verify_phase2_temporal_v3_manifest import spec
    raw = spec("formal")
    for n in raw["nodes"]:
        if n["id"] == "fc":
            del n["config"]["research_mode"]
    v = validate_spec(raw)
    assert v.ok, v.issues
    cs = v.spec
    assert next(n for n in cs["nodes"] if n["id"] == "fc")["config"]["research_mode"] == "formal"      # the validator fills the explicit default
    ph = {n["id"]: h("a") for n in cs["nodes"]}
    vs, arts = judge_spec(cs, payload_hashes=ph, env=ENF)
    assert vs["fc"].final_verdict == "refused" and vs["pf"].refused and arts["fc"] is None
    vs, _ = judge_spec(canon("exploratory"), payload_hashes=ph, env=PERM)
    assert vs["fc"].final_verdict == "run_exploratory" and vs["fc"].label.tier == "exploratory"


def test_control_manifest_refuses_a_formal_tier_over_an_untiered_trainer_even_through_a_neutral_node(rec):
    root, ident = rec
    fc = untiered()
    v_fc, _ = judge_benchmarked("fc", "forecast.ml_neural", [], h("a"), None, env=ENF)
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=ENF)
    v_snap = judge("snap", "data.snapshot", [], "p1", None, env=ENF)[0]
    v_feat, feat = judge("feat", "features.build", [snap], "p2", None, env=ENF)
    v_mid, mid = judge("pf", "portfolio.construct", [judge("m", "features.build", [fc], h("m"), None, env=ENF)[1]], "p4", "formal", env=ENF)
    assert v_mid.final_verdict == "run_formal"                                                       # the PIN T5-V2 leak at judge level
    vs = {"snap": v_snap, "feat": v_feat, "fc": v_fc, "pf": v_mid}
    with pytest.raises(Exception, match="claim-bearing node is not run_formal"):
        mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)


# ------------------------------------------------------------------------------------------------ seal key (T4-S1)
KEYS = [("", True), (" ", False), ("   ", False), ("\n", False), ("0", False), ("00", False), ("ab" * 15, False), ("ab" * 16, False), ("a" * 31, False), ("z" * 31, False), ("ab" * 31, False), ("é" * 11, False)]


def _formal_verdict():
    return judge("pf", "portfolio.construct", [], h("a"), "formal", env=ENF)


@pytest.mark.parametrize("val", [k for k, _ in KEYS if k])
def test_a_short_or_blank_key_gives_no_seal_and_refuses_formal(monkeypatch, val):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    v, a = _formal_verdict()
    assert v.refused and a is None and v.seal is None and "sealed" in " ".join(v.reasons)
    # the attacker's recomputation under a short or empty key never verifies
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 32)
    good, art = _formal_verdict()
    assert good.final_verdict == "run_formal"
    for k in (b"", b"\x00", val.encode(), bytes.fromhex("00")):
        forged = dataclasses.replace(good, seal=hmac.new(k, _verdict_bytes(good), hashlib.sha256).hexdigest())
        assert not verify_verdict_seal(forged)


@pytest.mark.parametrize("val", ["ab" * 32, "z" * 32, "é" * 16, "\ufeff" + "ab" * 32, "ab" * 32 + "\n", "  " + "ab" * 32 + "  ", "ab" * 100_000, "ab" * 33])
def test_a_key_of_at_least_32_bytes_seals_and_round_trips(monkeypatch, val):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", val)
    assert len(integrity.key()) >= MIN_SEAL_KEY_BYTES
    v, a = _formal_verdict()
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v) and not verify_verdict_seal(dataclasses.replace(v, reasons=(*v.reasons, "x")))
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "cd" * 32)
    assert not verify_verdict_seal(v)                                                                # another key does not verify
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab")
    assert not verify_verdict_seal(v)                                                                # nor does a short one (False, never an exception)


def test_the_thirty_one_and_thirty_two_byte_boundary(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 31)
    assert len(integrity.key()) == 31 and _formal_verdict()[0].refused
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 32)
    assert len(integrity.key()) == 32 and _formal_verdict()[0].final_verdict == "run_formal"
    with pytest.raises(VerdictSealError):
        monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 31)
        seal_verdict(_formal_verdict()[0])


def test_a_short_env_key_does_not_fall_back_to_a_good_key_file(monkeypatch, tmp_path):
    p = tmp_path / "k"
    p.write_text("cd" * 32)
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    assert _formal_verdict()[0].refused                                                                # the env key wins and is refused (fail closed)
    monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY")
    integrity._cache.clear()
    v, _ = _formal_verdict()
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v)                                  # file key used when no env key


@pytest.mark.parametrize("content", ["", "00", "ab" * 15, "ab" * 16, "\n"])
def test_a_short_key_file_gives_no_seal(monkeypatch, tmp_path, content):
    p = tmp_path / "k"
    p.write_text(content)
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    monkeypatch.delenv("QUANT_LAB_INTEGRITY_KEY")
    integrity._cache.clear()
    v, a = _formal_verdict()
    assert v.refused and a is None and v.seal is None


def test_env_key_takes_precedence_over_the_file_key(monkeypatch, tmp_path):
    p = tmp_path / "k"
    p.write_text("cd" * 32)
    monkeypatch.setattr(integrity, "key_path", lambda: p)
    integrity._cache.clear()
    v, _ = _formal_verdict()                                                                         # env 'ab'*32 (fixture)
    assert hmac.compare_digest(v.seal, hmac.new(bytes.fromhex("ab" * 32), _verdict_bytes(v), hashlib.sha256).hexdigest())


def test_no_path_in_experiment_seals_a_verdict_under_a_short_key(monkeypatch):
    """Every sealing entry (judge, judge_benchmarked, seal_verdict) refuses under a short key. ml.deep.integrity.sign_durable itself still signs with any key length (S14.0.27 fixer's file, not experiment code): it is a different
    primitive, its output is not a verdict seal and verify_verdict_seal does not accept it (see the forged-seal control above)."""
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    root, ident, _ = real_record()
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    assert v.refused and v.seal is None and a is None
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 32)
    good, _ = _formal_verdict()
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "00")
    with pytest.raises(VerdictSealError):
        seal_verdict(dataclasses.replace(good, seal=None))
    assert integrity.sign_durable(b"x")                                                                # documented residual: the lower-level primitive has no floor
    assert not verify_verdict_seal(dataclasses.replace(good, seal=integrity.sign_durable(_verdict_bytes(good))))


# ------------------------------------------------------------------------------------------------ round-4 held-over claims re-run
GATED = sorted((c, REGISTRY.get(c).policy_id) for c in REGISTRY.ids() if REGISTRY.get(c).gated)


def test_eleven_policies_one_gated_component_each():
    assert sorted(p for _, p in GATED) == sorted(bp.POLICIES) and len(GATED) == 11


@pytest.mark.parametrize("comp,pid", GATED)
def test_per_policy_formal_without_record_refused_exploratory_labelled_floor_refuses(comp, pid, monkeypatch):
    for kw in ({}, {"benchmark_root": "/nonexistent", "benchmark_identity": "x"}):
        v, a = judge_benchmarked("n", comp, [], h("a"), "formal", env=ENF, **kw)
        assert v.refused and a is None and v.seal is None
    v, a = judge("n", comp, [], h("a"), "formal", policy_id=None, env=ENF)                             # judge() with the policy omitted: still gated
    assert v.refused
    v, a = judge_benchmarked("n", comp, [], h("a"), "exploratory", env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and a.label.taint == ("n",) and v.seal is None
    v, a = judge_benchmarked("n", comp, [], h("a"), "exploratory", env=ENF)                            # operator floor
    assert v.refused and a is None
    v, a = judge_benchmarked("n", comp, [], h("a"), "formal", env=FLAG)
    assert v.refused
    v, a = judge_benchmarked("n", comp, [], h("a"), "exploratory", env=FLAG)
    assert v.final_verdict == "run_exploratory"


@pytest.mark.parametrize("comp,pid", GATED)
def test_per_policy_a_real_record_gives_sealed_formal_only_for_implemented_runners(comp, pid):
    from tests.phase2_v3_helpers import evidence
    root, ident, _ = real_record(pid=pid, spec={"model": "m", "seed": 1})
    v, a = judge_benchmarked("n", comp, [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "m"}, env=ENF)
    if bp.get(pid).runner_status == "not_implemented":
        assert v.refused and a is None
    else:
        assert v.final_verdict == "run_formal" and verify_verdict_seal(v) and a.label.tier == "formal"
    root2, ident2, _ = real_record(pid=pid, good=False, spec={"model": "m", "seed": 1})
    v, a = judge_benchmarked("n", comp, [], h("a"), "formal", benchmark_root=root2, benchmark_identity=ident2, config={"model": "m"}, env=ENF)
    assert v.refused
    v, a = judge_benchmarked("n", comp, [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident[:-1] + ("0" if ident[-1] != "0" else "1"), config={"model": "m"}, env=ENF)
    assert v.refused


def test_unknown_and_unclassified_component_ids_are_refused_or_raise():
    for cid in ("forecast.unknown", "", "FORECAST.ML_NEURAL", "forecast.ml_neural ", "model.gpt"):
        v, a = judge_benchmarked("n", cid, [], h("a"), "formal", env=ENF)
        assert v.refused and a is None
        with pytest.raises(inh.TaintError):
            judge("n", cid, [], h("a"), "formal", env=ENF)


def test_a_covered_architecture_named_on_an_ungated_component_is_refused():
    v, a = judge_benchmarked("n", "features.build", [], h("a"), "exploratory", config={"model": "lstm"}, env=PERM)
    assert v.refused
    v, a = judge_benchmarked("n", "baseline.ridge", [], h("a"), "exploratory", config={"model": "ae"}, env=PERM)
    assert v.refused


def test_cache_reuse_cannot_bypass_a_stricter_floor(tmp_path):
    payload = {"w": 1}
    ph = cc._payload_hash(payload)
    v, ex = judge_benchmarked("fc", "forecast.ml_neural", [], ph, "exploratory", env=PERM)
    c = cc.ArtifactCache(tmp_path / "c")
    key = c.put(next_key(), payload, ex)
    assert c.get(key, env=PERM)[1].label.tier == "exploratory"
    with pytest.raises(cc.CacheRefusal):
        c.get(key, env=ENF)
    with pytest.raises(cc.CacheRefusal):
        c.get(key, env=EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "bogus"}))


def test_manifest_seal_verification_swapped_forged_and_unsealed(rec):
    from tests.test_verify_phase2_temporal_v3_manifest import formal_manifest
    root, ident = rec
    vs, _ = chain("formal", ENF, root, ident)
    kw = dict(research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
    assert mf.build_manifest(canon("formal"), vs, **kw)["manifest_id"].startswith("manifest-v1:")
    bad = dict(vs, fc=dataclasses.replace(vs["fc"], seal=None))
    with pytest.raises(Exception, match="seal"):
        mf.build_manifest(canon("formal"), bad, **kw)
    bad = dict(vs, fc=dataclasses.replace(vs["fc"], seal="0" * 64))
    with pytest.raises(Exception, match="seal"):
        mf.build_manifest(canon("formal"), bad, **kw)
    bad = dict(vs, pf=dataclasses.replace(vs["pf"], reasons=(*vs["pf"].reasons, "edited")))
    with pytest.raises(Exception, match="seal"):
        mf.build_manifest(canon("formal"), bad, **kw)
    bad = dict(vs, fc=vs["pf"])                                                                       # swapped verdict
    with pytest.raises(Exception):
        mf.build_manifest(canon("formal"), bad, **kw)


def test_operator_floor_flag_and_invalid_gate_refuse_claims():
    for raw in ("bogus", "ENFORCE", " enforce", ""):
        env = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": raw})
        for tier in ("formal", "exploratory", None):
            v, a = judge_benchmarked("n", "forecast.ml_neural", [], h("a"), tier, env=env)
            assert v.refused and a is None, (raw, tier, v.final_verdict)
