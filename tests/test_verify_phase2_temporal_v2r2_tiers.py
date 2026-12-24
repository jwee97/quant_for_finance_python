"""INDEPENDENT RE-VERIFICATION round 2 of src/experiment/inheritance.py and verdict.py: the operator-floor matrix against an independent oracle, laundering attempts, benchmark-record look-up (judge_benchmarked) across all
eleven registry entries with REAL records written to a temporary directory, and the role table.

The verifier wrote none of the code and none of the fixes. Controls pass; defects are strict xfail pins. The benchmark registry (src/benchmarks/policy.py) is used read-only; records are synthetic numbers.
"""
from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import pickle

import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, Component, Port, Registry
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment import verdict as vd
from src.experiment.verdict import EnvironmentRestrictions, judge, judge_benchmarked

POL = "ml.forward_return.neural"
ENVS = {"unset": {}, "enforce": {"QUANT_BENCHMARK_GATE": "enforce"}, "flag": {"QUANT_BENCHMARK_GATE": "flag"}, "ENFORCE": {"QUANT_BENCHMARK_GATE": "ENFORCE"}, "empty": {"QUANT_BENCHMARK_GATE": ""},
        "off": {"QUANT_BENCHMARK_GATE": "off"}, "space": {"QUANT_BENCHMARK_GATE": " enforce"}}
PERM = EnvironmentRestrictions.from_environ({})
ENF = EnvironmentRestrictions.from_environ(ENVS["enforce"])
FLAG = EnvironmentRestrictions.from_environ(ENVS["flag"])


# ------------------------------------------------------------------------------------------------------------------ the operator floor, against an independent oracle
def env_facts(raw):
    """(mode, exploratory_ok, formal_ok) from the documented rule: unset -> enforce default (both tiers); exactly 'enforce' -> floor (formal only); exactly 'flag' -> exploratory only; anything else -> invalid."""
    if raw is None:
        return "enforce", True, True
    if raw == "enforce":
        return "enforce", False, True
    if raw == "flag":
        return "flag", True, False
    return "invalid", False, False


def oracle(raw, role, lineage, requested):
    """Expected final verdict. ``lineage`` is the weakest tier among CLAIM-BEARING inputs: None | 'exploratory' | 'formal'. role: 'raw' | 'neutral' | 'claim'."""
    mode, exp_ok, formal_ok = env_facts(raw)
    if role == "raw":
        return "run_unclaimed"
    if role == "neutral":
        if lineage is None:
            return "run_unclaimed"
        if mode == "invalid":
            return "refused"
        return ("run_exploratory" if exp_ok else "refused") if lineage == "exploratory" else ("run_formal" if formal_ok else "refused")
    if mode == "invalid":
        return "refused"
    if requested is None and lineage is None:
        return "run_unclaimed"
    if requested == "formal" and (lineage == "exploratory" or not formal_ok):
        return "refused"
    if requested == "exploratory" and not exp_ok:
        return "refused"
    weakest = min([t for t in (requested, lineage) if t], key=lambda t: {"exploratory": 1, "formal": 2}[t])
    if weakest == "exploratory" and not exp_ok:
        return "refused"
    if weakest == "formal" and not formal_ok:
        return "refused"                                                                                              # the oracle states the intended rule: a formal result cannot be certified when the gate is lowered
    return "run_" + weakest


def lineages():
    _, raw = judge("s", "data.snapshot", [], "h0", None, env=PERM)
    _, fe = judge("fe", "forecast.ml_neural", [raw], "h1", "exploratory", policy_id=POL, env=PERM)
    _, ff = judge("ff", "forecast.ml_neural", [raw], "h2", "formal", policy_id=POL, env=PERM)
    return {None: [raw], "exploratory": [fe], "formal": [ff]}


LIN = lineages()


@pytest.mark.parametrize("envname", sorted(ENVS))
@pytest.mark.parametrize("lineage", [None, "exploratory", "formal"])
def test_the_floor_matrix_for_neutral_and_raw_nodes_matches_the_oracle(envname, lineage):
    env = EnvironmentRestrictions.from_environ(ENVS[envname])
    raw = ENVS[envname].get("QUANT_BENCHMARK_GATE")
    assert (env.effective_mode, env.exploratory_available, env.formal_available) == env_facts(raw)
    for comp in ("features.build", "adapter.artifact_from_report", "risk.historical"):
        v, a = judge("n", comp, LIN[lineage], "hn", None, env=env)
        assert v.final_verdict == oracle(raw, "neutral", lineage, None), (envname, lineage, comp)
        assert (a is None) == v.refused
    v, a = judge("r", "data.snapshot", [], "hr", None, env=env)
    assert v.final_verdict == "run_unclaimed" and a.label.tier == "unclaimed"


EXPECTED_FAIL = {("flag", "formal", None)}


@pytest.mark.parametrize("envname", sorted(ENVS))
@pytest.mark.parametrize("lineage", [None, "exploratory", "formal"])
@pytest.mark.parametrize("requested", [None, "exploratory", "formal"])
def test_the_floor_matrix_for_claim_bearing_nodes_matches_the_oracle(envname, lineage, requested):
    if (envname, lineage, requested) in EXPECTED_FAIL:
        pytest.skip("covered by the strict pin test_pin_a_claim_bearing_node_without_a_request_inherits_formal_under_a_lowered_gate")
    env = EnvironmentRestrictions.from_environ(ENVS[envname])
    raw = ENVS[envname].get("QUANT_BENCHMARK_GATE")
    v, a = judge("n", "forecast.ml_neural", LIN[lineage], "hn", requested, policy_id=POL, env=env)
    assert v.final_verdict == oracle(raw, "claim", lineage, requested), (envname, lineage, requested, v.reasons)
    assert (a is None) == v.refused
    if a is not None:
        assert a.label.tier == {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict]


@pytest.mark.xfail(strict=True, reason="PIN V3: under QUANT_BENCHMARK_GATE=flag a CLAIM-BEARING node with requested_tier=None over a FORMAL-lineage input is 'run_formal' (formal output certified under a lowered gate), while the same node with requested_tier='formal' and a NEUTRAL node over the same input are refused: the V2 fix covered pass-through nodes and explicit requests only")
def test_pin_a_claim_bearing_node_without_a_request_inherits_formal_under_a_lowered_gate():
    v, a = judge("n", "forecast.ml_neural", LIN["formal"], "hn", None, policy_id=POL, env=FLAG)
    assert v.final_verdict == "refused" and a is None


def test_the_floor_applies_to_a_pass_through_chain_of_any_length_and_a_cached_lineage_cannot_bypass_it():
    art = LIN["exploratory"][0]
    for env, want in ((PERM, "run_exploratory"), (ENF, "refused")):
        cur = [art]
        verdict = None
        for i in range(5):
            verdict, a = judge(f"n{i}", "features.build" if i % 2 else "risk.historical", cur, f"h{i}", None, env=env)
            if verdict.refused:
                break
            cur = [a]
        assert verdict.final_verdict == want


@pytest.mark.parametrize("raw", ["enforce", "flag"])
def test_every_verdict_records_the_environment_it_was_judged_under_in_its_own_fields(raw):
    env = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": raw})
    v, _ = judge("n", "forecast.ml_neural", LIN[None], "hn", "formal" if raw == "enforce" else "exploratory", policy_id=POL, env=env)
    d = v.as_dict()
    assert d["environment_restrictions"] == env.as_dict() and {"intrinsic_eligibility", "requested_tier", "effective_runtime_policy", "environment_restrictions", "final_verdict"} <= set(d)
    assert d["environment_restrictions"]["operator_floor"] is (raw == "enforce")


# ------------------------------------------------------------------------------------------------------------------ laundering attempts
def test_a_label_cannot_be_edited_re_wrapped_copied_pickled_or_round_tripped_into_a_stronger_tier():
    ex = LIN["exploratory"][0]
    assert ex.label.tier == "exploratory" and ex.label.taint
    forged_label = inh.Label("formal", True, (), (), "claim_bearing_artifact")
    for forged in (inh.TaggedArtifact(ex.payload_hash, ex.node_id, forged_label, ex.seal), dataclasses.replace(ex, label=forged_label), dataclasses.replace(ex, payload_hash="other")):
        with pytest.raises(inh.TaintError):
            forged.verify()
        with pytest.raises(inh.TaintError):
            inh.derive_output("pf", "portfolio.construct", [forged], "hp")
    text = json.loads(ex.to_json())
    for edit in (lambda d: d["label"].update(tier="formal", taint=[]), lambda d: d["label"].update(taint=[]), lambda d: d["label"].update(data_flags=["x"]), lambda d: d.pop("label"), lambda d: d.update(seal="0" * 64),
                 lambda d: d["label"].pop("tier"), lambda d: d["label"].update(claim_bearing=False), lambda d: d["label"].update(role="raw_data_source"), lambda d: d.update(node_id="other"), lambda d: d.update(extra=1)):
        d = copy.deepcopy(text)
        edit(d)
        with pytest.raises(inh.TaintError):
            inh.TaggedArtifact.from_json(json.dumps(d))
    for clone in (copy.copy(ex), copy.deepcopy(ex), pickle.loads(pickle.dumps(ex)), inh.TaggedArtifact.from_json(ex.to_json()), inh.clone(ex)):
        assert clone == ex and clone.label.tier == "exploratory"
        v, _ = judge("pf", "portfolio.construct", [clone], "hp", None, env=PERM)
        assert v.final_verdict == "run_exploratory"
    assert judge("fx", "forecast.ml_neural", [ex], "hx", "formal", policy_id=POL, env=PERM)[0].final_verdict == "refused"


def test_a_formal_request_over_an_exploratory_ancestor_is_refused_directly_transitively_and_through_neutral_nodes():
    ex = LIN["exploratory"][0]
    v, a = judge("f", "forecast.ml_neural", [ex], "h", "formal", policy_id=POL, env=PERM)
    assert v.refused and a is None
    mid = ex
    for i in range(4):
        _, mid = judge(f"m{i}", "features.build", [mid], f"hm{i}", None, env=PERM)
    assert mid.label.tier == "exploratory" and mid.label.taint == ex.label.taint
    v, a = judge("f2", "forecast.ml_neural", [mid], "h2", "formal", policy_id=POL, env=PERM)
    assert v.refused
    with pytest.raises(inh.TaintError):
        inh.derive_output("f3", "forecast.ml_neural", [mid], "h3", requested_tier="formal")
    mixed = [LIN["formal"][0], ex]                                                                                      # mixed inputs: the weakest wins
    v, a = judge("f4", "portfolio.construct", mixed, "h4", None, env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.taint == ex.label.taint


def test_a_neutral_node_cannot_state_a_tier_and_a_raw_source_has_no_inputs():
    with pytest.raises(inh.TaintError):
        inh.derive_output("n", "features.build", LIN[None], "h", requested_tier="formal")
    v, a = judge("n", "features.build", LIN[None], "h", "formal", env=PERM)
    assert v.refused and a is None
    with pytest.raises(inh.TaintError):
        inh.derive_output("s", "data.snapshot", LIN["exploratory"], "h")
    with pytest.raises(inh.TaintError):
        inh.derive_output("n", "features.build", [{"label": "formal"}], "h")


def test_t_i1_only_the_exact_artifact_type_is_accepted_by_derive_judge_and_the_cache():
    from src.experiment import cache as cc

    class Evil(inh.TaggedArtifact):
        def verify(self):
            return self

    ex = LIN["exploratory"][0]
    evil = Evil(ex.payload_hash, ex.node_id, inh.Label("formal", True, (), (), "claim_bearing_artifact"), "bogus")
    with pytest.raises(inh.TaintError):
        inh.derive_output("pf", "portfolio.construct", [evil], "h")
    assert judge("pf", "portfolio.construct", [evil], "h", None, env=PERM)[0].refused
    cache = cc.ArtifactCache()
    key = cc.ArtifactCache.key(semantic_hash="dag-v2:" + "c" * 64, dataset_hashes={"p": "dataset-v2:" + "a" * 64}, code_revision="x", dependency_versions={"n": "1"}, seed=1, research_tier="exploratory", policy_version=1,
                               effective_policy={"g": 1})
    payload = {"w": 1}
    ph = cc._payload_hash(payload)
    evil2 = Evil(ph, "fc", inh.Label("formal", True, (), (), "claim_bearing_artifact"), "bogus")
    try:
        cache.put(key, payload, evil2)                                                                                 # the subclass overrides verify(): put accepts it, but a read re-verifies from text
    except (cc.CacheRefusal, inh.TaintError):
        return
    with pytest.raises(cc.CacheRefusal):
        cache.get(key, env=PERM)


def test_documented_limitation_an_in_process_caller_who_recomputes_the_unkeyed_seal_can_forge_a_label():
    """NOT a pin: the label seal is SHA-256 over canonical content with no key (documented tamper evidence). Anyone who imports ``_seal`` can create a formal-looking artifact. The control is that the executor derives
    labels; there is no executor yet (P25.04), so nothing enforces that all labels come from derive_output."""
    lab = inh.Label("formal", True, (), (), "claim_bearing_artifact")
    forged = inh.TaggedArtifact("hforged", "fc", lab, inh._seal("hforged", "fc", lab))
    assert forged.verify() is forged
    assert judge("pf", "portfolio.construct", [forged], "hp", None, env=PERM)[0].final_verdict == "run_formal"


# ------------------------------------------------------------------------------------------------------------------ the role table (T-I2 and its limits)
def _sneaky(kind, cid):
    return Component(cid, kind, "x", (Port("snapshot", "DataSnapshot"),), (Port("forecast", "AlphaForecast"),), (), library_reason="a pure converter that only reshapes columns and trains nothing at all")


@pytest.mark.parametrize("role", ["neutral_library_utility", "mathematical_operator", "raw_data_source"])
def test_t_i2_a_forecaster_kind_component_cannot_be_declared_neutral(role, monkeypatch):
    reg = Registry()
    reg.register(_sneaky("forecaster", "forecast.sneaky"))
    monkeypatch.setitem(inh.ROLE_TABLE, "forecast.sneaky", role)
    probs = [p for p in inh.check_roles(reg) if "sneaky" in p]
    assert probs and "forecaster" in probs[0] and role in probs[0]


def test_t_i2_the_shipped_registry_has_no_role_problem_and_every_baseline_has_the_baseline_role():
    assert inh.check_roles() == []
    assert {c.id for c in REGISTRY} == set(inh.ROLE_TABLE)
    assert {c.id: inh.ROLE_TABLE[c.id] for c in REGISTRY if c.kind == "baseline"} == {c.id: "reference_baseline" for c in REGISTRY if c.kind == "baseline"} and len([c for c in REGISTRY if c.kind == "baseline"]) == 6


@pytest.mark.parametrize("kind", ["risk", "portfolio", "execution", "features", "data"])
def test_documented_limitation_a_non_forecaster_kind_can_still_be_declared_neutral_by_its_registrant(kind, monkeypatch):
    """NOT a pin: the role is a declaration in ROLE_TABLE. check_roles refuses a 'forecaster' or a gated component declared neutral, but a component of any other kind that in fact trains a model can be declared
    neutral and then passes restrictions through instead of carrying a claim. The registry review (ADR-0010) is the control."""
    reg = Registry()
    reg.register(_sneaky(kind, "x.sneaky"))
    monkeypatch.setitem(inh.ROLE_TABLE, "x.sneaky", "neutral_library_utility")
    assert [p for p in inh.check_roles(reg) if "sneaky" in p] == []


def test_a_baseline_is_capped_at_exploratory_while_its_policy_entry_is_pending():
    assert all(inh.baseline_ceiling(f"baseline.{b}") == "exploratory" for b in ("naive", "ridge", "historical_mean", "persistence", "random_walk", "seasonal_naive"))
    v, a = judge("b", "baseline.ridge", LIN[None], "hb", "formal", env=PERM)
    assert v.intrinsic_eligibility == "exploratory_only" and v.refused and a is None
    v, a = judge("b", "baseline.ridge", LIN[None], "hb", "exploratory", env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and a.label.taint == ("b",)
    v, a = judge("pf", "portfolio.construct", [a], "hp", None, env=PERM)
    assert a.label.tier == "exploratory"


# ------------------------------------------------------------------------------------------------------------------ benchmark records, REAL ones, across the eleven registry entries
def evidence(pid, *, good=True, spec=None):
    p = bp.get(pid)
    mk = p.primary_metric
    sign = 1 if p.lower_is_better else -1
    base = {}
    for b in p.baselines_required:
        row = {m: 1.0 for m in p.metrics}
        row[mk], row["n_eval"] = 1.0, 40
        base[b] = row
    cand = {m: 1.0 for m in p.metrics}
    cand["name"], cand["n_eval"] = "candidate", 40
    cand[mk] = 1.0 - sign * 0.5 * (1 if good else -1)
    if p.economic:
        for m, d in p.economic["metrics"]:
            for b in p.baselines_required:
                base[b][m] = 1.0
            cand[m] = 0.5 if (d == "lower") == good else 1.5
    paired = {b: {"p_one_sided": 0.01 if good else 0.9} for b in p.baselines_required}
    return bp.build_evidence(pid, spec or {"model": "x", "seed": 1}, base, cand, paired, {"n_eval": 40}, {"candidate": {"trials": 3}}, "simulated")


def _comp(pid):
    return next(c for c in REGISTRY if c.policy_id == pid)


def test_eleven_entries_eleven_gated_components_no_extras():
    assert len(bp.POLICIES) == 11 and sorted(c.policy_id for c in REGISTRY if c.gated) == sorted(bp.POLICIES)
    assert len({c.policy_id for c in REGISTRY if c.gated}) == len([c for c in REGISTRY if c.gated])
    for pid, p in bp.POLICIES.items():
        c = _comp(pid)
        models = [f for f in c.fields if f.name == "model"]
        assert not models or set(models[0].choices) <= set(p.architectures), pid


@pytest.mark.parametrize("pid", sorted(bp.POLICIES))
def test_the_eleven_entry_matrix_with_real_records(pid, tmp_path):
    p, c = bp.get(pid), _comp(pid)
    passed, failed = bp.record(tmp_path, evidence(pid)), bp.record(tmp_path, evidence(pid, good=False, spec={"model": "y", "seed": 2}))
    assert passed["verdict"] == "passed" and failed["verdict"] == "failed"
    hp, hf = passed["identity"]["hash"], failed["identity"]["hash"]
    kw = dict(benchmark_root=tmp_path, env=PERM)
    v, a = judge_benchmarked("n", c.id, [], "h", "formal", benchmark_identity="0" * 16, **kw)                              # formal without a record
    assert v.refused and a is None and "record" in " ".join(v.reasons)
    v, a = judge_benchmarked("n", c.id, [], "h", "formal", **kw)                                                          # formal with no identity at all
    assert v.refused
    v, a = judge_benchmarked("n", c.id, [], "h", "formal", benchmark_identity=hf, **kw)                                  # a preserved negative result
    assert v.refused and "negative result" in " ".join(v.reasons)
    v, a = judge_benchmarked("n", c.id, [], "h", "formal", benchmark_identity=hp, **kw)                                  # a passing record
    if p.runner_status == "not_implemented":
        assert v.refused and a is None and "runner" in " ".join(v.reasons)
    else:
        assert v.final_verdict == "run_formal" and a.label.tier == "formal" and hp in " ".join(v.reasons) and "passed" in " ".join(v.reasons)
    v, a = judge_benchmarked("n", c.id, [], "h", "exploratory", **kw)                                                    # exploratory: labelled unvalidated
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and a.label.taint == ("n",)
    assert mf.actual_tiers({"n": v})["n"]["validation_status"] == bp.UNVALIDATED
    v, a = judge_benchmarked("n", c.id, [], "h", "exploratory", benchmark_root=tmp_path, env=ENF)                         # the operator floor
    assert v.refused and a is None
    other = next(q for q in bp.POLICIES if q != pid)
    v, a = judge_benchmarked("n", c.id, [], "h", "formal", benchmark_identity=bp.record(tmp_path, evidence(other, spec={"model": "z"}))["identity"]["hash"], **kw)
    assert v.refused                                                                                                      # another policy's record does not authorise this node


def test_a_hand_edited_verdict_in_the_record_file_is_ignored_and_incomplete_evidence_is_never_stored(tmp_path):
    rec = bp.record(tmp_path, evidence(POL, good=False))
    h = rec["identity"]["hash"]
    f = tmp_path / "benchmarks" / bp.FILE
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    rows[0]["verdict"] = "passed"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=tmp_path, benchmark_identity=h, env=PERM)
    assert v.refused
    bad = evidence(POL)
    bad["partition"]["n_eval"] = 5
    with pytest.raises(ValueError, match="incomplete"):
        bp.record(tmp_path, bad)
    bad2 = evidence(POL)
    bad2["identity"]["hash"] = "f" * 16
    with pytest.raises(ValueError, match="incomplete"):
        bp.record(tmp_path, bad2)


def test_documented_limitation_a_consistent_hand_written_record_is_accepted_the_store_is_unsealed(tmp_path):
    """NOT a pin: policy.py states 'a policy and integrity control, not a security boundary (the record file is writable by anybody with write access)'. A record whose numbers are rewritten CONSISTENTLY (verdict
    recomputed from them) is accepted by find_record and therefore by judge_benchmarked."""
    ev = evidence(POL, good=False)
    ident = ev["identity"]["hash"]
    good = evidence(POL, good=True)
    good["identity"] = ev["identity"]                                                                                    # the failed run's identity, the passing run's numbers
    forged = {**good, "at": "2026-12-24 00:00:00", "verdict": bp.evaluate(good)["verdict"], "criteria": bp.evaluate(good)["criteria"]}
    assert forged["verdict"] == "passed"
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / bp.FILE).write_text(json.dumps(forged) + "\n")
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=tmp_path, benchmark_identity=ident, env=PERM)
    assert v.final_verdict == "run_formal"


def test_documented_limitation_the_latest_record_of_an_identity_wins_so_a_later_pass_replaces_an_earlier_failure(tmp_path):
    """NOT a pin (policy.find_record is protected): two records with the same identity (the same spec) but different numbers: the LATEST decides. A failed run followed by a passing re-run of the same spec is accepted
    for a formal run; both rows remain in the file, but judge_benchmarked names only the last."""
    a = evidence(POL, good=False)
    b = evidence(POL, good=True)
    b["identity"] = a["identity"]
    bp.record(tmp_path, a)
    bp.record(tmp_path, b)
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=tmp_path, benchmark_identity=a["identity"]["hash"], env=PERM)
    assert v.final_verdict == "run_formal" and len(bp.read(tmp_path)) == 2


@pytest.mark.xfail(strict=True, reason="PIN B1 (P25.06.01): the benchmark record is bound to the caller-supplied identity text, not to the node: a PASSED record of policy ml.forward_return.neural whose spec names the 'gru' model authorises a formal run of a node whose config names 'lstm' (identity.spec is never compared with the node's config)")
def test_pin_a_record_for_one_model_does_not_authorise_a_formal_run_of_another(tmp_path):
    rec = bp.record(tmp_path, evidence(POL, spec={"model": "gru", "seed": 1}))
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [], "h", "formal", benchmark_root=tmp_path, benchmark_identity=rec["identity"]["hash"], config={"model": "lstm"}, env=PERM)
    assert v.refused


@pytest.mark.xfail(strict=True, reason="PIN B2 (P25.06.01 'formal without record refused'): judge() and build_manifest() accept a run_formal verdict for a policy-gated node with NO benchmark record (only judge_benchmarked looks one up); a manifest of gated nodes can therefore be built formal without any benchmark evidence")
def test_pin_a_formal_manifest_requires_benchmark_evidence_for_every_gated_node():
    from tests.test_verify_phase2_temporal_v2r2_identity import DEPS, DS, canon
    _, raw = judge("snap", "data.snapshot", [], "p1", None, env=ENF)
    v0 = judge("snap", "data.snapshot", [], "p1", None, env=ENF)[0]
    v1, feat = judge("feat", "features.build", [raw], "p2", None, env=ENF)
    v2, fc = judge("fc", "forecast.ml_neural", [feat], "p3", "formal", policy_id=POL, env=ENF)
    v3, _ = judge("pf", "portfolio.construct", [fc], "p4", None, env=ENF)
    assert v2.final_verdict == "run_formal"
    with pytest.raises(Exception):
        mf.build_manifest(canon(), {"snap": v0, "feat": v1, "fc": v2, "pf": v3}, dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="formal", env=ENF)


def _reg_with(component):
    reg = Registry()
    reg.register(component)
    return reg


@pytest.mark.parametrize("arch", sorted({a for p in bp.POLICIES.values() for a in p.architectures}))
def test_every_covered_architecture_named_by_an_ungated_component_is_refused(arch, monkeypatch):
    cid = "model.ungated"
    reg = _reg_with(Component(cid, "features", "x", (Port("snapshot", "DataSnapshot"),), (Port("features", "FeatureSet"),), (), library_reason="claims to be a pure library helper that only reshapes columns"))
    monkeypatch.setitem(inh.ROLE_TABLE, cid, "mathematical_operator")
    v, a = judge_benchmarked("n", cid, [], "h", None, config={"model": arch}, env=PERM, registry=reg)
    assert v.refused and a is None and "without a policy" in " ".join(v.reasons)
    v, a = judge_benchmarked("n", cid, [], "h", None, config={"model": "ordinary_least_squares"}, env=PERM, registry=reg)
    assert not v.refused


@pytest.mark.parametrize("spelling", ["LSTM", " lstm", "lstm ", "Lstm"])
def test_documented_limitation_the_covered_architecture_check_is_an_exact_text_match(spelling, monkeypatch):
    """NOT a pin: ``policy_for`` is an exact-name lookup (benchmarks.policy is protected); a differently spelled architecture name on an UNGATED component is not recognised as covered. The registry's own gated
    components restrict ``model`` to a CHOICE of the exact names, so the gap concerns an ungated, library_reason component only."""
    cid = "model.ungated2"
    reg = _reg_with(Component(cid, "features", "x", (Port("snapshot", "DataSnapshot"),), (Port("features", "FeatureSet"),), (), library_reason="claims to be a pure library helper that only reshapes columns"))
    monkeypatch.setitem(inh.ROLE_TABLE, cid, "mathematical_operator")
    v, _ = judge_benchmarked("n", cid, [], "h", None, config={"model": spelling}, env=PERM, registry=reg)
    assert not v.refused


@pytest.mark.xfail(strict=True, reason="PIN B3 (doc/code mismatch): covered_policy_without_gate documents that a node is of a covered kind when its component is of kind 'forecaster', but only the 'model' configuration is consulted: an ungated 'forecaster'-kind component with no model name is accepted")
def test_pin_an_ungated_forecaster_kind_component_is_refused_by_judge_benchmarked(monkeypatch):
    cid = "forecast.ungated"
    reg = _reg_with(_sneaky("forecaster", cid))
    monkeypatch.setitem(inh.ROLE_TABLE, cid, "claim_bearing_artifact")
    v, _ = judge_benchmarked("n", cid, [], "h", "exploratory", env=PERM, registry=reg)
    assert v.refused


def test_judge_benchmarked_refuses_an_unknown_component(tmp_path):
    v, a = judge_benchmarked("n", "no.such.component", [], "h", "formal", env=PERM)
    assert v.refused and a is None


@pytest.mark.parametrize("bad", ["Formal", "FORMAL", "formal ", "library", "promotion", "none", 5, True])
@pytest.mark.xfail(strict=True, reason="PIN B4: judge() / judge_benchmarked() raise a raw KeyError for an unknown requested_tier on a claim-bearing node ('' is refused with a verdict; every other unknown text, number or bool crashes in inheritance._weakest) instead of a refused verdict: the refusal contract is not typed")
def test_pin_an_unknown_requested_tier_is_a_refused_verdict_not_a_keyerror(bad):
    v, a = judge("n", "forecast.ml_neural", [], "h", bad, policy_id=POL, env=PERM)
    assert v.refused and a is None
