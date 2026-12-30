"""INDEPENDENT VERIFICATION round 4: replacements for the OLD tests listed in tests/retired_temporal4.txt (each judged individually; see the table in tracking/updates/verify_phase2_temporal4.json and the report).

The premise that changed is ONE of: (a) judge() no longer lets a policy-gated node run FORMAL without a benchmark record (P25.06.01 R1 fix), so old fixtures that built a formal forecaster from judge() alone no longer exist;
(b) every formal verdict is HMAC-sealed and build_manifest verifies seals (so a hand-built formal verdict is refused: the old 'forged note is trusted' residual is closed); (c) a formal manifest needs the vintage of every dataset
input (vintage-unspecified refused); (d) a formal cache entry needs the holdout ledger on put and get; (e) a persisted cache hit is the exact stored object and the cache is bounded per directory; (f) base-diff guards moved
from ed7136e to the round-3 tip 8275367 because later lead-approved tightening edits landed in the guarded files. The assertions of the old tests are NOT edited; the same questions are asked here of the new behaviour,
usually with the same oracle code imported from the old module. Synthetic data only."""
from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path

import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY
from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment import vintage
from src.experiment import verdict as vd
from src.experiment.nodes import judge_spec
from src.experiment.verdict import EnvironmentRestrictions, judge, judge_benchmarked, verify_verdict_seal
from tests.phase2_v3_helpers import ENF, FLAG, PERM, POL, formal_artifact, real_record
from tests.test_verify_phase2_temporal_v2r2_tiers import ENVS, env_facts, oracle
from tests.test_verify_phase2_temporal_v3_manifest import DS, KW, canon, chain, formal_manifest
from tests.test_verify_phase2_temporal_v3_cache import LEDGER, LEDGER2, key

REPO = Path(__file__).resolve().parents[1]
ROUND3_TIP = "8275367"
H = lambda x: f"hash-{x}"                                                                                     # noqa: E731
OFF = EnvironmentRestrictions.from_environ({vd.GATE_ENV: "off"})


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", "ab" * 32)


@pytest.fixture(scope="module")
def REC():
    root, ident, _ = real_record()
    return root, ident


def fc_formal(REC, nid, ins, env=PERM, tier="formal"):
    root, ident = REC
    return judge_benchmarked(nid, "forecast.ml_neural", ins, H(nid), tier, benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=env)


def raw(nid="snap", env=PERM):
    return judge(nid, "data.snapshot", [], H(nid), None, env=env)[1]


def neutral(nid, ins, comp="features.build", env=PERM):
    return judge(nid, comp, ins, H(nid), None, env=env)


# ---------------------------------------------------------------------------------------------------- tiers (v2_tiers.py), premise (a)
def test_replaces_raw_and_neutral_nodes_do_not_downgrade_a_formal_chain(REC):
    s = raw()
    _, f = neutral("feat", [s])
    v, a = fc_formal(REC, "fc", [f])
    assert v.final_verdict == "run_formal" and a.label.tier == inh.FORMAL and a.label.taint == () and verify_verdict_seal(v)
    _, a2 = neutral("risk", [a], "risk.historical")
    assert a2.label.tier == inh.FORMAL and a2.label.claim_bearing
    v3, a3 = judge("pf", "portfolio.construct", [a2], H("pf"), None, env=PERM)
    assert v3.final_verdict == "run_formal" and a3.label.tier == inh.FORMAL and verify_verdict_seal(v3)


def test_replaces_mixed_claim_bearing_inputs_weakest_wins_and_unclaimed_inputs_never_weaken(REC):
    s = raw()
    _, fa = fc_formal(REC, "fa", [s])
    _, ex = fc_formal(REC, "ex", [s], tier="exploratory")
    _, m = judge("pf", "portfolio.construct", [fa, ex, s], H("pf"), None, env=PERM)
    assert m.label.tier == inh.EXPLORATORY and m.label.taint == ("ex",)
    _, m2 = judge("pf2", "portfolio.construct", [fa, s], H("pf2"), None, env=PERM)
    assert m2.label.tier == inh.FORMAL
    _, only_raw = judge("pf3", "portfolio.construct", [s], H("pf3"), None, env=PERM)
    assert only_raw.label.tier == inh.UNCLAIMED
    _, ex2 = fc_formal(REC, "ex2", [s], tier="exploratory")
    _, both = judge("pf4", "portfolio.construct", [ex, ex2], H("pf4"), None, env=PERM)
    assert both.label.taint == ("ex", "ex2")


def test_replaces_data_flags_travel_separately_from_the_tier(REC):
    synth = inh.derive_output("snap", "data.snapshot", [], "h", data_flags=("synthetic",))
    _, f = neutral("feat", [synth])
    v, a = fc_formal(REC, "fc", [f])
    assert a.label.tier == inh.FORMAL and "synthetic" in a.label.data_flags
    _, e = fc_formal(REC, "ex", [raw()], tier="exploratory")
    assert e.label.data_flags == ()


def test_replaces_the_artifact_seal_is_unkeyed_limitation_still_holds_for_a_non_gated_claim_bearing_node():
    """The unkeyed TaggedArtifact seal is unchanged (tamper evidence, not a security boundary): an in-process forger still mints a valid FORMAL-labelled artifact. What changed is that a GATED node no longer accepts it
    without a record; a non-gated claim-bearing node (portfolio.construct) still does. Stated as a limitation, not a pin."""
    _, e = judge_benchmarked("fc", "forecast.ml_neural", [], H("e"), "exploratory", env=PERM)
    lab = inh.Label(inh.FORMAL, True, (), (), "claim_bearing_artifact")
    forged = inh.TaggedArtifact(e.payload_hash, e.node_id, lab, inh._seal(e.payload_hash, e.node_id, lab))
    assert forged.verify().label.tier == inh.FORMAL
    v, a = judge("pf", "portfolio.construct", [forged], H("pf"), "formal", env=PERM)
    assert v.final_verdict == "run_formal"                                                                    # residual: the downstream non-gated node trusts the label
    v, a = judge("fc2", "forecast.ml_neural", [forged], H("fc2"), "formal", env=PERM)
    assert v.refused and a is None                                                                            # the gated node needs a record whatever the input label says


@pytest.mark.parametrize("env,req,final", [
    (PERM, "formal", "run_formal"), (ENF, "formal", "run_formal"), (FLAG, "formal", "refused"), (OFF, "formal", "refused"),
    (EnvironmentRestrictions.from_environ({vd.GATE_ENV: "ENFORCE"}), "formal", "refused"), (PERM, "exploratory", "run_exploratory"), (ENF, "exploratory", "refused"), (FLAG, "exploratory", "run_exploratory"),
    (OFF, "exploratory", "refused"), (PERM, None, "run_unclaimed"), (ENF, None, "run_unclaimed"), (FLAG, None, "run_unclaimed")])
def test_replaces_operator_floor_verdict_matrix_for_a_gated_forecaster(REC, env, req, final):
    v, _ = fc_formal(REC, "n", [raw()], env, tier=req)
    assert v.final_verdict == final, (env.effective_mode, req, v.reasons)


def test_replaces_cache_reuse_is_re_judged_under_a_stricter_environment_via_the_cache(tmp_path, monkeypatch):
    payload = {"w": [1, 2]}
    ex = judge_benchmarked("fc", "forecast.ml_neural", [], cc._payload_hash(payload), "exploratory", env=PERM)[1]
    fo = formal_artifact(payload)
    cache = cc.ArtifactCache(tmp_path / "c")
    k1, k2 = "exec-v2:" + "1" * 64, "exec-v2:" + "2" * 64
    cache.put(k1, payload, ex)
    cache.put(k2, payload, fo, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2019-01-01T00:00:00Z", "2019-06-01T00:00:00Z"))
    assert cache.get(k1, env=PERM)[1].label.tier == "exploratory"
    with pytest.raises(cc.CacheRefusal, match="forbids exploratory"):
        cache.get(k1, env=ENF)
    with pytest.raises(cc.CacheRefusal, match="cannot certify formal"):
        cache.get(k2, env=FLAG, holdout_ledger=LEDGER)
    for k in (k1, k2):
        with pytest.raises(cc.CacheRefusal):
            cache.get(k, env=OFF, holdout_ledger=LEDGER)
    monkeypatch.setenv(vd.GATE_ENV, "enforce")
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(tmp_path / "c").get(k1)


GATED_IMPL = sorted((c.id, c.policy_id) for c in REGISTRY if c.gated)


@pytest.mark.parametrize("cid,pid", GATED_IMPL)
def test_replaces_every_gated_dag_component_obeys_the_formal_exploratory_floor_matrix(cid, pid):
    impl = bp.get(pid).runner_status
    s = raw()
    root, ident, _ = real_record(pid=pid)
    run = lambda env, req: judge_benchmarked("n", cid, [s], "h", req, benchmark_root=root, benchmark_identity=ident, env=env)          # noqa: E731
    v, a = run(PERM, "exploratory")
    assert v.final_verdict == "run_exploratory" and a.label.tier == inh.EXPLORATORY and a.label.taint == ("n",)
    v, a = run(ENF, "exploratory")
    assert v.final_verdict == "refused" and a is None
    v, a = run(FLAG, "formal")
    assert v.final_verdict == "refused"
    assert judge("n", cid, [s], "h", "formal", env=PERM)[0].refused                                          # judge() alone: no record lookup, so never formal
    v, a = run(PERM, "formal")
    if impl == "not_implemented":
        assert v.final_verdict == "refused" and v.intrinsic_eligibility == "exploratory_only"
    else:
        assert v.final_verdict == "run_formal" and verify_verdict_seal(v)
    assert inh.role_of(cid) == "claim_bearing_artifact"


def test_replaces_gap_judge_takes_the_policy_id_from_the_caller_and_never_resolves_a_benchmark_record():
    import inspect
    assert not any("record" in p or "ladder" in p for p in inspect.signature(judge).parameters)
    assert any("record" in p or "benchmark" in p for p in inspect.signature(judge_benchmarked).parameters)
    v, a = judge("n", "forecast.ml_neural", [raw()], "h", "formal", policy_id=POL, env=PERM)
    assert v.refused and a is None and "judge_benchmarked" in " ".join(v.reasons)                           # the gap is closed: formal needs the lookup


# ---------------------------------------------------------------------------------------------------- floor matrices with the imported oracle (v2r2_tiers.py), premise (a)
def lineages(REC):
    r = raw()
    fe = fc_formal(REC, "fe", [r], tier="exploratory")[1]
    ff = fc_formal(REC, "ff", [r])[1]
    return {None: [r], "exploratory": [fe], "formal": [ff]}


@pytest.mark.parametrize("envname", sorted(ENVS))
@pytest.mark.parametrize("lineage", [None, "exploratory", "formal"])
def test_replaces_the_floor_matrix_for_neutral_and_raw_nodes_matches_the_oracle(REC, envname, lineage):
    env = EnvironmentRestrictions.from_environ(ENVS[envname])
    rawv = ENVS[envname].get("QUANT_BENCHMARK_GATE")
    LIN = lineages(REC)
    assert (env.effective_mode, env.exploratory_available, env.formal_available) == env_facts(rawv)
    for comp in ("features.build", "adapter.artifact_from_report", "risk.historical"):
        v, a = judge("n", comp, LIN[lineage], "hn", None, env=env)
        assert v.final_verdict == oracle(rawv, "neutral", lineage, None), (envname, lineage, comp)
        assert (a is None) == v.refused


@pytest.mark.parametrize("envname", sorted(ENVS))
@pytest.mark.parametrize("lineage", [None, "exploratory", "formal"])
@pytest.mark.parametrize("requested", [None, "exploratory", "formal"])
def test_replaces_the_floor_matrix_for_claim_bearing_nodes_matches_the_oracle(REC, envname, lineage, requested):
    env = EnvironmentRestrictions.from_environ(ENVS[envname])
    rawv = ENVS[envname].get("QUANT_BENCHMARK_GATE")
    LIN = lineages(REC)
    v, a = fc_formal(REC, "n", LIN[lineage], env, tier=requested)                                              # the record look-up is the formal path
    want = oracle(rawv, "claim", lineage, requested)
    if want == "run_formal" and requested is None:
        want = "refused"                                                                                       # STRICTER than the old oracle (premise a): a gated trainer inheriting a formal lineage without a request has no record of its OWN: it cannot run formal
    assert v.final_verdict == want, (envname, lineage, requested, v.reasons)
    assert (a is None) == v.refused
    if a is not None:
        assert a.label.tier == {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict]


def test_replaces_a_formal_request_over_an_exploratory_ancestor_is_refused_directly_transitively_and_through_neutral_nodes(REC):
    LIN = lineages(REC)
    ex = LIN["exploratory"][0]
    v, a = fc_formal(REC, "f", [ex])
    assert v.refused and a is None
    mid = ex
    for i in range(4):
        _, mid = judge(f"m{i}", "features.build", [mid], f"hm{i}", None, env=PERM)
    assert mid.label.tier == "exploratory" and mid.label.taint == ex.label.taint
    assert fc_formal(REC, "f2", [mid])[0].refused
    with pytest.raises(inh.TaintError):
        inh.derive_output("f3", "forecast.ml_neural", [mid], "h3", requested_tier="formal")
    v, a = judge("f4", "portfolio.construct", [LIN["formal"][0], ex], "h4", None, env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.taint == ex.label.taint


def test_replaces_a_formal_manifest_requires_benchmark_evidence_for_every_gated_node(REC):
    _, raw_ = judge("snap", "data.snapshot", [], "p1", None, env=ENF)
    v0 = judge("snap", "data.snapshot", [], "p1", None, env=ENF)[0]
    v1, feat = judge("feat", "features.build", [raw_], "p2", None, env=ENF)
    v2, fc = judge("fc", "forecast.ml_neural", [feat], "p3", "formal", env=ENF)
    assert v2.refused and fc is None                                                                           # judge() no longer even produces a formal gated verdict
    v3, _ = judge("pf", "portfolio.construct", [], "p4", None, env=ENF)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon("formal"), {"snap": v0, "feat": v1, "fc": v2, "pf": v3}, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)
    root, ident = REC                                                                                           # a hand-built formal verdict with a record note and no valid seal: refused too
    vs, _ = chain("formal", ENF, root, ident)
    ex, _ = judge("fc", "forecast.ml_neural", [], "p3", "exploratory", policy_id=POL, env=PERM)
    forged = dataclasses.replace(ex, final_verdict="run_formal", environment_restrictions=ENF.as_dict(), label=inh.Label("formal", True, (), (), "claim_bearing_artifact"),
                                 reasons=("benchmark record deadbeef of policy x: passed",))
    with pytest.raises(iv.IdentityError, match="seal"):
        mf.build_manifest(canon("formal"), {**vs, "fc": forged}, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)


# ---------------------------------------------------------------------------------------------------- v2_fixes / fixes_r2 / v3_manifest, premises (a)(b)(c)
def test_replaces_the_floor_and_the_lowered_gate_apply_to_pass_through_nodes(REC):
    ex = fc_formal(REC, "fc", [raw()], tier="exploratory")[1]
    v, a = judge("t", "features.build", [ex], "h", None, env=ENF)
    assert v.refused and a is None
    v, a = judge("t", "features.build", [ex], "h", None, env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.taint == ("fc",)
    with pytest.raises(inh.TaintError):
        inh.derive_output("pf", "portfolio.construct", [a], "h2", requested_tier="formal")
    f = fc_formal(REC, "fc2", [], tier="formal")[1]
    for env in (FLAG, EnvironmentRestrictions.from_environ({vd.GATE_ENV: "bogus"})):
        v, a2 = judge("t", "features.build", [f], "h", None, env=env)
        assert v.refused and a2 is None
    assert judge("t", "features.build", [f], "h", None, env=ENF)[0].final_verdict == "run_formal"
    assert judge("t", "features.build", [ex], "h", None, env=FLAG)[0].final_verdict == "run_exploratory"


def test_replaces_the_lowered_gate_matrix_is_consistent_for_requested_and_inherited_formal(REC):
    f = fc_formal(REC, "f", [], tier="formal")[1]
    for env in (FLAG, OFF):
        for comp, req in (("forecast.ml_neural", None), ("forecast.ml_neural", "formal"), ("features.build", None), ("portfolio.construct", None)):
            v, a = judge("n", comp, [f], "h", req, policy_id=POL if comp == "forecast.ml_neural" else None, env=env)
            assert v.refused and a is None, (comp, req, env.effective_mode)
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [f], "h", None, env=ENF)
    assert v.refused                                                                                           # STRICTER than the old test (premise a): inherited formal is not enough for a gated trainer, it needs its own record
    v, _ = fc_formal(REC, "n", [f], ENF)
    assert v.final_verdict == "run_formal"
    v, _ = judge("n", "forecast.ml_neural", [f], "h", "exploratory", policy_id=POL, env=FLAG)
    assert v.final_verdict == "run_exploratory"


def _fm(REC, **kw):
    root, ident = REC
    vs, _ = judge_spec(canon("formal"), payload_hashes={n: "p" + n for n in ("snap", "feat", "fc", "pf")}, benchmark_root=root, benchmark_identities={"fc": ident}, env=ENF)
    return mf.build_manifest(canon("formal"), vs, research_tier="formal", env=ENF, **{**KW, **kw})


def test_replaces_latest_vintage_data_is_labelled_revised_and_cannot_support_a_formal_run(REC):
    assert vintage.data_flags({"p": "latest_vintage"}) == ("revised_data",)
    vs, _ = judge_spec(canon("exploratory"), payload_hashes={n: "p" + n for n in ("snap", "feat", "fc", "pf")}, env=PERM)
    m = mf.build_manifest(canon("exploratory"), vs, research_tier="exploratory", env=PERM, data_vintage={"prices": "latest_vintage"}, **KW)
    assert m["data_vintage"] == {"by_input": {"prices": "latest_vintage"}, "labels": ["revised-data"]}
    with pytest.raises(iv.IdentityError, match="hindsight"):
        _fm(REC, data_vintage={"prices": "latest_vintage"})
    assert mf.build_manifest(canon("exploratory"), vs, research_tier="exploratory", env=PERM, **KW)["data_vintage"]["labels"] == ["vintage-unspecified"]
    assert _fm(REC, data_vintage={"prices": "first_release"})["data_vintage"]["labels"] == []
    with pytest.raises(iv.IdentityError):
        _fm(REC, data_vintage={"prices": "weird"})


def test_replaces_corrected_formal_with_an_unspecified_vintage_is_REFUSED_now_and_recorded_for_exploratory(REC):
    for kw in ({}, {"data_vintage": {"prices": "unspecified"}}):
        with pytest.raises(iv.IdentityError, match="vintage-unspecified"):
            _fm(REC, **kw)
    vs, _ = judge_spec(canon("exploratory"), payload_hashes={n: "p" + n for n in ("snap", "feat", "fc", "pf")}, env=PERM)
    m = mf.build_manifest(canon("exploratory"), vs, research_tier="exploratory", env=PERM, data_vintage={"prices": "unspecified"}, **KW)
    assert m["data_vintage"]["labels"] == ["vintage-unspecified"] and m["inputs"]["research_tier"] == "exploratory"


def test_replaces_corrected_a_forged_formal_verdict_is_refused_even_with_a_forged_record_note(REC):
    root, ident = REC
    vs, _ = chain("formal", ENF, root, ident)
    ex, _ = judge("fc", "forecast.ml_neural", [], "p3", "exploratory", policy_id=POL, env=PERM)
    forged = dataclasses.replace(ex, final_verdict="run_formal", environment_restrictions=ENF.as_dict(), label=inh.Label("formal", True, (), (), "claim_bearing_artifact"))
    noted = dataclasses.replace(forged, reasons=forged.reasons + ("benchmark record forged-by-hand",))
    for bad in (forged, noted, dataclasses.replace(noted, seal="0" * 64), dataclasses.replace(noted, seal=vs["fc"].seal)):
        with pytest.raises(iv.IdentityError):
            mf.build_manifest(canon("formal"), {**vs, "fc": bad}, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)


def test_replaces_the_per_node_gate_the_formal_flag_cannot_be_obtained_without_a_record_even_with_judge_alone():
    v2, fc = judge("fc", "forecast.ml_neural", [], "p3", "formal", policy_id=POL, env=ENF)
    assert v2.refused and fc is None and not any(r.startswith("benchmark record ") for r in v2.reasons)


def test_replaces_a_node_verdict_forged_with_a_record_note_is_refused_now(REC):
    root, ident = REC
    vs, _ = chain("formal", ENF, root, ident)
    ex, _ = judge("fc", "forecast.ml_neural", [], "p3", "exploratory", policy_id=POL, env=PERM)
    forged = dataclasses.replace(ex, final_verdict="run_formal", environment_restrictions=ENF.as_dict(), label=inh.Label("formal", True, (), (), "claim_bearing_artifact"), reasons=("benchmark record deadbeef of policy x: passed",))
    with pytest.raises(iv.IdentityError, match="seal"):
        mf.build_manifest(canon("formal"), {**vs, "fc": forged}, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"}, **KW)


def test_replaces_formal_manifest_over_real_records_with_a_stated_vintage_identity_and_contract(REC):
    m = formal_manifest(REC)
    e_vs, _ = judge_spec(canon("exploratory"), payload_hashes={n: "p" + n for n in ("snap", "feat", "fc", "pf")}, env=PERM)
    e = mf.build_manifest(canon("exploratory"), e_vs, research_tier="exploratory", env=PERM, data_vintage={"prices": "point_in_time"}, **KW)
    assert e["identities"]["execution_identity"] != m["identities"]["execution_identity"] and m["data_vintage"]["labels"] == []
    em = mf.to_experiment_manifest_contract(m, created="2024-01-01T00:00:00Z", evidence_kind="simulated", source="simulated")
    assert em.experiment_id == m["manifest_id"]
    from src.research import contracts as C
    for bad in ("2026-12-24T00:00:00", "2026-12-24"):
        with pytest.raises(C.ContractError):
            mf.to_experiment_manifest_contract(m, created=bad, evidence_kind="simulated", source="simulated")
    assert mf.render_report_markdown(mf.build_report(m))


# ---------------------------------------------------------------------------------------------------- cache premises (d)(e)
def _entry(cache, k, tier="exploratory", payload=None, ledger=None):
    payload = payload if payload is not None else {"w": [1, 2, 3]}
    if tier == "formal":
        art = formal_artifact(payload)
        cache.put(k, payload, art, holdout_ledger=ledger or LEDGER, assets=["ZZZ"], window=("2019-01-01T00:00:00Z", "2019-06-01T00:00:00Z"))
    else:
        art = judge_benchmarked("fc", "forecast.ml_neural", [], cc._payload_hash(payload), tier, env=PERM)[1]
        cache.put(k, payload, art, holdout_ledger=ledger)
    return payload, art


def test_replaces_a_policy_version_bump_misses_a_formal_entry(monkeypatch):
    c = cc.ArtifactCache()
    k = key(research_tier="formal")
    _entry(c, k, tier="formal")
    assert c.get(k, env=PERM, holdout_ledger=LEDGER) is not None
    monkeypatch.setattr(bp, "VERSION", bp.VERSION + 1)
    assert c.get(key(research_tier="formal", policy_version=bp.VERSION), env=PERM, holdout_ledger=LEDGER) is None
    k0 = key(research_tier="formal")
    k1 = key(research_tier="formal", semantic_hash=iv.semantic_spec_hash(canon()), policy_version=bp.VERSION)
    assert k1 != k0


def test_replaces_the_cache_never_serves_a_tier_the_current_environment_forbids_and_a_foreign_key_is_a_miss():
    c = cc.ArtifactCache()
    k = key()
    _entry(c, k)
    with pytest.raises(cc.CacheRefusal, match="exploratory"):
        c.get(k, env=ENF)
    kf = key(research_tier="formal")
    _entry(c, kf, tier="formal")
    with pytest.raises(cc.CacheRefusal, match="formal"):
        c.get(kf, env=FLAG, holdout_ledger=LEDGER)
    assert c.get(iv.legacy_spec_hash(canon()), env=PERM) is None and c.get("dataset-v2:" + "a" * 64, env=PERM) is None
    with pytest.raises(iv.IdentityError):
        _entry(c, "dataset-v2:" + "a" * 64)


def test_replaces_semantic_hash_bump_from_a_policy_version_change_makes_formal_entries_miss(monkeypatch, tmp_path):
    cache = cc.ArtifactCache(tmp_path / "c")
    k0 = key(research_tier="formal")
    _entry(cache, k0, tier="formal")
    monkeypatch.setattr(bp, "VERSION", bp.VERSION + 1)
    k1 = key(research_tier="formal", semantic_hash=iv.semantic_spec_hash(canon()), policy_version=bp.VERSION)
    assert k1 != k0 and cache.get(k1, env=PERM, holdout_ledger=LEDGER) is None


def test_replaces_put_refuses_a_label_that_does_not_describe_the_payload_and_non_cacheable_payloads(tmp_path):
    import numpy as np
    cache = cc.ArtifactCache(tmp_path / "c")
    art = judge_benchmarked("fc", "forecast.ml_neural", [], "artifact-v1:" + "1" * 64, "exploratory", env=PERM)[1]
    with pytest.raises(cc.CacheRefusal):
        cache.put(key(), {"w": 1}, art)
    for bad in ({"w": float("nan")}, {"w": {1, 2}}):
        with pytest.raises((ValueError, TypeError)):
            cc._payload_hash(bad)
    assert cc._payload_hash({"w": np.arange(3)}).startswith("artifact-v1:")                                    # premise change: numpy arrays are now cached EXACTLY (tagged encoding), not refused
    with pytest.raises(cc.CacheRefusal):
        cc._payload_hash({"w": object()})


def test_replaces_a_pin_is_persisted_and_honoured_by_a_second_instance(tmp_path):
    a = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    k0 = key(seed=0)
    _entry(a, k0)
    a.pin(k0)
    b = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    _entry(b, key(seed=1))
    _entry(b, key(seed=2))
    assert (tmp_path / "c" / (k0.replace(":", "_") + ".json")).exists()                                         # the pin is recorded in the entry file, so the second instance honours it


def test_replaces_recency_survives_a_restart(tmp_path):
    a = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    k0, k1, k2 = key(seed=0), key(seed=1), key(seed=2)
    _entry(a, k0)
    _entry(a, k1)
    a.get(k0, env=PERM)
    b = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    _entry(b, k2)
    assert b.get(k0, env=PERM) is not None and b.get(k1, env=PERM) is None                                      # the get bumped k0: k1 (least recently used) goes, as in the live instance


def test_replaces_two_instances_on_one_root_respect_one_bound(tmp_path):
    a, b = cc.ArtifactCache(tmp_path / "c", max_entries=3), cc.ArtifactCache(tmp_path / "c", max_entries=3)
    for i in range(3):
        _entry(a, key(seed=i))
    assert len(a) == 3 and len(b) == 3
    _entry(b, key(seed=9))
    assert len(list((tmp_path / "c").glob("exec-v*_*.json"))) == 3


def test_replaces_holdout_ledger_state_is_recorded_on_put_and_checked_on_get_with_a_synthetic_ledger():
    c = cc.ArtifactCache()
    k = key()
    _entry(c, k, ledger=LEDGER)
    with pytest.raises(cc.CacheRefusal):                                                                         # an entry stored with a ledger and no scope is refused when the caller supplies none
        c.get(k, env=PERM, holdout_ledger=LEDGER)
    with pytest.raises(cc.CacheRefusal, match="ledger"):
        c.get(k, env=PERM, holdout_ledger=LEDGER2)
    with pytest.raises(cc.CacheRefusal, match="consumed holdout"):
        c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["aaa"], window=("2020-06-01T00:00:00Z", "2020-07-01T00:00:00Z"))
    assert c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2020-06-01T00:00:00Z", "2020-07-01T00:00:00Z")) is not None
    assert c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["AAA"], window=("2022-01-01T00:00:00Z", "2022-02-01T00:00:00Z")) is not None
    for kw in (dict(assets=["AAA"]), dict(holdout_ledger={"schema": "x", "holdouts": []}), dict(assets=["AAA"], window=("2020-06-01 00:00:00", "2020-07-01T00:00:00Z"))):
        with pytest.raises(cc.CacheRefusal):
            c.get(k, **{"env": PERM, "holdout_ledger": LEDGER, **kw})


def test_replaces_a_lowered_gate_refuses_a_cached_formal_entry_with_the_ledger():
    c = cc.ArtifactCache()
    k = key(research_tier="formal")
    p = {"w": [1]}
    _entry(c, k, tier="formal", payload=p)
    assert c.get(k, env=ENF, holdout_ledger=LEDGER)[1].label.tier == "formal"
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=FLAG, holdout_ledger=LEDGER)
    assert ("gate_lowered", k) in c.events


# ---------------------------------------------------------------------------------------------------- base-diff guards moved to the round-3 tip (premise (f))
def git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)


def test_replaces_protected_files_are_untouched_since_the_round3_tip():
    """policy.py / experiments.py / identity.py changed between ed7136e and 8275367 by LEAD-approved edits that I read in full: policy.py (checked_counts on paired_loss_test, operator_floor FAIL-CLOSED on any value but unset or 'flag', research_mode
    refusal for an invalid gate, SPEC_DISCREPANCY text AMENDED A-001: only tightening, no new family); experiments.py (additive validation_label columns + migration, leaderboard order by validation status; spec_hash code untouched); identity.py
    (Arrow timestamp safe cast: an out-of-range instant is refused instead of wrapped; dataset-v2 hashes of 200 fixtures identical, test below); revisions.py (strict naive-clock gate, naive_clock='refuse' default). Since 8275367 NONE changed."""
    if git("cat-file", "-t", ROUND3_TIP).returncode != 0:
        pytest.skip("round-3 tip not available")
    for f in ("src/benchmarks/policy.py", "src/framework/experiments.py", "src/experiment/validate.py", "src/experiment/config.py", "src/dataplatform/temporal.py", "src/dataplatform/identity.py", "src/dataplatform/revisions.py"):
        assert git("diff", "--quiet", ROUND3_TIP, "--", f).returncode == 0, f
    out = git("diff", ROUND3_TIP, "--", "src/experiment/registry.py").stdout
    assert [l for l in out.splitlines() if l.startswith("-") and not l.startswith("---")] == []              # registry.py: nothing removed since the round-3 tip


def test_replaces_the_sweep_and_dag_test_edits_removed_nothing_since_the_round3_tip():
    for f in ("tests/test_time_parse_sweep.py", "tests/test_experiment_dag.py"):
        d = git("diff", ROUND3_TIP, "--", f).stdout
        assert [l for l in d.splitlines() if l.startswith("-") and not l.startswith("---")] == [], f


def test_replaces_legacy_source_files_are_unchanged_since_the_round3_tip():
    for f in ("src/framework/experiments.py", "src/experiment/validate.py", "src/experiment/config.py", "src/benchmarks/policy.py"):
        assert git("diff", "--quiet", ROUND3_TIP, "--", f).returncode == 0, f


@pytest.mark.parametrize("base", ["ed7136e", ROUND3_TIP])
def test_replaces_dataset_v2_hashes_of_200_fixtures_are_byte_identical_to_the_older_bases(tmp_path, base):
    import tests.test_verify_phase2_temporal_v2r2_identity as T
    arch = subprocess.run(["git", "archive", base, "src"], cwd=REPO, capture_output=True)
    if arch.returncode != 0:
        pytest.skip(f"base commit {base} not available")
    subprocess.run(["tar", "-x", "-C", str(tmp_path)], input=arch.stdout, check=True)
    old, new = T._fixture_hashes(tmp_path), T._fixture_hashes(REPO)
    assert len(old) == len(new) == 200 and old == new and all(h[0].startswith("dataset-v2:") for h in new)
