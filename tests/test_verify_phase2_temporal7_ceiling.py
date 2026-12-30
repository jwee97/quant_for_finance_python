"""INDEPENDENT VERIFICATION round 7 (P25.06.01): the stored-claim ceiling (data.ml_experiment_report), verdict / label / manifest agreement, ceilings stacking, cache and JSON round trips, forged labels.
The verifier wrote none of the code. Synthetic data, real stored benchmark records on temp roots, no network, no holdout.

The oracle below is written from the documented rules (inheritance.py module docstring, verdict.judge docstring, the row's criteria), NOT by calling the code under test.
Strict-xfail RESIDUAL tests (R7-*) record documented limits that are NOT verdict-driving; when fixed they XPASS (strict) and the decorator is removed, never the assertion edited."""
from __future__ import annotations

import dataclasses
import itertools
import json
import random

import pytest

from src.experiment import REGISTRY, validate_spec
from src.experiment import cache as cc
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment.nodes import judge_spec
from src.experiment.verdict import (EnvironmentRestrictions, VerdictSealError, judge, judge_benchmarked, seal_verdict, verify_verdict_seal)
from src.ml.deep import integrity
from tests.phase2_v3_helpers import ENF, FLAG, PERM, real_record
from tests.test_verify_phase2_temporal_v3_manifest import KW, node

STORED = "data.ml_experiment_report"
VARIED = "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41"
BAD_ENV = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "off"})
ENVS = {"enforce": ENF, "unset": PERM, "flag": FLAG, "invalid": BAD_ENV}
AVAIL = {"enforce": (True, False), "unset": (True, True), "flag": (False, True), "invalid": (False, False)}   # (formal available, exploratory available)
TIERS = [None, "formal", "exploratory"]


def h(c):
    return "artifact-v1:" + c * 64


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()


def test_the_environment_availability_table_used_by_the_oracle_is_the_codes():
    for n, e in ENVS.items():
        assert (e.formal_available, e.exploratory_available) == AVAIL[n], n


def label_verdict_agree(v, a):
    if a is None:
        return True
    return {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict] == a.label.tier


# ------------------------------------------------------------------------------------------------ 1. every stored-report component x tier x env x lineage
def lineage(kind):
    """claim-bearing inputs of a stored-report node: none / a formal / an exploratory / an unclaimed raw input"""
    if kind == "none":
        return []
    _, raw = judge("snap", "data.snapshot", [], h("1"), None, env=PERM)
    if kind == "raw":
        return [raw]
    if kind == "exploratory":
        return [judge("pf0", "portfolio.construct", [judge_benchmarked("fc0", "forecast.ml_neural", [raw], h("2"), "exploratory", env=PERM)[1]], h("3"), None, env=PERM)[1]]
    if kind == "formal":
        root, ident, _ = real_record()
        fc = judge_benchmarked("fc0", "forecast.ml_neural", [raw], h("2"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=PERM)[1]
        assert fc.label.tier == "formal"
        return [fc]
    raise AssertionError(kind)


@pytest.mark.parametrize("env_name", list(ENVS))
@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("lin", ["none", "raw", "exploratory", "formal"])
@pytest.mark.parametrize("entry", ["judge", "judge_benchmarked"])
def test_a_stored_report_is_never_formal_never_unclaimed_and_never_unsealed_exploratory_where_the_gate_allows(env_name, tier, lin, entry):
    env = ENVS[env_name]
    ins = lineage(lin)
    fn = judge if entry == "judge" else judge_benchmarked
    v, a = fn("rep", STORED, ins, h("a"), tier, env=env)
    formal_ok, expl_ok = AVAIL[env_name]
    assert v.final_verdict != "run_formal" and v.final_verdict != "run_unclaimed"
    assert v.seal is None                                     # only formal verdicts are sealed
    assert label_verdict_agree(v, a)
    if env_name == "invalid" or not expl_ok:
        assert v.refused and a is None
    elif tier == "formal" and (not formal_ok or lin == "exploratory"):
        assert v.refused and a is None, (v.final_verdict, v.reasons)      # a formal REQUEST is refused where formal cannot be certified (flag/invalid) or over an exploratory input
    else:
        assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and "rep" in a.label.taint and a.label.claim_bearing


def test_formal_refused_under_the_floor_and_runs_exploratory_otherwise_is_the_claimed_matrix():
    got = {n: judge("rep", STORED, [], h("a"), "formal", env=e)[0].final_verdict for n, e in ENVS.items()}
    assert got == {"enforce": "refused", "unset": "run_exploratory", "flag": "refused", "invalid": "refused"}, got
    got = {n: judge("rep", STORED, [], h("a"), None, env=e)[0].final_verdict for n, e in ENVS.items()}
    assert got == {"enforce": "refused", "unset": "run_exploratory", "flag": "run_exploratory", "invalid": "refused"}, got


def test_the_stored_component_resolves_exploratory_for_none_exactly_as_for_an_explicit_exploratory_request():
    for n, e in ENVS.items():
        v0, a0 = judge("rep", STORED, [], h("a"), None, env=e)
        v1, a1 = judge("rep", STORED, [], h("a"), "exploratory", env=e)
        assert v0.final_verdict == v1.final_verdict and (a0 is None) == (a1 is None)
        if a0 is not None:
            assert a0.label == a1.label


@pytest.mark.parametrize("env_name", ["unset", "flag"])
def test_multi_input_stored_report_with_a_formal_and_an_exploratory_input_is_exploratory_and_two_stored_reports_fan_in(env_name):
    env = ENVS[env_name]
    ins = lineage("formal") + lineage("exploratory")
    v, a = judge("rep", STORED, ins, h("a"), None, env=env)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory"
    _, r1 = judge("r1", STORED, [], h("1"), None, env=env)
    _, r2 = judge("r2", STORED, [], h("2"), None, env=env)
    v, a = judge("pf", "portfolio.construct", [r1, r2], h("f"), "formal", env=env)
    assert v.refused and a is None                                            # a formal node cannot consume two stored reports
    v, a = judge("pf", "portfolio.construct", [r1, r2], h("f"), None, env=env)
    assert a.label.tier == "exploratory" and set(a.label.taint) == {"r1", "r2"}


# ------------------------------------------------------------------------------------------------ 2. ceilings stacking: independent oracle over random DAGs
RAW = ["data.snapshot"]
NEUTRAL = ["features.build", "risk.historical", "adapter.artifact_from_report", "adapter.manifest_from_experiment"]
BASELINES = ["baseline.naive", "baseline.historical_mean", "baseline.persistence", "baseline.random_walk", "baseline.seasonal_naive", "baseline.ridge"]
GATED = "forecast.ml_neural"
UNGATED_CLAIM = "portfolio.construct"
KINDS = RAW + NEUTRAL + BASELINES + [STORED, GATED, UNGATED_CLAIM]


def weakest(ts):
    ts = [t for t in ts if t]
    return min(ts, key=lambda t: {"exploratory": 1, "formal": 2}[t]) if ts else None


def oracle(comp, requested, ins, env_name):
    """ins: list of states ``{tier, claim, untiered}``. Returns the state dict of the output or None for a refusal."""
    formal_ok, expl_ok = AVAIL[env_name]
    claims = [i for i in ins if i["claim"]]
    inh_tier = weakest(i["tier"] for i in claims)
    untiered = any(i["untiered"] for i in ins)
    if comp in RAW:
        return {"tier": "unclaimed", "claim": False, "untiered": False}
    if comp in NEUTRAL:
        if not claims:
            return {"tier": "unclaimed", "claim": False, "untiered": untiered}
        if env_name == "invalid" or (inh_tier == "exploratory" and not expl_ok) or (inh_tier == "formal" and (not formal_ok or untiered)):
            return None
        return {"tier": inh_tier, "claim": True, "untiered": untiered}
    # claim-bearing
    if env_name == "invalid":
        return None
    r = requested
    if comp == GATED and r is None:
        r = "exploratory"
    if r is None and comp == UNGATED_CLAIM and not claims:
        return {"tier": "unclaimed", "claim": False, "untiered": True}
    if r == "formal" and (not formal_ok or inh_tier == "exploratory" or comp in BASELINES):      # a baseline is intrinsically exploratory-only: a formal REQUEST is refused (the stored report is downgraded instead: see R7-E1)
        return None
    if r == "exploratory" and not expl_ok:
        return None
    own = r
    if comp in BASELINES or comp == STORED:
        own = weakest([own, "exploratory"])
    tier = weakest([own, inh_tier])
    if tier is None:
        return {"tier": "unclaimed", "claim": False, "untiered": True}
    if tier == "formal" and (not formal_ok or untiered):
        return None
    if tier == "exploratory" and r != "exploratory" and not expl_ok:
        return None
    return {"tier": tier, "claim": True, "untiered": untiered}


def run_random_dag(rng, env_name, root, ident):
    env = ENVS[env_name]
    n = rng.randint(2, 7)
    outs, states, log = {}, {}, []
    for i in range(n):
        comp = rng.choice(KINDS)
        req = rng.choice(TIERS) if comp not in RAW + NEUTRAL else None
        parents = rng.sample(sorted(outs), k=rng.randint(0, min(3, len(outs)))) if outs and comp not in RAW else []
        nid = f"n{i}"
        ins_live = [outs[p] for p in parents if outs[p] is not None]
        refused_parent = any(outs[p] is None and states[p] is None for p in parents)
        if refused_parent:
            outs[nid], states[nid] = None, None
            log.append((nid, comp, req, parents, "refused-parent"))
            continue
        kw = {}
        if comp == GATED:
            kw = {"config": {"model": "lstm"}}
            if req == "formal":
                kw.update(benchmark_root=root, benchmark_identity=ident)
        v, a = judge_benchmarked(nid, comp, ins_live, h(chr(97 + i)), req, env=env, **kw)
        exp = oracle(comp, req, [states[p] for p in parents], env_name)
        log.append((nid, comp, req, parents, v.final_verdict, None if a is None else a.label.tier, exp))
        if exp is None:
            assert v.refused and a is None, (env_name, log, v.reasons)
            outs[nid], states[nid] = None, None
            continue
        assert not v.refused and a is not None, (env_name, log, v.reasons)
        assert label_verdict_agree(v, a), (env_name, log)
        assert a.label.tier == exp["tier"] and a.label.claim_bearing == exp["claim"], (env_name, log)
        assert (inh.UNTIERED_FLAG in a.label.data_flags) == exp["untiered"] or exp["tier"] != "unclaimed", (env_name, log, a.label)
        if v.final_verdict == "run_formal":
            assert verify_verdict_seal(v) and comp not in BASELINES and comp != STORED, log
        else:
            assert v.seal is None
        if a.label.tier == "exploratory":
            assert a.label.taint, log
        outs[nid], states[nid] = a, exp
    return log


@pytest.mark.parametrize("env_name", ["enforce", "unset", "flag", "invalid"])
def test_random_dags_match_the_independent_oracle_in_every_ceiling_order(env_name):
    root, ident, _ = real_record()
    rng = random.Random(20261230 + sum(map(ord, env_name)))
    for _ in range(400):
        run_random_dag(rng, env_name, root, ident)


def test_every_ordered_pair_and_triple_of_ceilings_in_every_environment():
    """stored (STORED_CLAIM_CEILING), baseline (baseline_ceiling), floor and lineage in all orders: exhaustive over 1..3 chained claim-bearing links"""
    root, ident, _ = real_record()
    links = [STORED, "baseline.naive", "baseline.ridge", GATED, UNGATED_CLAIM, "features.build", "adapter.artifact_from_report"]
    count = 0
    for env_name in ENVS:
        env = ENVS[env_name]
        for depth in (1, 2, 3):
            for chain_ in itertools.product(links, repeat=depth):
                for last_req in TIERS:
                    cur, st = [], []
                    ok = True
                    for i, comp in enumerate(chain_):
                        req = last_req if i == depth - 1 and comp not in RAW + NEUTRAL else ("exploratory" if comp == GATED and i < depth - 1 else None)
                        kw = {}
                        if comp == GATED:
                            kw = {"config": {"model": "lstm"}}
                            if req == "formal":
                                kw.update(benchmark_root=root, benchmark_identity=ident)
                        v, a = judge_benchmarked(f"n{i}", comp, cur, h("a"), req, env=env, **kw)
                        exp = oracle(comp, req, st, env_name)
                        assert (exp is None) == (a is None), (env_name, chain_, last_req, i, v.reasons, exp)
                        if exp is None:
                            ok = False
                            break
                        assert a.label.tier == exp["tier"], (env_name, chain_, last_req, i)
                        cur, st = [a], [exp]
                    count += 1
    assert count > 1500


# ------------------------------------------------------------------------------------------------ 3. verdict / label / manifest agreement over the full product
def spec_with_stored(mode="exploratory"):
    return {"spec_version": 1, "name": "d", "notes": "n", "root_seed": 7, "nodes": [
        node("rep", STORED, {"run_id": "r1"}), node("adapt", "adapter.artifact_from_report"),
        node("snap", "data.snapshot", {"dataset": "d1", "assets": ["SPY", "QQQ"], "start": "2015-01-01", "end": "2020-01-01", "as_of": "2020-01-02"}), node("feat", "features.build", {"feature_set": "basic"}),
        node("fc", "forecast.ml_neural", {"model": "lstm", "params": {"epochs": 3}, "research_mode": mode, "horizon": 21}), node("pf", "portfolio.construct", {"objective": "risk_parity", "cost_bps": 1.0})],
        "edges": [{"from": "rep.report", "to": "adapt.report"}, {"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "fc.features"}, {"from": "fc.forecast", "to": "pf.forecast"}]}


def spec_plain(mode="exploratory"):
    s = spec_with_stored(mode)
    s["nodes"] = [n for n in s["nodes"] if n["id"] not in ("rep", "adapt")]
    s["edges"] = [e for e in s["edges"] if "rep" not in e["from"]]
    return s


VINT = {"prices": "point_in_time"}


@pytest.mark.parametrize("env_name", ["enforce", "unset", "flag"])
@pytest.mark.parametrize("mode", ["formal", "exploratory"])
@pytest.mark.parametrize("with_stored", [True, False])
@pytest.mark.parametrize("research_tier", ["library", "exploratory", "formal", "promotion"])
def test_manifest_over_the_full_product_agrees_with_verdicts_and_labels(env_name, mode, with_stored, research_tier):
    env = ENVS[env_name]
    cs = validate_spec(spec_with_stored(mode) if with_stored else spec_plain(mode)).spec
    root, ident, _ = real_record()
    hashes = {n["id"]: h(chr(97 + i)) for i, n in enumerate(cs["nodes"])}
    verdicts, arts = judge_spec(cs, payload_hashes=hashes, benchmark_root=root, benchmark_identities={"fc": ident}, env=env)
    for n, v in verdicts.items():
        assert label_verdict_agree(v, arts[n]) or v.refused
    claim_final = [v.final_verdict for v in verdicts.values() if v.role in inh.CLAIM_ROLES or (v.label is not None and v.label.claim_bearing)]
    expect_ok = "refused" not in claim_final and (research_tier not in ("formal", "promotion") or all(f == "run_formal" for f in claim_final))
    # the stored report (and the pass-through adapter) can never be run_formal, so a formal / promotion manifest with a stored node is never accepted
    try:
        m = mf.build_manifest(cs, verdicts, research_tier=research_tier, env=env, data_vintage=VINT, **KW)
        accepted = True
    except Exception as exc:                                                # noqa: BLE001
        accepted, why = False, str(exc)
    if with_stored and research_tier in ("formal", "promotion"):
        assert not accepted
    if accepted:
        assert expect_ok
        assert json.loads(json.dumps(m)) == m                                   # JSON round trip of the whole manifest
        rep = mf.build_report(json.loads(json.dumps(m)))
        for n, r in rep["nodes"].items():
            lab = m["node_verdicts"][n].get("label")
            assert r["tier"] == (lab["tier"] if lab else "unclaimed")
        if research_tier in ("formal", "promotion"):
            assert not m["taint"]
            at = mf.actual_tiers(verdicts)
            assert all(t["tier"] in ("formal", "unclaimed") for t in at.values())
        # verdict dicts are JSON stable
        for n, v in verdicts.items():
            assert json.loads(json.dumps(v.as_dict())) == v.as_dict()
    else:
        if expect_ok and not (with_stored and research_tier in ("formal", "promotion")):
            pytest.fail(f"a manifest the documented rules accept was refused: {why}")


@pytest.mark.parametrize("research_tier", ["library", "exploratory", "formal", "promotion"])
@pytest.mark.parametrize("claimed,label_tier", [("run_formal", "exploratory"), ("run_exploratory", "formal"), ("run_unclaimed", "exploratory"), ("run_formal", "unclaimed"), ("run_exploratory", "unclaimed")])
def test_build_manifest_refuses_every_hand_set_verdict_label_disagreement_at_every_research_tier(research_tier, claimed, label_tier):
    cs = validate_spec(spec_plain("exploratory")).spec
    hashes = {n["id"]: h(chr(97 + i)) for i, n in enumerate(cs["nodes"])}
    verdicts, arts = judge_spec(cs, payload_hashes=hashes, env=PERM)
    tgt = "fc" if label_tier != "unclaimed" else "snap"
    v = verdicts[tgt]
    assert v.label is not None
    lab = dataclasses.replace(v.label, tier=label_tier, claim_bearing=label_tier != "unclaimed", taint=("x",) if label_tier == "exploratory" else ())
    forged = dataclasses.replace(v, final_verdict=claimed, label=lab, seal=None)
    if claimed == "run_formal":
        forged = seal_verdict(forged)
    bad = {**verdicts, tgt: forged}
    assert {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[claimed] != label_tier
    if True:
        with pytest.raises(Exception) as ei:
            mf.build_manifest(cs, bad, research_tier=research_tier, env=PERM, data_vintage=VINT, **KW)
        assert "label" in str(ei.value) or "claim-bearing" in str(ei.value) or "tier" in str(ei.value)


# ------------------------------------------------------------------------------------------------ 4. the retired T6-V1 manifest pin, in every currently reachable form
def stored_spec():
    return validate_spec({"spec_version": 1, "name": "d", "notes": "n", "root_seed": 7, "nodes": [node("rep", STORED, {"run_id": "r1"})], "edges": []}).spec


@pytest.mark.parametrize("env_name", ["enforce", "unset", "flag"])
@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("research_tier", ["formal", "promotion"])
def test_original_t6_v1_manifest_attack_the_original_body_in_every_environment(env_name, tier, research_tier):
    """the retired pin's body: judge the stored report with requested_tier='formal', build a formal manifest from that verdict. Reachable forms: [unset] gives a run_exploratory verdict (manifest refuses),
    [enforce]/[flag] gives no artifact (refused verdict, manifest refuses)."""
    env = ENVS[env_name]
    v, a = judge("rep", STORED, [], "p1", tier, env=env)
    assert v.final_verdict != "run_formal"
    with pytest.raises(Exception):
        mf.build_manifest(stored_spec(), {"rep": v}, research_tier=research_tier, env=env, data_vintage=VINT, **KW)


@pytest.mark.parametrize("research_tier", ["formal", "promotion"])
def test_original_attack_with_a_keyed_formal_verdict_over_an_exploratory_label_is_refused(research_tier):
    v, a = judge("rep", STORED, [], "p1", "exploratory", env=PERM)
    forged = seal_verdict(dataclasses.replace(v, final_verdict="run_formal", seal=None))        # the attacker holds the durable key
    assert verify_verdict_seal(forged) and forged.label.tier == "exploratory"
    with pytest.raises(Exception) as ei:
        mf.build_manifest(stored_spec(), {"rep": forged}, research_tier=research_tier, env=PERM, data_vintage=VINT, **KW)
    assert "label" in str(ei.value)


@pytest.mark.xfail(strict=True, reason="RESIDUAL R7-M1: build_manifest compares verdict and label only when the verdict CARRIES a label. A verdict with label=None is produced by judge(payload_hash=None); a holder of the durable key can "
                                       "seal such a verdict as run_formal for the stored-report component (STORED_CLAIM_CEILING) and build_manifest(research_tier='formal') accepts it: the ceiling is enforced in judge() but not "
                                       "re-checked in the manifest. Needs the HMAC key (the verdict seal), so it is a key-holder forgery, the same class as every forged sealed verdict; not reachable through judge/judge_spec.")
def test_residual_a_keyed_label_less_formal_verdict_for_the_stored_report_is_refused_by_the_manifest():
    v, a = judge("rep", STORED, [], None, "exploratory", env=PERM)
    assert a is None and v.label is None and v.final_verdict == "run_exploratory"
    forged = seal_verdict(dataclasses.replace(v, final_verdict="run_formal", seal=None))
    with pytest.raises(Exception):
        mf.build_manifest(stored_spec(), {"rep": forged}, research_tier="formal", env=PERM, data_vintage=VINT, **KW)


def test_judge_with_no_payload_hash_still_applies_the_ceiling():
    for env_name, tier in itertools.product(["unset", "flag", "enforce"], TIERS):
        v, a = judge("rep", STORED, [], None, tier, env=ENVS[env_name])
        assert v.final_verdict != "run_formal" and a is None and v.seal is None


# ------------------------------------------------------------------------------------------------ 5. cache hits and JSON round trips preserve the ceiling
def test_a_cache_hit_of_a_stored_report_keeps_its_exploratory_label_and_the_floor_still_applies(tmp_path):
    payload = {"report": [1.0]}
    ph = cc._payload_hash(payload)
    from tests.test_verify_phase2_temporal_v3_cache import BASE
    from src.experiment import identity_v2 as iv
    key = iv.execution_identity(**BASE)
    v, art = judge("rep", STORED, [], ph, "formal", env=PERM)
    assert art.label.tier == "exploratory"
    for root in (None, tmp_path / "c"):
        c = cc.ArtifactCache(root)
        k = c.put(key, payload, art)
        _, got = c.get(k, env=PERM)
        assert got.label == art.label and got.label.tier == "exploratory"
        _, got2 = c.get(k, env=FLAG)
        assert got2.label.tier == "exploratory"
        with pytest.raises(cc.CacheRefusal):
            c.get(k, env=ENF)                                                       # the operator floor refuses a cached exploratory artifact
        with pytest.raises(cc.CacheRefusal):
            c.get(k, env=BAD_ENV)
        v2, a2 = judge("pf", "portfolio.construct", [got], h("f"), "formal", env=PERM)
        assert v2.refused and a2 is None
    # a formal cache entry cannot be fabricated for a stored report: derive_output of a formal stored label is exploratory
    assert inh.derive_output("rep", STORED, [], ph, requested_tier="formal").label.tier == "exploratory"


def test_artifact_and_label_json_round_trips_keep_the_ceiling_and_a_tier_edit_is_refused():
    _, a = judge("rep", STORED, [], h("a"), "formal", env=PERM)
    b = inh.TaggedArtifact.from_json(a.to_json())
    assert b == a and b.label.tier == "exploratory"
    d = json.loads(a.to_json())
    d["label"]["tier"] = "formal"
    with pytest.raises(inh.TaintError):
        inh.TaggedArtifact.from_json(json.dumps(d))
    d = json.loads(a.to_json())
    d["label"]["taint"] = []
    with pytest.raises(inh.TaintError):
        inh.TaggedArtifact.from_json(json.dumps(d))
    d = json.loads(a.to_json())
    del d["label"]["tier"]
    with pytest.raises(inh.TaintError):
        inh.TaggedArtifact.from_json(json.dumps(d))
    assert inh.clone(a) == a


# ------------------------------------------------------------------------------------------------ 6. forged labels (R6-S1) and what the row's literal criteria require
def test_a_forged_formal_label_with_a_recomputed_seal_is_accepted_by_judge_the_unkeyed_label_seal_is_a_documented_limit():
    """DOCUMENTED LIMIT (stated, not weakened): the label seal is an unkeyed SHA-256 over (payload, node, label); anyone who can build a TaggedArtifact can recompute it, so a forged FORMAL label for a stored report is
    read as formal by the next node, which then gets a SEALED (keyed) run_formal verdict. This test records the behaviour so a future keyed label seal flips it; it asserts the CURRENT behaviour."""
    ph = h("a")
    lab = inh.Label("formal", True, (), (), "claim_bearing_artifact")
    forged = inh.TaggedArtifact(ph, "rep", lab, inh._seal(ph, "rep", lab))
    forged.verify()
    v, a = judge("pf", "portfolio.construct", [forged], h("b"), "formal", env=ENF)
    assert v.final_verdict == "run_formal" and verify_verdict_seal(v) and a.label.tier == "formal"


def test_a_forged_label_without_recomputing_the_seal_is_always_refused():
    _, a = judge("rep", STORED, [], h("a"), None, env=PERM)
    for tier in ("formal",):
        lab = dataclasses.replace(a.label, tier=tier, taint=())
        forged = dataclasses.replace(a, label=lab)
        for env in (PERM, ENF, FLAG):
            v, art = judge("pf", "portfolio.construct", [forged], h("b"), "formal", env=env)
            assert v.refused and art is None


@pytest.mark.xfail(strict=True, reason="RESIDUAL R7-S1 (= R6-S1, accepted unless the row requires it): the artifact label seal is unkeyed, so a forged formal label with a recomputed seal launders a stored (exploratory) report into a sealed formal "
                                       "verdict downstream. The row's literal criteria (registry-entry tests: formal without record refused, exploratory labelled unvalidated, floor refuses exploratory, not_implemented refuses formal) do "
                                       "not demand a keyed label seal; the module docstring documents the seal as tamper EVIDENCE. Hardening: HMAC the label under the durable key.")
def test_residual_a_forged_formal_label_with_a_recomputed_seal_is_refused():
    ph = h("a")
    lab = inh.Label("formal", True, (), (), "claim_bearing_artifact")
    forged = inh.TaggedArtifact(ph, "rep", lab, inh._seal(ph, "rep", lab))
    v, a = judge("pf", "portfolio.construct", [forged], h("b"), "formal", env=ENF)
    assert v.refused


# ------------------------------------------------------------------------------------------------ RESIDUAL R7-E1: intrinsic eligibility / effective policy of the stored report
@pytest.mark.xfail(strict=True, reason="RESIDUAL R7-E1: the five separate verdict fields disagree with the ceiling for the stored report. intrinsic_eligibility is computed from lineage, the component's policy and the baseline ceiling "
                                       "only, never STORED_CLAIM_CEILING, so the stored report reports 'formal_eligible' and effective_runtime_policy.allowed_tiers contains 'formal' (unset) while the final verdict and label are "
                                       "exploratory; a formal REQUEST is silently run as exploratory (reason recorded) whereas a baseline's formal request is refused. Final verdict, label and manifest are correct; the misreported "
                                       "fields are part of the manifest's effective-policy identity. Not verdict-driving.")
def test_residual_the_stored_report_reports_exploratory_only_in_its_intrinsic_and_effective_fields():
    v, a = judge("rep", STORED, [], h("a"), "formal", env=PERM)
    assert v.intrinsic_eligibility == "exploratory_only"
    assert "formal" not in v.effective_runtime_policy["allowed_tiers"]
