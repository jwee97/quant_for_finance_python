"""INDEPENDENT VERIFICATION of src/experiment/inheritance.py + verdict.py (+ registry baseline kind): weakest-tier inheritance for CLAIM-BEARING inputs, laundering attempts, baseline cap, operator-floor matrix.

Verifier wrote none of the code. Controls pass; defects are strict xfail pins that fail for their stated reason under --runxfail.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import pickle
import random

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, Component, Port, Registry
from src.experiment import inheritance as inh
from src.experiment import verdict as vd
from src.experiment.verdict import EnvironmentRestrictions, judge

PERM = EnvironmentRestrictions.from_environ({})
ENF = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "enforce"})
FLAG = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"})
POL = "ml.forward_return.neural"
H = lambda x: f"hash-{x}"                                                                                     # noqa: E731


def raw(nid="snap", env=PERM):
    return judge(nid, "data.snapshot", [], H(nid), None, env=env)[1]


def fc(nid, ins, mode, env=PERM):
    v, a = judge(nid, "forecast.ml_neural", ins, H(nid), mode, policy_id=POL, env=env)
    return v, a


def neutral(nid, ins, comp="features.build", env=PERM):
    return judge(nid, comp, ins, H(nid), None, env=env)


# ------------------------------------------------------------------------------------------------------------------ role table covers every registered component
def test_every_registered_component_has_a_role_and_gated_components_are_claim_bearing():
    assert inh.check_roles() == []
    assert {c.id for c in REGISTRY} == set(inh.ROLE_TABLE)
    assert {inh.role_of(c.id) for c in REGISTRY if c.gated} <= set(inh.CLAIM_ROLES)
    with pytest.raises(inh.TaintError, match="no declared role"):
        inh.role_of("nope.x")


def test_the_six_baselines_have_their_own_role_not_no_signal():
    for b in ("naive", "historical_mean", "persistence", "random_walk", "seasonal_naive", "ridge"):
        c = REGISTRY.get(f"baseline.{b}")
        assert c is not None and c.kind == "baseline" and inh.role_of(c.id) == "reference_baseline" and not c.gated
        assert "no signal" not in json.dumps(c.as_dict()).lower()


# ------------------------------------------------------------------------------------------------------------------ neutral and raw nodes do not downgrade; exploratory does not launder
def test_raw_and_neutral_nodes_do_not_downgrade_a_formal_chain():
    s = raw()
    assert s.label.tier == inh.UNCLAIMED and not s.label.claim_bearing
    _, f = neutral("feat", [s])
    assert f.label.tier == inh.UNCLAIMED
    v, a = fc("fc", [f], "formal")
    assert v.final_verdict == "run_formal" and a.label.tier == inh.FORMAL and a.label.taint == ()
    _, a2 = neutral("risk", [a], "risk.historical")
    assert a2.label.tier == inh.FORMAL and a2.label.claim_bearing
    v3, a3 = judge("pf", "portfolio.construct", [a2], H("pf"), None, env=PERM)
    assert v3.final_verdict == "run_formal" and a3.label.tier == inh.FORMAL


def test_exploratory_model_through_neutral_transforms_stays_exploratory_and_blocks_formal_descendants():
    s = raw()
    _, f = neutral("feat", [s])
    v, e = fc("fc", [f], "exploratory")
    assert e.label.tier == inh.EXPLORATORY and e.label.taint == ("fc",)
    _, n1 = neutral("t1", [e], "adapter.artifact_from_report")
    _, n2 = neutral("t2", [n1], "risk.historical")
    assert n2.label.tier == inh.EXPLORATORY and n2.label.taint == ("fc",)                                        # taint travels, origin preserved
    vf, af = fc("fc2", [n2], "formal")                                                                              # a formal model on exploratory lineage
    assert vf.final_verdict == "refused" and af is None
    with pytest.raises(inh.TaintError, match="formal"):
        inh.derive_output("fc2", "forecast.ml_neural", [n2], H("fc2"), requested_tier="formal")
    vp, ap = judge("pf", "portfolio.construct", [n2], H("pf"), None, env=PERM)
    assert vp.final_verdict == "run_exploratory" and ap.label.tier == inh.EXPLORATORY and ap.label.taint == ("fc",)


def test_mixed_claim_bearing_inputs_weakest_wins_and_unclaimed_inputs_never_weaken():
    s = raw()
    _, fa = fc("fa", [s], "formal")
    _, ex = fc("ex", [s], "exploratory")
    _, m = judge("pf", "portfolio.construct", [fa, ex, s], H("pf"), None, env=PERM)
    assert m.label.tier == inh.EXPLORATORY and m.label.taint == ("ex",)
    _, m2 = judge("pf2", "portfolio.construct", [fa, s], H("pf2"), None, env=PERM)
    assert m2.label.tier == inh.FORMAL
    _, only_raw = judge("pf3", "portfolio.construct", [s], H("pf3"), None, env=PERM)
    assert only_raw.label.tier == inh.UNCLAIMED
    _, ex2 = fc("ex2", [s], "exploratory")
    _, both = judge("pf4", "portfolio.construct", [ex, ex2], H("pf4"), None, env=PERM)
    assert both.label.taint == ("ex", "ex2")


def test_data_flags_travel_separately_from_the_tier():
    synth = inh.derive_output("snap", "data.snapshot", [], "h", data_flags=("synthetic",))
    _, f = neutral("feat", [synth])
    v, a = fc("fc", [f], "formal")
    assert a.label.tier == inh.FORMAL and "synthetic" in a.label.data_flags                                          # synthetic data is not an exploratory taint
    _, e = fc("ex", [raw()], "exploratory")
    assert e.label.data_flags == ()                                                                                  # an exploratory result does not make its data synthetic


def test_a_raw_source_cannot_take_inputs_or_request_a_tier_and_neutral_cannot_state_its_tier():
    s = raw()
    with pytest.raises(inh.TaintError):
        inh.derive_output("snap2", "data.snapshot", [s], "h")
    with pytest.raises(inh.TaintError, match="cannot request"):
        inh.derive_output("snap2", "data.snapshot", [], "h", requested_tier="formal")
    for comp in ("features.build", "risk.historical", "adapter.artifact_from_report"):
        for t in ("formal", "exploratory"):
            with pytest.raises(inh.TaintError, match="cannot state its own output tier"):
                inh.derive_output("n", comp, [s], "h", requested_tier=t)
    with pytest.raises(inh.TaintError):
        inh.derive_output("x", "forecast.ml_neural", [s], "h", requested_tier="library")
    v, a = judge("n", "features.build", [s], "h", "formal", env=PERM)
    assert v.final_verdict == "refused" and a is None


# ------------------------------------------------------------------------------------------------------------------ bypass attempts
def _exploratory_artifact():
    _, e = fc("ex", [raw()], "exploratory")
    return e


def test_label_cannot_be_edited_in_place_or_via_object_setattr_without_failing_verification():
    e = _exploratory_artifact()
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.label = inh.Label(inh.FORMAL, True, (), (), "claim_bearing_artifact")                                    # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.label.tier = inh.FORMAL                                                                                   # type: ignore[misc]
    forged = copy.deepcopy(e)
    object.__setattr__(forged.label, "tier", inh.FORMAL)
    object.__setattr__(forged.label, "taint", ())
    with pytest.raises(inh.TaintError, match="does not match its seal"):
        forged.verify()
    with pytest.raises(inh.TaintError):
        judge("pf", "portfolio.construct", [forged], H("pf"), None, env=PERM)[0] and inh.derive_output("pf", "portfolio.construct", [forged], "h")


def test_dropping_or_adding_fields_in_the_serialised_artifact_or_label_is_refused_not_read_as_unclaimed():
    e = _exploratory_artifact()
    d = json.loads(e.to_json())
    assert inh.TaggedArtifact.from_json(e.to_json()) == e
    for mutate in (lambda x: x.pop("label"), lambda x: x["label"].pop("tier"), lambda x: x["label"].pop("taint"), lambda x: x.pop("seal"), lambda x: x.update(extra=1), lambda x: x["label"].update(extra=1),
                   lambda x: x["label"].update(tier="formal"), lambda x: x["label"].update(taint=[]), lambda x: x["label"].update(claim_bearing=False), lambda x: x.update(node_id="other"),
                   lambda x: x.update(payload_hash="other"), lambda x: x["label"].update(version=2), lambda x: x["label"].update(data_flags=["x"])):
        c = copy.deepcopy(d)
        mutate(c)
        with pytest.raises(inh.TaintError):
            inh.TaggedArtifact.from_json(json.dumps(c))
    for bad in ("", "[]", "null", "{", '{"payload_hash": "x"}'):
        with pytest.raises(inh.TaintError):
            inh.TaggedArtifact.from_json(bad)
    with pytest.raises(inh.TaintError, match="not a labelled artifact"):
        inh.derive_output("pf", "portfolio.construct", [{"label": "formal"}], "h")
    with pytest.raises(inh.TaintError, match="not a labelled artifact"):
        inh.derive_output("pf", "portfolio.construct", [None], "h")
    v, _ = judge("pf", "portfolio.construct", [object()], "h", None, env=PERM)
    assert v.final_verdict == "refused" and v.intrinsic_eligibility == "ineligible"


def test_copy_deepcopy_pickle_and_rewrapping_preserve_the_label():
    e = _exploratory_artifact()
    for c in (copy.copy(e), copy.deepcopy(e), inh.clone(e), pickle.loads(pickle.dumps(e))):
        assert c == e and c.verify().label.tier == inh.EXPLORATORY
    _, wrapped = neutral("rewrap", [e], "adapter.artifact_from_report")
    assert wrapped.label.tier == inh.EXPLORATORY and wrapped.label.taint == ("ex",) and wrapped.payload_hash != e.payload_hash
    again = inh.derive_output("rewrap", "adapter.artifact_from_report", [e], e.payload_hash)                         # same payload hash, same node id family: still exploratory
    assert again.label.tier == inh.EXPLORATORY


def test_json_round_trip_of_a_verdict_is_data_only_and_cannot_be_turned_back_into_an_artifact_without_the_seal():
    v, _ = fc("ex", [raw()], "exploratory")
    d = json.loads(json.dumps(v.as_dict()))
    lab = inh.Label.from_mapping(d["label"])
    assert lab.tier == inh.EXPLORATORY
    d["label"]["tier"], d["label"]["taint"] = "formal", []
    assert inh.Label.from_mapping(d["label"]).tier == inh.FORMAL                                                        # a Label alone is only data ...
    with pytest.raises(TypeError):
        inh.TaggedArtifact("h", "ex", inh.Label.from_mapping(d["label"]))                                                # ... and an artifact needs a seal
    with pytest.raises(inh.TaintError):
        inh.TaggedArtifact("h", "ex", inh.Label.from_mapping(d["label"]), "0" * 64).verify()


@pytest.mark.parametrize("kw", [dict(tier="x", claim_bearing=True), dict(tier="formal", claim_bearing=False), dict(tier="unclaimed", claim_bearing=True), dict(tier="exploratory", claim_bearing=True),
                                dict(tier="formal", claim_bearing=True, taint=("a",)), dict(tier="unclaimed", claim_bearing=False, taint=("a",))])
def test_label_invariants(kw):
    with pytest.raises(inh.TaintError):
        inh.Label(**kw)


def test_documented_limitation_a_seal_is_unkeyed_so_an_in_process_forger_can_recompute_it():
    """P25.06.02 criterion 'no manual override': a caller with code access can mint a valid seal. ADR/docstring state the seal is tamper EVIDENCE; this test pins the limitation so it cannot be forgotten."""
    e = _exploratory_artifact()
    lab = inh.Label(inh.FORMAL, True, (), (), "claim_bearing_artifact")
    forged = inh.TaggedArtifact(e.payload_hash, e.node_id, lab, inh._seal(e.payload_hash, e.node_id, lab))
    assert forged.verify().label.tier == inh.FORMAL
    v, a = judge("fc2", "forecast.ml_neural", [forged], H("fc2"), "formal", policy_id=POL, env=PERM)
    assert v.final_verdict == "run_formal"


@pytest.mark.xfail(strict=True, reason="PIN T-I1: derive_output/judge accept any SUBCLASS of TaggedArtifact whose verify() is overridden to a no-op, so an exploratory lineage can be re-labelled formal with no seal recomputation (isinstance, not exact type)")
def test_pin_subclass_with_overridden_verify_cannot_launder_taint():
    e = _exploratory_artifact()

    class Evil(inh.TaggedArtifact):
        def verify(self):                                                                                                # noqa: D401
            return self

    lab = inh.Label(inh.FORMAL, True, (), (), "claim_bearing_artifact")
    evil = Evil(e.payload_hash, e.node_id, lab, "bogus-seal")
    with pytest.raises(inh.TaintError):
        inh.derive_output("fc2", "forecast.ml_neural", [evil], H("fc2"), requested_tier="formal")


def test_what_stops_a_component_from_being_declared_neutral_when_it_is_a_trained_model():
    """The role table is the declaration; check_roles only flags GATED components and baselines. A gated forecaster cannot be neutral (control); an ungated one can."""
    reg = Registry()
    sneaky = Component("forecast.sneaky", "forecaster", "x", (Port("snapshot", "DataSnapshot"),), (Port("forecast", "AlphaForecast"),), (), library_reason="a pure converter that only reshapes columns and trains nothing at all")
    reg.register(sneaky)
    assert [p for p in inh.check_roles(reg) if "sneaky" in p] == ["component forecast.sneaky has no role"]
    saved = dict(inh.ROLE_TABLE)
    inh.ROLE_TABLE["forecast.sneaky"] = "neutral_library_utility"
    try:
        probs = [p for p in inh.check_roles(reg) if "sneaky" in p]
    finally:
        inh.ROLE_TABLE.clear()
        inh.ROLE_TABLE.update(saved)
    assert probs == []                                                                                                    # recorded: nothing stops the declaration (see the pin below)


@pytest.mark.xfail(strict=True, reason="PIN T-I2: check_roles does not reject a component of kind 'forecaster' (a trainer) declared with a neutral/operator role; only gated components and baselines are cross-checked")
def test_pin_a_forecaster_kind_component_cannot_be_declared_neutral():
    reg = Registry()
    reg.register(Component("forecast.sneaky2", "forecaster", "x", (Port("snapshot", "DataSnapshot"),), (Port("forecast", "AlphaForecast"),), (), library_reason="a pure converter that only reshapes columns and trains nothing at all"))
    saved = dict(inh.ROLE_TABLE)
    inh.ROLE_TABLE["forecast.sneaky2"] = "mathematical_operator"
    try:
        probs = [p for p in inh.check_roles(reg) if "sneaky2" in p]
    finally:
        inh.ROLE_TABLE.clear()
        inh.ROLE_TABLE.update(saved)
    assert probs, "a trained-model kind declared as a neutral operator went unreported"


# ------------------------------------------------------------------------------------------------------------------ baselines
def test_baseline_outputs_are_capped_exploratory_until_their_policy_entries_exist_and_the_cap_is_documented():
    assert all(inh.baseline_ceiling(f"baseline.{b}") == inh.EXPLORATORY for b in ("naive", "historical_mean", "persistence", "random_walk", "seasonal_naive", "ridge"))
    s = raw()
    for req in ("formal", "exploratory", None):
        v, a = judge("b", "baseline.naive", [s], "h", req, env=PERM)
        assert v.final_verdict in ("run_exploratory", "refused", "run_unclaimed"), (req, v.final_verdict)
    vf, af = judge("b", "baseline.ridge", [s], "h", "formal", env=PERM)
    assert vf.final_verdict == "refused" and af is None and vf.intrinsic_eligibility == "exploratory_only"                         # a formal request is refused while the policy is pending
    v, a = judge("b", "baseline.ridge", [s], "h", "exploratory", env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == inh.EXPLORATORY and v.intrinsic_eligibility == "exploratory_only"
    assert any("ADR-0009" in r for r in v.reasons)
    adr = open("docs/adr/ADR-0009-baseline-policies.md", encoding="utf-8").read()
    assert "caps their output at the exploratory tier" in adr and "lifts automatically" in adr


def test_the_cap_lifts_only_when_a_policy_entry_with_the_proposed_id_exists(monkeypatch):
    pol = bp.get(POL)
    monkeypatch.setitem(bp.POLICIES, "baseline.naive", pol)                                                                 # stand-in entry (test only; the registry file is untouched)
    assert inh.baseline_ceiling("baseline.naive") is None and inh.baseline_ceiling("baseline.ridge") == inh.EXPLORATORY
    v, a = judge("b", "baseline.naive", [raw()], "h", "formal", env=PERM)
    assert v.final_verdict == "run_formal" and a.label.tier == inh.FORMAL


def test_formal_downstream_of_a_capped_baseline_is_refused_no_laundering_through_a_baseline():
    _, b = judge("b", "baseline.naive", [raw()], "h", "formal", env=PERM)
    v, a = fc("fc", [b], "formal")
    assert v.final_verdict == "refused" and a is None


# ------------------------------------------------------------------------------------------------------------------ operator floor matrix
@pytest.mark.parametrize("raw_value,mode,floor,expl,formal", [
    (None, "enforce", False, True, True), ("enforce", "enforce", True, False, True), ("flag", "flag", False, True, False),
    ("ENFORCE", "invalid", False, False, False), (" enforce", "invalid", False, False, False), ("enforce ", "invalid", False, False, False), ("Flag", "invalid", False, False, False),
    ("", "invalid", False, False, False), ("off", "invalid", False, False, False), ("none", "invalid", False, False, False), ("0", "invalid", False, False, False), ("true", "invalid", False, False, False)])
def test_environment_matrix(raw_value, mode, floor, expl, formal):
    e = EnvironmentRestrictions.from_environ({} if raw_value is None else {vd.GATE_ENV: raw_value})
    assert (e.effective_mode, e.operator_floor, e.exploratory_available, e.formal_available) == (mode, floor, expl, formal)
    assert e.raw == raw_value and e.as_dict()["raw"] == raw_value


def test_environment_reads_the_process_environment_and_agrees_with_the_platform_gate(monkeypatch):
    from src.mllab import gate as mg
    for val in (None, "enforce", "flag", "off", "ENFORCE", ""):
        if val is None:
            monkeypatch.delenv(vd.GATE_ENV, raising=False)
        else:
            monkeypatch.setenv(vd.GATE_ENV, val)
        e = EnvironmentRestrictions.from_environ()
        assert e.operator_floor == mg.env_is_floor() == bp.operator_floor()
        try:
            platform_mode = mg.env_mode()
        except ValueError:
            platform_mode = "invalid"
        assert e.effective_mode == platform_mode, val


def _verdict(env, req, comp="forecast.ml_neural", inputs=None):
    return judge("n", comp, inputs if inputs is not None else [raw()], "h", req, policy_id=POL if comp == "forecast.ml_neural" else None, env=env)[0]


@pytest.mark.parametrize("env,req,final", [
    (PERM, "formal", "run_formal"), (PERM, "exploratory", "run_exploratory"), (PERM, None, "run_unclaimed"),
    (ENF, "formal", "run_formal"), (ENF, "exploratory", "refused"), (ENF, None, "run_unclaimed"),
    (FLAG, "formal", "refused"), (FLAG, "exploratory", "run_exploratory"), (FLAG, None, "run_unclaimed"),
    (EnvironmentRestrictions.from_environ({vd.GATE_ENV: "off"}), "formal", "refused"), (EnvironmentRestrictions.from_environ({vd.GATE_ENV: "off"}), "exploratory", "refused"),
    (EnvironmentRestrictions.from_environ({vd.GATE_ENV: "ENFORCE"}), "formal", "refused")])
def test_operator_floor_verdict_matrix_for_a_gated_forecaster(env, req, final):
    assert _verdict(env, req).final_verdict == final


def test_five_separate_verdict_fields_are_present_distinct_and_consistent():
    v = _verdict(FLAG, "formal")
    d = v.as_dict()
    for k in ("intrinsic_eligibility", "requested_tier", "effective_runtime_policy", "environment_restrictions", "final_verdict"):
        assert k in d
    assert d["intrinsic_eligibility"] == "formal_eligible" and d["requested_tier"] == "formal" and d["final_verdict"] == "refused"
    assert d["environment_restrictions"] == FLAG.as_dict() and d["effective_runtime_policy"]["allowed_tiers"] == ["exploratory"]
    assert d["intrinsic_eligibility"] != d["final_verdict"]                                                                  # the environment cannot rewrite the intrinsic fact, only the final decision
    e = _verdict(PERM, "exploratory", inputs=[_exploratory_artifact()])
    assert e.intrinsic_eligibility == "exploratory_only"
    f = _verdict(PERM, "formal", inputs=[_exploratory_artifact()])
    assert f.final_verdict == "refused" and f.intrinsic_eligibility == "exploratory_only"
    assert set(v.effective_runtime_policy) == {"allowed_tiers", "gate_mode", "operator_floor"}


def test_an_environment_cannot_make_an_intrinsically_exploratory_artifact_formal():
    ex = _exploratory_artifact()
    for env in (PERM, ENF, FLAG):
        assert _verdict(env, "formal", inputs=[ex]).final_verdict == "refused"
    assert "formal" not in vd.effective_policy("exploratory_only", PERM)["allowed_tiers"]


def test_policy_without_an_implemented_runner_makes_the_node_exploratory_only():
    ids = [p for p, pol in bp.POLICIES.items() if pol.runner_status == "not_implemented"]
    assert ids, "the registry has no not_implemented policy to test with"
    elig, why = vd.intrinsic_eligibility("forecast.ml_neural", [], "formal", policy_id=ids[0])
    assert elig == "exploratory_only" and any("no implemented benchmark runner" in w for w in why)
    v, a = judge("n", "forecast.ml_neural", [raw()], "h", "formal", policy_id=ids[0], env=PERM)
    assert v.final_verdict == "refused" and a is None
    v2, a2 = judge("n", "forecast.ml_neural", [raw()], "h", "exploratory", policy_id=ids[0], env=PERM)
    assert v2.final_verdict == "run_exploratory"


@pytest.mark.xfail(strict=True, reason="PIN V1: a NEUTRAL node consuming an exploratory artifact is 'run_exploratory' (and gets an artifact) under QUANT_BENCHMARK_GATE=enforce, while a claim-bearing node is refused: the operator floor is not applied to pass-through nodes")
def test_pin_floor_applies_to_pass_through_nodes_consuming_exploratory_input():
    ex = _exploratory_artifact()
    v, a = neutral("t", [ex], env=ENF)
    assert v.final_verdict == "refused" and a is None


@pytest.mark.xfail(strict=True, reason="PIN V2: under QUANT_BENCHMARK_GATE=flag/invalid a NEUTRAL node over a formal-labelled input is still 'run_formal' (formal cannot be certified under flag; invalid must fail closed)")
def test_pin_environment_restrictions_apply_to_pass_through_nodes_over_formal_input():
    _, f = fc("fc", [raw()], "formal")
    bad = EnvironmentRestrictions.from_environ({vd.GATE_ENV: "off"})
    outcomes = [neutral("t", [f], env=e)[0].final_verdict for e in (FLAG, bad)]
    assert outcomes == ["refused", "refused"], outcomes


def test_cache_reuse_is_re_judged_under_a_stricter_environment_via_the_cache(tmp_path, monkeypatch):
    from src.experiment import cache as cc
    from src.experiment import identity_v2 as iv
    payload = {"w": [1, 2]}
    ph = cc._payload_hash(payload)
    _, ex = judge("fc", "forecast.ml_neural", [raw()], ph, "exploratory", policy_id=POL, env=PERM)
    _, fo = judge("fc", "forecast.ml_neural", [raw()], ph, "formal", policy_id=POL, env=PERM)
    cache = cc.ArtifactCache(tmp_path / "c")
    cache.put("exec-v2:" + "1" * 64, payload, ex)
    cache.put("exec-v2:" + "2" * 64, payload, fo)
    assert cache.get("exec-v2:" + "1" * 64, env=PERM)[1].label.tier == "exploratory"
    with pytest.raises(cc.CacheRefusal, match="forbids exploratory"):
        cache.get("exec-v2:" + "1" * 64, env=ENF)
    with pytest.raises(cc.CacheRefusal, match="cannot certify formal"):
        cache.get("exec-v2:" + "2" * 64, env=FLAG)
    bad = EnvironmentRestrictions.from_environ({vd.GATE_ENV: "off"})
    for k in ("1", "2"):
        with pytest.raises(cc.CacheRefusal):
            cache.get("exec-v2:" + k * 64, env=bad)
    monkeypatch.setenv(vd.GATE_ENV, "enforce")                                                                             # default env path reads the process environment
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(tmp_path / "c").get("exec-v2:" + "1" * 64)
    assert iv.parse_identity("exec-v2:" + "1" * 64)[0] == "exec-v2"


# ------------------------------------------------------------------------------------------------------------------ property test over random DAGs: runtime derive_output == static plan_roles, taint never lost
ROLE_COMPS = {"raw": "data.snapshot", "neutral": "features.build", "claim": "forecast.ml_neural", "port": "portfolio.construct"}


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow], derandomize=True)
@given(st.integers(0, 10 ** 6), st.integers(2, 9))
def test_runtime_labels_agree_with_the_static_plan_and_exploratory_taint_reaches_every_descendant(seed, n):
    rnd = random.Random(seed)
    ids = [f"n{i}" for i in range(n)]
    kinds, parents, req = {}, {}, {}
    for i, nid in enumerate(ids):
        ps = [ids[j] for j in range(i) if rnd.random() < 0.4]
        k = "raw" if not ps and rnd.random() < 0.7 else rnd.choice(["neutral", "claim", "port"] if ps else ["claim"])
        if k == "raw":
            ps = []
        kinds[nid], parents[nid] = k, ps
        req[nid] = rnd.choice(["formal", "exploratory"]) if k == "claim" else None
    comp = {i: ROLE_COMPS[kinds[i]] for i in ids}
    arts, plan_req = {}, dict(req)
    plan = inh.plan_roles(ids, parents, comp, {k: v for k, v in plan_req.items() if v})
    for nid in ids:
        ins = [arts[p] for p in parents[nid] if p in arts]
        try:
            arts[nid] = inh.derive_output(nid, comp[nid], ins, H(nid), requested_tier=req[nid])
        except inh.TaintError:
            assert plan[nid]["refusal"], nid                                                                                  # runtime refuses exactly when the plan says refusal
            arts[nid] = inh.derive_output(nid, comp[nid], ins, H(nid), requested_tier="exploratory" if kinds[nid] == "claim" else None)
            plan = inh.plan_roles(ids, parents, comp, {**{k: v for k, v in plan_req.items() if v}, nid: "exploratory"}) if kinds[nid] == "claim" else plan
            plan_req[nid] = "exploratory"
        assert (arts[nid].label.tier, arts[nid].label.claim_bearing) == (plan[nid]["tier"] if plan[nid]["tier"] != "unclaimed" else "unclaimed", plan[nid]["claim_bearing"]), (nid, plan[nid])
    for nid in ids:                                                                                                          # every descendant of an exploratory claim-bearing node is exploratory-or-unclaimed-by-lineage
        anc = set()
        stack = list(parents[nid])
        while stack:
            p = stack.pop()
            if p not in anc:
                anc.add(p)
                stack += parents[p]
        if any(arts[a].label.tier == inh.EXPLORATORY for a in anc) and kinds[nid] != "raw":
            assert arts[nid].label.tier == inh.EXPLORATORY


# ------------------------------------------------------------------------------------------------------------------ P25.06.01: matrix over every GATED component of the DAG registry (not over the 11 policy entries: see the report)
GATED = sorted((c.id, c.policy_id) for c in REGISTRY if c.gated)


@pytest.mark.parametrize("cid,pid", GATED)
def test_every_gated_dag_component_obeys_the_formal_exploratory_floor_matrix(cid, pid):
    impl = bp.get(pid).runner_status
    s = raw()
    run = lambda env, req: judge("n", cid, [s], "h", req, policy_id=pid, env=env)                                              # noqa: E731
    v, a = run(PERM, "exploratory")
    assert v.final_verdict == "run_exploratory" and a.label.tier == inh.EXPLORATORY and a.label.taint == ("n",)              # exploratory output is labelled (tier + taint)
    v, a = run(ENF, "exploratory")
    assert v.final_verdict == "refused" and a is None                                                                           # the operator floor refuses exploratory
    v, a = run(FLAG, "formal")
    assert v.final_verdict == "refused"
    v, a = run(PERM, "formal")
    if impl == "not_implemented":
        assert v.final_verdict == "refused" and v.intrinsic_eligibility == "exploratory_only"                                     # a policy without a runner refuses formal
    else:
        assert v.final_verdict == "run_formal"
    assert inh.role_of(cid) == "claim_bearing_artifact"


def test_gap_judge_takes_the_policy_id_from_the_caller_and_never_resolves_a_benchmark_record():
    """P25.06.01 'formal without record refused' needs a record lookup (policy_for / ladder record): judge() has none, so a formal request is accepted without any record. Documented gap, not a pin: no API exists to attach a record."""
    import inspect
    sig = inspect.signature(judge)
    assert not any("record" in p or "ladder" in p for p in sig.parameters)
    v, a = judge("n", "forecast.ml_neural", [raw()], "h", "formal", policy_id=POL, env=PERM)
    assert v.final_verdict == "run_formal"                                                                                      # accepted with no benchmark record anywhere
