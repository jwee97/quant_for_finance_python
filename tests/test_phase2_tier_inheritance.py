"""Weakest-tier inheritance for claim-bearing inputs only; roles; no laundering; separate verdict fields; operator floor."""
from __future__ import annotations

import copy
import json

import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY
from src.experiment import inheritance as inh
from src.experiment import verdict as vr
from src.experiment.inheritance import TaintError, derive_output, TaggedArtifact
from src.experiment.verdict import EnvironmentRestrictions, judge

E0 = EnvironmentRestrictions.from_environ({})
FLOOR = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "enforce"})
FLAG = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"})
BAD = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "bogus"})
H = lambda c: "artifact-v1:" + c * 64                                                      # noqa: E731
NEURAL = "forecast.ml_neural"
GRAPH = "forecast.graph"


def src(flags=()):
    return derive_output("snap", "data.snapshot", [], H("a"), data_flags=flags)


def fc(mode, inputs=None, nid="fc", comp=NEURAL):
    return derive_output(nid, comp, inputs if inputs is not None else [derive_output("feat", "features.build", [src()], H("b"))], H("c"), requested_tier=mode)


# ---- roles
def test_every_component_has_exactly_one_known_role_and_gated_ones_are_claim_bearing():
    assert inh.check_roles() == []
    assert {inh.role_of(c.id) for c in REGISTRY} <= set(inh.ROLES)


def test_a_component_without_a_role_is_detected():
    from src.experiment import Component, Port, Registry
    r = Registry()
    r.register(Component("x.new", "data", "t", (), (Port("o", "DataSnapshot"),), library_reason="a reason that is long enough to count"))
    assert any("no role" in p for p in inh.check_roles(r))
    with pytest.raises(TaintError, match="no declared role"):
        inh.role_of("x.new")


def test_baselines_are_registered_as_reference_baseline_with_scores_and_no_no_signal_claim():
    for b in ("naive", "historical_mean", "persistence", "random_walk", "seasonal_naive", "ridge"):
        c = REGISTRY.get(f"baseline.{b}")
        assert c and inh.role_of(c.id) == "reference_baseline" and c.outputs[0].type == "AlphaForecast"
        assert "no signal" not in (c.library_reason or "").lower() and "produces scores" in c.library_reason


# ---- neutral things do not downgrade
def test_raw_data_and_neutral_nodes_do_not_downgrade_a_formal_result():
    d = src()
    a = derive_output("feat", "features.build", [d], H("b"))
    assert a.label.tier == "unclaimed" and not a.label.claim_bearing
    f = fc("formal", [a])
    assert f.label.tier == "formal"
    n = derive_output("adp", "adapter.artifact_from_report", [f], H("d"))
    assert n.label.tier == "formal" and n.label.claim_bearing
    assert derive_output("pf", "portfolio.construct", [n], H("e")).label.tier == "formal"


def test_synthetic_data_flags_travel_separately_from_the_tier():
    f = fc("formal", [derive_output("feat", "features.build", [src(("synthetic",))], H("b"))])
    assert f.label.tier == "formal" and f.label.data_flags == ("synthetic",)
    e = fc("exploratory", [derive_output("feat", "features.build", [src()], H("b"))])
    assert e.label.data_flags == ()


# ---- propagation
def test_exploratory_propagates_transitively_through_neutral_nodes_to_every_claim_bearing_descendant():
    e = fc("exploratory")
    a = derive_output("n1", "adapter.artifact_from_report", [e], H("1"))
    b = derive_output("n2", "features.build", [a], H("2"))
    c = derive_output("n3", "risk.historical", [b], H("3"))
    pf = derive_output("pf", "portfolio.construct", [c], H("4"))
    ex = derive_output("ex", "execution.simulate", [pf], H("5"))
    for art in (a, b, c, pf, ex):
        assert art.label.tier == "exploratory" and art.label.taint == ("fc",) and art.label.claim_bearing
    with pytest.raises(TaintError, match="formal node cannot consume"):
        derive_output("g2", GRAPH, [ex], H("6"), requested_tier="formal")


def test_mixed_inputs_weakest_wins():
    formal, expl = fc("formal", nid="f1"), fc("exploratory", nid="e1")
    m = derive_output("pf", "portfolio.construct", [formal, expl], H("7"))
    assert m.label.tier == "exploratory" and m.label.taint == ("e1",)
    m2 = derive_output("pf", "portfolio.construct", [formal, fc("formal", nid="f2")], H("8"))
    assert m2.label.tier == "formal" and m2.label.taint == ()
    m3 = derive_output("pf", "portfolio.construct", [formal, src()], H("9"))                 # unclaimed data beside a formal input does not weaken it
    assert m3.label.tier == "formal"


def test_a_formal_request_over_exploratory_lineage_is_refused_even_through_neutral_nodes():
    e = derive_output("pass", "features.build", [fc("exploratory")], H("1"))
    with pytest.raises(TaintError):
        derive_output("fc2", NEURAL, [e], H("2"), requested_tier="formal")
    assert derive_output("fc2", NEURAL, [e], H("2"), requested_tier="exploratory").label.taint == ("fc", "fc2")


def test_baseline_output_is_capped_exploratory_while_its_policy_is_pending(monkeypatch):
    assert "baseline.naive" not in bp.POLICIES
    b = derive_output("b", "baseline.naive", [src()], H("1"), requested_tier="formal")
    assert b.label.tier == "exploratory" and b.label.taint == ("b",) and b.label.role == "reference_baseline"
    assert derive_output("pf", "portfolio.construct", [b], H("2")).label.tier == "exploratory"
    for name in inh.BASELINE_POLICY_IDS:
        monkeypatch.setitem(bp.POLICIES, name, bp.POLICIES["ml.factor_mlp"])
    assert derive_output("b", "baseline.naive", [src()], H("1"), requested_tier="formal").label.tier == "formal"


# ---- bypass attempts
def test_neutral_or_data_node_cannot_state_its_own_tier():
    f = fc("formal")
    e = fc("exploratory")
    for comp in ("features.build", "adapter.artifact_from_report", "risk.historical"):
        for t in ("formal", "exploratory"):
            with pytest.raises(TaintError, match="cannot state its own output tier"):
                derive_output("n", comp, [e], H("1"), requested_tier=t)
    with pytest.raises(TaintError):
        derive_output("snap", "data.snapshot", [], H("1"), requested_tier="formal")
    assert f.label.tier == "formal"


def test_relabelling_a_sealed_artifact_is_detected():
    e = fc("exploratory")
    forged = TaggedArtifact(e.payload_hash, e.node_id, inh.Label("formal", True, (), (), e.label.role), e.seal)
    with pytest.raises(TaintError, match="seal"):
        forged.verify()
    with pytest.raises(TaintError):
        derive_output("pf", "portfolio.construct", [forged], H("1"))
    swapped = TaggedArtifact(H("z"), e.node_id, e.label, e.seal)                               # a re-wrapped payload under the old label
    with pytest.raises(TaintError):
        swapped.verify()


def test_rewrapping_an_exploratory_artifact_through_a_neutral_node_keeps_the_taint():
    e = fc("exploratory")
    rewrapped = derive_output("clean", "adapter.artifact_from_report", [e], H("9"))             # a new payload hash and a new node id
    assert rewrapped.label.tier == "exploratory" and rewrapped.label.taint == ("fc",)
    twice = derive_output("clean2", "features.build", [rewrapped], H("8"))
    assert twice.label.taint == ("fc",)


def test_unlabelled_or_dict_inputs_are_refused_fail_closed():
    for bad in (None, {"tier": "formal"}, "formal", 3):
        with pytest.raises(TaintError, match="unlabelled"):
            derive_output("pf", "portfolio.construct", [bad], H("1"))


def test_copy_and_json_roundtrip_preserve_label_and_dropping_the_tier_field_is_refused():
    e = fc("exploratory")
    assert copy.deepcopy(e) == e and inh.clone(e).label == e.label
    back = TaggedArtifact.from_json(e.to_json())
    assert back == e and back.label.tier == "exploratory"
    d = json.loads(e.to_json())
    for mutate in (lambda x: x.pop("label"), lambda x: x["label"].pop("tier"), lambda x: x["label"].update(tier="formal"), lambda x: x["label"].update(taint=[]), lambda x: x.pop("seal"),
                   lambda x: x["label"].update(tier="unclaimed", claim_bearing=False, taint=[]), lambda x: x["label"].update(extra=1)):
        x = copy.deepcopy(d)
        mutate(x)
        with pytest.raises(TaintError):
            TaggedArtifact.from_json(json.dumps(x))
    with pytest.raises(TaintError):
        TaggedArtifact.from_json("not json")


def test_label_invariants():
    with pytest.raises(TaintError):
        inh.Label("exploratory", True, (), (), "x")                                           # exploratory must name its origin
    with pytest.raises(TaintError):
        inh.Label("formal", True, ("a",), (), "x")
    with pytest.raises(TaintError):
        inh.Label("unclaimed", True, (), (), "x")
    with pytest.raises(TaintError):
        inh.Label("bogus", False, (), (), "x")


def test_negative_control_formal_chain_stays_formal_and_promotion_eligible_lineage():
    f = fc("formal")
    pf = derive_output("pf", "portfolio.construct", [f], H("1"))
    assert pf.label.tier == "formal" and pf.label.taint == ()


def test_plan_roles_matches_runtime_derivation():
    order = ["snap", "feat", "fc", "n", "pf"]
    parents = {"feat": ["snap"], "fc": ["feat"], "n": ["fc"], "pf": ["n"]}
    comp = {"snap": "data.snapshot", "feat": "features.build", "fc": NEURAL, "n": "adapter.artifact_from_report", "pf": "portfolio.construct"}
    for mode in ("formal", "exploratory"):
        plan = inh.plan_roles(order, parents, comp, {"fc": mode})
        rt = {}
        rt["snap"] = src()
        rt["feat"] = derive_output("feat", comp["feat"], [rt["snap"]], H("1"))
        rt["fc"] = derive_output("fc", NEURAL, [rt["feat"]], H("2"), requested_tier=mode)
        rt["n"] = derive_output("n", comp["n"], [rt["fc"]], H("3"))
        rt["pf"] = derive_output("pf", comp["pf"], [rt["n"]], H("4"))
        for n in order:
            assert plan[n]["tier"] == rt[n].label.tier and tuple(plan[n]["taint"]) == rt[n].label.taint, (mode, n)
    bad = inh.plan_roles(["e", "f"], {"f": ["e"]}, {"e": NEURAL, "f": GRAPH}, {"e": "exploratory", "f": "formal"})
    assert bad["f"]["refusal"]


# ---- verdicts: separate fields, operator floor
FIELDS = {"intrinsic_eligibility", "requested_tier", "effective_runtime_policy", "environment_restrictions", "final_verdict"}


def verdict(mode, env, inputs=None, comp=NEURAL, pid="ml.forward_return.neural"):
    ins = inputs if inputs is not None else [derive_output("feat", "features.build", [src()], H("b"))]
    return judge("fc", comp, ins, H("c"), mode, policy_id=pid, env=env)


def test_fields_are_separate_and_the_matrix_of_environments_is_as_documented():
    for env, mode, final in ((E0, "formal", "run_formal"), (E0, "exploratory", "run_exploratory"), (FLOOR, "formal", "run_formal"), (FLOOR, "exploratory", "refused"),
                             (FLAG, "formal", "refused"), (FLAG, "exploratory", "run_exploratory"), (BAD, "formal", "refused"), (BAD, "exploratory", "refused")):
        v, art = verdict(mode, env)
        d = v.as_dict()
        assert FIELDS <= set(d) and d["final_verdict"] == final, (env.raw, mode, d["final_verdict"], d["reasons"])
        assert (art is None) == (final == "refused")
        assert d["requested_tier"] == mode and d["environment_restrictions"]["effective_mode"] == env.effective_mode
        assert d["intrinsic_eligibility"] == "formal_eligible"                               # the environment does not change what the artifact is intrinsically
    assert verdict("exploratory", FLOOR)[0].environment_restrictions["operator_floor"] is True


def test_intrinsically_exploratory_artifact_cannot_be_made_formal_by_a_permissive_environment():
    e = fc("exploratory")
    v, art = verdict("formal", E0, inputs=[e])
    assert v.intrinsic_eligibility == "exploratory_only" and v.final_verdict == "refused" and art is None
    v2, a2 = verdict("exploratory", E0, inputs=[e])
    assert v2.final_verdict == "run_exploratory" and a2.label.tier == "exploratory" and a2.label.taint == ("fc",)
    g, _ = judge("g", GRAPH, [derive_output("feat", "features.build", [src()], H("b"))], H("c"), "formal", policy_id="graph.forecast", env=E0)
    assert g.intrinsic_eligibility == "exploratory_only" and g.final_verdict == "refused" and any("runner" in r for r in g.reasons)


def test_pass_through_node_inherits_final_verdict_and_cannot_request_a_tier():
    e = fc("exploratory")
    v, art = judge("n", "adapter.artifact_from_report", [e], H("1"), None, env=E0)
    assert v.final_verdict == "run_exploratory" and art.label.tier == "exploratory" and v.intrinsic_eligibility == "not_applicable"
    v2, a2 = judge("n", "adapter.artifact_from_report", [e], H("1"), "formal", env=E0)
    assert v2.refused and a2 is None
    v3, a3 = judge("snap", "data.snapshot", [], H("1"), None, env=E0)
    assert v3.final_verdict == "run_unclaimed"
    v4, _ = judge("n", "adapter.artifact_from_report", [fc("formal")], H("1"), None, env=FLOOR)
    assert v4.final_verdict == "run_formal"


def test_unlabelled_input_gives_a_refused_verdict_not_an_exception():
    v, art = judge("pf", "portfolio.construct", [object()], H("1"), None, env=E0)
    assert v.refused and art is None and v.intrinsic_eligibility == "ineligible" and "unlabelled" in v.reasons[0]


def test_environment_restrictions_read_the_real_environment(monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    assert EnvironmentRestrictions.from_environ().operator_floor is False and EnvironmentRestrictions.from_environ().effective_mode == "enforce"
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    assert EnvironmentRestrictions.from_environ().operator_floor is True and bp.operator_floor() is True
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    assert EnvironmentRestrictions.from_environ().formal_available is False
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "")
    assert EnvironmentRestrictions.from_environ().effective_mode == "invalid"


# ---- property test: random DAGs over the registered components (bounded, deterministic profile)
from hypothesis import HealthCheck, given, settings, strategies as st                  # noqa: E402

PROFILE = settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))
KINDS = ["features.build", "adapter.artifact_from_report", "risk.historical", "portfolio.construct", "execution.simulate", NEURAL, "baseline.ridge"]


@PROFILE
@given(st.lists(st.tuples(st.sampled_from(KINDS), st.sampled_from(["formal", "exploratory"]), st.lists(st.integers(0, 30), max_size=3)), min_size=1, max_size=14))
def test_property_exploratory_origin_reaches_every_descendant_and_formal_needs_clean_lineage(nodes):
    arts: list = [src()]
    origins: list = [set()]                                                                # exploratory origins in the lineage of each artifact (independent model)
    for i, (comp, mode, parents) in enumerate(nodes):
        ps = sorted({p % len(arts) for p in parents})
        ins = [arts[p] for p in ps]
        inherited = set().union(*[origins[p] for p in ps]) if ps else set()
        role = inh.role_of(comp)
        req = mode if role in inh.CLAIM_ROLES else None
        own_expl = role in inh.CLAIM_ROLES and (mode == "exploratory" or role == "reference_baseline")
        try:
            a = derive_output(f"n{i}", comp, ins, H("f"), requested_tier=req)
        except TaintError:
            assert req == "formal" and inherited and role == "claim_bearing_artifact"       # the only refusal: formal over exploratory lineage
            continue
        o = inherited | ({f"n{i}"} if own_expl else set())
        assert (a.label.tier == "exploratory") == bool(o), (comp, mode, o)
        assert set(a.label.taint) == o
        arts.append(a)
        origins.append(o)
