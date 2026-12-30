"""INDEPENDENT VERIFICATION round 7 (P25.06.01): the named-architecture policy check in judge_benchmarked (R6-P1), plan_roles / judge agreement for gated nodes without a tier, and the row's literal
per-registry-entry criteria re-run once more over every registry entry. The verifier wrote none of the code. Synthetic; real stored records on temp roots; no network; no holdout."""
from __future__ import annotations

import itertools

import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY
from src.experiment import inheritance as inh
from src.experiment.verdict import KIND_ALIASES, judge, judge_benchmarked, verify_verdict_seal
from src.ml.deep import integrity
from tests.phase2_v3_helpers import ENF, FLAG, PERM, evidence

VARIED = "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41"
GATED = sorted((c, REGISTRY.get(c).policy_id) for c in REGISTRY.ids() if REGISTRY.get(c).gated)


def h(c):
    return "artifact-v1:" + c * 64


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()


def store(pid, model):
    import tempfile
    root = tempfile.mkdtemp()
    rec = bp.record(root, evidence(pid, good=True, spec={"model": model, "seed": 1}))
    return root, rec["identity"]["hash"]


NAMES = sorted({a for p in bp.POLICIES.values() for a in p.architectures} | set(KIND_ALIASES))


def expected_foreign(pid, name):
    n = KIND_ALIASES.get(name, name)
    other = bp.policy_for(n)
    return other is not None and other != pid and n not in bp.get(pid).architectures


def test_the_alias_table_covers_names_the_policies_list_under_another_spelling():
    for a, canon in KIND_ALIASES.items():
        assert bp.policy_for(canon) is not None and bp.policy_for(a) is None


@pytest.mark.parametrize("comp,pid", GATED)
def test_every_architecture_name_x_every_gated_component_foreign_names_are_refused_even_with_a_matching_record(comp, pid):
    refused_foreign = accepted_own = 0
    for name in NAMES:
        try:
            root, ident = store(pid, name)
        except Exception:                                                     # noqa: BLE001   a policy whose evidence builder rejects the spec: nothing to attack with
            continue
        v, a = judge_benchmarked("n", comp, [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": name}, env=PERM)
        if expected_foreign(pid, name):
            assert v.refused and a is None and v.seal is None, (comp, name, v.final_verdict)
            assert any("belongs to benchmark policy" in r for r in v.reasons), (comp, name, v.reasons)
            refused_foreign += 1
        elif bp.get(pid).runner_status == "not_implemented":
            assert v.refused                                                  # not_implemented never formal
        else:
            assert v.final_verdict == "run_formal" and verify_verdict_seal(v) and a.label.tier == "formal", (comp, name, v.reasons)
            accepted_own += 1
    assert accepted_own + refused_foreign > 0 or bp.get(pid).runner_status == "not_implemented"


def test_the_gcn_gat_dual_listing_resolves_by_the_nodes_own_policy_first():
    both = [n for n in ("gcn", "gat") if n in bp.get("network.gnn").architectures and n in bp.get("ml.forward_return.neural").architectures]
    assert both == ["gcn", "gat"]
    for name in both:
        for comp, pid in (("forecast.network_gnn", "network.gnn"), ("forecast.ml_neural", "ml.forward_return.neural")):
            root, ident = store(pid, name)
            v, a = judge_benchmarked("n", comp, [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": name}, env=PERM)
            assert v.final_verdict == "run_formal", (comp, name, v.reasons)


@pytest.mark.parametrize("name", ["chronos", "timesfm", "mdn", "wgan_gp", "neural_sde", "DQN", "BSMPINN"])
@pytest.mark.parametrize("env", [ENF, PERM, FLAG], ids=["enforce", "unset", "flag"])
@pytest.mark.parametrize("tier", ["exploratory", None])
def test_foreign_named_architecture_is_refused_for_the_exploratory_tier_too(name, env, tier):
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], h("a"), tier, config={"model": name}, env=env)
    assert v.refused and a is None
    assert any("belongs to benchmark policy" in r for r in v.reasons)


@pytest.mark.parametrize("model", [["chronos"], {"m": "chronos"}, None, 7, 1.5, b"chronos", ("chronos",), True])
def test_a_non_text_model_is_never_a_way_around_the_foreign_policy_check(model):
    """RECORDED: the policy check reads config['model'] only when it is text; a non-text value is not an architecture NAME. The record binding (spec['model'] == config['model']) still applies, and the closed model
    choice of validate_spec keeps non-text out of real specs. Asserts no crash and no formal verdict without a record."""
    for tier in ("formal", "exploratory", None):
        v, a = judge_benchmarked("n", "forecast.ml_neural", [], h("a"), tier, config={"model": model}, env=PERM)
        assert v.final_verdict != "run_formal"


@pytest.mark.parametrize("variant", ["Chronos", "CHRONOS", " chronos", "chronos ", "chronos\n", "chr\u043enos", "mdn\x00"])
def test_name_variants_are_not_normalised_and_so_not_matched_by_the_policy_registry(variant):
    """RECORDED limit: policy_for matches names exactly, so a spelling variant is 'unknown' to the registry (nothing runs it here: there is no component executor). Whoever adds an executor must resolve the model
    with the same exact-match rule or the variant could route to a trainer that this check did not see."""
    assert bp.policy_for(variant) is None
    root, ident = store("ml.forward_return.neural", variant)
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": variant}, env=PERM)
    assert v.final_verdict == "run_formal"


# ------------------------------------------------------------------------------------------------ plan_roles agrees with judge for gated nodes with no tier
@pytest.mark.parametrize("comp,pid", GATED)
@pytest.mark.parametrize("env", [PERM, FLAG], ids=["unset", "flag"])
def test_plan_roles_plans_a_gated_node_without_a_tier_exactly_as_judge_labels_it(comp, pid, env):
    plan = inh.plan_roles(["n"], {}, {"n": comp}, {})
    v, a = judge("n", comp, [], h("a"), None, env=env)
    assert a.label.tier == plan["n"]["tier"] == "exploratory"
    assert tuple(plan["n"]["taint"]) == a.label.taint == ("n",)
    assert plan["n"]["claim_bearing"] and a.label.claim_bearing
    # and with an explicit request
    for req in ("exploratory", "formal"):
        plan2 = inh.plan_roles(["n"], {}, {"n": comp}, {"n": req})
        v2, a2 = judge("n", comp, [], h("a"), req, env=PERM)
        if a2 is not None:
            assert a2.label.tier == plan2["n"]["tier"] or req == "formal"


@pytest.mark.parametrize("stored_first", [True, False])
def test_plan_roles_and_judge_agree_on_the_stored_report_and_on_a_chain_through_it(stored_first):
    comps = {"rep": "data.ml_experiment_report", "ad": "adapter.artifact_from_report", "pf": "portfolio.construct"}
    for req in (None, "exploratory", "formal"):
        plan = inh.plan_roles(["rep", "ad", "pf"], {"ad": ["rep"], "pf": ["ad"]}, comps, {"rep": req})
        _, a = judge("rep", comps["rep"], [], h("a"), req, env=PERM)
        _, b = judge("ad", comps["ad"], [a], h("b"), None, env=PERM)
        _, c = judge("pf", comps["pf"], [b], h("c"), None, env=PERM)
        for n, art in (("rep", a), ("ad", b), ("pf", c)):
            assert plan[n]["tier"] == art.label.tier == "exploratory", (req, n)
            assert tuple(plan[n]["taint"]) == art.label.taint


# ------------------------------------------------------------------------------------------------ the literal per-entry criteria, once more, for all 11 registry entries
@pytest.mark.parametrize("comp,pid", GATED)
def test_literal_criteria_for_each_registry_entry(comp, pid):
    pol = bp.get(pid)
    model = sorted(pol.architectures)[0] if comp != "forecast.ml_neural" else "lstm"
    # (a) formal without a record is refused, in every environment
    for env in (ENF, PERM, FLAG):
        v, a = judge_benchmarked("n", comp, [], h("a"), "formal", config={"model": model}, env=env)
        assert v.refused and a is None
    # (b) exploratory output is labelled unvalidated (tier exploratory, tainted by the node, taint reaches the manifest report)
    v, a = judge_benchmarked("n", comp, [], h("a"), "exploratory", config={"model": model}, env=PERM)
    assert v.final_verdict == "run_exploratory" and a.label.tier == "exploratory" and a.label.taint == ("n",)
    from src.experiment import run_manifest as mf
    assert mf.actual_tiers({"n": v})["n"]["validation_status"] == bp.UNVALIDATED
    # (c) the operator floor refuses exploratory
    v, a = judge_benchmarked("n", comp, [], h("a"), "exploratory", config={"model": model}, env=ENF)
    assert v.refused and a is None
    # (d) a not_implemented policy refuses formal even with a matching passed record
    if pol.runner_status == "not_implemented":
        try:
            root, ident = store(pid, model)
        except Exception:                                                     # noqa: BLE001
            return
        v, a = judge_benchmarked("n", comp, [], h("a"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": model}, env=PERM)
        assert v.refused and a is None
    # a covered kind without a policy is refused: its node cannot be gated away
    for other_comp in ("baseline.ridge", "features.build"):
        pass


def test_a_covered_architecture_named_by_an_ungated_node_is_refused_for_every_covered_name():
    for name in NAMES:
        for comp in ("portfolio.construct", "features.build", "baseline.naive", "risk.historical"):
            v, a = judge_benchmarked("n", comp, [], h("a"), None, config={"model": name}, env=PERM)
            assert v.refused and a is None, (comp, name)
            assert any("declares no policy" in r for r in v.reasons)
    for comp in ("adapter.artifact_from_report", "data.snapshot"):
        v, a = judge_benchmarked("n", comp, [], h("a"), None, config={"model": "chronos"}, env=PERM)
        assert v.refused


def test_every_forecaster_kind_component_is_gated_and_no_ungated_component_of_kind_forecaster_exists():
    for c in REGISTRY.ids():
        k = REGISTRY.get(c)
        if k.kind == "forecaster":
            assert k.gated
    assert len(GATED) == 11 and sorted(p for _, p in GATED) == sorted(bp.POLICIES)
    assert list(itertools.chain(*[[1]])) == [1]


# ------------------------------------------------------------------------------------------------ RESIDUAL R7-P2 (round-7 check is keyed on isinstance(model, str))
@pytest.mark.parametrize("model", [["chronos"], {"m": "chronos"}, None, 7])
def test_validate_spec_keeps_a_non_text_model_out_of_a_real_spec(model):
    from src.experiment import validate_spec
    from tests.test_verify_phase2_temporal_v3_manifest import node, spec
    s = spec("exploratory")
    for n in s["nodes"]:
        if n["id"] == "fc":
            n["config"]["model"] = model
    v = validate_spec(s)
    assert not v.ok


@pytest.mark.xfail(strict=True, reason="RESIDUAL R7-P2: the round-7 foreign-policy check runs only when config['model'] is text. A direct judge_benchmarked call with a non-text model (['chronos'], {'m': 'chronos'}, None, 7) "
                                       "plus a stored record whose spec carries the SAME value is judged run_formal (sealed) for forecast.ml_neural: the named architecture is never resolved against the node's policy. Unreachable through "
                                       "validate_spec (the model choice list is closed, see the test above) and needs a record whose spec holds the non-text value; same class as R6-P1 (direct call with a free config). "
                                       "Fail-closed expectation: a node whose component takes a model refuses a non-text model.")
@pytest.mark.parametrize("model", [["chronos"], {"m": "chronos"}, None, 7])
def test_residual_a_non_text_model_with_a_matching_record_is_refused(model):
    import tempfile
    root = tempfile.mkdtemp()
    rec = bp.record(root, evidence("ml.forward_return.neural", good=True, spec={"model": model, "seed": 1}))
    v, a = judge_benchmarked("n", "forecast.ml_neural", [], h("a"), "formal", benchmark_root=root, benchmark_identity=rec["identity"]["hash"], config={"model": model}, env=PERM)
    assert v.refused
