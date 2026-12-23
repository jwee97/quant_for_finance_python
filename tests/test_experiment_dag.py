"""The experiment DAG specification, schedule, typed contracts, gates and tiers (P25.01.01-03).

Unit, analytical (Kahn levels against networkx.topological_generations and against the definition), property-based (Hypothesis: random DAGs and random cyclic graphs; bounded profile, failures print a
reproduction blob), adversarial (cycles, duplicate ids, dangling edges, unknown components and keys, type juggling, huge specs, NaN/inf, missing gates) and reproducibility (same spec, same hash and
schedule under 100 permutations).
"""
from __future__ import annotations

import copy
import itertools
import json
import random
import time

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, Component, Port, Registry, check_output, validate_spec
from src.experiment import schedule as sch
from src.experiment import tiers as tr
from src.experiment.identity import FINGERPRINT_PARTS, IDENTITY_FIELDS, execution_fingerprint
from src.experiment.registry import CONTRACT_TYPES, PORT_TYPES
from src.research import contracts as C

nx = pytest.importorskip("networkx")


def node(nid, comp, cfg=None, **kw):
    c = REGISTRY.get(comp)
    n = {"id": nid, "kind": c.kind, "component": comp, "gate": c.gate()}
    if cfg is not None:
        n["config"] = cfg
    n.update(kw)
    return n


SNAP = {"dataset": "d1", "assets": ["SPY", "QQQ"], "start": "2015-01-01", "end": "2020-01-01", "as_of": "2020-01-02"}
TESTGATE = "a test node that passes features through unchanged"


def chain(mode="formal", model="lstm", params=None):
    return {"spec_version": 1, "name": "demo", "nodes": [
        node("snap", "data.snapshot", SNAP), node("feat", "features.build", {"feature_set": "basic"}),
        node("fc", "forecast.ml_neural", {"model": model, "params": {"epochs": 3} if params is None else params, "research_mode": mode}), node("pf", "portfolio.construct")],
        "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "fc.features"}, {"from": "fc.forecast", "to": "pf.forecast"}]}


def codes(v):
    return sorted({i.code for i in v.issues})


def named(v, code):
    return [i for i in v.issues if i.code == code]


def passthrough_registry(ports=1, optional=True):
    reg = Registry()
    reg.register(Component("t.mid", "features", "t", tuple(Port(f"i{k}", "FeatureSet", not optional) for k in range(ports)), tuple(Port(f"o{k}", "FeatureSet") for k in range(ports)), library_reason=TESTGATE))
    return reg


TG = {"library_reason": TESTGATE}


# ------------------------------------------------------------------------------------------------------------------ the node-type table and its gates
def test_every_registered_node_type_declares_exactly_one_gate_that_resolves():
    assert len(REGISTRY) >= 12
    for c in REGISTRY:
        assert (c.policy_id is None) != (c.library_reason is None), c.id
        if c.gated:
            assert bp.get(c.policy_id).id == c.policy_id
        else:
            assert len(c.library_reason.strip()) >= 20
        for p in (*c.inputs, *c.outputs):
            assert p.type in PORT_TYPES, (c.id, p)
        assert c.outputs
        assert not c.runnable                                                       # declaration only in this wave: nothing is bound to a run() yet (P25.01.04)


def test_neural_architectures_resolve_to_the_components_policy():
    for comp in ("forecast.ml_neural", "forecast.distribution_neural", "forecast.tsfm"):
        c = REGISTRY.get(comp)
        model_field = next(f for f in c.fields if f.name == "model")
        for m in model_field.choices:
            assert bp.policy_for(m) == c.policy_id, (comp, m)
    assert REGISTRY.get("forecast.graph").policy_id == "graph.forecast"


def test_a_node_type_added_without_a_gate_cannot_be_registered():
    out = (Port("o", "DataSnapshot"),)
    with pytest.raises(ValueError, match="neither"):
        Component("x.nogate", "data", "t", (), out)
    with pytest.raises(ValueError, match="both"):
        Component("x.both", "data", "t", (), out, policy_id="ml.factor_mlp", library_reason="a reason that is long enough to count")
    with pytest.raises(ValueError, match="policy"):
        Component("x.badpolicy", "data", "t", (), out, policy_id="no.such.policy")
    with pytest.raises(ValueError, match="library reason"):
        Component("x.short", "data", "t", (), out, library_reason="because")
    with pytest.raises(ValueError, match="research_mode"):
        Component("x.nomode", "forecaster", "t", (), out, policy_id="ml.factor_mlp")
    with pytest.raises(ValueError, match="adapter"):
        Component("adapter.fake", "adapter", "t", (Port("r", "ExperimentReport"),), out, library_reason="converts a record through an existing adapter", adapter="no_such_adapter")
    with pytest.raises(ValueError, match="port"):
        Component("x.badtype", "data", "t", (), (Port("o", "MadeUpType"),), library_reason="a reason that is long enough to count")
    r = Registry()
    r.register(REGISTRY.get("data.snapshot"))
    with pytest.raises(ValueError, match="already"):
        r.register(REGISTRY.get("data.snapshot"))


def test_no_node_type_can_submit_orders_or_name_a_broker():
    for c in REGISTRY:
        text = json.dumps(c.as_dict()).lower()
        for banned in ("broker", "submit_order", "place_order", "live_trading", "send_order"):
            assert banned not in text, (c.id, banned)
    assert {c.kind for c in REGISTRY} <= {"data", "features", "forecaster", "baseline", "risk", "portfolio", "execution", "adapter"}


def test_adapter_components_wrap_existing_adapters_and_their_output_passes_the_contract():
    from src.research import adapters as ad
    for c in REGISTRY:
        if c.kind == "adapter":
            assert callable(getattr(ad, c.adapter))
    report = {"id": "run1", "config_hash": "abc123def4567890", "dataset_key": "panel1", "created": "2020-01-05", "config": {"model": {"kind": "lstm"}}, "folds": {"last": {"fit_cutoff": "2019-12-31", "train_rows_hash": "h"}},
              "metrics": {"oos": {"ic": 0.02}}}
    art = ad.artifact_from_report(report)
    assert check_output("ModelArtifact", art) is art
    man = ad.manifest_from_experiment(report)
    assert check_output("ExperimentManifest", man) is man
    assert check_output("ExperimentReport", report) is report
    with pytest.raises(C.ContractError):
        check_output("ModelArtifact", man)
    with pytest.raises(C.ContractError):
        check_output("ExperimentReport", {"id": "x"})
    with pytest.raises(C.ContractError):
        check_output("Provenance", C.Provenance(source="platform"))
    with pytest.raises(C.ContractError):
        check_output("ModelArtifact", {"artifact_id": "a"})


def test_validation_never_changes_the_benchmark_policies():
    before = {k: bp.POLICIES[k].as_dict() for k in bp.POLICIES}
    validate_spec(chain())
    validate_spec(chain(mode="exploratory"))
    assert {k: bp.POLICIES[k].as_dict() for k in bp.POLICIES} == before


# ------------------------------------------------------------------------------------------------------------------ valid specs, canonical form, hash
def test_a_valid_spec_round_trips_through_json_with_an_identical_hash():
    v = validate_spec(chain())
    assert v.ok, [i.as_dict() for i in v.issues]
    again = validate_spec(json.dumps(v.spec))
    assert again.ok and again.spec_hash == v.spec_hash and again.spec == v.spec
    assert validate_spec(json.dumps(chain())).spec_hash == v.spec_hash
    assert v.spec_hash.startswith("dag-v1:") and len(v.spec_hash) == len("dag-v1:") + 64


def test_defaults_are_filled_explicitly_and_recorded():
    v = validate_spec(chain())
    fc = next(n for n in v.spec["nodes"] if n["id"] == "fc")
    assert fc["config"]["horizon"] == 21 and fc["config"]["research_mode"] == "formal"
    assert fc["config"]["params"]["epochs"] == 3 and fc["config"]["params"]["hidden"] == 32
    feat = next(n for n in v.spec["nodes"] if n["id"] == "feat")
    assert feat["config"]["lookback"] == 252
    pf = next(n for n in v.spec["nodes"] if n["id"] == "pf")
    assert pf["config"] == {"objective": "risk_parity", "cost_bps": 0.0}


def test_integral_floats_have_one_spelling_and_one_hash():
    a, b = chain(), chain()
    b["nodes"][2]["config"]["horizon"] = 21.0
    a["nodes"][2]["config"]["horizon"] = 21
    assert validate_spec(a).spec_hash == validate_spec(b).spec_hash


def test_hash_ignores_name_and_notes_but_not_computation():
    a, b = chain(), chain()
    b["name"], b["notes"] = "renamed", "other notes"
    assert validate_spec(a).spec_hash == validate_spec(b).spec_hash
    ref = validate_spec(chain()).spec_hash
    for mutate in (lambda s: s.__setitem__("root_seed", 1), lambda s: s["nodes"][1]["config"].update(lookback=100), lambda s: s["nodes"][0]["config"].update(end="2019-12-31"),
                   lambda s: s["nodes"][2]["config"].update(research_mode="exploratory"), lambda s: s["nodes"][2]["config"]["params"].update(epochs=4)):
        c = chain()
        mutate(c)
        assert validate_spec(c).spec_hash != ref


def test_same_spec_same_hash_and_schedule_under_100_permutations():
    base = chain()
    ref = validate_spec(base)
    rng = random.Random(7)
    for _ in range(100):
        s = copy.deepcopy(base)
        rng.shuffle(s["nodes"])
        rng.shuffle(s["edges"])
        s["nodes"] = [dict(rng.sample(list(n.items()), len(n))) for n in s["nodes"]]
        v = validate_spec(s)
        assert v.ok and v.spec_hash == ref.spec_hash and v.schedule == ref.schedule and v.tiers == ref.tiers


def test_schedule_hash_is_tied_to_the_spec_hash():
    v = validate_spec(chain())
    other = validate_spec({**chain(), "root_seed": 5})
    assert v.schedule["levels"] == other.schedule["levels"] and v.schedule["hash"] != other.schedule["hash"]


# ------------------------------------------------------------------------------------------------------------------ the four identities (OD-05 principle)
def test_the_verdict_carries_four_distinct_identity_fields_and_only_the_spec_hash_is_computed_here():
    v = validate_spec(chain()).as_dict()
    assert tuple(k for k in v["identity"] if k in IDENTITY_FIELDS) == IDENTITY_FIELDS or set(IDENTITY_FIELDS) <= set(v["identity"])
    assert v["identity"]["spec_hash"] == v["spec_hash"]
    assert v["identity"]["dataset_hash"] is None and v["identity"]["execution_fingerprint"] is None and v["identity"]["artifact_hash"] is None


def test_execution_fingerprint_changes_with_every_part_so_a_stale_artifact_cannot_match():
    base = dict(spec_hash="dag-v1:aa", node_id="fc", input_hashes={"features": "h1"}, code_revision="rev1", dependency_versions={"numpy": "1.0"}, seed=1, research_tier="formal", policy_version=1)
    ref = execution_fingerprint(**base)
    assert ref == execution_fingerprint(**copy.deepcopy(base)) and len(ref) == 64
    mutations = {"spec_hash": "dag-v1:bb", "node_id": "fc2", "input_hashes": {"features": "h2"}, "code_revision": "rev2", "dependency_versions": {"numpy": "1.1"}, "seed": 2, "research_tier": "exploratory", "policy_version": 2}
    assert set(mutations) == set(FINGERPRINT_PARTS)
    for k, v in mutations.items():
        assert execution_fingerprint(**{**base, k: v}) != ref, k
    assert execution_fingerprint(**{**base, "input_hashes": {"features": "h1", "x": "h3"}}) != ref
    for bad in ({"seed": -1}, {"seed": True}, {"node_id": ""}, {"policy_version": 1.5}):
        with pytest.raises(ValueError):
            execution_fingerprint(**{**base, **bad})


# ------------------------------------------------------------------------------------------------------------------ adversarial structure
def test_cycle_is_refused_and_the_cycle_is_named():
    reg = passthrough_registry()
    nodes = [{"id": n, "kind": "features", "component": "t.mid", "gate": TG} for n in ("a", "b", "c")]
    spec = {"spec_version": 1, "nodes": nodes, "edges": [{"from": "a.o0", "to": "b.i0"}, {"from": "b.o0", "to": "c.i0"}, {"from": "c.o0", "to": "a.i0"}]}
    v = validate_spec(spec, reg)
    assert not v.ok and codes(v) == ["cycle"] and "a -> b -> c -> a" in v.issues[0].message and v.spec_hash is None and v.schedule is None
    spec["edges"] = [{"from": "a.o0", "to": "a.i0"}]
    v = validate_spec(spec, reg)
    assert "cycle" in codes(v) and "a -> a" in named(v, "cycle")[0].message


def test_duplicate_id_dangling_edge_dangling_input_unknown_component_each_name_the_node():
    s = chain()
    s["nodes"].append(node("feat", "features.build", {"feature_set": "x"}))
    assert named(validate_spec(s), "duplicate_id")[0].node == "feat"
    s = chain()
    s["edges"].append({"from": "ghost.out", "to": "pf.risk"})
    assert named(validate_spec(s), "dangling_edge")[0].node == "ghost"
    s = chain()
    s["edges"].append({"from": "fc.nope", "to": "pf.risk"})
    assert named(validate_spec(s), "dangling_edge")[0].node == "fc"
    s = chain()
    s["edges"].append({"from": "fc.forecast", "to": "pf.nope"})
    assert named(validate_spec(s), "dangling_edge")[0].node == "pf"
    s = chain()
    s["edges"] = s["edges"][:-1]
    d = named(validate_spec(s), "dangling_input")
    assert d and d[0].node == "pf" and "forecast" in d[0].message
    s = chain()
    s["nodes"][1]["component"] = "features.invented"
    u = named(validate_spec(s), "unknown_component")
    assert u and u[0].node == "feat" and "features.invented" in u[0].message
    s = chain()
    s["nodes"][1]["component"] = ["features.build"]
    assert "type" in codes(validate_spec(s))


def test_a_forecast_wired_into_a_portfolio_input_expecting_risk_is_refused_at_validate():
    s = chain()
    s["edges"].append({"from": "fc.forecast", "to": "pf.risk"})
    m = named(validate_spec(s), "type_mismatch")
    assert m and m[0].node == "pf" and "AlphaForecast" in m[0].message and "RiskForecast" in m[0].message
    ok = chain()
    ok["nodes"] += [node("rk", "risk.historical"), node("snap2", "data.snapshot", SNAP)]
    ok["edges"] += [{"from": "snap2.snapshot", "to": "rk.snapshot"}, {"from": "rk.risk", "to": "pf.risk"}]
    v = validate_spec(ok)
    assert v.ok, [i.as_dict() for i in v.issues]
    assert v.schedule["levels"][0] == ["snap", "snap2"]


def test_no_implicit_conversion_between_contract_types_over_all_pairs():
    reg = Registry()
    for t in CONTRACT_TYPES:
        reg.register(Component(f"t.src_{t.lower()}", "data", "t", (), (Port("o", t),), library_reason="a test source that produces one contract type"))
        reg.register(Component(f"t.dst_{t.lower()}", "features", "t", (Port("i", t, False),), (Port("o", "DataSnapshot"),), library_reason="a test sink that consumes one contract type"))
    for a, b in itertools.product(CONTRACT_TYPES, CONTRACT_TYPES):
        spec = {"spec_version": 1, "nodes": [{"id": "s", "kind": "data", "component": f"t.src_{a.lower()}", "gate": {"library_reason": "a test source that produces one contract type"}},
                                              {"id": "d", "kind": "features", "component": f"t.dst_{b.lower()}", "gate": {"library_reason": "a test sink that consumes one contract type"}}],
                "edges": [{"from": "s.o", "to": "d.i"}]}
        v = validate_spec(spec, reg)
        assert v.ok == (a == b), (a, b, [i.as_dict() for i in v.issues])
        if a != b:
            assert codes(v) == ["type_mismatch"]


def test_two_producers_into_one_input_and_duplicate_edges_are_refused():
    s = chain()
    s["nodes"] += [node("fc2", "forecast.factor_mlp"), node("feat2", "features.build", {"feature_set": "b"})]
    s["edges"] += [{"from": "snap.snapshot", "to": "feat2.snapshot"}, {"from": "feat2.features", "to": "fc2.features"}, {"from": "fc2.forecast", "to": "pf.forecast"}]
    assert "multiple_producers" in codes(validate_spec(s))
    s = chain()
    s["edges"].append(dict(s["edges"][0]))
    assert "duplicate_edge" in codes(validate_spec(s))


def test_port_and_kind_declarations_must_match_the_component():
    s = chain()
    s["nodes"][1]["outputs"] = [{"name": "features", "type": "RiskForecast"}]
    assert "port_mismatch" in codes(validate_spec(s))
    s = chain()
    s["nodes"][1]["inputs"] = [{"name": "snapshot", "type": "DataSnapshot"}]
    s["nodes"][1]["outputs"] = [{"name": "features", "type": "FeatureSet"}]
    assert validate_spec(s).ok
    s = chain()
    s["nodes"][1]["kind"] = "forecaster"
    assert "kind_mismatch" in codes(validate_spec(s))


def test_a_spec_holds_no_executable_code():
    for bad in (lambda: None, print, object(), {1, 2}, b"bytes", 1 + 2j, type):
        s = chain()
        s["nodes"][1]["config"] = {"feature_set": "basic", "lookback": bad}
        v = validate_spec(s)
        assert not v.ok and v.spec_hash is None
    s = chain()
    s["nodes"][1]["config"] = {"feature_set": "__import__('os').system('x')", "lookback": 5}
    assert not validate_spec(s).ok
    s = chain()
    s["nodes"][1]["component"] = "os.system"
    assert "unknown_component" in codes(validate_spec(s))
    s = chain()
    s["nodes"][1]["run"] = "print(1)"
    assert "unknown_key" in codes(validate_spec(s))


def test_unknown_keys_are_refused_at_every_level_by_name():
    s = chain()
    s["surprise"] = 1
    assert named(validate_spec(s), "unknown_key")[0].key == "surprise"
    s = chain()
    s["nodes"][1]["config"]["lookbak"] = 5
    assert any(i.code == "unknown_key" and "lookbak" in i.message for i in validate_spec(s).issues)
    s = chain()
    s["edges"][0]["weight"] = 2
    assert not validate_spec(s).ok


def test_type_juggling_is_refused():
    base = chain()

    def run(**top):
        s = copy.deepcopy(base)
        s.update(top)
        return validate_spec(s)
    assert not run(spec_version=True).ok and not run(spec_version="1").ok and not run(spec_version=1.0).ok and not run(spec_version=2).ok
    assert not run(root_seed=True).ok and not run(root_seed=-1).ok and not run(root_seed=2 ** 63).ok and not run(root_seed="3").ok and not run(root_seed=1.5).ok
    assert not run(nodes="x").ok and not run(nodes=[]).ok and not run(edges={}).ok and not run(name=5).ok
    assert not validate_spec([1, 2]).ok and not validate_spec(None).ok and not validate_spec(5).ok and not validate_spec("not json").ok and not validate_spec("[1]").ok
    for k, v in (("horizon", "21"), ("horizon", True), ("horizon", None), ("horizon", [21]), ("horizon", 21.5), ("horizon", 0), ("horizon", 253), ("research_mode", 1), ("research_mode", "Formal"), ("research_mode", None)):
        s = copy.deepcopy(base)
        s["nodes"][2]["config"][k] = v
        res = validate_spec(s)
        assert not res.ok and any(k in (i.key or "") or k in i.message for i in res.issues), (k, v)


def test_nan_and_infinity_are_refused_in_objects_and_in_text():
    for x in (float("nan"), float("inf"), float("-inf")):
        s = chain()
        s["nodes"][3]["config"] = {"cost_bps": x}
        v = validate_spec(s)
        assert not v.ok and "non_finite" in codes(v)
    for tok in ("NaN", "Infinity", "-Infinity"):
        text = json.dumps({**chain(), "root_seed": 0}).replace('"root_seed": 0', f'"root_seed": {tok}')
        v = validate_spec(text)
        assert not v.ok and "non_finite" in codes(v)
    big = chain()
    big["nodes"][3]["config"] = {"cost_bps": 10 ** 400}
    assert not validate_spec(big).ok


def test_duplicate_json_keys_and_malformed_text_are_refused():
    v = validate_spec('{"spec_version": 1, "spec_version": 1, "nodes": []}')
    assert not v.ok and "duplicate key" in v.issues[0].message
    assert not validate_spec('{"spec_version": 1,').ok
    assert not validate_spec(b"\xff\xfe").ok
    assert not validate_spec("[" * 5000 + "]" * 5000).ok


def test_huge_specs_are_bounded_and_fast():
    t0 = time.time()
    reg = passthrough_registry()

    def line(n):
        return {"spec_version": 1, "nodes": [{"id": f"n{i}", "kind": "features", "component": "t.mid", "gate": TG} for i in range(n)],
                "edges": [{"from": f"n{i}.o0", "to": f"n{i + 1}.i0"} for i in range(n - 1)]}
    v = validate_spec(line(500), reg)
    assert v.ok and len(v.schedule["levels"]) == 500
    assert "size" in codes(validate_spec(line(501), reg))
    huge = line(10)
    huge["edges"] = [{"from": "n0.o0", "to": "n1.i0"}] * 6000
    assert "size" in codes(validate_spec(huge, reg))
    assert "size" in codes(validate_spec("x" * 1_100_000))
    s = chain()
    s["nodes"][1]["config"] = {"feature_set": "a" * 5000, "lookback": 5}
    assert not validate_spec(s).ok
    s = chain()
    deep = x = {}
    for _ in range(20):
        x["a"] = {}
        x = x["a"]
    s["nodes"][1]["config"] = deep
    assert not validate_spec(s).ok
    assert time.time() - t0 < 20


def test_at_most_max_issues_are_reported():
    v = validate_spec({"spec_version": 1, "nodes": [{"id": f"n{i}", "component": "nope"} for i in range(300)], "edges": []})
    assert len(v.issues) == 100 and v.truncated and not v.ok


def test_dates_are_refused_naming_the_key():
    for bad in ("2020-13-45", "20200101", "2020-1-1", "today", "now", 20200101, "2020-01-01T00:00", "", "1800-01-01", "2200-01-01"):
        s = chain()
        s["nodes"][0]["config"] = {**SNAP, "start": bad}
        v = validate_spec(s)
        assert not v.ok and any("snap.config.start" in (i.key or "") for i in v.issues), bad
    s = chain()
    s["nodes"][0]["config"] = {**SNAP, "end": "2021-01-01"}
    v = validate_spec(s)
    assert not v.ok and "as_of" in v.issues[0].message


# ------------------------------------------------------------------------------------------------------------------ gates
def test_a_node_must_declare_its_gate_and_cannot_call_a_gated_component_library():
    s = chain()
    del s["nodes"][2]["gate"]
    assert named(validate_spec(s), "missing_gate")[0].node == "fc"
    for idx, gate in ((2, {"library_reason": "this is only a library routine, honest"}), (2, {"policy_id": "ml.factor_mlp"}), (1, {"policy_id": "ml.factor_mlp"}),
                      (1, {"library_reason": "something else entirely, reason text"})):
        s = chain()
        s["nodes"][idx]["gate"] = gate
        assert "gate_mismatch" in codes(validate_spec(s)), (idx, gate)
    for g in ({}, {"policy_id": "x", "library_reason": "y"}, None, "ml.factor_mlp", ["policy_id"], {"other": 1}):
        s = chain()
        s["nodes"][2]["gate"] = g
        assert not validate_spec(s).ok


# ------------------------------------------------------------------------------------------------------------------ tiers
def tier_of(v, n):
    return v.tiers[n]["tier"]


def test_formal_chain_tiers_and_sources_are_unclaimed():
    v = validate_spec(chain())
    assert [tier_of(v, n) for n in ("snap", "feat", "fc", "pf")] == ["library", "library", "formal", "formal"]
    assert v.tiers["snap"]["claim_bearing"] is False and v.tiers["fc"]["validation_status"] == "pending_formal_gate"
    assert v.tiers["pf"]["inherited_from"] == ["fc"] and v.tiers["pf"]["promotion_eligible"] is True and v.tiers["snap"]["promotion_eligible"] is False


def test_exploratory_node_taints_everything_downstream():
    v = validate_spec(chain(mode="exploratory"))
    assert v.ok
    assert tier_of(v, "fc") == "exploratory" and tier_of(v, "pf") == "exploratory"
    assert v.tiers["pf"]["validation_status"] == "unvalidated" and v.tiers["pf"]["promotion_eligible"] is False


def test_formal_node_cannot_consume_an_exploratory_output_and_weakest_tier_wins():
    reg = Registry()
    for cid in ("data.snapshot", "features.build"):
        reg.register(REGISTRY.get(cid))
    mode = REGISTRY.get("forecast.factor_mlp").fields[0]
    reg.register(Component("t.explo", "forecaster", "t", (Port("features", "FeatureSet"),), (Port("forecast", "AlphaForecast"),), (mode,), policy_id="ml.factor_mlp"))
    reg.register(Component("t.formal", "forecaster", "t", (Port("forecast", "AlphaForecast"),), (Port("out", "AlphaForecast"),), (mode,), policy_id="ml.factor_mlp"))
    gate = {"policy_id": "ml.factor_mlp"}
    spec = {"spec_version": 1, "nodes": [node("snap", "data.snapshot", SNAP), node("feat", "features.build", {"feature_set": "b"}),
                                          {"id": "a", "kind": "forecaster", "component": "t.explo", "gate": gate, "config": {"research_mode": "exploratory"}},
                                          {"id": "b", "kind": "forecaster", "component": "t.formal", "gate": gate, "config": {"research_mode": "formal"}}],
            "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "a.features"}, {"from": "a.forecast", "to": "b.forecast"}]}
    v = validate_spec(spec, reg)
    assert codes(v) == ["taint_conflict"] and named(v, "taint_conflict")[0].node == "b"
    spec["nodes"][3]["config"]["research_mode"] = "exploratory"
    v = validate_spec(spec, reg)
    assert v.ok and tier_of(v, "b") == "exploratory"
    spec["nodes"][2]["config"]["research_mode"] = "formal"
    v = validate_spec(spec, reg)
    assert v.ok and tier_of(v, "a") == "formal" and tier_of(v, "b") == "exploratory"


def test_formal_run_of_a_policy_without_a_runner_is_refused_and_exploratory_is_labelled():
    s = {"spec_version": 1, "nodes": [node("snap", "data.snapshot", SNAP), node("feat", "features.build", {"feature_set": "b"}), node("g", "forecast.graph", {"research_mode": "formal"})],
         "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "g.features"}]}
    assert bp.get("graph.forecast").runner_status == "not_implemented"
    v = validate_spec(s)
    assert codes(v) == ["formal_not_implemented"] and named(v, "formal_not_implemented")[0].node == "g"
    s["nodes"][2]["config"]["research_mode"] = "exploratory"
    v = validate_spec(s)
    assert v.ok and v.tiers["g"]["validation_status"] == "unvalidated"


def test_operator_floor_removes_the_exploratory_mode(monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    v = validate_spec(chain(mode="exploratory"))
    assert not v.ok and v.operator_floor is True and "exploratory_unavailable" in codes(v) and named(v, "exploratory_unavailable")[0].node == "fc"
    assert validate_spec(chain(mode="formal")).ok
    monkeypatch.delenv("QUANT_BENCHMARK_GATE")
    assert validate_spec(chain(mode="exploratory")).ok


def test_a_future_policy_plugs_in_through_the_same_hook(monkeypatch):
    """An approved future policy (added to the central registry by its owner) is enforced at a node without any change here: the node table points at the policy id."""
    base = bp.POLICIES["graph.forecast"]
    monkeypatch.setitem(bp.POLICIES, "t.future", type(base)(**{**base.__dict__, "id": "t.future", "runner_status": "not_implemented"}))
    reg = Registry()
    reg.register(Component("t.fc", "forecaster", "t", (), (Port("forecast", "AlphaForecast"),), (REGISTRY.get("forecast.graph").fields[0],), policy_id="t.future"))
    spec = {"spec_version": 1, "nodes": [{"id": "x", "kind": "forecaster", "component": "t.fc", "gate": {"policy_id": "t.future"}, "config": {"research_mode": "formal"}}]}
    assert codes(validate_spec(spec, reg)) == ["formal_not_implemented"]


def test_weakest_helper_and_order():
    assert tr.weakest(["formal", "exploratory"]) == "exploratory" and tr.weakest(["formal", "library"]) == "library" and tr.weakest([]) is None
    assert tr.RANK["formal"] > tr.RANK["exploratory"] > tr.RANK["library"]
    assert set(tr.RANK) <= set(bp.TIERS)


# ------------------------------------------------------------------------------------------------------------------ the scheduler, analytically
def test_levels_are_kahn_rounds_on_a_known_graph():
    edges = [("a", "c"), ("b", "c"), ("c", "d"), ("a", "e"), ("e", "d"), ("f", "g")]
    assert sch.levels("abcdefg", edges) == [["a", "b", "f"], ["c", "e", "g"], ["d"]]
    assert sch.order(sch.levels("abcdefg", edges)) == ["a", "b", "f", "c", "e", "g", "d"]
    assert sch.levels([], []) == []
    assert sch.levels("a", []) == [["a"]]


def test_cycle_detection_names_a_rotation_independent_cycle():
    for rot in range(4):
        cyc = ["w", "x", "y", "z"][rot:] + ["w", "x", "y", "z"][:rot]
        edges = [(cyc[i], cyc[(i + 1) % 4]) for i in range(4)] + [("s", "w")]
        assert sch.find_cycle("swxyz", edges) == ["w", "x", "y", "z"]
    assert sch.find_cycle("ab", [("a", "b")]) is None
    with pytest.raises(KeyError):
        sch.levels("ab", [("a", "q")])


def dag_edges(n, mask):
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return [p for p, m in zip(pairs, mask) if m]


@st.composite
def random_dag(draw, max_n=14):
    n = draw(st.integers(1, max_n))
    mask = draw(st.lists(st.booleans(), min_size=n * (n - 1) // 2, max_size=n * (n - 1) // 2))
    perm = draw(st.permutations(list(range(n))))
    ids = [f"n{p:02d}" for p in perm]
    return ids, [(ids[i], ids[j]) for i, j in dag_edges(n, mask)]


SETTINGS = settings(max_examples=100, deadline=None, print_blob=True, suppress_health_check=[HealthCheck.too_slow])


@SETTINGS
@given(random_dag(), st.randoms())
def test_random_dags_levels_match_networkx_and_the_definition(g, rnd):
    ids, edges = g
    shuffled = list(edges)
    rnd.shuffle(shuffled)
    lv = sch.levels(ids, shuffled)
    G = nx.DiGraph()
    G.add_nodes_from(ids)
    G.add_edges_from(edges)
    assert lv == [sorted(gen) for gen in nx.topological_generations(G)]
    pos = {n: k for k, level in enumerate(lv) for n in level}
    assert sorted(pos) == sorted(ids)
    for u, v in edges:
        assert pos[u] < pos[v]
    for k, level in enumerate(lv):
        for a, b in itertools.combinations(level, 2):
            assert not nx.has_path(G, a, b) and not nx.has_path(G, b, a)
        if k:
            assert all(any(pos[u] == k - 1 for u, v in edges if v == n) for n in level)
    assert lv == sch.levels(list(reversed(ids)), list(reversed(edges)))
    assert sch.find_cycle(ids, edges) is None


@SETTINGS
@given(random_dag(max_n=10), st.data())
def test_random_cyclic_graphs_are_always_detected_and_the_cycle_is_real(g, data):
    ids, edges = g
    if len(ids) < 2:
        return
    G = nx.DiGraph()
    G.add_nodes_from(ids)
    G.add_edges_from(edges)
    reachable = [(u, v) for u in ids for v in ids if u != v and nx.has_path(G, u, v)]
    if reachable:
        u, v = data.draw(st.sampled_from(reachable))
        bad = [*edges, (v, u)]
    else:
        u, v = data.draw(st.sampled_from([(a, b) for a in ids for b in ids if a != b]))
        bad = [*edges, (u, v), (v, u)]
    cyc = sch.find_cycle(ids, bad)
    H = nx.DiGraph(bad)
    assert cyc is not None and not nx.is_directed_acyclic_graph(H)
    for i, a in enumerate(cyc):
        assert H.has_edge(a, cyc[(i + 1) % len(cyc)])
    assert cyc[0] == min(cyc) and len(set(cyc)) == len(cyc)
    with pytest.raises(sch.CycleError):
        sch.levels(ids, bad)


@st.composite
def spec_dag(draw):
    n = draw(st.integers(1, 9))
    mask = draw(st.lists(st.booleans(), min_size=n * (n - 1) // 2, max_size=n * (n - 1) // 2))
    ids = [f"n{p}" for p in draw(st.permutations(list(range(n))))]
    return ids, [(ids[i], ids[j]) for i, j in dag_edges(n, mask)]


@SETTINGS
@given(spec_dag(), st.randoms())
def test_spec_level_random_dags_are_accepted_scheduled_and_hash_stable(g, rnd):
    ids, edges = g
    reg = passthrough_registry(ports=10)
    used: dict = {}
    wired = []
    for u, v in edges:
        k = used.get(v, 0)
        used[v] = k + 1
        wired.append({"from": f"{u}.o{k}", "to": f"{v}.i{k}"})
    spec = {"spec_version": 1, "nodes": [{"id": n, "kind": "features", "component": "t.mid", "gate": TG} for n in ids], "edges": wired}
    v = validate_spec(spec, reg)
    assert v.ok, [i.as_dict() for i in v.issues]
    assert v.schedule["levels"] == sch.levels(ids, edges)
    s2 = copy.deepcopy(spec)
    rnd.shuffle(s2["nodes"])
    rnd.shuffle(s2["edges"])
    v2 = validate_spec(s2, reg)
    assert v2.spec_hash == v.spec_hash and v2.schedule == v.schedule
    if edges:
        u, w = edges[0]
        back = {"from": f"{w}.o9", "to": f"{u}.i9"}
        cyc = validate_spec({**spec, "edges": [*wired, back]}, reg)
        assert not cyc.ok and "cycle" in {i.code for i in cyc.issues}
