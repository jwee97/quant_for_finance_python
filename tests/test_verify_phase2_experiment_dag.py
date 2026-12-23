"""Independent verification of P25.01.01 (typed DAG spec) and the P25.01.02 / P25.01.03 parts that exist: cycles, schedule determinism, gate enumeration, tier inheritance, hash determinism/sensitivity."""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import random
import subprocess
from pathlib import Path

import networkx as nx
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, validate_spec
from src.experiment import schedule as sch
from src.experiment import tiers as tr
from src.experiment.config import CHOICE, Field
from src.experiment.registry import MODES, PORT_TYPES, Component, Port, Registry
from src.experiment.validate import HASH_PREFIX, hash_spec

ROOT = Path(__file__).resolve().parents[1]
LIB = "a deterministic pass-through used only by the verification tests, producing no signal"


def codes(v):
    return sorted({i.code for i in v.issues})


def lib_node(nid, comp="data.snapshot", cfg=None):
    c = REGISTRY.get(comp)
    return {"id": nid, "kind": c.kind, "component": comp, "gate": c.gate(), "config": copy.deepcopy(cfg) if cfg is not None else {}}


SNAP_CFG = {"dataset": "ds1", "assets": ["SPY", "QQQ"], "start": "2020-01-01", "end": "2021-01-01", "as_of": "2021-01-01"}


def platform_chain(mode="formal"):
    return {"spec_version": 1, "name": "n", "root_seed": 7, "nodes": [
        {**lib_node("snap", "data.snapshot", SNAP_CFG)},
        {**lib_node("feat", "features.build", {"feature_set": "price", "lookback": 252})},
        {**lib_node("fc", "forecast.factor_mlp", {"research_mode": mode})},
        {**lib_node("pf", "portfolio.construct", {"objective": "risk_parity", "cost_bps": 5})},
        {**lib_node("ex", "execution.simulate", {"fill_convention": "next_close"})}],
        "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "fc.features"}, {"from": "fc.forecast", "to": "pf.forecast"}, {"from": "pf.decision", "to": "ex.decision"}]}


# ------------------------------------------------------------------ a custom registry for structural attacks (uses real policy ids)
def custom() -> Registry:
    reg = Registry()
    mode = Field("research_mode", CHOICE, "formal", choices=MODES)
    reg.register(Component("t.src", "risk", "source", (), (Port("out", "AlphaForecast"),), (), library_reason=LIB))
    reg.register(Component("t.join", "risk", "join", tuple(Port(f"i{k}", "AlphaForecast", False) for k in range(4)), (Port("out", "AlphaForecast"),), (), library_reason=LIB))
    reg.register(Component("t.fsrc", "forecaster", "gated source", (), (Port("out", "AlphaForecast"),), (mode,), policy_id="ml.factor_mlp"))
    reg.register(Component("t.fnext", "forecaster", "gated consumer", (Port("in", "AlphaForecast"),), (Port("out", "AlphaForecast"),), (mode,), policy_id="ml.factor_mlp"))
    reg.register(Component("t.graph", "forecaster", "graph forecaster", (), (Port("out", "AlphaForecast"),), (mode,), policy_id="graph.forecast"))
    return reg


CUST = custom()


def cnode(nid, comp, mode=None):
    c = CUST.get(comp)
    n = {"id": nid, "kind": c.kind, "component": comp, "gate": c.gate(), "config": {} if mode is None else {"research_mode": mode}}
    return n


def cspec(nodes, edges):
    return {"spec_version": 1, "nodes": nodes, "edges": [{"from": a, "to": b} for a, b in edges]}


# ------------------------------------------------------------------ P25.01.01: round trip, canonical hash, structural refusals
def test_a_valid_spec_round_trips_through_json_with_an_identical_canonical_hash_and_spec():
    spec = platform_chain()
    v = validate_spec(spec)
    assert v.ok, v.issues
    again = validate_spec(json.dumps(v.spec))                                                       # the canonical spec, serialised and re-read
    assert again.ok and again.spec == v.spec and again.spec_hash == v.spec_hash
    assert validate_spec(json.dumps(spec, indent=3, sort_keys=True)).spec_hash == v.spec_hash
    assert validate_spec(json.dumps(spec).encode()).spec_hash == v.spec_hash
    assert v.spec_hash.startswith("dag-v1:") and len(v.spec_hash) == len("dag-v1:") + 64
    assert json.loads(json.dumps(v.as_dict()))["spec_hash"] == v.spec_hash


def test_the_hash_is_the_documented_sha256_of_domain_plus_canonical_json_recomputed_independently():
    v = validate_spec(platform_chain())
    body = {k: x for k, x in v.spec.items() if k not in ("name", "notes")}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    assert v.spec_hash == "dag-v1:" + hashlib.sha256(("experiment-dag/v1\n" + text).encode("ascii")).hexdigest()
    assert hash_spec(v.spec) == v.spec_hash[len(HASH_PREFIX):]


def test_hash_is_invariant_under_node_edge_and_key_order_and_name_notes_but_sensitive_to_everything_else():
    base = platform_chain()
    h0 = validate_spec(base).spec_hash
    rng = random.Random(1)
    for _ in range(25):
        s = copy.deepcopy(base)
        rng.shuffle(s["nodes"])
        rng.shuffle(s["edges"])
        s["nodes"] = [dict(rng.sample(list(n.items()), len(n))) for n in s["nodes"]]
        assert validate_spec(dict(rng.sample(list(s.items()), len(s)))).spec_hash == h0
    s = copy.deepcopy(base)
    s["name"], s["notes"] = "other name", "other notes\nmore"
    assert validate_spec(s).spec_hash == h0
    mutations = {
        "root_seed": lambda s: s.__setitem__("root_seed", 8),
        "config value": lambda s: s["nodes"][0]["config"].__setitem__("dataset", "ds2"),
        "config asset": lambda s: s["nodes"][0]["config"].__setitem__("assets", ["SPY"]),
        "config date": lambda s: s["nodes"][0]["config"].__setitem__("end", "2020-12-31"),
        "lookback": lambda s: s["nodes"][1]["config"].__setitem__("lookback", 253),
        "research_mode": lambda s: s["nodes"][2]["config"].__setitem__("research_mode", "exploratory"),
        "cost": lambda s: s["nodes"][3]["config"].__setitem__("cost_bps", 6),
        "objective": lambda s: s["nodes"][3]["config"].__setitem__("objective", "min_variance") if "min_variance" in REGISTRY.get("portfolio.construct").fields[0].choices else s["nodes"][3]["config"].__setitem__("objective", REGISTRY.get("portfolio.construct").fields[0].choices[-1]),
        "fill": lambda s: s["nodes"][4]["config"].__setitem__("fill_convention", [c for c in REGISTRY.get("execution.simulate").fields[0].choices if c != "next_close"][0]),
        "node id": lambda s: (s["nodes"][1].__setitem__("id", "feat2"), s["edges"][0].__setitem__("to", "feat2.snapshot"), s["edges"][1].__setitem__("from", "feat2.features")),
        "edge removed": lambda s: s["edges"].pop(),
        "node removed": lambda s: (s["nodes"].pop(), s["edges"].pop()),
    }
    seen = {h0}
    for name, mut in mutations.items():
        s = copy.deepcopy(base)
        mut(s)
        v = validate_spec(s)
        if name in ("edge removed",):
            assert not v.ok                                                                         # removing the edge makes an input dangling: refused, not hashed
            continue
        assert v.ok, (name, v.issues)
        assert v.spec_hash not in seen, name
        seen.add(v.spec_hash)


def test_defaults_are_filled_explicitly_so_an_omitted_default_and_a_stated_one_hash_alike():
    a, b = platform_chain(), platform_chain()
    del b["nodes"][1]["config"]["lookback"]
    assert validate_spec(a).spec_hash == validate_spec(b).spec_hash
    assert next(n for n in validate_spec(b).spec["nodes"] if n["id"] == "fc")["config"]["research_mode"] == "formal"
    c = platform_chain()
    c["nodes"][2]["config"] = {}
    assert validate_spec(c).spec_hash == validate_spec(a).spec_hash


@pytest.mark.parametrize("mutate,code", [
    (lambda s: s["nodes"].append(copy.deepcopy(s["nodes"][0])), "duplicate_id"),
    (lambda s: s["edges"].append({"from": "snap.snapshot", "to": "ghost.snapshot"}), "dangling_edge"),
    (lambda s: s["edges"].append({"from": "ghost.out", "to": "feat.snapshot"}), "dangling_edge"),
    (lambda s: s["edges"].append({"from": "snap.nope", "to": "feat.snapshot"}), "dangling_edge"),
    (lambda s: s["edges"].append({"from": "snap.snapshot", "to": "feat.nope"}), "dangling_edge"),
    (lambda s: s["edges"].pop(0), "dangling_input"),
    (lambda s: s["nodes"][1].__setitem__("component", "no.such_component"), "unknown_component"),
    (lambda s: s["nodes"][1].__setitem__("component", 7), "type"),
    (lambda s: s["nodes"][1].__setitem__("kind", "forecaster"), "kind_mismatch"),
    (lambda s: s["nodes"][1].pop("kind"), "missing_key"),
    (lambda s: s["nodes"][1].pop("gate"), "missing_gate"),
    (lambda s: s["nodes"][1].__setitem__("surprise", 1), "unknown_key"),
    (lambda s: s.__setitem__("surprise", 1), "unknown_key"),
    (lambda s: s.__setitem__("spec_version", 2), "range"),
    (lambda s: s.pop("spec_version"), "missing_key"),
    (lambda s: s.__setitem__("nodes", []), "type"),
    (lambda s: s.pop("nodes"), "missing_key"),
    (lambda s: s.__setitem__("edges", {}), "type"),
    (lambda s: s["edges"].append(copy.deepcopy(s["edges"][0])), "duplicate_edge"),
    (lambda s: s["edges"].append({"from": "snap.snapshot", "to": "fc.features"}), "type_mismatch"),
    (lambda s: s["edges"].append({"from": "snap.snapshot", "to": "feat.snapshot "}), "type"),
    (lambda s: s["edges"].append({"from": "snap.snapshot"}), "type"),
    (lambda s: s["edges"].append("snap.snapshot->feat.snapshot"), "type"),
    (lambda s: s["nodes"][0].__setitem__("id", "Snap"), "type"),
    (lambda s: s["nodes"][0].__setitem__("id", 5), "type"),
    (lambda s: s.__setitem__("root_seed", -1), "range"),
    (lambda s: s.__setitem__("root_seed", True), "type"),
    (lambda s: s.__setitem__("root_seed", 2 ** 63), "range"),
    (lambda s: s.__setitem__("root_seed", 1.5), "type"),
    (lambda s: s["nodes"][1]["inputs"].__setitem__(0, {"name": "snapshot", "type": "FeatureSet"}) if "inputs" in s["nodes"][1] else s["nodes"][1].__setitem__("inputs", [{"name": "snapshot", "type": "FeatureSet"}]), "port_mismatch"),
    (lambda s: s["nodes"][1].__setitem__("outputs", "x"), "type"),
])
def test_each_malformed_spec_is_refused_with_its_specific_code_and_never_raises(mutate, code):
    s = platform_chain()
    mutate(s)
    v = validate_spec(s)
    assert not v.ok and code in codes(v), (codes(v), [i.message for i in v.issues][:3])
    assert v.spec_hash is None
    for i in v.issues:
        assert i.message and (i.node or i.key or i.code in ("size", "type", "missing_key"))


def test_the_offending_node_or_key_is_named_in_the_message():
    s = platform_chain()
    s["nodes"][1]["component"] = "no.such_component"
    s["edges"].append({"from": "snap.snapshot", "to": "ghost.snapshot"})
    v = validate_spec(s)
    by = {i.code: i for i in v.issues}
    assert by["unknown_component"].node == "feat" and "no.such_component" in by["unknown_component"].message
    assert "ghost" in by["dangling_edge"].message
    s = platform_chain()
    s["nodes"].append(copy.deepcopy(s["nodes"][0]))
    assert "snap" in next(i for i in validate_spec(s).issues if i.code == "duplicate_id").message


def test_a_spec_holds_no_executable_content_non_json_values_are_refused():
    class Evil:
        def __reduce__(self):
            raise AssertionError("must not be pickled")
    for payload in (lambda: 1, Evil(), {1: "a"}, {"a": {1, 2}}, b"bytes", complex(1, 2), object(), type):
        s = platform_chain()
        s["nodes"][0]["config"]["dataset"] = payload
        v = validate_spec(s)
        assert not v.ok and "type" in codes(v)
    for text in ("__import__('os').system('true')", "${jndi:x}", "lambda: 1", "exec('1')"):
        s = platform_chain()
        s["nodes"][0]["config"]["dataset"] = text
        assert not validate_spec(s).ok                                                              # identifiers only: no free text reaches anything that could evaluate it
    import src.experiment.validate as V
    src = Path(V.__file__).read_text()
    for banned in ("eval(", "exec(", "pickle", "importlib", "__import__", "subprocess", "yaml.load"):
        assert banned not in src, banned


def test_size_limits_depth_and_non_finite_values_in_text_are_refused_without_exceptions():
    assert "size" in codes(validate_spec("x" * 2_000_000))
    deep = "[" * 5000 + "]" * 5000
    v = validate_spec(deep)
    assert not v.ok
    nest = {}
    cur = nest
    for _ in range(40):
        cur["a"] = {}
        cur = cur["a"]
    s = platform_chain()
    s["notes"] = "ok"
    s["nodes"][0]["config"]["dataset"] = nest
    assert "size" in codes(validate_spec(s))
    many = platform_chain()
    many["nodes"] = [lib_node(f"n{i}", "data.ml_experiment_report", {"run_id": "r1"}) for i in range(501)]
    many["edges"] = []
    assert "size" in codes(validate_spec(many))
    for tok in ("NaN", "Infinity", "-Infinity", "1e999"):
        t = json.dumps(platform_chain()).replace('"root_seed": 7', f'"root_seed": {tok}')
        v = validate_spec(t)
        assert not v.ok and ("non_finite" in codes(v) or "range" in codes(v) or "type" in codes(v)), tok
    dup = '{"spec_version": 1, "spec_version": 1, "nodes": []}'
    v = validate_spec(dup)
    assert not v.ok and any("duplicate" in i.message for i in v.issues)
    for bad in ("", "{", "[]", "null", "5", "\"str\"", b"\xff\xfe", b"{\"a\": \"\xff\"}"):
        assert not validate_spec(bad).ok
    for bad in (None, 5, [], (), True, 3.5):
        assert not validate_spec(bad).ok


def test_the_issue_list_is_capped_and_marked_truncated():
    s = platform_chain()
    s["nodes"] = [{"id": f"n{i}", "component": "no.such", "kind": "x", "gate": {}} for i in range(300)]
    s["edges"] = []
    v = validate_spec(s)
    assert len(v.issues) == 100 and v.truncated and v.as_dict()["issues_truncated"] is True


# ------------------------------------------------------------------ cycles (named), schedule determinism, antichains
def edges_of(g):
    return [(f"n{a}.out", f"n{b}.i{k}") for b in g.nodes for k, a in enumerate(sorted(g.predecessors(b)))]


def join_spec(g, extra_edges=()):
    nodes = [cnode(f"n{i}", "t.join") for i in sorted(g.nodes)]
    return cspec(nodes, edges_of(g) + list(extra_edges))


def random_dag(rng, n):
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    for b in range(1, n):
        for a in rng.sample(range(b), min(b, rng.randint(0, 3))):
            g.add_edge(a, b)
    return g


def test_cycles_are_refused_and_the_cycle_is_named():
    s = cspec([cnode(f"n{i}", "t.join") for i in range(3)], [("n0.out", "n1.i0"), ("n1.out", "n2.i0"), ("n2.out", "n0.i0")])
    v = validate_spec(s, CUST)
    assert not v.ok and "cycle" in codes(v)
    msg = next(i.message for i in v.issues if i.code == "cycle")
    assert "n0 -> n1 -> n2 -> n0" in msg and v.schedule is None
    selfloop = cspec([cnode("n0", "t.join")], [("n0.out", "n0.i0")])
    v = validate_spec(selfloop, CUST)
    assert "cycle" in codes(v) and "n0 -> n0" in next(i.message for i in v.issues if i.code == "cycle")
    two = cspec([cnode("a", "t.join"), cnode("b", "t.join"), cnode("c", "t.join"), cnode("d", "t.join")], [("a.out", "b.i0"), ("b.out", "a.i0"), ("c.out", "d.i0")])
    v = validate_spec(two, CUST)
    assert "cycle" in codes(v) and "a -> b -> a" in next(i.message for i in v.issues if i.code == "cycle")


def test_the_platform_registry_alone_has_no_type_loop_but_a_downstream_node_of_a_cycle_is_not_blamed():
    s = cspec([cnode(n, "t.join") for n in "abcd"], [("a.out", "b.i0"), ("b.out", "a.i0"), ("b.out", "c.i0"), ("c.out", "d.i0")])
    cyc = next(i.message for i in validate_spec(s, CUST).issues if i.code == "cycle")
    assert "a -> b -> a" in cyc and cyc.endswith("(nodes a, b)")


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10 ** 6), n=st.integers(2, 12), back=st.booleans())
def test_property_random_dags_are_accepted_and_random_cyclic_graphs_are_refused(seed, n, back):
    rng = random.Random(seed)
    g = random_dag(rng, n)
    extra = []
    if back:                                                                                        # add one backward edge hi -> lo into a free input port of lo, creating a cycle only if lo reaches hi
        lo, hi = sorted(rng.sample(range(n), 2))
        used = g.in_degree(lo)
        if used < 4:
            extra = [(f"n{hi}.out", f"n{lo}.i{used}")]
            g2 = g.copy()
            g2.add_edge(hi, lo)
        else:
            g2 = g
    else:
        g2 = g
    v = validate_spec(join_spec(g, extra), CUST)
    assert (not nx.is_directed_acyclic_graph(g2)) == ("cycle" in codes(v)), (seed, n)
    if nx.is_directed_acyclic_graph(g2):
        assert v.ok, [i.message for i in v.issues]
        assert v.schedule["levels"] == [sorted(f"n{i}" for i in gen) for gen in nx.topological_generations(g2)]
    else:
        cyc = next(i for i in v.issues if i.code == "cycle")
        assert cyc.node is not None


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10 ** 6), n=st.integers(1, 25))
def test_property_levels_equal_networkx_generations_and_every_node_follows_all_parents(seed, n):
    rng = random.Random(seed)
    g = random_dag(rng, n)
    nodes = [f"n{i}" for i in g.nodes]
    edges = [(f"n{a}", f"n{b}") for a, b in g.edges]
    lv = sch.levels(nodes, edges)
    assert lv == [sorted(f"n{i}" for i in gen) for gen in nx.topological_generations(g)]
    pos = {n_: i for i, level in enumerate(lv) for n_ in level}
    assert all(pos[a] < pos[b] for a, b in edges)
    for level in lv:                                                                                # each level is an antichain
        for a, b in itertools.combinations(level, 2):
            assert not nx.has_path(g, int(a[1:]), int(b[1:])) and not nx.has_path(g, int(b[1:]), int(a[1:]))
    longest = {x: (0 if not list(g.predecessors(x)) else 1 + max(0, *[0])) for x in g.nodes}
    depth = {}
    for x in nx.topological_sort(g):
        depth[x] = 1 + max((depth[p] for p in g.predecessors(x)), default=-1)
    assert all(pos[f"n{x}"] == depth[x] for x in g.nodes)                                           # level = longest path from any source


def test_schedule_is_identical_across_200_permutations_of_insertion_order_and_hash_seed_independent():
    base = platform_chain()
    rng = random.Random(3)
    ref = validate_spec(base)
    ids = set()
    for _ in range(200):
        s = copy.deepcopy(base)
        rng.shuffle(s["nodes"])
        rng.shuffle(s["edges"])
        v = validate_spec(s)
        assert v.schedule == ref.schedule and v.tiers == ref.tiers
        ids.add(v.schedule["hash"])
    assert len(ids) == 1
    g = nx.gnp_random_graph(40, 0.1, seed=5, directed=True)
    dag = nx.DiGraph([(a, b) for a, b in g.edges if a < b])
    dag.add_nodes_from(range(40))
    nodes = [f"n{i:02d}" for i in dag.nodes]
    edges = [(f"n{a:02d}", f"n{b:02d}") for a, b in dag.edges]
    first = sch.levels(nodes, edges)
    for _ in range(100):
        rng.shuffle(nodes)
        rng.shuffle(edges)
        assert sch.levels(nodes, edges) == first


def test_schedule_hash_ties_to_the_spec_hash_and_changes_with_levels():
    v = validate_spec(platform_chain())
    other = validate_spec({**platform_chain(), "root_seed": 9})
    assert v.schedule["hash"] != other.schedule["hash"] and sch.schedule_hash(v.schedule["levels"], v.spec_hash) == v.schedule["hash"]
    assert sch.schedule_hash([["a"], ["b"]], "x") != sch.schedule_hash([["a", "b"]], "x")
    assert sch.order([["a", "b"], ["c"]]) == ["a", "b", "c"]


def test_p25_01_02_manifest_criterion_is_not_met_the_hash_is_in_the_verdict_only():
    """The row text says 'schedule hash recorded in the manifest'; no manifest exists in this wave (P25.02.03). The hash is computed and returned, not recorded."""
    assert "manifest" not in Path(sch.__file__).read_text().split('"""')[2]
    assert not (ROOT / "src" / "experiment" / "manifest.py").exists()


# ------------------------------------------------------------------ gate enumeration: no node type can bypass its policy
def test_every_registered_component_is_gated_exactly_once_and_every_policy_resolves():
    assert len(REGISTRY) >= 13
    for c in REGISTRY:
        assert (c.policy_id is None) != (c.library_reason is None), c.id
        if c.policy_id:
            assert bp.get(c.policy_id).id == c.policy_id and "research_mode" in [f.name for f in c.fields]
        else:
            assert len(c.library_reason) >= 20 and "research_mode" not in [f.name for f in c.fields]
    assert all(c.policy_id for c in REGISTRY if c.kind == "forecaster"), "a forecaster declared as a library node would bypass the benchmark policy"


def test_registration_refuses_ungated_doubly_gated_unknown_policy_and_one_word_reasons():
    ok = dict(kind="risk", title="t", inputs=(), outputs=(Port("o", "AlphaForecast"),))
    mode = Field("research_mode", CHOICE, "formal", choices=MODES)
    for kw in ({}, {"policy_id": "ml.factor_mlp", "library_reason": LIB}, {"policy_id": "no.such.policy"}, {"library_reason": "ok"}, {"library_reason": " " * 30}, {"library_reason": 5}, {"library_reason": ""}):
        with pytest.raises((ValueError, TypeError)):
            Component("t.bad", fields=(mode,) if "policy_id" in kw else (), **ok, **kw)
    with pytest.raises(ValueError):
        Component("t.bad", fields=(), **ok, policy_id="ml.factor_mlp")                              # a gated node states its research mode
    with pytest.raises(ValueError):
        Component("t.bad", fields=(mode,), **ok, library_reason=LIB)
    with pytest.raises(ValueError):
        Component("BadId", **ok, library_reason=LIB)
    with pytest.raises(TypeError):
        Registry().register(object())
    r = custom()
    with pytest.raises(ValueError):
        r.register(r.get("t.src"))


@pytest.mark.parametrize("cid", sorted(c.id for c in REGISTRY))
def test_per_node_type_gate_cannot_be_bypassed_by_the_spec(cid):
    comp = REGISTRY.get(cid)

    def v_for(gate_present, gate):
        n = {"id": "x", "kind": comp.kind, "component": cid, "config": {}}
        if gate_present:
            n["gate"] = gate
        return validate_spec({"spec_version": 1, "nodes": [n]})
    assert "missing_gate" in codes(v_for(False, None))
    for g in (None, "library", {}, {"policy_id": comp.policy_id, "library_reason": LIB}, {"other": 1}, [], 0, {"library_reason": 5}):
        assert "missing_gate" in codes(v_for(True, g)) or "gate_mismatch" in codes(v_for(True, g)), g
    if comp.gated:
        assert "gate_mismatch" in codes(v_for(True, {"library_reason": LIB}))                        # a gated component cannot be declared library
        assert "gate_mismatch" in codes(v_for(True, {"library_reason": "x" * 40}))
        assert "gate_mismatch" in codes(v_for(True, {"policy_id": "ml.factor_mlp" if comp.policy_id != "ml.factor_mlp" else "tsfm.zero_shot"}))
        assert "gate_mismatch" in codes(v_for(True, {"policy_id": None}))
    else:
        assert "gate_mismatch" in codes(v_for(True, {"policy_id": "ml.factor_mlp"}))
        assert "gate_mismatch" in codes(v_for(True, {"library_reason": comp.library_reason + "."}))
    # the canonical node always carries the component's own gate, whatever the spec said
    ok = v_for(True, comp.gate())
    if ok.spec:
        assert ok.spec["nodes"][0]["gate"] == comp.gate()


@pytest.mark.parametrize("cid", sorted(c.id for c in REGISTRY if c.gated))
def test_gated_nodes_take_only_formal_or_exploratory_and_no_extra_switch_disables_the_gate(cid):
    comp = REGISTRY.get(cid)
    for mode in ("off", "flag", "unvalidated", "library", "FORMAL", "", None, True, 1, ["formal"], "formal "):
        n = {"id": "x", "kind": comp.kind, "component": cid, "gate": comp.gate(), "config": {"research_mode": mode}}
        n["config"].update({} if cid != "forecast.ml_neural" else {"model": comp.fields[0].choices[0]})
        assert not validate_spec({"spec_version": 1, "nodes": [n]}).ok
    for key in ("benchmark_gate", "skip_gate", "gate", "enforce", "policy", "validated", "allow_unvalidated", "QUANT_BENCHMARK_GATE"):
        n = {"id": "x", "kind": comp.kind, "component": cid, "gate": comp.gate(), "config": {"research_mode": "formal", key: "off"}}
        v = validate_spec({"spec_version": 1, "nodes": [n]})
        assert "unknown_key" in codes(v)


def test_formal_is_refused_for_a_policy_without_a_benchmark_runner_and_exploratory_is_labelled_unvalidated():
    pol = bp.get("graph.forecast")
    assert pol.runner_status == "not_implemented"
    s = cspec([cnode("g", "t.graph", "formal")], [])
    v = validate_spec(s, CUST)
    assert "formal_not_implemented" in codes(v)
    s = cspec([cnode("g", "t.graph", "exploratory")], [])
    v = validate_spec(s, CUST)
    assert v.ok and v.tiers["g"]["tier"] == "exploratory" and v.tiers["g"]["validation_status"] == bp.UNVALIDATED and v.tiers["g"]["promotion_eligible"] is False
    s = cspec([cnode("g", "t.graph")], [])                                                          # default mode is formal: refused
    assert "formal_not_implemented" in codes(validate_spec(s, CUST))
    s = cspec([cnode("g", "t.graph", "exploratory"), cnode("j", "t.join")], [("g.out", "j.i0")])
    v = validate_spec(s, CUST)
    assert v.tiers["j"]["tier"] == "exploratory" and v.tiers["j"]["promotion_eligible"] is False


def test_the_operator_floor_removes_the_exploratory_mode_on_every_gated_node(monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    v = validate_spec(platform_chain("exploratory"))
    assert "exploratory_unavailable" in codes(v) and v.operator_floor is True
    assert validate_spec(platform_chain("formal")).ok
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    assert validate_spec(platform_chain("exploratory")).ok and validate_spec(platform_chain("exploratory")).operator_floor is False
    monkeypatch.delenv("QUANT_BENCHMARK_GATE")
    assert validate_spec(platform_chain("exploratory")).ok


# ------------------------------------------------------------------ tier inheritance: weakest claim-bearing input
def test_tier_rules_on_the_platform_chain():
    f = validate_spec(platform_chain("formal"))
    assert [f.tiers[n]["tier"] for n in ("snap", "feat", "fc", "pf", "ex")] == ["library", "library", "formal", "formal", "formal"]
    assert f.tiers["snap"]["claim_bearing"] is False and f.tiers["fc"]["claim_bearing"] and f.tiers["fc"]["validation_status"] == "pending_formal_gate"
    e = validate_spec(platform_chain("exploratory"))
    assert [e.tiers[n]["tier"] for n in ("fc", "pf", "ex")] == ["exploratory"] * 3
    assert all(e.tiers[n]["validation_status"] == bp.UNVALIDATED and e.tiers[n]["promotion_eligible"] is False for n in ("fc", "pf", "ex"))
    assert e.tiers["pf"]["inherited_from"] == ["fc"] and e.tiers["feat"]["tier"] == "library" and e.tiers["feat"]["promotion_eligible"] is False


def test_weakest_input_wins_through_library_nodes_and_a_formal_node_cannot_consume_an_exploratory_claim():
    s = cspec([cnode("a", "t.fsrc", "formal"), cnode("b", "t.fsrc", "exploratory"), cnode("j", "t.join"), cnode("k", "t.join")], [("a.out", "j.i0"), ("b.out", "j.i1"), ("j.out", "k.i0")])
    v = validate_spec(s, CUST)
    assert v.ok and v.tiers["j"]["tier"] == "exploratory" and v.tiers["k"]["tier"] == "exploratory" and v.tiers["j"]["inherited_from"] == ["a", "b"]
    s = cspec([cnode("a", "t.fsrc", "exploratory"), cnode("j", "t.join"), cnode("z", "t.fnext", "formal")], [("a.out", "j.i0"), ("j.out", "z.in")])
    v = validate_spec(s, CUST)
    assert "taint_conflict" in codes(v) and next(i for i in v.issues if i.code == "taint_conflict").node == "z"
    s = cspec([cnode("a", "t.fsrc", "exploratory"), cnode("z", "t.fnext", "exploratory")], [("a.out", "z.in")])
    v = validate_spec(s, CUST)
    assert v.ok and v.tiers["z"]["tier"] == "exploratory"
    s = cspec([cnode("a", "t.fsrc", "formal"), cnode("z", "t.fnext", "formal"), cnode("j", "t.join")], [("a.out", "z.in"), ("z.out", "j.i0")])
    v = validate_spec(s, CUST)
    assert v.ok and v.tiers["j"]["tier"] == "formal" and v.tiers["j"]["promotion_eligible"] is True
    s = cspec([cnode("l", "t.src"), cnode("z", "t.fnext", "formal")], [("l.out", "z.in")])           # an unclaimed library source does not weaken a formal consumer
    v = validate_spec(s, CUST)
    assert v.ok and v.tiers["z"]["tier"] == "formal" and v.tiers["l"]["tier"] == "library"
    s = cspec([cnode("l", "t.src"), cnode("j", "t.join")], [("l.out", "j.i0")])
    assert validate_spec(s, CUST).tiers["j"]["tier"] == "library"


@settings(max_examples=100, deadline=None)
@given(modes=st.lists(st.sampled_from(["formal", "exploratory", None]), min_size=1, max_size=4))
def test_property_a_join_node_inherits_the_weakest_claim_bearing_parent(modes):
    nodes, edges = [], []
    for i, m in enumerate(modes):
        nodes.append(cnode(f"p{i}", "t.src" if m is None else "t.fsrc", m))
        edges.append((f"p{i}.out", f"j.i{i}"))
    nodes.append(cnode("j", "t.join"))
    v = validate_spec(cspec(nodes, edges), CUST)
    assert v.ok
    claims = [m for m in modes if m]
    expect = "library" if not claims else ("exploratory" if "exploratory" in claims else "formal")
    assert v.tiers["j"]["tier"] == expect
    assert v.tiers["j"]["promotion_eligible"] == (expect == "formal")


def test_tiers_module_weakest_and_plan_directly():
    assert tr.weakest([]) is None and tr.weakest(["formal", "library"]) == "library" and tr.weakest(["formal", "exploratory"]) == "exploratory"
    out, problems = tr.plan(["a", "b"], {"b": ["a"]}, {"a": "graph.forecast", "b": None}, {"a": "formal"})
    assert problems and problems[0][0] == "formal_not_implemented"


# ------------------------------------------------------------------ ExperimentManager.spec_hash unchanged
def _src_of(text: str, name: str) -> str:
    import ast
    tree = ast.parse(text)
    return ast.unparse(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name))


def test_experiment_manager_spec_hash_is_byte_identical_to_the_version_before_the_dag_work():
    now = (ROOT / "src/framework/experiments.py").read_text()
    try:
        before = subprocess.run(["git", "show", "2733c0a^:src/framework/experiments.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git history not available")
    assert _src_of(now, "spec_hash") == _src_of(before, "spec_hash")
    from src.framework import PipelineSpec
    from src.framework.experiments import spec_hash
    spec = PipelineSpec.from_dict({"name": "x", "universe": {"tickers": ["SPY"]}}) if False else None
    assert spec is None
    # a golden value for a plain object that spec_hash serialises: pins the algorithm and the 16-hex truncation
    class S:
        def to_dict(self):
            return {"a": 1, "b": [1, 2], "notes": "ignored", "evaluation": {"n_trials": 5, "k": 2}}
    h = spec_hash(S(), "datakey")
    payload = json.dumps({"spec": {"a": 1, "b": [1, 2], "evaluation": {"k": 2}}, "data": "datakey"}, sort_keys=True, default=str)
    assert h == hashlib.sha256(payload.encode()).hexdigest()[:16]
    assert not h.startswith("dag-v1") and len(h) == 16
    import src.experiment.validate as V
    assert "ExperimentManager" not in Path(V.__file__).read_text().replace("ExperimentManager.spec_hash", "")
    import src.experiment.identity as I
    assert set(I.IDENTITY_FIELDS) == {"dataset_hash", "spec_hash", "execution_fingerprint", "artifact_hash"}


def test_the_execution_fingerprint_changes_with_every_part_and_refuses_bad_parts():
    from src.experiment.identity import FINGERPRINT_PARTS, execution_fingerprint
    base = dict(spec_hash="s", node_id="n", input_hashes={"a": "h1"}, code_revision="r", dependency_versions={"numpy": "2"}, seed=1, research_tier="formal", policy_version=1)
    f0 = execution_fingerprint(**base)
    assert set(FINGERPRINT_PARTS) == set(base)
    alt = {"spec_hash": "s2", "node_id": "n2", "input_hashes": {"a": "h2"}, "code_revision": "r2", "dependency_versions": {"numpy": "3"}, "seed": 2, "research_tier": "exploratory", "policy_version": 2}
    for k, v in alt.items():
        assert execution_fingerprint(**{**base, k: v}) != f0, k
    assert execution_fingerprint(**{**base, "input_hashes": {"a": "h1", "b": "h3"}}) != f0
    assert execution_fingerprint(**{**base, "input_hashes": dict(reversed(list({"a": "h1", "b": "h3"}.items())))}) == execution_fingerprint(**{**base, "input_hashes": {"a": "h1", "b": "h3"}})
    for bad in ({"seed": -1}, {"seed": True}, {"seed": 1.5}, {"spec_hash": ""}, {"policy_version": True}, {"research_tier": None}):
        with pytest.raises(ValueError):
            execution_fingerprint(**{**base, **bad})


# ------------------------------------------------------------------ typed contracts (P25.01.03 part)
def test_a_forecast_into_a_port_expecting_a_risk_forecast_is_refused_and_every_type_pair_is_enforced():
    s = platform_chain()
    s["nodes"].append({"id": "rk", "kind": "risk", "component": "risk.historical", "gate": REGISTRY.get("risk.historical").gate(), "config": {}})
    s["edges"].append({"from": "fc.forecast", "to": "rk.snapshot"})
    assert "type_mismatch" in codes(validate_spec(s))
    types = sorted({p.type for c in REGISTRY for p in (*c.inputs, *c.outputs)})
    assert len(types) >= 6
    for src_c in REGISTRY:
        for out in src_c.outputs:
            for dst_c in REGISTRY:
                for inp in dst_c.inputs:
                    if src_c.id == dst_c.id:
                        continue
                    spec = {"spec_version": 1, "nodes": [lib_node("a", src_c.id), lib_node("b", dst_c.id)], "edges": [{"from": f"a.{out.name}", "to": f"b.{inp.name}"}]}
                    got = validate_spec(spec)
                    assert ("type_mismatch" in codes(got)) == (out.type != inp.type), (src_c.id, out.name, dst_c.id, inp.name)


def test_adapter_components_wrap_only_existing_adapters_and_check_output_revalidates_contracts():
    from src.research import adapters as ad
    for c in REGISTRY:
        if c.kind == "adapter":
            assert callable(getattr(ad, c.adapter))
    with pytest.raises(ValueError):
        Component("x.fake", "adapter", "t", (Port("report", "ExperimentReport"),), (Port("artifact", "ModelArtifact"),), (), library_reason=LIB, adapter="no_such_adapter")
    with pytest.raises(ValueError):
        Component("x.fake", "adapter", "t", (), (Port("artifact", "ModelArtifact"),), (), library_reason=LIB)
    with pytest.raises(ValueError):
        Component("x.fake", "risk", "t", (), (Port("artifact", "ModelArtifact"),), (), library_reason=LIB, adapter="artifact_from_report")
    from src.experiment.registry import check_output
    from src.research import contracts as C
    with pytest.raises(C.ContractError):
        check_output("AlphaForecast", {"a": 1})
    with pytest.raises(C.ContractError):
        check_output("ExperimentReport", {"id": "x"})
    with pytest.raises(C.ContractError):
        check_output("Provenance", object())
    assert check_output("ExperimentReport", {"id": "x", "config_hash": "h"})


def test_p25_01_03_run_time_contract_validation_is_not_implemented_no_component_is_runnable():
    assert not any(c.runnable for c in REGISTRY)
    assert all(c.bound is None for c in REGISTRY)


# ------------------------------------------------------------------ architecture
def test_the_experiment_package_adds_no_upward_import_and_no_network_or_broker_client():
    import ast
    tree0 = ast.parse((ROOT / "scripts" / "check_architecture.py").read_text())
    node = next(n for n in tree0.body if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "LAYERS")
    layers = ast.literal_eval(node.value)
    assert "experiment" in layers and "dataplatform" in layers
    mine, other = layers["experiment"], layers
    for f in (ROOT / "src" / "experiment").glob("*.py"):
        tree = ast.parse(f.read_text())
        for n in ast.walk(tree):
            mod = None
            if isinstance(n, ast.ImportFrom) and n.level >= 2 and n.module:
                mod = n.module.split(".")[0]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and n.module.startswith("src."):
                mod = n.module.split(".")[1]
            if mod and mod in layers:
                assert layers[mod] <= mine, f"{f.name} imports {mod} (layer {layers[mod]}) from layer {mine}"
            if isinstance(n, ast.Import):
                for a in n.names:
                    assert a.name.split(".")[0] not in ("requests", "httpx", "urllib", "socket", "http", "ccxt", "alpaca", "ib_insync"), (f.name, a.name)
