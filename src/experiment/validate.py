"""The experiment DAG specification and its ONE validator (P25.01.01, P25.01.02, P25.01.03, P25.02.01).

A spec is JSON data and nothing else: it names components of the node-type table (:mod:`src.experiment.registry`) and gives them configs; it holds no code and imports nothing by name. The library
(:func:`validate_spec`), the API (``POST /api/experiment/validate``) and the CLI (``python -m src.experiment validate FILE``) all return the verdict of this one function, so they cannot disagree.

Spec format (``spec_version`` 1)::

    {"spec_version": 1, "name": "...", "root_seed": 0, "notes": "...",
     "nodes": [{"id": "snap", "kind": "data", "component": "data.snapshot", "config": {...},
                "gate": {"library_reason": "<the component's declared reason>"}            # or {"policy_id": "<the component's policy>"}
                "inputs": [...], "outputs": [...]}],                                        # optional: filled from the component and recorded
     "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}]}                            # "node.port" -> "node.port"

What is checked, and the code of the issue each failure produces (every failure names the offending node or key; all issues are returned, up to :data:`MAX_ISSUES`):

* ``unknown_key`` / ``missing_key`` / ``type`` / ``range`` / ``date`` / ``non_finite`` / ``choice``: strict configuration (:mod:`src.experiment.config`); ``size``: spec, node, edge or nesting limits;
* ``duplicate_id``, ``unknown_component``, ``kind_mismatch``, ``port_mismatch``;
* ``missing_gate`` / ``gate_mismatch``: every node declares the benchmark ``policy_id`` of its component or the library reason of its component; a node cannot call a gated component "library";
* ``dangling_edge`` (an edge names a node or port that does not exist), ``dangling_input`` (a required input with no edge), ``multiple_producers``, ``duplicate_edge``;
* ``type_mismatch``: an edge joins ports of unequal contract type (no implicit conversion; an adapter component is the only way to change type);
* ``cycle``: the cycle is named (``a -> b -> a``);
* ``formal_not_implemented``, ``taint_conflict``, ``exploratory_unavailable``: the tier rules of :mod:`src.experiment.tiers`.

The verdict records the canonical spec (defaults filled), its hash, the schedule (levels, order, schedule hash), the tier of every node and the state of the operator floor. The hash covers everything that
changes what would run (nodes, edges, configs, gates, ``root_seed``) and nothing that does not (``name``, ``notes``, the order nodes or keys were written in). It is versioned (``dag-v1:``): a change of the
canonical form is a new version, never a silent change of stored identifiers (open item OD-05).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..benchmarks import policy as bp
from . import schedule as sch
from . import tiers as tr
from .identity import identity_block
from .config import ConfigError, _walk, canonical_hash, canonical_json, loads_strict
from .registry import REGISTRY, Registry

SPEC_VERSION = 1
VALIDATOR_VERSION = 1
HASH_PREFIX = "dag-v1:"
# ONE size rule (W1D-S1), same in the library, the CLI and HTTP: a spec whose text is over MAX_SPEC_BYTES UTF-8 bytes is refused with the structured 'spec too large' issue (code 'size'); the HTTP route
# POST /api/experiment/validate caps the DECODED spec text at the same number (its body may be up to server.SPEC_ROUTE_MAX_BODY because JSON escaping expands text, W1E-S1b) and answers 413 above it, so both are one verdict class: a size refusal.
# A spec of 200 000 bytes or less is judged on its merits everywhere, the boundary included.
MAX_SPEC_BYTES = 200_000
MAX_SPEC_CHARS = MAX_SPEC_BYTES                                  # historical name, kept for importers
MAX_NODES = 500
MAX_EDGES = 5000
MAX_PORTS = 16
MAX_ISSUES = 100
MAX_NODE_CONFIG_CHARS = 20_000
NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
REF = re.compile(r"([a-z][a-z0-9_]{0,39})\.([a-z][a-z0-9_]{0,39})")
TOP_KEYS = ("spec_version", "name", "root_seed", "notes", "nodes", "edges")
NODE_KEYS = ("id", "kind", "component", "config", "gate", "inputs", "outputs")
EDGE_KEYS = ("from", "to")
MAX_NAME = 80


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    node: str | None = None
    key: str | None = None

    def as_dict(self) -> dict:
        return {"code": self.code, "node": self.node, "key": self.key, "message": self.message}


@dataclass
class Verdict:
    ok: bool
    issues: list = field(default_factory=list)
    spec: dict | None = None
    spec_hash: str | None = None
    schedule: dict | None = None
    tiers: dict | None = None
    operator_floor: bool = False
    truncated: bool = False

    def as_dict(self) -> dict:
        return {"ok": self.ok, "validator_version": VALIDATOR_VERSION, "spec_version": SPEC_VERSION, "issues": [i.as_dict() for i in self.issues], "issues_truncated": self.truncated,
                "spec": self.spec, "spec_hash": self.spec_hash, "identity": identity_block(self.spec_hash), "schedule": self.schedule, "tiers": self.tiers, "operator_floor": self.operator_floor,
                "summary": self.summary()}

    def summary(self) -> dict:
        t = self.tiers or {}
        counts = {k: sum(1 for v in t.values() if v["tier"] == k) for k in tr.RANK}
        return {"nodes": len((self.spec or {}).get("nodes", [])), "edges": len((self.spec or {}).get("edges", [])), "levels": len((self.schedule or {}).get("levels", [])), "tiers": counts,
                "issue_codes": sorted({i.code for i in self.issues})}


class _Collector:
    def __init__(self):
        self.items: list = []
        self.truncated = False

    def add(self, code: str, message: str, node: str | None = None, key: str | None = None) -> None:
        if len(self.items) >= MAX_ISSUES:
            self.truncated = True
            return
        self.items.append(Issue(code, message, node, key))

    def config_errors(self, errors, node: str | None) -> None:
        for e in errors:
            self.add(e.code, str(e), node, e.key or None)


def _port_list(ports) -> list:
    return [p.as_dict() for p in sorted(ports, key=lambda p: p.name)]


def validate_spec(raw: Any, registry: Registry | None = None) -> Verdict:
    """Validate a spec given as a dict or as JSON text. Never raises for bad input: the verdict lists every problem. ``registry`` defaults to the platform's node-type table."""
    reg = registry or REGISTRY
    bad = _Collector()
    floor = bp.operator_floor()

    def done(spec=None, sched=None, tiers=None, spec_hash=None) -> Verdict:
        return Verdict(not bad.items, bad.items, spec, spec_hash, sched, tiers, floor, bad.truncated)

    if isinstance(raw, (str, bytes)):
        if len(raw if isinstance(raw, bytes) else raw.encode("utf-8", "surrogatepass")) > MAX_SPEC_BYTES:
            bad.add("size", f"spec too large: the spec text is longer than {MAX_SPEC_BYTES} bytes")
            return done()
        try:
            raw = loads_strict(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except (ConfigError, UnicodeDecodeError) as exc:
            bad.add(getattr(exc, "code", "type"), str(exc), key=getattr(exc, "key", "") or None)
            return done()
    if not isinstance(raw, Mapping):
        bad.add("type", f"a spec must be an object, not {type(raw).__name__}")
        return done()
    try:
        _walk(raw, "")
        text = canonical_json(raw)
    except ConfigError as exc:
        bad.add(exc.code, str(exc), key=exc.key or None)
        return done()
    except (TypeError, ValueError, RecursionError) as exc:
        bad.add("type", f"the spec is not plain JSON data: {exc}")
        return done()
    if len(text.encode("utf-8", "surrogatepass")) > MAX_SPEC_BYTES:
        bad.add("size", f"spec too large: the spec is larger than {MAX_SPEC_BYTES} bytes")
        return done()

    for k in sorted(set(raw) - set(TOP_KEYS)):
        bad.add("unknown_key", f"{k!r} is not a key of a spec; the keys are {list(TOP_KEYS)}", key=k)
    version = raw.get("spec_version")
    if "spec_version" not in raw:
        bad.add("missing_key", "spec_version is required", key="spec_version")
    elif isinstance(version, bool) or version != SPEC_VERSION or not isinstance(version, int):
        bad.add("range", f"spec_version must be {SPEC_VERSION} (this validator reads version {SPEC_VERSION} only)", key="spec_version")
    name = raw.get("name", "")
    if not isinstance(name, str) or len(name) > MAX_NAME or any(ord(c) < 32 for c in name):
        bad.add("type", f"name must be text of at most {MAX_NAME} characters", key="name")
    notes = raw.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 2000 or any(ord(c) < 32 and c not in "\n\t" for c in notes):
        bad.add("type", "notes must be text of at most 2000 characters", key="notes")
    seed = raw.get("root_seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 63:
        bad.add("range" if isinstance(seed, int) and not isinstance(seed, bool) else "type", "root_seed must be a whole number from 0 to 2^63 - 1", key="root_seed")

    nodes_raw, edges_raw = raw.get("nodes"), raw.get("edges", [])
    if not isinstance(nodes_raw, list) or not nodes_raw:
        bad.add("missing_key" if "nodes" not in raw else "type", "nodes must be a non-empty list", key="nodes")
        nodes_raw = []
    if not isinstance(edges_raw, list):
        bad.add("type", "edges must be a list", key="edges")
        edges_raw = []
    if len(nodes_raw) > MAX_NODES:
        bad.add("size", f"a spec has at most {MAX_NODES} nodes (got {len(nodes_raw)})", key="nodes")
        nodes_raw = []
    if len(edges_raw) > MAX_EDGES:
        bad.add("size", f"a spec has at most {MAX_EDGES} edges (got {len(edges_raw)})", key="edges")
        edges_raw = []

    nodes: dict = {}                                         # id -> canonical node
    comps: dict = {}
    for i, n in enumerate(nodes_raw):
        _node(n, i, reg, bad, nodes, comps)

    edges: list = []
    seen_edges: set = set()
    producer: dict = {}
    for i, e in enumerate(edges_raw):
        _edge(e, i, nodes, comps, bad, edges, seen_edges, producer)

    for nid in sorted(nodes):                                # a required input needs an edge
        c = comps[nid]
        for p in c.inputs:
            if p.required and (nid, p.name) not in producer:
                bad.add("dangling_input", f"node {nid}: required input {p.name!r} ({p.type}) has no edge into it", nid, f"{nid}.{p.name}")

    pairs = sorted({(e["from"].split(".")[0], e["to"].split(".")[0]) for e in edges})
    sched = tiers = None
    try:
        lv = sch.levels(nodes, pairs)
    except sch.CycleError as exc:
        bad.add("cycle", f"{exc} (nodes {', '.join(exc.cycle)})", exc.cycle[0], None)
        lv = None
    if lv is not None:
        order = sch.order(lv)
        parents: dict = {n: [] for n in nodes}
        for u, v in pairs:
            parents[v].append(u)
        gates = {n: comps[n].policy_id for n in nodes}
        modes = {n: nodes[n]["config"].get("research_mode", "formal") for n in nodes if comps[n].gated}
        tiers, problems = tr.plan(order, parents, gates, modes)
        for code, node, msg in problems:
            bad.add(code, msg, node)
        sched = {"levels": lv, "order": order}

    canon = {"spec_version": SPEC_VERSION, "name": name if isinstance(name, str) else "", "notes": notes if isinstance(notes, str) else "", "root_seed": seed if isinstance(seed, int) and not isinstance(seed, bool) else 0,
             "nodes": [nodes[n] for n in sorted(nodes)], "edges": sorted(edges, key=lambda e: (e["from"], e["to"]))}
    if bad.items:
        return done(canon if nodes else None, sched, tiers)
    spec_hash = HASH_PREFIX + hash_spec(canon)
    sched = {**sched, "hash": sch.schedule_hash(sched["levels"], spec_hash)}
    return done(canon, sched, tiers, spec_hash)


def hash_spec(canon: Mapping) -> str:
    """SHA-256 hex of the canonical spec without ``name`` and ``notes`` (descriptions that change nothing that runs)."""
    body = {k: v for k, v in canon.items() if k not in ("name", "notes")}
    return canonical_hash(body, "experiment-dag")


def _node(n: Any, i: int, reg: Registry, bad: _Collector, nodes: dict, comps: dict) -> None:
    where = f"nodes[{i}]"
    if not isinstance(n, Mapping):
        bad.add("type", f"{where} must be an object", key=where)
        return
    nid = n.get("id")
    label = nid if isinstance(nid, str) and NAME.fullmatch(nid) else where
    for k in sorted(set(n) - set(NODE_KEYS)):
        bad.add("unknown_key", f"node {label}: {k!r} is not a key of a node; the keys are {list(NODE_KEYS)}", label, f"{where}.{k}")
    if not isinstance(nid, str) or not NAME.fullmatch(nid):
        bad.add("type" if "id" in n else "missing_key", f"{where}: id must be lower-case text of letters, digits and _ starting with a letter (at most 40 characters)", where, f"{where}.id")
        return
    if nid in nodes:
        bad.add("duplicate_id", f"node id {nid!r} is used more than once (nodes[{i}])", nid, f"{where}.id")
        return
    cid = n.get("component")
    comp = reg.get(cid)
    if comp is None:
        bad.add("unknown_component" if isinstance(cid, str) else "type", f"node {nid}: component {cid!r} is not in the node-type table; the components are {reg.ids()}", nid, f"{where}.component")
        return
    comps[nid] = comp
    if n.get("kind") != comp.kind:
        bad.add("kind_mismatch" if "kind" in n else "missing_key", f"node {nid}: kind must be {comp.kind!r} for component {comp.id} (got {n.get('kind')!r})", nid, f"{where}.kind")
    _gate(n.get("gate"), "gate" in n, comp, nid, where, bad)
    cfg_raw = n.get("config", {})
    if isinstance(cfg_raw, Mapping) and len(canonical_json(cfg_raw)) > MAX_NODE_CONFIG_CHARS:
        bad.add("size", f"node {nid}: config is larger than {MAX_NODE_CONFIG_CHARS} characters", nid, f"{where}.config")
        cfg_raw = {}
    cfg, errors = comp.check_config(cfg_raw, f"{nid}.config")
    bad.config_errors(errors, nid)
    if comp.gated and not errors:
        try:
            bp.research_mode({"research_mode": cfg["research_mode"]})              # the single enforcement point of the operator floor
        except ValueError as exc:
            bad.add("exploratory_unavailable", f"node {nid}: {exc}", nid, f"{nid}.config.research_mode")
    for side, declared, expected in (("inputs", n.get("inputs"), comp.inputs), ("outputs", n.get("outputs"), comp.outputs)):
        if declared is None:
            continue
        if not isinstance(declared, list) or len(declared) > MAX_PORTS:
            bad.add("type", f"node {nid}: {side} must be a list of at most {MAX_PORTS} ports", nid, f"{where}.{side}")
            continue
        got = []
        for p in declared:
            if not isinstance(p, Mapping) or set(p) - {"name", "type", "required"} or not isinstance(p.get("name"), str) or not isinstance(p.get("type"), str):
                bad.add("type", f"node {nid}: each of {side} must be an object with text name and type (and optionally required)", nid, f"{where}.{side}")
                got = None
                break
            got.append((p["name"], p["type"]))
        if got is not None and sorted(got) != sorted((p.name, p.type) for p in expected):
            bad.add("port_mismatch", f"node {nid}: declared {side} {sorted(got)} differ from those of component {comp.id}: {sorted((p.name, p.type) for p in expected)}", nid, f"{where}.{side}")
    nodes[nid] = {"id": nid, "kind": comp.kind, "component": comp.id, "config": cfg, "gate": comp.gate(), "inputs": _port_list(comp.inputs), "outputs": _port_list(comp.outputs)}


def _gate(g: Any, present: bool, comp, nid: str, where: str, bad: _Collector) -> None:
    key = f"{where}.gate"
    if not present:
        bad.add("missing_gate", f"node {nid}: declare the gate of component {comp.id}: {comp.gate()!r} (every node names a benchmark policy_id or a library reason)", nid, key)
        return
    if not isinstance(g, Mapping) or len(g) != 1 or next(iter(g)) not in ("policy_id", "library_reason"):
        bad.add("missing_gate", f"node {nid}: gate must be an object with exactly one of policy_id or library_reason", nid, key)
        return
    (k, v), = g.items()
    if k == "policy_id":
        if not comp.gated:
            bad.add("gate_mismatch", f"node {nid}: component {comp.id} is a library component; it has no benchmark policy to name", nid, key)
        elif v != comp.policy_id:
            bad.add("gate_mismatch", f"node {nid}: component {comp.id} is governed by policy {comp.policy_id!r}, not {v!r}", nid, key)
    else:
        if comp.gated:
            bad.add("gate_mismatch", f"node {nid}: component {comp.id} is governed by benchmark policy {comp.policy_id!r} and cannot be declared a library node", nid, key)
        elif v != comp.library_reason:
            bad.add("gate_mismatch", f"node {nid}: the library reason must be the one declared for {comp.id}: {comp.library_reason!r}", nid, key)


def _edge(e: Any, i: int, nodes: dict, comps: dict, bad: _Collector, edges: list, seen: set, producer: dict) -> None:
    where = f"edges[{i}]"
    if not isinstance(e, Mapping) or set(e) != set(EDGE_KEYS):
        bad.add("type", f"{where} must be an object with exactly the keys from and to", key=where)
        return
    ends = []
    for side in EDGE_KEYS:
        ref = e[side]
        m = REF.fullmatch(ref) if isinstance(ref, str) else None
        if not m:
            bad.add("type", f"{where}.{side} must be written node.port (got {ref!r})", key=f"{where}.{side}")
            return
        ends.append(m.groups())
    (un, up), (vn, vp) = ends
    for nid in (un, vn):
        if nid not in nodes:
            bad.add("dangling_edge", f"{where}: {e['from']} -> {e['to']} names the node {nid!r}, which is not in the spec", nid, where)
            return
    src, dst = comps[un].output(up), comps[vn].input(vp)
    if src is None:
        bad.add("dangling_edge", f"{where}: node {un} has no output port {up!r} (its outputs: {[p.name for p in comps[un].outputs]})", un, where)
        return
    if dst is None:
        bad.add("dangling_edge", f"{where}: node {vn} has no input port {vp!r} (its inputs: {[p.name for p in comps[vn].inputs]})", vn, where)
        return
    if (e["from"], e["to"]) in seen:
        bad.add("duplicate_edge", f"{where}: the edge {e['from']} -> {e['to']} is listed twice", vn, where)
        return
    seen.add((e["from"], e["to"]))
    if src.type != dst.type:
        bad.add("type_mismatch", f"{where}: {e['from']} produces {src.type} but {e['to']} expects {dst.type}; no implicit conversion exists (use an adapter component)", vn, where)
        return
    if (vn, vp) in producer:
        bad.add("multiple_producers", f"{where}: input {e['to']} already receives {producer[(vn, vp)]}; an input has exactly one producer", vn, where)
        return
    producer[(vn, vp)] = e["from"]
    edges.append({"from": e["from"], "to": e["to"]})
