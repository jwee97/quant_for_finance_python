"""Verdict walk of an experiment DAG (P25.06.01): the path that judges every node of a validated spec in dependency order and the ONLY one this layer offers for producing verdicts of a whole run.

Nothing here runs a component (there is no component executor yet); it decides, node by node, what each node is allowed to run as and returns the verdicts and labelled artifacts the run manifest needs. A
policy-gated or covered node always goes through :func:`src.experiment.verdict.judge_benchmarked` (benchmark-record look-up, configuration binding, sealed formal verdict); the plain ``judge`` is used
only for nodes that declare no benchmark policy and are not of a covered kind, and it fails closed for gated ones. A future executor must obtain its per-node permission from here.
"""

from __future__ import annotations

from collections.abc import Mapping

from . import schedule
from .registry import REGISTRY
from .verdict import EnvironmentRestrictions, judge, judge_benchmarked


def judge_spec(canon_spec: Mapping, *, payload_hashes: Mapping, requested_tiers: Mapping | None = None, benchmark_root=None, benchmark_identities: Mapping | None = None,
               env: EnvironmentRestrictions | None = None, data_flags: Mapping | None = None, registry=None) -> tuple:
    """``(verdicts, artifacts)`` keyed by node id, for a canonical spec (``validate_spec(...).spec``).

    ``payload_hashes[node]`` is the hash of the output the node would produce (required for every node: a downstream node needs its parents' labelled artifacts). ``requested_tiers[node]`` is ``formal`` /
    ``exploratory`` / None (default: the node's ``research_mode`` configuration for claim-bearing nodes, else None). ``benchmark_identities[node]`` names the stored benchmark record of a gated node.
    A refused node yields no artifact and its descendants are judged without that input (so a claim-bearing descendant of a refused parent is refused for the missing lineage, never run)."""
    reg = registry or REGISTRY
    env = env or EnvironmentRestrictions.from_environ()
    nodes = {n["id"]: n for n in canon_spec["nodes"]}
    edges = [(e["from"].split(".")[0], e["to"].split(".")[0]) for e in canon_spec.get("edges", [])]
    parents: dict = {n: [] for n in nodes}
    for u, v in edges:
        parents[v].append(u)
    requested_tiers, benchmark_identities, data_flags = dict(requested_tiers or {}), dict(benchmark_identities or {}), dict(data_flags or {})
    verdicts: dict = {}
    arts: dict = {}
    for level in schedule.levels(nodes, edges):
        for nid in level:
            n = nodes[nid]
            if nid not in payload_hashes:
                raise KeyError(f"payload_hashes has no entry for node {nid!r}")
            cfg = n.get("config") or {}
            tier = requested_tiers.get(nid, cfg.get("research_mode") if reg.get(n["component"]) is not None and reg.get(n["component"]).gated else None)
            inputs = [arts[p] for p in sorted(parents[nid]) if arts.get(p) is not None]
            bad = [p for p in sorted(parents[nid]) if verdicts[p].refused]
            if bad:
                from .verdict import NodeVerdict
                from . import inheritance as inh
                verdicts[nid], arts[nid] = NodeVerdict(nid, n["component"], inh.role_of(n["component"]), "ineligible", "none", {"allowed_tiers": [], "gate_mode": env.effective_mode, "operator_floor": env.operator_floor},
                                                       env.as_dict(), "refused", (f"input node(s) {bad} were refused: a node over a refused input is never run",)), None
                continue
            v, a = judge_benchmarked(nid, n["component"], inputs, payload_hashes[nid], tier, benchmark_root=benchmark_root, benchmark_identity=benchmark_identities.get(nid), config=cfg, env=env,
                                     data_flags=tuple(data_flags.get(nid, ())), registry=reg)
            verdicts[nid], arts[nid] = v, a
    return verdicts, arts
