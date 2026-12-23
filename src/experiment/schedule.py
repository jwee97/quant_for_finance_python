"""Deterministic scheduling of an experiment DAG: cycle detection with the cycle named, and the Kahn levels (P25.01.02).

The input is a plain graph (node ids and ``(parent, child)`` pairs), so the algorithms are testable on their own against ``networkx``. Kahn, "Topological sorting of large networks", Communications of the ACM
5(11):558-562 (1962) (UNVERIFIED REFERENCE: not re-read for this work); the level form below is the standard generation decomposition, compared in the tests with ``networkx.topological_generations``.

* **Level of a node** = length of the longest path from any source to it. Level 0 is every node without a parent; level k is every node whose parents all lie in levels below k and at least one in level k-1.
  The nodes of a level are pairwise unrelated (no path between them), so a level is a set of nodes that may run in parallel; the levels are Kahn's rounds (remove all sources, repeat).
* **Determinism.** Inside a level nodes are sorted by id; the result depends only on the SET of nodes and edges, never on insertion order, dict order, hash randomisation or worker count.
* **Cycles.** If some nodes are never freed, every one of them has a parent among the remaining nodes; following parent links from the smallest remaining id must repeat a node, and the repeated stretch is a
  directed cycle. It is returned rotated to start at its smallest id so the same graph always names the same cycle. A self-loop is a cycle of length one.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .config import canonical_hash


class CycleError(ValueError):
    def __init__(self, cycle: list):
        self.cycle = list(cycle)
        super().__init__("the graph has a cycle: " + " -> ".join([*cycle, cycle[0]]))


def _adjacency(nodes: Iterable[str], edges: Iterable[tuple]) -> tuple[list, dict, dict]:
    ids = sorted(set(nodes))
    known = set(ids)
    parents: dict = defaultdict(set)
    children: dict = defaultdict(set)
    for u, v in edges:
        if u not in known or v not in known:
            raise KeyError(f"edge {u!r} -> {v!r} names a node that is not in the graph")
        parents[v].add(u)
        children[u].add(v)
    return ids, parents, children


def levels(nodes: Iterable[str], edges: Iterable[tuple]) -> list:
    """The Kahn levels, each sorted by id. Raises :class:`CycleError` (naming the cycle) when the graph is not acyclic, ``KeyError`` for an edge to an unknown node."""
    ids, parents, children = _adjacency(nodes, edges)
    indeg = {n: len(parents[n]) for n in ids}
    current = [n for n in ids if indeg[n] == 0]
    out: list = []
    seen = 0
    while current:
        out.append(sorted(current))
        seen += len(current)
        nxt = []
        for n in current:
            for c in children[n]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    nxt.append(c)
        current = nxt
    if seen != len(ids):
        raise CycleError(_cycle_among([n for n in ids if indeg[n] > 0], parents))
    return out


def _cycle_among(remaining: list, parents: dict) -> list:
    rem = set(remaining)
    node = min(rem)
    trail: list = []
    index: dict = {}
    while node not in index:                                  # every remaining node has a parent in `remaining` (its in-degree never reached zero)
        index[node] = len(trail)
        trail.append(node)
        node = min(p for p in parents[node] if p in rem)
    cyc = trail[index[node]:][::-1]                           # parent links walk backwards along the edges; reverse to read along them
    k = cyc.index(min(cyc))
    return cyc[k:] + cyc[:k]


def find_cycle(nodes: Iterable[str], edges: Iterable[tuple]) -> list | None:
    """A directed cycle as a list of node ids (rotated to start at its smallest id), or ``None`` for an acyclic graph."""
    try:
        levels(nodes, edges)
    except CycleError as exc:
        return exc.cycle
    return None


def order(lv: list) -> list:
    """The flat topological order: level by level, ids sorted inside a level."""
    return [n for level in lv for n in level]


def schedule_hash(lv: list, spec_hash: str = "") -> str:
    """Hash of the schedule (recorded in the manifest); it covers the spec hash so a schedule is tied to the spec it was derived from."""
    return canonical_hash({"spec_hash": spec_hash, "levels": lv}, "experiment-schedule")
