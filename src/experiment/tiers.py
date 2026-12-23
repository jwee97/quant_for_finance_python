"""Output tier of every node of a DAG: weakest-tier inheritance (PHASE_II_ARCHITECTURE.md section 3.3; P25.06.02 later builds the run-time taint on this).

Tier order: ``formal`` > ``exploratory`` > ``library``. Which nodes carry a tier:

* a **policy-gated** node (a forecaster covered by a benchmark policy) makes a CLAIM. Its own tier is the one its ``research_mode`` asks for (``formal`` or ``exploratory``); its inputs are data, which is
  unclaimed and does not weaken it. Its output tier is the weakest of its own tier and of the claim-bearing tiers of its inputs;
* a **library** node (a declared pure routine) has no tier of its own: it makes no claim. A library SOURCE (no claim-bearing input) is *unclaimed* and neutral. A library node downstream of claims passes the
  weakest claim-bearing tier of its inputs through (a portfolio built on an exploratory forecast is exploratory; one built on formal forecasts only is formal-lineage);
* ``validation_status``: exploratory output is ``unvalidated``; formal output is ``pending_formal_gate`` (the benchmark record is looked up immediately before the run: P25.06.01); unclaimed is
  ``library_no_certificate``.

Refusals decided at plan time with the registry's own rules (nothing is re-implemented): a formal node whose policy has ``runner_status == "not_implemented"`` (``benchmarks.policy.gate_inline``); a formal node
that consumes an exploratory claim ("a formal node cannot consume an exploratory output without a recorded formal re-run of the upstream node"); exploratory mode under the operator floor
(``benchmarks.policy.research_mode``). There is no manual override.

Interpretation to confirm with the owner (recorded in PHASE_II_OPEN_ITEMS follow-up): the architecture sentence "a node's output carries the weakest tier of its inputs" is applied to claim-bearing inputs only;
read literally, every library data source would make every downstream node ``library`` and no output could ever be promotable.
"""

from __future__ import annotations

from ..benchmarks import policy as bp

RANK = {"library": 0, "exploratory": 1, "formal": 2}
NAMES = {v: k for k, v in RANK.items()}
STATUS = {"library": "library_no_certificate", "exploratory": bp.UNVALIDATED, "formal": "pending_formal_gate"}


def weakest(tiers) -> str | None:
    """The weakest of the tiers given (library < exploratory < formal), or ``None`` for an empty collection."""
    ts = list(tiers)
    return min(ts, key=RANK.__getitem__) if ts else None


def plan(order: list, parents: dict, gates: dict, modes: dict) -> tuple[dict, list]:
    """``order``: node ids parents-first; ``parents``: id -> list of parent ids; ``gates``: id -> policy id or ``None`` (library); ``modes``: id -> ``formal`` / ``exploratory`` for gated nodes.

    Returns ``({id: record}, [(code, node, message)])``. A record has ``tier``, ``claim_bearing``, ``validation_status``, ``policy_id``, ``inherited_from`` (the claim-bearing parents), ``promotion_eligible``
    (formal-lineage only: the promotion gates still apply on top) and ``reason`` text.
    """
    out: dict = {}
    problems: list = []
    for n in order:
        claims = {p: out[p]["tier"] for p in parents.get(n, ()) if out[p]["claim_bearing"]}
        inherited = weakest(claims.values())
        pid = gates.get(n)
        if pid is not None:
            mode = modes.get(n, "formal")
            pol = bp.get(pid)
            if mode == "formal" and pol.runner_status == "not_implemented":
                problems.append(("formal_not_implemented", n, f"node {n}: policy {pid} is defined but its benchmark runner is NOT implemented, so a formal run cannot be benchmarked; this architecture is exploratory-only "
                                                               f"(set research_mode to 'exploratory' for an explicitly UNVALIDATED run)"))
            if mode == "formal" and inherited == "exploratory":
                bad = sorted(p for p, t in claims.items() if t == "exploratory")
                problems.append(("taint_conflict", n, f"node {n} is formal but consumes the exploratory output of {', '.join(bad)}: a formal node cannot consume an exploratory output without a recorded formal re-run of the upstream node"))
            tier = weakest([mode, *( [inherited] if inherited else [] )])
            reason = f"policy {pid}, requested mode {mode}" + (f"; weakest inherited tier {inherited}" if inherited else "")
            out[n] = {"tier": tier, "claim_bearing": True, "policy_id": pid, "research_mode": mode, "inherited_from": sorted(claims), "reason": reason}
        else:
            if inherited is None:
                out[n] = {"tier": "library", "claim_bearing": False, "policy_id": None, "research_mode": None, "inherited_from": [], "reason": "library node with no claim-bearing input: unclaimed, tier 1"}
            else:
                out[n] = {"tier": inherited, "claim_bearing": True, "policy_id": None, "research_mode": None, "inherited_from": sorted(claims), "reason": f"library node: inherits the weakest claim-bearing input tier ({inherited})"}
        out[n]["validation_status"] = STATUS[out[n]["tier"]]
        out[n]["promotion_eligible"] = out[n]["tier"] == "formal"                  # necessary, not sufficient: promotion also needs a passed record, a promotable source and no unvalidated label
    return out, problems
