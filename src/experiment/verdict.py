"""Node verdicts with SEPARATE fields (owner directive Part B item 8; ADR-0010): what an artifact is intrinsically eligible for, what tier was requested, what the effective runtime policy is, what the environment
imposes, and the final decision. They are different facts and are never collapsed into one flag: a permissive earlier run does not authorise a run under a stricter environment, and an environment cannot make an
intrinsically exploratory artifact formal.

* ``intrinsic_eligibility``: from the artifact and its lineage alone: ``formal_eligible``, ``exploratory_only`` (an exploratory ancestor, a policy whose benchmark runner is not implemented, a baseline whose policy is
  pending) or ``not_applicable`` (a node that makes no claim).
* ``requested_tier``: ``formal`` / ``exploratory`` / ``none``.
* ``environment_restrictions``: the effective ``QUANT_BENCHMARK_GATE`` (raw value, effective mode, whether the operator set ``enforce`` explicitly = the operator floor, which tiers are available).
  Unset: default ``enforce`` (exploratory still opt-in-able). ``enforce`` set: the FLOOR, exploratory refused. ``flag``: the operator lowered the gate, so a FORMAL claim cannot be certified (refused) and
  an explicit exploratory run is allowed. Any other value is invalid and refuses every claim-bearing node (fail closed).
* ``effective_runtime_policy``: the tiers actually available after combining the environment with the artifact (``allowed_tiers``).
* ``final_verdict``: ``run_formal`` / ``run_exploratory`` / ``run_unclaimed`` (no claim) / ``refused``, with reasons.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

from ..benchmarks import policy as bp
from . import inheritance as inh

GATE_ENV = "QUANT_BENCHMARK_GATE"
ENV_MODES = ("flag", "enforce")


@dataclass(frozen=True)
class EnvironmentRestrictions:
    raw: str | None
    effective_mode: str            # enforce | flag | invalid
    operator_floor: bool
    exploratory_available: bool
    formal_available: bool

    def as_dict(self) -> dict:
        return {"setting": GATE_ENV, "raw": self.raw, "effective_mode": self.effective_mode, "operator_floor": self.operator_floor, "exploratory_available": self.exploratory_available,
                "formal_available": self.formal_available}

    @classmethod
    def from_environ(cls, environ: Mapping | None = None) -> EnvironmentRestrictions:
        env = os.environ if environ is None else environ
        raw = env.get(GATE_ENV)
        if raw is None:
            return cls(None, "enforce", False, True, True)
        if raw == "enforce":
            return cls(raw, "enforce", True, False, True)
        if raw == "flag":
            return cls(raw, "flag", False, True, False)
        return cls(raw, "invalid", False, False, False)


@dataclass(frozen=True)
class NodeVerdict:
    node_id: str
    component: str
    role: str
    intrinsic_eligibility: str
    requested_tier: str
    effective_runtime_policy: dict
    environment_restrictions: dict
    final_verdict: str
    reasons: tuple = ()
    label: inh.Label | None = None

    @property
    def refused(self) -> bool:
        return self.final_verdict == "refused"

    def as_dict(self) -> dict:
        return {"node_id": self.node_id, "component": self.component, "role": self.role, "intrinsic_eligibility": self.intrinsic_eligibility, "requested_tier": self.requested_tier,
                "effective_runtime_policy": self.effective_runtime_policy, "environment_restrictions": self.environment_restrictions, "final_verdict": self.final_verdict,
                "reasons": list(self.reasons), "label": None if self.label is None else self.label.as_dict()}


def effective_policy(intrinsic: str, env: EnvironmentRestrictions) -> dict:
    """The tiers available to a claim-bearing node: intrinsic eligibility intersected with the environment."""
    allowed = []
    if env.formal_available and intrinsic == "formal_eligible":
        allowed.append("formal")
    if env.exploratory_available:
        allowed.append("exploratory")
    return {"allowed_tiers": allowed, "gate_mode": env.effective_mode, "operator_floor": env.operator_floor}


def intrinsic_eligibility(component_id: str, inputs, requested_tier: str | None, *, policy_id: str | None = None) -> tuple:
    """``(eligibility, reasons)`` from lineage and the component alone (environment not consulted)."""
    role = inh.role_of(component_id)
    if role not in inh.CLAIM_ROLES:
        return "not_applicable", ()
    why = []
    for a in inputs:
        a.verify()
        if a.label.claim_bearing and a.label.tier == inh.EXPLORATORY:
            why.append(f"exploratory ancestor(s) {list(a.label.taint)}")
    if policy_id is not None and bp.get(policy_id).runner_status == "not_implemented":
        why.append(f"policy {policy_id} has no implemented benchmark runner")
    if role == "reference_baseline" and inh.baseline_ceiling(component_id):
        why.append("the baseline's benchmark-policy entry is pending (ADR-0009)")
    return ("exploratory_only", tuple(why)) if why else ("formal_eligible", ())


def judge(node_id: str, component_id: str, inputs, payload_hash: str | None, requested_tier: str | None, *, policy_id: str | None = None, env: EnvironmentRestrictions | None = None,
          data_flags=()) -> tuple:
    """``(NodeVerdict, TaggedArtifact | None)``. The artifact is produced only when the verdict is not a refusal and ``payload_hash`` is given."""
    env = env or EnvironmentRestrictions.from_environ()
    inputs = list(inputs)
    role = inh.role_of(component_id)
    reasons: list = []
    try:
        for i, a in enumerate(inputs):
            if type(a) is not inh.TaggedArtifact:
                raise inh.TaintError(f"input {i} of node {node_id} is not a labelled artifact: an unlabelled input is refused (fail closed)")
            a.verify()
        elig, why = intrinsic_eligibility(component_id, inputs, requested_tier, policy_id=policy_id)
    except inh.TaintError as exc:
        v = NodeVerdict(node_id, component_id, role, "ineligible", requested_tier or "none", {"allowed_tiers": [], "gate_mode": env.effective_mode, "operator_floor": env.operator_floor},
                        env.as_dict(), "refused", (str(exc),))
        return v, None
    reasons += list(why)
    pol = effective_policy(elig, env) if role in inh.CLAIM_ROLES else {"allowed_tiers": [], "gate_mode": env.effective_mode, "operator_floor": env.operator_floor}
    req = requested_tier or "none"
    if role not in inh.CLAIM_ROLES:
        final = "run_unclaimed"
        if any(a.label.claim_bearing for a in inputs):
            final = "run_formal" if all(a.label.tier == inh.FORMAL for a in inputs if a.label.claim_bearing) else "run_exploratory"
            reasons.append("pass-through: the restrictions of the claim-bearing inputs travel with the output")
            # the environment applies to a pass-through node exactly as to a claim-bearing one (it carries a claim-bearing lineage): the operator floor removes exploratory output, a lowered or invalid gate
            # cannot certify formal output
            if env.effective_mode == "invalid":
                final, reasons = "refused", reasons + [f"{GATE_ENV}={env.raw!r} is not one of {list(ENV_MODES)}: a node over claim-bearing inputs is refused (fail closed)"]
            elif final == "run_exploratory" and not env.exploratory_available:
                final, reasons = "refused", reasons + ["the operator floor (QUANT_BENCHMARK_GATE=enforce) removes the exploratory mode: a pass-through of an exploratory artifact is refused"]
            elif final == "run_formal" and not env.formal_available:
                final, reasons = "refused", reasons + ["the environment lowers the benchmark gate: a formal lineage cannot be passed through as certified"]
        if requested_tier is not None:
            final, reasons = "refused", ["a non-claim-bearing node cannot request a tier"]
    elif env.effective_mode == "invalid":
        final, reasons = "refused", reasons + [f"{GATE_ENV}={env.raw!r} is not one of {list(ENV_MODES)}: every claim-bearing run is refused (fail closed)"]
    elif requested_tier is None and role == "claim_bearing_artifact" and not any(a.label.claim_bearing for a in inputs):
        final = "run_unclaimed"
    elif req == "formal" and "formal" not in pol["allowed_tiers"]:
        final = "refused"
        reasons.append("the environment lowers the benchmark gate: a formal claim cannot be certified" if elig == "formal_eligible" and not env.formal_available else "the artifact is intrinsically exploratory-only: a formal run is refused")
    elif req == "exploratory" and "exploratory" not in pol["allowed_tiers"]:
        final = "refused"
        reasons.append("the operator floor (QUANT_BENCHMARK_GATE=enforce) removes the exploratory mode")
    else:
        weak = inh._weakest([t for t in (requested_tier, *(a.label.tier for a in inputs if a.label.claim_bearing)) if t])
        if role == "reference_baseline" and inh.baseline_ceiling(component_id):
            weak = inh.EXPLORATORY
        final = {"formal": "run_formal", "exploratory": "run_exploratory", None: "run_unclaimed"}[weak]
        if final == "run_exploratory" and requested_tier != inh.EXPLORATORY:
            if not env.exploratory_available:
                final, reasons = "refused", reasons + ["the output would be exploratory but the operator floor removes the exploratory mode"]
    label = None
    art = None
    if final != "refused" and payload_hash is not None:
        try:
            art = inh.derive_output(node_id, component_id, inputs, payload_hash, requested_tier=requested_tier if role in inh.CLAIM_ROLES else None, data_flags=data_flags)
            label = art.label
        except inh.TaintError as exc:
            final, reasons, art = "refused", reasons + [str(exc)], None
    v = NodeVerdict(node_id, component_id, role, elig, req, pol, env.as_dict(), final, tuple(reasons), label)
    return v, art
