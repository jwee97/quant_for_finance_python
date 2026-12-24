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
from .registry import REGISTRY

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
        return cls(raw, "invalid", False, False, False)                                 # invalid: NOTHING is available (every tier refused), which is stricter than the floor; bp.operator_floor and gate.env_is_floor treat it as the floor too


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
    if not (requested_tier is None or (isinstance(requested_tier, str) and requested_tier in inh.CLAIM_TIERS)):
        return NodeVerdict(node_id, component_id, role, "ineligible", "invalid", {"allowed_tiers": [], "gate_mode": env.effective_mode, "operator_floor": env.operator_floor}, env.as_dict(), "refused",
                           (f"requested_tier must be None, 'formal' or 'exploratory', got {requested_tier!r}",)), None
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
        if final == "run_formal" and not env.formal_available:
            final, reasons = "refused", reasons + ["the environment lowers the benchmark gate: formal output (requested or inherited from a formal lineage) cannot be certified"]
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


# ------------------------------------------------------------------------------------------------------------------ benchmark-record lookup (P25.06.01)
# Names the ML experiment path (mllab.gate.neural_kinds) uses for architectures a registered policy lists under another name: they map to the EXISTING policy (no new policy family), so an ungated node naming them is refused
# exactly as one naming 'autoencoder', 'ppo', 'sac' or 'recurrent_ppo' is. Kept local: this layer must not import the ML lab (mllab.gate.neural_kinds is compared with this table by a test).
KIND_ALIASES = {"ae": "autoencoder", "rl_ppo": "ppo", "rl_recurrent_ppo": "recurrent_ppo", "rl_sac": "sac"}


def covered_policy_without_gate(component_id: str, config: Mapping | None = None, registry=None) -> str | None:
    """The benchmark policy id that COVERS the architecture this node trains or evaluates but which the node's component does not declare, else ``None``.

    A node is of a covered kind when its component is of kind ``forecaster`` (a trainer / predictor) or its ``model`` configuration names an architecture the registry covers
    (``benchmarks.policy.policy_for``). Such a node must be gated by that policy: a covered kind without a policy is refused (:func:`judge_benchmarked`)."""
    reg = registry or REGISTRY
    c = reg.get(component_id)
    if c is None:
        return None
    named = (config or {}).get("model")
    covering = bp.policy_for(KIND_ALIASES.get(named, named)) if isinstance(named, str) else None
    if c.gated:
        return None
    if covering is not None:
        return covering
    return None


def judge_benchmarked(node_id: str, component_id: str, inputs, payload_hash: str | None, requested_tier: str | None, *, benchmark_root=None, benchmark_identity: str | None = None,
                      config: Mapping | None = None, env: EnvironmentRestrictions | None = None, data_flags=(), registry=None) -> tuple:
    """:func:`judge` plus the look-up of the benchmark record the policy registry requires BEFORE the node runs (READ-ONLY use of ``benchmarks.policy``; nothing is written).

    * a node whose architecture is covered by the registry but whose component declares no policy is REFUSED;
    * a policy-gated node asking for ``formal`` needs a stored record bound to ``benchmark_identity`` (``policy.find_record``); none -> refused ("formal without record"); a record whose verdict is
      ``failed`` (a preserved negative result) -> refused as formal, the node may still run ``exploratory`` (labelled unvalidated);
    * ``runner_status == "not_implemented"`` refuses formal (inside :func:`judge`), and the operator floor refuses exploratory (inside :func:`judge`).
    The record's content hash is named in the verdict reasons."""
    env = env or EnvironmentRestrictions.from_environ()
    reg = registry or REGISTRY
    inputs = list(inputs)
    c = reg.get(component_id)
    pid = None if c is None else c.policy_id

    def refuse(msg: str) -> tuple:
        if c is None:
            return NodeVerdict(node_id, component_id, "unknown", "ineligible", requested_tier or "none", {"allowed_tiers": [], "gate_mode": env.effective_mode, "operator_floor": env.operator_floor},
                               env.as_dict(), "refused", (msg,), None), None
        v, _ = judge(node_id, component_id, inputs, None, requested_tier, policy_id=pid, env=env, data_flags=data_flags)
        return NodeVerdict(node_id, component_id, v.role, v.intrinsic_eligibility, v.requested_tier, v.effective_runtime_policy, v.environment_restrictions, "refused", (*v.reasons, msg), None), None

    if c is None:
        return refuse(f"component {component_id!r} is not in the registry")
    if not c.gated and c.kind == "forecaster":
        return refuse(f"component {component_id!r} is of kind 'forecaster' (a trainer / predictor) but declares no benchmark policy: a node of a covered kind without a policy is refused")
    missing = covered_policy_without_gate(component_id, config, reg)
    if missing is not None:
        return refuse(f"the architecture {(config or {}).get('model')!r} is covered by benchmark policy {missing!r} but component {component_id!r} declares no policy: a node of a covered kind without a policy is refused")
    note = ""
    if pid is not None and requested_tier == "formal":
        if benchmark_root is None or not isinstance(benchmark_identity, str) or not benchmark_identity:
            return refuse(f"formal run of policy {pid} needs a benchmark record: no record root / identity was given (formal without a record is refused)")
        rec = bp.find_record(benchmark_root, pid, benchmark_identity)
        if rec is None:
            return refuse(f"no benchmark record of policy {pid} for identity {benchmark_identity!r} (formal without a record is refused; run the benchmark ladder first)")
        if rec.get("verdict") != "passed":
            return refuse(f"the benchmark record of policy {pid} has verdict {rec.get('verdict')!r}: the candidate did not beat the best required baseline (a preserved negative result); only an exploratory (unvalidated) run is allowed")
        spec = (rec.get("identity") or {}).get("spec")
        if config is not None:
            if not isinstance(spec, Mapping):
                return refuse(f"the benchmark record of policy {pid} carries no spec: it cannot be bound to this node's configuration")
            if "model" in config and spec.get("model") != config["model"]:
                return refuse(f"the benchmark record of policy {pid} is for model {spec.get('model')!r}, not this node's {config['model']!r}: a record authorises only the configuration it was run for")
            for k, val in config.items():
                if k in spec and spec[k] != val:
                    return refuse(f"the benchmark record's spec disagrees with this node's configuration on {k!r}")
        note = f"benchmark record {(rec.get('identity') or {}).get('hash')} of policy {pid} v{bp.VERSION}: passed"
    v, art = judge(node_id, component_id, inputs, payload_hash, requested_tier, policy_id=pid, env=env, data_flags=data_flags)
    if note and not v.refused:
        v = NodeVerdict(v.node_id, v.component, v.role, v.intrinsic_eligibility, v.requested_tier, v.effective_runtime_policy, v.environment_restrictions, v.final_verdict, (*v.reasons, note), v.label)
    return v, art
