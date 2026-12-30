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
import zlib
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
    seal: str | None = None

    @property
    def refused(self) -> bool:
        return self.final_verdict == "refused"

    def as_dict(self) -> dict:
        d = self.content_dict()
        if self.seal is not None:
            d["seal"] = self.seal
        return d

    def content_dict(self) -> dict:
        """The verdict WITHOUT its seal: the exact content the seal covers."""
        return {"node_id": self.node_id, "component": self.component, "role": self.role, "intrinsic_eligibility": self.intrinsic_eligibility, "requested_tier": self.requested_tier,
                "effective_runtime_policy": self.effective_runtime_policy, "environment_restrictions": self.environment_restrictions, "final_verdict": self.final_verdict,
                "reasons": list(self.reasons), "label": None if self.label is None else self.label.as_dict()}


# ------------------------------------------------------------------------------------------------------------------ verdict seals (P25.06.01)
class VerdictSealError(ValueError):
    """No durable integrity key exists (a formal verdict cannot be sealed) or a seal does not verify."""


def _verdict_bytes(v: NodeVerdict) -> bytes:
    import json
    return b"node-verdict/v1\n" + json.dumps(v.content_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


MIN_SEAL_KEY_BYTES = 32


def _trivial_key(k: bytes) -> bool:
    """Defence in depth: all-same-byte keys and keys that are a repeated unit of at most 8 bytes (``'z'*32``, ``b'abcd'*8``) are guessable whatever their length."""
    if len(set(k)) == 1:
        return True
    # basic entropy estimate (defence in depth, not a proof of strength): few distinct byte values, a constant step (bytes(range(1, 33))), or a key that deflate shrinks a lot is guessable
    if len(set(k)) < 8 or len({(b - a) % 256 for a, b in zip(k, k[1:])}) == 1 or len(zlib.compress(k, 9)) < 0.75 * len(k):
        return True
    for u in range(1, 9):
        if len(k) % u == 0 and k == k[:u] * (len(k) // u):
            return True
    return False


def _seal_key() -> bytes:
    """The durable integrity key, but only when it is at least 32 bytes: an empty, whitespace-only or one-byte operator key (``QUANT_LAB_INTEGRITY_KEY='   '`` or ``'00'``) would make every seal computable by
    anyone, so it is treated as NO durable key. (``ml.deep.integrity`` is not edited here; the S14.0.27 fixer owns the same defect there.)"""
    from ..ml.deep import integrity
    k = integrity.durable_key()
    if len(k) < MIN_SEAL_KEY_BYTES:
        raise integrity.KeyUnavailable(f"the integrity key is {len(k)} byte(s); a seal needs at least {MIN_SEAL_KEY_BYTES}")
    if _trivial_key(k):
        raise integrity.KeyUnavailable("the integrity key is a trivial pattern (one repeated byte or a short repeating unit): a byte floor is not entropy")
    return k


def seal_verdict(v: NodeVerdict) -> NodeVerdict:
    """The verdict with an HMAC-SHA-256 seal under the DURABLE lab integrity key (``ml.deep.integrity.durable_key``: the operator key or a persisted key file; never the guessable per-process fallback). Raises
    :class:`VerdictSealError` when no durable key exists: a formal verdict is then refused by the caller rather than left unsealed."""
    import dataclasses
    from ..ml.deep import integrity
    import hashlib
    import hmac
    try:
        sig = hmac.new(_seal_key(), _verdict_bytes(v), hashlib.sha256).hexdigest()
    except integrity.KeyUnavailable as exc:
        raise VerdictSealError(str(exc)) from None
    return dataclasses.replace(v, seal=sig)


def verify_verdict_seal(v: NodeVerdict) -> bool:
    """True when the verdict carries a seal that matches its content under the durable key. A rewritten field, a missing seal or no durable key is False (never an exception for a bad seal)."""
    import hmac
    from ..ml.deep import integrity
    if not isinstance(v.seal, str) or not v.seal:
        return False
    import hashlib
    try:
        return hmac.compare_digest(hmac.new(_seal_key(), _verdict_bytes(v), hashlib.sha256).hexdigest(), v.seal)
    except integrity.KeyUnavailable:
        return False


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
    """``(NodeVerdict, TaggedArtifact | None)``. The artifact is produced only when the verdict is not a refusal and ``payload_hash`` is given.

    FAIL CLOSED for policy-gated nodes: a node whose component declares a benchmark policy (or whose ``policy_id`` is given) never comes out ``run_formal`` here, because this entry cannot look a benchmark record
    up: it is refused with the instruction to use :func:`judge_benchmarked`, the one path that does (P25.06.01). Every ``run_formal`` verdict that leaves this module is SEALED (HMAC, durable key)."""
    return _judge(node_id, component_id, inputs, payload_hash, requested_tier, policy_id=policy_id, env=env, data_flags=data_flags, _record_verified=False)


def _judge(node_id: str, component_id: str, inputs, payload_hash: str | None, requested_tier: str | None, *, policy_id: str | None = None, env: EnvironmentRestrictions | None = None,
           data_flags=(), _record_verified: bool = False) -> tuple:
    env = env or EnvironmentRestrictions.from_environ()
    if policy_id is None:
        _c = REGISTRY.get(component_id)
        policy_id = None if _c is None else _c.policy_id                    # a gated component is gated whatever the caller passes
    inputs = list(inputs)
    role = inh.role_of(component_id)
    reasons: list = []
    if requested_tier is None and policy_id is not None and role == "claim_bearing_artifact":
        # a policy-gated trainer always obtains the formal verdict or the EXPLICIT exploratory status: no tier means exploratory (unvalidated, tainted, unsealed; the operator floor refuses it)
        requested_tier = inh.EXPLORATORY
        reasons.append("no tier was requested for a policy-gated node: the explicit exploratory status applies (unvalidated; a formal claim needs a verified benchmark record)")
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
    elif requested_tier is None and role == "claim_bearing_artifact" and not any(a.label.claim_bearing for a in inputs) and component_id not in inh.STORED_CLAIM_CEILING:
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
        if component_id in inh.STORED_CLAIM_CEILING:
            weak = inh._weakest([weak or inh.STORED_CLAIM_CEILING[component_id], inh.STORED_CLAIM_CEILING[component_id]])
            reasons.append(f"a stored model result is capped at {inh.STORED_CLAIM_CEILING[component_id]}: its verdict cannot exceed its label")
        final = {"formal": "run_formal", "exploratory": "run_exploratory", None: "run_unclaimed"}[weak]
        if final == "run_formal" and not env.formal_available:
            final, reasons = "refused", reasons + ["the environment lowers the benchmark gate: formal output (requested or inherited from a formal lineage) cannot be certified"]
        if final == "run_exploratory" and requested_tier != inh.EXPLORATORY:
            if not env.exploratory_available:
                final, reasons = "refused", reasons + ["the output would be exploratory but the operator floor removes the exploratory mode"]
    if final == "run_formal" and any((a.label.role == "claim_bearing_artifact" and not a.label.claim_bearing) or inh.UNTIERED_FLAG in a.label.data_flags for a in inputs):
        final, reasons = "refused", reasons + ["an input is the output of a claim-bearing node that ran with no tier (no benchmark status): a formal result cannot be built on it"]
    if final == "run_formal" and policy_id is not None and not _record_verified:
        final, reasons = "refused", reasons + [f"formal output of the policy-gated node needs a verified benchmark record of policy {policy_id}: use judge_benchmarked (judge() cannot look a record up)"]
    label = None
    art = None
    if final != "refused" and payload_hash is not None:
        try:
            art = inh.derive_output(node_id, component_id, inputs, payload_hash, requested_tier=requested_tier if role in inh.CLAIM_ROLES else None, data_flags=data_flags)
            label = art.label
        except inh.TaintError as exc:
            final, reasons, art = "refused", reasons + [str(exc)], None
    v = NodeVerdict(node_id, component_id, role, elig, req, pol, env.as_dict(), final, tuple(reasons), label)
    if final == "run_formal":
        try:
            v = seal_verdict(v)
        except VerdictSealError as exc:
            return NodeVerdict(node_id, component_id, role, elig, req, pol, env.as_dict(), "refused", (*reasons, f"a formal verdict must be sealed and cannot be: {exc}"), None), None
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
    named_model = (config or {}).get("model")
    if pid is not None and isinstance(named_model, str):
        _m = KIND_ALIASES.get(named_model, named_model)
        other = bp.policy_for(_m)
        if other is not None and other != pid and _m not in bp.get(pid).architectures:
            return refuse(f"the architecture {named_model!r} belongs to benchmark policy {other!r} but component {component_id!r} is gated by {pid!r}: a node is judged under the policy of the architecture it trains")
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
    v, art = _judge(node_id, component_id, inputs, payload_hash, requested_tier, policy_id=pid, env=env, data_flags=data_flags, _record_verified=bool(note) or pid is None)
    if note and not v.refused:
        import dataclasses
        v = dataclasses.replace(v, reasons=(*v.reasons, note), seal=None)
        if v.final_verdict == "run_formal":
            try:
                v = seal_verdict(v)
            except VerdictSealError as exc:
                return refuse(f"a formal verdict must be sealed and cannot be: {exc}")
    return v, art
