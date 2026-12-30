"""Weakest-tier inheritance for CLAIM-BEARING inputs only, with runtime labels that cannot be laundered (owner directive Part B item 9; ADR-0010; PHASE_II P25.06.02 support).

Component roles (every registered component has exactly one; a component without a role fails a test):

* ``raw_data_source``: reads stored data (NOT a stored model result: ``data.ml_experiment_report`` is claim-bearing with an exploratory ceiling, see STORED_CLAIM_CEILING). Its output is UNCLAIMED. It never downgrades anything downstream; its data provenance flags travel separately.
* ``neutral_library_utility``: a converter or helper (an adapter). Neutral: it makes no claim and adds no restriction, but it PASSES THROUGH the restrictions of any claim-bearing input.
* ``mathematical_operator``: a deterministic transformation or statistic (features, a tail statistic). Same treatment as a neutral utility.
* ``claim_bearing_artifact``: a trained model, a prediction, a signal, statistical evidence, a portfolio recommendation, a promotion decision. Its tier is the WEAKEST of its own requested tier (for a policy-gated forecaster) and of the tiers of its claim-bearing inputs.
* ``reference_baseline``: a baseline forecaster (naive, historical mean, persistence, random walk, seasonal naive, ridge). It produces scores, so it is claim-bearing, with its own role. While its task-specific benchmark policy entry is pending (ADR-0009) its output is capped at ``exploratory``.

Tier order: ``unclaimed`` < ``exploratory`` < ``formal`` is NOT a ranking of quality; ``unclaimed`` means "no claim-bearing ancestor" and never weakens. Among claim-bearing tiers exploratory < formal, and the weakest wins.

NO LAUNDERING. A runtime label (:class:`Label`) is attached to an artifact by :func:`derive_output` and by nothing else: a node cannot state its own output tier. The label is bound to the payload hash by a seal
(tamper EVIDENCE for accidental or naive edits: an in-process attacker who recomputes the seal defeats it; the control is that the executor derives labels, and these tests pin every bypass listed below). A reader of a
serialised artifact refuses one without a label (fail closed). Bypasses covered by tests: relabelling by a neutral node, re-wrapping a payload, copying, JSON round trip, dropping the tier field, stripping the taint,
caching, mixed inputs, and a transitive chain through neutral nodes.

Provenance and eligibility of DATA are tracked separately from the tier (``data_flags``: ``synthetic``, ``estimated_availability``, ``legacy_latency``, ``revised_data`` ...): a synthetic raw source does not make a result
exploratory, and an exploratory result does not make its data synthetic.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Iterable, Mapping

from ..benchmarks import policy as bp
from .registry import REGISTRY, Registry

ROLES = ("neutral_library_utility", "raw_data_source", "mathematical_operator", "claim_bearing_artifact", "reference_baseline")
CLAIM_ROLES = ("claim_bearing_artifact", "reference_baseline")
PASS_THROUGH_ROLES = ("neutral_library_utility", "mathematical_operator")
UNCLAIMED, EXPLORATORY, FORMAL = "unclaimed", "exploratory", "formal"
UNTIERED_FLAG = "untiered_lineage"   # data flag: a claim-bearing ancestor ran with no tier; travels through every node (neutral and mathematical ones included) and bars a formal descendant
CLAIM_TIERS = (EXPLORATORY, FORMAL)
RANK = {EXPLORATORY: 1, FORMAL: 2}
LABEL_VERSION = 1

# explicit classification of every registered component; ``check_roles`` fails for a component that is missing here
ROLE_TABLE: dict = {
    "data.snapshot": "raw_data_source", "data.ml_experiment_report": "claim_bearing_artifact",
    "features.build": "mathematical_operator", "risk.historical": "mathematical_operator",
    "adapter.artifact_from_report": "neutral_library_utility", "adapter.manifest_from_experiment": "neutral_library_utility",
    "forecast.ml_neural": "claim_bearing_artifact", "forecast.factor_mlp": "claim_bearing_artifact", "forecast.tsfm": "claim_bearing_artifact", "forecast.distribution_neural": "claim_bearing_artifact",
    "forecast.graph": "claim_bearing_artifact",
    "forecast.network_gnn": "claim_bearing_artifact", "hedging.deep": "claim_bearing_artifact", "model.neural_sde": "claim_bearing_artifact", "model.pinn": "claim_bearing_artifact",
    "control.rl_deep": "claim_bearing_artifact", "scenario.generative": "claim_bearing_artifact", "portfolio.construct": "claim_bearing_artifact", "execution.simulate": "claim_bearing_artifact",
    "baseline.naive": "reference_baseline", "baseline.historical_mean": "reference_baseline", "baseline.persistence": "reference_baseline", "baseline.random_walk": "reference_baseline",
    "baseline.seasonal_naive": "reference_baseline", "baseline.ridge": "reference_baseline",
}
# proposed policy ids for the baselines (ADR-0009); the cap lifts only when every id is present in the policy registry
BASELINE_POLICY_IDS = {f"baseline.{b}": f"baseline.{b}" for b in ("naive", "historical_mean", "persistence", "random_walk", "seasonal_naive", "ridge")}


# A STORED model result enters the DAG as a claim-bearing artifact (S14.0.27 amended, L3), not as raw data: the stored ML experiment may hold a neural network that was trained opted down (unvalidated) or under a ladder RECORD only, and
# its recorded validation label (ExperimentManager / ML registry) is not carried into the DAG by a data read. Until a node can verify a recorded promotion-eligible benchmark label its tier is CAPPED at ``exploratory`` (a legacy or
# unlabelled report is exploratory / unknown, never formal); a formal consumer needs a formal re-run of the experiment inside the DAG.
STORED_CLAIM_CEILING = {"data.ml_experiment_report": "exploratory"}


class TaintError(ValueError):
    """A label, seal or tier rule was violated (an unlabelled input, a forged or stale seal, a formal node fed by an exploratory artifact)."""


def role_of(component_id: str) -> str:
    try:
        return ROLE_TABLE[component_id]
    except KeyError:
        raise TaintError(f"component {component_id!r} has no declared role: classify it in experiment.inheritance.ROLE_TABLE") from None


def check_roles(registry: Registry | None = None) -> list:
    """Problems of the role table against the registry: an unclassified component, a stale entry, an unknown role, a policy-gated component that is not claim-bearing."""
    reg = registry or REGISTRY
    out = []
    ids = set(reg.ids())
    for cid in sorted(ids - set(ROLE_TABLE)):
        out.append(f"component {cid} has no role")
    for cid in sorted(set(ROLE_TABLE) - ids):
        out.append(f"role table names unknown component {cid}")
    for cid, r in ROLE_TABLE.items():
        if r not in ROLES:
            out.append(f"{cid}: unknown role {r!r}")
    for c in reg:
        if c.gated and ROLE_TABLE.get(c.id) not in CLAIM_ROLES:
            out.append(f"{c.id}: a policy-gated component is claim-bearing")
        if c.kind == "forecaster" and c.id in ROLE_TABLE and ROLE_TABLE[c.id] not in CLAIM_ROLES:
            out.append(f"{c.id}: a component of kind 'forecaster' (a trainer / predictor) produces model-derived claims and cannot be declared {ROLE_TABLE.get(c.id)!r}")
        if c.kind == "baseline" and ROLE_TABLE.get(c.id) != "reference_baseline":
            out.append(f"{c.id}: a component of kind 'baseline' has the reference_baseline role")
        if ROLE_TABLE.get(c.id) == "reference_baseline" and c.gated:
            out.append(f"{c.id}: a baseline is not itself gated by a candidate policy")
    return out


def baseline_ceiling(component_id: str) -> str | None:
    """``exploratory`` while the baseline's policy entry is absent from the benchmark-policy registry, else ``None`` (no cap)."""
    pid = BASELINE_POLICY_IDS.get(component_id)
    return None if pid is not None and pid in bp.POLICIES else EXPLORATORY


# ------------------------------------------------------------------------------------------------------------------ labels
def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


@dataclass(frozen=True)
class Label:
    tier: str                      # unclaimed | exploratory | formal
    claim_bearing: bool
    taint: tuple = ()              # node ids where an exploratory restriction ORIGINATED (sorted)
    data_flags: tuple = ()         # data provenance / eligibility, separate from tier (sorted)
    role: str = ""

    def __post_init__(self):
        if self.tier not in (UNCLAIMED, *CLAIM_TIERS):
            raise TaintError(f"unknown tier {self.tier!r}")
        if self.claim_bearing != (self.tier != UNCLAIMED):
            raise TaintError("claim_bearing and tier disagree")
        if self.tier != EXPLORATORY and self.taint:
            raise TaintError("only an exploratory label carries a taint")
        if self.tier == EXPLORATORY and not self.taint:
            raise TaintError("an exploratory label names where the restriction originated")
        object.__setattr__(self, "taint", tuple(sorted(set(self.taint))))
        object.__setattr__(self, "data_flags", tuple(sorted(set(self.data_flags))))

    def as_dict(self) -> dict:
        return {"version": LABEL_VERSION, "tier": self.tier, "claim_bearing": self.claim_bearing, "taint": list(self.taint), "data_flags": list(self.data_flags), "role": self.role}

    @classmethod
    def from_mapping(cls, m) -> Label:
        if not isinstance(m, Mapping):
            raise TaintError("a label is a mapping")
        need = {"version", "tier", "claim_bearing", "taint", "data_flags", "role"}
        if set(m) != need:
            raise TaintError(f"a label has exactly the keys {sorted(need)} (a dropped or extra field is refused)")
        if m["version"] != LABEL_VERSION:
            raise TaintError("unknown label version")
        return cls(m["tier"], m["claim_bearing"], tuple(m["taint"]), tuple(m["data_flags"]), m["role"])


def _seal(payload_hash: str, node_id: str, label: Label) -> str:
    return hashlib.sha256(("artifact-label/v1\n" + _canon({"payload": payload_hash, "node": node_id, "label": label.as_dict()})).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class TaggedArtifact:
    """A produced artifact's identity (payload hash), the node that produced it, its label and the seal binding the three. Create with :func:`derive_output` only."""
    payload_hash: str
    node_id: str
    label: Label
    seal: str

    def verify(self) -> TaggedArtifact:
        if not isinstance(self.label, Label) or _seal(self.payload_hash, self.node_id, self.label) != self.seal:
            raise TaintError(f"artifact of node {self.node_id!r}: the label does not match its seal (edited, re-wrapped or relabelled)")
        return self

    def to_json(self) -> str:
        return _canon({"payload_hash": self.payload_hash, "node_id": self.node_id, "label": self.label.as_dict(), "seal": self.seal})

    @classmethod
    def from_json(cls, text: str) -> TaggedArtifact:
        """Read a serialised artifact. A missing or malformed label, or a seal that does not match, is refused (never read as 'unclaimed')."""
        try:
            m = json.loads(text)
        except ValueError:
            raise TaintError("artifact text is not JSON") from None
        if not isinstance(m, dict) or set(m) != {"payload_hash", "node_id", "label", "seal"}:
            raise TaintError("a serialised artifact has payload_hash, node_id, label and seal: a dropped tier field is refused")
        return cls(m["payload_hash"], m["node_id"], Label.from_mapping(m["label"]), m["seal"]).verify()


def _weakest(tiers: Iterable[str]) -> str | None:
    ts = list(tiers)
    return min(ts, key=RANK.__getitem__) if ts else None


def derive_output(node_id: str, component_id: str, inputs: Iterable, payload_hash: str, *, requested_tier: str | None = None, data_flags: Iterable = ()) -> TaggedArtifact:
    """The ONLY way to label an output. ``inputs`` are :class:`TaggedArtifact` objects (verified here). ``requested_tier`` (``formal`` / ``exploratory``) is read only for a claim-bearing node: a neutral node,
    an operator or a raw source cannot pass one. Returns a sealed artifact; raises :class:`TaintError` for an unlabelled or forged input, or a formal request over an exploratory claim-bearing input."""
    role = role_of(component_id)
    if not isinstance(node_id, str) or not node_id or not isinstance(payload_hash, str) or not payload_hash:
        raise TaintError("node_id and payload_hash are non-empty text")
    ins = []
    for i, a in enumerate(inputs):
        if type(a) is not TaggedArtifact:
            raise TaintError(f"input {i} of node {node_id} is not a labelled artifact: an unlabelled input is refused (fail closed)")
        ins.append(a.verify())
    flags = set(data_flags)
    for a in ins:
        flags |= set(a.label.data_flags)
    if any(a.label.role == "claim_bearing_artifact" and not a.label.claim_bearing for a in ins):
        flags.add(UNTIERED_FLAG)       # legacy unclaimed claim-bearing lineage
    claims = [a.label for a in ins if a.label.claim_bearing]
    inherited = _weakest(c.tier for c in claims)
    taint = {t for c in claims for t in c.taint}
    if role == "raw_data_source":
        if ins:
            raise TaintError(f"node {node_id}: a raw data source has no artifact inputs")
        if requested_tier is not None:
            raise TaintError(f"node {node_id}: a raw data source claims nothing and cannot request a tier")
        label = Label(UNCLAIMED, False, (), tuple(flags), role)
    elif role in PASS_THROUGH_ROLES:
        if requested_tier is not None:
            raise TaintError(f"node {node_id}: a {role} cannot state its own output tier (it passes the restrictions of its claim-bearing inputs through)")
        label = Label(inherited or UNCLAIMED, inherited is not None, tuple(taint) if inherited == EXPLORATORY else (), tuple(flags), role)
    else:
        if requested_tier not in (None, *CLAIM_TIERS):
            raise TaintError(f"node {node_id}: requested tier must be 'formal' or 'exploratory'")
        own = requested_tier
        if role == "reference_baseline":
            cands = [x for x in (own, baseline_ceiling(component_id)) if x]
            own = _weakest(cands) if cands else None
        elif component_id in STORED_CLAIM_CEILING:
            own = _weakest([x for x in (own, STORED_CLAIM_CEILING[component_id]) if x])
        if own == FORMAL and inherited == EXPLORATORY:
            raise TaintError(f"node {node_id} is formal but consumes exploratory output of {sorted(taint)}: a formal node cannot consume an exploratory output without a recorded formal re-run of the upstream node")
        tier = _weakest([t for t in (own, inherited) if t is not None])
        if tier is None:
            label = Label(UNCLAIMED, False, (), tuple(flags | {UNTIERED_FLAG}), role)
        else:
            t = set(taint)
            if own == EXPLORATORY:
                t.add(node_id)
            label = Label(tier, True, tuple(t) if tier == EXPLORATORY else (), tuple(flags), role)
    return TaggedArtifact(payload_hash, node_id, label, _seal(payload_hash, node_id, label))


def plan_roles(order: list, parents: Mapping, component_of: Mapping, requested: Mapping, *, data_flags: Mapping | None = None) -> dict:
    """The static (plan-time) version of :func:`derive_output` over a DAG given parents-first: ``{node: {tier, claim_bearing, role, taint, data_flags, inherited_from, refusal}}``. A formal request over an exploratory
    claim-bearing input is recorded as ``refusal`` (the same rule the runtime applies) and the node's tier is the weakest. Used by the verdict builder and the manifest."""
    out: dict = {}
    for n in order:
        role = role_of(component_of[n])
        claims = {p: out[p] for p in parents.get(n, ()) if out[p]["claim_bearing"]}
        inherited = _weakest(v["tier"] for v in claims.values())
        taint = sorted({t for v in claims.values() for t in v["taint"]})
        flags = set((data_flags or {}).get(n, ())) | {f for p in parents.get(n, ()) for f in out[p]["data_flags"]}
        req = requested.get(n)
        refusal = None
        own_exploratory = False
        if role == "raw_data_source":
            tier, claim = UNCLAIMED, False
        elif role in PASS_THROUGH_ROLES:
            tier, claim = (inherited or UNCLAIMED), inherited is not None
        else:
            own = req
            _c = REGISTRY.get(component_of[n])
            if own is None and role == "claim_bearing_artifact" and _c is not None and _c.policy_id is not None:
                own = EXPLORATORY          # a policy-gated node with no tier is exploratory (as judge() applies at run time)
            if role == "reference_baseline":
                cands = [x for x in (own, baseline_ceiling(component_of[n])) if x]
                own = _weakest(cands) if cands else None
            elif component_of[n] in STORED_CLAIM_CEILING:
                own = _weakest([x for x in (own, STORED_CLAIM_CEILING[component_of[n]]) if x])
            if own == FORMAL and inherited == EXPLORATORY:
                refusal = f"formal node consumes exploratory output of {taint}"
            tier = _weakest([t for t in (own, inherited) if t])
            claim = tier is not None
            tier = tier or UNCLAIMED
            own_exploratory = own == EXPLORATORY
        t = set(taint) if tier == EXPLORATORY else set()
        if tier == EXPLORATORY and role in CLAIM_ROLES and own_exploratory:
            t.add(n)
        out[n] = {"tier": tier, "claim_bearing": claim, "role": role, "taint": sorted(t), "data_flags": sorted(flags), "inherited_from": sorted(claims), "refusal": refusal}
    return out


def clone(a: TaggedArtifact) -> TaggedArtifact:
    """A deep copy; the label and seal are preserved (copying never cleans an artifact)."""
    return copy.deepcopy(a)
