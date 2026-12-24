"""The run manifest (P25.02.03 support, ADR-0009/0010): the five identities, the presentation metadata (name, notes), the environment restrictions and, per node, the SEPARATE verdict fields (intrinsic
eligibility, requested tier, effective runtime policy, environment restrictions, final verdict). Pure function of its inputs: no clock, no file access; ``manifest_id`` is the identity of the whole content."""

from __future__ import annotations

from collections.abc import Mapping

from ..benchmarks import policy as bp
from . import identity_v2 as iv
from . import inheritance as inh
from .verdict import EnvironmentRestrictions, NodeVerdict

MANIFEST_VERSION = 1


def build_manifest(canon_spec: Mapping, verdicts: Mapping, *, dataset_hashes: Mapping, code_revision: str, dependency_versions: Mapping, seed: int, research_tier: str,
                   env: EnvironmentRestrictions | None = None, artifact_hashes: Mapping | None = None, registry=None) -> dict:
    env = env or EnvironmentRestrictions.from_environ()
    for n, v in verdicts.items():
        if not isinstance(v, NodeVerdict):
            raise iv.IdentityError(f"verdict of {n!r} is not a NodeVerdict")
    ids = {n["id"] for n in canon_spec["nodes"]}
    if set(verdicts) != ids:
        raise iv.IdentityError(f"verdicts must cover exactly the nodes of the spec (missing {sorted(ids - set(verdicts))}, extra {sorted(set(verdicts) - ids)})")
    env_dict = env.as_dict()
    comps = {n["id"]: n.get("component") for n in canon_spec["nodes"]}
    for n, v in verdicts.items():
        if v.environment_restrictions != env_dict:
            raise iv.IdentityError(f"verdict of node {n!r} was judged under other environment restrictions than the manifest records ({v.environment_restrictions} vs {env_dict}): a verdict is only valid under the environment that produced it")
        if v.node_id != n or v.component != comps[n]:
            raise iv.IdentityError(f"verdict of node {n!r} is for node {v.node_id!r} / component {v.component!r}, but the spec's node is component {comps[n]!r}")
    claim_final = [v.final_verdict for v in verdicts.values() if v.final_verdict in ("run_formal", "run_exploratory", "refused") and v.role in inh.CLAIM_ROLES]
    if research_tier == "formal" and any(f != "run_formal" for f in claim_final):
        raise iv.IdentityError("research_tier 'formal' is claimed but a claim-bearing node is not run_formal: the run tier cannot exceed its weakest claim-bearing node")
    if research_tier == "exploratory" and "refused" in claim_final:
        raise iv.IdentityError("a refused claim-bearing node cannot be part of a recorded run")
    semantic = iv.semantic_spec_hash(canon_spec, registry)
    eff = {"environment": env.as_dict(), "nodes": {n: v.effective_runtime_policy for n, v in sorted(verdicts.items())}}
    m = {"manifest_version": MANIFEST_VERSION,
         "identities": {"semantic_spec_hash": semantic, "legacy_spec_hash_v1": iv.legacy_spec_hash(canon_spec), "dataset_hashes": dict(dataset_hashes),
                        "execution_identity": iv.execution_identity(semantic_hash=semantic, dataset_hashes=dataset_hashes, code_revision=code_revision, dependency_versions=dependency_versions, seed=seed,
                                                                      research_tier=research_tier, policy_version=bp.VERSION, effective_policy=eff),
                        "artifact_hashes": dict(artifact_hashes or {})},
         "presentation": iv.presentation(canon_spec),
         "environment_restrictions": env.as_dict(),
         "inputs": {"code_revision": code_revision, "dependency_versions": dict(dependency_versions), "seed": seed, "research_tier": research_tier, "policy_version": bp.VERSION},
         "node_verdicts": {n: v.as_dict() for n, v in sorted(verdicts.items())}}
    m["manifest_id"] = iv.manifest_identity(m)
    return m
