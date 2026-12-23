"""The four distinct identities of an experiment run (owner decision OD-05, principle): they are separate fields and are never merged into one hash.

* ``dataset_hash``: content hash of an input dataset version (computed by the data layer, ``research.datalayer.DatasetVersions``; recorded per source node at run time);
* ``spec_hash``: hash of the canonical DAG spec (:func:`src.experiment.validate.hash_spec`, computed by this wave);
* ``execution_fingerprint``: hash of what determines one node's result: the spec hash, the node id, the hashes of its input artifacts, the code revision, the versions of the dependencies and the seed
  (:func:`execution_fingerprint`, defined here; the cache and executor of P25.03 / P25.04 will use it as the cache key. Changing ANY part changes it, so a stale cached artifact cannot match);
* ``artifact_hash``: content hash of a produced artifact, recorded by the executor and verified on read.

This wave only DEFINES the fields and the fingerprint function. ``framework.ExperimentManager.spec_hash`` is NOT changed (the owner wants the complete OD-05 proposal first).
"""

from __future__ import annotations

from typing import Mapping

from .config import canonical_hash

IDENTITY_FIELDS = ("dataset_hash", "spec_hash", "execution_fingerprint", "artifact_hash")
FINGERPRINT_PARTS = ("spec_hash", "node_id", "input_hashes", "code_revision", "dependency_versions", "seed", "research_tier", "policy_version")


def execution_fingerprint(spec_hash: str, node_id: str, input_hashes: Mapping, code_revision: str, dependency_versions: Mapping, seed: int, research_tier: str, policy_version: int) -> str:
    """The fingerprint of one node execution. Every argument is part of the hash; ``input_hashes`` maps input port to the artifact hash of its producer. The research tier and the benchmark policy version are
    included so a cached exploratory result can never satisfy a formal request (architecture section 4)."""
    for name, v in (("spec_hash", spec_hash), ("node_id", node_id), ("code_revision", code_revision), ("research_tier", research_tier)):
        if not isinstance(v, str) or not v:
            raise ValueError(f"{name} must be non-empty text")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative whole number")
    if isinstance(policy_version, bool) or not isinstance(policy_version, int):
        raise ValueError("policy_version must be a whole number")
    return canonical_hash({"spec_hash": spec_hash, "node_id": node_id, "input_hashes": dict(input_hashes), "code_revision": code_revision, "dependency_versions": dict(dependency_versions), "seed": seed,
                           "research_tier": research_tier, "policy_version": policy_version}, "experiment-execution")


def identity_block(spec_hash: str | None) -> dict:
    """The identity fields of a verdict: ``spec_hash`` known at validation time, the three others ``None`` until a run records them."""
    return {"spec_hash": spec_hash, "dataset_hash": None, "execution_fingerprint": None, "artifact_hash": None, "fingerprint_parts": list(FINGERPRINT_PARTS),
            "note": "dataset_hash, execution_fingerprint and artifact_hash are recorded per node by a run; validation computes the spec hash only"}
