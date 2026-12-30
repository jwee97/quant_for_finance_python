"""Experiment identity, version 2 (owner directive OD-05; ADR-0009; PHASE_II P25.02.03 / P25.03.01 / P25.03.02 support). Additive: nothing here changes ``hash_spec`` (``dag-v1:``), ``execution_fingerprint``
or ``framework.experiments.spec_hash``; the old values keep being computed by the old functions and are never reinterpreted.

FIVE identities, never merged:

=====================  ==========================================================================================  ======================
identity               identifies                                                                                  scheme
=====================  ==========================================================================================  ======================
semantic spec          WHAT the experiment IS: every field that changes behaviour, plus the DEFINITION of the       ``dag-v2:<hex>``
                       components and the benchmark-policy identity it runs under. Name and notes are excluded
                       (strictly descriptive: nothing reads them) and are kept in the manifest.
dataset content        the contents and schema of the inputs: ``dataplatform.identity.dataset_hash`` (reused)         ``dataset-v2:<hex>``
execution              one execution: semantic hash + dataset hashes + code revision + dependency versions + seeds    ``exec-v2:<hex>``
                       + research tier + benchmark-policy version + the EFFECTIVE policy (environment restrictions)
artifact               content of a produced artifact: ``dataplatform.identity.artifact_hash`` (reused)               ``artifact-v1:<hex>``
run manifest           the whole record of a run, presentation metadata (name, notes) included                       ``manifest-v1:<hex>``
=====================  ==========================================================================================  ======================

Versioning. A scheme prefix is part of every value. :func:`parse_identity` refuses an unknown scheme; :func:`require_same_scheme` refuses to COMPARE a ``dag-v1:`` and a ``dag-v2:`` value (they are different
functions of the spec: equality of text across versions would be a coincidence, inequality proves nothing). A legacy ``dag-v1:`` value is never rewritten into v2 and is never served as a v2 cache hit.

Field coverage by reflection. :data:`HASHED_TOP_KEYS` and :data:`DESCRIPTIVE_TOP_KEYS` must together cover every top-level key a spec may carry (``validate.TOP_KEYS``), and
:data:`COMPONENT_HASHED_FIELDS` / :data:`COMPONENT_DESCRIPTIVE_FIELDS` every field of ``registry.Component``; :func:`uncovered_fields` lists any field that is in neither, and a test fails for it, so a new field
cannot be silently excluded from the hash. A reading of the directive: "relevant code identity" in the SEMANTIC hash is the DEFINITION of each component (its id, ports, config schema, gate declaration,
role); the code REVISION (source-tree hash, dependency versions) belongs to the EXECUTION identity.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping

from ..benchmarks import policy as bp
from . import validate as vd
from .config import ConfigError, canonical_hash
from .registry import REGISTRY, Component, Registry

SEMANTIC_VERSION = 2
SEMANTIC_PREFIX = "dag-v2:"
LEGACY_PREFIX = vd.HASH_PREFIX                                   # "dag-v1:"
EXECUTION_PREFIX = "exec-v2:"
MANIFEST_PREFIX = "manifest-v1:"
SCHEMES = ("dag-v1", "dag-v2", "dataset-v2", "dataset-v3", "schema-v1", "artifact-v1", "artifact-frame-v1", "exec-v2", "exec-v3", "manifest-v1")

HASHED_TOP_KEYS = ("spec_version", "root_seed", "nodes", "edges")
DESCRIPTIVE_TOP_KEYS = ("name", "notes")
COMPONENT_HASHED_FIELDS = ("id", "kind", "inputs", "outputs", "fields", "relations", "policy_id", "library_reason", "adapter", "bound")
COMPONENT_DESCRIPTIVE_FIELDS = ("title", "doc")
EXECUTION_PARTS = ("semantic_hash", "dataset_hashes", "code_revision", "dependency_versions", "seed", "research_tier", "policy_version", "effective_policy", "node_id", "input_hashes")


class IdentityError(ValueError):
    """An identity value or input that is malformed, of an unknown scheme, or compared across schemes."""


# ------------------------------------------------------------------------------------------------------------------ schemes
_SCHEME_RX = re.compile(r"([a-z]+(?:-[a-z]+)*-v\d+):([0-9a-f]{64})")


def parse_identity(text) -> tuple:
    """``(scheme, hex)`` of an identity string. Unknown scheme, wrong length or non-hex raise :class:`IdentityError`. (The legacy flat ``spec_hash`` of ``framework`` has no scheme and is refused here: it is a
    16-hex value of a different function.)"""
    m = _SCHEME_RX.fullmatch(text) if isinstance(text, str) else None
    if not m or m.group(1) not in SCHEMES:
        raise IdentityError(f"not an identity of a known scheme {list(SCHEMES)}: {text!r}")
    return m.group(1), m.group(2)


def require_same_scheme(a: str, b: str) -> bool:
    """``a == b`` for two identities of the SAME scheme; refuses to compare across schemes."""
    sa, sb = parse_identity(a)[0], parse_identity(b)[0]
    if sa != sb:
        raise IdentityError(f"identities of different schemes ({sa} vs {sb}) are not comparable: a legacy value is never reinterpreted")
    return a == b


# ------------------------------------------------------------------------------------------------------------------ coverage by reflection
def uncovered_fields(top_keys=None, component_cls=Component) -> dict:
    """Fields that are neither hashed nor in the explicit descriptive allowlist. Empty means every field is accounted for."""
    top = tuple(vd.TOP_KEYS if top_keys is None else top_keys)
    comp = tuple(f.name for f in dataclasses.fields(component_cls))
    return {"top_keys": sorted(set(top) - set(HASHED_TOP_KEYS) - set(DESCRIPTIVE_TOP_KEYS)), "component_fields": sorted(set(comp) - set(COMPONENT_HASHED_FIELDS) - set(COMPONENT_DESCRIPTIVE_FIELDS)),
            "stale_hashed": sorted((set(HASHED_TOP_KEYS) | set(DESCRIPTIVE_TOP_KEYS)) - set(top)), "stale_component": sorted((set(COMPONENT_HASHED_FIELDS) | set(COMPONENT_DESCRIPTIVE_FIELDS)) - set(comp))}


def _plain_key(k) -> bool:
    """A key whose repr is stable data (never an address): text, number, bool, None, bytes, or a tuple of those."""
    if isinstance(k, tuple):
        return all(_plain_key(x) for x in k)
    return k is None or isinstance(k, (str, bool, int, float, bytes))


def _key_text(k) -> str:
    """Injective text of a mapping key for hashing: a text key is itself (a text key that starts with ``~`` gets a ``~s`` escape), any other key is ``~<type>:<repr>``; so ``{1: x}`` and ``{'1': x}`` are
    different identities and neither drops the other (str()-casting made them collide)."""
    if isinstance(k, str):
        return "~s" + k if k.startswith("~") else k
    if _plain_key(k):
        return f"~{type(k).__name__}:{k!r}"
    raise IdentityError(f"a mapping key of type {type(k).__name__} cannot be hashed")


def _jsonable(x):
    """Plain JSON data for a hash: callables (relations, bound) by qualified name."""
    if callable(x):
        return f"{getattr(x, '__module__', '')}.{getattr(x, '__qualname__', repr(x))}"
    if isinstance(x, (list, tuple)):
        return [_jsonable(i) for i in x]
    if isinstance(x, Mapping):
        out = {}
        for k, v in x.items():
            key = _key_text(k)
            if key in out:
                raise IdentityError(f"two mapping keys encode to {key!r}")
            out[key] = _jsonable(v)
        return out
    return x


def component_definition(c: Component) -> dict:
    """The behaviour-defining part of a component (descriptive title and doc excluded)."""
    from . import inheritance as inh
    d = {}
    for name in COMPONENT_HASHED_FIELDS:
        v = getattr(c, name)
        if name in ("inputs", "outputs"):
            v = [p.as_dict() for p in v]
        elif name == "fields":
            v = [{k: _jsonable(x) for k, x in dataclasses.asdict(f).items() if k != "doc"} for f in v]
            for f in v:
                if f.get("default") is not None and f["default"].__class__.__name__ == "object":
                    f["default"] = "REQUIRED"
        d[name] = _jsonable(v)
    d["role"] = inh.ROLE_TABLE.get(c.id)
    return d


def component_hash(c: Component) -> str:
    return hashlib.sha256(("component-def/v1\n" + json.dumps(component_definition(c), sort_keys=True, separators=(",", ":"), default=repr, ensure_ascii=True)).encode("ascii")).hexdigest()


def policy_identity(policy_id: str) -> dict:
    """Identity of the benchmark policy a gated node runs under: id, the registry VERSION and a hash of the whole policy record (every field, notes included: a policy edit is a new identity)."""
    p = bp.get(policy_id)
    body = json.dumps(_jsonable(p.as_dict()), sort_keys=True, separators=(",", ":"), default=repr, ensure_ascii=True)
    return {"id": policy_id, "registry_version": bp.VERSION, "hash": hashlib.sha256(("policy-def/v1\n" + body).encode("ascii")).hexdigest()}


# ------------------------------------------------------------------------------------------------------------------ semantic spec hash
def semantic_body(canon: Mapping, registry: Registry | None = None) -> dict:
    """What the semantic hash covers: every behaviour-affecting top-level key, every node with its component DEFINITION and benchmark-policy identity. ``canon`` is the canonical spec of a valid verdict."""
    reg = registry or REGISTRY
    missing = [k for k in HASHED_TOP_KEYS if k not in canon]
    if missing:
        raise IdentityError(f"canonical spec lacks {missing}")
    extra = sorted(set(canon) - set(HASHED_TOP_KEYS) - set(DESCRIPTIVE_TOP_KEYS))
    if extra:
        raise IdentityError(f"spec key(s) {extra} are neither hashed nor descriptive: classify them in identity_v2")
    nodes = []
    for n in canon["nodes"]:
        c = reg.get(n.get("component"))
        if c is None:
            raise IdentityError(f"node {n.get('id')!r}: component {n.get('component')!r} is not in the registry")
        nodes.append({**n, "component_definition": component_hash(c), "policy_identity": policy_identity(c.policy_id) if c.gated else None})
    return {"semantic_version": SEMANTIC_VERSION, **{k: canon[k] for k in HASHED_TOP_KEYS if k != "nodes"}, "nodes": nodes}


def semantic_spec_hash(canon: Mapping, registry: Registry | None = None) -> str:
    try:
        return SEMANTIC_PREFIX + canonical_hash(semantic_body(canon, registry), "experiment-dag-semantic")
    except ConfigError as exc:
        raise IdentityError(str(exc)) from None


def presentation(canon: Mapping) -> dict:
    """The descriptive part, kept in the manifest and not hashed into the semantic identity."""
    return {k: canon.get(k, "") for k in DESCRIPTIVE_TOP_KEYS}


def legacy_spec_hash(canon: Mapping) -> str:
    """The ``dag-v1:`` value, unchanged (the existing function); recorded next to v2 so stored v1 identifiers stay interpretable."""
    return LEGACY_PREFIX + vd.hash_spec(canon)


# ------------------------------------------------------------------------------------------------------------------ dataset, execution, manifest
def dataset_identity_v3(inputs: Mapping) -> str:
    """``dataset-v3:`` identity (one identity across pandas / Arrow / Polars / DuckDB; ``dataplatform.identity_v3``). ``dataset_identity`` (v2) is unchanged."""
    from ..dataplatform import identity_v3 as d3
    return d3.dataset_hash_v3(inputs)


def dataset_identity(inputs: Mapping) -> str:
    """The dataset-content identity (``dataplatform.identity.dataset_hash``): name and creation time are not inputs."""
    from ..dataplatform import identity as di
    return di.dataset_hash(inputs)


def flat_spec_hash_v2(spec: Mapping) -> str:
    """Versioned semantic hash for a FLAT ``framework.PipelineSpec`` (``spec.to_dict()``), next to the unchanged v1 ``framework.experiments.spec_hash``. Differences from v1: the full 64 hex characters, a
    scheme prefix, and NO data key (data identity is the dataset hash). ``notes`` and ``evaluation.n_trials`` are excluded as in v1; ``name`` is INCLUDED because the flat framework uses it as the trial group when
    ``evaluation.group`` is absent (so it is not strictly descriptive there). Unknown top-level keys are refused (a new field must be classified)."""
    known = {"name", "models", "combination", "regime", "forecast", "allocation", "risk", "execution", "evaluation", "notes"}
    if not isinstance(spec, Mapping) or set(spec) - known:
        raise IdentityError(f"flat spec keys must be within {sorted(known)}; got {sorted(set(spec) - known) if isinstance(spec, Mapping) else type(spec).__name__}")
    body = {k: v for k, v in spec.items() if k != "notes"}
    body["evaluation"] = {k: v for k, v in (body.get("evaluation") or {}).items() if k != "n_trials"}
    try:
        return "flatspec-v2:" + canonical_hash(body, "experiment-flat-spec")
    except ConfigError as exc:
        raise IdentityError(str(exc)) from None


def _need_text(name, v):
    if not isinstance(v, str) or not v.strip():
        raise IdentityError(f"{name} must be non-empty text")


def execution_identity(*, semantic_hash: str, dataset_hashes: Mapping, code_revision: str, dependency_versions: Mapping, seed: int, research_tier: str, policy_version: int,
                       effective_policy: Mapping, node_id: str | None = None, input_hashes: Mapping | None = None) -> str:
    """One execution. EVERY part is hashed; a change of any one changes it (the mutation tests enumerate them). ``effective_policy`` is the verdict's effective runtime policy plus the environment restrictions
    (:func:`src.experiment.verdict.effective_policy`/``EnvironmentRestrictions.as_dict``): a permissive earlier execution therefore has a different identity from a run under a stricter environment."""
    if parse_identity(semantic_hash)[0] not in ("dag-v2",):
        raise IdentityError("the execution identity is built on a dag-v2 semantic hash (a legacy dag-v1 value is not accepted)")
    if not isinstance(dataset_hashes, Mapping) or not dataset_hashes:
        raise IdentityError("dataset_hashes maps input role to dataset-v2 hash (at least one)")
    for k, v in dataset_hashes.items():
        if not isinstance(k, str) or parse_identity(v)[0] not in ("dataset-v2", "dataset-v3"):
            raise IdentityError(f"dataset hash of {k!r} must be a dataset-v2 or dataset-v3 identity")
    _need_text("code_revision", code_revision)
    _need_text("research_tier", research_tier)
    if not isinstance(dependency_versions, Mapping) or not dependency_versions or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in dependency_versions.items()):
        raise IdentityError("dependency_versions maps package to a non-empty version text")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise IdentityError("seed must be a non-negative whole number")
    if isinstance(policy_version, bool) or not isinstance(policy_version, int):
        raise IdentityError("policy_version must be a whole number")
    if not isinstance(effective_policy, Mapping) or not effective_policy:
        raise IdentityError("effective_policy is required: the environment's restrictions are part of what was executed")
    ins = dict(input_hashes or {})
    for k, v in ins.items():
        parse_identity(v)
    try:
        return EXECUTION_PREFIX + canonical_hash({"semantic_hash": semantic_hash, "dataset_hashes": dict(dataset_hashes), "code_revision": code_revision, "dependency_versions": dict(dependency_versions),
                                                   "seed": seed, "research_tier": research_tier, "policy_version": policy_version, "effective_policy": _jsonable(effective_policy), "node_id": node_id,
                                                   "input_hashes": ins}, "experiment-execution-v2")
    except ConfigError as exc:
        raise IdentityError(str(exc)) from None


def execution_identity_v3(*, data_vintage: Mapping, **parts) -> str:
    """``exec-v3``: the :func:`execution_identity` parts PLUS the data vintage of each input (a model trained on the latest vintage and one trained point-in-time are different executions even over the same
    dataset hash). A new scheme: the ``exec-v2`` value of the same parts is unchanged and is not reinterpreted."""
    base = execution_identity(**parts)
    if not isinstance(data_vintage, Mapping) or not data_vintage or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in data_vintage.items()):
        raise IdentityError("data_vintage maps input role to a vintage name (at least one)")
    try:
        return "exec-v3:" + canonical_hash({"exec_v2": base, "data_vintage": dict(data_vintage)}, "experiment-execution-v3")
    except ConfigError as exc:
        raise IdentityError(str(exc)) from None


def manifest_identity(manifest: Mapping) -> str:
    """The identity of a whole run manifest (everything in it except its own ``manifest_id``): presentation metadata included, so a rename changes the manifest identity and not the semantic one."""
    body = {k: v for k, v in manifest.items() if k != "manifest_id"}
    try:
        return MANIFEST_PREFIX + canonical_hash(body, "experiment-manifest")
    except ConfigError as exc:
        raise IdentityError(str(exc)) from None
