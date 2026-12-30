"""The run manifest (P25.02.03 support, ADR-0009/0010): the five identities, the presentation metadata (name, notes), the environment restrictions and, per node, the SEPARATE verdict fields (intrinsic
eligibility, requested tier, effective runtime policy, environment restrictions, final verdict). Pure function of its inputs: no clock, no file access; ``manifest_id`` is the identity of the whole content.

Per-node typed hashes: ``artifact_hashes`` maps each node id to ``{"inputs": {<upstream node id>: artifact hash}, "output": artifact hash}``. A node's input hash must equal the upstream node's output hash
(an edge cannot carry a different artifact than the one the producer made). Data vintage (P24.08.01): ``data_vintage`` maps each dataset input to a vintage; latest-vintage data is labelled in the manifest
and cannot support a formal run. Taint (P25.06.02): the origins of every exploratory restriction are recorded per node, and :func:`build_report` renders them."""

from __future__ import annotations

from collections.abc import Mapping

from ..benchmarks import policy as bp
from . import identity_v2 as iv
from . import inheritance as inh
from . import sealing, vintage
from .registry import REGISTRY
from .verdict import EnvironmentRestrictions, NodeVerdict, verify_verdict_seal

MANIFEST_VERSION = 1
REPORT_VERSION = 1
RESEARCH_TIERS = bp.TIERS                       # ("library", "exploratory", "formal", "promotion"): a closed vocabulary, exact spelling
FORMAL_OR_ABOVE = ("formal", "promotion")


def check_manifest_version(manifest) -> None:
    """Readers refuse a manifest of an unknown (including a future) version."""
    v = manifest.get("manifest_version") if isinstance(manifest, Mapping) else None
    if isinstance(v, bool) or v != MANIFEST_VERSION:
        raise iv.IdentityError(f"unsupported run manifest version {v!r} (this reader supports {MANIFEST_VERSION})")


def _typed_artifact_hashes(canon_spec: Mapping, artifact_hashes) -> dict:
    ids = {n["id"] for n in canon_spec["nodes"]}
    ups: dict = {n: set() for n in ids}
    for e in canon_spec.get("edges", ()):
        ups[str(e["to"]).split(".")[0]].add(str(e["from"]).split(".")[0])
    out = {}
    if artifact_hashes in (None, {}):
        return out
    if not isinstance(artifact_hashes, Mapping):
        raise iv.IdentityError("artifact_hashes maps node id to {'inputs': {upstream node: hash}, 'output': hash}")
    for n, rec in artifact_hashes.items():
        if n not in ids:
            raise iv.IdentityError(f"artifact_hashes names node {n!r}, which is not in the spec")
        if not isinstance(rec, Mapping) or set(rec) - {"inputs", "output"} or "output" not in rec:
            raise iv.IdentityError(f"artifact_hashes[{n!r}] is {{'inputs': {{upstream: hash}}, 'output': hash}}: a bare hash is not a typed per-node record")
        if iv.parse_identity(rec["output"])[0] != "artifact-v1":
            raise iv.IdentityError(f"output hash of node {n!r} must be an artifact-v1 identity")
        ins = dict(rec.get("inputs") or {})
        if set(ins) != ups[n]:
            raise iv.IdentityError(f"node {n!r}: input hashes must name exactly its upstream nodes {sorted(ups[n])}, got {sorted(ins)}")
        for u, h in ins.items():
            if iv.parse_identity(h)[0] != "artifact-v1":
                raise iv.IdentityError(f"input hash {u!r} of node {n!r} must be an artifact-v1 identity")
        out[n] = {"inputs": {u: ins[u] for u in sorted(ins)}, "output": rec["output"]}
    for n, rec in out.items():
        for u, h in rec["inputs"].items():
            if u in out and out[u]["output"] != h:
                raise iv.IdentityError(f"node {n!r} consumed {h} from {u!r}, but {u!r} produced {out[u]['output']}: an edge cannot carry another artifact than its producer made")
    return out


def ml_provenance_summary(record: Mapping) -> dict:
    """The compact, VALIDATED form of an ``ml.provenance.provenance_record`` (read-only adapter: ``src/ml/provenance.py`` is not imported or changed). It keeps the identity and the hashes the identity is
    made of, the seeds, the environment hash and the hardware backend; a record of another version, with a missing part or a malformed hash is refused. The full record stays in the ML registry."""
    import re
    if not isinstance(record, Mapping) or record.get("version") != 1 or isinstance(record.get("version"), bool):
        raise iv.IdentityError("an ML provenance record of version 1 is required")
    hexre = re.compile(r"[0-9a-f]{16,64}")

    def h(*path):
        v = record
        try:
            for k in path:
                v = v[k]
        except (KeyError, TypeError):
            raise iv.IdentityError(f"ML provenance record lacks {'.'.join(path)}") from None
        if not isinstance(v, str) or not hexre.fullmatch(v):
            raise iv.IdentityError(f"ML provenance {'.'.join(path)} is not a hash")
        return v
    seeds = record.get("seeds")
    if not isinstance(seeds, Mapping) or "seed" not in seeds or isinstance(seeds["seed"], bool) or not isinstance(seeds["seed"], int):
        raise iv.IdentityError("ML provenance record lacks an integer seed")
    hw = record.get("hardware")
    if not isinstance(hw, Mapping):
        raise iv.IdentityError("ML provenance record lacks hardware")
    return {"version": 1, "identity": h("identity"), "data_hash": h("data", "data_hash"), "code_hash": h("code", "sha256"), "config_hash": h("config", "hash"), "features_hash": h("features", "hash"),
            "environment_hash": h("environment", "sha256"), "seed": seeds["seed"], "hardware_backend": hw.get("backend")}


def build_manifest(canon_spec: Mapping, verdicts: Mapping, *, dataset_hashes: Mapping, code_revision: str, dependency_versions: Mapping, seed: int, research_tier: str,
                   env: EnvironmentRestrictions | None = None, artifact_hashes: Mapping | None = None, registry=None, data_vintage: Mapping | None = None, ml_provenance: Mapping | None = None,
                   vintage_receipts: Mapping | None = None) -> dict:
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
    if research_tier not in RESEARCH_TIERS:
        raise iv.IdentityError(f"research_tier must be exactly one of {list(RESEARCH_TIERS)}, got {research_tier!r}")
    claim_final = [v.final_verdict for v in verdicts.values() if v.role in inh.CLAIM_ROLES or (v.label is not None and v.label.claim_bearing)]
    if research_tier in FORMAL_OR_ABOVE and any(f != "run_formal" for f in claim_final):
        raise iv.IdentityError(f"research_tier {research_tier!r} is claimed but a claim-bearing node is not run_formal: the run tier cannot exceed its weakest claim-bearing node")
    if research_tier in FORMAL_OR_ABOVE and any(v.label is not None and inh.UNTIERED_FLAG in v.label.data_flags for v in verdicts.values()):
        raise iv.IdentityError(f"a {research_tier} run cannot rest on a claim-bearing node that ran with no tier (untiered_lineage): it has no benchmark status")
    _tier_of = {"run_formal": inh.FORMAL, "run_exploratory": inh.EXPLORATORY, "run_unclaimed": inh.UNCLAIMED}
    for n, v in verdicts.items():
        if v.label is not None and v.final_verdict in _tier_of and _tier_of[v.final_verdict] != v.label.tier:
            raise iv.IdentityError(f"node {n!r}: the verdict says {v.final_verdict} but its label is {v.label.tier}: a verdict cannot exceed (or differ from) the label of its artifact")
    if "refused" in claim_final:
        raise iv.IdentityError("a refused claim-bearing node cannot be part of a recorded run")
    vintage_source = "declared"
    if vintage_receipts is not None:
        if data_vintage is not None:
            raise iv.IdentityError("give data_vintage OR vintage_receipts, not both: a receipt is the store's own statement of what was read")
        data_vintage, vintage_source = vintage.from_receipts(vintage_receipts), "store_receipt"
        for k, r in dict(vintage_receipts).items():
            bound = r.get("dataset_hash")
            if bound is not None and bound != dict(dataset_hashes).get(k):
                raise iv.IdentityError(f"the vintage receipt of input {k!r} was made for dataset {bound!r}, not this run's {dict(dataset_hashes).get(k)!r}: a receipt is bound to its dataset")
    if data_vintage is None:
        data_vintage = {k: "unspecified" for k in dataset_hashes}
        vintage_source = "unstated"
    if not isinstance(data_vintage, Mapping) or set(data_vintage) != set(dataset_hashes):
        raise iv.IdentityError("data_vintage names exactly the dataset inputs")
    try:
        vlabels = vintage.labels(data_vintage)
    except vintage.VintageError as exc:
        raise iv.IdentityError(str(exc)) from None
    if research_tier in FORMAL_OR_ABOVE and vintage.LABEL in vlabels:
        raise iv.IdentityError(f"a {research_tier} run cannot rest on {vintage.LABEL}: latest-vintage data is read with hindsight and is not point-in-time")
    if research_tier in FORMAL_OR_ABOVE and vintage.UNSPECIFIED_LABEL in vlabels:
        raise iv.IdentityError(f"a {research_tier} run needs the vintage of every dataset input (point_in_time, first_release, as_of): {vintage.UNSPECIFIED_LABEL} is refused (never assumed point-in-time); read the store with research.temporal_bridge.read_revisions and pass vintage_receipts")
    if research_tier in FORMAL_OR_ABOVE:
        for n, v in verdicts.items():
            if v.final_verdict == "run_formal" and not verify_verdict_seal(v):
                raise iv.IdentityError(f"node {n!r} is run_formal but its verdict carries no valid seal (HMAC under the durable key): a hand-built or rewritten verdict cannot support a {research_tier} manifest")
        reg = registry or REGISTRY
        for n, v in verdicts.items():
            c = reg.get(comps[n])
            if c is not None and c.gated and v.final_verdict == "run_formal" and not any(r.startswith("benchmark record ") for r in v.reasons):
                raise iv.IdentityError(f"node {n!r} is policy-gated ({c.policy_id}) and ran formal without a benchmark record in its verdict: formal without a record is refused (judge_benchmarked is the path that looks one up)")
    ml = None if ml_provenance is None else ml_provenance_summary(ml_provenance)
    typed = _typed_artifact_hashes(canon_spec, artifact_hashes)
    semantic = iv.semantic_spec_hash(canon_spec, registry)
    eff = {"environment": env_dict, "nodes": {n: v.effective_runtime_policy for n, v in sorted(verdicts.items())}}
    taint = {n: list(v.label.taint) for n, v in sorted(verdicts.items()) if v.label is not None and v.label.taint}
    exec_v3 = iv.execution_identity_v3(semantic_hash=semantic, dataset_hashes=dataset_hashes, code_revision=code_revision, dependency_versions=dependency_versions, seed=seed,
                                                                          research_tier=research_tier, policy_version=bp.VERSION, effective_policy=eff, data_vintage=data_vintage)
    m = {"manifest_version": MANIFEST_VERSION,
         "identities": {"semantic_spec_hash": semantic, "legacy_spec_hash_v1": iv.legacy_spec_hash(canon_spec), "dataset_hashes": dict(dataset_hashes),
                        "execution_identity": iv.execution_identity(semantic_hash=semantic, dataset_hashes=dataset_hashes, code_revision=code_revision, dependency_versions=dependency_versions, seed=seed,
                                                                      research_tier=research_tier, policy_version=bp.VERSION, effective_policy=eff),
                        "artifact_hashes": typed},
         "presentation": iv.presentation(canon_spec),
         "environment_restrictions": env_dict,
         "data_vintage": {"by_input": {k: data_vintage[k] for k in sorted(data_vintage)}, "labels": vlabels},
         "vintage_provenance": {"source": vintage_source, "execution_identity_v3": exec_v3},
         "taint": taint,
         "ml_provenance": ml,
         "inputs": {"code_revision": code_revision, "dependency_versions": dict(dependency_versions), "seed": seed, "research_tier": research_tier, "policy_version": bp.VERSION},
         "node_verdicts": {n: v.as_dict() for n, v in sorted(verdicts.items())}}
    m["manifest_id"] = iv.manifest_identity(m)
    return m


def actual_tiers(verdicts: Mapping) -> dict:
    """The tiers the nodes ACTUALLY ran at (from their verdict and label), as opposed to the plan-time tiers ``validate_spec`` returns (what the spec asks for). ``tier`` is ``formal`` / ``exploratory`` /
    ``unclaimed`` (``refused`` for a refusal)."""
    out = {}
    for n, v in sorted(verdicts.items()):
        tier = "refused" if v.final_verdict == "refused" else (v.label.tier if v.label is not None else {"run_formal": "formal", "run_exploratory": "exploratory"}.get(v.final_verdict, "unclaimed"))
        out[n] = {"tier": tier, "final_verdict": v.final_verdict, "requested_tier": v.requested_tier, "claim_bearing": v.label.claim_bearing if v.label is not None else False,
                  "taint": list(v.label.taint) if v.label is not None else [], "validation_status": bp.UNVALIDATED if tier == "exploratory" else ("formal_lineage" if tier == "formal" else "library_no_certificate")}
    return out


def validate_spec_with_actual_tiers(spec_verdict, verdicts: Mapping) -> dict:
    """The ``validate_spec`` verdict as a mapping with the plan-time ``tiers`` kept and the run's ``actual_tiers`` added next to them (they can differ: an environment floor or a failed benchmark lowers a node)."""
    d = spec_verdict.as_dict() if hasattr(spec_verdict, "as_dict") else dict(spec_verdict)
    d["actual_tiers"] = actual_tiers(verdicts)
    return d


def build_report(manifest: Mapping, verdicts: Mapping | None = None) -> dict:
    """A JSON run report: per-node tier and verdict, taint origins, data-vintage labels, environment. ``manifest_id`` ties it to the manifest."""
    check_manifest_version(manifest)
    nodes = {}
    for n, v in sorted(manifest["node_verdicts"].items()):
        lab = v.get("label") or {}
        nodes[n] = {"component": v["component"], "role": v["role"], "tier": lab.get("tier", "unclaimed"), "final_verdict": v["final_verdict"], "taint_origins": list(lab.get("taint", [])),
                    "intrinsic_eligibility": v["intrinsic_eligibility"], "reasons": list(v["reasons"])}
    return {"report_version": REPORT_VERSION, "manifest_id": manifest["manifest_id"], "research_tier": manifest["inputs"]["research_tier"], "environment_restrictions": manifest["environment_restrictions"],
            "data_vintage": manifest["data_vintage"], "nodes": nodes, "tainted_nodes": sorted(manifest.get("taint", {})), "taint": manifest.get("taint", {})}


def render_report_markdown(report: Mapping) -> str:
    lines = [f"# Run report {report['manifest_id']}", "", f"Research tier: **{report['research_tier']}**. Gate: `{report['environment_restrictions']['effective_mode']}`"
             f"{' (operator floor)' if report['environment_restrictions']['operator_floor'] else ''}.", f"Data vintage labels: {', '.join(report['data_vintage']['labels']) or 'none'}.", "",
             "| node | component | tier | verdict | taint origins |", "|---|---|---|---|---|"]
    for n, r in report["nodes"].items():
        lines.append(f"| {n} | {r['component']} | {r['tier']} | {r['final_verdict']} | {', '.join(r['taint_origins']) or '-'} |")
    lines += ["", "Exploratory taint cannot be removed by editing a label: it is lifted only by re-running the originating node formally." if report["tainted_nodes"] else "No exploratory taint."]
    return "\n".join(lines) + "\n"


def seal_manifest(manifest: Mapping, *, key: bytes | str | None = None) -> dict:
    """``{"manifest": manifest, "seal": seal}``. ``key=None`` gives the UNKEYED seal (tamper evidence only, documented); a key (``sealing.load_key()`` reads ``QUANT_SEAL_KEY``) gives HMAC-SHA-256."""
    check_manifest_version(manifest)
    return {"manifest": dict(manifest), "seal": sealing.seal(manifest, domain="run-manifest", key=key)}


def verify_manifest_seal(sealed: Mapping, *, key: bytes | str | None = None) -> bool:
    check_manifest_version(sealed["manifest"])
    return sealing.verify(sealed["manifest"], sealed["seal"], domain="run-manifest", key=key)


def to_experiment_manifest_contract(manifest: Mapping, *, created, evidence_kind: str, source: str):
    """The ``research.contracts.ExperimentManifest`` of this run (validated by its own ``__post_init__``): ``experiment_id`` = ``manifest_id``, ``config_hash`` = the semantic spec hash, ``dataset_key`` = the
    dataset identities, ``code_hash`` = the code revision. ``created`` and ``evidence_kind`` are the caller's (the manifest is clock-free). A refusal is ``research.contracts.ContractError``."""
    from ..research import contracts as C
    check_manifest_version(manifest)
    from ..dataplatform.temporal_v2 import to_utc_ns
    to_utc_ns(created, "created", error=C.ContractError)               # the shared strict gate: a zone-less (naive) creation time is ambiguous and refused; the value passed on is the caller's
    ids = manifest["identities"]
    prov = C.Provenance(source=source, dataset_key=",".join(sorted(ids["dataset_hashes"].values())), content_hash=ids["execution_identity"], label=";".join(manifest["data_vintage"]["labels"]))
    return C.ExperimentManifest(experiment_id=manifest["manifest_id"], config_hash=ids["semantic_spec_hash"], dataset_key=",".join(f"{k}={v}" for k, v in sorted(ids["dataset_hashes"].items())), created=created,
                                evidence_kind=evidence_kind, provenance=prov, code_hash=manifest["inputs"]["code_revision"], holdout_status="none", warnings=tuple(manifest["data_vintage"]["labels"]))
