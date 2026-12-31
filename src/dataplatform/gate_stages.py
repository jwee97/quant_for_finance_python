"""Staged enforcement of the licence gate (owner directive items 11-13; P24.14.01; OD-09; ADR-0005).

The owner required five stages, with NO calendar wait: (1) inventory + shadow, (2) operation-mapping verification, (3) remediation of legitimate internal workflows, (4) independent gate verification, (5) activation, recording the
ACTUAL activation date and commit. This module holds stages 2 and 3 and the record schema of stage 5. It activates nothing: :func:`gate.current_mode` still reads only the environment, ``shadow`` stays the default, and
:func:`activation_state` reports ``active: False`` until a valid, independently verified activation record exists in ``config/gate_activation.json`` (no such file is committed).

* :data:`PATH_OWNER_OPERATIONS` maps EVERY inventoried path (:data:`gate.PATHS`) to the owner's eleven operations (:data:`registry.OWNER_OPERATIONS`): acquisition, retention, internal research, transformation, derived data
  generation, internal display, raw data export, derived result export, redistribution, repository bundling, publication. :data:`GATE_CLASS` says whether the path leaves the working tree (``export``), stays inside it
  (``internal``), or carries no provider data (``not_provider_data``: vendored third-party code).
* :func:`mapping_verification` checks the mapping is total, uses only the owner's operations, and lists the gaps between what the inventory entry evaluates today (its registry operations) and what its owner operations need.
  The staged decision uses the owner-derived operations, so a gap in the legacy entry cannot let a path through.
* :func:`staged_decision` is the decision a stage-5 gate would take. ``export`` paths: unknown scope is denied; every declared dataset must permit every registry right the owner operations need. ``internal`` paths
  (stage 3 remediation): a path whose datasets are declared is evaluated exactly like an export path (unknown right = denied); a path whose datasets are NOT declared is not refused for it, because local working state
  (stores, caches, logs, ingestion into ignored local storage) never leaves the tree and its content is not known to the scan. That is a PROPOSAL awaiting stage 4: the decision says so (``internal_unscoped``).
* Nothing here weakens the export rule: an operator override can never manufacture a missing redistribution right (amendment A2-001, ``docs/phase_ii/amendments.md``); there is no override parameter anywhere.
Not legal advice.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from ..utils.timeparse import parse_time
from . import gate, registry, route_classes
from .registry import LicenceError

ROOT = Path(__file__).resolve().parents[2]
ACTIVATION_FILE = Path("config") / "gate_activation.json"
GATE_CLASSES = ("export", "internal", "ingest", "not_provider_data")


class GateStageError(ValueError):
    """An invalid mapping, decision request or activation record."""


STAGES = (
    {"stage": 1, "name": "inventory and shadow", "status": "done", "evidence": "gate.PATHS, gate.scan, gate.shadow_route (shadow hook on every export route)", "independent": False},
    {"stage": 2, "name": "operation mapping verification", "status": "implemented_unverified", "evidence": "PATH_OWNER_OPERATIONS, mapping_verification()", "independent": False},
    {"stage": 3, "name": "remediate legitimate internal workflows", "status": "implemented_unverified", "evidence": "GATE_CLASS, staged_decision() internal class", "independent": False},
    {"stage": 4, "name": "independent gate verification", "status": "not_started", "evidence": "", "independent": True},
    {"stage": 5, "name": "activation", "status": "not_active", "evidence": "", "independent": False,
     "limits": "Enforcement of WRITER paths (scripts, reports, committed data, any file a program writes) is DETECTION-ONLY: the static scan is a tripwire with named residuals, not a proof, and nothing stops a script at run time; "
               "route enforcement is a heuristic over payload size and shape (a total budget of numbers, blobs and an unfinished walk are refused), not a content classifier."},
)

# The owner acceptance list of the round-9 stage 4 report (kept in the text of every activation report; round 9: R9 item 6).
OWNER_ACCEPTANCE = (
    "The 14 export paths with no runtime check (bundle.any, client.download, the data.committed_* files, package.free_data_csv, writer.markdown_renderers, writer.reports, writer.scripts): 8 of them are the tracked provider data files themselves, protected at commit time only.",
    "The display limits (250 per series, 1000 in total, three per-route limits) are the implementer's rule of thumb, not a rights finding; they apply per request, so a route that takes a window parameter can be paged; the route classes are the implementer's.",
    "Classified routes (none, internal) are not content-inspected; /api/job/ results are internal.",
    "The writer scan is a tripwire: enforcement of writer paths is detection only at commit time; at run time the audit hook refuses writes outside the allowed roots by any API, but it cannot see child processes, native code that writes directly, bytes on an open socket, or a program that never installed it.",
    "The activation validator trusts a self-declared verifier name and the report's own verdict line; it cannot prove the report is genuine.",
    "Internal display of provider data stays allowed up to the limit; local backup creation is refused under enforcement.",
    "Routes unexercised by any sweep (state, provider key or destructive): about 232 of 545.",
    "The digest binds constants, tables, the patterns and the source text of the counting and scanning functions, not their behaviour on inputs no test has tried; a source reformatting changes it.",
)


_EXPORT_ROUTE = dict(gate.ROUTE_OWNER_OPERATIONS)
PATH_OWNER_OPERATIONS = {
    **{pid: ops for pid, ops in _EXPORT_ROUTE.items()},
    "route.storage_backups_list": ("internal_display",), "route.health_verify_backup": ("retention",),
    "route.inference_report": ("internal_display",), "route.lab_dynamic": ("internal_display",),                 # result routes of the execution, fundamentals, options and systemic labs: JSON rendered to the operator's page (round 5: internal display, not an export)
    "route.storage_backup": ("retention", "repository_bundling"), "route.storage_backup_download": ("repository_bundling",), "route.training_archive": ("retention",),   # round 5 (V5-F2/F3): local housekeeping into the gitignored data/user; a destination that is tracked or served would be an export
    "client.download": ("derived_result_export",), "client.vendor_echarts": (),
    "bundle.rawstore_export": ("raw_data_export", "redistribution"), "bundle.any": ("repository_bundling", "redistribution"),
    "writer.reports": ("derived_data_generation", "derived_result_export"), "writer.markdown_renderers": ("derived_result_export",),
    "writer.scripts": ("derived_data_generation", "repository_bundling"),
    "writer.route_modules": ("retention",), "writer.state": ("retention",), "writer.append_logs": ("retention",), "writer.model_serialisation": ("derived_data_generation", "retention"),
    "writer.signalroute_user_records": ("retention",), "writer.experiment_cache": ("retention", "derived_data_generation"),
    "writer.ingest": ("acquisition", "retention"),
    "data.committed_etf_csv": ("repository_bundling",), "data.committed_macro": ("repository_bundling",), "data.committed_framework": ("repository_bundling",), "data.committed_altdata": ("repository_bundling",),
    "data.committed_crypto": ("repository_bundling",), "data.committed_factors": ("repository_bundling",), "data.committed_fomc_text": ("repository_bundling",), "data.committed_manifests": ("repository_bundling",),
    "package.free_data_csv": ("repository_bundling",), "package.webapp_static": (),
}
_INTERNAL = {"route.lab_dynamic", "route.training_archive", "route.health_report", "route.health_snapshots", "route.storage_backups_list", "route.health_verify_backup", "writer.route_modules", "writer.state", "writer.append_logs", "writer.model_serialisation",
             "writer.signalroute_user_records", "writer.experiment_cache"}
_INGEST = {"writer.ingest"}                    # downloaders: they write provider data into the working tree, and historically into the git-TRACKED data/raw (V3-G-C1)
_NOT_PROVIDER = {"client.vendor_echarts", "package.webapp_static", "route.inference_report"}
GATE_CLASS = {p.id: ("not_provider_data" if p.id in _NOT_PROVIDER else "internal" if p.id in _INTERNAL else "ingest" if p.id in _INGEST else "export") for p in gate.PATHS}


def required_registry_operations(path_id: str) -> tuple:
    """The registry rights the path's owner operations need (union, in registry order)."""
    need = {op for o in PATH_OWNER_OPERATIONS.get(path_id, ()) for op in registry.OWNER_OPERATION_MAP.get(o, ())}
    return tuple(op for op in registry.OPERATIONS if op in need)


def mapping_verification() -> dict:
    """Stage 2: is every inventoried path mapped, to the owner's operations only, and where does the legacy inventory entry evaluate fewer rights than its owner operations need?"""
    ids = [p.id for p in gate.PATHS]
    unmapped = sorted(set(ids) - set(PATH_OWNER_OPERATIONS))
    stray = sorted(set(PATH_OWNER_OPERATIONS) - set(ids))
    bad_ops = sorted({o for ops in PATH_OWNER_OPERATIONS.values() for o in ops if o not in registry.OWNER_OPERATIONS})
    unclassed = sorted(set(ids) - set(GATE_CLASS))
    gaps = []
    for p in gate.PATHS:
        need, have = set(required_registry_operations(p.id)), set(p.operations)
        if need - have:
            gaps.append({"path": p.id, "class": GATE_CLASS.get(p.id), "owner_operations": list(PATH_OWNER_OPERATIONS.get(p.id, ())), "inventory_evaluates": sorted(have), "owner_needs_additionally": sorted(need - have)})
    empty = sorted(i for i in ids if not PATH_OWNER_OPERATIONS.get(i) and GATE_CLASS.get(i) != "not_provider_data" and i != "route.storage_backups_list")
    return {"complete": not (unmapped or stray or bad_ops or unclassed or empty), "n_paths": len(ids), "unmapped": unmapped, "stray": stray, "unknown_owner_operations": bad_ops, "unclassified": unclassed,
            "mapped_to_no_operation": empty, "gaps": gaps,
            "note": "gaps are paths whose legacy inventory entry evaluates fewer registry rights than their owner operations need; staged_decision() evaluates the owner-derived rights, so a gap cannot admit a path",
            "mapping_digest": mapping_digest()}


_LOGIC_PATTERNS = ("_NUMTOKEN", "_B64", "_HEX", "_DIGITRUN", "_DATETIME", "_REDIRECT")
_LOGIC_FUNCTIONS = ("payload_stats", "_text_numbers", "_is_chunk", "_chunked_blob", "_spaced_blob", "_blob_text", "_mime_blob", "looks_tabular", "_walk", "_rows_like", "longest_series", "display_limit", "route_result_guard",
                    "command_writes", "ast_writes", "_round7_writes")
_LOGIC_TABLES = ("_REF_WRITER_ATTRS", "_STREAM_CALLS", "_ALWAYS_WRITE", "_CANON_WRITERS", "_WRITER_METHODS", "_SHELL_WRITERS", "_SUBPROC", "_MODE_OPENERS", "DIGITRUN_CHARS_PER_NUMBER", "SHORT_TEXT", "CHUNK_MIN_CHARS")


def _source_hash(fn) -> str:
    """SHA-256 of a function's source text (falling back to its bytecode and constants when the source file is not shipped)."""
    import inspect
    fn = getattr(fn, "__wrapped__", fn)
    try:
        return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    except (OSError, TypeError):
        c = getattr(fn, "__code__", None)
        return hashlib.sha256(repr((c.co_code, c.co_consts, c.co_names)).encode()).hexdigest() if c else "none"


def _logic_digest_parts() -> dict:
    """Round 9 (R9-G1): what the digest binds besides the constants and tables: the regular expressions that define a number, a blob and a date, the source of every function of the display counter, the default-deny
    and the writer scan, the writer tables, and the runtime guard's allowed and licensed roots and checks. A change of the logic after verification therefore invalidates the record."""
    from . import audit_guard
    return {"patterns": {n: getattr(gate, n).pattern for n in _LOGIC_PATTERNS},
            "functions": {n: _source_hash(getattr(gate, n)) for n in _LOGIC_FUNCTIONS},
            "tables": {n: sorted(map(str, getattr(gate, n))) if isinstance(getattr(gate, n), (set, frozenset, tuple, list)) else str(getattr(gate, n)) for n in _LOGIC_TABLES},
            "audit_guard": {"allowed": list(audit_guard.ALLOWED_WRITE_ROOTS), "licensed": list(audit_guard.LICENSED_ROOTS), "system": list(audit_guard.ALLOWED_SYSTEM_ROOTS), "patterns": list(audit_guard.ALLOWED_FILE_PATTERNS),
                            "functions": {n: _source_hash(getattr(audit_guard, n)) for n in ("_check", "classify_path", "_hook", "_command_parts", "_opening_for_write")}}}


def mapping_digest() -> str:
    """SHA-256 of the canonical mapping: an activation record must name the digest the independent verifier checked."""
    inventory = {i: {"operations": list(p.operations), "datasets": list(p.datasets), "locators": list(p.locators), "kind": p.kind} for i, p in sorted(gate._BY_ID.items())}
    blob = json.dumps({"ops": {k: list(v) for k, v in sorted(PATH_OWNER_OPERATIONS.items())}, "class": dict(sorted(GATE_CLASS.items())),
                       "owner_to_registry": {k: list(v) for k, v in sorted(registry.OWNER_OPERATION_MAP.items())},                       # what each owner operation requires of a dataset (V4-A2)
                       "inventory": inventory,                                                                                             # what each path declares (V4-A2b)
                       "routes": {"internal_urls": dict(sorted(gate.INTERNAL_ROUTE_URLS.items())), "dynamic_prefixes": dict(sorted(gate.DYNAMIC_ROUTE_PREFIXES.items())), "route_class": dict(sorted(gate.ROUTE_CLASS.items())),
                                  "verb_pattern": gate._EXPORTISH.pattern, "verb_exempt": list(gate._EXPORTISH_EXEMPT),
                                  "route_table": {k: list(v) for k, v in sorted(route_classes.ROUTE_TABLE.items())}, "prefix_table": {k: list(v) for k, v in sorted(route_classes.PREFIX_TABLE.items())}},
                       "thresholds": {c: getattr(gate, c) for c in ("DISPLAY_MAX_POINTS", "DISPLAY_TOTAL_POINTS", "COLUMN_MIN_LEN", "BLOB_MIN_CHARS", "HEX_MIN_CHARS", "WALK_MAX_DEPTH", "WALK_MAX_NODES", "STAT_MAX_NODES", "STAT_MAX_TEXT")},   # round 8: what the display class and the default-deny measure
                       "display_limits": {k: list(v) for k, v in sorted(route_classes.DISPLAY_LIMITS.items())}, "tabular_keys": sorted(gate._TABULAR_KEYS),
                       "logic": _logic_digest_parts()}, sort_keys=True, separators=(",", ":"))                                                      # what each path declares (V4-A2b)
    return hashlib.sha256(blob.encode()).hexdigest()


@dataclass(frozen=True)
class StagedDecision:
    path_id: str
    gate_class: str
    owner_operations: tuple
    registry_operations: tuple
    datasets: tuple
    refusals: tuple
    would_refuse: bool
    internal_unscoped: bool = False
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def staged_decision(path_id: str, datasets=None) -> StagedDecision:
    """The decision a stage-5 gate would take for the path. Pure: records nothing, raises nothing for a refusal, has no override parameter."""
    p = gate._BY_ID.get(path_id)
    if p is None:
        return StagedDecision(path_id, "unknown", (), (), (), ({"dataset": "", "operation": "", "reason": "the path is not in the gate inventory: unknown is denied"},), True)
    cls, oops, rops = GATE_CLASS[path_id], PATH_OWNER_OPERATIONS.get(path_id, ()), required_registry_operations(path_id)
    ds = gate.floor_datasets(p, datasets)                                                           # declared datasets are a floor: a caller can add scope, never swap it (V2-G-D1)
    if cls == "not_provider_data":
        return StagedDecision(path_id, cls, oops, rops, ds, (), False, note="carries no provider data (vendored third-party code)")
    if not rops and not oops:
        return StagedDecision(path_id, cls, oops, rops, ds, (), False, note="performs no operation on data")
    refusals = []
    if not ds:
        if cls == "export":
            refusals.append({"dataset": "", "operation": ",".join(oops), "reason": "the datasets this export carries were not declared: scope unknown, so denied"})
        elif cls == "ingest":
            return StagedDecision(path_id, cls, oops, rops, ds, (), False, internal_unscoped=False,
                                  note="acquisition: allowed for local working use but NOT 'nothing leaves the tree': downloaders historically wrote into the git-tracked data/raw (repository bundling and redistribution concern). "
                                       "New acquisitions go to the ignored data/acquired (src/data/acquisition.py); a caller that names its datasets is evaluated for acquisition and retention")
        else:
            return StagedDecision(path_id, cls, oops, rops, ds, (), False, internal_unscoped=True,
                                  note="internal working state: datasets not declared, nothing leaves the working tree; PROPOSED stage-3 remediation awaiting independent verification (stage 4)")
    for key in ds:
        provider, _, dataset = str(key).partition("/")
        for o in oops:
            try:
                registry.owner_gate(o, provider, dataset)
            except (LicenceError, registry.RegistryError) as error:
                refusals.append({"dataset": key, "operation": o, "reason": str(error)})
    return StagedDecision(path_id, cls, oops, rops, ds, tuple(refusals), bool(refusals))


_COMMIT = re.compile(r"[0-9a-f]{40}")
_DATE = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})\Z")                                   # ASCII digits only
ACTIVATION_FIELDS = ("activated_on", "commit", "mode", "mapping_digest", "independent_verifier", "verification_report", "owner_approval_ref")
ACTIVATION_OPTIONAL = ("report_sha256",)         # round 9: the SHA-256 of the verification report's bytes; when present it must equal the file on disk AND the file at the activation commit
ACTIVATION_SCHEMA = {
    "activated_on": "ISO date the gate was ACTUALLY switched to enforce (never a planned date)",
    "commit": "40-hex git commit at which enforcement became the default",
    "mode": "'enforce'",
    "mapping_digest": "mapping_digest() value the independent verifier checked (a changed mapping needs a new verification)",
    "independent_verifier": "role or session of the verifier; must differ from every implementer of stages 2-3",
    "verification_report": "repository path of the stage-4 verification report",
    "owner_approval_ref": "reference to the owner's approval of activation (a gate that blocks existing workflows is an owner-visible change)",
}


_CONFUSABLE = {                       # an explicit table of lookalikes (Cyrillic and Greek) that fold onto the Latin letter they imitate
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0457": "i", "\u04cf": "l", "\u0458": "j", "\u0442": "t", "\u043a": "k",
    "\u043c": "m", "\u043d": "h", "\u0432": "b", "\u0455": "s", "\u0501": "d", "\u051b": "q", "\u051d": "w", "\u04bb": "h", "\u0491": "r",
    "\u03bf": "o", "\u03b9": "i", "\u03b1": "a", "\u03bd": "v", "\u03c1": "p", "\u03c4": "t", "\u03ba": "k", "\u03c5": "u", "\u03c7": "x", "\u03b5": "e", "\u03b2": "b", "\u03b7": "n", "\u03c9": "w", "\u03b3": "y",
    "\u0131": "i", "\u0269": "i", "\u026a": "i", "\u0251": "a", "\u01c0": "l", "\u0399": "i",
}


def _norm_identity(v: str) -> str:
    """The skeleton of an identity: NFKC-fold (fullwidth, ligature, mathematical-bold forms), drop format characters and combining marks, case-fold, fold the Cyrillic and Greek lookalikes in :data:`_CONFUSABLE` onto
    Latin, keep letters and digits only. A name that mixes Latin letters with Cyrillic or Greek letters is refused outright (a confusable-script spoof), not merely compared."""
    if not str(v).isascii():                                       # V5-A1: a verifier name is plain ASCII. Any other character (a Latin-script lookalike such as U+0261 or U+0142, a small capital, a hooked letter, a ligature, fullwidth, zero-width) is refused: no skeleton table can be complete
        raise GateStageError(f"the identity {v!r} contains non-ASCII characters: a verifier name must be plain ASCII (possible lookalike of an implementer name)")
    t = unicodedata.normalize("NFKC", str(v))
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if unicodedata.category(c) not in ("Cf", "Mn", "Me", "Cc"))
    t = unicodedata.normalize("NFKC", t).casefold()
    scripts = {("latin" if c.isascii() else unicodedata.name(c, "x").split(" ")[0].lower()) for c in t if c.isalpha()}
    if "latin" in scripts and scripts - {"latin"}:
        raise GateStageError(f"the identity {v!r} mixes scripts (Latin with {sorted(scripts - {'latin'})}): refused as a possible lookalike")
    t = "".join(_CONFUSABLE.get(c, c) for c in t)
    return re.sub(r"[^a-z0-9]", "", t)


class GitFailure(GateStageError):
    """git itself could not run (not installed, fork failure, timeout): a TRANSIENT condition, not a verdict on the record. The gate keeps the last validated decision for an unchanged record (V5-W3)."""


def _git(root: Path, *args: str) -> int:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=30).returncode
    except (OSError, subprocess.SubprocessError) as error:
        raise GitFailure(f"git could not be run ({type(error).__name__})") from None


def has_git(root: Path) -> bool:
    """A checkout has ``.git`` (a directory, or a file in a worktree). The shipped Docker image excludes it (``.dockerignore``): there the commit-ancestry checks cannot run (V5-W2, documented)."""
    return (Path(root) / ".git").exists()


def _commit_exists(commit: str, root: Path) -> bool:
    return _git(root, "cat-file", "-e", commit + "^{commit}") == 0


def _commit_is_ancestor_of_head(commit: str, root: Path) -> bool:
    """The commit at which enforcement became the default must be part of the history that is checked out, not a commit of another branch (V3-A5)."""
    return _git(root, "merge-base", "--is-ancestor", commit, "HEAD") == 0


def _generated_by_scripts(root: Path) -> set:
    """Repository paths that a script under ``scripts/`` names as something it WRITES or generates: such a file is the implementer's own output (V4-A3)."""
    out = set()
    for f in sorted((root / "scripts").glob("*.py")) if (root / "scripts").is_dir() else []:
        text = f.read_text(encoding="utf-8", errors="ignore")
        out |= {m.group(0) for m in re.finditer(r"(?:docs|reports|tracking|reports/[a-z_]+)/[A-Za-z0-9_./\-]+\.(?:md|json|csv|txt)", text)}
    return out


_VERDICT_LINE = re.compile(r"(?m)^\s*(?:#+\s*)?(?:Result\s*:\s*)?STAGE 4 (PASS|FAIL)\s*$")
MAX_RECORD_BYTES = 64 * 1024                                                                       # R8-C2: a record is a few hundred bytes; a larger file is invalid and is not read


def _mounted_inside_repository(base: Path, directory: Path) -> bool:
    """R8-C3: True when ``directory`` (below the repository root) is a mount point of any kind, a bind mount included (read from /proc/self/mountinfo), or lives on another device than the root."""
    real = os.path.realpath(directory)
    try:
        if os.stat(real).st_dev != os.stat(os.path.realpath(base)).st_dev:
            return True
    except OSError:
        return True
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) > 4 and os.path.realpath(parts[4].encode().decode("unicode_escape")) == real:
                    return True
    except OSError:
        pass                                                               # no /proc (not Linux): only the device comparison above applies
    return False


def validate_activation_record(rec: dict, implementers=("gate-stage-implementer",), root=None, today=None) -> dict:
    """Schema and consistency check of a stage-5 record. It validates; it does not activate anything. ``activated_on`` must be a real ASCII calendar date that is not in the future (the record holds the ACTUAL
    date), ``commit`` must be a commit of the repository at ``root`` AND an ancestor of its HEAD, ``verification_report`` an existing regular file inside the repository (a symlink is refused, the resolved path must stay
    inside ``root``) that CITES the mapping digest it verified, ``owner_approval_ref`` a non-blank reference, and the verifier a non-empty identity that differs from every implementer after Unicode compatibility folding,
    case, whitespace, format characters and punctuation are removed."""
    root = Path(root or ROOT)
    if not isinstance(rec, dict):
        raise GateStageError("an activation record is a JSON object")
    extra, missing = set(rec) - set(ACTIVATION_FIELDS) - set(ACTIVATION_OPTIONAL), [f for f in ACTIVATION_FIELDS if not rec.get(f)]
    if extra or missing:
        raise GateStageError(f"activation record fields: missing {missing}, unexpected {sorted(extra)}")
    m = _DATE.match(rec["activated_on"]) if isinstance(rec["activated_on"], str) else None
    if not m:
        raise GateStageError("activated_on must be an ISO date")
    try:
        day = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))                                  # calendar-validated without a free-text parser
    except ValueError:
        raise GateStageError("activated_on is not a real calendar date") from None
    if day > (parse_time(today, "today", GateStageError).date() if today is not None else datetime.now(timezone.utc).date()):
        raise GateStageError("activated_on is in the future: the record holds the actual activation date")
    if not isinstance(rec["commit"], str) or not _COMMIT.fullmatch(rec["commit"]):
        raise GateStageError("commit must be a 40-hex git commit")
    if rec["mode"] != "enforce":
        raise GateStageError("mode must be 'enforce'")
    if rec["mapping_digest"] != mapping_digest():
        raise GateStageError("mapping_digest does not match the current mapping: the mapping changed after verification")
    if not isinstance(rec["owner_approval_ref"], str) or not re.search(r"[A-Za-z0-9]", rec["owner_approval_ref"]):
        raise GateStageError("owner_approval_ref must be a non-blank reference to the owner's approval")
    ver = rec["independent_verifier"]
    if not isinstance(ver, str) or not _norm_identity(ver) or _norm_identity(ver) in {_norm_identity(i) for i in implementers} or ver.strip().casefold() in {i.strip().casefold() for i in implementers}:
        raise GateStageError("the verifier must be a non-empty identity independent of the implementer")
    git = has_git(root)
    if git:
        if not _commit_exists(rec["commit"], root):
            raise GateStageError("commit is not a commit of this repository")
        if not _commit_is_ancestor_of_head(rec["commit"], root):
            raise GateStageError("commit is not an ancestor of HEAD: it must be part of the checked-out history")
    rp = rec["verification_report"]
    if not isinstance(rp, str) or Path(rp).is_absolute() or ".." in Path(rp).parts or "\\" in rp:
        raise GateStageError("verification_report must be a relative path inside the repository")
    target = root / rp
    try:
        inside = target.resolve(strict=True).is_relative_to(root.resolve())
    except (OSError, RuntimeError):
        inside = False
    if target.is_symlink() or any(q.is_symlink() for q in target.parents if q != root and root in q.parents) or not inside or not target.is_file():
        raise GateStageError("verification_report must be an existing regular file inside the repository (no symlink)")
    try:
        working = target.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        raise GateStageError("verification_report cannot be read") from None
    if rec["mapping_digest"] not in working:
        raise GateStageError("verification_report does not cite the mapping digest it verified")
    if git and _git(root, "ls-files", "--error-unmatch", "--", rp) != 0:
        raise GateStageError("verification_report is not tracked by git: an untracked file is part of no recorded history")                  # V4-A6
    if git and _git(root, "cat-file", "-e", f"{rec['commit']}:{rp}") != 0:
        raise GateStageError("the activation commit does not contain the verification report: the report must be committed at or before the activation commit")   # V4-A5
    if rp.replace("\\", "/") in _generated_by_scripts(root):
        raise GateStageError("verification_report is generated by a script of the repository (the implementer's own tooling), so it is not an independent verification")   # V4-A3
    if not git:
        text = working                      # no .git (the Docker image): the recorded commit hash and the report's digest and Verifier line are all that can be checked; the ancestry is NOT (documented limitation)
    else:
        try:
            text = subprocess.run(["git", "show", f"{rec['commit']}:{rp}"], cwd=root, capture_output=True, timeout=30, check=True).stdout.decode("utf-8", errors="ignore")
        except subprocess.CalledProcessError:
            raise GateStageError("verification_report cannot be read at the activation commit") from None
        except (OSError, subprocess.SubprocessError) as error:
            raise GitFailure(f"git could not be run ({type(error).__name__})") from None
    if rec["mapping_digest"] not in text:
        raise GateStageError("verification_report does not cite the mapping digest it verified")
    named = [m.group(1) for m in re.finditer(r"(?im)^\s*verifier\s*:\s*(.+?)\s*$", text)]                                                       # V4-A4: the report names its verifier
    if not named or any(_norm_identity(n) != _norm_identity(ver) for n in named):
        raise GateStageError("verification_report must carry a 'Verifier: <name>' line that names the recorded independent_verifier (and nobody else)")
    if re.search(r"(?im)^.*stage\s*4\W*fail.*$", text) or re.search(r"(?im)^.*stage\s*4\W*fail.*$", working):
        raise GateStageError("verification_report contains a 'STAGE 4 FAIL' line in some spelling: a report that records a failure anywhere is no verification")                    # R9: any spelling, anywhere
    if git:
        try:
            disk = target.read_bytes()
        except OSError:
            raise GateStageError("verification_report cannot be read") from None
        if disk != text.encode("utf-8", errors="ignore") and disk.decode("utf-8", errors="ignore") != text:
            raise GateStageError("the verification report on disk differs from the report at the activation commit: a report edited after activation does not stand")           # R9
    if "report_sha256" in rec:
        try:
            on_disk = hashlib.sha256(target.read_bytes()).hexdigest()
        except OSError:
            raise GateStageError("verification_report cannot be read") from None
        if rec["report_sha256"] != on_disk or (git and hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest() != on_disk and rec["report_sha256"] != hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()):
            raise GateStageError("report_sha256 does not match the verification report")
    verdicts = [m.group(1) for m in _VERDICT_LINE.finditer(text)]                                                                                  # R8-V1: the report's own conclusion must be exactly 'STAGE 4 PASS'
    last = next((x.strip() for x in reversed(text.splitlines()) if x.strip()), "")
    if last != "STAGE 4 PASS" or any(v != "PASS" for v in verdicts):
        raise GateStageError("verification_report must end with the verdict line 'STAGE 4 PASS' and contain no 'STAGE 4 FAIL' verdict: a failing or undecided report is no verification")
    return dict(rec)


def _no_duplicate_keys(pairs):
    """``json.loads`` hook (V6-V1): a record with a repeated key has two meanings for one field, so it is invalid (the web server's own request parser refuses duplicate keys too)."""
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r} in the activation record")
        out[k] = v
    return out


def activation_state(root=None) -> dict:
    """The state of ``config/gate_activation.json``. ``present`` is whether the file exists AT ALL; ``active`` is True only when a valid record validates. A present record that does not validate is ``present: True, active: False``:
    :func:`gate.current_mode` then fails CLOSED (V5-W2), it never returns to shadow. ``transient`` marks a failure of git itself (V5-W3), where the gate keeps its last validated decision for an unchanged record."""
    path = Path(root or ROOT) / ACTIVATION_FILE
    if not os.path.lexists(path):
        base = Path(root or ROOT)
        if has_git(base):
            try:                                                      # V6-W1: a record that git TRACKS (HEAD or index) but that is missing from the working tree is a damaged record, not a deactivation
                tracked = _git(base, "cat-file", "-e", "HEAD:" + str(ACTIVATION_FILE)) == 0 or _git(base, "ls-files", "--error-unmatch", "--", str(ACTIVATION_FILE)) == 0
            except GitFailure as error:
                return {"active": False, "present": True, "transient": True, "reason": f"the activation record is missing and git could not say whether it is tracked: {error}", "record": None, "schema": ACTIVATION_SCHEMA}
            if tracked:
                return {"active": False, "present": True, "transient": False, "reason": "the activation record is tracked by git (HEAD or index) but missing from the working tree: a damaged record, not a deactivation; restore it (git checkout) or remove it in a commit", "record": None, "schema": ACTIVATION_SCHEMA}
        return {"active": False, "present": False, "transient": False, "reason": "no activation record: stage 4 (independent verification) and stage 5 have not happened", "record": None, "schema": ACTIVATION_SCHEMA}
    try:
        if path.is_symlink() or not path.is_file():
            raise GateStageError("the activation record must be a regular file")
        base_real = Path(os.path.realpath(Path(root or ROOT)))                  # R7-C1: no directory between the repository root and the record may be a link, and the record must live inside the repository
        cur = Path(root or ROOT)
        for part in ACTIVATION_FILE.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise GateStageError(f"{part}/ is a symlink: the activation record must live inside the repository")
        if not Path(os.path.realpath(path)).is_relative_to(base_real):
            raise GateStageError("the activation record resolves outside the repository")
        if _mounted_inside_repository(Path(root or ROOT), path.parent):
            raise GateStageError("config/ is a mount point or lives on another device than the repository: the activation record must live inside the repository")
        if path.stat().st_size > MAX_RECORD_BYTES:
            raise GateStageError(f"the activation record is larger than {MAX_RECORD_BYTES} bytes: it is not read")
        with open(path, "rb") as fh:
            raw = fh.read(MAX_RECORD_BYTES + 1)
        if len(raw) > MAX_RECORD_BYTES:
            raise GateStageError(f"the activation record is larger than {MAX_RECORD_BYTES} bytes: it is not read")
        rec = validate_activation_record(json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys), root=root or ROOT)
    except GitFailure as error:
        return {"active": False, "present": True, "transient": True, "reason": f"activation record could not be validated now: {error}", "record": None, "schema": ACTIVATION_SCHEMA}
    except (ValueError, OSError, RecursionError) as error:
        return {"active": False, "present": True, "transient": False, "reason": f"activation record invalid: {error}", "record": None, "schema": ACTIVATION_SCHEMA}
    return {"active": True, "present": True, "transient": False, "reason": "valid record", "record": rec, "schema": ACTIVATION_SCHEMA}


def enforcement_coverage() -> dict:
    """Where each inventoried path is enforced (V5-R2): ``runtime`` (the server refuses before the handler, or the library function calls the registry gate), ``commit_time`` (no code path to hook: a tracked file, a packaged file or a
    generated report; the stage-5 verification report must name the path and the owner accepts or remediates it, see ``tests/test_verify_phase2_gatestage5.py``) or ``none`` (not an export: internal workflows and acquisition)."""
    out = {}
    for p in gate.PATHS:
        cls = GATE_CLASS[p.id]
        if p.kind == "route":
            out[p.id] = {"layer": "runtime", "why": "the web server calls route_precheck before the handler and route_guard after it (inventoried URL, or a dynamic lab prefix)"}
        elif p.id == "bundle.rawstore_export":
            out[p.id] = {"layer": "runtime", "why": "RawStore.export_bundle calls registry.licence_gate('redistribution') for every selected record"}
        elif cls != "export":
            out[p.id] = {"layer": "none", "why": f"class {cls}: not an export, so the gate has nothing to refuse (internal use must work, amendment A2-001)"}
        elif p.kind in ("report", "script", "committed_data", "package_data"):
            out[p.id] = {"layer": "commit_time", "why": "a file written by a script or tracked in the repository: there is no request to refuse; the check is the stage-5 report naming it and the data_raw_inventory guard"}
        else:
            out[p.id] = {"layer": "none", "why": "a browser-side download of data already shown to the operator, or an API (check_bundle) that no code calls: no server hook exists"}
    return out


def report() -> dict:
    mv = mapping_verification()
    decisions = {p.id: staged_decision(p.id).as_dict() for p in gate.PATHS}
    return {"stages": [dict(s) for s in STAGES], "owner_acceptance": list(OWNER_ACCEPTANCE), "activation": activation_state(), "mapping": mv, "decisions": decisions, "enforcement_coverage": enforcement_coverage(),
            "summary": {"paths": len(decisions), "would_refuse": sum(d["would_refuse"] for d in decisions.values()), "internal_unscoped_allowed": sum(d["internal_unscoped"] for d in decisions.values()),
                        "not_provider_data": sum(d["gate_class"] == "not_provider_data" for d in decisions.values())}}


if __name__ == "__main__":
    import sys

    sys.stdout.write(json.dumps(report()["summary"], indent=1) + "\n")                  # the command-line summary: a stream write, not a library print
