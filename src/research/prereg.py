"""Prospective-holdout pre-registration: immutable hashes, the freeze record, the verifier and the consumed-holdout classification (owner decision 4, Dec 22 2026).

What this module is. A *plan* (``docs/preregistration/<id>.plan.json`` plus its prose ``<id>.md``) says, before any outcome of the holdout exists, what will be tested and how. ``freeze_plan`` computes
SHA-256 digests over the plan text, the plan content, the dataset specification, the configuration, the model specification and the code (git commit and the content of the declared code files) and
returns a *freeze record*; ``verify_plan`` recomputes every digest and refuses a plan whose digests or freeze timestamp do not match, whose holdout would start before (or on) the freeze, that has a
hand-picked start date, that is not prospective, or that reuses the consumed holdout.

What it is not. A hash proves that the files have not changed since the digest was computed; it does not prove WHEN the digest was computed. The freeze time is whatever the operator records, so the
protocol also requires the freeze record to be committed to git and the commit hash recorded outside this repository's working tree (the owner's approval record); that is an operational control, stated
in the plan, not a property of this code. Nothing here reads a price, a return or any outcome.

The consumed NVDA/MU holdout is classified in ``docs/preregistration/consumed_holdouts.json``: ``classify_use`` refuses any confirmatory use of an asset and period that it covers and permits only
explicitly labelled ``retrospective`` or ``exploratory`` use.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pandas as pd

from ..instruments.calendars import get_calendar
from ..utils.timeparse import parse_time, utc_clock_timestamp

ROOT = Path(__file__).resolve().parents[2]
PREREG_DIR = ROOT / "docs" / "preregistration"
CONSUMED_PATH = PREREG_DIR / "consumed_holdouts.json"
SCHEMA = "prereg-v1"
STATUSES = ("draft", "awaiting_owner_approval", "frozen", "consumed", "aborted")
PURPOSES_ALLOWED_ON_CONSUMED = ("retrospective", "exploratory")
PURPOSES = ("confirmatory", "prospective_confirmatory") + PURPOSES_ALLOWED_ON_CONSUMED
VOLATILE_KEYS = ("status", "status_note", "approval")                       # excluded from the content digest: they change when the plan moves along, its content does not
REQUIRED_FIELDS = (
    "plan_id", "schema", "version", "status", "evidence_kind", "hypothesis", "endpoints", "universe", "subgroup", "periods", "holdout", "model_spec", "features", "targets", "benchmarks",
    "hyperparameter_selection", "freeze_policy", "data_availability", "purging_embargo", "costs", "statistical_tests", "dependence", "multiplicity", "power", "acceptance_criteria", "stopping_rules",
    "access_controls", "consumption_policy", "reproducibility", "dataset_spec", "configuration", "code_paths", "consumed_holdout_ref", "references",
)
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")


class PreregError(ValueError):
    """A plan, freeze record or use of a holdout breaks the protocol."""


class ConsumedHoldoutError(PreregError):
    """A confirmatory use of a holdout that was already consumed."""


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- hashing
def canonical_bytes(obj) -> bytes:
    """Deterministic UTF-8 JSON: sorted keys, no whitespace, non-ASCII kept, NaN refused."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_canonical(obj) -> str:
    return sha256_hex(canonical_bytes(obj))


def load_plan(path) -> dict:
    p = Path(path)
    try:
        plan = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PreregError(f"cannot read the plan {p}: {exc}") from exc
    if not isinstance(plan, dict):
        raise PreregError("the plan must be a JSON object")
    return plan


def plan_content(plan: dict) -> dict:
    """The plan without the keys that legitimately change as it moves from draft to approved (status, status note, approval record)."""
    return {k: v for k, v in plan.items() if k not in VOLATILE_KEYS}


def _git(*args: str, root: Path = ROOT) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PreregError(f"git {' '.join(args)} failed: {exc}") from exc
    return out.stdout.strip()


def code_digest(paths, root: Path = ROOT) -> dict:
    """Digest of the declared code files (path -> sha256 of the bytes) and of the sorted listing. A missing file is an error: the plan may not name code that does not exist."""
    files = {}
    for rel in sorted(paths):
        p = (root / rel).resolve()
        if root.resolve() not in p.parents and p != root.resolve():
            raise PreregError(f"code path {rel!r} lies outside the repository")
        if not p.is_file():
            raise PreregError(f"code path {rel!r} does not exist")
        files[rel] = sha256_hex(p.read_bytes())
    return {"files": files, "digest": sha256_canonical(files)}


def compute_hashes(plan: dict, plan_text: bytes, root: Path = ROOT, commit: str | None = None) -> dict:
    """Every digest the freeze record carries. ``commit`` defaults to the repository's HEAD; the working tree must be clean for the declared code paths (checked by ``freeze_plan``)."""
    for key in ("dataset_spec", "configuration", "model_spec", "code_paths"):
        if key not in plan:
            raise PreregError(f"the plan has no {key!r}")
    code = code_digest(plan["code_paths"], root)
    return {"plan_text_sha256": sha256_hex(plan_text), "plan_content_sha256": sha256_canonical(plan_content(plan)),
            "dataset_spec_sha256": sha256_canonical(plan["dataset_spec"]), "configuration_sha256": sha256_canonical(plan["configuration"]),
            "model_spec_sha256": sha256_canonical(plan["model_spec"]), "code_files_sha256": code["digest"], "code_files": code["files"],
            "code_commit": commit if commit is not None else _git("rev-parse", "HEAD", root=root)}


def record_digest(record: dict) -> str:
    """Digest of the freeze record itself (everything but ``record_sha256``)."""
    return sha256_canonical({k: v for k, v in record.items() if k != "record_sha256"})


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- holdout start
def _instant(x, name: str, naive_clock: str) -> pd.Timestamp:
    """A boundary instant as a naive-UTC Timestamp: a zone-less clock text is refused (``naive_clock="utc"`` reads it as UTC, explicit legacy), an offset text is converted to UTC, a date-only text is midnight UTC."""
    if naive_clock not in ("refuse", "utc"):
        raise PreregError("naive_clock must be 'refuse' or 'utc'")
    if isinstance(x, str):
        return utc_clock_timestamp(x, name, PreregError, naive_clock=naive_clock)
    return parse_time(x, name)


def _covered_end(h: dict) -> pd.Timestamp:
    """The EXCLUSIVE end of a consumed window: ``covers_through`` is a day, and every instant of that day is covered (the next midnight is the first instant after it)."""
    return parse_time(h["covers_through"], "covers_through").normalize() + pd.Timedelta(days=1)


def holdout_start_from_freeze(frozen_at, embargo_sessions: int, calendar: str = "US", naive_clock: str = "refuse") -> pd.Timestamp:
    """The first session that is strictly after the freeze date and at least ``embargo_sessions`` further sessions on: ``add_business_days(next_session_after(freeze date), embargo_sessions)``.

    The start is a function of the freeze time and the embargo only (never of any data): a freeze on a Friday with a 5-session embargo starts the holdout on the sixth session after that Friday."""
    t = _instant(frozen_at, "frozen_at", naive_clock)                                   # the freeze instant fixes the first holdout session: a zone-less clock time is refused (naive_clock="utc" is the explicit legacy policy)
    if isinstance(embargo_sessions, bool) or not isinstance(embargo_sessions, int) or not 0 <= embargo_sessions <= 60:
        raise PreregError("embargo_sessions must be a whole number of sessions between 0 and 60")
    cal = get_calendar(calendar)
    first = cal.next_business_day(t.normalize(), include_self=False)                 # strictly after the freeze day
    return parse_time(cal.add_business_days(first, embargo_sessions), "holdout_start").normalize()


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- consumed holdouts
def load_consumed(path=CONSUMED_PATH) -> dict:
    try:
        reg = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PreregError(f"the consumed-holdout classification cannot be read ({path}): {exc}; refusing every confirmatory use") from exc
    if reg.get("schema") != "consumed-holdouts-v1" or not isinstance(reg.get("holdouts"), list) or not reg["holdouts"]:
        raise PreregError("the consumed-holdout classification is malformed; refusing every confirmatory use")
    return reg


def classify_use(assets, use_start, use_end, purpose: str, registry: dict | None = None, naive_clock: str = "refuse") -> dict:
    """Classify a proposed use of ``assets`` over ``[use_start, use_end]`` for ``purpose``.

    A confirmatory purpose on any asset and period that a consumed holdout covers raises :class:`ConsumedHoldoutError`. ``retrospective`` and ``exploratory`` are allowed and returned with the
    mandatory label; nothing else is accepted (an unknown purpose is an error, not a default)."""
    if purpose not in PURPOSES:
        raise PreregError(f"purpose must be one of {list(PURPOSES)}")
    if isinstance(assets, str) or not hasattr(assets, "__iter__"):
        raise PreregError("assets must be a list of tickers")
    assets = {str(a).strip().upper() for a in assets}
    if not assets or "" in assets:
        raise PreregError("name at least one asset")
    s, e = _instant(use_start, "use_start", naive_clock), _instant(use_end, "use_end", naive_clock)
    if e < s:
        raise PreregError("use_end is before use_start")
    reg = registry if registry is not None else load_consumed()
    hits = []
    for h in reg["holdouts"]:
        if not assets & set(h["assets"]):
            continue
        if s < _covered_end(h) and e >= parse_time(h["covers_from"], "covers_from"):
            hits.append(h["holdout_id"])
    if hits and purpose not in PURPOSES_ALLOWED_ON_CONSUMED:
        raise ConsumedHoldoutError(f"{sorted(hits)} is permanently consumed: no confirmatory use of these assets in this period; only explicitly labelled retrospective or exploratory analysis is permitted")
    label = None if not hits else f"{purpose}: uses a consumed holdout ({', '.join(sorted(hits))}); not confirmatory evidence"
    return {"consumed_overlap": sorted(hits), "purpose": purpose, "required_label": label, "allowed": True}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- verification
def _check(out: list, name: str, ok: bool, detail: str) -> bool:
    out.append({"check": name, "ok": bool(ok), "detail": detail})
    return bool(ok)


def verify_plan(plan_path, freeze_path=None, text_path=None, as_of=None, root: Path = ROOT, check_git: bool = True, consumed_path=CONSUMED_PATH) -> dict:
    """Recompute and compare. ``ok`` is True only if every check passed. An unfrozen plan (draft or awaiting approval, no freeze record) can pass the structural checks; its report says ``frozen: False``.

    ``as_of`` caps the 'freeze is not in the future' check (default: the freeze record is not compared with a clock, so a test is deterministic)."""
    checks: list[dict] = []
    t_cap = None if as_of is None else parse_time(as_of, "as_of")
    plan = load_plan(plan_path)
    pp = Path(plan_path)
    text_path = Path(text_path) if text_path else pp.with_suffix("").with_suffix(".md") if pp.name.endswith(".plan.json") else pp.with_suffix(".md")
    missing = [k for k in REQUIRED_FIELDS if k not in plan]
    _check(checks, "required fields present", not missing, f"missing: {missing}" if missing else f"{len(REQUIRED_FIELDS)} fields")
    if missing:
        return {"ok": False, "frozen": False, "status": plan.get("status"), "checks": checks}
    _check(checks, "schema", plan["schema"] == SCHEMA, f"schema {plan['schema']!r}")
    _check(checks, "status is known", plan["status"] in STATUSES, f"status {plan['status']!r}")
    _check(checks, "evidence kind is prospective", plan["evidence_kind"] == "prospective", f"evidence_kind {plan['evidence_kind']!r}")
    hold = plan["holdout"]
    _check(checks, "no hand-picked holdout date in the plan", not any(k in hold for k in ("start_date", "end_date", "start", "end", "dates")),
           "the start is a rule of the freeze time (holdout.start_rule); a literal date in the plan is refused")
    rule = hold.get("start_rule", {})
    _check(checks, "start rule is a function of the freeze time", rule.get("type") == "first_session_after_freeze_plus_embargo" and isinstance(rule.get("embargo_sessions"), int) and not isinstance(rule.get("embargo_sessions"), bool),
           f"start_rule {rule}")
    _check(checks, "plan does not reuse the consumed holdout", plan["consumed_holdout_ref"].get("reuses_consumed") is False and hold.get("reuses_consumed") is False, "reuses_consumed must be false in holdout and consumed_holdout_ref")
    reg = None
    try:
        reg = load_consumed(consumed_path)
        _check(checks, "consumed classification readable", True, f"{len(reg['holdouts'])} consumed holdout(s) classified")
        ids = {h["holdout_id"] for h in reg["holdouts"]}
        _check(checks, "consumed holdout is the one referenced", plan["consumed_holdout_ref"].get("holdout_id") in ids, f"ref {plan['consumed_holdout_ref'].get('holdout_id')!r}")
        _check(checks, "every consumed holdout is classified as consumed and unavailable", all(h.get("status") == "consumed" and h.get("confirmatory_use") == "forbidden" for h in reg["holdouts"]), "status=consumed, confirmatory_use=forbidden")
    except PreregError as exc:
        _check(checks, "consumed classification readable", False, str(exc))
    try:
        text = Path(text_path).read_bytes()
    except OSError as exc:
        text = None
        _check(checks, "plan text readable", False, str(exc))
    frozen = freeze_path is not None and Path(freeze_path).exists()
    if plan["status"] in ("frozen", "consumed") and not frozen:
        _check(checks, "a frozen plan has a freeze record", False, f"status {plan['status']!r} but no freeze record at {freeze_path}")
    if not frozen:
        ok = all(c["ok"] for c in checks) and plan["status"] in ("draft", "awaiting_owner_approval")
        if plan["status"] not in ("draft", "awaiting_owner_approval"):
            ok = False
        return {"ok": ok, "frozen": False, "status": plan["status"], "checks": checks, "note": "not frozen: nothing may be run on the holdout; the hash checks apply once a freeze record exists"}
    try:
        rec = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _check(checks, "freeze record readable", False, str(exc))
        return {"ok": False, "frozen": True, "status": plan["status"], "checks": checks}
    _check(checks, "freeze record self-digest", rec.get("record_sha256") == record_digest(rec), "record_sha256 recomputed")
    _check(checks, "freeze plan id matches", rec.get("plan_id") == plan["plan_id"], f"{rec.get('plan_id')!r} vs {plan['plan_id']!r}")
    _check(checks, "plan status is frozen or consumed", plan["status"] in ("frozen", "consumed"), f"status {plan['status']!r}")
    try:
        now = compute_hashes(plan, text or b"", root, commit=rec.get("hashes", {}).get("code_commit"))
    except PreregError as exc:
        _check(checks, "hashes recomputable", False, str(exc))
        return {"ok": False, "frozen": True, "status": plan["status"], "checks": checks}
    for k in ("plan_text_sha256", "plan_content_sha256", "dataset_spec_sha256", "configuration_sha256", "model_spec_sha256", "code_files_sha256"):
        _check(checks, f"{k} matches", HEX64.fullmatch(str(rec.get("hashes", {}).get(k, ""))) is not None and rec["hashes"][k] == now[k], f"recorded {str(rec.get('hashes', {}).get(k))[:16]}... recomputed {now[k][:16]}...")
    if plan["freeze_policy"].get("require_model_artifact_hash"):
        _check(checks, "model artifact digest recorded", HEX64.fullmatch(str(rec.get("hashes", {}).get("model_artifact_sha256", ""))) is not None, "model_artifact_sha256 is a sha256 hex digest")
    commit = str(rec.get("hashes", {}).get("code_commit", ""))
    _check(checks, "code commit is a full git hash", HEX40.fullmatch(commit) is not None, commit)
    if check_git and HEX40.fullmatch(commit):
        try:
            _git("cat-file", "-e", commit + "^{commit}", root=root)
            _check(checks, "code commit exists in the repository", True, commit[:12])
        except PreregError as exc:
            _check(checks, "code commit exists in the repository", False, str(exc))
    try:
        t_freeze = parse_time(rec.get("frozen_at"), "frozen_at")
        t_start = parse_time(rec.get("holdout_start"), "holdout_start")
    except ValueError as exc:
        _check(checks, "freeze timestamps parse", False, str(exc))
        return {"ok": False, "frozen": True, "status": plan["status"], "checks": checks}
    _check(checks, "freeze time is not in the future", t_cap is None or t_freeze <= t_cap, f"frozen_at {t_freeze}")
    _check(checks, "holdout starts strictly after the freeze", t_start.normalize() > t_freeze.normalize(), f"freeze {t_freeze.date()}, start {t_start.date()}")
    expected = holdout_start_from_freeze(t_freeze, rule.get("embargo_sessions", 0), rec.get("calendar", "US"))
    _check(checks, "holdout start equals the rule applied to the freeze time", t_start.normalize() == expected, f"expected {expected.date()}, recorded {t_start.date()}")
    appr = rec.get("approval") or {}
    _check(checks, "owner approval recorded before the freeze", bool(appr.get("approved_by")) and appr.get("approved_plan_text_sha256") == rec.get("hashes", {}).get("plan_text_sha256")
           and "approved_at" in appr and parse_time(appr["approved_at"], "approved_at") <= t_freeze, "approved_by, approved_at <= frozen_at, approved text digest equals the frozen text digest")
    if reg is not None:
        clashes = []
        for h in reg["holdouts"]:
            if t_start < _covered_end(h):
                clashes.append(h["holdout_id"])
        _check(checks, "holdout does not overlap a consumed holdout", not clashes, f"overlaps {clashes}" if clashes else "starts after every consumed window")
    return {"ok": all(c["ok"] for c in checks), "frozen": True, "status": plan["status"], "checks": checks}


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- freeze
def freeze_plan(plan_path, frozen_at, approval: dict, text_path=None, root: Path = ROOT, calendar: str = "US", universe_at_freeze=None, require_clean_code: bool = True, model_artifact_sha256: str | None = None, naive_clock: str = "refuse") -> dict:
    """Build the freeze record. NEVER called by this repository's automation: the owner runs ``scripts/preregistration_freeze.py`` after approving the plan.

    Refuses: a plan that does not verify structurally, an approval that is missing or approves different text, a freeze time in the future of ``frozen_at`` for the approval, uncommitted changes to the
    declared code paths (the recorded commit must contain exactly the code that is hashed)."""
    t_freeze = _instant(frozen_at, "frozen_at", naive_clock)                           # the freeze instant is written into the record and fixes the holdout start: a zone-less clock time is refused
    pp = Path(plan_path)
    text_path = Path(text_path) if text_path else pp.with_suffix("").with_suffix(".md") if pp.name.endswith(".plan.json") else pp.with_suffix(".md")
    plan = load_plan(pp)
    struct = verify_plan(pp, None, text_path, root=root)
    bad = [c for c in struct["checks"] if not c["ok"]]
    if bad:
        raise PreregError("the plan does not pass the structural checks: " + "; ".join(f"{c['check']} ({c['detail']})" for c in bad))
    if plan["status"] != "awaiting_owner_approval":
        raise PreregError(f"only a plan with status 'awaiting_owner_approval' can be frozen, not {plan['status']!r}")
    if not isinstance(approval, dict) or not approval.get("approved_by") or "approved_at" not in approval:
        raise PreregError("an approval record with approved_by and approved_at is required")
    if _instant(approval["approved_at"], "approved_at", naive_clock) > t_freeze:
        raise PreregError("the approval is later than the freeze")
    text = text_path.read_bytes()
    hashes = compute_hashes(plan, text, root)
    if approval.get("approved_plan_text_sha256") != hashes["plan_text_sha256"]:
        raise PreregError("the approval names a different plan text digest than the file being frozen")
    if require_clean_code:
        rels = list(plan["code_paths"]) + [os.path.relpath(text_path.resolve(), root.resolve()), os.path.relpath(pp.resolve(), root.resolve())]
        dirty = _git("status", "--porcelain", "--", *rels, root=root)
        if dirty:
            raise PreregError("the declared code paths or the plan files have uncommitted changes; commit them first so that the recorded commit contains what is hashed:\n" + dirty)
    if plan["freeze_policy"].get("require_model_artifact_hash") and (not isinstance(model_artifact_sha256, str) or HEX64.fullmatch(model_artifact_sha256) is None):
        raise PreregError("the plan requires the sha256 of the fitted model artifact (model_artifact_sha256) at the freeze")
    if model_artifact_sha256 is not None:
        hashes["model_artifact_sha256"] = model_artifact_sha256
    start = holdout_start_from_freeze(t_freeze, plan["holdout"]["start_rule"]["embargo_sessions"], calendar)
    rec = {"schema": SCHEMA, "plan_id": plan["plan_id"], "frozen_at": t_freeze.strftime("%Y-%m-%dT%H:%M:%SZ"), "calendar": calendar, "holdout_start": str(start.date()), "hashes": hashes,
           "approval": dict(approval), "universe_at_freeze": sorted(universe_at_freeze) if universe_at_freeze else None}
    rec["record_sha256"] = record_digest(rec)
    return rec
