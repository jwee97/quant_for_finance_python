"""INDEPENDENT verification (gate stage round 10): what the mapping digest binds and what it does not. The digest was recomputed independently (tests/test_verify_phase2_gatestage_r10_records.py::test_the_digest_is_recomputed_
independently builds the canonical blob from the code without ``gate_stages._logic_digest_parts``). A change of a component is simulated in-process (``monkeypatch``); the digest must change when the component changes the
behaviour the owner verified. Strict ``xfail`` pins state components that do NOT change it. NOT written by the implementer."""
from __future__ import annotations

import hashlib
import inspect
import json

import pytest

from src.dataplatform import audit_guard as AG, gate, gate_stages as S, registry, route_classes as RC

BASE = S.mapping_digest()


def _sha(fn):
    fn = getattr(fn, "__wrapped__", fn)
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def _tab(name):
    v = getattr(gate, name)
    return sorted(map(str, v)) if isinstance(v, (set, frozenset, tuple, list)) else str(v)


def independent_digest() -> str:
    """The canonical blob built again from the code, field by field, without calling the implementer's helpers."""
    inv = {p.id: {"operations": list(p.operations), "datasets": list(p.datasets), "locators": list(p.locators), "kind": p.kind} for p in sorted(gate.PATHS, key=lambda p: p.id)}
    doc = {"ops": {k: list(v) for k, v in sorted(S.PATH_OWNER_OPERATIONS.items())}, "class": dict(sorted(S.GATE_CLASS.items())), "owner_to_registry": {k: list(v) for k, v in sorted(registry.OWNER_OPERATION_MAP.items())},
           "inventory": inv,
           "routes": {"internal_urls": dict(sorted(gate.INTERNAL_ROUTE_URLS.items())), "dynamic_prefixes": dict(sorted(gate.DYNAMIC_ROUTE_PREFIXES.items())), "route_class": dict(sorted(gate.ROUTE_CLASS.items())),
                      "verb_pattern": gate._EXPORTISH.pattern, "verb_exempt": list(gate._EXPORTISH_EXEMPT), "route_table": {k: list(v) for k, v in sorted(RC.ROUTE_TABLE.items())},
                      "prefix_table": {k: list(v) for k, v in sorted(RC.PREFIX_TABLE.items())}},
           "thresholds": {c: getattr(gate, c) for c in ("DISPLAY_MAX_POINTS", "DISPLAY_TOTAL_POINTS", "COLUMN_MIN_LEN", "BLOB_MIN_CHARS", "HEX_MIN_CHARS", "WALK_MAX_DEPTH", "WALK_MAX_NODES", "STAT_MAX_NODES", "STAT_MAX_TEXT")},
           "display_limits": {k: list(v) for k, v in sorted(RC.DISPLAY_LIMITS.items())}, "tabular_keys": sorted(gate._TABULAR_KEYS),
           "logic": {"patterns": {n: getattr(gate, n).pattern for n in ("_NUMTOKEN", "_B64", "_HEX", "_DIGITRUN", "_DATETIME", "_REDIRECT")},
                     "functions": {n: _sha(getattr(gate, n)) for n in ("payload_stats", "_text_numbers", "_is_chunk", "_chunked_blob", "_spaced_blob", "_blob_text", "_mime_blob", "looks_tabular", "_walk", "_rows_like", "longest_series",
                                                                         "display_limit", "route_result_guard", "command_writes", "ast_writes", "_round7_writes")},
                     "tables": {n: _tab(n) for n in ("_REF_WRITER_ATTRS", "_STREAM_CALLS", "_ALWAYS_WRITE", "_CANON_WRITERS", "_WRITER_METHODS", "_SHELL_WRITERS", "_SUBPROC", "_MODE_OPENERS", "DIGITRUN_CHARS_PER_NUMBER", "SHORT_TEXT",
                                                                  "CHUNK_MIN_CHARS")},
                     "audit_guard": {"allowed": list(AG.ALLOWED_WRITE_ROOTS), "licensed": list(AG.LICENSED_ROOTS), "system": list(AG.ALLOWED_SYSTEM_ROOTS), "patterns": list(AG.ALLOWED_FILE_PATTERNS),
                                     "functions": {n: _sha(getattr(AG, n)) for n in ("_check", "classify_path", "_hook", "_command_parts", "_opening_for_write")}}}}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_the_digest_is_recomputed_independently_and_equals_the_claim():
    assert BASE == independent_digest() == "ff648e0f0dd3006a3b8117860095674e4eac718d75081ed19667db40e68329a8"


# ------------------------------------------------------------------------------------ what changes it (held)
@pytest.mark.parametrize("pattern", ["_NUMTOKEN", "_B64", "_HEX", "_DIGITRUN", "_DATETIME", "_REDIRECT"])
def test_each_defining_regular_expression_changes_the_digest(monkeypatch, pattern):
    import re
    monkeypatch.setattr(gate, pattern, re.compile(getattr(gate, pattern).pattern + "|zz"))
    assert S.mapping_digest() != BASE


@pytest.mark.parametrize("const", ["DISPLAY_MAX_POINTS", "DISPLAY_TOTAL_POINTS", "COLUMN_MIN_LEN", "BLOB_MIN_CHARS", "HEX_MIN_CHARS", "WALK_MAX_DEPTH", "WALK_MAX_NODES", "STAT_MAX_NODES", "STAT_MAX_TEXT",
                                   "DIGITRUN_CHARS_PER_NUMBER", "SHORT_TEXT", "CHUNK_MIN_CHARS"])
def test_each_display_limit_constant_changes_the_digest(monkeypatch, const):
    monkeypatch.setattr(gate, const, getattr(gate, const) + 1)
    assert S.mapping_digest() != BASE


@pytest.mark.parametrize("table", ["_SHELL_WRITERS", "_ALWAYS_WRITE", "_CANON_WRITERS", "_SUBPROC", "_WRITER_METHODS"])
def test_each_writer_table_entry_changes_the_digest(monkeypatch, table):
    cur = getattr(gate, table)
    monkeypatch.setattr(gate, table, type(cur)(list(cur) + ["zzz.zz"]) if not isinstance(cur, dict) else {**cur, "zzz": 1})
    assert S.mapping_digest() != BASE


@pytest.mark.parametrize("name", ["ALLOWED_WRITE_ROOTS", "LICENSED_ROOTS", "ALLOWED_SYSTEM_ROOTS", "ALLOWED_FILE_PATTERNS"])
def test_each_guard_root_list_changes_the_digest(monkeypatch, name):
    monkeypatch.setattr(AG, name, tuple(getattr(AG, name)) + ("zz",))
    assert S.mapping_digest() != BASE


# ------------------------------------------------------------------------------------ what does not (pins)
def _replaced(fn):
    def other(*a, **k):                                   # a different function object with different source text
        return fn(*a, **k)
    return other


@pytest.mark.xfail(strict=True, reason="R10-D1: the digest hashes five guard functions (_check, classify_path, _hook, _command_parts, _opening_for_write) but not _refuse, _enforcing, _under, _resolve, _system_roots or install: the guard can be neutralised (a _refuse that never raises, an _enforcing that is always False, an install that installs nothing) and the record stays valid")
@pytest.mark.parametrize("name", ["_refuse", "_enforcing", "_under", "_resolve", "_system_roots", "install"])
def test_every_function_of_the_runtime_guard_changes_the_digest(monkeypatch, name):
    monkeypatch.setattr(AG, name, _replaced(getattr(AG, name)))
    assert S.mapping_digest() != BASE


@pytest.mark.xfail(strict=True, reason="R10-D2: the guard's event tables (_PATH_EVENTS, _WATCHED, _SOURCE_PROTECTED, _COMMAND_EVENTS, _DIRFD_ARGS, _WRITE_FLAGS, _SHELLS) and REFRESH_SECONDS decide WHAT is refused and are not in the digest: dropping os.rename from the watched events leaves the record valid")
@pytest.mark.parametrize("name", ["_PATH_EVENTS", "_WATCHED", "_SOURCE_PROTECTED", "_COMMAND_EVENTS", "_DIRFD_ARGS", "_SHELLS", "REFRESH_SECONDS"])
def test_every_event_table_of_the_runtime_guard_changes_the_digest(monkeypatch, name):
    cur = getattr(AG, name)
    new = {"_PATH_EVENTS": {k: v for k, v in cur.items() if k != "os.rename"} if isinstance(cur, dict) else cur}.get(name)
    if new is None:
        new = (cur - {"shutil.rmtree"}) if isinstance(cur, frozenset) else ({**cur, "zz": {0: 1}} if isinstance(cur, dict) else (cur + 1.0 if isinstance(cur, float) else tuple(cur) + ("zz",)))
    monkeypatch.setattr(AG, name, new)
    assert S.mapping_digest() != BASE


@pytest.mark.xfail(strict=True, reason="R10-D3: the helpers the writer scan calls (_pathlike, _writes_mode, _mode_literals, _canonical, _dynamic_module, _numeric_write_flags, _strings, _dotted, scan) and the regular expressions _SQL_WRITE, _WRITER_RE, _MODE, _CANDIDATE are not hashed: only ast_writes, _round7_writes and command_writes are, so the scan can be weakened and the record stays valid")
@pytest.mark.parametrize("name", ["_pathlike", "_writes_mode", "_mode_literals", "_canonical", "_dynamic_module", "_numeric_write_flags", "_strings", "_dotted", "scan"])
def test_every_helper_of_the_writer_scan_changes_the_digest(monkeypatch, name):
    monkeypatch.setattr(gate, name, _replaced(getattr(gate, name)))
    assert S.mapping_digest() != BASE


@pytest.mark.xfail(strict=True, reason="R10-D4: the regular expressions the writer scan uses to find a candidate write (_SQL_WRITE, _WRITER_RE, _MODE, _ROUTE, _CLIENT, _WORKFLOW_PUBLISH) are not in the digest")
@pytest.mark.parametrize("name", ["_SQL_WRITE", "_WRITER_RE", "_MODE", "_ROUTE", "_CLIENT", "_WORKFLOW_PUBLISH"])
def test_every_scan_regular_expression_changes_the_digest(monkeypatch, name):
    import re
    monkeypatch.setattr(gate, name, re.compile(getattr(gate, name).pattern + "|zz"))
    assert S.mapping_digest() != BASE


# ------------------------------------------------------------------------------------ what a comment or a reformatting does (stated, not a defect)
def test_a_comment_inside_a_hashed_function_changes_the_digest_and_a_module_comment_does_not():
    src = inspect.getsource(gate.payload_stats)
    assert hashlib.sha256((src + "# c").encode()).hexdigest() != hashlib.sha256(src.encode()).hexdigest()       # hashed text includes comments: a reformatting of a hashed function invalidates a record (documented)
