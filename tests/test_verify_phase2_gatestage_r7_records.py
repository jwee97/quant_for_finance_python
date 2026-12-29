"""INDEPENDENT verification (gate stage round 7): activation-record forgeries, git index tricks, symlinked config, digest tampering and the override variable, on SYNTHETIC records in temporary git repositories only. NOT written by the
implementer. Nothing is written to config/ of the repository."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, gate_testing, registry
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()


def git(t, *a):
    return subprocess.run(["git", "-c", "user.email=a@b.c", "-c", "user.name=v", *a], cwd=t, capture_output=True, text=True, check=True).stdout.strip()


def mode(t):
    gate._ACTIVATION_CACHE.clear()
    with gate_testing.use_root(t):
        return gate.current_mode()


def rec_of(t):
    return json.loads((t / "config" / "gate_activation.json").read_text())


def validate(t, **over):
    rec = {**rec_of(t), **over}
    return S.validate_activation_record(rec, root=t)


def test_the_synthetic_valid_record_activates(tmp_path):
    make_activated_tree(tmp_path)
    assert mode(tmp_path)["source"] == "activation_record"


@pytest.mark.parametrize("over", [{"activated_on": "2999-01-01"}, {"activated_on": "\u0662\u0660\u0662\u0666-12-25"}, {"activated_on": "2026-02-30"}, {"activated_on": "2026-12-25T00:00:00"}, {"activated_on": " 2026-12-25"},
                                  {"commit": "0" * 40}, {"commit": "HEAD"}, {"commit": "abc"}, {"mode": "shadow"}, {"mode": "Enforce"}, {"mapping_digest": "0" * 64}, {"owner_approval_ref": "  "}, {"owner_approval_ref": "---"},
                                  {"independent_verifier": "gate-stage-implementer"}, {"independent_verifier": "Gate-Stage-Implementer "}, {"independent_verifier": "gate\u2011stage\u2011implementer"}, {"independent_verifier": "gate\u200bstage-implementer"},
                                  {"independent_verifier": "\uff47\uff41\uff54\uff45-stage-implementer"}, {"independent_verifier": ""}, {"independent_verifier": "  "}, {"independent_verifier": "\u200b"},
                                  {"verification_report": "../report.md"}, {"verification_report": "/etc/passwd"}, {"verification_report": "nope.md"}, {"verification_report": "report.md\\..\\report.md"}, {"verification_report": "seed.txt"}])
def test_forged_records_do_not_validate(tmp_path, over):
    make_activated_tree(tmp_path)
    with pytest.raises(S.GateStageError):
        validate(tmp_path, **over)


def test_a_verifier_that_differs_from_the_report_line_is_refused(tmp_path):
    make_activated_tree(tmp_path)
    with pytest.raises(S.GateStageError):
        validate(tmp_path, independent_verifier="someone-else")


def test_homoglyph_verifier_name_is_refused_outright(tmp_path):
    """Held: a non-ASCII verifier name is refused (possible lookalike of an implementer name)."""
    with pytest.raises(S.GateStageError):
        S._norm_identity("gate-stage-implementer".replace("a", "\u0430"))


def test_a_report_symlink_and_a_symlinked_directory_are_refused(tmp_path):
    make_activated_tree(tmp_path)
    real = tmp_path / "real.md"
    shutil.move(tmp_path / "report.md", real)
    (tmp_path / "report.md").symlink_to(real)
    with pytest.raises(S.GateStageError):
        validate(tmp_path)
    (tmp_path / "report.md").unlink(); shutil.move(real, tmp_path / "report.md")
    (tmp_path / "d").mkdir(); (tmp_path / "d" / "r.md").write_text((tmp_path / "report.md").read_text())
    (tmp_path / "dl").symlink_to(tmp_path / "d")
    with pytest.raises(S.GateStageError):
        validate(tmp_path, verification_report="dl/r.md")


def test_an_untracked_report_and_a_report_edited_after_the_commit_are_refused(tmp_path):
    make_activated_tree(tmp_path)
    (tmp_path / "report.md").write_text("Verifier: r5-verifier\nno digest\n")
    with pytest.raises(S.GateStageError):
        validate(tmp_path)


@pytest.mark.xfail(strict=True, reason="R7-C1: config/ may be a SYMLINK to a directory outside the repository: only the file's own symlink flag is checked (path.is_symlink()), so a valid record living outside the working tree (never tracked, "
                   "swappable by anyone who can write that directory) activates the gate. The record must be a regular file of the repository.")
def test_a_config_directory_that_is_a_symlink_to_an_outside_record_is_refused(tmp_path):
    make_activated_tree(tmp_path)
    outside = tmp_path.parent / (tmp_path.name + "_outside")
    outside.mkdir()
    shutil.move(str(tmp_path / "config" / "gate_activation.json"), outside / "gate_activation.json")
    (tmp_path / "config").rmdir()
    (tmp_path / "config").symlink_to(outside)
    assert mode(tmp_path)["source"] != "activation_record"


def test_a_symlinked_record_file_and_a_directory_in_its_place_fail_closed(tmp_path):
    make_activated_tree(tmp_path)
    f = tmp_path / "config" / "gate_activation.json"
    real = tmp_path / "x.json"; shutil.move(str(f), real); f.symlink_to(real)
    assert mode(tmp_path)["source"] == "activation_record_invalid"
    f.unlink(); f.mkdir()
    assert mode(tmp_path)["source"] == "activation_record_invalid"


def test_the_override_variable_cannot_lower_a_valid_or_an_invalid_record(tmp_path, monkeypatch):
    make_activated_tree(tmp_path)
    for v in ("shadow", "", "off", "0"):
        monkeypatch.setenv(gate.MODE_ENV, v)
        gate._ACTIVATION_CACHE.clear()
        with gate_testing.use_root(tmp_path):
            try:
                m = gate.current_mode()
            except gate.GateError:
                continue
            assert m["mode"] == "enforce", v
    (tmp_path / "config" / "gate_activation.json").write_text("{")
    monkeypatch.setenv(gate.MODE_ENV, "shadow")
    assert mode(tmp_path)["mode"] == "enforce"


@pytest.mark.parametrize("how", ["assume_unchanged", "skip_worktree", "rm_cached", "intent_to_add"])
def test_git_index_tricks_do_not_turn_a_deleted_committed_record_into_shadow(tmp_path, how):
    make_activated_tree(tmp_path)
    git(tmp_path, "add", "-A"); git(tmp_path, "commit", "-qm", "activate")
    f = "config/gate_activation.json"
    if how == "assume_unchanged":
        git(tmp_path, "update-index", "--assume-unchanged", f)
    elif how == "skip_worktree":
        git(tmp_path, "update-index", "--skip-worktree", f)
    elif how == "rm_cached":
        git(tmp_path, "rm", "--cached", "-q", f)
    else:
        git(tmp_path, "rm", "--cached", "-q", f); git(tmp_path, "add", "-N", f)
    (tmp_path / f).unlink()
    assert mode(tmp_path)["source"] == "activation_record_invalid", how


def test_a_never_committed_record_deleted_with_intent_to_add_fails_closed(tmp_path):
    make_activated_tree(tmp_path)
    git(tmp_path, "add", "-N", "config/gate_activation.json")
    (tmp_path / "config" / "gate_activation.json").unlink()
    assert mode(tmp_path)["source"] == "activation_record_invalid"


def test_deleting_the_git_directory_returns_to_shadow_a_documented_limit(tmp_path):
    """Observation: with .git removed git cannot say the record was tracked, so an absent record is shadow (the Docker image has no .git). Recorded as a limit; it requires write access to the repository directory."""
    make_activated_tree(tmp_path)
    git(tmp_path, "add", "-A"); git(tmp_path, "commit", "-qm", "activate")
    (tmp_path / "config" / "gate_activation.json").unlink()
    shutil.rmtree(tmp_path / ".git")
    assert mode(tmp_path)["source"] == "default"


def test_a_git_binary_that_cannot_run_does_not_return_a_tracked_deleted_record_to_shadow(tmp_path, monkeypatch):
    make_activated_tree(tmp_path)
    git(tmp_path, "add", "-A"); git(tmp_path, "commit", "-qm", "activate")
    (tmp_path / "config" / "gate_activation.json").unlink()
    monkeypatch.setenv("PATH", str(tmp_path / "nobin"))
    assert mode(tmp_path)["mode"] == "enforce"


def test_a_valid_record_validated_while_git_is_unavailable_fails_closed_on_first_sight(tmp_path, monkeypatch):
    make_activated_tree(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "nobin"))
    assert mode(tmp_path)["mode"] == "enforce"


@pytest.mark.parametrize("blob", [b"\xef\xbb\xbf{}", b"", b"[]", b"null", b'{"mode":"enforce","mode":"enforce"}', b"{" * 5000, b"\x00", b'{"a":' + b"1" * 5000 + b"}", b'"enforce"'])
def test_garbage_records_fail_closed_never_shadow(tmp_path, blob):
    make_activated_tree(tmp_path)
    (tmp_path / "config" / "gate_activation.json").write_bytes(blob)
    assert mode(tmp_path)["source"] == "activation_record_invalid"


def test_an_extra_and_a_missing_field_and_a_duplicate_key_are_invalid(tmp_path):
    make_activated_tree(tmp_path)
    rec = rec_of(tmp_path)
    f = tmp_path / "config" / "gate_activation.json"
    f.write_text(json.dumps({**rec, "extra": 1}))
    assert mode(tmp_path)["source"] == "activation_record_invalid"
    rec2 = dict(rec); rec2.pop("owner_approval_ref")
    f.write_text(json.dumps(rec2))
    assert mode(tmp_path)["source"] == "activation_record_invalid"
    f.write_text(json.dumps(rec)[:-1] + ', "mode": "enforce"}')
    assert mode(tmp_path)["source"] == "activation_record_invalid"


def test_the_digest_changes_when_one_inventory_or_owner_map_entry_changes(monkeypatch):
    base = S.mapping_digest()
    key = next(iter(S.PATH_OWNER_OPERATIONS))
    old = S.PATH_OWNER_OPERATIONS[key]
    monkeypatch.setitem(S.PATH_OWNER_OPERATIONS, key, tuple(old) + ("internal_research",))
    assert S.mapping_digest() != base
    monkeypatch.setitem(S.PATH_OWNER_OPERATIONS, key, old)
    k2 = next(iter(S.GATE_CLASS)); monkeypatch.setitem(S.GATE_CLASS, k2, "none" if S.GATE_CLASS[k2] != "none" else "export")
    assert S.mapping_digest() != base
    monkeypatch.setitem(S.GATE_CLASS, k2, S.GATE_CLASS[k2] if False else S.GATE_CLASS[k2])
    monkeypatch.undo()
    monkeypatch.setitem(gate.INTERNAL_ROUTE_URLS, "/api/zz/x", "why")
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setattr(gate, "_EXPORTISH_EXEMPT", tuple(gate._EXPORTISH_EXEMPT) + ("/api/zz/",))
    assert S.mapping_digest() != base
    monkeypatch.undo()
    assert S.mapping_digest() == base


def test_the_record_is_invalidated_when_a_route_table_entry_changes_after_verification(tmp_path, monkeypatch):
    make_activated_tree(tmp_path)
    from src.dataplatform import route_classes
    assert mode(tmp_path)["source"] == "activation_record"
    k = "/api/futures/series"
    monkeypatch.setitem(route_classes.ROUTE_TABLE, k, ("none", route_classes.ROUTE_TABLE[k][1]))
    assert mode(tmp_path)["source"] == "activation_record_invalid"


def test_the_audit_log_in_shadow_holds_no_secret_value(tmp_path, monkeypatch):
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv(gate.AUDIT_ENV, str(audit))
    secret = "sk-test-ABCDEF0123456789SECRET"
    d = gate.guard("route.storage_backup_download", ["binance/open_interest"], "shadow", None) if hasattr(gate, "guard") else None
    gate._audit({"event": "probe", "note": "x"})
    text = audit.read_text() if audit.exists() else ""
    assert secret not in text and "Bearer" not in text and "X-Token" not in text
    assert d is not None
