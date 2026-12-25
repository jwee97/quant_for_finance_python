"""INDEPENDENT verification (round 4) of the stage-5 activation record validator and the mapping digest (src/dataplatform/gate_stages.py). Not written by the implementer. Synthetic only; scratch git
repositories in a temp directory; nothing is activated. Strict xfail pins fail under --runxfail for the stated reason; controls pass today."""
from __future__ import annotations

import datetime
import re
import subprocess
from pathlib import Path

import pytest

from src.dataplatform import gate, registry
from src.dataplatform import gate_stages as S

ROOT = Path(__file__).resolve().parents[1]
TODAY = datetime.date(2026, 12, 25)
IMPL = "gate-stage-implementer"


def _run(tmp, *a):
    return subprocess.run(a, cwd=tmp, capture_output=True, text=True, check=True).stdout.strip()


def _commit(tmp, msg="c"):
    _run(tmp, "git", "add", "-A")
    _run(tmp, "git", "-c", "user.email=a@b.c", "-c", "user.name=v", "commit", "-qm", msg)
    return _run(tmp, "git", "rev-parse", "HEAD")


def _repo(tmp, report_text=None, commit_report=True):
    _run(tmp, "git", "init", "-q", "-b", "main")
    (tmp / "seed.txt").write_text("seed")
    base = _commit(tmp, "base")
    (tmp / "report.md").write_text(report_text if report_text is not None else f"Stage 4 verification\nVerifier: stage-4-verifier\nmapping digest {S.mapping_digest()}\n")
    head = _commit(tmp, "report") if commit_report else base
    rec = {"activated_on": "2026-12-25", "commit": head, "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": "stage-4-verifier", "verification_report": "report.md",
           "owner_approval_ref": "owner-msg-1"}
    return base, head, rec


# ------------------------------------------------------------------------------------------------------------------------------ controls (pass today)
def test_control_valid_record_in_a_scratch_repository_is_accepted(tmp_path):
    _, _, rec = _repo(tmp_path)
    assert S.validate_activation_record(rec, root=tmp_path, today=TODAY)["mode"] == "enforce"


@pytest.mark.parametrize("v", ["gate-stage-implementer.", "GATE-STAGE-IMPLEMENTER", "gate\u202e-stage-implementer", "gate\u2066-stage-implementer\u2069", "gate\u200d-stage-implementer", "gate stage\timplementer",
                               "g\u0301ate-stage-implementer", " gate-stage-implementer\n", "Gate_Stage.Implementer"])
def test_control_case_dots_bidi_zero_width_combining_and_spacing_variants_are_refused(tmp_path, v):
    _, _, rec = _repo(tmp_path)
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "independent_verifier": v}, root=tmp_path, today=TODAY)


def test_control_git_unavailable_fails_closed(tmp_path, monkeypatch):
    _, _, rec = _repo(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec, root=tmp_path, today=TODAY)


def test_control_shallow_clone_refuses_a_commit_beyond_the_boundary(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    base, head, rec = _repo(src)
    (src / "x.txt").write_text("x")
    tip = _commit(src, "tip")
    dst = tmp_path / "dst"
    _run(tmp_path, "git", "clone", "-q", "--depth", "1", "file://" + str(src), str(dst))
    assert S.validate_activation_record({**rec, "commit": tip}, root=dst, today=TODAY)["commit"] == tip        # the shallow tip itself is fine
    with pytest.raises(S.GateStageError):                                                                   # older commit: not present in the shallow clone, refused (fail closed; an honest activation needs a full clone)
        S.validate_activation_record({**rec, "commit": base}, root=dst, today=TODAY)


def test_control_changing_one_mapping_changes_the_digest_and_a_stale_record_is_refused(tmp_path, monkeypatch):
    _, _, rec = _repo(tmp_path)
    d0 = S.mapping_digest()
    monkeypatch.setitem(S.PATH_OWNER_OPERATIONS, "client.download", ("derived_result_export", "publication"))
    assert S.mapping_digest() != d0
    with pytest.raises(S.GateStageError, match="mapping"):
        S.validate_activation_record(rec, root=tmp_path, today=TODAY)
    monkeypatch.setitem(S.GATE_CLASS, "client.download", "internal")
    assert S.mapping_digest() != d0


def test_control_a_report_symlink_in_a_parent_directory_and_a_report_that_does_not_cite_the_digest_are_refused(tmp_path):
    _, _, rec = _repo(tmp_path)
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "r.md").write_text(S.mapping_digest())
    (tmp_path / "linked").symlink_to(tmp_path / "real")
    _commit(tmp_path, "links")
    with pytest.raises(S.GateStageError, match="symlink"):
        S.validate_activation_record({**rec, "verification_report": "linked/r.md"}, root=tmp_path, today=TODAY)
    (tmp_path / "empty.md").write_text("no digest")
    with pytest.raises(S.GateStageError, match="digest"):
        S.validate_activation_record({**rec, "verification_report": "empty.md"}, root=tmp_path, today=TODAY)


def test_control_nothing_reads_the_activation_record_so_stage_5_needs_code_and_not_only_a_json_file():
    """activation_state() is a report. gate.current_mode reads only the environment and no route calls gate.guard: a valid record would change no behaviour (what activation still needs is in the verification report)."""
    users = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py") if "activation_state" in p.read_text(errors="ignore") and p.name != "gate_stages.py"]
    assert users == []
    assert gate.current_mode({})["mode"] == "shadow"
    callers = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py") if "dataplatform" in p.read_text(errors="ignore") and "dataplatform/" not in p.as_posix()
               and re.search(r"licence_gate\.guard\(|dataplatform[^\n]*\bgate\b[^\n]*\n[\s\S]*\bgate\.guard\(", p.read_text(errors="ignore"))]
    assert callers == []
    assert not (ROOT / S.ACTIVATION_FILE).exists()


# ------------------------------------------------------------------------------------------------------------------------------ pins (fail today under --runxfail)
@pytest.mark.xfail(strict=True, reason="V4-A1: only NFKC, format characters and combining marks are folded; a CONFUSABLE letter from another script (Cyrillic a U+0430, Greek omicron/iota) is deleted by the final [^a-z0-9] filter, so the name no longer equals the implementer's and 'passes' as independent")
@pytest.mark.parametrize("v", ["g\u0430te-stage-implementer", "gate-stage-impl\u0435menter", "gate-stage-imp\u04cfementer", "gate-stage-\u0456mplementer", "gate-stage-implemen\u0442er"])
def test_homoglyph_spellings_of_the_implementer_are_not_independent(tmp_path, v):
    _, _, rec = _repo(tmp_path)
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "independent_verifier": v}, root=tmp_path, today=TODAY)


@pytest.mark.xfail(strict=True, reason="V4-A2: the digest covers PATH_OWNER_OPERATIONS and GATE_CLASS only; the owner-to-registry operation map (registry.OWNER_OPERATION_MAP) and the path inventory (gate.PATHS: operations, datasets, locators) decide staged_decision() as well, so a verified record survives a change that makes a path pass")
def test_the_mapping_digest_covers_the_owner_to_registry_operation_map(monkeypatch):
    d0 = S.mapping_digest()
    monkeypatch.setitem(registry.OWNER_OPERATION_MAP, "redistribution", ())
    assert S.mapping_digest() != d0


@pytest.mark.xfail(strict=True, reason="V4-A2b: the digest does not cover the declared datasets of an inventory entry: removing a dataset from a path (so it carries less scope) leaves the digest unchanged")
def test_the_mapping_digest_covers_the_inventory_entries(monkeypatch):
    from dataclasses import replace
    d0 = S.mapping_digest()
    p = next(p for p in gate.PATHS if p.datasets)
    monkeypatch.setitem(gate._BY_ID, p.id, replace(p, datasets=()))
    assert S.mapping_digest() != d0


@pytest.mark.xfail(strict=True, reason="V4-A3: ANY repository file that prints the digest is accepted as the independent verification report: docs/data_raw_inventory.md, generated by the implementer's own script, contains it; the report is not bound to a verifier")
def test_a_document_generated_by_the_implementer_is_not_a_verification_report():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    rec = {"activated_on": "2026-12-25", "commit": head, "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": "stage-4-verifier", "verification_report": "docs/data_raw_inventory.md",
           "owner_approval_ref": "owner-msg-1"}
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec, root=ROOT, today=TODAY)


@pytest.mark.xfail(strict=True, reason="V4-A4: the report body may name the IMPLEMENTER as its verifier (or any name other than the record's verifier) and be accepted: the record's independent_verifier is never compared with the report")
def test_the_report_must_name_the_recorded_verifier_and_not_the_implementer(tmp_path):
    _, _, rec = _repo(tmp_path, report_text=f"Verifier: {IMPL}\nmapping digest {S.mapping_digest()}\n")
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec, root=tmp_path, today=TODAY)


@pytest.mark.xfail(strict=True, reason="V4-A5: the activation commit may PREDATE the verification report (an ancestor of HEAD that does not contain it): 'enforcement became the default at a commit that was verified' is not checked")
def test_the_activation_commit_must_contain_the_verification_report(tmp_path):
    base, head, rec = _repo(tmp_path)
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "commit": base}, root=tmp_path, today=TODAY)


@pytest.mark.xfail(strict=True, reason="V4-A6: an untracked file (never committed, so not part of any recorded history) is accepted as the verification report")
def test_an_untracked_report_is_refused(tmp_path):
    _, _, rec = _repo(tmp_path, commit_report=False)
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec, root=tmp_path, today=TODAY)
