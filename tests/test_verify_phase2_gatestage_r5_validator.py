"""INDEPENDENT verification (gate stage round 5): the activation-record validator, the acquisition helper and the per-script records, re-attacked after the round-4 fixes. NOT written by the implementer.
Synthetic scratch git repositories only. Strict ``xfail`` pins fail under ``--runxfail`` for the reason given."""
from __future__ import annotations

import datetime
import json
import os
import subprocess
from pathlib import Path

import pytest

from src.data import acquisition as A
from src.dataplatform import gate_scripts as GS
from src.dataplatform import gate_stages as S

TODAY = datetime.date(2026, 12, 25)


def _git(tmp, *a):
    return subprocess.run(["git", "-c", "user.email=a@b.c", "-c", "user.name=v", *a], cwd=tmp, capture_output=True, text=True, check=True).stdout.strip()


def tree(tmp, report_text=None, verifier="r5-verifier", name="report.md", track=True, commit_with_report=True):
    _git(tmp, "init", "-q", "-b", "main")
    (tmp / "seed.txt").write_text("s")
    _git(tmp, "add", "-A")
    _git(tmp, "commit", "-qm", "base")
    base = _git(tmp, "rev-parse", "HEAD")
    (tmp / name).write_text(report_text if report_text is not None else f"Verifier: {verifier}\ndigest {S.mapping_digest()}\n")
    if track:
        _git(tmp, "add", "-A")
        _git(tmp, "commit", "-qm", "report")
    head = _git(tmp, "rev-parse", "HEAD")
    return {"activated_on": "2026-12-25", "commit": head if commit_with_report else base, "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": verifier, "verification_report": name, "owner_approval_ref": "ref-1"}


def validate(rec, tmp):
    return S.validate_activation_record(rec, root=tmp, today=TODAY)


# ---------------------------------------------------------------------------------------------------------------------- controls (the round-4 fixes that hold)
def test_a_well_formed_record_validates(tmp_path):
    assert validate(tree(tmp_path), tmp_path)["mode"] == "enforce"


@pytest.mark.parametrize("name", ["gate-stage-implementer", "GATE-STAGE-IMPLEMENTER", " gate stage implementer ", "gate_stage_implementer", "g\u0430te-stage-implementer", "gate-stage-impl\u0435menter", "\uff47ate-stage-implementer",
                                  "gate-stage-imple\u200bmenter", "gate\u00adstage-implementer"])
def test_known_spellings_of_the_implementer_are_refused(tmp_path, name):
    rec = tree(tmp_path)
    with pytest.raises(S.GateStageError):
        validate({**rec, "independent_verifier": name}, tmp_path)


@pytest.mark.parametrize("bad", [
    {"activated_on": "2027-01-01"}, {"activated_on": "2026-02-30"}, {"activated_on": "\u0662\u0660\u0662\u0666-12-25"}, {"commit": "z" * 40}, {"commit": "0" * 40}, {"mode": "shadow"}, {"owner_approval_ref": "  "}, {"owner_approval_ref": "---"},
    {"verification_report": "../x.md"}, {"verification_report": "/etc/passwd"}, {"verification_report": "a\\b.md"}, {"mapping_digest": "f" * 64}, {"independent_verifier": ""},
])
def test_malformed_fields_are_refused(tmp_path, bad):
    rec = tree(tmp_path)
    with pytest.raises(S.GateStageError):
        validate({**rec, **bad}, tmp_path)


def test_a_report_with_two_verifier_lines_one_of_them_the_implementer_is_refused(tmp_path):
    rec = tree(tmp_path, report_text=f"Verifier: r5-verifier\nVerifier: gate-stage-implementer\n{S.mapping_digest()}\n")
    with pytest.raises(S.GateStageError):
        validate(rec, tmp_path)


def test_a_report_without_a_verifier_line_or_digest_is_refused(tmp_path):
    with pytest.raises(S.GateStageError):
        validate(tree(tmp_path, report_text=f"no verifier here {S.mapping_digest()}\n"), tmp_path)
    t2 = tmp_path / "b"
    t2.mkdir()
    with pytest.raises(S.GateStageError):
        validate(tree(t2, report_text="Verifier: r5-verifier\n(no digest)\n"), t2)


def test_an_untracked_report_and_a_report_newer_than_the_activation_commit_are_refused(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    with pytest.raises(S.GateStageError):
        validate(tree(a, track=False), a)
    b = tmp_path / "b"
    b.mkdir()
    with pytest.raises(S.GateStageError):
        validate(tree(b, commit_with_report=False), b)


def test_a_symlinked_report_is_refused(tmp_path):
    rec = tree(tmp_path)
    (tmp_path / "real.md").write_text((tmp_path / "report.md").read_text())
    (tmp_path / "report.md").unlink()
    os.symlink("real.md", tmp_path / "report.md")
    with pytest.raises(S.GateStageError):
        validate(rec, tmp_path)


def test_the_commit_must_be_an_ancestor_of_head(tmp_path):
    rec = tree(tmp_path)
    _git(tmp_path, "checkout", "-q", "-b", "other", "HEAD~1")
    (tmp_path / "o.txt").write_text("o")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "other")
    with pytest.raises(S.GateStageError):
        validate(rec, tmp_path)


# ---------------------------------------------------------------------------------------------------------------------- DEFECTS (strict pins)
LATIN_LOOKALIKES = {
    "script_small_g_U+0261": "\u0261ate-stage-implementer", "l_with_stroke_U+0142": "gate-stage-imp\u0142ementer", "small_cap_a_U+1D00": "g\u1d00te-stage-implementer", "small_cap_e_U+1D07": "gate-stage-implem\u1d07nter",
    "t_with_stroke_U+0167": "ga\u0167e-s\u0167age-implementer", "i_with_stroke_U+0268": "gate-stage-\u0268mplementer", "g_with_stroke_U+01E5": "\u01e5ate-stage-implementer", "s_with_hook_U+0282": "gate-\u0282tage-implementer",
    "p_with_hook_U+01A5": "gate-stage-im\u01a5lementer", "m_with_hook_U+0271": "gate-stage-i\u0271plementer", "o_ligature_U+0153": "gate-stage-implem\u0153nter",
}


@pytest.mark.parametrize("name", list(LATIN_LOOKALIKES.values()), ids=list(LATIN_LOOKALIKES))
@pytest.mark.xfail(strict=True, reason="V5-A1: the identity skeleton folds a table of Cyrillic and Greek lookalikes, but LATIN-script lookalikes (script g U+0261, l/t/g with stroke, small capitals, letters with hook, ligature oe) are Latin by script, are not in the table, and are then DELETED by the final "
                                       "[^a-z0-9] filter, so 'gate-stage-implementer' with one such letter no longer equals the implementer and is accepted as an independent verifier.")
def test_latin_script_lookalikes_of_the_implementer_are_not_independent(tmp_path, name):
    rec = tree(tmp_path, verifier=name)
    with pytest.raises(S.GateStageError):
        validate(rec, tmp_path)




# ---------------------------------------------------------------------------------------------------------------------- acquisition helper
def test_acquisition_groups_are_validated(tmp_path):
    for bad in ("..", "../raw", "a/../b", "/etc", "a\\b", "x:y", ".", "a//b", "\x00"):
        with pytest.raises(ValueError):
            A.acquisition_dir(tmp_path, bad)
    assert A.acquisition_dir(tmp_path, "macro") == tmp_path / "data" / "acquired" / "macro"


def test_a_symlinked_acquisition_directory_into_raw_is_refused(tmp_path):
    (tmp_path / "data" / "raw" / "macro").mkdir(parents=True)
    (tmp_path / "data" / "acquired").mkdir()
    os.symlink(tmp_path / "data" / "raw" / "macro", tmp_path / "data" / "acquired" / "macro")
    with pytest.raises(OSError):
        A.acquisition_dir(tmp_path, "macro")


def test_atomic_writes_leave_no_partial_file(tmp_path):
    class Boom:
        def to_csv(self, path, **k):
            open(path, "w").write("partial")
            raise RuntimeError("disk full")
    target = tmp_path / "x.csv"
    with pytest.raises(RuntimeError):
        A.atomic_to_csv(Boom(), target)
    assert not target.exists() and [p.name for p in tmp_path.iterdir()] == []


@pytest.mark.xfail(strict=True, reason="V5-Q1 (check-then-write race): acquisition_dir() validates the path once, but atomic_write_bytes/atomic_to_csv re-check nothing: if data/acquired/macro becomes a symlink to the TRACKED data/raw/macro after the check "
                                       "(or a caller composes the path itself), the write lands in the tracked directory. The writers must refuse a path with a symlinked ancestor.")
def test_the_atomic_writers_refuse_a_symlinked_ancestor(tmp_path):
    raw = tmp_path / "data" / "raw" / "macro"
    raw.mkdir(parents=True)
    (tmp_path / "data" / "acquired").mkdir()
    d = A.acquisition_dir(tmp_path, "macro")                                                          # validated while the directory does not exist
    os.symlink(raw, d)                                                                                # swapped in after the check
    with pytest.raises((OSError, ValueError)):
        A.atomic_write_bytes(d / "X.csv", b"x")
    assert not (raw / "X.csv").exists()


# ---------------------------------------------------------------------------------------------------------------------- per-script records (independent read, 86 records)
def test_every_script_record_is_flagged_not_verified_and_downloaders_state_where_they_write():
    assert len(GS.SCRIPTS) == 86
    for f, r in GS.SCRIPTS.items():
        assert Path(f).exists(), f
        assert r["independently_verified"] is False
        if r["downloads"]:
            assert r["acquisition"] not in ("", "none"), f


@pytest.mark.parametrize("f", ["experiments/forecast_study.py", "experiments/institutional_findings.py", "scripts/run_network_illustration.py"])
def test_scripts_recorded_as_not_downloading_pass_with_macro_off(f):
    import ast
    tree_ = ast.parse(Path(f).read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree_) if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "load_default_bundle"]
    assert calls and all(any(k.arg == "with_macro" and isinstance(k.value, ast.Constant) and k.value.value is False for k in c.keywords) for c in calls)
    assert GS.SCRIPTS[f]["downloads"] is False


@pytest.mark.xfail(strict=True, reason="V5-S1: scripts/verify_exchanges.py reads live public exchange feeds and COMMITS the trimmed responses into the tracked tests/fixtures/exchanges (a repository-bundling of provider data whose rights are unverified), yet its record has data_read=() "
                                       "('reads nothing'); the note admits a gap but the machine-readable field understates what the script reads, so any consumer of data_read (the staged decision, the inventory report) sees a script that touches no provider data.")
def test_verify_exchanges_record_declares_what_it_reads():
    r = GS.SCRIPTS["scripts/verify_exchanges.py"]
    assert r["data_read"] != () or r.get("unregistered_reads")


