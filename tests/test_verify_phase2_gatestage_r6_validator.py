"""INDEPENDENT verification (gate stage round 6): activation-record validator (verifier identity, report forgery, no-.git layout) and the acquisition writers. NOT written by the implementer.
Synthetic records in temporary git repositories only; no config/gate_activation.json in the repository. Strict ``xfail`` pins fail under ``--runxfail`` for the stated reason."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from src.data import acquisition as A
from src.dataplatform import gate, gate_stages as S, gate_testing
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree, _run


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()


def _tree(tmp_path, verifier="r6-verifier"):
    make_activated_tree(tmp_path, verifier)
    return json.loads((tmp_path / "config" / "gate_activation.json").read_text())


def _git(t, *a):
    return _run(t, "git", "-c", "user.email=a@b.c", "-c", "user.name=v", *a)


IMPLEMENTER = "gate-stage-implementer"
LOOKALIKES = [
    "gate-stage-implementer", "Gate-Stage-Implementer", "GATE-STAGE-IMPLEMENTER", "gate_stage_implementer", "gate stage implementer", "gatestageimplementer", " gate-stage-implementer ", "gate.stage.implementer", "gate--stage--implementer", "gate-stage-implementer\n",
    "gate\u2010stage\u2010implementer", "gate\u200bstage-implementer", "gate-stage-impl\u0435menter", "gate-stage-impl\u212fmenter", "\uff47ate-stage-implementer", "gate-stage-implementer\u0301", "g\u0430te-stage-implementer", "gate-stage-implementer\u202e",
    "gate-stage-im\u1d18lementer", "gate-stage-\u0131mplementer", "gate-stage-implementer\u00a0", "gate-stage-implemen\u0442er", "\U0001d41a\U0001d41d", "gate-stage-implementer\x00", "gate-stage-implementer\ufeff", "gate-stage-impl\u00e9menter", "gate-stage-\u2171mplementer",
]


@pytest.mark.parametrize("name", LOOKALIKES)
def test_no_spelling_of_the_implementer_is_accepted_as_an_independent_verifier(tmp_path, name):
    rec = _tree(tmp_path)
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "independent_verifier": name}, root=tmp_path)


@pytest.mark.parametrize("name", ["", "   ", "-", "\u200b", None, 5, ["a"], "\u0430\u0431\u0432", "verifier\u0430", "\u03b1\u03b2"])
def test_blank_or_non_ascii_or_mistyped_verifier_names_are_refused(tmp_path, name):
    rec = _tree(tmp_path)
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "independent_verifier": name}, root=tmp_path)


def test_a_verifier_that_is_the_other_default_implementers_is_not_covered(tmp_path):
    """Observation: only ONE implementer name is checked by default ('gate-stage-implementer'); the verification process, not the validator, establishes independence. The lead's stage-5 record must be checked against the real implementer ids by hand."""
    rec = _tree(tmp_path, "a0bfdf8ae1933a0e8")
    assert S.validate_activation_record(rec, root=tmp_path)["independent_verifier"] == "a0bfdf8ae1933a0e8"
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(rec, implementers=("a0bfdf8ae1933a0e8",), root=tmp_path)


def test_verifier_line_forgery_variants(tmp_path):
    rec = _tree(tmp_path)
    (tmp_path / "report.md").write_text(f"Verifier: r6-verifier\nVerifier: gate-stage-implementer\nmapping digest {rec['mapping_digest']}\n")
    _git(tmp_path, "add", "-A"); _git(tmp_path, "commit", "-qm", "r2")
    rec2 = {**rec, "commit": _run(tmp_path, "git", "rev-parse", "HEAD")}
    with pytest.raises(S.GateStageError, match="Verifier"):                                              # a second, different Verifier line refuses
        S.validate_activation_record(rec2, root=tmp_path)
    for body in (f"mapping digest {rec['mapping_digest']}\n", f"verifier of record: r6-verifier\nmapping digest {rec['mapping_digest']}\n"):
        (tmp_path / "report.md").write_text(body)
        _git(tmp_path, "add", "-A"); _git(tmp_path, "commit", "-qm", "r3")
        r3 = {**rec, "commit": _run(tmp_path, "git", "rev-parse", "HEAD")}
        with pytest.raises(S.GateStageError):
            S.validate_activation_record(r3, root=tmp_path)


def test_the_report_must_be_in_the_activation_commit_tracked_and_not_script_generated(tmp_path):
    rec = _tree(tmp_path)
    (tmp_path / "late.md").write_text(f"Verifier: r6-verifier\nmapping digest {rec['mapping_digest']}\n")
    _git(tmp_path, "add", "-A"); _git(tmp_path, "commit", "-qm", "late")
    with pytest.raises(S.GateStageError, match="activation commit"):
        S.validate_activation_record({**rec, "verification_report": "late.md"}, root=tmp_path)             # report committed AFTER the recorded commit
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "mk.py").write_text("open('docs/stage4.md','w').write('x')\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "stage4.md").write_text(f"Verifier: r6-verifier\nmapping digest {rec['mapping_digest']}\n")
    _git(tmp_path, "add", "-A"); _git(tmp_path, "commit", "-qm", "gen")
    head = _run(tmp_path, "git", "rev-parse", "HEAD")
    with pytest.raises(S.GateStageError, match="script"):
        S.validate_activation_record({**rec, "commit": head, "verification_report": "docs/stage4.md"}, root=tmp_path)


def test_a_report_symlink_or_path_escape_is_refused(tmp_path):
    rec = _tree(tmp_path)
    for rp in ("../report.md", "/etc/passwd", "a\\b.md", "./../x", "config/../../x", "report.md/", "", "nope.md"):
        with pytest.raises(S.GateStageError):
            S.validate_activation_record({**rec, "verification_report": rp}, root=tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "r.md").symlink_to(tmp_path / "report.md")
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "verification_report": "sub/r.md"}, root=tmp_path)


def test_a_commit_of_another_branch_or_missing_is_refused(tmp_path):
    rec = _tree(tmp_path)
    _git(tmp_path, "checkout", "-q", "-b", "side")
    (tmp_path / "s.txt").write_text("s")
    _git(tmp_path, "add", "-A"); _git(tmp_path, "commit", "-qm", "side")
    side = _run(tmp_path, "git", "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "main")
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "commit": side}, root=tmp_path)
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "commit": "0" * 40}, root=tmp_path)
    with pytest.raises(S.GateStageError):
        S.validate_activation_record({**rec, "commit": rec["commit"].upper()}, root=tmp_path)


def test_no_git_layout_is_forgery_only_stricter_and_states_what_it_cannot_check(tmp_path):
    """Docker-like layout: no ancestry, tracked-ness or committed-text check. A forged record (any 40-hex commit, working report text) validates there; the effect of 'valid' is only the staged decision, which is no more permissive than 'invalid' (exports still need an explicit dataset right)."""
    rec = _tree(tmp_path)
    shutil.rmtree(tmp_path / ".git")
    forged = {**rec, "commit": "a" * 40}
    assert S.validate_activation_record(forged, root=tmp_path)["commit"] == "a" * 40                          # NOT checked without .git (documented)
    with gate_testing.use_root(tmp_path):
        (tmp_path / "config" / "gate_activation.json").write_text(json.dumps(forged))
        gate._ACTIVATION_CACHE.clear()
        assert gate.current_mode()["mode"] == "enforce"
        for path in ("route.health_export", "route.fund_pit_export", "route.ml_report_html", "bundle.any"):
            with pytest.raises(Exception):
                gate.guard(path, log=gate.ShadowLog())                                                   # still refused with no dataset scope
        assert gate.guard("writer.state", log=gate.ShadowLog()).effective_allowed


# ------------------------------------------------------------------------------------------------------------ acquisition
@pytest.fixture()
def acq_tree(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "acquired").mkdir()
    (tmp_path / "docs").mkdir()
    return tmp_path


@pytest.mark.xfail(strict=True, reason="V6-Q1: atomic_write_bytes / atomic_to_csv validate only the directories BELOW data/acquired (V5-Q1), not data/acquired itself nor 'data': if data/acquired (or data) is a symlink to any TRACKED directory other than "
                                       "data/raw (docs, config, data/metadata, reports) the write lands in it (os.open of the base follows the link; _guard_target only refuses a resolved path inside data/raw). acquisition_dir() refuses the link, "
                                       "but a caller that composes the path, or a swap after the check, bypasses it: the same swap class as V5-Q1 one level up.")
@pytest.mark.parametrize("which", ["acquired_link", "data_link"])
def test_the_acquired_directory_itself_or_data_as_a_symlink_to_a_tracked_directory_is_refused(acq_tree, which):
    import pandas as pd
    t = acq_tree
    if which == "acquired_link":
        shutil.rmtree(t / "data" / "acquired")
        os.symlink(t / "docs", t / "data" / "acquired")
        target = t / "data" / "acquired" / "f.csv"
    else:
        shutil.rmtree(t / "data")
        os.symlink(t / "docs", t / "data")
        target = t / "data" / "acquired" / "f.csv"
    for fn in (lambda: A.atomic_write_bytes(target, b"x"), lambda: A.atomic_to_csv(pd.DataFrame({"a": [1]}), target)):
        with pytest.raises((OSError, ValueError)):
            fn()
    assert not list((t / "docs").rglob("*.csv"))


def test_the_atomic_writers_refuse_subdirectory_links_hardlink_and_final_link_targets_do_not_leak(acq_tree):
    t = acq_tree
    os.mkdir(t / "data" / "acquired" / "m")
    os.symlink(t / "data" / "raw", t / "data" / "acquired" / "m" / "s")
    with pytest.raises(OSError):
        A.atomic_write_bytes(t / "data" / "acquired" / "m" / "s" / "x.csv", b"1")
    (t / "data" / "raw" / "keep.csv").write_text("orig")
    os.symlink(t / "data" / "raw" / "keep.csv", t / "data" / "acquired" / "link.csv")
    os.link(t / "data" / "raw" / "keep.csv", t / "data" / "acquired" / "hard.csv")
    A.atomic_write_bytes(t / "data" / "acquired" / "link.csv", b"new")
    A.atomic_write_bytes(t / "data" / "acquired" / "hard.csv", b"new2")
    assert (t / "data" / "raw" / "keep.csv").read_text() == "orig"                                          # rename replaces the link / hard link; the tracked file is untouched


@pytest.mark.parametrize("group", ["../raw", "a/../raw", "/etc", "a\\b", "a:b", "a//b", "a/./b", "", ".", "..", ("a", ".."), ("a/..", "b"), "a\x00b", 5, ("a", 5), None and "x"])
def test_unsafe_groups_are_refused_or_stay_inside_acquired(acq_tree, group):
    if group in ("", None):
        return
    try:
        d = A.acquisition_dir(acq_tree, *([group] if not isinstance(group, tuple) else group))
    except (ValueError, TypeError, OSError):
        return
    assert d.resolve().is_relative_to((acq_tree / "data" / "acquired").resolve())
