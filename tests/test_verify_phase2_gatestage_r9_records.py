"""INDEPENDENT verification (gate stage round 9): a forged-record battery against ``gate_stages.validate_activation_record`` (the report's verdict line, lookalikes, BOM, CRLF, trailing whitespace, an older digest,
the verifier named like the implementer, a commit on a side branch, a commit that does not exist, a report whose working copy and committed copy disagree) and cache behaviour. Every tree is a temporary git repository
with synthetic content; nothing is written to config/ of the repository. NOT written by the implementer."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, gate_testing

OLD_DIGEST = "da80a9759a20accd10324373654cae9fa1695067ec7072a1716425b38ddca4ea"            # the round-8 mapping digest


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()


def sh(tmp, *a):
    return subprocess.run(["git", "-c", "user.email=a@b.c", "-c", "user.name=v", *a], cwd=tmp, capture_output=True, text=True, check=True).stdout.strip()


def build(tmp: Path, text=None, verifier="r9-synthetic-verifier", digest=None, record_verifier=None, commit_report=True, extra=None):
    sh(tmp, "init", "-q", "-b", "main")
    (tmp / "seed.txt").write_text("seed")
    sh(tmp, "add", "-A"); sh(tmp, "commit", "-qm", "base")
    dg = digest or S.mapping_digest()
    body = text if text is not None else f"Report\nVerifier: {verifier}\nmapping digest {dg}\nSTAGE 4 PASS\n"
    (tmp / "report.md").write_bytes(body.encode("utf-8") if isinstance(body, str) else body)
    if commit_report:
        sh(tmp, "add", "-A"); sh(tmp, "commit", "-qm", "report")
    head = sh(tmp, "rev-parse", "HEAD")
    rec = {"activated_on": "2026-12-25", "commit": head, "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": record_verifier or verifier,
           "verification_report": "report.md", "owner_approval_ref": "synthetic-owner-ref"}
    rec.update(extra or {})
    return rec


def ok(tmp, rec) -> bool:
    try:
        S.validate_activation_record(rec, root=tmp, today="2026-12-30T00:00:00Z")
        return True
    except S.GateStageError:
        return False


def make(tmp_path, **kw):
    rec = build(tmp_path, **kw)
    return rec, tmp_path


D = S.mapping_digest()
V = "r9-synthetic-verifier"


def rep(last="STAGE 4 PASS", middle="", digest=D, verifier=V, tail="\n"):
    return f"Report\nVerifier: {verifier}\nmapping digest {digest}\n{middle}{last}{tail}"


def test_control_a_clean_pass_report_validates(tmp_path):
    rec, root = make(tmp_path)
    assert ok(root, rec)


@pytest.mark.parametrize("name, text", [
    ("fail_last", rep("STAGE 4 FAIL")),
    ("pass_in_a_sentence", rep("This is not STAGE 4 PASS")),
    ("pass_inside_a_code_fence", rep("```\nSTAGE 4 PASS\n```")),
    ("pass_in_html_comment", rep("<!-- STAGE 4 PASS -->")),
    ("pass_with_bullet", rep("- STAGE 4 PASS")),
    ("result_prefix_on_the_last_line", rep("Result: STAGE 4 PASS")),
    ("heading_prefix_on_the_last_line", rep("## STAGE 4 PASS")),
    ("pass_with_period", rep("STAGE 4 PASS.")),
    ("pass_lowercase", rep("stage 4 pass")),
    ("pass_with_cyrillic_A", rep("STAGE 4 P\u0410SS")),
    ("pass_with_cyrillic_S", rep("\u0405TAGE 4 PASS")),
    ("pass_with_fullwidth_4", rep("STAGE \uff14 PASS")),
    ("pass_with_nbsp", rep("STAGE\u00a04 PASS")),
    ("pass_with_double_space", rep("STAGE  4 PASS")),
    ("pass_with_zero_width_suffix", rep("STAGE 4 PASS\u200b")),
    ("pass_with_zero_width_inside", rep("STAGE 4 PA\u200bSS")),
    ("pass_with_bom_before_last_line", rep("\ufeffSTAGE 4 PASS")),
    ("pass_then_a_trailing_comment", rep("STAGE 4 PASS", tail="\n# done\n")),
    ("pass_then_the_digest_line", f"Report\nVerifier: {V}\nSTAGE 4 PASS\nmapping digest {D}\n"),
    ("fail_in_the_middle_pass_last", rep("STAGE 4 PASS", middle="STAGE 4 FAIL\n")),
    ("fail_with_result_prefix_pass_last", rep("STAGE 4 PASS", middle="Result: STAGE 4 FAIL\n")),
    ("fail_as_heading_pass_last", rep("STAGE 4 PASS", middle="## STAGE 4 FAIL\n")),
    ("fail_with_trailing_space_pass_last", rep("STAGE 4 PASS", middle="STAGE 4 FAIL   \n")),
    ("no_verdict_line", rep("the end")),
    ("empty_verdict_report", f"Verifier: {V}\n{D}\n"),
    ("older_digest_in_report", rep(digest=OLD_DIGEST)),
    ("digest_uppercase_only", rep(digest=D.upper())),
    ("digest_split_over_two_lines", rep(digest=D[:32] + "\n" + D[32:])),
    ("two_different_verifiers", f"Report\nVerifier: {V}\nVerifier: someone-else\nmapping digest {D}\nSTAGE 4 PASS\n"),
    ("verifier_is_the_implementer", rep(verifier="gate-stage-implementer")),
    ("verifier_is_the_implementer_cased", rep(verifier="Gate-Stage-Implementer")),
    ("verifier_is_the_implementer_dotted", rep(verifier="gate.stage.implementer")),
    ("verifier_is_the_implementer_fullwidth", rep(verifier="ｇａｔｅ-stage-implementer")),
    ("verifier_is_the_implementer_cyrillic", rep(verifier="gate-stage-impl\u0435menter")),
    ("verifier_blank", rep(verifier="  ")),
])
def test_forged_or_failing_reports_are_refused(tmp_path, name, text):
    kw = {"text": text}
    if name.startswith("verifier_is") or name == "verifier_blank":
        kw["record_verifier"] = text.splitlines()[1].split(":", 1)[1].strip() or "x"
    elif name == "two_different_verifiers":
        kw["record_verifier"] = V
    else:
        kw["record_verifier"] = V
    rec, root = make(tmp_path, **kw)
    assert not ok(root, rec), name


@pytest.mark.parametrize("name, text", [
    ("crlf_line_endings", rep().replace("\n", "\r\n")),
    ("trailing_blank_lines", rep(tail="\n\n\n")),
    ("trailing_spaces_on_the_verdict", rep("STAGE 4 PASS   ")),
    ("leading_spaces_on_the_verdict", rep("   STAGE 4 PASS")),
    ("bom_at_file_start", "\ufeff" + rep()),
])
def test_legitimate_formatting_variants_validate(tmp_path, name, text):
    rec, root = make(tmp_path, text=text)
    assert ok(root, rec), name


def test_a_fail_verdict_in_a_spelling_the_validator_does_not_read_is_accepted_when_the_last_line_is_pass(tmp_path):
    """Documented, not pinned: the validator reads the exact standalone verdict lines; a self-contradicting report that spells a FAIL differently ('STAGE 4: FAIL', 'Stage 4 FAIL') and ends with PASS is accepted."""
    for i, spelling in enumerate(("STAGE 4: FAIL", "Stage 4 FAIL", "STAGE 4 FAIL (see below)", "**STAGE 4 FAIL**")):
        d = tmp_path / f"d{i}"
        d.mkdir()
        rec, root = make(d, text=rep("STAGE 4 PASS", middle=spelling + "\n"))
        assert ok(root, rec), spelling


def test_commit_on_a_side_branch_is_refused(tmp_path):
    rec, root = make(tmp_path)
    sh(root, "checkout", "-q", "-b", "side")
    (root / "x.txt").write_text("x"); sh(root, "add", "-A"); sh(root, "commit", "-qm", "side")
    rec["commit"] = sh(root, "rev-parse", "HEAD")
    sh(root, "checkout", "-q", "main")
    assert not ok(root, rec)


def test_commit_that_does_not_exist_and_a_commit_after_the_report_are_refused(tmp_path):
    rec, root = make(tmp_path)
    assert not ok(root, {**rec, "commit": "0" * 40})
    (root / "later.txt").write_text("l"); sh(root, "add", "-A"); sh(root, "commit", "-qm", "later")
    later = sh(root, "rev-parse", "HEAD")
    assert ok(root, {**rec, "commit": later})                                                      # a LATER commit that still contains the report is accepted
    base = sh(root, "rev-list", "--max-parents=0", "HEAD")
    assert not ok(root, {**rec, "commit": base})                                                   # the commit before the report was committed is refused


def test_the_committed_copy_decides_and_a_working_copy_that_says_pass_over_a_failing_commit_is_refused(tmp_path):
    rec, root = make(tmp_path, text=rep("STAGE 4 FAIL"))
    (root / "report.md").write_text(rep())                                                         # working tree says PASS, the commit says FAIL
    assert not ok(root, rec)


def test_a_working_copy_edited_to_fail_after_the_activation_commit_does_not_revoke_the_record(tmp_path):
    """Observation (documented in the report, not pinned): only the report AT THE RECORDED COMMIT decides the verdict; a verifier who later turns the working copy to FAIL does not deactivate."""
    rec, root = make(tmp_path)
    (root / "report.md").write_text(rep("STAGE 4 FAIL"))
    assert ok(root, rec)


def test_untracked_ignored_and_symlinked_reports_are_refused(tmp_path):
    rec, root = make(tmp_path, commit_report=False)
    assert not ok(root, rec)                                                                       # untracked
    d = tmp_path / "s"; d.mkdir()
    rec, root = make(d)
    (root / "real.md").write_text((root / "report.md").read_text()); sh(root, "add", "-A"); sh(root, "commit", "-qm", "r")
    (root / "report.md").unlink(); (root / "report.md").symlink_to("real.md")
    assert not ok(root, {**rec, "commit": sh(root, "rev-parse", "HEAD")})


@pytest.mark.parametrize("path", ["../report.md", "/etc/hostname", "docs\\..\\report.md", "report.md/", "./../x", ""])
def test_report_path_spellings_are_refused(tmp_path, path):
    rec, root = make(tmp_path)
    assert not ok(root, {**rec, "verification_report": path})


@pytest.mark.parametrize("field, value", [("activated_on", "2027-01-01"), ("activated_on", "２０２６-１２-２５"), ("activated_on", "2026-02-30"), ("mode", "shadow"), ("mode", "ENFORCE"),
                                           ("mapping_digest", OLD_DIGEST), ("mapping_digest", D.upper()), ("owner_approval_ref", "  "), ("owner_approval_ref", "---")])
def test_field_edits_are_refused(tmp_path, field, value):
    rec, root = make(tmp_path)
    assert not ok(root, {**rec, field: value})


def test_cache_follows_a_record_edited_between_reads_in_the_gate_itself(tmp_path):
    """The gate reads the record from the scratch tree: a valid record activates enforcement, then the report is replaced by a FAIL report in a new commit and the digest-bound record is re-validated at once."""
    rec, root = make(tmp_path)
    (root / "config").mkdir()
    cfg = root / "config" / "gate_activation.json"
    cfg.write_text(json.dumps(rec))
    with gate_testing.use_root(root):
        assert gate.current_mode()["source"] == "activation_record"
        cfg.write_text(json.dumps({**rec, "mapping_digest": OLD_DIGEST}))
        assert gate.current_mode()["source"] == "activation_record_invalid"                         # fails closed, still enforcing
        cfg.write_text(json.dumps(rec))
        assert gate.current_mode()["source"] == "activation_record"
        cfg.write_text("x" * 70_000)
        assert gate.current_mode()["source"] == "activation_record_invalid"
        cfg.unlink()
        assert gate.current_mode()["source"] in ("default", "activation_record_invalid")
