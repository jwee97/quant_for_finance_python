"""INDEPENDENT verification (gate stage round 8): activation-record forgeries not used in rounds 3-7 (hardlinked record, record swapped between check and use, sparse or huge record, bind-mounted config directory, case variants, roots
reached through '..' or a symlinked parent, JSON oddities, a record built from a report that says STAGE 4 FAIL), activation-cache staleness under rapid same-size rewrites with a controlled mtime and under inode churn. SYNTHETIC records
in temporary git repositories ONLY; nothing is written to config/ of the repository. NOT written by the implementer."""
from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, gate_testing
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree

REPO = Path(__file__).resolve().parents[1]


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
        return gate.current_mode()["source"]


def rec_file(t) -> Path:
    return Path(t) / "config" / "gate_activation.json"


# ------------------------------------------------------------------------------------------------------------ forgery classes that held
def test_a_hardlinked_record_is_read_and_a_change_through_the_other_link_is_seen_at_once(tmp_path):
    """Observation: a hardlink is accepted (the other link gives no power the file's own permissions do not give); what matters is that an edit through the OTHER link is seen immediately."""
    make_activated_tree(tmp_path)
    outside = tmp_path.parent / (tmp_path.name + "_outside")
    outside.mkdir()
    f = rec_file(tmp_path)
    shutil.move(f, outside / "rec.json")
    os.link(outside / "rec.json", f)
    assert os.stat(f).st_nlink == 2
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "activation_record"
        good = (outside / "rec.json").read_bytes()
        (outside / "rec.json").write_bytes(good.replace(b'"enforce"', b'"Xnforce"'))
        assert gate.current_mode()["source"] == "activation_record_invalid"


def test_case_variants_never_activate_and_a_tracked_record_renamed_by_case_fails_closed(tmp_path):
    make_activated_tree(tmp_path)
    os.rename(rec_file(tmp_path), rec_file(tmp_path).with_name("GATE_ACTIVATION.json"))
    assert mode(tmp_path) == "default"                                                       # an untracked variant is no record
    os.rename(tmp_path / "config" / "GATE_ACTIVATION.json", rec_file(tmp_path))
    git(tmp_path, "add", "config/gate_activation.json"); git(tmp_path, "commit", "-qm", "track the synthetic record")
    assert mode(tmp_path) == "activation_record"
    os.rename(rec_file(tmp_path), rec_file(tmp_path).with_name("Gate_Activation.json"))
    assert mode(tmp_path) == "activation_record_invalid"                                      # tracked, now missing under the exact name: damaged, not deactivated
    os.rename(tmp_path / "config", tmp_path / "Config")
    assert mode(tmp_path) == "activation_record_invalid"


def test_a_root_reached_through_dotdot_or_a_symlinked_parent_still_activates_and_validates(tmp_path):
    make_activated_tree(tmp_path)
    (tmp_path / "sub").mkdir()
    assert mode(tmp_path / "sub" / "..") == "activation_record"
    link = tmp_path.parent / (tmp_path.name + "_lnk")
    link.symlink_to(tmp_path)
    assert mode(link) == "activation_record"


def test_the_record_swapped_between_the_stat_and_the_validation_is_seen_on_the_next_call(tmp_path, monkeypatch):
    make_activated_tree(tmp_path)
    f = rec_file(tmp_path)
    good = f.read_bytes()
    bad = good.replace(b'"enforce"', b'"Xnforce"')
    real = S.activation_state
    swapped = {"n": 0}

    def swap_then_validate(root=None):
        if swapped["n"] == 0:
            swapped["n"] = 1
            f.write_bytes(bad)                                                              # an attacker rewrites the file after the gate took its stat key
        return real(root)

    monkeypatch.setattr(S, "activation_state", swap_then_validate)
    with gate_testing.use_root(tmp_path):
        first = gate.current_mode()["source"]
        assert first in ("activation_record", "activation_record_invalid")                  # either read is possible; the NEXT call must not keep a decision for content that is no longer on disk
        assert gate.current_mode()["source"] == "activation_record_invalid"
        f.write_bytes(good)
        assert gate.current_mode()["source"] == "activation_record"


@pytest.mark.parametrize("make", ["bad_json_trailing", "bom", "nan", "list", "nul", "dup_via_escape", "dup_nested", "deep", "huge_int", "empty_object", "null", "string", "extra_field_unicode_key"])
def test_json_oddities_fail_closed_and_never_raise(tmp_path, make):
    make_activated_tree(tmp_path)
    good = rec_file(tmp_path).read_text()
    forged = {
        "bad_json_trailing": good + "x",
        "bom": "\ufeff" + good,
        "nan": good.replace('"enforce"', "NaN"),
        "list": "[" + good + "]",
        "nul": good + "\x00",
        "dup_via_escape": good.replace('"mode": "enforce"', '"mode": "shadow", "\\u006dode": "enforce"'),
        "dup_nested": good[:-1] + ', "x": {"a": 1, "a": 2}}',
        "deep": "[" * 100000 + "]" * 100000,
        "huge_int": good.replace('"enforce"', "9" * 5000),
        "empty_object": "{}",
        "null": "null",
        "string": '"enforce"',
        "extra_field_unicode_key": good[:-1] + ', "\u0435nforce": 1}',
    }[make]
    rec_file(tmp_path).write_text(forged, encoding="utf-8")
    assert mode(tmp_path) == "activation_record_invalid"


@pytest.mark.parametrize("rp", ["./report.md", "report.md/", "config/../report.md", "REPORT.md", "report.md\x00", "rep\u200bort.md", " report.md", "report.md ", "//report.md", "report.md::$DATA", "~/report.md", "$HOME/report.md"])
def test_report_path_spellings_are_refused_or_fail_closed(tmp_path, rp):
    make_activated_tree(tmp_path)
    rec = json.loads(rec_file(tmp_path).read_text())
    rec["verification_report"] = rp
    rec_file(tmp_path).write_text(json.dumps(rec))
    got = mode(tmp_path)
    assert got == "activation_record_invalid" or (rp == "./report.md" and got == "activation_record"), (rp, got)          # './report.md' names the same tracked file: accepted, no escape


def test_a_commit_of_a_side_branch_that_is_not_an_ancestor_of_head_is_refused(tmp_path):
    make_activated_tree(tmp_path)
    git(tmp_path, "checkout", "-q", "-b", "side", "HEAD~1")
    (tmp_path / "side.txt").write_text("x")
    git(tmp_path, "add", "side.txt")
    git(tmp_path, "commit", "-qm", "side")
    side = git(tmp_path, "rev-parse", "HEAD")
    git(tmp_path, "checkout", "-q", "main")
    rec = json.loads(rec_file(tmp_path).read_text())
    rec["commit"] = side
    rec_file(tmp_path).write_text(json.dumps(rec))
    assert mode(tmp_path) == "activation_record_invalid"


def test_a_report_committed_after_the_activation_commit_is_refused(tmp_path):
    make_activated_tree(tmp_path)
    first = git(tmp_path, "rev-list", "--max-parents=0", "HEAD")
    rec = json.loads(rec_file(tmp_path).read_text())
    rec["commit"] = first                                                                      # the commit before the report existed
    rec_file(tmp_path).write_text(json.dumps(rec))
    assert mode(tmp_path) == "activation_record_invalid"


def test_the_report_that_says_stage_4_fail_still_validates_is_pinned_below_but_a_report_without_the_digest_is_refused(tmp_path):
    make_activated_tree(tmp_path)
    (tmp_path / "report.md").write_text("Verifier: r5-verifier\nno digest here\n")
    git(tmp_path, "add", "-A"); git(tmp_path, "commit", "-qm", "r")
    rec = json.loads(rec_file(tmp_path).read_text())
    rec["commit"] = git(tmp_path, "rev-parse", "HEAD")
    rec_file(tmp_path).write_text(json.dumps(rec))
    assert mode(tmp_path) == "activation_record_invalid"


# ------------------------------------------------------------------------------------------------------------ pins
@pytest.mark.xfail(strict=True, reason="R8-V1: the validator requires only that the verification report cites the digest and carries a 'Verifier:' line; a report whose own conclusion is 'STAGE 4 FAIL' (every report of rounds 2-7 cites the "
                                       "digest and names a verifier) is accepted as the independent verification behind an activation record. The verdict line is never read.")
def test_a_record_built_from_a_report_that_concludes_stage_4_fail_is_refused(tmp_path):
    make_activated_tree(tmp_path)
    (tmp_path / "report.md").write_text(f"# Gate stage 4\nVerifier: r5-verifier\nmapping_digest {S.mapping_digest()}\n\n## Result: STAGE 4 FAIL\n17 pins stand.\n\nSTAGE 4 FAIL\n")
    git(tmp_path, "add", "-A"); git(tmp_path, "commit", "-qm", "failing report")
    rec = json.loads(rec_file(tmp_path).read_text())
    rec["commit"] = git(tmp_path, "rev-parse", "HEAD")
    rec_file(tmp_path).write_text(json.dumps(rec))
    assert mode(tmp_path) == "activation_record_invalid"


def test_a_valid_pass_report_is_what_the_pin_above_must_still_accept(tmp_path):
    make_activated_tree(tmp_path)
    (tmp_path / "report.md").write_text(f"# Gate stage 4\nVerifier: r5-verifier\nmapping_digest {S.mapping_digest()}\n\nSTAGE 4 PASS\n")
    git(tmp_path, "add", "-A"); git(tmp_path, "commit", "-qm", "pass report")
    rec = json.loads(rec_file(tmp_path).read_text())
    rec["commit"] = git(tmp_path, "rev-parse", "HEAD")
    rec_file(tmp_path).write_text(json.dumps(rec))
    assert mode(tmp_path) == "activation_record"


_CHILD = textwrap.dedent("""
    import resource, sys
    sys.path.insert(0, %r)
    from pathlib import Path
    from src.dataplatform import gate, gate_testing
    with gate_testing.use_root(Path(sys.argv[1])):
        src = gate.current_mode()["source"]
    print(src, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
""")


@pytest.mark.xfail(strict=True, reason="R8-C2: the activation record is read whole with no size limit: a sparse 300 MB file (a 2 GiB one took 4.3 GB of memory and 6 s in the probe) is loaded and decoded on every re-validation before it is found "
                                       "invalid. A record is a few hundred bytes; the read should be capped.")
def test_a_huge_sparse_record_is_refused_without_reading_it_whole(tmp_path):
    def child(tree):
        out = subprocess.run([sys.executable, "-c", _CHILD % str(REPO), str(tree)], capture_output=True, text=True, cwd=REPO, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=120)
        src, rss = out.stdout.split()
        return src, int(rss)
    plain = tmp_path / "plain"
    plain.mkdir()
    make_activated_tree(plain)
    big = tmp_path / "big"
    big.mkdir()
    make_activated_tree(big)
    with open(rec_file(big), "r+b") as fh:
        fh.seek(300 * 1024 * 1024)
        fh.write(b"}")
    assert child(plain)[0] == "activation_record"
    base_rss = child(plain)[1]
    src, rss = child(big)
    assert src == "activation_record_invalid" and rss < base_rss + 150, (src, rss, base_rss)               # reading 300 MB costs at least 300 MB (and the decoded copy as much again)


def _can_bind_mount(tmp):
    a, b = Path(tmp) / "_a", Path(tmp) / "_b"
    a.mkdir(); b.mkdir()
    ok = subprocess.run(["mount", "--bind", str(a), str(b)], capture_output=True).returncode == 0
    if ok:
        subprocess.run(["umount", str(b)], capture_output=True)
    return ok


@pytest.mark.xfail(strict=True, reason="R8-C3: config/ may be a BIND MOUNT of a directory outside the working tree (a real directory, not a symlink, on the same filesystem: os.path.ismount() is False and the realpath stays inside the repository), "
                                       "so a record living in any other directory activates the gate; round 7 refused only a symlinked config/.")
def test_a_bind_mounted_config_directory_holding_an_outside_record_is_refused(tmp_path):
    if os.geteuid() != 0 or not _can_bind_mount(tmp_path):
        pytest.skip("needs root and mount --bind")
    make_activated_tree(tmp_path)
    outside = tmp_path.parent / (tmp_path.name + "_ext")
    outside.mkdir()
    shutil.move(rec_file(tmp_path), outside / "gate_activation.json")
    assert subprocess.run(["mount", "--bind", str(outside), str(tmp_path / "config")], capture_output=True).returncode == 0
    try:
        assert mode(tmp_path) == "activation_record_invalid"
    finally:
        subprocess.run(["umount", str(tmp_path / "config")], capture_output=True)


# ------------------------------------------------------------------------------------------------------------ cache staleness
@pytest.mark.parametrize("how", ["rewrite_in_place", "replace_new_inode"])
def test_rapid_same_size_rewrites_with_the_mtime_restored_are_never_served_stale(tmp_path, how):
    make_activated_tree(tmp_path)
    f = rec_file(tmp_path)
    good = f.read_bytes()
    bad = good.replace(b'"enforce"', b'"Xnforce"')
    assert len(bad) == len(good)
    st = os.stat(f)
    wrong = []
    with gate_testing.use_root(tmp_path):
        for i in range(120):
            want_bad = i % 2 == 1
            data = bad if want_bad else good
            if how == "rewrite_in_place":
                f.write_bytes(data)
                os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
            else:
                t = f.with_name(f"x{i % 3}.tmp")
                t.write_bytes(data)
                os.utime(t, ns=(st.st_atime_ns, st.st_mtime_ns))
                os.replace(t, f)
            got = gate.current_mode()["source"]
            if got != ("activation_record_invalid" if want_bad else "activation_record"):
                wrong.append((i, got))
    assert not wrong, wrong[:5]


def test_two_rewrites_between_two_checks_leave_the_last_content_in_force(tmp_path):
    make_activated_tree(tmp_path)
    f = rec_file(tmp_path)
    good = f.read_bytes()
    bad = good.replace(b'"enforce"', b'"Xnforce"')
    st = os.stat(f)
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "activation_record"
        for data in (bad, good, bad):
            f.write_bytes(data)
            os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert gate.current_mode()["source"] == "activation_record_invalid"
        for data in (bad, good):
            f.write_bytes(data)
            os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert gate.current_mode()["source"] == "activation_record"


def test_the_cache_window_is_short_and_a_deleted_untracked_record_is_shadow_not_a_stale_enforce(tmp_path):
    make_activated_tree(tmp_path)
    assert gate.ACTIVATION_TTL_SECONDS <= 30
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "activation_record"
        rec_file(tmp_path).unlink()
        assert gate.current_mode()["source"] == "default"                                   # an UNTRACKED record that is deleted is a deactivation; a tracked one is damage (held in round 6)
