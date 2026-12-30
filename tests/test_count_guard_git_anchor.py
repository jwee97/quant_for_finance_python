"""The frozen count-guard ledger files are anchored in GIT OBJECTS: the text committed at the anchor commit must equal the working copy.

A same-commit edit of a frozen file, the FROZEN_TIERS literal and the tier header would otherwise pass every in-tree check. The anchor commit is a literal here (a reviewed change to this
file is the only way to move it). When the git history is not available (a shallow clone, an export without .git) the test falls back to the in-tree check of
tests/test_count_guard_audit.py and says so in its skip reason."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# frozen file -> the commit that introduced it (full sha prefix; the content at that commit is the anchor)
ANCHORS = {
    "tests/count_guard_detected_r15_frozen.txt": "be96c08",
    "tests/count_guard_detected_r16_frozen.txt": "be96c08",
    "tests/count_guard_count_ledger_r13_baseline.txt": "22a5100",
    "tests/count_guard_detected_r17_frozen.txt": "e37e897",
    "tests/count_guard_detected_r18_frozen.txt": "4dc18bb",
}


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def _history_available() -> bool:
    if _git("rev-parse", "--is-inside-work-tree").returncode != 0:
        return False
    if _git("rev-parse", "--is-shallow-repository").stdout.strip() == "true":
        return False
    return all(_git("cat-file", "-e", f"{c}^{{commit}}").returncode == 0 for c in set(ANCHORS.values()))


@pytest.mark.parametrize("path,commit", sorted(ANCHORS.items()))
def test_a_frozen_ledger_file_equals_its_git_object_at_the_anchor_commit(path, commit):
    if not _history_available():
        pytest.skip("git history unavailable (shallow clone or no .git): the same-tree check in tests/test_count_guard_audit.py is the only anchor here")
    shown = _git("show", f"{commit}:{path}")
    assert shown.returncode == 0, f"{path} does not exist at the anchor commit {commit}"
    assert shown.stdout == (ROOT / path).read_text(encoding="utf-8"), f"{path} differs from the git object at {commit}: a frozen file is never edited"


def test_the_anchor_table_covers_every_frozen_file_the_tier_test_names():
    text = (ROOT / "tests" / "test_count_guard_audit.py").read_text(encoding="utf-8")
    import re
    named = set(re.findall(r"tests/count_guard_detected_r\d+_frozen\.txt", text))
    assert named - set(ANCHORS) == set(), f"a frozen file without a git anchor: {sorted(named - set(ANCHORS))}"
