"""Corrected replacements (gate stage round 5, implementer-written) for two wave-1b identity tests whose premise was superseded by later work (S14.0.27 benchmark labels in src/framework/experiments.py; Wave 2 identity modules)."""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRE_PHASE2 = "16d55c5"


def _function_source(text: str, name: str) -> str:
    tree = ast.parse(text)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(text, node)


def test_spec_hash_is_byte_identical_to_the_pre_phase2_commit_and_still_does_not_use_the_new_identities():
    old = subprocess.run(["git", "show", f"{PRE_PHASE2}:src/framework/experiments.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    now = (ROOT / "src/framework/experiments.py").read_text(encoding="utf-8")
    assert _function_source(old, "spec_hash") == _function_source(now, "spec_hash")
    assert not re.search(r"dataplatform\.identity|identity_v2|identity_v3|bundle_dataset_hash|artifact_frame_hash", now)
    for path in ("src/framework/pipeline.py",):
        assert subprocess.run(["git", "diff", PRE_PHASE2, "HEAD", "--", path], cwd=ROOT, capture_output=True, text=True, check=True).stdout == "", path


def test_only_the_identity_modules_themselves_consume_the_identity_hashes():
    allowed = {"src/dataplatform/identity.py", "src/dataplatform/identity_v3.py", "src/experiment/identity_v2.py"}
    hits = []
    for p in (ROOT / "src").rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        if rel in allowed or "__pycache__" in rel:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"dataplatform\.identity|dataplatform import .*\bidentity\b|bundle_dataset_hash|artifact_frame_hash|identity_v2|identity_v3", text):
            hits.append(rel)
    assert all(h.startswith("src/dataplatform/") or h.startswith("src/experiment/") for h in hits), hits
