"""Round-20 replacements for older base-diff guards whose premise changed (NEW file; the older tests are retired in tests/retired_round17.txt with a reason each).

Round 20 (1) gates the zone-less clock text of ``RevisionStore.as_of / first_release / history`` (so revisions.py changed after the pinned tips, in exactly those three methods plus the new ``_gate_reads`` helper) and
(2) made content-hash version 3 the default of ``ml.provenance.frame_hash`` (a dataset committed now gets a version-3 id; the base-tree comparison is therefore made against the legacy version 2, stated explicitly).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
ROUND3_TIP = "8275367"
NEW_BASE = "4c5700c"
PROTECTED_OTHER = ("src/benchmarks/policy.py", "src/framework/experiments.py", "src/experiment/validate.py", "src/experiment/config.py", "src/dataplatform/temporal.py", "src/dataplatform/identity.py")
REVISIONS = "src/dataplatform/revisions.py"


def git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)


def _defs(src: str) -> dict:
    return {n.name: ast.dump(n) for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def test_replacement_protected_files_other_than_revisions_are_untouched_since_the_round3_tip_and_revisions_changed_only_in_the_read_gate():
    if git("cat-file", "-t", ROUND3_TIP).returncode != 0:
        pytest.skip("round-3 tip not available")
    for f in PROTECTED_OTHER:
        assert git("diff", "--quiet", ROUND3_TIP, "--", f).returncode == 0, f
    out = git("diff", ROUND3_TIP, "--", "src/experiment/registry.py").stdout
    assert [ln for ln in out.splitlines() if ln.startswith("-") and not ln.startswith("---")] == []
    old, new = _defs(git("show", f"{ROUND3_TIP}:{REVISIONS}").stdout), _defs((REPO / REVISIONS).read_text(encoding="utf-8"))
    assert {k for k in set(old) | set(new) if old.get(k) != new.get(k)} <= {"RevisionStore", "_gate_reads", "as_of", "first_release", "history"}
    assert "_gate_reads" in new and "_gate_reads" not in old                                              # round 20 added the one read gate


def test_replacement_protected_files_have_no_diff_since_the_new_base_commit_except_the_read_gate_in_revisions():
    if git("cat-file", "-t", NEW_BASE).returncode != 0:
        pytest.skip("base commit not available")
    for f in PROTECTED_OTHER:
        assert git("diff", "--quiet", NEW_BASE, "--", f).returncode == 0, f
    old, new = _defs(git("show", f"{NEW_BASE}:{REVISIONS}").stdout), _defs((REPO / REVISIONS).read_text(encoding="utf-8"))
    assert {k for k in set(old) | set(new) if old.get(k) != new.get(k)} == {"RevisionStore", "_gate_reads", "as_of", "first_release", "history"}
    from src.dataplatform.revisions import RevisionStore
    import inspect
    for m in ("as_of", "first_release", "history"):
        assert inspect.signature(getattr(RevisionStore, m)).parameters["naive_clock"].default == "refuse"


_COMMIT = textwrap.dedent("""
    import sys, json, pandas as pd
    import src.ml.provenance as pv
    pv.frame_hash.__defaults__ = (2,)                      # the legacy content hash the base tree used
    from src.research import datalayer as dl
    vs = dl.DatasetVersions(sys.argv[1])
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]}, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True))
    i1 = vs.commit("px", df, known_at="2024-01-05", source="simulated")
    v1 = i1["version"] if isinstance(i1, dict) else i1
    i2 = vs.commit("px", df.assign(a=df.a * 2), known_at="2024-01-06", source="simulated", parent=v1)
    v2 = i2["version"] if isinstance(i2, dict) else i2
    em = dl.experiment_manifest({"d": ("px", v2)}, vs, code_hash="abc", seed=3, params={"k": 1})
    m = vs.manifest("px", v1)
    print(json.dumps({"v1": v1, "v2": v2, "content": m["content"], "keys": sorted(m), "em": em["manifest_id"], "verify": vs.verify("px", v2)["ok"]}))
""")


def _run(code, cwd, *args):
    env = {**os.environ, "PYTHONPATH": str(cwd), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"}
    p = subprocess.run([sys.executable, "-c", code, *map(str, args)], cwd=cwd, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def base_tree(tmp_path_factory):
    d = tmp_path_factory.mktemp("base_tree")
    arch = subprocess.run(["git", "archive", "ed7136e", "src"], cwd=REPO, capture_output=True)
    if arch.returncode != 0:
        pytest.skip("base commit ed7136e not available")
    subprocess.run(["tar", "-x", "-C", str(d)], input=arch.stdout, check=True)
    return d


def test_replacement_version_0_and_version_1_manifests_have_identical_ids_content_and_experiment_manifest_ids_under_the_legacy_hash(tmp_path, base_tree):
    old_code = _COMMIT.replace("import src.ml.provenance as pv\n", "").replace("pv.frame_hash.__defaults__ = (2,)                      # the legacy content hash the base tree used\n", "")
    old, new = _run(old_code, base_tree, tmp_path / "old"), _run(_COMMIT, REPO, tmp_path / "new")
    assert "schema_version" not in old["keys"] and "schema_version" in new["keys"]
    strip = lambda c: {k: v for k, v in c.items() if k != "hash_version"}  # noqa: E731  (the new manifest names its hash version; the base tree has no such key)
    assert (old["v1"], old["v2"], strip(old["content"]), old["em"]) == (new["v1"], new["v2"], strip(new["content"]), new["em"])
    assert new["content"]["hash_version"] == 2 and "hash_version" not in old["content"]
    assert old["verify"] and new["verify"]


def test_replacement_a_version_zero_manifest_written_by_the_base_commit_verifies_unchanged_and_the_new_tree_commits_the_same_id_under_the_legacy_hash(tmp_path, base_tree):
    code_old = textwrap.dedent("""
        import json, sys, pandas as pd
        from src.research.datalayer import DatasetVersions, experiment_manifest
        v = DatasetVersions(sys.argv[1])
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", None, "z"]}, index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
        m = v.commit("px", df, known_at="2024-02-01T00:00:00Z")
        child = v.commit("px", df.assign(a=df.a * 2), parent=m["version"], known_at="2024-02-02T00:00:00Z")
        em = experiment_manifest({"prices": ("px", child["version"])}, v, code_hash="abc", seed=3, params={"k": 1})
        print(json.dumps({"v0": m["version"], "v1": child["version"], "has_schema": "schema_version" in m, "content": m["content"]["sha256"], "em": em["manifest_id"]}))
    """)
    ref = _run(code_old, base_tree, tmp_path / "dv_old")
    assert ref["has_schema"] is False
    from src.research.datalayer import DatasetVersions, experiment_manifest
    dv = DatasetVersions(tmp_path / "dv_old")
    mp0 = tmp_path / "dv_old" / "px" / ref["v0"] / "manifest.json"
    before = mp0.read_bytes()
    assert dv.verify("px", ref["v0"])["ok"] and dv.verify("px", ref["v1"])["ok"]                    # an old (legacy-hash) manifest verifies as before, and its child does
    assert dv.manifest("px", ref["v0"])["content"]["sha256"] == ref["content"] and "schema_version" not in dv.manifest("px", ref["v0"])
    em = experiment_manifest({"prices": ("px", ref["v1"])}, dv, code_hash="abc", seed=3, params={"k": 1})
    assert em["manifest_id"] == ref["em"]
    assert mp0.read_bytes() == before
    from src.ml import provenance as pv
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", None, "z"]}, index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
    saved = pv.frame_hash.__defaults__
    pv.frame_hash.__defaults__ = (2,)
    try:
        m = DatasetVersions(tmp_path / "dv_new").commit("px", df, known_at="2024-02-01T00:00:00Z")
    finally:
        pv.frame_hash.__defaults__ = saved
    assert m["version"] == ref["v0"] and m["content"]["sha256"] == ref["content"] and m["schema_version"] == 1
    m3 = DatasetVersions(tmp_path / "dv_v3").commit("px", df, known_at="2024-02-01T00:00:00Z")
    assert m3["content"]["hash_version"] == 3 and m3["version"] != ref["v0"]                        # the default hash is now version 3: a different, injective id
