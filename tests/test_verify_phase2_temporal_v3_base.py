"""INDEPENDENT VERIFICATION round 3 (temporal v3): base-diff guards moved to a newer base commit, with the diffs since the OLD base (ed7136e) read and pinned as the only approved changes.

The verifier wrote none of the code. NEW base = 4c5700c, the tip at which this verification started. Why a newer base: the OLD guards ('unchanged since ed7136e') stopped being true because three OWNER-APPROVED
edits landed on the guarded files AFTER ed7136e and BEFORE 4c5700c:
  * src/benchmarks/policy.py: S14.0.27 fixer (96a2dbf, d22ebbd): invalid QUANT_BENCHMARK_GATE fails CLOSED, A-001 status text, @checked_counts on paired_loss_test;
  * src/framework/experiments.py: S14.0.27 fixer (96a2dbf, a3d4146): additive validation_label / validation_json columns and label-aware ordering; spec_hash untouched;
  * src/dataplatform/identity.py: Section 5 fixer (d22ebbd): a SAFE Arrow timestamp cast (out-of-range refused instead of wrapped); dataset-v2 hashes unchanged;
  * src/dataplatform/revisions.py: Section 5 round 17 (e37e897): the strict naive-clock gate on append (default 'refuse'; legacy 'utc' opt-in).
The tests below pin each of those diffs STRUCTURALLY against the OLD tree (git archive of ed7136e), so a later unapproved edit (a new policy family, a changed spec_hash, a changed dataset-v2 hash) fails here.

Old tests retired by this file (judged individually, see the verification record in tracking/updates/verify_phase2_temporal3.json):
  RETIRED test_verify_phase2_temporal_v2_governance.py::test_protected_files_are_untouched_since_the_base_commit  (premise: 'no diff since ed7136e' is false for the approved edits above; replaced below)
  RETIRED test_verify_phase2_temporal_v2_governance.py::test_the_implementers_sweep_edit_adds_two_modules_and_six_not_a_time_entries_and_removes_nothing  (premise: the sweep file was later edited by Section 5)
  RETIRED test_verify_phase2_temporal_v2_identity.py::test_legacy_source_files_are_unchanged_since_the_base_commit  (same premise as the first)
  RETIRED test_verify_phase2_temporal_v2r2_identity.py::test_dataset_v2_hashes_of_200_fixtures_are_byte_identical_to_the_base_commit  (its first half stays true and is repeated below; its second half 'identity.py has no diff' is false)
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
OLD = "ed7136e"
NEW = "4c5700c"
PROTECTED = ("src/benchmarks/policy.py", "src/framework/experiments.py", "src/experiment/validate.py", "src/experiment/config.py", "src/dataplatform/temporal.py", "src/dataplatform/identity.py",
             "src/dataplatform/revisions.py")


def git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)


def _have(c):
    return git("cat-file", "-e", c + "^{commit}").returncode == 0


pytestmark = pytest.mark.skipif(not (_have(OLD) and _have(NEW)), reason="base commits not available")


@pytest.fixture(scope="module")
def old_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("old_tree")
    arch = subprocess.run(["git", "archive", OLD, "src"], cwd=REPO, capture_output=True)
    assert arch.returncode == 0
    subprocess.run(["tar", "-x", "-C", str(root)], input=arch.stdout, check=True)
    return root


def _run_in(root, code, env_extra=None, timeout=300):
    env = {k: v for k, v in os.environ.items() if k != "QUANT_BENCHMARK_GATE"}
    env.update({"PYTHONPATH": str(root), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", **(env_extra or {})})
    p = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, env=env, timeout=timeout)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------------------------------ guards at the NEW base
def test_protected_files_have_no_diff_since_the_new_base_commit():
    for f in PROTECTED:
        assert git("diff", "--quiet", NEW, "--", f).returncode == 0, f"{f} differs from {NEW}: an edit after the verified tip"


def test_the_only_protected_files_that_changed_since_the_old_base_are_the_four_approved_ones():
    changed = {f for f in PROTECTED if git("diff", "--quiet", OLD, "--", f).returncode != 0}
    assert changed == {"src/benchmarks/policy.py", "src/framework/experiments.py", "src/dataplatform/identity.py", "src/dataplatform/revisions.py"}, changed
    for f in ("src/experiment/validate.py", "src/experiment/config.py", "src/dataplatform/temporal.py"):
        assert git("diff", "--quiet", OLD, "--", f).returncode == 0


# ------------------------------------------------------------------------------------------------------------------ src/benchmarks/policy.py: tightens only, no new family
POLICY_DUMP = textwrap.dedent("""
    import json, dataclasses
    from src.benchmarks import policy as bp
    out = {"version": bp.VERSION, "tiers": list(bp.TIERS), "modes": list(bp.RESEARCH_MODES),
           "policies": {k: json.loads(json.dumps(dataclasses.asdict(v), default=str, sort_keys=True)) for k, v in sorted(bp.POLICIES.items())},
           "targets": json.loads(json.dumps(bp.TARGET_FAMILIES, default=str, sort_keys=True)), "unvalidated": bp.UNVALIDATED}
    print(json.dumps(out, sort_keys=True))
""")


def test_policy_registry_is_identical_to_the_old_base_no_family_added_or_changed(old_tree):
    old, new = _run_in(old_tree, POLICY_DUMP), _run_in(REPO, POLICY_DUMP)
    assert len(new["policies"]) == 11 and new["version"] == old["version"] == 1
    assert old == new, [k for k in old if old[k] != new[k]]


def test_the_only_non_comment_functions_changed_in_policy_py_are_operator_floor_research_mode_and_the_count_decorator():
    def funcs(src):
        t = ast.parse(src)
        return {n.name: ast.dump(n) for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}
    o = funcs(git("show", f"{OLD}:src/benchmarks/policy.py").stdout)
    n = funcs((REPO / "src/benchmarks/policy.py").read_text(encoding="utf-8"))
    changed = {k for k in o if k in n and o[k] != n[k]}
    added = set(n) - set(o)
    removed = set(o) - set(n)
    assert removed == set(), removed
    assert added == {"operator_floor_invalid"}, added
    assert changed == {"paired_loss_test", "operator_floor", "research_mode"}, changed


@pytest.mark.parametrize("raw", [None, "enforce", "flag", "ENFORCE", " enforce", "off", "", "0", "true", "garbage", "Flag"])
def test_operator_floor_is_never_looser_than_the_old_base(old_tree, raw):
    code = "import json\nfrom src.benchmarks import policy as bp\nprint(json.dumps(bp.operator_floor()))"
    env = {} if raw is None else {"QUANT_BENCHMARK_GATE": raw}
    o, n = _run_in(old_tree, code, env), _run_in(REPO, code, env)
    assert (not o) or n, f"the floor loosened for {raw!r}"                                  # old True implies new True
    assert n == (raw is not None and raw != "flag")
    if raw in ("enforce",):
        assert o and n
    if raw in (None, "flag"):
        assert (not o) and (not n)                                                          # the two documented permissive settings are unchanged


def test_the_paired_loss_test_wrapper_does_not_change_a_valid_result(old_tree):
    code = textwrap.dedent("""
        import json, numpy as np
        from src.benchmarks import policy as bp
        r = np.random.default_rng(3); a, b = r.normal(size=80), r.normal(size=80) + 0.2
        print(json.dumps([bp.paired_loss_test(a, b, lag=lag) for lag in (0, 1, 3)], default=str, sort_keys=True))
    """)
    assert _run_in(old_tree, code) == _run_in(REPO, code)


# ------------------------------------------------------------------------------------------------------------------ src/framework/experiments.py: spec_hash and the flat hashes untouched, columns additive
def test_framework_experiments_spec_hash_source_is_byte_identical_and_only_additive_columns_changed():
    def fn_src(src, name):
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.FunctionDef) and n.name == name:
                return ast.dump(n)
    o, n = git("show", f"{OLD}:src/framework/experiments.py").stdout, (REPO / "src/framework/experiments.py").read_text(encoding="utf-8")
    for name in ("spec_hash", "git_commit", "_scalar"):
        assert fn_src(o, name) is not None and fn_src(o, name) == fn_src(n, name), name
    d = git("diff", OLD, NEW, "--", "src/framework/experiments.py").stdout
    removed = [l for l in d.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert len(removed) <= 8, removed                                                        # a handful of lines widened; nothing about spec_hash


def test_a_spec_hash_of_the_old_and_new_tree_agree_on_100_specs(old_tree):
    code = textwrap.dedent("""
        import json
        from src.framework.experiments import spec_hash
        from src.framework.pipeline import PipelineSpec
        out = [spec_hash(PipelineSpec(name=f"x{i % 5}", models=[{"name": "ridge", "alpha": float(i % 9) / 3}], notes="n" * (i % 4)), f"k{i % 6}") for i in range(100)]
        print(json.dumps(out))
    """)
    a, b = _run_in(old_tree, code), _run_in(REPO, code)
    assert a == b and len(set(a)) > 20


# ------------------------------------------------------------------------------------------------------------------ src/dataplatform/identity.py: dataset-v2 hashes byte-identical
FIXTURES = textwrap.dedent("""
    import json, numpy as np, pandas as pd
    from src.dataplatform import identity as di
    rng = np.random.default_rng(777)
    out = []
    for i in range(200):
        n = int(rng.integers(0, 25))
        cols = {}
        for j in range(int(rng.integers(1, 6))):
            kind = int(rng.integers(0, 9))
            if kind == 0:
                cols[f"f{j}"] = rng.normal(size=n)
            elif kind == 1:
                cols[f"i{j}"] = rng.integers(-5, 5, size=n)
            elif kind == 2:
                cols[f"s{j}"] = rng.choice(["a", "bb", "c d", None], size=n)
            elif kind == 3:
                cols[f"b{j}"] = rng.integers(0, 2, size=n).astype(bool)
            elif kind == 4:
                x = rng.normal(size=n); x[rng.random(n) < 0.3] = np.nan; cols[f"n{j}"] = x
            elif kind == 5:
                cols[f"t{j}"] = pd.to_datetime(rng.integers(0, 10**9, size=n), unit="s", utc=True)
            elif kind == 6:
                cols[f"z{j}"] = pd.array(rng.integers(0, 9, size=n), dtype="Int64").copy()
            elif kind == 7:
                cols[f"c{j}"] = pd.Categorical(rng.choice(["u", "v", "w"], size=n))
            else:
                x = rng.normal(size=n); x[: n // 2] = -0.0; cols[f"m{j}"] = x
        df = pd.DataFrame(cols, index=pd.to_datetime(np.arange(n) * 86400, unit="s", utc=True))
        out.append([di.dataset_hash({"x": df}), di.dataset_hash({"x": df, "y": df.iloc[::-1]}), di.dataset_hash({"x": df}, column_order="sorted")])
    # Arrow-backed timestamps: the ONE code path the Section 5 edit touched
    for u in ("s", "ms", "us", "ns"):
        for tz in (None, "UTC", "Asia/Singapore"):
            s = pd.Series(pd.to_datetime([0, 86400, 5 * 86400], unit="s", utc=tz is not None)).astype(f"timestamp[{u}{', tz=' + tz if tz else ''}][pyarrow]")
            out.append([di.dataset_hash({"x": pd.DataFrame({"t": s})})])
    print(json.dumps(out))
""")


def test_dataset_v2_hashes_of_200_fixtures_plus_arrow_timestamps_are_byte_identical_to_the_old_base(old_tree):
    old, new = _run_in(old_tree, FIXTURES), _run_in(REPO, FIXTURES)
    assert len(old) == len(new) == 212 and old == new
    assert all(h.startswith("dataset-v2:") for row in new for h in row)


def test_identity_py_diff_is_confined_to_the_arrow_timestamp_branch_of__column():
    def fns(src):
        return {n.name: ast.dump(n) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)}
    o, n = fns(git("show", f"{OLD}:src/dataplatform/identity.py").stdout), fns((REPO / "src/dataplatform/identity.py").read_text(encoding="utf-8"))
    assert set(o) == set(n)
    assert {k for k in o if o[k] != n[k]} == {"_column"}


def test_the_arrow_timestamp_edit_only_tightens_an_out_of_range_instant_is_refused_not_wrapped(old_tree):
    code = textwrap.dedent("""
        import json, pandas as pd, pyarrow as pa
        from src.dataplatform import identity as di
        s = pd.Series(pd.arrays.ArrowExtensionArray(pa.array([__import__("datetime").datetime(3000, 1, 1)], type=pa.timestamp("us"))))
        try:
            print(json.dumps(["ok", di.dataset_hash({"x": pd.DataFrame({"t": s})})]))
        except ValueError as exc:
            print(json.dumps(["refused", str(exc)[:40]]))
    """)
    o, n = _run_in(old_tree, code), _run_in(REPO, code)
    assert n[0] == "refused"                                                                  # new: refuses
    assert o[0] in ("ok", "refused")                                                           # old: wrapped into another instant (or already refused); never the reverse


# ------------------------------------------------------------------------------------------------------------------ src/dataplatform/revisions.py: strict by default, legacy by explicit opt-in
def test_revisions_py_changed_only_in_append_and_append_many_and_the_import():
    def fns(src):
        return {n.name: ast.dump(n) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)}
    o, n = fns(git("show", f"{OLD}:src/dataplatform/revisions.py").stdout), fns((REPO / "src/dataplatform/revisions.py").read_text(encoding="utf-8"))
    assert set(o) == set(n)
    assert {k for k in o if o[k] != n[k]} == {"append", "append_many"}


# ------------------------------------------------------------------------------------------------------------------ the sweep edit, re-stated at the new base
def test_sweep_file_edits_since_the_old_base_are_the_implementers_two_modules_and_the_section5_probe_fix_only():
    d = git("diff", OLD, NEW, "--", "tests/test_time_parse_sweep.py").stdout
    removed = [l for l in d.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert len(removed) == 2, removed
    assert any("src.dataplatform.revisions" in r for r in removed)                                                                            # the module-list line gained two modules
    assert any("IdentifierAssertion" in r for r in removed)                                                                                    # the Section 5 probe fixture (a valid_to) was corrected
    added = "\n".join(l for l in d.splitlines() if l.startswith("+") and not l.startswith("+++"))
    for mod in ("src.dataplatform.temporal_v2", "src.dataplatform.latency"):
        assert mod in added
    d2 = git("diff", OLD, NEW, "--", "tests/test_experiment_dag.py").stdout
    assert [l for l in d2.splitlines() if l.startswith("-") and not l.startswith("---")] == ['-    assert {c.kind for c in REGISTRY} <= {"data", "features", "forecaster", "risk", "portfolio", "execution", "adapter"}']


def test_replacement_for_retired_revisions_sub_millisecond_refusal_with_an_explicit_zone(tmp_path):
    """RETIRED: tests/test_dataplatform_revisions.py::test_invalid_input_is_refused_and_nothing_is_written[args7-sub-millisecond]. It fed a ZONE-LESS clock time and matched the message 'sub-millisecond'; the strict naive-clock gate
    (owner directive) now refuses it earlier with a different message. Premise change is legitimate; the sub-millisecond refusal itself is re-asserted here with an explicit zone."""
    from src.dataplatform import revisions as rv
    import re
    st = rv.RevisionStore(tmp_path / "raw", "ecb", "euro_fx_reference_rates")
    with pytest.raises(Exception, match=re.compile("sub-millisecond")):
        st.append("S", "2026-01-01T00:00:00Z", "2026-01-02T00:00:00.0005Z", 1.0)
    with pytest.raises(Exception, match="explicit zone"):
        st.append("S", "2026-01-01T00:00:00Z", "2026-01-02T00:00:00.0005", 1.0)
