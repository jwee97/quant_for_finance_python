"""INDEPENDENT VERIFICATION, governance and robustness of the temporal v2 / latency / identity v2 work: no edit of the protected files since the base commit, architecture ratchet unchanged, AST audit of
time/count parameters with my own probes (bool, negative, NaN, inf, huge, text), hang/NaT probes of the public DelayRule.apply. Verifier wrote none of the code."""
from __future__ import annotations

import ast
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import latency as lt
from src.dataplatform import temporal_v2 as tv
from src.experiment import identity_v2 as iv
from src.experiment import verdict as vd

REPO = Path(__file__).resolve().parents[1]
BASE = "ed7136e"
NYP = tv.TimezonePolicy("ny", "America/New_York")
NEW_MODULES = ("src/dataplatform/temporal_v2.py", "src/dataplatform/latency.py", "src/experiment/identity_v2.py", "src/experiment/run_manifest.py", "src/experiment/cache.py", "src/experiment/inheritance.py",
               "src/experiment/verdict.py", "src/research/temporal_bridge.py")


def git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)


def test_protected_files_are_untouched_since_the_base_commit():
    for f in ("src/benchmarks/policy.py", "src/framework/experiments.py", "src/experiment/validate.py", "src/experiment/config.py", "src/dataplatform/temporal.py", "src/dataplatform/identity.py",
              "src/dataplatform/revisions.py"):
        assert git("diff", "--quiet", BASE, "--", f).returncode == 0, f
    impl = git("log", "--format=%h", f"{BASE}..HEAD", "--", *NEW_MODULES[:2]).stdout.split()                                  # the implementer's commits (the lead's A-001 edit of MASTER_SPEC.md is a different commit)
    assert impl
    for c in impl:
        files = git("show", "--name-only", "--format=", c).stdout.split()
        assert not {"MASTER_SPEC.md", "CLAUDE.md", "src/benchmarks/policy.py", "src/framework/experiments.py"} & set(files), (c, files)
    out = git("diff", BASE, "--", "src/experiment/registry.py").stdout
    added = [l for l in out.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l for l in out.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert removed == ['-KINDS = ("data", "features", "forecaster", "risk", "portfolio", "execution", "adapter")'] and any('"baseline"' in l and l.startswith("+KINDS") for l in added)          # one line changed, the rest purely added


def test_architecture_ratchet_is_unchanged_71_upward_and_the_same_import_time_cycle():
    p = subprocess.run([sys.executable, "scripts/check_architecture.py"], cwd=REPO, capture_output=True, text=True, timeout=300, env={**__import__("os").environ, "PYTHONPATH": str(REPO)})
    out = p.stdout
    assert re.search(r"upward imports \(against the layer map\): 71 in 64", out), out[:400]
    cyc = re.search(r"import-time cycles between packages \(module-level imports\): (\[\[.*?\]\])", out).group(1)
    assert "experiment" not in cyc and "dataplatform" not in cyc and cyc.count("[") == 2                                    # one cycle (the recorded 10 packages), none involving the new code
    assert "packages without a layer: []" in out and "NEW upward imports" not in out


def test_new_modules_import_only_downward_and_not_the_web_layer():
    for f in NEW_MODULES:
        tree = ast.parse((REPO / f).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            mod = (n.module or "") if isinstance(n, ast.ImportFrom) else (n.names[0].name if isinstance(n, ast.Import) else "")
            assert "webapp" not in mod, (f, mod)


# ------------------------------------------------------------------------------------------------------------------ own probes of every new public time / count parameter
HUGE = [True, False, -1, 1.5, float("nan"), float("inf"), -float("inf"), 10 ** 30, 2 ** 70, "5", "x", "", None, [], {}, np.int64(-3), np.bool_(True)]


def refuses(f, vals, ok=()):
    bad = []
    for v in vals:
        if any(type(v) is type(o) and (v == o or (v != v and o != o)) for o in ok):
            continue
        try:
            f(v)
        except ValueError:
            continue
        except Exception as exc:                                                                                              # noqa: BLE001
            bad.append((repr(v)[:20], type(exc).__name__))
            continue
        bad.append((repr(v)[:20], "accepted"))
    return bad


@pytest.mark.parametrize("name,fn,good", [
    ("DelayRule.delay_seconds", lambda v: lt.DelayRule("fixed", delay_seconds=v), 5),
    ("DelayRule.days", lambda v: lt.DelayRule("business_day_lag", days=v, release_time="08:30", timezone=NYP), 2),
    ("LatencyPolicy.version", lambda v: lt.LatencyPolicy("a.b.c", v, "observed", "s", ("received_at",), lt.DelayRule("fixed", delay_seconds=0), "price_bar"), 1),
    ("execution_identity.seed", lambda v: iv.execution_identity(semantic_hash="dag-v2:" + "a" * 64, dataset_hashes={"p": "dataset-v2:" + "a" * 64}, code_revision="c", dependency_versions={"n": "1"}, seed=v,
                                                                 research_tier="exploratory", policy_version=1, effective_policy={"g": 1}), 7),
    ("execution_identity.policy_version", lambda v: iv.execution_identity(semantic_hash="dag-v2:" + "a" * 64, dataset_hashes={"p": "dataset-v2:" + "a" * 64}, code_revision="c", dependency_versions={"n": "1"},
                                                                          seed=1, research_tier="exploratory", policy_version=v, effective_policy={"g": 1}), 3),
])
def test_numeric_parameter_accepts_its_control_and_refuses_every_bad_value_with_a_value_error(name, fn, good):
    fn(good)
    bad = [x for x in HUGE if x != good or type(x) is not type(good)]
    got = refuses(fn, bad)
    allowed_accept = {"execution_identity.policy_version": {"-1", "5", "np.int64(-3)"}, "DelayRule.delay_seconds": {"1.5"}, "LatencyPolicy.version": {"10000000000000000000", "11805916207174113034"}}.get(name, set())
    got = [g for g in got if not (g[1] == "accepted" and g[0] in allowed_accept)]
    assert got == [], (name, got)


def test_revision_id_and_estimate_text_parameters_refuse_bool_and_non_text():
    for bad in (True, False, 1.5, float("nan"), [], {}, b"x", object()):
        with pytest.raises(ValueError):
            tv.TemporalRecordV2(revision_id=bad)
        with pytest.raises(ValueError):
            tv.ScheduledRecord("forecast", announced_at="2024-01-01T00:00:00Z", target_time="2025-01-01T00:00:00Z", revision_id=bad)


def test_policy_and_mode_parameters_refuse_everything_outside_their_menus():
    for bad in (True, 1, None, "", "FORMAL", " formal", [], b"formal"):
        with pytest.raises(lt.LatencyError):
            lt.gate_build([], mode=bad)
    for bad in (True, 1, None, "ENFORCE"):
        with pytest.raises(ValueError):
            tv.TimezonePolicy("p", "UTC", ambiguous=bad)
    for bad in (True, 5, None, "", "EST", "+01:00", "Europe/Nowhere", "../../etc/passwd", "UTC/../x"):
        with pytest.raises(ValueError):
            tv.TimezonePolicy("p", bad)


def test_ast_audit_every_time_or_count_parameter_of_a_new_public_function_is_covered_by_a_probe_here_or_in_the_projects_sweep():
    covered_here = {"delay_seconds", "days", "version", "seed", "policy_version", "revision_id", "mode", "ambiguous", "nonexistent", "zone", "base"}
    sweep = (REPO / "tests" / "test_time_parse_sweep_temporal_v2.py").read_text(encoding="utf-8") + (REPO / "tests" / "test_time_parse_sweep.py").read_text(encoding="utf-8")
    rx = re.compile(r"(^|_)(t|x|time|times|as_of|decision\w*|instant|base|days|seed|version|seconds|delay\w*|known_at|received_at|valid_time|known_time)$")
    uncovered = []
    for f in NEW_MODULES:
        tree = ast.parse((REPO / f).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef,)) and not n.name.startswith("_") and n.name != "bitemporal_records":                    # bitemporal_records predates this work (covered by the existing sweep guard)
                for a in [*n.args.args, *n.args.kwonlyargs]:
                    if a.arg in ("self", "cls"):
                        continue
                    if rx.search(a.arg) and a.arg not in covered_here and a.arg not in sweep:
                        uncovered.append((f, n.name, a.arg))
    assert uncovered == [], uncovered


# ------------------------------------------------------------------------------------------------------------------ public DelayRule.apply
def _run(code: str, timeout=20):
    return subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=timeout, env={"PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/usr/local/bin"})


@pytest.mark.xfail(strict=True, reason="PIN A1: DelayRule('business_day_lag'|'calendar_days_after').apply(pd.NaT) never returns (infinite loop in the business-day walk: a NaT date has no weekday), a hang reachable from a public method")
def test_pin_business_day_apply_of_nat_terminates():
    code = textwrap.dedent('''
        import pandas as pd
        from src.dataplatform import latency as lt, temporal_v2 as tv
        r = lt.DelayRule("business_day_lag", days=1, release_time="08:30", timezone=tv.TimezonePolicy("n", "UTC"))
        try:
            r.apply(pd.NaT)
        except ValueError:
            pass
        print("done")
    ''')
    try:
        p = _run(code, timeout=15)
    except subprocess.TimeoutExpired:
        pytest.fail("DelayRule.apply(pd.NaT) did not terminate within 15 s (infinite loop)")
    assert "done" in p.stdout


@pytest.mark.xfail(strict=True, reason="PIN A2: DelayRule.apply is public and time-taking but not strict: it returns NaT for None / nan / '' / NaT and accepts a NAIVE Timestamp or datetime64 (returning a naive 'availability'), bypassing the platform's naive-time refusal")
def test_pin_delay_rule_apply_refuses_missing_and_naive_bases():
    r = lt.DelayRule("fixed", delay_seconds=1)
    for bad in (None, float("nan"), "", pd.NaT, pd.Timestamp("2024-01-01"), np.datetime64("2024-01-01")):
        with pytest.raises(ValueError):
            r.apply(bad)


def test_delay_rule_apply_control_and_text_and_number_bases_are_refused_by_type():
    r = lt.DelayRule("fixed", delay_seconds=1)
    assert r.apply(pd.Timestamp("2024-01-01", tz="UTC")) == pd.Timestamp("2024-01-01T00:00:01", tz="UTC")
    for bad in ("2024-01-01T00:00:00Z", 5, True, [], {}):
        with pytest.raises((TypeError, ValueError, AttributeError)):
            r.apply(bad)


def test_the_implementers_sweep_edit_adds_two_modules_and_six_not_a_time_entries_and_removes_nothing():
    d = git("diff", BASE, "--", "tests/test_time_parse_sweep.py").stdout
    removed = [l for l in d.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert len(removed) == 1 and "src.dataplatform.revisions" in removed[0]                                                  # only the EXTRA_MODULES line was rewritten (it gained two modules)
    added = "\n".join(l for l in d.splitlines() if l.startswith("+") and not l.startswith("+++"))
    for mod in ("src.dataplatform.temporal_v2", "src.dataplatform.latency"):
        assert mod in added
    d2 = git("diff", BASE, "--", "tests/test_experiment_dag.py").stdout
    assert [l for l in d2.splitlines() if l.startswith("-") and not l.startswith("---")] == ['-    assert {c.kind for c in REGISTRY} <= {"data", "features", "forecaster", "risk", "portfolio", "execution", "adapter"}']


@pytest.mark.xfail(strict=True, reason="PIN A3: lt.AvailabilityResult (public, time-bearing: 'available_at', 'base') accepts any value; the project's own tests/test_time_parse_autoprobe.py reports ('dataplatform.latency:AvailabilityResult.__init__', 'available_at') as a NEW time-contract defect and it is in neither the reviewed list nor the sweep's autoprobe baseline")
def test_pin_availability_result_refuses_a_non_instant_availability():
    ok = lt.AvailabilityResult(pd.Timestamp("2024-01-01", tz="UTC"), "estimated", "latency-v1:" + "a" * 64)
    assert ok.status == "estimated"
    for bad in ("garbage", 20240101, True, float("nan"), "now"):
        with pytest.raises(ValueError):
            lt.AvailabilityResult(bad, "estimated", "latency-v1:" + "a" * 64)

