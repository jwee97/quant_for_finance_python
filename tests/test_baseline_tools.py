"""scripts/run_baseline.py failure classification and scripts/baseline_environment.py: classes follow the recorded isolated reruns (at most one per test), infrastructure and dependency signals,
the known-environmental registry (never inferred), the clean-suite verdict, and the environment record's required fields.  Everything runs on temporary files; no suite is executed except one
trivial isolated rerun."""
from __future__ import annotations

import csv
import json

import pytest

from scripts import baseline_environment as BE
from scripts import run_baseline as RB

T1 = "tests/test_tracker_layer_results.py::test_verified_still_needs_allow_verified"


@pytest.fixture()
def base(tmp_path, monkeypatch):
    out = tmp_path / "baseline"
    (out / "chunks").mkdir(parents=True)
    for name, val in (("OUT", out), ("CHUNKS", out / "chunks"), ("STATUS", out / "status.csv"), ("RERUNS", out / "reruns.csv"), ("COMMITS", out / "chunk_commits.csv"), ("KNOWN", out / "known_environmental.json")):
        monkeypatch.setattr(RB, name, val)
    return out


def _status(base, rows):
    with (base / "status.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chunk", "files", "exit", "passed", "failed", "errors", "skipped", "seconds", "first_file", "last_file"])
        w.writeheader()
        for r in rows:
            w.writerow({"files": 1, "passed": 1, "failed": 0, "errors": 0, "skipped": 0, "seconds": 1, "first_file": "tests/test_a.py", "last_file": "tests/test_a.py"} | r)


def _log(base, chunk, text):
    (base / "chunks" / f"{chunk}.txt").write_text(text)


def test_failed_test_lines_are_parsed_from_the_short_summary():
    text = "x\nFAILED tests/test_a.py::test_one - AssertionError: 1 != 2\nERROR tests/test_b.py::TestC::test_two\n1 failed\n"
    assert RB.failed_tests(text) == [("FAILED", "tests/test_a.py::test_one", "AssertionError: 1 != 2"), ("ERROR", "tests/test_b.py::TestC::test_two", "")]


def test_classes_follow_recorded_reruns_and_signals(base):
    _status(base, [{"chunk": "000", "exit": 1, "failed": 5}, {"chunk": "001", "exit": 137, "failed": 0}, {"chunk": "002", "exit": 0}])
    _log(base, "000", "\n".join(["FAILED tests/test_a.py::t_flaky - Timeout 30000ms exceeded", "FAILED tests/test_a.py::t_broken - assert 1 == 2", "FAILED tests/test_a.py::t_dep - ModuleNotFoundError: No module named 'foo'",
                                  "FAILED tests/test_a.py::t_env - boom", "FAILED tests/test_a.py::t_new - boom", "1 failed"]))
    _log(base, "001", "worker 'gw0' crashed while running\n")
    (base / "known_environmental.json").write_text(json.dumps([{"test": "tests/test_a.py::t_env", "reason": "needs a GPU", "evidence": "run on a CPU-only host: skipped upstream"}, {"test": "tests/test_a.py::t_new", "reason": "no evidence field"}]))
    for t, outcome in (("tests/test_a.py::t_flaky", "passed"), ("tests/test_a.py::t_broken", "failed")):
        RB._append_csv(base / "reruns.csv", RB.RERUN_FIELDS, {"test": t, "rerun_outcome": outcome, "rerun_exit": 0 if outcome == "passed" else 1})
    a = RB.analyse()
    cls = {x["test"]: x["class"] for x in a["failures"]}
    assert cls == {"tests/test_a.py::t_flaky": "load-sensitive", "tests/test_a.py::t_broken": "deterministic", "tests/test_a.py::t_dep": "unavailable dependency",
                   "tests/test_a.py::t_env": "known-environmental", "tests/test_a.py::t_new": "not rerun", "(no failing test id in the log)": "infrastructure"}, "a registry entry without evidence is ignored"
    assert a["classes"]["not rerun"] == 1 and a["clean_suite_claim_permitted"] is False


def test_a_rerun_timeout_is_infrastructure_and_an_unexecuted_rerun_is_not_a_verdict(base):
    _status(base, [{"chunk": "000", "exit": 1}])
    _log(base, "000", "FAILED tests/test_a.py::t_slow - x\nFAILED tests/test_a.py::t_gone - y\n")
    RB._append_csv(base / "reruns.csv", RB.RERUN_FIELDS, {"test": "tests/test_a.py::t_slow", "rerun_outcome": "timeout", "rerun_exit": 124})
    RB._append_csv(base / "reruns.csv", RB.RERUN_FIELDS, {"test": "tests/test_a.py::t_gone", "rerun_outcome": "error", "rerun_exit": 4})
    cls = {x["test"]: x["class"] for x in RB.analyse()["failures"]}
    assert cls == {"tests/test_a.py::t_slow": "infrastructure", "tests/test_a.py::t_gone": "not rerun"}


def test_clean_verdict_needs_zero_exits_commits_and_full_coverage(base, monkeypatch):
    files = sorted(str(p.relative_to(RB.ROOT)) for p in (RB.ROOT / "tests").rglob("test_*.py"))
    _status(base, [{"chunk": "000", "exit": 0, "first_file": files[0], "last_file": files[-1], "files": len(files)}])
    a = RB.analyse()
    assert not a["clean_suite_claim_permitted"] and any("no recorded commit" in w for w in a["why_not_clean"]), "legacy chunks without a recorded commit never support a clean claim"
    RB._append_csv(base / "chunk_commits.csv", ["chunk", "commit", "dirty", "workers", "pinned_env", "seconds"], {"chunk": "000", "commit": "a" * 40, "dirty": 0, "workers": 2})
    assert RB.analyse()["clean_suite_claim_permitted"] is True
    _status(base, [{"chunk": "000", "exit": 0, "first_file": files[0], "last_file": files[3], "files": 4}])
    a = RB.analyse()
    assert not a["clean_suite_claim_permitted"] and any("fall in no recorded chunk range" in w for w in a["why_not_clean"])
    assert RB.analyse()["coverage"]["test_files_now"] == len(files)


def test_rerun_is_isolated_single_and_never_repeated(base, capsys):
    _status(base, [{"chunk": "000", "exit": 1}, {"chunk": "001", "exit": 1}])
    for c in ("000", "001"):                                                # the same test failed in two chunks: still one rerun
        _log(base, c, f"FAILED {T1} - flake\nFAILED tests/test_a.py::t_dep - ModuleNotFoundError: x\n")
    RB.rerun_failures(timeout=120)
    rows = list(csv.DictReader((base / "reruns.csv").open()))
    assert [r["test"] for r in rows] == [T1] and rows[0]["rerun_outcome"] == "passed" and "-n 0" in rows[0]["rerun_command"] and rows[0]["rerun_commit"]
    RB.rerun_failures(timeout=120)
    assert len(list(csv.DictReader((base / "reruns.csv").open()))) == 1, "a second invocation reruns nothing"
    assert {x["class"] for x in RB.analyse()["failures"] if x["test"] == T1} == {"load-sensitive"}


def test_report_json_roundtrip_and_text(base, capsys):
    _status(base, [{"chunk": "000", "exit": 1, "failed": 1}])
    _log(base, "000", "FAILED tests/test_a.py::t - x\n")
    RB.report()
    out = capsys.readouterr().out
    assert "1 chunks recorded" in out and "[not rerun]" in out and "clean-suite claim permitted: NO" in out
    RB.report(as_json=True)
    assert json.loads(capsys.readouterr().out.split("\n", 1)[1])["classes"] == {"not rerun": 1}


def test_environment_record_has_the_required_fields(tmp_path):
    rec = BE.write(tmp_path / "env.json", workers=2, chunk_size=12)
    on_disk = json.loads((tmp_path / "env.json").read_text())
    assert on_disk["git"]["commit"] == rec["git"]["commit"] and len(rec["git"]["commit"]) == 40
    for k in ("numpy", "scipy", "pandas", "pyarrow", "torch", "duckdb", "sklearn", "statsmodels", "threadpoolctl"):
        assert k in rec["dependencies"]
    assert rec["dependencies"]["numpy"] != "not installed" and rec["python"]["version"].count(".") == 2
    assert rec["os"]["system"] and rec["cpu"]["logical_cpus"] and "cuda_available" in rec["gpu"]
    assert set(rec["blas_openmp"]["environment"]) >= {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"} and "PYTHONHASHSEED" in rec["seeds"]["environment"]
    assert rec["test_workers"] == 2 and "--workers 2" in rec["command"]["runner"] and "-n 0" in rec["command"]["isolated_rerun"]


def test_environment_reports_missing_dependency_as_not_installed(monkeypatch):
    from importlib import metadata

    real = metadata.version
    monkeypatch.setattr(metadata, "version", lambda d: (_ for _ in ()).throw(metadata.PackageNotFoundError(d)) if d == "duckdb" else real(d))
    assert BE.dependency_versions()["duckdb"] == "not installed"
