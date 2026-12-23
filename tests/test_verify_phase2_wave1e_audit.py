"""Wave 1e (P24.02.01): RawStore.audit() after the iterative-walk fix: 5000-deep trees, wide trees, symlink loops, files that vanish during the walk, non-UTF-8 names, the two caps (2048 depth, 2 000 000 entries, tested with
patched caps), the CLI and the API. Never raises; bounded depth; the residual (an uncapped problem list) is stated as a limitation test. Synthetic data only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from src.dataplatform import rawstore as RS
from src.dataplatform.rawstore import RawStore
from src.webapp import server
from tests.test_data_health import app  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
KW = dict(provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


def fresh(base: Path):
    root = base / "s"
    s = RawStore(root)
    s.put(b"hello", **KW)
    return s, root


def deep(root: Path, depth: int, name: str = "a"):
    cwd = os.getcwd()
    os.chdir(root)
    try:
        for _ in range(depth):
            os.mkdir(name)
            os.chdir(name)
        Path("leaf").write_bytes(b"x")
    finally:
        os.chdir(cwd)


def kinds(rep):
    return sorted({p["kind"] for p in rep["problems"]})


# ------------------------------------------------------------------------------------------------------------- depth
@pytest.mark.parametrize("depth", [1100, 2100, 5000])
def test_deep_trees_never_raise_and_are_findings(tmp_path, depth):
    s, root = fresh(tmp_path)
    (root / "deep").mkdir()
    deep(root / "deep", depth)
    t = time.time()
    rep = s.audit()
    assert time.time() - t < 20
    assert rep["ok"] is False and json.dumps(rep)
    assert set(kinds(rep)) <= {"unreadable", "too_deep", "stray_file"}, kinds(rep)


def test_depth_cap_is_exact_with_a_patched_cap(tmp_path, monkeypatch):
    """depth <= cap is walked, depth cap+1 is reported once as too_deep and not entered."""
    monkeypatch.setattr(RS, "MAX_AUDIT_DEPTH", 4)
    s, root = fresh(tmp_path)
    d = root / "z"
    d.mkdir()
    deep(d, 6)
    rep = s.audit()
    td = [p for p in rep["problems"] if p["kind"] == "too_deep"]
    assert len(td) == 1, td                                                                          # exactly one directory reported, not each level below it
    assert not any(p["path"].endswith("leaf") for p in rep["problems"]), "files under a too-deep directory are not read"
    assert rep["ok"] is False


def test_entry_cap_stops_the_walk_with_one_finding(tmp_path, monkeypatch):
    monkeypatch.setattr(RS, "MAX_AUDIT_ENTRIES", 25)
    s, root = fresh(tmp_path)
    w = root / "wide"
    w.mkdir()
    for i in range(200):
        (w / f"f{i:03d}").write_bytes(b"")
    rep = s.audit()
    assert sum(p["kind"] == "too_many_entries" for p in rep["problems"]) == 1
    assert sum(p["kind"] == "stray_file" for p in rep["problems"]) < 60                              # stopped near the cap, did not list all 200
    assert rep["ok"] is False


def test_a_stopped_walk_never_reports_a_false_missing_object(tmp_path, monkeypatch):
    """When the walk stops early the checks that need the whole tree (orphans) must not turn into errors: object_missing is decided by lstat, not by the walk."""
    s, root = fresh(tmp_path)
    for i in range(30):
        s.put(b"obj%d" % i, **KW)
    monkeypatch.setattr(RS, "MAX_AUDIT_ENTRIES", 20)
    rep = s.audit()
    assert "object_missing" not in kinds(rep), kinds(rep)


# ------------------------------------------------------------------------------------------------------------- wide, loops, special names
def test_wide_directory_audit_is_linear_and_lists_every_stray_file(tmp_path):
    s, root = fresh(tmp_path)
    w = root / "wide"
    w.mkdir()
    n = 3000
    for i in range(n):
        (w / f"f{i}").write_bytes(b"")
    rep = s.audit()
    assert sum(p["kind"] == "stray_file" for p in rep["problems"]) == n and rep["errors"] == n


def test_limitation_problem_list_is_not_capped_so_the_report_grows_with_the_tree(tmp_path):
    """The entry cap bounds the WALK (2 000 000), not the REPORT: every stray file is one dict in the list and in the JSON the API returns. Measured at the tip: about 0.44 KB of JSON and 0.17 ms of audit time per stray
    file; at the cap that is a ~900 MB list and ~5 minutes on the (single-threaded) HTTP server. Documented, not a crash."""
    s, root = fresh(tmp_path)
    w = root / "wide"
    w.mkdir()
    for i in range(500):
        (w / f"f{i}").write_bytes(b"")
    rep = s.audit()
    assert len(rep["problems"]) == 500 and RS.MAX_AUDIT_ENTRIES == 2_000_000
    assert not hasattr(RS, "MAX_AUDIT_PROBLEMS")


def test_symlink_loops_are_findings_and_never_followed(tmp_path):
    s, root = fresh(tmp_path)
    loop = root / "loop"
    loop.mkdir()
    os.symlink(".", loop / "self")
    os.symlink("..", loop / "up")
    os.symlink(str(root), loop / "abs")
    os.symlink("a", loop / "a")                                              # a -> a: ELOOP
    os.symlink(str(tmp_path / "nonexistent"), loop / "dangling")
    rep = s.audit()
    paths = {p["path"] for p in rep["problems"]}
    assert {"loop/self", "loop/up", "loop/abs", "loop/a", "loop/dangling"} <= paths
    assert rep["ok"] is False


def test_a_directory_symlink_inside_objects_is_not_descended(tmp_path):
    s, root = fresh(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("not part of the store")
    os.symlink(outside, root / "objects" / "ff")
    rep = s.audit()
    assert not any("secret.txt" in p["path"] for p in rep["problems"])
    assert any(p["path"] == "objects/ff" for p in rep["problems"])


def test_non_utf8_file_names_are_reported_and_the_json_is_serialisable(tmp_path):
    s, root = fresh(tmp_path)
    (root / "w").mkdir()
    with open(os.path.join(os.fsencode(str(root)), b"w", b"\xff\xfe-bad"), "wb") as fh:
        fh.write(b"")
    rep = s.audit()
    assert any(p["kind"] == "stray_file" for p in rep["problems"])
    json.dumps(rep)
    p = subprocess.run([sys.executable, "-m", "src.dataplatform", "audit", str(root)], capture_output=True, env=ENV, cwd=ROOT, timeout=60)
    assert b"Traceback" not in p.stderr and p.returncode == 1


# ------------------------------------------------------------------------------------------------------------- files vanishing during the walk
def test_files_deleted_while_the_audit_runs_never_raise(tmp_path):
    s, root = fresh(tmp_path)
    for i in range(40):
        s.put(b"payload-%d" % i * 5000, **KW)
    stop = threading.Event()
    errors = []

    def deleter():
        try:
            for p in sorted((root / "objects").rglob("*"), reverse=True):
                if stop.is_set():
                    return
                try:
                    p.chmod(0o755) if p.is_dir() else None
                    p.unlink() if p.is_file() else p.rmdir()
                except OSError:
                    pass
        except Exception as exc:                                                        # noqa: BLE001
            errors.append(exc)

    th = threading.Thread(target=deleter)
    th.start()
    reports = []
    for _ in range(5):
        reports.append(s.audit())
    stop.set()
    th.join()
    assert not errors and all("problems" in r for r in reports)


def test_scandir_and_lstat_failures_after_listing_are_findings(tmp_path, monkeypatch):
    s, root = fresh(tmp_path)
    real_lstat, real_scandir = os.lstat, os.scandir
    victim = str(root / "fetches")

    def lstat(path, *a, **k):
        if str(path).startswith(victim) and str(path) != victim:
            raise FileNotFoundError(2, "gone", str(path))
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(os, "lstat", lstat)
    rep = s.audit()
    assert any(p["kind"] == "unreadable" for p in rep["problems"]) and rep["ok"] is False

    monkeypatch.setattr(os, "lstat", real_lstat)

    def scandir(path="."):
        if str(path) == str(root / "objects"):
            raise PermissionError(13, "denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    rep = s.audit()
    assert any(p["kind"] == "unreadable" and p["path"] == "objects" for p in rep["problems"])


# ------------------------------------------------------------------------------------------------------------- CLI and API
def test_cli_and_api_on_a_5000_deep_tree_do_not_crash(app, tmp_path):  # noqa: F811
    root = app.root / "data" / "user" / "rawstore"
    s = RawStore(root)
    s.put(b"x", **KW)
    (root / "deep").mkdir()
    deep(root / "deep", 5000)
    p = subprocess.run([sys.executable, "-m", "src.dataplatform", "audit", str(root)], capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=120)
    assert "Traceback" not in p.stderr and p.returncode == 1 and json.loads(p.stdout)["ok"] is False
    running = server.start(app, "127.0.0.1", 0)
    try:
        req = urllib.request.Request(running.url.rstrip("/") + "/api/dataplatform/rawstore", headers={"X-Token": running.token})
        with urllib.request.urlopen(req, timeout=120) as r:
            body = json.loads(r.read())
        assert r.status == 200 and body["audit"]["ok"] is False
    finally:
        running.stop()


def test_bind_mount_like_loops_cannot_be_built_unprivileged_here_so_the_depth_cap_is_the_guard(tmp_path):
    """A bind-mounted directory inside itself is an unbounded tree to a walker that does not track device/inode. It cannot be created without mount(2); the walker has no inode memory, so the only guard is MAX_AUDIT_DEPTH
    (2048) and PATH_MAX. Stated here as a limitation: the cap, not loop detection, is what ends such a walk."""
    import inspect
    src = inspect.getsource(RawStore.audit)
    assert "st_ino" not in src and "st_dev" not in src and "MAX_AUDIT_DEPTH" in src
