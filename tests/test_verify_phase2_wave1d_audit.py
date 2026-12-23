"""Wave 1d independent re-verification of RawStore.audit() (P24.02.01): hypothesis fuzz of the store DIRECTORY STRUCTURE and of fetch-record JSON (500+ cases each), special files (symlink loops, FIFO, socket, huge
files), an unprivileged user (permission denied), a file removed during the audit, the CLI (exit codes, no traceback) and the API (200). Synthetic data only; no network."""
from __future__ import annotations

import json
import os
import pwd
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.dataplatform import rawstore as RS
from src.dataplatform.rawstore import RawStore, _canon, sha256_hex
from src.webapp import server
from tests.test_data_health import app  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
KW = dict(provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)
FUZZ = settings(max_examples=520, deadline=None, suppress_health_check=list(HealthCheck), database=None)


def fresh(base: Path):
    root = base / "s"
    s = RawStore(root)
    rec = s.put(b"hello", **KW)
    return s, rec, root


def selfconsistent(rec: dict) -> dict:
    rec = dict(rec)
    rec.pop("record_sha256", None)
    rec["record_sha256"] = sha256_hex(_canon({k: v for k, v in rec.items() if k != "record_sha256"}).encode())
    return rec


def cli(root: Path, timeout=60):
    p = subprocess.run([sys.executable, "-m", "src.dataplatform", "audit", str(root)], capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=timeout)
    return p


# --------------------------------------------------------------------------------------------------------- hypothesis: fetch-record JSON
json_leaf = st.one_of(st.none(), st.booleans(), st.integers(min_value=-(10 ** 30), max_value=10 ** 30), st.floats(allow_nan=True, allow_infinity=True), st.text(max_size=80), st.sampled_from(["", "0" * 64, "a" * 64, "A" * 64, "\u2028", "\x00", "ß", "simulated", "fundamentals"]))
json_tree = st.recursive(json_leaf, lambda c: st.one_of(st.lists(c, max_size=4), st.dictionaries(st.text(max_size=12), c, max_size=4)), max_leaves=12)


@given(doc=json_tree, consistent=st.booleans(), field=st.sampled_from(["", "sha256", "size", "dataset", "provider", "params", "temporal", "licence_ref", "record_sha256", "fetch_id", "schema", "http_status"]))
@FUZZ
def test_hypothesis_audit_of_arbitrary_fetch_record_json_never_raises(doc, consistent, field, tmp_path_factory):
    base = tmp_path_factory.mktemp("h")
    s, rec, root = fresh(base)
    p = root / "fetches" / f"{rec.fetch_id}.json"
    good = json.loads(p.read_text())
    if field and isinstance(good, dict):
        good[field] = doc
        doc = good
    if consistent and isinstance(doc, dict):
        doc = selfconsistent(doc)
    p.chmod(0o644)
    p.write_text(json.dumps(doc), encoding="utf-8")
    rep = s.audit()
    assert set(rep) >= {"ok", "problems", "errors", "objects", "fetch_records"}
    json.dumps(rep)                                                                         # the report is serialisable (the API and the CLI print it)
    shutil.rmtree(base, ignore_errors=True)


# --------------------------------------------------------------------------------------------------------- hypothesis: directory structure
NAMES = st.one_of(st.sampled_from(["a" * 64, "b" * 64, "c" * 64 + ".json", "d" * 64 + ".json", ".tmp-x", ".tmp-" + "e" * 32, "x", "..x", "x\n", "\u2028", "ß", "é", "a" * 200, "A" * 64, ("f" * 64) + "\n", "objects", "fetches"]), st.text(alphabet=st.characters(blacklist_characters="/\x00", blacklist_categories=("Cs",)), min_size=1, max_size=20).filter(lambda t: t not in (".", "..")))
OPS = st.sampled_from(["file", "empty", "dir", "symlink_file", "symlink_dir", "symlink_dangling", "symlink_loop", "fifo", "socket", "chmod0", "binary", "bigish", "dir_in_objects", "record_garbage", "object_wrong"])


@given(ops=st.lists(st.tuples(OPS, st.sampled_from(["", "objects", "fetches", "objects/ab", "fetches/sub", "deep/er"]), NAMES), min_size=1, max_size=8))
@FUZZ
def test_hypothesis_audit_of_a_hostile_directory_tree_never_raises(ops, tmp_path_factory):
    base = tmp_path_factory.mktemp("t")
    s, rec, root = fresh(base)
    socks = []
    for op, where, name in ops:
        d = root / where
        try:
            d.mkdir(parents=True, exist_ok=True)
            p = d / name
            if os.path.lexists(p) and op in ("file", "empty", "binary", "bigish", "chmod0", "record_garbage", "object_wrong"):
                continue                                                                      # never open an earlier FIFO/socket of the same name for writing (the harness would block)
            if op == "file":
                p.write_bytes(b"junk")
            elif op == "empty":
                p.write_bytes(b"")
            elif op == "dir":
                p.mkdir(exist_ok=True)
            elif op == "symlink_file":
                os.symlink(str(root / "fetches" / f"{rec.fetch_id}.json"), p)
            elif op == "symlink_dir":
                os.symlink(str(root / "objects"), p)
            elif op == "symlink_dangling":
                os.symlink(str(base / "nowhere"), p)
            elif op == "symlink_loop":
                os.symlink(str(p), p)
            elif op == "fifo":
                os.mkfifo(p)
            elif op == "socket":
                os.mknod(p, stat.S_IFSOCK | 0o600)
            elif op == "chmod0":
                p.write_bytes(b"x")
                p.chmod(0)
            elif op == "binary":
                p.write_bytes(bytes(range(256)) * 4)
            elif op == "bigish":
                with open(p, "wb") as fh:
                    fh.truncate(3_000_000)
            elif op == "dir_in_objects":
                (root / "objects" / name).mkdir(parents=True, exist_ok=True)
            elif op == "record_garbage":
                q = root / "fetches" / (sha256_hex(name.encode()) + ".json")
                if not os.path.lexists(q):
                    q.write_text(name * 3, encoding="utf-8", errors="surrogateescape")
            elif op == "object_wrong":
                h = sha256_hex(name.encode())
                (root / "objects" / h[:2]).mkdir(parents=True, exist_ok=True)
                if not os.path.lexists(root / "objects" / h[:2] / h):
                    (root / "objects" / h[:2] / h).write_bytes(b"not it")
        except (OSError, ValueError):
            continue                                                                          # the harness could not build that entry (name too long, exists ...): not an audit matter
    try:
        rep = s.audit()
        json.dumps(rep)
        assert rep["ok"] == (rep["errors"] == 0)
    finally:
        for sk in socks:
            sk.close()
        for p in base.rglob("*"):
            try:
                p.chmod(0o755) if not p.is_symlink() else None
            except OSError:
                pass
        shutil.rmtree(base, ignore_errors=True)


# --------------------------------------------------------------------------------------------------------- special files
def test_symlink_loops_do_not_recurse_or_hang(tmp_path):
    s, rec, root = fresh(tmp_path)
    os.symlink(".", root / "objects" / "loop")
    os.symlink(str(root), root / "fetches" / "up")
    os.symlink("a", root / "a")
    rep = s.audit()
    assert {p["kind"] for p in rep["problems"]} == {"stray_file"}
    assert rep["ok"] is False


def test_unix_socket_and_fifo_in_the_store_are_findings(tmp_path):
    s, rec, root = fresh(tmp_path)
    sk = socket.socket(socket.AF_UNIX)
    short = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        sk.bind(str(short / "sock"))
        os.rename(short / "sock", root / "fetches" / ("1" * 64 + ".json"))
        os.mkfifo(root / "objects" / ("2" * 64))
        rep = s.audit()
        kinds = [p["kind"] for p in rep["problems"]]
        assert "not_regular_file" in kinds and rep["ok"] is False
    finally:
        sk.close()
        shutil.rmtree(short, ignore_errors=True)


def test_a_256_mib_sparse_object_is_hashed_in_chunks_and_reported_corrupt_not_loaded(tmp_path):
    import resource
    s, rec, root = fresh(tmp_path)
    name = "9" * 64
    (root / "objects" / "99").mkdir()
    with open(root / "objects" / "99" / name, "wb") as fh:
        fh.truncate(256 * 1024 * 1024)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rep = s.audit()
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert any(p["kind"] == "object_corrupt" for p in rep["problems"])
    assert after - before < 120_000, (before, after)                                       # ru_maxrss in KiB: well under 256 MiB growth


def test_a_5_mb_fetch_record_is_unreadable_not_parsed(tmp_path):
    s, rec, root = fresh(tmp_path)
    p = root / "fetches" / f"{rec.fetch_id}.json"
    p.chmod(0o644)
    p.write_text('{"a": "' + "x" * 5_000_000 + '"}')
    assert any(q["kind"] == "record_unreadable" for q in s.audit()["problems"])


def test_a_file_where_the_root_should_be_and_a_missing_root(tmp_path):
    f = tmp_path / "file"
    f.write_text("x")
    assert RawStore(f).audit()["ok"] is False
    assert RawStore(tmp_path / "none").audit()["ok"] is True


def test_a_loop_symlink_as_the_root_is_reported(tmp_path):
    os.symlink(str(tmp_path / "l"), tmp_path / "l")
    rep = RawStore(tmp_path / "l").audit()
    assert rep["ok"] is False and rep["problems"][0]["kind"] == "store_unreadable"


def test_non_utf8_file_names_give_a_json_serialisable_report_and_a_clean_cli_run(tmp_path):
    s, rec, root = fresh(tmp_path)
    with open(os.path.join(os.fsencode(str(root)), b"fetches", b"\xff\xfe.json"), "wb") as fh:
        fh.write(b"{}")
    rep = s.audit()
    assert any(p["kind"] == "stray_file" for p in rep["problems"])
    json.dumps(rep)
    p = cli(root)
    assert p.returncode == 1 and "Traceback" not in p.stderr


# --------------------------------------------------------------------------------------------------------- the deep tree
def _deep(root: Path, depth: int):
    cwd = os.getcwd()
    os.chdir(root)
    try:
        for _ in range(depth):
            os.mkdir("a")
            os.chdir("a")
        Path("leaf").write_bytes(b"x")
    finally:
        os.chdir(cwd)


@strict("W1D-D1: audit() walks the store with a recursive generator (walk -> yield from walk): a directory tree nested ~1000 levels deep (path length 2 KB, under PATH_MAX) raises RecursionError out of audit(), although the docstring says NEVER raises. The CLI prints a traceback; the API route answers 500 or drops the connection")
def test_pin_audit_of_a_deeply_nested_directory_tree_does_not_raise(tmp_path):
    s, rec, root = fresh(tmp_path)
    (root / "deep").mkdir()
    _deep(root / "deep", 1500)
    rep = s.audit()
    assert rep["ok"] is False


@strict("W1D-D1 (CLI): the same tree makes `python -m src.dataplatform audit` print a traceback")
def test_pin_cli_on_a_deeply_nested_directory_tree_has_no_traceback(tmp_path):
    s, rec, root = fresh(tmp_path)
    (root / "deep").mkdir()
    _deep(root / "deep", 1500)
    p = cli(root)
    assert "Traceback" not in p.stderr and p.returncode == 1


@strict("W1D-D1 (API): GET /api/dataplatform/rawstore must answer 200 with ok=false for the deeply nested tree")
def test_pin_api_on_a_deeply_nested_directory_tree_is_200(app):  # noqa: F811
    root = app.root / "data" / "user" / "rawstore"
    s = RawStore(root)
    s.put(b"x", **KW)
    (root / "deep").mkdir()
    _deep(root / "deep", 1500)
    running = server.start(app, "127.0.0.1", 0)
    try:
        req = urllib.request.Request(running.url.rstrip("/") + "/api/dataplatform/rawstore", headers={"X-Token": running.token})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                status = r.status
        except (urllib.error.HTTPError, ConnectionError, urllib.error.URLError) as e:
            status = getattr(e, "code", 0)
        assert status == 200
    finally:
        running.stop()


def test_a_tree_nested_300_levels_is_still_audited(tmp_path):
    """Control for D1: below the interpreter's recursion limit the tree is walked and reported."""
    s, rec, root = fresh(tmp_path)
    (root / "deep").mkdir()
    _deep(root / "deep", 300)
    rep = s.audit()
    assert rep["ok"] is False and any(p["kind"] == "stray_file" for p in rep["problems"])


# --------------------------------------------------------------------------------------------------------- permission denied (unprivileged uid)
def _nobody():
    try:
        return pwd.getpwnam("nobody")
    except KeyError:
        return None


@pytest.mark.skipif(os.geteuid() != 0 or _nobody() is None, reason="needs root to drop to an unprivileged uid")
def test_unprivileged_user_over_unreadable_dirs_files_and_root_reports_and_cli_exits_1():
    nb = _nobody()
    base = Path(tempfile.mkdtemp(dir="/var/tmp"))
    try:
        base.chmod(0o755)
        s, rec, root = fresh(base)
        for p in [base, *base.rglob("*")]:
            os.chown(p, nb.pw_uid, nb.pw_gid)
        (root / "objects").chmod(0o000)                                                     # directory not listable
        (root / "fetches" / f"{rec.fetch_id}.json").chmod(0o000)                            # record not readable
        script = (
            "import os,sys,json\n"
            f"os.setgid({nb.pw_gid}); os.setuid({nb.pw_uid})\n"
            "sys.path.insert(0, %r)\n" % str(ROOT)
            + "from src.dataplatform.rawstore import RawStore\n"
            f"r = RawStore({str(root)!r}).audit()\n"
            "print(json.dumps({'ok': r['ok'], 'kinds': sorted({p['kind'] for p in r['problems']}), 'uid': os.getuid()}))\n"
        )
        p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=ENV, timeout=60)
        assert p.returncode == 0, p.stderr
        out = json.loads(p.stdout)
        assert out["uid"] == nb.pw_uid and out["ok"] is False and "unreadable" in out["kinds"]
        # whole root unreadable
        os.chmod(base, 0o000)
        script2 = script.replace("r = RawStore", "r = RawStore").replace("print(", "print(")
        p = subprocess.run([sys.executable, "-c", script2], capture_output=True, text=True, env=ENV, timeout=60)
        assert p.returncode == 0, p.stderr
        assert json.loads(p.stdout)["ok"] is False
        # the CLI as that user: exit code 1 and no traceback
        os.chmod(base, 0o755)
        cmd = f"import os,sys; os.setgid({nb.pw_gid}); os.setuid({nb.pw_uid}); sys.path.insert(0,{str(ROOT)!r}); sys.argv=['x','audit',{str(root)!r}]; from src.dataplatform.__main__ import main; sys.exit(main(['audit',{str(root)!r}]))"
        p = subprocess.run([sys.executable, "-c", cmd], capture_output=True, text=True, env=ENV, timeout=60)
        assert p.returncode == 1 and "Traceback" not in p.stderr, p.stderr[-400:]
    finally:
        for p in [base, *base.rglob("*")]:
            try:
                os.chmod(p, 0o755)
            except OSError:
                pass
        shutil.rmtree(base, ignore_errors=True)


# --------------------------------------------------------------------------------------------------------- race: a file vanishes during the audit
@pytest.mark.parametrize("victim", ["object_open", "record_open", "object_between_lstat_and_open", "record_object_after_parse"])
def test_a_file_removed_during_the_audit_is_a_finding_not_an_exception(tmp_path, monkeypatch, victim):
    s, rec, root = fresh(tmp_path)
    obj = root / "objects" / rec.sha256[:2] / rec.sha256
    fetch = root / "fetches" / f"{rec.fetch_id}.json"
    real_open, real_lstat = RS.os.open, RS.os.lstat
    state = {"done": False}

    def gone(path):
        for q in (obj, fetch):
            try:
                os.chmod(q.parent, 0o755)
                q.unlink()
            except OSError:
                pass

    def fake_open(path, *a, **k):
        if not state["done"] and ((victim == "object_open" and Path(path) == obj) or (victim == "record_open" and Path(path) == fetch) or (victim == "object_between_lstat_and_open" and Path(path) == obj)):
            state["done"] = True
            gone(path)
        return real_open(path, *a, **k)

    def fake_lstat(path, *a, **k):
        if not state["done"] and victim == "record_object_after_parse" and Path(path) == obj:
            state["done"] = True
            gone(path)
        return real_lstat(path, *a, **k)

    monkeypatch.setattr(RS.os, "open", fake_open)
    monkeypatch.setattr(RS.os, "lstat", fake_lstat)
    rep = s.audit()
    assert state["done"] and set(rep) >= {"ok", "problems"}
    json.dumps(rep)


def test_a_directory_removed_during_the_walk_is_a_finding(tmp_path, monkeypatch):
    s, rec, root = fresh(tmp_path)
    real = RS.os.scandir
    n = {"i": 0}

    def fake(path):
        n["i"] += 1
        if isinstance(path, (str, os.PathLike)) and Path(path) == root / "fetches" and (root / "fetches").exists():
            monkeypatch.setattr(RS.os, "scandir", real)
            shutil.rmtree(root / "fetches")
        return real(path)

    monkeypatch.setattr(RS.os, "scandir", fake)
    rep = s.audit()
    assert rep["ok"] is False and any(p["kind"] == "unreadable" for p in rep["problems"])


# --------------------------------------------------------------------------------------------------------- CLI exit codes / API
def test_cli_exit_codes_on_clean_tampered_and_special_trees(tmp_path):
    s, rec, root = fresh(tmp_path)
    p = cli(root)
    assert p.returncode == 0 and json.loads(p.stdout)["ok"] is True
    os.mkfifo(root / "objects" / ("3" * 64))
    p = cli(root, timeout=30)
    assert p.returncode == 1 and "Traceback" not in p.stderr and json.loads(p.stdout)["ok"] is False
    q = subprocess.run([sys.executable, "-m", "src.dataplatform", "audit", str(tmp_path / "missing")], capture_output=True, text=True, env=ENV, cwd=ROOT)
    assert q.returncode == 0


def test_api_rawstore_route_is_200_and_hides_the_absolute_path_for_hostile_trees(app):  # noqa: F811
    root = app.root / "data" / "user" / "rawstore"
    s = RawStore(root)
    rec = s.put(b"x", **KW)
    os.mkfifo(root / "objects" / ("4" * 64))
    os.symlink(".", root / "fetches" / "loop")
    (root / "fetches" / f"{rec.fetch_id}.json").chmod(0o644)
    (root / "fetches" / f"{rec.fetch_id}.json").write_text("[" * 50000)
    running = server.start(app, "127.0.0.1", 0)
    try:
        req = urllib.request.Request(running.url.rstrip("/") + "/api/dataplatform/rawstore", headers={"X-Token": running.token})
        with urllib.request.urlopen(req, timeout=60) as r:
            assert r.status == 200
            text = r.read().decode()
        assert str(app.root) not in text and "/tmp" not in text and "/var" not in text
        assert json.loads(text)["audit"]["ok"] is False
    finally:
        running.stop()
