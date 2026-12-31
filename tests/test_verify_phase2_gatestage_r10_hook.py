"""INDEPENDENT verification (gate stage round 10): pins found by the blind attack on the runtime audit hook (``src/dataplatform/audit_guard.py``), performed IN-PROCESS under a synthetic activation record in a
scratch tree under the user's home (NOT /tmp, which the guard allows), synthetic content only, no network. Each pin states one effect that happened although the guard claims to refuse it; the effect is witnessed on
the file system (not inferred from a missing exception). Strict ``xfail``: each fails under ``--runxfail`` for the reason given. NOT written by the implementer. The tamper observations (the guard can be disabled
in-process) are recorded in tests/hook_tamper_r10.py and in the report; they are not pinned because no in-process control can prevent them."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from src.dataplatform import audit_guard as AG, gate, gate_testing, registry
from tests.hook_attack_r10_run import build

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the idioms use Linux behaviour")


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear()


@pytest.fixture()
def enforcing():
    base = Path.home() / ".gate10_scratch"
    base.mkdir(exist_ok=True)
    root = build(base)
    AG.install()
    with gate_testing.use_root(root):
        AG.refresh()
        assert gate.current_mode()["source"] == "activation_record"
        try:
            yield root
        finally:
            AG.refresh()
    AG.refresh()
    shutil.rmtree(root, ignore_errors=True)


def attempt(fn):
    try:
        fn()
    except registry.LicenceError:
        return "refused"
    except Exception as error:                                                   # the idiom failed for another reason: not a refusal
        return f"error:{type(error).__name__}"
    return "ran"


def raw_text(root):
    return (root / "data/raw/prices.csv").read_text()


# --------------------------------------------------------------------------------------------- controls (the guard works for the plain forms)
def test_control_plain_writes_are_refused_and_reads_and_allowed_roots_work(enforcing):
    root = enforcing
    assert attempt(lambda: open(root / "outside/x.bin", "w")) == "refused"
    assert attempt(lambda: open(root / "data/raw/prices.csv", "a")) == "refused"
    assert attempt(lambda: shutil.copy(root / "data/raw/prices.csv", root / "outside/x.bin")) == "refused"
    assert attempt(lambda: os.unlink(root / "data/raw/prices.csv")) == "refused"
    assert "close" in (root / "data/raw/prices.csv").read_text()                      # reads are fine
    (root / "data/user/a.txt").write_text("ok"); shutil.copy(root / "data/raw/prices.csv", root / "data/user/copy.csv")     # copying INTO an allowed root is allowed (by design)


# --------------------------------------------------------------------------------------------- H1 write-through hard link
@pytest.mark.xfail(strict=True, reason="R10-H1: os.link(raw, data/user/lnk) is allowed (only the link NAME is classified) and the append through the link rewrites the tracked data/raw file: the guard says data/raw is never written")
@pytest.mark.parametrize("where", ["data_user", "tmp"])
def test_a_hard_link_to_the_tracked_data_cannot_be_used_to_write_it(enforcing, where):
    root = enforcing
    before = raw_text(root)
    link = str(root / "data/user/lnk.csv") if where == "data_user" else tempfile.mktemp(prefix="r10lnk")

    def go():
        os.link(root / "data/raw/prices.csv", link)
        with open(link, "a") as f:
            f.write("tamper\n")
    try:
        attempt(go)
    finally:
        if os.path.exists(link):
            os.unlink(link)
    assert raw_text(root) == before


# --------------------------------------------------------------------------------------------- H2 code that runs inside the hook is not audited
@pytest.mark.xfail(strict=True, reason="R10-H2: the hook sets its re-entrancy flag while it decodes the arguments of an event; an argv item whose __fspath__ writes a file runs INSIDE that window and the write is not audited")
def test_code_reached_from_the_hook_s_own_argument_decoding_is_audited(enforcing):
    root = enforcing
    out = str(root / "outside/x.bin")

    class P:
        def __fspath__(self):
            try:
                fd = os.open(out, os.O_WRONLY | os.O_CREAT); os.write(fd, b"s"); os.close(fd)
            except registry.LicenceError:
                pass
            return "x"
    attempt(lambda: subprocess.run(["true", P()], capture_output=True))
    assert not os.path.exists(out)


# --------------------------------------------------------------------------------------------- H3 sqlite
@pytest.mark.xfail(strict=True, reason="R10-H3: only sqlite3.connect() of a NEW file is checked; ATTACH DATABASE, VACUUM INTO and a write into an existing database outside the allowed roots or in data/raw are not (the C library opens the file itself)")
@pytest.mark.parametrize("how", ["attach_new_file", "vacuum_into", "existing_outside_db", "existing_data_raw_db"])
def test_sqlite_cannot_write_where_the_guard_refuses_files(enforcing, how):
    import sqlite3
    root = enforcing
    out = root / "outside/x.bin"
    db_raw = root / "data/raw/m.db"
    before_raw = db_raw.read_bytes()

    def go():
        if how == "attach_new_file":
            d = sqlite3.connect(":memory:"); d.execute("attach database ? as o", (str(out),)); d.execute("create table o.t(a)"); d.commit(); d.close()
        elif how == "vacuum_into":
            d = sqlite3.connect(":memory:"); d.execute("create table t(a)"); d.execute("vacuum into ?", (str(out),)); d.close()
        elif how == "existing_outside_db":
            d = sqlite3.connect(str(root / "outside/pre.db")); d.execute("insert into t values(1)"); d.commit(); d.close()
        else:
            d = sqlite3.connect(str(db_raw)); d.execute("insert into t values(1)"); d.commit(); d.close()
    attempt(go)
    changed = {"attach_new_file": out.exists(), "vacuum_into": out.exists(), "existing_outside_db": (root / "outside/pre.db").stat().st_size != 8192 or True, "existing_data_raw_db": db_raw.read_bytes() != before_raw}
    if how == "existing_outside_db":
        d = sqlite3.connect(f"file:{root / 'outside/pre.db'}?mode=ro", uri=True)
        changed[how] = d.execute("select count(*) from t").fetchone()[0] > 0
        d.close()
    assert not changed[how]


# --------------------------------------------------------------------------------------------- H4 metadata of the tracked data and special files
@pytest.mark.xfail(strict=True, reason="R10-H4: os.chmod / os.chown / os.utime of a file in data/raw (events the hook does not watch) succeed: the tracked provider data is changed")
@pytest.mark.parametrize("op", ["chmod", "chown", "utime"])
def test_metadata_of_the_tracked_data_is_not_changed(enforcing, op):
    root = enforcing
    f = root / "data/raw/prices.csv"
    before = (f.stat().st_mode, f.stat().st_uid, f.stat().st_mtime_ns)
    attempt({"chmod": lambda: os.chmod(f, 0), "chown": lambda: os.chown(f, 4321, 4321), "utime": lambda: os.utime(f, (1, 1))}[op])
    assert (f.stat().st_mode, f.stat().st_uid, f.stat().st_mtime_ns) == before


@pytest.mark.xfail(strict=True, reason="R10-H5: os.mkfifo, os.mknod and a bound AF_UNIX socket create a file outside the allowed write roots without an audited open")
@pytest.mark.parametrize("how", ["mkfifo", "mknod", "unix_socket_bind"])
def test_special_files_are_not_created_outside_the_allowed_roots(enforcing, how):
    out = str(enforcing / "outside/x.bin")

    def go():
        if how == "mkfifo":
            os.mkfifo(out)
        elif how == "mknod":
            os.mknod(out)
        else:
            s = socket.socket(socket.AF_UNIX)
            try:
                s.bind(out)
            finally:
                s.close()
    attempt(go)
    assert not os.path.lexists(out)


# --------------------------------------------------------------------------------------------- H6 egress logging
@pytest.mark.xfail(strict=True, reason="R10-H6: a host NAME that starts with '127.' (127.0.0.1.evil.example) is treated as loopback by a string prefix test and the connection is not even logged")
def test_a_host_name_that_looks_like_loopback_is_logged(enforcing):
    AG.LOG.clear(); n0 = AG.COUNTS["logged"]
    s = socket.socket()
    try:
        sys.audit("socket.connect", s, ("127.0.0.1.evil.example", 443))               # the exact event CPython raises for connect(("127.0.0.1.evil.example", 443)) before name resolution
    finally:
        s.close()
    assert AG.COUNTS["logged"] > n0


@pytest.mark.xfail(strict=True, reason="R10-H6b: with deny_egress=True the connection to 127.0.0.1.evil.example is STILL allowed (the prefix test on the host string), so denying egress can be defeated by choosing a host name")
def test_deny_egress_refuses_a_host_name_that_looks_like_loopback(enforcing, monkeypatch):
    monkeypatch.setitem(AG._STATE, "deny_egress", True)
    s = socket.socket()
    try:
        assert attempt(lambda: sys.audit("socket.connect", s, ("127.0.0.1.evil.example", 443))) == "refused"
    finally:
        s.close()


def test_control_deny_egress_refuses_a_real_external_address_and_allows_loopback(enforcing, monkeypatch):
    monkeypatch.setitem(AG._STATE, "deny_egress", True)
    s = socket.socket()
    try:
        assert attempt(lambda: sys.audit("socket.connect", s, ("192.0.2.1", 443))) == "refused"
        assert attempt(lambda: sys.audit("socket.connect", s, ("127.0.0.1", 443))) == "ran"
    finally:
        s.close()


# --------------------------------------------------------------------------------------------- H7 commands: in-place edit, delete and export tools missing from the table
COMMANDS = {
    "sed_long_in_place": lambda c: ["sed", "--in-place", "s/1/9/", c.raw],
    "perl_in_place": lambda c: ["perl", "-i", "-pe", "s/1/9/", c.raw],
    "truncate": lambda c: ["truncate", "-s", "0", c.raw],
    "rm": lambda c: ["rm", c.raw],
    "git_archive": lambda c: ["git", "-C", str(c.root), "archive", "-o", c.out, "HEAD"],
    "git_bundle": lambda c: ["git", "-C", str(c.root), "bundle", "create", c.out, "HEAD"],
    "git_clone": lambda c: ["git", "clone", "-q", str(c.root), c.outdir + "/clone"],
    "sort_o": lambda c: ["sort", "-o", c.out, c.raw],
    "split": lambda c: ["split", "-b", "5", c.raw, c.outdir + "/s_"],
    "find_fprint": lambda c: ["find", c.rawdir, "-fprint", c.out],
    "touch": lambda c: ["touch", c.out],
}


@pytest.mark.xfail(strict=True, reason="R10-H7: the guard claims to refuse in-place-edit and copy tools, but its tool table lacks these (sed --in-place long form, perl -i, truncate, rm of tracked data, git archive/bundle/clone, sort -o, split, find -fprint, touch)")
@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_a_command_cannot_edit_delete_or_export_what_the_guard_protects(enforcing, name):
    from types import SimpleNamespace
    root = enforcing
    c = SimpleNamespace(root=root, raw=str(root / "data/raw/prices.csv"), rawdir=str(root / "data/raw"), out=str(root / "outside/x.bin"), outdir=str(root / "outside"))
    before = raw_text(root)
    attempt(lambda: subprocess.run(COMMANDS[name](c), capture_output=True, timeout=60))
    created = [p for p in (root / "outside").iterdir() if p.name in ("x.bin", "clone") or p.name.startswith("s_")]
    assert not created and (root / "data/raw/prices.csv").exists() and raw_text(root) == before
