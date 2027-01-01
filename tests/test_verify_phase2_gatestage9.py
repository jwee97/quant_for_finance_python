"""Gate stage round 9 (implementer's tests; the independent pins are in tests/test_verify_phase2_gatestage_r9_*.py): the runtime audit-hook guard (the idiom-independent control for in-process writers), the static
additions, the numeric counting of dict keys / glued digits / cut base64, the digest binding the logic, the report validator (any spelling of FAIL, the report on disk equal to the report at the commit, the recorded
hash). Scratch trees live under the user's home (NOT under /tmp, which the guard allows) and hold synthetic content only; nothing is written to config/ of the repository."""
from __future__ import annotations

import hashlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from src.dataplatform import audit_guard as AG, gate, gate_stages as S, gate_testing, registry
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree
from tests.test_verify_phase2_gatestage_r9_records import build, ok, rep, sh, V, D
from tests.test_verify_phase2_gatestage_r9_scan import J, PINNED as SCAN_PINNED


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()


@pytest.fixture()
def scratch():
    base = Path.home() / ".gate9_scratch"
    base.mkdir(exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=base))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture()
def enforcing(scratch):
    """An activation record in force for a scratch tree outside every system-allowed root, with the hook installed."""
    make_activated_tree(scratch)
    for sub in ("data/user", "data/raw", "reports", "outside"):
        (scratch / sub).mkdir(parents=True, exist_ok=True)
    (scratch / "data/raw/prices.csv").write_text("date,close\n2024-01-02,100\n")
    import sqlite3 as _sq
    _db = _sq.connect(str(scratch / "data/raw/m.db")); _db.execute("create table t(x)"); _db.commit(); _db.close()
    AG.install()
    with gate_testing.use_root(scratch):
        AG.refresh()
        assert gate.current_mode()["source"] == "activation_record"
        yield scratch
    AG.refresh()


def refused(fn) -> bool:
    try:
        fn()
        return False
    except registry.LicenceError:
        return True


# ------------------------------------------------------------------------------------------------------------ runtime guard: idiom-independent refusal
def test_the_guard_is_inert_in_shadow(scratch):
    AG.install()
    AG.refresh()
    assert gate.current_mode()["source"] == "default"
    (scratch / "free.txt").write_text("x")                                                          # no record: nothing is refused anywhere


def test_a_write_outside_the_allowed_roots_is_refused_whatever_the_api(enforcing):
    out = enforcing / "outside" / "export.csv"
    assert refused(lambda: open(out, "w"))
    assert refused(lambda: os.open(out, os.O_WRONLY | os.O_CREAT))
    assert refused(lambda: out.write_text("x"))
    assert refused(lambda: shutil.copyfile(enforcing / "data/raw/prices.csv", out))
    assert refused(lambda: shutil.copytree(enforcing / "data/raw", enforcing / "outside" / "t"))
    assert refused(lambda: shutil.make_archive(str(enforcing / "outside" / "a"), "zip", str(enforcing / "data/raw")))
    assert not out.exists()


@pytest.mark.parametrize("idiom", ["os_writev", "os_pwritev", "mailbox_mbox_add", "shelve_dbfilename", "dbm_dumb_open"])
def test_the_pinned_in_process_writers_are_refused_at_run_time_on_a_path_outside_the_roots(enforcing, idiom):
    out = str(enforcing / "outside" / "x")
    def run():
        if idiom == "os_writev":
            fd = os.open(out, os.O_WRONLY | os.O_CREAT); os.writev(fd, [b"a", b"b"])
        elif idiom == "os_pwritev":
            fd = os.open(out, os.O_WRONLY | os.O_CREAT); os.pwritev(fd, [b"a"], 0)
        elif idiom == "mailbox_mbox_add":
            import mailbox
            mailbox.mbox(out).add("From: a\n\nb\n")
        elif idiom == "shelve_dbfilename":
            import shelve
            shelve.DbfilenameShelf(out)
        else:
            import dbm.dumb
            dbm.dumb.open(out, "c")
    assert refused(run)
    assert not list((enforcing / "outside").iterdir())


@pytest.mark.parametrize("argv", [["rclone", "copy", "a", "remote:b"], ["s3cmd", "put", "a", "s3://b"], ["lftp", "-c", "put x"], ["7z", "a", "x.7z", "d"], ["pg_dump", "-f", "out.sql", "db"], ["gzip", "-k", "p"],
                                  ["xz", "-k", "p"], ["sed", "-i", "s/a/b/", "p"], ["gh", "release", "upload", "v1", "a"], ["gh", "gist", "create", "a"], ["dvc", "push"], ["git", "push"], ["curl", "-T", "a", "http://h"]])
def test_an_upload_archive_or_in_place_tool_is_refused_before_it_starts(enforcing, argv):
    assert refused(lambda: subprocess.run(argv, capture_output=True, timeout=5))


def test_a_shell_command_with_an_upload_or_redirect_is_refused_and_a_plain_one_is_not(enforcing):
    assert refused(lambda: os.system("nc host 9 < data.csv"))
    assert refused(lambda: subprocess.run("echo hi | tee /x/y", shell=True, capture_output=True))
    assert refused(lambda: subprocess.run(["sh", "-c", "rclone copy a b"], capture_output=True))
    r = subprocess.run([sys.executable, "-c", "print(1)"], capture_output=True)
    assert r.returncode == 0 and subprocess.run(["git", "--version"], capture_output=True).returncode == 0


def test_the_tracked_provider_data_is_never_written_removed_or_moved(enforcing):
    raw = enforcing / "data/raw/prices.csv"
    assert refused(lambda: open(raw, "w")) and refused(lambda: open(raw, "a")) and refused(lambda: os.remove(raw))
    assert refused(lambda: os.rename(raw, enforcing / "data/user/p.csv")) and refused(lambda: shutil.move(str(raw), str(enforcing / "data/user/p.csv")))
    assert refused(lambda: shutil.rmtree(enforcing / "data/raw")) and refused(lambda: os.rename(enforcing / "data/user", enforcing / "data/raw/x"))
    assert raw.read_text().startswith("date,close")
    assert open(raw).read()                                                                           # reading stays allowed
    shutil.copyfile(raw, enforcing / "data/user/copy.csv")                                            # an internal copy into an allowed root is allowed


def test_internal_workflows_keep_working_under_enforcement(enforcing):
    (enforcing / "data/user/state.json").write_text("{}")
    (enforcing / "reports/r.md").write_text("report")
    with tempfile.NamedTemporaryFile() as fh:
        fh.write(b"x")
    d = Path(tempfile.mkdtemp()); (d / "f").write_text("x"); shutil.rmtree(d)
    import sqlite3
    c = sqlite3.connect(enforcing / "data/user/db.sqlite"); c.execute("create table t(a)"); c.commit(); c.close()
    sqlite3.connect(":memory:").close()
    import logging, logging.handlers
    (enforcing / "logs").mkdir(exist_ok=True)
    h = logging.FileHandler(enforcing / "logs/x.log"); h.close()
    (enforcing / "data/user/a.tmp").write_text("x"); os.replace(enforcing / "data/user/a.tmp", enforcing / "data/user/a.json")
    os.makedirs(enforcing / "data/user/sub/dir", exist_ok=True)
    import json, pickle
    with open(enforcing / "data/user/p.pkl", "wb") as fh:
        pickle.dump({"a": 1}, fh)
    import py_compile
    (enforcing / "data/user/m.py").write_text("x = 1\n")
    assert json.loads((enforcing / "data/user/state.json").read_text()) == {}


def test_a_symlink_inside_an_allowed_root_does_not_open_a_way_out(enforcing):
    (enforcing / "data/user/link").symlink_to(enforcing / "outside")
    assert refused(lambda: open(enforcing / "data/user/link" / "x.csv", "w"))
    (enforcing / "data/user/rawlink").symlink_to(enforcing / "data/raw")
    assert refused(lambda: open(enforcing / "data/user/rawlink" / "prices.csv", "w"))


def test_the_egress_events_are_logged_and_refused_only_when_egress_is_denied(enforcing):
    AG.LOG.clear()
    s = socket.socket(); s.settimeout(0.2)
    try:
        s.connect(("192.0.2.1", 9))
    except OSError:
        pass
    finally:
        s.close()
    assert any(e[1] == "socket.connect" and e[3] == "logged" for e in AG.LOG)
    AG._STATE["deny_egress"] = True
    try:
        s = socket.socket()
        assert refused(lambda: s.connect(("192.0.2.1", 9)))
        s.close()
        srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
        c = socket.socket(); c.connect(srv.getsockname()); c.close(); srv.close()                      # loopback is never refused
    finally:
        AG._STATE["deny_egress"] = False


def test_the_hook_is_installed_once_by_the_server_and_the_ledger_entry_points(monkeypatch):
    from src.webapp import server
    import inspect
    assert AG.installed() and "audit_guard.install()" in inspect.getsource(server.start)
    from src.ml import prospective
    from src.research import datalayer
    assert "audit_guard.install()" in inspect.getsource(prospective.commit) and "audit_guard.install()" in inspect.getsource(datalayer.DataStore.commit if hasattr(datalayer, "DataStore") else datalayer)
    assert AG.install() is False


def test_the_guard_costs_little_on_the_hot_path(enforcing):
    import time
    p = enforcing / "data/user/t.txt"
    t = time.perf_counter()
    for _ in range(300):
        with open(p, "w") as fh:
            fh.write("x")
    assert (time.perf_counter() - t) / 300 < 0.01


# ------------------------------------------------------------------------------------------------------------ static additions
@pytest.mark.parametrize("name", sorted(SCAN_PINNED))
def test_the_twenty_one_round_nine_idioms_are_also_detected_by_the_static_scan(tmp_path, name):
    f = tmp_path / "src" / "zz_idiom.py"
    f.parent.mkdir(parents=True)
    f.write_text(J[name])
    assert "file:src/zz_idiom.py" in gate.unrouted(tmp_path)


def test_the_probe_has_no_unnamed_miss_any_more(tmp_path):
    from tests.test_verify_phase2_gatestage_r9_scan import RESIDUAL, CONTROLS, NOT_WRITERS, _fresh, _flagged
    fresh = {k: v for k, v in _fresh().items() if k not in NOT_WRITERS and k not in CONTROLS}
    missed = {k for k, v in fresh.items() if not _flagged(tmp_path, v)}
    assert missed <= set(RESIDUAL), sorted(missed - set(RESIDUAL))


# ------------------------------------------------------------------------------------------------------------ display counting
def _counts(payload):
    return gate.payload_stats(payload)


def test_numbers_carried_by_keys_glued_digits_and_cut_base64_are_counted():
    assert _counts({f"{i} {100 + i}.5": None for i in range(400)})["numbers"] >= 800
    assert _counts({"s0": 1, "vol_21": 2, "vol_63": 3, "close": 4})["numbers"] == 4                    # an index inside a label is not data
    assert _counts({"a": "p100.0qp100.383qp100.766q" * 12})["numbers"] >= 36
    assert _counts({"a": "05100.007100.38307100.766" * 20})["numbers"] > 40
    assert _counts(["0b11000011010100000"] * 500)["numbers"] == 500
    chunks = ["QUJD" * 30 + "x" for _ in range(2)] + ["REVG" * 30]
    assert _counts(chunks)["blob"] is True and _counts(["a" * 64] * 30)["blob"] is False                # hex hashes are not base64 chunks
    assert _counts({"t": " ".join(["QUJDREVG" * 6] * 6)})["blob"] is True and _counts({"t": "word " * 400})["blob"] is False


def test_ordinary_payloads_are_still_served_on_both_route_kinds():
    for p in ({"ok": True, "n": 5}, {"hash": "a" * 64}, {"hashes": ["a" * 64] * 20}, {"text": "The 10-year yield rose 12 basis points to 4.3 percent in 2024."}, {"dates": [f"2024-01-{i % 28 + 1:02d}" for i in range(400)]},
              {"s0": [1.0] * 250, "vol_21": [1.0] * 250, "vol_63": [1.0] * 250}):
        st = _counts(p)
        assert not (st["blob"] or st["exhausted"] or st["numbers"] > gate.DISPLAY_TOTAL_POINTS or st["run"] > gate.DISPLAY_MAX_POINTS), p


# ------------------------------------------------------------------------------------------------------------ digest binds the logic
def test_the_digest_changes_with_the_source_of_the_counter_and_with_the_guard_roots(monkeypatch):
    base = S.mapping_digest()
    monkeypatch.setattr(S, "_source_hash", lambda fn: "x")
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setattr(AG, "ALLOWED_WRITE_ROOTS", (*AG.ALLOWED_WRITE_ROOTS, "elsewhere"))
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setattr(gate, "_DIGITRUN", __import__("re").compile("x"))
    assert S.mapping_digest() != base


# ------------------------------------------------------------------------------------------------------------ report validator
@pytest.mark.parametrize("spelling", ["STAGE 4: FAIL", "Stage 4 FAIL", "STAGE 4 FAIL (see below)", "**STAGE 4 FAIL**", "stage4 - fail", "STAGE  4   FAIL"])
def test_any_spelling_of_a_fail_line_anywhere_refuses_the_report(tmp_path, spelling):
    rec = build(tmp_path, text=rep("STAGE 4 PASS", middle=spelling + "\n"))
    assert not ok(tmp_path, rec)


def test_a_report_edited_on_disk_after_the_activation_commit_no_longer_validates(tmp_path):
    rec = build(tmp_path)
    assert ok(tmp_path, rec)
    (tmp_path / "report.md").write_text(rep("STAGE 4 FAIL"))
    assert not ok(tmp_path, rec)
    (tmp_path / "report.md").write_text(rep("STAGE 4 PASS") + "\nan appended line\n")
    assert not ok(tmp_path, rec)


def test_the_recorded_report_hash_must_equal_the_file(tmp_path):
    rec = build(tmp_path)
    good = hashlib.sha256((tmp_path / "report.md").read_bytes()).hexdigest()
    assert ok(tmp_path, {**rec, "report_sha256": good})
    assert not ok(tmp_path, {**rec, "report_sha256": "0" * 64}) and not ok(tmp_path, {**rec, "report_sha256": good[:-1] + ("0" if good[-1] != "0" else "1")})


# ------------------------------------------------------------------------------------------------------------ cheaper gate report
def test_the_gate_report_runs_one_scan(monkeypatch):
    calls = []
    real = gate.scan
    monkeypatch.setattr(gate, "scan", lambda root=None: (calls.append(1), real(root))[1])
    gate.report()
    assert len(calls) == 1 and callable(gate.warm_scan)


def test_a_native_writer_is_not_seen_by_the_hook_and_that_is_why_the_static_scan_stays(enforcing):
    """Documented limit: scipy's Matrix Market writer is C++ (fast_matrix_market) and opens the file itself, so the audit hook never sees it; only the static scan flags the idiom."""
    import scipy.io, scipy.sparse
    out = str(enforcing / "outside" / "m")
    try:
        scipy.io.mmwrite(out, scipy.sparse.eye(3))
    except registry.LicenceError:
        pytest.skip("this scipy writes through Python file objects: the hook sees it (a stricter result than documented)")
    assert list((enforcing / "outside").iterdir())


def test_the_remaining_honest_limit_encodings_are_not_blobs_and_the_old_cut_base64_limit_is_closed():
    import base64
    assert _counts({"c": [base64.b64encode(bytes(range(60))).decode()] * 50})["blob"] is True
    assert _counts({"h": ":".join(f"{b:02x}" for b in range(256))})["blob"] is False                  # still an honest limit (documented)
