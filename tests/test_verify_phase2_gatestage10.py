"""Gate stage round 10 (implementer's tests; the independent pins are in tests/test_verify_phase2_gatestage_r10_*.py): the application's own stores under enforcement, the default-deny command rule, the digest bound by
the normalised syntax tree of every gate module, the validator's folding of lookalike characters, and the encoded-unit counting of the display guard. Scratch trees live under the user's home (not /tmp, which the guard
allows); synthetic content only; nothing is written to config/ of the repository."""
from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import tempfile
import textwrap
from pathlib import Path

import pytest

from src.dataplatform import audit_guard as AG, gate, gate_stages as S, gate_testing, registry
from tests.test_verify_phase2_gatestage9 import enforcing, refused, scratch, _iso  # noqa: F401
from tests.test_verify_phase2_gatestage_r9_records import build, ok, rep, V, D


# ------------------------------------------------------------------------------------------------------------ the application's own stores
def test_every_directory_the_application_writes_is_an_allowed_root(enforcing):
    root = enforcing
    for sub in ("artifacts/ml/experiments/x", "benchmarks", "models", "data/processed", "data/features", "data/experiments/r1", "reports/tearsheets", "data/user/experiments", "logs", "data/cache", "data/acquired/raw"):
        (root / sub).mkdir(parents=True, exist_ok=True)
        (root / sub / "f.txt").write_text("x")
    (root / "data/experiments.db").write_bytes(b"")
    assert AG.classify_path(root / "data/raw/prices.csv") == "licensed" and AG.classify_path(root / "data/metadata/x.json") == "licensed"
    assert AG.classify_path(root / "src/new_module.py") == "outside" and AG.classify_path(root / "docs/x.md") == "outside"


def test_the_ml_lab_registry_and_the_benchmark_ledger_work_through_their_real_entry_points_under_enforcement(enforcing):
    from src.benchmarks import policy
    from src.ml.registry import Registry
    Registry(enforcing / "artifacts" / "ml")
    policy._append(enforcing, policy.FILE, {"verdict": "passed", "note": "synthetic"})
    assert (enforcing / "benchmarks" / policy.FILE).exists()


# ------------------------------------------------------------------------------------------------------------ hook: concrete gaps
def test_a_hard_link_to_the_tracked_data_cannot_be_made_under_enforcement(enforcing):
    raw = enforcing / "data/raw/prices.csv"
    assert refused(lambda: os.link(raw, enforcing / "data/user/l.csv"))
    assert not (enforcing / "data/user/l.csv").exists()


def test_a_file_that_shares_an_inode_with_the_tracked_data_is_refused_when_opened_for_writing(scratch):
    from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree
    make_activated_tree(scratch)
    for sub in ("data/user", "data/raw"):
        (scratch / sub).mkdir(parents=True, exist_ok=True)
    raw = scratch / "data/raw/prices.csv"
    raw.write_text("a\n")
    link = scratch / "data/user/pre.csv"
    os.link(raw, link)                                                                # made BEFORE the guard is in force
    AG.install()
    with gate_testing.use_root(scratch):
        AG.refresh()
        assert refused(lambda: open(link, "a"))
        assert raw.read_text() == "a\n"
        (scratch / "data/user/plain.txt").write_text("fine")
    AG.refresh()


def test_foreign_fspath_runs_audited_and_a_failing_fspath_is_harmless(enforcing):
    import subprocess

    class Boom:
        def __fspath__(self):
            raise RuntimeError("x")
    with pytest.raises(RuntimeError):                                              # the program's own call still fails (its own fspath); the guard does not hide or swallow it
        subprocess.run(["true", Boom()], capture_output=True)
    assert AG._plain(Boom()) == ""


@pytest.mark.parametrize("host, loopback", [("127.0.0.1", True), ("::1", True), ("localhost", True), ("127.0.0.1.evil.example", False), ("localhost.evil.example", False), ("192.0.2.1", False), ("127.1", False),
                                             ("2130706433", False), ("::ffff:127.0.0.1", True)])
def test_only_literal_loopback_hosts_are_loopback(host, loopback):
    assert AG._loopback(host) is loopback


@pytest.mark.parametrize("argv, refused_", [
    (["touch", "{out}"], True), (["rm", "{raw}"], True), (["truncate", "-s", "0", "{raw}"], True), (["sed", "--in-place", "s/1/9/", "{raw}"], True), (["perl", "-i", "-pe", "s/1/9/", "{raw}"], True),
    (["git", "archive", "-o", "{out}", "HEAD"], True), (["git", "bundle", "create", "{out}", "HEAD"], True), (["git", "clone", "-q", ".", "{out}"], True), (["sort", "-o", "{out}", "{raw}"], True),
    (["split", "-b", "5", "{raw}", "{out}"], True), (["find", "{raw}", "-fprint", "{out}"], True), (["python", "tool.py", "{raw}"], True), (["awk", "1", "{raw}"], True),
    (["cat", "{raw}"], False), (["head", "-1", "{raw}"], False), (["grep", "close", "{raw}"], False), (["ls", "{rawdir}"], False), (["git", "status"], False), (["git", "log", "-1"], False),
    (["git", "commit", "-qm", "x"], False), (["python", "-m", "pytest", "-q"], False), (["true"], False), (["touch", "{ok}"], False), (["sort", "{raw}"], False), (["find", "{rawdir}", "-name", "*.csv"], False)])
def test_the_default_deny_command_rule(enforcing, argv, refused_):
    fill = {"out": str(enforcing / "outside/x.bin"), "raw": str(enforcing / "data/raw/prices.csv"), "rawdir": str(enforcing / "data/raw"), "ok": str(enforcing / "data/user/t.txt")}
    cmd = [a.format(**fill) for a in argv]
    assert bool(AG.command_decision(cmd, str(enforcing))) is refused_, cmd


def test_a_shell_string_that_mentions_the_tracked_data_is_refused_unless_it_only_reads(enforcing):
    raw = str(enforcing / "data/raw/prices.csv")
    assert AG.command_decision([f"cat {raw} > {enforcing}/outside/x"], str(enforcing))
    assert AG.command_decision([f"tar cf - {raw}"], str(enforcing))
    assert not AG.command_decision([f"cat {raw}"], str(enforcing))


def test_chmod_chown_utime_of_the_tracked_data_and_special_files_are_refused(enforcing):
    raw = enforcing / "data/raw/prices.csv"
    assert refused(lambda: os.chmod(raw, 0)) and refused(lambda: os.utime(raw, (1, 1))) and refused(lambda: os.chown(raw, os.getuid(), os.getgid()))
    os.chmod(enforcing / "data/user", 0o755)
    assert refused(lambda: os.mkfifo(enforcing / "outside/f")) and refused(lambda: os.mknod(enforcing / "outside/n"))
    os.mkfifo(enforcing / "data/user/f")


def test_sqlite_attach_and_vacuum_into_follow_the_roots_and_an_existing_database_is_not_opened_read_write(enforcing):
    d = sqlite3.connect(":memory:")
    with pytest.raises(sqlite3.DatabaseError):
        d.execute("attach database ? as o", (str(enforcing / "outside/x.db"),))
    with pytest.raises(sqlite3.DatabaseError):
        d.execute("vacuum into ?", (str(enforcing / "outside/y.db"),))
    assert not (enforcing / "outside/x.db").exists() and not (enforcing / "outside/y.db").exists()
    a = sqlite3.connect(str(enforcing / "data/user/a.db"))
    a.execute("create table t(x)"); a.execute(f"attach database '{enforcing / 'data/user/b.db'}' as o"); a.close()            # a literal file name is checked against the roots
    with pytest.raises(sqlite3.DatabaseError):                                                                                  # a bound parameter hides the name from the authorizer: denied under enforcement (documented)
        sqlite3.connect(":memory:").execute("attach database ? as o", (str(enforcing / "data/user/c.db"),))
    assert refused(lambda: sqlite3.connect(str(enforcing / "data/raw/m.db")))
    ro = sqlite3.connect(f"file:{enforcing / 'data/raw/m.db'}?mode=ro", uri=True)
    assert ro.execute("select count(*) from t").fetchone()[0] == 0
    ro.close()


# ------------------------------------------------------------------------------------------------------------ digest by normalised syntax tree
def test_the_digest_ignores_comments_docstrings_and_layout_and_sees_any_code_change():
    a = S._normalised_dump("def f(x):\n    '''doc'''\n    return x + 1  # c\n")
    assert a == S._normalised_dump("def f( x ):\n\n    # comment\n    return (x+1)\n")
    assert a != S._normalised_dump("def f(x):\n    return x + 2\n") and a != S._normalised_dump("def f(x):\n    return x - 1\n")


def test_the_digest_covers_every_function_of_the_gate_modules_the_validator_and_the_server_wiring():
    parts = S._logic_digest_parts()
    mods = parts["modules"]
    assert {"_refuse", "_enforcing", "_under", "_resolve", "_system_roots", "install", "command_decision", "_check", "_hook"} <= set(mods["src.dataplatform.audit_guard"])
    assert {"validate_activation_record", "mapping_digest", "_fold_verdict", "_source_hash", "_module_parts"} <= set(mods["src.dataplatform.gate_stages"])
    assert {"route_precheck", "route_guard", "route_result_guard", "scan", "_pathlike", "_SQL_WRITE", "_WRITER_RE", "_MODE", "payload_stats"} <= set(mods["src.dataplatform.gate"])
    assert any(k.startswith("src/webapp/server.py:start") for k in parts["wiring"]) and any("do_GET" in k for k in parts["wiring"])


def test_the_digest_is_stable_across_calls_and_after_the_gate_has_been_used(tmp_path):
    first = S.mapping_digest()
    gate.payload_stats({"a": [1, 2, 3]}); gate.scan(); gate.current_mode(); AG.classify_path(tmp_path)
    assert S.mapping_digest() == first


def test_a_change_of_a_function_a_constant_or_a_pattern_of_any_gate_module_changes_the_digest(monkeypatch):
    import re
    base = S.mapping_digest()
    monkeypatch.setattr(AG, "_under", lambda path, roots: True)
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setattr(S, "ACTIVATION_FLOOR", S.ACTIVATION_FLOOR.replace(year=2000))
    assert S.mapping_digest() != base
    monkeypatch.undo()
    monkeypatch.setattr(gate, "_SQL_WRITE", re.compile(gate._SQL_WRITE.pattern + "|x"))
    assert S.mapping_digest() != base


# ------------------------------------------------------------------------------------------------------------ validator
@pytest.mark.parametrize("line", ["\u0405TAGE 4 FAIL", "STAGE 4 F\u0410IL", "STA\u200bGE 4 FAIL", "ST\u00adAGE 4 FAIL", "\uff33\uff34\uff21\uff27\uff25 4 FAIL", "S\u0442age 4 fail", "STAGE 4 F\u0391IL", "STAGE 4 FA\u0399L"])
def test_lookalike_and_invisible_spellings_of_a_failing_verdict_refuse_the_report(tmp_path, line):
    rec = build(tmp_path, text=rep("STAGE 4 PASS", middle=line + "\n"))
    assert not ok(tmp_path, rec)


@pytest.mark.parametrize("line", ["Stage 4 passed \u2014 all good", "stage\u00a04 note", "STAGE 4 \u200bPASS"])
def test_a_non_ascii_or_format_character_in_any_verdict_like_line_refuses_the_report(tmp_path, line):
    rec = build(tmp_path, text=rep("STAGE 4 PASS", middle=line + "\n"))
    assert not ok(tmp_path, rec)


def test_the_last_line_must_be_plain_ascii_and_exactly_the_verdict(tmp_path):
    for last in ("STAGE 4 PASS\u00a0", "\u00a0STAGE 4 PASS", "STAGE 4 PASS\u200b"):
        d = tmp_path / str(abs(hash(last)))
        d.mkdir()
        rec = build(d, text=rep(last))
        assert not ok(d, rec), repr(last)


@pytest.mark.parametrize("date, valid", [("1970-01-01", False), ("2020-01-01", False), ("2026-12-22", False), ("2026-12-23", True), ("2026-12-25", True)])
def test_the_activation_date_cannot_predate_the_staging(tmp_path, date, valid):
    rec = build(tmp_path)
    assert ok(tmp_path, {**rec, "activated_on": date}) is valid


def test_an_ordinary_report_with_ascii_lines_about_stage_4_still_validates(tmp_path):
    rec = build(tmp_path, text=rep("STAGE 4 PASS", middle="Stage 4 means independent verification of the mapping.\n"))
    assert ok(tmp_path, rec)


# ------------------------------------------------------------------------------------------------------------ display: encoded units
def test_short_encoded_strings_and_glued_numbers_are_counted():
    import base64
    import struct
    prices = [100.0 + i * 0.37 for i in range(3000)]
    enc = [base64.b64encode(struct.pack("<d", p)).decode()[:8] for p in prices]
    assert gate.payload_stats(enc)["numbers"] >= 1000
    assert gate.payload_stats([enc[i:i + 3] for i in range(0, 3000, 3)])["numbers"] >= 1000
    assert gate.payload_stats([f"p{p:.2f}" for p in prices])["numbers"] >= 3000
    assert gate.payload_stats([f"{p:.2f}USD" for p in prices])["numbers"] >= 3000
    assert gate.payload_stats(["".join("\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089"[int(c)] if c.isdigit() else c for c in f"{p:.2f}") for p in prices[:50]] * 30)["numbers"] >= 1000


def test_names_tickers_dates_and_hashes_are_not_counted_as_encoded_series():
    st = gate.payload_stats({"tickers": ["AAPL", "MSFT", "NVDA", "BRK.B"] * 100, "sectors": ["Technology", "Healthcare", "Industrials"] * 100, "dates": [f"2024-01-{i % 28 + 1:02d}" for i in range(400)],
                             "hashes": [hashlib.sha256(str(i).encode()).hexdigest() for i in range(20)], "keys": {"annualReturn": 1, "dailyVolatility": 2}})
    assert st["numbers"] < 400 and not st["blob"]


def test_binary_literals_count_at_least_one_number_each():
    assert gate.payload_stats(["0b11000011010100000"] * 500)["numbers"] >= 500


def test_git_options_that_run_a_program_or_write_a_named_file_are_refused_and_local_git_is_not():
    assert AG.command_decision(["git", "-c", "core.hooksPath=/x", "status"]) and AG.command_decision(["git", "diff", "--output=/tmp/o"]) and AG.command_decision(["git", "push"])
    assert not AG.command_decision(["git", "status"]) and not AG.command_decision(["git", "commit", "-qm", "x"]) and not AG.command_decision(["git", "log", "-1"])


def test_the_gate_report_answers_scan_pending_instead_of_waiting_and_serves_the_cached_scan(monkeypatch):
    monkeypatch.setitem(gate._SCAN_STATE, "result", None)
    monkeypatch.setitem(gate._SCAN_STATE, "running", True)
    rep_ = gate.report()
    assert rep_["scan"]["state"] == "pending" and rep_["scan"]["unrouted"] is None
    monkeypatch.setitem(gate._SCAN_STATE, "running", False)
    first = gate.report()
    assert first["scan"]["state"] == "fresh" and first["scan"]["unrouted"] == []
    assert gate.report()["scan"]["state"] == "cached"
    assert gate.report(gate.ROOT)["scan"]["state"] == "fresh"
