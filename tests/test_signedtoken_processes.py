"""Cross-process safety of the signed-authorisation store and audit log (S15.2.28): separate OS processes race for one token and append to one log."""

from __future__ import annotations

import multiprocessing as mp
from datetime import datetime, timezone

from src.webapp import authz as Z


def _consume(args):
    directory, jti = args
    return Z.Store(directory).consume(jti, "alice", datetime.now(timezone.utc).timestamp())


def _append(args):
    directory, n, who = args
    log = Z.AuditLog(directory)
    for i in range(n):
        log.append(None, "dry_run", at=datetime.now(timezone.utc), operator=who, op="panel.register", detail=str(i))
    return n


def _issue(directory, now):
    kr = Z.Keyring("k1", {"k1": bytes.fromhex("ab" * 32)})
    tok, p = Z.issue_token(kr, operator="alice", op="panel.register", params_sha256="0" * 64, resources=["panel:x"], dry_run_sha256="1" * 64, state_sha256="2" * 64, now=now)
    Z.Store(directory).record_token(p, now.timestamp(), now.timestamp() + 300)
    return p["jti"]


def test_eight_processes_racing_for_one_token_have_exactly_one_winner(tmp_path):
    now = datetime.now(timezone.utc)
    jti = _issue(tmp_path, now)
    with mp.get_context("spawn").Pool(8) as pool:
        out = pool.map(_consume, [(tmp_path, jti)] * 16)
    assert out.count("consumed") == 1, out
    assert set(out) <= {"consumed", "replayed"}, out
    assert Z.Store(tmp_path).counts() == {"consumed": 1}


def test_a_token_consumed_for_the_wrong_operator_is_unknown_not_consumed(tmp_path):
    jti = _issue(tmp_path, datetime.now(timezone.utc))
    assert Z.Store(tmp_path).consume(jti, "bob", datetime.now(timezone.utc).timestamp()) == "unknown"
    assert Z.Store(tmp_path).consume(jti, "alice", datetime.now(timezone.utc).timestamp() + 1000) == "expired"
    assert Z.Store(tmp_path).consume(jti, "alice", datetime.now(timezone.utc).timestamp()) == "consumed"


def test_processes_appending_to_one_audit_log_keep_the_chain_intact(tmp_path):
    with mp.get_context("spawn").Pool(4) as pool:
        pool.map(_append, [(tmp_path, 25, f"op{i}") for i in range(4)])
    log = Z.AuditLog(tmp_path)
    v = log.verify()
    assert v["ok"] and v["entries"] == 100, v
    assert [e["seq"] for e in log.entries()] == list(range(1, 101))
