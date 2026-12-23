"""Hardening of the signed-authorisation route after the independent security verification (S15.2.28): unsigned-history rewrite, head anchor, rate limit and lockout, bounded audit growth, lab ledger writers
sharing the route's lock and audit, startup chain check, huge integers, file modes, listen backlog."""

from __future__ import annotations

import json
import threading
import time
from datetime import timedelta

import pytest

from src.ml import prospective as pr
from src.webapp import authz as Z
from src.webapp import server
from tests.signedtoken_util import write_keyring
from tests.test_signedtoken_route import AU, D, E, S, commit_body, env, events, flow, live, reg_body, register, rt  # noqa: F401
from tests.test_verify_signedtoken_http import raw_request

NOW = Z.datetime.now(Z.timezone.utc)


def _ring():
    return Z.Keyring("k1", {"k1": bytes.fromhex("cd" * 32)})


def test_unsigned_entries_fail_verification_with_or_without_a_keyring_once_the_log_is_signed(tmp_path):
    log = Z.AuditLog(tmp_path)
    log.append(_ring(), "dry_run", at=NOW, operator="a")
    log.append(None, "dry_run", at=NOW, operator="b")                                    # an unsigned entry in a signed log
    assert not log.verify()["ok"] and not log.verify(_ring())["ok"]
    assert any("unsigned" in p for p in log.verify()["problems"])
    only_unsigned = Z.AuditLog(tmp_path / "u")
    only_unsigned.append(None, "dry_run", at=NOW)
    assert only_unsigned.verify()["ok"]                                                  # library use without any key stays possible ...
    assert not only_unsigned.verify(_ring())["ok"]                                       # ... but never passes a check against a configured keyring


def test_expected_head_detects_a_truncated_tail_and_a_rewritten_log(tmp_path):
    ring, log = _ring(), Z.AuditLog(tmp_path)
    heads = [log.append(ring, "dry_run", at=NOW, detail=str(i))["hash"] for i in range(5)]
    assert log.head() == {"entries": 5, "last_hash": heads[-1]}
    assert log.verify(ring, expected_head=heads[2])["head_found"] is True               # an older head is still in the chain
    lines = log.path.read_text().splitlines()
    log.path.write_text("\n".join(lines[:3]) + "\n")                                      # tail removed
    v = log.verify(ring, expected_head=heads[4])
    assert v["ok"] is False and v["head_found"] is False and any("recorded head" in p for p in v["problems"])
    assert log.verify(ring)["ok"]                                                         # without an anchor the truncation is undetectable (documented)
    log.path.unlink()
    assert not log.verify(ring, expected_head=heads[0])["ok"]
    assert log.verify(ring, expected_head=Z.AuditLog.GENESIS)["ok"]


def test_the_head_is_read_from_the_tail_not_the_whole_log(tmp_path):
    log = Z.AuditLog(tmp_path)
    for i in range(300):
        log.append(_ring(), "dry_run", at=NOW, detail="x" * 200)
    big = log.path.stat().st_size
    assert big > 100_000
    t = time.perf_counter()
    for _ in range(200):
        assert log.head()["entries"] == 300
    assert time.perf_counter() - t < 1.0                                                  # 200 head reads of a 100 kB log: O(1) each
    log.path.write_text(log.path.read_text().rstrip("\n"))                                # no trailing newline: still readable
    assert log.head()["entries"] == 300


def test_execute_returns_the_head_and_status_shows_it_without_verifying_the_chain(rt, monkeypatch):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=201)
    d, tok = flow(http, body, k)
    c, r = http.post(E, {**body, "token": tok}, k)
    assert c == 200 and len(r["audit_head"]["last_hash"]) == 64
    head = r["audit_head"]["last_hash"]
    called = []
    real = Z.AuditLog.verify
    monkeypatch.setattr(Z.AuditLog, "verify", lambda self, *a, **kw: called.append(1) or real(self, *a, **kw))
    s = http.get(S)[1]
    assert not called and s["audit"]["head"] == head and s["audit"]["entries"] == r["audit_head"]["entries"]
    c, a = http.get(AU + "?expected_head=" + head, k)
    assert c == 200 and a["chain"]["head_found"] is True and called
    assert http.get(AU + "?expected_head=zz", k)[0] == 400
    lines = app.signalroute._audit_log().path.read_text().splitlines()
    app.signalroute._audit_log().path.write_text("\n".join(lines[:-2]) + "\n")
    c, a = http.get(AU + "?expected_head=" + head, k)
    assert a["chain"]["ok"] is False and a["chain"]["head_found"] is False


def test_wrong_credentials_lock_the_source_with_backoff_and_the_log_stays_bounded(rt):
    http, app, env, clock = rt
    body = reg_body(app, seed=202)
    codes = [http.post(D, body, "wrongkey-%d-" % i + "x" * 20)[0] for i in range(40)]
    assert codes[:10] == [401] * 10 and set(codes[10:]) == {429}, codes
    n = len(app.signalroute._audit_log().entries())
    assert n == 11, n                                                                      # ten refusals and ONE lockout entry; the 30 refused while locked wrote nothing
    assert "lockout" in events(app)
    c, r = http.post(D, body, env["keys"]["alice"])                                        # a locked source is refused even with a valid key (the credential is not looked at)
    assert c == 429 and "try again" in r["error"]
    clock.advance(3)                                                                       # first lockout lasts 2 s; no success in between, so the strikes stay
    for i in range(10):                                                                    # a second round locks for 4 s (exponential)
        http.post(D, body, "badagain-%d-" % i + "y" * 20)
    c, r = http.post(D, body, env["keys"]["alice"])
    assert c == 429
    clock.advance(3)
    assert http.post(D, body, env["keys"]["alice"])[0] == 429                              # 3 s is not enough any more
    clock.advance(2)
    assert http.post(D, body, env["keys"]["alice"])[0] == 200
    assert http.get(S)[1]["audit"]["refused_while_locked"] >= 30


def test_an_authenticated_operator_flooding_refusals_is_locked_and_logged_once(rt):
    http, app, env, clock = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=203)
    codes = [http.post("/api/signalroute/execute", {**body, "token": "qa1.k1." + "A" * 40 + "." + "B" * 43}, k)[0] for _ in range(70)]
    assert codes[:60] == [401] * 60 and set(codes[60:]) == {429}, codes
    assert events(app).count("lockout") == 1
    assert http.post(D, body, env["keys"]["bob"])[0] == 200                                # another operator is unaffected


def test_a_broken_chain_at_startup_closes_authorise_and_execute_until_investigated(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=204)
    assert http.post(D, body, k)[0] == 200                                                 # first use: the chain is verified once here
    log = app.signalroute._audit_log()
    rows = [json.loads(x) for x in log.path.read_text().splitlines()]
    rows[0]["operator"] = "mallory"
    log.path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    app.signalroute._startup.clear()                                                       # a restart
    c, r = http.post(D, body, k)
    assert c == 200                                                                        # a dry run changes nothing
    c, r = http.post("/api/signalroute/authorise", {**body, "dry_run_sha256": "0" * 64, "confirm": "x"}, k)
    assert c == 503 and "integrity" in r["error"]
    c, r = http.post(E, {**body, "token": "x"}, k)
    assert c == 503 and "integrity" in r["error"]
    assert http.get(AU, k)[1]["chain"]["ok"] is False


def test_lab_ledger_commits_take_the_routes_lock_and_leave_a_signed_audit_entry(rt):
    http, app, env, _ = rt
    sv = "alpha:labx@1"
    entered, released = threading.Event(), threading.Event()

    def holder():
        with Z.resource_locks(app.signalroute.dir, ["ledger:" + sv]):
            entered.set()
            released.wait(30)
    t = threading.Thread(target=holder)
    t.start()
    entered.wait(10)
    done = []

    def lab():
        res = app.extra_post["/api/alphaexp/evidence"]({"kind": "prospective", "source": "platform", "horizon": 5, "action": "commit", "name": "labx", "version": "1"})
        done.append(res)
    t2 = threading.Thread(target=lab)
    t2.start()
    time.sleep(1.5)
    assert not done                                                                        # blocked behind the route's lock for the same ledger
    released.set()
    t.join()
    t2.join(120)
    assert done and len(pr._rows(app.alpha_ml_registry_provider(), sv)) == 1               # noqa: SLF001
    ent = [e for e in app.signalroute._audit_log().entries() if e["event"] == "lab_ledger_write"]
    assert ent and ent[-1]["kid"] and ent[-1]["mac"] and ent[-1]["resources"] == ["ledger:" + sv] and "alpha_lab_ui" in ent[-1]["reason"] and ent[-1]["operator"] is None
    assert app.signalroute._audit_log().verify(app.signalroute.keyring)["ok"]


def test_a_lab_commit_between_dry_run_and_execute_voids_the_token(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=205)
    cb = commit_body(pid, name="labx2", horizon=5)
    d, tok = flow(http, cb, k)
    app.extra_post["/api/alphaexp/evidence"]({"kind": "prospective", "source": "platform", "horizon": 5, "action": "commit", "name": "labx2", "version": "1"})
    c, r = http.post(E, {**cb, "token": tok}, k)
    assert c == 409, (c, r)


def test_the_store_and_directories_are_owner_only(rt):
    import stat
    http, app, env, _ = rt
    http.post(D, reg_body(app, seed=206), env["keys"]["alice"])
    d = app.signalroute.dir
    assert stat.S_IMODE((d / "authz.sqlite").stat().st_mode) & 0o077 == 0
    assert stat.S_IMODE(d.stat().st_mode) & 0o077 == 0
    for f in d.glob("authz.sqlite-*"):
        assert stat.S_IMODE(f.stat().st_mode) & 0o077 == 0


@pytest.mark.parametrize("digits", [4300, 4301, 20000])
def test_huge_integers_in_a_body_are_a_400_on_every_post_route(rt, digits):
    http, app, env, _ = rt
    for path in (D, "/api/signalroute/authorise", E, "/api/jobs/clear"):
        c, _, data = raw_request(http.r, "POST", path, b'{"operation":"x","params":{"horizon":' + b"9" * digits + b"}}", {"Authorization": "Bearer " + env["keys"]["alice"]})
        assert c == 400, (path, digits, c, data[:80])


def test_the_listen_backlog_is_at_least_128():
    assert server.QuantServer.request_queue_size >= 128
