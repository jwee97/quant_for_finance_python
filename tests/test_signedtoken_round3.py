"""Round-3 hardening of the signed-authorisation route (S15.2.28): key rotation records (unknown key id = verification failure), owner-only files, trusted-proxy source addresses."""

from __future__ import annotations

import json
import os
import stat

import pytest

from src.webapp import authz as Z
from src.webapp import reqctx
from tests.signedtoken_util import write_keyring
from tests.test_signedtoken_route import D, S, env, live, reg_body, register, rt  # noqa: F401

NOW = Z.datetime.now(Z.timezone.utc)


def _ring(kid="k1", extra=None, active=None):
    keys = {kid: bytes.fromhex("ab" * 32), **{k: bytes.fromhex(v) for k, v in (extra or {}).items()}}
    return Z.Keyring(active or kid, keys)


def _rechain(rows):
    prev = Z.AuditLog.GENESIS
    for i, r in enumerate(rows, 1):
        r["seq"], r["prev"] = i, prev
        r["hash"] = Z.hashlib.sha256(Z.canonical({f: r[f] for f in Z.AuditLog.FIELDS}).encode()).hexdigest()
        prev = r["hash"]
    return "\n".join(Z.canonical(r) for r in rows) + "\n"


def test_history_rewritten_under_an_unknown_or_retired_key_id_fails_without_a_rotation_record(tmp_path):
    log, ring = Z.AuditLog(tmp_path), _ring()
    for i in range(5):
        log.append(ring, "dry_run", at=NOW, detail=str(i))
    rows = [json.loads(x) for x in log.path.read_text().splitlines()]
    for r in rows:
        r["kid"], r["mac"] = "zz", "0" * 64
    log.path.write_text(_rechain(rows))
    v = log.verify(ring)
    assert not v["ok"] and any("never recorded as retired" in p for p in v["problems"])
    assert not log.verify(_ring("k2"))["ok"]                                                 # the genuine history under k1 with only k2 configured and no rotation record: also a failure (keep k1 until the route has recorded the rotation)


def test_rotation_is_recorded_once_signed_by_the_new_key_and_then_the_old_key_can_be_removed(tmp_path):
    log = Z.AuditLog(tmp_path)
    old = _ring("k1")
    for i in range(3):
        log.append(old, "dry_run", at=NOW, detail=str(i))
    both = Z.Keyring("k2", {"k1": bytes.fromhex("ab" * 32), "k2": bytes.fromhex("cd" * 32)})
    log.append(both, "dry_run", at=NOW, detail="after")
    rot = [e for e in log.entries() if e["event"] == "key_rotation"]
    assert len(rot) == 1 and rot[0]["kid"] == "k2" and rot[0]["detail"] == "retired=k1;active=k2"
    log.append(both, "dry_run", at=NOW, detail="again")
    assert len([e for e in log.entries() if e["event"] == "key_rotation"]) == 1               # recorded once
    only_new = Z.Keyring("k2", {"k2": bytes.fromhex("cd" * 32)})
    v = log.verify(only_new)
    assert v["ok"] and v["unverifiable_macs"] == 3, v                                          # k1 removed: accounted for by the record
    # entries that claim the retired key AFTER its retirement are a failure
    rows = [json.loads(x) for x in log.path.read_text().splitlines()]
    forged = dict(rows[-1])
    forged["kid"], forged["mac"], forged["detail"] = "k1", "0" * 64, "forged"
    rows.append(forged)
    log.path.write_text(_rechain(rows))
    assert not log.verify(only_new)["ok"]


def test_a_rotation_record_forged_without_the_new_key_does_not_account_for_an_unknown_key_id(tmp_path):
    log, ring = Z.AuditLog(tmp_path), _ring()
    for i in range(3):
        log.append(ring, "dry_run", at=NOW, detail=str(i))
    rows = [json.loads(x) for x in log.path.read_text().splitlines()]
    for r in rows:
        r["kid"], r["mac"] = "zz", "0" * 64
    rows.append({**rows[-1], "event": "key_rotation", "detail": "retired=zz;active=k1", "kid": "k1", "mac": "1" * 64})
    log.path.write_text(_rechain(rows))
    assert not log.verify(ring)["ok"]


def test_rotation_through_the_route_is_recorded_and_the_old_key_can_then_go(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    http.post(D, reg_body(app, seed=301), k)
    write_keyring(env["kf"], "k2", {"k1": env["kring"]["k1"], "k2": env["kring"]["k2"]})
    assert http.post(D, reg_body(app, seed=302), k)[0] == 200
    assert [e["event"] for e in app.signalroute._audit_log().entries()].count("key_rotation") == 1
    write_keyring(env["kf"], "k2", {"k2": env["kring"]["k2"]})
    app.signalroute._startup.clear()                                                         # a restart
    assert http.post(D, reg_body(app, seed=303), k)[0] == 200
    assert app.signalroute._audit_log().verify(Z.Keyring.load())["ok"]


def test_every_file_is_created_owner_only_whatever_the_umask_and_loose_ones_are_tightened_at_startup(rt):
    http, app, env, _ = rt
    old = os.umask(0o000)
    try:
        register(http, app, env, seed=304)
    finally:
        os.umask(old)
    d = app.signalroute.dir
    assert not [str(p) for p in d.rglob("*") if not p.is_dir() and stat.S_IMODE(p.stat().st_mode) & 0o077]
    assert not [str(p) for p in d.rglob("*") if p.is_dir() and stat.S_IMODE(p.stat().st_mode) & 0o077]
    for p in d.rglob("*"):
        os.chmod(p, 0o777 if p.is_dir() else 0o666)
    os.chmod(d, 0o755)
    app.signalroute._startup.clear()
    assert http.post(D, reg_body(app, seed=305), env["keys"]["alice"])[0] == 200
    assert not [str(p) for p in [d, *d.rglob("*")] if stat.S_IMODE(p.stat().st_mode) & (0o077 if not p.is_dir() else 0o077)]
    assert Z.harden_tree(d) == 0


# ---------------------------------------------------------------------------------------------------------------- trusted proxy
def test_forwarded_for_is_ignored_unless_the_peer_is_a_configured_trusted_proxy():
    t = {__import__("ipaddress").ip_address("10.0.0.1")}
    assert reqctx.resolve_source("203.0.113.9", "198.51.100.1", t) == "203.0.113.9"          # the peer is not trusted: the header is client-supplied
    assert reqctx.resolve_source("10.0.0.1", "198.51.100.1", t) == "198.51.100.1"
    assert reqctx.resolve_source("10.0.0.1", "1.2.3.4, 198.51.100.1", t) == "198.51.100.1"   # rightmost, not the leftmost the client chose
    assert reqctx.resolve_source("10.0.0.1", "198.51.100.1, 10.0.0.1", t) == "198.51.100.1"
    assert reqctx.resolve_source("10.0.0.1", "10.0.0.1", t) == "10.0.0.1"
    assert reqctx.resolve_source("10.0.0.1", "not-an-ip", t) == "10.0.0.1"
    assert reqctx.resolve_source("10.0.0.1", "", t) == "10.0.0.1"
    assert reqctx.resolve_source("10.0.0.1", "198.51.100.1", set()) == "10.0.0.1"           # off by default
    assert reqctx.resolve_source("::1", "198.51.100.1", {__import__("ipaddress").ip_address("::1")}) == "198.51.100.1"


def test_the_environment_list_ignores_garbage_and_is_empty_by_default(monkeypatch):
    monkeypatch.delenv(reqctx.TRUSTED_ENV, raising=False)
    assert reqctx.trusted_proxies() == set()
    monkeypatch.setenv(reqctx.TRUSTED_ENV, " 10.0.0.1 ,bad, ,::1,999.1.1.1")
    assert {str(a) for a in reqctx.trusted_proxies()} == {"10.0.0.1", "::1"}


def _wrong(http, n, xff=None, start=0):
    import http.client as hc
    out = []
    for i in range(n):
        c = hc.HTTPConnection(http.r.url.split("//")[1].rstrip("/"), timeout=30)
        h = {"Content-Type": "application/json", "X-Token": http.r.token, "Authorization": f"Bearer wrong-{start + i}-" + "x" * 24}
        if xff:
            h["X-Forwarded-For"] = xff
        c.request("POST", D, b'{"operation":"panel.register","params":{"panel_text":"x","panel_token":"y"}}', h)
        out.append(c.getresponse().status)
        c.close()
    return out


def test_lockout_uses_the_forwarded_address_only_when_the_peer_is_trusted(rt, monkeypatch):
    http, app, env, _ = rt
    monkeypatch.delenv(reqctx.TRUSTED_ENV, raising=False)
    codes = _wrong(http, 12, xff="198.51.100.7")                                             # untrusted: the header does not matter, every attempt is one source
    assert codes.count(429) == 2
    app.signalroute.source_limiter = Z.Limiter(threshold=10)
    monkeypatch.setenv(reqctx.TRUSTED_ENV, "127.0.0.1")
    a = _wrong(http, 12, xff="198.51.100.7")
    assert a.count(429) == 2
    b = _wrong(http, 3, xff="198.51.100.8", start=100)                                       # another client behind the proxy is not locked out by the first
    assert b == [401, 401, 401]
    rotating = _wrong(http, 15, xff="1.1.1.1, 198.51.100.9", start=200)                        # the client prepends fake hops: only the proxy-appended address counts
    assert rotating.count(429) == 5
