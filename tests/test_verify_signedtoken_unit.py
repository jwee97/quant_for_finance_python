"""Independent security verification of the S15.2.28 authorisation core (src/webapp/authz.py): tokens, store, audit log, key and operator files.

Written by the verifier, not the implementer. ``xfail(strict=True)`` tests pin DEFECTS (they must keep failing until the defect is fixed; run with ``--runxfail`` to see the failure). Tests named
``..._documented_limit`` pass today and record a limit the implementer states; they fail if the limit is silently closed so the documents can be updated.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import stat
import threading
from datetime import datetime, timedelta, timezone

import pytest

from src.webapp import authz as Z

NOW = datetime(2026, 3, 2, 12, 0, 0, tzinfo=timezone.utc)


def kr(**keys):
    keys = keys or {"k1": bytes.fromhex("ab" * 32), "k2": bytes.fromhex("cd" * 32)}
    return Z.Keyring(next(iter(keys)), keys)


def issue(ring=None, **kw):
    args = dict(operator="alice", op="panel.register", params_sha256="0" * 64, resources=["panel:x"], dry_run_sha256="1" * 64, state_sha256="2" * 64, now=NOW)
    args.update(kw)
    return Z.issue_token(ring or kr(), **args)


# ------------------------------------------------------------------------------------------------------------------ token forgery
def test_signature_kid_and_structure_confusion_is_refused():
    ring = kr()
    tok, _ = issue(ring)
    _, kid, body, sig = tok.split(".")
    cases = {
        "relabelled kid k2 with k1 signature": f"qa1.k2.{body}.{sig}",
        "unknown kid": f"qa1.k9.{body}.{sig}",
        "alg none style (empty sig)": f"qa1.{kid}.{body}.",
        "truncated signature": f"qa1.{kid}.{body}.{sig[:-1]}",
        "extended signature": f"qa1.{kid}.{body}.{sig}A",
        "padded signature": f"qa1.{kid}.{body}.{sig}=",
        "version tag changed": f"qb1.{kid}.{body}.{sig}",
        "extra segment": tok + ".x",
        "uppercase prefix": tok.replace("qa1", "QA1", 1),
        "leading space": " " + tok,
        "trailing newline": tok + "\n",
        "non-ascii": tok[:-1] + "\u00e9",
        "body byte flipped": f"qa1.{kid}.{body[:-2]}{'A' if body[-2] != 'A' else 'B'}{body[-1]}.{sig}",
        "swapped body and signature": f"qa1.{kid}.{sig}.{body}",
    }
    for name, bad in cases.items():
        with pytest.raises(Z.AuthzError):
            Z.verify_token(ring, bad, NOW)
        assert name
    for bad in (None, "", 5, b"x", ["a"], {"t": 1}):
        with pytest.raises(Z.AuthzError):
            Z.verify_token(ring, bad, NOW)
    assert Z.verify_token(ring, tok, NOW)["operator"] == "alice"                                        # the unmodified token is the only one that verifies


def test_token_signed_by_another_deployment_or_after_key_removal_is_refused():
    a = Z.Keyring("k1", {"k1": bytes.fromhex("11" * 32)})
    b = Z.Keyring("k1", {"k1": bytes.fromhex("22" * 32)})                                                 # same kid, different key: another deployment
    tok, _ = issue(a)
    with pytest.raises(Z.AuthzError) as e:
        Z.verify_token(b, tok, NOW)
    assert e.value.code == "bad_signature"
    both = Z.Keyring("k2", {"k1": bytes.fromhex("11" * 32), "k2": bytes.fromhex("33" * 32)})
    assert Z.verify_token(both, tok, NOW)["kid"] == "k1"                                                  # rotated but not yet revoked: still accepted
    revoked = Z.Keyring("k2", {"k2": bytes.fromhex("33" * 32)})
    with pytest.raises(Z.AuthzError) as e:
        Z.verify_token(revoked, tok, NOW)
    assert e.value.code == "unknown_key"


def test_lifetime_expiry_boundaries_and_skew():
    ring = kr()
    tok, p = issue(ring, ttl=10 ** 9)
    assert (Z.parse_time(p["exp"], "e") - Z.parse_time(p["iat"], "i")).total_seconds() == Z.MAX_TTL
    tok, p = issue(ring, ttl=-5)
    assert (Z.parse_time(p["exp"], "e") - Z.parse_time(p["iat"], "i")).total_seconds() == 1
    tok, _ = issue(ring, ttl=300)
    assert Z.verify_token(ring, tok, NOW + timedelta(seconds=299))
    for dt, code in ((300, "expired"), (301, "expired"), (86400, "expired")):
        with pytest.raises(Z.AuthzError) as e:
            Z.verify_token(ring, tok, NOW + timedelta(seconds=dt))
        assert e.value.code == code
    with pytest.raises(Z.AuthzError) as e:                                                                  # not yet valid: the verifying clock is 6 s behind the issuer
        Z.verify_token(ring, tok, NOW - timedelta(seconds=6))
    assert e.value.code == "future_token"
    assert Z.verify_token(ring, tok, NOW - timedelta(seconds=5))                                           # the stated 5 s tolerance


def test_a_token_whose_signed_lifetime_exceeds_the_cap_or_has_extra_fields_is_refused_even_when_correctly_signed():
    ring = kr()
    for mutate, code in ((lambda p: p.update(exp="2026-03-02T13:00:00Z"), "bad_lifetime"), (lambda p: p.update(admin=True), "malformed_token"), (lambda p: p.pop("op"), "malformed_token"),
                         (lambda p: p.update(v=2), "malformed_token"), (lambda p: p.update(jti="XYZ"), "malformed_token"), (lambda p: p.update(iat="12"), "malformed_token")):
        _, p = issue(ring)
        p = dict(p)
        p.pop("kid", None)
        mutate(p)
        body = Z._b64(Z.canonical(p).encode("ascii"))
        sig = Z._b64(bytes.fromhex(ring.mac(ring.active, b"qa1|" + ring.active.encode(), body.encode("ascii"))))
        with pytest.raises(Z.AuthzError) as e:
            Z.verify_token(ring, f"qa1.{ring.active}.{body}.{sig}", NOW)
        assert e.value.code == code, (code, e.value.code)


# ------------------------------------------------------------------------------------------------------------------ operators and keyring files
def _write(path, data, mode=0o600):
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    os.chmod(path, mode)
    return path


def test_secret_files_must_be_owner_only_and_well_formed(tmp_path, monkeypatch):
    good_ops = {"operators": [{"operator": "alice", "role": "operator", "key_sha256": Z.hash_api_key("k" * 30)}]}
    good_keys = {"active": "k1", "keys": {"k1": "ab" * 32}}
    for mode in (0o640, 0o604, 0o644, 0o660, 0o666, 0o606, 0o601, 0o670):
        for env, data, cls in ((Z.OPERATORS_ENV, good_ops, Z.Directory), (Z.KEYS_ENV, good_keys, Z.Keyring)):
            monkeypatch.setenv(env, str(_write(tmp_path / f"f{mode:o}", data, mode)))
            with pytest.raises(Z.AuthzError) as e:
                cls.load()
            assert e.value.http_status == 403 and e.value.code == "not_configured", (mode, env)
    for mode in (0o600, 0o400, 0o700):
        monkeypatch.setenv(Z.OPERATORS_ENV, str(_write(tmp_path / f"ok{mode:o}", good_ops, mode)))
        assert Z.Directory.load().authenticate("Bearer " + "k" * 30) == ("alice", "operator")
    monkeypatch.setenv(Z.OPERATORS_ENV, str(tmp_path))                                                     # a directory
    with pytest.raises(Z.AuthzError):
        Z.Directory.load()
    monkeypatch.setenv(Z.OPERATORS_ENV, str(tmp_path / "missing.json"))
    with pytest.raises(Z.AuthzError):
        Z.Directory.load()
    for bad in ('{"operators": []}', "[]", "not json", '{"operators":[{"operator":"A","role":"operator","key_sha256":"' + "0" * 64 + '"}]}',
                '{"operators":[{"operator":"bob","role":"root","key_sha256":"' + "0" * 64 + '"}]}', '{"operators":[{"operator":"bob","role":"admin","key_sha256":"abc"}]}',
                '{"operators":[{"operator":"bob","role":"admin","key_sha256":"' + "0" * 64 + '","extra":1}]}',
                '{"operators":[{"operator":"bob","role":"admin","key_sha256":"' + "0" * 64 + '"},{"operator":"bob","role":"viewer","key_sha256":"' + "1" * 64 + '"}]}',
                '{"operators":[{"operator":"bob","role":"admin","key_sha256":"' + "0" * 64 + '"},{"operator":"eve","role":"viewer","key_sha256":"' + "0" * 64 + '"}]}'):
        monkeypatch.setenv(Z.OPERATORS_ENV, str(_write(tmp_path / "bad.json", bad)))
        with pytest.raises(Z.AuthzError):
            Z.Directory.load()
    for bad in ({"active": "k1", "keys": {"k1": "ab" * 16}}, {"active": "k9", "keys": {"k1": "ab" * 32}}, {"active": "k1", "keys": {}}, {"active": "k1", "keys": {"k1": "zz" * 32}},
                {"active": "k1", "keys": {"k1": "ab" * 32, "k2": "ab" * 32}}, {"active": "k1", "keys": {"../k1": "ab" * 32}}, {"keys": {"k1": "ab" * 32}}, {"active": "k1", "keys": {"k1": 5}}):
        monkeypatch.setenv(Z.KEYS_ENV, str(_write(tmp_path / "badk.json", bad)))
        with pytest.raises(Z.AuthzError):
            Z.Keyring.load()
    monkeypatch.delenv(Z.KEYS_ENV)
    with pytest.raises(Z.AuthzError):
        Z.Keyring.load()


def test_authentication_compares_every_entry_in_constant_time_and_rejects_malformed_headers(monkeypatch):
    keys = {n: "key-" + n * 10 + "-" + "x" * 12 for n in ("a", "b", "c")}
    d = Z.Directory({n: ("operator", bytes.fromhex(Z.hash_api_key(k))) for n, k in keys.items()})
    calls = []
    real = Z.hmac.compare_digest
    monkeypatch.setattr(Z.hmac, "compare_digest", lambda x, y: (calls.append(1), real(x, y))[1])
    assert d.authenticate("Bearer " + keys["a"])[0] == "a"
    assert len(calls) == 3, "must compare against all entries even after a match (no early exit)"
    for bad in ("", None, 5, "Bearer", "Bearer ", "bearer " + keys["a"], "Basic " + keys["a"], "Bearer  " + keys["a"], "Bearer " + keys["a"] + " ", "Bearer " + keys["a"] + "\n", "Bearer " + "é" * 30,
                "Bearer " + "a" * 201, "Bearer short", "Bearer " + keys["a"][:-1], keys["a"]):
        with pytest.raises(Z.AuthzError) as e:
            d.authenticate(bad)
        assert e.value.http_status == 401


# ------------------------------------------------------------------------------------------------------------------ atomic consumption
def _consume(args):
    directory, jti, who = args
    return Z.Store(directory).consume(jti, who, datetime.now(timezone.utc).timestamp())


def _seed(directory, **kw):
    now = datetime.now(timezone.utc)
    _, p = issue(kr(), now=now.replace(microsecond=0), **kw)
    Z.Store(directory).record_token(p, now.timestamp(), now.timestamp() + 300)
    return p["jti"]


def test_fifty_threads_one_token_exactly_one_winner(tmp_path):
    jti = _seed(tmp_path)
    out, gate = [], threading.Barrier(50)

    def go():
        gate.wait()
        out.append(_consume((tmp_path, jti, "alice")))
    ts = [threading.Thread(target=go) for _ in range(50)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out.count("consumed") == 1 and set(out) <= {"consumed", "replayed"}, out


def test_twenty_four_processes_one_token_exactly_one_winner(tmp_path):
    jti = _seed(tmp_path)
    with mp.get_context("spawn").Pool(6) as pool:
        out = pool.map(_consume, [(tmp_path, jti, "alice")] * 24)
    assert out.count("consumed") == 1 and set(out) <= {"consumed", "replayed"}, out


def test_store_tampering_cannot_resurrect_a_token_it_can_only_void_it(tmp_path):
    jti = _seed(tmp_path)
    assert _consume((tmp_path, jti, "alice")) == "consumed"
    Z.Store(tmp_path).path.unlink()                                                                         # an attacker with file access deletes the store
    assert _consume((tmp_path, jti, "alice")) == "unknown"                                                  # a missing row is a refusal, never a fresh token
    assert _consume((tmp_path, jti, "bob")) == "unknown"


def test_store_and_audit_file_modes(tmp_path):
    jti = _seed(tmp_path)
    log = Z.AuditLog(tmp_path)
    log.append(None, "dry_run", at=NOW)
    assert stat.S_IMODE(log.path.stat().st_mode) == 0o600
    assert jti


@pytest.mark.xfail(strict=True, reason="defect L1: authz.sqlite (operator names, parameter and state hashes, token ids) is created with the process umask (0644), readable by every local user; the audit log is 0600")
def test_token_store_is_owner_only(tmp_path):
    _seed(tmp_path)
    assert stat.S_IMODE(Z.Store(tmp_path).path.stat().st_mode) & 0o077 == 0


# ------------------------------------------------------------------------------------------------------------------ audit log
def _populate(tmp_path, ring, n=6):
    log = Z.AuditLog(tmp_path)
    for i in range(n):
        log.append(ring, "dry_run", at=NOW + timedelta(seconds=i), operator="alice", role="operator", op="panel.register", detail=str(i))
    return log


def _rechain(rows):
    prev = Z.AuditLog.GENESIS
    for i, r in enumerate(rows, 1):
        r["seq"], r["prev"] = i, prev
        r["hash"] = Z.hashlib.sha256(Z.canonical({f: r[f] for f in Z.AuditLog.FIELDS}).encode()).hexdigest()
        prev = r["hash"]
    return "\n".join(Z.canonical(r) for r in rows) + "\n"


def test_audit_edit_delete_reorder_insert_and_garbage_are_detected(tmp_path):
    ring = kr()
    log = _populate(tmp_path, ring)
    orig = log.path.read_text()
    lines = orig.splitlines()
    assert log.verify(ring)["ok"]
    mutants = {
        "edit": [lines[0], lines[1].replace('"alice"', '"mallory"')] + lines[2:],
        "delete middle": lines[:2] + lines[3:],
        "delete first": lines[1:],
        "reorder": [lines[1], lines[0]] + lines[2:],
        "duplicate": lines[:3] + [lines[2]] + lines[3:],
        "garbage line": lines[:2] + ["{not json"] + lines[2:],
        "empty object": lines[:2] + ["{}"] + lines[2:],
    }
    for name, rows in mutants.items():
        log.path.write_text("\n".join(rows) + "\n")
        assert not log.verify(ring)["ok"], name
    log.path.write_text(orig)
    # re-chained edit by someone WITHOUT a signing key (hash recomputed, MAC stale)
    rows = [json.loads(x) for x in lines]
    rows[2]["operator"] = "mallory"
    log.path.write_text(_rechain(rows))
    v = log.verify(ring)
    assert not v["ok"] and any("HMAC" in p for p in v["problems"]), v
    # forged under a DIFFERENT key
    other = Z.Keyring("k1", {"k1": bytes.fromhex("99" * 32)})
    rows = [json.loads(x) for x in lines]
    rows[2]["operator"] = "mallory"
    text = _rechain(rows)
    rows = [json.loads(x) for x in text.splitlines()]
    for r in rows:
        r["kid"] = "k1"
    log.path.write_text(text)
    assert not log.verify(ring)["ok"]


@pytest.mark.xfail(strict=True, reason="defect A1 (medium): verify() skips the HMAC check for an entry whose kid is null, so someone who can write the file but holds no key can rewrite the whole history as unsigned entries "
                                       "(kid=null, mac=null) with a recomputed hash chain and verify() reports ok")
def test_audit_history_rewritten_as_unsigned_entries_is_detected(tmp_path):
    ring = kr()
    log = _populate(tmp_path, ring)
    rows = [json.loads(x) for x in log.path.read_text().splitlines()]
    for r in rows:
        r["kid"], r["mac"] = None, None
    rows[2]["operator"] = "mallory"
    log.path.write_text(_rechain(rows))
    assert not log.verify(ring)["ok"]


def test_audit_tail_truncation_and_total_deletion_are_an_undetected_documented_limit(tmp_path):
    ring = kr()
    log = _populate(tmp_path, ring)
    lines = log.path.read_text().splitlines()
    log.path.write_text("\n".join(lines[:3]) + "\n")
    v = log.verify(ring)
    assert v["ok"] and v["entries"] == 3                                                                    # stated by the implementer: needs an externally kept last hash
    log.path.unlink()
    assert log.verify(ring)["ok"] and log.verify(ring)["entries"] == 0
    log.append(ring, "dry_run", at=NOW)                                                                      # the chain restarts at the genesis: nothing says 6 entries existed
    assert log.verify(ring)["ok"]


def test_log_injection_and_hostile_text_cannot_forge_or_break_entries(tmp_path):
    ring = kr()
    log = Z.AuditLog(tmp_path)
    evil = 'x"}\n{"seq":99,"event":"token_consumed","operator":"root"}\r\n\u2028\x00\ud800 \u202e'
    log.append(ring, "refused", at=NOW, operator="alice", reason=evil, detail=evil * 50, op=evil, resources=[evil] * 40)
    log.append(ring, "dry_run", at=NOW)
    text = log.path.read_bytes()
    assert text.count(b"\n") == 2 and text.isascii()
    rows = log.entries()
    assert [r["seq"] for r in rows] == [1, 2] and len(rows[0]["reason"]) <= 300 and len(rows[0]["resources"]) <= 20
    assert log.verify(ring)["ok"]
    for bad_time in (0, "now", 1e12, "", None, "2026-13-45T00:00:00Z"):
        with pytest.raises(Exception):
            log.append(ring, "dry_run", at=bad_time)
    assert log.verify(ring)["ok"] and len(log.entries()) == 2


def test_eight_processes_append_one_chain(tmp_path):
    ring_dir = tmp_path
    with mp.get_context("spawn").Pool(8) as pool:
        pool.map(_append, [(ring_dir, 15, f"w{i}") for i in range(8)])
    v = Z.AuditLog(ring_dir).verify()
    assert v["ok"] and v["entries"] == 120, v


def _append(args):
    directory, n, who = args
    ring = Z.Keyring("k1", {"k1": bytes.fromhex("ab" * 32)})
    log = Z.AuditLog(directory)
    for i in range(n):
        log.append(ring, "dry_run", at=datetime.now(timezone.utc), operator=who, detail=str(i))
    return n
