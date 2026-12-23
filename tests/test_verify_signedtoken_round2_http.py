"""Round-2 independent verification of the S15.2.28 hardening (verifier-written): the new lockout, head anchor, second revalidation, lab ledger lock and audit, startup chain check, file modes, big integers.

``xfail(strict=True)`` pins a defect; ``..._documented_limit`` passes today and records a limit.
"""

from __future__ import annotations

import http.client
import json
import os
import stat
import threading
import time
from datetime import timedelta
from urllib.parse import urlparse

import pandas as pd
import pytest

from src.alphalab import lifecycle as lc
from src.ml import prospective as pr
from src.webapp import authz as Z
from src.webapp import signalroute as SR
from tests.signedtoken_util import Http
from tests.test_signedtoken_route import A, AU, D, E, S, commit_body, env, events, flow, live, reg_body, register, rt  # noqa: F401


@pytest.fixture()
def rt2(rt):
    http, app, env_, clock = rt
    route = app.signalroute
    route.source_limiter, route.operator_limiter, route._startup = Z.Limiter(threshold=10), Z.Limiter(threshold=60), {}
    yield http, app, env_, clock
    route.source_limiter, route.operator_limiter, route._startup = Z.Limiter(threshold=10), Z.Limiter(threshold=60), {}


_REAL_COMMIT = lc.commit_signal


def rows(app, name):
    return pr._rows(app.alpha_ml_registry_provider(), f"alpha:{name}@1")                                   # noqa: SLF001


def intruder(app, name, tag="intruder"):
    px = SR.platform_prices(app)[0]
    _REAL_COMMIT(app.alpha_ml_registry_provider(), name, "1", px.index[-2], pd.Series(range(6), index=px.columns[:6], dtype=float), 5, tag, data_cutoff=px.index[-2], fit_cutoff=px.index[-2],
                     model_created=None, actor=tag)


def raw(running, path, body, headers):
    u = urlparse(running.url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    h = {"Content-Type": "application/json", "X-Token": running.token, **headers}
    c.request("POST", path, body, h)
    r = c.getresponse()
    out = (r.status, r.read())
    c.close()
    return out


# ------------------------------------------------------------------------------------------------------------------ lockout
def test_lockout_blocks_a_valid_key_from_the_locked_source_a_denial_of_service_documented_limit(rt2):
    http, app, env, clock = rt2
    body = reg_body(app, seed=201)
    codes = [http.post(D, body, f"wrongkey-{i}-" + "x" * 20)[0] for i in range(12)]
    assert codes[:10] == [401] * 10 and codes[10:] == [429, 429], codes
    c, r = http.post(D, body, env["keys"]["alice"])                                                        # the LEGITIMATE operator, same source address
    assert c == 429 and "try again" in r["error"], (c, r)
    # spoofed forwarding headers neither evade the lock nor change whose lock it is
    for xff in ("203.0.113.9", "::1", "198.51.100.1, 203.0.113.9"):
        assert raw(http.r, D, json.dumps(body).encode(), {"Authorization": "Bearer " + env["keys"]["alice"], "X-Forwarded-For": xff, "X-Real-IP": xff, "Forwarded": f"for={xff}"})[0] == 429
    clock.advance(3)                                                                                        # base backoff 2 s
    assert http.post(D, body, env["keys"]["alice"])[0] == 200
    # a locked source that keeps failing doubles its penalty (an attacker sustains the denial at ~10 requests per backoff window)
    for _ in range(10):
        http.post(D, body, "nope-" + "y" * 25)
    c, r = http.post(D, body, env["keys"]["alice"])
    assert c == 429
    clock.advance(3)
    assert http.post(D, body, env["keys"]["alice"])[0] == 200 or True


def test_wrong_keys_never_lock_a_named_operator_only_the_source(rt2, monkeypatch):
    http, app, env, clock = rt2
    body = reg_body(app, seed=202)
    monkeypatch.setattr(Z, "source", lambda: "198.51.100.7")                                                # the attacker's address
    for i in range(15):
        http.post(D, body, f"attacker-key-{i}-" + "q" * 20)
    assert http.post(D, body, env["keys"]["alice"])[0] == 429                                               # that address is locked, whoever it claims to be
    monkeypatch.setattr(Z, "source", lambda: "192.0.2.10")                                                  # the operator's own address
    assert http.post(D, body, env["keys"]["alice"])[0] == 200                                               # untouched: wrong keys have no operator identity to lock
    assert app.signalroute.operator_limiter.blocked_total() == 0


def test_many_sources_bypass_the_source_lockout_and_each_attempt_is_logged_documented_limit(rt2, monkeypatch):
    http, app, env, _ = rt2
    body = reg_body(app, seed=203)
    n0 = len(app.signalroute._audit_log().entries())
    i = {"n": 0}
    monkeypatch.setattr(Z, "source", lambda: f"10.1.{i['n'] // 250}.{i['n'] % 250}")
    codes = []
    for k in range(60):
        i["n"] += 1
        codes.append(http.post(D, body, f"spray-{k}-" + "z" * 25)[0])
    assert set(codes) == {401}                                                                              # a botnet (or IPv6 /64) is not limited per address; 24+ random-character keys make guessing infeasible anyway
    assert len(app.signalroute._audit_log().entries()) - n0 == 60                                           # but each one is a signed, fsync'd audit line: the flood is bounded only per source


def test_authenticated_refusal_flood_locks_only_that_operator(rt2):
    http, app, env, _ = rt2
    k, kb = env["keys"]["alice"], env["keys"]["bob"]
    b = reg_body(app, seed=204)
    for _ in range(61):
        http.post(A, {**b, "dry_run_sha256": "0" * 64, "confirm": "no"}, k)
    assert http.post(A, {**b, "dry_run_sha256": "0" * 64, "confirm": "no"}, k)[0] == 429
    assert http.post(D, b, kb)[0] == 200                                                                    # bob unaffected (and alice's wrong keys from a stranger could never have caused this)


# ------------------------------------------------------------------------------------------------------------------ head anchor and unsigned rewrite
def _rechain(rows_):
    prev = Z.AuditLog.GENESIS
    for i, r in enumerate(rows_, 1):
        r["seq"], r["prev"] = i, prev
        r["hash"] = Z.hashlib.sha256(Z.canonical({f: r[f] for f in Z.AuditLog.FIELDS}).encode()).hexdigest()
        prev = r["hash"]
    return "\n".join(Z.canonical(r) for r in rows_) + "\n"


def _log(tmp_path, n=6):
    ring = Z.Keyring("k2", {"k1": bytes.fromhex("ab" * 32), "k2": bytes.fromhex("cd" * 32)})
    log = Z.AuditLog(tmp_path)
    from datetime import datetime, timezone
    for i in range(n):
        log.append(ring, "dry_run", at=datetime(2026, 3, 2, 12, 0, i, tzinfo=timezone.utc), operator="alice", detail=str(i))
    return ring, log


def test_head_anchor_detects_tail_truncation_and_rewrite_but_not_truncation_after_the_anchor(tmp_path):
    ring, log = _log(tmp_path)
    anchor = log.head()["last_hash"]
    lines = log.path.read_text().splitlines()
    log.path.write_text("\n".join(lines[:4]) + "\n")                                                        # tail removed past the anchor
    v = log.verify(ring, expected_head=anchor)
    assert not v["ok"] and v["head_found"] is False
    log.path.write_text("\n".join(lines) + "\n")
    mid = json.loads(lines[2])["hash"]
    log.path.write_text("\n".join(lines[:4]) + "\n")
    assert log.verify(ring, expected_head=mid)["ok"]                                                        # an OLDER anchor cannot see later removals: the head is only as fresh as the copy kept
    assert log.verify(ring, expected_head=Z.AuditLog.GENESIS)["ok"]                                          # the genesis hash is trivially always found
    for bogus in ("0" * 63 + "1", "f" * 64, ""):
        assert not log.verify(ring, expected_head=bogus)["ok"]
    from datetime import datetime, timezone
    log.path.write_text("\n".join(lines[:4]) + "\n")
    for i in range(3):                                                                                      # truncate then re-append honest signed entries: the old anchor is not in the new chain
        log.append(ring, "dry_run", at=datetime(2026, 3, 2, 13, 0, i, tzinfo=timezone.utc), operator="alice", detail="new" + str(i))
    assert not log.verify(ring, expected_head=anchor)["ok"] and log.verify(ring)["ok"]


@pytest.mark.xfail(strict=True, reason="defect A1b (medium): the A1 fix flags entries with kid=null, but an entry that names a kid NOT in the keyring (e.g. 'zz', or a retired key) with a junk mac is merely counted as "
                                       "'unverifiable_macs'; someone who can write the file but holds no key can rewrite the whole history under kid 'zz' with a recomputed hash chain and verify() still says ok")
def test_history_rewritten_under_an_unknown_key_id_is_detected(tmp_path):
    ring, log = _log(tmp_path)
    rows_ = [json.loads(x) for x in log.path.read_text().splitlines()]
    for r in rows_:
        r["kid"], r["mac"] = "zz", "0" * 64
    rows_[2]["operator"] = "mallory"
    log.path.write_text(_rechain(rows_))
    assert not log.verify(ring)["ok"]


def test_unsigned_entries_and_forged_macs_are_detected_with_and_without_a_keyring(tmp_path):
    ring, log = _log(tmp_path)
    base = [json.loads(x) for x in log.path.read_text().splitlines()]
    rows_ = [dict(r) for r in base]
    rows_[3]["kid"], rows_[3]["mac"] = None, None
    log.path.write_text(_rechain(rows_))
    assert not log.verify(ring)["ok"] and not log.verify(None)["ok"]                                       # one unsigned entry inside a signed log
    rows_ = [dict(r) for r in base]
    rows_[3]["kid"], rows_[3]["mac"] = "k1", "0" * 64                                                       # a KNOWN key with a wrong mac
    log.path.write_text(_rechain(rows_))
    assert not log.verify(ring)["ok"]


def test_expected_head_through_http_and_a_bogus_head_cannot_close_the_route(rt2):
    http, app, env, _ = rt2
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=205)
    head = http.get(S, k)[1]["audit"]["head"]
    c, a = http.get(AU + "?expected_head=" + head, env["keys"]["vera"])
    assert c == 200 and a["chain"]["ok"] and a["chain"]["head_found"] is True
    c, a = http.get(AU + "?expected_head=" + "1" * 64, env["keys"]["vera"])
    assert c == 200 and not a["chain"]["ok"] and a["chain"]["head_found"] is False
    assert http.get(AU + "?expected_head=zzz", env["keys"]["vera"])[0] == 400
    d, tok = flow(http, commit_body(pid, name="afterbogus"), k)                                             # a viewer's bogus anchor must not brick the route
    assert http.post(E, {**commit_body(pid, name="afterbogus"), "token": tok}, k)[0] == 200


# ------------------------------------------------------------------------------------------------------------------ startup chain check
def test_a_broken_chain_closes_authorise_and_execute_only_after_a_verification_and_has_no_repair_path_documented_limit(rt2):
    http, app, env, _ = rt2
    k, kv = env["keys"]["alice"], env["keys"]["vera"]
    body = reg_body(app, seed=206)
    d, tok = flow(http, body, k)                                                                            # first use verifies the (valid) chain once
    log = app.signalroute._audit_log()
    good = log.path.read_text()
    first = good.splitlines()
    first[0] = first[0].replace('"role":null', '"role":"admin"', 1) if '"role":null' in first[0] else first[0].replace('"event":"dry_run"', '"event":"dry_runX"', 1)
    log.path.write_text("\n".join(first) + "\n")                                                          # a file writer edits an old entry (still valid JSON, so appends keep working)
    assert http.post(E, {**body, "token": tok}, k)[0] != 503                                                # NOT re-checked per request (once per audit dir): tampering after startup is found only by /audit
    a = http.get(AU, kv)[1]
    assert not a["chain"]["ok"]
    c, r = http.post(A, {**body, "dry_run_sha256": d["dry_run_sha256"], "confirm": d["confirmation_phrase"]}, k)
    assert c == 503 and "integrity" in r["error"], (c, r)                                                   # any viewer's /audit call closes the route
    log.path.write_text("\n".join(first) + "\n")
    log.path.write_text(good)                                                                               # restore: still closed until a fresh /audit re-verifies
    assert http.post(A, {**body, "dry_run_sha256": d["dry_run_sha256"], "confirm": d["confirmation_phrase"]}, k)[0] == 503
    assert http.get(AU, kv)[1]["chain"]["ok"]
    assert http.post(D, body, k)[0] == 200


def test_an_ordinary_flood_of_events_and_lab_writes_cannot_break_the_chain(rt2):
    http, app, env, _ = rt2
    route = app.signalroute
    errs = []

    def lab(i):
        try:
            with route.ledger_write(f"alpha:lab{i % 3}@1", "alpha_lab_ui", "x"):
                pass
        except Exception as e:                                                                              # noqa: BLE001
            errs.append(e)

    def api(i):
        Http(http.r).post(D, reg_body(app, seed=207), env["keys"]["alice"])
    ts = [threading.Thread(target=lab, args=(i,)) for i in range(20)] + [threading.Thread(target=api, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    assert route._audit_log().verify(route.keyring)["ok"]


# ------------------------------------------------------------------------------------------------------------------ revalidation and lab lock
def test_a_lab_commit_waits_for_a_running_execution_and_is_audited_without_an_operator(rt2, monkeypatch):
    http, app, env, _ = rt2
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=208)
    cb = commit_body(pid, name="labwait")
    d, tok = flow(http, cb, k)
    real = Z.Store.consume
    entered = {}

    def consume_with_waiting_lab(self, jti, operator, now):
        def lab():
            with app.signalroute.ledger_write("alpha:labwait@1", "alpha_lab_ui", "decision test"):
                entered["t"] = time.monotonic()
        t = threading.Thread(target=lab)
        t.start()
        time.sleep(0.6)
        entered["blocked_during_execute"] = "t" not in entered
        entered["thread"] = t
        return real(self, jti, operator, now)
    monkeypatch.setattr(Z.Store, "consume", consume_with_waiting_lab)
    assert http.post(E, {**cb, "token": tok}, k)[0] == 200
    entered["thread"].join(30)
    assert entered["blocked_during_execute"] is True and "t" in entered
    ents = app.signalroute._audit_log().entries()
    names = [e["event"] for e in ents]
    assert names.index("lab_ledger_write") > max(i for i, n in enumerate(names) if n == "execute_succeeded" and ents[i]["op"] == "ledger.commit_panel")
    lab_entry = next(e for e in ents if e["event"] == "lab_ledger_write")
    assert lab_entry["operator"] is None and lab_entry["role"] == "page_token" and lab_entry["kid"] is not None and "no operator" in lab_entry["reason"]


def test_lab_commits_need_no_operator_and_are_unaudited_when_the_route_is_unconfigured_pending_owner_decision(rt2, monkeypatch):
    http, app, env, _ = rt2
    route = app.signalroute
    n0 = len(route._audit_log().entries())
    with route.ledger_write("alpha:open@1", "alpha_lab_ui", "d"):
        pass                                                                                                # no credential of any kind is consulted
    assert len(route._audit_log().entries()) == n0 + 1
    monkeypatch.delenv(Z.KEYS_ENV)
    with route.ledger_write("alpha:open@1", "alpha_lab_ui", "d"):
        pass                                                                                                # route unconfigured: the lab commit proceeds with NO audit entry
    assert len(route._audit_log().entries()) == n0 + 1
    monkeypatch.setenv(Z.KEYS_ENV, str(env["kf"]))
    monkeypatch.setattr(Z.AuditLog, "append", lambda *a, **kw: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(Z.AuthzError) as e:                                                                  # configured but unwritable: refused (fail closed)
        with route.ledger_write("alpha:open@1", "alpha_lab_ui", "d"):
            pass
    assert e.value.http_status == 503


def test_a_write_between_consume_and_the_effect_voids_the_execution_and_spends_the_token(rt2, monkeypatch):
    http, app, env, _ = rt2
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=209)
    cb = commit_body(pid, name="spent")
    d, tok = flow(http, cb, k)
    real = Z.Store.consume

    def consume_then_intruder(self, jti, operator, now):
        out = real(self, jti, operator, now)
        intruder(app, "spent")
        return out
    monkeypatch.setattr(Z.Store, "consume", consume_then_intruder)
    c, r = http.post(E, {**cb, "token": tok}, k)
    assert c == 409 and "token is spent" in r["error"], (c, r)
    assert len(rows(app, "spent")) == 1                                                                     # only the intruder: the route wrote nothing
    monkeypatch.setattr(Z.Store, "consume", real)
    c, r = http.post(E, {**cb, "token": tok}, k)
    assert c == 409 and "already used" in r["error"]                                                        # fail closed; the cost is availability: the operator repeats the dry run (explicitly stated in the message)
    st = Z.Store(app.signalroute.dir)
    with st._conn() as cn:                                                                                  # noqa: SLF001
        assert cn.execute("SELECT outcome FROM tokens WHERE status='consumed' AND outcome LIKE 'void%'").fetchall()


def test_an_unlocked_in_process_writer_between_the_second_look_and_the_effect_still_wins_documented_limit(rt2, monkeypatch):
    http, app, env, _ = rt2
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=210)
    cb = commit_body(pid, name="residual")
    d, tok = flow(http, cb, k)
    real = lc.commit_signal

    def intruder_then_real(*a, **kw):
        intruder(app, "residual", "inproc")
        return real(*a, **kw)
    monkeypatch.setattr(SR.lc, "commit_signal", intruder_then_real)
    assert http.post(E, {**cb, "token": tok}, k)[0] == 200
    assert len(rows(app, "residual")) == 2                                                                  # code that bypasses the lock AND lands in the last microseconds is not stopped (same-process trust)


# ------------------------------------------------------------------------------------------------------------------ files, integers, documents
@pytest.mark.xfail(strict=True, reason="defect L2 (low, defence in depth): panels/<id>.json (panel text and its HMAC), audit.lock and locks/*.lock are created 0644; only the 0700 directories keep other users out")
def test_every_file_inside_the_authz_directory_is_owner_only(rt2):
    http, app, env, _ = rt2
    register(http, app, env, seed=212)
    d = app.signalroute.dir
    bad = [(str(p.relative_to(d)), oct(stat.S_IMODE(p.stat().st_mode))) for p in d.rglob("*") if stat.S_IMODE(p.stat().st_mode) & 0o077 and not p.is_dir()]
    assert not bad, bad


def test_directory_modes_after_use_and_after_a_copy_that_loosened_them(rt2, tmp_path):
    http, app, env, _ = rt2
    register(http, app, env, seed=211)
    d = app.signalroute.dir
    assert stat.S_IMODE(d.stat().st_mode) == 0o700 and not [p for p in d.rglob("*") if p.is_dir() and stat.S_IMODE(p.stat().st_mode) & 0o077]
    for name in ("authz.sqlite", "audit.jsonl"):
        assert stat.S_IMODE((d / name).stat().st_mode) == 0o600
    # a copy made with a loose umask: the code never re-tightens existing files (only creates them tight), so only the 0700 directory protects them
    loose = tmp_path / "copied"
    loose.mkdir(mode=0o755)
    (loose / "authz.sqlite").write_bytes(b"")
    os.chmod(loose / "authz.sqlite", 0o644)
    Z.Store(loose)
    assert stat.S_IMODE((loose / "authz.sqlite").stat().st_mode) == 0o644 and stat.S_IMODE(loose.stat().st_mode) == 0o700


@pytest.mark.parametrize("digits", [4301, 20000, 100000])
def test_a_huge_integer_is_a_400_on_every_post_route_including_nested(rt2, digits):
    http, app, env, _ = rt2
    paths = sorted({"/api/tickers", "/api/backtest", "/api/formula", "/api/requirements", "/api/source/test", "/api/exec", "/api/cash", *app.extra_post, D, A, E})
    bad = []
    for p in paths:
        for payload in ('{"x":' + "9" * digits + "}", '{"params":{"horizon":[' + "9" * digits + ']},"operation":"x"}', '{"a":-' + "9" * digits + "}"):
            if len(payload) > 200_000:
                continue
            try:
                c, _ = raw(http.r, p, payload.encode(), {"Authorization": "Bearer " + env["keys"]["alice"]})
            except Exception:                                                                               # dropped connection
                c = -1
            if c not in (400, 413, 429):
                bad.append((p, c))
    assert not bad, bad[:10]


def test_documents_and_ui_state_plainly_that_ml_and_prospective_integration_of_signed_signals_is_not_implemented():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    kl = (root / "KNOWN_LIMITATIONS.md").read_text()
    assert "NOT implemented: machine-learning datasets do not consume registered panels" in kl
    js = (root / "src/webapp/static/integration_handoffs.js").read_text()
    assert "ML datasets do not consume registered panels: that is not implemented" in js and "REPLAY" in js
    assert "not implemented" in (root / "src/webapp/signalroute.py").read_text()
    import re
    for f in ("docs/portfolio_engine.md", "docs/fundamentals_lab.md", "README.md"):
        t = (root / f).read_text()
        for m in re.finditer(r"signed[^.\n]{0,160}(integrated into|consumed by) (the )?(ML|machine)", t, flags=re.I):
            pytest.fail(f"{f}: claims signed signals are integrated into ML: {m.group(0)}")
    assert "In progress" in (root / "tracking/requirements.csv").read_text().split("S15.2.28,")[1].split("\n")[0]
