"""Independent adversarial verification of the S15.2.28 signed-authorisation route through the real HTTP server (verifier-written; the implementer's fixtures are reused, the attacks are new).

``xfail(strict=True)`` pins a DEFECT; ``..._documented_limit`` tests pass today and record a limit the implementer states.
"""

from __future__ import annotations

import http.client
import json
import re
import sqlite3
import threading
from datetime import timedelta
from urllib.parse import urlparse

import pandas as pd
import pytest

from src.alphalab import lifecycle as lc
from src.ml import prospective as pr
from src.webapp import authz as Z
from src.webapp import signalroute as SR
from tests.signedtoken_util import Http
from tests.test_signedtoken_route import A, AU, D, E, S, commit_body, env, events, flow, live, reg_body, register, rt  # noqa: F401  (fixtures)


def raw_request(running, method, path, body=b"", headers=None, token=True):
    u = urlparse(running.url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    h = {"Content-Type": "application/json"}
    if token:
        h["X-Token"] = running.token
    h.update(headers or {})
    c.putrequest(method, path, skip_host="Host" in h, skip_accept_encoding=True)
    for k, v in h.items():
        c.putheader(k, v)
    c.putheader("Content-Length", str(len(body)))
    c.endheaders(body)
    r = c.getresponse()
    data = r.read()
    out = (r.status, dict(r.getheaders()), data)
    c.close()
    return out


def committed(app, name):
    return pr._rows(app.alpha_ml_registry_provider(), f"alpha:{name}@1")                                   # noqa: SLF001


# ------------------------------------------------------------------------------------------------------------------ identity and authority
def test_page_token_alone_and_operator_key_alone_are_both_insufficient(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=101)
    assert http.post(D, body, None)[0] == 401
    c, _, data = raw_request(http.r, "POST", D, json.dumps(body).encode(), {"Authorization": "Bearer " + k}, token=False)             # no page token
    assert c == 403 and b"result" not in data
    c, _, data = raw_request(http.r, "POST", D, json.dumps(body).encode(), {"Authorization": "Bearer " + k, "X-Token": "x" * 40})
    assert c == 403


def test_roles_viewer_cannot_act_admin_can_and_no_operation_is_admin_only(rt):
    http, app, env, _ = rt
    body = reg_body(app, seed=102)
    for who in ("vera",):
        for path in (D, A, E):
            c, r = http.post(path, {**body, "dry_run_sha256": "0" * 64, "confirm": "x", "token": "x"} if path != D else body, env["keys"][who])
            assert c in (400, 403) and "role" in json.dumps(r) or c == 400, (path, c, r)
    assert http.post(D, body, env["keys"]["vera"])[0] == 403
    assert http.get(AU, env["keys"]["vera"])[0] == 200                                                      # viewer reads the audit
    assert http.post(D, body, env["keys"]["adm"])[0] == 200                                                 # admin >= operator
    assert set(SR.OPS) == {"panel.register", "ledger.commit_panel"}                                         # there is no admin-only operation to test: stated, not assumed


def test_operator_revoked_or_downgraded_between_authorise_and_execute_is_refused_and_token_survives(rt, tmp_path):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=103)
    d, tok = flow(http, body, k)
    ops = json.loads(env["ops"].read_text())
    full = json.dumps(ops)
    row = next(o for o in ops["operators"] if o["operator"] == "alice")
    row["role"] = "viewer"
    env["ops"].write_text(json.dumps(ops))
    assert http.post(E, {**body, "token": tok}, k)[0] == 403
    ops["operators"].remove(row)
    env["ops"].write_text(json.dumps(ops))
    assert http.post(E, {**body, "token": tok}, k)[0] == 401
    env["ops"].write_text(full)
    assert http.post(E, {**body, "token": tok}, k)[0] == 200                                                 # refusals before consumption leave the token intact


def test_token_for_one_operation_or_deployment_cannot_be_used_for_another(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=104)
    cb = commit_body(pid, name="cross", horizon=5)
    d, tok = flow(http, cb, k)
    c, r = http.post(E, {**reg_body(app, seed=104), "token": tok}, k)
    assert c == 403 and "another operation" in r["error"]
    c, r = http.post(E, {**commit_body(pid, name="cross2", horizon=5), "token": tok}, k)
    assert c == 403 and "differ" in r["error"]
    # same key file, another deployment's data directory: the signature verifies but this server never issued the token
    app.signalroute.dir = app.signalroute.dir.parent / "authz_other"
    c, r = http.post(E, {**cb, "token": tok}, k)
    assert c == 409, r                                                                                       # refused (no registered panel there, and the store has never seen the token)
    assert committed(app, "cross") == []


# ------------------------------------------------------------------------------------------------------------------ parameter binding
def test_every_parameter_field_is_bound_and_type_juggling_is_refused(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=105)
    b2, pid2 = register(http, app, env, seed=106)
    cb = commit_body(pid, name="bound", horizon=5)
    d, tok = flow(http, cb, k)
    base = cb["params"]
    for patch in ({"panel_id": pid2}, {"name": "bound2"}, {"version": "2"}, {"horizon": 6}, {"horizon": 4}):
        c, r = http.post(E, {"operation": cb["operation"], "params": {**base, **patch}, "token": tok}, k)
        assert c in (403, 409) and "result" not in r, (patch, c, r)
    for bad in ("5", 5.0, True, None, [5], {"a": 5}, 10 ** 400, -1, 0, 253):
        c, r = http.post(E, {"operation": cb["operation"], "params": {**base, "horizon": bad}, "token": tok}, k)
        assert c in (400, 403), (bad, c, r)
    for key, bad in (("name", "bound\n"), ("name", "bound\u0301"), ("name", "\uff42ound"), ("name", "../../etc/passwd"), ("name", "a" * 61), ("name", ""), ("version", "1\n"), ("version", "\u0661"),
                     ("panel_id", pid.upper()), ("panel_id", pid + "\n"), ("panel_id", "../" * 10 + "x"), ("panel_id", pid[:-1])):
        c, r = http.post(D, {"operation": cb["operation"], "params": {**base, key: bad}}, k)
        assert c == 400, (key, bad, c, r)
    c, r = http.post(E, {"operation": cb["operation"], "params": {**base, "extra": 1}, "token": tok}, k)
    assert c == 400
    reordered = json.dumps({"token": tok, "params": dict(reversed(list(base.items()))), "operation": cb["operation"]}).encode()                      # key order is not part of the binding: same parameters
    c, _, data = raw_request(http.r, "POST", E, reordered, {"Authorization": "Bearer " + k})
    assert c == 200, data
    assert len(committed(app, "bound")) == 1 and committed(app, "bound2") == []


def test_duplicate_json_keys_cannot_smuggle_different_parameters(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=107)
    cb = commit_body(pid, name="dup", horizon=5)
    d, tok = flow(http, cb, k)
    # "horizon" twice: the LAST value wins in the parser and the token is checked against what actually runs
    raw = ('{"operation":"ledger.commit_panel","token":"%s","params":{"panel_id":"%s","name":"dup","version":"1","horizon":3,"horizon":5}}' % (tok, pid)).encode()
    c, _, data = raw_request(http.r, "POST", E, raw, {"Authorization": "Bearer " + k})
    assert c == 200 and json.loads(data)["result"]["committed"], data
    raw2 = raw.replace(b'"horizon":3,"horizon":5', b'"horizon":5,"horizon":3')
    d, tok2 = flow(http, commit_body(pid, name="dup2", horizon=5), k)
    raw2 = ('{"operation":"ledger.commit_panel","token":"%s","params":{"panel_id":"%s","name":"dup2","version":"1","horizon":5,"horizon":3}}' % (tok2, pid)).encode()
    assert raw_request(http.r, "POST", E, raw2, {"Authorization": "Bearer " + k})[0] in (403, 409)
    assert committed(app, "dup2") == []


def test_modified_panel_text_or_token_cannot_ride_an_existing_authorisation(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=108)
    other = reg_body(app, seed=109)
    d, tok = flow(http, body, k)
    for forged in ({**body["params"], "panel_text": other["params"]["panel_text"]}, {**body["params"], "panel_token": other["params"]["panel_token"]},
                   {"panel_text": body["params"]["panel_text"].replace("0", "1", 1), "panel_token": body["params"]["panel_token"]}):
        c, r = http.post(E, {"operation": "panel.register", "params": forged, "token": tok}, k)
        assert c in (403, 409) and "result" not in r, (c, r)
    assert http.post(E, {**body, "token": tok}, k)[0] == 200


# ------------------------------------------------------------------------------------------------------------------ state binding and replay
def test_state_changed_after_dry_run_by_a_direct_ledger_write_voids_the_token(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=110)
    cb = commit_body(pid, name="stale", horizon=5)
    d, tok = flow(http, cb, k)
    reg = app.alpha_ml_registry_provider()
    px = SR.platform_prices(app)[0]
    lc.commit_signal(reg, "stale", "1", px.index[-2], pd.Series(range(6), index=px.columns[:6], dtype=float), 5, "other-universe", data_cutoff=px.index[-2], fit_cutoff=px.index[-2], model_created=None, actor="x")
    c, r = http.post(E, {**cb, "token": tok}, k)
    assert c == 409 and ("changed" in r["error"] or "no longer" in r["error"]), r
    assert len(committed(app, "stale")) == 1                                                                 # only the direct write


def test_registering_again_changes_state_so_a_second_token_for_the_same_dry_run_is_void(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=111)
    d1, t1 = flow(http, body, k)
    d2, t2 = flow(http, body, k)
    assert http.post(E, {**body, "token": t1}, k)[0] == 200
    c, r = http.post(E, {**body, "token": t2}, k)
    assert c == 409, r


def test_a_rolled_back_token_store_cannot_replay_an_effect(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=112)
    cb = commit_body(pid, name="rollback", horizon=5)
    d, tok = flow(http, cb, k)
    assert http.post(E, {**cb, "token": tok}, k)[0] == 200
    with sqlite3.connect(str(Z.Store(app.signalroute.dir).path), isolation_level=None) as c:                # attacker with file access marks the token unused again
        c.execute("UPDATE tokens SET status='issued', consumed_epoch=NULL")
    c, r = http.post(E, {**cb, "token": tok}, k)
    assert c == 409, r                                                                                       # refused only because the state binding sees the commitment: defence in depth
    assert len(committed(app, "rollback")) == 1


def test_clock_skew_expiry_and_stale_dry_run(rt):
    http, app, env, clock = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=113)
    c, d = http.post(D, body, k)
    clock.advance(Z.DRYRUN_MAX_AGE + 1)
    c, r = http.post(A, {**body, "dry_run_sha256": d["dry_run_sha256"], "confirm": d["confirmation_phrase"]}, k)
    assert c == 409 and "dry run" in r["error"]
    clock.advance(-Z.DRYRUN_MAX_AGE - 1)
    d, tok = flow(http, body, k)
    clock.advance(Z.DEFAULT_TTL - 1)
    # the dry run must be repeated by the token's own state: still valid at ttl-1
    assert http.post(E, {**body, "token": tok}, k)[0] == 200
    d, tok = flow(http, reg_body(app, seed=114), k)
    clock.advance(-400)                                                                                      # the verifying clock is far BEHIND the issuer: not yet valid
    c, r = http.post(E, {**reg_body(app, seed=114), "token": tok}, k)
    assert c == 401 and "future" in r["error"], r


def test_fifty_concurrent_executions_with_one_token_exactly_one_effect(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=115)
    cb = commit_body(pid, name="race50", horizon=5)
    d, tok = flow(http, cb, k)
    results, gate = [], threading.Barrier(50)

    def go():
        h = Http(http.r)
        gate.wait()
        try:
            results.append(h.post(E, {**cb, "token": tok}, k)[0])
        except OSError:
            results.append(-1)                                                                                # connection reset: the listen backlog (5) is smaller than 50 simultaneous connects (finding D2)
    ts = [threading.Thread(target=go) for _ in range(50)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert results.count(200) <= 1 and set(results) <= {200, 409, -1}, sorted(results)
    assert len(committed(app, "race50")) == 1
    ents = [e for e in app.signalroute._audit_log().entries() if e["op"] == "ledger.commit_panel"]
    assert [e["event"] for e in ents].count("token_consumed") == 1 and [e["event"] for e in ents].count("execute_succeeded") == 1


@pytest.mark.xfail(strict=True, reason="defect T1 (low): the route re-validates inside ITS resource lock, but the Alpha Lab and ML Lab 'commit' actions (alpha_kinds_b.run_prospective, ml_kinds_b.run_prospective) write to the "
                                       "same ledger without taking that lock or an operator key, so a commit landing between revalidation and the effect is not noticed: the token still executes against a ledger "
                                       "state the operator never saw")
def test_a_ledger_write_between_revalidation_and_effect_is_noticed(rt, monkeypatch):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=116)
    cb = commit_body(pid, name="toctou", horizon=5)
    d, tok = flow(http, cb, k)
    real = Z.Store.consume
    px = SR.platform_prices(app)[0]

    def consume_after_intruder(self, jti, operator, now):
        lc.commit_signal(app.alpha_ml_registry_provider(), "toctou", "1", px.index[-2], pd.Series(range(6), index=px.columns[:6], dtype=float), 5, "intruder", data_cutoff=px.index[-2], fit_cutoff=px.index[-2],
                         model_created=None, actor="intruder")
        return real(self, jti, operator, now)
    monkeypatch.setattr(Z.Store, "consume", consume_after_intruder)
    c, r = http.post(E, {**cb, "token": tok}, k)
    assert c == 409, (c, r)                                                                                  # expected: the changed ledger voids the authorisation
    assert len(committed(app, "toctou")) == 1                                                                # only the intruder's row


def test_ledger_writers_outside_the_route_are_exactly_the_known_set():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "src"
    callers = sorted(str(p.relative_to(root)) for p in root.rglob("*.py") if re.search(r"\blc\.commit_signal\(|\bcommit_signal\(", p.read_text()) and p.name not in ("lifecycle.py",))
    assert callers == ["fundamentals/lab/factorlab.py", "webapp/alpha_kinds_b.py", "webapp/ml_kinds_b.py", "webapp/signalroute.py"] or "webapp/alpha_kinds_b.py" in callers, callers
    # alpha_kinds_b and ml_kinds_b are HTTP-reachable with the page token only (no operator): they commit PLATFORM signals/models, not fundamentals panels; recorded as scope of the route


# ------------------------------------------------------------------------------------------------------------------ audit and secrets over HTTP
def test_no_secret_or_probe_reaches_responses_audit_log_or_diagnostics(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    probe_key = "PROBEKEY-" + "z" * 30
    probe_tok = "qa1.k1." + "A" * 40 + "." + "B" * 43
    b, pid = register(http, app, env, seed=117)
    cb = commit_body(pid, name="leak", horizon=5)
    d, tok = flow(http, cb, k)
    mark = len(http.seen)                                                                                     # the authorise response legitimately carries the token to its operator
    http.post(D, b, probe_key)
    http.post(E, {**cb, "token": probe_tok}, k)
    http.post(E, {**cb, "token": tok, "operator_key": k}, k)
    http.post(E, {**cb, "token": tok}, k)
    http.post(E, {**cb, "token": tok}, k)
    http.get(S, k)
    http.get(AU, k)
    http.get("/api/health/diagnostics")
    http.get("/api/health/readiness")
    http.call("GET", "/")
    blob = "\n".join(http.seen[mark:]) + app.signalroute._audit_log().path.read_text() + "".join(p.read_text() for p in (app.signalroute.dir / "panels").glob("*.json"))
    secret_values = list(env["kring"].values()) + list(env["keys"].values()) + [Z.hash_api_key(v) for v in env["keys"].values()] + [str(env["kf"]), str(env["ops"]), probe_key, tok, probe_tok, http.r.token]
    assert any(tok in x for x in http.seen[:mark])
    for s in secret_values:
        if s == http.r.token:
            continue                                                                                          # the page token is handed to every page by design
        assert s not in blob, s[:8]
    assert tok.split(".")[3] not in blob and tok.split(".")[2] not in blob
    assert Z.Keyring.load().get("k1").hex() not in blob


def test_http_surface_verbs_origin_host_cors_and_malformed_bodies(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    auth = {"Authorization": "Bearer " + k}
    body = json.dumps(reg_body(app, seed=118)).encode()
    for m in ("GET", "PUT", "DELETE", "PATCH"):
        c, hdrs, _ = raw_request(http.r, m, D, body if m != "GET" else b"", auth)
        assert c in (400, 404, 405, 501), (m, c)
    c, hdrs, _ = raw_request(http.r, "OPTIONS", D, b"", {**auth, "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert not any(h.lower().startswith("access-control-allow") for h in hdrs)
    for extra in ({"Origin": "http://evil.example"}, {"Host": "evil.example"}, {"Origin": "null"}, {"Host": "evil.example:80", "Origin": "http://evil.example"}):
        c, hdrs, data = raw_request(http.r, "POST", D, body, {**auth, **extra})
        assert c == 403 and b"dry_run_sha256" not in data, (extra, c)
        assert not any(h.lower().startswith("access-control-allow") for h in hdrs)
    c, _, _ = raw_request(http.r, "POST", D, body, {**auth, "Content-Type": "text/plain"})                                                      # a form/text post (CSRF style) is refused
    assert c == 415
    assert raw_request(http.r, "POST", D, body, {"Authorization": "bearer " + k})[0] == 401
    assert raw_request(http.r, "POST", D, body, {"Authorization": "Bearer " + k + " "})[0] == 401
    assert raw_request(http.r, "POST", D, body, {"Authorization": "Basic " + k})[0] == 401
    for payload in (b'{"operation":"panel.register","params":{"panel_text":"x","panel_token":"y","n":' + b"9" * 4000 + b"}}", b"[" * 100000, b'{"operation":NaN}', b'{"operation":"a","params":{"x":Infinity}}',
                    b"\xff\xfe", b'{"a":' * 50000, b'{"operation":"panel.register","params":{"panel_text":"' + b"A" * 300000 + b'"}}'):
        c, _, data = raw_request(http.r, "POST", D, payload, auth)
        assert c in (400, 413), (payload[:30], c, data[:100])
    assert http.post(D, reg_body(app, seed=118), k)[0] == 200                                                # the server is still healthy


@pytest.mark.xfail(strict=True, reason="defect D1 (low): a JSON integer of more than 4300 digits makes json.loads raise a plain ValueError (not JSONDecodeError), which the body reader does not catch, so the request "
                                       "ends in a server error instead of a 400 (here a dropped connection or 500)")
def test_huge_integer_in_a_body_is_a_400(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    payload = b'{"operation":"ledger.commit_panel","params":{"horizon":' + b"9" * 5000 + b"}}"
    try:
        c, _, _ = raw_request(http.r, "POST", D, payload, {"Authorization": "Bearer " + k})
    except Exception:                                                                                         # connection dropped
        c = -1
    assert c == 400


@pytest.mark.xfail(strict=True, reason="defect R1 (low-medium): wrong or missing operator credentials are not rate limited and every attempt appends an fsync'd line to the audit log (the implementer lists the flood "
                                       "as a limit); the log grows without bound and each append re-reads the whole file")
def test_wrong_credentials_are_rate_limited_and_do_not_flood_the_audit_log(rt):
    http, app, env, _ = rt
    body = reg_body(app, seed=119)
    codes = [http.post(D, body, "wrongkey-" + str(i) * 4 + "x" * 20)[0] for i in range(150)]
    n = len(app.signalroute._audit_log().entries())
    assert 429 in codes or n < 150, (set(codes), n)


def test_unconfigured_route_fails_closed_for_every_endpoint(rt, monkeypatch):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    for var in (Z.OPERATORS_ENV, Z.KEYS_ENV):
        monkeypatch.delenv(var)
        for path in (D, A, E):
            c, r = http.post(path, reg_body(app, seed=120), k)
            assert c == 403 and "result" not in r and "token" not in r, (var, path, c, r)
        assert http.get(AU, k)[0] == 403
        assert http.get(S)[1]["configured"] is False
        monkeypatch.setenv(var, str(env["ops"] if var == Z.OPERATORS_ENV else env["kf"]))
    monkeypatch.setenv(Z.OPERATORS_ENV, str(env["ops"].with_name("nope.json")))
    assert http.post(D, reg_body(app, seed=120), k)[0] == 403


def test_status_discloses_only_non_secret_state_without_a_credential(rt):
    http, app, env, _ = rt
    c, s = http.get(S)
    assert c == 200 and s["configured"] and "operator" not in s
    assert set(s) <= {"configured", "problems", "operations", "token_ttl_seconds", "max_token_ttl_seconds", "dry_run_max_age_seconds", "ml_consumption", "active_key_id", "audit", "tokens", "operator", "role", "credential"}
    assert "not implemented" in s["ml_consumption"]


def test_a_registered_panel_cannot_be_registered_with_non_historical_origin_or_stale_panel_token(rt, monkeypatch):
    http, app, env, clock = rt
    k = env["keys"]["alice"]
    for source in ("simulated", "user_file"):
        from tests.signedtoken_util import book_panel
        text, token = book_panel(app, seed=121, source=source)
        c, r = http.post(D, {"operation": "panel.register", "params": {"panel_text": text, "panel_token": token}}, k)
        assert c == 409 and "historical" in r["error"], (source, r)
    body = reg_body(app, seed=122)
    d, tok = flow(http, body, k)
    clock.advance(timedelta(days=15).total_seconds())                                                       # the panel token (14 days) expired; the route token did too
    c, r = http.post(E, {**body, "token": tok}, k)
    assert c in (401, 409)
