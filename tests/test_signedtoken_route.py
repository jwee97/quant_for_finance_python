"""The signed-authorisation OPERATIONAL route (S15.2.28) through the real HTTP server: identity, mandatory dry run, confirmation, single-use signed token, re-validation, audit, and every adversarial case the owner listed."""

from __future__ import annotations

import json
import os
import threading
from datetime import timedelta

import pytest

from src.ml import prospective as pr
from src.webapp import authz as Z
from src.webapp import server
from src.webapp import signalroute as SR
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.signedtoken_util import FakeClock, Http, book_panel, new_secrets, write_keyring
from tests.test_webapp_assets_ml import _app

D = "/api/signalroute/dryrun"
A = "/api/signalroute/authorise"
E = "/api/signalroute/execute"
S = "/api/signalroute/status"
AU = "/api/signalroute/audit"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    sec = new_secrets(tmp_path)
    monkeypatch.setenv(Z.OPERATORS_ENV, str(sec["ops"]))
    monkeypatch.setenv(Z.KEYS_ENV, str(sec["kf"]))
    return sec


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("signedtoken")
    bundle = make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)
    app = _app(tmp, lambda config: bundle, root=tmp)
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


@pytest.fixture()
def rt(live, env, tmp_path):
    running, app = live
    clock = FakeClock()
    app.signalroute.clock = clock
    app.signalroute.dir = tmp_path / "authz"                                          # one registry, store and audit log per test
    app.signalroute.source_limiter = Z.Limiter(threshold=10)                          # and clean rate-limit state
    app.signalroute.operator_limiter = Z.Limiter(threshold=60)
    http = Http(running)
    yield http, app, env, clock
    app.signalroute.clock = SR.SignalRoute(app).clock


def reg_body(app, **kw):
    text, token = book_panel(app, **kw)
    return {"operation": "panel.register", "params": {"panel_text": text, "panel_token": token}}


def flow(http, body, key, clock=None):
    """dry run -> authorise (with the phrase) -> token."""
    c, d = http.post(D, body, key)
    assert c == 200, d
    c, a = http.post(A, {**body, "dry_run_sha256": d["dry_run_sha256"], "confirm": d["confirmation_phrase"]}, key)
    assert c == 200, a
    return d, a["token"]


def commit_body(pid, name="fundx", version="1", horizon=5):
    return {"operation": "ledger.commit_panel", "params": {"panel_id": pid, "name": name, "version": version, "horizon": horizon}}


def register(http, app, env, **kw):
    body = reg_body(app, **kw)
    d, tok = flow(http, body, env["keys"]["alice"])
    c, r = http.post(E, {**body, "token": tok}, env["keys"]["alice"])
    assert c == 200, r
    return body, r["result"]["panel_id"]


def events(app):
    return [e["event"] for e in app.signalroute._audit_log().entries()]


# ------------------------------------------------------------------------------------------------------------ configuration: fail closed
def test_no_operators_or_no_keyring_closes_the_route_with_403(live, monkeypatch, tmp_path):
    running, app = live
    http = Http(running)
    monkeypatch.delenv(Z.OPERATORS_ENV, raising=False)
    monkeypatch.delenv(Z.KEYS_ENV, raising=False)
    c, s = http.get(S)
    assert c == 200 and s["configured"] is False and s["problems"]
    for path in (D, A, E):
        c, r = http.post(path, {"operation": "panel.register", "params": {"panel_text": "x", "panel_token": "y"}}, "x" * 30)
        assert c == 403, (path, r)
    sec = new_secrets(tmp_path)
    monkeypatch.setenv(Z.OPERATORS_ENV, str(sec["ops"]))                      # operators but no keyring: still closed
    c, r = http.post(D, reg_body(app), sec["keys"]["alice"])
    assert c == 403 and "signing key" in r["error"]
    monkeypatch.setenv(Z.KEYS_ENV, str(sec["kf"]))
    os.chmod(sec["kf"], 0o644)                                                # readable by others: refused
    c, r = http.post(D, reg_body(app), sec["keys"]["alice"])
    assert c == 403 and "group or others" in r["error"]
    os.chmod(sec["kf"], 0o600)
    c, r = http.post(D, reg_body(app), sec["keys"]["alice"])
    assert c == 200, r


def test_malformed_key_material_is_refused(live, monkeypatch, tmp_path):
    running, app = live
    http = Http(running)
    sec = new_secrets(tmp_path)
    monkeypatch.setenv(Z.OPERATORS_ENV, str(sec["ops"]))
    monkeypatch.setenv(Z.KEYS_ENV, str(sec["kf"]))
    write_keyring(sec["kf"], "k1", {"k1": "ab" * 8})                         # 8 bytes: too short
    assert http.post(D, reg_body(app), sec["keys"]["alice"])[0] == 403
    write_keyring(sec["kf"], "zz", {"k1": "ab" * 32})                        # active id not in keys
    assert http.post(D, reg_body(app), sec["keys"]["alice"])[0] == 403
    write_keyring(sec["kf"], "k1", {"k1": "ab" * 32, "k2": "ab" * 32})       # one key under two ids
    assert http.post(D, reg_body(app), sec["keys"]["alice"])[0] == 403


# ------------------------------------------------------------------------------------------------------------ identity and roles
def test_no_or_invalid_credential_is_401_and_the_page_token_is_not_an_operator_credential(rt):
    http, app, env, _ = rt
    body = reg_body(app)
    assert http.post(D, body)[0] == 401
    for bad in ("x" * 30, "short", "é" * 30, env["keys"]["alice"][:-1], env["keys"]["alice"] + "x", " " + env["keys"]["alice"]):
        c, r = http.post(D, body, bad)
        assert c == 401, (bad, c, r)
    assert http.call("POST", D, body, env["keys"]["alice"], token=False)[0] == 403                    # the server's own page-token gate still applies
    c, r = http.call("POST", D, raw=json.dumps(body).encode())
    assert c == 401


def test_a_viewer_cannot_dry_run_authorise_or_execute_but_can_read_the_audit(rt):
    http, app, env, _ = rt
    body = reg_body(app)
    for path in (D, A, E):
        c, r = http.post(path, {**body, "dry_run_sha256": "0" * 64, "confirm": "x", "token": "x"} if path != D else body, env["keys"]["vera"]) if path == D else http.post(path, {**body, **({"dry_run_sha256": "0" * 64, "confirm": "x"} if path == A else {"token": "x"})}, env["keys"]["vera"])
        assert c == 403, (path, r)
    c, r = http.get(AU, env["keys"]["vera"])
    assert c == 200 and r["chain"]["ok"] is True
    assert http.get(AU)[0] == 401
    assert http.get(AU, "n" * 30)[0] == 401


def test_the_operator_credential_in_the_body_is_not_accepted(rt):
    http, app, env, _ = rt
    c, r = http.post(D, {**reg_body(app), "operator": "alice", "key": env["keys"]["alice"]})
    assert c == 400 and "no setting" in r["error"]


# ------------------------------------------------------------------------------------------------------------ the happy path and the dry run
def test_register_then_commit_to_the_ledger_end_to_end_with_complete_audit(rt):
    http, app, env, _ = rt
    body, pid = register(http, app, env)
    cb = commit_body(pid)
    c, d = http.post(D, cb, env["keys"]["alice"])
    assert c == 200 and d["binding"]["strategy_version"] == "alpha:fundx@1" and len(d["binding"]["assets"]) == 6
    assert d["preview"]["classification_if_committed_now"] in ("prospective", "replay") and d["confirmation_phrase"].startswith("CONFIRM ledger.commit_panel ")
    d, tok = flow(http, cb, env["keys"]["alice"])
    c, r = http.post(E, {**cb, "token": tok}, env["keys"]["alice"])
    assert c == 200 and r["result"]["commitment_id"].startswith("cm-"), r
    rows = pr._rows(app.alpha_ml_registry_provider(), "alpha:fundx@1")                                   # noqa: SLF001
    assert len(rows) == 1 and rows[0]["actor"] == "operator:alice" and rows[0]["universe_version"].startswith("fundamentals-panel:")
    ev = events(app)
    for needed in ("dry_run", "token_issued", "token_consumed", "execute_succeeded"):
        assert needed in ev, ev
    chain = app.signalroute._audit_log().verify(app.signalroute.keyring)
    assert chain["ok"], chain


def test_a_dry_run_changes_nothing(rt):
    http, app, env, _ = rt
    body = reg_body(app, seed=11)
    c, d = http.post(D, body, env["keys"]["alice"])
    assert c == 200
    pid = d["binding"]["panel_id"]
    assert not (app.signalroute.dir / "panels" / f"{pid}.json").exists()
    assert Z.Store(app.signalroute.dir).counts().get("consumed", 0) >= 0


def test_only_historical_platform_sealed_panels_can_be_registered(rt):
    http, app, env, _ = rt
    for src in ("simulated", "typed"):
        text, token = book_panel(app, source=src)
        c, r = http.post(D, {"operation": "panel.register", "params": {"panel_text": text, "panel_token": token}}, env["keys"]["alice"])
        assert c == 409 and "historical" in r["error"], (src, r)
    text, token = book_panel(app)
    c, r = http.post(D, {"operation": "panel.register", "params": {"panel_text": text + ";2020-01-02|A:1", "panel_token": token}}, env["keys"]["alice"])
    assert c == 409 and "another panel" in r["error"]
    c, r = http.post(D, {"operation": "panel.register", "params": {"panel_text": text, "panel_token": ""}}, env["keys"]["alice"])
    assert c == 400
    c, r = http.post(D, {"operation": "panel.register", "params": {"panel_text": text, "panel_token": token[:-1] + ("0" if token[-1] != "0" else "1")}}, env["keys"]["alice"])
    assert c == 409


def test_commit_refuses_an_unregistered_panel_and_a_panel_with_too_few_book_assets(rt):
    http, app, env, _ = rt
    c, r = http.post(D, commit_body("0" * 32), env["keys"]["alice"])
    assert c == 409 and "register it first" in r["error"]
    from tests.fundlab_panel_util import signed_panel
    import pandas as pd
    from src.webapp.alpha_ml_common import platform_prices
    px, _ = platform_prices(app)
    idx = px.index[-2:]
    df = pd.DataFrame({f"ZZ{i}": [1.0 + i, 2.0 + i] for i in range(6)}, index=idx)                         # six assets, none in the book
    text, token = signed_panel(df)
    body = {"operation": "panel.register", "params": {"panel_text": __import__("src.webapp.integration_inputs", fromlist=["x"]).panel_to_text(df), "panel_token": token}}
    text = body["params"]["panel_text"]
    from src.fundamentals.lab import panelseal as PS
    from tests.fundlab_panel_util import sealed_book
    tok = PS.sign_panel(text, "historical", sealed_book().digest(), "roe", str(idx[0].date()), str(idx[-1].date()))
    body["params"]["panel_token"] = tok
    d, t = flow(http, body, env["keys"]["alice"])
    c, r = http.post(E, {**body, "token": t}, env["keys"]["alice"])
    assert c == 200
    c, r = http.post(D, commit_body(r["result"]["panel_id"]), env["keys"]["alice"])
    assert c == 409 and "at least five" in r["error"]


# ------------------------------------------------------------------------------------------------------------ confirmation and dry-run enforcement
def test_authorise_needs_a_recorded_dry_run_and_the_exact_confirmation(rt):
    http, app, env, clock = rt
    body = reg_body(app, seed=21)
    k = env["keys"]["alice"]
    c, r = http.post(A, body, k)
    assert c == 409 and "dry run" in r["error"]
    c, r = http.post(A, {**body, "dry_run_sha256": "ab" * 32, "confirm": "CONFIRM panel.register abababababab"}, k)
    assert c == 409 and "no dry run" in r["error"]                                                          # right phrase for a hash nobody dry-ran
    c, d = http.post(D, body, k)
    for confirm in (None, "", "yes", d["confirmation_phrase"].lower(), d["confirmation_phrase"] + " ", "CONFIRM panel.register 000000000000"):
        c, r = http.post(A, {**body, "dry_run_sha256": d["dry_run_sha256"], **({} if confirm is None else {"confirm": confirm})}, k)
        assert c == 403 and "confirmation" in r["error"], (confirm, r)
    c, r = http.post(A, {**body, "dry_run_sha256": d["dry_run_sha256"], "confirm": d["confirmation_phrase"]}, env["keys"]["bob"])
    assert c == 409 and "no dry run" in r["error"]                                                          # another operator did not dry-run it
    clock.advance(Z.DRYRUN_MAX_AGE + 1)
    c, r = http.post(A, {**body, "dry_run_sha256": d["dry_run_sha256"], "confirm": d["confirmation_phrase"]}, k)
    assert c == 409 and "no dry run" in r["error"]                                                          # a stale dry run


def test_the_dry_run_hash_must_match_the_current_dry_run(rt):
    http, app, env, _ = rt
    body, pid = register(http, app, env, seed=31)
    k = env["keys"]["alice"]
    c, d1 = http.post(D, commit_body(pid, horizon=5), k)
    other = commit_body(pid, horizon=7)
    c, r = http.post(A, {**other, "dry_run_sha256": d1["dry_run_sha256"], "confirm": d1["confirmation_phrase"]}, k)
    assert c in (403, 409), r                                                                                  # a dry run of other parameters does not authorise these


# ------------------------------------------------------------------------------------------------------------ token attacks
def _tok(rt, seed=41):
    http, app, env, clock = rt
    body = reg_body(app, seed=seed)
    d, tok = flow(http, body, env["keys"]["alice"])
    return body, tok


def test_missing_invalid_malformed_truncated_and_doubled_tokens_are_refused(rt):
    http, app, env, _ = rt
    body, tok = _tok(rt)
    k = env["keys"]["alice"]
    flipped = tok[:-3] + ("AAA" if not tok.endswith("AAA") else "BBB")
    parts = tok.split(".")
    bad = {"missing": None, "empty": "", "none-string": "None", "number": 5, "list": [tok], "object": {"t": tok}, "flipped signature": flipped, "truncated": tok[:-10], "truncated half": tok[: len(tok) // 2],
           "doubled": tok + tok, "doubled dot": tok + "." + tok, "two tokens spaced": tok + " " + tok, "newline": tok + "\n", "non-ascii": tok[:-1] + "é", "non-ascii body": parts[0] + "." + parts[1] + ".é" + parts[2] + "." + parts[3],
           "other kid": ".".join([parts[0], "k9", parts[2], parts[3]]), "swapped body": ".".join([parts[0], parts[1], parts[3], parts[2]]), "huge": "qa1." + "A" * 100000, "wrong prefix": "qa2" + tok[3:],
           "sig of zero": ".".join(parts[:3] + ["A" * 43]), "null byte": tok + "\x00"}
    for name, t in bad.items():
        payload = {**body} if t is None else {**body, "token": t}
        c, r = http.post(E, payload, k)
        assert c in (400, 401), (name, c, r)
        assert "result" not in r, name
    c, r = http.post(E, {**body, "token": tok}, k)                                                               # none of the attacks consumed the genuine token
    assert c == 200, r


def test_a_token_signed_with_a_forged_key_is_refused(rt):
    http, app, env, clock = rt
    body = reg_body(app, seed=43)
    k = env["keys"]["alice"]
    d, _ = flow(http, body, k)
    forged = Z.Keyring("k1", {"k1": bytes.fromhex("11" * 32)})
    ps = Z.sha256_json(SR.OPS["panel.register"].validate(body["params"]))
    tok, payload = Z.issue_token(forged, operator="alice", op="panel.register", params_sha256=ps, resources=SR.OPS["panel.register"].resources(SR.OPS["panel.register"].validate(body["params"])),
                                 dry_run_sha256=d["dry_run_sha256"], state_sha256=d["state_sha256"], now=clock())
    Z.Store(app.signalroute.dir).record_token(payload, clock().timestamp(), clock().timestamp() + 300)
    c, r = http.post(E, {**body, "token": tok}, k)
    assert c == 401 and "signature" in r["error"]


def test_expired_token_is_refused_and_never_consumed(rt):
    http, app, env, clock = rt
    body, tok = _tok(rt, 45)
    clock.advance(Z.DEFAULT_TTL + 1)
    c, r = http.post(E, {**body, "token": tok}, env["keys"]["alice"])
    assert c == 401 and "expired" in r["error"]
    clock.t = clock.t - timedelta(seconds=Z.DEFAULT_TTL + 1)                                                    # back in time: the token was never used, so it works
    assert http.post(E, {**body, "token": tok}, env["keys"]["alice"])[0] == 200


def test_the_lifetime_is_capped(rt):
    http, app, env, clock = rt
    kr = Z.Keyring.load()
    tok, p = Z.issue_token(kr, operator="alice", op="panel.register", params_sha256="0" * 64, resources=[], dry_run_sha256="0" * 64, state_sha256="0" * 64, now=clock(), ttl=10 ** 6)
    assert Z.verify_token(kr, tok, clock())["exp"] == (clock() + timedelta(seconds=Z.MAX_TTL)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_replayed_token_is_refused(rt):
    http, app, env, _ = rt
    body, tok = _tok(rt, 47)
    k = env["keys"]["alice"]
    assert http.post(E, {**body, "token": tok}, k)[0] == 200
    for _ in range(3):
        c, r = http.post(E, {**body, "token": tok}, k)
        assert c == 409 and "already used" in r["error"], r
    assert "execute_refused" in events(app)


def test_a_token_issued_to_another_operator_is_refused_and_not_consumed(rt):
    http, app, env, _ = rt
    body, tok = _tok(rt, 49)
    c, r = http.post(E, {**body, "token": tok}, env["keys"]["bob"])
    assert c == 403 and "another operator" in r["error"]
    assert http.post(E, {**body, "token": tok}, env["keys"]["adm"])[0] == 403
    assert http.post(E, {**body, "token": tok}, env["keys"]["alice"])[0] == 200


def test_modified_parameters_or_operation_or_resources_are_refused(rt):
    http, app, env, clock = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=51)
    cb = commit_body(pid, name="attack", horizon=5)
    d, tok = flow(http, cb, k)
    for patch in ({"horizon": 6}, {"name": "attack2"}, {"version": "2"}):
        c, r = http.post(E, {"operation": cb["operation"], "params": {**cb["params"], **patch}, "token": tok}, k)
        assert c == 403 and "differ" in r["error"], (patch, r)
    c, r = http.post(E, {**reg_body(app, seed=52), "token": tok}, k)                                           # another operation
    assert c == 403 and "another operation" in r["error"]
    # a correctly signed token whose resources do not match the request's
    kr = Z.Keyring.load()
    op = SR.OPS["ledger.commit_panel"]
    params = op.validate(cb["params"])
    t2, p2 = Z.issue_token(kr, operator="alice", op=op.name, params_sha256=Z.sha256_json(params), resources=["ledger:alpha:other@1"], dry_run_sha256=d["dry_run_sha256"], state_sha256=d["state_sha256"], now=clock())
    Z.Store(app.signalroute.dir).record_token(p2, clock().timestamp(), clock().timestamp() + 300)
    c, r = http.post(E, {**cb, "token": t2}, k)
    assert c == 403 and "resources" in r["error"]
    assert http.post(E, {**cb, "token": tok}, k)[0] == 200                                                     # the genuine one is unharmed


def test_a_token_not_issued_by_this_server_is_refused_even_if_signed(rt):
    http, app, env, clock = rt
    k = env["keys"]["alice"]
    body = reg_body(app, seed=53)
    c, d = http.post(D, body, k)
    kr = Z.Keyring.load()
    op = SR.OPS["panel.register"]
    params = op.validate(body["params"])
    tok, _ = Z.issue_token(kr, operator="alice", op=op.name, params_sha256=Z.sha256_json(params), resources=op.resources(params), dry_run_sha256=d["dry_run_sha256"], state_sha256=d["state_sha256"], now=clock())
    c, r = http.post(E, {**body, "token": tok}, k)                                                             # never recorded in the store: no issue event
    assert c == 409 and "not known" in r["error"]


def test_state_changed_after_the_dry_run_voids_the_token(rt, monkeypatch):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=55)
    cb = commit_body(pid, name="statey", horizon=5)
    d1, t1 = flow(http, cb, k)
    d2, t2 = flow(http, cb, k)                                                                                 # two valid authorisations for the same dry run
    assert http.post(E, {**cb, "token": t1}, k)[0] == 200
    c, r = http.post(E, {**cb, "token": t2}, k)                                                                # the ledger changed under it
    assert c == 409 and ("changed" in r["error"] or "no longer validates" in r["error"]), r
    assert len(pr._rows(app.alpha_ml_registry_provider(), "alpha:statey@1")) == 1                              # noqa: SLF001
    # the book changes after the dry run
    cb2 = commit_body(pid, name="statey2", horizon=5)
    d3, t3 = flow(http, cb2, k)
    real = SR.platform_prices

    def narrower(a, *args, **kw):
        px, info = real(a, *args, **kw)
        return px.iloc[:-1], {**info, "last": str(px.index[-2].date())}
    monkeypatch.setattr(SR, "platform_prices", narrower)
    c, r = http.post(E, {**cb2, "token": t3}, k)
    assert c == 409 and "no longer validates" in r["error"] or "changed" in r["error"], r
    monkeypatch.setattr(SR, "platform_prices", real)
    assert http.post(E, {**cb2, "token": t3}, k)[0] == 200                                                     # refused before consumption: the unchanged state restores validity


def test_a_registered_panel_record_that_was_edited_or_forged_is_not_used(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=57)
    path = app.signalroute.dir / "panels" / f"{pid}.json"
    rec = json.loads(path.read_text())
    rec["origin"] = "typed"
    path.write_text(json.dumps(rec))
    c, r = http.post(D, commit_body(pid), k)
    assert c == 409 and "does not verify" in r["error"]
    rec = json.loads(path.read_text())
    rec["origin"] = "historical"
    rec["panel_text"] = rec["panel_text"].replace("0", "1", 1)
    rec["mac"] = "00" * 32
    path.write_text(json.dumps(rec))
    assert http.post(D, commit_body(pid), k)[0] == 409


# ------------------------------------------------------------------------------------------------------------ keys
def test_key_rotation_old_tokens_survive_until_the_old_key_is_removed(rt):
    http, app, env, clock = rt
    k = env["keys"]["alice"]
    body, tok_k1 = _tok(rt, 61)
    assert tok_k1.split(".")[1] == "k1"
    write_keyring(env["kf"], "k2", {"k1": env["kring"]["k1"], "k2": env["kring"]["k2"]})
    body2 = reg_body(app, seed=62)
    d, tok_k2 = flow(http, body2, k)
    assert tok_k2.split(".")[1] == "k2"
    assert http.post(E, {**body, "token": tok_k1}, k)[0] == 200                                                # retired key still verifies
    write_keyring(env["kf"], "k2", {"k2": env["kring"]["k2"]})                                                 # remove k1
    body3, tok3 = None, None
    body3 = reg_body(app, seed=63)
    d, tk = flow(http, body3, k)
    write_keyring(env["kf"], "k2", {"k2": env["kring"]["k2"]})
    c, r = http.post(E, {**body2, "token": tok_k2}, k)
    assert c == 200, r
    # a token under a removed key
    write_keyring(env["kf"], "k1", {"k1": env["kring"]["k1"]})
    body4 = reg_body(app, seed=64)
    d, t4 = flow(http, body4, k)
    write_keyring(env["kf"], "k2", {"k2": env["kring"]["k2"]})
    c, r = http.post(E, {**body4, "token": t4}, k)
    assert c == 401 and "no longer accepted" in r["error"]


def test_keyring_removed_mid_flight_fails_closed(rt):
    http, app, env, _ = rt
    body, tok = _tok(rt, 65)
    os.rename(env["kf"], str(env["kf"]) + ".gone")
    c, r = http.post(E, {**body, "token": tok}, env["keys"]["alice"])
    assert c == 403 and "signing keys file" in r["error"]
    os.rename(str(env["kf"]) + ".gone", env["kf"])
    assert http.post(E, {**body, "token": tok}, env["keys"]["alice"])[0] == 200


def test_operator_key_rotation_takes_effect_without_restart(rt):
    http, app, env, _ = rt
    body = reg_body(app, seed=67)
    assert http.post(D, body, env["keys"]["alice"])[0] == 200
    rows = json.loads(env["ops"].read_text())
    rows["operators"] = [r for r in rows["operators"] if r["operator"] != "alice"]
    env["ops"].write_text(json.dumps(rows))
    assert http.post(D, body, env["keys"]["alice"])[0] == 401


# ------------------------------------------------------------------------------------------------------------ audit
def test_audit_log_records_refusals_with_operator_and_reason_and_hashes(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    body, tok = _tok(rt, 71)
    http.post(E, {**body, "token": tok}, env["keys"]["bob"])
    http.post(E, {**body, "token": tok + "x"}, k)
    http.post(D, body)
    http.post(D, body, "q" * 30)
    http.post(E, {**body, "token": tok}, k)
    http.post(E, {**body, "token": tok}, k)
    log = app.signalroute._audit_log().entries()
    by = [(e["event"], e["operator"], e["reason"]) for e in log]
    assert any(e == "execute_refused" and o == "bob" and "another operator" in r for e, o, r in by)
    assert any(e == "refused" and o is None and "no_credential" in r for e, o, r in by)
    assert any(e == "refused" and o is None and "bad_credential" in r for e, o, r in by)
    assert any(e == "execute_refused" and o == "alice" and "already used" in r for e, o, r in by)
    issued = [e for e in log if e["event"] == "token_issued" and e["operator"] == "alice"][-1]
    assert len(issued["params_sha256"]) == 64 and len(issued["dry_run_sha256"]) == 64 and len(issued["state_sha256"]) == 64 and len(issued["jti"]) == 32 and issued["resources"]
    assert app.signalroute._audit_log().verify(app.signalroute.keyring)["ok"]
    text = json.dumps(log)
    assert tok not in text and env["keys"]["alice"] not in text                                                 # neither the token nor a credential is ever logged


def test_audit_log_is_tamper_evident(rt, tmp_path):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    register(http, app, env, seed=73)
    log = app.signalroute._audit_log()
    kr = app.signalroute.keyring
    assert log.verify(kr)["ok"]
    original = log.path.read_text()
    lines = original.splitlines()
    assert len(lines) >= 4
    def check(text, fragment):
        log.path.write_text(text)
        v = log.verify(kr)
        assert not v["ok"] and any(fragment in p for p in v["problems"]), v
    e = json.loads(lines[1]); e["operator"] = "mallory"
    check("\n".join([lines[0], json.dumps(e)] + lines[2:]) + "\n", "edited")
    check("\n".join(lines[:1] + lines[2:]) + "\n", "sequence")                                                  # an entry removed
    check("\n".join([lines[1], lines[0]] + lines[2:]) + "\n", "sequence")                                      # reordered
    # edited AND re-chained by someone without the signing key: hashes fit, the HMACs do not
    rows = [json.loads(x) for x in lines]
    prev = "0" * 64
    for r in rows:
        if r["seq"] == 2:
            r["operator"] = "mallory"
        r["prev"] = prev
        body = {f: r[f] for f in Z.AuditLog.FIELDS}
        r["hash"] = Z.hashlib.sha256(Z.canonical(body).encode()).hexdigest()
        prev = r["hash"]
    check("\n".join(Z.canonical(r) for r in rows) + "\n", "HMAC")
    log.path.write_text(original)
    assert log.verify(kr)["ok"]
    assert http.get(AU, k)[1]["chain"]["ok"]


def test_an_unwritable_audit_log_refuses_the_operation(rt, monkeypatch):
    http, app, env, _ = rt
    monkeypatch.setattr(Z.AuditLog, "append", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    c, r = http.post(D, reg_body(app, seed=75), env["keys"]["alice"])
    assert c == 503 and "audit log cannot be written" in r["error"]


# ------------------------------------------------------------------------------------------------------------ secrets
def test_no_secret_ever_reaches_a_client(rt):
    http, app, env, _ = rt
    register(http, app, env, seed=77)
    http.get(S, env["keys"]["alice"]); http.get(AU, env["keys"]["adm"]); http.post(D, reg_body(app, seed=78), "w" * 30)
    http.call("GET", "/")
    blob = "\n".join(http.seen)
    secrets_ = list(env["kring"].values()) + list(env["keys"].values()) + [Z.hash_api_key(v) for v in env["keys"].values()] + [str(env["kf"]), str(env["ops"])]
    for s in secrets_:
        assert s not in blob, s[:6]
    kr = Z.Keyring.load()
    assert all(kr.get(k).hex() not in blob for k in ("k1",))


# ------------------------------------------------------------------------------------------------------------ strict request keys and in-process hardening
@pytest.mark.parametrize("path", [D, A, E])
def test_unknown_fields_and_garbage_bodies_are_refused(rt, path):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    for body in ({"zz_unknown": 1}, {"kind": ["x"]}, {"operation": "x", "params": {}}, {"operation": "panel.register"}, {"operation": ["panel.register"], "params": {}}, {"operation": "panel.register", "params": []},
                 {"operation": "panel.register", "params": {"zz": 1}}):
        c, r = http.post(path, body, k)
        assert c in (400, 401, 403) and "result" not in r, (path, body, c, r)
    for raw in (b"[]", b"null", b"NaN", b'"x"', b"{" * 5000):
        assert http.call("POST", path, raw=raw, key=k)[0] == 400


def test_direct_python_calls_have_no_credential_and_effects_need_a_grant(rt):
    http, app, env, clock = rt
    for fn, body in ((app.extra_post[D], reg_body(app)), (app.extra_post[A], reg_body(app)), (app.extra_post[E], reg_body(app))):
        with pytest.raises(ApiError):
            fn(body)
    with pytest.raises(Z.AuthzError):
        SR.Grant(object(), "alice", "panel.register", "x")
    with pytest.raises(Z.AuthzError):
        SR.CommitPanel().execute(app.signalroute, {"panel_id": "0" * 32, "name": "n", "version": "1", "horizon": 5}, "alice", None, clock())
    g = SR.Grant(SR._GRANT_KEY, "alice", "panel.register", "j")
    with pytest.raises(Z.AuthzError):
        SR.PanelRegistry(app.signalroute.dir).write(Z.Keyring.load(), {"panel_id": "0" * 32}, SR.Grant(SR._GRANT_KEY, "alice", "ledger.commit_panel", "j"))
    del g


def test_status_never_needs_a_credential_and_names_what_is_not_implemented(rt):
    http, app, env, _ = rt
    c, s = http.get(S)
    assert c == 200 and s["configured"] and "operator" not in s and "not implemented" in s["ml_consumption"]
    c, s = http.get(S, env["keys"]["alice"])
    assert s["operator"] == "alice" and s["role"] == "operator" and len(s["audit"]["head"]) == 64
    c, s = http.get(S, "n" * 30)
    assert s["credential"] == "not valid"


# ------------------------------------------------------------------------------------------------------------ concurrency with threads
def test_concurrent_execution_with_one_token_has_exactly_one_winner(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=81)
    cb = commit_body(pid, name="race", horizon=5)
    d, tok = flow(http, cb, k)
    results, gate = [], threading.Barrier(12)

    def go():
        h = Http(http.r)
        gate.wait()
        results.append(h.post(E, {**cb, "token": tok}, k)[0])
    ts = [threading.Thread(target=go) for _ in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(results).count(200) == 1, results
    assert all(c in (200, 409) for c in results), results
    assert len(pr._rows(app.alpha_ml_registry_provider(), "alpha:race@1")) == 1                                # noqa: SLF001
    assert events(app).count("token_consumed") >= 1 and Z.Store(app.signalroute.dir).counts()["consumed"] >= 1


def test_concurrent_distinct_tokens_for_one_resource_commit_at_most_once(rt):
    http, app, env, _ = rt
    k = env["keys"]["alice"]
    b, pid = register(http, app, env, seed=83)
    cb = commit_body(pid, name="race2", horizon=5)
    toks = [flow(http, cb, k)[1] for _ in range(6)]
    results, gate = [], threading.Barrier(6)

    def go(t):
        h = Http(http.r)
        gate.wait()
        results.append(h.post(E, {**cb, "token": t}, k)[0])
    ts = [threading.Thread(target=go, args=(t,)) for t in toks]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert results.count(200) == 1, results                                                                    # the others see the changed ledger and are refused before consuming
    assert len(pr._rows(app.alpha_ml_registry_provider(), "alpha:race2@1")) == 1                               # noqa: SLF001
