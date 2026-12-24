"""INDEPENDENT verification (round 2) of the operator key for privileged Alpha Lab / ML Lab actions (src/webapp/labauth.py, SignalRoute.privileged_write). Real HTTP server, real ledger, real operator files.
Not written by the implementer. Strict xfail pins fail under --runxfail for the stated reason."""
from __future__ import annotations

import http.client
import json
import os
import re
import threading
from pathlib import Path
from urllib.parse import urlparse

import pytest

from src.ml import prospective as pr
from src.webapp import authz as Z
from src.webapp import labauth as LA
from tests.signedtoken_util import Http
from tests.test_signedtoken_route import env, live  # noqa: F401  (fixtures)

ROOT = Path(__file__).resolve().parents[1]
ALPHA = "/api/alphaexp/evidence"
BODY = {"kind": "prospective", "source": "platform", "horizon": 5, "action": "commit", "name": "r2", "version": "1"}


@pytest.fixture()
def rt(live, env, tmp_path, monkeypatch):  # noqa: F811
    running, app = live
    monkeypatch.setenv(LA.POLICY_ENV, "operator")
    app.signalroute.dir = tmp_path / "authz"
    app.signalroute.source_limiter = Z.Limiter(threshold=1000)
    app.signalroute.operator_limiter = Z.Limiter(threshold=1000)
    yield running, app, env


def rows(app, name):
    return pr._rows(app.alpha_ml_registry_provider(), "alpha:" + name + "@1")


def raw(running, method, path, body, headers):
    u = urlparse(running.url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=120)
    data = json.dumps(body).encode() if body is not None else None
    c.putrequest(method, path)
    for k, v in headers:
        c.putheader(k, v)
    c.putheader("Content-Type", "application/json")
    c.putheader("Content-Length", str(len(data or b"")))
    c.endheaders(data)
    r = c.getresponse()
    text = r.read().decode()
    c.close()
    try:
        return r.status, json.loads(text)
    except ValueError:
        return r.status, {"raw": text}


def tok(running):
    return ("X-Token", running.token)


# ---------------------------------------------------------------------------------------------------------------- credential placement
def test_key_in_query_cookie_or_alternative_headers_is_not_a_credential(rt):
    running, app, env = rt
    k = env["keys"]["alice"]
    cases = [
        (ALPHA + "?key=" + k, [tok(running)]), (ALPHA + "?authorization=Bearer%20" + k, [tok(running)]), (ALPHA + "?access_token=" + k, [tok(running)]),
        (ALPHA, [tok(running), ("Cookie", "Authorization=Bearer " + k), ("X-Authorization", "Bearer " + k), ("X-Operator-Key", k), ("X-Api-Key", k), ("Proxy-Authorization", "Bearer " + k), ("X-Forwarded-Authorization", "Bearer " + k)]),
        (ALPHA, [tok(running), ("Authorization", "Basic " + k)]), (ALPHA, [tok(running), ("Authorization", "bearer " + k)]), (ALPHA, [tok(running), ("Authorization", "Bearer  " + k)]),
        (ALPHA, [tok(running), ("Authorization", "Bearer " + k + " ")]), (ALPHA, [tok(running), ("Authorization", k)]),
        (ALPHA, [tok(running), ("Authorization", "Bearer " + Z.hash_api_key(k))]),                                        # the stored digest is not the key
        (ALPHA, [tok(running), ("Authorization", "Bearer " + k[:-1])]), (ALPHA, [tok(running), ("Authorization", "Bearer " + k + "x")]),
    ]
    for i, (path, hdrs) in enumerate(cases):
        c, r = raw(running, "POST", path, {**BODY, "name": "r2q%d" % i}, hdrs)
        assert c in (401, 403) and rows(app, "r2q%d" % i) == [], (i, c, r)


def test_two_authorization_headers_cannot_mix_identities(rt):
    running, app, env = rt
    good, bad = env["keys"]["alice"], "wrong-key-" + "x" * 30
    c1, _ = raw(running, "POST", ALPHA, {**BODY, "name": "r2dupA"}, [tok(running), ("Authorization", "Bearer " + bad), ("Authorization", "Bearer " + good)])
    c2, _ = raw(running, "POST", ALPHA, {**BODY, "name": "r2dupB"}, [tok(running), ("Authorization", "Bearer " + good), ("Authorization", "Bearer " + bad)])
    # whichever header wins, the outcome must be the SAME header for both orders and never a record under a key that was not the winner
    assert (c1, c2) in ((401, 200), (200, 401), (401, 401)) and len(rows(app, "r2dupA")) + len(rows(app, "r2dupB")) <= 1


def test_page_token_is_not_an_operator_credential_even_as_a_bearer(rt):
    running, app, env = rt
    c, _ = raw(running, "POST", ALPHA, {**BODY, "name": "r2tok"}, [tok(running), ("Authorization", "Bearer " + running.token)])
    assert c == 401 and rows(app, "r2tok") == []


def test_viewer_is_refused_admin_is_allowed_and_the_role_is_audited(rt):
    running, app, env = rt
    h = Http(running)
    assert h.post(ALPHA, {**BODY, "name": "r2v"}, env["keys"]["vera"])[0] == 403
    assert h.post(ALPHA, {**BODY, "name": "r2v"}, env["keys"]["adm"])[0] == 200
    ev = app.signalroute._audit_log().entries()
    assert any(e["event"] == "refused" and e["operator"] == "vera" for e in ev) and any(e["event"] == "lab_privileged" and e["operator"] == "adm" and e["role"] == "admin" for e in ev)


# ---------------------------------------------------------------------------------------------------------------- operators file
def test_operators_file_modes_symlink_and_malformed_contents(rt, tmp_path, monkeypatch):
    running, app, env = rt
    h = Http(running)
    k = env["keys"]["alice"]
    for mode in (0o640, 0o604, 0o660, 0o666, 0o700 | 0o007):
        os.chmod(env["ops"], mode)
        assert h.post(ALPHA, {**BODY, "name": "r2m"}, k)[0] == 403, oct(mode)
    os.chmod(env["ops"], 0o400)                                                                                       # owner read-only is fine
    assert h.post(ALPHA, {**BODY, "name": "r2m"}, k)[0] == 200
    os.chmod(env["ops"], 0o600)
    link = tmp_path / "ops_link.json"
    link.symlink_to(env["ops"])
    monkeypatch.setenv(Z.OPERATORS_ENV, str(link))
    c, _ = h.post(ALPHA, {**BODY, "name": "r2sym"}, k)
    assert c == 200                                                                                                   # a symlink to an owner-only file is judged by its TARGET's mode (stat follows links); the owner uid is not checked
    bad = tmp_path / "bad_ops.json"
    ops = json.loads(env["ops"].read_text())
    for mutate in (lambda o: o["operators"].append({**o["operators"][0]}), lambda o: o["operators"][0].update(role="root"), lambda o: o["operators"][0].update(extra=1), lambda o: o.update(operators=[])):
        o = json.loads(json.dumps(ops))
        mutate(o)
        bad.write_text(json.dumps(o))
        os.chmod(bad, 0o600)
        monkeypatch.setenv(Z.OPERATORS_ENV, str(bad))
        assert h.post(ALPHA, {**BODY, "name": "r2bad"}, k)[0] == 403 and rows(app, "r2bad") == []


def test_operators_file_read_is_path_based_not_descriptor_based_documented_toctou():
    """The mode is checked with stat(path) and the content read with a second open(path): a swap between the two is possible for a local writer of the directory. That is the same-host trust the module states.
    Recorded as a limitation, not a pass: the check is not descriptor-based."""
    src = (ROOT / "src/webapp/authz.py").read_text()
    body = src[src.index("def _read_secret_json"):src.index("class Directory")]
    assert "p.stat()" in body and "p.read_text" in body and "os.fstat" not in body and "O_NOFOLLOW" not in body


def test_operators_file_owner_is_not_checked_limitation():
    body = (ROOT / "src/webapp/authz.py").read_text()
    body = body[body.index("def _read_secret_json"):body.index("class Directory")]
    assert "st_uid" not in body


# ---------------------------------------------------------------------------------------------------------------- concurrency, replay, failures
def test_concurrent_identical_commits_write_one_record_and_keep_the_audit_chain_valid(rt):
    running, app, env = rt
    k = env["keys"]["alice"]
    out = []

    def go():
        out.append(Http(running).post(ALPHA, {**BODY, "name": "r2conc"}, k)[0])

    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out.count(200) == 8 and len(rows(app, "r2conc")) == 1
    log = app.signalroute._audit_log()
    assert log.verify(app.signalroute.keyring)["ok"] and len([e for e in log.entries() if e["event"] == "lab_privileged"]) == 8


def test_replayed_bearer_is_reusable_by_design_and_second_commit_is_idempotent(rt):
    """Judged trust: the operator key is a bearer credential (not single-use). A captured key can commit again; the ledger refuses a duplicate content (unchanged) but a DIFFERENT name is a new record."""
    running, app, env = rt
    h, k = Http(running), env["keys"]["alice"]
    assert h.post(ALPHA, {**BODY, "name": "r2rp1"}, k)[0] == 200 and h.post(ALPHA, {**BODY, "name": "r2rp2"}, k)[0] == 200
    assert len(rows(app, "r2rp1")) == 1 and len(rows(app, "r2rp2")) == 1


def test_audit_entry_precedes_the_action_and_an_unwritable_audit_log_blocks_the_action(rt, monkeypatch):
    running, app, env = rt
    h, k = Http(running), env["keys"]["alice"]
    order = []
    real = pr.commit

    def spy(*a, **kw):
        order.append(("commit", len([e for e in app.signalroute._audit_log().entries() if e["event"] == "lab_privileged"])))
        return real(*a, **kw)

    with monkeypatch.context() as m:
        m.setattr(pr, "commit", spy)
        assert h.post(ALPHA, {**BODY, "name": "r2ord"}, k)[0] == 200
    assert order and order[-1][1] >= 1, "the audit entry must exist before the ledger write"
    log = app.signalroute._audit_log()

    def boom(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(type(log), "append", boom)
    c, r = h.post(ALPHA, {**BODY, "name": "r2noaudit"}, k)
    assert c == 503 and rows(app, "r2noaudit") == []


def test_failing_action_over_http_is_audited_and_writes_no_record(rt, monkeypatch):
    running, app, env = rt
    h, k = Http(running), env["keys"]["alice"]

    def boom(*a, **kw):
        raise RuntimeError("ledger down " + k)

    with monkeypatch.context() as m:
        m.setattr(pr, "commit", boom)
        c, r = h.post(ALPHA, {**BODY, "name": "r2fail"}, k)
    assert c >= 400 and rows(app, "r2fail") == []
    ev = app.signalroute._audit_log().entries()
    assert [e for e in ev if e["event"] == "lab_privileged_failed" and e["operator"] == "alice"]
    assert k not in json.dumps(ev), "the audit log keeps the exception CLASS only, never its text"
    # observation (not asserted): the generic server error handler echoes the exception text to the caller, so a secret planted INSIDE an exception message would be returned; no product code puts the key in one


def test_validation_failure_before_the_guard_is_not_a_bypass_nothing_is_written(rt):
    running, app, env = rt
    c, r = Http(running).post(ALPHA, {**BODY, "name": "r2fail2", "signal": "no_such_signal_xyz"})
    assert c >= 400 and rows(app, "r2fail2") == []


def test_secrets_never_reach_any_artifact_the_run_wrote(rt):
    running, app, env = rt
    h = Http(running)
    for n in ("alice", "adm"):
        h.post(ALPHA, {**BODY, "name": "r2sec_" + n}, env["keys"][n])
    h.post(ALPHA, {**BODY, "name": "r2sec_bad"}, "badkey-" + "q" * 30)
    h.post("/api/trials/reset", {}, env["keys"]["alice"])
    secrets_ = list(env["keys"].values()) + [Z.hash_api_key(k) for k in env["keys"].values()] + list(env["kring"].values()) + ["badkey-" + "q" * 30]
    roots = [app.signalroute.dir, Path(app.alpha_ml_registry_provider().root)]
    hits = []
    for root in roots:
        for p in Path(root).rglob("*"):
            if p.is_file() and p.stat().st_size < 50_000_000:
                blob = p.read_bytes().decode("latin-1")
                hits += [(str(p), s[:6]) for s in secrets_ if s in blob]
    assert hits == [] and [s for s in secrets_ if s in "".join(h.seen)] == []


# ---------------------------------------------------------------------------------------------------------------- policy
def test_local_dev_is_never_set_by_product_code_or_deployment_files():
    offenders = []
    for p in list((ROOT / "src").rglob("*.py")) + list(ROOT.glob("Dockerfile*")) + list(ROOT.glob("docker-compose*")) + list(ROOT.glob("*.toml")) + list(ROOT.glob("*.cfg")) + list((ROOT / "scripts").glob("*")):
        if p.is_file() and p.name != "labauth.py":
            t = p.read_text(errors="ignore")
            if re.search(r"QUANT_LAB_LEDGER_POLICY\s*[=:]|environ\[.QUANT_LAB_LEDGER_POLICY.\]|local_dev", t):
                offenders.append(str(p.relative_to(ROOT)))
    assert offenders == [], offenders


def test_default_policy_without_env_is_operator_and_only_exact_values_pass():
    assert LA.policy({}) == "operator" and LA.policy({LA.POLICY_ENV: "operator"}) == "operator" and LA.policy({LA.POLICY_ENV: "local_dev"}) == "local_dev"
    for v in ("LOCAL_DEV", " local_dev", "local_dev ", "local-dev", "true", "1", "none", "off", "local_dev\n"):
        with pytest.raises(Z.AuthzError):
            LA.policy({LA.POLICY_ENV: v})


def test_local_dev_authority_is_labelled_in_the_response_and_not_as_an_operator(rt, monkeypatch):
    running, app, env = rt
    monkeypatch.setenv(LA.POLICY_ENV, "local_dev")
    c, r = Http(running).post(ALPHA, {**BODY, "name": "r2ld"})
    assert c == 200 and r.get("authority") == "local_dev_unauthenticated" or "local_dev_unauthenticated" in json.dumps(r)
    assert "operator:" not in json.dumps(rows(app, "r2ld"), default=str)


def test_conftest_local_dev_fixture_is_the_only_test_infrastructure_setting_it_and_is_documented():
    conf = (ROOT / "tests/conftest.py").read_text()
    assert conf.count("QUANT_LAB_LEDGER_POLICY") == 1 and "local_dev" in conf


# ---------------------------------------------------------------------------------------------------------------- scope: what stays open
def test_unprivileged_paths_stay_open(rt):
    running, app, env = rt
    h = Http(running)
    c, _ = h.post(ALPHA, {"kind": "prospective", "source": "platform", "horizon": 5, "action": "demo", "name": "x", "version": "1"})
    assert c == 200
    for stage in ("archived", "none", "candidate"):
        c, _ = h.post("/api/ml/promote", {"model_id": "nope", "stage": stage})
        assert c not in (401, 403), stage
    for stage in ("staging", "production"):
        assert h.post("/api/ml/promote", {"model_id": "nope", "stage": stage})[0] == 401
    assert h.post("/api/ml/delete", {"id": "e0", "confirm": True})[0] == 401 and h.post("/api/ml/delete", {"id": "e0"})[0] in (400, 401)


def test_missing_confirm_on_delete_is_refused_before_authentication_is_not_a_bypass(rt):
    running, app, env = rt
    c, _ = Http(running).post("/api/ml/delete", {"id": "e0"})
    assert c in (400, 401)


# ---------------------------------------------------------------------------------------------------------------- SCOPE GAPS (pins)
def _champion_register_and_commit(running, name):
    h = Http(running)
    base = {"champion": name + "-c", "challenger": name + "-d", "universe_version": "u1", "horizon": 1, "looks": [10, 20], "alpha": 0.05, "rule": "obrien_fleming", "assumptions": {"cost_bps": 7},
            "data_cutoff": "2026-01-01", "actor": "mallory"}
    c, r = h.post("/api/ml/champion/register", base)
    assert c == 200, r
    pid = r["data"]["pair_id"] if "data" in r else r["pair_id"]
    assets = [f"A{i}" for i in range(8)]
    fc = {"champion": {a: 0.01 for a in assets}, "challenger": {a: 0.02 for a in assets}}
    commit = {"pair": pid, "decision_ts": "2035-01-02", "forecasts": fc, "data_cutoff": "2026-01-01", "fit_cutoffs": {"champion": "2025-12-20", "challenger": "2025-12-28"},
              "model_created": {"champion": "2025-12-21", "challenger": "2025-12-29"}, "actor": "mallory"}
    return h.post("/api/ml/champion/commit", commit)


@pytest.mark.xfail(strict=True, reason="V2-L1: /api/ml/champion/commit writes both forecasts to the prospective ledger (authoritative out-of-sample evidence) on the page token alone: it is a ledger mutation that LA.PRIVILEGED does not list")
def test_champion_commit_to_the_ledger_needs_an_operator(rt):
    running, app, env = rt
    c, r = _champion_register_and_commit(running, "r2champ")
    assert c in (401, 403), (c, str(r)[:200])


def test_champion_commit_gap_is_real_today_page_token_alone_writes_the_ledger(rt):
    running, app, env = rt
    c, r = _champion_register_and_commit(running, "r2champ2")
    assert c == 200 and "ml_champion_committed" in json.dumps(r)


@pytest.mark.xfail(strict=True, reason="V2-L2: the actor recorded for a privileged promotion is the client-typed approval.actor, not the authenticated operator (registry.promote: (approval or {}).get('actor') or actor)")
def test_promotion_records_the_authenticated_operator_not_the_client_typed_approver(rt, monkeypatch):
    import sqlite3

    from src.ml import gates

    running, app, env = rt
    mlapi = app.extra_post["/api/ml/promote"].__self__
    reg = mlapi.registry
    monkeypatch.setattr(gates, "authorize_stage", lambda *a, **k: {"allowed": True, "stage": a[3], "gate_seqs": {}, "reason": "test"})
    with sqlite3.connect(reg.root / "registry.sqlite") if (reg.root / "registry.sqlite").exists() else reg._conn() as c:
        c.execute("INSERT OR REPLACE INTO experiments (id, name, created, status, universe, stage) VALUES ('r2e','r2','2026-01-01','done','u','none')")
        c.execute("INSERT OR REPLACE INTO models (id, experiment_id, kind, path, created, stage) VALUES ('r2m','r2e','ridge','p','2026-01-01','none')")
    code, r = Http(running).post("/api/ml/promote", {"model_id": "r2m", "stage": "staging", "approval": {"actor": "mallory", "note": "x"}}, env["keys"]["alice"])
    assert code == 200, r
    with reg._conn() as c:
        actor = c.execute("SELECT actor FROM stage_changes WHERE model_id='r2m' ORDER BY seq DESC").fetchone()[0]
    assert actor == "operator:alice", actor


def _seed_version(app, vid):
    reg = app.extra_post["/api/ml/promote"].__self__.registry
    with reg.transaction() as c:
        c.execute("INSERT OR REPLACE INTO strategy_versions (version_id, experiment_id, model_id, content, risk_limits_hash, created, actor) VALUES (?,?,?,?,?,?,?)", (vid, "e", None, "{}", None, "2026-01-01", "seed"))
    return reg


@pytest.mark.xfail(strict=True, reason="V2-L3: /api/ml/governance/action 'approve' records a deployment approval (a formal record feeding production promotion) with a client-typed actor and no operator authentication")
def test_governance_deployment_approval_needs_an_operator(rt):
    from src.ml import governance as gv

    running, app, env = rt
    reg = _seed_version(app, "sv-r2gov")
    c, r = Http(running).post("/api/ml/governance/action", {"version": "sv-r2gov", "action": "approve", "actor": "mallory", "note": "looks fine", "stage": "production"})
    assert c in (401, 403) and not gv.approvals(reg, "sv-r2gov"), (c, str(r)[:200])


@pytest.mark.xfail(strict=True, reason="V2-L4: /api/ml/evaluation-plan/freeze reaches its handler on the page token alone (no operator gate); a frozen evaluation plan is an immutable formal record")
def test_evaluation_plan_freeze_needs_an_operator(rt):
    running, app, env = rt
    c, r = Http(running).post("/api/ml/evaluation-plan/freeze", {"plan_id": "none"})
    assert c in (401, 403), (c, str(r)[:200])


def test_direct_python_calls_are_same_host_trust_documented():
    src = (ROOT / "src/webapp/signalroute.py").read_text()
    assert "commit_signal" in src and ("not a sandbox" in src or "same-host" in src.lower() or "not a security boundary" in src.lower() or "directly" in src)


def test_operator_authentication_does_not_bypass_the_evidence_gates_for_production(rt):
    """The operator key is necessary, not sufficient: a registered model with no gate evidence is still refused by Gates A-C after authentication (the old test of that message only ran under local_dev)."""
    running, app, env = rt
    reg = app.extra_post["/api/ml/promote"].__self__.registry
    with reg._conn() as c:
        c.execute("INSERT OR REPLACE INTO experiments (id, name, created, status, universe, stage) VALUES ('r2e2','r2','2026-01-01','done','u2','none')")
        c.execute("INSERT OR REPLACE INTO models (id, experiment_id, kind, path, created, stage) VALUES ('r2m2','r2e2','ridge','p','2026-01-01','none')")
    h = Http(running)
    assert h.post("/api/ml/promote", {"model_id": "r2m2", "stage": "production", "approval": {"actor": "a", "note": "n"}})[0] == 401
    c, r = h.post("/api/ml/promote", {"model_id": "r2m2", "stage": "production", "approval": {"actor": "a", "note": "n"}}, env["keys"]["alice"])
    assert c == 400 and "cannot move to production" in json.dumps(r)
    with reg._conn() as cc:
        assert cc.execute("SELECT stage FROM models WHERE id='r2m2'").fetchone()[0] == "none"


def test_key_comparison_is_constant_time_by_construction_no_early_exit():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(Z.Directory.authenticate).replace("\n    ", "\n").lstrip())
    fn = tree.body[0]
    loops = [n for n in ast.walk(fn) if isinstance(n, ast.For)]
    assert loops and not [n for lp in loops for n in ast.walk(lp) if isinstance(n, (ast.Break, ast.Return))]
    assert "compare_digest" in inspect.getsource(Z.Directory.authenticate) and "==" not in inspect.getsource(Z.Directory.authenticate).split("digest = ")[1].split("if found")[0]
