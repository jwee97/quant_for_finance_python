"""INDEPENDENT verification (gate stage round 5, enforcement wiring) of the licence gate under a validated activation record. NOT written by the implementer.

Everything runs against a SYNTHETIC activation record inside a temporary git repository: ``gate._activation`` is pointed at that scratch tree (the real validator, the real server, real HTTP). No
``config/gate_activation.json`` exists or is created in the repository. Strict ``xfail`` pins state a defect found by the verifier; each fails under ``--runxfail`` for the reason given.
"""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import threading
from collections import Counter
from pathlib import Path

import pytest

from src.dataplatform import gate
from src.dataplatform import gate_stages as S
from src.webapp import authz as Z
from src.webapp import server
from tests.signedtoken_util import new_secrets
from tests.test_data_health import app  # noqa: F401

GATED = sorted(gate._route_index())                                                   # the 12 URL paths of the 10 inventoried export routes
GET_ONLY = ["/api/ml/delay-report", "/api/ml/report", "/api/ml/report-html", "/api/ml/reports"]
POST_ONLY = ["/api/fund/pit/export", "/api/health/export", "/api/ml/report/build", "/api/options/snapshot", "/api/research/export", "/api/storage/backup", "/api/training/archive", "/api/viz/export"]


def _run(tmp, *a):
    return subprocess.run(a, cwd=tmp, capture_output=True, text=True, check=True).stdout.strip()


def make_activated_tree(tmp: Path, verifier="r5-verifier") -> dict:
    _run(tmp, "git", "init", "-q", "-b", "main")
    (tmp / "seed.txt").write_text("seed")
    _run(tmp, "git", "add", "-A")
    _run(tmp, "git", "-c", "user.email=a@b.c", "-c", "user.name=v", "commit", "-qm", "base")
    (tmp / "report.md").write_text(f"Stage 4 report (synthetic)\nVerifier: {verifier}\nmapping digest {S.mapping_digest()}\n")
    _run(tmp, "git", "add", "-A")
    _run(tmp, "git", "-c", "user.email=a@b.c", "-c", "user.name=v", "commit", "-qm", "report")
    head = _run(tmp, "git", "rev-parse", "HEAD")
    rec = {"activated_on": "2026-12-25", "commit": head, "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": verifier, "verification_report": "report.md", "owner_approval_ref": "synthetic-owner-ref"}
    (tmp / "config").mkdir()
    (tmp / "config" / "gate_activation.json").write_text(json.dumps(rec))
    return rec


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear()
    gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear()
    gate.LOG.clear()


@pytest.fixture()
def activated(tmp_path_factory, monkeypatch):
    tree = tmp_path_factory.mktemp("activated")
    make_activated_tree(tree)
    real = gate._activation
    monkeypatch.setattr(gate, "_activation", lambda root=None: real(tree if root is None else root))                  # the REAL validator on the scratch tree
    monkeypatch.setattr(gate, "ROOT", tree)
    gate._ACTIVATION_CACHE.clear()
    assert gate.current_mode()["source"] == "activation_record"
    return tree


class Client:
    def __init__(self, running):
        self.r = running
        self.host, self.port = running.httpd.server_address

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection(self.host, self.port, timeout=60)
        h = {"X-Token": self.r.token, **(headers or {})}
        data = None
        if body is not None:
            data = json.dumps(body)
            h["Content-Type"] = "application/json"
        try:
            c.request(method, path, body=data, headers=h)
            resp = c.getresponse()
            return resp.status, resp.read()
        finally:
            c.close()


@pytest.fixture()
def live(app):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    try:
        yield Client(running), app
    finally:
        running.stop()


def _files(root: Path) -> list:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "logs" not in p.parts)


def _refused(status, body) -> bool:
    return status == 403 and json.loads(body).get("code") == "licence_refused"


def _pairs():
    return [("GET", p) for p in GET_ONLY] + [("POST", p) for p in POST_ONLY]


# ---------------------------------------------------------------------------------------------------------------------- the 12 gated URL paths refuse, before any side effect
@pytest.mark.parametrize("method,path", _pairs())
def test_every_inventoried_export_route_is_refused_403_with_nothing_written(activated, live, method, path):
    c, app_ = live
    before = _files(app_.root)
    status, body = c.call(method, path, {} if method == "POST" else None)
    assert _refused(status, body), (status, body[:200])
    assert _files(app_.root) == before                                                                 # the handler never ran: nothing written
    assert not any(p in body.decode() for p in (str(app_.root),))                                      # no path leaks in the refusal


@pytest.mark.parametrize("path", ["/api/health/export", "/api/viz/export", "/api/research/export", "/api/fund/pit/export", "/api/storage/backup"])
def test_the_wrong_verb_is_not_an_export_and_never_serves_data(activated, live, path):
    c, _ = live
    status, body = c.call("GET", path)
    assert status in (403, 404), status                                                                # a GET to a POST route is not served
    for verb in ("HEAD", "OPTIONS", "PUT", "DELETE", "PATCH"):
        st, bd = c.call(verb, path, {} if verb in ("PUT", "PATCH") else None)
        assert st in (501, 403, 404, 405) and b"filename" not in bd, (verb, st)


@pytest.mark.parametrize("variant", ["//api/health/export", "/api/health/export?x=1", "/api/health/export;a=b", "/api/health/export#frag", "/api/health/export/", "/api/health/export.", "/API/health/export", "/api/health/%65xport",
                                     "/api/health/./export", "/api/x/../health/export", "/api/health//export", "/api/health/export%00", "/api/health/export%2f", "/api/health/export%20"])
def test_path_tricks_never_yield_an_export(activated, live, variant):
    c, _ = live
    for method in ("GET", "POST"):
        status, body = c.call(method, variant, {} if method == "POST" else None)
        assert status in (403, 404), (method, variant, status)
        assert b"filename" not in body and b'"text"' not in body


@pytest.mark.parametrize("headers", [{"X-HTTP-Method-Override": "GET"}, {"X-Forwarded-For": "127.0.0.1"}, {"X-Original-URL": "/api/health/snapshots"}, {"X-Rewrite-URL": "/api/health/report"}, {"Range": "bytes=0-10"},
                                     {"Accept": "text/event-stream"}, {"Upgrade": "websocket", "Connection": "Upgrade"}, {"X-Forwarded-Host": "evil"}, {"Origin": "http://127.0.0.1"}])
def test_headers_cannot_bypass_the_route_guard(activated, live, headers):
    c, _ = live
    assert _refused(*c.call("POST", "/api/health/export", {}, headers))
    assert _refused(*c.call("GET", "/api/ml/reports", None, headers))


def test_concurrent_requests_are_all_refused(activated, live):
    c, _ = live
    seen = Counter()
    lock = threading.Lock()

    def work():
        for method, path in (("POST", "/api/health/export"), ("GET", "/api/ml/reports"), ("POST", "/api/viz/export")):
            st, _b = c.call(method, path, {} if method == "POST" else None)
            with lock:
                seen[st] += 1

    ts = [threading.Thread(target=work) for _ in range(24)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert set(seen) == {403} and seen[403] == 72


def test_a_valid_operator_key_does_not_manufacture_a_right(activated, live, tmp_path, monkeypatch):
    c, _ = live
    sec = new_secrets(tmp_path)
    monkeypatch.setenv(Z.OPERATORS_ENV, str(sec["ops"]))
    monkeypatch.setenv(Z.KEYS_ENV, str(sec["kf"]))
    for who in ("alice", "adm"):
        h = {"Authorization": f"Bearer {sec['keys'][who]}"}
        st, body = c.call("POST", "/api/health/export", {}, h)
        assert _refused(st, body)
        assert sec["keys"][who].encode() not in body                                                   # the refusal never echoes a credential
        st2, body2 = c.call("GET", "/api/ml/reports", None, h)
        assert _refused(st2, body2) and sec["keys"][who].encode() not in body2


def test_the_environment_variable_cannot_lower_an_activated_route(activated, live, monkeypatch):
    c, _ = live
    monkeypatch.setenv(gate.MODE_ENV, "shadow")
    assert _refused(*c.call("POST", "/api/health/export", {}))
    monkeypatch.setenv(gate.MODE_ENV, "enforce")
    assert _refused(*c.call("POST", "/api/health/export", {}))


# ---------------------------------------------------------------------------------------------------------------------- shadow mode changes nothing and appends decisions only
def test_shadow_mode_serves_every_export_route_and_audits_decisions_without_secrets(live, tmp_path, monkeypatch):
    c, _ = live
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv(gate.AUDIT_ENV, str(audit))
    secret = "SECRETVALUE-r5-0123456789abcdef"
    assert gate.current_mode()["mode"] == "shadow"
    for method, path in _pairs():
        st, body = c.call(method, path + ("" if method == "POST" else "?id=" + secret), {} if method == "POST" else None, {"Authorization": f"Bearer {secret}"})
        assert not _refused(st, body), (method, path, st)                                              # shadow refuses nothing
    text = audit.read_text() if audit.exists() else ""
    assert secret not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows, "shadow mode must record what it WOULD refuse"
    allowed = {"at", "path_id", "mode", "operations", "datasets", "would_refuse", "refusals", "export_class", "enforced", "staged_class"}
    assert all(set(r) <= allowed for r in rows)
    assert all(r["mode"] == "shadow" for r in rows)


# ---------------------------------------------------------------------------------------------------------------------- 'internal use' keeps working in enforce mode (>= 10 internal flows)
INTERNAL_GET = ["/api/dataplatform/registry", "/api/dataplatform/gate", "/api/dataplatform/rawstore", "/api/dataplatform/quality?dataset=platform", "/api/health/datasets", "/api/health/report?dataset=platform",
                "/api/health/snapshots", "/api/storage/backups", "/api/catalog", "/api/docs", "/api/jobs", "/api/lab/auth/status", "/api/viz/catalog", "/api/ml/catalog", "/api/health/capabilities"]


@pytest.mark.parametrize("path", INTERNAL_GET)
def test_internal_display_flows_are_not_refused_in_enforce_mode(activated, live, path):
    c, _ = live
    st, body = c.call("GET", path)
    assert not _refused(st, body), (path, st, body[:160])
    assert st in (200, 400), (path, st)


def test_internal_posts_are_not_refused_in_enforce_mode(activated, live):
    c, _ = live
    for path, body in (("/api/health/verify-backup", {}), ("/api/dataplatform/quality", {"dates": ["2020-01-01", "2020-01-02", "2020-01-03"], "close": [1.0, 1.1, 1.2]}), ("/api/formula", {"formula": "a+b"})):
        st, b = c.call("POST", path, body)
        assert not _refused(st, b), (path, st)


# ---------------------------------------------------------------------------------------------------------------------- DEFECTS (strict pins)
@pytest.mark.xfail(strict=True, reason="V5-F1: GET /api/ml/reports is a LISTING of the reports built for one experiment (internal display); it is mapped to the export path route.ml_report together with the report read/build, so enforce mode refuses it with 403. "
                                       "Amendment A2-001: 'Internal, non-exporting workflows ... are not blocked'.")
def test_listing_saved_model_reports_is_not_an_export(activated, live):
    c, _ = live
    st, body = c.call("GET", "/api/ml/reports?id=nonexistent")
    assert not _refused(st, body)


@pytest.mark.xfail(strict=True, reason="V5-F2: POST /api/training/archive only MOVES a training run to data/user/training/_archive (runs.archive: shutil.move inside the working tree; nothing leaves it) but is class repository_bundling, so enforce mode refuses a local housekeeping action "
                                       "with 403 licence_refused (A2-001: non-exporting workflows are not blocked).")
def test_archiving_a_training_run_is_not_an_export(activated, live):
    c, _ = live
    st, body = c.call("POST", "/api/training/archive", {"id": "does-not-exist"})
    assert not _refused(st, body)


@pytest.mark.xfail(strict=True, reason="V5-F3: POST /api/storage/backup writes a zip of the user databases into data/user/backups (a local file; the response names it and returns no data) but is class repository_bundling, so the operator cannot back up their own working state in enforce mode "
                                       "(A2-001: retention/internal workflows are evaluated against their own operation).")
def test_a_local_backup_is_not_a_bundle_for_export(activated, live):
    c, _ = live
    st, body = c.call("POST", "/api/storage/backup", {})
    assert not _refused(st, body)


@pytest.mark.xfail(strict=True, reason="V5-F4: the server cannot declare the datasets an export carries: gate.route_precheck/route_guard take no datasets argument and every route passes None, so staged_decision always sees 'scope undeclared' and refuses; a result built only from "
                                       "datasets whose derived_outputs right is an explicit yes (simulated/fundamentals, ecb/euro_fx_reference_rates, treasury_fiscaldata/average_interest_rates) can never be exported. The decision is a blanket route ban, not a licence-record check.")
def test_a_route_can_declare_the_datasets_it_carries():
    import inspect
    assert "datasets" in inspect.signature(gate.route_precheck).parameters
    assert S.staged_decision("route.health_export", ["simulated/fundamentals"]).would_refuse is False                 # (control: the decision itself is capable of allowing it)


@pytest.mark.xfail(strict=True, reason="V5-R1: a route that is not in the inventory is served UNGATED in enforce mode: _route_index only knows the inventoried ROUTE_CLASS routes, so a new '/api/zz/export' or '/api/zz/download' returns its CSV with 200 under an activation record, "
                                       "while gate._evaluate states 'the path is not in the gate inventory: unknown is denied'. Only the test-suite scan (not the running server) notices a new export route.")
def test_a_new_uninventoried_export_route_is_refused_at_runtime(activated, live):
    c, app_ = live
    app_.extra_get["/api/zz/export"] = lambda q=None: {"text": "a,b\n1,2", "filename": "x.csv"}
    app_.extra_post["/api/zz/download"] = lambda b=None: {"text": "a,b\n1,2"}
    st1, b1 = c.call("GET", "/api/zz/export")
    st2, b2 = c.call("POST", "/api/zz/download", {})
    assert _refused(st1, b1) and _refused(st2, b2)


@pytest.mark.xfail(strict=True, reason="V5-R2: route.lab_dynamic is an inventoried ROUTE (kind 'route', class export, staged decision: refuse, 'derived_result_export') but is not in the server's route index (dynamic routes are excluded), so the 26 'would refuse' paths include HTTP routes "
                                       "that no handler enforces: the execution, fundamentals-lab, options-lab and systemic-lab result routes are never checked.")
def test_every_inventoried_route_that_would_refuse_is_enforced_by_the_server():
    refusing = {p.id for p in gate.PATHS if p.kind == "route" and S.staged_decision(p.id).would_refuse}
    assert refusing <= set(gate._route_index().values()), sorted(refusing - set(gate._route_index().values()))


@pytest.mark.xfail(strict=True, reason="V5-W1: gate.guard(path, mode='shadow') under a validated activation record returns without raising (the explicit mode argument and root= both LOWER enforcement): the 'no override' rule is only kept for the environment variable. "
                                       "A caller that passes mode='shadow' (or a root without a record) turns an activated gate off.")
def test_a_mode_argument_cannot_lower_an_activated_gate(activated):
    with pytest.raises(gate.LicenceError):
        gate.guard("route.health_export", mode="shadow")


@pytest.mark.xfail(strict=True, reason="V5-W5: gate.guard(path, root=<a directory without a record>) under an activation record is shadow: a caller-chosen root lowers enforcement (same family as V5-W1).")
def test_a_root_argument_cannot_lower_an_activated_gate(activated, tmp_path):
    with pytest.raises(gate.LicenceError):
        gate.guard("route.health_export", root=tmp_path)                                               # tmp_path holds no activation record


def _break(tree: Path, how: str):
    f = tree / "config" / "gate_activation.json"
    rec = json.loads(f.read_text())
    if how == "truncated":
        f.write_text(f.read_text()[:40])
    elif how == "empty":
        f.write_text("")
    elif how == "future_date":
        f.write_text(json.dumps({**rec, "activated_on": "2099-01-01"}))
    elif how == "stale_digest":
        f.write_text(json.dumps({**rec, "mapping_digest": "0" * 64}))
    elif how == "report_deleted":
        (tree / "report.md").unlink()
    elif how == "no_git":
        import shutil
        shutil.rmtree(tree / ".git")
    elif how == "extra_field":
        f.write_text(json.dumps({**rec, "note": "x"}))
    elif how == "garbage":
        f.write_bytes(b"\x00\xff\xfe not json")


@pytest.mark.parametrize("how", ["truncated", "empty", "future_date", "stale_digest", "report_deleted", "no_git", "extra_field", "garbage"])
@pytest.mark.xfail(strict=True, reason="V5-W2 (fail-OPEN): an activation record that is present but cannot be validated (partly written, emptied, dated in the future, stale mapping digest, report removed, no .git directory as in the Docker image whose .dockerignore excludes .git, unknown field, garbage) "
                                       "silently returns the gate to SHADOW. Enforcing on a forged or damaged record only restricts, so 'never enforce on an unvalidated record' protects nothing; a present record must keep enforcement (and report why it is not verified).")
def test_a_present_but_unvalidatable_record_does_not_lower_enforcement(activated, how):
    _break(activated, how)
    gate._ACTIVATION_CACHE.clear()
    assert gate.current_mode({})["mode"] == "enforce"


@pytest.mark.xfail(strict=True, reason="V5-W3: one transient failure of git (fork failure, timeout, a 'dubious ownership' error when the container user differs from the checkout owner) makes validation fail and the gate is SHADOW for the whole cache lifetime (20 s) and on every later "
                                       "evaluation until git works: there is no last-known-good state.")
def test_a_transient_git_failure_does_not_lower_an_activated_gate(activated, monkeypatch):
    assert gate.current_mode({})["mode"] == "enforce"
    gate._ACTIVATION_CACHE.clear()
    monkeypatch.setattr(S, "_git", lambda root, *a: 1)
    assert gate.current_mode({})["mode"] == "enforce"


@pytest.mark.xfail(strict=True, reason="V5-W4 (HTTP form of V5-W2): truncating config/gate_activation.json while the server runs lets POST /api/health/export through (the handler executes and returns the CSV).")
def test_damaging_the_record_does_not_reopen_an_export_route(activated, live):
    c, _ = live
    assert _refused(*c.call("POST", "/api/health/export", {}))
    (activated / "config" / "gate_activation.json").write_text("{")
    gate._ACTIVATION_CACHE.clear()
    assert _refused(*c.call("POST", "/api/health/export", {}))


def test_the_real_repository_has_no_activation_record_and_is_in_shadow():
    root = Path(__file__).resolve().parents[1]
    assert not (root / "config" / "gate_activation.json").exists()
    assert not os.path.lexists(root / "config" / "gate_activation.json")
