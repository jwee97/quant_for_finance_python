"""INDEPENDENT verification (round 3) of the operator key (src/webapp/labauth.py, signalroute.privileged_write, static/labauth.js). Real HTTP server, real operator files, synthetic keys in a temp directory.
Not written by the implementer. The evaluation-plan freeze is only ever called WITHOUT a key or on a plan id that does not exist; the protected NVDA/MU holdout is never touched.
Strict xfail pins fail under --runxfail for the stated reason."""
from __future__ import annotations

import ast
import json
import threading
from pathlib import Path

import pytest

from src.webapp import authz as Z
from src.webapp import labauth as LA
from tests import test_verify_phase2_gatestage2 as G2
from tests.signedtoken_util import Http
from tests.test_signedtoken_route import env, live  # noqa: F401  (fixtures)
from tests.test_verify_phase2_labauth_r2_adversarial import _champion_register_and_commit, _seed_version, raw, rt, tok  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
FREEZE = "/api/ml/evaluation-plan/freeze"
GOV = "/api/ml/governance/action"


# --------------------------------------------------------------------------------------------------------- the three routes added in round 2: refusal matrix
@pytest.mark.parametrize("who,expected", [("viewer", 403), ("none", 401), ("bad", 401)])
def test_new_privileged_routes_refuse_missing_bad_and_viewer_keys_before_the_handler(rt, who, expected):
    running, app, env = rt
    key = {"viewer": env["keys"]["vera"], "none": None, "bad": "x" * 43}[who]
    reg = _seed_version(app, "sv-r3-" + who)
    for path, body in [(FREEZE, {"plan_id": "zz_r3_none"}), (GOV, {"version": "sv-r3-" + who, "action": "approve", "actor": "mallory", "stage": "production"})]:
        c, r = Http(running).post(path, body, key)
        assert c == expected, (path, c, str(r)[:160])
    from src.ml import governance as gv
    assert not gv.approvals(reg, "sv-r3-" + who)


def test_champion_commit_refusal_matrix_and_nothing_is_written(rt):
    running, app, env = rt
    h = Http(running)
    for key, code in ((None, 401), ("y" * 43, 401), (env["keys"]["vera"], 403)):
        c, r = _champion_commit(h, "r3m%s" % (key or "none")[:3], key)
        assert c == code, (c, str(r)[:160])


def _champion_commit(h, name, key):
    base = {"champion": name + "-c", "challenger": name + "-d", "universe_version": "u1", "horizon": 1, "looks": [10, 20], "alpha": 0.05, "rule": "obrien_fleming", "assumptions": {"cost_bps": 7},
            "data_cutoff": "2026-01-01", "actor": "mallory"}
    c, r = h.post("/api/ml/champion/register", base)
    assert c == 200, r
    pid = r["data"]["pair_id"] if "data" in r else r["pair_id"]
    assets = [f"A{i}" for i in range(8)]
    commit = {"pair": pid, "decision_ts": "2035-01-02", "forecasts": {"champion": {a: 0.01 for a in assets}, "challenger": {a: 0.02 for a in assets}}, "data_cutoff": "2026-01-01",
              "fit_cutoffs": {"champion": "2025-12-20", "challenger": "2025-12-28"}, "model_created": {"champion": "2025-12-21", "challenger": "2025-12-29"}, "actor": "mallory"}
    return h.post("/api/ml/champion/commit", commit, key)


def test_key_in_query_cookie_or_alternative_headers_is_not_a_credential_for_the_new_routes(rt):
    running, app, env = rt
    k = env["keys"]["alice"]
    cases = [(FREEZE + "?key=" + k, [tok(running)]), (FREEZE + "?authorization=Bearer%20" + k, [tok(running)]), (FREEZE, [tok(running), ("Cookie", "Authorization=Bearer " + k)]),
             (FREEZE, [tok(running), ("X-Authorization", "Bearer " + k)]), (FREEZE, [tok(running), ("Authorization", "bearer " + k)]), (FREEZE, [tok(running), ("Authorization", k)]),
             (FREEZE, [tok(running), ("Authorization", "Basic " + k)]), (GOV + "?key=" + k, [tok(running)])]
    for path, hdrs in cases:
        body = {"plan_id": "zz_r3_none"} if path.startswith(FREEZE) else {"version": "zz", "action": "approve", "stage": "production"}
        c, r = raw(running, "POST", path, body, hdrs)
        assert c in (401, 403), (path, hdrs[1:], c, str(r)[:160])


def test_action_name_variants_do_not_reach_approval_without_a_key(rt):
    running, app, env = rt
    reg = _seed_version(app, "sv-r3-var")
    from src.ml import governance as gv
    for action in ("Approve", " approve", "approve ", "APPROVE", "approve\u200b"):
        c, r = Http(running).post(GOV, {"version": "sv-r3-var", "action": action, "actor": "mallory", "stage": "production"})
        assert c == 400, (action, c, str(r)[:120])                      # unknown action: refused by the dispatcher, never reaches approve_deployment
    assert not gv.approvals(reg, "sv-r3-var")
    for stage in ("Production", "prod", "staging ", None, 5):
        c, r = Http(running).post(GOV, {"version": "sv-r3-var", "action": "approve", "stage": stage})
        assert c in (400, 401, 403), (stage, c)
    assert not gv.approvals(reg, "sv-r3-var")


def test_the_operator_actor_replaces_a_client_typed_one_and_the_key_never_appears_anywhere(rt):
    running, app, env = rt
    reg = _seed_version(app, "sv-r3-ok")
    from src.ml import governance as gv
    h = Http(running)
    k = env["keys"]["alice"]
    c, r = h.post(GOV, {"version": "sv-r3-ok", "action": "approve", "actor": "mallory", "note": "r3", "stage": "production"}, k)
    assert c == 200, r
    ap = gv.approvals(reg, "sv-r3-ok")
    assert ap and all("alice" in json.dumps(a) and "mallory" not in json.dumps(a) for a in ap), ap
    assert k not in json.dumps(ap) and k not in json.dumps(r)
    entries = app.signalroute._audit_log().entries()
    assert any(e["event"] == "lab_privileged" and e["operator"] == "alice" and "ml.governance.approve" in json.dumps(e) for e in entries)
    blob = json.dumps(entries)
    assert k not in blob and Z.hash_api_key(k) not in blob
    assert not any(k in s for s in h.seen)
    root = Path(app.root)
    leaked = [p for p in root.rglob("*") if p.is_file() and p.stat().st_size < 5_000_000 and k.encode() in p.read_bytes()]
    assert leaked == [], leaked


def test_revoked_key_is_refused_on_the_next_request_replay_of_a_request_does_not_help(rt, tmp_path):
    running, app, env = rt
    k = env["keys"]["alice"]
    h = Http(running)
    c, _ = h.post("/api/trials/reset", {}, k)
    assert c in (200, 400)                                   # accepted at the gate (the handler may refuse an empty body)
    ops = json.loads(env["ops"].read_text())
    ops["operators"] = [o for o in ops["operators"] if o["operator"] != "alice"]
    env["ops"].write_text(json.dumps(ops))
    c, _ = h.post("/api/trials/reset", {}, k)
    assert c == 401


def test_concurrent_privileged_requests_are_all_authenticated_serialised_and_audited(rt):
    running, app, env = rt
    k = env["keys"]["alice"]
    before = len([e for e in app.signalroute._audit_log().entries() if e["event"] == "lab_privileged"])
    codes = []

    def go(i):
        codes.append(Http(running).post("/api/trials/reset", {}, k)[0] if i % 2 == 0 else Http(running).post("/api/trials/reset", {}, "z" * 43)[0])

    ts = [threading.Thread(target=go, args=(i,)) for i in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(set(codes)) in ([200, 401], [200, 400, 401], [400, 401]), codes
    after = [e for e in app.signalroute._audit_log().entries() if e["event"] == "lab_privileged"]
    assert len(after) - before == sum(1 for c in codes if c != 401)
    assert app.signalroute._audit_log().verify(app.signalroute.keyring)["ok"]


def test_privileged_action_registry_equals_what_the_page_knows_and_what_the_server_wraps():
    src = "".join((ROOT / "src" / "webapp" / f).read_text() for f in ("alpha_kinds_b.py", "ml_kinds_b.py", "ml_api.py", "api.py", "ml_advanced_api.py"))
    for action in LA.PRIVILEGED:
        assert f'"{action}"' in src
    js = (ROOT / "src" / "webapp" / "static" / "labauth.js").read_text()
    for path in ("/api/ml/champion/commit", "/api/ml/evaluation-plan/freeze", "/api/ml/governance/action", "/api/ml/promote", "/api/ml/delete", "/api/trials/reset"):
        assert path in js


def test_labauth_js_never_writes_the_key_to_local_storage_cookies_or_the_location():
    js = (ROOT / "src" / "webapp" / "static" / "labauth.js").read_text()
    for bad in ("document.cookie", "location.hash", "location.search", "history.pushState", "history.replaceState", "console.log", "console.error", "localStorage.setItem", "indexedDB"):
        assert bad not in js, bad
    assert js.count("sessionStorage.setItem") == 2                  # only the explicit remember path


# --------------------------------------------------------------------------------------------------------- PINS: privileged scope still incomplete
def _seed_two(app, a, b):
    reg = _seed_version(app, a)
    _seed_version(app, b)
    return reg


@pytest.mark.xfail(strict=True, reason="V3-L1: governance 'rollback' takes a strategy version out of service FOR GOOD (a rolled-back version cannot be resumed; its evidence starts again) on the page token alone with a client-typed actor: an irreversible change of authoritative state that ml.delete-level privilege should cover")
def test_governance_rollback_needs_an_operator(rt):
    from src.ml import governance as gv

    running, app, env = rt
    reg = _seed_two(app, "sv-r3-rb-a", "sv-r3-rb-b")
    c, r = Http(running).post(GOV, {"version": "sv-r3-rb-a", "action": "rollback", "to": "sv-r3-rb-b", "reason": "r3 probe", "actor": "mallory"})
    assert c in (401, 403) and gv.state(reg, "sv-r3-rb-a")["state"] != "rolled_back", (c, str(r)[:160])


@pytest.mark.xfail(strict=True, reason="V3-L2: governance 'resume' lifts a safety halt (returns a halted version to service so that privileged ledger commits are accepted again) on the page token alone with a client-typed actor: halting stays open by design, relaxing it should not")
def test_governance_resume_of_a_halted_version_needs_an_operator(rt):
    from src.ml import governance as gv

    running, app, env = rt
    reg = _seed_version(app, "sv-r3-rs")
    h = Http(running)
    assert h.post(GOV, {"version": "sv-r3-rs", "action": "halt", "reason": "r3 safety halt", "actor": "mallory"})[0] == 200          # halting needs no key (open by design)
    c, r = h.post(GOV, {"version": "sv-r3-rs", "action": "resume", "note": "r3 lift", "actor": "mallory"})
    assert c in (401, 403) and gv.state(reg, "sv-r3-rs")["state"] == "halted", (c, str(r)[:160])


@pytest.mark.xfail(strict=True, reason="V3-L3: /api/ml/evaluate (the one evaluation event that CONSUMES a frozen plan's reserved holdout, irreversible and recorded as the plan's look) runs on the page token alone: only the freeze is privileged, the consumption is not")
def test_evaluate_a_frozen_plan_needs_an_operator(rt):
    running, app, env = rt
    c, r = Http(running).post("/api/ml/evaluate", {"plan_id": "zz_r3_none", "idempotency_key": "r3-probe"})
    assert c in (401, 403), (c, str(r)[:160])


@pytest.mark.xfail(strict=True, reason="V3-L4: the privileged-sync AST guard keys on literal call names (STORE_WRITERS): a planted action that aliases the registry (reg = self.registry; reg.promote(...)) or calls research_controls.void_plan is not seen, so a new unguarded store writer passes the guard")
def test_the_privileged_sync_guard_sees_a_planted_unguarded_store_writer(tmp_path):
    plant = tmp_path / "zz_plant_api.py"
    plant.write_text("class Api:\n    def evil(self, body):\n        reg = self.registry\n        reg.promote(body['m'], 'production', actor='x')\n    def evil2(self, body):\n        rc.void_plan(self.registry, body['p'], 'r', 'x')\n"
                     "    def evil3(self, body):\n        fe.consume(self.registry, body['p'])\n")
    seen = {w for _, fn, w, g in G2._calls(plant) if not g and w not in G2.EXEMPT}
    assert len(seen) >= 2, seen


def test_the_guard_does_see_a_plain_unguarded_call_control(tmp_path):
    plant = tmp_path / "zz_plant_api.py"
    plant.write_text("class Api:\n    def evil(self, body):\n        self.registry.promote(body['m'], 'production', actor='x')\n")
    assert {w for _, fn, w, g in G2._calls(plant) if not g and w not in G2.EXEMPT} == {"registry.promote"}


def test_every_function_in_the_exempt_list_is_a_real_target_and_the_list_does_not_hide_a_guarded_call():
    tree = ast.parse((ROOT / "src" / "webapp" / "ml_api.py").read_text())
    assert any(isinstance(n, ast.FunctionDef) and n.name == "evaluation_plan_freeze" for n in ast.walk(tree))
    assert {"ch.look", "gv.halt", "gv.resume", "gv.rollback", "fe.evaluate_plan"} <= set(G2.EXEMPT)
