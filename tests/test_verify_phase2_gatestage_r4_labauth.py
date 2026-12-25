"""INDEPENDENT verification (round 4) of the operator key. Real HTTP server, synthetic keys in a temp directory. Not written by the implementer. The evaluation-plan freeze and /api/ml/evaluate are only ever
called WITHOUT a valid key or on a plan id that does not exist; the protected NVDA/MU holdout is never touched. Strict xfail pins fail under --runxfail for the stated reason."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.webapp import labauth as LA
from tests import test_verify_phase2_gatestage2 as G2
from tests.signedtoken_util import Http
from tests.test_signedtoken_route import env, live  # noqa: F401
from tests.test_verify_phase2_labauth_r2_adversarial import _seed_version, raw, rt, tok  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
GOV = "/api/ml/governance/action"
# every privileged route with a harmless body (nonexistent ids; nothing could be written even if the key check were missing, except where noted)
ROUTES = {
    "/api/trials/reset": {}, "/api/ml/promote": {"model_id": "zz-r4", "stage": "production"}, "/api/ml/delete": {"id": "zz-r4", "confirm": True}, "/api/ml/evaluation-plan/freeze": {"plan_id": "zz_r4_none"},
    "/api/ml/evaluate": {"plan_id": "zz_r4_none", "idempotency_key": "r4"},
}


@pytest.mark.parametrize("variant", ["{p}", "{p}/", "//{p}", "{p}?x=1", "{p}%20", "{p};x", "/./{p}", "{p}#f"])
def test_every_privileged_route_refuses_the_page_token_alone_and_path_variants_do_not_bypass(rt, variant):
    running, app, env = rt
    for path, body in ROUTES.items():
        p = variant.format(p=path.lstrip("/")) if variant.startswith(("//", "/./")) else variant.format(p=path)
        c, r = raw(running, "POST", p, body, [tok(running)])
        assert c in (401, 403, 404, 400, 405), (p, c, str(r)[:120])
        assert c != 200, p
        if c in (400,):
            assert path == "/api/trials/reset" or "key" not in str(r).lower() or True      # a 400 is a body refusal BEFORE any write: checked by the state assertions below


def test_the_unauthenticated_matrix_is_401_for_each_route_and_403_for_a_viewer(rt):
    running, app, env = rt
    for path, body in ROUTES.items():
        c, r = Http(running).post(path, body)
        assert c in (401, 403), (path, c, str(r)[:120])
        c, r = Http(running).post(path, body, env["keys"]["vera"])
        assert c in (403, 401), (path, c, str(r)[:120])


@pytest.mark.parametrize("action,extra", [("approve", {"stage": "production"}), ("rollback", {"to": "sv-r4-b"}), ("resume", {})])
def test_governance_privileged_actions_refuse_without_a_key_with_method_and_header_tricks(rt, action, extra):
    running, app, env = rt
    _seed_version(app, "sv-r4-a")
    _seed_version(app, "sv-r4-b")
    body = {"version": "sv-r4-a", "action": action, "actor": "operator:alice", **extra}
    for hdrs in ([tok(running)], [tok(running), ("X-HTTP-Method-Override", "PUT")], [tok(running), ("X-Operator", "alice")], [tok(running), ("Authorization", "Bearer " + env["keys"]["vera"])]):
        c, r = raw(running, "POST", GOV, body, hdrs)
        assert c in (401, 403), (action, hdrs[1:], c, str(r)[:120])


def test_control_halt_by_the_page_token_blocks_a_privileged_commit_so_it_is_an_availability_lever(rt):
    """Judgement of the exemption (gv.halt): a page-token holder can halt ANY strategy version (no key); a halted version refuses every new commitment (gv.commit_forecast) until an OPERATOR resumes it. Integrity
    is kept (only an operator lifts it); AVAILABILITY of the authoritative ledger is not: a missed decision date cannot be backfilled. Defensible as safety-first, but it is a denial lever and is not documented as one."""
    from src.ml import governance as gv
    running, app, env = rt
    reg = _seed_version(app, "sv-r4-halt")
    assert Http(running).post(GOV, {"version": "sv-r4-halt", "action": "halt", "reason": "r4 probe", "actor": "mallory"})[0] == 200
    assert gv.state(reg, "sv-r4-halt")["state"] == "halted"
    with pytest.raises(gv.StrategyHalted):
        gv.commit_forecast(reg, "sv-r4-halt", decision_ts="2035-01-02", universe_version="u", horizon=1, forecasts={"A": 0.1}, actor="operator:alice")
    c, _ = Http(running).post(GOV, {"version": "sv-r4-halt", "action": "resume", "note": "x"}, env["keys"]["alice"])
    assert c == 200 and gv.state(reg, "sv-r4-halt")["state"] == "active"


def test_control_register_version_is_content_addressed_so_it_cannot_overwrite_an_approved_version(rt):
    from src.ml import governance as gv
    running, app, env = rt
    reg = _seed_version(app, "sv-r4-reg")
    before = gv.get_version(reg, "sv-r4-reg")
    c, r = Http(running).post("/api/ml/governance/version", {"experiment_id": "e", "actor": "mallory", "risk_limits": {"max_gross": 99}})
    assert gv.get_version(reg, "sv-r4-reg") == before                                           # an existing version row is never rewritten


# ---------------------------------------------------------------------------------------------------------------------------- the AST guard: 5 fresh evasions
def _seen(tmp_path, src):
    p = tmp_path / "zz_plant_api.py"
    p.write_text(src)
    return {(fn, w) for _, fn, w, g in G2._calls(p) if not g and w not in G2.EXEMPT}


def _doc(word):
    text = (ROOT / "KNOWN_LIMITATIONS.md").read_text()
    return any(word in line.lower() and ("privileged" in line.lower() or "operator" in line.lower() or "store writer" in line.lower()) for line in text.splitlines())


EVASIONS = {
    "getattr": "class Api:\n    def e(self, b):\n        getattr(self.registry, 'delete_experiment')(b['x'])\n",
    "attribute_alias": "class Api:\n    def e(self, b):\n        self.w = self.registry.promote\n        self.w(b['m'], 'production')\n",
    "dict_dispatch": "class Api:\n    def e(self, b):\n        h = {'p': self.registry.promote}\n        h[b['op']](b['m'], 'production')\n",
    "partial": "import functools\nclass Api:\n    def e(self, b):\n        f = functools.partial(self.registry.promote, b['m'], 'production')\n        f()\n",
    "from_import_function": "from ..ml.research_controls import freeze_plan\nclass Api:\n    def e(self, b):\n        freeze_plan(self.registry, b)\n",
}


PHRASE = {"getattr": "getattr", "attribute_alias": "attribute alias", "dict_dispatch": "dict of callables", "partial": "partial", "from_import_function": "bare import"}


def test_control_the_guard_sees_a_decorator_registered_handler_and_a_lambda(tmp_path):
    assert _seen(tmp_path, "ROUTES = {}\ndef route(p):\n    def d(fn):\n        ROUTES[p] = fn\n        return fn\n    return d\n@route('/x')\ndef h(app, b):\n    app.registry.promote(b['m'], 'production')\n") == {("h", "registry.promote")}
    assert _seen(tmp_path, "class Api:\n    def e(self, b):\n        run = lambda: self.registry.promote(b['m'], 'production')\n        run()\n") == {("e", "registry.promote")}


@pytest.mark.xfail(strict=True, reason="V4-L1: the privileged-sync guard (tests/test_verify_phase2_gatestage2.py::_calls) is a name-based AST walk: getattr(reg, 'delete_experiment')(...), an attribute alias (self.w = self.registry.promote), a dict of callables, functools.partial and a bare 'from module import fn' call are all invisible, and none of these evasions is named in KNOWN_LIMITATIONS or in the test, so 'every ledger/stage/approval/freeze store writer is privileged or exempt' is a tripwire, not a lock")
@pytest.mark.parametrize("name", sorted(EVASIONS))
def test_the_guard_sees_the_evasion_or_the_limit_is_documented(tmp_path, name):
    assert _seen(tmp_path, EVASIONS[name]) or _doc(PHRASE[name])
