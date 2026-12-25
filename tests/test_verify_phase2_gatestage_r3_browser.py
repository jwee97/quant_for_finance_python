"""INDEPENDENT verification (round 3) of the operator-key page control (static/labauth.js) for the three actions added in round 2, in a real browser. Not written by the implementer.
Adds the leak surfaces the implementer's test does not look at: cookies, document.cookie, window.name, location (URL/hash), history state, response bodies, Cache/IndexedDB names. Synthetic keys, temp server, unknown ids only."""
from __future__ import annotations

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_labauth_browser import DIALOG, _open, live, rt  # noqa: F401

pytest.importorskip("playwright.sync_api")

SEND = """async ([path, body, headers]) => {
  const tok = document.querySelector('meta[name=token]').content;
  const send = async (extra) => { const r = await fetch(path, {method: 'POST', headers: Object.assign({'X-Token': tok, 'Content-Type': 'application/json'}, extra), body: JSON.stringify(body)}); let d = null; try { d = await r.json(); } catch (e) {} return {res: r, data: d}; };
  try { const out = await window.LabAuth.run(path, body, send); return {status: out.res.status, data: out.data}; } catch (e) { return {error: String(e.message), code: e.operatorKey}; }
}"""

START = "(args) => { window.__out = null; (" + SEND.strip() + ")(args).then((v) => { window.__out = v; }); return 1; }"           # does not await: the key dialog is answered while the call is pending


def _start(pg, path, body):
    pg.evaluate(START, [path, body, {}])


def _result(pg):
    for _ in range(300):                                                                    # wait_for_function evaluates a string, which the page's CSP forbids: poll instead
        out = pg.evaluate("window.__out")
        if out is not None:
            return out
        pg.wait_for_timeout(100)
    raise AssertionError("the call did not finish")


CASES = [("/api/ml/champion/commit", {"pair": "zz-r3", "decision_ts": "2035-01-02", "forecasts": {}}, "ml.champion.commit"),
         ("/api/ml/governance/action", {"version": "zz-r3", "action": "approve", "stage": "production"}, "ml.governance.approve"),
         ("/api/ml/governance/action", {"version": "zz-r3", "action": "halt", "reason": "r3", "actor": "x"}, None),
         ("/api/ml/promote", {"model_id": "zz", "stage": "archived"}, None)]


def test_page_classifies_the_new_actions_and_leaves_exempt_ones_open(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    got = [pg.evaluate("([p, b]) => window.LabAuth.privilegedAction(p, b)", [p, b]) for p, b, _ in CASES]
    assert got == [a for _, _, a in CASES]
    assert pg.evaluate("window.LabAuth.privilegedAction('/api/ml/evaluation-plan/freeze', {plan_id: 'x'})") == "ml.evaluation_plan.freeze"
    assert pg.evaluate("window.LabAuth.privilegedAction('/api/ml/evaluation-plan/freeze?x=1', {plan_id: 'x'})") == "ml.evaluation_plan.freeze"
    pg.close()


def test_key_for_a_new_privileged_action_goes_only_in_the_authorization_header_and_leaks_nowhere(browser, rt):  # noqa: F811
    running, app, sec = rt
    key = sec["keys"]["alice"]
    pg = _open(browser, running)
    bodies = []
    pg.on("response", lambda r: bodies.append((r.url, r.text() if r.request.resource_type in ("fetch", "xhr") else "")))
    pg.evaluate("window.name = ''")
    _start(pg, "/api/ml/champion/commit", CASES[0][1])
    pg.wait_for_selector(DIALOG)
    pg.fill("[data-role=operator-key-input]", key)
    pg.click("[data-role=operator-key-submit]")
    out = _result(pg)
    assert out.get("status") in (200, 400) and "error" not in out, out
    pg.wait_for_timeout(300)
    assert [u for m, u, h, b in pg.reqs if "authorization" in h] == [running.url.rstrip("/") + "/api/ml/champion/commit"]
    assert all(h.get("authorization") == "Bearer " + key for m, u, h, b in pg.reqs if "authorization" in h)
    for m, u, h, body in pg.reqs:
        assert key not in u and key not in body and all(key not in v for k, v in h.items() if k != "authorization"), (m, u)
    html = pg.evaluate("document.documentElement.outerHTML")
    surfaces = {"html": html, "storage": pg.evaluate("JSON.stringify([localStorage, sessionStorage])"), "cookie": pg.evaluate("document.cookie"), "ctx_cookies": str(pg.context.cookies()),
                "name": pg.evaluate("window.name"), "href": pg.evaluate("location.href"), "history": pg.evaluate("JSON.stringify(history.state)"), "console": "|".join(pg.console),
                "idb": pg.evaluate("indexedDB.databases ? indexedDB.databases().then(d => JSON.stringify(d)) : '[]'"), "caches": pg.evaluate("caches.keys().then(k => k.join('|'))"),
                "inputs": pg.evaluate("[...document.querySelectorAll('input')].map(i => i.value).join('|')"), "bodies": "|".join(t for _, t in bodies),
                "perf": pg.evaluate("performance.getEntriesByType('resource').map(e => e.name).join('|')")}
    for name, text in surfaces.items():
        assert key not in text, name
    pg.close()


def test_a_refused_key_for_a_new_action_is_cleared_and_nothing_is_changed(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    _start(pg, "/api/ml/governance/action", CASES[1][1])
    pg.wait_for_selector(DIALOG)
    pg.fill("[data-role=operator-key-input]", "q" * 43)
    pg.click("[data-role=operator-key-submit]")
    out = _result(pg)
    assert out.get("code") == "bad_key" and pg.evaluate("window.LabAuth.hasKey()") is False
    assert "q" * 43 not in pg.evaluate("document.documentElement.outerHTML") + pg.evaluate("JSON.stringify([localStorage, sessionStorage])")
    pg.close()


def test_exempt_actions_send_no_authorization_header(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    pg.evaluate(SEND, ["/api/ml/governance/action", CASES[2][1], {}])
    assert pg.locator(DIALOG).count() == 0 and [1 for _, _, h, _ in pg.reqs if "authorization" in h] == []
    pg.close()
