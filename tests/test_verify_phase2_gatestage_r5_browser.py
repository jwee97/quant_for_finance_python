"""INDEPENDENT verification (gate stage round 5): in a real browser, under a synthetic activation record, an operator key sent with an export request neither unlocks the export nor leaks into the page. NOT written by the implementer."""
from __future__ import annotations

import pytest

from src.dataplatform import gate
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree
from tests.test_verify_phase2_gatestage_r3_browser import browser, live, rt  # noqa: F401
from tests.test_webapp_labauth_browser import _open

pytest.importorskip("playwright.sync_api")

CALL = """async ([path, key]) => {
  const tok = document.querySelector('meta[name=token]').content;
  const r = await fetch(path, {method: 'POST', headers: {'X-Token': tok, 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}, body: '{}'});
  return {status: r.status, text: await r.text()};
}"""


def test_an_operator_key_does_not_unlock_an_export_and_is_not_echoed(browser, rt, tmp_path_factory, monkeypatch):  # noqa: F811
    running, app, sec = rt
    tree = tmp_path_factory.mktemp("act")
    make_activated_tree(tree)
    real = gate._activation
    monkeypatch.setattr(gate, "_activation", lambda root=None: real(tree if root is None else root))
    gate._ACTIVATION_CACHE.clear()
    try:
        assert gate.current_mode()["source"] == "activation_record"
        key = sec["keys"]["adm"]
        pg = _open(browser, running)
        for path in ("/api/health/export", "/api/viz/export", "/api/research/export"):
            out = pg.evaluate(CALL, [path, key])
            assert out["status"] == 403 and "licence_refused" in out["text"], (path, out["status"])
            assert key not in out["text"]
        dump = pg.evaluate("() => JSON.stringify({c: document.cookie, w: window.name, l: location.href, ls: Object.entries(localStorage), ss: Object.entries(sessionStorage), t: document.documentElement.innerHTML.length})")
        assert key not in dump and key not in " ".join(pg.console)
        assert all(key not in (h.get("authorization", "") + body) or h.get("authorization", "") == f"Bearer {key}" for _m, _u, h, body in pg.reqs)            # the key travels only in the Authorization header of the requests the test itself sent
        assert not any(key in u for _m, u, _h, _b in pg.reqs)
        pg.close()
    finally:
        gate._ACTIVATION_CACHE.clear()
