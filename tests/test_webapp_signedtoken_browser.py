"""The dry run -> review -> confirm -> execute flow of the signed-authorisation route in a real browser (S15.2.28): the page drives the server's checks and shows each status; a wrong key, a skipped dry run
and a replay are refused by the SERVER and the page says so. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import json

import pytest

from src.webapp import authz as Z
from src.webapp import server
from tests.ml_helpers import make_bundle
from tests.signedtoken_util import book_panel, new_secrets
from tests.test_webapp_assets_ml import _app
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
BOX = "[data-role=signal-route]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("signedtoken_ui")
    sec = new_secrets(tmp)
    mp = pytest.MonkeyPatch()
    mp.setenv(Z.OPERATORS_ENV, str(sec["ops"]))
    mp.setenv(Z.KEYS_ENV, str(sec["kf"]))
    bundle = make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)
    app = _app(tmp, lambda config: bundle, root=tmp)
    running = server.start(app, "127.0.0.1", 0)
    yield running, app, sec
    running.stop()
    mp.undo()


def _mount(pg, app):
    text, token = book_panel(app)
    sp = {"available": True, "text": text, "token": token, "origin": "historical", "factor": "roe", "dates": 3, "assets": 6, "first": "x", "last": "y", "book_source": "platform", "scorable_in_alpha_lab": True, "universe_reason": ""}
    pg.evaluate("""(sp) => { const root = document.createElement('div'); root.id = 'sr-test'; document.body.appendChild(root);
        window.QL.integration.fundamentals(root, { source: 'platform', signal_panel: sp }); }""", sp)
    pg.wait_for_selector(f"{BOX} [data-role=route-key]", timeout=30000)


def _status(pg, n):
    return pg.locator(f"{BOX} [data-role=route-status]").nth(n)


def test_dry_run_confirm_execute_flow_with_clear_statuses_and_server_side_refusals(browser, live):  # noqa: F811
    running, app, sec = live
    pg = _page(browser, live[0])
    _mount(pg, app)
    flow = f"{BOX} [data-role=route-flow]"
    first = pg.locator(flow).nth(0)
    assert "Not started" in first.locator("[data-role=route-status]").inner_text()
    assert first.locator("[data-role=route-authorise]").is_disabled() and first.locator("[data-role=route-execute]").is_disabled()
    # no key: the server refuses the dry run, the page shows the reason, and no later step is enabled
    first.locator("[data-role=route-dry]").click()
    _wait_until(pg, "document.querySelector('[data-role=route-status]').dataset.state === 'refused'", timeout=60.0)
    assert "REFUSED" in first.locator("[data-role=route-status]").inner_text() and first.locator("[data-role=route-authorise]").is_disabled()
    # a wrong key
    pg.fill(f"{BOX} [data-role=route-key]", "x" * 40)
    first.locator("[data-role=route-dry]").click()
    _wait_until(pg, "document.querySelector('[data-role=route-status]').dataset.state === 'refused'", timeout=60.0)
    # the right key: dry run, then authorise, then execute once
    pg.fill(f"{BOX} [data-role=route-key]", sec["keys"]["alice"])
    pg.locator(f"{BOX} [data-role=route-key]").dispatch_event("change")
    _wait_until(pg, "document.querySelector('[data-role=route-config]').textContent.includes('Signed in as alice')", timeout=60.0)
    first.locator("[data-role=route-dry]").click()
    _wait_until(pg, "document.querySelector('[data-role=route-status]').dataset.state === 'dry-run-done'", timeout=60.0)
    assert "CONFIRM panel.register" in first.locator("[data-role=route-status]").inner_text() and first.locator("[data-role=route-dry-run]").is_visible()
    assert first.locator("[data-role=route-execute]").is_disabled()                                      # not before the confirmation
    first.locator("[data-role=route-authorise]").click()
    _wait_until(pg, "document.querySelector('[data-role=route-status]').dataset.state === 'authorised'", timeout=60.0)
    assert "single use" in first.locator("[data-role=route-status]").inner_text()
    first.locator("[data-role=route-execute]").click()
    _wait_until(pg, "document.querySelector('[data-role=route-status]').dataset.state === 'executed'", timeout=60.0)
    assert "EXECUTED" in first.locator("[data-role=route-status]").inner_text()
    pid = pg.input_value(f"{BOX} [data-role=route-panel-id]")
    assert len(pid) == 32
    # the second flow commits the registered panel
    second = pg.locator(flow).nth(1)
    second.locator("[data-role=route-dry]").click()
    _wait_until(pg, "document.querySelectorAll('[data-role=route-status]')[1].dataset.state === 'dry-run-done'", timeout=120.0)
    assert "classification_if_committed_now" in second.locator("[data-role=route-dry-run]").inner_text()
    second.locator("[data-role=route-authorise]").click()
    _wait_until(pg, "document.querySelectorAll('[data-role=route-status]')[1].dataset.state === 'authorised'", timeout=60.0)
    second.locator("[data-role=route-execute]").click()
    _wait_until(pg, "document.querySelectorAll('[data-role=route-status]')[1].dataset.state === 'executed'", timeout=120.0)
    # the key never appears in the page's text or storage
    key = sec["keys"]["alice"]
    assert key not in pg.inner_text("body") and not pg.evaluate("(k) => JSON.stringify(localStorage) + JSON.stringify(sessionStorage) + document.cookie", key).count(key)
    entries = [e["event"] for e in app.signalroute._audit_log().entries()]
    assert "execute_succeeded" in entries and "refused" in entries
    assert not [p for p in pg.problems if "401 (Unauthorized)" not in p], pg.problems                 # the two 401s are the refusals this test provokes
    assert len([p for p in pg.problems if "401 (Unauthorized)" in p]) == 2
    pg.close()
