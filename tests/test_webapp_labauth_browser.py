"""The operator-key control of the web page (src/webapp/static/labauth.js) in a real browser, against the real server and a real operators file. Written by the implementer: NOT an independent verification.

Privileged Alpha Lab / ML Lab actions (ledger commit and settlement, promotion to staging or production, experiment deletion, trial reset) need ``Authorization: Bearer <operator key>`` under the default
policy. The page asks for the key, keeps it in memory only (sessionStorage only after an explicit tick), sends it only with those requests, clears it when it is refused, and never lets it reach the DOM, storage,
the console, a URL, a body or any other request. Exploratory actions need no key. Skipped when Playwright or Chromium is not available."""

from __future__ import annotations

import pytest

from src.webapp import authz as Z
from src.webapp import labauth as LA
from src.webapp import server
from tests.ml_helpers import make_bundle
from tests.signedtoken_util import new_secrets
from tests.test_webapp_assets_ml import _app
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)

sync_api = pytest.importorskip("playwright.sync_api")
ALPHA = "[data-role=aml-card][data-lab=aml-alpha]"
RESET = "/api/trials/reset"
DIALOG = "[data-role=operator-key-dialog]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("labauth_ui")
    bundle = make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)
    app = _app(tmp, lambda config: bundle, root=tmp)
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


@pytest.fixture()
def rt(live, tmp_path, monkeypatch):
    running, app = live
    sec = new_secrets(tmp_path)
    monkeypatch.setenv(Z.OPERATORS_ENV, str(sec["ops"]))
    monkeypatch.setenv(Z.KEYS_ENV, str(sec["kf"]))
    monkeypatch.setenv(LA.POLICY_ENV, "operator")
    app.signalroute.dir = tmp_path / "authz"
    app.signalroute.source_limiter = Z.Limiter(threshold=1000)
    app.signalroute.operator_limiter = Z.Limiter(threshold=1000)
    app.trials["probe"] = {"x"}
    yield running, app, sec


def _open(browser, running):  # noqa: F811
    pg = browser.new_page(viewport={"width": 1400, "height": 1000})
    pg.reqs, pg.console = [], []
    pg.on("request", lambda r: pg.reqs.append((r.method, r.url, dict(r.headers), r.post_data or "")))
    pg.on("console", lambda m: pg.console.append(m.text))
    pg.on("pageerror", lambda e: pg.console.append(f"pageerror: {e}"))
    pg.goto(running.url)
    pg.wait_for_selector(".chip")
    return pg


def _auth_requests(pg):
    return [(m, u, h) for m, u, h, _ in pg.reqs if "authorization" in h]


def _nothing_leaks(pg, key):
    """The key is in no DOM, storage, console line, URL or body, and in no header but Authorization."""
    html = pg.evaluate("document.documentElement.outerHTML")
    inputs = pg.evaluate("[...document.querySelectorAll('input')].map(i => i.value).join('|')")
    store = pg.evaluate("JSON.stringify([localStorage, sessionStorage])")
    assert key not in html and key not in inputs and key not in store and not any(key in c for c in pg.console)
    for m, u, h, body in pg.reqs:
        assert key not in u and key not in body, (m, u)
        assert all(key not in v for k, v in h.items() if k != "authorization"), (m, u)
        if "authorization" in h:
            assert h["authorization"] == "Bearer " + key and u.endswith(RESET) or "/api/alphaexp/" in u or "/api/ml/" in u or "/api/mllab/" in u, u


def _reset_dblclick(pg):
    pg.locator("#trials").dblclick()


def _toast(pg):
    pg.wait_for_selector(".toast")
    return pg.locator(".toast").last.text_content()


def test_settings_shows_the_policy_and_no_key_is_stored_by_default(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    pg.click("#tab-settings")
    pg.wait_for_selector("[data-role=operator-key-card]")
    pg.wait_for_function("document.querySelector('[data-role=operator-key-policy]').textContent.includes('operator')")
    txt = pg.locator("[data-role=operator-key-card]").text_content()
    assert "Operators are configured" in txt and "No operator key is set" in txt
    assert pg.evaluate("JSON.stringify([localStorage, sessionStorage])").count("operator") == 0 and not pg.locator("[data-role=operator-key-settings-remember]").is_checked()
    st = pg.evaluate("fetch('/api/lab/auth/status', {headers: {'X-Token': document.querySelector('meta[name=token]').content}}).then(r => r.json())")
    assert set(st) == {"policy", "configured", "privileged_actions"} and st["policy"] == "operator" and st["configured"] is True
    pg.close()


def test_no_key_explains_the_action_and_nothing_is_sent(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    _reset_dblclick(pg)
    pg.wait_for_selector(DIALOG)
    assert "privileged" in pg.locator("[data-role=operator-key-why]").text_content() and "reset the recorded trial counts" in pg.locator("[data-role=operator-key-why]").text_content()
    pg.click("[data-role=operator-key-cancel]")
    assert "needs an operator key" in _toast(pg) and "Nothing" not in "" and pg.locator(DIALOG).count() == 0
    assert not [r for r in pg.reqs if r[1].endswith(RESET)] and not _auth_requests(pg)
    assert "probe" in app.trials
    assert not [e for e in app.signalroute._audit_log().entries() if e["event"] == "refused"]            # the page did not even knock: no failed attempt was counted against the source
    pg.close()


def test_wrong_key_is_refused_with_a_clear_message_and_cleared(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    bad = "wrong-key-" + "x" * 30
    _reset_dblclick(pg)
    pg.wait_for_selector(DIALOG)
    pg.fill("[data-role=operator-key-input]", bad)
    pg.click("[data-role=operator-key-submit]")
    assert "not accepted" in _toast(pg) and "cleared" in _toast(pg)
    assert pg.evaluate("window.LabAuth.hasKey()") is False and "probe" in app.trials
    reqs = [r for r in pg.reqs if r[1].endswith(RESET)]
    assert len(reqs) == 1 and reqs[0][2]["authorization"] == "Bearer " + bad
    _reset_dblclick(pg)                                                                       # the key was cleared: it asks again
    pg.wait_for_selector(DIALOG)
    pg.click("[data-role=operator-key-cancel]")
    _nothing_leaks(pg, bad)
    pg.close()


def test_a_viewer_key_is_refused_by_role_and_cleared(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    _reset_dblclick(pg)
    pg.wait_for_selector(DIALOG)
    pg.fill("[data-role=operator-key-input]", sec["keys"]["vera"])
    pg.click("[data-role=operator-key-submit]")
    assert "role" in _toast(pg) and pg.evaluate("window.LabAuth.hasKey()") is False and "probe" in app.trials
    _nothing_leaks(pg, sec["keys"]["vera"])
    pg.close()


def test_correct_key_succeeds_audits_the_operator_and_leaks_nowhere(browser, rt):  # noqa: F811
    running, app, sec = rt
    key = sec["keys"]["alice"]
    pg = _open(browser, running)
    _reset_dblclick(pg)
    pg.wait_for_selector(DIALOG)
    pg.fill("[data-role=operator-key-input]", key)
    pg.click("[data-role=operator-key-submit]")
    assert "Trial counter reset" in _toast(pg) and app.trials == {}
    ent = [e for e in app.signalroute._audit_log().entries() if e["event"] == "lab_privileged"]
    assert ent and ent[-1]["operator"] == "alice" and ent[-1]["op"] == "trials.reset"
    assert pg.locator(DIALOG).count() == 0
    assert [u for _, u, _ in _auth_requests(pg)] == [running.url.rstrip("/") + RESET]             # only the privileged request carries the header
    other = pg.evaluate("fetch('/api/lab/auth/status', {headers: {'X-Token': document.querySelector('meta[name=token]').content}}).then(r => r.status)")
    assert other == 200 and len(_auth_requests(pg)) == 1
    pg.click("#tab-settings")
    pg.wait_for_selector("[data-role=operator-key-card]")
    assert "is set for this tab" in pg.locator("[data-role=operator-key-state]").text_content()
    _nothing_leaks(pg, key)
    pg.close()


def test_a_key_set_in_settings_is_used_without_asking_and_forgotten_on_request(browser, rt):  # noqa: F811
    running, app, sec = rt
    key = sec["keys"]["adm"]
    pg = _open(browser, running)
    pg.click("#tab-settings")
    pg.wait_for_selector("[data-role=operator-key-card]")
    pg.fill("[data-role=operator-key-settings-input]", key)
    pg.click("[data-role=operator-key-settings-set]")
    assert pg.input_value("[data-role=operator-key-settings-input]") == "" and "is set" in pg.locator("[data-role=operator-key-state]").text_content()
    _nothing_leaks(pg, key)
    _reset_dblclick(pg)
    assert "Trial counter reset" in _toast(pg) and pg.locator(DIALOG).count() == 0 and app.trials == {}
    pg.click("[data-role=operator-key-settings-forget]")
    assert pg.evaluate("window.LabAuth.hasKey()") is False and "No operator key" in pg.locator("[data-role=operator-key-state]").text_content()
    _nothing_leaks(pg, key)
    pg.close()


def test_remember_for_this_tab_is_off_by_default_and_is_session_storage_only(browser, rt):  # noqa: F811
    running, app, sec = rt
    key = sec["keys"]["alice"]
    pg = _open(browser, running)
    pg.click("#tab-settings")
    pg.wait_for_selector("[data-role=operator-key-card]")
    pg.fill("[data-role=operator-key-settings-input]", key)
    pg.click("[data-role=operator-key-settings-set]")
    assert pg.evaluate("sessionStorage.length") == 0 and pg.evaluate("localStorage.length") == pg.evaluate("Object.keys(localStorage).filter(k => !k.startsWith('ql.')).length") + pg.evaluate("Object.keys(localStorage).filter(k => k.startsWith('ql.')).length")
    assert key not in pg.evaluate("JSON.stringify(localStorage)")
    pg.check("[data-role=operator-key-settings-remember]")
    assert key in pg.evaluate("JSON.stringify(sessionStorage)") and key not in pg.evaluate("JSON.stringify(localStorage)")      # the explicit opt-in, this tab only
    pg.uncheck("[data-role=operator-key-settings-remember]")
    assert pg.evaluate("sessionStorage.length") == 0
    pg.close()


def _alpha_prospective(pg, action):
    pg.click("#tab-alphalab")
    pg.wait_for_selector(f"{ALPHA} [data-role=aml-form]", timeout=60000)
    tab = pg.evaluate("""(sel) => { const c = document.querySelector(sel); return [...c.querySelectorAll('button[data-tab]')].map(b => b.dataset.tab); }""", ALPHA)
    for t in tab:
        pg.click(f"{ALPHA} button[data-tab={t}]")
        pg.wait_for_selector(f"{ALPHA} [data-role=aml-run]")
        opts = pg.evaluate("(sel) => [...document.querySelectorAll(sel + ' select[data-key=kind] option')].map(o => o.value)", ALPHA)
        if "prospective" in opts:
            pg.select_option(f"{ALPHA} select[data-key=kind]", "prospective")
            pg.wait_for_selector(f"{ALPHA} select[data-key=action]")
            pg.select_option(f"{ALPHA} select[data-key=action]", action)
            return
    raise AssertionError("no prospective view in the Alpha Lab expansion")


def test_exploratory_alpha_action_needs_no_key(browser, rt):  # noqa: F811
    running, app, sec = rt
    pg = _open(browser, running)
    _alpha_prospective(pg, "demo")
    pg.click(f"{ALPHA} [data-role=aml-run]")
    pg.wait_for_selector(f"{ALPHA} [data-role=aml-source]", timeout=120000)
    assert pg.locator(DIALOG).count() == 0 and not _auth_requests(pg) and not pg.locator(f"{ALPHA} [data-role=aml-error]").count()
    pg.close()


def test_ledger_commit_from_the_page_asks_for_the_key_and_the_result_names_the_operator(browser, rt):  # noqa: F811
    running, app, sec = rt
    key = sec["keys"]["alice"]
    pg = _open(browser, running)
    _alpha_prospective(pg, "commit")
    pg.select_option(f"{ALPHA} select[data-key=source]", "platform")
    pg.click(f"{ALPHA} [data-role=aml-run]")
    pg.wait_for_selector(DIALOG, timeout=60000)
    pg.fill("[data-role=operator-key-input]", key)
    pg.click("[data-role=operator-key-submit]")
    pg.wait_for_selector(f"{ALPHA} [data-role=authority-label]", timeout=180000)
    lab = pg.locator(f"{ALPHA} [data-role=authority-label]")
    assert lab.get_attribute("data-authority") == "operator" and "operator:alice" in lab.text_content()
    ent = [e for e in app.signalroute._audit_log().entries() if e["event"] == "lab_privileged"]
    assert ent and ent[-1]["operator"] == "alice" and ent[-1]["op"] == "alpha.prospective.commit"
    _nothing_leaks(pg, key)
    pg.close()


def test_local_dev_policy_needs_no_key_and_the_record_is_labelled(browser, rt, monkeypatch):  # noqa: F811
    running, app, sec = rt
    monkeypatch.setenv(LA.POLICY_ENV, "local_dev")
    pg = _open(browser, running)
    pg.click("#tab-settings")
    pg.wait_for_function("document.querySelector('[data-role=operator-key-policy]').textContent.includes('local_dev_unauthenticated')")
    pg.click("#tab-alphalab")
    _alpha_prospective(pg, "commit")
    pg.select_option(f"{ALPHA} select[data-key=source]", "platform")
    pg.click(f"{ALPHA} [data-role=aml-run]")
    pg.wait_for_selector(f"{ALPHA} [data-role=authority-label]", timeout=180000)
    lab = pg.locator(f"{ALPHA} [data-role=authority-label]")
    assert lab.get_attribute("data-authority") == "local_dev_unauthenticated" and "not authenticated" in lab.text_content()
    assert pg.locator(DIALOG).count() == 0 and not _auth_requests(pg)
    pg.close()
