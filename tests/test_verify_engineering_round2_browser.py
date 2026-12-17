"""Round-2 browser verification (S22): hash routes of all 12 workspaces with back/forward and phone fit, duplicate ids / data-keys, the Workspaces tab and its unavailable state, the Covariance -> Portfolio hand-off,
Observatory paper -> workspace buttons, and the four recorded controls_follow gaps (are the controls wired?)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from tests import ux_probe as ux
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _start

sync_api = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]

WS = [("Alpha Lab", "alphalab", "[data-role=aml-card][data-lab=aml-alpha]"), ("Machine Learning Lab", "ml", "[data-role=aml-card][data-lab=aml-ml]"), ("Fundamentals Lab", "fundamentals", "#view-fundamentals"),
      ("Options and Volatility Lab", "options", "[data-role=ovl-card]"), ("Portfolio Construction Lab", "alphalab", "[data-role=pfe-card]"), ("Covariance Research Lab", "universe", "[data-role=cov-card]"),
      ("Regime Research Lab", "regime", "[data-role=regime-bayes-card]"), ("Market Microstructure Lab", "exec", "[data-role=micro-card]"), ("Systemic Risk Lab", "scenarios", "[data-role=sys-card]"),
      ("Statistical Evidence Lab", "evidence", "[data-role=sequential-card]"), ("Mathematical Research Lab", "modelcompare", "[data-role=mathlib-card]"), ("Research Observatory", "evidence", "[data-role=obs-card]")]


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    run = _start(tmp_path_factory, "r2b")
    yield run
    run.stop()


def test_every_one_of_the_12_workspaces_opens_from_its_hash_link_and_back_forward_walk_the_history(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url)
    try:
        visited = []
        for name, page, card in WS:
            pg.goto(live.url + f"#/{page}")
            pg.reload()
            pg.wait_for_selector(f"#view-{page}:not([hidden])", timeout=60000)
            pg.wait_for_selector(card, state="attached", timeout=60000)
            assert pg.locator(f"#view-{page}:not([hidden])").count() == 1, name
            assert pg.evaluate("document.querySelector('#tab-" + page + "').getAttribute('aria-selected')") == "true", name
            visited.append(page)
        # walk the in-app history: click through four pages, go back three times, forward once
        seq = ["alphalab", "ml", "options", "regime"]
        for p in seq:
            pg.click(f"#tab-{p}")
            pg.wait_for_selector(f"#view-{p}:not([hidden])", timeout=30000)
        for expect in ("options", "ml", "alphalab"):
            pg.go_back()
            pg.wait_for_selector(f"#view-{expect}:not([hidden])", timeout=30000)
            assert pg.evaluate("location.hash").startswith(f"#/{expect}")
        pg.go_forward()
        pg.wait_for_selector("#view-ml:not([hidden])", timeout=30000)
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def test_every_workspace_page_fits_a_390px_phone_in_both_themes(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url, width=390, height=800)
    try:
        worst = {}
        for page in sorted({p for _, p, _ in WS} | {"workspaces"}):
            for theme in ("light", "dark"):
                pg.evaluate("(t) => QL.setTheme(t)", theme)
                pg.goto(live.url + f"#/{page}")
                pg.wait_for_selector(f"#view-{page}:not([hidden])", timeout=60000)
                pg.wait_for_timeout(1500)
                worst[(page, theme)] = pg.evaluate("document.documentElement.scrollWidth")
        print(worst)
        assert max(worst.values()) <= 392, {k: v for k, v in worst.items() if v > 392}
    finally:
        pg.close()


DUP = """() => { const ids = [...document.querySelectorAll('[id]')].map((e) => e.id); const dupIds = [...new Set(ids.filter((x, i) => ids.indexOf(x) !== i))];
  const roots = [...document.querySelectorAll('[data-role$=-card], [data-role=aml-card]')].filter((e) => e.offsetParent !== null);
  const nested = roots.filter((a) => roots.some((b) => b !== a && b.contains(a))).map((e) => e.dataset.role);
  const cards = roots.map((r) => ({ role: r.dataset.role + (r.dataset.lab ? '[' + r.dataset.lab + ']' : ''), keys: [...r.querySelectorAll('[data-key]')].filter((e) => e.offsetParent !== null).map((e) => e.dataset.key) }));
  const dupWithinCard = cards.map((c) => ({ role: c.role, dup: [...new Set(c.keys.filter((x, i) => c.keys.indexOf(x) !== i))] })).filter((c) => c.dup.length);
  const roleCounts = {}; for (const r of roots) roleCounts[r.dataset.role + (r.dataset.lab || '')] = (roleCounts[r.dataset.role + (r.dataset.lab || '')] || 0) + 1;
  const dupCards = Object.entries(roleCounts).filter(([, n]) => n > 1);
  const shared = {}; cards.forEach((c, i) => cards.forEach((d, j) => { if (j > i) { const s = c.keys.filter((k) => d.keys.includes(k)); if (s.length) shared[c.role + ' & ' + d.role] = [...new Set(s)]; } }));
  return { dupIds, nested, dupWithinCard, dupCards, shared, ncards: roots.length }; }"""


def test_no_duplicate_ids_cards_or_data_keys_inside_a_card_and_shared_keys_across_cards_are_reported(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url)
    try:
        report = {}
        for page in sorted({p for _, p, _ in WS}):
            pg.goto(live.url + f"#/{page}")
            pg.wait_for_selector(f"#view-{page}:not([hidden])", timeout=60000)
            pg.wait_for_timeout(2500)
            report[page] = pg.evaluate(DUP)
        print(json.dumps(report, indent=1))
        for page, r in report.items():
            assert not r["dupIds"], (page, r["dupIds"])
            assert not r["nested"], (page, r["nested"])
            assert not r["dupCards"], (page, r["dupCards"])
            assert not r["dupWithinCard"], (page, r["dupWithinCard"])
        # a page with two card roots whose controls share a data-key is a hazard for any page-level selector: report which, require that each root still scopes its own (checked by the run tests)
        assert report["alphalab"]["ncards"] >= 2
    finally:
        pg.close()


def test_the_workspaces_tab_shows_the_tracker_counts_and_an_unavailable_state(browser, live):  # noqa: F811
    rows = list(csv.DictReader(open(ROOT / "tracking" / "requirements.csv", newline="", encoding="utf-8")))
    pg = ux.new_page(browser, live.url + "#/workspaces")
    try:
        pg.wait_for_selector("tr[data-workspace]", timeout=60000)
        n = pg.locator("tr[data-workspace]").count()
        listed = pg.locator("tr[data-workspace][data-listed=true]").count()
        assert n == 16 and listed == 12, (n, listed)
        from src.webapp import workspaces_api as wa
        for name, tab, card, sections, doc, _ in wa.WORKSPACES:
            mine = [r for r in rows if any(r["id"].startswith(s + ".") for s in sections)]
            ver = sum(r["status"] in ("Verified", "Existing — verified") for r in mine)
            cells = pg.locator(f"tr[data-workspace='{name}'] td").all_inner_texts()
            assert cells[2] == str(len(mine)) and cells[3] == str(ver), (name, cells, len(mine), ver)
            for st, c in Counter(r["status"] for r in mine).items():
                assert str(c) in cells[4], (name, st, c, cells[4])
        text = pg.inner_text("[data-role=ws-body]")
        assert f"{len(rows)} rows" in text
        # unavailable
        pg2 = ux.new_page(browser, live.url)
        pg2.route("**/api/workspaces/status", lambda r: r.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "MARKER-WS-DOWN"})))
        pg2.goto(live.url + "#/workspaces")
        pg2.reload()
        pg2.wait_for_selector("[data-role=ws-error]", timeout=30000)
        assert "MARKER-WS-DOWN" in pg2.inner_text("[data-role=ws-error]") and pg2.locator("tr[data-workspace]").count() == 0
        pg2.close()
        pg3 = ux.new_page(browser, live.url)
        def noreadable(route):
            body = route.fetch().json()
            d = body.get("data", body)
            d["tracker_rows"], d["tracker_digest"] = None, None
            for w in d["workspaces"]:
                w.update({"total": None, "verified": None, "counts": {}})
            body.setdefault("warnings", []).append("the project tracker could not be read (OSError): no status is shown")
            route.fulfill(response=route.fetch(), body=json.dumps(body))
        pg3.route("**/api/workspaces/status", noreadable)
        pg3.goto(live.url + "#/workspaces"); pg3.reload()
        pg3.wait_for_selector("tr[data-workspace]", timeout=30000)
        t3 = pg3.inner_text("[data-role=ws-body]")
        assert "n/a" in t3 and "tracker could not be read" in t3
        pg3.close()
    finally:
        pg.close()


def test_the_covariance_handoff_carries_method_source_and_the_fingerprint_of_the_request_and_refuses_user_file(browser, live):  # noqa: F811
    ws = ux.WORKSPACES["Covariance Research Lab"]
    pg = ux.new_page(browser, live.url)
    try:
        ux.open_workspace(pg, ws)
        n0 = pg.evaluate("window.__fetches.length")
        pg.click(f"{ws.card} {ws.run}")
        ux.wait_settled(pg, ws, 90)
        body = pg.evaluate("(n) => window.__fetches.slice(n).filter((x) => x.method === 'POST' && x.body).map((x) => x.body)", n0)
        posted = json.loads(body[-1])
        btn = pg.locator("[data-role=cov-handoff]")
        assert btn.count() == 1
        method_shown = pg.evaluate("document.querySelector('[data-role=cov-card]').textContent")
        btn.click()
        pg.wait_for_selector("[data-role=pfe-handoff]", timeout=30000)
        banner = pg.inner_text("[data-role=pfe-handoff]")
        fp = pg.evaluate("(b) => QL.handoff.fingerprint(JSON.parse(b))", body[-1])
        assert fp in banner, (fp, banner)
        assert "Settings only" in banner and "simulated" in banner
        assert pg.evaluate("location.hash").startswith("#/alphalab")
        sel = pg.input_value("[data-role=pfe-card] select[data-key=cov_method]")
        print("posted", posted, "received method", sel, "|", banner)
        assert f"cov_method = {sel}" in banner or "refused" in banner
        # a different request gives a different fingerprint; the same request the same one (canonical key order)
        a = pg.evaluate("QL.handoff.fingerprint({a:1,b:[1,2]})"); b = pg.evaluate("QL.handoff.fingerprint({b:[1,2],a:1})"); c = pg.evaluate("QL.handoff.fingerprint({a:2,b:[1,2]})")
        assert a == b and a != c
        r = pg.evaluate("QL.handoff.send({id:'cov_to_pfe', fields:{cov_method:'ewma', source:'user_file'}, provenance:'user_file', request:{}})")
        assert r["ok"] is False and "user_file" in r["reason"] and len(r["reason"]) > 30
    finally:
        pg.close()


def test_the_observatory_paper_buttons_open_the_workspace_of_each_cited_section_and_nothing_else(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/evidence")
    try:
        pg.wait_for_selector("[data-role=obs-card] .obs-row", timeout=60000)
        opened = []
        for i in range(6):
            pg.goto(live.url + "#/evidence"); pg.reload()
            pg.wait_for_selector("[data-role=obs-card] .obs-row", timeout=60000)
            pg.locator("[data-role=obs-card] .obs-row").nth(i).click()
            try:
                pg.wait_for_selector("[data-role=obs-workspaces]", timeout=15000)
            except Exception:      # noqa: BLE001
                continue
            pg.wait_for_timeout(800)
            btns = pg.locator("[data-role=obs-workspaces] button[data-role=obs-open-workspace]")
            for k in range(btns.count()):
                label = btns.nth(k).inner_text()
                sec = int(label.rsplit("section", 1)[1].strip(" )"))
                btns.nth(k).click()
                pg.wait_for_timeout(400)
                page = pg.evaluate("location.hash.slice(2).split('?')[0]")
                from src.webapp import workspaces_api as wa
                exp = next((w[1] for w in wa.WORKSPACES if f"S{sec:02d}" in w[3]), None)
                opened.append((label, page, exp))
                assert page == exp, (label, page, exp)
                assert pg.locator(f"#view-{page}:not([hidden])").count() == 1
                pg.go_back(); pg.wait_for_selector("[data-role=obs-card]", timeout=30000)
                pg.wait_for_selector("[data-role=obs-workspaces]", timeout=15000)
        print(opened)
        assert opened, "no Observatory record offered a workspace button"
    finally:
        pg.close()


CONTROLS = {"Fundamentals Lab": ["analysis"], "Regime Research Lab": ["mode"], "Market Microstructure Lab": ["mu", "self", "cross", "statePeriod", "stateScale", "factor", "view"], "Mathematical Research Lab": ["area"]}


@pytest.mark.parametrize("name", list(CONTROLS))
def test_the_four_recorded_controls_follow_gaps_are_wired_or_broken(browser, live, name, tmp_path_factory):  # noqa: F811
    ws = ux.WORKSPACES[name]
    url = live.url
    if ws.app == "fundamentals":
        from src.webapp import server
        from tests.test_fund_api import make_app
        run = server.start(make_app(tmp_path_factory.mktemp("r2fund")), "127.0.0.1", 0)
        url = run.url
    pg = ux.new_page(browser, url)
    out = {}
    try:
        ux.open_workspace(pg, ws)
        n0 = pg.evaluate("window.__fetches.length")
        pg.click(f"{ws.card} {ws.run}"); ux.wait_settled(pg, ws, 90)
        def last_body(n):
            posts = pg.evaluate("(n) => window.__fetches.slice(n).filter((x) => x.method === 'POST' && x.body && !x.url.includes('/api/jobs')).map((x) => x.body)", n)
            return json.loads(posts[-1]) if posts else None
        prev = last_body(n0)
        for key in CONTROLS[name]:
            info = pg.evaluate("""([card, key]) => { const e = [...document.querySelector(card).querySelectorAll('input, select')].find((x) => x.dataset.key === key && x.offsetParent !== null);
              if (!e) return null; return { tag: e.tagName, type: e.type, value: e.value, options: e.tagName === 'SELECT' ? [...e.options].map((o) => o.value) : null, checked: e.checked }; }""", [ws.card, key])
            if info is None:
                out[key] = "control not visible"
                continue
            if info["tag"] == "SELECT":
                new = next((o for o in info["options"] if o != info["value"] and o), None)
            elif info["type"] == "checkbox":
                new = not info["checked"]
            else:
                new = round(float(info["value"] or 1) * 0.7 + 0.01, 4)
            if new is None:
                out[key] = "no alternative option"
                continue
            pg.evaluate("""([card, key, v, kind]) => { const e = [...document.querySelector(card).querySelectorAll('input, select')].find((x) => x.dataset.key === key && x.offsetParent !== null);
              if (kind === 'checkbox') { e.click(); return; } const set = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(e), 'value').set; set.call(e, String(v)); e.dispatchEvent(new Event('input', {bubbles: true})); e.dispatchEvent(new Event('change', {bubbles: true})); }""",
                        [ws.card, key, new, "checkbox" if info["type"] == "checkbox" else "v"])
            n1 = pg.evaluate("window.__fetches.length")
            pg.click(f"{ws.card} {ws.run}"); ux.wait_settled(pg, ws, 90)
            body = last_body(n1)
            if body is None:
                out[key] = "no request sent after the change"
            elif body != prev:
                diff = {k: body.get(k) for k in set(body) | set(prev or {}) if body.get(k) != (prev or {}).get(k)}
                out[key] = f"wired: request changed {json.dumps(diff, default=str)[:140]}"
                prev = body
            else:
                out[key] = "BROKEN: request identical"
        print(name, json.dumps(out, indent=1))
        assert not [k for k, v in out.items() if v.startswith("BROKEN") or v.startswith("no request")], out
    finally:
        pg.close()
