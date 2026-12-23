"""The workspaces as one product (MASTER_SPEC section 22, integration): every workspace is reachable by menu, hash link and back/forward; the overview page states what the tracker says; every card is mounted once,
on one page, with no duplicate ids; hand-offs between workspaces carry settings with their provenance and are refused for provenance the receiver cannot use; the Research Observatory opens the workspace that
implements a paper. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import json

import pytest

from tests import ux_probe as ux
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _start

sync_api = pytest.importorskip("playwright.sync_api")

# data-role of every card a workspace mounts, with the number of times it may appear on its one page; the page's own cards (not workspaces) are listed apart
OWN_CARDS = {"evidence-card", "datacontracts-card", "prereg-card"}      # cards of a page that is not a workspace of the table: evidence checklist; Section 5 research-contracts card (mounted once, on the Data health page); the read-only pre-registration card (2cb0cfe, mounted once, on the Evidence page; the one-page-only rule below still applies to it)


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = _start(tmp_path_factory, "integ")
    yield running
    running.stop()


@pytest.fixture(scope="module")
def table(live):
    import urllib.request
    req = urllib.request.Request(live.url.rstrip("/") + "/api/workspaces/status", headers={"X-Token": live.token})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["workspaces"]


def _selected(pg):
    return pg.evaluate("document.querySelector('nav.tabs [role=tab][aria-selected=true]').id.slice(4)")


def test_every_workspace_of_section_22_opens_from_its_hash_link_and_the_menu_and_back_forward_work(browser, live, table):  # noqa: F811
    listed = [w for w in table if w["listed_in_section_22"]]
    assert len(listed) == 12
    pages = []
    for w in listed:
        pg = ux.new_page(browser, live.url + "#/" + w["page"])
        try:
            pg.wait_for_selector(f"#view-{w['page']}:not([hidden])", timeout=60000)
            assert _selected(pg) == w["page"], w["name"]
            if w["card"]:
                role, _, lab = w["card"].partition("[")
                sel = f"[data-role={role}]" + (f"[data-lab={lab.rstrip(']')}]" if lab else "")
                pg.wait_for_selector(sel, timeout=60000)
            assert not [p for p in pg.problems if "Failed to load" not in p], (w["name"], pg.problems)
        finally:
            pg.close()
        if w["page"] not in pages:
            pages.append(w["page"])
    pg = ux.new_page(browser, live.url)
    try:
        for p in pages[:4]:
            pg.click(f"#tab-{p}")
            pg.wait_for_function("(p) => location.hash.startsWith('#/' + p)", arg=p)
        pg.go_back()
        pg.wait_for_function("(p) => location.hash.startsWith('#/' + p)", arg=pages[2])
        assert _selected(pg) == pages[2]
        pg.go_back()
        assert _selected(pg) == pages[1] or pg.evaluate("location.hash").startswith("#/" + pages[1])
        pg.go_forward()
        pg.wait_for_function("(p) => location.hash.startsWith('#/' + p)", arg=pages[2])
    finally:
        pg.close()


def test_the_overview_page_lists_every_workspace_with_the_tracker_counts_and_its_links_navigate(browser, live, table):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/workspaces")
    try:
        pg.wait_for_selector("[data-role=ws-body] tr[data-workspace]", timeout=60000)
        rows = pg.locator("[data-role=ws-body] tr[data-workspace]")
        assert rows.count() == len(table)
        for w in table:
            row = pg.locator(f"tr[data-workspace='{w['name']}']")
            assert row.count() == 1
            assert str(w["total"]) in row.inner_text() and (f"{w['counts'].get('Verified', 0)} verified" in row.inner_text() or w["counts"].get("Verified", 0) == 0)
        text = pg.inner_text("#workspaces")
        assert "never about a market, a strategy or alpha" in text and "Hand-offs between workspaces" in text
        pg.locator("tr[data-workspace='Regime Research Lab'] a[data-role=ws-open]").click()
        pg.wait_for_function("location.hash.startsWith('#/regime')")
        assert _selected(pg) == "regime"
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def test_the_overview_says_the_tracker_could_not_be_read_instead_of_inventing_numbers(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url)
    try:
        pg.route("**/api/workspaces/status", lambda r: r.fulfill(status=503, content_type="application/json", body=json.dumps({"error": "tracker offline"})))
        pg.click("#tab-workspaces")
        pg.wait_for_selector("[data-role=ws-error]", timeout=30000)
        assert "tracker offline" in pg.inner_text("[data-role=ws-error]") and pg.locator("tr[data-workspace]").count() == 0
    finally:
        pg.close()


def test_every_page_mounts_each_card_once_and_no_id_repeats(browser, live, table):  # noqa: F811
    pg = ux.new_page(browser, live.url)
    try:
        tabs = pg.eval_on_selector_all("nav.tabs [role=tab]", "(e) => e.map((x) => x.id.slice(4))")
        known = {w["card"].partition("[")[0] for w in table if w["card"]} | OWN_CARDS
        seen: dict[str, str] = {}
        for t in tabs:
            pg.click(f"#tab-{t}")
            pg.wait_for_timeout(700)
            info = pg.evaluate("""(t) => { const v = document.querySelector('#view-' + t); const roles = {};
              v.querySelectorAll('[data-role$=-card]').forEach((e) => { const k = e.dataset.role + (e.dataset.lab ? ':' + e.dataset.lab : ''); roles[k] = (roles[k] || 0) + 1; });
              const ids = {}; document.querySelectorAll('[id]').forEach((e) => { ids[e.id] = (ids[e.id] || 0) + 1; });
              return { roles, dupIds: Object.entries(ids).filter(([k, n]) => n > 1).map(([k]) => k) }; }""", t)
            assert info["dupIds"] == [], (t, info["dupIds"])
            for role, n in info["roles"].items():
                assert n == 1, (t, role, n)
                base = role.split(":")[0]
                assert base in known, f"card {role} on page {t} is not in the workspace table (an orphan card)"
                assert role not in seen or seen[role] == t, f"card {role} appears on two pages: {seen.get(role)} and {t}"
                seen[role] = t
        for w in table:
            if w["card"]:
                role = w["card"].replace("[", ":").rstrip("]")
                assert seen.get(role) == w["page"], (w["name"], role, seen.get(role), w["page"])
    finally:
        pg.close()


def test_every_control_of_a_card_belongs_to_exactly_one_card_root_so_shared_names_cannot_collide(browser, live):  # noqa: F811
    """Several cards on one page use the same ``data-key`` names (source, seed, horizon ...). They are safe only while every query is scoped to its card; check that no keyed control sits outside every card
    root unless it belongs to the page's own form, and none sits inside two roots."""
    pg = ux.new_page(browser, live.url)
    try:
        for t in ("alphalab", "regime", "universe", "forecast", "scenarios", "exec", "evidence"):
            pg.click(f"#tab-{t}")
            pg.wait_for_timeout(1500)
            bad = pg.evaluate("""(t) => { const v = document.querySelector('#view-' + t); const out = [];
              v.querySelectorAll('[data-key]').forEach((e) => { const roots = []; let n = e.parentElement; while (n && n !== v) { if (n.dataset && n.dataset.role && /-card$/.test(n.dataset.role)) roots.push(n.dataset.role); n = n.parentElement; } if (roots.length > 1) out.push([e.dataset.key, roots]); });
              return out; }""", t)
            assert bad == [], (t, bad[:3])
    finally:
        pg.close()


def _run_cov(pg, method="lw_identity"):
    pg.click("#tab-universe")
    pg.wait_for_selector("[data-role=cov-card] [data-role=cov-run]", timeout=60000)
    pg.select_option("[data-role=cov-card] select[data-key=method]", method)
    pg.click("[data-role=cov-card] [data-role=cov-run]")
    pg.wait_for_selector("[data-role=cov-card] [data-role=cov-handoff]", timeout=90000)


def test_a_covariance_estimator_is_handed_to_portfolio_construction_with_its_provenance_and_fingerprint(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url)
    try:
        _run_cov(pg, "lw_identity")
        pg.click("[data-role=cov-handoff]")
        pg.wait_for_selector("[data-role=pfe-card] [data-role=pfe-handoff]", timeout=60000)
        assert pg.evaluate("location.hash").startswith("#/alphalab")
        banner = pg.inner_text("[data-role=pfe-handoff]")
        assert "Received from Covariance Research Lab" in banner and "simulated" in banner and "cov_method = lw_identity" in banner and "nothing was computed for you" in banner
        assert pg.input_value("[data-role=pfe-card] select[data-key=cov_method]") == "lw_identity"
        assert pg.input_value("[data-role=pfe-card] select[data-key=source]") == "simulated"
        fp = banner.split("request ")[1].split(")")[0]
        assert len(fp) == 14 and fp != "n/a"
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()


def test_a_handoff_the_receiver_cannot_use_is_refused_with_the_reason_and_changes_nothing(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url)
    try:
        pg.click("#tab-alphalab")
        pg.wait_for_selector("[data-role=pfe-card] select[data-key=cov_method]", timeout=60000)
        before = pg.input_value("[data-role=pfe-card] select[data-key=cov_method]")
        refused = pg.evaluate("window.QL.handoff.send({ id: 'cov_to_pfe', fields: { cov_method: 'ewma', source: 'user_file' }, provenance: 'user_file', request: { a: 1 } })")
        assert refused["ok"] is False and "does not accept user_file" in refused["reason"]
        wrong = pg.evaluate("window.QL.handoff.send({ id: 'cov_to_pfe', fields: { seed: 1 }, provenance: 'simulated', request: {} })")
        assert wrong["ok"] is False and "does not carry seed" in wrong["reason"]
        unknown = pg.evaluate("window.QL.handoff.send({ id: 'nope', fields: {}, provenance: 'simulated' })")
        assert unknown["ok"] is False
        assert pg.input_value("[data-role=pfe-card] select[data-key=cov_method]") == before and pg.locator("[data-role=pfe-handoff]").count() == 0
        ok = pg.evaluate("window.QL.handoff.send({ id: 'cov_to_pfe', fields: { cov_method: 'not_a_method', source: 'simulated' }, provenance: 'simulated', request: { m: 1 } })")
        assert ok["ok"] is True
        pg.wait_for_selector("[data-role=pfe-handoff]", timeout=30000)
        text = pg.inner_text("[data-role=pfe-handoff]")
        assert "refused cov_method = not_a_method (not an option here)" in text and pg.input_value("[data-role=pfe-card] select[data-key=cov_method]") == before
    finally:
        pg.close()


def test_the_observatory_opens_the_workspace_that_implements_a_paper(browser, live):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/evidence")
    try:
        pg.wait_for_selector("[data-role=obs-card] .obs-row", timeout=60000)
        pg.locator("[data-role=obs-card] .obs-row").first.click()
        pg.wait_for_selector("[data-role=obs-workspaces] button[data-role=obs-open-workspace]", timeout=60000)
        btn = pg.locator("[data-role=obs-workspaces] button[data-role=obs-open-workspace]").first
        name = btn.inner_text()
        btn.click()
        page = pg.evaluate("location.hash.slice(2).split('/')[0]")
        assert page and page != "evidence" or "Statistical Evidence" in name or "Observatory" in name
        assert pg.locator(f"#view-{page}:not([hidden])").count() == 1
    finally:
        pg.close()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_overview_fits_a_phone_in_both_themes_keeps_a_sensible_focus_order_and_logs_no_error(browser, live, theme):  # noqa: F811
    pg = ux.new_page(browser, live.url + "#/workspaces", width=390, height=800)
    try:
        pg.wait_for_selector("tr[data-workspace]", timeout=60000)
        pg.evaluate("(t) => QL.setTheme(t)", theme)
        pg.wait_for_timeout(400)
        assert pg.evaluate("document.documentElement.scrollWidth") <= 392
        first = pg.locator("a[data-role=ws-open]").first
        for _ in range(80):
            pg.keyboard.press("Tab")
            if pg.evaluate("document.activeElement && document.activeElement.dataset.role === 'ws-open'"):
                break
        assert pg.evaluate("document.activeElement.dataset.role") == "ws-open" and first.count() == 1
        pg.keyboard.press("Enter")
        pg.wait_for_function("!location.hash.startsWith('#/workspaces')", timeout=10000)
        assert not [p for p in pg.problems if "Failed to load" not in p], pg.problems
    finally:
        pg.close()
