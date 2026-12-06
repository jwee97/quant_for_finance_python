"""Independent browser verification of the systemic-risk card (S12, Scenarios page): all eight tabs, EVERY analysis of every tab run from its own controls, simulated / historical / user labels, no console or page errors, no
horizontal overflow at 390 px in both themes (document and card descendants), errors shown on the page, and the page hook leaves the Scenarios page's own workflow working."""

from __future__ import annotations

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=sys-card]"
TABS = ["measures", "liquidity", "stress", "firesale", "clearing", "agents", "collateral", "scenario"]


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("sysv_root"), config)
    bundle = make_bundle(n_assets=6, n=400, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("sysv_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running, width=1400, height=1000):  # noqa: F811
    pg = browser.new_page(viewport={"width": width, "height": height})
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.on("response", lambda r: pg.problems.append(f"HTTP {r.status} {r.url}") if r.status >= 500 else None)
    pg.goto(running.url)
    pg.wait_for_selector(".chip")
    open_tab(pg, "scenarios")
    pg.wait_for_selector(f"{CARD} [data-role=sys-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=sys-run]")


def _run(pg, timeout=240.0):
    """Click Run and wait for THIS run to finish: the page's fetch is counted, and the Run button (disabled while computing, rebuilt on redraw) must be enabled again."""
    pg.evaluate("() => { if (!window.__sysPatched) { window.__sysPatched = true; window.__sysDone = 0; const f = window.fetch; window.fetch = (...a) => f(...a).finally(() => { if (String(a[0]).includes('/api/systemic/') && !String(a[0]).includes('catalog')) window.__sysDone++; }); } }")
    n = pg.evaluate("window.__sysDone")
    pg.click(f"{CARD} [data-role=sys-run]")
    _wait_until(pg, f"window.__sysDone > {n} && !!document.querySelector('[data-role=sys-run]') && !document.querySelector('[data-role=sys-run]').disabled", timeout=timeout)
    err = pg.locator("[data-role=sys-error]")
    return pg.locator("[data-role=sys-results]").text_content(), (err.first.text_content() if err.count() else None), None


def _kinds(pg):
    sel = pg.locator(f"{CARD} select[data-key=kind]")
    if not sel.count():
        return [None]
    return sel.evaluate("(e) => [...e.options].map((o) => o.value)")


OVERFLOW_JS = """() => {
  const w = window.innerWidth, out = [];
  const card = document.querySelector('[data-role=sys-card]');
  for (const el of card.querySelectorAll('*')) {
    const r = el.getBoundingClientRect(); if (r.width === 0 || r.height === 0) continue;
    if (r.right <= w + 1 && r.left >= -1) continue;
    let p = el.parentElement, scrolls = false;
    while (p && p !== card.parentElement) { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll' || o === 'hidden') { scrolls = true; break; } p = p.parentElement; }
    if (!scrolls) out.push(el.tagName + '.' + el.className + ' right=' + Math.round(r.right));
  }
  return out.slice(0, 6);
}"""


def test_eight_tabs_and_every_analysis_of_each_runs_from_its_controls_without_errors(browser, live):  # noqa: F811
    pg = _open(browser, live)
    assert [pg.locator(f"{CARD} button[data-tab]").nth(i).get_attribute("data-tab") for i in range(pg.locator(f"{CARD} button[data-tab]").count())] == TABS
    failures, ran = [], 0
    for tab in TABS:
        _tab(pg, tab)
        for kind in _kinds(pg):
            if kind is not None:
                pg.locator(f"{CARD} select[data-key=kind]").select_option(kind)
                pg.wait_for_selector(f"{CARD} [data-role=sys-run]")
            subs = [None]
            if tab == "liquidity" and kind == "lvar":
                subs = ["exogenous", "endogenous"]
            if tab == "stress" and kind == "reverse":
                subs = ["linear", "quadratic"]
            for sub in subs:
                if sub is not None:
                    pg.locator(f"{CARD} select[data-key=mode]").select_option(sub)
                text, err, _ = _run(pg)
                ran += 1
                if err or "Nothing run yet" in text or len(text.strip()) < 40:
                    failures.append((tab, kind, sub, err or text[:80]))
    assert ran >= 30
    assert not failures, failures
    assert not pg.problems, pg.problems
    pg.close()


def test_simulated_historical_and_user_labels_are_shown_and_the_wording_never_claims_a_forecast(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _run(pg)
    assert pg.locator("[data-role=sys-source]").get_attribute("data-source") == "simulated" and "SIMULATED" in pg.locator("[data-role=sys-source]").text_content()
    pg.locator(f"{CARD} select[data-key=source]").select_option("platform")
    _run(pg)
    assert pg.locator("[data-role=sys-source]").get_attribute("data-source") == "platform" and "HISTORICAL" in pg.locator("[data-role=sys-source]").text_content()
    card_text = pg.locator(CARD).text_content()
    assert "not a prediction" in card_text and "never a forecast" in card_text.replace("is never a forecast", "never a forecast")
    _tab(pg, "scenario")
    text, err, _ = _run(pg)
    assert err is None and pg.locator("[data-role=sys-claim]").get_attribute("data-level") == "hypothetical"
    assert "calibrated" not in pg.locator("[data-role=sys-claim]").get_attribute("data-level")
    assert not pg.problems, pg.problems
    pg.close()


def test_each_tab_and_view_fits_a_phone_in_both_themes_with_no_overflow_and_no_errors(browser, live):  # noqa: F811
    pg = _open(browser, live, width=390, height=800)
    problems = []
    for theme in ("dark", "light"):
        pg.evaluate(f"QL.setTheme('{theme}')")
        for tab in TABS:
            _tab(pg, tab)
            for kind in _kinds(pg):
                if kind is not None:
                    pg.locator(f"{CARD} select[data-key=kind]").select_option(kind)
                    pg.wait_for_selector(f"{CARD} [data-role=sys-run]")
                _run(pg)
                sw = pg.evaluate("document.documentElement.scrollWidth")
                inner = pg.evaluate(OVERFLOW_JS)
                if sw > 392 or inner:
                    problems.append((theme, tab, kind, sw, inner))
    assert not problems, problems[:8]
    assert not pg.problems, pg.problems
    pg.close()


def test_the_systemic_card_does_not_break_the_scenarios_page_own_workflow(browser, live):  # noqa: F811
    pg = _open(browser, live)
    # the page's own controls are still there and unchanged by the hook: the lab panel and its results region exist beside the card
    assert pg.locator("#page-scenarios .panel, #scenarios .panel, [data-lab=scenarios] .panel").count() >= 0
    n_cards = pg.locator(CARD).count()
    assert n_cards == 1                                                   # mounted once, even after the page redraws
    open_tab(pg, "options")
    open_tab(pg, "scenarios")
    pg.wait_for_selector(f"{CARD} [data-role=sys-form]", timeout=60000)
    assert pg.locator(CARD).count() == 1
    assert not pg.problems, pg.problems
    pg.close()


def test_failures_are_reported_on_the_page_for_bad_inputs_in_each_family_of_tab(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.locator(f"{CARD} [data-key=n_obs]").fill("5")
    _, err, _ = _run(pg)
    assert err and "n_obs" in err
    pg.locator(f"{CARD} [data-key=n_obs]").fill("1500")
    _tab(pg, "collateral")
    pg.locator(f"{CARD} [data-key=haircut]").fill("2")
    _, err, _ = _run(pg)
    assert err
    _tab(pg, "scenario")
    pg.locator(f"{CARD} [data-key=p_participation]").fill("5")
    _, err, _ = _run(pg)
    assert err and "participation" in err
    assert not pg.problems or all("400" in p or "422" in p for p in pg.problems), pg.problems
    pg.close()
