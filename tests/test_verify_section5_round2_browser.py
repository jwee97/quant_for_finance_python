"""Round-2 independent browser verification (run ALONE on the shared box): request sequencing on BOTH section-5 cards with crafted responses (a slow earlier success/error never overwrites a later result or a
pending spinner; a tool switch drops the in-flight response), every contract sample and every tool of every data-health card at 390 px (page overflow and per-card bounding boxes), no page errors."""
from __future__ import annotations

import json

import pytest

from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start, _wait_until

pytest.importorskip("playwright.sync_api")
DC = "[data-role=datacontracts-card] "
DL = "[data-role=datalayer-card] "
CARDS = {"contracts": (DC, "[data-role=datacontracts-run]", "[data-role=datacontracts-out]", "units", "**/api/datacontracts/units"),
         "layer": (DL, "[data-role=datalayer-run]", "[data-role=datalayer-out]", "stream", "**/api/data/layer/stream")}


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = _start(tmp_path_factory, "verify5r2")
    yield running
    running.stop()


def _go(browser, live, w=1400, h=1000):  # noqa: F811
    page = _open(browser, live, w, h)
    open_tab(page, "datahealth")
    page.wait_for_selector(DC + "select[data-key=tool]", timeout=60000)
    page.wait_for_selector(DL + "select[data-key=tool]", timeout=60000)
    return page


def _setup(pg, which):
    card, run, out, tool, route = CARDS[which]
    pg.select_option(card + "select[data-key=tool]", tool)
    return card, run, out, route


def _crafted(pg, route, plan):
    """plan: list of (delay_ms, status, payload) used in request order."""
    state = {"n": 0}

    def handler(r):
        i = state["n"]
        state["n"] += 1
        delay, status, payload = plan[min(i, len(plan) - 1)]
        if delay:
            pg.wait_for_timeout(delay)
        r.fulfill(status=status, content_type="application/json", body=json.dumps(payload))
    pg.route(route, handler)
    return state


OKA = {"marker": "SLOW_FIRST_RESULT"}
OKB = {"marker": "FAST_SECOND_RESULT"}


@pytest.mark.parametrize("which", ["contracts", "layer"])
def test_slow_earlier_success_never_overwrites_a_later_success(browser, live, which):  # noqa: F811
    pg = _go(browser, live)
    try:
        card, run, out, route = _setup(pg, which)
        _crafted(pg, route, [(2500, 200, OKA), (0, 200, OKB)])
        pg.click(card + run)
        pg.click(card + run)
        _wait_until(pg, f"document.querySelector('{card}{out}').textContent.includes('FAST_SECOND_RESULT')", 20)
        pg.wait_for_timeout(3500)
        txt = pg.inner_text(card + out)
        assert "FAST_SECOND_RESULT" in txt and "SLOW_FIRST_RESULT" not in txt and "Working" not in txt
        assert not [p for p in pg.problems if "pageerror" in p]
    finally:
        pg.close()


@pytest.mark.parametrize("which", ["contracts", "layer"])
def test_earlier_response_does_not_replace_a_pending_spinner(browser, live, which):  # noqa: F811
    pg = _go(browser, live)
    try:
        card, run, out, route = _setup(pg, which)
        _crafted(pg, route, [(600, 200, OKA), (4500, 200, OKB)])
        pg.click(card + run)
        pg.click(card + run)
        pg.wait_for_timeout(2200)                                               # the first (earlier) response has arrived, the second is still pending
        txt = pg.inner_text(card + out)
        assert "SLOW_FIRST_RESULT" not in txt and "Working" in txt
        _wait_until(pg, f"document.querySelector('{card}{out}').textContent.includes('FAST_SECOND_RESULT')", 20)
    finally:
        pg.close()


@pytest.mark.parametrize("which", ["contracts", "layer"])
def test_slow_earlier_error_never_overwrites_a_later_success_and_vice_versa(browser, live, which):  # noqa: F811
    pg = _go(browser, live)
    try:
        card, run, out, route = _setup(pg, which)
        _crafted(pg, route, [(2500, 400, {"error": "OLD_ERROR_TEXT"}), (0, 200, OKB)])
        pg.click(card + run)
        pg.click(card + run)
        _wait_until(pg, f"document.querySelector('{card}{out}').textContent.includes('FAST_SECOND_RESULT')", 20)
        pg.wait_for_timeout(3500)
        txt = pg.inner_text(card + out)
        assert "FAST_SECOND_RESULT" in txt and "OLD_ERROR_TEXT" not in txt
        assert pg.locator(card + ".banner.err").count() == 0
        pg.unroute(route)
        _crafted(pg, route, [(2500, 200, OKA), (0, 400, {"error": "LATER_ERROR_TEXT"})])
        pg.click(card + run)
        pg.click(card + run)
        _wait_until(pg, f"document.querySelector('{card}{out}').textContent.includes('LATER_ERROR_TEXT')", 20)
        pg.wait_for_timeout(3500)
        txt = pg.inner_text(card + out)
        assert "LATER_ERROR_TEXT" in txt and "SLOW_FIRST_RESULT" not in txt
    finally:
        pg.close()


@pytest.mark.parametrize("which", ["contracts", "layer"])
def test_switching_tool_drops_the_inflight_response(browser, live, which):  # noqa: F811
    pg = _go(browser, live)
    try:
        card, run, out, route = _setup(pg, which)
        _crafted(pg, route, [(2500, 200, OKA)])
        pg.click(card + run)
        other = "calendar" if which == "contracts" else "quality"
        pg.select_option(card + "select[data-key=tool]", other)
        pg.wait_for_timeout(3800)
        txt = pg.inner_text(card + out)
        assert "SLOW_FIRST_RESULT" not in txt and "Working" not in txt
        pg.select_option(card + "select[data-key=tool]", CARDS[which][3])            # coming back must not resurrect it either
        pg.wait_for_timeout(500)
        assert "SLOW_FIRST_RESULT" not in pg.inner_text(card + out)
    finally:
        pg.close()


def _overflow(pg):
    return pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")


def _cards_inside_viewport(pg):
    bad = pg.evaluate("""() => { const W = document.documentElement.clientWidth; const out = [];
        for (const el of document.querySelectorAll('#datahealth .card, #datahealth .stack, #datahealth ul, #datahealth table, #datahealth pre')) { const r = el.getBoundingClientRect();
          if (r.width > 0 && r.right > W + 1) { let p = el.parentElement, scroll = false; while (p && p.id !== 'datahealth') { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll') scroll = true; p = p.parentElement; }
            if (!scroll) out.push(el.tagName + '.' + el.className + ' right=' + Math.round(r.right)); } } return out; }""")
    return bad


CONTRACT_NAMES = ["DataSnapshot", "FeatureSet", "MarketState", "AlphaForecast", "DistributionForecast", "RiskForecast", "ResearchEvidence", "PortfolioDecision", "ExecutionPlan", "RealisedOutcome", "ModelArtifact", "ExperimentManifest"]


def test_every_contract_sample_validates_and_fits_390_px(browser, live):  # noqa: F811
    pg = _go(browser, live, 390, 800)
    try:
        bad, wide = [], []
        for n in CONTRACT_NAMES:
            pg.select_option(DC + "select[data-key=contract]", n)
            pg.click(DC + "[data-role=datacontracts-run]")
            _wait_until(pg, "(document.querySelector('[data-role=datacontracts-card] [data-role=datacontracts-out]').textContent.length > 0) && !document.querySelector('[data-role=datacontracts-card] [data-role=datacontracts-out]').textContent.includes('Working')", 30)
            if f"{n} is valid" not in pg.inner_text(DC + "[data-role=datacontracts-out]"):
                bad.append(n)
            if _overflow(pg) > 1:
                wide.append(n)
        assert not bad and not wide, (bad, wide)
        assert not [p for p in pg.problems if "pageerror" in p]
    finally:
        pg.close()


@pytest.mark.parametrize("which,tools", [("contracts", ["validate", "universe", "fx", "units", "calendar", "provenance", "integrity"]),
                                         ("layer", ["bitemporal", "adjust", "delisting", "align", "pipeline", "stream", "quality"])])
def test_each_tool_of_each_card_fits_390_px_incl_cards_inside_the_viewport(browser, live, which, tools):  # noqa: F811
    pg = _go(browser, live, 390, 800)
    try:
        card, run, out, _tool, _route = CARDS[which]
        fails = []
        for t in tools:
            pg.select_option(card + "select[data-key=tool]", t)
            pg.click(card + run)
            _wait_until(pg, f"(document.querySelector('{card}{out}').textContent.length > 0) && !document.querySelector('{card}{out}').textContent.includes('Working')", 30)
            if _overflow(pg) > 1:
                fails.append((t, "page", _overflow(pg)))
            b = _cards_inside_viewport(pg)
            if b:
                fails.append((t, b[:3]))
        assert not fails, fails
        assert not [p for p in pg.problems if "pageerror" in p]
    finally:
        pg.close()


def test_long_unbroken_server_text_wraps_at_390_px_in_both_cards(browser, live):  # noqa: F811
    pg = _go(browser, live, 390, 800)
    try:
        for which in CARDS:
            card, run, out, route = _setup(pg, which)
            pg.unroute_all() if hasattr(pg, "unroute_all") else None
            _crafted(pg, route, [(0, 200, {"marker": "x" * 900, "blob": {"k" + str(i): "y" * 60 for i in range(12)}, "kind": "t"})])
            pg.click(card + run)
            _wait_until(pg, f"document.querySelector('{card}{out}').textContent.includes('xxxxxxxx')", 20)
            assert _overflow(pg) <= 1, (which, _overflow(pg))
    finally:
        pg.close()
