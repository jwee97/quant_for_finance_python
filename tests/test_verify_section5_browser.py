"""Independent browser verification of the research-contracts card and the data-layer card (S5 UI): loading / error / empty states, request content follows the controls, a slow earlier response must not overwrite a later result, 390 px fit in every tool and state, no uncaught page errors. Run alone (shared box)."""
from __future__ import annotations

import json

import pytest

from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start, _wait_until

pytest.importorskip("playwright.sync_api")
CARD = "[data-role=datacontracts-card] "
OUT = "[data-role=datacontracts-out]"
TOOLS = ["validate", "universe", "fx", "units", "calendar", "provenance", "integrity"]


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = _start(tmp_path_factory, "verify5")
    yield running
    running.stop()


def _go(browser, live, w=1400, h=1000):  # noqa: F811
    page = _open(browser, live, w, h)
    open_tab(page, "datahealth")
    page.wait_for_selector(CARD + "select[data-key=tool]", timeout=60000)
    return page


def _done(pg, timeout=30):
    _wait_until(pg, f"(document.querySelector('{OUT}').textContent.length > 0) && !document.querySelector('{OUT}').textContent.includes('Working')", timeout)
    return pg.inner_text(CARD + OUT)


def _run(pg, button="datacontracts-run"):
    pg.click(CARD + f"[data-role={button}]")
    return _done(pg)


def _own_problems(pg):
    return [p for p in pg.problems if "pageerror" in p or ("console error" in p and "Failed to load resource" not in p)]


def test_loading_state_then_result_and_empty_start(browser, live):  # noqa: F811
    pg = _go(browser, live)
    try:
        assert pg.inner_text(CARD + OUT).strip() == ""                       # before any run the output area is empty, not an error
        pg.route("**/api/datacontracts/units", lambda route: (pg.wait_for_timeout(1200), route.continue_()))
        pg.select_option(CARD + "select[data-key=tool]", "units")
        pg.click(CARD + "[data-role=datacontracts-run]")
        _wait_until(pg, f"document.querySelector('{OUT}').textContent.includes('Working')", 5)
        assert "converted" in _done(pg)
        assert not _own_problems(pg), pg.problems
    finally:
        pg.close()


def test_server_refusal_and_network_failure_are_shown_not_thrown(browser, live):  # noqa: F811
    pg = _go(browser, live)
    try:
        pg.select_option(CARD + "select[data-key=tool]", "units")
        pg.fill(CARD + "input[data-key=value]", "abc")
        out = _run(pg)
        assert out.strip() != ""                                              # an empty or invalid value gives a visible message
        pg.fill(CARD + "input[data-key=value]", "")
        out = _run(pg)
        assert out.strip() != "" and pg.locator(CARD + ".banner.err").count() >= 1
        pg.fill(CARD + "input[data-key=value]", "1")
        pg.route("**/api/datacontracts/units", lambda route: route.abort())
        out = _run(pg)
        assert pg.locator(CARD + ".banner.err").count() == 1 and "Working" not in out
        pg.unroute("**/api/datacontracts/units")
        pg.route("**/api/datacontracts/units", lambda route: route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "boom (ref abc)"})))
        out = _run(pg)
        assert "boom" in out and pg.locator(CARD + ".banner.err").count() == 1
        pg.unroute("**/api/datacontracts/units")
        pg.route("**/api/datacontracts/units", lambda route: route.fulfill(status=200, content_type="text/html", body="<html>not json</html>"))
        out = _run(pg)
        assert "unreadable" in out                                              # shared api(): a 200 with a non-JSON body is reported, not thrown
        assert not [p for p in pg.problems if "pageerror" in p], pg.problems
    finally:
        pg.close()


def test_controls_change_the_request(browser, live):  # noqa: F811
    pg = _go(browser, live)
    try:
        seen = []
        pg.on("request", lambda r: seen.append((r.url.split("/api/datacontracts/")[-1], json.loads(r.post_data or "null"))) if "/api/datacontracts/" in r.url and r.method == "POST" else None)
        pg.select_option(CARD + "select[data-key=tool]", "universe")
        pg.select_option(CARD + "select[data-key=as_known]", "decision")
        pg.select_option(CARD + "select[data-key=strict]", "true")
        pg.fill(CARD + "input[data-key=securities]", "AAA, ZZZ")
        pg.fill(CARD + "input[data-key=known_at]", "2020-07-15")
        _run(pg)
        route, body = seen[-1]
        assert route == "universe" and body["query"]["as_known"] == "decision" and body["query"]["strict"] is True and body["query"]["securities"] == ["AAA", "ZZZ"] and body["query"]["known_at"] == "2020-07-15"
        pg.select_option(CARD + "select[data-key=tool]", "fx")
        pg.select_option(CARD + "select[data-key=mode]", "refuse")
        pg.fill(CARD + "input[data-key=fresh]", "6")
        pg.fill(CARD + "input[data-key=base]", "EUR")
        _run(pg)
        route, body = seen[-1]
        assert route == "fx" and body["policy"] == {"mode": "refuse", "fresh_within_hours": 6, "max_age_hours": 120} and body["base"] == "EUR"
        pg.select_option(CARD + "select[data-key=tool]", "units")
        pg.select_option(CARD + "select[data-key=from]", "percent")
        pg.select_option(CARD + "select[data-key=to]", "bps")
        pg.fill(CARD + "input[data-key=value]", "2.5")
        out = _run(pg)
        assert seen[-1][1] == {"value": 2.5, "from": "percent", "to": "bps"} and "converted: 250" in out
        pg.select_option(CARD + "select[data-key=tool]", "calendar")
        pg.select_option(CARD + "select[data-key=calendar]", "TARGET")
        pg.fill(CARD + "input[data-key=start]", "2024-03-25")
        pg.fill(CARD + "input[data-key=end]", "2024-04-05")
        out = _run(pg)
        assert seen[-1][1]["calendar"] == "TARGET" and "2024-03-29" in out            # Good Friday
        assert not _own_problems(pg), pg.problems
    finally:
        pg.close()


@pytest.mark.xfail(strict=True, reason="DEFECT: Q call() has no request sequencing: a slow earlier response overwrites the output of a later run (race), so the card can show the result of a tool the user has already left")
def test_a_slow_earlier_response_does_not_overwrite_a_later_result(browser, live):  # noqa: F811
    pg = _go(browser, live)
    try:
        pg.route("**/api/datacontracts/units", lambda route: (pg.wait_for_timeout(2500), route.continue_()))
        pg.select_option(CARD + "select[data-key=tool]", "units")
        pg.click(CARD + "[data-role=datacontracts-run]")
        pg.select_option(CARD + "select[data-key=tool]", "calendar")
        pg.click(CARD + "[data-role=datacontracts-run]")
        _done(pg)
        pg.wait_for_timeout(3500)
        out = pg.inner_text(CARD + OUT)
        assert "is_business_day" in out or "n_business_days" in out and "converted" not in out
    finally:
        pg.close()


XF = pytest.mark.xfail(strict=True, reason="DEFECT: the generic result list renders `key: JSON.stringify(value)` in an <li> with no wrapping; an unbroken JSON string pushes the whole page 350-530 px wider than a 390 px phone (the implementer's phone test only measured after the short 'controls' output)")


@pytest.mark.parametrize("tool", [pytest.param("validate", marks=XF), pytest.param("universe", marks=XF), "fx", "units", "calendar", pytest.param("provenance", marks=XF), "integrity"])
def test_every_tool_fits_a_390_px_phone_after_its_own_run(browser, live, tool):  # noqa: F811
    pg = _go(browser, live, 390, 800)
    try:
        pg.select_option(CARD + "select[data-key=tool]", tool)
        _run(pg)
        ov = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert ov <= 1, (tool, ov)
        assert not [p for p in pg.problems if "pageerror" in p], pg.problems
    finally:
        pg.close()


@pytest.mark.parametrize("check", ["stale_prices", "closed_market", "missing_data", "overlapping_labels", "corporate_actions", "delisting"])
def test_integrity_checks_fit_390_px(browser, live, check):  # noqa: F811
    pg = _go(browser, live, 390, 800)
    try:
        pg.select_option(CARD + "select[data-key=tool]", "integrity")
        pg.select_option(CARD + "select[data-key=check]", check)
        _run(pg)
        assert pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 1
    finally:
        pg.close()


@pytest.mark.parametrize("tool", ["bitemporal", "adjust", "delisting", "align",
                                  pytest.param("stream", marks=pytest.mark.xfail(strict=True, reason="DEFECT: the data-layer card stream tool output is wider than a 390 px phone (page scrolls horizontally)")), pytest.param("pipeline", marks=pytest.mark.xfail(strict=True, reason="DEFECT: the data-layer card's pipeline tool output is 722 px wider than a 390 px phone (page scrolls horizontally)")), "quality"])
def test_data_layer_card_tools_fit_390_px_without_errors(browser, live, tool):  # noqa: F811
    pg = _go(browser, live, 390, 800)
    try:
        sel = "[data-role=datalayer-card] select[data-key=tool]"
        pg.wait_for_selector(sel, timeout=30000)
        pg.select_option(sel, tool)
        pg.click("[data-role=datalayer-card] [data-role=datalayer-run]")
        out = "document.querySelector('[data-role=datalayer-card] [data-role=datalayer-out]')"
        _wait_until(pg, f"{out}.textContent.length > 0 && !{out}.textContent.includes('Working')", 30)
        assert pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 1, tool
        assert not [p for p in pg.problems if "pageerror" in p], pg.problems
    finally:
        pg.close()


@pytest.mark.xfail(strict=True, reason="DEFECT: the card's own RiskForecast sample (VaR/ES keyed by level) is refused by the backend ('level must be a number'), so one of the 12 contract samples never validates")
def test_every_contract_sample_on_the_card_validates(browser, live):  # noqa: F811
    pg = _go(browser, live)
    try:
        names = pg.eval_on_selector(CARD + "select[data-key=contract]", "e => Array.from(e.options).map(o => o.value)")
        assert len(names) == 12
        bad = []
        for n in names:
            pg.select_option(CARD + "select[data-key=contract]", n)
            if f"{n} is valid" not in _run(pg):
                bad.append(n)
        assert not bad, bad
    finally:
        pg.close()
