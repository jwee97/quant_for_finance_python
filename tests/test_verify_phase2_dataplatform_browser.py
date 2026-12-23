"""Independent verification of the Data health cards (P24.01.01, P24.06.01 browser checks): loading, empty and error states, hostile server text rendered as text, no composite score. Needs Playwright and Chromium."""
from __future__ import annotations

import json
import time

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start

pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live_vdp(tmp_path_factory):
    running = _start(tmp_path_factory, "vdp")
    yield running
    running.stop()


def _page(browser, live):  # noqa: F811
    pg = _open(browser, live)
    return pg


def _go(pg, selector):
    pg.click("#tab-datahealth")
    pg.wait_for_selector("#view-datahealth:not([hidden])")
    pg.wait_for_selector(selector, timeout=60000)


def _real_problems(pg):
    return [p for p in pg.problems if "Failed to load resource" not in p]


def test_error_state_shows_a_message_and_no_script_error(browser, live_vdp):  # noqa: F811
    pg = _page(browser, live_vdp)
    pg.route("**/api/dataplatform/registry*", lambda r: r.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "boom <b>x</b>"})))
    pg.route("**/api/dataplatform/quality*", lambda r: r.fulfill(status=400, content_type="application/json", body=json.dumps({"error": "bad dataset"})))
    _go(pg, "[data-role=dataplatform-quality]")
    pg.wait_for_selector("[data-role=dataplatform-registry] .hint:has-text('Could not be read')", timeout=30000)
    pg.wait_for_selector("[data-role=dataplatform-quality] .hint:has-text('Could not be read')", timeout=30000)
    assert pg.locator("[data-role=dataplatform-registry] table").count() == 0
    assert "<b>" not in pg.locator("[data-role=dataplatform-registry]").inner_html().replace("&lt;b&gt;", "")      # server text is a text node
    assert not _real_problems(pg), pg.problems
    pg.close()


def test_loading_state_card_headings_are_present_before_the_slow_answer_and_empty_state_is_explicit(browser, live_vdp):  # noqa: F811
    pg = _page(browser, live_vdp)

    def slow(route):
        time.sleep(1.5)
        route.fulfill(status=200, content_type="application/json", body=json.dumps({"empty": True, "dataset": "platform", "matrix": {}, "dimensions": [], "n_series": 0, "composite_score": None,
                                                                                          "score_note": "No composite score is computed", "legacy_quality_score_label": "uncalibrated heuristic", "flagged": {}}))
    pg.route("**/api/dataplatform/quality*", slow)
    pg.click("#tab-datahealth")
    pg.wait_for_selector("#view-datahealth:not([hidden])")
    pg.wait_for_selector("[data-role=dataplatform-quality] h3", timeout=30000)                          # heading before data: the card does not pop in blank
    assert pg.locator("[data-role=dataplatform-quality] table").count() == 0
    pg.wait_for_selector("[data-role=dataplatform-quality] .empty-note", timeout=30000)
    assert "nothing to check" in pg.locator("[data-role=dataplatform-quality]").inner_text()
    assert not _real_problems(pg), pg.problems
    pg.close()


def test_hostile_server_text_is_rendered_as_text_never_as_markup(browser, live_vdp):  # noqa: F811
    pg = _page(browser, live_vdp)
    state = {}

    def evil(route):
        resp = route.fetch()
        body = resp.json()
        body["rows"][0]["provider"] = "<img src=x onerror=window.__xss=1>"
        body["rows"][0]["dataset"] = "<script>window.__xss=2</script>"
        body["notes"].append("<svg onload=window.__xss=3>")
        route.fulfill(response=resp, body=json.dumps(body))
        state["done"] = True
    pg.route("**/api/dataplatform/registry*", evil)
    _go(pg, "[data-role=dataplatform-registry] table")
    assert pg.evaluate("window.__xss") is None
    assert pg.locator("[data-role=dataplatform-registry] img, [data-role=dataplatform-registry] svg").count() == 0
    assert "<img src=x" in pg.locator("[data-role=dataplatform-registry]").inner_text()
    pg.close()


def test_no_composite_score_and_the_uncalibrated_label_are_visible_and_registry_matches_the_api(browser, live_vdp):  # noqa: F811
    pg = _page(browser, live_vdp)
    _go(pg, "[data-role=dataplatform-quality] table")
    text = pg.locator("[data-role=dataplatform-quality]").inner_text()
    assert "uncalibrated heuristic" in text and "No composite score" in text
    for word in ("overall score", "quality grade", "total score"):
        assert word not in text.lower()
    rows_ui = pg.locator("[data-role=dataplatform-registry] tbody tr").count()
    from src.dataplatform import registry as R
    assert rows_ui == len(R.rows())
    assert not _real_problems(pg), pg.problems
    pg.close()
