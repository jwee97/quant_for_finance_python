"""Independent verification (Wave 3v) of the inference card in a real browser after Wave 3h: the studentised option, the coverage label of percentile block intervals, the t degrees of freedom of the HAC interval, and
that every number shown equals a number of the server payload (captured from the network response). Each state is exercised one at a time. Synthetic data only; no network beyond the local test server."""
from __future__ import annotations

import re

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start, _wait_until
from tests.test_verify_phase2_wave3u_browser import _capture, _pick, _ar1, _table_rows

pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live_v(tmp_path_factory):
    running = _start(tmp_path_factory, "inference_v")
    yield running
    running.stop()


@pytest.fixture()
def pg(browser, live_v):  # noqa: F811
    page = _open(browser, live_v)
    page.click("#tab-evidence")
    page.wait_for_selector("[data-role=inference-card]", timeout=60000)
    yield page
    page.close()


def _run(pg, method, n=200, seed=101_500_001):
    _pick(pg, "interval")
    pg.select_option("[data-role=inference-card] select[data-key=method]", method)
    pg.fill("[data-role=inference-card] textarea[data-key=series]", ", ".join(f"{v:.6f}" for v in _ar1(n, 0.5, seed)))
    box = _capture(pg, "/api/inference/interval")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "document.querySelectorAll('[data-role=inference-results] table tr').length > 3 || !!document.querySelector('[data-role=inference-error]')", timeout=90.0)
    for _ in range(100):                                   # the response handler runs on the page's event loop: wait for it, do not race it
        if "body" in box:
            break
        pg.wait_for_timeout(100)
    return box


def test_the_method_menu_offers_the_studentised_option_and_the_percentile_option_says_it_undercovers(pg):
    _pick(pg, "interval")
    opts = pg.evaluate("Array.from(document.querySelectorAll('[data-role=inference-card] select[data-key=method] option')).map(o => [o.value, o.textContent])")
    d = dict(opts)
    assert "studentised" in d and "under-covers" in d["stationary"]


@pytest.mark.parametrize("method", ["hac", "studentised", "stationary"])
def test_every_number_in_the_table_equals_the_payload_number(pg, method):
    box = _run(pg, method)
    assert box["status"] == 200
    body = box["body"]
    rows = {r[0]: r[1] for r in _table_rows(pg)[1:]}
    shown = 0
    for k, v in body.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            cell = rows.get(k.replace("_", " "))
            if cell is None:
                continue
            got = float(cell.replace(",", "").replace("\u2212", "-"))
            assert abs(got - v) <= max(6e-5, 1e-4 * abs(v)), (k, cell, v)
            shown += 1
    assert shown >= 5
    for q in rows:
        assert q.replace(" ", "_") in body, q


def test_the_percentile_bootstrap_shows_its_coverage_label_and_hac_shows_none(pg):
    box = _run(pg, "stationary")
    t = pg.locator("[data-role=inference-results]").inner_text()
    assert box["body"]["coverage_label"]["claim"].startswith("nominal coverage NOT demonstrated") and "Coverage: nominal coverage NOT demonstrated" in t
    box = _run(pg, "hac")
    t = pg.locator("[data-role=inference-results]").inner_text()
    assert "coverage_label" not in box["body"] and "Coverage:" not in t


def test_the_studentised_label_says_measured_not_guaranteed(pg):
    box = _run(pg, "studentised")
    assert "MEASURED" in box["body"]["coverage_label"]["claim"]
    assert "MEASURED" in pg.locator("[data-role=inference-results]").inner_text()


def test_a_constant_series_is_an_error_state_for_the_studentised_method_and_leaves_no_table(pg):
    _pick(pg, "interval")
    pg.select_option("[data-role=inference-card] select[data-key=method]", "studentised")
    pg.fill("[data-role=inference-card] textarea[data-key=series]", ", ".join(["0.01"] * 60))
    pg.click("[data-role=inference-run]")
    pg.wait_for_selector("[data-role=inference-error]", timeout=30000)
    assert "constant" in pg.locator("[data-role=inference-error]").inner_text()
    assert pg.locator("[data-role=inference-results] table").count() == 0


def test_a_server_error_is_shown_as_an_error_and_no_stale_numbers_remain(pg):
    _run(pg, "hac")
    pg.route("**/api/inference/interval", lambda route: route.fulfill(status=500, body='{"error": "boom"}', content_type="application/json"))
    pg.click("[data-role=inference-run]")
    pg.wait_for_selector("[data-role=inference-error]", timeout=30000)
    assert pg.locator("[data-role=inference-results] table").count() == 0 and not re.search(r"\d\.\d{3}", pg.locator("[data-role=inference-results]").inner_text())
