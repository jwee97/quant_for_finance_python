"""Independent verification (Wave 3u) of the inference card in a real browser (Playwright/Chromium): empty / loading / error / unavailable states, honest labels, and every number shown equals a number in the
server payload (captured from the network response, not recomputed). Synthetic data only; no network beyond the local test server."""
from __future__ import annotations

import json
import math
import re

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start, _wait_until

pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live_u(tmp_path_factory):
    running = _start(tmp_path_factory, "inference_u")
    yield running
    running.stop()


@pytest.fixture()
def pg(browser, live_u):  # noqa: F811
    page = _open(browser, live_u)
    page.click("#tab-evidence")
    page.wait_for_selector("[data-role=inference-card]", timeout=60000)
    yield page
    page.close()


def _pick(pg, mode):
    pg.select_option("[data-role=inference-card] select[data-key=mode]", mode)


def _capture(pg, path):
    box = {}

    def on(resp):
        if resp.url.endswith(path):
            try:
                box["status"] = resp.status
                box["body"] = resp.json()
            except Exception:  # noqa: BLE001
                pass
    pg.on("response", on)
    return box


def _ar1(n, phi, seed):
    import numpy as np
    from scipy.signal import lfilter
    e = np.random.default_rng(seed).standard_normal(n + 100)
    return lfilter([1.0], [1.0, -phi], e)[100:]


def _table_rows(pg):
    return pg.evaluate("Array.from(document.querySelectorAll('[data-role=inference-results] table tr')).map(r => Array.from(r.children).map(c => c.textContent))")


def test_empty_state_says_nothing_run_yet_and_shows_no_numbers(pg):
    t = pg.locator("[data-role=inference-results]").inner_text()
    assert "Nothing run yet" in t and not re.search(r"\d\.\d", t)


def test_every_number_in_the_hac_interval_table_equals_the_payload_number(pg):
    _pick(pg, "interval")
    x = _ar1(250, 0.5, 91_000_001)
    pg.fill("[data-role=inference-card] textarea[data-key=series]", ", ".join(f"{v:.6f}" for v in x))
    box = _capture(pg, "/api/inference/interval")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "document.querySelectorAll('[data-role=inference-results] table tr').length > 3", timeout=60.0)
    body = box["body"]
    assert box["status"] == 200
    rows = {r[0]: r[1] for r in _table_rows(pg)[1:]}
    shown = 0
    for k, v in body.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("source",):
            cell = rows.get(k.replace("_", " "))
            if cell is None:
                continue
            got = float(cell.replace(",", "").replace("\u2212", "-"))
            assert abs(got - v) <= max(6e-5, 1e-4 * abs(v)), (k, cell, v)
            shown += 1
    assert shown >= 5                                                      # estimate, lower, upper, level, n, ... were compared
    # no row of the table carries a quantity absent from the payload
    for q in rows:
        assert q.replace(" ", "_") in body, q


def test_the_mcs_card_is_badged_asymptotic_only_and_the_member_list_equals_the_payload(pg):
    _pick(pg, "mcs")
    pg.click("[data-role=inference-example]")
    box = _capture(pg, "/api/inference/mcs")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "document.querySelector('[data-role=inference-results]').textContent.includes('Models in the confidence set')", timeout=60.0)
    text = pg.locator("[data-role=inference-results]").inner_text()
    assert "asymptotic only" in text and "Evidence: theorem" not in text
    members = box["body"]["members"]
    assert ("Models in the confidence set: " + ", ".join(members)) in text


def test_a_constant_series_shows_the_refusal_and_no_interval_table(pg):
    _pick(pg, "interval")
    pg.fill("[data-role=inference-card] textarea[data-key=series]", ", ".join(["0.01"] * 60))
    pg.click("[data-role=inference-run]")
    pg.wait_for_selector("[data-role=inference-error]", timeout=30000)
    t = pg.locator("[data-role=inference-error]").inner_text()
    assert "Refused or failed" in t and "constant" in t
    assert pg.locator("[data-role=inference-results] table").count() == 0


def test_the_loading_state_is_shown_while_the_request_is_pending_and_run_is_disabled(pg):
    _pick(pg, "testing")
    pg.click("[data-role=inference-example]")
    pg.route("**/api/inference/multiple_testing", lambda route: (__import__("time").sleep(1.5), route.continue_()))
    pg.click("[data-role=inference-run]")
    assert pg.evaluate("document.querySelector('[data-role=inference-run]').disabled") is True
    assert "Running" in pg.locator("[data-role=inference-card]").inner_text()
    _wait_until(pg, "document.querySelector('[data-role=inference-results]').textContent.includes('Controls')", timeout=30.0)
    assert pg.evaluate("document.querySelector('[data-role=inference-run]').disabled") is False


def test_a_missing_registry_is_said_plainly_not_replaced_by_made_up_assumptions(browser, live_u):  # noqa: F811
    pg = _open(browser, live_u)
    try:
        pg.route("**/api/inference/registry", lambda route: route.fulfill(status=500, body='{"error": "down"}', content_type="application/json"))
        pg.click("#tab-evidence")
        pg.wait_for_selector("[data-role=inference-card]", timeout=60000)
        _pick(pg, "testing")
        pg.click("[data-role=inference-example]")
        pg.click("[data-role=inference-run]")
        _wait_until(pg, "document.querySelector('[data-role=inference-results]').textContent.includes('Controls')", timeout=30.0)
        t = pg.locator("[data-role=inference-results]").inner_text()
        assert "No registry entry for this method" in t and "What this result assumes" not in t
    finally:
        pg.close()
