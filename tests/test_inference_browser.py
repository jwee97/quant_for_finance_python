"""The inference card on the Research Evidence page in a real browser (Playwright/Chromium; skipped when missing)."""
from __future__ import annotations

import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_research_browser import _open
from tests.test_webapp_workspaces_browser import _start, _wait_until

pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live_inf(tmp_path_factory):
    running = _start(tmp_path_factory, "inference")
    yield running
    running.stop()


@pytest.fixture()
def pg(browser, live_inf):  # noqa: F811
    page = _open(browser, live_inf)
    page.click("#tab-evidence")
    page.wait_for_selector("[data-role=inference-card]", timeout=60000)
    yield page
    assert not page.problems, page.problems
    page.close()


def _pick(pg, mode):
    pg.select_option("[data-role=inference-card] select[data-key=mode]", mode)


def _run(pg, expect):
    pg.click("[data-role=inference-run]")
    _wait_until(pg, f"document.querySelector('[data-role=inference-results]').textContent.includes({expect!r})", timeout=60.0)
    return pg.locator("[data-role=inference-results]").inner_text()


def test_dm_runs_on_the_synthetic_example_and_shows_badges_and_assumptions(pg):
    pg.click("[data-role=inference-example]")
    text = _run(pg, "What this result assumes")
    for word in ("Evidence: theorem", "Your numbers", "statistic", "Fails when", "UNVERIFIED REFERENCE"):
        assert word in text, word
    assert pg.locator("[data-role=inference-badge]").count() == 2


def test_mcs_testing_and_leakage_modes(pg):
    _pick(pg, "mcs")
    pg.click("[data-role=inference-example]")
    assert "Models in the confidence set" in _run(pg, "Models in the confidence set")
    _pick(pg, "testing")
    pg.click("[data-role=inference-example]")
    assert "Controls FDR" in _run(pg, "Controls FDR")
    _pick(pg, "leakage")
    assert "leak_detected" in _run(pg, "leak_detected")


def test_a_refusal_is_shown_on_the_page(pg):
    _pick(pg, "interval")
    pg.fill("[data-role=inference-card] textarea[data-key=series]", "1, 2, 3")
    pg.click("[data-role=inference-run]")
    pg.wait_for_selector("[data-role=inference-error]", timeout=30000)
    assert "Refused or failed" in pg.locator("[data-role=inference-error]").inner_text()
    assert pg.problems == ["console error: Failed to load resource: the server responded with a status of 400 (Bad Request)"]      # the deliberate refusal is the only console message
    pg.problems.clear()
