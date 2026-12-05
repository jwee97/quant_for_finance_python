"""ROUND 2 browser re-verification: requests that the server turns into background jobs complete on the Signals-page card (the card polls with Q.waitJob), show their result with provenance, report failures as page
messages, and leave no console errors."""

from __future__ import annotations

import time

import pytest

from tests.test_verify_network_browser import CARD, RES, _open, _run_and_wait, _set, _tab, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")


def test_a_comparison_that_runs_as_a_background_job_completes_and_draws_its_evidence(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "compare")
    _set(pg, "n_obs", 2500)
    _set(pg, "n_assets", 15)
    _set(pg, "n_boot", 100)
    seen_job = []
    pg.on("response", lambda r: seen_job.append(r.url) if "/api/job/" in r.url else None)
    t0 = time.time()
    text = _run_and_wait(pg, 600.0)
    elapsed = time.time() - t0
    print("compare 2500x15 in the browser:", round(elapsed, 1), "s; job polls:", len(seen_job))
    assert seen_job, "the request was expected to be a background job (estimate > 6 s)"
    assert "Evidence over all candidates" in text and "Cumulative net return" in text
    assert pg.locator(f"{CARD} {RES} .banner.err").count() == 0
    assert "SIMULATED data" in pg.locator("[data-role=net-warning]").first.text_content()
    assert not pg.problems, pg.problems
    pg.close()


def test_the_audit_of_strategy_scores_as_a_job_reports_pass_and_a_failing_job_reports_a_message(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "audit")
    _set(pg, "n_obs", 1200)
    _set(pg, "n_assets", 10)
    pg.select_option(f"{CARD} select[data-key=construction]", "strategy_scores")
    pg.click(f"{CARD} [data-role=net-run]")
    _wait_until(pg, "!document.querySelector('[data-role=net-run]').disabled && !document.querySelector('[data-role=net-results]').textContent.includes('Nothing run yet')", timeout=900)
    text = pg.locator(RES).text_content()
    assert "PASS" in text or pg.locator(f"{CARD} .banner.err").count() == 1, text[:300]
    assert "PASS" in text, text[:400]
    assert not pg.problems, pg.problems
    # a request that is refused up front (over a cap) is a page message, not a console error and not a hung spinner
    _set(pg, "n_assets", 5000)
    pg.click(f"{CARD} [data-role=net-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=60000)
    assert "between" in pg.locator(f"{CARD} .banner.err").text_content()
    assert not pg.locator(f"{CARD} [data-role=net-run]").is_disabled()
    assert all("400" in p for p in pg.problems), pg.problems
    pg.close()


def test_a_request_the_server_refuses_for_its_cost_shows_the_reason_on_the_page(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "compare")
    _set(pg, "n_obs", 4000)
    _set(pg, "n_assets", 20)
    pg.click(f"{CARD} [data-role=net-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=120000)
    assert "rows x assets x strategies" in pg.locator(f"{CARD} .banner.err").text_content()
    assert all("400" in p for p in pg.problems), pg.problems
    pg.close()
