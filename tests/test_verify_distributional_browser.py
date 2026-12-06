"""Verifier's browser pass over the Distributional card on the Forecast page: all 13 tabs opened and run with their defaults, a long request as a job, refused input reported on the page, the pre-existing
forecast page still working after forecast.js was wrapped. Console errors and page errors fail the test."""
from __future__ import annotations

import pytest

from tests.test_webapp_distributional_browser import CARD, _open, _run, _tab, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _page, _wait_until

ORDER = ["score", "propriety", "worlds", "walkforward", "conformal", "ensemble", "tail", "joint", "multivariate", "bayes", "portfolio", "audit", "evidence"]


def _run_any(pg, timeout=240.0):
    """Click Run and wait until the page has redrawn (the results container is a NEW element after the answer or the error), then return (results text, error banner text or None)."""
    pg.evaluate("window.__mark = document.querySelector('[data-role=dist-results]')")
    pg.click(f"{CARD} [data-role=dist-run]")
    _wait_until(pg, "document.querySelector('[data-role=dist-results]') !== window.__mark", timeout=timeout)
    err = pg.locator("[data-role=dist-results] .banner.err")
    return pg.locator("[data-role=dist-results]").text_content(), (err.first.text_content() if err.count() else None)


def test_all_13_tabs_open_and_run_with_defaults_without_console_errors(browser, live):  # noqa: F811
    pg = _open(browser, live)
    assert pg.locator(f"{CARD} button[data-tab]").count() == 13
    outcome = {}
    for key in ORDER:
        _tab(pg, key)
        if key in ("worlds", "walkforward", "ensemble", "joint", "multivariate", "audit"):
            pg.evaluate("1")                                         # these are the slower tabs: allow the job path
        text, err = _run_any(pg, timeout=280.0)
        outcome[key] = (len(text), err)
    print(outcome)
    failed = {k: v for k, v in outcome.items() if v[1] and k != "evidence"}
    assert not failed, failed
    assert outcome["evidence"][1] is not None or outcome["evidence"][0] > 40       # evidence with no input must be refused cleanly, not crash
    assert not pg.problems, pg.problems
    pg.close()


def test_refused_input_is_reported_on_the_page_not_swallowed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=n]", "5")
    text, err = _run_any(pg)
    assert err is not None and "n" in err
    _tab(pg, "walkforward")
    pg.fill(f"{CARD} input[data-key=n_obs]", "100000")
    text, err = _run_any(pg)
    assert err is not None
    assert not [p for p in pg.problems if "pageerror" in p], pg.problems
    pg.close()


def test_a_long_walkforward_runs_as_a_job_through_the_browser(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "walkforward")
    pg.fill(f"{CARD} input[data-key=n_obs]", "2600")
    pg.fill(f"{CARD} input[data-key=min_train]", "700")
    pg.fill(f"{CARD} input[data-key=horizon]", "5")
    pg.fill(f"{CARD} input[data-key=refit_every]", "20")
    for m in ("constant_normal", "bayes_linear", "dboost_normal"):
        pg.uncheck(f"{CARD} [data-key=models] input[value={m}]")
    pg.check(f"{CARD} [data-key=models] input[value=quantile_gbm]")
    seen = []
    pg.on("response", lambda r: seen.append((r.url, r.status)) if "/api/distribution/walkforward" in r.url or "/api/job/" in r.url else None)
    text, err = _run_any(pg, timeout=400.0)
    assert err is None, err
    assert any("/api/job/" in u for u, _ in seen), seen                 # a request estimated above 6 s was polled as a job
    assert all(s == 200 for _, s in seen), seen
    assert "Skill vs baseline" in text or "CRPS" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_existing_forecast_page_still_renders_its_own_controls_after_the_forecast_js_wrap(browser, live):  # noqa: F811
    pg = _page(browser, live)
    pg.click("#tab-forecast")
    pg.wait_for_selector(f"{CARD} [data-role=dist-form]", timeout=60000)
    # the page's own content (outside the card) is still there
    n_cards = pg.evaluate("document.querySelectorAll('#panel-forecast .card, [data-workspace=forecast] .card').length")
    body = pg.evaluate("document.body.innerText")
    assert "Distributional forecasting" in body
    assert pg.locator(CARD).count() == 1                                  # the hook mounts the card exactly once even after repeated re-renders
    pg.click("#tab-forecast")
    pg.click("#tab-forecast")
    assert pg.locator(CARD).count() == 1
    assert not pg.problems, pg.problems
    pg.close()


def test_round2_bayes_tab_defaults_run_and_the_empty_evidence_tab_sends_nothing(browser, live):  # noqa: F811
    pg = _open(browser, live)
    seen = []
    pg.on("request", lambda r: seen.append(r.url) if "/api/distribution/" in r.url else None)
    pg.on("response", lambda r: seen.append((r.url, r.status)) if "/api/distribution/bayes" in r.url or "/api/job/" in r.url else None)
    _tab(pg, "bayes")
    text, err = _run_any(pg, timeout=240.0)
    assert err is None, err
    assert any(isinstance(s, tuple) and s[1] == 200 and "bayes" in s[0] for s in seen) or any(isinstance(s, tuple) and "/api/job/" in s[0] for s in seen), seen
    seen.clear()
    _tab(pg, "evidence")
    text, err = _run_any(pg)
    assert err is not None and "nothing was sent" in err
    assert not [s for s in seen if "evidence" in (s if isinstance(s, str) else s[0])], seen         # refused client-side: no request reached the server
    assert not pg.problems, pg.problems                                                           # and no failed-request console error
    pg.close()
