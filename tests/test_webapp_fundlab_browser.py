"""The Fundamentals tab's 'Data and research lab' view in a real browser: every analysis runs from its controls, the data source is stated on every result, errors are shown on the page, nothing overflows at
phone width in both themes, and the console stays clean (CSP-safe). Skipped when Playwright Chromium is missing."""

from __future__ import annotations

import pytest

from src.webapp import server
from tests.test_fund_api import make_app
from tests.test_webapp_browser import _page_with, browser, open_tab  # noqa: F401  (the module's Chromium fixture)

sync_api = pytest.importorskip("playwright.sync_api")

SETTLE = "[data-role=lab15-source], [data-role=lab15-error]"
ANALYSES = ["identities", "confidence", "provenance", "fiscal", "jurisdictions", "standards", "currency", "segments", "actions", "benford", "beneish", "accruals", "surprise", "nowcast", "factors", "valuation", "events",
            "graph"]


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    app = make_app(tmp_path_factory.mktemp("fundlab_browser"))
    running = server.start(app, "127.0.0.1", 0)
    running.app = app
    yield running
    running.stop()


def _open(browser, live, width=1400):  # noqa: F811
    pg = browser.new_page(viewport={"width": width, "height": 1000})
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector("body[data-ready]")
    open_tab(pg, "fundamentals")
    pg.wait_for_selector("#fundamentals .panel")
    pg.click("#fundamentals .labtop button[data-mode=lab15]")
    pg.wait_for_selector("[data-role=lab15-inputs]")
    return pg


def _pick(pg, analysis):
    pg.select_option("[data-role=lab15-inputs] [data-key=analysis]", analysis)
    pg.wait_for_selector("[data-role=lab15-inputs]")


def _run(pg):
    pg.evaluate("document.querySelectorAll('[data-role=lab15-source], [data-role=lab15-error]').forEach((e) => e.remove())")      # a result of an earlier run must not be mistaken for this one
    pg.click("#fundamentals .runbar button.btn.primary")
    pg.wait_for_selector(SETTLE, timeout=60_000)


def test_the_mode_is_listed_and_every_analysis_runs_from_its_controls_with_the_source_stated(browser, live):  # noqa: F811
    pg = _open(browser, live)
    assert "Data and research lab" in pg.locator("#fundamentals .labtop [role=tab]").all_inner_texts()
    seen = {}
    for a in ANALYSES:
        _pick(pg, a)
        if a == "provenance":
            pg.select_option("[data-role=lab15-inputs] select[data-key=source]", "sec_fixtures")
            pg.wait_for_selector("[data-role=lab15-inputs] [data-key=tickers]")
            pg.fill("[data-role=lab15-inputs] [data-key=tickers]", "AAPL")
            pg.fill("[data-role=lab15-inputs] [data-key=ticker]", "AAPL")
        _run(pg)
        errs = pg.locator("[data-role=lab15-error]")
        assert errs.count() == 0, (a, errs.first.inner_text() if errs.count() else "")
        seen[a] = pg.locator("[data-role=lab15-source]").get_attribute("data-source")
        assert pg.locator("[data-role=lab15-numbers], [data-role=lab15-table]").count() >= 1, a
    assert seen["identities"] == "simulated" and seen["provenance"] == "platform" and seen["standards"] in ("user_file", "platform") and seen["events"] == "simulated"
    assert not pg.problems, pg.problems
    pg.close()


def test_a_simulated_result_says_so_and_a_planted_screen_reports_its_truth(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _pick(pg, "beneish")
    pg.fill("[data-role=lab15-inputs] [data-key=manipulators]", "6")
    pg.fill("[data-role=lab15-inputs] [data-key=n_firms]", "40")
    _run(pg)
    assert "SIMULATED" in pg.locator("[data-role=lab15-source]").inner_text()
    assert "auc against planted manipulators" in pg.locator("[data-role=lab15-numbers]").inner_text().lower()
    assert pg.locator("[data-role=lab15-warning]").count() >= 1
    pg.close()


def test_an_invalid_setting_is_refused_on_the_page_not_swallowed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _pick(pg, "identities")
    pg.fill("[data-role=lab15-inputs] [data-key=n_firms]", "100000")
    _run(pg)
    assert "n_firms must be between" in pg.locator("[data-role=lab15-error]").inner_text()
    pg.fill("[data-role=lab15-inputs] [data-key=n_firms]", "")
    _run(pg)
    assert "must be a number" in pg.locator("[data-role=lab15-error]").inner_text()
    _pick(pg, "text")
    _run(pg)
    assert "is empty" in pg.locator("[data-role=lab15-error]").inner_text()
    pg.fill("[data-role=lab15-inputs] [data-key=old]", "Net sales increased because of strong demand. " * 10)
    pg.fill("[data-role=lab15-inputs] [data-key=new]", "Net sales declined because of weak demand. " * 10)
    _run(pg)
    assert pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "user_file" and "change share" in pg.locator("[data-role=lab15-numbers]").inner_text().lower()
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems                       # the refused requests are deliberate; nothing else may reach the console
    pg.close()


def test_the_event_study_and_the_decay_draw_a_chart_with_a_table_behind_it(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _pick(pg, "events")
    _run(pg)
    assert pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "simulated"
    assert pg.locator("#fundamentals canvas, #fundamentals svg").count() >= 1
    _pick(pg, "factors")
    pg.select_option("[data-role=lab15-inputs] select[data-key=kind]", "decay")
    _run(pg)
    assert "months" in pg.locator("#fundamentals").inner_text().lower() and not pg.problems, pg.problems
    pg.close()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_phone_sees_no_horizontal_overflow_in_either_theme(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, 390)
    pg.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
    for a in ("identities", "fiscal", "valuation", "text", "factors"):
        _pick(pg, a)
        _run(pg)
        width = pg.evaluate("document.documentElement.scrollWidth")
        assert width <= 392, (a, width)
    assert not pg.problems, pg.problems
    pg.close()


def _opt(pg, key, value):
    pg.select_option(f"[data-role=lab15-inputs] select[data-key={key}]", value)
    pg.wait_for_selector("[data-role=lab15-inputs]")


def test_the_page_offers_the_book_conversion_segment_share_count_and_graph_tools(browser, live):  # noqa: F811
    pg = _open(browser, live)
    n = pg.locator("[data-role=lab15-inputs] [data-key=analysis] option").count()
    assert n == 19                                                                                         # the number the docs state
    _pick(pg, "currency")                                                                                  # default tool: convert a book of statements
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 0 and "converted" in pg.locator("[data-role=lab15-numbers]").inner_text().lower()
    assert pg.locator("[data-role=lab15-table]").count() >= 1                                              # the converted figures
    _pick(pg, "segments")
    for op, expect in (("concentration", "effective segments"), ("growth", "growth as recast"), ("reconcile", "segment sum")):
        _opt(pg, "op", op)
        _run(pg)
        pg.wait_for_function("(t) => document.querySelector('#fundamentals').innerText.toLowerCase().includes(t)", arg=expect, timeout=20_000)
        assert pg.locator("[data-role=lab15-error]").count() == 0, op
    _pick(pg, "actions")
    _opt(pg, "op", "reconcile_shares")
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 0 and pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "platform"
    _opt(pg, "op", "eps_check")
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 0
    _pick(pg, "graph")
    _opt(pg, "mode", "typed")
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 0 and "S1" in pg.locator("#fundamentals").inner_text()
    _opt(pg, "op", "propagate")
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 0 and "spectral radius" in pg.locator("#fundamentals").inner_text().lower()
    assert not pg.problems, pg.problems
    pg.close()


def test_the_typed_nowcast_and_typed_customer_momentum_run_from_their_controls_labelled_as_typed(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _pick(pg, "nowcast")
    assert pg.locator("[data-role=lab15-inputs] [data-key=y]").count() == 0                                # simulated by default: no typed series on show
    _opt(pg, "mode", "typed")
    assert pg.locator("[data-role=lab15-inputs] [data-key=y]").count() == 1 and pg.locator("[data-role=lab15-inputs] [data-key=indicator]").count() == 1
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 0
    assert pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "user_file"             # typed numbers are never presented as platform data
    assert "your 60 quarters" in pg.locator("#fundamentals").inner_text()
    pg.fill("[data-role=lab15-inputs] [data-key=indicator]", "[1, 2, 3]")                                  # a series of the wrong length is refused on the page
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 1
    _pick(pg, "graph")
    _opt(pg, "mode", "typed")
    _opt(pg, "op", "customer_momentum")
    assert pg.locator("[data-role=lab15-inputs] [data-key=returns]").count() == 1 and pg.locator("[data-role=lab15-inputs] [data-key=entity]").count() == 0
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 0
    assert pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "user_file"
    text = pg.locator("#fundamentals").inner_text()
    assert "TYPED" in text and "association" in text.lower()
    pg.fill("[data-role=lab15-inputs] [data-key=returns]", '{"dates": ["2021-03-01"], "series": {}}')
    _run(pg)
    assert pg.locator("[data-role=lab15-error]").count() == 1
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems                       # the refused requests are deliberate; nothing else may reach the console
    pg.close()
