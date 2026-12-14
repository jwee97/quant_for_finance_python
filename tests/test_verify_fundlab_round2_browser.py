"""Round-2 browser verification of the controls added to the Fundamentals 'Data and research lab' page by the S15 fix round: book currency conversion, segment concentration / growth / reconciliation, share-count
reconciliation and the EPS check, typed knowledge-graph queries. Each control is driven at 390 px in both themes and its RESULT is compared with an independent computation; no console errors, no overflow."""

from __future__ import annotations

import re

import pytest

from src.webapp import server
from tests.test_fund_api import make_app
from tests.test_webapp_browser import _page_with, browser, open_tab  # noqa: F401

sync_api = pytest.importorskip("playwright.sync_api")
SETTLE = "[data-role=lab15-source], [data-role=lab15-error]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    app = make_app(tmp_path_factory.mktemp("vfl2_browser"))
    running = server.start(app, "127.0.0.1", 0)
    running.app = app
    yield running
    running.stop()


def _open(browser, live, theme):  # noqa: F811
    pg = browser.new_page(viewport={"width": 390, "height": 900})
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector("body[data-ready]")
    pg.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
    open_tab(pg, "fundamentals")
    pg.wait_for_selector("#fundamentals .panel")
    pg.click("#fundamentals .labtop button[data-mode=lab15]")
    pg.wait_for_selector("[data-role=lab15-inputs]")
    return pg


def _pick(pg, analysis):
    pg.select_option("[data-role=lab15-inputs] [data-key=analysis]", analysis)
    pg.wait_for_selector("[data-role=lab15-inputs]")


def _set(pg, key, value):
    sel = f"[data-role=lab15-inputs] [data-key={key}]"
    if pg.eval_on_selector(sel, "e => e.tagName") == "SELECT":
        pg.select_option(sel, value)
    else:
        pg.fill(sel, value)


def _run(pg):
    pg.click("#fundamentals .runbar button.btn.primary")
    try:
        pg.wait_for_function("() => document.querySelector('#fundamentals').innerText.includes('Computing')", timeout=1500)       # the run has started (a fast one may already be over)
    except sync_api.TimeoutError:
        pass
    pg.wait_for_function("() => !document.querySelector('#fundamentals').innerText.includes('Computing') && document.querySelector('[data-role=lab15-source], [data-role=lab15-error]')", timeout=90_000)
    assert pg.evaluate("document.documentElement.scrollWidth") <= 392


def _numbers(pg) -> dict:
    """The 'Numbers' card as {quantity: value text}."""
    out = {}
    if pg.locator("[data-role=lab15-numbers]").count():
        for row in pg.locator("[data-role=lab15-numbers] tbody tr").all():
            cells = row.locator("td").all_inner_texts()
            if len(cells) >= 2:
                out[cells[0].strip()] = cells[1].strip()
    return out


def _err(pg) -> str:
    return pg.locator("[data-role=lab15-error]").inner_text() if pg.locator("[data-role=lab15-error]").count() else ""


def _tables(pg) -> str:
    return " | ".join(pg.locator("[data-role=lab15-table]").all_inner_texts())


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_book_currency_conversion_control_converts_at_the_average_rate_and_reports_what_it_could_not_convert(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, theme)
    _pick(pg, "currency")
    assert pg.locator("[data-role=lab15-inputs] [data-key=op]").input_value() == "convert"
    _run(pg)
    assert _err(pg) == "" and pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "user_file"
    text = pg.locator("#fundamentals").inner_text()
    avg = sum(0.90 + 0.01 * m for m in range(12)) / 12                                                  # the typed rates: mean of the twelve monthly observations in the period
    assert f"{500 / avg:.4f}" in text.replace(",", "")                                                  # revenue 500 EUR at the average rate of 2020
    nums = _numbers(pg)
    assert nums.get("converted") == "1.0000" or nums.get("converted") in ("1", "1.0000")
    assert "unconverted" in text.lower() and "within 10 days" in text                                    # the closing balance has no rate within 10 days of 31 December: listed, not guessed
    _set(pg, "target", "EUR")
    _run(pg)
    assert "500.0000" in pg.locator("#fundamentals").inner_text().replace(",", "")                       # a target equal to the source passes the figure through
    _set(pg, "op", "growth")
    _run(pg)
    assert _err(pg) == "" and "local" in " ".join(_numbers(pg)).lower()
    _set(pg, "op", "translation")
    _run(pg)
    assert _err(pg) == "" and "cta" in " ".join(_numbers(pg)).lower()
    _set(pg, "op", "convert")
    _set(pg, "book_records", "[{not json")
    _run(pg)
    assert "not valid JSON" in _err(pg)
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems
    pg.close()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_segment_controls_compute_concentration_growth_and_reconciliation(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, theme)
    _pick(pg, "segments")
    assert pg.locator("[data-role=lab15-inputs] [data-key=op]").input_value() == "concentration"
    _run(pg)
    assert _err(pg) == ""
    n = _numbers(pg)
    shares = [0.6, 0.3, 0.1]
    hhi = sum(s * s for s in shares)                                                                     # Cloud 600, Devices 300, Services 100
    assert float(n["hhi"]) == pytest.approx(hhi, abs=1e-4) and float(n["effective segments"]) == pytest.approx(1 / hhi, abs=1e-3) and float(n["largest"]) == pytest.approx(0.6, abs=1e-4)
    _set(pg, "op", "growth")
    _run(pg)
    g = _numbers(pg)
    assert _err(pg) == ""
    assert float(g["growth as first reported"]) == pytest.approx(600 / 540 - 1, abs=1e-4) and float(g["growth as recast"]) == pytest.approx(600 / 500 - 1, abs=1e-4)
    _set(pg, "op", "reconcile")
    _run(pg)
    assert _err(pg) == ""
    t = _tables(pg).lower()
    assert "pass" in t and "not_testable" in t and "1000" in t                                           # revenue segments sum 1000 against 1000; the other metrics are absent
    _set(pg, "book_records", '[{"ticker": "G", "period_end": "2020-12-31", "metric": "revenue", "value": 1100, "filed": "2021-02-20"}]')
    _run(pg)
    assert "fail" in _tables(pg).lower()                                                                  # a gap is reported, never plugged
    _set(pg, "op", "customers")
    _run(pg)
    assert _err(pg) == "" and float(_numbers(pg)["disclosed share"]) == pytest.approx(0.32, abs=1e-4)
    assert not pg.problems, pg.problems
    pg.close()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_share_count_reconciliation_and_the_eps_check_run_on_the_real_filings(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, theme)
    _pick(pg, "actions")
    _set(pg, "op", "reconcile_shares")
    _set(pg, "splits", '[{"date": "2020-08-31", "ratio": 4}]')
    _run(pg)
    assert _err(pg) == "" and pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "platform"
    assert "explained_by_split" in _tables(pg) and "HISTORICAL" in pg.locator("[data-role=lab15-description]").inner_text()
    _set(pg, "splits", "[]")
    _run(pg)
    t = _tables(pg)
    assert "possible_unrecorded_split" in t and float(_numbers(pg)["unexplained"]) >= 1                  # Apple's 4:1 split of 2020 is flagged when it is not recorded
    _set(pg, "op", "eps_check")
    _run(pg)
    assert _err(pg) == "" and _tables(pg).count("pass") >= 8 and "fail" not in _tables(pg)
    _set(pg, "source", "user")
    _set(pg, "records", '[{"ticker": "E", "period_end": "2020-12-31", "metric": "net_income", "value": 100, "filed": "2021-02-01"}, {"ticker": "E", "period_end": "2020-12-31", "metric": "shares_outstanding", "value": 50, "filed": "2021-02-01"},'
                        ' {"ticker": "E", "period_end": "2020-12-31", "metric": "eps_diluted", "value": 7.2, "filed": "2021-02-01"}]')
    _set(pg, "ticker", "E")
    _run(pg)
    assert "fail" in _tables(pg) and "2.0000" in _tables(pg)                                              # implied EPS 100/50 = 2 against a reported 7.2: a split-basis error is caught
    _set(pg, "op", "adjust")
    _set(pg, "price", "8")
    _run(pg)
    assert _err(pg) == "" and "shares factor" in " ".join(_numbers(pg)).lower()
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems
    pg.close()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_typed_knowledge_graph_queries_are_answered_from_the_typed_relations_and_point_in_time(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, theme)
    _pick(pg, "graph")
    _set(pg, "mode", "typed")
    pg.wait_for_selector("[data-role=lab15-inputs] [data-key=edges]")
    _run(pg)                                                                                              # customers of S1
    assert _err(pg) == "" and pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "user_file"
    n = _numbers(pg)
    assert float(n["customers / C1"]) == pytest.approx(0.3) and float(n["customers / C2"]) == pytest.approx(0.2)
    _set(pg, "op", "concentration")
    _run(pg)
    n = _numbers(pg)
    assert float(n["hhi over disclosed"]) == pytest.approx(0.6 ** 2 + 0.4 ** 2, abs=1e-4) and float(n["disclosed share"]) == pytest.approx(0.5, abs=1e-4) and float(n["undisclosed share"]) == pytest.approx(0.5, abs=1e-4)
    _set(pg, "op", "suppliers")
    _set(pg, "entity", "S1")
    _run(pg)
    assert float(_numbers(pg)["suppliers / S2"]) == pytest.approx(0.5)
    _set(pg, "op", "neighbours")
    _set(pg, "depth", "1")
    _run(pg)
    near1 = " ".join(_numbers(pg))
    _set(pg, "depth", "2")
    _run(pg)
    near2 = " ".join(_numbers(pg))
    assert "C1" in near1 and "S2" in near1 and "C1" in near2
    _set(pg, "op", "propagate")
    _run(pg)
    p = _numbers(pg)
    assert float(p["total / S1"]) == pytest.approx(0.3 * -0.2 + 0.2 * -0.1, abs=1e-4) and float(p["total / S2"]) == pytest.approx(0.5 * (0.3 * -0.2 + 0.2 * -0.1), abs=1e-4)      # shock times weight, then one more hop
    _set(pg, "op", "customers")
    _set(pg, "entity", "S1")
    _set(pg, "day", "2021-01-01")                                                                          # before the relations were public
    _run(pg)
    assert _err(pg) == "" and "customers / C1" not in _numbers(pg)                                         # nothing was known then
    _set(pg, "op", "propagate")
    _run(pg)
    assert "not in the graph" in _err(pg)                                                                  # refused on the page, not swallowed
    _set(pg, "mode", "simulated")
    _run(pg)
    assert pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "simulated"
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems
    pg.close()


def test_the_factor_card_shows_the_collinearity_warning(browser, live):  # noqa: F811
    pg = _open(browser, live, "light")
    _pick(pg, "factors")
    _run(pg)
    banners = " ".join(pg.locator("[data-role=lab15-warning]").all_inner_texts()).lower()
    assert "collinear" in banners and "orthogonalise" in banners
    assert re.search(r"mean absolute cross-sectional correlation 0\.\d\d", banners)
    pg.close()
