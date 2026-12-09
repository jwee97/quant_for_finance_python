"""Independent browser verification of the Fundamentals 'Data and research lab' mode at 390 px in both themes: the analysis list, every analysis' default run, honest labelling of unverified material (accounting-standards
table, DEMO lexicon, simulated worlds), no console errors and no horizontal overflow."""

from __future__ import annotations

import pytest

from src.webapp import server
from tests.test_fund_api import make_app
from tests.test_webapp_browser import _page_with, browser, open_tab  # noqa: F401

sync_api = pytest.importorskip("playwright.sync_api")
SETTLE = "[data-role=lab15-source], [data-role=lab15-error]"
TEXT = "Net sales increased because of strong demand and improved margins. We may face adverse litigation risk and uncertain demand. Revenue growth was a record and costs could increase. " * 4


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    app = make_app(tmp_path_factory.mktemp("vfl_browser"))
    running = server.start(app, "127.0.0.1", 0)
    running.app = app
    yield running
    running.stop()


def _open(browser, live, width, theme):  # noqa: F811
    pg = browser.new_page(viewport={"width": width, "height": 900})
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


def _run(pg):
    pg.click("#fundamentals .runbar button.btn.primary")
    pg.wait_for_selector(SETTLE, timeout=90_000)


def _options(pg):
    return pg.eval_on_selector_all("[data-role=lab15-inputs] [data-key=analysis] option", "els => els.map(e => e.value)")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_analysis_runs_at_phone_width_without_overflow_or_console_errors(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, 390, theme)
    ids = _options(pg)
    assert len(ids) == len(set(ids)) == 19                                                            # the implementer's report says 18: there are 19 analyses in the list
    labelled = {}
    for a in ids:
        _pick(pg, a)
        if a == "text":
            pg.select_option("[data-role=lab15-inputs] select[data-key=kind]", "mdna")
            pg.fill("[data-role=lab15-inputs] [data-key=text]", "Item 7. Management's Discussion and Analysis\n" + TEXT + "\nItem 8. Financial Statements\nend")
        _run(pg)
        err = pg.locator("[data-role=lab15-error]")
        assert err.count() == 0, (a, err.first.inner_text() if err.count() else "")
        labelled[a] = pg.locator("[data-role=lab15-source]").get_attribute("data-source")
        assert pg.evaluate("document.documentElement.scrollWidth") <= 392, (a, pg.evaluate("document.documentElement.scrollWidth"))
        assert pg.locator("[data-role=lab15-source]").inner_text().strip(), a
    assert not pg.problems, pg.problems
    assert labelled["identities"] == "simulated" and labelled["beneish"] == "simulated" and labelled["events"] == "simulated" and labelled["factors"] == "simulated"
    assert labelled["standards"] in ("user_file", "platform") and labelled["jurisdictions"] == "platform"
    pg.close()


def test_unverified_material_is_displayed_as_unverified_on_the_page(browser, live):  # noqa: F811
    pg = _open(browser, live, 390, "light")
    _pick(pg, "standards")
    _run(pg)
    body = pg.locator("#fundamentals").inner_text().lower()
    assert "no standard text was read" in body                                                          # the warning banner of the difference table
    assert "verified" in body and pg.locator("[data-role=lab15-table]").count() >= 1
    table = pg.locator("[data-role=lab15-table]").first.inner_text().lower()
    assert "false" in table or "no" in table or "unverified" in table                                     # the per-row verified flag is visible
    _pick(pg, "jurisdictions")
    _run(pg)
    assert "no live request" in pg.locator("#fundamentals").inner_text().lower() or "not verified" in pg.locator("#fundamentals").inner_text().lower()
    _pick(pg, "text")
    pg.select_option("[data-role=lab15-inputs] select[data-key=kind]", "mdna")
    pg.fill("[data-role=lab15-inputs] [data-key=text]", "Item 7. Management's Discussion and Analysis\n" + TEXT + "\nItem 8. Financial Statements\nend")
    _run(pg)
    banner = " ".join(pg.locator("[data-role=lab15-warning]").all_inner_texts()).lower()
    assert "demo" in banner and "loughran" in banner
    assert "lexicon is demo" in pg.locator("[data-role=lab15-numbers]").inner_text().lower() or "demo" in pg.locator("[data-role=lab15-numbers]").inner_text().lower()
    pg.close()


def test_beneish_and_factor_results_carry_the_simulated_label_and_no_alpha_language(browser, live):  # noqa: F811
    pg = _open(browser, live, 390, "dark")
    for a in ("beneish", "factors"):
        _pick(pg, a)
        _run(pg)
        src = pg.locator("[data-role=lab15-source]").inner_text()
        assert "SIMULATED" in src
        banner = " ".join(pg.locator("[data-role=lab15-warning]").all_inner_texts()).lower()
        assert "not a market result" in banner or "not evidence of manipulation" in banner or "positive control" in banner, (a, banner)
    assert not pg.problems, pg.problems
    pg.close()
