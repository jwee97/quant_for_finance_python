"""The Research Observatory card on the Research Evidence page in a real browser: records and the verification matrix come from the backend, every control runs, a field the registry does not state
reads NOT RECORDED, the page fits a 390 px phone, and nothing is logged as a console error. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser, open_tab  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=obs-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("obs_root"), config)
    bundle = make_bundle(n_assets=3, n=400, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("obs_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, live, width=1400):  # noqa: F811
    pg = _page(browser, live)
    pg.set_viewport_size({"width": width, "height": 1000})
    open_tab(pg, "evidence")
    pg.wait_for_selector(CARD + " [data-role=obs-results] [data-id]", timeout=60000)
    return pg


def _tab(pg, name):
    pg.click(f"{CARD} [data-tab={name}]")


def test_the_papers_list_comes_from_the_registry_and_a_record_shows_all_twenty_fields(browser, live):  # noqa: F811
    pg = _open(browser, live)
    assert "records" in pg.locator(f"{CARD} [data-role=obs-count]").text_content()
    pg.fill(f"{CARD} input[data-key=q]", "common signals spurious")
    pg.click(f"{CARD} [data-role=obs-search]")
    _wait_until(pg, f"document.querySelectorAll({CARD!r} + ' [data-role=obs-results] [data-id]').length >= 1 && document.querySelector({CARD!r} + ' [data-id=RH8]') !== null", timeout=30.0)
    pg.click(f"{CARD} [data-id=RH8]")
    pg.wait_for_selector(f"{CARD} [data-role=obs-detail] [data-field=original_sample_period]", timeout=30000)
    fields = pg.locator(f"{CARD} [data-role=obs-detail] [data-field]")
    assert fields.count() == 20
    text = pg.locator(f"{CARD} [data-role=obs-detail]").text_content()
    assert "NOT RECORDED" in text and "Jung" in text
    assert "reading depth:" in text and "maturity:" in text and "Source: RESEARCH_REGISTRY.md line" in text
    assert not pg.problems, pg.problems
    pg.close()


def test_a_row_with_labelled_facts_shows_them_and_filters_and_sorting_work(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=q]", "Graph-Informed Deep Factor")
    pg.click(f"{CARD} [data-role=obs-search]")
    pg.wait_for_selector(f"{CARD} [data-id=OB1]", timeout=30000)
    pg.click(f"{CARD} [data-id=OB1]")
    pg.wait_for_selector(f"{CARD} [data-role=obs-detail] [data-field=original_sample_period]", timeout=30000)
    sample = pg.locator(f"{CARD} [data-field=original_sample_period]").text_content()
    assert "2015 to 2024" in sample and "NOT RECORDED" not in sample
    assert "NOT RECORDED" in pg.locator(f"{CARD} [data-field=transaction_cost_assumptions]").text_content()
    pg.fill(f"{CARD} input[data-key=q]", "")
    pg.select_option(f"{CARD} select[data-key=reading_depth]", "abstract_only")
    _wait_until(pg, f"document.querySelector({CARD!r} + ' [data-role=obs-count]')?.textContent.includes('records') && ![...document.querySelectorAll({CARD!r} + ' [data-role=obs-results] [data-id]')].some(b => b.textContent.includes('bibliographic only'))", timeout=30.0)
    shown = pg.locator(f"{CARD} [data-role=obs-results] [data-id]").all_text_contents()
    assert shown and all("abstract only" in t for t in shown)
    pg.select_option(f"{CARD} select[data-key=sort]", "year")
    pg.select_option(f"{CARD} select[data-key=order]", "desc")
    _wait_until(pg, f"document.querySelector({CARD!r} + ' [data-role=obs-results] [data-id]') !== null", timeout=30.0)
    assert not pg.problems, pg.problems
    pg.close()


def test_a_search_without_a_match_says_so_and_a_long_query_is_not_sent(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.fill(f"{CARD} input[data-key=q]", "zzzz no such paper")
    pg.click(f"{CARD} [data-role=obs-search]")
    _wait_until(pg, f"document.querySelector({CARD!r})?.textContent.includes('No registry row matches')", timeout=30.0)
    assert pg.locator(f"{CARD} input[data-key=q]").get_attribute("maxlength") == "200"
    assert not pg.problems, pg.problems
    pg.close()


def test_the_coverage_tab_lists_priority_topics_and_foundational_authors(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "coverage")
    pg.wait_for_selector(f"{CARD} tr[data-priority=e_backtesting_es]", timeout=30000)
    text = pg.locator(CARD).text_content()
    assert "Fields recorded across" in text and "Original sample period" in text and "Foundational authors" in text
    assert "R9" in pg.locator(f"{CARD} tr[data-priority=e_backtesting_es]").text_content()
    assert "RG1" in pg.locator(f"{CARD} tr[data-author=adams_mackay]").text_content()
    assert not pg.problems, pg.problems
    pg.close()


def test_the_verification_tab_shows_the_matrices_a_family_and_the_measured_precision(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "verification")
    pg.wait_for_selector(f"{CARD} [data-role=obs-matrix] tr[data-family=derivatives]", timeout=180000)
    text = pg.locator(CARD).text_content()
    assert "Analytical benchmarks" in text and "adequacy" in text and "makes a family verified" in text
    prec = pg.locator(f"{CARD} tr[data-role=obs-tag-precision]").text_content()
    assert "Tag precision" in prec and "/" in prec and "1-2" in text                              # the measured precision of each tag sits in the matrix, and thin cells are called hints
    pg.click(f"{CARD} tr[data-family=derivatives] button")
    pg.wait_for_selector(f"{CARD} [data-role=obs-family]", timeout=60000)
    _wait_until(pg, f"document.querySelector({CARD!r} + ' [data-role=obs-family]')?.textContent.includes('do not make a family verified')", timeout=60.0)
    assert "do not make a family verified" in pg.locator(f"{CARD} [data-role=obs-family]").text_content()
    pg.click(f"{CARD} [data-matrix=techniques]")
    assert "Finite-difference derivative checks" in pg.locator(CARD).text_content()
    pg.click(f"{CARD} [data-matrix=empirical]")
    assert "Walk-forward" in pg.locator(CARD).text_content()
    pg.click(f"{CARD} [data-role=obs-precision] summary")
    assert "correct" in pg.locator(f"{CARD} [data-role=obs-precision]").text_content()
    assert not pg.problems, pg.problems
    pg.close()


def test_the_card_fits_a_phone_and_survives_a_redraw_of_the_page(browser, live):  # noqa: F811
    pg = _open(browser, live, width=390)
    pg.click(f"{CARD} [data-id]")
    pg.wait_for_selector(f"{CARD} [data-role=obs-detail] [data-field]", timeout=30000)
    _tab(pg, "verification")
    pg.wait_for_selector(f"{CARD} [data-role=obs-matrix]", timeout=180000)
    assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), pg.evaluate("[document.documentElement.scrollWidth, window.innerWidth]")
    box = pg.evaluate(f"(() => {{ const r = document.querySelector({CARD!r}).getBoundingClientRect(); return [r.left, r.right, window.innerWidth]; }})()")
    assert box[0] >= -1 and box[1] <= box[2] + 1, box
    open_tab(pg, "modelcompare")
    open_tab(pg, "evidence")
    pg.wait_for_selector(CARD, timeout=30000)
    assert not pg.problems, pg.problems
    pg.close()
