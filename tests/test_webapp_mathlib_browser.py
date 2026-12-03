"""The mathematical research library card on the Model Comparison page in a real browser: the controls come from the catalogue, every method of every area runs from its controls, results come from the
backend with the known-answer checks, assumptions and references beside them, synthetic demonstrations labelled, and failures reported on the page. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import pytest

from src.mathlib import catalog
from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=mathlib-card] "


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("ml_root"), config)
    bundle = make_bundle(n_assets=3, n=300, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("ml_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-modelcompare")
    pg.wait_for_selector(CARD + "select[data-key=method]", timeout=60000)
    return pg


def _run(pg, expect="Result"):
    pg.click(CARD + "[data-role=ml-run]")
    _wait_until(pg, f"document.querySelector('{CARD}[data-role=ml-results]').textContent.includes({expect!r}) || document.querySelector('{CARD}[data-role=ml-results] .banner.err') !== null", timeout=120.0)


def test_every_method_runs_from_its_controls_with_checks_assumptions_and_references(browser, live):  # noqa: F811
    pg = _open(browser, live)
    for area in catalog.describe()["areas"]:
        pg.select_option(CARD + "select[data-key=area]", area["id"])
        for m in area["methods"]:
            pg.select_option(CARD + "select[data-key=method]", m["id"])
            assert m["summary"] in pg.locator(CARD + "[data-role=ml-summary]").text_content()
            _run(pg)
            out = pg.locator(CARD + "[data-role=ml-results]").text_content()
            assert "Synthetic data:" in out and "What this relies on" in out and "References" in out and "Status:" in out, m["key"]
            assert pg.locator(CARD + "[data-role=ml-results] .banner.err").count() == 0, (m["key"], out[:200])
            if "ok" in str(m) and pg.locator(CARD + "[data-role=ml-checks]").count():
                assert "outside tolerance" not in pg.locator(CARD + "[data-role=ml-checks]").text_content(), m["key"]
            for a in m["assumptions"][:1]:
                assert a[:40] in out
    assert not pg.problems, pg.problems
    pg.close()


def test_typed_numbers_are_labelled_as_the_users_and_bad_input_is_reported(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=area]", "infotheory")
    pg.select_option(CARD + "select[data-key=method]", "mi")
    xs = ", ".join(f"{v:.3f}" for v in [((i * 37) % 101) / 50 - 1 for i in range(120)])
    ys = ", ".join(f"{v:.3f}" for v in [((i * 37) % 101) / 50 - 1 + 0.1 * ((i * 11) % 7) for i in range(120)])
    pg.fill(CARD + "textarea[data-key=x]", xs)
    pg.fill(CARD + "textarea[data-key=y]", ys)
    pg.fill(CARD + "input[data-key=n_perm]", "19")
    _run(pg)
    assert "Your data:" in pg.locator(CARD + "[data-role=ml-source]").text_content()
    pg.fill(CARD + "textarea[data-key=y]", "1, 2, 3")
    _run(pg)
    assert "same length" in pg.locator(CARD + "[data-role=ml-results] .banner.err").text_content()
    pg.fill(CARD + "textarea[data-key=y]", "1, two, 3")
    _run(pg)
    assert "numbers only" in pg.locator(CARD + "[data-role=ml-results] .banner.err").text_content()
    pg.fill(CARD + "textarea[data-key=y]", "")
    pg.fill(CARD + "textarea[data-key=x]", "")
    pg.fill(CARD + "input[data-key=n]", "5")
    _run(pg)
    assert "between 100 and 4000" in pg.locator(CARD + "[data-role=ml-results] .banner.err").text_content()
    assert all("400 (Bad Request)" in t for t in pg.problems), pg.problems                  # only the browser's own log line for the refusals this test provokes
    pg.close()


def test_the_iid_permutation_default_shows_a_prominent_warning_that_a_longer_block_removes(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=area]", "transport")
    pg.select_option(CARD + "select[data-key=method]", "shift")
    pg.fill(CARD + "input[data-key=n_perm]", "19")
    _run(pg)
    assert "i.i.d. permutation test" in pg.locator(CARD + "[data-role=ml-warning]").text_content()
    pg.fill(CARD + "input[data-key=block]", "10")
    _run(pg)
    assert pg.locator(CARD + "[data-role=ml-warning]").count() == 0
    assert not pg.problems, pg.problems
    pg.close()
