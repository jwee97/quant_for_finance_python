"""Independent browser verification of the portfolio engine card (S18): EVERY kind at 390 px in both themes without horizontal overflow or console errors, honest labelling of platform results, the walk-forward
page text, and the card's controls generated for each kind of the catalog."""

from __future__ import annotations

import pytest

from tests.test_webapp_alpha_ml_browser import _set, _small
from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_pfe_browser import CARD, SMALL, _run, _tab, live  # noqa: F401

pytest.importorskip("playwright.sync_api")


def _phone(browser, live, scheme):  # noqa: F811
    pg = browser.new_page(viewport={"width": 390, "height": 800}, color_scheme=scheme)
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(str(e)))
    pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    open_tab(pg, "alphalab")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-form]", timeout=60000)
    return pg


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_every_kind_fits_a_390px_phone_without_horizontal_overflow_or_console_errors(browser, live, scheme):  # noqa: F811
    pg = _phone(browser, live, scheme)
    n = 0
    tabs = [pg.locator(f"{CARD} button[data-tab]").nth(i).get_attribute("data-tab") for i in range(pg.locator(f"{CARD} button[data-tab]").count())]
    for tab in tabs:
        _tab(pg, tab)
        kinds = pg.locator(f"{CARD} select[data-key=kind] option").evaluate_all("els => els.map(e => e.value)")
        for kid in kinds:
            _set(pg, CARD, "kind", kid)
            pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")
            # the generated form itself must fit before anything runs
            assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (scheme, tab, kid, "form", pg.evaluate("document.documentElement.scrollWidth"))
            _small(pg, CARD, SMALL)
            if kid == "walk_forward":
                _set(pg, CARD, "n_obs", 1500)
                _set(pg, CARD, "window", 250)
                _set(pg, CARD, "methods", "min_variance, hrp")
            if kid == "combine":
                _set(pg, CARD, "n_obs", 800)
            _run(pg)
            assert not pg.locator(f"{CARD} [data-role=pfe-error]").count(), (tab, kid, pg.locator(f"{CARD} [data-role=pfe-error]").first.text_content())
            assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (scheme, tab, kid, pg.evaluate("document.documentElement.scrollWidth"))
            right = pg.evaluate(f"document.querySelector('{CARD}').getBoundingClientRect().right")
            assert right <= 392, (scheme, tab, kid, right)
            n += 1
    assert n == 30 and not pg.problems, pg.problems
    pg.close()


def test_walk_forward_on_the_platform_page_says_development_data_and_makes_no_outperformance_claim(browser, live):  # noqa: F811
    pg = browser.new_page(viewport={"width": 1300, "height": 1000})
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(str(e)))
    pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    open_tab(pg, "alphalab")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-form]", timeout=60000)
    _tab(pg, "validate")
    _set(pg, CARD, "kind", "walk_forward")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")
    _set(pg, CARD, "source", "platform")
    _set(pg, CARD, "n_obs", 1500)
    _set(pg, CARD, "window", 252)
    _set(pg, CARD, "max_dates", 6)
    _set(pg, CARD, "n_assets", 6)
    _set(pg, CARD, "methods", "min_variance, hrp")
    out = _run(pg, timeout=400)
    page_text = pg.locator(CARD).text_content()
    assert "HISTORICAL" in pg.locator(f"{CARD} [data-role=pfe-source]").text_content()
    assert "development data" in page_text and "Holm" in out
    assert "not evidence of alpha" in page_text
    assert "alpha is proven" not in page_text.lower() and not pg.problems, pg.problems
    pg.close()


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_the_new_factor_and_density_controls_work_from_the_page_at_390px(browser, live, scheme):  # noqa: F811
    pg = _phone(browser, live, scheme)
    _tab(pg, "constraints")
    _set(pg, CARD, "kind", "constrained")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")
    assert pg.locator(f"{CARD} [data-key=factor_bands]").count() == 0                       # the band text is shown only once the box is ticked
    _small(pg, CARD, SMALL)
    _set(pg, CARD, "source", "platform")
    _set(pg, CARD, "use_factors", True)
    pg.wait_for_selector(f"{CARD} [data-key=factor_bands]")
    _set(pg, CARD, "factor_bands", "Mkt-RF:-5:5, SMB:-5:5, HML:-5:5")
    _set(pg, CARD, "min_weight", -0.2)
    _set(pg, CARD, "n_obs", 500)
    out = _run(pg)
    assert not pg.locator(f"{CARD} [data-role=pfe-error]").count(), pg.locator(f"{CARD} [data-role=pfe-error]").first.text_content()
    assert "Estimated factor loadings" in out and "Book factor exposures" in out and "point-in-time" in pg.locator(CARD).text_content()
    assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    _set(pg, CARD, "factor_bands", "SMB:0.5:0.1")                                           # a malformed band is reported on the page, not swallowed
    _run(pg)
    assert "factor band" in pg.locator(f"{CARD} [data-role=pfe-error]").text_content()
    _set(pg, CARD, "factor_bands", "SMB:-1:1")
    _set(pg, CARD, "source", "simulated")
    _run(pg)
    assert "platform" in pg.locator(f"{CARD} [data-role=pfe-error]").text_content()
    _tab(pg, "construct")
    _set(pg, CARD, "kind", "distributional")
    pg.wait_for_selector(f"{CARD} [data-role=pfe-run]")
    assert pg.locator(f"{CARD} [data-key=density_model]").count() == 0
    _set(pg, CARD, "scenarios", "density_forecast")
    pg.wait_for_selector(f"{CARD} [data-key=density_model]")
    _set(pg, CARD, "density_model", "constant_normal")
    _small(pg, CARD, {"n_obs": 700, "n_assets": 4, "n_scenarios": 600})
    out = _run(pg)
    assert not pg.locator(f"{CARD} [data-role=pfe-error]").count() and "predictive density" in out + pg.locator(CARD).text_content()
    assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1") and not [x for x in pg.problems if "status of 400" not in x], pg.problems         # the deliberate bad requests are logged by the browser as 400s
    pg.close()
