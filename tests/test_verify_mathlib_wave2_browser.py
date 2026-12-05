"""Browser verification of the wave-two areas on the mathematical research library card (Model Comparison page): the new areas and methods are offered from the catalogue, every new method runs from its controls with
no console or page errors, results are labelled synthetic, checks / assumptions / references are shown, and the unconfoundedness warning is displayed for typed causal-forest data."""

from __future__ import annotations

import pytest

from tests.test_verify_mathlib_wave2_api import NEW
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_mathlib_browser import CARD, _open, _run, live  # noqa: F401

sync_api = pytest.importorskip("playwright.sync_api")


def test_new_areas_are_offered_and_every_new_method_runs_from_its_controls_without_console_errors(browser, live):  # noqa: F811
    pg = _open(browser, live)
    areas = set(pg.locator(CARD + "select[data-key=area] option").evaluate_all("els => els.map(e => e.value)"))
    assert {"bayes", "extremes"} <= areas
    for key in NEW:
        area, mid = key.split(".")
        pg.select_option(CARD + "select[data-key=area]", area)
        assert mid in pg.locator(CARD + "select[data-key=method] option").evaluate_all("els => els.map(e => e.value)"), key
        pg.select_option(CARD + "select[data-key=method]", mid)
        _run(pg)
        out = pg.locator(CARD + "[data-role=ml-results]").text_content()
        assert "Synthetic data:" in out and "What this relies on" in out and "References" in out and "Status:" in out, key
        for bad in ("NaN", "undefined", "[object Object]", "Infinity"):
            assert bad not in out, (key, bad)
        assert pg.locator(CARD + "[data-role=ml-results] .banner.err").count() == 0, (key, out[:200])
    assert not pg.problems, pg.problems
    pg.close()


def test_typed_causal_forest_data_carry_the_unconfoundedness_warning_and_bad_input_is_reported(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=area]", "causal")
    pg.select_option(CARD + "select[data-key=method]", "forest")
    xs = ", ".join(f"{((i * 37) % 101) / 50 - 1:.3f}" for i in range(500))
    ys = ", ".join(f"{((i * 53) % 97) / 48 - 1:.3f}" for i in range(500))
    zs = ", ".join(str(i % 2) for i in range(500))
    pg.fill(CARD + "textarea[data-key=x]", xs)
    pg.fill(CARD + "textarea[data-key=y]", ys)
    pg.fill(CARD + "textarea[data-key=z]", zs)
    pg.fill(CARD + "input[data-key=trees]", "40")
    _run(pg)
    assert "Your data:" in pg.locator(CARD + "[data-role=ml-source]").text_content()
    assert "unconfounded" in pg.locator(CARD + "[data-role=ml-warning]").first.text_content()
    pg.fill(CARD + "textarea[data-key=z]", ", ".join(["2"] * 500))
    _run(pg)
    assert pg.locator(CARD + "[data-role=ml-results] .banner.err").count() == 1                              # a treatment that is not 0/1 is reported on the page
    assert all("400" in t or "500" in t for t in pg.problems), pg.problems
    pg.close()
