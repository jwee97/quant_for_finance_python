"""Round 3, browser: the size-control warning of the joint shift tests reaches the page (banner with the warning, reading starting with NOT SIZE-CONTROLLED, the block-plan table), is absent for a controlled panel, and nothing
overflows a 390 px phone in both themes. The simulated panel is injected server-side (the live server runs in this process); no protected data is touched."""

from __future__ import annotations

import pytest

from src.mllab import core as cm
from src.webapp import ml_kinds_a
from tests.test_verify_mllab_browser import _prepare  # noqa: F401
from tests.test_webapp_alpha_ml_browser import ML, _open, _run, _set, _tab, live  # noqa: F401
from tests.test_webapp_browser import browser, open_tab  # noqa: F401

sync_api = pytest.importorskip("playwright.sync_api")


def _panel(phi):
    p = cm.simulate_panel(20, 300, 4, 0, "null", phi_x=phi, seed=1)
    p.features_info = {"description": "SIMULATED test panel"}
    return p


def _go(pg, card_kind="shift_detection"):
    _tab(pg, ML, "transfer")
    _set(pg, ML, "kind", card_kind)
    pg.wait_for_selector(f"{ML} [data-role=aml-run]")
    _set(pg, ML, "n_perm", 20)
    return _run(pg, ML, timeout=300)


def test_the_not_size_controlled_warning_reaches_the_page_and_is_absent_when_controlled(browser, live, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ml_kinds_a, "make_panel", lambda app, p, **over: _panel(0.99))
    pg = _open(browser, live, "ml", ML)
    out = _go(pg)
    banner = pg.locator(f"{ML} [data-role=aml-warning]")
    assert banner.count() >= 1 and "NOT size-controlled" in banner.first.text_content()
    assert "NOT SIZE-CONTROLLED" in out and "Block permutation of the joint tests" in out and "size controlled" in out.lower()
    monkeypatch.setattr(ml_kinds_a, "make_panel", lambda app, p, **over: _panel(0.5))
    out2 = _go(pg)
    assert pg.locator(f"{ML} [data-role=aml-warning]").count() == 0 and "NOT SIZE-CONTROLLED" not in out2 and "Block permutation of the joint tests" in out2
    assert not [m for m in pg.problems if "status of 400" not in m], pg.problems
    pg.close()


def test_the_warning_view_fits_a_phone_in_both_themes(browser, live, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ml_kinds_a, "make_panel", lambda app, p, **over: _panel(0.99))
    for scheme in ("light", "dark"):
        pg = browser.new_page(viewport={"width": 390, "height": 800}, color_scheme=scheme)
        pg.problems = []
        pg.on("pageerror", lambda e: pg.problems.append(str(e)))
        pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
        pg.goto(live.url)
        pg.wait_for_selector(".chip")
        open_tab(pg, "ml")
        pg.wait_for_selector(f"{ML} [data-role=aml-form]", timeout=60000)
        _go(pg)
        assert pg.locator(f"{ML} [data-role=aml-warning]").count() >= 1
        assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), scheme
        assert not pg.problems, pg.problems
        pg.close()
