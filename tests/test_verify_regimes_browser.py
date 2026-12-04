"""Independent browser verification of the Bayesian regimes card (Market Regime Lab): every analysis mode renders real (non-blank) charts without console errors, bad input is reported on the page
rather than hanging, results are cleared when the analysis changes, and the card does not overflow a phone-width viewport."""

from __future__ import annotations

import numpy as np
import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=regime-bayes-card] "


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("vrb_root"), config)
    bundle = make_bundle(n_assets=3, n=600, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("vrb_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running, width=1400):  # noqa: F811
    pg = _page(browser, running)
    pg.set_viewport_size({"width": width, "height": 1000})
    pg.click("#tab-regime")
    pg.wait_for_selector("[data-role=regime-bayes-card]", timeout=60000)
    pg.wait_for_selector(CARD + "select[data-key=ticker] option", timeout=60000, state="attached")
    return pg


def _series():
    r = np.random.default_rng(5)
    return ", ".join(f"{v:.4f}" for v in np.concatenate([r.normal(0, 1, 200), r.normal(0, 3, 150), r.normal(1, 1, 100)]))


def _go(pg, timeout=240.0):
    pg.click("[data-role=rb-run]")
    _wait_until(pg, "document.querySelector('[data-role=rb-results]').children.length > 0 && !document.querySelector('[data-role=rb-run]').disabled", timeout=timeout)
    return pg.locator("[data-role=rb-results]").text_content()


def _charts(pg):
    """What is drawn: for every canvas the share of non-uniform pixels; for every svg the number of path/polyline elements with real geometry. Returns (canvas_stats, svg_geometry_counts)."""
    return pg.evaluate("""() => ({
        canvas: [...document.querySelectorAll('[data-role=rb-results] canvas')].map(c => {
            const w = c.width, h = c.height; if (!w || !h) return [w, h, 0];
            const d = c.getContext('2d').getImageData(0, 0, w, h).data; let diff = 0;
            for (let i = 0; i < d.length; i += 16) { if (d[i] !== d[0] || d[i+1] !== d[1] || d[i+2] !== d[2] || d[i+3] !== d[3]) diff++; }
            return [w, h, diff / (d.length / 16)]; }),
        svg: [...document.querySelectorAll('[data-role=rb-results] svg')].map(s => [...s.querySelectorAll('path,polyline,rect,line')].filter(e => { const b = e.getBBox ? e.getBBox() : {width: 1, height: 1}; return b.width > 0 || b.height > 0; }).length) })""")


MIN_CHARTS = {"bocpd": 2, "hmm": 2, "hierarchical": 2, "switching": 1, "smc": 2, "breaks": 2, "policy": 0}      # the policy card is a table of recommendations by design
MODES = {"bocpd": {}, "hmm": {}, "hierarchical": {"iters": "150"}, "switching": {}, "smc": {"particles": "200", "repeats": "1"}, "breaks": {}, "policy": {}}


@pytest.mark.parametrize("mode", list(MODES))
def test_each_mode_draws_non_blank_charts_with_no_console_errors(browser, live, mode):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=mode]", mode)
    pg.select_option(CARD + "select[data-key=source]", "values")
    pg.fill(CARD + "textarea[data-key=values]", _series())
    for key, val in MODES[mode].items():
        pg.fill(CARD + f"input[data-key={key}]", val)
    text = _go(pg)
    assert pg.locator("[data-role=rb-results] .banner.err").count() == 0, text[:300]
    drawn = _charts(pg)
    assert len(drawn["canvas"]) + len(drawn["svg"]) >= MIN_CHARTS[mode], drawn
    assert all(w > 50 and h > 50 and share > 0.002 for w, h, share in drawn["canvas"]), drawn           # every canvas has drawn something
    assert all(n >= 2 for n in drawn["svg"]), drawn                                                      # every svg chart has geometry (axes plus at least one mark)
    # every probability block names its information set
    lowered = text.lower()
    assert ("filtered" in lowered) or ("retrospective" in lowered) or ("smoothed" in lowered)
    assert not pg.problems, pg.problems
    pg.close()


def test_simulate_and_illustration_modes_are_labelled_synthetic_or_historical(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=mode]", "simulate")
    text = _go(pg)
    assert "synthetic" in text.lower() or "simulated" in text.lower()
    assert pg.locator("[data-role=rb-results] .banner.err").count() == 0
    pg.select_option(CARD + "select[data-key=mode]", "illustration")
    text = _go(pg)
    assert "no regime truth" in text.lower() or "nothing is scored" in text.lower() or "no performance" in text.lower()
    assert not pg.problems, pg.problems
    pg.close()


@pytest.mark.parametrize("bad", ["", "1, 2, 3", "abc, def, " * 20, "1e999 " * 40, "nan " * 40, ("1 " * 39 + "2 ")])
def test_bad_typed_numbers_are_reported_on_the_page_and_the_button_recovers(browser, live, bad):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=source]", "values")
    pg.fill(CARD + "textarea[data-key=values]", bad)
    text = _go(pg, 120)
    assert pg.locator("[data-role=rb-results] .banner.err").count() == 1, text[:200]       # an error banner, not a hang or a blank card
    assert pg.locator("[data-role=rb-run]").is_enabled()
    assert "Traceback" not in text and "undefined" not in text and "NaN" not in text
    assert all("status of 400" in p for p in pg.problems), pg.problems                  # the only console line allowed is the browser's note about the server's 400 answer
    pg.close()


def test_changing_the_analysis_clears_stale_results_and_double_clicking_run_does_not_duplicate(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=source]", "values")
    pg.fill(CARD + "textarea[data-key=values]", _series())
    _go(pg)
    assert pg.locator("[data-role=rb-results]").text_content().strip()
    pg.select_option(CARD + "select[data-key=mode]", "breaks")
    assert pg.locator("[data-role=rb-results]").text_content().strip() == ""                    # no stale BOCPD results under the new heading
    pg.dblclick("[data-role=rb-run]")
    _wait_until(pg, "document.querySelector('[data-role=rb-results]').children.length > 0 && !document.querySelector('[data-role=rb-run]').disabled", timeout=180)
    assert pg.locator("[data-role=rb-results] [data-role=rb-heatmap]").count() == 0
    assert pg.locator("[data-role=rb-results] .banner.err").count() == 0
    assert not pg.problems, pg.problems
    pg.close()


def test_the_card_does_not_scroll_horizontally_on_a_phone_and_results_fit(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=source]", "values")
    pg.fill(CARD + "textarea[data-key=values]", _series())
    _go(pg)
    pg.set_viewport_size({"width": 390, "height": 800})
    pg.wait_for_timeout(800)
    over = pg.evaluate("() => { const c = document.querySelector('[data-role=regime-bayes-card]'); return [document.documentElement.scrollWidth, window.innerWidth, c.scrollWidth, c.clientWidth]; }")
    assert over[0] <= over[1] + 1, over                       # the page itself must not gain a horizontal scrollbar
    assert over[2] <= over[3] + 1, over
    pg.close()


def test_experiment_source_never_offers_a_protected_segment(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=source]", "experiment")
    opts = pg.locator(CARD + "select[data-key=segment] option").all_inner_texts()
    values = pg.locator(CARD + "select[data-key=segment] option").evaluate_all("els => els.map(e => e.value)")
    assert values == ["validation", "train"] and not any("test" in o.lower() or "forward" in o.lower() for o in opts)
    pg.close()


def test_hmm_legend_and_badge_split_real_time_from_in_sample_rows(browser, live):  # noqa: F811
    """Round 3: with a partly fitted path the chart badge says real-time only from the out-of-sample start and the line is split; a whole-sample fit is labelled not real-time everywhere."""
    pg = _open(browser, live)
    pg.select_option(CARD + "select[data-key=mode]", "hmm")
    pg.select_option(CARD + "select[data-key=source]", "values")
    pg.fill(CARD + "textarea[data-key=values]", _series())
    pg.select_option(CARD + "select[data-key=fitFraction]", "0.6")
    text = _go(pg)
    assert pg.locator("[data-role=rb-results] .banner.err").count() == 0, text[:300]
    assert pg.locator("[data-role=kind-filtered_partial]").count() >= 1
    for needle in ("Filtered: real-time only from the out-of-sample start", "Filtered, inside the fitting window (not real-time)", "Filtered (real-time)", "Smoothed (retrospective, not tradeable)"):
        assert needle in text, needle
    # the card must not call a partly fitted path plainly "Filtered (real-time)" in its badge
    assert pg.locator("[data-role=rb-filtered-smoothed] [data-role=kind-filtered]").count() == 0
    pg.select_option(CARD + "select[data-key=fitFraction]", "1")
    text = _go(pg)
    assert pg.locator("[data-role=kind-filtered_insample]").count() >= 1 and "Filtered with parameters fitted on the whole series (not real-time)" in text
    assert "Filtered, parameters fitted on the whole series (not real-time)" in text
    assert pg.locator("[data-role=rb-filtered-smoothed] [data-role=kind-filtered]").count() == 0
    assert not pg.problems, pg.problems
    pg.close()
