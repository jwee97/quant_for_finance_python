"""The Alpha Lab and ML Lab expansion cards in a real browser: mounted under the Alpha & Portfolio Lab and the Machine learning pages, every analysis runs from its generated controls against the backend, sources are
labelled (simulated versus historical), server errors are shown on the page, long requests run as jobs, the cards fit a phone in both themes and the console stays clean. Skipped when Playwright or Chromium is missing."""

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
ALPHA = "[data-role=aml-card][data-lab=aml-alpha]"
ML = "[data-role=aml-card][data-lab=aml-ml]"
SMALL = {"n_assets": 25, "n_days": 400, "n_boot": 20, "reps": 8, "n_signals": 8, "n_trials": 4, "n_subsamples": 15, "n_perm": 30, "n_decisions": 30, "n_late": 4}
ML_SMALL = {"n_assets": 15, "n_days": 300, "n_features": 4, "n_boot": 20, "reps": 8, "n_trials": 4, "n_subsamples": 15, "n_perm": 30, "n_assets_leak": 15}


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("aml_root"), config)
    bundle = make_bundle(n_assets=9, n=1600, seed=5, alpha=0.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("aml_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running, tab, card):  # noqa: F811
    pg = _page(browser, running)
    pg.click(f"#tab-{tab}")
    pg.wait_for_selector(f"{card} [data-role=aml-form]", timeout=60000)
    return pg


def _tab(pg, card, key):
    pg.click(f"{card} button[data-tab={key}]")
    pg.wait_for_selector(f"{card} [data-role=aml-run]")


def _small(pg, card, wanted):
    """Set every control named in ``wanted`` that the current view shows, clamped into the range the control declares (the page puts the server's bounds on its inputs)."""
    for key, value in wanted.items():
        el = pg.locator(f"{card} [data-key={key}]")
        if not el.count() or el.get_attribute("type") != "number":
            continue
        lo, hi = el.get_attribute("min"), el.get_attribute("max")
        v = max(float(lo), value) if lo not in (None, "") else value
        v = min(float(hi), v) if hi not in (None, "") else v
        el.fill(str(int(v) if float(v).is_integer() else v))


def _set(pg, card, key, value):
    el = pg.locator(f"{card} [data-key={key}]")
    if not el.count():
        return False
    if el.evaluate("e => e.tagName") == "SELECT":
        el.select_option(str(value))
    elif el.get_attribute("type") == "checkbox":
        el.set_checked(bool(value))
    else:
        el.fill(str(value))
    return True


def _run(pg, card, timeout=300.0):
    pg.click(f"{card} [data-role=aml-run]")
    cond = f"!!document.querySelector('{card} [data-role=aml-error]') || !!document.querySelector('{card} [data-role=aml-source]')"
    _wait_until(pg, cond, timeout=timeout)
    return pg.locator(f"{card} [data-role=aml-results]").text_content()


def _kinds(pg, card):
    out = {}
    for t in range(pg.locator(f"{card} button[data-tab]").count()):
        tab = pg.locator(f"{card} button[data-tab]").nth(t).get_attribute("data-tab")
        pg.click(f"{card} button[data-tab={tab}]")
        pg.wait_for_selector(f"{card} [data-role=aml-run]")
        out[tab] = pg.locator(f"{card} select[data-key=kind] option").evaluate_all("els => els.map(e => e.value)")
    return out


def test_alpha_card_mounts_under_the_alpha_page_with_its_tabs_and_the_source_warning(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    tabs = [pg.locator(f"{ALPHA} button[data-tab]").nth(i).get_attribute("data-tab") for i in range(pg.locator(f"{ALPHA} button[data-tab]").count())]
    assert tabs == ["ic", "factors", "economics", "combine", "evidence", "dashboard"]
    text = pg.locator(ALPHA).text_content()
    assert "Alpha Lab expansion" in text and "SIMULATED" in text.upper() and "train and validation" in text and not pg.problems
    assert pg.locator(f"{ALPHA} [data-role=aml-limits]").count() == 1
    pg.close()


def test_every_alpha_analysis_runs_from_its_controls_and_labels_its_source(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    ran, all_kinds = 0, _kinds(pg, ALPHA)
    for tab, kinds in all_kinds.items():
        _tab(pg, ALPHA, tab)
        for kid in kinds:
            _set(pg, ALPHA, "kind", kid)
            pg.wait_for_selector(f"{ALPHA} [data-role=aml-run]")
            _small(pg, ALPHA, SMALL)
            if kid == "error_rates":
                _set(pg, ALPHA, "n_signals", 10)
                _set(pg, ALPHA, "n_dates", 150)
            if kid == "lifecycle":
                _set(pg, ALPHA, "mode", "auto")
            out = _run(pg, ALPHA)
            assert not pg.locator(f"{ALPHA} [data-role=aml-error]").count(), (tab, kid, pg.locator(f"{ALPHA} [data-role=aml-error]").first.text_content())
            src = pg.locator(f"{ALPHA} [data-role=aml-source]").get_attribute("data-source")
            assert src in ("simulated", "platform", "user_file") and out.strip(), (tab, kid)
            if src == "simulated":
                assert "SIMULATED" in pg.locator(f"{ALPHA} [data-role=aml-source]").text_content()
            ran += 1
    assert ran == sum(len(v) for v in all_kinds.values()) == 24 and not pg.problems, pg.problems
    pg.close()


def test_platform_results_are_labelled_historical_and_a_bad_input_is_reported_on_the_page(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    _tab(pg, ALPHA, "ic")
    _set(pg, ALPHA, "source", "platform")
    out = _run(pg, ALPHA)
    assert pg.locator(f"{ALPHA} [data-role=aml-source]").get_attribute("data-source") == "platform" and "HISTORICAL" in pg.locator(f"{ALPHA} [data-role=aml-source]").text_content()
    assert "protected test segment starts" in out
    assert not pg.problems, pg.problems
    _set(pg, ALPHA, "source", "simulated")
    _set(pg, ALPHA, "horizon", 99)
    _run(pg, ALPHA)
    assert "horizon must be between" in pg.locator(f"{ALPHA} [data-role=aml-error]").text_content()
    _set(pg, ALPHA, "horizon", "")
    _run(pg, ALPHA)
    assert "must be a number" in pg.locator(f"{ALPHA} [data-role=aml-error]").text_content()
    pg.close()


def test_a_long_alpha_request_runs_as_a_job_and_finishes(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    _tab(pg, ALPHA, "evidence")
    _set(pg, ALPHA, "kind", "error_rates")
    pg.wait_for_selector(f"{ALPHA} [data-role=aml-run]")
    _set(pg, ALPHA, "reps", 40)
    _set(pg, ALPHA, "n_signals", 30)
    out = _run(pg, ALPHA, timeout=300)
    assert not pg.problems and "family-wise error rate" in out and "SIMULATED" in pg.locator(f"{ALPHA} [data-role=aml-source]").text_content()
    pg.close()


def test_ml_card_mounts_under_the_ml_page_and_every_analysis_runs(browser, live):  # noqa: F811
    pg = _open(browser, live, "ml", ML)
    tabs = [pg.locator(f"{ML} button[data-tab]").nth(i).get_attribute("data-tab") for i in range(pg.locator(f"{ML} button[data-tab]").count())]
    assert tabs == ["ablation", "transfer", "evaluation", "stability", "training"]
    text = pg.locator(ML).text_content()
    assert "Machine Learning Lab expansion" in text and "protected" in text or "train and validation" in text
    ran, all_kinds = 0, _kinds(pg, ML)
    for tab, kinds in all_kinds.items():
        _tab(pg, ML, tab)
        for kid in kinds:
            _set(pg, ML, "kind", kid)
            pg.wait_for_selector(f"{ML} [data-role=aml-run]")
            _small(pg, ML, ML_SMALL)
            if kid == "leakage":
                _set(pg, ML, "audit", "graph")
            if kid == "prospective":
                _set(pg, ML, "action", "status")
            if kid in ("hpo",):
                _set(pg, ML, "model", "ridge")
            out = _run(pg, ML, timeout=400)
            assert not pg.locator(f"{ML} [data-role=aml-error]").count(), (tab, kid, pg.locator(f"{ML} [data-role=aml-error]").first.text_content())
            assert pg.locator(f"{ML} [data-role=aml-source]").get_attribute("data-source") in ("simulated", "platform"), (tab, kid)
            ran += 1
    assert ran == sum(len(v) for v in all_kinds.values()) == 25 and not pg.problems, pg.problems
    pg.close()


def test_ml_platform_source_is_historical_and_never_reads_the_protected_segments(browser, live):  # noqa: F811
    pg = _open(browser, live, "ml", ML)
    _tab(pg, ML, "ablation")
    _set(pg, ML, "kind", "feature_ablation")
    pg.wait_for_selector(f"{ML} [data-role=aml-run]")
    _set(pg, ML, "source", "platform")
    _small(pg, ML, {"n_boot": 20})
    out = _run(pg, ML)
    txt = pg.locator(f"{ML} [data-role=aml-source]").text_content()
    assert "HISTORICAL" in txt and pg.locator(f"{ML} [data-role=aml-source]").get_attribute("data-source") == "platform"
    assert "protected test segment starts" in pg.locator(ML).text_content() and "returns" in out
    assert not pg.problems, pg.problems
    _set(pg, ML, "n_boot", 5)
    _run(pg, ML)
    assert "n_boot must be between" in pg.locator(f"{ML} [data-role=aml-error]").text_content()
    pg.close()


def test_the_cards_survive_a_page_redraw_and_fit_a_phone_in_both_themes(browser, live):  # noqa: F811
    for scheme in ("light", "dark"):
        pg = browser.new_page(viewport={"width": 390, "height": 800}, color_scheme=scheme)
        pg.problems = []
        pg.on("pageerror", lambda e: pg.problems.append(str(e)))
        pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
        pg.goto(live.url)
        pg.wait_for_selector(".chip")
        for tab, card, kind_tab, kind, expect in (("alphalab", ALPHA, "ic", "cross_section", "Rank (Spearman)"), ("alphalab", ALPHA, "factors", "redundancy", "Mean cross-sectional correlation"),
                                                  ("alphalab", ALPHA, "dashboard", "compare", "Signals side by side"), ("ml", ML, "ablation", "ladder", "Benchmark ladder"), ("ml", ML, "evaluation", "calibration", "Coverage"), ("ml", ML, "training", "leakage", "Audit")):
            open_tab(pg, tab)
            pg.wait_for_selector(f"{card} [data-role=aml-form]", timeout=60000)
            _tab(pg, card, kind_tab)
            _set(pg, card, "kind", kind)
            pg.wait_for_selector(f"{card} [data-role=aml-run]")
            _small(pg, card, SMALL if card == ALPHA else ML_SMALL)
            if kind == "leakage":
                _set(pg, card, "audit", "graph")
            out = _run(pg, card, timeout=300)
            assert expect in out, (tab, kind, out[:200])
            assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (scheme, tab, kind, pg.evaluate("document.documentElement.scrollWidth"))
        assert not pg.problems, pg.problems
        pg.close()
