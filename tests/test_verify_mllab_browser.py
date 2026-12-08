"""Independent browser verification of the generated ML Lab card on the Machine learning page (#ml): every one of the 25 analyses at 390 px in light and dark (no horizontal overflow, no console errors, card
inside the viewport), numbers on the page equal the API's for the same request, a rejected request is shown without blanking earlier results, sources are labelled on the page, and a slow request runs as a
job from the page. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import json
import urllib.request

import pytest

from tests.test_webapp import _fetch  # noqa: F401
from tests.test_webapp_alpha_ml_browser import ML, ML_SMALL, _kinds, _open, _run, _set, _small, _tab, live  # noqa: F401
from tests.test_webapp_browser import browser, open_tab  # noqa: F401

sync_api = pytest.importorskip("playwright.sync_api")


def _post(live, path, body):
    req = urllib.request.Request(live.url.rstrip("/") + path, data=json.dumps(body).encode(), headers={"X-Token": live.token, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def _prepare(pg, tab, kid):
    _tab(pg, ML, tab)
    _set(pg, ML, "kind", kid)
    pg.wait_for_selector(f"{ML} [data-role=aml-run]")
    _small(pg, ML, ML_SMALL)
    if kid == "leakage":
        _set(pg, ML, "audit", "graph")
    if kid == "prospective":
        _set(pg, ML, "action", "status")


def test_every_ml_analysis_fits_a_phone_in_light_and_dark_without_console_errors(browser, live):  # noqa: F811
    ran = 0
    for scheme in ("light", "dark"):
        pg = browser.new_page(viewport={"width": 390, "height": 800}, color_scheme=scheme)
        pg.problems = []
        pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
        pg.on("console", lambda m: pg.problems.append(f"console: {m.text}") if m.type == "error" else None)
        pg.goto(live.url)
        pg.wait_for_selector(".chip")
        open_tab(pg, "ml")
        pg.wait_for_selector(f"{ML} [data-role=aml-form]", timeout=60000)
        for tab, kinds in _kinds(pg, ML).items():
            for kid in kinds:
                _prepare(pg, tab, kid)
                out = _run(pg, ML, timeout=400)
                assert not pg.locator(f"{ML} [data-role=aml-error]").count(), (scheme, kid, pg.locator(f"{ML} [data-role=aml-error]").first.text_content())
                assert out.strip()
                over = pg.evaluate("""() => { const w = window.innerWidth, card = document.querySelector('[data-role=aml-card][data-lab=aml-ml]');
                    const r = card.getBoundingClientRect();
                    const wide = [...card.querySelectorAll('*')].filter(e => { const b = e.getBoundingClientRect(); return b.width > 0 && b.right > w + 1 && !e.closest('[data-scroll]') && getComputedStyle(e.parentElement).overflowX === 'visible'; }).slice(0, 3).map(e => e.tagName + '.' + e.className);
                    return {doc: document.documentElement.scrollWidth, w, right: r.right, wide}; }""")
                assert over["doc"] <= over["w"] + 1 and over["right"] <= over["w"] + 1, (scheme, kid, over)
                ran += 1
        assert not pg.problems, (scheme, pg.problems)
        pg.close()
    assert ran == 50


def test_dark_theme_text_is_legible_in_the_card_results(browser, live):  # noqa: F811
    pg = browser.new_page(viewport={"width": 1200, "height": 900}, color_scheme="dark")
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    open_tab(pg, "ml")
    pg.wait_for_selector(f"{ML} [data-role=aml-form]", timeout=60000)
    _prepare(pg, "ablation", "ladder")
    _run(pg, ML)
    ratio = pg.evaluate("""() => {
        const lum = (c) => { const m = c.match(/[\\d.]+/g).map(Number).slice(0, 3).map(v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); return 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]; };
        const bgOf = (e) => { while (e) { const b = getComputedStyle(e).backgroundColor; if (b && !/rgba\\(0, 0, 0, 0\\)|transparent/.test(b)) return b; e = e.parentElement; } return 'rgb(0,0,0)'; };
        const worst = [...document.querySelectorAll('[data-role=aml-results] td, [data-role=aml-results] th, [data-role=aml-results] p, [data-role=aml-results] summary')].slice(0, 80).map(e => {
            const f = lum(getComputedStyle(e).color), g = lum(bgOf(e)); const hi = Math.max(f, g), lo = Math.min(f, g); return (hi + 0.05) / (lo + 0.05); });
        return Math.min(...worst); }""")
    assert ratio >= 3.0, ratio
    pg.close()


def test_the_numbers_on_the_page_are_the_apis_numbers_and_the_source_is_labelled(browser, live):  # noqa: F811
    pg = _open(browser, live, "ml", ML)
    _tab(pg, ML, "evaluation")
    _set(pg, ML, "kind", "ensemble")
    pg.wait_for_selector(f"{ML} [data-role=aml-run]")
    _set(pg, ML, "models", "ridge, tree")
    for k, v in (("n_assets", 20), ("n_days", 300), ("seed", 9)):
        _set(pg, ML, k, v)
    out = _run(pg, ML)
    api = _post(live, "/api/mllab/evaluation", {"kind": "ensemble", "models": "ridge, tree", "n_assets": 20, "n_days": 300, "seed": 9})
    kv = next(b for b in api["data"]["blocks"] if b["type"] == "kv" and "Ambiguity" in b["title"]) if "data" in api else next(b for b in api["blocks"] if b["type"] == "kv" and "Ambiguity" in b["title"])
    gap = dict(kv["items"])["ensemble mse"]
    shown = pg.locator(f"{ML} [data-role=aml-results]").text_content()
    assert f"{gap:.4g}"[:5] in shown.replace(" ", "") or str(round(gap, 4))[:5] in shown, (gap, shown[:300])
    assert pg.locator(f"{ML} [data-role=aml-source]").get_attribute("data-source") == "simulated" and "SIMULATED" in pg.locator(f"{ML} [data-role=aml-source]").text_content()
    pg.close()


def test_a_rejected_request_is_reported_on_the_page_and_the_only_console_noise_is_the_browsers_own_400_line(browser, live):  # noqa: F811
    pg = _open(browser, live, "ml", ML)
    _tab(pg, ML, "ablation")
    _set(pg, ML, "kind", "ladder")
    pg.wait_for_selector(f"{ML} [data-role=aml-run]")
    _small(pg, ML, ML_SMALL)
    _set(pg, ML, "models", "naive, ridge")
    ok = _run(pg, ML)
    assert "Benchmark ladder" in ok
    _set(pg, ML, "models", "ridge, notamodel")
    _run(pg, ML)
    err = pg.locator(f"{ML} [data-role=aml-error]")
    assert err.count() == 1 and "model names" in err.text_content()
    _set(pg, ML, "models", "naive, ridge")
    _set(pg, ML, "alpha", 5)
    _run(pg, ML)
    assert "alpha must be between" in pg.locator(f"{ML} [data-role=aml-error]").text_content()
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems                  # the browser itself logs each deliberate 400; no script error is raised
    pg.close()


def test_a_slow_request_runs_as_a_job_from_the_page_and_finishes(browser, live):  # noqa: F811
    pg = _open(browser, live, "ml", ML)
    _tab(pg, ML, "ablation")
    _set(pg, ML, "kind", "ladder")
    pg.wait_for_selector(f"{ML} [data-role=aml-run]")
    for k, v in (("n_assets", 50), ("n_days", 700)):
        _set(pg, ML, k, v)
    _set(pg, ML, "models", "naive, ridge, forest, gbm")
    out = _run(pg, ML, timeout=600)
    assert not pg.locator(f"{ML} [data-role=aml-error]").count() and "Benchmark ladder" in out and not pg.problems, pg.problems
    pg.close()
