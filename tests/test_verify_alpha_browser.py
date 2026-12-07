"""Independent browser verification of the generated Alpha Lab expansion card on #alphalab: controls match the published field declarations (types, bounds), every analysis runs from its controls, sources are
labelled, server errors appear on the page, charts and tables draw, nothing overflows a 390 px viewport in light and dark (checked element by element, not only the document width), text keeps readable contrast,
the console stays clean, and the pre-existing Alpha Lab pages still work next to the card."""

from __future__ import annotations

import pytest

from tests.test_webapp_alpha_ml_browser import ALPHA, SMALL, _kinds, _open, _run, _set, _small, _tab, live  # noqa: F401  (the module's server fixture)
from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")

OVERFLOW_JS = """() => {
  const vw = window.innerWidth, bad = [];
  const scrollers = (el) => { for (let p = el; p && p !== document.body; p = p.parentElement) { const o = getComputedStyle(p).overflowX; if ((o === 'auto' || o === 'scroll') && p.scrollWidth > p.clientWidth) return true; if (o === 'auto' || o === 'scroll' || o === 'hidden') return p.getBoundingClientRect().right <= vw + 1; } return false; };
  for (const el of document.querySelectorAll('[data-role=aml-card] *')) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    if (r.right > vw + 1 && !scrollers(el)) bad.push((el.tagName + '.' + (el.className || '')).slice(0, 60) + ' right=' + Math.round(r.right));
  }
  return { docWidth: document.documentElement.scrollWidth, vw, bad: bad.slice(0, 8) };
}"""

CONTRAST_JS = """() => {
  const lum = (c) => { const [r, g, b] = c.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const parse = (s) => { const m = s.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(',').map(Number); return { rgb: p.slice(0, 3), a: p.length > 3 ? p[3] : 1 }; };
  const bgOf = (el) => { for (let p = el; p; p = p.parentElement) { const c = parse(getComputedStyle(p).backgroundColor); if (c && c.a > 0.9) return c.rgb; } return [255, 255, 255]; };
  const low = [];
  for (const el of document.querySelectorAll('[data-role=aml-card] p, [data-role=aml-card] td, [data-role=aml-card] th, [data-role=aml-card] label, [data-role=aml-card] h3, [data-role=aml-card] h4, [data-role=aml-card] summary, [data-role=aml-card] .banner')) {
    if (!el.textContent.trim() || el.getBoundingClientRect().width === 0) continue;
    const fg = parse(getComputedStyle(el).color); if (!fg) continue;
    const L1 = lum(fg.rgb), L2 = lum(bgOf(el)); const ratio = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
    if (ratio < 3.0) low.push(el.tagName + ' ' + ratio.toFixed(2) + ' ' + el.textContent.trim().slice(0, 30));
  }
  return low.slice(0, 8);
}"""



def test_controls_are_generated_from_the_declared_fields_with_their_bounds_and_types(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    cat = pg.evaluate("async () => await window.QL.api('/api/alphaexp/catalog')")
    checked = 0
    for tab, kinds in cat["tabs"].items():
        _tab(pg, ALPHA, tab)
        for k in kinds:
            _set(pg, ALPHA, "kind", k["id"])
            pg.wait_for_selector(f"{ALPHA} [data-role=aml-run]")
            defaults = {f["key"]: f.get("default") for f in k["fields"]}
            for f in k["fields"]:
                visible = not f.get("show") or str(defaults.get(f["show"][0])) in [str(v) for v in f["show"][1]]
                el = pg.locator(f"{ALPHA} [data-key={f['key']}]")
                assert (el.count() == 1) == visible, (k["id"], f["key"], visible, el.count())
                if not visible:
                    continue
                if f["type"] in ("number", "int"):
                    assert el.get_attribute("type") == "number"
                    if f.get("lo") is not None:
                        assert float(el.get_attribute("min")) == pytest.approx(f["lo"])
                    if f.get("hi") is not None:
                        assert float(el.get_attribute("max")) == pytest.approx(f["hi"])
                    assert el.get_attribute("step") == ("1" if f["type"] == "int" else "any")
                elif f["type"] == "select":
                    opts = el.locator("option").evaluate_all("els => els.map(e => e.value)")
                    assert opts == [str(o) for o in f["options"]], (k["id"], f["key"])
                elif f["type"] == "check":
                    assert el.get_attribute("type") == "checkbox"
                checked += 1
    assert checked > 150 and not pg.problems, pg.problems
    pg.close()


def test_every_analysis_runs_at_390px_in_light_and_dark_without_overflow_console_errors_or_unreadable_text(browser, live):  # noqa: F811
    for scheme in ("light", "dark"):
        pg = browser.new_page(viewport={"width": 390, "height": 800}, color_scheme=scheme)
        pg.problems = []
        pg.on("pageerror", lambda e: pg.problems.append(str(e)))
        pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
        pg.goto(live.url)
        pg.wait_for_selector(".chip")
        open_tab(pg, "alphalab")
        pg.wait_for_selector(f"{ALPHA} [data-role=aml-form]", timeout=60000)
        ran, low_contrast = 0, []
        for tab, kinds in _kinds(pg, ALPHA).items():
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
                out = _run(pg, ALPHA, timeout=300)
                assert not pg.locator(f"{ALPHA} [data-role=aml-error]").count(), (scheme, kid, pg.locator(f"{ALPHA} [data-role=aml-error]").first.text_content())
                assert out.strip() and pg.locator(f"{ALPHA} [data-role=aml-source]").count() == 1
                geo = pg.evaluate(OVERFLOW_JS)
                assert geo["docWidth"] <= geo["vw"] + 1 and not geo["bad"], (scheme, kid, geo)
                low_contrast += [f"{kid}: {c}" for c in pg.evaluate(CONTRAST_JS)]
                ran += 1
        assert ran == 24, ran
        assert not pg.problems, pg.problems
        assert not low_contrast, low_contrast[:10]
        pg.close()


def test_results_draw_charts_and_tables_with_numbers_and_the_source_label_matches_the_data_selected(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    _tab(pg, ALPHA, "dashboard")
    _set(pg, ALPHA, "source", "platform")
    _small(pg, ALPHA, SMALL)
    out = _run(pg, ALPHA, timeout=300)
    src = pg.locator(f"{ALPHA} [data-role=aml-source]")
    assert src.get_attribute("data-source") == "platform" and "HISTORICAL" in src.text_content() and "protected" in src.text_content()
    assert "Signals side by side" in out
    assert pg.locator(f"{ALPHA} [data-role=aml-table] table tbody tr").count() >= 3
    cells = pg.locator(f"{ALPHA} [data-role=aml-table] table tbody td").all_text_contents()
    assert any(any(ch.isdigit() for ch in c) for c in cells) and "NaN" not in " ".join(cells) and "undefined" not in " ".join(cells)
    _tab(pg, ALPHA, "ic")
    _set(pg, ALPHA, "kind", "cross_section")
    _small(pg, ALPHA, SMALL)
    out = _run(pg, ALPHA)
    assert pg.locator(f"{ALPHA} [data-role=aml-source]").get_attribute("data-source") == "simulated"
    assert pg.locator(f"{ALPHA} [data-role=aml-chart] svg, {ALPHA} [data-role=aml-chart] canvas").count() >= 1
    assert "Truth in this world" in pg.locator(f"{ALPHA} [data-role=aml-reading]").text_content()
    assert not pg.problems, pg.problems
    pg.close()


def test_server_refusals_are_shown_on_the_page_and_a_failed_run_does_not_leave_stale_results(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    _tab(pg, ALPHA, "ic")
    _set(pg, ALPHA, "kind", "decay")
    _small(pg, ALPHA, SMALL)
    ok = _run(pg, ALPHA)
    assert ok.strip() and not pg.locator(f"{ALPHA} [data-role=aml-error]").count()
    _set(pg, ALPHA, "lags", "1, 2")                                              # a list of fewer than 3 numbers: the server refuses
    _run(pg, ALPHA)
    err = pg.locator(f"{ALPHA} [data-role=aml-error]")
    assert err.count() == 1 and "lags" in err.text_content()
    assert pg.locator(f"{ALPHA} [data-role=aml-source]").count() == 0           # the previous result is not shown next to the error
    _set(pg, ALPHA, "lags", "1, 2, x")                                           # not numbers: refused by the page before any request
    _run(pg, ALPHA)
    assert "numbers" in pg.locator(f"{ALPHA} [data-role=aml-error]").text_content()
    _set(pg, ALPHA, "lags", "1, 2, 3, 5")
    _set(pg, ALPHA, "n_boot", 5)                                                 # below the declared minimum: the server refuses with the range
    _run(pg, ALPHA)
    assert "n_boot must be between" in pg.locator(f"{ALPHA} [data-role=aml-error]").text_content()
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems                 # Chromium itself logs each 400 reply; nothing else may be logged
    pg.close()


def test_server_text_is_inserted_as_text_not_as_markup(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    _tab(pg, ALPHA, "evidence")
    _set(pg, ALPHA, "kind", "prospective")
    pg.wait_for_selector(f"{ALPHA} [data-role=aml-run]")
    _set(pg, ALPHA, "name", "<img src=x onerror=window.__xss=1>")               # refused by the declared character set
    _run(pg, ALPHA)
    assert pg.evaluate("window.__xss") is None
    assert pg.locator(f"{ALPHA} [data-role=aml-error]").count() == 1
    assert not pg.locator(f"{ALPHA} img").count()
    pg.close()


def test_the_existing_alpha_lab_page_still_works_beside_the_card_and_the_card_survives_a_redraw(browser, live):  # noqa: F811
    pg = _page(browser, live)
    pg.click("#tab-alphalab")
    pg.wait_for_selector(f"{ALPHA} [data-role=aml-form]", timeout=60000)
    page_heading_count = pg.locator("#alphalab h2, #alphalab h3").count()
    assert page_heading_count >= 2                                               # the page's own cards are still there
    _tab(pg, ALPHA, "factors")
    # force a redraw of the page: switch away and back; the card is remounted with its state
    pg.click("#tab-ml")
    pg.wait_for_selector("[data-role=aml-card][data-lab=aml-ml] [data-role=aml-form]", timeout=60000)
    pg.click("#tab-alphalab")
    pg.wait_for_selector(f"{ALPHA} [data-role=aml-form]")
    assert pg.locator(f"{ALPHA} button[data-tab=factors][aria-current=true]").count() == 1
    assert pg.locator(f"{ALPHA}").count() == 1                                    # never mounted twice
    assert not pg.problems, pg.problems
    pg.close()


def test_the_card_has_labelled_controls_a_keyboard_reachable_run_button_and_an_aria_live_results_region(browser, live):  # noqa: F811
    pg = _open(browser, live, "alphalab", ALPHA)
    assert pg.locator(f"{ALPHA} [data-role=aml-results]").get_attribute("aria-live") == "polite"
    unlabeled = pg.evaluate("""() => [...document.querySelectorAll('[data-role=aml-card] input, [data-role=aml-card] select')].filter(e => !e.closest('label') && !e.getAttribute('aria-label')).length""")
    assert unlabeled == 0
    pg.focus(f"{ALPHA} [data-role=aml-run]")
    assert pg.evaluate("document.activeElement.dataset.role") == "aml-run"
    _wait_until(pg, "true")
    pg.close()
