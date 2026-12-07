"""Independent browser verification of the Options and volatility lab card: EVERY analysis of every tab runs from its controls (not only the first kind), results carry a provenance label, no result text contains
NaN / undefined / [object Object], requests carry correctly typed JSON, errors are shown on the page, no console or page error appears, and the card (and the whole page) fits a 390 px phone in light and dark with
no element wider than the viewport outside a scrolling table. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import json
import re

import pytest

from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_options_lab_browser import CARD, _open, _run, _set, _tab, live  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")

ALLOWED_SOURCES = {"simulated", "platform", "user_file"}
BAD_TOKENS = re.compile(r"\[object|\bNaN\.|Infinity")                       # prose may legitimately say 'NaN local volatility' or 'undefined points': cells are checked separately
# small overrides so that every analysis finishes in seconds; keyed by (tab, kind)
OVERRIDES = {("rough", "rbergomi"): {"n_paths": 4000, "n_steps": 30}, ("modelrisk", "stability"): {"n_boot": 2}, ("modelrisk", "disagreement"): {"paths": 5000, "market_days": 3}, ("volstrat", "dispersion"): {"n_worlds": 3, "n_days": 400},
             ("volstrat", "crossasset"): {"n_boot": 5}, ("volstrat", "signals"): {"market_days": 130, "every": 5}, ("hedging", "rl"): {"n_rounds": 30, "n_nodes": 21, "batch": 800}, ("hedging", "dynamic"): {"n_paths": 500},
             ("hedging", "costs"): {"n_paths": 500}, ("rough", "vol_of_vol"): {"n_boot": 10}, ("surface", "essvi"): {"n_pairs": 200}, ("rough", "rough_heston"): {"n_steps": 100, "n_u": 120}}
SKIP = {("hedging", "deep")}                                                     # needs PyTorch training: covered by the implementer's browser test as a job


def _run_done(pg, timeout=240.0):
    """Click Run and wait until the run button is enabled again AND a result (provenance line) or an error is on the page."""
    pg.click(f"{CARD} [data-role=ovl-run]")
    _wait_until(pg, "(() => { const b = document.querySelector('[data-role=ovl-run]'); return b && !b.disabled && (document.querySelector('[data-role=ovl-error]') || document.querySelector('[data-role=ovl-source]')); })()", timeout=timeout)
    return pg.locator("[data-role=ovl-results]").text_content()


def _kinds(pg, tab):
    return pg.eval_on_selector_all(f"{CARD} select[data-key=kind] option", "els => els.map(e => e.value)")


def _result_text(pg):
    return pg.locator("[data-role=ovl-results]").text_content()


def _run_kind(pg, tab, kind):
    for k, v in OVERRIDES.get((tab, kind), {}).items():
        _set(pg, k, v)
    out = _run_done(pg)
    err = pg.locator("[data-role=ovl-error]")
    assert not err.count(), (tab, kind, err.first.text_content())
    return out


def _sweep(pg, phone_theme=None):
    seen = []
    for tab in ("surface", "rough", "volstrat", "hedging", "modelrisk"):
        _tab(pg, tab)
        for kind in _kinds(pg, tab):
            if (tab, kind) in SKIP:
                continue
            pg.select_option(f"{CARD} select[data-key=kind]", kind)
            out = _run_kind(pg, tab, kind)
            seen.append((tab, kind))
            assert len(out.strip()) > 40, (tab, kind, out)
            assert not BAD_TOKENS.search(out), (tab, kind, BAD_TOKENS.search(out).group(0), out[:300])
            cells = pg.eval_on_selector_all("[data-role=ovl-results] td", "els => els.map(e => e.textContent.trim())")
            bad = [c for c in cells if re.fullmatch(r"NaN|undefined|null|-?Infinity|\[object Object\]|-?Infinity.*", c)]
            assert not bad, (tab, kind, bad[:5])
            src = pg.locator("[data-role=ovl-source]")
            assert src.count() == 1 and src.get_attribute("data-source") in ALLOWED_SOURCES, (tab, kind)
            assert pg.locator("[data-role=ovl-source]").text_content().strip(), (tab, kind)
            if phone_theme:
                assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (phone_theme, tab, kind, pg.evaluate("document.documentElement.scrollWidth"))
                offenders = pg.evaluate("""() => {
                  const w = window.innerWidth, out = [];
                  for (const el of document.querySelectorAll('[data-role=ovl-card] *')) {
                    const r = el.getBoundingClientRect(); if (r.width === 0 || r.right <= w + 1) continue;
                    let p = el.parentElement, scrolls = false;
                    while (p && p.getAttribute('data-role') !== 'ovl-card') { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll' || o === 'hidden') { scrolls = true; break; } p = p.parentElement; }
                    if (!scrolls) out.push(el.tagName + '.' + el.className + ' right=' + Math.round(r.right));
                  } return out.slice(0, 5); }""")
                assert not offenders, (phone_theme, tab, kind, offenders)
    _tab(pg, "validation")
    out = _run_done(pg)
    assert "26 of 26 checks passed" in out and not BAD_TOKENS.search(out)
    seen.append(("validation", "validation"))
    return seen


def test_every_analysis_of_every_tab_runs_from_its_controls_is_labelled_and_has_clean_text(browser, live):  # noqa: F811
    pg = _open(browser, live)
    seen = _sweep(pg)
    assert len(seen) >= 27                                                       # 5 + 5 + 7 + 4 (deep skipped) + 5 + 1 kinds
    assert not pg.problems, pg.problems
    pg.close()


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_every_analysis_fits_a_390_px_phone_in_both_themes_with_no_element_wider_than_the_screen(browser, live, scheme):  # noqa: F811
    pg = browser.new_page(viewport={"width": 390, "height": 800}, color_scheme=scheme)
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(str(e)))
    pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    open_tab(pg, "options")
    pg.wait_for_selector(f"{CARD} [data-role=ovl-form]", timeout=60000)
    assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    seen = _sweep(pg, phone_theme=scheme)
    assert len(seen) >= 27
    assert not pg.problems, pg.problems
    pg.close()


def test_requests_carry_correctly_typed_json_and_the_controls_change_the_request(browser, live):  # noqa: F811
    pg = _open(browser, live)
    sent = []
    pg.on("request", lambda r: sent.append((r.url, r.post_data)) if "/api/optionslab/" in r.url and r.method == "POST" else None)
    _tab(pg, "rough")
    pg.select_option(f"{CARD} select[data-key=kind]", "rbergomi")
    for k, v in {"H": 0.25, "eta": 1.1, "n_steps": 20, "n_paths": 2000, "seed": 7, "k": "-0.1, 0, 0.1"}.items():
        _set(pg, k, v)
    _set(pg, "skew_term", False)
    _run_done(pg)
    body = json.loads(sent[-1][1])
    assert sent[-1][0].endswith("/api/optionslab/rough")
    assert body["kind"] == "rbergomi" and body["H"] == 0.25 and body["eta"] == 1.1 and body["n_steps"] == 20 and body["n_paths"] == 2000 and body["seed"] == 7
    assert body["k"] == [-0.1, 0.0, 0.1] and body["skew_term"] is False
    assert all(isinstance(body[k], (int, float)) and not isinstance(body[k], bool) for k in ("H", "eta", "n_steps", "n_paths", "seed", "rho", "xi0", "T"))
    # a different control value gives a different answer (the control is wired to the computation, not decorative)
    first = pg.locator(f"{CARD} [data-role=ovl-numbers], {CARD} [data-role=ovl-table]").first.text_content()
    _set(pg, "H", 0.45)
    _run_done(pg)
    assert pg.locator(f"{CARD} [data-role=ovl-numbers], {CARD} [data-role=ovl-table]").first.text_content() != first
    _tab(pg, "modelrisk")
    pg.select_option(f"{CARD} select[data-key=kind]", "scenarios")
    _set(pg, "mc_n", 0)
    _run_done(pg)
    b = json.loads(sent[-1][1])
    assert "mc" not in b and isinstance(b["legs"], list) and isinstance(b["spot_shocks"] if "spot_shocks" in b else [], list)
    _set(pg, "mc_n", 300)
    _run_done(pg)
    b = json.loads(sent[-1][1])
    assert b["mc"]["n"] == 300 and b["mc"]["source"] == "hypothetical" and len(b["mc"]["corr"]) == 3
    assert "HYPOTHETICAL" in pg.locator(CARD).text_content() or "hypothetical" in pg.locator(CARD).text_content().lower()
    assert not pg.problems, pg.problems
    pg.close()


def test_server_refusals_and_client_side_errors_are_shown_and_a_stale_result_never_stays_beside_them(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "hedging")
    pg.select_option(f"{CARD} select[data-key=kind]", "static")
    _run_done(pg)
    _set(pg, "shocks", "0.5, 0.01, 0.02")                                         # not increasing / too large
    _run_done(pg)
    assert pg.locator("[data-role=ovl-error]").count() == 1 and pg.locator("[data-role=ovl-numbers], [data-role=ovl-table]").count() == 0
    _set(pg, "K", "")
    _run_done(pg)
    assert "must be a number" in pg.locator("[data-role=ovl-error]").text_content()
    _tab(pg, "surface")
    pg.select_option(f"{CARD} select[data-key=kind]", "svi")
    _set(pg, "source", "user")
    _set(pg, "k", "0, 1, 2")
    _run_done(pg)
    assert "at least 5" in pg.locator("[data-role=ovl-error]").text_content().lower() or "k must" in pg.locator("[data-role=ovl-error]").text_content()
    # the page itself did not log a console error beyond the refused requests (400s are logged by the browser)
    real = [p for p in pg.problems if "status of 400" not in p]
    assert not real, real
    pg.close()


def test_the_rough_heston_instability_refusal_reaches_the_page_as_a_message(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "rough")
    pg.select_option(f"{CARD} select[data-key=kind]", "rough_heston")
    _set(pg, "u_max", 20)
    _set(pg, "n_u", 60)
    _run_done(pg)
    msg = pg.locator("[data-role=ovl-error]").text_content()
    assert "decayed" in msg or "unstable" in msg
    pg.close()
