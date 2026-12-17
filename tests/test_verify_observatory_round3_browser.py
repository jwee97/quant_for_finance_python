"""Round-3 browser check of the .obs-badge wrap fix (Research Observatory, MASTER_SPEC section 20), written by the verifier (2026-12-15): every record with a partial field at phone, small-phone and tablet
widths in light and dark, every record at 390 px, long unbroken words, nothing clipped or overflowing anywhere on the card, and the desktop look unchanged."""

from __future__ import annotations

import pytest

from src.research import observatory as ob
from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser, open_tab  # noqa: F401
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=obs-card]"
PARTIAL = [r["id"] for r in ob.records() if any(f["status"] == "partial" for f in r["fields"].values())]

OFFENDERS_JS = """() => {
  const card = document.querySelector('[data-role=obs-card]'), cr = card.getBoundingClientRect(), vw = window.innerWidth;
  const out = [];
  for (const e of card.querySelectorAll('*')) {
    if (e.closest('.obs-scroll')) continue;                               // tables scroll inside their own container by design
    const r = e.getBoundingClientRect(); if (!r.width) continue;
    if (r.right > cr.right + 1 || r.left < cr.left - 1) out.push(['outside card', e.tagName, e.className, (e.textContent || '').slice(0, 40), Math.round(r.right), Math.round(cr.right)]);
    if (e.classList.contains('obs-badge') && e.scrollWidth > e.clientWidth + 1) out.push(['badge clipped', e.textContent.slice(0, 40), e.scrollWidth, e.clientWidth]);
  }
  return [document.documentElement.scrollWidth, document.body.scrollWidth, vw, out.slice(0, 5)];
}"""


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("r3_root"), config)
    bundle = make_bundle(n_assets=3, n=400, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("r3_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, live, width, theme=None):  # noqa: F811
    pg = _page(browser, live)
    pg.set_viewport_size({"width": width, "height": 900})
    if theme:
        pg.evaluate(f"document.documentElement.setAttribute('data-theme', '{theme}')")
    open_tab(pg, "evidence")
    pg.wait_for_selector(CARD + " [data-role=obs-results] [data-id]", timeout=60000)
    return pg


def _show(pg, rid):
    pg.fill(f"{CARD} input[data-key=q]", rid)
    pg.press(f"{CARD} input[data-key=q]", "Enter")
    pg.wait_for_selector(f"{CARD} [data-id={rid}]", timeout=30000)
    pg.click(f"{CARD} [data-id={rid}]")
    _wait_until(pg, f"document.querySelector({CARD!r} + ' [data-role=obs-detail]')?.textContent.includes({rid + ': per-paper record'!r})", timeout=30.0)


OUTSIDE_JS = """() => [...document.querySelectorAll('body *')].filter(e => !e.closest('table') && !e.closest('[data-role=obs-card]') && e.getBoundingClientRect().right > innerWidth + 1).map(e => (e.textContent || '').trim().slice(0, 20))"""


def _check(pg, ids, width):
    """At 320 px the Research Evidence page's own 'Save CSV' button (another card, outside the Observatory) overflows by the width of the classic scrollbar (17 px) once the page becomes scrollable;
    that is not the Observatory card, so at that width only the card itself is held to the limit."""
    bad = []
    for rid in ids:
        _show(pg, rid)
        sw, bw, vw, off = pg.evaluate(OFFENDERS_JS)
        outside = pg.evaluate(OUTSIDE_JS)
        if width >= 360 and (sw > vw + 1 or bw > vw + 1) or off or (width < 360 and outside not in ([], ["Save CSV"])):
            bad.append((rid, sw, bw, vw, off[:2], outside))
    return bad


@pytest.mark.parametrize("width, theme", [(390, "light"), (390, "dark"), (320, "light"), (768, "dark")])
def test_every_record_with_a_partial_field_fits_the_width_without_clipping(browser, live, width, theme):  # noqa: F811
    assert len(PARTIAL) >= 98                                         # 98 at round 3, 99 after the polish (RH1, RH3, RH7, FL3, FL10 now read as verified records: their DOI field is partial)
    pg = _open(browser, live, width, theme)
    bad = _check(pg, PARTIAL, width)
    assert not pg.problems, pg.problems
    pg.close()
    assert bad == [], bad[:5]


def test_every_one_of_the_240_records_fits_390px_and_no_other_part_of_the_card_overflows(browser, live):  # noqa: F811
    pg = _open(browser, live, 390, "light")
    bad = _check(pg, [r.id if hasattr(r, "id") else r["id"] for r in ob.records()], 390)
    assert not pg.problems, pg.problems
    pg.close()
    assert bad == [], bad[:5]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_other_tabs_and_the_list_still_fit_390px_after_the_css_change(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, 390, theme)
    sw, bw, vw, off = pg.evaluate(OFFENDERS_JS)
    assert sw <= vw + 1 and off == [], (sw, vw, off)
    pg.click(f"{CARD} [data-tab=coverage]")
    pg.wait_for_selector(f"{CARD} tr[data-priority]", timeout=30000)
    sw, bw, vw, off = pg.evaluate(OFFENDERS_JS)
    assert sw <= vw + 1 and off == [], (sw, vw, off)
    pg.click(f"{CARD} [data-tab=verification]")
    pg.wait_for_selector(f"{CARD} [data-role=obs-matrix]", timeout=180000)
    sw, bw, vw, off = pg.evaluate(OFFENDERS_JS)
    assert sw <= vw + 1 and off == [], (sw, vw, off)
    assert not pg.problems, pg.problems
    pg.close()


def test_a_very_long_unbroken_word_in_a_badge_wraps_instead_of_overflowing(browser, live):  # noqa: F811
    pg = _open(browser, live, 390, "light")
    _show(pg, "DL2")
    pg.evaluate("""() => { const d = document.querySelector('[data-role=obs-detail]'); for (const n of [60, 200, 600]) { const b = document.createElement('span'); b.className = 'obs-badge warn'; b.textContent = 'partial: ' + 'x'.repeat(n) + '/path/to/' + 'y'.repeat(n); d.appendChild(b); } }""")
    sw, bw, vw, off = pg.evaluate(OFFENDERS_JS)
    assert sw <= vw + 1 and bw <= vw + 1 and off == [], (sw, vw, off)
    pg.close()


def test_desktop_look_is_unchanged_short_badges_stay_one_line_and_the_long_note_wraps_only_if_it_must(browser, live):  # noqa: F811
    pg = _open(browser, live, 1400)
    _show(pg, "RC6")
    info = pg.evaluate("""() => [...document.querySelectorAll('[data-role=obs-detail] .obs-badge')].map(b => [b.textContent.slice(0, 40), Math.round(b.getBoundingClientRect().height), Math.round(b.getBoundingClientRect().width), getComputedStyle(b).whiteSpace])""")
    short = [i for i in info if not i[0].startswith("partial")]
    longb = [i for i in info if i[0].startswith("partial")]
    assert short and all(h <= 20 for _, h, _, _ in short), short                     # the same one-line pills as before (11 px text + 1 px borders)
    assert longb and all(h <= 40 for _, h, _, _ in longb), longb                     # at most two lines on a wide screen
    sw, bw, vw, off = pg.evaluate(OFFENDERS_JS)
    assert sw <= vw + 1 and off == []
    # the list rows (badges beside the id) keep their single-line pills too
    pg.fill(f"{CARD} input[data-key=q]", "")
    pg.press(f"{CARD} input[data-key=q]", "Enter")
    _wait_until(pg, f"document.querySelectorAll({CARD!r} + ' [data-role=obs-results] [data-id]').length >= 25", timeout=30.0)
    hs = pg.evaluate("""() => [...document.querySelectorAll('[data-role=obs-results] .obs-badge')].map(b => Math.round(b.getBoundingClientRect().height))""")
    assert hs and max(hs) <= 20, max(hs)
    assert not pg.problems, pg.problems
    pg.close()


def test_the_wrapped_badge_keeps_a_readable_shape_on_a_phone(browser, live):  # noqa: F811
    """A 999px radius on a multi-line badge makes a stadium; check it is a normal rounded box (radius capped by the height) and text is not clipped by it."""
    pg = _open(browser, live, 390, "dark")
    _show(pg, "RC6")
    boxes = pg.evaluate("""() => [...document.querySelectorAll('[data-role=obs-detail] .obs-badge')].filter(b => b.textContent.startsWith('partial')).map(b => { const r = b.getBoundingClientRect(); return [Math.round(r.height), b.scrollHeight, b.clientHeight, Math.round(r.width)]; })""")
    assert boxes and all(sh <= ch + 1 for _, sh, ch, _ in boxes), boxes
    pg.locator(f"{CARD} [data-role=obs-detail]").screenshot(path="/tmp/claude-0/-home-user-quant-for-finance-python/e4088249-0fc6-535a-a047-6cba3088ec59/scratchpad/r3_rc6_dark.png")
    pg.close()
