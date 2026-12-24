"""Independent RE-verification of Wave 8, round 3, in a real browser (P31.1.02, 04, 05; layers 2, 4, 5). Written by the round-3 verifier; it wrote none of the fixes.

Contents: (1) REPLACEMENTS for the round-2 browser tests whose premise the round-2 fix legitimately changed (badge words of the eight classes, the 'unlabelled share' measurement, the 'bypassing charts exist'
control, the inference demonstration label); (2) the honesty of the three-word badge (what the word alone tells a reader); (3) the census at rest and after one action on every page that this fixture can drive, with a
search for chart-like elements outside any card; (4) evasion attempts on origin enforcement through chartCard; (5) saved SVG / PNG / CSV downloaded through the real menu and parsed; (6) the Compare card (log toggle);
(7) tick labels measured with a correct two-dimensional overlap test.
Strict xfail = a defect pinned by this verifier (it fails for the stated reason today).  Run alone, one worker: OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python -m pytest tests/test_verify_phase2_wave8r3_browser.py -q -o addopts="".
"""

from __future__ import annotations

import base64
import json
import re
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import pytest

from tests.test_verify_phase2_wave8_browser import CASES, goto_fig, ids, live, new_page  # noqa: F401  (round-1 verifier fixtures)
from tests.test_verify_phase2_wave8r2_browser import CENSUS_JS, HIST, INK_JS, ORIGINS, click, draw, show  # noqa: F401  (round-2 verifier helpers)
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

WORD3 = {"analytical": "analytical", "numerical": "analytical", "synthetic_simulation": "synthetic", "simulation_recovery": "synthetic", "historical_descriptive": "empirical", "retrospective_oos": "empirical",
         "user_supplied": "empirical", "live": "empirical"}
THREE = {"analytical", "synthetic", "empirical"}


# ------------------------------------------------------------------------------------------------------------------------ (1) replacements
@pytest.mark.parametrize("cls", list(ORIGINS))
def test_every_one_of_the_eight_classes_shows_one_of_the_three_row_words_with_the_class_in_attribute_and_tooltip_round3_replacement(browser, live, cls):  # noqa: F811
    """Replaces ``test_every_one_of_the_eight_classes_shows_its_owner_word_with_the_class_in_attribute_and_tooltip`` (premise: five different words, 'numerical', 'retrospective', 'user-supplied', 'live'). The tip maps the eight
    classes onto the three words of the row: exactly one badge, the word is one of the three, the technical class is in data-origin and begins the tooltip."""
    pg = new_page(browser, live)
    res = draw(pg, {**HIST, "origin": ORIGINS[cls]})
    assert not res["err"] and res["n"] == 1 and res["text"] == WORD3[cls] and res["text"] in THREE and res["origin"] == cls and res["title"].startswith(cls + ":"), res


def test_cards_after_a_representative_action_say_a_row_word_never_unlabelled_round3_replacement(browser, live):  # noqa: F811
    """Replaces ``test_most_cards_drawn_after_an_action_still_say_unlabelled_measured`` (premise: 30-80% of the cards say 'unlabelled'). On every page this fixture can drive, the share of 'unlabelled' cards is now 0: the cards
    of the 11 pages below say analytical, synthetic or empirical. (The pages that need more history than the fixture has cannot be driven: see the pin below.)"""
    pg = new_page(browser, live)
    words = []
    for tab, labels, _ in ACTIONS:
        show(pg, tab)
        for lab in labels:
            click(pg, tab, lab, 6000 if tab in ("backtest", "builder") else 2500)
        words += [b[0] for b in pg.evaluate(CENSUS_JS, tab)["perCard"]]
    assert len(words) >= 35 and set(words) <= THREE, {w: words.count(w) for w in set(words)}
    assert words.count("synthetic") >= 8 and words.count("empirical") >= 14


def test_the_backtest_page_draws_many_cards_and_no_chart_outside_a_card_round3_replacement(browser, live):  # noqa: F811
    """Replaces ``test_the_bypassing_charts_exist_control`` (premise: the Backtest result draws at least one chart outside a card). Same page, same action: now zero bypassing charts and at least ten badged cards."""
    pg = new_page(browser, live)
    show(pg, "backtest")
    click(pg, "backtest", "Run backtest", 6000)
    c = pg.evaluate(CENSUS_JS, "backtest")
    assert c["cards"] >= 10 and c["outside"] == 0 and all(len(b) == 1 and b[0] in THREE for b in c["perCard"]), c


def test_a_result_computed_from_the_loaded_synthetic_example_says_synthetic_example_and_an_edit_says_your_numbers_round3_replacement(browser, live):  # noqa: F811
    """Replaces the assertion ``'Your numbers' in text`` of ``tests/test_inference_browser.py::test_dm_runs_on_the_synthetic_example_and_shows_badges_and_assumptions`` (premise: the loaded example is badged 'Your numbers'). The page now
    badges the unedited example 'Synthetic example (unedited)'; any edit of the form (here: one loss value) makes it 'Your numbers' again (the label is conservative: it never says synthetic for typed numbers)."""
    pg = new_page(browser, live)
    pg.click("#tab-evidence")
    pg.wait_for_selector("[data-role=inference-card]", timeout=60000)

    def run_and_read():
        pg.click("[data-role=inference-run]")
        _wait_until(pg, "!!document.querySelector('[data-role=inference-results] [data-role=inference-badge]')", timeout=90.0)
        return pg.evaluate("[...document.querySelectorAll('[data-role=inference-results] [data-role=inference-badge]')].map((b) => b.textContent)")
    pg.click("[data-role=inference-example]")
    first = run_and_read()
    assert "Synthetic example (unedited)" in first and "Your numbers" not in first, first
    area = pg.locator("[data-role=inference-card] textarea").first
    txt = area.input_value()
    assert txt.strip()
    area.fill(txt.replace(txt.split()[0], "9.99", 1))
    pg.evaluate("document.querySelector('[data-role=inference-results]').replaceChildren()")
    second = run_and_read()
    assert "Your numbers" in second and "Synthetic example (unedited)" not in second, second
    pg.click("[data-role=inference-example]")                                                       # loading again restores the unedited label
    pg.evaluate("document.querySelector('[data-role=inference-results]').replaceChildren()")
    assert "Synthetic example (unedited)" in run_and_read()


# ------------------------------------------------------------------------------------------------------------------------ (2) what the word alone says
def test_the_word_collapses_four_classes_into_empirical_measured_control(browser, live):  # noqa: F811
    """Measured, not a pass/fail on honesty: the visible text of historical_descriptive, retrospective_oos, live and user_supplied is the same word, and numerical and analytical share a word; the class is in
    the tooltip (hover) and data-origin only. This control records the information the badge text loses so that the owner can judge it (see the limitations of the verdict)."""
    pg = new_page(browser, live)
    got = {c: draw(pg, {**HIST, "origin": ORIGINS[c]}) for c in ORIGINS}
    assert {got[c]["text"] for c in ("historical_descriptive", "retrospective_oos", "live", "user_supplied")} == {"empirical"}
    assert got["numerical"]["text"] == got["analytical"]["text"] == "analytical"
    assert "cannot check" in got["user_supplied"]["title"]                                          # the tooltip is honest about typed numbers
    badge = pg.evaluate("() => { const b = document.querySelector('#bb2 [data-role=origin-badge]'); return { aria: b.getAttribute('aria-label'), role: b.getAttribute('role') }; }")
    assert badge["aria"] is None                                                                     # nothing but the title attribute carries the class: it is not on the screen for touch, print or screen-reader users


@pytest.mark.xfail(strict=True, reason="W8R3-RATES-EXAMPLE: on the Rates page the button 'Use the made-up example' fills invented yields; after 'Fit the curve' the cards are badged 'empirical' (class user_supplied) although the numbers are invented by the page. The inference page distinguishes an unedited example ('Synthetic example (unedited)'); the Rates page does not")
def test_the_made_up_rates_example_is_not_badged_empirical(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "rates")
    click(pg, "rates", "Use the made-up example", 1500)
    click(pg, "rates", "Fit the curve", 3000)
    c = pg.evaluate(CENSUS_JS, "rates")
    assert c["cards"] >= 1
    assert all(b[0] != "empirical" for b in c["perCard"]), c["perCard"]


# ------------------------------------------------------------------------------------------------------------------------ (3) the census
ACTIONS = [("compare", ["1M"], 1), ("backtest", ["Run backtest"], 10), ("builder", ["Check on my tickers"], 1), ("options", ["Model data allowed", "Smile and skew"], 3), ("modelcompare", ["Run the comparison"], 1),
           ("futures", ["Model data allowed", "Curve"], 5), ("crypto", ["Model data allowed", "Liquidity & Arbitrage"], 4), ("rates", ["Use the made-up example", "Fit the curve"], 2),
           ("exec", ["Run the algorithms"], 4), ("cash", ["Run it with these settings"], 2), ("evidence", [], 1)]


@pytest.mark.parametrize("tab,labels,minimum", ACTIONS, ids=[a[0] for a in ACTIONS])
def test_after_one_action_every_card_has_exactly_one_badge_a_row_word_and_no_chart_is_outside_a_card(browser, live, tab, labels, minimum):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, tab)
    for lab in labels:
        click(pg, tab, lab, 6000 if tab in ("backtest", "builder") else 2500)
    c = pg.evaluate(CENSUS_JS, tab)
    assert c["cards"] >= minimum, c
    assert c["outside"] == 0, c
    assert all(len(b) == 1 and b[0] in THREE for b in c["perCard"]), c


@pytest.mark.xfail(strict=True, reason="W8R3-UNLABELLED (P31.1.02 acceptance: 'the badge text is the exact word analytical, synthetic or empirical' on every chart card of every workspace page): at rest the Crypto page's card says 'unlabelled' (and the fixer lists 53 chartCard sites in 12 scripts that declare nothing). 'unlabelled' is the P31.1.01 legacy word, not one of the three")
def test_at_rest_every_card_on_all_32_pages_says_one_of_the_three_words(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    tabs = pg.evaluate("[...document.querySelectorAll('[id^=tab-]')].map(e => e.id.slice(4))")
    assert len(tabs) == 32
    words = []
    for t in tabs:
        show(pg, t, 900)
        c = pg.evaluate(CENSUS_JS, t)
        assert c["outside"] == 0, (t, c)
        for b in c["perCard"]:
            assert len(b) == 1, (t, b)
            words.append((t, b[0]))
    bad = [w for w in words if w[1] not in THREE]
    assert not bad, bad


def test_census_at_rest_structure_all_32_pages_exactly_one_badge_per_card_and_no_outside_chart(browser, live):  # noqa: F811
    """The part of the census that does hold: 32 pages, every card has exactly one badge (any word incl. 'unlabelled'), nothing chart-like outside a card."""
    pg = new_page(browser, live)
    tabs = pg.evaluate("[...document.querySelectorAll('[id^=tab-]')].map(e => e.id.slice(4))")
    assert len(tabs) == 32
    n = 0
    for t in tabs:
        show(pg, t, 900)
        c = pg.evaluate(CENSUS_JS, t)
        assert c["outside"] == 0, (t, c)
        assert all(len(b) == 1 for b in c["perCard"]), (t, c)
        n += c["cards"]
    assert n >= 3


# ------------------------------------------------------------------------------------------------------------------------ (4) evasion through chartCard
CARD_JS = """(a) => { const [origin, ancestor] = a; const host = document.createElement('div'); if (ancestor) host.dataset.originClass = ancestor; document.body.appendChild(host);
  const box = document.createElement('div'); host.appendChild(box);
  const opts = { draw: (b) => { b.textContent = 'DRAWN'; }, table: (b) => { b.textContent = 'T'; } }; if (origin !== undefined) opts.origin = origin;
  const card = window.QL.chartCard(box, 'Probe', null, opts); const b = card.querySelector('[data-role=origin-badge]');
  return { drawn: card.textContent.includes('DRAWN'), banner: !!card.querySelector('[data-role=origin-error]'), text: card.querySelector('[data-role=origin-error]') ? card.querySelector('[data-role=origin-error]').textContent : null, badge: b ? b.textContent : null, cls: b ? b.dataset.origin : null }; }"""


def card(pg, origin, ancestor=None):
    return pg.evaluate(CARD_JS, [origin, ancestor])


def test_chartcard_with_a_declared_origin_that_contradicts_the_payload_origin_shows_an_error_not_a_chart(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    for declared, anc in (("analytical", "synthetic_simulation"), ("synthetic_simulation", "historical_descriptive"), ("historical_descriptive", "synthetic_simulation"), ("live", "historical_descriptive"),
                          ({"class": "analytical", "data_source": "closed_form"}, "synthetic_simulation"), ({"class": "synthetic_simulation", "data_source": "simulator", "seed": 3}, "historical_descriptive")):
        r = card(pg, declared, anc)
        assert r["banner"] and not r["drawn"] and r["badge"] is None, (declared, anc, r)


@pytest.mark.parametrize("origin", ["bogus", "", "Empirical", "SYNTHETIC", 7, True, ["analytical"], {"class": 7}, {"class": "synthetic_simulation", "data_source": "simulator"}, {"class": "historical_descriptive", "data_source": "dataset"},
                                    {"class": "analytical", "data_source": "simulator"}])
def test_chartcard_with_an_unknown_or_malformed_origin_shows_an_error_not_a_chart(browser, live, origin):  # noqa: F811
    r = card(new_page(browser, live), origin)
    assert r["banner"] and not r["drawn"] and r["badge"] is None, (origin, r)


def test_chartcard_with_a_missing_origin_is_unlabelled_not_an_error_and_an_inherited_one_is_used_control(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    r = card(pg, None)
    assert r["drawn"] and r["badge"] == "unlabelled" and not r["banner"], r
    assert card(pg, None, "synthetic_simulation")["badge"] == "synthetic"
    assert card(pg, "synthetic_simulation", "synthetic_simulation")["badge"] == "synthetic"
    assert card(pg, "analytical")["badge"] == "analytical"


def test_a_payload_that_says_synthetic_inside_a_block_declared_analytical_is_a_banner_and_the_converse_too(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    assert draw(pg, {**HIST, "origin": ORIGINS["analytical"]}, ancestor="synthetic_simulation")["err"]
    assert draw(pg, {**HIST, "origin": ORIGINS["synthetic_simulation"]}, ancestor="analytical")["err"]
    assert draw(pg, {**HIST, "origin": ORIGINS["historical_descriptive"]}, ancestor="synthetic_simulation")["err"]
    assert not draw(pg, {**HIST, "origin": ORIGINS["synthetic_simulation"]}, ancestor="synthetic_simulation")["err"]


def test_a_forged_page_level_origin_cannot_relabel_a_blocks_declared_class_control(browser, live):  # noqa: F811
    """An ancestor's data-origin-class never overrides a block's own declaration: a contradiction is an error banner, an agreement keeps the block's own class."""
    pg = new_page(browser, live)
    r = draw(pg, {**HIST, "origin": ORIGINS["historical_descriptive"]}, ancestor="historical_descriptive")
    assert r["text"] == "empirical" and r["origin"] == "historical_descriptive"


# ------------------------------------------------------------------------------------------------------------------------ (5) saved files, downloaded through the menu
def _png_text(raw: bytes) -> dict:
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos, out = 8, {}
    while pos < len(raw):
        ln, typ = struct.unpack(">I4s", raw[pos:pos + 8])
        body = raw[pos + 8:pos + 8 + ln]
        assert zlib.crc32(typ + body) & 0xFFFFFFFF == struct.unpack(">I", raw[pos + 8 + ln:pos + 12 + ln])[0], typ        # every chunk's CRC is valid
        if typ == b"tEXt":
            k, v = body.split(b"\x00", 1)
            out[k.decode()] = v.decode()
        pos += 12 + ln
    return out


def _save(pg, card_sel, item):
    pg.click(f"{card_sel} .chartkit button[aria-haspopup]")
    with pg.expect_download() as d:
        pg.click(f"[role=menuitem]:has-text('{item}')")
    return Path(d.value.path()).read_bytes()


def _first_card_sel(pg, tab):
    pg.evaluate("(t) => { const c = document.getElementById('view-' + t).querySelector('.chartcard'); c.id = 'r3card'; }", tab)
    return "#r3card"


@pytest.mark.parametrize("tab,labels,word,cls", [("backtest", ["Run backtest"], "empirical", "historical_descriptive"), ("compare", ["1M"], "empirical", "historical_descriptive"), ("options", ["Model data allowed", "Smile and skew"], "synthetic", "synthetic_simulation")],
                         ids=["backtest", "compare", "options"])
def test_saved_svg_png_and_csv_of_a_badged_card_carry_the_origin(browser, live, tab, labels, word, cls):  # noqa: F811
    pg = new_page(browser, live)
    if tab == "compare":
        show(pg, "backtest")
        click(pg, "backtest", "Run backtest", 6000)                                                    # the Compare chart needs at least one run to draw
    show(pg, tab)
    for lab in labels:
        click(pg, tab, lab, 6000 if tab == "backtest" else 2500)
    sel = _first_card_sel(pg, tab)
    svg = _save(pg, sel, "Save as SVG").decode()
    root = ET.fromstring(svg)                                                                         # XML parse
    ns = "{http://www.w3.org/2000/svg}"
    meta = json.loads(root.find(f"{ns}metadata").text)
    assert meta["origin_class"] == cls and meta["origin_badge"] == word and meta["origin_declared"] == "true", meta
    assert cls in (root.find(f"{ns}desc").text or "")
    png = _png_text(_save(pg, sel, "Save as PNG"))
    assert png.get("viz-origin_class") == cls and png.get("viz-origin_badge") == word, png
    csv_text = _save(pg, sel, "Save numbers").decode()
    head = [l for l in csv_text.splitlines() if l.startswith("#")]
    assert f"# origin_class: {cls}" in head and f"# origin_badge: {word}" in head, head
    assert csv_text.splitlines()[len(head)].startswith('"')                                           # the first data line is the quoted header row


def test_saved_files_of_an_unlabelled_card_say_so_and_never_claim_a_class(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    pg.evaluate("""() => { document.querySelectorAll('#r3u').forEach((e) => e.remove()); const h = document.createElement('div'); h.id = 'r3u'; document.body.appendChild(h);
      window.QL.chartCard(h, 'Unlabelled probe', null, { draw: (b) => { window.QL.C.line(b, { xs: [1, 2, 3], series: [{ name: 'a', color: '#2a6fdb', values: [1, 2, 3] }], height: 120, label: 'p' }); }, table: (b) => { window.QL.simpleTable(b, [{ label: 'x', get: (i) => String(i) }], [1, 2, 3]); } }); }""")
    meta = json.loads(ET.fromstring(_save(pg, "#r3u", "Save as SVG").decode()).find("{http://www.w3.org/2000/svg}metadata").text)
    assert meta["origin_class"] == "unlabelled" and meta["origin_declared"] == "false", meta
    csv_text = _save(pg, "#r3u", "Save numbers").decode()
    assert "# origin_class: unlabelled" in csv_text and "# origin_declared: false" in csv_text


HOSTILE_TITLES = ["=cmd|' /C calc'!A0", "+SUM(1,1)", "-2+3", "@SUM(A1)", "caf\u00e9 \u6f22\u5b57 \U0001f600", "a\"b,c\nd"]


@pytest.mark.parametrize("title", HOSTILE_TITLES, ids=["eq", "plus", "minus", "at", "unicode", "quote_newline"])
def test_csv_of_a_card_with_a_hostile_title_keeps_provenance_in_comment_lines_and_stays_parseable(browser, live, title):  # noqa: F811
    pg = new_page(browser, live)
    pg.evaluate("""(t) => { document.querySelectorAll('#r3h').forEach((e) => e.remove()); const h = document.createElement('div'); h.id = 'r3h'; document.body.appendChild(h);
      window.QL.drawBlock(h, { type: 'histogram', title: t, counts: [1, 3, 2], edges: [0, 1, 2, 3], xlabel: 'x', n: 6, origin: { class: 'synthetic_simulation', data_source: 'simulator', seed: 3 } }, 'blk'); }""", title)
    sel = "#r3h .chartcard"
    out = _save(pg, sel, "Save numbers").decode()
    lines = out.splitlines()
    head = [l for l in lines if l.startswith("#")]
    assert all("\n" not in l for l in head) and any("origin_class: synthetic_simulation" in l for l in head), head
    body = [l for l in lines if not l.startswith("#")]
    import csv as _csv
    import io
    rows = list(_csv.reader(io.StringIO("\n".join(body))))
    assert len({len(r) for r in rows if r}) == 1                                                        # rectangular


@pytest.mark.xfail(strict=True, reason="W8R3-CSV-FORMULA: the browser's 'Save numbers (CSV)' writes every table cell quoted but without neutralising a leading = + - @; a cell whose text starts with '=' or '@' (here the row label of a ranges block) is a formula in a spreadsheet. The server's /api/viz/export refuses non-identifier column names; the card export does not. Low severity (labels come from the platform; user tickers are validated), real for a typed label")
def test_csv_of_a_card_does_not_write_a_cell_that_starts_with_a_formula_character(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    pg.evaluate("""() => { document.querySelectorAll('#r3h').forEach((e) => e.remove()); const h = document.createElement('div'); h.id = 'r3h'; document.body.appendChild(h);
      window.QL.drawBlock(h, { type: 'ranges', title: 'T', rows: [{ label: "=cmd|' /C calc'!A0", low: 1, high: 2, point: 1.5 }, { label: '@x', low: 0, high: 1, point: 0.5 }], ref: null, origin: { class: 'synthetic_simulation', data_source: 'simulator', seed: 3 } }, 'blk'); }""")
    out = _save(pg, "#r3h .chartcard", "Save numbers").decode()
    cells = [c for l in out.splitlines() if not l.startswith("#") for c in re.findall(r'"((?:[^"]|"")*)"', l)]
    assert cells and not [c for c in cells if c and c[0] in "=+@" or (c and c[0] == "-" and not re.match(r"^-?[\d.]", c))], [c for c in cells if c and c[0] in "=+@-"]


# ------------------------------------------------------------------------------------------------------------------------ (6) the Compare card
def test_compare_chart_has_a_table_view_with_the_same_runs_and_a_linear_log_toggle(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "backtest")
    click(pg, "backtest", "Run backtest", 6000)
    show(pg, "compare", 1500)
    st = pg.evaluate("""() => { const v = document.getElementById('view-compare'); const c = v.querySelector('.chartcard'); const seg = [...c.querySelectorAll('.seg button')].map((b) => [b.textContent, b.getAttribute('aria-pressed')]);
      return { seg, badge: c.querySelector('[data-role=origin-badge]').textContent, n: c.querySelectorAll('svg.chart, canvas, .ec-chart').length }; }""")
    assert ["Linear", "true"] in st["seg"] and ["Log", "false"] in st["seg"] and ["Chart", "true"] in st["seg"] and st["badge"] == "empirical" and st["n"] >= 1, st
    pg.evaluate("() => [...document.getElementById('view-compare').querySelectorAll('.chartcard .seg button')].find((b) => b.textContent === 'Table').click()")
    pg.wait_for_timeout(500)
    head = pg.evaluate("[...document.getElementById('view-compare').querySelectorAll('.chartcard table th')].map((t) => t.textContent)")
    assert head and head[0] == "Date" and len(head) >= 2, head
    pg.evaluate("() => [...document.getElementById('view-compare').querySelectorAll('.chartcard .seg button')].find((b) => b.textContent === 'Log').click()")
    pg.wait_for_timeout(500)
    assert pg.evaluate("[...document.getElementById('view-compare').querySelectorAll('.chartcard .seg button')].find((b) => b.textContent === 'Log').getAttribute('aria-pressed')") == "true"


LOG_JS = """(vals) => { const host = document.createElement('div'); host.style.width = '600px'; document.body.appendChild(host); const errs = [];
  const on = (e) => errs.push(String(e.message || e)); window.addEventListener('error', on);
  let thrown = null; try { window.QL.C.line(host, { xs: vals.map((_, i) => i), series: [{ name: 'a', color: '#2a6fdb', values: vals }], log: true, height: 200, label: 'p' }); } catch (e) { thrown = String(e); }
  window.removeEventListener('error', on);
  const svg = host.querySelector('svg'); const ec = host.querySelector('.ec-chart');
  const ytype = ec && window.echarts && window.echarts.getInstanceByDom(ec) ? window.echarts.getInstanceByDom(ec).getOption().yAxis[0].type : null;
  return { thrown, errs, drawn: !!(svg || ec), ytype, text: host.textContent.slice(0, 160), nan: host.innerHTML.includes('NaN') || host.innerHTML.includes('Infinity') }; }"""


@pytest.mark.parametrize("vals", [[1, 2, 3, 4], [1, 0, 3], [1, -2, 3], [0, 0, 0], [-1, -2, -3]], ids=["positive", "has_zero", "has_negative", "all_zero", "all_negative"])
def test_the_log_axis_of_the_shared_line_chart_never_throws_or_writes_nan_ink(browser, live, vals):  # noqa: F811
    """Drives the shared chart kit with log: true: no exception, no page error, no NaN or Infinity in the markup, and the positive case really draws a log axis."""
    pg = new_page(browser, live)
    r = pg.evaluate(LOG_JS, vals)
    assert not r["thrown"] and not r["errs"], r
    assert not r["nan"], r
    assert r["drawn"] and r["ytype"] in ("log", None), r                                             # positive control: the log axis exists for the shared kit


@pytest.mark.parametrize("vals", [[0, 0, 0], [-1, -2, -3]], ids=["all_zero", "all_negative"])
def test_the_log_axis_of_the_shared_line_chart_says_so_when_no_value_is_positive_control(browser, live, vals):  # noqa: F811
    r = new_page(browser, live).evaluate(LOG_JS, vals)
    assert (not r["drawn"] and r["text"].strip()) or r["ytype"] != "log" or re.search(r"not positive|cannot|non-positive|log scale", r["text"], re.I), r


@pytest.mark.parametrize("vals", [[1, 0, 3], [1, -2, 3]], ids=["has_zero", "has_negative"])
@pytest.mark.xfail(strict=True, reason="W8R3-LOG-NONPOSITIVE: the shared line-chart kit (used by the new Compare card, Backtest growth and every chartCard line chart) draws a log y axis over data that contains zero or negative values and says nothing: those points vanish silently from the plot (no message, no linear fallback, no NaN ink). viz.js refuses such a spec; the kit does not. Reachable from the Compare card only if a run's equity reaches zero")
def test_the_log_axis_of_the_shared_line_chart_says_so_when_data_are_not_positive(browser, live, vals):  # noqa: F811
    r = new_page(browser, live).evaluate(LOG_JS, vals)
    assert (not r["drawn"] and r["text"].strip()) or r["ytype"] != "log" or re.search(r"not positive|cannot|non-positive|log scale", r["text"], re.I), r


# ------------------------------------------------------------------------------------------------------------------------ (7) tick labels, measured with a correct two-dimensional overlap test
def _overlap(a, b):
    return not (a["right"] <= b["left"] + 0.5 or b["right"] <= a["left"] + 0.5 or a["bottom"] <= b["top"] + 0.5 or b["bottom"] <= a["top"] + 0.5)


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("width,height", [(1400, 1100), (390, 900)])
@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_no_two_text_marks_overlap_in_two_dimensions_and_none_is_clipped(browser, live, tab, role, root, builder, width, height, scheme):  # noqa: F811
    """Replaces the overlap half of the round-2 tick test, which compared only x extents of labels at the bottom and so mis-flagged two labels in one column at different heights."""
    pg = new_page(browser, live, scheme, width, height, 1)
    goto_fig(pg, tab, role, root, builder, width)
    st = pg.evaluate(INK_JS, root)
    texts = st["texts"]
    for t in texts:
        assert t["left"] >= -0.5 and t["right"] <= st["w"] + 0.5 and t["top"] >= -0.5 and t["bottom"] <= st["h"] + 0.5, ("clipped", t)
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            assert not _overlap(a, b), (builder, a["text"], b["text"])
    assert not st["secondaryAxis"] and st["yAxes"] == 1


def _sig(text):
    return len(re.sub(r"^-?0*\.?0*", "", text.replace("-", "")).replace(".", ""))


@pytest.mark.parametrize("tab,role,root,builder", [c for c in CASES if c[3] != "normal_cdf"], ids=[c[3] for c in CASES if c[3] != "normal_cdf"])
@pytest.mark.xfail(strict=True, reason="W8R3-TICKS: the y axis still labels the padded or raw data extremes at its two ends ('-1.52781' and '2.37778' on the OU figure, '-0.02381' and '0.50006' on the density, '-0.35932' and '1.38009' on the e-process, '-0.05' and '1.05' on the CDF) next to round ticks. Six digits is a cap, not a round tick; on the CDF the axis labels -0.05 and 1.05 for a probability and has no 0 or 1 tick. The 'at most six digits' of round 2 is met, the dataviz rule of round tick values is not")
def test_y_axis_tick_labels_are_round_values_not_the_padded_data_extremes(browser, live, tab, role, root, builder):  # noqa: F811
    pg = new_page(browser, live, "light")
    goto_fig(pg, tab, role, root, builder)
    st = pg.evaluate(INK_JS, root)
    ys = [t for t in st["texts"] if re.fullmatch(r"-?\d+(\.\d+)?", t["text"]) and t["left"] < 60 and t["top"] < st["h"] * 0.95]
    assert ys
    assert all(_sig(t["text"]) <= 3 for t in ys), [t["text"] for t in ys]


@pytest.mark.parametrize("tab,role,root,builder", [c for c in CASES if c[3] == "normal_cdf"], ids=["normal_cdf"])
@pytest.mark.xfail(strict=True, reason="W8R3-CDF-AXIS: the y axis of a cumulative probability labels values outside [0, 1] (-0.05 and 1.05) and draws no tick at 0 or at 1")
def test_a_probability_axis_has_ticks_at_zero_and_one_and_none_outside(browser, live, tab, role, root, builder):  # noqa: F811
    pg = new_page(browser, live, "light")
    goto_fig(pg, tab, role, root, builder)
    st = pg.evaluate(INK_JS, root)
    ys = [float(t["text"]) for t in st["texts"] if re.fullmatch(r"-?\d+(\.\d+)?", t["text"]) and t["left"] < 60 and t["top"] < st["h"] * 0.95]
    assert min(ys) >= 0 and max(ys) <= 1 and 0 in ys and 1 in ys, ys


# ------------------------------------------------------------------------------------------------------------------------ (8) presentation mutants of viz.js, served in flight
# Layer 1b is server side and cannot see these. Each mutant edits one presentation decision of the shared script; the verifier's own invariants (drawn option versus the API spec and the page's theme tokens) judge it.
from tests.test_verify_phase2_wave8_browser import api_spec, controls  # noqa: E402

OPT_JS = """(r) => { const el = document.querySelector(r + ' .ec-chart'), ch = window.echarts.getInstanceByDom(el), o = ch.getOption(), st = getComputedStyle(document.documentElement);
  return { series: o.series.map((s) => ({ name: s.name, color: (s.lineStyle || {}).color, dash: (s.lineStyle || {}).type, lop: (s.lineStyle || {}).opacity, area: s.areaStyle ? { color: s.areaStyle.color, opacity: s.areaStyle.opacity } : null, data: (s.data || []).map((d) => (Array.isArray(d) ? d[1] : (d && d.value !== undefined ? (Array.isArray(d.value) ? d.value[1] : d.value) : d))) })),
           legend: (o.legend && o.legend[0] && o.legend[0].data) || [], ytype: o.yAxis[0].type, s1: st.getPropertyValue('--s1').trim(), s2: st.getPropertyValue('--s2').trim(), ink2: st.getPropertyValue('--ink-2').trim(),
           texts: [...el.querySelectorAll('svg text')].map((t) => t.textContent) }; }"""
JS_MUTANTS = {
    "colour_mapping_shifted_by_one": ("const c = col[k++ % col.length];", "const c = col[(k++ + 1) % col.length];"),
    "dash_assignment_inverted": ('? "6 3" : undefined });', '? undefined : "6 3" });'),
    "band_opacity_0_85": ("opacity: 0.14, name:", "opacity: 0.85, name:"),
    "band_colour_not_its_series": ("bands.push({ lo: s.lo, hi: s.hi, color: c,", "bands.push({ lo: s.lo, hi: s.hi, color: col[2],"),
    "reference_line_value_times_1_02": ("values: spec.series[0].x.map(() => a.value) });", "values: spec.series[0].x.map(() => a.value * 1.02) });"),
    "legend_shows_ids_not_names": ("drawn.push({ id: s.id, name: s.name, color: c,", "drawn.push({ id: s.id, name: s.id, color: c,"),
    "y_axis_label_without_unit": ("yLabel: `${ax.y.label} (${ax.y.unit})`,", "yLabel: `${ax.y.label}`,"),
    "y_axis_forced_log": ('let log = ax.y.scale === "log";', "let log = true;"),
}


def _invariants(opt, spec, builder):
    """Own checks of a drawn figure against the server spec and the theme tokens; returns the list of violated invariants."""
    bad = []
    names = [s["name"] for s in spec["series"] if s["role"] != "simulated_path"]
    drawn = {s["name"]: s for s in opt["series"]}
    for nm in names:
        if nm not in drawn:
            bad.append(f"legend/series name {nm!r} not drawn")
    palette = [opt["s1"], opt["s2"]]
    k = 0
    for s in spec["series"]:
        if s["role"] == "simulated_path" or s["name"] not in drawn:
            continue
        d = drawn[s["name"]]
        if d["color"] != palette[k % 2]:
            bad.append(f"colour of {s['name']!r} is {d['color']} not the theme slot {palette[k % 2]}")
        k += 1
        mixed = s["role"] == "analytical" and any(t is not s and t["role"] not in ("analytical", "simulated_path") for t in spec["series"])
        if (d["dash"] == "dashed") != mixed:
            bad.append(f"dash of {s['name']!r} is {d['dash']}, expected {'dashed' if mixed else 'solid'}")
        if s["lo"] is not None:
            bands = [x for x in opt["series"] if x["area"]]
            if not bands or any(b["area"]["opacity"] > 0.3 for b in bands):
                bad.append("a band is drawn with opacity above 0.3 or not at all")
            elif any(b["area"]["color"] != d["color"] for b in bands):
                bad.append("a band does not wear the colour of its series")
    for a in spec["annotations"]:
        line = drawn.get(a["label"])
        if not line or any(abs(v - a["value"]) > 1e-9 for v in line["data"] if v is not None):
            bad.append("the reference line is not drawn at its payload value")
    ylab = f"{spec['axes']['y']['label']} ({spec['axes']['y']['unit']})"
    if ylab not in opt["texts"]:
        bad.append("the y axis title lacks its unit")
    if opt["ytype"] != ("log" if spec["axes"]["y"]["scale"] == "log" else "value"):
        bad.append(f"y axis type {opt['ytype']} contradicts the spec scale {spec['axes']['y']['scale']}")
    return bad


def _judge_js(browser, live, tab, role, root, builder, find, repl):  # noqa: F811
    pg = new_page(browser, live, "light")
    if find:
        def handler(route):
            body = route.fetch().text()
            assert find in body, find
            route.fulfill(status=200, content_type="application/javascript", body=body.replace(find, repl, 1))
        pg.route("**/viz.js*", handler)
        pg.reload()
        pg.wait_for_selector(".chip")
    goto_fig(pg, tab, role, root, builder)
    spec = api_spec(live, builder, controls(pg, root))["spec"]
    return _invariants(pg.evaluate(OPT_JS, root), spec, builder)


MUT_FIGURES = [CASES[2], CASES[3], CASES[0]]                                                          # normal_cdf (band + two series), sequential_eprocess (reference line), ou_paths (paths + band)


@pytest.mark.parametrize("tab,role,root,builder", MUT_FIGURES, ids=[c[3] for c in MUT_FIGURES])
def test_unmutated_viz_js_satisfies_the_presentation_invariants_positive_control(browser, live, tab, role, root, builder):  # noqa: F811
    assert _judge_js(browser, live, tab, role, root, builder, None, None) == []


@pytest.mark.parametrize("name", list(JS_MUTANTS))
def test_a_presentation_mutant_of_viz_js_is_detected_by_the_verifiers_invariants_on_some_figure(browser, live, name):  # noqa: F811
    find, repl = JS_MUTANTS[name]
    found = []
    for tab, role, root, builder in MUT_FIGURES:
        found += [(builder, b) for b in _judge_js(browser, live, tab, role, root, builder, find, repl)]
    assert found, f"mutant {name} survives every invariant"


# ------------------------------------------------------------------------------------------------------------------------ (9) Compare card: the Table view equals the numbers it is computed from (independent derivation from the stored run)
def test_the_compare_table_cells_equal_an_independent_derivation_from_the_stored_run(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "backtest")
    click(pg, "backtest", "Run backtest", 6000)
    show(pg, "compare", 1500)
    run = pg.evaluate("() => { const r = window.QL.S.runs[0].result; return { dates: r.dates, equity: r.equity }; }")
    pg.evaluate("() => [...document.getElementById('view-compare').querySelectorAll('.chartcard .seg button')].find((b) => b.textContent === 'Table').click()")
    pg.wait_for_timeout(600)
    rows = pg.evaluate("[...document.getElementById('view-compare').querySelectorAll('.chartcard tbody tr')].map((tr) => [...tr.children].map((c) => c.textContent))")
    assert len(rows) >= 5
    base = run["equity"][0]                                                                           # one run: the latest common start is its first date
    by_date = dict(zip(run["dates"], run["equity"]))
    for r in rows:
        want = by_date[r[0]] / base * 100
        assert r[1] == f"{want:.1f}", (r, want)
