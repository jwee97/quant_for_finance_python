"""Independent RE-verification of Wave 8, round 4, in a real browser (P31.1.02, 04, 05, 06; layers 2, 4, 5). Written by the round-4 verifier; it wrote none of the fixes.

(1) REPLACEMENTS for the seven browser assertions that the round-3 fix legitimately made red (their premise was the pre-fix state; the old tests carry RETIRED comments and were not edited):
    representative-action census (>= 14 empirical cards), saved svg/png origin class for Backtest and Compare, the Compare badge word, the 'word collapses four classes' aria-label None control (round 3),
    the badge/legend accessibility observation (round 2) and the density-below-zero observation (round 1).
(2) The origin follows the payload: ``QL.declareOrigin`` driven with crafted payloads, the Compare page with mixed runs, the Rates example edited and restored.
(3) The visible origin qualifier (chip) and the aria-label of all eight classes.
(4) Ticks of all four figures, light and dark, 1400 and 390 px; the probability axis with data outside [0, 1]; the log-axis message.
(5) CSV: formula neutralisation of the card export and what it does to plain and formatted negative numbers.
(6) P31.1.02: the census of cards on every page this fixture can drive, and the pages it cannot.
Strict xfail = a defect pinned by this verifier (it fails for the stated reason today; run with --runxfail to see it). Run alone, one worker: OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python -m pytest tests/test_verify_phase2_wave8r4_browser.py -q -o addopts="".
"""

from __future__ import annotations

import csv
import io
import json
import re
import xml.etree.ElementTree as ET

import pytest

from tests.test_verify_phase2_wave8_browser import CASES, goto_fig, ids, live, new_page  # noqa: F401  (round-1 verifier fixtures)
from tests.test_verify_phase2_wave8r2_browser import CENSUS_JS, HIST, INK_JS, ORIGINS, click, draw, show  # noqa: F401  (round-2 verifier helpers)
from tests.test_verify_phase2_wave8r3_browser import ACTIONS, THREE, WORD3, _png_text, _save, LOG_JS  # noqa: F401  (round-3 verifier helpers)
from tests.test_webapp_browser import browser  # noqa: F401

MEANING_START = {"analytical": "a closed-form", "numerical": "a deterministic numerical", "synthetic_simulation": "pseudo-random draws", "simulation_recovery": "a method run on simulated data", "historical_descriptive": "a description of stored",
                 "retrospective_oos": "a retrospective out-of-sample", "user_supplied": "numbers you supplied", "live": "live observations"}
QUALIFIER = {"numerical": "numerical", "simulation_recovery": "recovery", "retrospective_oos": "retrospective", "user_supplied": "user-supplied", "live": "live"}


def _sig(text):
    return len(re.sub(r"^-?0*\.?0*", "", text.replace("-", "")).replace(".", ""))


def _num_labels(st, axis):
    out = [t for t in st["texts"] if re.fullmatch(r"-?\d+(\.\d+)?", t["text"])]
    return [t for t in out if (t["left"] < 60 and t["top"] < st["h"] * 0.95)] if axis == "y" else [t for t in out if t["top"] >= st["h"] * 0.8]


# ------------------------------------------------------------------------------------------------------------------------ (1) replacements
def test_cards_after_a_representative_action_round4_replacement(browser, live):  # noqa: F811
    """Replaces ``test_cards_after_a_representative_action_say_a_row_word_never_unlabelled_round3_replacement`` (premise: at least 14 'empirical' cards). The fixture's platform bundle is generated (name 'synthetic7'), so
    the Backtest, Builder, Options, Futures, Rates, Execution, Cash, Model comparison and Evidence cards are synthetic; the cards that stay empirical are the crypto cards (BTC and ETH are stored platform data, the page says so)
    and the empty Compare page (pinned separately). Same strength as before: one of the three words on every card, none unlabelled; stronger: the per-page words are asserted, not only a count."""
    pg = new_page(browser, live)
    per = {}
    for tab, labels, _ in ACTIONS:
        show(pg, tab)
        for lab in labels:
            click(pg, tab, lab, 6000 if tab in ("backtest", "builder") else 2500)
        per[tab] = [b[0] for b in pg.evaluate(CENSUS_JS, tab)["perCard"]]
    words = [w for v in per.values() for w in v]
    assert len(words) >= 35 and set(words) <= THREE and "unlabelled" not in words, per
    for tab in ("backtest", "builder", "options", "modelcompare", "futures", "rates", "exec", "cash", "evidence"):
        assert per[tab] and set(per[tab]) == {"synthetic"}, (tab, per[tab])
    assert words.count("synthetic") >= 30 and set(per["crypto"]) == {"empirical"}


@pytest.mark.parametrize("tab", ["backtest", "compare"])
def test_saved_svg_png_and_csv_of_a_backtest_card_carry_the_class_the_card_shows_round4_replacement(browser, live, tab):  # noqa: F811
    """Replaces ``test_saved_svg_png_and_csv_of_a_badged_card_carry_the_origin[backtest|compare]`` (premise: class historical_descriptive, word empirical). On this fixture the Backtest runs on generated prices, so the class
    is synthetic_simulation / synthetic. The replacement ties the saved file to the card ON SCREEN (read from the DOM) as well as to the expected class, so a file cannot disagree with its card."""
    pg = new_page(browser, live)
    show(pg, "backtest")
    click(pg, "backtest", "Run backtest", 6000)
    if tab == "compare":
        show(pg, "compare", 1500)
    pg.evaluate("(t) => { document.getElementById('view-' + t).querySelector('.chartcard').id = 'r4card'; }", tab)
    shown = pg.evaluate("() => { const b = document.querySelector('#r4card [data-role=origin-badge]'); return { word: b.textContent, cls: b.dataset.origin }; }")
    assert shown == {"word": "synthetic", "cls": "synthetic_simulation"}, shown
    root = ET.fromstring(_save(pg, "#r4card", "Save as SVG").decode())
    ns = "{http://www.w3.org/2000/svg}"
    meta = json.loads(root.find(f"{ns}metadata").text)
    assert (meta["origin_class"], meta["origin_badge"], meta["origin_declared"]) == (shown["cls"], shown["word"], "true"), meta
    assert shown["cls"] in (root.find(f"{ns}desc").text or "")
    png = _png_text(_save(pg, "#r4card", "Save as PNG"))
    assert png.get("viz-origin_class") == shown["cls"] and png.get("viz-origin_badge") == shown["word"], png
    text = _save(pg, "#r4card", "Save numbers").decode()
    head = [x for x in text.splitlines() if x.startswith("#")]
    assert f"# origin_class: {shown['cls']}" in head and f"# origin_badge: {shown['word']}" in head and "# origin_declared: true" in head, head


def test_compare_chart_has_a_table_view_a_linear_log_toggle_and_the_class_of_its_runs_round4_replacement(browser, live):  # noqa: F811
    """Replaces ``test_compare_chart_has_a_table_view_with_the_same_runs_and_a_linear_log_toggle`` (premise: the Compare badge reads 'empirical'). Everything else of the old test is kept; the badge of runs made on
    this fixture's generated prices reads 'synthetic'."""
    pg = new_page(browser, live)
    show(pg, "backtest")
    click(pg, "backtest", "Run backtest", 6000)
    show(pg, "compare", 1500)
    st = pg.evaluate("""() => { const c = document.getElementById('view-compare').querySelector('.chartcard'); const seg = [...c.querySelectorAll('.seg button')].map((b) => [b.textContent, b.getAttribute('aria-pressed')]);
      return { seg, badge: c.querySelector('[data-role=origin-badge]').textContent, n: c.querySelectorAll('svg.chart, canvas, .ec-chart').length }; }""")
    assert ["Linear", "true"] in st["seg"] and ["Log", "false"] in st["seg"] and ["Chart", "true"] in st["seg"] and st["badge"] == "synthetic" and st["n"] >= 1, st
    pg.evaluate("() => [...document.getElementById('view-compare').querySelectorAll('.chartcard .seg button')].find((b) => b.textContent === 'Table').click()")
    pg.wait_for_timeout(500)
    head = pg.evaluate("[...document.getElementById('view-compare').querySelectorAll('.chartcard table th')].map((t) => t.textContent)")
    assert head and head[0] == "Date" and len(head) >= 2, head
    pg.evaluate("() => [...document.getElementById('view-compare').querySelectorAll('.chartcard .seg button')].find((b) => b.textContent === 'Log').click()")
    pg.wait_for_timeout(500)
    assert pg.evaluate("[...document.getElementById('view-compare').querySelectorAll('.chartcard .seg button')].find((b) => b.textContent === 'Log').getAttribute('aria-pressed')") == "true"


BADGE_JS = """() => { const b = document.querySelector('#bb2 [data-role=origin-badge]'), card = document.querySelector('#bb2 .chartcard'), qs = [...card.querySelectorAll('[data-role=origin-qualifier]')];
  return { text: b.textContent, cls: b.dataset.origin, aria: b.getAttribute('aria-label'), title: b.title, nbadge: card.querySelectorAll('[data-role=origin-badge]').length, q: qs.map((q) => [q.textContent, q.dataset.origin, q.title, q.getBoundingClientRect().width > 0]),
           sameBar: qs.every((q) => q.parentElement === b.parentElement), badgeTab: b.tabIndex }; }"""


@pytest.mark.parametrize("cls", list(ORIGINS))
def test_every_class_has_an_aria_label_naming_the_class_and_a_visible_chip_only_where_the_word_hides_a_distinction_round4_replacement(browser, live, cls):  # noqa: F811
    """Replaces the aria-label None assertion of ``test_the_word_collapses_four_classes_into_empirical_measured_control`` (premise: nothing but a tooltip carries the class). Now: exactly one badge with one of the three words,
    an aria-label that begins with that word and names the class and its meaning, and a visible qualifier chip (not a badge) beside it for exactly the five classes whose word hides a distinction."""
    pg = new_page(browser, live)
    res = draw(pg, {**HIST, "origin": ORIGINS[cls]})
    assert not res["err"], res
    b = pg.evaluate(BADGE_JS)
    assert b["nbadge"] == 1 and b["text"] == WORD3[cls] and b["cls"] == cls
    assert b["aria"].startswith(f"{WORD3[cls]}: {cls.replace('_', ' ')}, ") and MEANING_START[cls] in b["aria"], b
    assert b["title"].startswith(cls + ":")
    if cls in QUALIFIER:
        assert [q[:2] for q in b["q"]] == [[QUALIFIER[cls], cls]] and b["q"][0][3] and b["sameBar"], b
        assert MEANING_START[cls] in b["q"][0][2]
    else:
        assert b["q"] == [], b


def test_the_four_classes_that_share_the_word_empirical_are_told_apart_on_the_screen_round4_replacement(browser, live):  # noqa: F811
    """The information the badge word loses (historical / retrospective / live / user-supplied) is visible text next to it, and numerical differs from analytical on screen too."""
    pg = new_page(browser, live)
    seen = {}
    for c in ("historical_descriptive", "retrospective_oos", "live", "user_supplied", "numerical", "analytical"):
        draw(pg, {**HIST, "origin": ORIGINS[c]})
        b = pg.evaluate(BADGE_JS)
        seen[c] = (b["text"], tuple(q[0] for q in b["q"]))
    assert len(set(seen.values())) == 6, seen
    assert seen["historical_descriptive"] == ("empirical", ()) and seen["numerical"] == ("analytical", ("numerical",))


def test_badge_and_legend_accessibility_round4_replacement(browser, live):  # noqa: F811
    """Replaces ``test_badge_and_legend_accessibility_observations`` (round 2; premise: the badge has no aria-label). The figure keeps role=img, aria-label, a text alternative and aria-pressed buttons; the badge now carries an
    aria-label that includes the class. The badge is still not focusable (tabIndex -1): it is read as text, not operated."""
    from tests.test_verify_phase2_wave8_browser import MATH
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
    info = pg.evaluate("""(r) => { const f = document.querySelector(r + ' [data-role=viz-figure]'), b = f.querySelector('[data-role=origin-badge]'), alt = f.querySelector('[data-role=viz-alt]');
      return { badgeTab: b.tabIndex, badgeAria: b.getAttribute('aria-label'), altText: alt ? alt.textContent : null, svgRole: f.querySelector('svg').getAttribute('role'), svgLabel: f.querySelector('svg').getAttribute('aria-label'),
               buttons: [...f.querySelectorAll('button')].map((x) => [x.textContent, x.getAttribute('aria-pressed')]) }; }""", MATH)
    assert info["svgRole"] == "img" and info["svgLabel"] and info["altText"]
    assert info["badgeAria"].startswith("synthetic: synthetic simulation, ") and info["badgeTab"] == -1
    assert [b for b in info["buttons"] if b[0] in ("Chart", "Table")] == [["Chart", "true"], ["Table", "false"]]


def test_density_axis_labels_no_negative_value_round4_replacement(browser, live):  # noqa: F811
    """Replaces ``test_density_y_axis_runs_below_zero_for_a_quantity_that_cannot_be_negative_observation`` (round 1; premise: the axis labels '-0.0238125'). The padded extreme is no longer labelled: no y label is negative."""
    from tests.test_verify_phase2_wave8_browser import MATH
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_density")
    st = pg.evaluate(INK_JS, MATH)
    ys = [t["text"] for t in _num_labels(st, "y")]
    assert ys and not [t for t in ys if t.startswith("-")], [t["text"] for t in st["texts"]]


DENSITY_FLOOR_JS = """(r) => { const el = document.querySelector(r + ' .ec-chart'), ch = window.echarts.getInstanceByDom(el); const ext = ch.getModel().getComponent('yAxis', 0).axis.scale.getExtent(); return ext; }"""


def test_density_axis_extent_still_runs_below_zero_measured(browser, live):  # noqa: F811
    """MEASURED (not a defect claim): the round-3 fix removed the NEGATIVE LABEL, not the padding: whether the axis extent itself still goes below zero is recorded here."""
    from tests.test_verify_phase2_wave8_browser import MATH
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_density")
    lo, hi = pg.evaluate(DENSITY_FLOOR_JS, MATH)
    assert hi > 0 and lo < 0, (lo, hi)                                                                              # measured: [-0.0238125, 0.5000625]: the padding below the floor of a density is still drawn, only its label is gone


# ------------------------------------------------------------------------------------------------------------------------ (2) the origin follows the payload
DECLARE_JS = """(p) => { const el = document.createElement('div'); el.dataset.originClass = 'stale'; const r = window.QL.declareOrigin(el, p); return { ret: r, attr: el.dataset.originClass === undefined ? null : el.dataset.originClass }; }"""
PV = lambda k: {"universe": {"data_provenance": {"kind": k}}}  # noqa: E731

DECLARE = {  # name: (payload, class declared)  -- the rule the fixer states: the class follows the payload's own provenance
    "universe_synthetic": (PV("synthetic"), "synthetic_simulation"), "universe_historical": (PV("historical_observed"), "historical_descriptive"), "universe_delayed": (PV("observed_delayed"), "historical_descriptive"),
    "universe_live": (PV("observed_live"), "live"), "universe_mixed": (PV("mixed"), None), "universe_unknown_kind": (PV("calibrated"), None), "universe_empty_kind": (PV(""), None),
    "top_level_synthetic": ({"data_provenance": {"kind": "synthetic"}}, "synthetic_simulation"), "provenance_kind_historical": ({"provenance": {"kind": "historical_observed"}}, "historical_descriptive"),
    "source_simulated": ({"source": "simulated"}, "synthetic_simulation"), "source_platform": ({"source": "platform"}, "historical_descriptive"), "source_user_file": ({"source": "user_file"}, "user_supplied"),
    "source_text": ({"source": "text"}, "user_supplied"), "source_mixed": ({"source": "mixed"}, None), "source_unknown": ({"source": "zzz"}, None), "source_model": ({"source": "model"}, None),
    "no_provenance_at_all": ({"rows": [1, 2, 3]}, None), "event_source_simulated": ({"event_source": "simulated"}, "synthetic_simulation"), "data_source_platform": ({"data_source": "platform"}, "historical_descriptive"),
    "sources_all_platform": ({"sources": {"a": "platform", "b": "platform"}}, "historical_descriptive"), "sources_all_simulated": ({"sources": {"a": "simulated", "b": "simulated"}}, "synthetic_simulation"),
    "sources_model_only_is_simulated": ({"sources": {"a": "model"}}, "synthetic_simulation"),
    # a part that is unavailable must not make the others 'mixed' ...
    "sources_platform_plus_unavailable": ({"sources": {"a": "platform", "b": "unavailable"}}, "historical_descriptive"),
    "sources_simulated_plus_unavailable": ({"sources": {"a": "simulated", "b": "unavailable", "c": "unavailable"}}, "synthetic_simulation"),
    "sources_only_unavailable": ({"sources": {"a": "unavailable"}}, None),
    # ... and must not HIDE a real mixture
    "sources_platform_simulated_unavailable": ({"sources": {"a": "platform", "b": "simulated", "c": "unavailable"}}, None),
    "sources_platform_model": ({"sources": {"a": "platform", "b": "model"}}, None),
    "sources_platform_simulated": ({"sources": {"a": "platform", "b": "simulated"}}, None),
    "unavailable_parts_but_source_says_mixed": ({"source": "mixed", "sources": {"a": "platform", "b": "unavailable"}}, None),
    "unavailable_part_but_universe_says_mixed": ({"sources": {"a": "platform", "b": "unavailable"}, "universe": {"data_provenance": {"kind": "mixed"}}}, None),
    "source_contradicts_the_only_part": ({"source": "simulated", "sources": {"a": "platform", "b": "unavailable"}}, None),
    "artifacts_all_synthetic": ({"artifacts": [{"data_kind": "synthetic"}, {"data_kind": "synthetic"}]}, "synthetic_simulation"),
    "artifacts_synthetic_and_platform": ({"artifacts": [{"data_kind": "synthetic"}, {"data_kind": "platform"}]}, None),
}
NOT_OBJECTS = {"string": "hello", "null": None, "number": 5, "boolean_true": True}


@pytest.mark.parametrize("name", list(DECLARE))
def test_declare_origin_follows_the_payloads_own_provenance(browser, live, name):  # noqa: F811
    payload, want = DECLARE[name]
    pg = new_page(browser, live)
    r = pg.evaluate(DECLARE_JS, payload)
    assert r["ret"] == want and r["attr"] == want, (name, r)                                      # a payload that declares nothing also clears a stale class


@pytest.mark.parametrize("name", list(NOT_OBJECTS))
def test_declare_origin_of_a_payload_that_is_not_an_object_returns_null(browser, live, name):  # noqa: F811
    assert new_page(browser, live).evaluate(DECLARE_JS, NOT_OBJECTS[name])["ret"] is None


@pytest.mark.parametrize("name", list(NOT_OBJECTS))
@pytest.mark.xfail(strict=True, reason="W8R4-DECLARE-STALE: declareOrigin(el, p) returns null early when p is not an object (null, undefined, a string) WITHOUT clearing el.dataset.originClass: the cards drawn under that element keep the class of the PREVIOUS payload. Only an object payload that declares nothing clears it")
def test_declare_origin_of_a_payload_that_is_not_an_object_clears_a_stale_class(browser, live, name):  # noqa: F811
    assert new_page(browser, live).evaluate(DECLARE_JS, NOT_OBJECTS[name])["attr"] is None


# parts whose source is empty or null: the filter drops a falsy part, so an UNKNOWN part is read like an absent one
FALSY_PARTS = {"part_with_null_source": {"sources": {"a": "simulated", "b": None}}, "part_with_empty_source": {"sources": {"a": "platform", "b": ""}}}


@pytest.mark.parametrize("name", list(FALSY_PARTS))
@pytest.mark.xfail(strict=True, reason="W8R4-FALSY-PART: workspace/app declareOrigin drops a part whose source is null or '' (not only 'unavailable'); a payload with one known part and one part of UNKNOWN origin is declared as the known one's class instead of visibly unlabelled. Only the explicit word 'unavailable' is meant to be ignored")
def test_a_part_of_unknown_origin_is_not_read_as_absent(browser, live, name):  # noqa: F811
    r = new_page(browser, live).evaluate(DECLARE_JS, FALSY_PARTS[name])
    assert r["ret"] is None, r


RUN_JS = """() => { const S = window.QL.S; const base = S.runs[S.runs.length - 1]; return { n: S.runs.length, has: !!(base.result.universe && base.result.universe.data_provenance), kind: base.result.universe && base.result.universe.data_provenance && base.result.universe.data_provenance.kind }; }"""
CLONE_JS = """(mut) => { const S = window.QL.S; const base = S.runs[0]; const copy = JSON.parse(JSON.stringify(base.result));
  if (mut === 'historical') copy.universe.data_provenance = { kind: 'historical_observed', basis: 'x' };
  else if (mut === 'mixed') copy.universe.data_provenance = { kind: 'mixed', basis: 'x' };
  else if (mut === 'missing') { delete copy.universe.data_provenance; delete copy.source; }
  else if (mut === 'unknown') copy.universe.data_provenance = { kind: 'calibrated' };
  const id = S.runs.length + 1; S.runs.push({ id, slot: S.nextSlot++ % window.QL.SLOTS.length, result: copy, at: new Date(), job: null }); S.selected.add(id); return id; }"""
COMPARE_BADGES_JS = """() => [...document.getElementById('view-compare').querySelectorAll('.chartcard')].map((c) => [...c.querySelectorAll('[data-role=origin-badge]')].map((b) => [b.textContent, b.dataset.origin]))"""


@pytest.mark.parametrize("mut,want", [(None, ["synthetic", "synthetic_simulation"]), ("historical", ["unlabelled", "unlabelled"]), ("mixed", ["unlabelled", "unlabelled"]), ("missing", ["unlabelled", "unlabelled"]), ("unknown", ["unlabelled", "unlabelled"])],
                         ids=["all_runs_synthetic", "synthetic_and_historical", "synthetic_and_mixed", "synthetic_and_missing", "synthetic_and_unknown"])
def test_compare_has_one_class_only_when_every_run_agrees(browser, live, mut, want):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "backtest")
    click(pg, "backtest", "Run backtest", 6000)
    assert pg.evaluate(RUN_JS)["kind"] == "synthetic"
    if mut:
        pg.evaluate(CLONE_JS, mut)
    else:
        pg.evaluate(CLONE_JS, "same")                                                              # a second run with the same provenance
    show(pg, "compare", 1500)
    cards = pg.evaluate(COMPARE_BADGES_JS)
    assert cards and all(len(c) == 1 and list(c[0]) == want for c in cards), cards


def test_compare_with_all_runs_historical_says_empirical_control(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "backtest")
    click(pg, "backtest", "Run backtest", 6000)
    pg.evaluate("() => { const r = window.QL.S.runs[0].result; r.universe.data_provenance = { kind: 'historical_observed', basis: 'x' }; }")
    show(pg, "compare", 1500)
    cards = pg.evaluate(COMPARE_BADGES_JS)
    assert cards and all(c == [["empirical", "historical_descriptive"]] for c in cards), cards


@pytest.mark.xfail(strict=True, reason="W8R4-COMPARE-EMPTY: the empty Compare page (no run yet) still draws a chart card whose badge is hard-coded 'empirical' (app.js renderCompare: root.dataset.originClass = 'historical_descriptive' before the empty chart): a card with no data of any kind claims a data class")
def test_the_empty_compare_page_does_not_badge_an_empty_chart_empirical(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "compare", 1500)
    cards = pg.evaluate(COMPARE_BADGES_JS)
    assert cards and all(c and c[0][0] != "empirical" for c in cards), cards


# ---- Rates: made-up example, edit, edit back
RATES_WORDS_JS = """() => [...document.getElementById('view-rates').querySelectorAll('.chartcard')].map((c) => [...c.querySelectorAll('[data-role=origin-badge]')].map((b) => b.textContent + ':' + b.dataset.origin))"""
RATES_AREA = "#view-rates textarea"


def _rates_fit(pg, text=None):
    if text is not None:
        pg.fill(RATES_AREA, text)
        pg.wait_for_timeout(300)
    click(pg, "rates", "Fit the curve", 3500)
    return pg.evaluate(RATES_WORDS_JS)


@pytest.mark.parametrize("variant,want", [("exact", "synthetic_simulation"), ("trailing_newline", "synthetic_simulation"), ("one_digit_changed", "user_supplied"), ("one_line_dropped", "user_supplied"), ("internal_double_space", "user_supplied"),
                                          ("crlf_line_endings", "synthetic_simulation"), ("same_numbers_reformatted", "user_supplied"), ("typed_from_scratch", "user_supplied")])
def test_rates_example_is_synthetic_until_the_text_differs(browser, live, variant, want):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "rates")
    click(pg, "rates", "Use the made-up example", 1500)
    ex = pg.input_value(RATES_AREA)
    first = _rates_fit(pg)
    assert first and all(c == ["synthetic:synthetic_simulation"] for c in first), first          # the unedited example
    lines = ex.split("\n")
    text = {"exact": ex, "trailing_newline": ex + "\n\n", "one_digit_changed": re.sub(r"(\d)(\D*)$", lambda m: str((int(m.group(1)) + 1) % 10) + m.group(2), ex.rstrip(), count=1),
            "one_line_dropped": "\n".join(lines[:-1]) if len(lines) > 3 else ex + "9", "internal_double_space": ex.replace(" ", "  ", 1) if " " in ex else ex.replace("\t", "\t\t", 1),
            "crlf_line_endings": ex.replace("\n", "\r\n"), "same_numbers_reformatted": re.sub(r"(\d+\.\d*?)0+(\D|$)", r"\1\2", ex), "typed_from_scratch": "1 4.5\n2 4.4\n5 4.2\n10 4.0\n30 4.3"}[variant]
    cards = _rates_fit(pg, text)
    assert cards and all(len(c) == 1 and c[0].endswith(":" + want) for c in cards), (variant, repr(text[:60]), cards)


def test_rates_edit_then_restore_the_exact_example_is_synthetic_again_and_the_button_re_arms_it(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "rates")
    click(pg, "rates", "Use the made-up example", 1500)
    ex = pg.input_value(RATES_AREA)
    assert all(c == ["synthetic:synthetic_simulation"] for c in _rates_fit(pg))
    assert all(c == ["user_supplied"] or c[0].endswith("user_supplied") for c in _rates_fit(pg, ex + " 99"))
    assert all(c == ["synthetic:synthetic_simulation"] for c in _rates_fit(pg, ex))
    assert all(c[0].endswith("user_supplied") for c in _rates_fit(pg, "1 4.5\n2 4.4\n5 4.2\n10 4.0\n30 4.3"))
    click(pg, "rates", "Use the made-up example", 1500)
    assert all(c == ["synthetic:synthetic_simulation"] for c in _rates_fit(pg))


# ------------------------------------------------------------------------------------------------------------------------ (4) ticks, probability axis, log-axis message
@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("width,height", [(1400, 1100), (390, 900)])
@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_y_and_x_tick_labels_are_round_for_all_four_figures_in_both_themes_and_widths(browser, live, tab, role, root, builder, width, height, scheme):  # noqa: F811
    pg = new_page(browser, live, scheme, width, height, 1)
    goto_fig(pg, tab, role, root, builder, width)
    st = pg.evaluate(INK_JS, root)
    ys, xs = _num_labels(st, "y"), _num_labels(st, "x")
    assert ys and xs, (builder, [t["text"] for t in st["texts"]])
    assert all(_sig(t["text"]) <= 3 for t in ys), (builder, [t["text"] for t in ys])               # round ticks only
    assert all(_sig(t["text"]) <= 3 for t in xs), (builder, [t["text"] for t in xs])
    if builder == "normal_cdf":
        v = [float(t["text"]) for t in ys]
        assert min(v) >= 0 and max(v) <= 1 and 0.0 in v and 1.0 in v, v
    if builder == "normal_density":
        assert all(float(t["text"]) >= 0 for t in ys), [t["text"] for t in ys]


PROB_JS = """([reply, mut]) => { const spec = reply.spec;
  if (mut === 'above') for (const s of spec.series) { s.y = s.y.map((v) => v * 1.25); if (s.lo) { s.lo = s.lo.map((v) => v * 1.25); s.hi = s.hi.map((v) => v * 1.25); } }
  if (mut === 'below') for (const s of spec.series) { s.y = s.y.map((v) => v - 0.3); if (s.lo) { s.lo = s.lo.map((v) => v - 0.3); s.hi = s.hi.map((v) => v - 0.3); } }
  const host = document.createElement('div'); host.id = 'r4prob'; host.style.width = '900px'; document.body.appendChild(host);
  window.QL.vizDraw(host, { spec, spec_hash: reply.spec_hash });
  const el = host.querySelector('.ec-chart'); if (!el) return { drawn: false, text: host.textContent.slice(0, 200) };
  const ch = window.echarts.getInstanceByDom(el), ext = ch.getModel().getComponent('yAxis', 0).axis.scale.getExtent();
  const all = spec.series.flatMap((s) => [...s.y, ...(s.lo || []), ...(s.hi || [])]);
  return { drawn: true, ext, dmin: Math.min(...all), dmax: Math.max(...all), unit: spec.axes.y.unit, labels: [...el.querySelectorAll('svg text')].map((t) => t.textContent) }; }"""


def _prob(browser, live, mut):  # noqa: F811
    from tests.test_verify_phase2_wave8_browser import api_spec
    return new_page(browser, live).evaluate(PROB_JS, [api_spec(live, "normal_cdf", {}), mut])


def test_a_probability_axis_is_clamped_to_zero_one_for_real_data_control(browser, live):  # noqa: F811
    r = _prob(browser, live, None)
    assert r["drawn"] and r["unit"] == "probability" and r["ext"][0] == 0 and r["ext"][1] == 1 and 0 <= r["dmin"] and r["dmax"] <= 1, r


@pytest.mark.parametrize("mut", ["above", "below"])
@pytest.mark.xfail(strict=True, reason="W8R4-PROB-CLAMP: a figure whose y unit is 'probability' is drawn with the axis fixed to [0, 1] whatever the data: numbers outside [0, 1] (a tampered or wrong spec) are cut off at the frame without any message (the Table shows them): the clamp should not hide data")
def test_a_probability_axis_does_not_clip_data_outside_zero_one(browser, live, mut):  # noqa: F811
    r = _prob(browser, live, mut)
    assert not r["drawn"] or (r["ext"][0] <= r["dmin"] and r["ext"][1] >= r["dmax"]), r


LOGNOTE_JS = """(a) => { const [series, bands, twice] = a; const host = document.createElement('div'); host.style.width = '600px'; document.body.appendChild(host);
  const o = { xs: series[0].map((_, i) => i), series: series.map((v, k) => ({ name: 's' + k, color: '#2a6fdb', values: v })), log: true, height: 200, label: 'p' }; if (bands) o.bands = bands.map((b) => ({ lo: b[0], hi: b[1], color: '#2a6fdb', opacity: 0.1, name: 'b' }));
  window.QL.C.line(host, o); if (twice) window.QL.C.line(host, o);
  const notes = [...host.querySelectorAll('[data-role=log-refused]')]; return { n: notes.length, text: notes[0] ? notes[0].textContent : null, drawn: !!host.querySelector('.ec-chart, svg') }; }"""


@pytest.mark.parametrize("series,bands,want", [([[1, 2, 3]], None, 0), ([[1, 0, 3]], None, 1), ([[1, -2, 3]], None, 1), ([[0, 0, 0]], None, 1), ([[1, 2, 3]], [[[0.5, 1, 2], [2, 3, 4]]], 0), ([[1, 2, 3]], [[[-1, 1, 2], [2, 3, 4]]], 1),
                                               ([[1, None, 3]], None, 0), ([[1, 2, 3], [2, 0, 1]], None, 1), ([[1e-300, 1, 2]], None, 0), ([[5, 6, 7], [5, 6, -7]], None, 1)],
                         ids=["positive", "zero", "negative", "all_zero", "band_positive", "band_nonpositive", "null_gap", "second_series_zero", "tiny_positive", "second_series_negative"])
def test_the_log_axis_says_so_exactly_when_a_plotted_value_is_not_positive(browser, live, series, bands, want):  # noqa: F811
    r = new_page(browser, live).evaluate(LOGNOTE_JS, [series, bands, False])
    assert r["n"] == want, r
    if want:
        assert "zero or negative" in r["text"] and "linear" in r["text"] and "left out" in r["text"], r


def test_the_log_axis_message_is_not_duplicated_when_the_same_host_is_redrawn(browser, live):  # noqa: F811
    r = new_page(browser, live).evaluate(LOGNOTE_JS, [[[1, 0, 3]], None, True])
    assert r["n"] == 1, r


def test_the_log_axis_message_disappears_when_the_scale_is_linear_control(browser, live):  # noqa: F811
    r = new_page(browser, live).evaluate("""() => { const host = document.createElement('div'); host.style.width = '600px'; document.body.appendChild(host);
      window.QL.C.line(host, { xs: [0, 1, 2], series: [{ name: 'a', color: '#2a6fdb', values: [1, 0, 3] }], log: false, height: 200, label: 'p' }); return host.querySelectorAll('[data-role=log-refused]').length; }""")
    assert r == 0


# ------------------------------------------------------------------------------------------------------------------------ (5) the card CSV and formulas
CSV_CARD_JS = """(cells) => { document.querySelectorAll('#r4csv').forEach((e) => e.remove()); const h = document.createElement('div'); h.id = 'r4csv'; document.body.appendChild(h);
  window.QL.chartCard(h, 'Probe', null, { origin: 'analytical', draw: (b) => { window.QL.C.line(b, { xs: [1, 2, 3], series: [{ name: 'a', color: '#2a6fdb', values: [1, 2, 3] }], height: 120, label: 'p' }); },
    table: (b) => { window.QL.simpleTable(b, [{ label: 'v', get: (i) => cells[i] }], cells.map((_, i) => i)); } }); }"""


def _csv_cells(pg, cells):
    pg.evaluate(CSV_CARD_JS, cells)
    text = _save(pg, "#r4csv", "Save numbers").decode()
    body = [x for x in text.split("\n") if not x.startswith("#")]
    rows = list(csv.reader(io.StringIO("\n".join(body))))
    return [r[0] for r in rows[1:]]


FORMULA = ["=1+1", "+1+1", "-1+1", "@SUM(A1)", "=cmd|' /C calc'!A0", "-2+3+cmd|' /C calc'!A0", "=-1", "\t=1+1", "\r=1+1", "=HYPERLINK(\"http://e\",\"x\")", "@A1", "+cmd", "-cmd", "--1", "-1-1", "+-1", "-(1)"]
PLAIN_NUMBERS = ["-1", "-1.5", "-.5", "-1e-3", "-1E5", "+5", "-0", "1", "0.25", "-12.5%"]
SAFE_TEXT = [" =1+1", "a=1", "a\n=1+1", "'=1+1", "\uff1d1+1", "\u22121", "x-1", "1-1", "(1)", ""]


def test_a_formula_cell_is_prefixed_so_a_spreadsheet_reads_it_as_text(browser, live):  # noqa: F811
    out = _csv_cells(new_page(browser, live), FORMULA)
    assert out == ["'" + c for c in FORMULA], list(zip(FORMULA, out))


def test_plain_numbers_keep_their_sign_and_are_not_prefixed(browser, live):  # noqa: F811
    out = _csv_cells(new_page(browser, live), PLAIN_NUMBERS)
    assert out == PLAIN_NUMBERS, list(zip(PLAIN_NUMBERS, out))


def test_text_that_cannot_start_a_formula_is_left_alone(browser, live):  # noqa: F811
    cells = [c for c in SAFE_TEXT if c]
    out = _csv_cells(new_page(browser, live), cells)
    assert out == cells, list(zip(cells, out))


@pytest.mark.parametrize("cls", list(ORIGINS))
def test_a_saved_svg_png_and_csv_name_the_exact_class_not_only_the_word_for_all_eight_classes(browser, live, cls):  # noqa: F811
    """The visible chip is not in a saved picture, so the file must carry the class itself (metadata, text chunk, CSV header); the word alone cannot tell numerical from analytical or live from historical."""
    pg = new_page(browser, live)
    res = draw(pg, {**HIST, "origin": ORIGINS[cls]})
    assert not res["err"]
    pg.evaluate("() => { document.querySelector('#bb2 .chartcard').id = 'r4save'; }")
    root = ET.fromstring(_save(pg, "#r4save", "Save as SVG").decode())
    meta = json.loads(root.find("{http://www.w3.org/2000/svg}metadata").text)
    assert (meta["origin_class"], meta["origin_badge"], meta["origin_declared"]) == (cls, WORD3[cls], "true"), meta
    png = _png_text(_save(pg, "#r4save", "Save as PNG"))
    assert png.get("viz-origin_class") == cls and png.get("viz-origin_badge") == WORD3[cls], png
    head = [x for x in _save(pg, "#r4save", "Save numbers").decode().splitlines() if x.startswith("#")]
    assert f"# origin_class: {cls}" in head and f"# origin_badge: {WORD3[cls]}" in head, head


@pytest.mark.parametrize("origin", ["constructor", "__proto__", "toString", "hasOwnProperty", "valueOf", "Object", " analytical", "analytical ", "analytical\u200b", "ANALYTICAL"])
def test_a_class_named_like_an_object_property_or_nearly_like_a_class_is_an_error_banner_not_a_badge(browser, live, origin):  # noqa: F811
    from tests.test_verify_phase2_wave8r3_browser import card
    r = card(new_page(browser, live), origin)
    assert r["banner"] and not r["drawn"] and r["badge"] is None, (origin, r)


# ------------------------------------------------------------------------------------------------------------------------ (6) P31.1.02: the census on every page this fixture can drive
DRIVEN = [("backtest", ["Run backtest"]), ("builder", ["Check on my tickers"]), ("signals", ["Run"]), ("options", ["Model data allowed", "Smile and skew", "Surface and term", "Implied distribution"]), ("universe", ["Run the universe study", "Run"]),
          ("modelcompare", ["Run the comparison"]), ("evidence", ["Run the feature study"]), ("alphalab", ["Run the factor study (stages 1 to 3)", "Run"]), ("futures", ["Model data allowed", "Curve", "Roll", "Carry and basis"]),
          ("crypto", ["Model data allowed", "Market Overview", "Liquidity & Arbitrage", "Strategy Laboratory"]), ("rates", ["Use the made-up example", "Fit the curve"]), ("exec", ["Run the algorithms"]), ("cash", ["Run it with these settings"]),
          ("regime", ["Estimate regimes", "Run"])]


@pytest.mark.parametrize("tab,labels", DRIVEN, ids=[d[0] for d in DRIVEN])
def test_every_card_on_every_driven_page_has_exactly_one_badge_with_one_of_the_three_words_and_no_chart_is_outside_a_card(browser, live, tab, labels):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, tab)
    seen = 0
    for lab in labels:
        click(pg, tab, lab, 6000 if tab in ("backtest", "builder") else 2500)
        for _ in range(24 if tab in ("alphalab", "universe", "regime") else 0):                  # a job page: poll up to two minutes for the first card
            if pg.evaluate(CENSUS_JS, tab)["cards"]:
                break
            pg.wait_for_timeout(5000)
        c = pg.evaluate(CENSUS_JS, tab)
        assert c["outside"] == 0, (tab, lab, c)
        assert all(len(b) == 1 and b[0] in THREE for b in c["perCard"]), (tab, lab, c)
        seen += c["cards"]
    assert seen >= 1, (tab, "no card was drawn: the page cannot be demonstrated with this fixture")


@pytest.mark.xfail(strict=True, reason="W8R4-P31.1.02-CRYPTO-DERIVATIVES: on the Crypto page (Model data allowed -> Derivatives Intelligence) two cards show the visible word 'unlabelled', not one of analytical, synthetic or empirical: the payload mixes platform and simulated parts and a mixture declares nothing. The literal criterion ('the badge text is the exact word analytical, synthetic or empirical' on every card of every workspace page) is not met on a page the fixture can drive")
def test_the_crypto_derivatives_page_shows_one_of_the_three_words_on_every_card(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "crypto")
    click(pg, "crypto", "Model data allowed", 2500)
    click(pg, "crypto", "Derivatives Intelligence", 3500)
    c = pg.evaluate(CENSUS_JS, "crypto")
    assert c["cards"] >= 1 and all(len(b) == 1 and b[0] in THREE for b in c["perCard"]), c


def test_cards_drawn_at_rest_are_on_five_pages_only_measured(browser, live):  # noqa: F811
    """MEASURED: of the 32 workspace pages only five draw a chart card before any action; the other 27 are not demonstrated by an at-rest census (the at-rest test of round 3 passes on them because it finds nothing to badge)."""
    pg = new_page(browser, live)
    tabs = pg.evaluate("[...document.querySelectorAll('[id^=tab-]')].map(e => e.id.slice(4))")
    assert len(tabs) == 32
    at_rest = {}
    for t in tabs:
        show(pg, t, 900)
        c = pg.evaluate(CENSUS_JS, t)
        assert c["outside"] == 0 and all(len(b) == 1 and b[0] in THREE | {"unlabelled"} for b in c["perCard"]), (t, c)
        if c["cards"]:
            at_rest[t] = [b[0] for b in c["perCard"]]
    assert at_rest == {"compare": ["empirical"], "options": ["synthetic", "synthetic"], "modelcompare": ["synthetic"], "evidence": ["synthetic"], "crypto": ["empirical"]}, at_rest


def test_the_signals_paper_portfolio_chart_cannot_be_drawn_with_this_fixture_measured(browser, live):  # noqa: F811
    """MEASURED: the Signals 'Paper value' chart (signals.js, the one site the documentation says still shows 'unlabelled') is drawn only when a followed signal has more than two days of paper history; a fresh fixture has none, so the
    claim 'unlabelled' cannot be demonstrated either way. Nothing about that card is verified."""
    pg = new_page(browser, live)
    show(pg, "signals", 1500)
    click(pg, "signals", "Read the signals now", 4000)
    titles = pg.evaluate("[...document.getElementById('view-signals').querySelectorAll('.chartcard h3, .chartcard .title')].map((e) => e.textContent)")
    assert "Paper value" not in titles, titles


def test_formatted_negative_numbers_with_an_ascii_minus_and_a_unit_or_separator_are_prefixed_measured(browser, live):  # noqa: F811
    """MEASURED side effect of the formula fix (not pinned as a defect: these are not 'plain numbers' and the platform's money formatter writes U+2212, which is not a trigger): the text the platform's own formatters write for
    negative numbers is left alone when it is a plain number, a percent, or starts with U+2212, and gets an apostrophe when it starts with an ASCII '-' or '+' and carries a unit or a thousands separator."""
    pg = new_page(browser, live)
    fm = pg.evaluate("""() => { const Q = window.QL; return { grouped: Q.grouped(-1234.5), bps: Q.bps(-1234.5), smoney: Q.smoney(1234.5), money: Q.money(-1234.5), pct: Q.pct(-0.05), num: Q.num(-1234.5, 2), plain: Q.plain(-1234.5) }; }""")
    names = list(fm)
    out = dict(zip(names, _csv_cells(pg, [fm[k] for k in names])))
    assert out["money"] == fm["money"] and out["pct"] == fm["pct"] and out["num"] == fm["num"] and out["plain"] == fm["plain"], (fm, out)
    assert [out[k] for k in ("grouped", "bps", "smoney")] == ["'" + fm[k] for k in ("grouped", "bps", "smoney")], (fm, out)
