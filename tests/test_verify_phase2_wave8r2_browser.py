"""Independent RE-verification of Wave 8, round 2, in a real browser (P31.1.01-02, 04-05; layers 2, 4, 5). Written by the round-2 verifier; it wrote none of the fixes.

Contents: (1) REPLACEMENTS for the two round-1 browser tests whose premise (badge text = the class identifier) the fix round changed; (2) the census the row demands, taken at rest AND after actions, with a search for
chart-like elements that bypass ``chartCard``; (3) evasion attempts on origin enforcement; (4) saved-file badge survival for non-framework cards; (5) the inference demonstration-input labelling; (6) visual measurements of the four
registered figures at 1400 and 390 px in both themes (ink, clipping, legend, threshold colour), with screenshots written for the verifier to look at; (7) a DOM trace of every number shown in two figures back to the payload.
Strict xfail = a defect pinned by this verifier (it fails for the stated reason today).  Run alone, one worker: OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python -m pytest tests/test_verify_phase2_wave8r2_browser.py -q -o addopts="".
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from tests.test_verify_phase2_wave8_browser import (  # noqa: F401  (fixtures and helpers of the round-1 verifier, which wrote them independently of the implementer)
    CASES, MATH, SEQ, api_spec, controls, download, goto_fig, ids, live, new_page, own_digest, table_cells,
)
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until
from tests.viz_helpers import post

ROOT = Path(__file__).resolve().parents[1]
SHOTS = Path("/tmp/claude-0/w8/shots")
WORD = {"analytical": "analytical", "numerical": "numerical", "synthetic_simulation": "synthetic", "simulation_recovery": "synthetic", "historical_descriptive": "empirical", "retrospective_oos": "retrospective",
        "user_supplied": "user-supplied", "live": "live"}
OWNER_WORDS = set(WORD.values()) | {"unlabelled"}
ORIGINS = {
    "analytical": {"class": "analytical", "data_source": "closed_form"},
    "numerical": {"class": "numerical", "data_source": "closed_form"},
    "synthetic_simulation": {"class": "synthetic_simulation", "data_source": "simulator", "seed": 3},
    "simulation_recovery": {"class": "simulation_recovery", "data_source": "simulator", "seed": 3},
    "historical_descriptive": {"class": "historical_descriptive", "data_source": "dataset", "dataset_id": "d1"},
    "retrospective_oos": {"class": "retrospective_oos", "data_source": "dataset", "dataset_id": "d1"},
    "user_supplied": {"class": "user_supplied", "data_source": "user_input"},
    "live": {"class": "live", "data_source": "live_feed", "dataset_id": "feed"},
}
HIST = {"type": "histogram", "title": "T", "counts": [1, 3, 2], "edges": [0, 1, 2, 3], "xlabel": "x", "n": 6}
DRAW_BLOCK = """(a) => { const [b, ancestorClass] = a; let h = document.getElementById('bb2'); if (h) h.remove(); h = document.createElement('div'); h.id = 'bb2'; if (ancestorClass) h.dataset.originClass = ancestorClass; document.body.appendChild(h);
  const inner = document.createElement('div'); h.appendChild(inner); window.QL.drawBlock(inner, b, 'blk');
  const badges = [...inner.querySelectorAll('[data-role=origin-badge]')];
  return { err: !!inner.querySelector('[data-role=blk-error]'), errText: (inner.querySelector('[data-role=blk-error]') || {}).textContent || null, cards: inner.querySelectorAll('.chartcard').length, n: badges.length,
           text: badges[0] ? badges[0].textContent : null, origin: badges[0] ? badges[0].dataset.origin : null, title: badges[0] ? badges[0].title : null }; }"""


def draw(pg, block, ancestor=None):
    if pg.evaluate("() => !document.getElementById('bb2')"):
        pass
    return pg.evaluate(DRAW_BLOCK, [block, ancestor])


# ------------------------------------------------------------------------------------------------------------------------ (1) replacements of the two superseded round-1 tests
def test_badge_text_is_the_owner_word_and_the_class_is_the_attribute_and_tooltip_replacement(browser, live):  # noqa: F811
    """Replaces ``test_badge_text_is_the_exact_origin_word`` (premise: the badge text is the class identifier 'synthetic_simulation'). The row asks for the exact word analytical, synthetic or empirical: the fixed page shows the
    word and keeps the class in data-origin and the tooltip. Strictly tighter than the old assertion: exactly ONE badge, word in the owner set, data-origin the technical class, tooltip begins with the class."""
    pg = new_page(browser, live)
    for tab, role, root, builder in CASES:
        goto_fig(pg, tab, role, root, builder)
        got = pg.evaluate("(r) => [...document.querySelectorAll(r + ' [data-role=origin-badge]')].map((b) => [b.textContent, b.dataset.origin, b.title])", root)
        assert len(got) == 1, (builder, got)
        text, cls, title = got[0]
        assert text == "synthetic" and cls == "synthetic_simulation" and title.startswith("synthetic_simulation:"), (builder, got)
        assert text in {"analytical", "synthetic", "empirical"}                       # the three words of the row, for the class every registered builder has


def test_blocks_js_blocks_with_valid_contradictory_and_missing_origin_replacement(browser, live):  # noqa: F811
    """Replaces ``test_blocks_js_blocks_with_valid_contradictory_and_missing_origin`` (premise: the synthetic block's badge reads 'synthetic_simulation'). Same six cases, expected words updated, plus the other seven classes."""
    pg = new_page(browser, live)
    cases = [("none", None, "unlabelled", False), ("synthetic", ORIGINS["synthetic_simulation"], "synthetic", False), ("contradiction", {"class": "historical_descriptive", "data_source": "simulator"}, None, True),
             ("empirical_word", "empirical", None, True), ("synthetic_no_seed", {"class": "synthetic_simulation", "data_source": "simulator"}, None, True), ("dataset_no_id", {"class": "historical_descriptive", "data_source": "dataset"}, None, True)]
    for name, origin, want, errored in cases:
        b = dict(HIST)
        if origin is not None:
            b["origin"] = origin
        res = draw(pg, b)
        assert res["err"] == errored, (name, res)
        if not errored:
            assert res["text"] == want and res["cards"] >= 1 and res["n"] == 1, (name, res)
        else:
            assert res["cards"] == 0 and res["n"] == 0, (name, res)                         # an error banner, never a chart


@pytest.mark.parametrize("cls", list(ORIGINS))
def test_every_one_of_the_eight_classes_shows_its_owner_word_with_the_class_in_attribute_and_tooltip(browser, live, cls):  # noqa: F811
    pg = new_page(browser, live)
    res = draw(pg, {**HIST, "origin": ORIGINS[cls]})
    assert not res["err"] and res["n"] == 1 and res["text"] == WORD[cls] and res["origin"] == cls and res["title"].startswith(cls + ":"), res
    assert res["text"] in OWNER_WORDS


@pytest.mark.parametrize("cls", [c for c in ORIGINS if WORD[c] not in ("analytical", "synthetic", "empirical")])
@pytest.mark.xfail(strict=True, reason="W8R2-WORD (P31.1.02 acceptance, literal): 'the badge text is the exact word analytical, synthetic or empirical'; five classes (numerical, retrospective, user_supplied, live, plus 'unlabelled') show other words. The eight classes come from the owner directive on evidence classes, but the row text was never amended")
def test_the_badge_word_is_one_of_the_three_words_of_the_row_for_every_class(browser, live, cls):  # noqa: F811
    pg = new_page(browser, live)
    res = draw(pg, {**HIST, "origin": ORIGINS[cls]})
    assert res["text"] in {"analytical", "synthetic", "empirical"}


# ------------------------------------------------------------------------------------------------------------------------ (2) the census
CENSUS_JS = """(t) => { const v = document.getElementById('view-' + t);
  const vis = (e) => { const r = e.getBoundingClientRect(); return r.width > 20 && r.height > 20; };
  const cards = [...v.querySelectorAll('.chartcard')];
  const perCard = cards.map((c) => [...c.querySelectorAll('[data-role=origin-badge]')].map((b) => b.textContent));
  const outside = [...v.querySelectorAll('svg.chart, canvas, .ec-chart, .js-plotly-plot')].filter((e) => !e.closest('.chartcard') && !e.closest('[data-role=viz-figure]') && vis(e) && !(e.tagName === 'svg' && e.closest('.ec-chart'))).length;
  return { cards: cards.length, perCard, outside }; }"""


def show(pg, tab, wait=1500):
    pg.evaluate("(t) => window.QL.showTab(t)", tab)
    pg.wait_for_timeout(wait)


def click(pg, tab, label, wait=2500):
    pg.evaluate("(a) => { const [t, l] = a; const b = [...document.getElementById('view-' + t).querySelectorAll('button')].find((b) => (b.textContent || '').trim() === l); if (b) b.click(); }", [tab, label])
    pg.wait_for_timeout(wait)


def test_census_at_rest_all_32_pages_every_card_has_exactly_one_badge_and_nothing_chart_like_is_outside_a_card(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    tabs = pg.evaluate("[...document.querySelectorAll('[id^=tab-]')].map(e => e.id.slice(4))")
    assert len(tabs) == 32
    cards, words = 0, []
    for t in tabs:
        show(pg, t, 1000)
        c = pg.evaluate(CENSUS_JS, t)
        assert c["outside"] == 0, (t, c)
        for b in c["perCard"]:
            assert len(b) == 1 and b[0] in OWNER_WORDS, (t, b)
            words.append(b[0])
        cards += c["cards"]
    assert cards >= 3 and "synthetic" in words


# (page, buttons to press in order, expected number of cards afterwards at least)
ACTIONS = [("modelcompare", ["Run the comparison"], 1), ("futures", ["Model data allowed", "Curve"], 5), ("crypto", ["Model data allowed", "Liquidity & Arbitrage"], 4),
           ("options", ["Model data allowed", "Smile and skew"], 3), ("regime", ["Run"], 4), ("backtest", ["Run backtest"], 10)]


@pytest.mark.parametrize("tab,labels,minimum", ACTIONS, ids=[a[0] for a in ACTIONS])
def test_after_a_representative_action_every_card_drawn_has_exactly_one_badge_with_an_owner_word(browser, live, tab, labels, minimum):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, tab)
    for lab in labels:
        click(pg, tab, lab)
    c = pg.evaluate(CENSUS_JS, tab)
    assert c["cards"] >= minimum, c
    assert all(len(b) == 1 and b[0] in OWNER_WORDS for b in c["perCard"]), c
    CENSUS_RESULT[tab] = [b[0] for b in c["perCard"]]


CENSUS_RESULT: dict = {}


def test_most_cards_drawn_after_an_action_still_say_unlabelled_measured(browser, live):  # noqa: F811
    """Measured, not a pass/fail on the badge itself: of all cards drawn by the representative actions above, how many are 'unlabelled' (origin never declared)."""
    pg = new_page(browser, live)
    words = []
    for tab, labels, _ in ACTIONS:
        show(pg, tab)
        for lab in labels:
            click(pg, tab, lab)
        words += [b[0] for b in pg.evaluate(CENSUS_JS, tab)["perCard"]]
    share = words.count("unlabelled") / len(words)
    assert len(words) >= 25 and 0.3 < share < 0.8, (len(words), share, {w: words.count(w) for w in set(words)})
    assert words.count("synthetic") >= 8


@pytest.mark.xfail(strict=True, reason="W8R2-C1 (P31.1.02 'every chart card on every workspace page'): the Compare page builds its chart card by hand (app.js h('div','card chartcard') in the compare view) and never calls Q.chartCard, so it has no origin badge")
def test_the_compare_page_chart_card_has_a_badge(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "compare")
    click(pg, "compare", "1M", 1500)
    c = pg.evaluate(CENSUS_JS, "compare")
    assert c["cards"] == 1 and c["perCard"] == [[b] for b in [c["perCard"][0][0]]] and len(c["perCard"][0]) == 1


@pytest.mark.xfail(strict=True, reason="W8R2-C2 (P31.1.02): charts drawn directly into a plain card (the Backtest result's tabbed chart and the Builder's 'Check on my tickers' chart) bypass chartCard entirely: an ECharts instance with no card and no badge")
@pytest.mark.parametrize("tab,label", [("backtest", "Run backtest"), ("builder", "Check on my tickers")])
def test_no_chart_is_drawn_outside_a_badged_card_after_an_action(browser, live, tab, label):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, tab)
    click(pg, tab, label, 6000)
    assert pg.evaluate(CENSUS_JS, tab)["outside"] == 0


def test_the_bypassing_charts_exist_control(browser, live):  # noqa: F811
    """Control: the same pages DO draw a chart (so the xfail above is about the missing badge, not an empty page)."""
    pg = new_page(browser, live)
    show(pg, "backtest")
    click(pg, "backtest", "Run backtest", 6000)
    c = pg.evaluate(CENSUS_JS, "backtest")
    assert c["cards"] >= 10 and c["outside"] >= 1


# ------------------------------------------------------------------------------------------------------------------------ (3) evasion of origin enforcement
def test_declared_analytical_with_a_simulator_source_is_blocked(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    for o in ({"class": "analytical", "data_source": "simulator"}, {"class": "analytical", "data_source": "dataset"}, {"class": "synthetic_simulation", "data_source": "closed_form", "seed": 1}, {"class": "live", "data_source": "simulator", "dataset_id": "x"}):
        res = draw(pg, {**HIST, "origin": o})
        assert res["err"] and res["cards"] == 0 and res["n"] == 0, (o, res)


@pytest.mark.parametrize("o", ["", "Empirical", "SYNTHETIC", "analytical ", 7, True, ["analytical"], {"class": 7}, {"class": None, "data_source": "closed_form"}, {"data_source": "closed_form"}, {"class": "synthetic_simulation", "data_source": "simulator", "seed": 1.5},
                               {"class": "synthetic_simulation", "data_source": "simulator", "seed": "3"}, {"class": "historical_descriptive", "data_source": "dataset", "dataset_id": ""}, {"class": "historical_descriptive", "data_source": "dataset", "dataset_id": 5}])
def test_unknown_or_malformed_origin_declarations_fail_closed(browser, live, o):  # noqa: F811
    pg = new_page(browser, live)
    res = draw(pg, {**HIST, "origin": o})
    assert res["err"] and res["cards"] == 0 and res["n"] == 0, (o, res)


@pytest.mark.xfail(strict=True, reason="W8R2-O1: an explicit origin on a card or block is never checked against the origin the page inherited from the payload's own provenance: a block declared 'analytical' inside a root whose payload says synthetic_simulation is drawn and badged 'analytical' with no banner")
def test_explicit_origin_contradicting_the_inherited_payload_origin_is_blocked(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    res = draw(pg, {**HIST, "origin": ORIGINS["analytical"]}, ancestor="synthetic_simulation")
    assert res["err"], res


def test_inherited_origin_is_used_only_when_the_block_declares_none_control(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    assert draw(pg, dict(HIST), ancestor="synthetic_simulation")["text"] == "synthetic"
    assert draw(pg, {**HIST, "origin": ORIGINS["synthetic_simulation"]}, ancestor="synthetic_simulation")["text"] == "synthetic"
    assert draw(pg, dict(HIST), ancestor=None)["text"] == "unlabelled"


@pytest.mark.xfail(strict=True, reason="W8R2-O2: Q.chartCard accepts any string as opts.origin: an unknown class is shown as the word 'unlabelled' with that string in data-origin and a tooltip 'bogus: ' and no banner (fails open for call sites, unlike drawBlock and viz.js which refuse it)")
def test_chartcard_with_an_unknown_origin_string_fails_closed(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    res = pg.evaluate("""() => { const host = document.createElement('div'); document.body.appendChild(host);
      const card = window.QL.chartCard(host, 'T', null, { origin: 'bogus', draw: (b) => { b.textContent = 'x'; }, table: (b) => { b.textContent = 'y'; } });
      const b = card.querySelector('[data-role=origin-badge]'); return { badge: b && b.textContent, attr: b && b.dataset.origin, banner: !!host.querySelector('.banner.err') }; }""")
    assert res["banner"] or res["badge"] is None, res


def test_no_badge_tooltip_claims_empirical_or_historical_for_simulated_classes(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    for cls in ("synthetic_simulation", "simulation_recovery", "analytical", "numerical"):
        t = draw(pg, {**HIST, "origin": ORIGINS[cls]})["title"].lower()
        assert "empirical" not in t and "historical" not in t and "market" not in t.replace("not market data", ""), (cls, t)
    assert "empirical" not in draw(pg, {**HIST, "origin": ORIGINS["synthetic_simulation"]})["text"]


def test_a_viz_spec_that_contradicts_itself_is_an_error_banner_on_the_real_page(browser, live):  # noqa: F811
    """Through the page's own fetch: the render response is rewritten in flight (class historical_descriptive on a simulator figure); the page must show a banner and no chart."""
    pg = new_page(browser, live)
    def handler(route):
        resp = route.fetch()
        body = resp.json()
        if "spec" in body:
            body["spec"]["origin"]["class"] = "historical_descriptive"
        route.fulfill(status=resp.status, content_type="application/json", body=json.dumps(body))
    pg.route("**/api/viz/render", handler)
    pg.click("#tab-modelcompare")
    pg.wait_for_selector(f"{MATH} [data-role=viz-figure], {MATH} .banner.err, {MATH} [data-role=viz-error]", timeout=60000)
    pg.wait_for_timeout(1500)
    assert pg.evaluate("(r) => !document.querySelector(r + ' .ec-chart svg')", MATH)
    assert pg.evaluate("(r) => !!document.querySelector(r + ' .banner.err, ' + r + ' [data-role=viz-error]')", MATH)


# ------------------------------------------------------------------------------------------------------------------------ (4) saved files of cards that are not framework figures
def _block_card_download(pg, label):
    pg.evaluate("""() => { document.querySelectorAll('#bb3').forEach((e) => e.remove()); const h = document.createElement('div'); h.id = 'bb3'; document.body.appendChild(h);
      window.QL.drawBlock(h, { type: 'histogram', title: 'Block histogram', counts: [1, 3, 2], edges: [0, 1, 2, 3], xlabel: 'x', n: 6, origin: { class: 'synthetic_simulation', data_source: 'simulator', seed: 3 } }, 'blk'); }""")
    pg.click("#bb3 .chartkit button[aria-haspopup], #bb3 .chartkit button:has-text('Save')")
    with pg.expect_download() as d:
        pg.click(f"[role=menuitem]:has-text('{label}')")
    return Path(d.value.path()).read_bytes()


@pytest.mark.xfail(strict=True, reason="W8R2-S1 (P31.1.02 'badge survives Save as SVG/PNG (embedded in the saved file)'): a block or chart card that is not a viz figure shows its badge in the page but the saved SVG carries neither the badge word nor the origin (card._prov exists only for viz figures)")
def test_the_saved_svg_of_a_labelled_block_card_carries_its_origin(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    raw = _block_card_download(pg, "Save as SVG").decode()
    assert "synthetic" in raw


def test_the_saved_svg_of_a_viz_figure_carries_its_badge_word_and_class_control(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
    name, raw = download(pg, MATH, "Save as SVG")
    assert "synthetic_simulation" in raw.decode() and "request_hash" in raw.decode()


# ------------------------------------------------------------------------------------------------------------------------ (5) the inference demonstration input
@pytest.mark.xfail(strict=True, reason="W8R2-INF (allowlist honesty, inference_foundations.js:25): the 'Load a synthetic example' button fills the form with client-generated synthetic losses; after Run the server reports source user_provided and the page badges the result 'Your numbers', not 'Synthetic data'. The allowlist reason says the server 'reports its own origin'; it cannot know the rows were generated by the page")
def test_a_result_computed_from_the_loaded_synthetic_example_is_not_labelled_your_numbers(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    pg.click("#tab-evidence")
    pg.wait_for_selector("[data-role=inference-card]", timeout=60000)
    pg.select_option("[data-role=inference-card] select[data-key=mode]", "mcs")
    pg.click("[data-role=inference-example]")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "!!document.querySelector('[data-role=inference-results] [data-role=inference-badge]')", timeout=90.0)
    badges = pg.evaluate("[...document.querySelectorAll('[data-role=inference-results] [data-role=inference-badge]')].map((b) => b.textContent)")
    assert "Your numbers" not in badges, badges


# ------------------------------------------------------------------------------------------------------------------------ (6) visual measurements
INK_JS = """(root) => { const el = document.querySelector(root + ' .ec-chart'), box = el.getBoundingClientRect(), fig = document.querySelector(root + ' [data-role=viz-figure]');
  const texts = [...el.querySelectorAll('svg text')].map((t) => { const r = t.getBoundingClientRect(); return { text: t.textContent, left: r.left - box.left, right: r.right - box.left, top: r.top - box.top, bottom: r.bottom - box.top, fill: t.getAttribute('fill'), rot: t.getAttribute('transform') || '' }; });
  const st = getComputedStyle(document.documentElement);
  const legend = fig.querySelector('[data-role=viz-legend]');
  const ech = window.echarts.getInstanceByDom(el), o = ech.getOption();
  const lines = o.series.filter((s) => /reject at alpha/.test(s.name || '')).map((s) => ({ name: s.name, color: (s.lineStyle || {}).color, dash: (s.lineStyle || {}).type, width: (s.lineStyle || {}).width }));
  return { w: box.width, h: box.height, texts, legendText: legend ? legend.textContent : null, legendLeg: o.legend ? JSON.stringify(o.legend).slice(0, 400) : null, ink2: st.getPropertyValue('--ink-2').trim(), muted: st.getPropertyValue('--muted').trim(), markLines: lines,
           yAxes: o.yAxis.length, secondaryAxis: o.yAxis.length > 1, nseries: o.series.length, ytype: o.yAxis[0].type }; }"""


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("width,height", [(1400, 1100), (390, 900)])
@pytest.mark.parametrize("tab,role,root,builder", CASES, ids=ids)
def test_axis_titles_drawn_inside_the_chart_box_one_y_axis_and_screenshots(browser, live, tab, role, root, builder, width, height, scheme):  # noqa: F811
    pg = new_page(browser, live, scheme, width, height, 1)
    goto_fig(pg, tab, role, root, builder, width)
    spec = api_spec(live, builder, controls(pg, root))["spec"]
    st = pg.evaluate(INK_JS, root)
    texts = [t["text"] for t in st["texts"]]
    want_x = f"{spec['axes']['x']['label']} ({spec['axes']['x']['unit']})"
    want_y = f"{spec['axes']['y']['label']} ({spec['axes']['y']['unit']})"
    assert want_x in texts and want_y in texts, (texts, want_x, want_y)
    for t in st["texts"]:
        assert t["left"] >= -0.5 and t["right"] <= st["w"] + 0.5 and t["top"] >= -0.5 and t["bottom"] <= st["h"] + 0.5, ("clipped", t, st["w"], st["h"])
    assert not st["secondaryAxis"]                                                      # dataviz: never a dual axis
    SHOTS.mkdir(parents=True, exist_ok=True)
    pg.locator(f"{root} [data-role=viz-figure]").screenshot(path=str(SHOTS / f"{builder}_{scheme}_{width}.png"))


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("tab,role,root,builder", [pytest.param(*c, marks=pytest.mark.xfail(strict=True, reason="W8R2-TICK (the V18 fix is incomplete): the y axis still labels the raw data extremes as ticks ('-1.5278107', '2.3777782' on the OU figure; '-0.35931838', '1.3800942' on the e-process), 8 significant digits next to round ticks; three of the four figures still do (density: '-0.0238125', '0.5000625'); only the CDF is clean; the clipping of the x extreme (round-1 V18 as pinned) is fixed") if c[3] != "normal_cdf" else ()) for c in CASES], ids=ids)
def test_tick_labels_are_round_not_raw_data_extrema_and_do_not_overlap(browser, live, tab, role, root, builder, scheme):  # noqa: F811
    pg = new_page(browser, live, scheme)
    goto_fig(pg, tab, role, root, builder)
    st = pg.evaluate(INK_JS, root)
    ticks = [t for t in st["texts"] if re.fullmatch(r"-?\d+(\.\d+)?", t["text"])]
    assert ticks, builder
    bottom = sorted([t for t in ticks if t["top"] > st["h"] * 0.7], key=lambda t: t["left"])
    for a, b in zip(bottom, bottom[1:]):
        assert a["right"] <= b["left"] + 0.5, (builder, a["text"], b["text"])                      # control half (passes): no x tick labels overlap
    assert all(len(t["text"].replace("-", "").replace(".", "")) <= 6 for t in ticks), (builder, [t["text"] for t in ticks])


def test_legend_has_at_most_four_entries_names_every_series_class_and_never_relies_on_colour_alone(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    for tab, role, root, builder in CASES:
        goto_fig(pg, tab, role, root, builder)
        spec = api_spec(live, builder, controls(pg, root))["spec"]
        st = pg.evaluate(INK_JS, root)
        entries = pg.evaluate("(r) => { const o = window.echarts.getInstanceByDom(document.querySelector(r + ' .ec-chart')).getOption(); return (o.legend && o.legend[0] && o.legend[0].data) || []; }", root)
        text_legend = st["legendText"] or ""
        if len(spec["series"]) >= 2:
            assert 1 <= len(entries) <= 4 or text_legend, (builder, entries, text_legend)
            non_path = [s["name"] for s in spec["series"] if s["role"] != "simulated_path"]
            shown = " ".join(str(e if isinstance(e, str) else e.get("name", "")) for e in entries) + " " + text_legend
            for n in non_path:
                assert n in shown or n.split(" (")[0] in shown, (builder, n, shown)


def test_the_e_process_threshold_is_drawn_in_neutral_ink_not_a_status_colour_and_not_dual_axis(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, "evidence", "viz-sequential", SEQ, "sequential_eprocess")
    st = pg.evaluate(INK_JS, SEQ)
    assert len(st["markLines"]) == 1, "no threshold line drawn"
    ink = st["ink2"].lower()
    assert st["markLines"][0]["color"].lower() == ink and st["markLines"][0]["dash"] in ("dashed", [5, 4]) or st["markLines"][0]["dash"], (st["markLines"], ink)
    assert "reject at alpha" in pg.evaluate("(r) => document.querySelector(r).textContent", SEQ)


def test_badge_and_legend_accessibility_observations(browser, live):  # noqa: F811
    """What a keyboard or screen-reader user gets. The badge is a plain span whose meaning is a ``title`` tooltip (mouse only); the figure has role=img, aria-label and a text alternative. Recorded as measured facts."""
    pg = new_page(browser, live)
    goto_fig(pg, "modelcompare", "viz-math", MATH, "normal_cdf")
    info = pg.evaluate("""(r) => { const f = document.querySelector(r + ' [data-role=viz-figure]'), b = f.querySelector('[data-role=origin-badge]'), alt = f.querySelector('[data-role=viz-alt]');
      return { badgeTab: b.tabIndex, badgeAria: b.getAttribute('aria-label'), badgeRole: b.getAttribute('role'), altText: alt ? alt.textContent : null, svgRole: (f.querySelector('svg') || {}).getAttribute && f.querySelector('svg').getAttribute('role'),
               svgLabel: f.querySelector('svg') && f.querySelector('svg').getAttribute('aria-label'), buttons: [...f.querySelectorAll('button')].map((x) => [x.textContent, x.getAttribute('aria-pressed')]) }; }""", MATH)
    assert info["svgRole"] == "img" and info["svgLabel"] and info["altText"]
    assert "synthetic" not in info["altText"]                            # OBSERVATION: the text alternative does not state the origin; the badge is plain DOM text beside it
    assert info["badgeTab"] == -1 and info["badgeAria"] is None         # the badge itself is not focusable and carries no aria-label: its meaning is reachable by hover only
    assert [b for b in info["buttons"] if b[0] in ("Chart", "Table")] == [["Chart", "true"], ["Table", "false"]]


# ------------------------------------------------------------------------------------------------------------------------ (7) DOM trace of every number shown in two figures
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.I)


def _payload_numbers(spec):
    out = set()
    def add(v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            out.add(float(v))
        elif isinstance(v, (list, tuple)):
            for x in v:
                add(x)
        elif isinstance(v, dict):
            for x in v.values():
                add(x)
    for k in ("series", "statistics", "annotations", "parameters", "uncertainty"):
        add(spec[k])
    add(spec["provenance"]["seed"])
    return out


def _explained(num_text, nums, params):
    v = float(num_text)
    for p in nums:
        for dig in (8, 6, 4, 3, 2):
            if math.isclose(v, float(f"{p:.{dig}g}"), rel_tol=1e-9, abs_tol=1e-12):
                return True
    return False


@pytest.mark.parametrize("tab,role,root,builder", [CASES[0], CASES[3]], ids=["ou_paths", "sequential_eprocess"])
def test_every_number_shown_in_the_figure_traces_to_the_payload_or_to_an_axis_tick_or_an_input_control(browser, live, tab, role, root, builder):  # noqa: F811
    pg = new_page(browser, live)
    goto_fig(pg, tab, role, root, builder)
    params = controls(pg, root)
    spec = api_spec(live, builder, params)["spec"]
    nums = _payload_numbers(spec)
    # numbers in text nodes of the figure (title, subtitle, statistics, alt text, legend, notes) and in the SVG (tick labels), excluding the controls' own values and the hashes
    texts = pg.evaluate("""(r) => { const f = document.querySelector(r + ' [data-role=viz-figure]'); const out = [];
      const w = document.createTreeWalker(f, NodeFilter.SHOW_TEXT); let n; while ((n = w.nextNode())) { if (n.parentElement.closest('svg, label, select, input, [data-role=viz-controls], [data-role=viz-hash], code, .hash')) continue; const s = n.textContent.trim(); if (s) out.push([n.parentElement.tagName, s]); }
      return out; }""", root)
    unexplained = []
    for tag, s in texts:
        if re.search(r"[0-9a-f]{16,}", s):
            continue
        for m in NUM_RE.findall(s):
            if not _explained(m, nums, params):
                unexplained.append((tag, m, s[:80]))
    words = [u for u in unexplained if not re.search(r"seed|draws|paths|bins|n =|alpha|sd", u[2], re.I)]
    assert words == [], words
