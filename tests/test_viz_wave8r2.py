"""Wave 8 round 2, after the second independent verification: the three badge words, the origin checks of a chart card (unknown class, contradiction with the page's own payload), the origin that every saved
file carries, the precise reasons of the reproduce route, layer 1b over free text, the widened token lint with a position-exact allowlist, the label of the inference demonstration input, short axis tick labels,
the cards of the Compare, Backtest and Builder pages, and the replacement for the verifier's snapshot assertions that described the state before these fixes (superseded here, in a new file, never edited).

Browser tests run alone, one worker: ``python -m pytest tests/test_viz_wave8r2.py -q -o addopts=""``."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from src.webapp.viz import lint, proof, registry
from src.webapp.viz_api import VizApi
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until
from tests.viz_helpers import start_app

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
DOC = (ROOT / "docs" / "mathematical_visualisation.md").read_text(encoding="utf-8")
API = VizApi()
KEYS = list(registry.REGISTRY)


def spec_of(key, **params):
    return registry.render(key, registry.normalise(key, params or None))


# ------------------------------------------------------------------------------------------------------------------------------------ reproduce: the reason is the real one
def test_a_series_name_edit_is_reported_as_a_label_edit_not_as_a_number_edit():
    s = spec_of("normal_cdf", seed=2)
    s["series"][0]["name"] = "something else"
    r = API.reproduce({"spec": s})
    assert r["reproduced"] is False and "series" in r["differs"]
    assert any("labels, names or structure of series differ" in x and "numbers in series are unchanged" in x for x in r["reasons"]), r["reasons"]
    assert not any(x.startswith("numbers differ") for x in r["reasons"])


def test_a_number_edit_is_reported_as_a_number_edit():
    s = spec_of("normal_cdf", seed=2)
    s["series"][0]["y"][3] += 0.01
    r = API.reproduce({"spec": s})
    assert any(x.startswith("numbers differ in series") for x in r["reasons"]), r["reasons"]


def test_a_title_or_caveat_edit_is_reported_as_text():
    s = spec_of("ou_paths", seed=2)
    s["title"] = "S&P 500 returns"
    r = API.reproduce({"spec": s})
    assert r["reproduced"] is False and any("text or structure differs" in x and "title" in x for x in r["reasons"]), r["reasons"]


# ------------------------------------------------------------------------------------------------------------------------------------ layer 1b over free text
TEXT_FIELDS = ["title", "subtitle", "method_key", "series_names", "statistic_labels", "annotation_kinds", "uncertainty_text", "transforms", "assumptions", "caveats", "origin_class", "data_source"]


@pytest.mark.parametrize("key", KEYS)
def test_every_recomputation_states_the_free_text_it_proves(key):
    sem = registry.REGISTRY[key]["recompute"](registry.normalise(key, None))["semantics"]
    assert set(TEXT_FIELDS) <= set(sem["text"]), sorted(set(TEXT_FIELDS) - set(sem["text"]))


@pytest.mark.parametrize("key", KEYS)
def test_a_recomputation_without_the_text_semantics_fails_the_proof(key):
    p = registry.normalise(key, None)
    rec = copy.deepcopy(registry.REGISTRY[key]["recompute"](p))
    del rec["semantics"]["text"]
    assert not proof.compare(registry.render(key, p), rec)["ok"]


@pytest.mark.parametrize("key,mutate", [
    ("normal_cdf", lambda s: s.update(title="Empirical CDF of S&P 500 returns")),
    ("normal_cdf", lambda s: s["caveats"].__setitem__(0, "Everything here is empirical market evidence.")),
    ("normal_cdf", lambda s: s["series"][0].update(name="analytical CDF")),
    ("ou_paths", lambda s: s["statistics"][0].update(label="mean at the horizon (simulated)")),
    ("ou_paths", lambda s: s["uncertainty"][0].update(note="a simultaneous band for the whole path")),
    ("ou_paths", lambda s: s["transforms"][1].update(detail="median over paths")),
    ("sequential_eprocess", lambda s: s["annotations"][0].update(kind="vline")),
    ("sequential_eprocess", lambda s: s["provenance"].update(method_key="validation.sequential.something_else")),
    ("normal_density", lambda s: s["assumptions"].append("The draws are real market returns.")),
])
def test_layer_1b_fails_on_an_edited_free_text_field_of_a_real_payload(key, mutate):
    p = registry.normalise(key, None)
    spec = registry.render(key, p)
    assert proof.compare(spec, registry.REGISTRY[key]["recompute"](p))["ok"]
    mutate(spec)
    assert not proof.compare(spec, registry.REGISTRY[key]["recompute"](p))["ok"]


# ------------------------------------------------------------------------------------------------------------------------------------ the token lint
@pytest.mark.parametrize("code", [
    "const ys = ('0.12,' + '0.34,' + '0.56,' + '0.78').split(',').map(Number);",
    "const pts = [[0.1,0.2],[0.3,0.4],[0.5,0.6]];",
    "const ys = Array(50).fill(0).map((_, i) => 0.3 * i + 0.1);",
    "const ys = [...Array(50).keys()].map(i => i * 0.3 + 0.1);",
    "const ys = Array.from({length: 50}, (_, i) => 0.3 * i + 0.1);",
    "const ys = [0x1, 0x2, 0x3, 0x4];",
    "const r = /https?:\\/\\//; const ys = [0.1, 0.2, 0.3];",
    "const r = /\\//; const ys = [0.1,0.2,0.3];",
    "const x = a / b; const ys = [0.1, 0.2, 0.3]; const z = c / d;",
])
def test_the_widened_lint_flags_these_planted_javascript_forms(code):
    assert lint.scan_js(code, "chart.js")


@pytest.mark.parametrize("code", [
    "const q = a / b / c; const w = total / 2;",
    "const r = /^[a-z]+\\/[0-9]*$/.test(name);",
    "const idx = Array.from({length: n}, (_, i) => i);",
    "const m = xs.map((v) => v * 100);",
    "const sizes = Array(n).fill(0).map(() => 5);",
])
def test_the_widened_lint_does_not_flag_ordinary_code(code):
    assert not lint.scan_js(code, "chart.js")


def test_a_regex_literal_is_one_token_and_division_is_not_a_regex():
    toks = lint.tokens("const r = /https?:\\/\\//; const ys = [0.1, 0.2, 0.3];")
    assert [t for t in toks if t[0] == "re"] == [("re", "/https?:\\/\\//", 1)]
    assert sum(t[0] == "num" for t in toks) == 3
    div = lint.tokens("const q = a / b / c;")
    assert not any(t[0] == "re" for t in div)


def test_the_regex_literal_form_hides_nothing_on_the_same_line():
    assert lint.scan_js("const r = /https?:\\/\\//; const ys = [0.1, 0.2, 0.3];", "chart.js")


@pytest.mark.parametrize("code", [
    "a = np.array([0.1, 0.2, 0.3])",
    "y = list(np.arange(5) * 0.3 + 0.1)",
    "d = {i: 0.1 * i for i in range(4)}",
    "import json\nv = json.loads('[0.1, 0.2, 0.3]')",
    "v = [float(x) for x in '0.1 0.2 0.3'.split()]",
    "p = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]",
])
def test_the_widened_python_lint_flags_these_planted_forms(code):
    assert lint.scan_py(code + "\n", "b.py")


def test_a_fabricated_array_on_an_allowlisted_line_is_reported_and_the_allowlisted_one_is_not():
    line = "const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || 10 * mag; const ys = [0.12, 0.34, 0.56, 0.78];"
    hits = lint.scan_js(line, "charts.js")
    assert len(hits) == 2
    bad, _ = lint.apply_allowlist_js(hits)
    assert [h["lines_text"][h["lo"]:h["hi"]] for h in bad] == ["[0.12, 0.34, 0.56, 0.78]"]


def test_an_allowlist_entry_covers_only_the_construct_it_names():
    hits = lint.scan_js("body.latencies = [0, 5, 20, 60]; body.extra = [9, 8, 7];\n", "execution_realism.js")
    bad, stale = lint.apply_allowlist_js(hits)
    assert [h["lines_text"][h["lo"]:h["hi"]] for h in bad] == ["[9, 8, 7]"]
    assert len(stale) == len(lint.ALLOW) - 1


def test_the_datacontracts_entry_names_both_the_levels_and_the_invented_values():
    e = [x for x in lint.ALLOW if x[0] == "datacontracts.js"]
    assert len(e) == 1 and "LEVELS" in e[0][2] and "VALUES" in e[0][2] and "invented" in e[0][2]
    assert "levels: [0.1, 0.5, 0.9], values: [-0.02, 0.01, 0.04]" in e[0][1]


# RETIRED in round 4 (premise changed, assertion not edited): counts 45 hits / 36 entries; replaced by tests/test_viz_wave8r4.py::test_the_static_tree_is_clean_with_the_true_counts_after_round_4
@pytest.mark.skip(reason="RETIRED round 4: counts 45 hits / 36 entries; replaced by tests/test_viz_wave8r4.py::test_the_static_tree_is_clean_with_the_true_counts_after_round_4")
def test_the_whole_static_tree_is_clean_and_the_counts_are_the_documented_ones():
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(encoding="utf-8"), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert bad == [] and stale == []
    assert (len(hits), len(lint.ALLOW)) == (45, 36), (len(hits), len(lint.ALLOW))
    assert "45 hits" in DOC and "36 allowlist entries" in DOC


def test_the_documented_remaining_evasions_are_still_not_seen_and_the_documentation_says_tripwire():
    for code in ("const s = {a: 0.12, b: 0.34, c: 0.56, d: 0.78};", "const o = {value: 0.8734};", "const ys = xs.map(x => Math.exp(-x));"):
        assert not lint.scan_js(code, "chart.js"), code
    assert "tripwire, not a proof" in DOC and "What the tripwire does not see" in DOC


# ------------------------------------------------------------------------------------------------------------------------------------ the page
@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = start_app(tmp_path_factory)
    yield running
    running.stop()


def page(browser, live, scheme="dark", width=1400, height=1000):  # noqa: F811
    ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme, device_scale_factor=1, accept_downloads=True)
    pg = ctx.new_page()
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    pg.evaluate("(s) => window.QL.setTheme(s)", scheme)
    return pg


CLASSES = {"analytical": "analytical", "numerical": "analytical", "synthetic_simulation": "synthetic", "simulation_recovery": "synthetic", "historical_descriptive": "empirical",
           "retrospective_oos": "empirical", "user_supplied": "empirical", "live": "empirical"}


def test_the_badge_word_is_one_of_the_three_words_of_the_row_and_the_class_is_the_tooltip(browser, live):  # noqa: F811
    pg = page(browser, live)
    got = pg.evaluate("(cs) => Object.fromEntries(cs.map((c) => { const card = window.QL.chartCard(document.body, 'T ' + c, '', { origin: c, draw: (b) => { b.textContent = 'x'; }, table: (b) => { b.textContent = 'x'; } });"
                      " const b = card.querySelector('[data-role=origin-badge]'); const out = [b.textContent, b.dataset.origin, b.title]; card.remove(); return [c, out]; }))", list(CLASSES))
    for c, word in CLASSES.items():
        text, cls, title = got[c]
        assert text == word and text in {"analytical", "synthetic", "empirical"} and cls == c and title.startswith(c + ":"), (c, got[c])
    assert "cannot check" in got["user_supplied"][2]                                         # a user's numbers are shown as empirical only with the tooltip that says the platform cannot check them
    pg.context.close()


def test_a_chart_card_with_an_unknown_or_malformed_origin_is_an_error_banner(browser, live):  # noqa: F811
    pg = page(browser, live)
    res = pg.evaluate("""() => { const out = []; for (const o of ['bogus', '', 'Empirical', 7, { class: 'synthetic_simulation', data_source: 'simulator' }, { class: 'historical_descriptive', data_source: 'simulator' }]) {
        const host = document.createElement('div'); document.body.appendChild(host); let drawn = false;
        const card = window.QL.chartCard(host, 'T', '', { origin: o, draw: (b) => { drawn = true; b.textContent = 'x'; }, table: (b) => { b.textContent = 'x'; } });
        out.push([String(JSON.stringify(o)), !!host.querySelector('[data-role=origin-error]'), drawn, !!card.querySelector('[data-role=origin-badge]')]); host.remove(); } return out; }""")
    for o, banner, drawn, badge in res:
        assert banner and not drawn and not badge, (o, banner, drawn, badge)
    pg.context.close()


def test_a_card_whose_origin_contradicts_the_origin_its_page_declares_is_a_banner_and_a_consistent_one_is_drawn(browser, live):  # noqa: F811
    pg = page(browser, live)
    res = pg.evaluate("""() => { const run = (anc, o) => { const root = document.createElement('div'); root.dataset.originClass = anc; document.body.appendChild(root); let drawn = false;
        const card = window.QL.chartCard(root, 'T', '', { origin: o, draw: (b) => { drawn = true; b.textContent = 'x'; }, table: (b) => { b.textContent = 'x'; } });
        const r = [!!root.querySelector('[data-role=origin-error]'), drawn, (card.querySelector('[data-role=origin-badge]') || {}).textContent || null]; root.remove(); return r; };
      return { bad: run('synthetic_simulation', 'analytical'), bad2: run('historical_descriptive', 'synthetic_simulation'), same: run('synthetic_simulation', 'synthetic_simulation'), family: run('historical_descriptive', 'retrospective_oos'), none: run('synthetic_simulation', undefined) }; }""")
    assert res["bad"][0] and not res["bad"][1] and res["bad2"][0] and not res["bad2"][1]
    assert res["same"] == [False, True, "synthetic"] and res["family"] == [False, True, "empirical"] and res["none"] == [False, True, "synthetic"]
    pg.context.close()


def _save(pg, label, selector):
    pg.click(f"{selector} .chartkit button[aria-haspopup]")
    with pg.expect_download() as d:
        pg.click(f"[role=menuitem]:has-text('{label}')")
    return Path(d.value.path()).read_bytes()


@pytest.mark.parametrize("origin,word", [({"class": "synthetic_simulation", "data_source": "simulator", "seed": 3}, "synthetic"), ({"class": "analytical", "data_source": "closed_form"}, "analytical"), (None, "unlabelled")])
def test_the_saved_svg_and_png_of_a_block_card_carry_the_origin(browser, live, origin, word):  # noqa: F811
    pg = page(browser, live)
    block = {"type": "histogram", "title": "Block histogram", "counts": [1, 3, 2], "edges": [0, 1, 2, 3], "xlabel": "x", "n": 6}
    if origin:
        block["origin"] = origin
    pg.evaluate("(b) => { const h = document.createElement('div'); h.id = 'bb9'; document.body.appendChild(h); window.QL.drawBlock(h, b, 'blk'); }", block)
    svg = _save(pg, "Save as SVG", "#bb9").decode()
    assert f"origin_badge: {word}" in svg and "origin_class:" in svg and f'"origin_badge":"{word}"' in svg
    png = _save(pg, "Save as PNG", "#bb9")
    assert b"viz-origin_class" in png and f"viz-origin_badge\x00{word}".encode() in png
    pg.context.close()


def test_the_inference_demonstration_input_is_labelled_a_synthetic_example_until_the_user_edits_it(browser, live):  # noqa: F811
    pg = page(browser, live)
    pg.click("#tab-evidence")
    pg.wait_for_selector("[data-role=inference-card]", timeout=60000)
    pg.select_option("[data-role=inference-card] select[data-key=mode]", "mcs")
    pg.click("[data-role=inference-example]")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "!!document.querySelector('[data-role=inference-results] [data-role=inference-badge]')", timeout=90.0)
    badges = pg.evaluate("[...document.querySelectorAll('[data-role=inference-results] [data-role=inference-badge]')].map((b) => b.textContent)")
    assert "Synthetic example (unedited)" in badges and "Your numbers" not in badges, badges
    pg.fill("[data-role=inference-card] textarea[data-key=losses]", pg.input_value("[data-role=inference-card] textarea[data-key=losses]") + "\n1.0, 2.0, 3.0, 4.0")
    pg.click("[data-role=inference-run]")
    _wait_until(pg, "[...document.querySelectorAll('[data-role=inference-results] [data-role=inference-badge]')].some((b) => b.textContent === 'Your numbers')", timeout=90.0)
    pg.context.close()


@pytest.mark.parametrize("builder,tab,role", [("ou_paths", "modelcompare", "viz-math"), ("normal_density", "modelcompare", "viz-math"), ("sequential_eprocess", "evidence", "viz-sequential")])
def test_axis_tick_labels_have_at_most_six_digits_and_still_fit_the_scale(browser, live, builder, tab, role):  # noqa: F811
    pg = page(browser, live)
    pg.click(f"#tab-{tab}")
    pg.wait_for_selector(f"[data-role={role}] [data-role=viz-figure]", timeout=60000)
    if builder != "sequential_eprocess":
        pg.select_option(f"[data-role={role}] select[data-key=builder]", builder)
    _wait_until(pg, f"(() => {{ const f = document.querySelector('[data-role={role}] [data-role=viz-figure]'); return !!f && f.dataset.builder === '{builder}' && !!f.querySelector('svg.chart'); }})()", timeout=60.0)
    texts = pg.evaluate(f"[...document.querySelectorAll('[data-role={role}] .ec-chart svg text')].map((t) => t.textContent)")
    ticks = [t for t in texts if re.fullmatch(r"-?\d+(\.\d+)?", t)]
    assert ticks and all(len(t.replace("-", "").replace(".", "")) <= 6 for t in ticks), ticks
    pg.context.close()


def test_the_compare_backtest_and_builder_cards_carry_a_badge(browser, live):  # noqa: F811
    pg = page(browser, live)
    census = """(t) => { const v = document.getElementById('view-' + t); const vis = (e) => { const r = e.getBoundingClientRect(); return r.width > 20 && r.height > 20; };
      return { cards: [...v.querySelectorAll('.chartcard')].map((c) => [...c.querySelectorAll('[data-role=origin-badge]')].map((b) => b.textContent)),
               outside: [...v.querySelectorAll('svg.chart, canvas, .ec-chart, .js-plotly-plot')].filter((e) => !e.closest('.chartcard') && !e.closest('[data-role=viz-figure]') && vis(e) && !(e.tagName === 'svg' && e.closest('.ec-chart'))).length }; }"""
    for tab, label in (("backtest", "Run backtest"), ("builder", "Check on my tickers")):
        pg.evaluate("(t) => window.QL.showTab(t)", tab)
        pg.wait_for_timeout(800)
        pg.evaluate("(a) => { const b = [...document.getElementById('view-' + a[0]).querySelectorAll('button')].find((x) => (x.textContent || '').trim() === a[1]); if (b) b.click(); }", [tab, label])
        pg.wait_for_timeout(6000)
        c = pg.evaluate(census, tab)
        assert c["outside"] == 0 and c["cards"] and all(len(b) == 1 and b[0] in ("empirical", "synthetic", "analytical", "unlabelled") for b in c["cards"]), (tab, c)
        if tab == "backtest":
            assert all(b == ["synthetic"] for b in c["cards"]), c                             # round 3: the class follows the universe's own provenance; this fixture's platform bundle is generated (name "synthetic7")
    pg.evaluate("(t) => window.QL.showTab(t)", "compare")
    pg.wait_for_timeout(800)
    c = pg.evaluate(census, "compare")
    assert len(c["cards"]) == 1 and c["cards"][0] == ["synthetic"]                          # round 3: same rule as the Backtest runs it compares
    pg.context.close()


def test_the_census_after_actions_is_recorded(browser, live):  # noqa: F811
    """Measured, not asserted against a target: the cards drawn after a representative action on each page and the word each one shows, written to reports/viz/origin_census_actions.json."""
    pg = page(browser, live)
    census = "(t) => [...document.getElementById('view-' + t).querySelectorAll('.chartcard')].map((c) => [...c.querySelectorAll('[data-role=origin-badge]')].map((b) => b.textContent).join('|'))"
    actions = [("modelcompare", ["Run the comparison"]), ("futures", ["Model data allowed", "Curve"]), ("crypto", ["Model data allowed", "Liquidity & Arbitrage"]), ("options", ["Model data allowed", "Smile and skew"]),
               ("regime", ["Run"]), ("backtest", ["Run backtest"]), ("builder", ["Check on my tickers"])]
    out = {}
    for tab, labels in actions:
        pg.evaluate("(t) => window.QL.showTab(t)", tab)
        pg.wait_for_timeout(1000)
        for lab in labels:
            pg.evaluate("(a) => { const b = [...document.getElementById('view-' + a[0]).querySelectorAll('button')].find((x) => (x.textContent || '').trim() === a[1]); if (b) b.click(); }", [tab, lab])
            pg.wait_for_timeout(3000)
        words = pg.evaluate(census, tab)
        out[tab] = {w: words.count(w) for w in sorted(set(words))}
    target = ROOT / "reports" / "viz"
    target.mkdir(parents=True, exist_ok=True)
    (target / "origin_census_actions.json").write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")
    assert sum(sum(v.values()) for v in out.values()) >= 20
    pg.context.close()
