"""Wave 8 round 3, after the third independent verification: the origin class follows the data's own provenance (a universe says whether it holds stored history or generated numbers), a visible chip and an
aria-label carry what the three-word badge cannot, the shared line chart says so when a log axis cannot show a value, a card's CSV does not write a formula, a probability axis lives on [0, 1], layer 1b proves
the ORDER of series and statistics, the lint allowlist is bound to the role of the construct (its call context), and the remaining lint blind spots are measured.

Browser tests run alone, one worker: ``python -m pytest tests/test_viz_wave8r3.py -q -o addopts=""``."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import pandas as pd
import pytest

from src.webapp.universe import bundle_provenance
from src.webapp.viz import lint, proof, recompute, registry
from tests.test_viz_wave8r2 import live, page  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
DOC = (ROOT / "docs" / "mathematical_visualisation.md").read_text(encoding="utf-8")
KEYS = list(registry.REGISTRY)


class _B:
    def __init__(self, name):
        self.name = name


# ------------------------------------------------------------------------------------------------------------------------------------ the universe says what it holds
# RETIRED in round 4 (premise changed, assertion not edited): name-based provenance (premise: a bundle named synthetic*/simulated* is generated); replaced by tests/test_viz_wave8r4.py (creator-recorded data_origin)
@pytest.mark.skip(reason="RETIRED round 4: name-based provenance (premise: a bundle named synthetic*/simulated* is generated); replaced by tests/test_viz_wave8r4.py (creator-recorded data_origin)")
def test_a_generated_default_bundle_is_synthetic_and_a_stored_one_is_historical():
    assert bundle_provenance(_B("synthetic7"), ["A", "B"], [], _B("x"))["kind"] == "synthetic"
    assert bundle_provenance(_B("Simulated world"), ["A"], [], _B("x"))["kind"] == "synthetic"
    assert bundle_provenance(_B("platform"), ["A", "B"], [], _B("x"))["kind"] == "historical_observed"
    assert bundle_provenance(_B("synthetic7"), ["X", "Y"], ["X", "Y"], _B("x"))["kind"] == "historical_observed"       # only downloaded tickers: stored history
    assert bundle_provenance(_B("synthetic7"), ["A", "Y"], ["Y"], _B("x"))["kind"] == "mixed"                         # generated and downloaded together carry no single class


# ------------------------------------------------------------------------------------------------------------------------------------ layer 1b proves the order
@pytest.mark.parametrize("key", KEYS)
def test_a_reordered_series_list_fails_the_proof(key):
    spec = registry.render(key, registry.normalise(key, None))
    if len(spec["series"]) < 2:
        pytest.skip("one series has no order")
    rec = recompute.RECOMPUTE[key](spec["parameters"])
    assert proof.compare(spec, rec)["ok"]
    bad = copy.deepcopy(spec)
    bad["series"].reverse()
    assert not proof.compare(bad, rec)["ok"]


@pytest.mark.parametrize("key", KEYS)
def test_a_reordered_statistics_table_fails_the_proof(key):
    spec = registry.render(key, registry.normalise(key, None))
    if len(spec["statistics"]) < 2:
        pytest.skip("one statistic has no order")
    rec = recompute.RECOMPUTE[key](spec["parameters"])
    bad = copy.deepcopy(spec)
    bad["statistics"].reverse()
    assert any("order of the statistics" in p for p in proof.compare(bad, rec)["problems"])


# ------------------------------------------------------------------------------------------------------------------------------------ the allowlist is bound to the role of the construct
@pytest.mark.parametrize("name,src", [("charts.js", "const ys = [0, 0.5, 1];"), ("charts_ec.js", "const o = {x: [1, 2]};"), ("charts_ec.js", "const r = [4, 4, 0, 0];"), ("charts.js", "const g = [128, 128, 128];")])
def test_a_fabricated_series_written_like_an_allowlisted_fragment_is_reported_in_another_role(name, src):
    bad, _ = lint.apply_allowlist_js(lint.scan_js(src, name))
    assert bad


def test_the_real_constructs_are_still_allowed_in_their_own_role():
    for name in ("charts.js", "charts_ec.js"):
        hits = lint.scan_js((STATIC / name).read_text(encoding="utf-8"), name)
        bad, _ = lint.apply_allowlist_js(hits)
        assert not bad, bad


# ------------------------------------------------------------------------------------------------------------------------------------ the tokenizer reads a regex after ) and after a block
@pytest.mark.parametrize("src", ["if (ok) /x\\//.test(s); const ys = [0.1,0.2,0.3];", "while (a) /\\//.test(s); const ys = [0.1,0.2,0.3];", "}\n/\\//.test(s); const ys = [0.1,0.2,0.3];"])
def test_a_regex_ending_in_a_double_slash_after_a_paren_or_a_block_hides_nothing(src):
    assert lint.scan_js(src, "chart.js")


def test_division_after_a_paren_or_a_block_is_still_division():
    assert lint.scan_js("const q = (a + b) / c; const ys = [0.1,0.2,0.3]; const r = d / e;", "chart.js")
    assert lint.scan_js("const o = {a: 1}\n/ 2; const ys = [0.1,0.2,0.3];", "chart.js") is not None


# ------------------------------------------------------------------------------------------------------------------------------------ widened detection
@pytest.mark.parametrize("src", [
    "const ys = new Array(5).fill(0.5);", "const ys = [1_000, 2_000, 3_000];", "const ys = [Math.PI, Math.E, 0.5];", "const o = {y: [x0, 0.2, 0.3]};", "const ys = [0.1, 0.2].concat([0.3, 0.4]);",
    "const ys = [0.1, 0.2, ...[0.3, 0.4]];", "const ys = Float32Array.of(0.1, 0.2, 0.3);", "const o = Object.fromEntries([['a',0.1],['b',0.2],['c',0.3]]);", "const ys = [...'123'].map(Number);",
    "const ys = `${0.1},${0.2},${0.3}`.split(',');", "const ys = Object.values({a:0.1,b:0.2,c:0.3});", "const ys = atob('MC4xLDAuMiwwLjM=').split(',').map(Number);", "const ys = [\\u0030.1, 0.2, 0.3];",
    "const ys = Array.from({length:10}, (_, k) => k*k*0.5);"])
def test_these_further_fabricated_forms_are_flagged(src):
    assert lint.scan_js(src, "chart.js")


def test_the_viz_script_cannot_reach_math_by_a_string_key():
    assert lint.scan_js("const y = window['Math'].exp(x);", "viz.js")


@pytest.mark.parametrize("src", [
    "def f():\n    ys = [0.1]*3 + [0.2]*3\n    return {'y': ys}\n", "import numpy as np\ndef f():\n    return {'y': np.cumsum(np.ones(10))}\n", "def f():\n    return {'y': [float(i) for i in range(5)]}\n",
    "import numpy as np\ndef f():\n    return {'y': np.sin(np.linspace(0, 6.28, 50))}\n", "import numpy as np\ndef f():\n    return {'y': np.random.default_rng(1).normal(size=50)}\n", "def f():\n    return {'y': 0.1 + 0.2}\n",
    "import numpy as np\ndef f():\n    return {'y': np.full(10, 0.3)}\n", "def f():\n    return {'y': {'a':0.1,'b':0.2,'c':0.3}}\n", "def f():\n    return {'y': [0.1, 0.2] + [0.3, 0.4]}\n",
    "def f():\n    return {'y': [float(v) for v in f'{0.1} {0.2} {0.3}'.split()]}\n", "def f():\n    return {'y': [float(v) for v in b'0.1 0.2 0.3'.decode().split()]}\n"])
def test_these_further_python_forms_are_flagged(src):
    assert lint.scan_py(src, "b.py")


def test_a_numeric_docstring_and_a_computed_scalar_are_not_flagged():
    assert lint.scan_py("def f():\n    '''0.1 0.2 0.3'''\n", "b.py") == []
    assert lint.scan_py("import math\ndef f():\n    return {'level': math.erf(2 / math.sqrt(2.0))}\n", "b.py") == []
    assert lint.scan_py("def f():\n    return {'x': {'label': 'time', 'unit': 'years', 'scale': 'linear'}}\n", "b.py") == []


def test_the_remaining_blind_spots_are_still_blind_and_the_documentation_names_them():
    for src, name in (("const o = {a: 0.12, b: 0.34, c: 0.56};", "chart.js"), ("const o = {value: 0.8734};", "chart.js"), ("const y = Math.exp(x);", "chart.js")):
        assert not lint.scan_js(src, name), src
    assert "role-bound" in DOC and "never blind" not in DOC.replace("is no longer blind", "")


# ------------------------------------------------------------------------------------------------------------------------------------ browser
def test_the_badge_stays_one_of_three_words_and_a_visible_chip_and_an_aria_label_carry_the_class(browser, live):  # noqa: F811
    pg = page(browser, live)
    got = pg.evaluate("(cs) => Object.fromEntries(cs.map((c) => { const card = window.QL.chartCard(document.body, 'T ' + c, '', { origin: c, draw: (b) => { b.textContent = 'x'; }, table: (b) => { b.textContent = 'x'; } });"
                      " const b = [...card.querySelectorAll('[data-role=origin-badge]')], q = [...card.querySelectorAll('[data-role=origin-qualifier]')]; const out = [b.length, b[0].textContent, b[0].getAttribute('aria-label'), q.map((x) => x.textContent)]; card.remove(); return [c, out]; }))",
                      ["analytical", "numerical", "synthetic_simulation", "simulation_recovery", "historical_descriptive", "retrospective_oos", "user_supplied", "live"])
    for c, (n, word, aria, chips) in got.items():
        assert n == 1 and word in ("analytical", "synthetic", "empirical") and c.replace("_", " ") in aria, (c, got[c])
    assert got["user_supplied"][3] == ["user-supplied"] and got["live"][3] == ["live"] and got["retrospective_oos"][3] == ["retrospective"] and got["numerical"][3] == ["numerical"]
    assert got["analytical"][3] == [] and got["historical_descriptive"][3] == [] and got["synthetic_simulation"][3] == []
    pg.context.close()


def test_the_backtest_and_compare_cards_follow_the_universe_provenance_and_none_means_unlabelled(browser, live):  # noqa: F811
    pg = page(browser, live)
    r = pg.evaluate("""() => { const el = document.createElement('div'); const c = (p) => { const x = window.QL.declareOrigin(el, p); return [x, el.dataset.originClass || null]; };
      return [c({ universe: { data_provenance: { kind: 'synthetic' } } }), c({ universe: { data_provenance: { kind: 'historical_observed' } } }), c({ universe: { data_provenance: { kind: 'mixed' } } }), c({ universe: {} }),
              c({ sources: { a: 'platform', b: 'unavailable' } }), c({ sources: { a: 'platform', b: 'simulated' } }), c({ artifacts: [{ data_kind: 'simulated' }, { data_kind: 'simulated' }] }), c({ artifacts: [{ data_kind: 'simulated' }, { data_kind: 'platform' }] })]; }""")
    assert r == [["synthetic_simulation"] * 2, ["historical_descriptive"] * 2, [None, None], [None, None], ["historical_descriptive"] * 2, [None, None], ["synthetic_simulation"] * 2, [None, None]], r
    pg.context.close()


def test_the_rates_made_up_example_is_badged_synthetic_and_an_edit_makes_it_the_users_own(browser, live):  # noqa: F811
    pg = page(browser, live)

    def census():
        return pg.evaluate("() => [...document.getElementById('view-rates').querySelectorAll('.chartcard')].map((c) => [c.querySelector('[data-role=origin-badge]').textContent, c.querySelector('[data-role=origin-badge]').dataset.origin])")

    def press(label):
        pg.evaluate("(l) => { const b = [...document.getElementById('view-rates').querySelectorAll('button')].find((x) => (x.textContent || '').trim() === l); if (b) b.click(); }", label)
        pg.wait_for_timeout(2500)
    pg.evaluate("(t) => window.QL.showTab(t)", "rates")
    pg.wait_for_timeout(1500)
    press("Use the made-up example")
    press("Fit the curve")
    cards = census()
    assert cards and all(c == ["synthetic", "synthetic_simulation"] for c in cards), cards
    pg.evaluate("() => { const t = document.querySelector('#view-rates textarea'); t.value = t.value.replace('4.35', '4.36'); t.dispatchEvent(new Event('input', { bubbles: true })); }")
    press("Fit the curve")
    cards = census()
    assert cards and all(c == ["empirical", "user_supplied"] for c in cards), cards
    pg.context.close()


def test_a_log_axis_over_data_with_a_non_positive_value_says_so_above_the_chart(browser, live):  # noqa: F811
    pg = page(browser, live)
    r = pg.evaluate("""() => { const out = []; for (const vals of [[1, 2, 3], [1, 0, 3], [1, -2, 3]]) { const host = document.createElement('div'); host.style.width = '600px'; document.body.appendChild(host);
      window.QL.C.line(host, { xs: vals.map((_, i) => i), series: [{ name: 'a', color: '#2a6fdb', values: vals }], log: true, height: 200, label: 'p' });
      const note = host.querySelector('[data-role=log-refused]'); out.push([!!note, note ? note.textContent : '', !!host.querySelector('.ec-chart, svg')]); } return out; }""")
    assert r[0][0] is False and r[1][0] and r[2][0] and "cannot show values that are zero or negative" in r[1][1] and all(x[2] for x in r), r
    pg.context.close()


def test_a_cards_csv_neutralises_a_leading_formula_character_and_keeps_numbers(browser, live):  # noqa: F811
    pg = page(browser, live)
    pg.evaluate("""() => { const h = document.createElement('div'); h.id = 'r3h'; document.body.appendChild(h);
      window.QL.drawBlock(h, { type: 'ranges', title: 'T', rows: [{ label: "=cmd|' /C calc'!A0", low: 1, high: 2, point: 1.5 }, { label: '@x', low: -1, high: 0, point: -0.5 }], ref: null, origin: { class: 'synthetic_simulation', data_source: 'simulator', seed: 3 } }, 'blk'); }""")
    pg.click("#r3h .chartcard .chartkit button[aria-haspopup]")
    with pg.expect_download() as dl:
        pg.click("[role=menuitem]:has-text('Save numbers')")
    text = Path(dl.value.path()).read_text(encoding="utf-8")
    cells = [c for l in text.splitlines() if not l.startswith("#") for c in re.findall(r'"((?:[^"]|"")*)"', l)]
    assert cells and not [c for c in cells if c and c[:1] in "=+@-" and not re.match(r"^-?[\d.]", c)], cells
    assert any(c.startswith("'=") for c in cells) and any(c.startswith("'@") for c in cells) and any(re.fullmatch(r"-0\.5", c) for c in cells), cells
    pg.context.close()
