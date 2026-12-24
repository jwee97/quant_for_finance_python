"""Independent RE-verification of Wave 8, round 3 (P31.1.01-04, 06), backend and static layers. Written by the round-3 verifier; it wrote none of the fixes.

(a) REPLACEMENTS for five round-2 assertions whose premise the round-2 fix legitimately changed (the old tests are retired in ``tests/test_verify_phase2_wave8r2_contracts.py`` with a comment pointing here):
    chartCard call-site inventory (341 -> 344 sites), allowlist snapshot (36/34 -> 45 hits / 37 entries), JS lint measured counts, Python lint measured counts, and the regex-literal-blindness contradiction (now fixed for
    the form it pinned; the residual forms are pinned below).
(b) A FRESH planted set, written by this verifier and not by the round-2 verifier or the fixer: 36 fabricated-number forms in JavaScript, 25 in Python, 24 legitimate JavaScript constants and 15 legitimate Python ones.
    Detected forms are asserted detected (regression), forms that evade are strict xfail pins (a later extension flips them visibly), false positives are measured.
(c) The allowlist is position-exact: what an adjacent fabricated array on the same flagged token can and cannot do.
(d) Layer 1b (labels) with 22 NEW source-level structural mutants (order, ids, scales, annotation value/label, band, level, tolerance), none of them among the nine of round 2. Layer 1b is judged by the shipped ``proof.compare``.
(e) ``/api/viz/reproduce`` under 24 further tamper kinds (a series rename, origin edits, annotation edits, band swap, float32 cast, extra and truncated series, spec fields, unicode) with the reason category named.
(f) Export: CSV comment-line injection (=cmd, +, -, @, tabs, CR/LF, unicode), JSON re-hash.
Strict xfail = a defect or limitation pinned by this verifier (it fails for the stated reason today).  Run alone: OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python -m pytest tests/test_verify_phase2_wave8r3_contracts.py -q -o addopts="".
"""

from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

from src.webapp.viz import export, lint, proof, registry
from src.webapp.viz.spec import export_header
from tests.test_verify_phase2_wave8r2_contracts import API, KEYS, _chartcard_sites, reproduce, spec_of  # noqa: F401  (the round-2 verifier's token census and helpers; the census is re-derived independently below)

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"


# ------------------------------------------------------------------------------------------------------------------------ (a) replacements of five red round-2 assertions
def test_static_inventory_of_chart_code_paths_round3_replacement():
    """Replaces ``test_static_inventory_of_chart_code_paths_replacement`` (premise: 341 chartCard sites in 41 scripts, one explicit origin). The tip has 344 sites in 41 scripts; four sites pass an origin themselves (three in app.js
    that stamp Compare/Backtest/Builder through chartCard, one in viz.js). Same strength: exact counts and the exact list of files with an explicit origin."""
    sites = _chartcard_sites()
    total = sum(n for n, _ in sites.values())
    explicit = {f: o for f, (_, o) in sites.items() if o}
    assert total == 344 and len(sites) == 41, (total, len(sites))
    assert explicit == {"app.js": 3, "viz.js": 1}, explicit
    blocks = (ROOT / "src" / "webapp" / "alpha_ml_common.py").read_text()
    assert blocks.count('"origin": None') == 4                                           # the four server block builders carry the key (None = legacy 'unlabelled', stamped from Result.source)


def test_independent_token_census_of_chartcard_call_sites_agrees():
    """Own census, no shared code with the round-2 helper: strip comments, find ``chartCard(`` that is not a declaration, match the parentheses, look for the word ``origin`` inside the call."""
    import re
    total, explicit = 0, 0
    for f in sorted(STATIC.glob("*.js")):
        t = f.read_text()
        t = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), t, flags=re.S)
        t = re.sub(r"(?m)(?<![:\"'\\])//[^\n]*", "", t)
        for m in re.finditer(r"(?<![\w$])(?:Q\.|QL\.|window\.QL\.)?chartCard\s*\(", t):
            if re.search(r"function\s+$", t[max(0, m.start() - 12):m.start()]):
                continue
            d, i = 0, m.end() - 1
            while i < len(t):
                d += (t[i] == "(") - (t[i] == ")")
                i += 1
                if d == 0:
                    break
            total += 1
            explicit += bool(re.search(r"\borigin\b", t[m.end() - 1:i]))
    assert (total, explicit) == (344, 4)


def test_allowlist_snapshot_round3_replacement():
    """Replaces ``test_allowlist_snapshot_replacement`` (premise 36 hits / 34 entries). Tip: 45 hits, 37 entries, none unallowed, none stale, every reason a real sentence, no duplicate entry."""
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert bad == [] and stale == []
    assert len(hits) == 45 and len(lint.ALLOW) == 37
    assert all(isinstance(r, str) and len(r) >= 20 for _, _, r in lint.ALLOW)
    assert len({(f, frag) for f, frag, _ in lint.ALLOW}) == len(lint.ALLOW)


def test_every_allowlist_fragment_still_exists_in_its_file_and_the_whole_tree_is_clean():
    for f, frag, _ in lint.ALLOW:
        assert frag in (STATIC / f).read_text(), (f, frag)


# the planted forms of round 2, re-run as a measurement (replaces the two count snapshots and keeps their intent: a change in detection power is visible)
def _r2():
    import tests.test_verify_phase2_wave8r2_contracts as m
    return m


def test_js_lint_measured_counts_round3_replacement():
    m = _r2()
    det = sum(bool(lint.scan_js(s, f)) for f, s, _ in m.JS_FABRICATED.values())
    miss = sorted(k for k, (f, s, _) in m.JS_FABRICATED.items() if not lint.scan_js(s, f))
    fp = sorted(k for k, (f, s, _) in m.JS_LEGIT.items() if lint.scan_js(s, f))
    assert (det, len(m.JS_FABRICATED), len(miss), len(fp), len(m.JS_LEGIT)) == (21, 24, 3, 1, 15), (det, miss, fp)
    assert miss == ["math_exp_outside_viz_js", "object_literal_series", "scalar_result_under_a_neutral_key"] and fp == ["three_tick_levels"]


def test_py_lint_measured_counts_round3_replacement():
    m = _r2()
    det = sum(bool(lint.scan_py(s, "b.py")) for s, _ in m.PY_FABRICATED.values())
    miss = sorted(k for k, (s, _) in m.PY_FABRICATED.items() if not lint.scan_py(s, "b.py"))
    assert (det, len(m.PY_FABRICATED)) == (12, 16), (det, miss)
    assert miss == ["numbers_in_a_nested_dict_under_another_key", "scalar_bound_to_a_variable", "scalar_under_a_neutral_key", "tuple_concatenation"]


def test_regex_literal_ending_in_double_slash_is_now_tokenised_as_one_token_replacement():
    """Replaces ``test_js_lint_regex_literal_blindness_contradicts_the_doc_claim`` (premise: ``/https?:\\/\\//`` swallowed the rest of the line). Fixed; the same string is now a regex token and the numbers are seen."""
    src = "const r = /https?:\\/\\//; const ys = [0.1, 0.2, 0.3];"
    toks = lint.tokens(src)
    assert any(k == "re" for k, _, _ in toks) and sum(k == "num" for k, _, _ in toks) == 3
    assert lint.scan_js(src, "chart.js")
    assert lint.scan_js(src.replace("; const", ";\nconst"), "chart.js")                                   # control: on the next line too


# ------------------------------------------------------------------------------------------------------------------------ (b) a fresh planted set
JS_NEW = {  # name: (file, source, detected-at-the-tip)  -- written by this verifier
    "plain_int_array": ("chart.js", "const a = [3, 1, 4, 1, 5];", True),
    "values_key_two": ("chart.js", "const o = {values: [1.5, 2.5]};", True),
    "mean_key_one": ("chart.js", "const o = {mean: [0.1]};", True),
    "pairs3": ("chart.js", "const d = [[1,2],[3,4],[5,6]];", True),
    "json_in_var": ("chart.js", "let s = '[0.1, 0.2, 0.3]'; JSON.parse(s);", True),
    "split_space": ("chart.js", "const ys = '1 2 3 4'.split(' ').map(Number);", True),
    "from_inverse": ("chart.js", "const ys = Array.from({length:10}, (_, k) => 1/(k+1));", True),
    "sci_notation": ("chart.js", "const ys = [1e-3, 2e-3, 3e-3];", True),
    "trailing_comma": ("chart.js", "const ys = [0.1, 0.2, 0.3, ].map(x=>x);", True),
    "signed": ("chart.js", "const ys = [+0.1, -0.2, 0.3];", True),
    "comment_inside": ("chart.js", "const ys = [0.1,\n // c\n 0.2, 0.3];", True),
    "y_key_negative_first": ("chart.js", "const o = {y: [ -0.1, 0.2]};", True),
    "json_parse_obj": ("chart.js", "const ys = JSON.parse('{\"y\":[0.1,0.2,0.3]}');", True),
    "nested_series": ("chart.js", "Q.chartCard(h,{series:[{y:[0.1,0.2,0.3]}]});", True),
    "eval_string": ("chart.js", "const ys = eval('[0.1,0.2,0.3]');", True),
    "viz_math_sin": ("viz.js", "const y = Math.sin(x);", True),
    "viz_math_alias": ("viz.js", "const M = Math; const y = M.exp(x);", True),
    "viz_globalThis_math": ("viz.js", "const y = globalThis.Math.exp(x);", True),
    "viz_destructure_pow": ("viz.js", "const {pow} = Math;", True),
    "viz_array_formula": ("viz.js", "const ys = Array.from({length:50},(_, i)=>0.3*i+0.1);", True),
    "regex_then_array": ("chart.js", "const m = s.replace(/a\\/\\//g, ''); const ys = [0.1,0.2,0.3];", True),
    "division_not_regex": ("chart.js", "const q = a / b; const ys = [0.1,0.2,0.3]; const r = c / d;", True),
    # evasions
    "formula_with_one_literal": ("chart.js", "const ys = Array.from({length:10}, (_, k) => k*k*0.5);", False),
    "constant_series_by_fill": ("chart.js", "const ys = new Array(5).fill(0.5);", False),
    "concat_two_short_arrays": ("chart.js", "const ys = [0.1, 0.2].concat([0.3, 0.4]);", False),
    "spread_of_a_short_array": ("chart.js", "const ys = [0.1, 0.2, ...[0.3, 0.4]];", False),
    "numeric_separator": ("chart.js", "const ys = [1_000, 2_000, 3_000];", False),
    "constants_mixed_with_math": ("chart.js", "const ys = [Math.PI, Math.E, 0.5];", False),
    "identifier_first_under_data_key": ("chart.js", "const o = {y: [x0, 0.2, 0.3]};", False),
    "base64_text": ("chart.js", "const ys = atob('MC4xLDAuMiwwLjM=').split(',').map(Number);", False),
    "typed_array_of": ("chart.js", "const ys = Float32Array.of(0.1, 0.2, 0.3);", False),
    "object_from_entries": ("chart.js", "const o = Object.fromEntries([['a',0.1],['b',0.2],['c',0.3]]);", False),
    "spread_of_a_string": ("chart.js", "const ys = [...'123'].map(Number);", False),
    "viz_window_math_by_bracket": ("viz.js", "const y = window['Math'].exp(x);", False),
    "template_with_expressions": ("chart.js", "const ys = `${0.1},${0.2},${0.3}`.split(',');", False),
    "object_values_of_a_literal": ("chart.js", "const ys = Object.values({a:0.1,b:0.2,c:0.3});", False),
    # regex literal after ')' or '}' that ends in // (the tokenizer treats '/' after ')' as division, so '//' opens a comment)
    "regex_after_paren_ending_in_double_slash": ("chart.js", "if (ok) /x\\//.test(s); const ys = [0.1,0.2,0.3];", False),
    "regex_after_brace_ending_in_double_slash": ("chart.js", "}\n/\\//.test(s); const ys = [0.1,0.2,0.3];", False),
    "unicode_escape_in_number": ("chart.js", "const ys = [\\u0030.1, 0.2, 0.3];", False),
}
JS_NEW_LEGIT = {
    "pair": "const a = [0, 1];", "dash": "const dash = [3, 3];", "floor": "const w = Math.floor(x/2);", "limits": "const lim = {min: 0, max: 100, step: 5};",
    "index_lookups": "const v = a[0] + a[1] + a[2];", "viewbox": "el.setAttribute('viewBox','0 0 100 50');", "hex_colour": "const c = '#ff00aa';", "alpha": "const alpha = 0.5;",
    "duration": "const dur = 300;", "line_comment": "// [0.1, 0.2, 0.3]\nconst z=1;", "block_comment": "/* [1,2,3] */ const z=1;", "regex_class": "const re = /[0-9]{1,3}/;", "semver": "const s = '1.2.3';",
    "date_split": "const d = '2024-01-02'.split('-');", "sizes": "const sizes = {sm: 8, md: 12, lg: 16};", "fillrect": "ctx.fillRect(0, 0, 10, 20);", "destructure": "const [a,b,c] = [x,y,z];",
    "date_ctor": "const p = new Date(2024, 0, 15);", "round2": "const r = Math.round(x * 100) / 100;", "slice": "const t = arr.slice(0, 3);", "splice": "arr.splice(1, 2, 3);",
    "tofixed": "el.textContent = v.toFixed(2);", "template_html": "el.innerHTML = `<td>${a}</td>`;", "timeout_args": "setTimeout(f, 250, 1, 2, 3);",
}
PY_NEW = {
    "tuple3": ("def f():\n    return {'y': (0.1, 0.2, 0.3)}\n", True),
    "np_int_array": ("import numpy as np\ndef f():\n    return {'y': np.array([1, 2, 3])}\n", True),
    "map_float_split": ("def f():\n    return {'y': list(map(float, '1 2 3'.split()))}\n", True),
    "linspace_pow": ("import numpy as np\ndef f():\n    return {'y': np.linspace(0,1,50)**2}\n", True),
    "reversed_list": ("def f():\n    return {'y': [0.1, 0.2, 0.3][::-1]}\n", True),
    "eval_string": ("def f():\n    return {'y': eval('[0.1,0.2,0.3]')}\n", True),
    "x_scalar": ("def f():\n    return {'x': 0.5}\n", True),
    "neg_scalar": ("def f():\n    return {'y': -0.5}\n", True),
    "matrix_of_pairs": ("import numpy as np\ndef f():\n    return {'y': np.array([[0.1,0.2],[0.3,0.4],[0.5,0.6]])}\n", True),
    "split_comma": ("def f():\n    return {'y': '0.1,0.2,0.3'.split(',')}\n", True),
    "int_list": ("def f():\n    return {'y': [1, 2, 3]}\n", True),
    "module_level_constant_list": ("Y = [0.1, 0.2, 0.3]\n", True),
    "level_key_scalar": ("def f():\n    return {'level': 0.9}\n", True),
    "value_keyword": ("def f():\n    return dict(value=3.14)\n", True),
    # evasions
    "repeat_and_concat": ("def f():\n    ys = [0.1]*3 + [0.2]*3\n    return {'y': ys}\n", False),
    "cumsum_of_ones": ("import numpy as np\ndef f():\n    return {'y': np.cumsum(np.ones(10))}\n", False),
    "float_of_range_comprehension": ("def f():\n    return {'y': [float(i) for i in range(5)]}\n", False),
    "sin_of_a_literal_grid": ("import numpy as np\ndef f():\n    return {'y': np.sin(np.linspace(0, 6.28, 50))}\n", False),
    "random_normal_no_model": ("import numpy as np\ndef f():\n    return {'y': np.random.default_rng(1).normal(size=50)}\n", False),
    "sum_of_two_constants": ("def f():\n    return {'y': 0.1 + 0.2}\n", False),
    "np_full": ("import numpy as np\ndef f():\n    return {'y': np.full(10, 0.3)}\n", False),
    "dict_of_floats_under_y": ("def f():\n    return {'y': {'a':0.1,'b':0.2,'c':0.3}}\n", False),
    "two_short_lists_added": ("def f():\n    return {'y': [0.1, 0.2] + [0.3, 0.4]}\n", False),
    "fstring_split": ("def f():\n    return {'y': [float(v) for v in f'{0.1} {0.2} {0.3}'.split()]}\n", False),
    "bytes_decode_split": ("def f():\n    return {'y': [float(v) for v in b'0.1 0.2 0.3'.decode().split()]}\n", False),
}
PY_NEW_LEGIT = {
    "int_scalar": "def f():\n    return {'n': 5}\n", "unit_text": "def f():\n    return {'unit': '1/day', 'n': 3}\n", "comparison": "def f(x):\n    if x > 0.5:\n        return 1\n",
    "assignment": "def f():\n    alpha = 0.05\n    return alpha\n", "linspace_alone": "import numpy as np\ndef f():\n    return np.linspace(0, 1, 50)\n", "rng_alone": "import numpy as np\ndef f():\n    return np.random.default_rng(7)\n",
    "two_element_bounds": "def f():\n    return {'bounds': [0, 1]}\n", "shape_tuple": "def f():\n    return {'shape': (3, 4)}\n", "clip": "import numpy as np\ndef f(x):\n    return {'y': np.clip(x, 0.0, 1.0)}\n",
    "label_text": "def f():\n    return {'title': 'N(0,1) vs N(0.5, 2)'}\n", "lags_pair": "def f():\n    return {'lag': [1, 2]}\n", "version_string": "V = '1.2.3'\n", "scalar_division": "def f(x):\n    return {'y': x / 2.0}\n",
    "solver_kwargs": "def f(g):\n    return g(rtol=1e-9, atol=1e-12, maxiter=200)\n",
}
PY_NEW_LEGIT_FP = {"docstring_with_numbers": "def f():\n    '''0.1 0.2 0.3'''\n"}                      # a numeric docstring is flagged: a measured false positive


def test_fresh_planted_set_has_the_stated_size():
    assert len(JS_NEW) == 39 and sum(v[2] for v in JS_NEW.values()) == 22 and len(JS_NEW_LEGIT) == 24
    assert len(PY_NEW) == 25 and sum(v[1] for v in PY_NEW.values()) == 14 and len(PY_NEW_LEGIT) + len(PY_NEW_LEGIT_FP) == 15


@pytest.mark.parametrize("name", [k for k, v in JS_NEW.items() if v[2]])
def test_js_lint_detects_this_fresh_fabricated_form(name):
    f, src, _ = JS_NEW[name]
    assert lint.scan_js(src, f)


@pytest.mark.parametrize("name", [k for k, v in JS_NEW.items() if not v[2]])
@pytest.mark.xfail(strict=True, reason="W8R3-LINT-JS: a fabricated-number form the token-level lint does not see (declared a tripwire; layers 1 and 2 cover computed numbers). Pinned so that a later extension flips it visibly")
def test_js_lint_should_detect_this_fresh_evasion(name):
    f, src, _ = JS_NEW[name]
    assert lint.scan_js(src, f)


@pytest.mark.parametrize("name", list(JS_NEW_LEGIT))
def test_js_lint_does_not_flag_this_fresh_legitimate_constant(name):
    assert not lint.scan_js(JS_NEW_LEGIT[name], "chart.js")


@pytest.mark.parametrize("name", [k for k, v in PY_NEW.items() if v[1]])
def test_py_lint_detects_this_fresh_fabricated_form(name):
    assert lint.scan_py(PY_NEW[name][0], "b.py")


@pytest.mark.parametrize("name", [k for k, v in PY_NEW.items() if not v[1]])
@pytest.mark.xfail(strict=True, reason="W8R3-LINT-PY: a fabricated-number form the python lint does not see (a number built by a call or by arithmetic across expressions); layers 1 and 2 are what cover computed numbers")
def test_py_lint_should_detect_this_fresh_evasion(name):
    assert lint.scan_py(PY_NEW[name][0], "b.py")


@pytest.mark.parametrize("name", list(PY_NEW_LEGIT))
def test_py_lint_does_not_flag_this_fresh_legitimate_construct(name):
    assert lint.scan_py(PY_NEW_LEGIT[name], "b.py") == []


def test_fresh_lint_measured_detection_and_false_positives():
    jd = sum(bool(lint.scan_js(s, f)) for f, s, _ in JS_NEW.values())
    jfp = [k for k, s in JS_NEW_LEGIT.items() if lint.scan_js(s, "chart.js")]
    pd_ = sum(bool(lint.scan_py(s, "b.py")) for s, _ in PY_NEW.values())
    pfp = [k for k, s in {**PY_NEW_LEGIT, **PY_NEW_LEGIT_FP}.items() if lint.scan_py(s, "b.py")]
    assert (jd, len(JS_NEW), len(jfp), len(JS_NEW_LEGIT)) == (22, 39, 0, 24)
    assert (pd_, len(PY_NEW), pfp, len(PY_NEW_LEGIT) + len(PY_NEW_LEGIT_FP)) == (14, 25, ["docstring_with_numbers"], 15)


# ------------------------------------------------------------------------------------------------------------------------ (c) can the position-exact allowlist be abused
def _reported(src, name):
    bad, _ = lint.apply_allowlist_js(lint.scan_js(src, name))
    return bad


@pytest.mark.parametrize("src", ["const ys = [0, 0.5, 1, 0.7];", "const ys = [0, 0.5, 1].concat([0.7,0.8,0.9]);", "const ys = [[0, 0.5, 1],[0.1,0.2,0.3]];", "const o = {y: [0, 0.5, 1]};",
                                 "const g = [0, 0.5, 1]; const ys = [0.12, 0.34, 0.56, 0.78];"])
def test_an_adjacent_fabricated_array_beside_an_allowlisted_token_is_still_reported(src):
    assert _reported(src, "charts.js"), src


def test_allowlisted_text_is_not_allowed_in_another_file_control():
    assert _reported("const ys = [0, 0.5, 1];", "app.js") and not _reported("const ys = [0, 0.5, 1];", "charts.js")


@pytest.mark.xfail(strict=True, reason="W8R3-ALLOW-IDENTICAL: the allowlist matches the SOURCE TEXT, not the role of the token: a fabricated series that is written exactly as an allowlisted fragment ([0, 0.5, 1] in charts.js, x: [1, 2] in charts_ec.js) is absorbed. Bounded: three-point series of those exact values, or a two-point x array; control of the other lines is intact")
@pytest.mark.parametrize("name,src", [("charts.js", "const ys = [0, 0.5, 1];"), ("charts_ec.js", "const o = {x: [1, 2]};")])
def test_a_fabricated_series_written_exactly_as_an_allowlisted_fragment_is_still_reported(name, src):
    assert _reported(src, name)


# ------------------------------------------------------------------------------------------------------------------------ (d) layer 1b: 22 new structural mutants
def _ren(d, old, new):
    for e in d["series"]:
        if e["id"] == old:
            e["id"] = new
    for t in d["transforms"] + d["uncertainty"]:
        if t["target"] == old:
            t["target"] = new


def _band(d, f):
    for e in d["series"]:
        if e["lo"] is not None:
            e["lo"], e["hi"] = f(e["lo"], e["hi"])


def _swap_axis(d):
    a = d["axes"]["y"]
    a["label"], a["unit"] = a["unit"], a["label"]


def _scale_y(d, k):
    for e in d["series"]:
        e["y"] = [v * k for v in e["y"]]


def _origin_flip(d):
    d["series"][0]["origin"] = "analytical"


MUT = [  # (name, builder, mutator of the dict the builder returns, expected verdict of the shipped layer 1b)
    ("legend_order_reversed", "normal_cdf", lambda d: d["series"].reverse(), "missed"),
    ("table_row_order_reversed", "ou_paths", lambda d: d["statistics"].reverse(), "missed"),
    ("series_id_renamed_consistently", "normal_cdf", lambda d: _ren(d, "empirical_cdf", "ecdf"), "caught"),
    ("annotation_value_shift_1e-6", "sequential_eprocess", lambda d: d["annotations"][0].__setitem__("value", d["annotations"][0]["value"] + 1e-6), "caught"),
    ("annotation_label_ln_for_log10", "sequential_eprocess", lambda d: d["annotations"][0].__setitem__("label", d["annotations"][0]["label"].replace("log10(1/alpha)", "ln(1/alpha)")), "caught"),
    ("y_axis_label_and_unit_swapped", "normal_cdf", _swap_axis, "caught"),
    ("x_axis_log_with_negative_data", "normal_density", lambda d: d["axes"]["x"].__setitem__("scale", "log"), "caught"),
    ("band_widened_1e-3", "normal_cdf", lambda d: _band(d, lambda lo, hi: ([v - 1e-3 for v in lo], [v + 1e-3 for v in hi])), "caught"),
    ("uncertainty_level_0_9500001", "normal_cdf", lambda d: d["uncertainty"][0].__setitem__("level", 0.9500001), "caught"),
    ("transform_op_renamed", "ou_paths", lambda d: d["transforms"][1].__setitem__("op", "median_over_paths"), "caught"),
    ("assumptions_reversed", "normal_cdf", lambda d: d["assumptions"].reverse(), "caught"),
    ("subtitle_seed_text_edited", "normal_cdf", lambda d: d.__setitem__("subtitle", d["subtitle"].replace("seed 7", "seed 8")), "caught"),
    ("statistic_value_cast_to_float32", "ou_paths", lambda d: d["statistics"][0].__setitem__("value", float(np.float32(d["statistics"][0]["value"]))), "caught"),
    ("caveat_claiming_real_data_appended", "normal_cdf", lambda d: d["caveats"].append("These numbers are real market data."), "caught"),
    ("series_role_changed", "sequential_eprocess", lambda d: d["series"][0].__setitem__("role", "simulated_aggregate"), "caught"),
    ("path_names_say_scenario", "ou_paths", lambda d: [e.__setitem__("name", e["name"].replace("path ", "scenario ")) for e in d["series"] if e["id"].startswith("path_")], "caught"),
    ("y_scaled_by_5e-10_inside_tolerance", "normal_cdf", lambda d: _scale_y(d, 1 + 5e-10), "missed"),
    ("y_scaled_by_5e-9_outside_tolerance", "normal_cdf", lambda d: _scale_y(d, 1 + 5e-9), "caught"),
    ("x_grid_shifted_by_1e-6", "normal_cdf", lambda d: [e.__setitem__("x", [v + 1e-6 for v in e["x"]]) for e in d["series"]], "caught"),
    ("uncertainty_note_dropped", "normal_cdf", lambda d: d["uncertainty"][0].__setitem__("note", None), "caught"),
    ("statistic_unit_percent", "normal_cdf", lambda d: d["statistics"][0].__setitem__("unit", "percent"), "caught"),
    ("series_origin_flipped_to_analytical", "normal_density", _origin_flip, "caught"),
]


def _judge(key, mutator, monkeypatch):
    orig = registry.REGISTRY[key]["fn"]

    def wrapped(**p):
        d = orig(**p)
        mutator(d)
        return d
    monkeypatch.setitem(registry.REGISTRY[key], "fn", wrapped)
    p = registry.normalise(key, None)
    try:
        spec = registry.render(key, p)
    except Exception:
        return "caught"                                                                            # the spec validator refused it: also a catch
    return "caught" if not proof.compare(spec, registry.REGISTRY[key]["recompute"](p))["ok"] else "missed"


def test_the_mutant_set_has_at_least_twelve_members_and_none_is_one_of_round_2s_nine():
    assert len(MUT) == 22 and len({m[0] for m in MUT}) == 22
    from tests.test_verify_phase2_wave8r2_recompute import UNCOVERED
    assert not {m[0] for m in MUT} & {u[0] for u in UNCOVERED}


@pytest.mark.parametrize("name,key,mut,want", [m for m in MUT if m[3] == "caught"], ids=[m[0] for m in MUT if m[3] == "caught"])
def test_layer_1b_catches_this_new_mutant(monkeypatch, name, key, mut, want):
    assert _judge(key, mut, monkeypatch) == "caught"


@pytest.mark.parametrize("name,key,mut,want", [m for m in MUT if m[0] in ("legend_order_reversed", "table_row_order_reversed")], ids=["legend_order_reversed", "table_row_order_reversed"])
@pytest.mark.xfail(strict=True, reason="W8R3-ORDER: layer 1b compares series and statistics keyed by id, so the ORDER of the legend and of the table rows (which also fixes the colour of each line: viz.js assigns colours by position) is not proven by proof.compare; /api/viz/reproduce does catch a reordered spec (test_reproduce_refuses_a_reordered_spec)")
def test_layer_1b_should_catch_a_reordering(monkeypatch, name, key, mut, want):
    assert _judge(key, mut, monkeypatch) == "caught"


def test_a_perturbation_below_the_stated_tolerance_is_not_detected_by_design_control(monkeypatch):
    """Control that fixes the tolerance: 5e-10 relative passes, 5e-9 fails (RTOL 1e-9)."""
    m = {x[0]: x for x in MUT}
    assert _judge("normal_cdf", m["y_scaled_by_5e-10_inside_tolerance"][2], monkeypatch) == "missed"
    assert _judge("normal_cdf", m["y_scaled_by_5e-9_outside_tolerance"][2], monkeypatch) == "caught"


def test_every_new_mutant_really_changes_the_spec_control(monkeypatch):
    """Each mutant is a genuine change (so 'missed' is not an artefact of a no-op) and every unmutated builder passes (positive control)."""
    for name, key, mut, _ in MUT:
        clean = spec_of(key)
        d = copy.deepcopy(clean)
        mut(d)
        assert d != clean, name
    for key in KEYS:
        assert proof.prove(key, None)["ok"], key


def test_reproduce_refuses_a_reordered_spec():
    for key, f in (("normal_cdf", lambda s: s["series"].reverse()), ("ou_paths", lambda s: s["statistics"].reverse())):
        s = copy.deepcopy(spec_of(key))
        f(s)
        r = reproduce(s)
        assert r["reproduced"] is False, key


# ------------------------------------------------------------------------------------------------------------------------ (e) reproduce under 24 new tamper kinds
def _swap_band(s):
    for e in s["series"]:
        if e["lo"] is not None:
            e["lo"], e["hi"] = e["hi"], e["lo"]
            return


NEW_TAMPER = {  # name: (builder, mutator, expected category of the refusal)
    "series_id_renamed": ("ou_paths", lambda s: s["series"][0].__setitem__("id", "path_zz"), "invalid"),
    "series_name_renamed": ("normal_cdf", lambda s: s["series"][0].__setitem__("name", "analytical CDF"), "labels"),
    "origin_class_to_another_simulated_class": ("normal_cdf", lambda s: s["origin"].update({"class": "simulation_recovery"}), "invalid"),
    "origin_class_to_empirical_with_dataset": ("normal_cdf", lambda s: s["origin"].update({"class": "historical_descriptive", "data_source": "dataset", "dataset_id": "d"}), "invalid"),
    "origin_source_to_user_input": ("normal_cdf", lambda s: s["origin"].update({"data_source": "user_input"}), "invalid"),
    "origin_seed_added": ("normal_cdf", lambda s: s["origin"].update({"seed": 8}), "invalid"),
    "origin_as_of_added": ("normal_cdf", lambda s: s["origin"].update({"as_of": "1999-01-01"}), "invalid"),
    "origin_removed": ("normal_cdf", lambda s: s.pop("origin"), "invalid"),
    "annotation_value_shifted": ("sequential_eprocess", lambda s: s["annotations"][0].__setitem__("value", s["annotations"][0]["value"] + 1e-6), "numbers"),
    "annotation_label_changed": ("sequential_eprocess", lambda s: s["annotations"][0].__setitem__("label", "threshold"), "labels"),
    "band_lo_hi_swapped": ("normal_cdf", _swap_band, "invalid"),
    "y_cast_to_float32": ("normal_cdf", lambda s: s["series"][0].__setitem__("y", [float(np.float32(v)) for v in s["series"][0]["y"]]), "numbers"),
    "one_y_sign_flipped": ("ou_paths", lambda s: s["series"][1]["y"].__setitem__(5, -s["series"][1]["y"][5]), "numbers"),
    "series_truncated_by_one": ("ou_paths", lambda s: [e.__setitem__("y", e["y"][:-1]) or e.__setitem__("x", e["x"][:-1]) for e in s["series"]], "invalid"),
    "extra_series_appended": ("normal_cdf", lambda s: s["series"].append({**copy.deepcopy(s["series"][0]), "id": "extra"}), "invalid"),
    "statistic_key_renamed": ("normal_cdf", lambda s: s["statistics"][0].__setitem__("key", "ks"), "labels"),
    "uncertainty_level_edited": ("normal_cdf", lambda s: s["uncertainty"][0].__setitem__("level", 0.99), "numbers"),
    "axis_scale_set_to_log_on_signed_data": ("normal_cdf", lambda s: s["axes"]["y"].__setitem__("scale", "log"), "invalid"),
    "assumption_removed": ("normal_cdf", lambda s: s["assumptions"].pop(), "text"),
    "subtitle_with_bidi_and_nul": ("normal_cdf", lambda s: s.__setitem__("subtitle", "\u202e evil \u0000"), "invalid"),
    "unknown_top_level_field": ("normal_cdf", lambda s: s.__setitem__("extra", 1), "invalid"),
    "statistics_reversed": ("ou_paths", lambda s: s["statistics"].reverse(), None),
    "series_reversed": ("normal_cdf", lambda s: s["series"].reverse(), None),
    "statistic_value_edited_1e-9": ("ou_paths", lambda s: s["statistics"][0].__setitem__("value", s["statistics"][0]["value"] * (1 + 2e-9)), "numbers"),
}


@pytest.mark.parametrize("name", list(NEW_TAMPER))
def test_reproduce_refuses_this_new_tamper_and_names_the_reason_category(name):
    key, mut, cat = NEW_TAMPER[name]
    s = copy.deepcopy(spec_of(key))
    mut(s)
    r = reproduce(s)
    assert r["reproduced"] is False, (name, r)
    text = " ".join(r["reasons"])
    if cat == "invalid":
        assert "the spec is not valid" in text, (name, r)
    elif cat == "numbers":
        assert "numbers differ" in text, (name, r)
    elif cat == "labels":
        assert "labels, names or structure" in text, (name, r)
    elif cat == "text":
        assert "text or structure differs" in text, (name, r)


def test_number_edits_are_reported_as_numbers_and_label_edits_as_labels_not_the_other_way_round():
    n = reproduce(_edit("normal_cdf", lambda s: s["series"][0]["y"].__setitem__(3, s["series"][0]["y"][3] + 1e-6)))
    lab = reproduce(_edit("normal_cdf", lambda s: s["series"][0].__setitem__("name", "zzz")))
    assert any("numbers differ" in x for x in n["reasons"]) and not any("labels" in x for x in n["reasons"])
    assert any("labels, names or structure" in x for x in lab["reasons"]) and not any("numbers differ" in x for x in lab["reasons"])


def _edit(key, f):
    s = copy.deepcopy(spec_of(key))
    f(s)
    return s


# ------------------------------------------------------------------------------------------------------------------------ (f) exports
HOSTILE = ["=cmd|' /C calc'!A0", "+1+1", "-2+3", "@SUM(A1)", "\t=1", "\r\n=2", "line1\nline2", "\u202e\u2066x", "caf\u00e9, \u6f22\u5b57", "a\"b", "=HYPERLINK(\"http://e\")"]


@pytest.mark.parametrize("title", HOSTILE)
def test_csv_export_cannot_start_a_data_line_or_header_with_a_formula_even_if_the_title_is_hostile(title):
    s = copy.deepcopy(spec_of("normal_cdf"))
    s["title"] = title[:200]
    try:
        out = export.to_csv(s)
    except Exception:
        return                                                                                      # refused by the validator: also safe
    for line in out.splitlines():
        if line.startswith("#"):
            continue
        assert line[0] in '"-0123456789', repr(line[:40])
    rows = list(csv.reader(io.StringIO("\n".join(l for l in out.splitlines() if not l.startswith("#")))))
    assert len({len(r) for r in rows}) == 1                                                       # parseable: rectangular
    hdr = [l for l in out.splitlines() if l.startswith("#")]
    assert all("\n" not in l and "\r" not in l for l in hdr) and len(hdr) >= 5


def test_csv_header_lines_carry_origin_method_parameters_seed_and_as_of_and_numbers_equal_the_spec():
    for k in KEYS:
        s = spec_of(k)
        out = API.export({"builder": k, "params": {}, "format": "csv"})["content"]
        head = "\n".join(l for l in out.splitlines() if l.startswith("#"))
        assert s["origin"]["class"] in head and s["provenance"]["method_key"] in head and f"seed: {s['provenance']['seed']}" in head
        assert "request_hash" in head and any(p in head for p in s["parameters"])
        names, cols = export.csv_columns(s)
        rows = list(csv.reader(io.StringIO("\n".join(l for l in out.splitlines() if not l.startswith("#")))))
        assert rows[0][1:] == names[1:]
        for j, c in enumerate(cols):
            assert [float(r[j]) for r in rows[1:]] == c


def test_export_header_origin_lines_follow_the_spec_for_every_builder():
    for k in KEYS:
        s = spec_of(k)
        h = dict((a, b) for a, b in export_header(s))
        assert s["origin"]["class"] in " ".join(f"{a} {b}" for a, b in export_header(s))
        assert h.get("origin_class", s["origin"]["class"]) == s["origin"]["class"]


def test_the_server_json_export_round_trips_and_includes_the_origin():
    for k in KEYS:
        d = json.loads(API.export({"builder": k, "params": {}, "format": "json"})["content"])
        assert d["spec"]["origin"]["class"] == "synthetic_simulation"
        assert d["spec_hash"] == __import__("src.webapp.viz.spec", fromlist=["digest"]).digest(d["spec"])
