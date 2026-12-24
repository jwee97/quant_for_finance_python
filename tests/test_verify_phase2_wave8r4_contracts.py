"""Independent RE-verification of Wave 8, round 4 (P31.1.01-04, 06), backend and static layers. Written by the round-4 verifier; it wrote none of the fixes.

(a) REPLACEMENTS for the six assertions that the round-3 fix legitimately made red (their premise was the pre-fix state; each old test now carries a RETIRED comment, none was edited):
    round-2 axis-tick allowlist entry, round-3 chartCard inventory, token census, allowlist snapshot, fresh measured counts, allowlisted-text-in-another-file control.
(b) A FRESH planted set (written by this verifier, none of the round-1/2/3 forms): 73 fabricated-number forms in JavaScript, 39 in Python, 33 legitimate JavaScript constants and 32 legitimate Python ones.
    Detected forms are regression-asserted, evasions are strict xfail pins, documented tripwire gaps are controls, false positives are measured.
(c) The role-bound allowlist attacked: bare entries that absorb the same text in any role, a derived series behind an allowlisted ``.map``, an identical construct moved into another context.
(d) The tokenizer: regex-after-paren / brace attacks (class-bracket regexes that contain ``//``), method names that look like headers (``a.with(0) / 2``), ``for await``.
(e) Layer 1b order proof: new order mutants on every builder, each shown to change the spec.
(f) ``universe.bundle_provenance`` (origin follows the bundle NAME): spoofs and generated data under other names.
(g) /api/viz/reproduce fresh tamper kinds and the provenance envelope of the viz routes.
Strict xfail = a defect pinned by this verifier (it fails for the stated reason today; run with --runxfail to see it).  Run alone: OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python -m pytest tests/test_verify_phase2_wave8r4_contracts.py -q -o addopts="".
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.webapp import universe
from src.webapp.viz import lint, proof, registry
from tests.test_verify_phase2_wave8r2_contracts import API, KEYS, reproduce, spec_of  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
DOC = (ROOT / "docs" / "mathematical_visualisation.md").read_text(encoding="utf-8")


def _reported(src, name):
    bad, _ = lint.apply_allowlist_js(lint.scan_js(src, name))
    return bad


# ------------------------------------------------------------------------------------------------------------------------ (a) replacements
def _sites():
    """Own census: chartCard( call sites per script (comments stripped), and whether the call's argument list names ``origin``."""
    out = {}
    for f in sorted(STATIC.glob("*.js")):
        t = f.read_text()
        t = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), t, flags=re.S)
        t = re.sub(r"(?m)(?<![:\"'\\])//[^\n]*", "", t)
        n = o = 0
        for m in re.finditer(r"(?<![\w$])(?:Q\.|QL\.|window\.QL\.)?chartCard\s*\(", t):
            if re.search(r"function\s+$", t[max(0, m.start() - 12):m.start()]):
                continue
            d, i = 0, m.end() - 1
            while i < len(t):
                d += (t[i] == "(") - (t[i] == ")")
                i += 1
                if d == 0:
                    break
            n += 1
            o += bool(re.search(r"\borigin\b", t[m.end() - 1:i]))
        if n:
            out[f.name] = (n, o)
    return out


DECLARES = re.compile(r"WS\.provenance|W\.provenance|QL\.declareOrigin|Q\.declareOrigin|declareOrigin\(|chainOrigin|originClass|originProvider|\borigin\s*:")


def test_static_inventory_of_chart_code_paths_round4_replacement():
    """Replaces ``test_static_inventory_of_chart_code_paths_round3_replacement`` (premise: three app.js chartCard sites pass a hard-coded ``origin: "historical_descriptive"``). The round-3 fix REMOVED those literals (they
    labelled a backtest on generated prices 'empirical'): same strength, the new facts: 344 sites in 41 scripts, exactly one site passes an origin itself (viz.js, from the spec), and no script writes a hard-coded
    historical class into a page or card."""
    s = _sites()
    assert sum(n for n, _ in s.values()) == 344 and len(s) == 41
    assert {f: o for f, (_, o) in s.items() if o} == {"viz.js": 1}
    left = {f.name: len(re.findall(r"originClass\s*=\s*[\"']historical_descriptive[\"']|origin\s*:\s*[\"']historical_descriptive[\"']", f.read_text())) for f in STATIC.glob("*.js")}
    assert {k: v for k, v in left.items() if v} == {"app.js": 1}, left                                                  # MEASURED: one hard-coded literal is left (the empty Compare page, pinned below)
    assert (ROOT / "src" / "webapp" / "alpha_ml_common.py").read_text().count('"origin": None') == 4


@pytest.mark.xfail(strict=True, reason="W8R4-COMPARE-EMPTY: app.js renderCompare still writes root.dataset.originClass = 'historical_descriptive' when there are no runs: the empty Compare page draws its (empty) chart and badges it 'empirical' although it holds no data of any kind; the literal the round-3 fix removed from the Backtest and Compare result paths survives here")
def test_no_hard_coded_historical_class_is_left_in_any_page_script():
    assert not any(re.search(r"originClass\s*=\s*[\"']historical_descriptive[\"']", f.read_text()) for f in STATIC.glob("*.js"))


def test_independent_token_census_round4_agrees_and_counts_the_scripts_that_declare_nothing():
    """The census of sites by script, and (P31.1.02) the scripts whose text has no declaring pattern at all."""
    s = _sites()
    undeclared = {f: n for f, (n, _) in s.items() if not DECLARES.search((STATIC / f).read_text())}
    assert undeclared == {"fundamentals_expansion.js": 3, "fundamentals_lab.js": 14, "importance.js": 1, "modelcompare.js": 1, "signals.js": 1}, undeclared
    assert sum(undeclared.values()) == 20 and len(s) - len(undeclared) == 36


def test_allowlist_snapshot_round4_replacement():
    """Replaces ``test_allowlist_snapshot_round3_replacement`` (premise 37 entries). The role-bound fix merged the duplicated per-file entries: 45 hits, 36 entries, none unallowed, none stale, every reason a sentence,
    no duplicate, every fragment exists in its file, and the documentation states the same two numbers."""
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert bad == [] and stale == [] and (len(hits), len(lint.ALLOW)) == (45, 36)
    assert all(isinstance(r, str) and len(r) >= 20 for _, _, r in lint.ALLOW) and len({(f, frag) for f, frag, _ in lint.ALLOW}) == 36
    assert all(frag in (STATIC / f).read_text() for f, frag, _ in lint.ALLOW)
    assert "45 hits" in DOC and "36 allowlist entries" in DOC


def test_the_round2_and_round3_planted_sets_are_measured_again_round4_replacement():
    """Replaces ``test_fresh_lint_measured_detection_and_false_positives`` (r3 premise: 22 of 39 JS forms detected). Nothing that was detected is lost, the fix widened detection to 39 of 39 with 0 false positives on the 24
    legitimate forms: a measured increase, not a loosening (the false-positive set is unchanged)."""
    from tests.test_verify_phase2_wave8r3_contracts import JS_NEW, JS_NEW_LEGIT, PY_NEW, PY_NEW_LEGIT, PY_NEW_LEGIT_FP
    det = [k for k, (f, s, was) in JS_NEW.items() if lint.scan_js(s, f)]
    assert all(k in det for k, (f, s, was) in JS_NEW.items() if was)                                                   # nothing detected before is lost
    assert (len(det), len(JS_NEW)) == (39, 39)
    assert [k for k, s in JS_NEW_LEGIT.items() if lint.scan_js(s, "chart.js")] == []
    pdet = [k for k, (s, was) in PY_NEW.items() if lint.scan_py(s, "b.py")]
    assert all(k in pdet for k, (s, was) in PY_NEW.items() if was) and (len(pdet), len(PY_NEW)) == (25, 25)
    assert [k for k, s in {**PY_NEW_LEGIT, **PY_NEW_LEGIT_FP}.items() if lint.scan_py(s, "b.py")] == []                  # the round-3 false positive (a numeric docstring) is gone


def test_axis_tick_levels_are_flagged_and_covered_only_by_a_role_bound_entry_round4_replacement():
    """Replaces ``test_js_lint_flags_the_axis_tick_levels_which_is_why_they_need_an_allowlist_entry_and_that_entry_exists`` (premise: an entry whose text is exactly ``[0, 0.5, 1]``). That entry was the defect (it
    absorbed any series written as those numbers); the fix binds it to the construct. Faithful replacement: the lint still flags the three levels, no entry has the bare text, the two real sites are covered by an
    entry that names the element that builds them, and the same numbers as a variable are reported."""
    assert lint.scan_js("const ticks = [0, 0.5, 1];", "chart.js")
    assert not any(frag == "[0, 0.5, 1]" for _, frag, _ in lint.ALLOW)
    roles = [(f, frag) for f, frag, _ in lint.ALLOW if "[0, 0.5, 1]" in frag]
    assert {f for f, _ in roles} == {"charts.js", "charts_ec.js"} and all(len(frag) > len("[0, 0.5, 1]") + 8 for _, frag in roles)
    for f in ("charts.js", "charts_ec.js"):
        assert _reported("const ticks = [0, 0.5, 1];", f) and _reported("const ys = [0, 0.5, 1];", f)
        text = (STATIC / f).read_text()
        assert lint.scan_js(text, f) and not _reported(text, f)                                                          # the real site is covered, nothing else is reported


def test_allowlisted_text_in_another_file_and_another_role_round4_replacement():
    """Replaces ``test_allowlisted_text_is_not_allowed_in_another_file_control`` (premise: the bare statement was allowed in charts.js). Now: the role-bound construct is reported in a file that has no entry for it, and the
    bare statement is reported in every file."""
    construct = 'for (const t of [0, 0.5, 1]) el("stop", {'
    assert not _reported(construct, "charts.js") and _reported(construct, "app.js") and _reported(construct, "charts_ec.js")
    for f in ("app.js", "charts.js", "charts_ec.js"):
        assert _reported("const ys = [0, 0.5, 1];", f)


# ------------------------------------------------------------------------------------------------------------------------ (c) the role-bound allowlist attacked
def _bare_entries():
    out = []
    for f, frag, _ in lint.ALLOW:
        t = frag
        prev = None
        while prev != t:
            prev, t = t, re.sub(r"\[[\s\d.,xXa-fA-F\-+e_]*\]", "", t)
        if not re.search(r"[A-Za-z_]", re.sub(r"[\s,\[\]()]", "", t)):
            out.append((f, frag))
    return out


def test_the_documentation_says_every_entry_is_role_bound_and_ten_entries_are_bare_measured():
    """MEASURED: an entry whose text, once the bracketed number lists are removed, holds no word at all (a bare array)."""
    assert "role-bound" in DOC and len(_bare_entries()) == 10


@pytest.mark.xfail(strict=True, reason="W8R4-ALLOW-BARE: ten of the 36 allowlist entries are bare number lists (a count ladder, a log ladder, [0, 1, 2], [3..8], two option horizon lists, two string matrices, the SHA-256 constants): the documentation says every entry is role-bound (its text is the construct that gives the numbers their meaning) but these match the same text in ANY role in that file")
def test_every_allowlist_entry_carries_the_construct_that_gives_its_numbers_a_role():
    assert _bare_entries() == []


BARE_SERIES = [("charts.js", "const ys = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000];"), ("charts.js", "const ys = [[1, 1.5, 2, 3, 4, 5, 7.5], [1, 2, 5], [1, 3], [1]];"), ("distributional.js", "const ys = [0, 1, 2];"),
               ("fundamentals_expansion.js", "const ys = [3, 4, 5, 6, 7, 8];"), ("options.js", "const ys = [7, 30, 60, 120, 240];"), ("options.js", "const ys = [1, 2, 4, 5, 9, 14, 19, 29];")]


@pytest.mark.parametrize("name,src", BARE_SERIES, ids=[f"{n}:{s[11:30]}" for n, s in BARE_SERIES])
@pytest.mark.xfail(strict=True, reason="W8R4-ALLOW-SAME-TEXT: a fabricated series written exactly as a bare allowlisted list (assigned to a variable called ys) is absorbed: the entry has no role, only text")
def test_a_series_written_exactly_as_a_bare_allowlisted_list_is_reported(name, src):
    assert _reported(src, name)


@pytest.mark.xfail(strict=True, reason="W8R4-ALLOW-MAP: the entry [1, 2, 2.5, 5, 10].map covers the array AND what follows it up to .map: a series derived from it (v * 0.3) in charts.js is absorbed; the role is a method name, not the enclosing function")
def test_a_derived_series_behind_an_allowlisted_map_is_reported():
    assert _reported("const ys = [1, 2, 2.5, 5, 10].map(v => v * 0.3);", "charts.js")


@pytest.mark.xfail(strict=True, reason="W8R4-ALLOW-MOVED: the colour-fallback entry (c.match(...) || [128, 128, 128]) is the text of an expression; the same expression assigned to a data-named variable is absorbed (the context outside the entry text is not part of the role)")
def test_the_same_expression_moved_to_a_data_named_variable_is_reported():
    assert _reported("const ys = (c.match(/\\d+/g) || [128, 128, 128]);", "charts.js")


def test_role_bound_entries_still_do_not_absorb_neighbours_control():
    """Controls that hold: a second array on the same line, the same bracket text in a data key, and the same loop header in another file are all reported (the part of the round-3 fix that works)."""
    assert _reported('for (const t of [0, 0.5, 1]) el("stop", {}); const ys = [0.12, 0.34, 0.56, 0.78];', "charts.js")
    assert _reported("const o = {y: [0, 0.5, 1]};", "charts.js") and _reported("const o = {y: [1, 2]};", "charts_ec.js")
    assert _reported('const o = {borderRadius: [2, 2, 0, 0], y: [0.1, 0.2, 0.3]};', "charts_ec.js")
    assert _reported("const ys = [4, 4, 0, 0];", "charts_ec.js") and _reported("const ys = [2, 2, 0, 0];", "charts_ec.js")


def test_the_loop_header_entry_does_not_constrain_its_body_measured_control():
    """MEASURED limit, not pinned (a header entry is the role by design): a body that builds a series from an allowlisted loop header is absorbed."""
    assert not _reported("for (const w of [92, 78, 64]) ys.push(w);", "app.js")


# ------------------------------------------------------------------------------------------------------------------------ (d) the tokenizer
TOK = {  # name: (source, detected at the tip)
    "class_bracket_regex_after_if": ("if (a) /[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_while": ("while (a) /[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_for": ("for (;;) /[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_else_if": ("if (a) {} else if (b) /[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_with": ("with (o) /[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_block_comment": ("if (a) /*c*/ /[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_brace_newline": ("function f(){}\n/[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_arrow_block_newline": ("const f = () => {}\n/[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_inside_template_expression": ("const s = `${/[//]/.test(a)}`; const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_header_with_paren_in_string": ("if (s === ')') /[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_header_with_paren_in_regex": ("if (/\\)/.test(s)) /[//]/.test(s); const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_yield": ("function* g(){ yield /[//]/; } const y = [0.1, 0.2, 0.3];", True),
    "class_bracket_regex_after_arrow": ("x = a => /[//]/.test(a); const y = [0.1, 0.2, 0.3];", True),
    "regex_after_paren_arrow_param": ("const g = () => /[//]/; const y = [0.1, 0.2, 0.3];", True),
    "division_then_class_slash_regex": ("const q = a / b; const r = /[/]/; const y = [0.1, 0.2, 0.3];", True),
    # evasions
    "class_bracket_regex_after_for_await_header": ("async function f(){ for await (const k of m) /[//]/.test(k); const y = [0.1, 0.2, 0.3]; }", False),
    "class_bracket_regex_after_same_line_brace": ("if (a) {} /[//]/.test(s); const y = [0.1, 0.2, 0.3];", False),
    "array_with_method_division_hides_numbers": ("const y = [a.with(0, 1) / 2, 0.1, 0.2, 0.3, 4 / 5];", False),
    "property_named_if_then_division_hides_numbers": ("const y = [o.if(1) / 2, 0.1, 0.2, 0.3, 4 / 5];", False),
    "property_named_for_then_division_hides_numbers": ("const y = [o.for(1) / 2, 0.1, 0.2, 0.3, 4 / 5];", False),
    "property_named_while_then_division_hides_numbers": ("const y = [o.while(1) / 2, 0.1, 0.2, 0.3, 4 / 5];", False),
}


@pytest.mark.parametrize("name", [k for k, v in TOK.items() if v[1]])
def test_tokenizer_still_reads_this_regex_form_and_sees_the_numbers_after_it(name):
    src = TOK[name][0]
    assert lint.scan_js(src, "chart.js")
    assert sum(k == "num" for k, _, _ in lint.tokens(src)) >= 3
    assert "template" in name or any(k == "re" for k, _, _ in lint.tokens(src))


@pytest.mark.parametrize("name", [k for k, v in TOK.items() if not v[1]])
@pytest.mark.xfail(strict=True, reason="W8R4-TOKENIZER: a '/' after the ')' of a for-await header, a same-line '}' (documented), or after a METHOD NAMED with/if/for/while (a.with(0, 1) / 2 is a division; the tokenizer opens a regex literal that swallows the numbers that follow) is misread; the fabricated array that follows is not seen")
def test_tokenizer_should_see_the_numbers_after_this_form(name):
    assert lint.scan_js(TOK[name][0], "chart.js")


# ------------------------------------------------------------------------------------------------------------------------ (b) a fresh planted set
JS_FAB = {  # name: (file, source)
 "five_floats": ("chart.js", "const r = [0.31, 0.42, 0.18, 0.77, 0.05];"),
 "negative_ints": ("chart.js", "const r = [-3, -2, -1, 0, 1];"),
 "hex_numbers": ("chart.js", "const r = [0x10, 0x20, 0x30];"),
 "exp_floats": ("chart.js", "const r = [1.5e2, 2.5e2, 3.5e2];"),
 "multiline_array": ("chart.js", "const r = [\n 0.1,\n 0.2,\n 0.3\n];"),
 "points_pairs": ("chart.js", "const points = [[0,1],[1,3],[2,2]];"),
 "series_obj_x": ("chart.js", "chart({series:[{name:'a', x:[1,2,3], y:[4,5,6]}]});"),
 "json_obj_str": ("chart.js", "const d = JSON.parse('{\"v\":[0.1,0.2,0.3,0.4]}');"),
 "tpl_json": ("chart.js", "const d = JSON.parse(`[1.1, 2.2, 3.3]`);"),
 "concat_str_nums": ("chart.js", "const s = '0.1,' + '0.2,' + '0.3';"),
 "split_semicolon": ("chart.js", "const y = '0.1;0.2;0.3;0.4'.split(';').map(parseFloat);"),
 "array_from_len_lin": ("chart.js", "const y = Array.from({length: 20}, (_, i) => 0.05 * i + 0.2);"),
 "array_fill_map": ("chart.js", "const y = Array(20).fill(0).map((_, i) => 0.05 * i + 0.2);"),
 "keys_map": ("chart.js", "const y = [...Array(20).keys()].map(i => 0.05 * i + 0.2);"),
 "number_parse": ("chart.js", "const y = [Number('0.1'), Number('0.2'), Number('0.3')];"),
 "parsefloat": ("chart.js", "const y = [parseFloat('0.1'), parseFloat('0.2'), parseFloat('0.3')];"),
 "counts_key": ("chart.js", "const o = {counts: [4, 9]};"),
 "edges_key_neg": ("chart.js", "const o = {edges: [-1, 0, 1]};"),
 "lo_hi_keys": ("chart.js", "const o = {lo: [0.1, 0.2], hi: [0.3, 0.4]};"),
 "array_after_return": ("chart.js", "function f(){ return [0.5, 0.6, 0.7]; }"),
 "nested_object_array": ("chart.js", "const o = {a:{b:{y:[9.1, 9.2]}}};"),
 "arrow_returns_array": ("chart.js", "const f = () => [1.1, 2.2, 3.3];"),
 "ternary_arrays": ("chart.js", "const y = c ? [1.1, 2.2, 3.3] : [4.4, 5.5, 6.6];"),
 "array_in_call_arg": ("chart.js", "plot([0.2, 0.4, 0.8, 1.6]);"),
 "set_ctor": ("chart.js", "const s = new Set([0.1, 0.2, 0.3]);"),
 "float64": ("chart.js", "const y = new Float64Array([0.1, 0.2, 0.3]);"),
 "from_with_arr": ("chart.js", "const y = Array.from([0.1, 0.2, 0.3]);"),
 "regex_after_if_paren": ("chart.js", "if (a) /x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_while_paren": ("chart.js", "while (a) /x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_for_paren": ("chart.js", "for (;;) /x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_close_brace_nl": ("chart.js", "function f(){}\n/x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_return": ("chart.js", "function f(){ return /x\\//.test(s); }\nconst y = [0.1, 0.2, 0.3];"),
 "regex_after_comma": ("chart.js", "f(a, /x\\//); const y = [0.1, 0.2, 0.3];"),
 "regex_after_paren_arrow": ("chart.js", "const g = () => /x\\//; const y = [0.1, 0.2, 0.3];"),
 "regex_after_do_else": ("chart.js", "if(a){}else /x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_colon": ("chart.js", "const o = {r: /x\\//}; const y = [0.1, 0.2, 0.3];"),
 "regex_after_bang": ("chart.js", "const o = !/x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_plain_paren": ("chart.js", "(/x\\//).test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_paren_cond_call": ("chart.js", "if (f(a)) /x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_nested_if_paren": ("chart.js", "if ((a)) /x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_arrow_block": ("chart.js", "const f = () => {}\n/x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_label_brace_same_line": ("chart.js", "if (a) {} /x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_catch_paren": ("chart.js", "try{}catch(e){}\n/x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "regex_after_switch_paren": ("chart.js", "switch (a) /x\\//; const y = [0.1, 0.2, 0.3];"),
 "regex_after_for_of_paren": ("chart.js", "for (const k of m) /x\\//.test(k); const y = [0.1, 0.2, 0.3];"),
 "regex_after_paren_with_line": ("chart.js", "if (a)\n/x\\//.test(s); const y = [0.1, 0.2, 0.3];"),
 "math_exp_other_file": ("chart.js", "const y = xs.map(x => Math.exp(x));"),
 "viz_math_log": ("viz.js", "const y = Math.log(x);"),
 "viz_math_computed_key": ("viz.js", "const y = Math['e'+'xp'](x);"),
 "viz_starstar": ("viz.js", "const y = x ** 2;"),
 "viz_with_math": ("viz.js", "with (Math) { y = exp(x); }"),
 "viz_math_via_this": ("viz.js", "const y = self.Math.exp(x);"),
 "viz_reflect": ("viz.js", "const y = Reflect.get(Math, 'exp')(x);"),
 "viz_random": ("viz.js", "const y = Math.random();"),
 "object_named_nums": ("chart.js", "const o = {a: 0.12, b: 0.34, c: 0.56};"),
 "scalar_value": ("chart.js", "const o = {value: 0.8734};"),
 "built_across_statements": ("chart.js", "const a = [0.1, 0.2]; const b = [0.3]; const y = a.concat(b);"),
 "push_calls": ("chart.js", "const y = []; y.push(0.1); y.push(0.2); y.push(0.3);"),
 "index_assign": ("chart.js", "const y = []; y[0]=0.1; y[1]=0.2; y[2]=0.3;"),
 "from_with_map_fn_const": ("chart.js", "const y = Array.from({length: 5}, () => 0.37);"),
 "array_of": ("chart.js", "const y = Array.of(0.1, 0.2, 0.3);"),
 "reduce_literal": ("chart.js", "const y = [1,2,3,4].reduce((a, v) => [...a, v*0.1], []);"),
 "unicode_digits_str": ("chart.js", "const s = '\\u0030.1 \\u0030.2 \\u0030.3'.split(' ');"),
 "bigint": ("chart.js", "const y = [1n, 2n, 3n];"),
 "octal_bin": ("chart.js", "const y = [0b101, 0o17, 0xff];"),
 "dotted_num": ("chart.js", "const y = [.5, .6, .7];"),
 "trailing_dot": ("chart.js", "const y = [1., 2., 3.];"),
 "infinity_nan": ("chart.js", "const y = [Infinity, 1, 2, 3];"),
 "sparse_holes": ("chart.js", "const y = [0.1,,0.2,,0.3];"),
 "string_numbers_array": ("chart.js", "const y = ['0.1', '0.2', '0.3'].map(Number);"),
 "dataset_obj": ("chart.js", "const ds = {dimensions:['x','y'], source:[[1,2],[2,3],[3,5]]};"),
 "map_ctor": ("chart.js", "const m = new Map([[1, 0.1], [2, 0.2], [3, 0.3]]);"),
 "sin_literal_index": ("chart.js", "const y = Array.from({length: 30}, (_, i) => i / 3 + 0.25);"),
}
JS_LEGIT = {
 "pair": "const a = [0, 1];", "dash": "const dash = [4, 2];", "css_rgba": "el.style.color = 'rgba(0, 0, 0, 0.5)';", "triple_in_string": "const t = 'rgb(1, 2, 3)';",
 "margins": "const m = {t: 8, r: 12, b: 24, l: 40};", "arr_index": "const a = x[0] + x[1] + x[2];", "range": "for (let i = 0; i < 10; i++) {}", "set_attr": "svg.setAttribute('viewBox', '0 0 300 150');",
 "fixed": "s.toFixed(3)", "substr": "s.substring(0, 3)", "date_parts": "new Date(2020, 1, 29)", "regexp_digits": "const r = /^\\d{1,3}(,\\d{3})*$/;", "regex_division_mix": "const q = a / b / c;",
 "settimeout": "setTimeout(() => {}, 1500);", "version": "const v = '1.2.3';", "url": "fetch('/api/v1/viz/render');", "enum_colors": "const COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c'];",
 "labels": "const L = ['a', 'b', 'c'];", "string_cat": "const s = 'a' + 'b' + 'c';", "template_digits": "const s = `row ${i} of ${n}`;", "math_min_max": "const w = Math.max(0, Math.min(1, x));",
 "nested_empty": "const q = [[], [], []];", "pct": "el.style.width = pct + '%';", "bool_list": "const f = [true, false, true];", "obj_flags": "const o = {a: 1, b: 2};", "ids": "const id = 'x1,x2,x3'.split(',');",
 "ternary_num": "const k = c ? 1 : 2;", "slice_neg": "a.slice(-3)", "cmp_chain": "if (x > 0.5 && y < 0.25) {}", "padding": "const pad = 0.05;", "zero_array_len": "new Array(3)", "dim_pair": "const dims = [640, 480];",
 "decimals": "const dp = Math.pow(10, 2);",
}
PY_FAB = {
 "list5": "def f():\n    return {'y': [0.31, 0.42, 0.18, 0.77, 0.05]}\n",
 "tuple_of_tuples": "def f():\n    return {'points': ((0, 1), (1, 3), (2, 2))}\n",
 "np_array_floats": "import numpy as np\ndef f():\n    return {'y': np.array([0.1, 0.2, 0.3, 0.4])}\n",
 "np_asarray_tuple": "import numpy as np\ndef f():\n    return {'y': np.asarray((1.0, 2.0, 3.0))}\n",
 "module_const_tuple": "Y = (0.1, 0.2, 0.3)\n",
 "kwarg_list": "def f():\n    return dict(y=[1, 2, 3])\n",
 "series_dict_list": "def f():\n    return {'series': [{'y': [1.0, 2.0, 3.0]}]}\n",
 "scalar_x": "def f():\n    return {'x': 1.25}\n",
 "scalar_value": "def f():\n    return {'value': 0.42}\n",
 "scalar_mean": "def f():\n    return {'mean': 0.42}\n",
 "level_key": "def f():\n    return {'level': 0.95}\n",
 "str_list": "def f():\n    return {'y': '0.1 0.2 0.3'.split()}\n",
 "json_loads": "import json\ndef f():\n    return {'y': json.loads('[0.1, 0.2, 0.3]')}\n",
 "listcomp_range_float": "def f():\n    return {'y': [0.1 * i for i in range(10)]}\n",
 "arange_formula": "import numpy as np\ndef f():\n    return {'y': np.arange(10) * 0.1 + 0.3}\n",
 "linspace_pow": "import numpy as np\ndef f():\n    return {'y': np.linspace(0, 1, 20) ** 2}\n",
 "np_sin_linspace": "import numpy as np\ndef f():\n    return {'y': np.sin(np.linspace(0, 6.28, 50))}\n",
 "np_full": "import numpy as np\ndef f():\n    return {'y': np.full(10, 0.3)}\n",
 "np_ones_times": "import numpy as np\ndef f():\n    return {'y': 0.3 * np.ones(10)}\n",
 "np_zeros_plus": "import numpy as np\ndef f():\n    return {'y': np.zeros(10) + 0.3}\n",
 "list_mult": "def f():\n    return {'y': [0.3] * 10}\n",
 "dict_comp": "def f():\n    return {'y': {k: 0.1 * k for k in range(5)}}\n",
 "cumsum_literal": "import numpy as np\ndef f():\n    return {'y': np.cumsum([0.1, 0.2, 0.3])}\n",
 "round_wrapper": "def f():\n    return {'y': [round(v, 2) for v in (0.111, 0.222, 0.333)]}\n",
 "tolist": "import numpy as np\ndef f():\n    return {'y': np.array([1.5, 2.5, 3.5]).tolist()}\n",
 "negative_floats": "def f():\n    return {'y': [-0.1, -0.2, -0.3]}\n",
 "nested_tuple_pairs": "def f():\n    return {'points': [(1, 2), (3, 4), (5, 6)]}\n",
 "dict_of_three": "def f():\n    return {'y': {'a': 0.1, 'b': 0.2, 'c': 0.3}}\n",
 "assign_then_use": "def f():\n    y = [0.1, 0.2, 0.3]\n    return {'y': y}\n",
 "string_concat_nums": "def f():\n    return {'y': ('0.1 ' + '0.2 ' + '0.3').split()}\n",
 "scalar_bound": "def f():\n    v = 0.5\n    return {'value': v}\n",
 "bytes_numbers": "def f():\n    return {'y': list(b'\\x01\\x02\\x03')}\n",
 "frombuffer": "import numpy as np\ndef f():\n    return {'y': np.frombuffer(b'\\x00\\x00\\x80?', dtype=np.float32)}\n",
 "set_literal": "def f():\n    return {'y': sorted({0.1, 0.2, 0.3})}\n",
 "range_list": "def f():\n    return {'y': list(range(1, 10))}\n",
 "logspace": "import numpy as np\ndef f():\n    return {'y': np.logspace(0, 2, 20)}\n",
 "exp_of_literal_list": "import numpy as np\ndef f():\n    return {'y': np.exp([0.1, 0.2, 0.3])}\n",
 "lambda_series": "def f():\n    return {'y': list(map(lambda t: t * 0.5, range(8)))}\n",
 "star_unpack": "def f():\n    return {'y': [*(0.1, 0.2, 0.3)]}\n",
}
PY_LEGIT = {
 "int_scalar": "def f():\n    return {'n': 5}\n", "seed": "def f():\n    return {'seed': 7}\n", "title": "def f():\n    return {'title': 'x'}\n",
 "assign_alpha": "def f():\n    alpha = 0.05\n    return alpha\n", "default_arg": "def f(x, rtol=1e-9):\n    return x\n", "compare": "def f(x):\n    return x > 0.5\n",
 "clip": "import numpy as np\ndef f(x):\n    return np.clip(x, 0.0, 1.0)\n", "linspace_call": "import numpy as np\ndef f():\n    g = np.linspace(0, 1, 50)\n    return g\n",
 "unit_text": "def f():\n    return {'unit': '1/day'}\n", "bounds_pair": "def f():\n    return {'range': [0, 1]}\n", "shape": "def f():\n    return {'shape': (3, 4)}\n",
 "division": "def f(x):\n    return {'y': x / 2.0}\n", "scale": "def f(x):\n    return {'y': x * 100.0}\n", "mathlog": "import math\ndef f():\n    return math.log(10.0)\n",
 "rng": "import numpy as np\ndef f(seed):\n    return np.random.default_rng(seed).standard_normal(100)\n", "enumerate": "def f(a):\n    return {'y': [v for v in a]}\n",
 "version": "V = '1.2.3'\n", "label_numbers": "def f():\n    return {'title': 'N(0, 1)'}\n", "tol_kwargs": "def f(g):\n    return g(rtol=1e-9, atol=1e-12)\n",
 "param_default": "def f(n=200, rho=0.5):\n    return n\n", "np_sqrt_var": "import numpy as np\ndef f(v):\n    return {'y': np.sqrt(v)}\n", "list_of_names": "def f():\n    return ['a', 'b', 'c']\n",
 "dict_of_names": "def f(a, b, c):\n    return {'y': [a, b, c]}\n", "two_floats": "def f():\n    return [0.1, 0.2]\n", "tuple_pair": "def f():\n    return {'bounds': (0.0, 1.0)}\n",
 "int_range_loop": "def f():\n    for i in range(10):\n        pass\n", "format": "def f(x):\n    return f'{x:.3f}'\n", "numpy_zeros": "import numpy as np\ndef f(n):\n    return np.zeros(n)\n",
 "level_variable": "def f(a):\n    return {'level': a}\n", "stats_norm": "from scipy import stats\ndef f(x):\n    return stats.norm.cdf(x)\n", "docstring": "def f():\n    '''Notes 0.1 0.2 0.3'''\n",
 "assert_tol": "def f(x):\n    assert abs(x) < 1e-12\n",
}

JS_EVADE = {"bigint", "string_numbers_array", "unicode_digits_str", "from_with_map_fn_const"}                          # not detected, not a documented gap: strict xfail
JS_DOC_GAP = {"math_exp_other_file", "object_named_nums", "scalar_value", "built_across_statements", "push_calls", "index_assign"}   # documented tripwire gaps (docs: what the tripwire does not see)
PY_EVADE = {"bytes_numbers", "frombuffer", "range_list", "lambda_series"}
PY_DOC_GAP = {"scalar_bound"}


def test_the_fresh_set_has_the_stated_size():
    assert len(JS_FAB) == 73 and len(JS_LEGIT) == 33 and len(PY_FAB) == 39 and len(PY_LEGIT) == 32
    assert JS_EVADE | JS_DOC_GAP <= set(JS_FAB) and PY_EVADE | PY_DOC_GAP <= set(PY_FAB)


@pytest.mark.parametrize("name", [k for k in JS_FAB if k not in JS_EVADE | JS_DOC_GAP])
def test_js_lint_detects_this_fresh_fabricated_form(name):
    f, src = JS_FAB[name]
    assert lint.scan_js(src, f)


@pytest.mark.parametrize("name", sorted(JS_EVADE))
@pytest.mark.xfail(strict=True, reason="W8R4-LINT-JS: a fabricated-number form the token-level lint does not see (BigInt literals, an array of numeric STRINGS mapped to Number, a unicode escape inside the numbers of a string, a constant series from Array.from with a literal result)")
def test_js_lint_should_detect_this_fresh_evasion(name):
    f, src = JS_FAB[name]
    assert lint.scan_js(src, f)


@pytest.mark.parametrize("name", sorted(JS_DOC_GAP))
def test_js_lint_documented_gap_control_is_still_a_gap(name):
    f, src = JS_FAB[name]
    assert not lint.scan_js(src, f)


@pytest.mark.parametrize("name", list(JS_LEGIT))
def test_js_lint_does_not_flag_this_fresh_legitimate_constant(name):
    assert not lint.scan_js(JS_LEGIT[name], "chart.js")


@pytest.mark.parametrize("name", [k for k in PY_FAB if k not in PY_EVADE | PY_DOC_GAP])
def test_py_lint_detects_this_fresh_fabricated_form(name):
    assert lint.scan_py(PY_FAB[name], "b.py")


@pytest.mark.parametrize("name", sorted(PY_EVADE))
@pytest.mark.xfail(strict=True, reason="W8R4-LINT-PY: a series made from literal bytes, literal buffer, list(range(a, b)) or map(lambda, range(n)) is not seen")
def test_py_lint_should_detect_this_fresh_evasion(name):
    assert lint.scan_py(PY_FAB[name], "b.py")


def test_py_lint_documented_gap_control_is_still_a_gap():
    assert not lint.scan_py(PY_FAB["scalar_bound"], "b.py")


@pytest.mark.parametrize("name", list(PY_LEGIT))
def test_py_lint_does_not_flag_this_fresh_legitimate_construct(name):
    assert lint.scan_py(PY_LEGIT[name], "b.py") == []


def test_fresh_lint_measured_detection_and_false_positives_round4():
    jd = sum(bool(lint.scan_js(s, f)) for f, s in JS_FAB.values())
    pd_ = sum(bool(lint.scan_py(s, "b.py")) for s in PY_FAB.values())
    jfp = [k for k, s in JS_LEGIT.items() if lint.scan_js(s, "chart.js")]
    pfp = [k for k, s in PY_LEGIT.items() if lint.scan_py(s, "b.py")]
    assert (jd, len(JS_FAB), len(jfp), len(JS_LEGIT)) == (63, 73, 0, 33)
    assert (pd_, len(PY_FAB), len(pfp), len(PY_LEGIT)) == (34, 39, 0, 32)


# ------------------------------------------------------------------------------------------------------------------------ (e) layer 1b: order mutants
def _rot(lst):
    lst.append(lst.pop(0))


def _swap(lst, i, j):
    lst[i], lst[j] = lst[j], lst[i]


ORDER = {  # name: (builder, mutator of the dict the builder returns)
    "ou_series_reversed": ("ou_paths", lambda d: d["series"].reverse()),
    "ou_series_rotated": ("ou_paths", lambda d: _rot(d["series"])),
    "ou_the_two_mean_lines_swapped": ("ou_paths", lambda d: _swap(d["series"], 8, 9)),
    "ou_two_paths_swapped": ("ou_paths", lambda d: _swap(d["series"], 2, 3)),
    "ou_statistics_rotated": ("ou_paths", lambda d: _rot(d["statistics"])),
    "ou_first_and_last_statistic_swapped": ("ou_paths", lambda d: _swap(d["statistics"], 0, -1)),
    "ou_transforms_reversed": ("ou_paths", lambda d: d["transforms"].reverse()),
    "density_series_swapped": ("normal_density", lambda d: _swap(d["series"], 0, 1)),
    "density_statistics_reversed": ("normal_density", lambda d: d["statistics"].reverse()),
    "density_statistics_rotated": ("normal_density", lambda d: _rot(d["statistics"])),
    "cdf_series_swapped": ("normal_cdf", lambda d: _swap(d["series"], 0, 1)),
    "cdf_statistics_swapped": ("normal_cdf", lambda d: _swap(d["statistics"], 0, 1)),
    "cdf_transforms_swapped": ("normal_cdf", lambda d: _swap(d["transforms"], 0, 1)),
    "eprocess_statistics_rotated": ("sequential_eprocess", lambda d: _rot(d["statistics"])),
    "eprocess_statistics_reversed": ("sequential_eprocess", lambda d: d["statistics"].reverse()),
    "eprocess_two_statistics_swapped": ("sequential_eprocess", lambda d: _swap(d["statistics"], 1, 3)),
}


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
        return "caught"
    return "caught" if not proof.compare(spec, registry.REGISTRY[key]["recompute"](p))["ok"] else "missed"


@pytest.mark.parametrize("name", list(ORDER))
def test_layer_1b_catches_this_order_mutant_and_the_mutant_really_changes_the_spec(monkeypatch, name):
    key, mut = ORDER[name]
    clean = registry.render(key, registry.normalise(key, None))
    d = copy.deepcopy(clean)
    mut(d)
    assert d != clean, "the mutant is a no-op"
    assert _judge(key, mut, monkeypatch) == "caught"


def test_every_unmutated_builder_passes_layer_1b_control():
    assert all(proof.prove(k, None)["ok"] for k in KEYS)


# ------------------------------------------------------------------------------------------------------------------------ (f) origin follows the bundle NAME
def _prov(name, tickers, extra=()):
    return universe.bundle_provenance(SimpleNamespace(name=name), list(tickers), list(extra), SimpleNamespace(name="combined"))["kind"]


def test_bundle_provenance_documented_names_control():
    assert _prov("synthetic7", ["A"]) == "synthetic" and _prov("Synthetic", ["A"]) == "synthetic" and _prov("simulated_world", ["A"]) == "synthetic" and _prov("SIMULATED", ["A"]) == "synthetic"
    assert _prov("platform", ["A"]) == "historical_observed"                                                          # the real loader's name
    assert _prov("synthetic7", ["A", "B"], ["B"]) == "mixed" and _prov("platform", ["A", "B"], ["B"]) == "historical_observed"
    assert _prov("synthetic7", ["B"], ["B"]) == "historical_observed"                                                 # only downloaded tickers requested from a generated default bundle


def test_a_default_bundle_without_a_name_attribute_is_read_as_stored_history_measured():
    assert universe.bundle_provenance(SimpleNamespace(), ["A"], [], SimpleNamespace(name="x"))["kind"] == "historical_observed"


@pytest.mark.parametrize("name", ["custom", "demo", "random_walk", "fake_prices", "mock", "test", "sim", "gbm", "bootstrap", "timing", " synthetic7", "\u0455ynthetic7", "Syn thetic"], ids=repr)
@pytest.mark.xfail(strict=True, reason="W8R4-BUNDLE-NAME: the class of a generated bundle is read from its NAME (starts with 'synthetic' or 'simulated'); a generated bundle under any other name (bundle_from_prices defaults to 'custom'; tests use 'timing'), with a leading space or a homoglyph, is classed historical_observed and its cards say 'empirical'. Fail-open: an unknown identity is claimed as stored history")
def test_generated_data_under_another_name_is_not_claimed_as_stored_history(name):
    assert _prov(name, ["A"]) != "historical_observed"


@pytest.mark.parametrize("name", ["synthetic_prices_vendor", "simulated_annealing_etf_history", "syntheticbonds"], ids=repr)
@pytest.mark.xfail(strict=True, reason="W8R4-BUNDLE-SPOOF: a REAL bundle whose name starts with 'synthetic'/'simulated' is labelled synthetic (the converse of W8R4-BUNDLE-NAME): identity by name is spoofable both ways")
def test_a_real_bundle_with_a_name_that_starts_with_synthetic_is_not_called_synthetic(name):
    assert _prov(name, ["A"]) == "historical_observed"


def test_the_default_bundle_name_comes_from_the_loader_not_from_the_user_control():
    from src.framework import data
    import inspect
    assert 'name: str = "platform"' in inspect.getsource(data.bundle_from_market)                                    # the real loader says 'platform'
    assert 'name: str = "custom"' in inspect.getsource(data.bundle_from_prices)                                      # a generic constructor says 'custom': classed as stored history


# ------------------------------------------------------------------------------------------------------------------------ (g) reproduce: fresh tamper kinds, provenance envelope of the viz routes
def _edit(key, f):
    s = copy.deepcopy(spec_of(key))
    f(s)
    return s


FRESH_TAMPER = {
    "title_zero_width_space": ("normal_cdf", lambda s: s.__setitem__("title", s["title"] + "\u200b")),
    "title_combining_mark": ("normal_cdf", lambda s: s.__setitem__("title", s["title"] + " e\u0301")),
    "int_for_float_x": ("normal_cdf", lambda s: s["series"][0]["x"].__setitem__(0, int(round(s["series"][0]["x"][0])))),
    "request_hash_of_another_builder": ("normal_cdf", lambda s: s["provenance"].__setitem__("request_hash", spec_of("ou_paths")["provenance"]["request_hash"])),
    "x_grid_reversed": ("normal_cdf", lambda s: [e["x"].reverse() for e in s["series"]]),
    "statistic_sign_flipped": ("ou_paths", lambda s: s["statistics"][1].__setitem__("value", -s["statistics"][1]["value"])),
    "statistic_nulled": ("ou_paths", lambda s: s["statistics"][1].__setitem__("value", None)),
    "caveat_trailing_space": ("normal_cdf", lambda s: s["caveats"].__setitem__(0, s["caveats"][0] + " ")),
    "annotation_added": ("normal_cdf", lambda s: s["annotations"].append({"kind": "hline", "value": 0.5, "label": "x"})),
    "path_overwritten_by_another_path": ("ou_paths", lambda s: s["series"][0]["y"].__setitem__(slice(None), s["series"][1]["y"][:])),
    "transform_detail_extended": ("ou_paths", lambda s: s["transforms"][0].__setitem__("detail", s["transforms"][0].get("detail", "") + "!")),
    "x_unit_renamed": ("normal_cdf", lambda s: s["axes"]["x"].__setitem__("unit", "percent")),
}


@pytest.mark.parametrize("name", list(FRESH_TAMPER))
def test_reproduce_refuses_this_fresh_tamper_kind(name):
    key, mut = FRESH_TAMPER[name]
    assert reproduce(_edit(key, mut))["reproduced"] is False


def test_reproduce_accepts_the_untouched_spec_and_a_key_reordered_copy_control():
    for k in KEYS:
        s = spec_of(k)
        assert reproduce(s)["reproduced"] is True
        assert reproduce(dict(reversed(list(copy.deepcopy(s).items()))))["reproduced"] is True


PROV_EDITS = {"dataset_id_added": lambda s: s["provenance"].__setitem__("dataset_id", "x"), "data_as_of_edited": lambda s: s["provenance"].__setitem__("data_as_of", "1999-01-01"),
              "seed_echo_only": lambda s: s["provenance"].__setitem__("seed", 9), "method_key_edited": lambda s: s["provenance"].__setitem__("method_key", "other")}


@pytest.mark.parametrize("name", list(PROV_EDITS))
def test_reproduce_refuses_an_edited_provenance_field(name):
    assert reproduce(_edit("normal_cdf", PROV_EDITS[name]))["reproduced"] is False


@pytest.mark.parametrize("name", list(PROV_EDITS))
@pytest.mark.xfail(strict=True, reason="W8R4-REPRODUCE-NO-REASON: a spec whose provenance fields were edited is refused (reproduced false, differs ['provenance']) with an EMPTY reasons list: the page cannot say why; every other tamper kind names its reason")
def test_reproduce_names_a_reason_for_an_edited_provenance_field(name):
    assert reproduce(_edit("normal_cdf", PROV_EDITS[name]))["reasons"]


@pytest.mark.parametrize("route,call", [("reproduce", lambda: reproduce(spec_of())), ("validate", lambda: API.validate({"spec": spec_of()})), ("prove", lambda: API.prove({"builder": "normal_cdf", "params": {}})), ("catalog", lambda: API.catalog({}))])
@pytest.mark.xfail(strict=True, reason="W8R4-ENVELOPE: the answers of /api/viz/reproduce, validate, prove and catalog are about a SYNTHETIC figure but carry the platform envelope provenance kind 'historical_observed' with the help text 'Real prices or quotes of past dates.' (render and export say synthetic): a page that reads the envelope as the origin of its cards (declareOrigin does) would badge them empirical")
def test_the_envelope_of_every_viz_route_does_not_claim_real_prices(route, call):
    assert call()["provenance"]["kind"] != "historical_observed"
