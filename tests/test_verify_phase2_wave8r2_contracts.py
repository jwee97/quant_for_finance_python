"""Independent RE-verification of Wave 8, round 2 (P31.1.01-04), backend and static layers. Written by the round-2 verifier; it wrote none of the fixes.

(a) REPLACEMENTS for four round-1 assertions whose premise the fix round legitimately changed (the old assertions are retired in ``tests/test_verify_phase2_wave8_contracts.py`` with a comment pointing here):
    the static inventory of chart paths (premise: no origin anywhere), the allowlist snapshot (premise: 33 hits, 31 entries, one unallowed hit) and the pinned W8-V3 (premise: the platform has nothing that checks an edited spec;
    it now has ``/api/viz/reproduce``, which is attacked below with 22 tamper kinds).
(b) The static lint attacked: 24 fabricated-number patterns in JavaScript and 16 in Python (measured detection), 15 legitimate JavaScript constants and 6 Python ones (measured false positives), an honesty review of the allowlist,
    and the evasions that remain (strict xfail with the form that evades, so a later fix flips them).
(c) Canonical JSON, request-hash and parameter normalisation edge cases (signed zero, huge ints, NaN, booleans for ints, n_display > n_paths, saved JSON re-hashing) and export lines versus the displayed series.
(d) A census of ``chartCard`` call sites by token, independent of the implementer's regexes.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.webapp.api import ApiError
from src.webapp.viz import builders, export, lint, registry
from src.webapp.viz.spec import VizError, canonical, digest, export_header
from src.webapp.viz_api import VizApi

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
API = VizApi()
KEYS = list(registry.REGISTRY)


def spec_of(key="normal_cdf", **params):
    return registry.render(key, registry.normalise(key, params or None))


def reproduce(spec) -> dict:
    return API.reproduce({"spec": spec})


# ------------------------------------------------------------------------------------------------------------------------ (a) replacements of superseded round-1 assertions
def _chartcard_sites() -> dict:
    """{file: (call sites, sites whose argument list names `origin`)}: token-based, so a comment or a string cannot count; the definition and aliases are not call sites."""
    out = {}
    for f in sorted(STATIC.glob("*.js")):
        toks = lint.tokens(f.read_text())
        n = o = 0
        for i, (k, v, _) in enumerate(toks):
            if k == "id" and v == "chartCard" and i + 1 < len(toks) and toks[i + 1][1] == "(" and not (i and toks[i - 1][1] == "function"):
                depth, j, body = 0, i + 1, []
                while j < len(toks):
                    if toks[j][0] == "op" and toks[j][1] == "(":
                        depth += 1
                    elif toks[j][0] == "op" and toks[j][1] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    body.append(toks[j])
                    j += 1
                n += 1
                o += any(t[0] == "id" and t[1] == "origin" for t in body)
        if n:
            out[f.name] = (n, o)
    return out


def test_static_inventory_of_chart_code_paths_replacement():
    """Replaces ``test_static_inventory_of_chart_code_paths_without_an_origin_badge`` (premise 'no origin anywhere' was the defect W8-V2/V14; it is now false by design). The new premise is the TRUE state, quantified,
    so the remaining gap is a number that can be read and ratcheted: how many chartCard call sites declare an origin themselves."""
    sites = _chartcard_sites()
    total = sum(n for n, _ in sites.values())
    explicit = sum(o for _, o in sites.values())
    assert total == 341 and len(sites) == 41, (total, len(sites))
    assert explicit == 1 and [f for f, (_, o) in sites.items() if o] == ["viz.js"], "the framework's own figure is the only call site that passes an origin itself; every other card inherits or shows 'unlabelled'"
    blocks = (ROOT / "src" / "webapp" / "alpha_ml_common.py").read_text()
    assert blocks.count('"type": "heatmap"') + blocks.count('"type": "scatter"') + blocks.count('"type": "histogram"') + blocks.count('"type": "ranges"') == 4
    assert blocks.count('"origin": None') == 4                                           # the four server block builders now carry the key (None = legacy 'unlabelled', stamped by stamp_origin from Result.source)


def test_the_four_server_block_builders_carry_an_origin_key_and_stamping_is_truthful():
    import pandas as pd
    from src.webapp import alpha_ml_common as c
    df = pd.DataFrame([[1.0, 0.2], [0.2, 1.0]], index=["a", "b"], columns=["a", "b"])
    blocks = [c.df_heatmap("H", df), c.scatter("S", [1.0, 2.0, 3.0], [2.0, 1.0, 3.0]), c.histogram("Hi", [1.0, 2.0, 2.5, 3.0], bins=3), c.ranges("R", ["a", "b"], [0.0, 1.0], [1.0, 2.0], point=[0.5, 1.5])]
    assert all("origin" in b and b["origin"] is None for b in blocks)
    stamped = c.stamp_origin(copy.deepcopy(blocks), "simulated", {"seed": 5})
    assert all(b["origin"] == {"class": "synthetic_simulation", "data_source": "simulator", "seed": 5} for b in stamped)
    assert all(b["origin"] is None for b in c.stamp_origin(copy.deepcopy(blocks), "simulated", {}))                       # a simulation without a seed in the request stays unlabelled: nothing is guessed
    assert all(b["origin"] is None for b in c.stamp_origin(copy.deepcopy(blocks), "simulated", {"seed": True}))
    assert all(b["origin"] is None for b in c.stamp_origin(copy.deepcopy(blocks), "mystery", {"seed": 5}))
    plat = c.stamp_origin(copy.deepcopy(blocks), "platform", {})
    assert all(b["origin"]["class"] == "historical_descriptive" and b["origin"]["dataset_id"] for b in plat)
    typed = c.stamp_origin(copy.deepcopy(blocks), "user_file", {})
    assert all(b["origin"] == {"class": "user_supplied", "data_source": "user_input"} for b in typed)
    for b, s in zip(blocks, c.stamp_origin(copy.deepcopy(blocks), "simulated", {"seed": 5})):                 # the payload is unchanged apart from the origin key
        assert {k: v for k, v in s.items() if k != "origin"} == {k: v for k, v in b.items() if k != "origin"}


def test_allowlist_snapshot_replacement():
    """Replaces ``test_every_static_script_scan_at_the_tip_hits_and_unallowed_hits`` (premise 33 hits / 31 entries / one unallowlisted hit). The tip state: 36 hits, 34 entries, none unallowlisted, none stale."""
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert bad == [] and stale == []
    assert len(hits) == 36 and len(lint.ALLOW) == 34
    assert all(isinstance(r, str) and len(r) >= 20 for _, _, r in lint.ALLOW)
    assert len({(f, frag) for f, frag, _ in lint.ALLOW}) == len(lint.ALLOW)                  # no duplicate entry


# ------------------------------------------------------------------------------------------------------------------------ (a) W8-V3 replacement: the genuineness check is /api/viz/reproduce
def _t(f, key="ou_paths"):
    s = copy.deepcopy(spec_of(key))
    f(s)
    return s


def _flip(x):
    return x + (1e-6 if abs(x) < 1 else abs(x) * 1e-9)


TAMPER = {
    "edit_one_y_number": lambda s: s["series"][0]["y"].__setitem__(3, _flip(s["series"][0]["y"][3])),
    "edit_one_band_edge": lambda s: s["series"][-1]["hi"].__setitem__(2, _flip(s["series"][-1]["hi"][2])),
    "edit_a_statistic": lambda s: s["statistics"][0].__setitem__("value", s["statistics"][0]["value"] * 1.0000001),
    "edit_a_unit": lambda s: s["axes"]["y"].__setitem__("unit", "percent"),
    "edit_an_axis_label": lambda s: s["axes"]["y"].__setitem__("label", "Y"),
    "edit_the_seed": lambda s: s["provenance"].__setitem__("seed", 99),
    "edit_a_parameter_echo": lambda s: s["parameters"].__setitem__("theta", 1.6),
    "edit_the_request_hash": lambda s: s["provenance"].__setitem__("request_hash", "0" * 64),
    "edit_the_code_identity_source": lambda s: s["provenance"]["code_identity"].__setitem__("source_sha256", "1" * 64),
    "edit_the_closure_digest": lambda s: s["provenance"]["code_identity"].__setitem__("closure_sha256", "2" * 64),
    "edit_the_closure_member_list": lambda s: s["provenance"]["code_identity"]["closure"].append("x.y"),
    "edit_the_title": lambda s: s.__setitem__("title", "Other"),
    "edit_a_caveat": lambda s: s["caveats"].clear(),
    "edit_a_series_name": lambda s: s["series"][0].__setitem__("name", "zzz"),
    "edit_the_subtitle": lambda s: s.__setitem__("subtitle", "zzz"),
    "edit_an_uncertainty_note": lambda s: s["uncertainty"][0].__setitem__("note", "zzz"),
    "edit_data_as_of": lambda s: s["provenance"].__setitem__("data_as_of", "2020-01-01"),
    "edit_the_builder_to_another": lambda s: s.__setitem__("builder", "normal_cdf"),
    "edit_the_builder_to_unknown": lambda s: s.__setitem__("builder", "nope"),
    "edit_n_display_beyond_n_paths": lambda s: s["parameters"].__setitem__("n_display", 12),
    "delete_the_last_path": lambda s: (s["series"].pop(0), s["transforms"].clear()),
    "swap_two_series": lambda s: s["series"].__setitem__(slice(0, 2), [s["series"][1], s["series"][0]]),
}


def test_reproduce_accepts_the_untouched_spec_for_every_builder_control():
    for k in KEYS:
        r = reproduce(spec_of(k))
        assert r["reproduced"] is True and r["differs"] == [] and r["reasons"] == [], (k, r)


@pytest.mark.parametrize("name", list(TAMPER))
def test_reproduce_refuses_every_tampered_spec_that_validate_accepts_or_rejects(name):
    s = _t(TAMPER[name])
    r = reproduce(s)
    assert r["reproduced"] is False, (name, r)
    assert r["reasons"] or r["differs"]


def test_w8_v3_premise_replacement_validate_stays_a_labelling_check_and_reproduce_is_the_genuineness_check():
    """Replaces the strict-xfail W8-V3 (``validate`` must flag an edited number). Both round-1 tests could not pass together: the verifier's own control asserts ``validate`` accepts a consistent-labelled edit, by design, and
    the fixer documents it. The row text (P31.1.03/04) asks for a proof of every displayed number and provenance in exports, not that ``validate`` be the oracle; ``reproduce`` is."""
    s = _t(TAMPER["edit_one_y_number"])
    assert API.validate({"spec": s})["valid"] is True
    assert reproduce(s)["reproduced"] is False
    assert "series" in reproduce(s)["differs"]


def test_reproduce_distinguishes_edited_numbers_from_changed_platform_code(monkeypatch):
    old = spec_of("ou_paths")
    real = builders.simulate_ou
    monkeypatch.setattr(builders, "simulate_ou", lambda *a, **k: real(*a, **k) + 1e-3)
    r = reproduce(old)                                                                    # an OLD spec replayed after the library function was patched
    assert r["reproduced"] is False
    assert any("code identity differs" in x for x in r["reasons"]) and any("numbers differ" in x for x in r["reasons"]), r
    assert registry.code_identity("ou_paths")["closure_sha256"] != old["provenance"]["code_identity"]["closure_sha256"]
    monkeypatch.setattr(builders, "simulate_ou", real)
    assert reproduce(old)["reproduced"] is True                                           # restored: the same spec reproduces again


def test_a_spec_cannot_be_forged_by_declaring_a_cheaper_builder():
    """The reproduction uses the spec's OWN declared builder and parameters: declaring another builder or other parameters cannot make a different set of numbers pass."""
    a = spec_of("normal_cdf")
    forged = copy.deepcopy(spec_of("normal_cdf", n=60))
    forged["parameters"] = a["parameters"]                                                 # numbers of n=60, parameters of n=500
    forged["provenance"]["request_hash"] = a["provenance"]["request_hash"]
    assert reproduce(forged)["reproduced"] is False


@pytest.mark.parametrize("body", [{}, {"spec": None}, {"spec": []}, {"spec": {}}, {"spec": "x"}, {"spec": 1}])
def test_reproduce_fails_closed_on_non_specs(body):
    out = API.reproduce(body)
    assert out["reproduced"] is False and out["reasons"]


def test_reproduce_refuses_extra_body_keys():
    with pytest.raises(ApiError):
        API.reproduce({"spec": spec_of(), "builder": "normal_cdf"})


def test_the_server_json_export_rehashes_to_its_own_spec_hash_and_matches_the_display_precision():
    for k in KEYS:
        d = json.loads(API.export({"builder": k, "params": {}, "format": "json"})["content"])
        assert digest(d["spec"]) == d["spec_hash"]
        assert hashlib.sha256(json.dumps(d["spec"], sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()).hexdigest() == d["spec_hash"]


# ------------------------------------------------------------------------------------------------------------------------ (c) canonical JSON and parameters
def own_digest(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")).hexdigest()


@pytest.mark.parametrize("n_paths,n_display", [(10, 12), (10, 11), (10, 10), (11, 12), (500, 12)])
def test_request_hash_recomputes_from_the_exported_parameters_including_n_display_beyond_n_paths(n_paths, n_display):
    s = spec_of("ou_paths", n_paths=n_paths, n_display=n_display)
    assert s["parameters"]["n_display"] == min(n_paths, n_display)
    assert own_digest({"builder": "ou_paths", "params": s["parameters"]}) == s["provenance"]["request_hash"]
    assert len([x for x in s["series"] if x["id"].startswith("path_")]) == min(n_paths, n_display)


def test_signed_zero_and_integer_valued_floats_give_one_request_hash():
    a, b, c = spec_of("ou_paths", x0=0.0), spec_of("ou_paths", x0=-0.0), spec_of("ou_paths", x0=0)
    assert a["provenance"]["request_hash"] == b["provenance"]["request_hash"] == c["provenance"]["request_hash"]
    assert a["parameters"]["x0"] == 0.0 and math.copysign(1.0, a["parameters"]["x0"]) == 1.0 and math.copysign(1.0, b["parameters"]["x0"]) == 1.0
    assert spec_of("ou_paths", steps=100.0)["provenance"]["request_hash"] == spec_of("ou_paths", steps=100)["provenance"]["request_hash"]


@pytest.mark.parametrize("bad", [{"theta": 10 ** 400}, {"steps": 10 ** 400}, {"seed": 10 ** 400}, {"theta": True}, {"steps": True}, {"seed": False}, {"theta": float("nan")}, {"theta": float("inf")}, {"theta": -float("inf")},
                                 {"sigma": "1"}, {"sigma": None}, {"steps": 100.5}, {"seed": 2 ** 31}, {"seed": -1}, {"n_paths": 9}, {"n_paths": 2001}, {"n_display": 0}, {"n_display": 13}, {"nope": 1}, {"theta": [1]}, {"theta": {"a": 1}}])
def test_every_malformed_parameter_is_a_clean_vizerror_and_a_400_never_a_crash(bad):
    with pytest.raises(VizError):
        registry.normalise("ou_paths", bad)
    with pytest.raises(ApiError) as e:
        API.render({"builder": "ou_paths", "params": bad})
    assert "OverflowError" not in str(e.value) and "ref " not in str(e.value)


def test_nan_cannot_enter_a_spec_or_its_canonical_text():
    for v in (float("nan"), float("inf")):
        with pytest.raises(VizError):
            canonical({"a": v})
    assert canonical({"a": -0.0}) == '{"a":-0.0}' and canonical({"a": 2.0}) == '{"a":2.0}' and canonical({"a": 2}) == '{"a":2}' and canonical({"a": True}) == '{"a":true}'


def test_hash_and_code_identity_are_the_same_in_processes_with_different_hash_seeds():
    code = "import json; from src.webapp.viz import registry; s = registry.render('ou_paths', registry.normalise('ou_paths', None)); from src.webapp.viz.spec import digest; print(json.dumps([digest(s), s['provenance']['code_identity']['closure_sha256']]))"
    outs = []
    for hs in ("1", "4242"):
        env = {**os.environ, "PYTHONHASHSEED": hs, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(ROOT)}
        outs.append(json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env=env, timeout=120, check=True).stdout.strip().splitlines()[-1]))
    assert outs[0] == outs[1]
    assert outs[0][0] == digest(spec_of("ou_paths")) and outs[0][1] == spec_of("ou_paths")["provenance"]["code_identity"]["closure_sha256"]


def test_the_closure_covers_the_library_functions_each_builder_calls():
    names = {k: set(registry.code_identity(k)["closure"]) for k in KEYS}
    assert any("simulate_ou" in n for n in names["ou_paths"])
    assert any("betting_e_process" in n for n in names["sequential_eprocess"])
    assert any(n.startswith("lib.numpy") for n in names["normal_cdf"]) and any(n.startswith("lib.scipy") for n in names["normal_cdf"])


# ------------------------------------------------------------------------------------------------------------------------ export header lines versus displayed series (V5)
@pytest.mark.parametrize("key", KEYS)
def test_export_header_series_and_axis_lines_describe_exactly_the_series_and_axes_of_the_spec(key):
    s = spec_of(key)
    h = export_header(s)
    lines = [f"{k}: {v}" for k, v in h]
    series_lines = [v for k, v in h if k == "series"]
    assert len(series_lines) == len(s["series"])
    for e, line in zip(s["series"], series_lines):
        assert e["id"] in line and e["role"] in line and e["origin"] in line and (("band" in line) == (e["lo"] is not None))
    for ax in ("x", "y"):
        want = f"{s['axes'][ax]['label']} | unit: {s['axes'][ax]['unit']}"
        assert any(want in v or (s['axes'][ax]['label'] in v and s['axes'][ax]['unit'] in v) for k, v in h if k in ("x_axis", "y_axis", "axis_" + ax, "axes", ax)), (ax, h)
    csv_text = API.export({"builder": key, "params": {}, "format": "csv"})["content"]
    body = [l for l in csv_text.splitlines() if not l.startswith("#")]
    rows = list(csv.reader(io.StringIO("\n".join(body))))
    assert rows[0][0] == s["axes"]["x"]["label"] and len(rows) == len(s["series"][0]["x"]) + 1
    col = rows[0].index(s["series"][-1]["id"])
    assert [float(r[col]) for r in rows[1:]] == s["series"][-1]["y"]                      # full-precision numbers equal the payload exactly


def test_csv_comment_lines_cannot_inject_a_formula_and_columns_are_validated_identifiers():
    s = spec_of("normal_cdf")
    s["title"] = "=cmd|' /C calc'!A0"
    out = export.to_csv(s)
    first_cells = [l.split(",")[0] for l in out.splitlines()]
    assert all(c.startswith("#") or c.startswith('"') or re.match(r"^-?\d", c) for c in first_cells), first_cells[:5]
    ids = export.csv_columns(spec_of("ou_paths"))[0][1:]
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", c) for c in ids)                          # series ids are lower-case identifiers (spec.validate): a column header cannot start with = + - @


# ------------------------------------------------------------------------------------------------------------------------ (b) the static lint under attack
JS_FABRICATED = {  # name: (file, source, detected-by-the-shipped-lint)
    "multi_line_array": ("chart.js", "const ys = [\n 0.12,\n 0.34,\n 0.56,\n 0.78\n];\nQ.chartCard(h,{y:ys});", True),
    "number_ctor_elements": ("chart.js", "const ys = [Number('0.12'), Number('0.34'), Number('0.56')];", True),
    "json_blob_in_template": ("chart.js", "const d = JSON.parse(`{\"y\": [\n0.12, 0.34,\n 0.56]}`);", True),
    "array_from_formula": ("chart.js", "const ys = Array.from({length: 50}, (_, i) => 0.3 * i + 0.1);", True),
    "math_random_bracket_in_viz": ("viz.js", "const z = Math['random']();", True),
    "destructure_math_in_viz": ("viz.js", "const { exp } = Math; const ys = xs.map(x => exp(x));", True),
    "pow_operator_in_viz": ("viz.js", "const ys = xs.map(x => x ** 2);", True),
    "typed_array_ctor": ("chart.js", "const ys = new Float64Array([0.1, 0.25, 0.3, 0.5]);", True),
    "space_separated_string_split": ("chart.js", "const ys = '0.1 0.2 0.3 0.4'.split(' ').map(Number);", True),
    "numbers_under_data_key_two": ("chart.js", "Q.chartCard(h,{series:[{y:[0.1,0.2]},{y:[0.3,0.4]},{y:[0.5,0.6]}]});", True),
    "single_data_key_array": ("chart.js", "const o = {y: [0.1, 0.2]};", True),
    "leading_dot_numbers": ("chart.js", "const ys = [.5, .25, .125];", True),
    "array_nested_in_call": ("chart.js", "const ys = f([1.5, 2.5, 3.5]);", True),
    "template_numlist_split": ("chart.js", "const ys = `0.1,0.2,0.3`.split(',');", True),
    "after_a_quote_in_a_string": ("chart.js", "const s = \"it's\"; const ys = [0.1,0.2,0.3];", True),
    # evasions that remain
    "split_string_concatenation": ("chart.js", "const ys = ('0.12,' + '0.34,' + '0.56,' + '0.78').split(',').map(Number);", False),
    "array_of_pairs_under_a_neutral_key": ("chart.js", "const pts = [[0.1,0.2],[0.3,0.4],[0.5,0.6]];", False),
    "object_literal_series": ("chart.js", "const s = {a: 0.12, b: 0.34, c: 0.56, d: 0.78};", False),
    "fill_then_map_formula": ("chart.js", "const ys = Array(50).fill(0).map((_, i) => 0.3 * i + 0.1);", False),
    "keys_spread_formula": ("chart.js", "const ys = [...Array(50).keys()].map(i => i * 0.3 + 0.1);", False),
    "hex_literals": ("chart.js", "const ys = [0x1, 0x2, 0x3, 0x4];", False),
    "regex_literal_ending_in_double_slash_hides_the_rest_of_the_line": ("chart.js", "const r = /\\//; const ys = [0.1,0.2,0.3];", False),
    "scalar_result_under_a_neutral_key": ("chart.js", "const o = {value: 0.8734};", False),
    "math_exp_outside_viz_js": ("chart.js", "const ys = xs.map(x => Math.exp(-x));", False),
}
JS_LEGIT = {
    "axis_ticks_0_1": ("chart.js", "const ticks = {min: 0, max: 1};", False),
    "pi_constant": ("chart.js", "const TAU = 2 * Math.PI;", False),
    "seed_integer_in_request": ("chart.js", "const body = {builder: 'x', params: {seed: 7, n: 200}};", False),
    "css_pixel_sizes": ("chart.js", "el.style.width = '320px'; el.style.padding = '8px 12px';", False),
    "empty_state_text": ("chart.js", "el.textContent = 'No data yet. Press Run.';", False),
    "two_element_margin": ("chart.js", "const margin = [10, 20];", False),
    "index_lookups": ("chart.js", "const first = xs[0], second = xs[1], third = xs[2];", False),
    "rgba_string": ("chart.js", "const c = 'rgba(12, 34, 56, 0.5)';", False),
    "line_dash": ("chart.js", "ctx.setLineDash([4, 2]);", False),
    "viz_js_layout_math": ("viz.js", "const w = Math.max(10, Math.min(300, Math.round(a / 2)));", False),
    "inset_object": ("chart.js", "const m = {top: 8, right: 12, bottom: 24, left: 40};", False),
    "version_string": ("chart.js", "const v = '1.2.3.4';", False),
    "date_string": ("chart.js", "const d = '2024-01-02';", False),
    "hex_colour": ("chart.js", "const c = '#1a2b3c';", False),
    "three_tick_levels": ("chart.js", "const ticks = [0, 0.5, 1];", True),                  # a FALSE POSITIVE: three axis levels look like three data points (why the allowlist has such entries)
}
PY_FABRICATED = {
    "list_under_data_key": ("def f():\n    return {'y': [0.1, 0.2, 0.3, 0.4]}\n", True),
    "bound_to_a_variable_first": ("def f():\n    ys = [0.1, 0.2, 0.3]\n    return {'y': ys}\n", True),
    "comprehension_of_constants": ("def f():\n    return {'y': [0.1 * i for i in range(5)]}\n", True),
    "list_under_another_key": ("def f():\n    return {'foo': [0.1, 0.2, 0.3]}\n", True),
    "scalar_under_value": ("def f():\n    return {'value': 0.8734}\n", True),
    "scalar_as_keyword": ("def f():\n    return dict(y=0.3)\n", True),
    "scalar_under_a_neutral_key": ("def f():\n    return {'estimate': 0.8734}\n", False),
    "literal_list_wrapped_in_np_array": ("import numpy as np\ndef f():\n    return {'y': np.array([0.1, 0.2, 0.3])}\n", False),
    "tuple_concatenation": ("def f():\n    a = (0.1, 0.2)\n    b = (0.3, 0.4)\n    return {'y': list(a + b)}\n", False),
    "arange_formula": ("import numpy as np\ndef f():\n    return {'y': list(np.arange(5) * 0.3 + 0.1)}\n", False),
    "dict_comprehension": ("def f():\n    return {'y': {i: 0.1 * i for i in range(4)}}\n", False),
    "json_loads_of_a_literal": ("import json\ndef f():\n    return {'y': json.loads('[0.1, 0.2, 0.3]')}\n", False),
    "list_of_pairs": ("def f():\n    return {'y': [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]}\n", False),
    "numbers_in_a_nested_dict_under_another_key": ("def f():\n    return {'meta': {'z': 0.9, 'zz': 0.8, 'zzz': 0.7}}\n", False),
    "float_of_split_string": ("def f():\n    return {'y': [float(v) for v in '0.1 0.2 0.3'.split()]}\n", False),
    "scalar_bound_to_a_variable": ("def f():\n    v = 0.8734\n    return {'value': v}\n", False),
}
PY_LEGIT = {
    "computed_series": "import numpy as np\ndef f(x):\n    return {'y': list(np.exp(-x))}\n",
    "request_defaults": "def f(seed=7, n=100):\n    return {'seed': seed, 'n': n}\n",
    "label_text": "def f():\n    return {'label': 'time', 'unit': 'years'}\n",
    "constant_inside_an_expression": "import math\ndef f(a):\n    return {'y': math.log(10.0) * a}\n",
    "range_check": "def f(n):\n    if n < 5 or n > 2000:\n        raise ValueError\n    return {'n': n}\n",
    "assumption_text": "def f():\n    return {'assumptions': ['sd > 0', 'theta > 0']}\n",
}


def _js_hit(file, src):
    return bool(lint.scan_js(src, file))


@pytest.mark.parametrize("name", [k for k, v in JS_FABRICATED.items() if v[2]])
def test_js_lint_detects_this_fabricated_pattern(name):
    f, src, _ = JS_FABRICATED[name]
    assert _js_hit(f, src)


@pytest.mark.parametrize("name", [k for k, v in JS_FABRICATED.items() if not v[2]])
@pytest.mark.xfail(strict=True, reason="W8R2-LINT: a fabricated-number form the token-level lint does not see (the lint is declared a tripwire; layers 1 and 2 cover computed numbers)")
def test_js_lint_should_detect_this_evasion(name):
    f, src, _ = JS_FABRICATED[name]
    assert _js_hit(f, src)


@pytest.mark.parametrize("name", [k for k, v in JS_LEGIT.items() if not v[2]])
def test_js_lint_does_not_flag_this_legitimate_constant(name):
    f, src, _ = JS_LEGIT[name]
    assert not _js_hit(f, src)


def test_js_lint_flags_the_axis_tick_levels_which_is_why_they_need_an_allowlist_entry_and_that_entry_exists():
    assert _js_hit("chart.js", "const ticks = [0, 0.5, 1];")
    assert any(frag == "[0, 0.5, 1]" for _, frag, _ in lint.ALLOW)


def test_js_lint_measured_counts_so_that_a_change_is_visible():
    det = sum(_js_hit(f, s) for f, s, _ in JS_FABRICATED.values())
    miss = [k for k, (f, s, _) in JS_FABRICATED.items() if not _js_hit(f, s)]
    fp = [k for k, (f, s, _) in JS_LEGIT.items() if _js_hit(f, s)]
    assert (det, len(JS_FABRICATED), len(miss), len(fp), len(JS_LEGIT)) == (15, 24, 9, 1, 15), (det, miss, fp)


@pytest.mark.parametrize("name", [k for k, v in PY_FABRICATED.items() if v[1]])
def test_py_lint_detects_this_fabricated_pattern(name):
    assert lint.scan_py(PY_FABRICATED[name][0], "b.py")


@pytest.mark.parametrize("name", [k for k, v in PY_FABRICATED.items() if not v[1]])
@pytest.mark.xfail(strict=True, reason="W8R2-LINT-PY: a fabricated-number form the python lint does not see (a literal list wrapped in a call, pairs, a nested dict, a comprehension outside a list)")
def test_py_lint_should_detect_this_evasion(name):
    assert lint.scan_py(PY_FABRICATED[name][0], "b.py")


@pytest.mark.parametrize("name", list(PY_LEGIT))
def test_py_lint_does_not_flag_this_legitimate_construct(name):
    assert lint.scan_py(PY_LEGIT[name], "b.py") == []


def test_py_lint_measured_counts():
    det = sum(bool(lint.scan_py(s, "b.py")) for s, _ in PY_FABRICATED.values())
    assert (det, len(PY_FABRICATED)) == (6, 16), det


def test_the_real_server_builders_pass_the_python_lint_and_a_planted_series_in_them_does_not():
    src = (ROOT / "src" / "webapp" / "viz" / "builders.py").read_text()
    assert lint.scan_py(src, "builders.py") == []
    planted = src.replace('"statistics": [{"key": "ks_statistic"', '"statistics": [{"key": "ks_statistic", "unit_planted": 0, "y": [0.1, 0.2, 0.3]}, {"key": "ks_statistic"', 1)
    assert planted != src and lint.scan_py(planted, "builders.py")


def test_the_whole_static_tree_is_clean_after_the_allowlist_and_every_allowlist_file_exists():
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert bad == [] and stale == []
    for f, frag, _ in lint.ALLOW:
        assert (STATIC / f).is_file() and frag in (STATIC / f).read_text(), (f, frag)


def test_every_allowlist_entry_is_scoped_to_the_line_it_describes_control():
    """Each fragment appears on a line that the scan actually flags (so the entry suppresses something real)."""
    used = {f: [h["text"] for h in lint.scan_js((STATIC / f).read_text(), f)] for f in {f for f, _, _ in lint.ALLOW}}
    for f, frag, _ in lint.ALLOW:
        assert any(frag in t for t in used[f]), (f, frag)


@pytest.mark.xfail(strict=True, reason="W8R2-ALLOW: the allowlist matches by 'fragment present on a flagged line', and the scan reports one hit per (line, rule): a fabricated array placed on the SAME line as an allowlisted tick ladder is absorbed by the allowlist entry and never reaches review")
def test_a_fabricated_array_on_an_allowlisted_line_is_still_reported():
    line = "const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || 10 * mag; const ys = [0.12, 0.34, 0.56, 0.78];"
    hits = lint.scan_js(line, "charts.js")
    bad, _ = lint.apply_allowlist_js(hits)
    assert bad, "the planted series on an allowlisted line must be reported"


def test_allowlist_review_notes_are_recorded_by_the_verifier_control():
    """The 34 entries were each read against the file (round 2). Presentation constants (tick ladders, colour channels, gradient stops, border radii, dash patterns, hex offsets, skeleton widths, bar radii): honest.
    Request settings and form defaults (fallback horizons, holdouts, latency grid, example JSON texts, candidate sizes, exposures, correlation matrices): honest. Row index selectors (distributional.js, options.js): honest.
    Entries with an imprecise reason, recorded as limitations: datacontracts.js says 'quantile LEVELS' but the same flagged line also holds an invented example VALUES list [-0.02, 0.01, 0.04] for the contract validator form
    (the sample is labelled 'a fixed illustrative density' and is validator input, not a chart); fundamentals_expansion.js builds invented example returns from a seeded LCG (labelled 'the example is invented: replace it').
    inference_foundations.js:25 is an honest generator of demonstration INPUT, but the claim that 'the server reports its own origin' is incomplete: the posted rows are reported as user_provided (see the browser test)."""
    inf = [r for f, _, r in lint.ALLOW if f == "inference_foundations.js"]
    assert len(inf) == 1 and "DEMONSTRATION INPUT" in inf[0] and "not a research output" in inf[0]
    dc = [r for f, _, r in lint.ALLOW if f == "datacontracts.js"]
    assert len(dc) == 1 and "LEVELS" in dc[0]
    line = next(h["text"] for h in lint.scan_js((STATIC / "datacontracts.js").read_text(), "datacontracts.js") if "DistributionForecast" in h["text"])
    assert "values: [-0.02, 0.01, 0.04]" in line


def test_js_lint_regex_literal_blindness_contradicts_the_doc_claim():
    """lint.tokens documents that a regex literal 'degrades to operator tokens, which can only make the scan stricter, never blind'. A regex ending in ``//`` is tokenised as a line comment and hides the rest of the line."""
    toks = lint.tokens("const r = /https?:\\/\\//; const ys = [0.1, 0.2, 0.3];")
    assert not any(k == "num" for k, _, _ in toks), "the numbers after the regex literal are swallowed as a comment"
    assert lint.scan_js("const r = /https?:\\/\\//; const ys = [0.1, 0.2, 0.3];", "chart.js") == []
    assert lint.scan_js("const r = /https?:\\/\\//;\nconst ys = [0.1, 0.2, 0.3];", "chart.js")                    # on the next line it IS seen (control)
