"""Independent verification of Wave 8 (P31.1.01-02, 04, 06 backend side; layers 3, 4, 5): origin enforcement through the spec validator, the API and a lying builder; exports parsed and the request hash
recomputed by the verifier; tamper behaviour; strict server-side parameters; cross-process determinism; the static lint attacked with planted series and mutants. Strict xfail = pinned defect."""

from __future__ import annotations

import copy
import csv
import hashlib
import inspect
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
from src.webapp.viz.spec import VizError, validate
from src.webapp.viz_api import VizApi

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
KEYS = list(registry.REGISTRY)
API = VizApi()


def own_digest(obj) -> str:
    """The verifier's own canonical hash: sorted keys, no whitespace, ASCII, no NaN."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")).hexdigest()


def spec_of(key="normal_cdf", **params):
    return registry.render(key, registry.normalise(key, params or None))


def invalid(spec) -> bool:
    return API.validate({"spec": spec})["valid"] is False


# ------------------------------------------------------------------------------------------------------------------------ (2) origin enforcement
def _mut(spec, f):
    s = copy.deepcopy(spec)
    f(s)
    return s


CONTRADICTIONS = {
    "no_origin": lambda s: s.pop("origin"),
    "empty_origin": lambda s: s.__setitem__("origin", {}),
    "origin_is_string": lambda s: s.__setitem__("origin", "synthetic_simulation"),
    "row_word_empirical": lambda s: s["origin"].__setitem__("class", "empirical"),
    "row_word_synthetic": lambda s: s["origin"].__setitem__("class", "synthetic"),
    "synthetic_data_labelled_historical": lambda s: s["origin"].__setitem__("class", "historical_descriptive"),
    "simulator_with_dataset_source_label": lambda s: s["origin"].__setitem__("data_source", "dataset"),
    "analytical_overlay_labelled_historical": lambda s: [e.__setitem__("origin", "historical_descriptive") for e in s["series"] if e["id"] == "analytical_cdf"],
    "simulation_without_seed": lambda s: s["provenance"].__setitem__("seed", None),
    "seed_is_bool": lambda s: s["provenance"].__setitem__("seed", True),
    "seed_negative": lambda s: s["provenance"].__setitem__("seed", -1),
    "unknown_top_field": lambda s: s.__setitem__("note", "x"),
    "series_origin_missing": lambda s: s["series"][0].pop("origin"),
    "series_origin_unknown_word": lambda s: s["series"][0].__setitem__("origin", "empirical"),
    "dataset_class_without_dataset": lambda s: (s["origin"].update({"class": "historical_descriptive", "data_source": "dataset"}), [e.__setitem__("origin", "historical_descriptive") for e in s["series"]]),
    "request_hash_malformed": lambda s: s["provenance"].__setitem__("request_hash", "abc"),
    "nan_in_series": lambda s: s["series"][0]["y"].__setitem__(0, float("nan")),
}


@pytest.mark.parametrize("name", list(CONTRADICTIONS))
def test_a_contradictory_or_unlabelled_spec_is_refused_by_the_api_validator(name):
    base = spec_of()
    assert API.validate({"spec": base})["valid"] is True                                    # control: the unmutated spec is valid
    assert invalid(_mut(base, CONTRADICTIONS[name]))


def test_a_builder_that_lies_about_its_origin_is_refused_at_render(monkeypatch):
    """Synthetic numbers relabelled as historical or empirical by a (buggy or hostile) builder body never leave render()."""
    real = builders.normal_cdf
    for cls, src in (("historical_descriptive", "simulator"), ("retrospective_oos", "simulator"), ("live", "simulator")):
        def fake(**kw):
            b = real(**kw)
            b["origin_class"] = cls
            return b
        monkeypatch.setitem(registry.REGISTRY["normal_cdf"], "fn", fake)
        with pytest.raises(VizError):
            registry.render("normal_cdf", registry.normalise("normal_cdf", None))


def test_a_builder_cannot_return_a_mixed_class_figure(monkeypatch):
    real = builders.normal_cdf

    def fake(**kw):
        b = real(**kw)
        b["series"][1]["origin"] = "retrospective_oos"
        return b
    monkeypatch.setitem(registry.REGISTRY["normal_cdf"], "fn", fake)
    with pytest.raises(VizError):
        registry.render("normal_cdf", registry.normalise("normal_cdf", None))


def test_the_validator_is_a_labelling_check_not_a_genuineness_check_control():
    """DOCUMENTED LIMIT: a spec with fabricated numbers, a made-up request hash and code identity but a consistent label is VALID. Genuineness comes only from prove() (layer 1)."""
    s = spec_of()
    s["provenance"]["request_hash"] = "0" * 64
    s["series"][0]["y"] = [min(1.0, v * 0.5) for v in s["series"][0]["y"]]
    assert API.validate({"spec": s})["valid"] is True
    assert not any(k == "request_hash" for k in ())                                       # nothing ties the hash to the parameters


def test_export_routes_cannot_be_given_an_origin_or_a_spec():
    for body in ({"builder": "normal_cdf", "params": {}, "format": "csv", "origin": "empirical"}, {"builder": "normal_cdf", "params": {}, "format": "csv", "spec": {}}):
        with pytest.raises(ApiError):
            API.export(body)
    with pytest.raises(ApiError):
        API.render({"builder": "normal_cdf", "params": {}, "origin": {"class": "empirical"}})


def test_every_registry_builder_is_origin_classed_and_exports_name_the_class():
    for k in KEYS:
        s = spec_of(k)
        assert s["origin"]["class"] == registry.REGISTRY[k]["origin"] == "synthetic_simulation"
        for fmt in ("csv", "json"):
            c = API.export({"builder": k, "params": {}, "format": fmt})["content"]
            assert "synthetic_simulation" in c


def test_static_inventory_of_chart_code_paths_without_an_origin_badge():
    """P31.1.02 'every chart card on every workspace page': count the chart-producing call sites outside the viz framework. Quantified, then pinned below."""
    sites = {}
    for f in sorted(STATIC.glob("*.js")):
        n = len(re.findall(r"\bchartCard\(", f.read_text()))
        if n and f.name != "viz.js":
            sites[f.name] = n
    total = sum(sites.values())
    with_origin_arg = sum(len(re.findall(r"chartCard\([^;]*origin", f.read_text())) for f in STATIC.glob("*.js") if f.name != "viz.js")
    assert total > 300 and with_origin_arg == 0, (total, with_origin_arg)                 # 340+ call sites, none passes an origin
    srv = (ROOT / "src" / "webapp" / "alpha_ml_common.py").read_text()
    assert srv.count('"type": "heatmap"') + srv.count('"type": "scatter"') + srv.count('"type": "histogram"') + srv.count('"type": "ranges"') == 4
    assert '"origin"' not in srv                                                           # the four server block builders emit no origin


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V2 (P31.1.01 acceptance: 'legacy blocks are served with origin unlabelled and flagged until migrated'; P31.1.02 'every chart card'): the four server block builders (heatmap, scatter, histogram, ranges) in alpha_ml_common.py never set an origin: every block they make is served unlabelled")
def test_server_block_builders_emit_an_origin():
    import pandas as pd
    from src.webapp import alpha_ml_common as c
    blocks = [c.df_heatmap("t", pd.DataFrame([[1.0, 0.2], [0.2, 1.0]])), c.scatter("t", [1.0, 2.0], [1.0, 2.0]), c.histogram("t", [1.0, 2.0, 3.0]), c.ranges("t", ["a"], [0.0], [1.0])]
    assert all("origin" in b for b in blocks)


# ------------------------------------------------------------------------------------------------------------------------ (3) exports and provenance
def parse_csv(text):
    lines = text.splitlines()
    head = {}
    for ln in lines:
        if ln.startswith("# "):
            k, _, v = ln[2:].partition(": ")
            head.setdefault(k, []).append(v)
    body = [ln for ln in lines if not ln.startswith("#")]
    rows = list(csv.reader(io.StringIO("\n".join(body))))
    return head, rows[0], [[float(x) for x in r] for r in rows[1:]]


@pytest.mark.parametrize("key", KEYS)
def test_csv_export_header_is_true_and_the_request_hash_recomputes(key):
    params = registry.normalise(key, {"seed": 11})
    out = API.export({"builder": key, "params": params, "format": "csv"})
    head, cols, rows = parse_csv(out["content"])
    spec = registry.render(key, params)
    assert head["origin"] == [spec["origin"]["class"]] and head["builder"] == [key] and head["seed"] == ["11"]
    assert head["request_hash"] == [own_digest({"builder": key, "params": params})]            # recomputed by the verifier
    src = inspect.getsource(registry.REGISTRY[key]["fn"])
    assert head["code_identity"] == [f"{key} v1 sha256:{hashlib.sha256(src.encode()).hexdigest()}"]
    assert json.loads(head["parameters"][0]) == params or key == "ou_paths"
    assert head["uncertainty"] and ("none declared" in head["uncertainty"][0] or "level" in head["uncertainty"][0])
    assert head["spec_hash"] == [own_digest(spec)] == [out["spec_hash"]]
    # numbers equal the spec to full precision
    want = [spec["series"][0]["x"]] + [c for e in spec["series"] for c in ([e["y"]] + ([e["lo"], e["hi"]] if e["lo"] else []))]
    assert len(cols) == len(want) and len(rows) == len(want[0])
    assert all(rows[i][j] == want[j][i] for j in range(len(want)) for i in range(len(rows)))


@pytest.mark.parametrize("key", KEYS)
def test_json_export_is_self_consistent_and_a_tampered_number_is_detectable_only_by_the_consumers_own_hash(key):
    out = API.export({"builder": key, "params": {"seed": 5}, "format": "json"})
    doc = json.loads(out["content"])
    assert own_digest(doc["spec"]) == doc["spec_hash"] == out["spec_hash"]
    tampered = copy.deepcopy(doc)
    tampered["spec"]["series"][-1]["y"][2] += 0.001
    assert own_digest(tampered["spec"]) != tampered["spec_hash"]                            # a consumer who rehashes sees it
    # the platform's own endpoints do not flag it: validate says valid, and no verify-export route exists
    assert API.validate({"spec": tampered["spec"]})["valid"] is True
    assert not any("verify" in r for r in list(API.get_routes()) + list(API.post_routes()))


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V3 (P31.1.04/P31.1.03 'provenance integrity'): nothing on the platform checks an exported or posted spec against its declared request hash / spec hash; /api/viz/validate returns valid for a spec whose numbers were edited. prove() takes (builder, params), not a spec")
def test_validate_flags_a_spec_whose_number_was_edited():
    s = spec_of()
    s["series"][0]["y"][3] = s["series"][0]["y"][3] * 0.5
    assert invalid(s)


def test_prove_of_a_posted_edited_spec_cannot_be_asked_through_the_api_control():
    with pytest.raises(ApiError):
        API.prove({"builder": "normal_cdf", "params": {}, "spec": {}})


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V4: spec.parameters echoes the CLAMPED n_display (min(n_display, n_paths)), so for n_paths=10, n_display=12 the request hash cannot be recomputed from the exported parameters (sha256 of {builder, params} differs from provenance.request_hash)")
def test_request_hash_recomputes_from_the_exported_parameters_for_every_valid_request():
    s = spec_of("ou_paths", n_paths=10, n_display=12)
    assert own_digest({"builder": "ou_paths", "params": s["parameters"]}) == s["provenance"]["request_hash"]


def test_request_hash_recomputes_for_the_other_requests_control():
    for k in ("normal_density", "normal_cdf", "sequential_eprocess"):
        s = spec_of(k)
        assert own_digest({"builder": k, "params": s["parameters"]}) == s["provenance"]["request_hash"]


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V5 (P31.1.04 'units'; unit labels in exports): the CSV export carries no axis units and no series roles/origins (only the x label and series ids); a reader of the file alone cannot tell probability from percent or a simulated from an analytical column")
def test_csv_export_states_the_axis_units():
    c = API.export({"builder": "normal_cdf", "params": {}, "format": "csv"})["content"]
    assert "probability" in c.split("\n\"value\"")[0]


def test_json_export_does_carry_units_control():
    d = json.loads(API.export({"builder": "normal_cdf", "params": {}, "format": "json"})["content"])
    assert d["spec"]["axes"]["y"]["unit"] == "probability"


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V6 (P31.1.04 'code identity'): provenance.code_identity is the sha256 of the BUILDER function's own source only; the library functions it calls (simulate_ou, betting_e_process) can change the numbers without changing the identity")
def test_code_identity_changes_when_the_library_code_the_builder_calls_changes(monkeypatch):
    before = registry.code_identity("ou_paths")
    real = builders.simulate_ou
    monkeypatch.setattr(builders, "simulate_ou", lambda *a, **k: real(*a, **k) * 1.01)
    changed = spec_of("ou_paths")
    assert changed["provenance"]["code_identity"] != before


# ------------------------------------------------------------------------------------------------------------------------ (6) strict server-side parameters
BAD = [
    {"seed": None}, {"seed": True}, {"seed": False}, {"seed": -1}, {"seed": 2 ** 31}, {"seed": 1.5}, {"seed": "7"}, {"seed": [7]}, {"seed": float("nan")}, {"seed": float("inf")},
    {"n_paths": 0}, {"n_paths": -5}, {"n_paths": 10 ** 9}, {"n_paths": 12.5}, {"n_paths": True}, {"n_paths": float("inf")}, {"steps": 10 ** 12}, {"n_display": 0}, {"n_display": 13},
    {"theta": 0}, {"theta": -1.0}, {"theta": float("nan")}, {"theta": float("-inf")}, {"theta": "1.0"}, {"theta": None}, {"sigma": 1e308}, {"unknown": 1},
]


@pytest.mark.parametrize("bad", BAD, ids=[repr(b) for b in BAD])
def test_the_server_refuses_invalid_parameters_with_a_400(bad):
    with pytest.raises(ApiError):
        API.render({"builder": "ou_paths", "params": bad})


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V7 (P31.1.06 'refused by the server'): a huge integer for a float parameter raises OverflowError inside normalise (not VizError); the API answers 400 only through the generic crash handler with the text 'the request could not be processed (OverflowError): int too large to convert to float (ref ...)'")
def test_a_huge_integer_is_a_clean_vizerror():
    with pytest.raises(VizError):
        registry.normalise("ou_paths", {"theta": 10 ** 400})


def test_unknown_builder_and_non_object_bodies_are_refused():
    for body in ({"builder": "nope", "params": {}}, {"builder": 1}, {"builder": "ou_paths", "params": [1]}, {"builder": "ou_paths", "params": {}, "x": 1}, {}):
        with pytest.raises(ApiError):
            API.render(body)


def test_catalog_schema_is_the_registry_and_matches_what_the_server_accepts():
    cat = API.catalog({})["builders"]
    assert [b["key"] for b in cat] == KEYS
    for b in cat:
        for p in b["params"]:
            assert registry.normalise(b["key"], {p["key"]: p["min"]})[p["key"]] == p["min"]
            assert registry.normalise(b["key"], {p["key"]: p["max"]})[p["key"]] == p["max"]
            with pytest.raises(VizError):
                registry.normalise(b["key"], {p["key"]: p["max"] + (1 if p["type"] == "int" else 1e-6 * max(1.0, abs(p["max"])))})
            with pytest.raises(VizError):
                registry.normalise(b["key"], {p["key"]: p["min"] - (1 if p["type"] == "int" else 1e-6 * max(1.0, abs(p["min"])))})
    with pytest.raises(ApiError):
        API.catalog({"x": 1})


def test_same_seed_same_hash_different_seed_different_data_and_hash():
    for k in KEYS:
        a, b, c = spec_of(k, seed=3), spec_of(k, seed=3), spec_of(k, seed=4)
        assert own_digest(a) == own_digest(b)
        assert a["provenance"]["request_hash"] != c["provenance"]["request_hash"]
        assert [s["y"] for s in a["series"]] != [s["y"] for s in c["series"]]


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V8 (minor): 0.0 and -0.0 are the same figure but get different request hashes (canonical JSON writes -0.0); a replayed request with a signed zero is not recognised as the same request")
def test_signed_zero_gives_the_same_request_hash():
    a, b = spec_of("ou_paths", x0=0.0), spec_of("ou_paths", x0=-0.0)
    assert a["provenance"]["request_hash"] == b["provenance"]["request_hash"]


SCRIPT = ("import json,sys;from src.webapp.viz import registry;from src.webapp.viz.spec import digest;"
          "print(json.dumps({k: digest(registry.render(k, registry.normalise(k, {'seed': 21}))) for k in registry.REGISTRY}))")


def test_two_processes_with_different_hash_seeds_and_thread_counts_give_identical_spec_hashes():
    outs = []
    for hs, thr in (("0", "1"), ("12345", "2")):
        env = {**os.environ, "PYTHONHASHSEED": hs, "OMP_NUM_THREADS": thr, "PYTHONPATH": str(ROOT)}
        outs.append(json.loads(subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, cwd=ROOT, env=env, timeout=300, check=True).stdout))
    here = {k: own_digest(spec_of(k, seed=21)) for k in KEYS}
    assert outs[0] == outs[1] == here


# ------------------------------------------------------------------------------------------------------------------------ (5) static lint
PLANTED = {
    "array_literal": "const y = [0.12, 0.31, 0.27, 0.44];",
    "object_literal_keyed": "const s = { values: [0.12, 0.31], xs: [1, 2] };",
    "json_in_template_one_line": "const d = JSON.parse(`{\"y\": [0.12, 0.31, 0.27]}`);",
    "string_split_numbers": "const y = \"0.12,0.31,0.27,0.44\".split(\",\").map(Number);",
    "number_calls": "const y = [Number('0.12'), Number('0.31'), Number('0.27')];",
    "multi_line_array": "const y = [0.12,\n  0.31,\n  0.27,\n  0.44];",
    "json_blob_multiline_template": "const d = JSON.parse(`{\n \"y\": [\n 0.12,\n 0.31,\n 0.27\n ]\n}`);",
    "arithmetic_of_literals_formula": "const y = Array.from({ length: 60 }, (_, i) => 0.37 * i + 2 + 0.01 * i * i);",
    "typed_array_fill": "const y = Float64Array.from([0.12, 0.31, 0.27]);",
}
DETECTED = ("array_literal", "object_literal_keyed", "json_in_template_one_line", "typed_array_fill")
MISSED = ("string_split_numbers", "number_calls", "multi_line_array", "json_blob_multiline_template", "arithmetic_of_literals_formula")


@pytest.mark.parametrize("name", DETECTED)
def test_lint_flags_the_planted_series_control(name):
    assert lint.scan_js(PLANTED[name], "planted.js")


@pytest.mark.parametrize("name", MISSED)
@pytest.mark.xfail(strict=True, reason="DEFECT W8-V9 (P31.1.03 'lint fails on a seeded hard-coded array'): the JS lint is a single-line regex for >=3 adjacent numeric literals; a series split over lines, built from strings / Number() calls, held in a multi-line JSON blob, or generated by a formula of literals passes it")
def test_lint_flags_this_other_form_of_planted_series(name):
    assert lint.scan_js(PLANTED[name], "planted.js")


def test_lint_flags_math_in_viz_js_for_listed_functions_control():
    src = (STATIC / "viz.js").read_text()
    assert lint.scan_js(src, "viz.js") == []
    for fn in ("exp", "log", "sqrt", "pow", "random"):
        assert lint.scan_js(src + f"\nconst z = ys.map((v) => Math.{fn}(v));", "viz.js"), fn
    assert lint.scan_js(src + "\nconst z = ys.map((v) => v ** 2);", "viz.js")


@pytest.mark.parametrize("expr", ["Math.expm1(v)", "Math.log1p(v)", "Math.sin(v)", "Math.tanh(v)", "Math.hypot(v, 1)", "Math.cbrt(v)", "(0, Math['exp'])(v)"])
@pytest.mark.xfail(strict=True, reason="DEFECT W8-V10 (P31.1.03 'viz.js forbids Math.* research computation'): the ban lists seven Math functions; expm1, log1p, trig/hyperbolic, hypot, cbrt, bracket access and plain arithmetic in a data path are not flagged")
def test_lint_flags_other_computation_added_to_viz_js(expr):
    src = (STATIC / "viz.js").read_text()
    assert lint.scan_js(src + f"\nconst z = ys.map((v) => {expr});", "viz.js")


def test_every_static_script_scan_at_the_tip_hits_and_unallowed_hits():
    """The allowlist as shipped (31 entries): list every hit and require that each is either allowlisted with a reason or fails. At e82262b one hit is NOT allowlisted (inference_foundations.js)."""
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert stale == []
    assert len(hits) == 33 and len(lint.ALLOW) == 31
    assert [(b["file"], b["line"]) for b in bad] == [("inference_foundations.js", 25)] or bad == []


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V11 (regression at the merge tip e82262b): tests/test_viz_lint.py::test_every_static_script_is_clean_or_allowlisted_with_a_reason FAILS: Wave 3's inference_foundations.js:25 (a client-side seeded generator of 200 x 4 demonstration loss rows with ** and gauss) is neither allowlisted nor removed; the merge was declared green without re-running the lint")
def test_no_unallowlisted_hit_remains():
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(), f.name)
    bad, _ = lint.apply_allowlist_js(hits)
    assert bad == []


def test_allowlisted_entries_are_not_hard_coded_research_outputs():
    """Sampling of ALL 31 allowlist entries by the verifier: each flagged line was read; the classes below are the only ones present and none holds a research OUTPUT (no result of any model, only axis ladders, colour channels,
    geometry, request settings and form defaults). Machine part: every allowlisted line sits in a file that is not a viz/figure builder, and none of the lines assigns to a data-bearing results key."""
    results_key = re.compile(r"\b(result|results|payload|resp|reply)\s*[:=]")
    for f, frag, why in lint.ALLOW:
        text = (STATIC / f).read_text()
        line = next((ln for ln in text.splitlines() if frag in ln), None)
        assert line is not None, (f, frag)
        assert why and len(why) > 20
        assert not results_key.search(line.split(frag)[0][-40:]), (f, frag)
    classes = " ".join(w for _, _, w in lint.ALLOW)
    assert "PRE-EXISTING" in classes                                                                # one entry (fundamentals_expansion.js) generates demonstration rows from a seeded LCG: flagged, input not output


def test_py_lint_flags_planted_numbers_in_a_builder_control():
    assert lint.scan_py("def f():\n    return {'y': [1.0, 2.0, 3.0]}\n", "x.py")
    assert lint.scan_py("def f():\n    return {'value': 0.5}\n", "x.py")
    assert not lint.scan_py("def f(a):\n    return {'y': a}\n", "x.py")


@pytest.mark.xfail(strict=True, reason="DEFECT W8-V12: the python lint only sees a literal directly under a data key; a literal bound to a variable first, a list built by a comprehension of constants, or a tuple under a non-listed key is not flagged")
@pytest.mark.parametrize("src", ["def f():\n    y = [0.1, 0.2, 0.3]\n    return {'y': y}\n", "def f():\n    return {'y': [0.1 * i for i in range(5)]}\n", "def f():\n    return {'coords': [0.1, 0.2, 0.3]}\n"])
def test_py_lint_flags_other_planted_forms(src):
    assert lint.scan_py(src, "x.py")


def test_an_analytical_overlay_labelled_with_the_figures_own_synthetic_class_is_accepted_control():
    """Conservative direction (a closed form called 'synthetic'): allowed by design, never upgrades the claim."""
    s = spec_of()
    for e in s["series"]:
        e["origin"] = "synthetic_simulation"
    assert API.validate({"spec": s})["valid"] is True
