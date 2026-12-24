"""Wave 8 fixes after independent verification (V1-V18): the reproduce route (a spec is re-made from its own declared builder and parameters), parameter normalisation, the code closure, the origin of the
Alpha / ML Lab blocks, the canonical text of a saved specification, the origin words and the inherited origin of chart cards, the drawn y-axis title, tick labels and legends, and the replacement for
the verifier's snapshot assertions that described the defective state (those are superseded here, in a new file, never edited in place).

Browser tests run alone, one worker: ``python -m pytest tests/test_viz_wave8_fixes.py -q -o addopts=""``."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from src.webapp.api import ApiError
from src.webapp.viz import lint, proof, registry
from src.webapp.viz.spec import canonical, digest, export_header, validate
from src.webapp.viz_api import VizApi
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until
from tests.viz_helpers import post, start_app

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
API = VizApi()
KEYS = list(registry.REGISTRY)
MATH, SEQ = "[data-role=viz-math]", "[data-role=viz-sequential]"
PAGES = [("modelcompare", "viz-math", MATH, b) for b in ("ou_paths", "normal_density", "normal_cdf")] + [("evidence", "viz-sequential", SEQ, "sequential_eprocess")]


def spec_of(key, **params):
    return registry.render(key, registry.normalise(key, params or None))


# ------------------------------------------------------------------------------------------------------------------------------------ V3: the reproduce route
@pytest.mark.parametrize("key", KEYS)
def test_a_genuine_spec_is_reproduced_from_its_declared_builder_and_parameters(key):
    r = API.reproduce({"spec": spec_of(key, seed=4)})
    assert r["reproduced"] is True and r["reasons"] == [] and r["differs"] == []


def _edit(key, f):
    s = copy.deepcopy(spec_of(key))
    f(s)
    return s


TAMPERS = {
    "edited_number": lambda s: s["series"][0]["y"].__setitem__(3, s["series"][0]["y"][3] + 1e-9),
    "edited_statistic": lambda s: s["statistics"][0].__setitem__("value", s["statistics"][0]["value"] * 1.0001),
    "made_up_request_hash": lambda s: s["provenance"].__setitem__("request_hash", "0" * 64),
    "edited_parameter_echo": lambda s: s["parameters"].__setitem__("seed", s["parameters"]["seed"] + 1),
    "edited_unit": lambda s: s["axes"]["y"].__setitem__("unit", "percent"),
    "edited_assumption": lambda s: s["assumptions"].append("an extra assumption"),
}


@pytest.mark.parametrize("name", list(TAMPERS))
@pytest.mark.parametrize("key", ["normal_cdf", "sequential_eprocess"])
def test_a_tampered_spec_is_refused_by_reproduce_while_validate_only_checks_labelling(key, name):
    s = _edit(key, TAMPERS[name])
    r = API.reproduce({"spec": s})
    assert r["reproduced"] is False and (r["reasons"] or r["differs"]), name
    if name in ("edited_number", "edited_statistic"):
        assert any("numbers differ" in x for x in r["reasons"])
    if name == "made_up_request_hash":
        assert any("request_hash" in x for x in r["reasons"])


def test_reproduce_refuses_an_unknown_builder_an_invalid_spec_and_extra_fields():
    s = spec_of("normal_cdf")
    s["builder"] = "not_registered"
    assert API.reproduce({"spec": s})["reproduced"] is False
    assert API.reproduce({"spec": {"schema": "viz-spec/1"}})["reproduced"] is False
    with pytest.raises(ApiError):
        API.reproduce({"spec": spec_of("normal_cdf"), "builder": "normal_cdf"})


def test_a_different_code_closure_is_reported_as_a_code_change_not_as_edited_numbers(monkeypatch):
    s = spec_of("ou_paths")
    from src.webapp.viz import builders

    real = builders.simulate_ou
    monkeypatch.setattr(builders, "simulate_ou", lambda *a, **k: real(*a, **k))                 # same numbers, different code
    r = API.reproduce({"spec": s})
    assert r["reproduced"] is False and any("code identity differs" in x for x in r["reasons"]) and not any("numbers differ" in x for x in r["reasons"])


# ------------------------------------------------------------------------------------------------------------------------------------ V4, V6, V7, V8
def test_n_display_is_normalised_once_and_the_hash_and_the_echo_use_the_value_that_is_used():
    p = registry.normalise("ou_paths", {"n_paths": 10, "n_display": 12})
    assert p["n_display"] == 10
    s = registry.render("ou_paths", {"n_paths": 10, "n_display": 12})
    assert s["parameters"] == p and s["provenance"]["request_hash"] == digest({"builder": "ou_paths", "params": p})


def test_the_code_identity_names_its_call_closure_and_the_library_versions():
    ci = registry.code_identity("ou_paths")
    assert "src.probability.ou.simulate_ou" in ci["closure"] and any(c.startswith("lib.numpy") for c in ci["closure"]) and len(ci["closure_sha256"]) == 64
    ci2 = registry.code_identity("sequential_eprocess")
    assert "src.validation.sequential.betting_e_process" in ci2["closure"]
    assert ci["closure_sha256"] != ci2["closure_sha256"] and ci["source_sha256"] != ci2["source_sha256"]


def test_the_export_header_names_the_closure_the_axes_and_every_series():
    s = spec_of("normal_cdf")
    h = dict((k, v) for k, v in export_header(s) if k in ("code_closure", "axis_x", "axis_y"))
    assert "sha256:" in h["code_closure"] and "unit: probability" in h["axis_y"] and "scale: linear" in h["axis_x"]
    rows = [v for k, v in export_header(s) if k == "series"]
    assert len(rows) == len(s["series"]) and any("role: analytical | origin: analytical" in r for r in rows) and any("band: lo, hi" in r for r in rows)


def test_a_huge_integer_reaches_the_api_as_a_clean_refusal_without_an_exception_name():
    with pytest.raises(ApiError) as e:
        API.render({"builder": "ou_paths", "params": {"theta": 10 ** 400}})
    assert "OverflowError" not in str(e.value) and "between" in str(e.value)


def test_signed_zero_is_one_request():
    a = registry.render("ou_paths", {"x0": -0.0})
    assert a["parameters"]["x0"] == 0.0 and str(a["parameters"]["x0"]) == "0.0"


# ------------------------------------------------------------------------------------------------------------------------------------ V1: the proof states and checks semantics
def test_a_recomputation_that_states_no_semantics_fails_the_proof():
    key, p = "normal_cdf", registry.normalise("normal_cdf", None)
    spec = registry.render(key, p)
    rec = registry.REGISTRY[key]["recompute"](p)
    assert proof.compare(spec, rec)["ok"]
    rec2 = {k: v for k, v in rec.items() if k != "semantics"}
    r = proof.compare(spec, rec2)
    assert not r["ok"] and "no semantics" in r["problems"][0]


def test_every_registered_builder_passes_the_proof_with_semantics_counted():
    for k in KEYS:
        r = proof.prove(k, {"seed": 3})
        assert r["ok"] and r["numbers_compared"] > 20, (k, r["problems"])


# ------------------------------------------------------------------------------------------------------------------------------------ V2: origin of the lab blocks
def test_the_block_builders_declare_an_explicit_empty_origin_until_a_lab_stamps_one():
    import pandas as pd

    from src.webapp import alpha_ml_common as c

    blocks = [c.df_heatmap("t", pd.DataFrame([[1.0, 0.2], [0.2, 1.0]])), c.scatter("t", [1.0, 2.0], [1.0, 2.0]), c.histogram("t", [1.0, 2.0, 3.0]), c.ranges("t", ["a"], [0.0], [1.0])]
    assert all("origin" in b and b["origin"] is None for b in blocks)


def test_stamp_origin_follows_the_results_own_source_and_never_guesses():
    from src.webapp import alpha_ml_common as c

    def blocks():
        return [{"type": "heatmap", "title": "h", "origin": None}, {"type": "table", "title": "t"}, {"type": "histogram", "title": "x", "origin": None}]

    sim = c.stamp_origin(blocks(), "simulated", {"seed": 5})
    assert sim[0]["origin"] == {"class": "synthetic_simulation", "data_source": "simulator", "seed": 5} and "origin" not in sim[1]
    plat = c.stamp_origin(blocks(), "platform", {"seed": 5})
    assert plat[0]["origin"]["class"] == "historical_descriptive" and plat[0]["origin"]["dataset_id"] == c.PLATFORM_DATASET and plat[0]["origin"]["data_source"] == "dataset"
    assert c.stamp_origin(blocks(), "user_file", {})[0]["origin"] == {"class": "user_supplied", "data_source": "user_input"}
    assert c.stamp_origin(blocks(), "simulated", {})[0]["origin"] is None                          # a simulation without a seed in the request cannot be labelled truthfully
    assert c.stamp_origin(blocks(), "simulated", {"seed": True})[0]["origin"] is None
    assert c.stamp_origin(blocks(), "unknown_source", {"seed": 1})[0]["origin"] is None
    pre = [{"type": "scatter", "title": "s", "origin": {"class": "analytical", "data_source": "closed_form"}}]
    assert c.stamp_origin(pre, "simulated", {"seed": 1})[0]["origin"]["class"] == "analytical"       # a declared origin is never overwritten


# ------------------------------------------------------------------------------------------------------------------------------------ V16: canonical text
def test_the_reply_carries_the_servers_canonical_text_and_it_hashes_to_the_spec_hash():
    r = post_local("ou_paths")
    assert r["spec_canonical"] == canonical(r["spec"]) and digest(r["spec"]) == r["spec_hash"]
    assert digest(json.loads(r["spec_canonical"])) == r["spec_hash"]
    assert '"x0":2.0' in r["spec_canonical"] and '"steps":100' in r["spec_canonical"]             # a float keeps its ".0", an integer stays an integer


def post_local(key, **params):
    return API.render({"builder": key, "params": params})


# ------------------------------------------------------------------------------------------------------------------------------------ lint: true counts and the documented allowlist
# RETIRED in round 4 (premise changed, assertion not edited): counts 45 hits / 36 entries; replaced by tests/test_viz_wave8r4.py::test_the_static_tree_is_clean_with_the_true_counts_after_round_4
@pytest.mark.skip(reason="RETIRED round 4: counts 45 hits / 36 entries; replaced by tests/test_viz_wave8r4.py::test_the_static_tree_is_clean_with_the_true_counts_after_round_4")
def test_the_lint_counts_at_this_commit_are_the_ones_the_documentation_states():
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(encoding="utf-8"), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert bad == [] and stale == []
    assert (len(hits), len(lint.ALLOW)) == (45, 36), (len(hits), len(lint.ALLOW))
    assert "45 hits" in (ROOT / "docs" / "mathematical_visualisation.md").read_text(encoding="utf-8") and "36 allowlist entries" in (ROOT / "docs" / "mathematical_visualisation.md").read_text(encoding="utf-8")


def test_the_wave3_demonstration_generator_is_allowlisted_with_an_honest_reason():
    e = [x for x in lint.ALLOW if x[0] == "inference_foundations.js"]
    assert len(e) == 1 and "DEMONSTRATION INPUT" in e[0][2] and "not a research output" in e[0][2]
    assert "Load a synthetic example" in (STATIC / "inference_foundations.js").read_text(encoding="utf-8")        # the button that creates those rows says so


@pytest.mark.parametrize("code", ["const z = Math.expm1(v);", "const z = Math['exp'](v);", "const { exp } = Math;", "const m = Math; m.log(v);", "const z = v **= 2;", "const w = Math.PI * v;"])
def test_viz_js_may_use_only_the_layout_members_of_math(code):
    assert lint.scan_js(code + "\n", "viz.js")
    assert not lint.scan_js(code + "\n", "other.js")


@pytest.mark.parametrize("code", ["const a = Math.max(...ys), b = Math.min(...ys);", "const k = Math.round(w / 3) + Math.floor(h) + Math.ceil(q) + Math.abs(z);"])
def test_the_layout_members_are_allowed_in_viz_js(code):
    assert not lint.scan_js(code + "\n", "viz.js")


@pytest.mark.parametrize("code", ["const y = [0.1,\n 0.2,\n 0.3];", "const y = Array.from({ length: 9 }, (_, i) => 0.5 * i + 1);", "const d = JSON.parse(`[\n0.1,\n0.2,\n0.3\n]`);", "const y = '0.1 0.2 0.3'.split(' ').map(Number);",
                                  "const y = [Number('1'), Number('2'), Number('3')];", "const y = [+1, -2, 3.5, 4];", "const y = [x, 2, 3, 4];"])
def test_the_token_level_js_lint_flags_each_planted_form_with_its_line(code):
    assert lint.scan_js(code + "\n", "planted.js")


@pytest.mark.parametrize("code", ["const n = [1, 2];", "const m = Array.from({ length: n }, (_, i) => i);", "const s = 'a, b, c';", "const t = [x, 2].length;", "const u = Array.from({ length: n }, (_, i) => xs[i] * 2);"])
def test_the_token_level_js_lint_does_not_flag_ordinary_code(code):
    assert not lint.scan_js(code + "\n", "ordinary.js")


@pytest.mark.parametrize("src", ["def f():\n    y = (0.1, 0.2, 0.3)\n    return {'y': y}\n", "def f():\n    return {'z': [i * 0.5 + 1 for i in range(4)]}\n", "def f():\n    return dict(anything=[1.5, 2.5, 3.5])\n"])
def test_the_python_lint_flags_a_bound_tuple_a_literal_comprehension_and_any_key(src):
    assert lint.scan_py(src, "builders.py")


@pytest.mark.parametrize("src", ["def f(n, a):\n    t = [a * i for i in range(n)]\n    return {'y': t}\n", "def f():\n    return {'names': ['a', 'b', 'c'], 'version': 1}\n"])
def test_the_python_lint_does_not_flag_a_series_computed_from_data_or_text_lists(src):
    assert not lint.scan_py(src, "builders.py")


# ------------------------------------------------------------------------------------------------------------------------------------ static inventory (replaces the verifier's snapshot of the defective state)
def test_static_inventory_after_the_fix():
    sites = {f.name: len(re.findall(r"\bchartCard\(", f.read_text(encoding="utf-8"))) for f in STATIC.glob("*.js")}
    total = sum(n for k, n in sites.items() if n and k != "viz.js")
    assert total > 300
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "originBadge" in app and "data-origin-class" in app                                         # the default badge and the inherited origin are in the one shared function
    srv = (ROOT / "src" / "webapp" / "alpha_ml_common.py").read_text(encoding="utf-8")
    assert "def stamp_origin" in srv and srv.count('"origin": None') == 4


# ------------------------------------------------------------------------------------------------------------------------------------ the page
@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = start_app(tmp_path_factory)
    yield running
    running.stop()


def _open(browser, live, tab, role, builder, scheme="dark", width=1400, height=1000):  # noqa: F811
    ctx = browser.new_context(viewport={"width": width, "height": height}, color_scheme=scheme, device_scale_factor=1, accept_downloads=True)
    pg = ctx.new_page()
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    pg.evaluate("(s) => window.QL.setTheme(s)", scheme)
    if width < 700:
        pg.evaluate("(t) => window.QL.showTab(t)", tab)
    else:
        pg.click(f"#tab-{tab}")
    pg.wait_for_selector(f"[data-role={role}] [data-role=viz-figure]", timeout=60000)
    if builder != "sequential_eprocess":
        pg.select_option(f"[data-role={role}] select[data-key=builder]", builder)
    _wait_until(pg, f"(() => {{ const r = document.querySelector('[data-role={role}]'); const f = r.querySelector('[data-role=viz-figure]'); return !!f && f.dataset.builder === '{builder}' && !r.hasAttribute('aria-busy') && !!f.querySelector('svg.chart'); }})()", timeout=60.0)
    return pg


def test_the_owner_facing_words_map_every_class(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "normal_cdf")
    got = pg.evaluate("() => Object.fromEntries(['analytical','numerical','synthetic_simulation','simulation_recovery','historical_descriptive','retrospective_oos','user_supplied','live','nonsense'].map((c) => [c, window.QL.originWord(c)]))")
    assert got == {"analytical": "analytical", "numerical": "analytical", "synthetic_simulation": "synthetic", "simulation_recovery": "synthetic", "historical_descriptive": "empirical", "retrospective_oos": "empirical",
                   "user_supplied": "empirical", "live": "empirical", "nonsense": "unlabelled"}
    pg.context.close()


# RETIRED in round 4 (premise changed, assertion not edited): a mixed payload declares no class (premise); since round 4 it shows the weakest class with a mixed chip: tests/test_viz_wave8r4.py::test_declare_origin_mixture_weakest_class_unknown_part_and_clean_start and test_a_mixed_payload_shows_the_weakest_class_with_a_visible_mixed_chip
@pytest.mark.skip(reason="RETIRED round 4: a mixed payload declares no class (premise); since round 4 it shows the weakest class with a mixed chip: tests/test_viz_wave8r4.py::test_declare_origin_mixture_weakest_class_unknown_part_and_clean_start and test_a_mixed_payload_shows_the_weakest_class_with_a_visible_mixed_chip")
def test_a_chart_card_inherits_the_origin_its_payload_provenance_declares_and_a_mixed_payload_declares_none(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "normal_cdf")
    probe = """(p) => { const root = document.createElement('div'); document.body.appendChild(root); window.WS.provenance(root, p);
        const card = window.QL.chartCard(root, 'T', '', { draw: (b) => { b.textContent = 'x'; }, table: (b) => { b.textContent = 'x'; } }); const b = card.querySelector('[data-role=origin-badge]'); root.remove(); return b ? [b.textContent, b.dataset.origin] : null; }"""
    cases = [({"source": "simulated"}, ["synthetic", "synthetic_simulation"]), ({"source": "platform"}, ["empirical", "historical_descriptive"]), ({"source": "user_file"}, ["empirical", "user_supplied"]),
             ({"source": "downloaded"}, ["empirical", "historical_descriptive"]), ({"source": "simulated", "data_provenance": {"kind": "historical_observed"}}, ["empirical", "historical_descriptive"]),
             ({"source": "mixed"}, ["unlabelled", "unlabelled"]), ({"source": "platform", "sources": {"a": "platform", "b": "simulated"}}, ["unlabelled", "unlabelled"]),
             ({"source": "simulated", "data_provenance": {"kind": "calibrated_model"}}, ["unlabelled", "unlabelled"]), ({"source": "something_new"}, ["unlabelled", "unlabelled"])]
    for p, want in cases:
        assert pg.evaluate(probe, p) == want, p
    own = pg.evaluate("""() => { const root = document.createElement('div'); document.body.appendChild(root); const card = window.QL.chartCard(root, 'T', '', { origin: 'analytical', draw: (b) => { b.textContent = 'x'; }, table: (b) => { b.textContent = 'x'; } }); return card.querySelector('[data-role=origin-badge]').dataset.origin; }""")
    assert own == "analytical"
    pg.context.close()


def test_every_chart_card_at_rest_has_a_badge_and_the_census_is_recorded(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "normal_cdf")
    tabs = pg.evaluate("[...document.querySelectorAll('[id^=tab-]')].map(e => e.id.slice(4))")
    cards = declared = 0
    undeclared_pages = {}
    for t in tabs:
        pg.evaluate("(t) => window.QL.showTab(t)", t)
        pg.wait_for_timeout(1200)
        got = pg.evaluate("(t) => [...document.querySelectorAll('#view-' + t + ' .chartcard')].map((x) => { const b = x.querySelector('[data-role=origin-badge]'); return b ? b.dataset.origin : null; })", t)
        assert all(got), (t, got)                                                                      # every card has a badge: a class, or the visible "unlabelled"
        cards += len(got)
        declared += sum(1 for g in got if g != "unlabelled")
        if any(g == "unlabelled" for g in got):
            undeclared_pages[t] = sum(1 for g in got if g == "unlabelled")
    out = ROOT / "reports" / "viz"
    out.mkdir(parents=True, exist_ok=True)
    (out / "origin_census.json").write_text(json.dumps({"pages": len(tabs), "cards_at_rest": cards, "declared": declared, "unlabelled": cards - declared, "unlabelled_by_page": undeclared_pages}, indent=1) + "\n", encoding="utf-8")
    assert cards >= 3 and declared >= 2
    pg.context.close()


@pytest.mark.parametrize("width", [1400, 390])
@pytest.mark.parametrize("tab,role,root,builder", PAGES)
def test_the_y_axis_title_and_unit_are_drawn_and_no_label_leaves_the_chart_box(browser, live, tab, role, root, builder, width):  # noqa: F811
    pg = _open(browser, live, tab, role, builder, "light", width)
    spec = post(live, "/api/viz/render", {"builder": builder, "params": pg.evaluate("(r) => Object.fromEntries([...document.querySelectorAll(r + ' input[type=number]')].map((i) => [i.dataset.key, Number(i.value)]))", root)})["spec"]
    st = pg.evaluate("""(r) => { const el = document.querySelector(r + ' .ec-chart'), box = el.getBoundingClientRect();
        return { w: box.width, texts: [...el.querySelectorAll('svg text')].map((t) => { const q = t.getBoundingClientRect(); return { text: t.textContent, left: q.left - box.left, right: q.right - box.left }; }) }; }""", root)
    names = [t["text"] for t in st["texts"]]
    assert f"{spec['axes']['y']['label']} ({spec['axes']['y']['unit']})" in names and f"{spec['axes']['x']['label']} ({spec['axes']['x']['unit']})" in names
    assert [t["text"] for t in st["texts"] if t["right"] > st["w"] + 0.5 or t["left"] < -0.5] == []
    pg.context.close()


def test_the_ou_legend_folds_the_sample_paths_into_one_entry_and_the_threshold_is_not_a_status_colour(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "ou_paths")
    entries = pg.evaluate("(r) => [...document.querySelectorAll(r + ' .legend span')].map((s) => s.textContent)", MATH)
    assert len(entries) <= 4 and sum(1 for e in entries if e.startswith("simulated paths")) == 1, entries
    assert any("empirical mean" in e for e in entries) and any("analytical mean" in e for e in entries)
    pg.context.close()
    pg = _open(browser, live, "evidence", "viz-sequential", "sequential_eprocess")
    strokes = pg.evaluate("(r) => [...document.querySelectorAll(r + ' svg.chart path')].map((p) => (p.getAttribute('stroke') || '').toLowerCase())", SEQ)
    crit = pg.evaluate("() => getComputedStyle(document.documentElement).getPropertyValue('--crit').trim().toLowerCase()")
    assert crit and crit not in strokes
    pg.context.close()


@pytest.mark.parametrize("tab,role,root,builder", PAGES)
def test_the_page_saved_json_is_the_servers_canonical_text_and_rehashes(browser, live, tab, role, root, builder):  # noqa: F811
    pg = _open(browser, live, tab, role, builder)
    pg.click(f"{root} [data-role=viz-chart] button[aria-label='Save chart']")
    with pg.expect_download() as d:
        pg.click(f"{root} [data-role=viz-chart] .savemenu button:has-text('Save specification')")
    text = Path(d.value.path()).read_text(encoding="utf-8")
    doc = json.loads(text)
    assert digest(doc["spec"]) == doc["spec_hash"] and validate(doc["spec"])
    assert API.reproduce({"spec": doc["spec"]})["reproduced"] is True                                  # and the platform re-makes the very same figure from the file
    pg.context.close()


def test_a_figure_with_a_historical_series_inside_a_synthetic_one_is_not_drawn_by_viz_js(browser, live):  # noqa: F811
    pg = _open(browser, live, "modelcompare", "viz-math", "normal_cdf")
    reply = post(live, "/api/viz/render", {"builder": "normal_cdf", "params": {}})
    for e in reply["spec"]["series"]:
        if e["id"] == "analytical_cdf":
            e["origin"] = "historical_descriptive"
    res = pg.evaluate("""(reply) => { const h = document.createElement('div'); document.body.appendChild(h); window.QL.vizDraw(h, reply); return { err: (h.querySelector('[data-role=viz-error]') || {}).textContent || null, chart: !!h.querySelector('svg, canvas, .ec-chart') }; }""", reply)
    assert res["err"] and "mixes origin classes" in res["err"] and res["chart"] is False
    pg.context.close()
