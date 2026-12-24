"""Wave 8 round 4, after the fourth independent verification (new file: nothing in an earlier test file was edited).

What changed and is tested here:

* a universe's origin follows what its CREATOR recorded (``MarketBundle.data_origin``), never the bundle's name (fail closed: nothing recorded means ``unknown`` and the cards say "unlabelled");
* a payload that mixes generated and observed parts is shown as the weakest class present with a visible "mixed" chip (never a fourth badge word, never hidden);
* an empty Compare page and a payload that is not an object claim no class; a part of unknown origin is not read as absent;
* the envelope of every ``/api/viz`` route carries the figure's real class; the reproduce refusal of an edited provenance field gives a reason;
* a probability axis does not cut off numbers outside [0, 1];
* the lint: role-bound allowlist, tokenizer and detection blind spots of round 3.

The premises of three older assertions of mine changed (name-based provenance, 45 hits / 36 entries); they are marked RETIRED in their files and replaced here.

Browser tests run alone, one worker: ``python -m pytest tests/test_viz_wave8r4.py -q -o addopts=""``."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.framework.data import bundle_from_prices
from src.ml.datasets import data_provenance
from src.webapp.universe import bundle_provenance
from src.webapp.viz import lint
from tests.test_verify_phase2_wave8_browser import live, new_page  # noqa: F401
from tests.test_verify_phase2_wave8r2_browser import CENSUS_JS, click, show  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
DOC = (ROOT / "docs" / "mathematical_visualisation.md").read_text(encoding="utf-8")
THREE = {"analytical", "synthetic", "empirical"}


def _bundle(name, origin):
    return SimpleNamespace(name=name, data_origin=origin)


def _kind(default, tickers=("A",), extra=()):
    return bundle_provenance(default, list(tickers), list(extra), SimpleNamespace(name="combined"))["kind"]


# ------------------------------------------------------------------------------------------------------------------------------------ item 4: the creator's record, not the name
@pytest.mark.parametrize("name", ["custom", "demo", "test", "timing", " synthetic7", "\u0455ynthetic7", "Syn thetic", "platform", "synthetic_prices_vendor", "x"])
def test_a_generated_bundle_is_synthetic_whatever_its_name(name):
    assert _kind(_bundle(name, "generated")) == "synthetic"


@pytest.mark.parametrize("name", ["synthetic_prices_vendor", "simulated_annealing_etf_history", "syntheticbonds", "synthetic7", "Simulated"])
def test_a_stored_history_bundle_is_never_called_synthetic_because_of_its_name(name):
    assert _kind(_bundle(name, "stored_history")) == "historical_observed"


@pytest.mark.parametrize("name", ["platform", "synthetic7", "custom", ""])
def test_a_bundle_whose_creator_recorded_nothing_is_unknown_never_historical(name):
    assert _kind(_bundle(name, None)) == "unknown"
    assert bundle_provenance(SimpleNamespace(), ["A"], [], SimpleNamespace(name="x"))["kind"] == "unknown"


def test_downloaded_tickers_are_history_and_a_mixture_is_mixed():
    assert _kind(_bundle("g", "generated"), ["X", "Y"], ["X", "Y"]) == "historical_observed"
    assert _kind(_bundle("g", "generated"), ["A", "Y"], ["Y"]) == "mixed"
    assert _kind(_bundle("s", "stored_history"), ["A", "Y"], ["Y"]) == "historical_observed"


def test_the_creator_flag_is_set_by_the_loader_the_generators_and_the_test_fixture():
    import inspect

    from src.assets import bundles
    from src.framework import data
    from tests import ml_helpers

    assert 'data_origin="stored_history"' in inspect.getsource(data.load_default_bundle)
    assert 'data_origin="generated"' in inspect.getsource(bundles.multi_asset_demo_bundle)
    assert ml_helpers.make_bundle(n_assets=2, n=80, seed=3).data_origin == "generated"
    idx = pd.bdate_range("2020-01-01", periods=70)
    assert bundle_from_prices(pd.DataFrame({"A": range(1, 71)}, index=idx, dtype=float)).data_origin is None        # a generic constructor records nothing: unknown, not history
    assert bundle_from_prices(pd.DataFrame({"A": range(1, 71)}, index=idx, dtype=float), data_origin="generated").data_origin == "generated"


def test_the_noise_extension_of_a_bundle_is_generated():
    b = ml_bundle = __import__("tests.ml_helpers", fromlist=["make_bundle"]).make_bundle(n_assets=2, n=120, seed=1)
    assert b.data_origin == "generated" and ml_bundle.data_origin == "generated"


def test_the_ml_dataset_info_gives_the_same_answer_without_reading_a_name():
    assert data_provenance({"source": "platform", "data_origin": "generated"})["kind"] == "synthetic"
    assert data_provenance({"source": "platform", "data_origin": "stored_history"})["kind"] == "historical_observed"
    assert data_provenance({"source": "simulated"})["kind"] == "synthetic"
    assert data_provenance({"source": "platform"})["kind"] == "unknown"
    assert data_provenance({"source": "user", "info": {"data_provenance": {"kind": "mixed", "basis": "x"}}})["kind"] == "mixed"
    assert data_provenance(None)["kind"] == "unknown"


# ------------------------------------------------------------------------------------------------------------------------------------ items 5 and 6: the envelope and the reproduce reasons
def _api():
    from src.webapp.viz_api import VizApi

    return VizApi()


def test_every_viz_route_envelope_names_the_class_of_the_figure_it_is_about():
    from src.webapp.viz import registry

    api = _api()
    spec = registry.render("normal_cdf", registry.normalise("normal_cdf", None))
    bad = {"spec": {**spec, "origin": {"class": "nonsense", "data_source": "dataset"}}}
    replies = {"catalog": api.catalog({}), "validate": api.validate({"spec": spec}), "prove": api.prove({"builder": "normal_cdf", "params": {}}), "reproduce": api.reproduce({"spec": spec}),
               "render": api.render({"builder": "normal_cdf", "params": {}}), "export": api.export({"builder": "normal_cdf", "params": {}, "format": "json"})}
    for route, r in replies.items():
        assert r["provenance"]["kind"] == "synthetic", (route, r["provenance"])
        assert "Real prices" not in str(r["provenance"]), route
    assert api.validate(bad)["provenance"]["kind"] == "mixed"                                         # an unreadable origin class is not a claim of real prices: it reads as undeclared
    assert api.reproduce(bad)["provenance"]["kind"] == "mixed"


@pytest.mark.parametrize("field,edit", [("dataset_id", lambda p: p.__setitem__("dataset_id", "x")), ("data_as_of", lambda p: p.__setitem__("data_as_of", "1999-01-01")),
                                        ("seed", lambda p: p.__setitem__("seed", 9)), ("method_key", lambda p: p.__setitem__("method_key", "other"))])
def test_reproduce_names_the_provenance_field_that_was_edited(field, edit):
    import copy

    from src.webapp.viz import registry

    spec = copy.deepcopy(registry.render("normal_cdf", registry.normalise("normal_cdf", None)))
    edit(spec["provenance"])
    r = _api().reproduce({"spec": spec})
    assert r["reproduced"] is False and r["reasons"] and any(field in x for x in r["reasons"]), r


# ------------------------------------------------------------------------------------------------------------------------------------ item 9: lint
def _reported(src, name):
    bad, _ = lint.apply_allowlist_js(lint.scan_js(src, name))
    return bad


def test_the_static_tree_is_clean_with_the_true_counts_after_round_4():
    """Replaces the counts of round 3 (45 hits, 36 entries): the widened detection finds three more sites (four request keys as strings mapped to Number), each with a role-bound entry."""
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert bad == [] and stale == [] and (len(hits), len(lint.ALLOW)) == (48, 39)
    assert all(frag in (STATIC / f).read_text() for f, frag, _ in lint.ALLOW)
    assert "48 hits" in DOC and "39 allowlist entries" in DOC


def test_no_allowlist_entry_is_a_bare_list_of_numbers_and_the_documentation_says_so():
    bare = []
    for f, frag, _ in lint.ALLOW:
        t, prev = frag, None
        while prev != t:
            prev, t = t, re.sub(r"\[[\s\d.,xXa-fA-F\-+e_]*\]", "", t)
        if not re.search(r"[A-Za-z_]", re.sub(r"[\s,\[\]()]", "", t)):
            bare.append((f, frag))
    assert bare == []
    assert "no allowlist entry is a bare list of numbers" in DOC


@pytest.mark.parametrize("src,name", [("const ys = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000];", "charts.js"), ("const ys = [0, 1, 2];", "distributional.js"), ("const ys = [7, 30, 60, 120, 240];", "options.js"),
                                      ("const H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372];", "workspaces.js"), ("const ys = [1, 2, 2.5, 5, 10].map(v => v * 0.3);", "charts.js"),
                                      ("const ys = (c.match(/\\d+/g) || [128, 128, 128]);", "charts_ec.js"), ('const o = ["gamma", "x", "area", "[[1,0,0],[0,1,0],[0,0,1]]"];', "systemic.js")])
def test_a_series_that_has_the_text_of_an_allowlisted_list_but_not_its_role_is_reported(src, name):
    assert _reported(src, name)


@pytest.mark.parametrize("src", ["async function f(){ for await (const k of m) /[//]/.test(k); const y = [0.1, 0.2, 0.3]; }", "if (a) {} /[//]/.test(s); const y = [0.1, 0.2, 0.3];",
                                 "const y = [a.with(0, 1) / 2, 0.1, 0.2, 0.3, 4 / 5];", "const y = [o.if(1) / 2, 0.1, 0.2, 0.3, 4 / 5];", "const y = [o.while(1) / 2, 0.1, 0.2, 0.3, 4 / 5];",
                                 "const y = [1n, 2n, 3n];", "const y = ['0.1', '0.2', '0.3'].map(Number);", "const s = '\\u0030.1 \\u0030.2 \\u0030.3'.split(' ');", "const y = Array.from({length: 5}, () => 0.37);"])
def test_the_round_3_blind_spots_are_closed(src):
    assert lint.scan_js(src, "chart.js")


@pytest.mark.parametrize("src", ["const o = {a: 1} / 2; const k = 3;", "const a = Array.from({length: 5}, () => 0);", "const t = x.with(1) / 2;", "const v = ['a', 'b', 'c'].map(String);", "const q = 10n;"])
def test_the_widened_rules_do_not_flag_ordinary_code(src):
    assert not lint.scan_js(src, "chart.js")


@pytest.mark.parametrize("src", ["def f():\n    return {'y': list(range(1, 10))}\n", "def f():\n    return {'y': list(b'\\x01\\x02\\x03')}\n",
                                 "import numpy as np\ndef f():\n    return {'y': np.frombuffer(b'\\x00\\x00\\x80?', dtype=np.float32)}\n", "def f():\n    return {'y': list(map(lambda t: t * 0.5, range(8)))}\n"])
def test_python_series_written_with_range_bytes_or_lambda_are_reported(src):
    assert lint.scan_py(src, "b.py")


def test_python_range_of_a_variable_is_not_flagged():
    assert not lint.scan_py("def f(n):\n    return {'y': list(range(n))}\n", "b.py")


# ------------------------------------------------------------------------------------------------------------------------------------ the browser: items 1, 2, 3, 7, 8
DECLARE_JS = """(p) => { const el = document.createElement('div'); el.dataset.originClass = 'stale'; el.dataset.originMixed = 'stale'; const r = window.QL.declareOrigin(el, p);
  return { ret: r, cls: el.dataset.originClass === undefined ? null : el.dataset.originClass, mixed: el.dataset.originMixed === undefined ? null : el.dataset.originMixed }; }"""


@pytest.mark.parametrize("p,cls,mixed", [
    ({"sources": {"a": "platform", "b": "simulated"}}, None, "synthetic_simulation"), ({"sources": {"a": "platform", "b": "model"}}, None, "synthetic_simulation"),
    ({"universe": {"data_provenance": {"kind": "mixed"}}}, None, "synthetic_simulation"), ({"sources": {"a": "platform", "b": "user_file"}}, None, "user_supplied"),
    ({"sources": {"a": "platform", "b": "downloaded"}}, None, "historical_descriptive"), ({"sources": {"a": "platform", "b": "simulated", "c": "unavailable"}}, None, "synthetic_simulation"),
    ({"source": "mixed"}, None, None), ({"sources": {"a": "simulated", "b": None}}, None, None), ({"sources": {"a": "platform", "b": ""}}, None, None), ({"sources": {"a": "platform", "b": "zzz"}}, None, None),
    ({"sources": {"a": "platform"}}, "historical_descriptive", None), ({"universe": {"data_provenance": {"kind": "unknown"}}}, None, None), ({"universe": {"data_provenance": {"kind": "synthetic"}}}, "synthetic_simulation", None)])
def test_declare_origin_mixture_weakest_class_unknown_part_and_clean_start(browser, live, p, cls, mixed):  # noqa: F811
    r = new_page(browser, live).evaluate(DECLARE_JS, p)
    assert r["cls"] == cls and r["mixed"] == mixed and r["ret"] == cls, r


@pytest.mark.parametrize("p", ["hello", None, 5, True, [1, 2]])
def test_declare_origin_of_something_that_is_not_an_object_clears_a_stale_class(browser, live, p):  # noqa: F811
    r = new_page(browser, live).evaluate(DECLARE_JS, p)
    assert r["ret"] is None and r["cls"] is None and r["mixed"] is None, r


BADGES_JS = """(t) => [...document.getElementById('view-' + t).querySelectorAll('.chartcard')].map((c) => ({ words: [...c.querySelectorAll('[data-role=origin-badge]')].map((b) => b.textContent),
  classes: [...c.querySelectorAll('[data-role=origin-badge]')].map((b) => b.dataset.origin), chips: [...c.querySelectorAll('[data-role=origin-qualifier]')].map((b) => b.textContent), mixed: c._origin && c._origin.mixed }))"""


def test_a_mixed_payload_shows_the_weakest_class_with_a_visible_mixed_chip(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "backtest", 500)
    r = pg.evaluate("""() => { const host = document.createElement('div'); host.id = 'view-r4mixed'; document.body.appendChild(host); window.QL.declareOrigin(host, { sources: { a: 'platform', b: 'simulated' } });
      const card = window.QL.chartCard(host, 'mixed', '', { draw: (b) => window.QL.C.line(b, { xs: [1, 2, 3], series: [{ name: 's', values: [1, 2, 3] }], height: 120 }), table: () => {} });
      return { words: [...card.querySelectorAll('[data-role=origin-badge]')].map((b) => b.textContent), chips: [...card.querySelectorAll('[data-role=origin-qualifier]')].map((b) => b.textContent), mixed: card._origin.mixed, cls: card._origin.cls }; }""")
    assert r["words"] == ["synthetic"] and "mixed" in r["chips"] and r["mixed"] is True and r["cls"] == "synthetic_simulation", r


def test_the_crypto_derivatives_page_shows_one_of_the_three_words_on_every_card(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "crypto")
    click(pg, "crypto", "Model data allowed", 2500)
    click(pg, "crypto", "Derivatives Intelligence", 3500)
    cards = pg.evaluate(BADGES_JS, "crypto")
    assert cards and all(len(c["words"]) == 1 and c["words"][0] in THREE for c in cards), cards
    assert any("mixed" in c["chips"] for c in cards), cards                                              # the mixture is stated, not hidden


def test_the_empty_compare_page_claims_no_class(browser, live):  # noqa: F811
    pg = new_page(browser, live)
    show(pg, "compare", 1500)
    cards = pg.evaluate(BADGES_JS, "compare")
    assert cards and all(c["words"] == ["unlabelled"] and c["classes"] == ["unlabelled"] for c in cards), cards
    assert "originClass = \"historical_descriptive\"" not in (STATIC / "app.js").read_text()


PROB_JS = """([reply, mut]) => { const spec = reply.spec;
  if (mut === 'above') for (const s of spec.series) { s.y = s.y.map((v) => v * 1.25); if (s.lo) { s.lo = s.lo.map((v) => v * 1.25); s.hi = s.hi.map((v) => v * 1.25); } }
  if (mut === 'below') for (const s of spec.series) { s.y = s.y.map((v) => v - 0.3); if (s.lo) { s.lo = s.lo.map((v) => v - 0.3); s.hi = s.hi.map((v) => v - 0.3); } }
  const host = document.createElement('div'); host.style.width = '900px'; document.body.appendChild(host);
  window.QL.vizDraw(host, { spec, spec_hash: reply.spec_hash });
  const el = host.querySelector('.ec-chart'); if (!el) return { drawn: false };
  const ch = window.echarts.getInstanceByDom(el), ext = ch.getModel().getComponent('yAxis', 0).axis.scale.getExtent();
  const all = spec.series.flatMap((s) => [...s.y, ...(s.lo || []), ...(s.hi || [])]);
  return { drawn: true, ext, dmin: Math.min(...all), dmax: Math.max(...all), note: !!host.querySelector('[data-role=prob-outside]') }; }"""


@pytest.mark.parametrize("mut", [None, "above", "below"])
def test_a_probability_axis_is_clamped_for_real_data_and_widened_with_a_message_otherwise(browser, live, mut):  # noqa: F811
    from tests.test_verify_phase2_wave8_browser import api_spec

    r = new_page(browser, live).evaluate(PROB_JS, [api_spec(live, "normal_cdf", {}), mut])
    assert r["drawn"], r
    if mut is None:
        assert r["ext"][0] == 0 and r["ext"][1] == 1 and not r["note"], r
    else:
        assert r["ext"][0] <= r["dmin"] and r["ext"][1] >= r["dmax"] and r["note"], r


# ------------------------------------------------------------------------------------------------------------------------------------ item 3: who declares what, stated exactly
def test_the_scripts_that_have_no_declaration_of_their_own_inherit_from_a_declared_host():
    """fundamentals_lab.js (14 chart cards) and fundamentals_expansion.js (3) are drawn inside the Fundamentals workspace, whose single data switch registers an origin PROVIDER (fundamentals.js) that every card of that
    view re-evaluates when it is drawn; importance.js is drawn by ml.js inside a result root that W.provenance (workspace.js) declared from the experiment's own provenance; modelcompare.js and signals.js declare
    from their payload (``data_provenance`` of the compare payload and of the follow entry)."""
    fund = (STATIC / "fundamentals.js").read_text()
    assert 'Q.originProvider("fundamentals"' in fund
    for f in ("fundamentals_lab.js", "fundamentals_expansion.js", "importance.js"):
        text = (STATIC / f).read_text()
        assert "registerWorkspace" not in text and "registerPage" not in text, f                       # none of them makes its own page: each is drawn inside a host that declares
    assert "W.provenance(root" in (STATIC / "ml.js").read_text()
    assert "Q.declareOrigin(out, r)" in (STATIC / "modelcompare.js").read_text()
    assert "Q.declareOrigin(box, e)" in (STATIC / "signals.js").read_text()
