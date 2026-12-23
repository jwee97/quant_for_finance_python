"""P31.1.03 layer 3: the static lint for hard-coded research outputs, with positive controls (planted hard-coded series are flagged) and an explicit, reasoned allowlist that cannot go stale."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.webapp.viz import lint

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "webapp" / "static"
VIZ = ROOT / "src" / "webapp" / "viz"


# ------------------------------------------------------------------------------------------------------------------------------------ positive controls
@pytest.mark.parametrize("code", [
    "const series = [{ name: 'x', values: [0.1, 0.4, 0.9, 1.3] }];",
    "C.line(box, { xs, series: [{ name: 'a', values: [1, 2, 3, 4, 5] }] });",
    "const counts = [3, 8, 21, 9];",
    "draw({ lo: [0.1, 0.2], hi: [0.3, 0.4] });",
    "const y = [-1.5e-3, 2.25, 3];",
    "plot({ data: [ 1.0, 2.0, 3.0 ] })",
])
def test_a_planted_hard_coded_series_in_javascript_is_flagged(code):
    hits = lint.scan_js(code + "\n", "planted.js")
    assert hits and hits[0]["file"] == "planted.js" and hits[0]["line"] == 1


@pytest.mark.parametrize("code", ["const t = Math.random();", "const s = Math.sqrt(v);", "const e = Math.exp(-x);", "const q = Math.log(v);", "const p = v ** 2;", "Math.pow(a, b)"])
def test_the_shared_viz_script_may_not_compute_research_numbers(code):
    assert lint.scan_js(code + "\n", "viz.js")
    assert not lint.scan_js(code + "\n", "other.js")                                       # the restriction is on the framework file, where every number must come from the payload


@pytest.mark.parametrize("code", ["const n = 5;", "const c = { name: 'x', values: s.y };", "const t = [1, 2];", "// const y = [1, 2, 3, 4]", "const a = [x0, 2, 3];", "const label = 'a [1, 2, 3] b';".replace("'a [1, 2, 3] b'", "name")])
def test_ordinary_code_is_not_flagged(code):
    assert not lint.scan_js(code + "\n", "ordinary.js")


@pytest.mark.parametrize("code", [
    "def f():\n    return {'series': [{'y': [0.1, 0.2, 0.3, 0.4]}]}\n",
    "def f():\n    return {'value': 0.0123}\n",
    "def f():\n    return dict(values=[1, 2, 3])\n",
    "def f():\n    return {'statistics': [{'key': 'a', 'value': 3.14}]}\n",
    "def f():\n    return {'lo': [-1.0, 2.0, 3.5]}\n",
])
def test_a_planted_hard_coded_number_in_a_server_builder_is_flagged(code):
    assert lint.scan_py(code, "builders.py")


@pytest.mark.parametrize("code", [
    "def f(x):\n    return {'value': float(x.mean()), 'y': _f(y)}\n",
    "def f(n):\n    return {'title': 'T', 'kind': 'hline', 'label': 'l'}\n",
    "def f(sd):\n    return {'level': math.erf(2 / math.sqrt(2.0))}\n",
])
def test_computed_values_and_presentation_metadata_are_not_flagged(code):
    assert not lint.scan_py(code, "builders.py")


# ------------------------------------------------------------------------------------------------------------------------------------ the repository
def test_the_server_viz_builders_have_no_hard_coded_research_numbers():
    for name in ("builders.py", "registry.py", "export.py"):
        assert lint.scan_py((VIZ / name).read_text(encoding="utf-8"), name) == [], name


def test_the_only_python_allowlist_entry_is_still_needed():
    plain = {f: [] for f, *_ in lint.PY_ALLOW}
    saved = list(lint.PY_ALLOW)
    try:
        lint.PY_ALLOW.clear()
        assert any(h["key"] == "level" and h["literal"] == "0.95" for h in lint.scan_py((VIZ / "builders.py").read_text(encoding="utf-8"), "builders.py")), plain
    finally:
        lint.PY_ALLOW.extend(saved)


def test_every_static_script_is_clean_or_allowlisted_with_a_reason():
    hits = []
    for f in sorted(STATIC.glob("*.js")):
        hits += lint.scan_js(f.read_text(encoding="utf-8"), f.name)
    bad, stale = lint.apply_allowlist_js(hits)
    assert not bad, "hard-coded numeric data in visualisation JavaScript (move it to the server, or allowlist it in src/webapp/viz/lint.py WITH a reason):\n" + "\n".join(f"{h['file']}:{h['line']}: {h['text'][:120]}" for h in bad)
    assert not stale, f"stale allowlist entries (they match nothing: delete them): {stale}"


def test_every_allowlist_entry_states_a_reason():
    assert all(len(reason) >= 20 for _, _, reason in lint.ALLOW) and all(len(r[3]) >= 20 for r in lint.PY_ALLOW)


def test_the_planted_series_is_caught_by_the_repository_scan_and_a_clean_copy_is_not(tmp_path):
    clean = (STATIC / "viz.js").read_text(encoding="utf-8")
    assert not lint.scan_js(clean, "viz.js")
    planted = clean.replace("const DIGITS = 8;", "const DIGITS = 8; const demo = { values: [0.12, 0.34, 0.56, 0.78] };")
    assert planted != clean and lint.apply_allowlist_js(lint.scan_js(planted, "viz.js"))[0]
    planted_py = (VIZ / "builders.py").read_text(encoding="utf-8").replace('"annotations": [],', '"annotations": [], "series_extra": {"y": [0.1, 0.2, 0.3]},', 1)
    assert lint.scan_py(planted_py, "builders.py")


def test_the_framework_script_never_computes_a_research_number():
    text = (STATIC / "viz.js").read_text(encoding="utf-8")
    assert lint.scan_js(text, "viz.js") == []
