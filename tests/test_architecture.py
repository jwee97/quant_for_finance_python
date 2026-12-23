"""The import-graph checker (scripts/check_architecture.py): it detects what it claims to on small synthetic source trees (upward imports, deferred imports, relative imports, import-time cycles, unmapped
packages), and the real ``src`` tree has no import outside the recorded baseline, no package without a layer, and no lower layer importing the web layer at module level."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from scripts import check_architecture as ca

LAYERS = {"low": 0, "mid": 1, "high": 2}


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    src = tmp_path / "src"
    for name, body in files.items():
        p = src / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(body), encoding="utf-8")
    for pkg in {n.split("/")[0] for n in files if "/" in n}:
        init = src / pkg / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")
    (src / "__init__.py").write_text("", encoding="utf-8")
    return src


def test_downward_and_same_layer_imports_are_clean_and_an_upward_one_is_found(tmp_path):
    src = _tree(tmp_path, {
        "low/a.py": "x = 1\n",
        "mid/b.py": "from src.low import a\nimport src.low.a\n",
        "high/c.py": "from ..mid.b import x\nfrom ..low import a\n",
        "low/bad.py": "from src.high.c import y\n",
    })
    report = ca.analyse(ca.build_edges(src), LAYERS, ca.packages_of(src))
    assert [(u["file"], u["to"], u["deferred"]) for u in report["upward"]] == [("src/low/bad.py", "high", False)]
    assert report["unmapped"] == []


def test_relative_imports_at_every_depth_resolve_to_the_right_package(tmp_path):
    src = _tree(tmp_path, {
        "low/deep/mod.py": "from ...high import thing\nfrom .. import sibling\nfrom . import other\n",
        "low/sibling.py": "",
        "high/thing.py": "",
    })
    edges = ca.build_edges(src)
    assert {(e.src_pkg, e.dst_pkg) for e in edges} == {("low", "high")}                     # '..' and '.' stay inside 'low'
    assert len(edges) == 1


def test_a_package_init_resolves_relative_imports_from_its_own_directory(tmp_path):
    src = _tree(tmp_path, {"low/__init__.py": "from ..high import thing\n", "high/thing.py": ""})
    edges = ca.build_edges(src)
    assert [(e.src_pkg, e.dst_pkg) for e in edges] == [("low", "high")]


def test_function_level_and_type_checking_imports_are_marked_deferred(tmp_path):
    src = _tree(tmp_path, {
        "high/h.py": "x = 1\n",
        "low/a.py": """
            from typing import TYPE_CHECKING
            if TYPE_CHECKING:
                from src.high import h as typed
            def f():
                from src.high import h
                return h
            """,
    })
    edges = ca.build_edges(src)
    assert len(edges) == 2 and all(e.deferred for e in edges)
    top = _tree(tmp_path / "t", {"high/h.py": "", "low/a.py": "from src.high import h\n"})
    assert [e.deferred for e in ca.build_edges(top)] == [False]


def test_an_import_time_cycle_is_found_and_a_deferred_back_edge_is_not_one(tmp_path):
    cyc = _tree(tmp_path / "c", {"mid/a.py": "from src.low import b\n", "low/b.py": "from src.mid import a\n"})
    report = ca.analyse(ca.build_edges(cyc), LAYERS, ca.packages_of(cyc))
    assert report["cycles_module_level"] == [["low", "mid"]]
    ok = _tree(tmp_path / "o", {"mid/a.py": "from src.low import b\n", "low/b.py": "def f():\n    from src.mid import a\n    return a\n"})
    report = ca.analyse(ca.build_edges(ok), LAYERS, ca.packages_of(ok))
    assert report["cycles_module_level"] == [] and report["cycles_including_deferred"] == [["low", "mid"]]


def test_strongly_connected_components_on_a_known_graph():
    graph = {"a": {"b"}, "b": {"c"}, "c": {"a", "d"}, "d": {"e"}, "e": {"d"}, "f": {"a"}}
    assert ca.strongly_connected(graph) == [["a", "b", "c"], ["d", "e"]]
    assert ca.strongly_connected({"a": {"b"}, "b": set()}) == []
    assert ca.strongly_connected({"a": {"a"}}) == []                                         # a self-loop is not a cycle between packages


def test_an_unmapped_package_is_reported(tmp_path):
    src = _tree(tmp_path, {"newpkg/a.py": "x = 1\n", "low/b.py": ""})
    assert ca.analyse(ca.build_edges(src), LAYERS, ca.packages_of(src))["unmapped"] == ["newpkg"]


def test_the_baseline_ratchet_reports_new_and_fixed_findings(tmp_path):
    src = _tree(tmp_path, {"low/bad.py": "from src.high import h\n", "high/h.py": ""})
    report = ca.analyse(ca.build_edges(src), LAYERS, ca.packages_of(src))
    key = "src/low/bad.py -> src.high [module-level]"
    assert ca.compare_to_baseline(report, set()) == ([key], [])
    assert ca.compare_to_baseline(report, {key}) == ([], [])
    assert ca.compare_to_baseline(report, {key, "src/gone.py -> src.high [module-level]"}) == ([], ["src/gone.py -> src.high [module-level]"])
    # a second upward import from the same file, and the same import moved from deferred to module-level, are NEW entries
    two = _tree(tmp_path / "two", {"low/bad.py": "from src.high import h\nfrom src.high import g\n", "high/h.py": "", "high/g.py": ""})
    rep2 = ca.analyse(ca.build_edges(two), LAYERS, ca.packages_of(two))
    new, _ = ca.compare_to_baseline(rep2, {key.replace("src.high", "src.high.h")})
    assert new == ["src/low/bad.py -> src.high.g [module-level]"] or len(new) == 1
    deferred = _tree(tmp_path / "def", {"low/bad.py": "def f():\n    from src.high import h\n", "high/h.py": ""})
    rep3 = ca.analyse(ca.build_edges(deferred), LAYERS, ca.packages_of(deferred))
    assert ca.violation_keys(rep3) == {"src/low/bad.py -> src.high.h [deferred]"} or len(ca.violation_keys(rep3)) == 1
    assert ca.violation_keys(rep3).isdisjoint(ca.violation_keys(report))


def test_the_package_initialiser_of_src_is_foundation_so_an_import_of_a_higher_layer_there_is_reported(tmp_path):
    src = _tree(tmp_path, {"high/h.py": "", "low/a.py": ""})
    (src / "__init__.py").write_text("from .high import h\n", encoding="utf-8")
    report = ca.analyse(ca.build_edges(src), {**LAYERS, "__init__": 0}, ca.packages_of(src))
    assert [(u["file"], u["to"]) for u in report["upward"]] == [("src/__init__.py", "high")]
    assert ca.layer_of("__init__", ca.LAYERS) == 0


def test_a_syntax_error_in_a_module_does_not_stop_the_scan(tmp_path):
    src = _tree(tmp_path, {"low/ok.py": "from src.high import h\n", "low/broken.py": "def (:\n", "high/h.py": ""})
    assert len(ca.build_edges(src)) == 1


# ------------------------------------------------------------------------------------------------------------------ the real tree
def test_the_real_tree_has_no_import_outside_the_recorded_baseline():
    report = ca.analyse(ca.build_edges(), packages=ca.packages_of(ca.ROOT / "src"))
    new, fixed = ca.compare_to_baseline(report, ca.load_baseline(), ca.load_baseline_cycle())
    assert not new, f"new upward imports or cycle members (fix them, or justify and record with --write-baseline): {new}"
    assert not fixed, f"fixed findings still in config/architecture_baseline.json (run scripts/check_architecture.py --write-baseline): {fixed}"
    assert report["unmapped"] == [], "every sub-package of src needs a layer in scripts/check_architecture.py"


def test_no_package_below_the_interface_imports_the_web_layer_at_module_level():
    edges = ca.build_edges()
    offenders = [(e.src_file, e.line) for e in edges if e.dst_pkg == "webapp" and e.src_pkg not in ("webapp", "cli", "__main__") and not e.deferred]
    assert offenders == [], offenders


def test_every_layer_assignment_names_a_package_that_exists():
    present = set(ca.packages_of(ca.ROOT / "src"))
    stale = sorted(set(ca.LAYERS) - present)
    assert stale == [], f"layer map names packages that no longer exist: {stale}"


def test_the_baseline_file_is_well_formed():
    data = json.loads(ca.BASELINE.read_text(encoding="utf-8"))
    assert data["upward_imports"] == sorted(set(data["upward_imports"]))
    assert all(" -> " in k and k.startswith("src/") for k in data["upward_imports"])


def test_the_experiment_package_is_mapped_at_the_orchestration_layer_and_joins_no_cycle():
    """Phase II WS-O: `experiment` sits at layer 6 (next to `research`); it imports downward only and is not a member of the module-level import cycle."""
    assert ca.LAYERS["experiment"] == 6 == ca.LAYERS["research"]
    report = ca.analyse(ca.build_edges(), packages=ca.packages_of(ca.ROOT / "src"))
    assert not any("experiment" in c for c in report["cycles_module_level"]), report["cycles_module_level"]
    own = [e for e in ca.build_edges() if e.src_pkg == "experiment"]
    assert own and all(ca.LAYERS[e.dst_pkg] <= 6 for e in own if e.dst_pkg in ca.LAYERS), [(e.src_file, e.dst_pkg) for e in own if ca.LAYERS.get(e.dst_pkg, 0) > 6]
    assert not [e for e in ca.build_edges() if e.dst_pkg == "experiment" and ca.LAYERS.get(e.src_pkg, 9) < 7]     # only the interface layer imports it
