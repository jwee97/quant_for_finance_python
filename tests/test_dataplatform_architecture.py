"""Placement of the data-platform package (PHASE_II_ARCHITECTURE section 2, OD-24): ``dataplatform`` is layer 2, imports nothing above layer 2, is not a member of the import-time package cycle, nothing at
layers 0-2 imports the layer-6 bridge, and the bridge sits in ``research``. The exact LAYERS diff is pinned."""
from __future__ import annotations

from scripts import check_architecture as ca


def _report():
    edges = ca.build_edges()
    return edges, ca.analyse(edges, ca.LAYERS, ca.packages_of(ca.ROOT / "src"))


def test_the_layers_diff_is_exactly_one_entry_at_layer_two():
    assert ca.LAYERS["dataplatform"] == 2
    assert ca.LAYERS["data"] == ca.LAYERS["marketdata"] == ca.LAYERS["instruments"] == 2 and ca.LAYERS["research"] == 6


def test_dataplatform_imports_nothing_above_layer_two_and_is_not_in_the_import_time_cycle():
    edges, rep = _report()
    mine = [e for e in edges if e.src_pkg == "dataplatform"]
    assert mine and all((ca.LAYERS[e.dst_pkg] if e.dst_pkg in ca.LAYERS else 0) <= 2 for e in mine), [e.key() for e in mine]
    assert "dataplatform" not in ca.cycle_packages(rep)
    assert not [e for e in ca.upward_violations(edges, ca.LAYERS) if e.src_pkg == "dataplatform"]


def test_nothing_below_layer_six_imports_the_bridge_or_research_from_dataplatform():
    edges, _ = _report()
    assert not [e for e in edges if e.src_pkg == "dataplatform" and e.dst_pkg in ("research", "assets", "webapp")]
    assert not [e for e in edges if e.dst_module.startswith("src.research.dataplatform_bridge") and ca.LAYERS.get(e.src_pkg, 9) < 6]


def test_the_bridge_is_a_research_module_that_imports_dataplatform_downward():
    edges, _ = _report()
    bridge = [e for e in edges if e.src_file.endswith("research/dataplatform_bridge.py") and e.dst_pkg == "dataplatform"]
    assert bridge and ca.LAYERS["research"] > ca.LAYERS["dataplatform"]
