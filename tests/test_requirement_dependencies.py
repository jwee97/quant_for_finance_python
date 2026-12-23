"""scripts/requirement_dependencies.py: determinism, hand-computed spot checks of 12 rows against the source files they name, the impact set of src/utils/timeparse.py, the advisory-only guarantee
(the tracker is never written, no status key is produced) and the freshness of the committed inventory (same 474 row ids)."""
from __future__ import annotations

import copy
import csv
import hashlib
import json

import pytest

from scripts import requirement_dependencies as R

TRACKER_BYTES = R.TRACKER.read_bytes()


@pytest.fixture(scope="module")
def inv():
    return R.build()


def test_build_is_deterministic_and_covers_every_row(inv):
    again = R.build()
    assert json.dumps(inv, sort_keys=True) == json.dumps(again, sort_keys=True)
    with R.TRACKER.open(newline="", encoding="utf-8") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    assert len(ids) == 474 and sorted(inv["rows"]) == sorted(ids)
    assert len(inv["generated_against"]["commit"]) in (0, 40), "the commit the inventory was generated against is recorded"


def test_committed_inventory_is_current_for_the_row_set_and_schema():
    assert R.generate(check=True) == 0


# ------------------------------------------------------------------ hand-computed rows (each fact read from the named source file, see the comment)
def test_s05_1_01_timeparse_contracts_and_datacontracts_api(inv):
    r = inv["rows"]["S05.1.01"]                                       # csv files: research/adapters.py, research/contracts.py, webapp/datacontracts_api.py, static/datacontracts.js, utils/timeparse.py
    assert r["declared"]["src"] == ["src/research/adapters.py", "src/research/contracts.py", "src/utils/timeparse.py", "src/webapp/datacontracts_api.py"]
    assert r["declared"]["js"] == ["src/webapp/static/datacontracts.js"]
    assert r["research_contracts"] == {"src/research/adapters.py": "declared", "src/research/contracts.py": "declared"}
    assert r["provenance_availability"]["src/utils/timeparse.py"] == "declared"
    assert r["api"]["declared_modules"] == ["src/webapp/datacontracts_api.py"] and "/api/datacontracts/units" in r["api"]["declared_routes"]
    assert r["handoffs"]["ids"] == []                                 # "Research data layer" takes part in no entry of HANDOFFS


def _tracker_status(row_id):
    with R.TRACKER.open(newline="", encoding="utf-8") as f:
        return next(r["status"] for r in csv.DictReader(f) if r["id"] == row_id)


def test_s05_1_03_row_keeps_the_trackers_status_and_lists_independent_tests(inv):
    r = inv["rows"]["S05.1.03"]
    assert r["status"] == _tracker_status("S05.1.03")                 # the inventory reports the tracker's status, never its own (the row was Failed verification when this test was written and has since been re-fixed: the test follows the tracker, it does not hard-code a status)
    assert any(t.startswith("tests/test_verify_section5_round") for t in r["evidence"]["independent_verify_tests"])
    assert r["evidence"]["tests_missing"] == []


def test_s06_0_01_sequential_evidence_has_no_contract_or_handoff_link_at_source_level(inv):
    r = inv["rows"]["S06.0.01"]                                       # validation/sequential.py, sequential_sim.py, webapp/sequential_api.py (imports only assets, validation, typed, payload, api)
    assert r["declared"]["src"] == ["src/validation/sequential.py", "src/validation/sequential_sim.py", "src/webapp/sequential_api.py"]
    assert not [p for p, t in r["research_contracts"].items() if t != "closure"] and r["handoffs"]["ids"] == []
    assert "e-process / confidence sequence" in r["inference_methods"] and "src/utils/timeparse.py" not in [p for p, t in r["provenance_availability"].items() if t != "closure"]
    assert any(x.startswith("/api/evidence/sequential/") for x in r["api"]["declared_routes"])


def test_s07_0_01_network_timeparse_direct_gnn_route_and_policy(inv):
    r = inv["rows"]["S07.0.01"]                                       # network/pit.py line 15 and webapp/network_api.py line 48 import src.utils.timeparse; network_api ROUTES contains gnn
    assert r["provenance_availability"]["src/utils/timeparse.py"] == "direct"
    assert "/api/network/gnn" in r["api"]["declared_routes"] and "/api/network/catalog" in r["api"]["declared_routes"]
    assert "network.gnn" in r["benchmark"]["policy_ids"] and r["declared"]["js"] == ["src/webapp/static/network_lab.js"]


def test_s08_0_01_covariance_handoff_and_route(inv):
    r = inv["rows"]["S08.0.01"]                                       # "Covariance Research Lab" (S08) is the sender of cov_to_pfe; covariance_api.py line 37 imports timeparse
    assert r["handoffs"] == {"ids": ["cov_to_pfe"], "basis": ["section"]}
    assert "/api/covariance/estimate" in r["api"]["declared_routes"] and r["provenance_availability"]["src/utils/timeparse.py"] == "direct"


def test_s10_0_18_declares_handoff_module_and_imports_contracts_directly(inv):
    r = inv["rows"]["S10.0.18"]                                       # files include src/webapp/handoff.py whose line 23 is `from ..research import contracts as C`
    assert "src/webapp/handoff.py" in r["declared"]["src"] and r["research_contracts"]["src/research/contracts.py"] == "direct"
    assert r["handoffs"]["basis"] == ["section", "file"] and "dist_to_pfe" in r["handoffs"]["ids"] and len(r["handoffs"]["ids"]) == len(inv["handoffs"]) == 10


def test_s11_0_01_microstructure_route_prefix_and_js(inv):
    r = inv["rows"]["S11.0.01"]
    assert "/api/microstructure/" in r["api"]["declared_routes"] and r["declared"]["js"] == ["src/webapp/static/microstructure.js"]


def test_s12_0_01_systemic_handoff_and_timeparse_not_declared_or_direct(inv):
    r = inv["rows"]["S12.0.01"]                                       # "Systemic Risk Lab" (S12) sends systemic_to_pfe; systemic_api.py and firesale.py do not import timeparse
    assert r["handoffs"] == {"ids": ["systemic_to_pfe"], "basis": ["section"]}
    assert r["provenance_availability"].get("src/utils/timeparse.py") not in ("declared", "direct")
    assert "/api/systemic/firesale" in r["api"]["declared_routes"]


def test_s14_0_27_declares_all_benchmark_modules_and_every_policy_id(inv):
    r = inv["rows"]["S14.0.27"]                                       # files: benchmarks/policy.py, benchmarks/runners.py, mllab/gate.py, mllab/targets_eval.py; policy.py registers 11 policies
    assert set(r["benchmark"]["modules"].values()) == {"declared"} and len(r["benchmark"]["modules"]) == 3
    assert r["benchmark"]["policy_ids"] == sorted(["ml.forward_return.neural", "ml.factor_mlp", "tsfm.zero_shot", "dist.mdn_pnn", "scenario.generative", "network.gnn", "hedging.deep", "sde.neural", "pinn", "graph.forecast", "rl.deep"])
    assert inv["policies"] == r["benchmark"]["policy_ids"]


def test_s20_0_01_observatory_handoff(inv):
    assert inv["rows"]["S20.0.01"]["handoffs"] == {"ids": ["observatory_to_workspace"], "basis": ["section"]}


def test_s22_0_01_workspaces_api_routes_and_handoff_file_basis(inv):
    r = inv["rows"]["S22.0.01"]
    assert r["api"]["declared_routes"] == ["/api/workspaces/handoffs", "/api/workspaces/status"] and r["handoffs"]["basis"] == ["file"]
    assert "src/webapp/static/workspaces.js" in r["declared"]["js"]


def test_import_graph_resolves_relative_and_absolute_imports():
    g = R.Graph()
    assert "src/research/contracts.py" in g.imports_of("src/webapp/handoff.py")       # `from ..research import contracts as C`
    assert "src/utils/timeparse.py" in g.imports_of("src/network/pit.py")             # `from src.utils.timeparse import ...`
    assert "src/utils/timeparse.py" in g.closure("src/webapp/network_api.py")


# ------------------------------------------------------------------ impact
def test_impact_of_timeparse_is_nonempty_includes_section5_and_is_advisory_only(inv):
    before = hashlib.sha256(R.TRACKER.read_bytes()).hexdigest()
    res = R.impact(["src/utils/timeparse.py"], d=inv)
    assert hashlib.sha256(R.TRACKER.read_bytes()).hexdigest() == before == hashlib.sha256(TRACKER_BYTES).hexdigest(), "the tracker is never written"
    direct_ids = {x["id"] for x in res["direct"]}
    assert res["direct"] and "S05.1.01" in direct_ids and any(i.startswith("S05.") for i in direct_ids)
    assert len(res["transitive"]) > len(res["direct"]), "the closure of the webapp and research modules reaches far more rows than those that name the file"
    every = res["direct"] + res["transitive"] + res["evidence_only"]
    assert len({x["id"] for x in every}) == len(every), "each row is listed once, at its strongest relationship"
    assert all(set(x) == {"id", "status", "paths", "evidence_reference", "evidence_vs_change"} for x in every), "no status-changing field is produced"
    tracker_status = {r["id"]: r["status"] for r in csv.DictReader(R.TRACKER.open(newline="", encoding="utf-8"))}
    assert all(tracker_status[x["id"]] == x["status"] for x in every), "statuses are reported exactly as recorded"
    assert not hasattr(R, "write_rows")


def test_impact_direct_group_matches_declared_files_exactly(inv):
    res = R.impact(["src/benchmarks/policy.py"], d=inv)
    expected = sorted(i for i, r in inv["rows"].items() if "src/benchmarks/policy.py" in r["declared"]["src"] or "src/benchmarks/policy.py" in r["declared"]["tests"])
    assert sorted(x["id"] for x in res["direct"]) == expected and "S14.0.27" in expected


def test_evidence_vs_change_flags_follow_the_comparison(inv, monkeypatch):
    monkeypatch.setattr(R, "path_change_time", lambda p, dirty: 4_000_000_000)
    far_future = R.impact(["src/utils/timeparse.py"], d=inv, now_dirty=set())
    assert {x["evidence_vs_change"] for x in far_future["direct"]} <= {"predates", "unknown"} and any(x["evidence_vs_change"] == "predates" for x in far_future["direct"])
    monkeypatch.setattr(R, "path_change_time", lambda p, dirty: 1)
    long_ago = R.impact(["src/utils/timeparse.py"], d=inv, now_dirty=set())
    assert {x["evidence_vs_change"] for x in long_ago["direct"]} <= {"not_before", "unknown"} and any(x["evidence_vs_change"] == "not_before" for x in long_ago["direct"])


def test_status_filter_and_unknown_path(inv):
    every = R.impact(["src/utils/timeparse.py"], d=inv)
    status = _tracker_status("S05.1.03")                              # a status the tracker holds now, whatever it is: the filter keeps exactly the rows with it and drops the rest
    only = R.impact(["src/utils/timeparse.py"], status=status, d=inv)
    kept = only["direct"] + only["transitive"] + only["evidence_only"]
    assert kept and {x["status"] for x in kept} == {status}
    assert len(kept) < len(every["direct"] + every["transitive"] + every["evidence_only"]), "the filter removed rows with another status"
    none = R.impact(["src/does/not/exist.py"], d=inv)
    assert none["direct"] == none["transitive"] == none["evidence_only"] == []


def test_format_impact_and_cli_json(inv, capsys):
    text = R.format_impact(R.impact(["src/utils/timeparse.py"], d=inv))
    assert "direct:" in text and "evidence predates the change" in text and "advisory only" in text
    assert R.main(["impact", "--paths"]) == 2
