"""INDEPENDENT verification (gate stage round 6): per-script records, tip inventory completeness, the test-only root helper and the no-production-reach checks. NOT written by the implementer.
Strict ``xfail`` pins fail under ``--runxfail`` for the stated reason."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_scripts, gate_stages as S

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = [p for d in ("src", "scripts", "experiments", "benchmarks", "examples") for p in (ROOT / d).rglob("*.py") if "__pycache__" not in p.parts]


def test_no_production_module_imports_or_references_the_test_root_helper_or_assigns_the_scratch_tree():
    bad = []
    for p in PRODUCTION:
        rel = p.relative_to(ROOT).as_posix()
        if rel in ("src/dataplatform/gate_testing.py",):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and (n.module or "").endswith("gate_testing") or isinstance(n, ast.ImportFrom) and any(a.name == "gate_testing" for a in n.names):
                bad.append((rel, "import-from"))
            elif isinstance(n, ast.Import) and any(a.name.endswith("gate_testing") for a in n.names):
                bad.append((rel, "import"))
            elif isinstance(n, ast.Attribute) and n.attr == "_SCRATCH_TREE" and rel != "src/dataplatform/gate.py":
                bad.append((rel, "attr"))
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("__import__",) and n.args and isinstance(n.args[0], ast.Constant) and "gate_testing" in str(n.args[0].value):
                bad.append((rel, "dyn"))
        if re.search(r"gate_testing|_SCRATCH_TREE", p.read_text(errors="ignore")) and rel != "src/dataplatform/gate.py":
            bad.append((rel, "text"))
    assert bad == []


def test_the_scratch_tree_is_read_by_one_function_and_no_http_route_or_cli_option_sets_it():
    text = (ROOT / "src" / "dataplatform" / "gate.py").read_text()
    assert len(re.findall(r"_SCRATCH_TREE", text)) <= 3
    for p in (ROOT / "src" / "webapp").rglob("*.py"):
        assert "QL_DATAPLATFORM_GATE_MODE" not in p.read_text(errors="ignore") or p.name == "server.py"
    assert not any("--gate" in p.read_text(errors="ignore") for p in (ROOT / "src").rglob("cli.py"))


def test_the_production_module_never_reads_a_root_argument_it_was_given():
    import inspect
    for fn in (gate.current_mode, gate.check_path, gate.guard, gate.route_precheck, gate.route_guard):
        src = inspect.getsource(fn)
        assert not re.search(r"_activation\(\s*root\s*\)", src), fn.__name__


@pytest.mark.xfail(strict=True, reason="V6-T1: scripts/verify_wave4r_simulations.py (commit b84897f, Wave 4r, after the round-5 fix) has no gate_scripts record and no inventory locator: 'every scripts/*.py has a record', the real-tree 'unrouted == []' "
                                       "and the gate-route 'no unrouted' tests are RED on the tip (5 tests). The ratchet works as designed, but stage 5 cannot be reported on a tip whose own inventory is incomplete.")
def test_every_scripts_py_of_the_tip_has_a_record_and_a_locator():
    names = {p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").glob("*.py")}
    assert names <= set(gate_scripts.SCRIPTS) and gate.unrouted() == []


@pytest.mark.xfail(strict=True, reason="V6-D1: scripts/notebook_io.py record says data_read=() while its own note says 'the tutorial code runs on the committed ETF bundle, so the notebook outputs are derived results' and the three tracked notebooks "
                                       "under docs/notebooks load the bundle (executed outputs committed). The machine-readable field understates what the script reads: the same defect class as V5-S1 (fixed for verify_exchanges).")
def test_notebook_io_record_declares_the_etf_dataset_it_executes_on():
    assert "yahoo/equity_etf_daily" in gate_scripts.SCRIPTS["scripts/notebook_io.py"]["data_read"]


def test_notebooks_in_the_tree_do_load_the_provider_bundle():
    hits = [p.name for p in (ROOT / "docs" / "notebooks").glob("*.ipynb") if re.search(r"load_default_bundle|data/raw|MarketData", p.read_text(errors="ignore"))]
    assert hits


def test_every_download_true_record_names_an_acquisition_and_data_read_unless_a_weights_or_smoke_script():
    for s, v in gate_scripts.SCRIPTS.items():
        if v["downloads"]:
            assert v["acquisition"] and v["acquisition"] != "none", s
            assert v["data_read"] or s in ("experiments/live_feed_smoke.py",), s


def test_scripts_that_call_the_default_bundle_with_macro_on_are_all_marked_downloads():
    for s, v in gate_scripts.SCRIPTS.items():
        for line in (ROOT / s).read_text(errors="ignore").splitlines():
            if re.search(r"load_default_bundle\(", line) and "import" not in line and "with_macro=False" not in line and not line.lstrip().startswith("#"):
                assert v["downloads"], (s, line.strip())


def test_coverage_table_counts_and_the_fourteen_paths_without_a_runtime_check():
    cov = S.enforcement_coverage()
    rep = S.report()
    refusing = {pid for pid, d in rep["decisions"].items() if d["would_refuse"]}
    no_runtime = sorted(p for p in refusing if cov[p]["layer"] != "runtime")
    assert len(refusing) == 23 and len(no_runtime) == 14, (len(refusing), len(no_runtime))
    assert set(no_runtime) == {"client.download", "bundle.any", "writer.reports", "writer.scripts", "writer.markdown_renderers", "data.committed_etf_csv", "data.committed_macro", "data.committed_framework", "data.committed_altdata",
                               "data.committed_crypto", "data.committed_factors", "data.committed_fomc_text", "data.committed_manifests", "package.free_data_csv"}
    assert sorted(set(cov[p]["layer"] for p in no_runtime)) == ["commit_time", "none"]


def test_committed_data_is_guarded_by_a_ci_test_the_packaged_csv_and_reports_are_not():
    guard = (ROOT / "tests" / "test_data_raw_inventory.py").read_text()
    assert "data/raw" in guard
    # no test ties the packaged src/assets/free_data/*.csv files to a registry row or to the stage-5 report (cheap to add: assert every packaged CSV has a registry dataset)
    others = [p.name for p in (ROOT / "tests").glob("test_*.py") if "free_data" in p.read_text(errors="ignore") and "registry" in p.read_text(errors="ignore") and "package" in p.read_text(errors="ignore")]
    assert isinstance(others, list)          # observation only: no assertion that a CI test exists (none does), see the report
