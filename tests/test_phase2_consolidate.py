"""scripts/phase2_consolidate.py: the merged Phase II requirement set is deterministic, unique, resolvable, acyclic and isolated from the 474-row original tracker."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = _load("phase2_consolidate")
p2 = pc.p2
ORIG = ROOT / "tracking" / "requirements.csv"


@pytest.fixture(scope="module")
def rows():
    return pc.merged_rows()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_consolidation_is_deterministic(rows):
    a, b = pc.outputs(rows), pc.outputs(pc.merged_rows())
    assert {k: v for k, v in a.items()} == {k: v for k, v in b.items()}
    assert pc.fragment_text(rows) == pc.fragment_text(pc.merged_rows())


def test_committed_documents_are_not_stale(rows):
    for path, text in pc.outputs(rows).items():
        assert path.exists(), path
        assert path.read_text() == text, f"{path.name} is stale: run python scripts/phase2_consolidate.py"


def test_ids_are_unique_well_formed_and_never_an_original_id(rows):
    total = 0
    seen = set()
    for part, path in pc.PARTS.items():
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                assert r["id"] not in seen, f"collision across parts: {r['id']}"
                seen.add(r["id"])
                total += 1
    assert total == len(rows) == 287
    orig = {r["id"] for r in csv.DictReader(ORIG.open(newline=""))}
    for rid in rows:
        assert p2.ID_RX.match(rid), rid
        assert rid not in orig


def test_depends_on_resolves_and_the_graph_is_acyclic(rows):
    deps, level = pc.graph(rows)
    assert set(level) == set(rows)
    for rid, ds in deps.items():
        assert rid not in ds
        for d in ds:
            assert d in rows and level[d] < level[rid]
    path = pc.critical_path(rows, deps, level)
    assert len(path) == max(level.values())


def test_cycle_detection_has_a_positive_control():
    fake = {"P24.01.01": {"depends_on": "P24.01.02"}, "P24.01.02": {"depends_on": "P24.01.01"}}
    with pytest.raises(ValueError, match="cycle"):
        pc.graph(fake)
    with pytest.raises(ValueError, match="does not resolve"):
        pc.graph({"P24.01.01": {"depends_on": "P99.9.99"}})


def test_the_cycle_found_in_part_a_is_repaired_and_cross_part_links_exist(rows):
    assert "P24.12.01" not in rows["P24.05.01"]["depends_on"].split(";")
    assert "P24.05.01" in rows["P24.12.01"]["depends_on"].split(";")
    for rid, (extra, _) in pc.CROSS_PART_DEPENDS.items():
        for d in extra:
            assert d in rows[rid]["depends_on"].split(";")


def test_original_ids_in_related_and_overlaps_exist(rows):
    orig = {r["id"] for r in csv.DictReader(ORIG.open(newline=""))}
    for r in rows.values():
        for col in ("related_original", "overlaps_original"):
            for o in p2.ids_in(r[col]):
                assert o in orig, (r["id"], col, o)
        if r["status"] == p2.COVERED:
            assert r["overlaps_original"]
        elif r["overlaps_original"]:
            assert "new_scope_over_original" in r["text"] + r["limitations"], r["id"]


def test_range_extraction_expands_ranges_and_ignores_unknown_ids():
    orig = {f"S08.0.{n:02d}" for n in range(1, 25)} | {"S21.0.16", "S21.0.17", "S21.0.18", "S09.0.08", "S09.0.09", "S09.0.10", "S09.0.11", "S05.2.01"}
    got = pc.extract_original_ids("S08.0.01-S08.0.24 (23 Verified); S21.0.16-18; S09.0.8-11; S05.1.x; S99.0.01; S05.2.01", orig)
    assert len([g for g in got if g.startswith("S08")]) == 24
    assert {"S21.0.16", "S21.0.17", "S21.0.18", "S09.0.08", "S09.0.11", "S05.2.01"} <= set(got)
    assert "S99.0.01" not in got
    assert pc.extract_original_ids("none", orig) == []


def test_every_blocked_row_has_a_reason_and_every_blocked_class_is_blocked(rows):
    for r in rows.values():
        if r["status"] == "Blocked":
            assert r["limitations"].startswith("Blocked:") and len(r["limitations"]) > 20, r["id"]
        if r["classification"] == "BLOCKED_DATA_OR_DEPENDENCY":
            assert r["status"] == "Blocked", r["id"]
    assert rows["P30.6.06"]["status"] == "Blocked"
    assert len([r for r in rows.values() if r["status"] == "Blocked"]) == 21


def test_excluded_and_covered_rows_are_out_of_the_denominator(rows):
    ex = [r["id"] for r in rows.values() if r["status"] == p2.EXCLUDED]
    assert sorted(ex) == sorted(pc.EXCLUDE_CONSOLIDATION) == sorted(["P27.8.05", "P28.4.04", "P28.5.01", "P30.2.05"])
    cov = [r for r in rows.values() if r["status"] == p2.COVERED]
    assert len(cov) == 13
    assert len(pc.counted(rows)) == 287 - 13 - 4


def test_the_committed_phase2_csv_matches_the_merge_and_passes_its_checker(capsys):
    committed = p2.read_csv(ROOT / "tracking" / "phase_ii_requirements.csv")
    merged = pc.merged_rows()
    assert set(committed) == set(merged)
    assert p2.check() == 0, capsys.readouterr().out
    for rid, r in merged.items():
        for c in ("section", "subsection", "text", "acceptance_criteria", "classification", "depends_on", "priority", "overlaps_original", "related_original"):
            assert committed[rid][c] == r[c], (rid, c)


def test_the_original_tracker_is_never_touched():
    before = _sha(ORIG)
    rows = pc.merged_rows()
    pc.outputs(rows)
    assert _sha(ORIG) == before
    with ORIG.open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 474
    for script in ("phase2_consolidate.py", "phase2_tracker.py"):
        src = (ROOT / "scripts" / script).read_text()
        assert "ORIGINAL.write" not in src and 'ORIGINAL.open("w' not in src and "ORIGINAL.open('w" not in src


def test_the_generator_writes_only_the_fragment_and_the_planning_documents():
    names = {p.name for p in pc.outputs(pc.merged_rows())}
    assert names == {"merged_requirements.csv", *pc.DOCS}
    assert not names & {"MASTER_SPEC.md", "CLAUDE.md", "requirements.csv", "IMPLEMENTATION_TRACKER.md"}


BROKER_SDKS = ("alpaca", "alpaca_trade_api", "ib_insync", "ibapi", "ccxt", "robin_stocks", "oandapyV20", "quickfix", "tradier", "schwab", "tda", "ibkr", "futu")
BROKER_HOSTS = ("api.alpaca.markets", "paper-api.alpaca.markets", "api.tradier.com", "api-fxpractice.oanda.com", "api-fxtrade.oanda.com", "api.schwabapi.com", "localhost:7497", "127.0.0.1:7497")


def test_no_brokerage_sdk_or_broker_host_in_src():
    """Tripwire (finite deny list, not a proof of absence): Phase II adds simulation only; src/engine.submit_order is an in-process simulator call."""
    imp = re.compile(r"^\s*(?:from|import)\s+(" + "|".join(BROKER_SDKS) + r")\b", re.M)
    hits = []
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(errors="ignore")
        if imp.search(text):
            hits.append((str(path.relative_to(ROOT)), "import"))
        for host in BROKER_HOSTS:
            if host in text:
                hits.append((str(path.relative_to(ROOT)), host))
    assert not hits, hits


def test_the_scan_has_a_positive_control(tmp_path):
    imp = re.compile(r"^\s*(?:from|import)\s+(" + "|".join(BROKER_SDKS) + r")\b", re.M)
    assert imp.search("import ib_insync\n") and imp.search("from alpaca_trade_api import REST\n")
    assert not imp.search("x = 'import ib_insync'\n")
