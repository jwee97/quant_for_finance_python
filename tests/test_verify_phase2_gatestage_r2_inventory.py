"""INDEPENDENT verification (round 2) of scripts/data_raw_inventory.py and reports/data_raw_inventory.json: re-hash, recount, re-derive rights from the registry, cross-check the manifests, mutate the guard, judge dependency precision.
Not written by the implementer. Strict xfail pins fail under --runxfail for the stated reason."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from scripts import data_raw_inventory as DI
from src.dataplatform import registry

ROOT = Path(__file__).resolve().parents[1]
INV = json.loads((ROOT / "reports" / "data_raw_inventory.json").read_text())
E = {e["path"]: e for e in INV["entries"]}


def tracked():
    out = subprocess.run(["git", "ls-files", "-z", "data"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return sorted(p for p in out.split("\0") if p)


def test_independent_rehash_of_every_tracked_file_against_the_report_and_the_committed_blob():
    files = tracked()
    assert set(files) == set(E) and len(files) == 228
    for f in files:
        blob = subprocess.run(["git", "show", "HEAD:" + f], cwd=ROOT, capture_output=True, check=True).stdout
        disk = (ROOT / f).read_bytes()
        h = hashlib.sha256(disk).hexdigest()
        assert h == hashlib.sha256(blob).hexdigest() == E[f]["sha256"] and E[f]["bytes"] == len(disk), f
        assert E[f]["dataset_identity"]["content_id"] == "artifact-v1:" + h


def test_the_228_and_218_counts_are_explained_by_the_tree():
    files = tracked()
    raw = [f for f in files if f.startswith("data/raw/")]
    other = [f for f in files if not f.startswith("data/raw/")]
    assert (len(files), len(raw), len(other)) == (228, 218, 10) == (INV["n_files"], INV["n_under_data_raw"], INV["n_other_tracked_data"])
    assert sorted(Path(f).name for f in other if "metadata" not in f) == [".gitkeep", ".gitkeep", "README.md"] and len([f for f in other if "metadata" in f]) == 7


def test_rights_are_the_registrys_and_nothing_is_inferred_from_public_access():
    for f, e in E.items():
        ds = e["dataset_identity"]["candidate_registry_datasets"]
        if not ds:
            assert e["usage_rights"] == "not provider data" and e["group"] in ("documentation", "placeholder"), f
            continue
        assert e["redistribution_status"].startswith("NOT PERMITTED"), f
        for key in ds:
            prov, _, name = key.partition("/")
            try:
                row = registry.get(prov, name)
            except registry.RegistryError:
                assert e["usage_rights"][key]["registered"] is False and set(e["usage_rights"][key]["ops"].values()) == {"unknown"}
                continue
            for op in registry.OPERATIONS:
                assert e["usage_rights"][key]["ops"][op] == getattr(row.licence, op), (f, key, op)
            assert row.licence.permits("redistribution") is False, key                                             # no committed dataset is redistributable today


def test_unregistered_fomc_statements_have_every_right_unknown_not_inferred():
    e = E["data/raw/text/fomc/20060131.txt"] if "data/raw/text/fomc/20060131.txt" in E else next(v for k, v in E.items() if v["group"] == "fomc_text")
    r = e["usage_rights"]["federal_reserve/fomc_statements"]
    assert r["registered"] is False and set(r["ops"].values()) == {"unknown"} and r["redistribution"] == "unknown"


def test_dataset_candidates_agree_with_the_manifests_own_registry_ids():
    for m in sorted((ROOT / "data" / "metadata").glob("*.json")):
        ids = json.loads(m.read_text())["licence"]["dataset_registry_ids"]
        assert sorted(E["data/metadata/" + m.name]["dataset_identity"]["candidate_registry_datasets"]) == sorted(ids), m.name
        assert json.loads(m.read_text())["licence"]["status"] == "UNKNOWN"


def test_manifest_hash_matches_are_exactly_the_independently_computed_ones():
    declared = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, str) and re.fullmatch(r"[0-9a-f]{64}", o):
            declared.add(o)

    for m in (ROOT / "data" / "metadata").glob("*.json"):
        walk(json.loads(m.read_text()))
    mine = {f for f, e in E.items() if e["sha256"] in declared and f.startswith("data/raw/") and e["group"] != "fomc_text"}
    theirs = {f for f, e in E.items() if e["manifest_hash_matches"] is True}
    assert mine == theirs and len(theirs) == 45
    assert not [f for f, e in E.items() if e["manifest_hash_matches"] is False]
    assert INV["without_manifest_hash"] == ["data/raw/altdata/cftc_positioning.csv", "data/raw/text/fomc/manifest.json"]


def test_yahoo_index_quotes_are_mapped_to_the_etf_daily_dataset_recorded_as_a_candidate_limitation():
    for n in ("GVZ", "OVX", "VIX3M", "VXN"):
        assert E[f"data/raw/altdata/{n}.csv"]["dataset_identity"]["candidate_registry_datasets"] == ["yahoo/equity_etf_daily"]
        assert "NOT verified" in E[f"data/raw/altdata/{n}.csv"]["dataset_identity"]["basis"] or "not verified" in E[f"data/raw/altdata/{n}.csv"]["dataset_identity"]["basis"].lower()


# ---------------------------------------------------------------------------------------------------------------- the guard, mutated in a scratch git repository
def scratch(tmp_path):
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "metadata").mkdir()
    (tmp_path / "data" / "raw" / "SPY.csv").write_text("date,close\n2020-01-01,1\n")
    (tmp_path / "data" / "README.md").write_text("x")
    (tmp_path / "data" / "metadata" / "manifest.json").write_text(json.dumps({"series": {"SPY": {"file": "SPY.csv", "sha256": hashlib.sha256((tmp_path / "data/raw/SPY.csv").read_bytes()).hexdigest(), "source": "yahoo"}}}))
    for d in ("src", "tests", "scripts", "experiments", "config"):
        (tmp_path / d).mkdir()
    git("add", "-A")
    return tmp_path, git


def js(inv):
    return json.dumps(inv, indent=1) + "\n"


def test_guard_detects_add_remove_and_hash_change(tmp_path):
    root, git = scratch(tmp_path)
    base = DI.build(root)
    assert base["n_files"] == 3 and base["unclassified"] == [] and base["hash_mismatches"] == []
    (root / "data" / "raw" / "NEW.csv").write_text("a\n")
    git("add", "-A")
    added = DI.build(root)
    assert added["n_files"] == 4 and js(added) != js(base)                                                             # an added file changes the report: the stale-report guard fires
    git("rm", "-q", "-f", "data/raw/NEW.csv")
    removed = DI.build(root)
    assert js(removed) == js(base)
    (root / "data" / "raw" / "SPY.csv").write_text("date,close\n2020-01-01,2\n")
    changed = DI.build(root)
    assert js(changed) != js(base) and changed["hash_mismatches"] == ["data/raw/SPY.csv"]                              # a changed hash is both stale and a manifest mismatch


def test_guard_flags_an_unknown_layout_and_does_not_see_untracked_files(tmp_path):
    root, git = scratch(tmp_path)
    (root / "data" / "raw" / "weird").mkdir()
    (root / "data" / "raw" / "weird" / "x.parquet").write_text("a")
    assert DI.build(root)["n_files"] == 3                                                                              # untracked and not added: invisible to the inventory (the gate scan lists data/raw children regardless)
    git("add", "-A")
    inv = DI.build(root)
    assert inv["unclassified"] == ["data/raw/weird/x.parquet"]


def test_check_mode_exits_nonzero_when_the_committed_report_is_stale(tmp_path, monkeypatch, capsys):
    j, m = tmp_path / "inv.json", tmp_path / "inv.md"
    j.write_text("{}")
    m.write_text("x")
    monkeypatch.setattr(DI, "JSON_OUT", j)
    monkeypatch.setattr(DI, "MD_OUT", m)
    assert DI.main(["--check"]) == 1
    assert "stale" in capsys.readouterr().out


def test_the_report_is_deterministic():
    assert js(DI.build()) == js(DI.build())


def test_adding_an_unrelated_test_file_does_not_make_the_inventory_stale(tmp_path):
    root, git = scratch(tmp_path)
    before = js(DI.build(root))
    (root / "tests" / "test_new.py").write_text('def test_x():\n    assert open("data/raw/SPY.csv")\n')
    git("add", "-A")
    assert js(DI.build(root)) == before


# ---------------------------------------------------------------------------------------------------------------- dependency detection
def test_dependency_search_is_textual_and_recall_is_partial_recorded():
    assert E["data/raw/crypto/BTC_perp_daily.csv"]["research_dependencies"]["direct_references"] == []              # src/data/crypto.py reads it through a name template: only the group search finds the reader
    assert "src/data/crypto.py" in E["data/raw/crypto/BTC_perp_daily.csv"]["research_dependencies"]["group_loader_references"]


def test_direct_references_are_references_to_that_file_not_to_a_same_named_file():
    fomc = E["data/raw/text/fomc/manifest.json"]["research_dependencies"]["direct_references"]
    assert fomc and all("fomc" in (ROOT / r).read_text(errors="ignore").lower() for r in fomc)
    spy = E["data/raw/SPY.csv"]["research_dependencies"]["direct_references"]
    assert all(re.search(r"raw[\"']?\s*(/|,)\s*[\"']?SPY\.csv|data/raw/SPY\.csv|data:data/raw/SPY", (ROOT / r).read_text(errors="ignore")) for r in spy)


# RETIRED (gate stage round 2, Dec 25): tests/ is no longer searched by the inventory (V2-I2), so no tests/ path is a direct reference. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_the_fomc_manifest_reader_is_found_so_recall_for_that_file_holds():
    assert "src/assistant/documents.py" in E["data/raw/text/fomc/manifest.json"]["research_dependencies"]["direct_references"]
    assert "tests/test_verify_distributional_historical.py" in E["data/raw/SPY.csv"]["research_dependencies"]["direct_references"]


def test_nothing_is_deleted_and_future_acquisitions_path_is_ignored_and_new():
    assert all((ROOT / f).is_file() for f in E)
    out = subprocess.run(["git", "check-ignore", "-v", "data/acquired/x.csv"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and "acquired" in out.stdout
    assert subprocess.run(["git", "ls-files", "data/acquired"], cwd=ROOT, capture_output=True, text=True).stdout.strip() == ""


# RETIRED (gate stage round 2, Dec 25): the misattached parenthetical was the defect and is fixed. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_doc_parenthetical_attaches_the_fomc_explanation_to_two_files_that_are_not_fomc_statements_observation():
    md = (ROOT / "docs" / "data_raw_inventory.md").read_text()
    assert "provider files with no comparable manifest hash: 2 (the 171 FOMC statements" in md and INV["without_manifest_hash"][0].endswith("cftc_positioning.csv")
