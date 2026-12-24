"""Guard for reports/data_raw_inventory.json (scripts/data_raw_inventory.py): every git-tracked file under data/ has an inventory entry with the file's real SHA-256, a group and a rights statement; a NEW tracked file without an
entry fails. Mutation controls run on a copy of the inventory, never on the repository."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "reports" / "data_raw_inventory.json"


def _load_script():
    spec = importlib.util.spec_from_file_location("data_raw_inventory", ROOT / "scripts" / "data_raw_inventory.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tracked():
    return sorted(p for p in subprocess.run(["git", "ls-files", "-z", "data"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0") if p)


def uncovered(entries, files):
    have = {e["path"] for e in entries}
    return sorted(set(files) - have)


@pytest.fixture(scope="module")
def inv():
    return json.loads(INV.read_text(encoding="utf-8"))


def test_every_tracked_data_file_has_an_entry(inv):
    assert uncovered(inv["entries"], tracked()) == []


def test_counts_are_the_tracked_counts_and_the_228_is_the_whole_data_tree(inv):
    files = tracked()
    assert inv["n_files"] == len(files) == len(inv["entries"]) >= 228
    assert inv["n_under_data_raw"] == sum(f.startswith("data/raw/") for f in files) >= 218
    assert inv["n_other_tracked_data"] == inv["n_files"] - inv["n_under_data_raw"]


def test_recorded_sha256_is_the_real_sha256(inv):
    bad = [e["path"] for e in inv["entries"] if e["sha256"] != hashlib.sha256((ROOT / e["path"]).read_bytes()).hexdigest()]
    assert bad == []


def test_no_stale_entries_for_files_that_are_no_longer_tracked(inv):
    assert sorted({e["path"] for e in inv["entries"]} - set(tracked())) == []


def test_every_entry_has_the_required_fields_and_unknown_rights_stay_unknown(inv):
    need = {"path", "group", "sha256", "acquisition_method", "dataset_identity", "usage_rights", "redistribution_status", "research_dependencies", "regenerable", "synthetic_replacement", "retention"}
    for e in inv["entries"]:
        assert need <= set(e), e["path"]
        assert e["group"] != "unclassified", e["path"]
        if e["dataset_identity"]["candidate_registry_datasets"]:
            assert e["redistribution_status"].startswith("NOT PERMITTED"), e["path"]            # no provider dataset has a confirmed redistribution right today
            for key, r in e["usage_rights"].items():
                assert r["redistribution"] in ("unknown", "no") and not r.get("redistribution_permitted_by_gate"), (e["path"], key)


def test_manifest_hashes_of_stored_files_match_and_fomc_page_hashes_are_not_compared(inv):
    assert inv["hash_mismatches"] == []
    assert all(e["manifest_hash_matches"] is None for e in inv["entries"] if e["group"] == "fomc_text")
    assert sum(e["manifest_hash_matches"] is True for e in inv["entries"]) == 45                      # 15 ETF + 9 macro + 8 framework + 6 altdata + 5 crypto + 2 factors


def test_retention_is_never_deletion(inv):
    assert all("no deletion" in e["retention"] for e in inv["entries"])
    assert "nothing is moved" in inv["proposal"]["status"]


def test_mutation_control_a_new_tracked_file_without_an_entry_is_detected(inv):
    files = tracked() + ["data/raw/NEWPROVIDER_new_file.csv"]
    assert uncovered(inv["entries"], files) == ["data/raw/NEWPROVIDER_new_file.csv"]
    cut = copy.deepcopy(inv["entries"])[1:]
    assert uncovered(cut, tracked()) == [inv["entries"][0]["path"]]


def test_mutation_control_a_changed_file_is_a_hash_mismatch(tmp_path):
    m = _load_script()
    f = tmp_path / "x.csv"
    f.write_text("a,b\n1,2\n")
    before = m.sha256(f)
    f.write_text("a,b\n1,3\n")
    assert m.sha256(f) != before


def test_the_classifier_has_no_unclassified_tracked_file_and_flags_a_new_unknown_layout():
    m = _load_script()
    assert [f for f in tracked() if m.classify(f) == "unclassified"] == []
    assert m.classify("data/raw/unexpected/dir/file.bin") == "unclassified"


def test_gitignore_names_only_the_new_proposed_local_path_and_it_is_ignored():
    text = (ROOT / ".gitignore").read_text()
    assert "data/acquired/" in text
    assert subprocess.run(["git", "check-ignore", "-q", "data/acquired/x.csv"], cwd=ROOT).returncode == 0
    assert subprocess.run(["git", "check-ignore", "-q", "data/raw/AGG.csv"], cwd=ROOT).returncode != 0          # existing committed data stays tracked
