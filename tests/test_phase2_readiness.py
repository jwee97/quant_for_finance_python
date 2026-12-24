"""Guards for PHASE_II_WAVE1_READINESS.md: generated blocks, reference register, identifiers, layering simulation.

Documents only: these tests read the tracker, the architecture checker and the document; they import nothing from src except through the generator's own demonstration.
"""
from __future__ import annotations

import csv
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "PHASE_II_WAVE1_READINESS.md"


@pytest.fixture(scope="module")
def ready():
    spec = importlib.util.spec_from_file_location("phase2_readiness", ROOT / "scripts" / "phase2_readiness.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phase2_readiness"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ids():
    with open(ROOT / "tracking" / "phase_ii_requirements.csv", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def test_generated_blocks_are_not_stale(ready):
    assert ready.main(["--check"]) == 0


def test_every_generated_block_is_present_once():
    text = DOC.read_text()
    for name in ("counts", "p01_tables", "graph", "layers", "register", "identity_demo"):
        assert text.count(f"<!-- BEGIN GENERATED:{name} -->") == 1, name
        assert text.count(f"<!-- END GENERATED:{name} -->") == 1, name
    assert "\nx\n" not in text, "an unfilled generated placeholder"


def test_register_covers_every_p01_reference(ready):
    rs = ready.p2.read_rows()
    assert ready.register_coverage(rs) == []


def test_register_statuses_are_on_the_ladder(ready):
    rows = list(csv.DictReader(open(ROOT / "docs" / "phase_ii" / "wave1_reference_register.csv", newline="")))
    assert rows
    allowed = set(ready.LADDER) | {ready.UNVERIFIED}
    assert {r["status"] for r in rows} <= allowed
    for r in rows:
        if r["status"] == ready.UNVERIFIED:
            assert not r["doi"], f"{r['key']}: a DOI must not be stated for an unverified reference"
        if r["status"] in ("methodologically reviewed", "numerically reproduced", "empirically replicated", "extended"):
            pytest.fail(f"{r['key']}: no reference was read in full; status {r['status']} is not supported")


def test_identifiers_in_document_exist_in_tracker(ids):
    found = set(re.findall(r"P\d{2}\.\d+\.\d{2}", DOC.read_text()))
    assert found
    assert not (found - set(ids)), sorted(found - set(ids))


def test_wave1_section_names_every_p24_p0_p1_row(ids):
    text = DOC.read_text()
    sec = text.split("## 5. Wave 1 implementation assignments", 1)[1].split("## 6.", 1)[0]
    need = [i for i, r in ids.items() if i.startswith("P24.") and r["priority"] in ("P0", "P1")]
    assert need
    assert [i for i in need if i not in sec] == []


def test_layering_simulation_unchanged_and_negative_controls_detected(ready):
    edges, g, cyc, members, reach = ready._graphs()
    base = [sorted(c) for c in cyc]
    for name, spec in ready.PROPOSED.items():
        s = ready.simulate(edges, name, spec["layer"], spec["imports"], ready.ca.LAYERS)
        assert [sorted(c) for c in s["cycles"]] == base, name
        assert s["own_upward"] == []
        assert not set(spec["imports"]) & reach
    s = ready.simulate(edges, "dataplatform", 2, (*ready.PROPOSED["dataplatform"]["imports"], "marketdata"), ready.ca.LAYERS)
    assert [sorted(c) for c in s["cycles"]] != base
    s = ready.simulate(edges, "rates", 3, (*ready.PROPOSED["rates"]["imports"], "derivatives"), ready.ca.LAYERS)
    assert [sorted(c) for c in s["cycles"]] != base


def test_merged_packages_not_in_layers_diff(ready):
    diff = ready.layers_diff()
    assert '"rates": 3' in diff
    added = [ln for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    assert added and all('"dataplatform"' not in ln.replace('"store": 2', "") or ln.count('"dataplatform"') == 0 for ln in added)
    assert ready.ca.LAYERS["dataplatform"] == 2 and ready.ca.LAYERS["experiment"] == 6


# RETIRED (gate stage re-baseline, Dec 24): superseded premise, assertion left untouched. S14.0.27 amendment is applied (A-001); see test_exploratory_amendment_is_applied_and_original_draft_is_quoted_verbatim_in_the_readiness_document. New file: tests/test_verify_phase2_gatestage_rebaseline.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above and tests/test_verify_phase2_gatestage_rebaseline.py)")
def test_exploratory_amendment_text_is_verbatim():
    kl = (ROOT / "KNOWN_LIMITATIONS.md").read_text()
    doc = DOC.read_text()
    amend = re.search(r'Proposed amendment \(for the owner to approve or reject; NOT applied\): "(.+?)"\n', kl).group(1)
    assert amend in doc
    spec = [ln for ln in (ROOT / "MASTER_SPEC.md").read_text().splitlines() if "require meaningful benchmarks before complex neural architectures" in ln]
    assert spec and "Prevent leakage via scaling, tuning, feature selection, graph construction and overlapping labels; require meaningful benchmarks before complex neural architectures." in doc


def test_policy_proposals_do_not_collide_with_existing_architectures():
    sys.path.insert(0, str(ROOT))
    from src.benchmarks import policy as pol
    taken = {a for p in pol.POLICIES.values() for a in p.architectures}
    keys = set(re.findall(r"`((?:ts|micro|meta|online|regime):[a-z0-9_]+)`", DOC.read_text()))
    assert keys
    assert not keys & taken
    for pid in re.findall(r"`((?:ts|micro|meta|online|regime|dist)\.[a-z_]+)`", DOC.read_text()):
        if pid == "dist.mdn_pnn":
            assert pid in pol.POLICIES
        else:
            assert pid not in pol.POLICIES, pid


def test_script_writes_only_the_document(ready):
    src = (ROOT / "scripts" / "phase2_readiness.py").read_text()
    assert "write_text(" in src and src.count("write_text(") == 1
