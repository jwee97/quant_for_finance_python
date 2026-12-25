"""Licence gate staged enforcement, stages 2-3 and the stage-5 record schema (src/dataplatform/gate_stages.py), and the A2-001 amendment (no override). Written by the implementer: it is NOT the stage-4 independent
verification. Synthetic only; no network; nothing is activated."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, registry

ROOT = Path(__file__).resolve().parents[1]


def test_mapping_is_total_uses_only_owner_operations_and_every_path_is_classified():
    mv = S.mapping_verification()
    assert mv["complete"] and mv["unmapped"] == [] and mv["stray"] == [] and mv["unknown_owner_operations"] == [] and mv["unclassified"] == [] and mv["n_paths"] == len(gate.PATHS)
    assert set(S.GATE_CLASS.values()) <= set(S.GATE_CLASSES)


def test_all_eleven_owner_operations_are_used_or_covered_by_the_registry_map():
    used = {o for ops in S.PATH_OWNER_OPERATIONS.values() for o in ops}
    assert used <= set(registry.OWNER_OPERATIONS) and len(registry.OWNER_OPERATIONS) == 11
    assert {"acquisition", "retention", "internal_display", "derived_data_generation", "derived_result_export", "raw_data_export", "repository_bundling", "redistribution"} <= used


def test_a_missing_or_invented_mapping_is_detected(monkeypatch):
    monkeypatch.setitem(S.PATH_OWNER_OPERATIONS, "route.viz_export", ("derived_result_export", "teleportation"))
    assert "teleportation" in S.mapping_verification()["unknown_owner_operations"] and not S.mapping_verification()["complete"]
    monkeypatch.delitem(S.PATH_OWNER_OPERATIONS, "route.viz_export")
    assert "route.viz_export" in S.mapping_verification()["unmapped"]


def test_gaps_between_the_legacy_entry_and_the_owner_operations_are_listed_and_the_staged_decision_uses_the_owner_rights():
    gaps = {g["path"]: g for g in S.mapping_verification()["gaps"]}
    assert "retention" in gaps["writer.state"]["owner_needs_additionally"] and {"access", "retention"} <= set(gaps["writer.ingest"]["owner_needs_additionally"])
    assert set(S.required_registry_operations("writer.ingest")) == {"access", "retention"}


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. round 5 classifies route.lab_dynamic, route.storage_backup and route.training_archive as internal workflows (V5-F1..F3, amendment A2-001): 23 of 39 paths refuse; corrected in test_verify_phase2_gatestage5.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_export_paths_with_undeclared_scope_are_denied():
    for pid in ("route.viz_export", "route.research_export", "writer.reports", "writer.scripts", "client.download", "route.lab_dynamic"):
        d = S.staged_decision(pid)
        assert S.GATE_CLASS[pid] == "export" and d.would_refuse and not d.internal_unscoped, pid


def test_committed_data_with_declared_datasets_is_denied_because_redistribution_is_not_confirmed():
    for pid in ("data.committed_etf_csv", "data.committed_macro", "data.committed_factors", "data.committed_crypto", "data.committed_fomc_text"):
        d = S.staged_decision(pid)
        assert d.would_refuse and any("redistribution" in r["operation"] or r["operation"] in ("repository_bundling", "redistribution") for r in d.refusals), pid


# RETIRED (gate stage round 3, Dec 25): writer.ingest is no longer class 'internal' (V3-G-C1: ingest into the tracked data/raw is not 'nothing leaves the tree'); the other six internal paths are re-asserted in the new file. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage3.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_internal_workflows_with_unknown_scope_are_not_blocked_and_say_so():
    for pid in ("writer.state", "writer.ingest", "writer.append_logs", "writer.experiment_cache", "route.health_snapshots", "route.health_report", "writer.model_serialisation"):
        d = S.staged_decision(pid)
        assert S.GATE_CLASS[pid] == "internal" and not d.would_refuse and d.internal_unscoped and "awaiting independent verification" in d.note, pid


def test_internal_workflow_with_declared_unknown_dataset_is_still_denied_unknown_is_denied():
    d = S.staged_decision("writer.ingest", ("deribit/perpetual_daily_funding",))
    assert d.would_refuse and not d.internal_unscoped and {"access", "retention"} >= {r["operation"] and registry.owner_operation_requirements(r["operation"])[0] for r in d.refusals}
    assert S.staged_decision("writer.ingest", ("nobody/nothing",)).would_refuse


def test_third_party_code_carries_no_provider_data():
    for pid in ("client.vendor_echarts", "package.webapp_static"):
        d = S.staged_decision(pid)
        assert S.GATE_CLASS[pid] == "not_provider_data" and not d.would_refuse


def test_unknown_path_is_denied():
    assert S.staged_decision("route.does_not_exist").would_refuse


def test_no_override_exists_anywhere_a2_001():
    for fn in (S.staged_decision, gate.check_path, gate.check_bundle, gate.guard, registry.licence_gate, S.validate_activation_record):
        params = set(inspect.signature(fn).parameters)
        assert not (params & {"override", "force", "reason", "operator", "bypass", "allow"}), (fn.__name__, params)
    with pytest.raises(TypeError):
        S.staged_decision("route.viz_export", override=True)
    with pytest.raises(TypeError):
        gate.guard("route.viz_export", override="because")


def test_an_enforced_guard_cannot_be_talked_past_a_missing_right():
    with pytest.raises(registry.LicenceError):
        gate.guard("data.committed_etf_csv", mode="enforce")
    assert gate.check_path("data.committed_etf_csv", mode="enforce").effective_allowed is False


def test_amendment_record_exists_with_verbatim_superseded_wording_and_denominator_unchanged():
    t = (ROOT / "docs" / "phase_ii" / "amendments.md").read_text()
    assert "A2-001" in t and "export of a flagged dataset needs explicit override logged." in t and "NOT independently verified" in t
    rows = [l for l in (ROOT / "tracking" / "phase_ii_requirements.csv").read_text().splitlines() if l.startswith("P24.14.01,")]
    assert len(rows) == 1 and "export of a flagged dataset needs explicit override logged." in rows[0]            # the planning wording is pinned by the consolidation test; the amendment supersedes it here


def test_stage_table_has_five_stages_none_active_and_stage_four_is_independent_and_not_started():
    assert [s["stage"] for s in S.STAGES] == [1, 2, 3, 4, 5]
    assert S.STAGES[3]["independent"] and S.STAGES[3]["status"] == "not_started" and S.STAGES[4]["status"] == "not_active"
    assert S.activation_state()["active"] is False and not (ROOT / S.ACTIVATION_FILE).exists()
    assert gate.current_mode({})["mode"] == "shadow"


def _record(**kw):
    rec = {"activated_on": "2027-01-15", "commit": "a" * 40, "mode": "enforce", "mapping_digest": S.mapping_digest(), "independent_verifier": "stage-4-verifier", "verification_report": "reports/gate_stage4.md", "owner_approval_ref": "owner-msg-1"}
    rec.update(kw)
    return rec


# RETIRED (gate stage round 2, Dec 25): its record has a future date, a fake commit and a missing report, refused since round 2. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_activation_record_schema_accepts_a_complete_record():
    assert S.validate_activation_record(_record())["mode"] == "enforce"


@pytest.mark.parametrize("bad", [dict(activated_on="15 Jan 2027"), dict(activated_on="2027-01-15\n"), dict(commit="abc"), dict(commit="A" * 40), dict(mode="shadow"), dict(mapping_digest="0" * 64),
                                 dict(independent_verifier="gate-stage-implementer"), dict(independent_verifier=""), dict(owner_approval_ref=""), dict(extra="x")])
def test_activation_record_schema_refuses_bad_records(bad):
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(_record(**bad))


# RETIRED (gate stage round 2, Dec 25): same record premise. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_activation_state_reads_only_a_valid_file_and_never_changes_the_mode(tmp_path):
    (tmp_path / "config").mkdir()
    f = tmp_path / S.ACTIVATION_FILE
    f.write_text(json.dumps(_record()))
    assert S.activation_state(tmp_path)["active"] is True
    f.write_text(json.dumps(_record(commit="x")))
    assert S.activation_state(tmp_path)["active"] is False
    f.write_text("not json")
    assert S.activation_state(tmp_path)["active"] is False
    assert gate.current_mode({})["mode"] == "shadow"                                                       # a valid record is a report, it does not flip the gate


def test_mapping_digest_changes_when_the_mapping_changes(monkeypatch):
    d = S.mapping_digest()
    monkeypatch.setitem(S.PATH_OWNER_OPERATIONS, "route.viz_export", ("derived_result_export", "publication"))
    assert S.mapping_digest() != d
    with pytest.raises(S.GateStageError):
        S.validate_activation_record(_record(mapping_digest=d))


def test_report_summary_is_consistent():
    r = S.report()
    assert r["summary"]["paths"] == len(gate.PATHS) and r["summary"]["internal_unscoped_allowed"] == sum(1 for p in S.GATE_CLASS.values() if p == "internal") and r["activation"]["active"] is False
