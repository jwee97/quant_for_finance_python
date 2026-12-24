"""INDEPENDENT verification of row S14.0.27 against the AMENDED MASTER_SPEC text (docs/spec_amendments.md, A-001): operator-floor and environment defaults, the policy registry's tier behaviour for every
registered policy, the four derived target families (rank, riskadj, resid_ret, sector_ret) and the stale-text check.

The verifier wrote none of the code. Controls pass; defects are STRICT xfail pins that fail under ``--runxfail`` for the stated reason. Synthetic prices only; no protected holdout is read; the benchmark registry
(src/benchmarks/policy.py) and the gate (src/mllab/gate.py) are used read-only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.benchmarks import policy as bp
from src.mllab import gate
from tests.gate_helpers import default_prices

ROOT = Path(__file__).resolve().parents[1]
ENV = "QUANT_BENCHMARK_GATE"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    prior = gate.ROOT
    gate.configure(tmp_path)
    yield
    gate.ROOT = prior


# ------------------------------------------------------------------------------------------------------------------ (4) environment defaults
def test_unset_environment_means_enforce_and_formal_and_is_not_a_floor():
    assert gate.env_mode() == "enforce" and gate.DEFAULT_MODE == "enforce" and gate.env_is_floor() is False
    assert bp.research_mode({}) == "formal" and bp.research_mode(None) == "formal" and bp.operator_floor() is False
    with pytest.raises(ValueError, match="no benchmark ladder"):
        gate.check(gate.app_root(), 5, "lstm", {}, None)                                   # default: a neural network without a ladder is REFUSED


def test_flag_is_only_ever_an_explicit_opt_in_and_is_labelled_unvalidated(monkeypatch):
    out = gate.check(gate.app_root(), 5, "lstm", {"benchmark_gate": "flag"}, None)         # explicit request-level opt-down (the unset environment is not a floor)
    assert out["status"] == "missing" and out["validation_status"] == "unvalidated" and out["promotion_eligible"] is False and "FLAGGED" in out["warning"]
    monkeypatch.setenv(ENV, "flag")
    assert gate.env_mode() == "flag"
    out = gate.check(gate.app_root(), 5, "lstm", {}, None)
    assert out["validation_status"] == "unvalidated" and out["promotion_eligible"] is False


def test_off_needs_a_reason_and_is_a_labelled_waiver_and_is_not_an_environment_value(monkeypatch):
    with pytest.raises(ValueError, match="benchmark_override"):
        gate.check(gate.app_root(), 5, "lstm", {"benchmark_gate": "off"}, None)
    out = gate.check(gate.app_root(), 5, "lstm", {"benchmark_gate": "off", "benchmark_override": "verifier probe"}, None)
    assert out["status"] == "overridden" and out["validation_status"] == "unvalidated" and out["promotion_eligible"] is False and "WAIVED" in out["warning"]
    monkeypatch.setenv(ENV, "off")
    with pytest.raises(ValueError, match="must be one of"):                                # the ML path fails closed on an environment value of 'off'
        gate.env_mode()


def test_the_explicit_floor_cannot_be_lowered_by_a_request_and_removes_the_exploratory_mode(monkeypatch):
    monkeypatch.setenv(ENV, "enforce")
    assert gate.env_is_floor() and bp.operator_floor()
    for body in ({"benchmark_gate": "flag"}, {"benchmark_gate": "off", "benchmark_override": "x"}):
        with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE=enforce"):
            gate.mode_from(body)
    with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE=enforce"):
        bp.research_mode({"research_mode": "exploratory"})
    assert bp.research_mode({"research_mode": "formal"}) == "formal"


@pytest.mark.parametrize("bad", ["ENFORCE", " enforce", "off", "garbage", ""])
@pytest.mark.xfail(strict=True, reason="PIN F1: an invalid QUANT_BENCHMARK_GATE value (typo 'ENFORCE', padded ' enforce', 'off', garbage, empty) fails CLOSED on the ML path (gate.env_mode raises) but "
                   "benchmarks.policy.operator_floor() tests only the exact string 'enforce', so research_mode({'research_mode': 'exploratory'}) is silently ALLOWED on every policy route "
                   "(distribution, GNN, hedging, scenarios, neural SDE, DAG): an operator who mistypes the floor has no floor")
def test_pin_an_invalid_environment_value_must_not_enable_the_exploratory_mode(monkeypatch, bad):
    monkeypatch.setenv(ENV, bad)
    with pytest.raises(ValueError):
        gate.env_mode()                                                                    # control inside the pin: the ML path does refuse
    with pytest.raises(ValueError):                                                        # the policy routes must refuse too (fail closed); they return 'exploratory'
        bp.research_mode({"research_mode": "exploratory"})


# ------------------------------------------------------------------------------------------------------------------ (2) the tiers of EVERY registered policy
@pytest.mark.parametrize("pid", sorted(bp.POLICIES))
def test_every_policy_exploratory_status_is_unvalidated_and_never_promotable(pid):
    st = bp.exploratory_status(pid)
    assert st["validation_status"] == "unvalidated" and st["promotion_eligible"] is False and st["verdict"] is None and "UNVALIDATED" in st["label"]
    ok, why = bp.promotion_check(st)
    assert ok is False and "unvalidated" in why
    stamped = bp.stamp({"x": 1, "benchmark_policy": st, "validation_status": "unvalidated"}, {"validation_status": bp.PASSED})
    assert stamped["validation_status"] == "unvalidated"                                   # a later 'passed' stamp cannot overwrite the stricter label


@pytest.mark.parametrize("pid", sorted(bp.POLICIES))
def test_every_policy_formal_without_a_runner_is_refused_and_with_a_runner_is_allowed_inline(pid, tmp_path):
    p = bp.get(pid)
    if p.runner_status == "not_implemented":
        with pytest.raises(ValueError, match="NOT implemented"):
            bp.gate_inline(tmp_path, pid, {}, "probe")
        with pytest.raises(ValueError, match="NOT implemented"):
            bp.gate_inline(tmp_path, pid, {"research_mode": "formal"}, "probe")
    assert bp.gate_inline(tmp_path, pid, {"research_mode": "exploratory"}, "probe") == "exploratory"          # the explicit opt-in is always logged
    assert bp.read(tmp_path, bp.EVENTS)[-1]["tier"] == "exploratory"


@pytest.mark.parametrize("pid", sorted(bp.POLICIES))
def test_every_policy_formal_status_fails_closed_for_failed_records_and_non_promotable_sources(pid):
    p = bp.get(pid)
    failed = bp.formal_status(pid, {"verdict": "failed", "source": "platform", "identity": {"hash": "x"}, "criteria": {}, "baselines": {}})
    assert failed["promotion_eligible"] is False and bp.promotion_check(failed)[0] is False
    simulated = bp.formal_status(pid, {"verdict": "passed", "source": "simulated", "identity": {"hash": "x"}, "criteria": {}, "baselines": {}})
    if "simulated" not in p.promotable_sources:
        assert simulated["promotion_eligible"] is False and bp.promotion_check(simulated)[0] is False
    for bad in (None, {}, {"validation_status": "benchmark_passed"}, {"validation_status": "benchmark_passed", "promotion_eligible": True, "promotion_blockers": ["x"]}, "passed"):
        assert bp.promotion_check(bad)[0] is False                                         # missing / malformed / contradictory statuses fail closed


def test_incomplete_or_tampered_evidence_is_never_stored_as_if_it_counted(tmp_path):
    ev = {"policy": "network.gnn", "version": 1, "identity": {"spec": {"a": 1}, "hash": "deadbeef"}, "baselines": {}, "candidate": None, "paired": {}, "partition": {"n_eval": 5}, "tuning_budget": {}, "source": "platform"}
    with pytest.raises(ValueError, match="incomplete"):
        bp.record(tmp_path, ev)
    assert bp.read(tmp_path) == []


# ------------------------------------------------------------------------------------------------------------------ (3) the four target families
PRICES = default_prices(n_assets=6, n_days=420, seed=5)
ASSETS = [str(c) for c in PRICES.columns]
GROUPS = {a: ("g1" if i % 2 == 0 else "g2") for i, a in enumerate(ASSETS)}
FAMILIES = ("excess_ret", "rank", "riskadj", "resid_ret", "sector_ret")


def _ladder(root, family, h=5):
    extra = {"groups_hash": gate.groups_hash(GROUPS), "classification_pit": False} if family == "sector_ret" else ({"benchmark": ASSETS[0]} if family == "resid_ret" else None)
    ds = gate.ladder_dataset(PRICES, h, "panelhash", target=family, extra=extra)
    return gate.record_ladder(root, h, ("naive", "ridge", "lasso"), "ridge", [], "verifier-probe", dataset=ds)


def _identity(family, h=5, groups=GROUPS, benchmark=ASSETS[0]):
    return gate.request_identity({"target": f"{family}_{h}", "horizon": h, "universe": ASSETS}, PRICES, groups=groups, benchmark=benchmark)


@pytest.mark.parametrize("ladder_family", FAMILIES)
@pytest.mark.parametrize("request_family", ("fwd_ret", *FAMILIES))
def test_a_ladder_unlocks_only_its_own_target_family(tmp_path, ladder_family, request_family):
    _ladder(tmp_path, ladder_family)
    got = gate.find(tmp_path, 5, _identity(request_family)) is not None
    want = (ladder_family == request_family) or (request_family in ("fwd_ret", "excess_ret") and ladder_family == "excess_ret")
    assert got is want, (ladder_family, request_family)


@pytest.mark.parametrize("target", ["fwd_vol", "direction", "topbottom", "barrier", "vol", "garbage"])
def test_unsupported_targets_stay_refused_even_with_every_ladder(tmp_path, target):
    for f in FAMILIES:
        _ladder(tmp_path, f)
    assert gate.find(tmp_path, 5, _identity(target)) is None
    with pytest.raises(ValueError, match="no benchmark ladder"):
        gate.check(tmp_path, 5, "lstm", {}, _identity(target))


def test_sector_ret_binds_the_group_map_and_resid_ret_binds_the_benchmark(tmp_path):
    _ladder(tmp_path, "sector_ret")
    _ladder(tmp_path, "resid_ret")
    other = {a: "g1" for a in ASSETS}
    assert gate.find(tmp_path, 5, _identity("sector_ret", groups=GROUPS)) is not None
    assert gate.find(tmp_path, 5, _identity("sector_ret", groups=other)) is None
    assert gate.find(tmp_path, 5, _identity("resid_ret")) is not None
    assert gate.find(tmp_path, 5, _identity("resid_ret", benchmark=ASSETS[1])) is None


@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_has_a_real_operator_floor_path_and_never_reports_validated(tmp_path, monkeypatch, family):
    ident = _identity(family)
    with pytest.raises(ValueError, match="no benchmark ladder"):                                           # unset env: default enforce, no ladder
        gate.check(tmp_path, 5, "lstm", {}, ident)
    rec = gate.check(tmp_path, 5, "lstm", {"benchmark_gate": "flag"}, ident)                               # explicit opt-down: labelled
    assert rec["validation_status"] == "unvalidated" and rec["promotion_eligible"] is False
    _ladder(tmp_path, family)
    rec = gate.check(tmp_path, 5, "lstm", {}, ident)
    assert rec["status"] == "satisfied" and rec["validation_status"] == "benchmark_recorded"               # a ladder RECORD exists; the network was not compared: never 'validated'
    monkeypatch.setenv(ENV, "enforce")
    with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE=enforce"):
        gate.check(tmp_path, 5, "lstm", {"benchmark_gate": "flag"}, ident)                                 # the floor holds for every family
    other = next(f for f in FAMILIES if f != family and not (family == "excess_ret" and f == "excess_ret"))
    with pytest.raises(ValueError, match="no benchmark ladder"):
        gate.check(tmp_path, 5, "lstm", {}, _identity(other))                                              # and a ladder of another family does not unlock it under the floor


def test_the_target_coverage_table_names_all_four_families_with_an_operator_floor_entry(tmp_path):
    rows = {r["target"]: r for r in bp.target_coverage(tmp_path)}
    for f in ("rank", "riskadj", "resid_ret", "sector_ret"):
        assert f in rows and "QUANT_BENCHMARK_GATE=enforce" in rows[f]["operator_floor"] and rows[f]["unit"]
    assert "NOT point in time" in rows["sector_ret"]["point_in_time"]                                       # the static classification is stated, not hidden


# ------------------------------------------------------------------------------------------------------------------ stale text after A-001
@pytest.mark.xfail(strict=True, reason="PIN F2: benchmarks.policy.SPEC_DISCREPANCY.status (served by GET /api/ml/benchmark-policies as report()['spec_discrepancy']) still says 'AWAITING OWNER APPROVAL: the mandatory "
                   "wording has no exception ... not an approved amendment' although MASTER_SPEC.md S14.0.27 was amended on 2026-12-23 (A-001): the API reports the opposite of the register")
def test_pin_the_api_does_not_report_the_amended_discrepancy_as_awaiting_approval(tmp_path):
    spec = (ROOT / "MASTER_SPEC.md").read_text()
    assert "(Amended 2026-12-23 by owner authorisation" in spec                            # control inside the pin: the amendment is in the literal text
    status = bp.report(tmp_path)["spec_discrepancy"]["status"]
    assert "AWAITING OWNER APPROVAL" not in status.upper() and "NOT AN APPROVED AMENDMENT" not in status.upper()


def test_the_amended_text_is_verbatim_and_the_register_records_old_and_new_text():
    spec = (ROOT / "MASTER_SPEC.md").read_text()
    reg = (ROOT / "docs" / "spec_amendments.md").read_text()
    m = re.search(r"\*\*New text \(verbatim\)\*\*: \"(.+)\"\n", reg)
    assert m, "the register has no verbatim new text"
    assert m.group(1) in spec, "the amended wording in the register is not verbatim in MASTER_SPEC.md"
    assert "require meaningful benchmarks before complex neural architectures" in reg                      # the old text is preserved in the register
    for needle in ("explicitly requested research mode", "unvalidated", "protected holdout", "launder", "task-appropriate"):
        assert needle in m.group(1)
