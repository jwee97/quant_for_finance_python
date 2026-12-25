"""S14.0.27 round-4 fixer tests (A-001): derived experiments inherit the WEAKEST parent status (nested chains), model selection / research studies / governance approval / the CLI refuse or label an unvalidated
experiment, the order helper fails closed for an unhashable status, the acknowledge flags are the literal True. Synthetic data only; isolated roots."""
from __future__ import annotations

import json
import types

import pytest

from src.benchmarks import validation_status as vs
from src.ml import model_selection as ms
from tests.test_verify_s14027_r4_surfaces import ENV, _log, isolated, reg  # noqa: F401  (fixtures and the synthetic logger of the independent verification)


def test_a_nested_chain_unvalidated_to_child_to_grandchild_stays_unvalidated_under_enforce(reg, monkeypatch):
    _log(reg, "b", "ridge", {}, "enforce", 1.0, monkeypatch, parent_id="lstm_unval")                 # a NON-neural child of an unvalidated parent
    _log(reg, "c", "lstm", {"epochs": 1}, "enforce", 2.0, monkeypatch, parent_id="b")
    assert reg.benchmark_status_of(reg.get_experiment("b")) == "unvalidated"
    assert reg.benchmark_status_of(reg.get_experiment("c")) == "unvalidated"
    assert reg.benchmark_status_of(reg.get_experiment("lstm_unval")) == "unvalidated"


def test_a_child_of_a_recorded_parent_is_recorded_and_a_child_of_a_ridge_parent_is_not_applicable(reg, monkeypatch):
    _log(reg, "k1", "lstm", {"epochs": 1}, "enforce", 1.0, monkeypatch, parent_id="lstm_rec")
    _log(reg, "k2", "ridge", {}, "enforce", 1.0, monkeypatch, parent_id="ridge1")
    assert reg.benchmark_status_of(reg.get_experiment("k1")) == "benchmark_recorded"
    assert reg.benchmark_status_of(reg.get_experiment("k2")) == "not_applicable"


def test_a_derivation_never_strengthens_a_status(reg, monkeypatch):
    _log(reg, "own_flag", "lstm", {"epochs": 1}, "flag", 1.0, monkeypatch, parent_id="ridge1")       # its own opt-down keeps it unvalidated whatever the parent is
    assert reg.benchmark_status_of(reg.get_experiment("own_flag")) == "unvalidated"
    for parents in (["benchmark_passed"], ["benchmark_recorded", "unknown/legacy"], ["unvalidated", "benchmark_passed"]):
        assert vs.rank(vs.inherit("benchmark_recorded", parents)) >= vs.rank("benchmark_recorded")


@pytest.mark.skip(reason="RETIRED (round 5): `retrained=True` alone is a claim; it is honoured only with fit evidence. Replaced by tests/test_s14027_fixer_round5.py::test_a_retrained_claim_without_fit_evidence_is_treated_as_derived")
def test_a_genuinely_new_training_run_is_not_a_derivation(reg, monkeypatch):
    monkeypatch.setenv(ENV, "enforce")
    cfg = {"name": "retrained", "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": "lstm", "params": {"epochs": 1}}, "signal": {"method": "rank"}}
    reg.log_experiment("retrained", cfg, "hr", "k", 0, parent_id="lstm_unval", retrained=True)
    assert reg.benchmark_status_of(reg.get_experiment("retrained")) == "benchmark_recorded"


def test_the_order_helper_and_the_acknowledge_flag_fail_closed():
    assert vs.rank(["x"]) == vs.UNKNOWN_RANK and vs.rank({"a": 1}) == vs.UNKNOWN_RANK and vs.weakest(["benchmark_passed", {"a": 1}]) == {"a": 1}
    with pytest.raises(ValueError):
        vs.refuse_unvalidated({"a": "unvalidated"}, acknowledged="yes", what="x")                       # a truthy string is not an acknowledgement
    with pytest.raises(ValueError):
        vs.refuse_unvalidated({"a": ["list"]}, acknowledged=1, what="x")
    assert vs.refuse_unvalidated({"a": "unvalidated"}, acknowledged=True, what="x")["exploratory"] is True


def test_selection_of_an_unvalidated_candidate_is_refused_and_acknowledged_selection_is_labelled(reg):
    policy = ms.SelectionPolicy(eligibility=ms.Eligibility(min_net_sharpe=None))
    with pytest.raises(ms.SelectionError, match="UNVALIDATED"):
        ms.select_saved(reg, ["lstm_unval", "ridge1"], policy, store=False)
    with pytest.raises(ms.SelectionError):
        ms.select_saved(reg, ["lstm_unval"], policy, store=False, acknowledge_unvalidated="true")
    out = ms.select_saved(reg, ["lstm_unval", "ridge1"], policy, store=False, acknowledge_unvalidated=True)
    assert out["validation_status"] == "unvalidated" and out["validation"]["exploratory"] is True and out["validation"]["formal_evidence"] is False
    assert ms.select_saved(reg, ["ridge1", "lstm_rec"], policy, store=False)["validation"]["exploratory"] is False


def test_governance_approval_of_an_unvalidated_experiment_is_refused(reg, monkeypatch):
    from src.ml import governance as gv

    monkeypatch.setattr(gv, "get_version", lambda registry, vid: {"experiment_id": "lstm_unval", "content": {}})
    with pytest.raises(gv.GovernanceError, match="UNVALIDATED"):
        gv.approve_deployment(reg, "sv-x", actor="a", note="n")


def test_research_artifact_carries_the_status_and_the_unvalidated_one_is_noted():
    import pandas as pd

    from src.research import extract

    idx = pd.bdate_range("2020-01-01", periods=30)
    rep = {"name": "e", "config": {"model": {"kind": "lstm"}, "dataset": {}, "signal": {}}, "metrics": {"oos": {}}}
    art = extract.ml_artifact(rep, pd.DataFrame({"net": 0.001}, index=idx), validation_status="unvalidated")
    assert art["refs"]["validation_status"] == "unvalidated" and art["notes"][0].startswith("EXPLORATORY")
    assert "validation_status" not in extract.ml_artifact(rep, pd.DataFrame({"net": 0.001}, index=idx))["refs"]


def test_the_research_comparison_blocks_a_ranking_with_an_unvalidated_member_and_exports_the_status():
    from src.research import compare

    base = {"kind": "ml_experiment", "evidence": "walk_forward", "data_kind": "platform", "context": {}, "config": {"target": "t", "horizon": 5}, "series": None, "metrics": {}, "attribution": None, "validation": None, "costs": {}}
    arts = [{**base, "id": "a", "title": "A", "refs": {"validation_status": "unvalidated"}}, {**base, "id": "b", "title": "B", "refs": {"validation_status": "not_applicable"}}]
    codes = {(i["code"], i["severity"]) for i in compare.all_issues(arts, None)}
    assert ("unvalidated_member", "blocks_ranking") in codes


def test_the_cli_refuses_forward_selection_and_governance_registration_of_an_unvalidated_experiment(reg, capsys):
    from src.ml import cli as mlcli

    a = types.SimpleNamespace(registry=str(reg.root), prices=None, experiment="lstm_unval", as_of=None, capital=1e5, no_record=False, json=False)
    assert mlcli.cmd_forward(a, {}) == 2 and "unvalidated" in capsys.readouterr().err.lower()
    s = types.SimpleNamespace(registry=str(reg.root), experiments=["lstm_unval"], policy=None, until=None, no_store=True, audit=False, json=False)
    assert mlcli.cmd_select(s, {}) == 2 and "unvalidated" in capsys.readouterr().err.lower()
    g = types.SimpleNamespace(registry=str(reg.root), experiment="lstm_unval", actor="a", register=True, limits=None, version=None, halt=None, resume=None, rollback_to=None, recovery=None, approve=None, stage="production", json=False)
    assert mlcli.cmd_governance(g, {}) == 2 and "unvalidated" in capsys.readouterr().err.lower()
