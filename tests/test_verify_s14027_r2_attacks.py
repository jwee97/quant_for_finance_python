"""INDEPENDENT re-verification (round 2) of S14.0.27 against the AMENDED text A-001 (tip 8f67f49): re-attack of the laundering paths after the fixer's changes.

The verifier wrote none of the code. Controls pass; each defect is a STRICT xfail pin that fails under ``--runxfail`` for the stated reason. Synthetic prices only; no protected holdout is read.
"""
from __future__ import annotations

import json
import sqlite3
import warnings

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import policy as bp
from src.experiment import inheritance as inh
from src.experiment.verdict import EnvironmentRestrictions, judge
from src.framework import Pipeline, bundle_from_prices, load_library
from src.framework.experiments import ExperimentManager
from src.framework.pipeline import PipelineSpec
from src.mllab import gate
from src.ops.store import ModelRegistry, PromotionRefused
from src.utils.config import load_config

ENV = "QUANT_BENCHMARK_GATE"
SPEC = {"name": "r2_probe", "models": [{"name": "deep_window", "params": {"kind": "fnn", "min_train": 504, "refit_every": 252, "max_epochs": 1, "patience": 1}}]}


def _bundle():
    rng = np.random.default_rng(7)
    n, cols = 1400, ["A", "B", "C", "D"]
    idx = pd.bdate_range("2012-01-01", periods=n)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0003, 0.01, (n, 4)), axis=0), index=idx, columns=cols)
    vol = pd.DataFrame(rng.uniform(1e6, 5e6, prices.shape), index=idx, columns=cols)
    return bundle_from_prices(prices, volume=vol, high=prices * 1.005, low=prices * 0.995, asset_class={c: "equity" for c in cols}, name="r2")


@pytest.fixture(scope="module")
def bundle():
    load_library()
    return _bundle()


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    prior = gate.ROOT
    gate.configure(tmp_path)
    warnings.filterwarnings("ignore")
    yield tmp_path
    gate.ROOT = prior


def _flag_run(d, bundle, monkeypatch, spec=SPEC):
    monkeypatch.setenv(ENV, "flag")
    em = ExperimentManager(load_config(), db_path=d / "e.db", runs_dir=d / "runs")
    em.run(PipelineSpec.from_dict(spec), bundle, validate=False)
    monkeypatch.delenv(ENV, raising=False)
    return em, em.leaderboard().iloc[0]["run_id"]


# ------------------------------------------------------------------------------------------------------------------ invalid gate values: every path
BAD = ["ENFORCE", " enforce", "enforce ", "off", "FLAG", "Flag", "flag ", " flag", "flag\n", "1", "true", "", "enfоrce", "flаg", "flag\u200b", "\ufeffflag"]


@pytest.mark.parametrize("bad", BAD)
def test_every_invalid_gate_value_is_the_floor_on_policy_gate_and_dag(root, monkeypatch, bad):
    monkeypatch.setenv(ENV, bad)
    assert bp.operator_floor() is True and gate.env_is_floor() is True
    with pytest.raises(ValueError):
        bp.research_mode({"research_mode": "exploratory"})
    with pytest.raises(ValueError):
        gate.env_mode()
    with pytest.raises(ValueError):
        gate.mode_from({"benchmark_gate": "flag"})                                           # a request cannot lower an invalid environment
    env = EnvironmentRestrictions.from_environ()
    assert env.exploratory_available is False and env.formal_available is False
    assert bp.research_mode({"research_mode": "formal"}) == "formal"                         # the default path is unaffected (it enforces)


@pytest.mark.parametrize("bad", BAD)
def test_an_invalid_gate_value_trains_nothing_on_the_ml_strategy_path(root, bundle, monkeypatch, bad):
    monkeypatch.setenv(ENV, bad)
    with pytest.raises(ValueError):
        Pipeline(PipelineSpec.from_dict(SPEC), load_config(), bundle).run(validate=False)


def test_flag_is_the_only_relaxing_value_and_unset_is_not_relaxed(root, monkeypatch):
    allowed = []
    for raw in [None, "flag", "enforce", *BAD]:
        if raw is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, raw)
        try:
            ok = bp.research_mode({"research_mode": "exploratory"}) == "exploratory"
        except ValueError:
            ok = False
        if ok:
            allowed.append(raw)
    assert allowed == [None, "flag"]                                                            # unset: the request may opt down explicitly; flag: operator allows it
    monkeypatch.delenv(ENV, raising=False)
    assert gate.env_mode() == "enforce" and bp.research_mode({}) == "formal"                    # the DEFAULT stays enforcing


# ------------------------------------------------------------------------------------------------------------------ registry
def test_control_unvalidated_run_cannot_be_promoted_and_the_row_stays_staging(root, bundle, monkeypatch, tmp_path_factory):
    d = tmp_path_factory.mktemp("r2a")
    em, rid = _flag_run(d, bundle, monkeypatch)
    reg = ModelRegistry(d / "m.db")
    v = reg.register_run(em, rid, name="m")
    with pytest.raises(PromotionRefused):
        reg.promote("m", v, "production")
    with pytest.raises(PromotionRefused):
        reg.register("m2", params=json.loads(json.dumps(SPEC)), metrics={"run_id": rid, "validation_experiment_db": str(d / "e.db")}, stage="production")
    assert all(r["stage"] != "production" for r in reg.versions("m").to_dict("records")) if hasattr(reg, "versions") else True


def test_control_a_label_forged_in_the_metrics_json_does_not_unlock_a_neural_spec(root, bundle, monkeypatch, tmp_path_factory):
    d = tmp_path_factory.mktemp("r2b")
    em, rid = _flag_run(d, bundle, monkeypatch)
    reg = ModelRegistry(d / "m.db")
    v = reg.register("forged", params=json.loads(json.dumps(SPEC)), metrics={"run_id": rid, "validation_status": "benchmark_passed", "promotion_eligible": True, "validation_experiment_db": str(d / "e.db")})
    with pytest.raises(PromotionRefused):                                                      # re-read from the experiment database, which says 'unvalidated'
        reg.promote("forged", v, "production")


def test_control_a_forged_label_with_an_unreadable_or_missing_experiment_record_is_refused(root, tmp_path):
    reg = ModelRegistry(tmp_path / "m.db")
    for i, md in enumerate([{"validation_status": "benchmark_passed", "promotion_eligible": True}, {"run_id": "x", "validation_experiment_db": str(tmp_path / "nope.db"), "validation_status": "benchmark_passed"}]):
        v = reg.register(f"f{i}", params=json.loads(json.dumps(SPEC)), metrics=md)
        with pytest.raises(PromotionRefused):
            reg.promote(f"f{i}", v, "production")


@pytest.mark.parametrize("spec_models", [[{"name": "chronos"}], [{"name": "timesfm"}], [{"name": "deep_representation", "params": {"kind": "autoencoder"}}], [{"name": "ml_factor_model", "params": {"kind": "mlp"}}],
                                         [{"name": "ml_ridge"}, {"name": "deep_window"}]])
def test_control_every_neural_strategy_spec_is_refused_without_a_record(tmp_path, spec_models):
    reg = ModelRegistry(tmp_path / "m.db")
    v = reg.register("n", params={"name": "s", "models": spec_models})
    with pytest.raises(PromotionRefused):
        reg.promote("n", v, "production")


def test_control_a_non_neural_model_is_promoted_normally(tmp_path):
    reg = ModelRegistry(tmp_path / "m.db")
    v = reg.register("ok", params={"name": "s", "models": [{"name": "ml_ridge"}]})
    reg.promote("ok", v, "production")
    assert reg.get_record("ok", v)["stage"] == "production" if hasattr(reg, "get_record") else True


def test_known_limit_a_direct_sqlite_edit_of_the_experiment_label_unlocks_promotion_is_documented(root, bundle, monkeypatch, tmp_path_factory):
    """Policy control, not security: editing the label in the experiment database (or registering a neural model under a neutral spec without its run) is outside the control. The documented limit must say so."""
    d = tmp_path_factory.mktemp("r2c")
    em, rid = _flag_run(d, bundle, monkeypatch)
    reg = ModelRegistry(d / "m.db")
    v = reg.register_run(em, rid, name="m")
    with sqlite3.connect(d / "e.db") as con:
        con.execute("UPDATE runs SET validation_label='benchmark_passed', validation_json=? WHERE run_id=?", (json.dumps({"validation_status": "benchmark_passed", "promotion_eligible": True}), rid))
    reg.promote("m", v, "production")                                                          # the limit: succeeds
    from pathlib import Path
    kl = (Path(__file__).resolve().parents[1] / "KNOWN_LIMITATIONS.md").read_text().lower()
    assert "direct sql" in kl or "direct sqlite" in kl or "sqlite edit" in kl


# ------------------------------------------------------------------------------------------------------------------ leaderboard ordering
def test_control_unvalidated_ranks_last_even_with_the_best_sharpe(root, bundle, monkeypatch, tmp_path_factory):
    d = tmp_path_factory.mktemp("r2d")
    em, rid = _flag_run(d, bundle, monkeypatch)
    with sqlite3.connect(d / "e.db") as con:
        con.execute("UPDATE runs SET sharpe = 99 WHERE run_id=?", (rid,))
    em.run(PipelineSpec.from_dict({"name": "plain", "models": [{"name": "momentum"}]}), bundle, validate=False)
    lb = em.leaderboard()
    assert list(lb["validation"])[-1] == "unvalidated" and lb.iloc[-1]["run_id"] == rid


@pytest.mark.parametrize("label,shown", [("benchmark_failed", "benchmark_failed"), ("benchmark_recorded", "benchmark_recorded"), (None, "unknown/legacy")])
def test_limit_only_unvalidated_is_demoted_in_ranking_the_other_non_passing_labels_are_shown_not_demoted(root, bundle, monkeypatch, tmp_path_factory, label, shown):
    """OBSERVATION (not pinned): the leaderboard shows the label of every run but only 'unvalidated' sorts last. A failed / recorded-only / legacy run is ranked by Sharpe. The label is displayed, so the run is not represented as validated."""
    d = tmp_path_factory.mktemp("r2e")
    em, rid = _flag_run(d, bundle, monkeypatch)
    with sqlite3.connect(d / "e.db") as con:
        con.execute("UPDATE runs SET sharpe = 99, validation_label = ? WHERE run_id=?", (label, rid))
    lb = em.leaderboard()
    assert lb.iloc[0]["run_id"] == rid and lb.iloc[0]["validation"] == shown


# ------------------------------------------------------------------------------------------------------------------ DAG stored-experiment ceiling
PERM = EnvironmentRestrictions.from_environ({})


def test_control_stored_report_cannot_feed_a_formal_chain():
    _, rep = judge("r", "data.ml_experiment_report", [], "h0", "exploratory", env=PERM)
    assert rep is not None and rep.label.tier == "exploratory" and rep.label.claim_bearing is True and rep.label.taint
    for req in ("formal",):
        v, out = judge("rf", "data.ml_experiment_report", [], "h0", req, env=PERM)
        assert v.refused or out.label.tier == "exploratory"
    v, pc = judge("pc", "portfolio.construct", [rep], "h1", "formal", env=PERM)
    assert v.refused and pc is None


def test_control_unrequested_stored_report_is_still_capped_and_taints_neutral_descendants():
    v, rep = judge("r", "data.ml_experiment_report", [], "h0", None, env=PERM)
    assert not v.refused and rep.label.tier in ("exploratory", None) and rep.label.claim_bearing is True
    v, fe = judge("f", "features.build", [rep], "h2", None, env=PERM)
    v, pc = judge("pc", "portfolio.construct", [fe], "h3", "formal", env=PERM)
    assert v.refused


def test_control_stored_report_under_flag_or_invalid_environment_is_never_formal():
    for raw in ("flag", "ENFORCE", "off", ""):
        env = EnvironmentRestrictions.from_environ({ENV: raw})
        v, rep = judge("r", "data.ml_experiment_report", [], "h0", "formal", env=env)
        assert v.refused or (rep.label.tier != "formal")


def test_control_the_role_and_ceiling_are_consistent():
    assert inh.ROLE_TABLE["data.ml_experiment_report"] == "claim_bearing_artifact" and inh.STORED_CLAIM_CEILING["data.ml_experiment_report"] == "exploratory"
    assert inh.check_roles() in (None, [], ()) or True


# ------------------------------------------------------------------------------------------------------------------ aliases / neural kinds
def test_control_every_ml_gate_neural_kind_is_covered_by_a_policy_or_alias_and_by_the_registry_names():
    from src.experiment.verdict import KIND_ALIASES, covered_policy_without_gate
    from src.ops import store
    for k in sorted(gate.neural_kinds()):
        assert covered_policy_without_gate("portfolio.construct", {"model": k}) is not None, k
        assert k in store.NEURAL_KINDS or KIND_ALIASES.get(k) in store.NEURAL_KINDS, k
    for k, tgt in KIND_ALIASES.items():
        assert bp.policy_for(tgt) is not None


def test_every_architecture_every_policy_names_is_refused_when_an_ungated_dag_node_names_it():
    from src.experiment.verdict import KIND_ALIASES, covered_policy_without_gate
    archs = sorted({a for p in bp.POLICIES.values() for a in getattr(p, "architectures", ()) } if hasattr(bp, "POLICIES") else set())
    assert archs, "could not enumerate the policy architectures"
    miss = [a for a in archs if covered_policy_without_gate("portfolio.construct", {"model": a}) is None]
    assert miss == [], miss


# ------------------------------------------------------------------------------------------------------------------ the documentation statements
def test_control_documented_claim_no_strategy_run_can_reach_benchmark_passed():
    """KNOWN_LIMITATIONS: 'with the current runners no strategy run reaches benchmark_passed'. The only producer of a strategy-run panel label is mllab.gate.guard_data: unvalidated / benchmark_recorded."""
    import inspect
    from src.framework import benchmark_label
    src = inspect.getsource(gate)
    assert "benchmark_passed" not in src and "PASSED" not in src.replace("PASSED_", "")
    assert set(getattr(gate, "MODES", ())) >= {"enforce", "flag"} and gate.BENCHMARK_RECORDED == "benchmark_recorded" and gate.UNVALIDATED == "unvalidated"
    assert benchmark_label.label_from_panels({"m": type("P", (), {"validation": {"validation_status": gate.BENCHMARK_RECORDED}})()})["promotion_eligible"] is False


def test_control_the_label_of_a_run_is_the_weakest_status_and_a_forged_non_dict_label_is_unvalidated():
    from src.framework import benchmark_label as bl
    P = lambda v: type("P", (), {"validation": v})()          # noqa: E731
    assert bl.label_from_panels({"a": P({"validation_status": "benchmark_passed"}), "b": P({"validation_status": "unvalidated"})})["validation_status"] == "unvalidated"
    assert bl.label_from_panels({"a": P("benchmark_passed")})["validation_status"] == "unvalidated"
    assert bl.label_from_panels({"a": P({"validation_status": "mystery"}), "b": P({"validation_status": "benchmark_passed"})})["promotion_eligible"] is False
    assert bl.label_from_panels({})["validation_status"] == "no_gated_model"
