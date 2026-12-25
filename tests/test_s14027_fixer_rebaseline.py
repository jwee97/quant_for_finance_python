"""S14.0.27 fixer (Dec 24): premises of older tests superseded by the amendment A-001 and by P25.06.01, re-baselined here (the old tests are skipped with a RETIRED marker; their assertions are untouched), plus
adversarial tests for the fixes (operator floor on an invalid value, the experiment label and its migration, registry promotion, the DAG's stored-report ceiling, alias coverage). Synthetic data only."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.benchmarks import policy as bp
from src.experiment import inheritance as inh
from src.experiment import verdict as vd
from src.experiment.verdict import EnvironmentRestrictions, judge
from src.framework import benchmark_label
from src.framework.experiments import DDL, ExperimentManager
from src.mllab import gate
from src.ops import store
from src.ops.store import ModelRegistry, PromotionRefused

ROOT = Path(__file__).resolve().parents[1]
ENV = "QUANT_BENCHMARK_GATE"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))


# ------------------------------------------------------------------ re-baselined premises
def test_the_spec_discrepancy_status_records_the_a001_amendment_and_not_an_open_approval(tmp_path):
    rep = bp.report(tmp_path)
    st = rep["spec_discrepancy"]["status"]
    assert st.startswith("AMENDED (A-001)") and "docs/spec_amendments.md" in st and "27f190a" in st and "AWAITING" not in st.upper()
    assert "S14.0.27" in rep["spec_discrepancy"]["requirement"] and rep["default_research_mode"] == "formal"
    spec = (ROOT / "MASTER_SPEC.md").read_text()
    assert "(Amended 2026-12-23 by owner authorisation" in spec                           # the literal text carries the amendment (the old test asserted the opposite)
    assert "explicitly requested research mode" in spec


def test_the_only_production_consumers_of_the_policy_record_store_and_promotion_check_are_the_dag_verdict_and_the_registry():
    allowed = {("verdict.py", "find_record("), ("store.py", "promotion_check(")}               # experiment.verdict.judge_benchmarked (P25.06.01) and ops.store.ModelRegistry.promotion_check (S14.0.27 L2)
    hits = set()
    for p in (ROOT / "src").rglob("*.py"):
        if p.name == "policy.py" and p.parent.name == "benchmarks":
            continue
        t = p.read_text()
        for needle in ("find_record(", "promotion_check("):
            if needle in t:
                hits.add((p.name, needle))
    assert hits <= allowed, hits - allowed
    assert ("verdict.py", "find_record(") in hits


# ------------------------------------------------------------------ F1: an invalid environment value fails closed everywhere
@pytest.mark.parametrize("bad", ["ENFORCE", " enforce", "enforce ", "off", "garbage", "", "Flag", "1"])
def test_invalid_gate_value_is_the_floor_on_every_layer(monkeypatch, bad):
    monkeypatch.setenv(ENV, bad)
    assert bp.operator_floor() is True and gate.env_is_floor() is True and EnvironmentRestrictions.from_environ().effective_mode == "invalid"
    with pytest.raises(ValueError):
        bp.research_mode({"research_mode": "exploratory"})
    assert bp.research_mode({"research_mode": "formal"}) == "formal" and bp.research_mode({}) == "formal"
    with pytest.raises(ValueError):
        gate.env_mode()
    assert EnvironmentRestrictions.from_environ().exploratory_available is False and EnvironmentRestrictions.from_environ().formal_available is False
    with pytest.raises(ValueError, match="not a valid value"):
        bp.research_mode({"research_mode": "exploratory"})


def test_the_valid_values_still_agree_across_the_three_floor_readers(monkeypatch):
    for val, floor in ((None, False), ("enforce", True), ("flag", False)):
        monkeypatch.delenv(ENV, raising=False) if val is None else monkeypatch.setenv(ENV, val)
        assert EnvironmentRestrictions.from_environ().operator_floor == gate.env_is_floor() == bp.operator_floor() == floor


def test_unset_and_exact_flag_leave_the_exploratory_mode_available_and_enforce_removes_it(monkeypatch):
    assert bp.operator_floor() is False and bp.research_mode({"research_mode": "exploratory"}) == "exploratory"
    monkeypatch.setenv(ENV, "flag")
    assert bp.operator_floor() is False and bp.research_mode({"research_mode": "exploratory"}) == "exploratory"
    monkeypatch.setenv(ENV, "enforce")
    assert bp.operator_floor() is True and bp.operator_floor_invalid() is None
    with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE=enforce"):
        bp.research_mode({"research_mode": "exploratory"})


# ------------------------------------------------------------------ L1: the experiment database label, its migration, the leaderboard
OLD_DDL = DDL.replace(", validation_label TEXT, validation_json TEXT", "")


def _insert(con, rid, sharpe, label=None):
    n = len(list(con.execute("PRAGMA table_info(runs)")))
    vals = [rid, rid, "g", "2026-01-01", "x", "h" + rid, "{}", "d", "v", "f", "2020-01-01", "2021-01-01", 100, sharpe, 0.1, 0.1, -0.1, 1.0, sharpe, 1.0, 0.5, 1, 1, 1.0, "ok", ""]
    if n == 28:
        vals += [label, json.dumps({"validation_status": label}) if label else None]
    con.execute(f"INSERT INTO runs VALUES ({','.join('?' * n)})", vals)


class _Cfg:
    root = Path(".")

    def get(self, *_a, **_k):
        return {}


def test_an_old_database_is_migrated_additively_and_old_rows_are_unknown_legacy_never_validated(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript(OLD_DDL)
    _insert(con, "old1", 2.0)
    con.commit()
    con.close()
    em = ExperimentManager(_Cfg(), db_path=db, runs_dir=tmp_path / "runs")                              # opening migrates
    ExperimentManager(_Cfg(), db_path=db, runs_dir=tmp_path / "runs")                                   # and is idempotent
    cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(runs)")}
    assert {"validation_label", "validation_json"} <= cols
    lb = em.leaderboard()
    assert list(lb["validation"]) == [benchmark_label.LEGACY] and em.validation_of("old1")["validation_status"] == benchmark_label.LEGACY
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT validation_label FROM runs WHERE run_id='old1'").fetchone()[0] is None   # the old row is not rewritten


# RETIRED (S14.0.27 round-3 fixer, Dec 25): premise superseded: owner reading Dec 24-25: ONE leaderboard order passed/not applicable > recorded > unknown/legacy > unvalidated. Re-baselined in tests/test_s14027_fixer_round3.py; the assertions are kept unedited as the record of the old premise.
@pytest.mark.skip(reason="RETIRED: owner reading Dec 24-25: ONE leaderboard order passed/not applicable > recorded > unknown/legacy > unvalidated; see tests/test_s14027_fixer_round3.py")
def test_an_unvalidated_run_never_ranks_above_a_run_that_is_not(tmp_path):
    em = ExperimentManager(_Cfg(), db_path=tmp_path / "e.db", runs_dir=tmp_path / "runs")
    with sqlite3.connect(tmp_path / "e.db") as con:
        _insert(con, "u", 9.0, "unvalidated")
        _insert(con, "n", 1.0, "no_gated_model")
        _insert(con, "r", 2.0, "benchmark_recorded")
    lb = em.leaderboard()
    assert list(lb["run_id"]) == ["r", "n", "u"] and lb.set_index("run_id").loc["u", "validation"] == "unvalidated"       # the best Sharpe (9.0) is unvalidated: last
    assert em.compare(["u", "n"]).loc["u", "validation"] == "unvalidated"


def test_the_label_is_the_weakest_status_of_the_gated_models_and_a_malformed_label_is_unvalidated():
    P = lambda v: SimpleNamespace(validation=v)                                                         # noqa: E731
    assert benchmark_label.label_from_panels({})["validation_status"] == "no_gated_model"
    assert benchmark_label.label_from_panels({"a": P(None)})["validation_status"] == "no_gated_model"
    two = benchmark_label.label_from_panels({"a": P({"validation_status": "benchmark_passed"}), "b": P({"validation_status": "benchmark_recorded"})})
    assert two["validation_status"] == "benchmark_recorded" and two["promotion_eligible"] is False
    assert benchmark_label.label_from_panels({"a": P("junk")})["validation_status"] == "unvalidated"
    assert benchmark_label.label_from_panels({"a": P({"validation_status": "benchmark_passed"})})["promotion_eligible"] is True


# ------------------------------------------------------------------ L2: the registry refuses a neural promotion without a promotion-eligible benchmark record
NEURAL = {"name": "x", "models": [{"name": "deep_window", "params": {"kind": "lstm"}}]}
PLAIN = {"name": "p", "models": [{"name": "momentum", "params": {}}]}


def _exp_db(tmp_path, label):
    em = ExperimentManager(_Cfg(), db_path=tmp_path / "e.db", runs_dir=tmp_path / "runs")
    with sqlite3.connect(tmp_path / "e.db") as con:
        _insert(con, "r1", 1.0, label)
    return em


def _spec_run(em, spec):
    em.spec_of = lambda rid: SimpleNamespace(name=spec["name"], to_dict=lambda: spec)                    # a recorded run's spec (the manager is duck-typed by register_run)
    return em


@pytest.mark.parametrize("label", ["unvalidated", "benchmark_recorded", "benchmark_failed", "benchmark_incomplete", "no_gated_model", None])
def test_a_neural_spec_is_refused_unless_its_run_label_says_benchmark_passed(tmp_path, label):
    reg = ModelRegistry(tmp_path / "m.db")
    em = _spec_run(_exp_db(tmp_path, label), NEURAL)
    v = reg.register_run(em, "r1", name="x")
    with pytest.raises(PromotionRefused, match="benchmark"):
        reg.promote("x", v, "production")
    with pytest.raises(PromotionRefused):                                                              # registering straight into production is the same promotion
        reg.register_run(em, "r1", name="x", stage="production")
    assert reg.get("x", v)["stage"] == "staging" and set(reg.versions("x")["stage"]) == {"staging"}
    assert reg.promotion_check("x", v)[0] is False


def test_the_one_non_refused_path_is_a_passed_and_eligible_record_reread_from_the_experiment_database(tmp_path):
    reg = ModelRegistry(tmp_path / "m.db")
    em = _exp_db(tmp_path, "benchmark_passed")
    with sqlite3.connect(tmp_path / "e.db") as con:
        con.execute("UPDATE runs SET validation_json = ? WHERE run_id='r1'", (json.dumps({"validation_status": "benchmark_passed", "promotion_eligible": True}),))
    v = reg.register_run(_spec_run(em, NEURAL), "r1", name="x")
    reg.promote("x", v, "production")
    assert reg.get("x", v)["stage"] == "production"
    with sqlite3.connect(tmp_path / "e.db") as con:                                                     # the experiment record is the source of truth at promotion time: it was downgraded after registration
        con.execute("UPDATE runs SET validation_label='unvalidated', validation_json=? WHERE run_id='r1'", (json.dumps({"validation_status": "unvalidated", "promotion_eligible": False}),))
    v2 = reg.register_run(_spec_run(em, NEURAL), "r1", name="x")
    with pytest.raises(PromotionRefused):
        reg.promote("x", v2, "production")


def test_forged_metrics_in_a_direct_registration_do_not_unlock_a_neural_model(tmp_path):
    reg = ModelRegistry(tmp_path / "m.db")
    forged = {"validation_status": "benchmark_passed", "promotion_eligible": True, "run_id": "nope", "validation_experiment_db": str(tmp_path / "missing.db")}
    v = reg.register("x", params=NEURAL, metrics=forged)
    with pytest.raises(PromotionRefused):
        reg.promote("x", v, "production")
    with pytest.raises(PromotionRefused):
        reg.register("x", params=NEURAL, metrics=forged, stage="production")
    v = reg.register("y", params=NEURAL)                                                               # no label at all
    with pytest.raises(PromotionRefused):
        reg.promote("y", v, "production")
    v = reg.register("z", params={"strategy": {"kind": "gru"}})                                        # a nested neural kind is found anywhere in the params
    with pytest.raises(PromotionRefused):
        reg.promote("z", v, "production")


def test_non_neural_promotion_is_unchanged_and_other_stages_are_not_gated(tmp_path):
    reg = ModelRegistry(tmp_path / "m.db")
    v = reg.register("p", params=PLAIN)
    reg.promote("p", v, "production")
    assert reg.get("p")["stage"] == "production"
    n = reg.register("x", params=NEURAL)
    reg.promote("x", n, "archived")                                                                    # only production is gated
    assert reg.get("x", n)["stage"] == "archived"


def test_the_cli_refuses_with_a_clear_reason_and_a_non_zero_exit(tmp_path):
    from src import cli

    reg = ModelRegistry(tmp_path / "data" / "registry" / "models.db")
    v = reg.register("x", params=NEURAL)
    args = SimpleNamespace(action="promote", name="x", version=v, stage="production", run_id=None)
    with pytest.raises(SystemExit) as e:
        cli.cmd_registry(args, SimpleNamespace(root=tmp_path))
    assert "promotion refused" in str(e.value) and "benchmark" in str(e.value)


def test_the_registry_neural_names_cover_the_ml_gate_kinds_and_the_dag_aliases_resolve_to_existing_policies():
    assert gate.neural_kinds() <= store.NEURAL_KINDS
    for k, target in vd.KIND_ALIASES.items():
        assert k in gate.neural_kinds() and bp.policy_for(target) == "ml.forward_return.neural"
    for k in gate.neural_kinds():
        assert vd.covered_policy_without_gate("portfolio.construct", {"model": k}) is not None, k          # every kind the gate knows is refused when an UNGATED DAG node names it
    assert vd.covered_policy_without_gate("portfolio.construct", {"model": "ridge"}) is None


# ------------------------------------------------------------------ L3: a stored experiment report is claim-bearing with an exploratory ceiling
def test_a_stored_report_is_exploratory_claim_bearing_and_taints_its_descendants_and_cannot_be_formal():
    env = EnvironmentRestrictions.from_environ({})
    v, rep = judge("report", "data.ml_experiment_report", [], "h", None, env=env)
    assert rep.label.tier == "exploratory" and rep.label.claim_bearing is True and rep.label.taint == ("report",)
    v2, ad = judge("ad", "adapter.artifact_from_report", [rep], "h2", None, env=env)
    assert ad.label.tier == "exploratory" and ad.label.claim_bearing
    v3, bad = judge("pc", "portfolio.construct", [ad], "h3", "formal", env=env)
    assert v3.refused and bad is None
    capped = inh.derive_output("r2", "data.ml_experiment_report", [], "h", requested_tier="formal")      # asking for a tier above the ceiling does not raise it: the label is capped
    assert capped.label.tier == "exploratory"
    assert not inh.check_roles()
    plan = inh.plan_roles(["r", "pc"], {"pc": ["r"]}, {"r": "data.ml_experiment_report", "pc": "portfolio.construct"}, {"pc": "formal"})
    assert plan["r"]["tier"] == "exploratory" and plan["pc"]["refusal"]
    v4, strict = judge("report", "data.ml_experiment_report", [], "h", None, env=EnvironmentRestrictions.from_environ({ENV: "enforce"}))
    assert strict is None or v4.refused or strict.label.tier == "exploratory"                          # under the operator floor the exploratory ceiling is refused or stays exploratory: never formal
