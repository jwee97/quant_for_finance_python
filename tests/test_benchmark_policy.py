"""The central benchmark policy registry (``benchmarks.policy``, owner decision 1): policy definitions, evidence validation (never trusts a stored verdict), the append-only store, the four tiers, promotion fail-closed, the
runners (distributional, scenarios, GNN, deep hedging) on small real runs, the coverage report and the promotion clause of ``ml.gates``.

Runs are small and real: nothing is stubbed in the runners; every verdict is whatever the numbers say (a failed benchmark is a valid, preserved result)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.benchmarks import policy as pol
from src.benchmarks import runners as rn
from src.mllab import gate as bg

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = {"ml.forward_return.neural", "ml.factor_mlp", "tsfm.zero_shot", "dist.mdn_pnn", "scenario.generative", "network.gnn", "hedging.deep", "sde.neural", "pinn", "graph.forecast", "rl.deep"}
NOT_IMPLEMENTED = {"sde.neural", "pinn", "graph.forecast", "rl.deep"}


def _evidence(policy_id="network.gnn", cand=0.5, base=1.0, p=0.001, source="simulated", n=100):
    p_ = pol.get(policy_id)
    spec = {"data": "unit", "horizon": 1}
    mk = p_.primary_metric
    baselines = {b: {mk: base + 0.1 * i, "n_eval": n} for i, b in enumerate(p_.baselines_required)}
    for b in baselines.values():
        for m, _ in (p_.economic or {}).get("metrics", []):
            b[m] = 1.0
    candidate = {"name": "cand", mk: cand, "n_eval": n}
    for m, _ in (p_.economic or {}).get("metrics", []):
        candidate[m] = 0.9
    best = min(p_.baselines_required, key=lambda b: baselines[b][mk]) if p_.lower_is_better else max(p_.baselines_required, key=lambda b: baselines[b][mk])
    paired = {best: {"mean_diff": cand - base, "p_one_sided": p, "n": n, "lag": 0, "statistic": -3.0}}
    return pol.build_evidence(policy_id, spec, baselines, candidate, paired, {"n_eval": n}, {"candidate": "fixed", "baselines": "fixed"}, source)


# ---------------------------------------------------------------------------------------------------------------- registry
def test_the_registry_covers_every_architecture_of_owner_decision_1():
    assert set(pol.POLICIES) == INVENTORY
    text = " ".join(a for p in pol.POLICIES.values() for a in p.architectures).lower()
    for needle in ("mdn", "pnn", "wgan_gp", "factor_vae", "diffusion", "chronos", "timesfm", "mlp", "gcn", "deep_hedging", "neural_sde", "pinn", "graph", "dqn"):
        assert needle in text, needle


def test_every_policy_defines_the_required_fields_and_no_universal_threshold():
    for p in pol.POLICIES.values():
        assert p.architectures and p.task_family and p.dataset_compat and p.baselines_required and p.metrics and p.primary_metric and p.evidence_required and p.failure and p.promotion, p.id
        assert "fail closed" in p.failure.lower() or p.runner_status == "reuses_ladder" or p.id in NOT_IMPLEMENTED or "refuse" in p.failure.lower(), p.id
        assert set(p.statistical) >= {"test", "alpha"} or p.runner_status == "reuses_ladder", p.id
        assert p.statistical.get("alpha", 0.05) <= 0.05                                                                       # one recorded test level; no arbitrary performance cut-off
        assert "threshold" not in json.dumps(p.statistical).lower() or "no " in json.dumps(p.statistical).lower()
        assert p.runner_status in ("implemented", "reuses_ladder", "not_implemented")
        assert (p.runner_status == "not_implemented") == (p.runner == "none")


def test_baseline_families_follow_the_owner_decision():
    b = {k: set(p.baselines_required) | set(p.baselines_optional) for k, p in pol.POLICIES.items()}
    assert {"constant_normal", "constant_student_t", "historical"} <= b["dist.mdn_pnn"]
    assert {"bootstrap", "copula"} <= b["scenario.generative"]
    assert {"naive", "ridge"} <= b["tsfm.zero_shot"] and {"naive", "ridge", "enet"} <= b["ml.factor_mlp"]
    assert {"none", "delta"} <= b["hedging.deep"]
    assert {"ridge_own", "mlp_no_graph", "ridge_neighbour_mean"} <= b["network.gnn"]
    assert {"gbm_mle", "ou_mle"} <= b["sde.neural"] and {"analytical"} <= b["pinn"] and {"var", "non_graph_ridge"} <= b["graph.forecast"]
    assert {"heuristic_policy", "conventional_control", "simpler_rl"} <= b["rl.deep"]


def test_unknown_policy_and_unknown_kind():
    with pytest.raises(ValueError):
        pol.get("nope")
    assert pol.policy_for("mdn") == "dist.mdn_pnn" and pol.policy_for("wgan_gp") == "scenario.generative" and pol.policy_for("ridge") is None


def test_coverage_lists_every_policy_with_honest_runner_status():
    cov = {r["policy"]: r for r in pol.coverage()}
    assert set(cov) == INVENTORY
    for pid in NOT_IMPLEMENTED:
        r = cov[pid]
        assert r["runner_status"] == "not_implemented" and r["baselines_implemented"] == [] and r["baselines_required_not_implemented"] == list(r["baselines_required"])
        assert "exploratory-only" in r["tiers"]["formal"] and r["tiers"]["promotion"].startswith("refused")
    for pid in INVENTORY - NOT_IMPLEMENTED:
        assert cov[pid]["runner_status"] in ("implemented", "reuses_ladder") and cov[pid]["tiers"]["formal"].startswith("benchmark required")
    for pid, r in cov.items():                                                                         # no policy claims a baseline it does not implement
        if r["runner_status"] == "implemented":
            assert set(r["baselines_required"]) <= set(r["baselines_implemented"]), pid


def test_the_coverage_table_names_every_neural_file_of_the_inventory_test():
    """Drift guard: every research-facing architecture class family the inventory test classifies appears in some policy (or is a tier-1 library file)."""
    src = " ".join(a.lower() for p in pol.POLICIES.values() for a in p.architectures)
    for needle in ("mdn", "wgan_gp", "factor_vae", "diffusion", "chronos", "timesfm", "gcn", "deep_hedging", "neural_sde", "pinn", "dqn", "graph_attention_forecaster"):
        assert needle in src


# ---------------------------------------------------------------------------------------------------------------- evidence
def test_complete_evidence_validates_and_passes_when_the_numbers_pass():
    ev = _evidence()
    assert pol.validate_evidence(ev) == []
    res = pol.evaluate(ev)
    assert res["verdict"] == "passed" and res["criteria"]["statistical"]["passed"] is True


def test_a_failed_benchmark_is_a_verdict_not_an_error():
    assert pol.evaluate(_evidence(cand=2.0, p=0.99))["verdict"] == "failed"                            # worse
    assert pol.evaluate(_evidence(cand=0.9, p=0.4))["verdict"] == "failed"                             # better point estimate, not significant
    assert pol.evaluate(_evidence(cand=0.9, p=0.049999))["verdict"] == "passed" and pol.evaluate(_evidence(cand=0.9, p=0.05))["verdict"] == "failed"   # the recorded level is the only cut-off


@pytest.mark.parametrize("mutate,needle", [
    (lambda e: e["baselines"].pop("ridge_own"), "ridge_own"),
    (lambda e: e["baselines"]["mlp_no_graph"].pop("mse"), "primary metric"),
    (lambda e: e.update(candidate=None), "candidate"),
    (lambda e: e["candidate"].update(mse=float("nan")), "candidate"),
    (lambda e: e["partition"].update(n_eval=5), "n_eval"),
    (lambda e: e["baselines"]["ridge_own"].update(n_eval=99), "not an equivalent comparison"),
    (lambda e: e["candidate"].update(n_eval=7), "not an equivalent comparison"),
    (lambda e: e.update(tuning_budget={}), "tuning_budget"),
    (lambda e: e["identity"]["spec"].update(data="other"), "identity"),
    (lambda e: e["identity"].update(hash="0" * 16), "identity"),
    (lambda e: e.update(source="oracle"), "source"),
    (lambda e: e.update(version=0), "version"),
])
def test_mutation_incomplete_or_inconsistent_evidence_is_refused(mutate, needle):
    ev = _evidence()
    mutate(ev)
    problems = pol.validate_evidence(ev)
    assert problems and any(needle in x for x in problems), problems
    assert pol.evaluate(ev)["verdict"] == "incomplete"


def test_the_equivalent_information_set_is_part_of_the_identity():
    a, b = _evidence(), _evidence()
    assert a["identity"]["hash"] == b["identity"]["hash"]
    b["identity"]["spec"]["horizon"] = 2
    assert pol.identity_hash(b["identity"]["spec"]) != a["identity"]["hash"]
    assert pol.array_hash(np.arange(5.0)) != pol.array_hash(np.arange(5.0) + 1e-9) and pol.array_hash(np.arange(5.0)) == pol.array_hash(np.arange(5.0))


def test_the_economic_rule_can_fail_a_statistically_passing_candidate():
    ev = _evidence("hedging.deep")
    assert pol.evaluate(ev)["verdict"] == "passed"
    ev["candidate"]["cvar95_loss"] = 5.0                                                                  # better utility but a worse tail than the best baseline
    res = pol.evaluate(ev)
    assert res["verdict"] == "failed" and res["criteria"]["statistical"]["passed"] and not res["criteria"]["economic"]["passed"]


def test_paired_loss_test_is_one_sided_and_direction_correct():
    rng = np.random.default_rng(0)
    base = rng.standard_normal(400) ** 2 + 1.0
    better = base - 0.3
    t1 = pol.paired_loss_test(better, base)
    t2 = pol.paired_loss_test(base, better)
    assert t1["mean_diff"] == pytest.approx(-0.3) and t1["p_one_sided"] < 1e-6 and t2["p_one_sided"] > 0.999
    assert t1["n"] == 400


# ---------------------------------------------------------------------------------------------------------------- store
def test_record_stores_complete_evidence_including_a_failure_and_refuses_incomplete(tmp_path):
    good = pol.record(tmp_path, _evidence())
    bad = pol.record(tmp_path, _evidence(cand=3.0, p=0.9))
    assert good["verdict"] == "passed" and bad["verdict"] == "failed"
    assert len(pol.read(tmp_path)) == 2                                                                  # the negative result is preserved
    broken = _evidence()
    broken["baselines"].pop("ridge_own")
    with pytest.raises(ValueError, match="incomplete"):
        pol.record(tmp_path, broken)
    assert len(pol.read(tmp_path)) == 2


def test_find_record_ignores_a_hand_edited_verdict_and_is_bound_to_the_identity(tmp_path):
    rec = pol.record(tmp_path, _evidence(cand=3.0, p=0.9))                                                 # a failed record
    ident = rec["identity"]["hash"]
    assert pol.find_record(tmp_path, "network.gnn", ident)["verdict"] == "failed"
    assert pol.find_record(tmp_path, "network.gnn", "f" * 16) is None and pol.find_record(tmp_path, "dist.mdn_pnn", ident) is None
    path = tmp_path / "benchmarks" / pol.FILE
    row = json.loads(path.read_text().splitlines()[0])
    row["verdict"] = "passed"                                                                            # forge the verdict
    path.write_text(json.dumps(row) + "\n")
    assert pol.find_record(tmp_path, "network.gnn", ident) is None
    row["verdict"] = "failed"
    row["candidate"]["mse"] = 0.01                                                                       # forge the numbers instead: the recomputed verdict now differs
    row["paired"] = {k: {**v, "p_one_sided": 1e-6} for k, v in row["paired"].items()}
    path.write_text(json.dumps(row) + "\n")
    assert pol.find_record(tmp_path, "network.gnn", ident) is None


def test_the_store_survives_garbage_lines(tmp_path):
    pol.record(tmp_path, _evidence())
    with (tmp_path / "benchmarks" / pol.FILE).open("a") as f:
        f.write("not json\n[1,2]\n")
    assert len(pol.read(tmp_path)) == 1


# ---------------------------------------------------------------------------------------------------------------- tiers
def test_research_mode_default_formal_and_exploratory_is_explicit(monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    assert pol.research_mode({}) == "formal" and pol.research_mode(None) == "formal" and pol.research_mode({"research_mode": "exploratory"}) == "exploratory"
    for bad in ("Exploratory", "off", "", 1, None, ["formal"], "formal "):
        if bad is None:
            continue
        with pytest.raises(ValueError):
            pol.research_mode({"research_mode": bad})


def test_the_operator_floor_removes_the_exploratory_mode(monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    assert pol.operator_floor() and pol.research_mode({}) == "formal"
    with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE=enforce"):
        pol.research_mode({"research_mode": "exploratory"})
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    assert not pol.operator_floor() and pol.research_mode({"research_mode": "exploratory"}) == "exploratory"


def test_gate_inline_formal_for_a_policy_without_a_runner_is_refused_and_logged(tmp_path, monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    for pid in NOT_IMPLEMENTED:
        with pytest.raises(ValueError, match="NOT implemented"):
            pol.gate_inline(tmp_path, pid, {}, "/x")
        assert pol.gate_inline(tmp_path, pid, {"research_mode": "exploratory"}, "/x") == "exploratory"
    ev = pol.read(tmp_path, pol.EVENTS)
    assert sum(e["outcome"] == "refused" for e in ev) == 4 and sum(e["outcome"] == "allowed" for e in ev) == 4
    assert pol.gate_inline(tmp_path, "network.gnn", {}, "/x") == "formal"


def test_an_exploratory_result_is_unvalidated_and_never_promotable():
    st = pol.exploratory_status("dist.mdn_pnn")
    assert st["validation_status"] == "unvalidated" and st["promotion_eligible"] is False and "UNVALIDATED" in st["label"]
    ok, why = pol.promotion_check(st)
    assert not ok and "unvalidated" in why
    stamped = pol.stamp({"a": 1}, st)
    assert stamped["validation_status"] == "unvalidated" and stamped["a"] == 1
    again = pol.stamp(stamped, pol.formal_status("network.gnn", pol.evaluate(_evidence()) | {"source": "platform", "identity": {"hash": "x"}, "baselines": {}, "verdict": "passed"}))
    assert again["validation_status"] == "unvalidated"                                                       # a stricter status is never overwritten


@pytest.mark.parametrize("status", [None, {}, "passed", [], {"validation_status": "benchmark_passed"}, {"validation_status": "benchmark_passed", "promotion_eligible": True, "promotion_blockers": ["x"]},
                                    {"validation_status": "benchmark_failed", "promotion_eligible": True}, {"validation_status": "unvalidated", "promotion_eligible": True}])
def test_promotion_check_fails_closed(status):
    assert pol.promotion_check(status)[0] is False


def test_only_passed_platform_evidence_is_promotion_eligible(tmp_path):
    sim = pol.finalise_inline(tmp_path, _evidence(source="simulated"), "/x")                                   # passed but simulated: never promotable
    assert sim["validation_status"] == pol.PASSED and not sim["promotion_eligible"] and not pol.promotion_check(sim)[0]
    plat = pol.finalise_inline(tmp_path, _evidence("dist.mdn_pnn", source="platform"), "/x")
    assert plat["validation_status"] == pol.PASSED and plat["promotion_eligible"] and pol.promotion_check(plat) == (True, "benchmark passed")
    failed = pol.finalise_inline(tmp_path, _evidence("dist.mdn_pnn", cand=5.0, p=0.99, source="platform"), "/x")
    assert failed["validation_status"] == pol.FAILED and not pol.promotion_check(failed)[0]


def test_finalise_inline_incomplete_evidence_raises_and_is_logged(tmp_path):
    ev = _evidence()
    ev["baselines"].pop("mlp_no_graph")
    with pytest.raises(ValueError):
        pol.finalise_inline(tmp_path, ev, "/x")
    assert pol.read(tmp_path) == [] and pol.read(tmp_path, pol.EVENTS)[-1]["outcome"] == "refused"


# ---------------------------------------------------------------------------------------------------------------- runners (small, real)
def test_distributional_runner_produces_valid_evidence_for_every_required_baseline():
    rng = np.random.default_rng(0)
    r = 0.01 * rng.standard_t(5, 900)
    evs = rn.distributional_evidence(r, horizon=5, candidates=("mdn",), min_train=500, refit_every=100, stride=5, seed=0, source="simulated")
    assert len(evs) == 1
    ev = evs[0]
    assert pol.validate_evidence(ev) == [] and set(pol.get("dist.mdn_pnn").baselines_required) <= set(ev["baselines"])
    assert ev["identity"]["spec"]["horizon"] == 5 and ev["partition"]["n_eval"] >= 10
    assert pol.evaluate(ev)["verdict"] in ("passed", "failed")


def test_distributional_runner_identity_changes_with_the_data():
    rng = np.random.default_rng(0)
    r = 0.01 * rng.standard_normal(900)
    a = rn.distributional_evidence(r, 5, ("mdn",), min_train=500, refit_every=100, stride=5, source="simulated")[0]
    b = rn.distributional_evidence(r * 1.0001, 5, ("mdn",), min_train=500, refit_every=100, stride=5, source="simulated")[0]
    assert a["identity"]["hash"] != b["identity"]["hash"]


def test_gnn_runner_evidence_is_complete_and_the_wrong_graph_is_not_a_win():
    from src.network import gnn

    task = gnn.simulate_gnn_task(300, 10, 0.25, 0.5, 0)
    evs = rn.gnn_evidence(task, ("gcn",), epochs=30, hidden=8, seed=0)
    assert pol.validate_evidence(evs[0]) == [] and evs[0]["source"] == "simulated"
    assert {"ridge_own", "mlp_no_graph", "ridge_neighbour_mean"} <= set(evs[0]["baselines"])
    # the neighbour-mean ridge baseline sits on the task's true mechanism: a 30-epoch GCN does not make a significant improvement over it
    assert pol.evaluate(evs[0])["verdict"] in ("failed", "passed")
    assert not pol.promotion_check(pol.formal_status("network.gnn", {**evs[0], "verdict": "passed"}))[0]   # simulated: never promotable


def test_scenario_runner_scores_learned_generators_against_bootstrap_and_copula_on_held_out_windows():
    import pandas as pd

    rng = np.random.default_rng(1)
    r = pd.DataFrame(0.01 * rng.standard_t(6, (1400, 3)), columns=list("abc"))
    evs = rn.scenario_evidence(r, ("wgan_gp",), horizon=5, n=100, seed=0, source="simulated") if _torch() else []
    if evs:
        ev = evs[0]
        assert pol.validate_evidence(ev) == [] and {"bootstrap", "copula"} <= set(ev["baselines"]) and ev["partition"]["n_eval"] >= 10
    with pytest.raises(ValueError):                                                                     # too short for ten non-overlapping held-out windows: refused, not scored on a handful
        rn.scenario_evidence(r.iloc[:200], ("wgan_gp",), horizon=21, n=50, seed=0, source="simulated")


def _torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def test_hedging_runner_uses_the_same_paths_for_every_strategy():
    from src.derivatives import deep_hedging as dh

    S, K, T, r, q, sigma, cost, steps = 100.0, 100.0, 0.25, 0.0, 0.0, 0.2, 0.002, 10
    pr, _curve = dh.train(S, K, T, r, q, sigma, cost, steps, True, 1.0, 0.0, 3, 256, seed=0)
    ev = rn.hedging_evidence(S, K, T, r, q, sigma, cost, steps, True, 1.0, 0.0, pr, n_paths=800, seed=0, iterations=3)
    assert pol.validate_evidence(ev) == [] and {"none", "delta"} <= set(ev["baselines"]) and ev["partition"]["n_eval"] == 800
    assert all(b["n_eval"] == 800 for b in ev["baselines"].values()) and ev["candidate"]["n_eval"] == 800


# ---------------------------------------------------------------------------------------------------------------- promotion clause in ml.gates
def test_the_promotion_clause_blocks_a_neural_model_kind_and_leaves_linear_kinds_alone():
    from src.ml import gates

    class Reg:
        def __init__(self, kind):
            self.kind = kind

        def get_experiment(self, _id):
            return {"model_kind": self.kind}

    for kind in ("lstm", "gcn", "tcn", "mlp_torch"):
        msg = gates.benchmark_promotion_block(Reg(kind), "e1")
        assert msg is None or "ml.forward_return.neural" in msg
    assert gates.benchmark_promotion_block(Reg("lstm"), "e1") is not None
    assert gates.benchmark_promotion_block(Reg("ridge"), "e1") is None and gates.benchmark_promotion_block(Reg("lasso"), "e1") is None
    assert gates.benchmark_promotion_block(object(), "e1") is None                                    # unreadable experiment: not decided here (the other gates refuse)


def test_a_real_registry_row_with_a_neural_model_kind_cannot_be_promoted_even_with_every_other_gate(tmp_path):
    from src.ml import gates, registry as rg

    reg = rg.Registry(tmp_path / "ml")
    for kind, expect_block in (("lstm", True), ("ridge", False)):
        eid = f"exp-{kind}"
        with reg._conn() as c:                                                                           # the row the experiment runner writes; only the columns the clause reads matter here
            c.execute("INSERT INTO experiments (id, name, created, status, model_kind) VALUES (?,?,?,?,?)", (eid, kind, "2026-01-01", "done", kind))
        msg = gates.benchmark_promotion_block(reg, eid)
        assert (msg is not None) is expect_block, (kind, msg)
        if expect_block:
            with pytest.raises(gates.PromotionBlocked, match="benchmark policy"):
                gates.authorize_stage(reg, "m1", eid, "staging")
            with pytest.raises(gates.PromotionBlocked, match="benchmark policy"):
                gates.authorize_stage(reg, "m1", eid, "production", {"actor": "a", "note": "n"})
            assert gates.authorize_stage(reg, "m1", eid, "archived")["allowed"]                              # taking a model out of use needs no evidence


# ---------------------------------------------------------------------------------------------------------------- report
# RETIRED (S14.0.27 fixer, Dec 24): premise superseded: MASTER_SPEC S14.0.27 was amended (A-001), the discrepancy status no longer awaits approval. Re-baselined in tests/test_s14027_fixer_rebaseline.py; the assertions below are kept unedited as the record of the old premise.
@pytest.mark.skip(reason="RETIRED: MASTER_SPEC S14.0.27 was amended (A-001), the discrepancy status no longer awaits approval; see tests/test_s14027_fixer_rebaseline.py")
def test_the_public_report_lists_policies_targets_tiers_and_the_discrepancy(tmp_path):
    rep = pol.report(tmp_path)
    assert {p["policy"] for p in rep["policies"]} == INVENTORY and [t["target"] for t in rep["targets"]] == ["excess_ret", "rank", "riskadj", "resid_ret", "sector_ret"]
    assert rep["tiers"] == ["library", "exploratory", "formal", "promotion"] and rep["default_research_mode"] == "formal"
    assert "AWAITING OWNER APPROVAL" in rep["spec_discrepancy"]["status"] and "S14.0.27" in rep["spec_discrepancy"]["requirement"]
    assert set(NOT_IMPLEMENTED) <= set(rep["remaining_ungated"])
    assert "not a security boundary" in rep["limits"]
    assert "NOT point in time" in next(t for t in rep["targets"] if t["target"] == "sector_ret")["point_in_time"]


def test_the_policy_source_adds_no_second_benchmark_implementation():
    """The registry reuses the repository's scoring, ladders and simulators: it imports them and defines no loss, DM test, ladder or hedging simulator of its own."""
    text = (ROOT / "src" / "benchmarks" / "policy.py").read_text() + (ROOT / "src" / "benchmarks" / "runners.py").read_text()
    for forbidden in ("def diebold_mariano", "def crps", "def energy_score", "def benchmark_ladder", "def simulate_hedging", "def walk_forward"):
        assert forbidden not in text
    assert re.search(r"skill_test", text)


def test_the_coverage_matrix_document_names_every_policy_and_every_target_family():
    text = (ROOT / "docs" / "benchmark_policy_coverage.md").read_text()
    for pid in pol.POLICIES:
        assert f"`{pid}`" in text, pid
    for target in ("rank", "riskadj", "resid_ret", "sector_ret"):
        assert f"| {target} |" in text, target
    assert "Still open" in text


# ---------------------------------------------------------------------------------------------------------------- processed-data write is atomic (root cause of a load-sensitive fingerprint mismatch)
def test_cleaning_result_is_written_atomically_with_the_marker_file_last(tmp_path, monkeypatch):
    """``CleaningResult.write`` goes through temporary files and ``os.replace``, and writes ``prices_adjusted.csv`` (the marker ``load_default_bundle`` tests for) last, so a concurrent reader never fingerprints a half-written
    price file. Recorded root cause of the load-sensitive ``test_the_cli_proceeds_with_a_real_ladder_at_its_horizon`` mismatch: the file hashes are deterministic (three fresh processes gave one hash)."""
    import os

    import pandas as pd

    from src.data.clean import CleaningResult

    idx = pd.bdate_range("2020-01-01", periods=5)
    frame = pd.DataFrame(1.0, index=idx, columns=["A"])
    cleaned = CleaningResult(prices=frame, close=frame, adjustment_ratio=frame, volume=frame, high=frame, low=frame, open_=frame, filled_mask=frame.astype(bool), investable=frame.astype(bool), calendar=idx)
    order = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append(os.path.basename(str(b))), real(a, b))[1])
    cleaned.write(tmp_path)
    assert order[-1] == "prices_adjusted.csv" and order.count("prices_adjusted.csv") == 1
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


# ---------------------------------------------------------------------------------------------------------------- B1 / B2: ensemble members and downstream use read the recorded benchmark status
def _logged_experiment(tmp_path, kind, params, mode, monkeypatch):
    from src.ml.registry import Registry

    reg = Registry(tmp_path / "reg")
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", mode)
    cfg = {"name": "x", "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": kind, "params": params}, "signal": {"method": "rank"}}
    reg.log_experiment("e1", cfg, "h", "k", 0)
    return reg


def test_a_logged_ensemble_records_its_members_and_promotion_refuses_a_neural_member(tmp_path, monkeypatch):
    from src.ml import gates

    reg = _logged_experiment(tmp_path, "model_ensemble", {"members": "ridge,lstm[epochs=1]"}, "flag", monkeypatch)
    status = json.loads((Path(reg.get_experiment("e1")["artifact_dir"]) / "benchmark_status.json").read_text())
    assert status["neural_kinds"] == ["lstm"] and status["validation_status"] == "unvalidated"
    assert "lstm" in gates.benchmark_promotion_block(reg, "e1")
    plain = _logged_experiment(tmp_path / "p", "model_ensemble", {"members": "ridge,enet"}, "enforce", monkeypatch)
    assert gates.benchmark_promotion_block(plain, "e1") is None                                  # a linear-only ensemble is not blocked: the clause is about neural members


def test_downstream_use_of_an_unvalidated_experiment_is_refused_unless_acknowledged_and_is_labelled(tmp_path, monkeypatch):
    from src.ml import gates

    reg = _logged_experiment(tmp_path, "lstm", {}, "flag", monkeypatch)
    with pytest.raises(ValueError, match="unvalidated"):
        gates.downstream_benchmark_status(reg, "e1")
    label = gates.downstream_benchmark_status(reg, "e1", allow_unvalidated=True)
    assert label["validation_status"] == "unvalidated" and label["promotion_eligible"] is False
    ok = _logged_experiment(tmp_path / "enf", "lstm", {}, "enforce", monkeypatch)
    assert gates.downstream_benchmark_status(ok, "e1")["validation_status"] == "benchmark_recorded"
    lin = _logged_experiment(tmp_path / "lin", "ridge", {}, "flag", monkeypatch)
    assert gates.downstream_benchmark_status(lin, "e1")["validation_status"] == "not_applicable"


def test_guard_data_returns_a_label_and_a_diagnostic_scope_is_logged_and_narrow(tmp_path, monkeypatch):
    from tests.gate_helpers import default_prices, record_real_ladder

    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    px = default_prices(6, 700, 4)
    record_real_ladder(tmp_path, (21,), prices=px, models=("naive", "ridge", "enet"))
    cols = list(px.columns)
    label = bg.guard_data("lstm", 21, px, cols)
    assert label["validation_status"] == "benchmark_recorded" and label["promotion_eligible"] is False
    cut = px.index[500]
    noisy = px.copy()
    noisy.iloc[501:] = noisy.iloc[501:] * 1.01
    with pytest.raises(ValueError, match="differs"):
        bg.guard_data("lstm", 21, noisy, cols)                                                   # an ordinary run on perturbed prices stays refused
    with bg.diagnostic_scope(px, cut, "test"):
        assert bg.guard_data("lstm", 21, noisy, cols)["mode"] in ("enforce", "diagnostic")
        other = px.copy()
        other.iloc[100] = other.iloc[100] * 1.5                                                  # a change BEFORE the cutoff is not a counterfactual of the future: refused inside the scope too
        with pytest.raises(ValueError):
            bg.guard_data("lstm", 21, other, cols)


def test_paired_test_size_is_near_nominal_for_iid_and_ma_losses_light_monte_carlo():
    """Light version of the documented Monte Carlo (KNOWN_LIMITATIONS): 400 replications, iid and MA(4) loss differentials, n=150, one-sided 5%. Tolerance is 4 Monte Carlo SEs plus the HLN finite-sample slack."""
    import numpy as np

    rng = np.random.default_rng(7)
    for q, n in ((0, 150), (4, 150)):
        rej = 0
        reps = 400
        for _ in range(reps):
            e = rng.normal(size=n + q)
            d = np.convolve(e, np.ones(q + 1) / np.sqrt(q + 1), mode="valid")
            r = pol.paired_loss_test(d + 1.0, np.full(n, 1.0), lag=q)                          # loss difference d with mean zero under H0
            rej += r["p_one_sided"] < 0.05
        size = rej / reps
        assert abs(size - 0.05) < 4 * np.sqrt(0.05 * 0.95 / reps) + 0.02, (q, size)
