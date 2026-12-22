"""Independent verification of the central benchmark policy architecture (owner decisions 1 and 2): statistics, record integrity, tiers, coverage and the defects found.

Written by the verifier, not the implementer. Tests that PASS pin behaviour that was verified. Tests marked ``xfail(strict=True)`` pin a DEFECT: they state the correct behaviour and fail today; when the defect is
fixed they XPASS and strict mode forces removal of the marker (``--runxfail`` shows the raw failure)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import policy as pol
from src.benchmarks import runners as rn
from src.mllab import gate as bg

ROOT = Path(__file__).resolve().parents[1]
FLOOR = "QUANT_BENCHMARK_GATE"


# ------------------------------------------------------------------------------------------------------------ (D) the paired test
def _indep_dm_one_sided(a, b, lag):
    """Candidate ``a`` better than ``b``: H1 mean(a - b) < 0. Bartlett (Newey-West) long-run variance, normal reference, written from the formula."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n, m = len(d), d.mean()
    e = d - m
    v = e @ e / n + 2 * sum((1 - k / (lag + 1.0)) * (e[k:] @ e[:n - k]) / n for k in range(1, lag + 1))
    t = m / math.sqrt(v / n)
    from scipy import stats

    return m, t, float(stats.norm.cdf(t))


@pytest.mark.parametrize("lag", [0, 1, 4])
@pytest.mark.parametrize("shift", [-0.3, 0.0, 0.4])
def test_paired_loss_test_equals_an_independent_dm_implementation(lag, shift):
    rng = np.random.default_rng(100 + lag)
    a, b = rng.standard_normal(180) ** 2, rng.standard_normal(180) ** 2 + shift
    r = pol.paired_loss_test(a, b, lag)
    m, t, p = _indep_dm_one_sided(a, b, lag)
    assert r["mean_diff"] == pytest.approx(m, rel=1e-12) and r["statistic"] == pytest.approx(t, rel=1e-10) and r["p_one_sided"] == pytest.approx(p, rel=1e-9, abs=1e-12)
    assert r["n"] == 180 and r["lag"] == lag


def _differentials(n, q, phi, reps, rng):
    e = rng.standard_normal((reps, n + q + 60))
    d = np.array([np.convolve(r, np.ones(q + 1) / math.sqrt(q + 1), mode="valid") for r in e])[:, :n + 60] if q else e[:, :n + 60]
    if phi:
        out = np.zeros_like(d)
        for i in range(1, d.shape[1]):
            out[:, i] = phi * out[:, i - 1] + d[:, i]
        d = out
    return d[:, -n:]


def _reject_rate(n, q, phi, lag, shift=0.0, reps=1200, seed=3):
    D = _differentials(n, q, phi, reps, np.random.default_rng(seed)) + shift
    z = np.zeros(n)
    return float(np.mean([pol.paired_loss_test(d, z, lag)["p_one_sided"] < 0.05 for d in D]))


def test_size_power_and_direction_for_independent_loss_differentials():
    """Monte Carlo (1200 reps): under the null the one-sided test at 0.05 rejects about 5% (standard error 0.6 points); it has power against a candidate that is better, and it does not reject when the candidate is worse."""
    size = _reject_rate(150, 0, 0.0, 0)
    assert 0.035 <= size <= 0.07, size
    assert _reject_rate(150, 0, 0.0, 0, shift=-0.3) > 0.9                                   # candidate better by 0.3 sd per observation
    assert _reject_rate(150, 0, 0.0, 0, shift=+0.3) < 0.005                                 # candidate WORSE: the one-sided test must not reject
    assert _reject_rate(60, 0, 0.0, 0, shift=-0.5) > 0.7


@pytest.mark.xfail(strict=True, reason="DEFECT D1: Newey-West/Bartlett weights with lag = q under-estimate the long-run variance of an MA(q) loss differential (overlapping horizons); the policy uses lag = ceil(horizon/stride) - 1 = q, so the "
                   "size is about 8 to 10% at nominal 5% even at n = 500 (MA(1) with lag 1: 7 to 8%). A lag above q, a rectangular (Hansen-Hodrick) estimator, or the Harvey-Leybourne-Newbold correction is needed")
def test_overlapping_horizon_loss_differentials_keep_the_nominal_size():
    assert _reject_rate(500, 4, 0.0, 4, reps=1500) <= 0.065                                       # measured 0.083 to 0.097 (3 seeds, 1500 reps); the iid control at n = 500 gives 0.044 to 0.053


def _gnn_task():
    from src.network import gnn

    return gnn.simulate_gnn_task(160, 8, 0.25, 0.5, 0)


@pytest.mark.xfail(strict=True, reason="DEFECT D2: the GNN comparison pools the (date, node) squared errors as independent observations (n = test dates x nodes). Nodes of one date share the graph and the noise: on the simulated task "
                   "the intra-date correlation of the loss differential is 0.0 to 0.14 (design effect up to 2.3), so the one-sided p-value is too small. The paired test should use one loss per date")
def test_gnn_paired_test_does_not_treat_nodes_of_one_date_as_independent():
    pytest.importorskip("torch")
    task = _gnn_task()
    ev = rn.gnn_evidence(task, ("gcn",), epochs=10, hidden=4, seed=0)[0]
    test_dates = ev["partition"]["test_dates"]
    for name, row in ev["paired"].items():
        assert row["n"] <= test_dates, (name, row["n"], test_dates)


# ------------------------------------------------------------------------------------------------------------ (D) record integrity
def _ev(policy_id="network.gnn", cand=0.5, base=1.0, p=0.001, source="simulated", n=100):
    p_ = pol.get(policy_id)
    mk = p_.primary_metric
    baselines = {b: {mk: base + 0.1 * i, "n_eval": n} for i, b in enumerate(p_.baselines_required)}
    best = min(baselines, key=lambda b: baselines[b][mk])
    paired = {best: {"mean_diff": cand - base, "p_one_sided": p, "n": n, "lag": 0, "statistic": -3.0}}
    return pol.build_evidence(policy_id, {"x": 1}, baselines, {"name": "c", mk: cand, "n_eval": n}, paired, {"n_eval": n}, {"candidate": "fixed", "baselines": "fixed"}, source)


def test_a_hand_edited_verdict_and_hand_edited_numbers_are_recomputed_not_trusted(tmp_path):
    rec = pol.record(tmp_path, _ev(cand=0.5, p=0.001))
    assert rec["verdict"] == "passed"
    path = tmp_path / "benchmarks" / pol.FILE
    row = json.loads(path.read_text().splitlines()[0])
    row["verdict"] = "failed"                                                                   # flip the stored verdict only
    path.write_text(json.dumps(row) + "\n")
    assert pol.find_record(tmp_path, "network.gnn", rec["identity"]["hash"]) is None
    row["verdict"] = "passed"
    row["candidate"]["mse"] = 5.0                                                               # numbers say the candidate is worse: the stored 'passed' must not survive
    path.write_text(json.dumps(row) + "\n")
    assert pol.find_record(tmp_path, "network.gnn", rec["identity"]["hash"]) is None
    row["identity"]["spec"]["x"] = 2                                                            # the spec no longer hashes to the identity
    path.write_text(json.dumps(row) + "\n")
    assert pol.evaluate(row)["verdict"] == "incomplete"


def test_incomplete_or_wrong_n_records_are_refused_and_failures_are_preserved(tmp_path):
    ev = _ev()
    ev["candidate"]["n_eval"] = 99
    with pytest.raises(ValueError, match="not an equivalent comparison"):
        pol.record(tmp_path, ev)
    ev = _ev()
    del ev["baselines"][next(iter(ev["baselines"]))]
    with pytest.raises(ValueError, match="required by policy"):
        pol.record(tmp_path, ev)
    ev = _ev()
    ev["tuning_budget"] = {}
    with pytest.raises(ValueError, match="tuning_budget"):
        pol.record(tmp_path, ev)
    assert pol.read(tmp_path) == []                                                             # nothing half-complete is stored
    bad = pol.record(tmp_path, _ev(cand=2.0, p=0.99))
    assert bad["verdict"] == "failed" and len(pol.read(tmp_path)) == 1                         # a negative result is stored, not discarded


def test_the_candidate_must_beat_the_best_baseline_not_an_average_one():
    ev = _ev(cand=1.05, base=1.0, p=0.001)                                                      # better than the worse baselines, worse than the best
    assert pol.evaluate(ev)["verdict"] == "failed"
    ev = _ev(cand=0.5, base=1.0, p=0.2)                                                         # better but not significant
    assert pol.evaluate(ev)["verdict"] == "failed"


def test_the_paired_p_value_is_part_of_the_record_and_missing_pairing_fails_the_candidate():
    ev = _ev()
    ev["paired"] = {}
    assert pol.evaluate(ev)["verdict"] == "failed"


def test_known_limit_the_identity_hash_covers_the_spec_only_so_source_is_not_tamper_evident(tmp_path):
    """PINS A STATED LIMIT (not a defect to fix here): the record store is an integrity control, not a security boundary. A record whose ``source`` is edited keeps its identity and its recomputed verdict."""
    rec = pol.record(tmp_path, _ev(source="simulated"))
    path = tmp_path / "benchmarks" / pol.FILE
    row = json.loads(path.read_text().splitlines()[0])
    row["source"] = "platform"
    path.write_text(json.dumps(row) + "\n")
    assert pol.find_record(tmp_path, "network.gnn", rec["identity"]["hash"]) is not None


def test_no_production_path_consults_the_policy_record_store():
    """``find_record`` and ``promotion_check`` have no caller outside the policy module and tests: the stored records are an audit trail; tier 4 for the non-ML families is enforced by there being NO promotion path."""
    hits = []
    for p in (ROOT / "src").rglob("*.py"):
        if p.name == "policy.py" and p.parent.name == "benchmarks":
            continue
        t = p.read_text()
        for needle in ("find_record(", "promotion_check("):
            if needle in t:
                hits.append((p.name, needle))
    assert hits == [], hits


# ------------------------------------------------------------------------------------------------------------ (B) exploratory tier
def test_default_is_the_mandatory_benchmark_and_exploratory_is_explicit(monkeypatch):
    monkeypatch.delenv(FLOOR, raising=False)
    assert pol.research_mode({}) == "formal" and pol.research_mode(None) == "formal" and pol.research_mode({"research_mode": "formal"}) == "formal"
    assert bg.DEFAULT_MODE == "enforce" and bg.env_mode() == "enforce"
    for bad in ("", "Exploratory", "EXPLORATORY", None, 1, True, ["exploratory"], "formal "):
        with pytest.raises(ValueError):
            pol.research_mode({"research_mode": bad})


def test_an_exploratory_status_can_never_be_stamped_over_or_promoted():
    st = pol.exploratory_status("dist.mdn_pnn")
    assert not pol.promotion_check(st)[0] and st["promotion_eligible"] is False and st["validation_status"] == pol.UNVALIDATED
    res = pol.stamp({"a": 1}, st)
    ok_status = {**pol.formal_status("dist.mdn_pnn", {"verdict": "passed", "source": "platform", "identity": {"hash": "h"}, "baselines": {}}), "tier": "formal"}
    again = pol.stamp(res, ok_status)                                                           # a later 'passed' stamp must not overwrite a stricter unvalidated one
    assert again["validation_status"] == pol.UNVALIDATED and not pol.promotion_check(again["benchmark_policy"])[0]
    for forged in (None, {}, {"validation_status": "benchmark_passed"}, {"validation_status": "benchmark_passed", "promotion_eligible": True, "promotion_blockers": ["x"]},
                   {"validation_status": "benchmark_passed", "promotion_eligible": "yes"}, "benchmark_passed"):
        assert not pol.promotion_check(forged)[0]


def test_the_operator_floor_removes_the_exploratory_mode_in_the_library_and_gate(monkeypatch):
    monkeypatch.setenv(FLOOR, "enforce")
    with pytest.raises(ValueError, match="QUANT_BENCHMARK_GATE=enforce"):
        pol.research_mode({"research_mode": "exploratory"})
    with pytest.raises(ValueError):
        bg.mode_from({"benchmark_gate": "flag"})
    with pytest.raises(ValueError):
        bg.mode_from({"benchmark_gate": "off", "benchmark_override": "because"})
    monkeypatch.delenv(FLOOR)
    assert bg.mode_from({"benchmark_gate": "flag"})[0] == "flag"                                # explicit opt-down without the floor is the documented ML-path exploratory tier
    with pytest.raises(ValueError, match="benchmark_override"):
        bg.check("/nonexistent-root", 5, "lstm", {"benchmark_gate": "off"})                     # 'off' needs a reason


def test_the_spec_discrepancy_is_reported_and_marked_as_awaiting_the_owner(tmp_path):
    rep = pol.report(tmp_path)
    assert rep["default_research_mode"] == "formal" and rep["spec_discrepancy"]["status"].startswith("AWAITING OWNER APPROVAL")
    text = (ROOT / "KNOWN_LIMITATIONS.md").read_text()
    assert "SPEC DISCREPANCY FOR OWNER APPROVAL" in text and "NOT compatible with the literal text" in text
    assert "require meaningful benchmarks before complex neural architectures" in (ROOT / "MASTER_SPEC.md").read_text()
    spec = (ROOT / "MASTER_SPEC.md").read_text()
    assert "exploratory" not in spec.lower().split("require meaningful benchmarks before complex neural architectures")[1][:200]      # MASTER_SPEC was NOT amended


# ------------------------------------------------------------------------------------------------------------ (A) coverage: independent enumeration
# Every source file that imports torch, classified by the VERIFIER from reading the call graph (not copied from docs/benchmark_policy_coverage.md).
TORCH_FILES = {
    "src/derivatives/deep_hedging.py": "hedging.deep (library + /api/optionslab/hedging + assets.option_models.hedge_report)",
    "src/distributional/neural.py": "dist.mdn_pnn (library; /api/distribution/*; netportfolio/portfolio engine use non-neural models only)",
    "src/mathlib/neuralsde.py": "sde.neural (mathlib demo route; own series exploratory-only)",
    "src/mathlib/signatures.py": "library: signature differential-equation solver demo, no financial claim",
    "src/ml/deep/checkpoint.py": "ml.forward_return.neural infrastructure", "src/ml/deep/gradients.py": "ml.forward_return.neural infrastructure", "src/ml/deep/losses.py": "ml.forward_return.neural infrastructure",
    "src/ml/deep/model.py": "ml.forward_return.neural infrastructure", "src/ml/deep/nets.py": "ml.forward_return.neural infrastructure", "src/ml/deep/profiles.py": "ml.forward_return.neural infrastructure",
    "src/ml/deep/session.py": "shared training session of every torch trainer", "src/ml/deep/trainer.py": "ml.forward_return.neural infrastructure",
    "src/ml/graph.py": "ml.forward_return.neural (gcn / gat kinds through ml.models.make_model)",
    "src/ml/rl/sb3_state.py": "ml.forward_return.neural (ppo / sac / recurrent_ppo through ml.models.make_model)",
    "src/models/deep_family.py": "ml.forward_return.neural (strategies.deep deep_window)", "src/models/deep_forecast.py": "ml.forward_return.neural (strategies.deep deep_window)",
    "src/models/deep_sequence.py": "ml.forward_return.neural (strategies.deep deep_window)", "src/models/diffusion.py": "scenario.generative", "src/models/generative.py": "scenario.generative",
    "src/models/explain.py": "library: permutation importance, no training of a research model", "src/models/graph_forecast.py": "graph.forecast (no caller)",
    "src/models/pinn.py": "pinn (no caller)", "src/models/representation.py": "ml.forward_return.neural (strategies.representation deep_representation)",
    "src/network/gnn.py": "network.gnn", "src/rl/deep.py": "rl.deep (no caller in src)", "src/strategies/deep.py": "ml.forward_return.neural / tsfm.zero_shot",
}


def test_every_source_file_that_imports_torch_is_classified():
    found = set()
    for p in (ROOT / "src").rglob("*.py"):
        t = p.read_text(errors="replace")
        if re.search(r"^\s*(import torch|from torch)", t, re.M):
            found.add(str(p.relative_to(ROOT)))
    assert found == set(TORCH_FILES), (sorted(found - set(TORCH_FILES)), sorted(set(TORCH_FILES) - found))


def test_every_neural_model_kind_the_factory_can_build_is_in_the_gate():
    from src.ml import models as m

    torch_kinds = {k for k, i in m._INFO.items() if "torch" in (i.needs or ())}
    sb3 = {k for k, i in m._INFO.items() if "stable_baselines3" in (i.needs or ())}
    assert torch_kinds and sb3 == {"ppo", "sac", "recurrent_ppo"}
    assert (torch_kinds | sb3) <= bg.neural_kinds()


def test_the_policy_registry_covers_every_family_and_does_not_force_the_ladder_on_unrelated_tasks():
    assert pol.policy_for("mdn") == "dist.mdn_pnn" and pol.policy_for("wgan_gp") == "scenario.generative" and pol.policy_for("gcn") == "network.gnn" or pol.policy_for("gcn") == "ml.forward_return.neural"
    for pid in ("hedging.deep", "pinn", "sde.neural", "rl.deep", "scenario.generative", "dist.mdn_pnn", "network.gnn", "graph.forecast"):
        p = pol.get(pid)
        assert p.runner != "ladder" and "ic" != p.primary_metric or pid == "graph.forecast", pid
    assert pol.get("hedging.deep").primary_metric == "neg_certainty_equivalent" and pol.get("hedging.deep").economic
    assert pol.get("dist.mdn_pnn").primary_metric == "crps" and pol.get("scenario.generative").primary_metric == "energy_score"
    assert pol.get("pinn").baselines_required == ("analytical", "finite_difference") and pol.get("rl.deep").lower_is_better is False
    for p in pol.POLICIES.values():
        assert p.statistical.get("alpha", 0.05) == 0.05                                           # one recorded level, no performance cut-off
        assert set(p.statistical) <= {"test", "alpha", "against", "adjustment"}


def test_runner_less_policies_refuse_formal_and_only_label_exploratory(tmp_path, monkeypatch):
    monkeypatch.delenv(FLOOR, raising=False)
    for pid in ("sde.neural", "pinn", "graph.forecast", "rl.deep"):
        assert pol.get(pid).runner_status == "not_implemented"
        with pytest.raises(ValueError, match="NOT implemented"):
            pol.gate_inline(tmp_path, pid, {}, "/t")
        assert pol.gate_inline(tmp_path, pid, {"research_mode": "exploratory"}, "/t") == "exploratory"
    assert [p for p in pol.coverage() if p["baselines_required_not_implemented"]] == [p for p in pol.coverage() if p["runner_status"] == "not_implemented" and p["baselines_required"]]


def test_library_choke_points_refuse_a_neural_model_without_a_ladder(tmp_path, monkeypatch):
    """Direct library use of the ML factory and of ``run_experiment``'s guard, including the ensemble members grammar and nesting, under the default."""
    monkeypatch.delenv(FLOOR, raising=False)
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    from src.ml import models as m

    for kind, params in (("lstm", {}), ("gcn", {}), ("model_ensemble", {"members": "ridge,lstm[epochs=1]"}), ("model_ensemble", {"members": " ridge , gat[hidden=8;heads=2] "})):
        with pytest.raises(ValueError, match="benchmark ladder"):
            m.make_model(kind, params)
    assert m.make_model("ridge", {}) is not None
    with pytest.raises(ValueError, match="benchmark ladder"):
        bg.guard({"model": {"kind": "model_ensemble", "params": {"members": "ridge,tcn"}}, "dataset": {"horizon": 5}})


def test_a_ladder_unlocks_only_its_own_data(tmp_path, monkeypatch):
    """A ladder recorded on one set of prices does not unlock a forecaster that reads other prices, at the same horizon."""
    from tests.gate_helpers import default_prices, record_real_ladder

    monkeypatch.delenv(FLOOR, raising=False)
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    a, b = default_prices(8, 720, 1), default_prices(8, 720, 2)
    record_real_ladder(tmp_path, (21,), prices=a, models=("naive", "ridge", "enet"))
    bg.guard_data("lstm", 21, a, list(a.columns))
    with pytest.raises(ValueError, match="benchmark ladder"):
        bg.guard_data("lstm", 21, b, list(b.columns))
    with pytest.raises(ValueError, match="benchmark ladder"):
        bg.guard_data("lstm", 5, a, list(a.columns))                                                 # another horizon
    bg.guard_data("mlp", 21, a, list(a.columns), policy="ml.factor_mlp", models_required=("naive", "ridge", "enet"))
    with pytest.raises(ValueError, match="benchmark ladder"):
        bg.guard_data("chronos", 21, a, list(a.columns), policy="tsfm.zero_shot", models_required=("naive", "ridge", "ols"))


# ------------------------------------------------------------------------------------------------------------ defects found by the verifier
@pytest.mark.xfail(strict=True, reason="DEFECT C1 (inconsistent enforcement): the mathlib neural SDE on the user's own series ignores the operator floor. demo_nsde compares research_mode with a string and never calls "
                   "policy.research_mode, so with QUANT_BENCHMARK_GATE=enforce the exploratory (unvalidated) fit still runs while every other route refuses it")
def test_neural_sde_exploratory_is_refused_under_the_operator_floor(monkeypatch):
    pytest.importorskip("torch")
    import importlib

    from src.mathlib import catalog, registry

    for mod in catalog.DEMO_MODULES:
        importlib.import_module("src.mathlib." + mod)
    fn = registry.METHODS["calculus.neural_sde"]["fn"]
    monkeypatch.setenv(FLOOR, "enforce")
    series = list(np.cumsum(np.random.default_rng(0).standard_normal(300)) * 0.1)
    base = {"model": "ou", "kappa": 2.0, "theta": 0.5, "sigma": 0.6, "paths": 2, "steps": 300, "dt": 0.1, "epochs": 20, "hidden": 4, "seed": 0, "x": series, "research_mode": "exploratory"}
    with pytest.raises(ValueError):
        fn(base)


@pytest.mark.xfail(strict=True, reason="DEFECT B1 (the exploratory/flag tier leaks into promotion through an ensemble): benchmark_promotion_block reads only experiments.model_kind; a model_ensemble whose members include a "
                   "network is stored with model_kind 'model_ensemble', so the benchmark clause returns None and an UNVALIDATED (flag/off) experiment is not refused by it (other gates still apply). Verified with a real "
                   "run: ridge,lstm trained under benchmark_gate=flag gives model_kind model_ensemble and benchmark_promotion_block None")
def test_an_ensemble_with_a_neural_member_is_blocked_at_promotion_like_a_single_network(tmp_path):
    from src.ml import gates
    from src.ml.registry import Registry

    reg = Registry(tmp_path / "reg")
    with reg._conn() as c:                                                                       # noqa: SLF001 - the row a real run stores for the ensemble (verified by a real training run, see the report)
        c.execute("INSERT INTO experiments (id, name, created, status, config_hash, dataset_key, universe, model_kind, target, horizon, stage, source) VALUES "
                  "('e1', 'ens', '2026-01-01', 'done', 'h', 'k', 'u', 'model_ensemble', 'fwd_ret_5', 5, 'none', 'platform')")
    cfg = {"model": {"kind": "model_ensemble", "params": {"members": "ridge,lstm[epochs=1]"}}}
    assert bg.neural_in(bg.model_kinds(cfg["model"])) == ["lstm"]                              # the gate itself knows the member is neural at request time
    assert gates.benchmark_promotion_block(reg, "e1") is not None


@pytest.mark.xfail(strict=True, reason="DEFECT B2 (downstream eligibility overclaimed): KNOWN_LIMITATIONS / the policy docs say promotion AND downstream strategy eligibility are refused for unvalidated models, but only "
                   "ml.gates.authorize_stage reads the benchmark status. /api/ml/forward/step, /api/ml/strategy/controls, /api/ml/allocation/compare and /api/ml/rebacktest accepted an experiment trained under "
                   "benchmark_gate=flag (real calls, probe in the report) and their replies carry no unvalidated label")
def test_downstream_strategy_routes_read_the_benchmark_status_of_the_experiment():
    sources = {}
    for name in ("ml_api.py", "ml_strategy_api.py"):
        sources[name] = (ROOT / "src" / "webapp" / name).read_text()
    forward = sources["ml_api.py"].split("def forward_step", 1)[1].split("\n    def ", 1)[0]
    controls = sources["ml_strategy_api.py"].split("def strategy_controls", 1)[1].split("\n    def ", 1)[0]
    assert re.search(r"promotion_check|benchmark_promotion_block|unvalidated|benchmark_gate", forward) and re.search(r"promotion_check|benchmark_promotion_block|unvalidated|benchmark_gate", controls)


@pytest.mark.xfail(strict=True, reason="DEFECT A1: framework.validate.check_causality (run by default in every backtest, validate=True) evaluates the model on a bundle whose later prices are replaced by noise. deep_window / "
                   "deep_representation / chronos / timesfm / ml_factor_model(mlp) call guard_data with THESE prices, whose fingerprint matches no ladder, so under the default enforce the default validation of a "
                   "legitimately benchmarked neural strategy raises ValueError. tests/test_strategies.py[deep_window|deep_representation] fail for the same reason (and because no ladder is recorded for the fixture bundle)")
def test_causality_check_of_a_benchmarked_neural_strategy_runs_under_enforce(tmp_path, monkeypatch):
    from src.framework.data import bundle_from_prices
    from src.framework.validate import check_causality
    from tests.gate_helpers import default_prices, record_real_ladder

    monkeypatch.delenv(FLOOR, raising=False)
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    prices = default_prices(8, 700, 5)
    record_real_ladder(tmp_path, (21,), prices=prices, models=("naive", "ridge", "enet"))            # a REAL ladder for the real data: the strategy IS benchmarked

    class Guarded:
        name = "guarded"
        horizon = 21

        def forecast(self, data, **kw):
            bg.guard_data("lstm", self.horizon, data.prices, list(data.assets), route="test")
            class F:
                mean = data.returns.rolling(5).mean().shift(1)
            return F()

    bundle = bundle_from_prices(prices, name="v")
    out = check_causality(Guarded(), bundle, cutoff=bundle.index[500])
    assert out["ok"]


def test_diagnosis_of_the_causality_failure_the_perturbed_prices_have_no_ladder(tmp_path, monkeypatch):
    """Passing half of defect A1: with a real ladder for the real prices the guard accepts them and refuses exactly the perturbed copy (a different price history after the cutoff)."""
    from src.framework.data import bundle_from_prices
    from tests.gate_helpers import default_prices, record_real_ladder

    monkeypatch.delenv(FLOOR, raising=False)
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    prices = default_prices(8, 700, 5)
    record_real_ladder(tmp_path, (21,), prices=prices, models=("naive", "ridge", "enet"))
    bundle = bundle_from_prices(prices, name="v")
    noisy = bundle.perturbed_after(bundle.index[500], seed=0)
    bg.guard_data("lstm", 21, bundle.prices, list(bundle.assets))
    with pytest.raises(ValueError, match="differs from the data the ladder was run on"):
        bg.guard_data("lstm", 21, noisy.prices, list(noisy.assets))
    assert (noisy.prices.iloc[:501].to_numpy() == bundle.prices.iloc[:501].to_numpy()).all()       # up to the cutoff the two bundles are identical: the counterfactual differs only in the future


@pytest.mark.xfail(strict=True, reason="DEFECT A2 (doc inconsistency): the ml.factor_mlp / tsfm policies state that the explicit exploratory mode is available 'through the backtest's research_mode', but no backtest or tune "
                   "route has a research_mode (route_schemas); the only opt-downs for strategies.deep / factor_models / representation are the environment (QUANT_BENCHMARK_GATE=flag). The registry text must say so")
def test_policy_text_does_not_promise_a_research_mode_the_backtest_routes_lack():
    text = " ".join(str(v) for k, v in pol.get("ml.factor_mlp").as_dict().items() if k in ("failure", "promotion", "notes"))
    assert "research_mode" not in text


@pytest.mark.xfail(strict=True, reason="DEFECT B3 (exploratory tier is not labelled on the strategy path): under QUANT_BENCHMARK_GATE=flag the backtest forecasters (deep_window, deep_representation, chronos, timesfm, ml_factor_model mlp) train "
                   "without a ladder and the only trace is a RuntimeWarning and a gate_events row; guard_data returns None, no strategy result carries validation_status 'unvalidated' (grep: no such stamp in strategies/, "
                   "framework/, backtest/), so a flagged strategy run can be saved, compared and ranked like a benchmarked one. The ML API path returns a labelled status; the strategy path must too")
def test_flagged_strategy_training_returns_an_unvalidated_status_to_stamp_on_its_output(tmp_path, monkeypatch):
    from tests.gate_helpers import default_prices

    monkeypatch.setenv(FLOOR, "flag")
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    px = default_prices(8, 720, 3)
    with pytest.warns(RuntimeWarning, match="UNVALIDATED"):
        out = bg.guard_data("lstm", 21, px, list(px.columns))
    assert isinstance(out, dict) and out.get("validation_status") == "unvalidated" and out.get("promotion_eligible") is False
