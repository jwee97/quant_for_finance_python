"""INDEPENDENT verification of S14.0.27 against the AMENDED text: (a) the statistics behind the registry's acceptance criterion (the Diebold-Mariano test with the Harvey-Leybourne-Newbold correction in
``benchmarks.policy.paired_loss_test``) re-measured against independent oracles, and the Monte Carlo claim of KNOWN_LIMITATIONS re-measured; (b) an INDEPENDENT enumeration of every neural entry point under src and
scripts, classified by the verifier from reading the call graph (not copied from docs/benchmark_policy_coverage.md).

The verifier wrote none of the code. Controls pass; the defect is a STRICT xfail pin that fails under ``--runxfail`` for the stated reason. Synthetic data only.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from src.benchmarks import policy as bp

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------------------------ (a) statistics
def _se(p, r):
    return math.sqrt(p * (1 - p) / r)


@pytest.mark.parametrize("n", [12, 30, 150, 500])
def test_lag_zero_p_value_equals_the_scipy_one_sample_t_oracle_with_the_hln_factor(n):
    """Independent oracle: ``scipy.stats.ttest_1samp`` (alternative 'less'): the production statistic at lag 0 (ddof=0 variance times the HLN factor sqrt((n - 1) / n)) must equal it exactly."""
    rng = np.random.default_rng(n)
    d = rng.standard_normal(n) * 1.7 - 0.2
    t_ref = stats.ttest_1samp(d, 0.0, alternative="less").statistic
    want_stat = t_ref                                                                                      # production uses the ddof=0 variance, so the HLN factor sqrt((n-1)/n) cancels the n/(n-1): lag 0 IS the exact t-test
    got = bp.paired_loss_test(d, np.zeros(n), lag=0)
    assert got["statistic"] == pytest.approx(want_stat, rel=1e-9)
    assert got["p_one_sided"] == pytest.approx(stats.t.cdf(want_stat, n - 1), rel=1e-9) and got["mean_diff"] == pytest.approx(d.mean())


def test_direction_is_candidate_minus_baseline_and_a_better_candidate_has_a_small_p():
    rng = np.random.default_rng(3)
    base = rng.standard_normal(200) + 5.0
    better, worse = base - 0.5 + 0.2 * rng.standard_normal(200), base + 0.5 + 0.2 * rng.standard_normal(200)
    assert bp.paired_loss_test(better, base)["p_one_sided"] < 1e-6 and bp.paired_loss_test(worse, base)["p_one_sided"] > 1 - 1e-6
    with pytest.raises(ValueError):
        bp.paired_loss_test(np.ones(5), np.ones(6))
    with pytest.raises(ValueError):
        bp.paired_loss_test(np.ones(5), np.ones(5))                                                      # fewer than 10 paired losses


def test_size_is_nominal_for_iid_losses_and_power_matches_the_noncentral_t():
    rng = np.random.default_rng(20261224)
    R = 4000
    for n in (50, 150):
        rej = sum(bp.paired_loss_test(rng.standard_normal(n), np.zeros(n))["p_one_sided"] < 0.05 for _ in range(R)) / R
        assert abs(rej - 0.05) < 4 * _se(0.05, R) + 0.004, (n, rej)                                        # the HLN factor shrinks the statistic by sqrt((n-1)/n): a hair under nominal
    n = 50
    pw = sum(bp.paired_loss_test(rng.standard_normal(n) - 0.3, np.zeros(n))["p_one_sided"] < 0.05 for _ in range(R)) / R
    exact = 1 - stats.nct.cdf(stats.t.ppf(0.95, n - 1), n - 1, 0.3 * math.sqrt(n))
    assert abs(pw - exact) < 4 * _se(exact, R) + 0.01, (pw, exact)


def test_serial_dependence_with_the_matching_lag_stays_within_the_documented_liberal_band_and_a_wrong_lag_is_not_detected():
    rng = np.random.default_rng(99)
    q, n, R = 4, 150, 3000
    th = np.ones(q + 1) / math.sqrt(q + 1)
    ok = bad = 0
    for _ in range(R):
        d = np.convolve(rng.standard_normal(n + q), th, mode="valid")
        ok += bp.paired_loss_test(d, np.zeros(n), lag=q)["p_one_sided"] < 0.05
        bad += bp.paired_loss_test(d, np.zeros(n), lag=0)["p_one_sided"] < 0.05
    assert ok / R < 0.075                                                                                  # matching lag: slightly liberal, as documented
    assert bad / R > 0.12                                                                                  # lag 0 on an MA(4) differential over-rejects (the caller's lag is trusted, not checked): STATED limit


def test_the_evidence_validator_refuses_underpowered_and_mismatched_comparisons(tmp_path):
    p = bp.get("network.gnn")
    base = {b: {p.primary_metric: 1.0, "n_eval": 40} for b in p.baselines_required}
    ev = bp.build_evidence("network.gnn", {"a": 1}, base, {p.primary_metric: 0.9, "n_eval": 40}, {b: {"p_one_sided": 0.01} for b in p.baselines_required}, {"n_eval": 40}, {"epochs": 1}, "simulated")
    assert bp.evaluate(ev)["verdict"] == "passed"
    small = bp.build_evidence("network.gnn", {"a": 1}, {b: {**r, "n_eval": 20} for b, r in base.items()}, {p.primary_metric: 0.9, "n_eval": 20}, ev["paired"], {"n_eval": 20}, {"epochs": 1}, "simulated")
    assert bp.evaluate(small)["verdict"] == "incomplete"
    ev2 = dict(ev, paired={b: {"p_one_sided": 0.2} for b in p.baselines_required})
    assert bp.evaluate(ev2)["verdict"] == "failed"                                                         # a better point estimate with a large p is a preserved negative result
    forged = dict(ev, identity={"spec": {"a": 2}, "hash": ev["identity"]["hash"]})
    assert bp.evaluate(forged)["verdict"] == "incomplete"                                                  # a spec that does not hash to its identity is refused


@pytest.mark.xfail(strict=True, reason="PIN S1: KNOWN_LIMITATIONS.md (round 2, D1) states 'q=0 n=500 size 0.035 +- 0.004' for the paired test. Independent re-measurement (8000 iid-normal replications, production "
                   "function, fixed seed; exact theory: a one-sample t-test has size 0.05, the HLN factor sqrt(499/500) changes it by < 0.001) gives about 0.051; the documented 0.035 is 6 Monte Carlo SEs away "
                   "(30000 replications: 0.0512, z = -12.8). The documented number is wrong, not the code")
def test_pin_the_documented_monte_carlo_size_for_q0_n500_is_reproduced():
    text = (ROOT / "KNOWN_LIMITATIONS.md").read_text()
    m = re.search(r"q=0 n=500 size ([0-9.]+) \+- ([0-9.]+)", text)
    assert m, "the documented size is not in KNOWN_LIMITATIONS.md"
    claimed, claimed_se = float(m.group(1)), float(m.group(2))
    rng = np.random.default_rng(777)
    R, n = 8000, 500
    size = sum(bp.paired_loss_test(rng.standard_normal(n), np.zeros(n))["p_one_sided"] < 0.05 for _ in range(R)) / R
    assert abs(size - 0.05) < 4 * _se(0.05, R)                                                             # control inside the pin: the code is nominal
    assert abs(size - claimed) < 3 * math.hypot(_se(size, R), claimed_se), (claimed, size)


# ------------------------------------------------------------------------------------------------------------------ (b) independent coverage enumeration
# class: gated_route (a route / strategy / CLI / factory path that refuses without its benchmark by default), library (low-level execution, T1: no certificate by the amended text), helper (not an entry point),
# not_research (performance benchmark scripts of training infrastructure), exploratory_only (policy defined, no runner: formal run refused).
CLASSIFICATION = {
    "src/derivatives/deep_hedging.py": ("library", "route /api/optionslab/hedging kind=deep (policy hedging.deep: formal inline, exploratory labelled); assets.option_models.hedge_report (CLI quant models) carries a benchmark status; library train()"),
    "src/distributional/neural.py": ("library", "routes /api/distribution/{walkforward (formal inline), worlds, audit, ensemble (exploratory only)}; scripts/run_distributional_studies.py = library tier, simulated/historical, no label"),
    "src/mathlib/neuralsde.py": ("library", "demo_nsde: generated-path demo is T1; own series: exploratory-only (policy sde.neural, no runner)"),
    "src/mathlib/signatures.py": ("library", "differential-equation solver demo (demo_signatures), no research claim"),
    "src/ml/catalog_extra.py": ("gated_route", "reached only through ml.models.make_model (factory guard)"),
    "src/ml/deep/checkpoint.py": ("helper", "training infrastructure of the ML path"),
    "src/ml/deep/gradients.py": ("helper", "training infrastructure of the ML path"),
    "src/ml/deep/losses.py": ("helper", "training infrastructure of the ML path"),
    "src/ml/deep/model.py": ("gated_route", "ML path model wrapper, built through ml.models.make_model"),
    "src/ml/deep/nets.py": ("helper", "network definitions"),
    "src/ml/deep/profiles.py": ("helper", "training profiles"),
    "src/ml/deep/session.py": ("helper", "training session of the ML path, also used by library trainers"),
    "src/ml/deep/trainer.py": ("helper", "training loop"),
    "src/ml/graph.py": ("gated_route", "ML path gcn / gat, built through ml.models.make_model"),
    "src/ml/model_report.py": ("helper", "reports on a fitted model"),
    "src/ml/provenance.py": ("helper", "records framework versions"),
    "src/ml/rl/agent.py": ("gated_route", "ML path ppo / sac / recurrent_ppo (kinds in gate.neural_kinds), built through ml.models.make_model"),
    "src/ml/rl/env.py": ("helper", "RL environment of the ML path"),
    "src/ml/rl/sb3_state.py": ("helper", "RL state serialisation"),
    "src/ml/verification.py": ("helper", "checks"),
    "src/mllab/core.py": ("helper", "sklearn MLP rung of the ladder (the BENCHMARK side, not a gated candidate)"),
    "src/models/deep_family.py": ("gated_route", "backtest deep_window via strategies.deep (guard_data)"),
    "src/models/deep_forecast.py": ("gated_route", "backtest deep_window via strategies.deep (guard_data)"),
    "src/models/deep_sequence.py": ("gated_route", "backtest deep_window via strategies.deep (guard_data)"),
    "src/models/diffusion.py": ("gated_route", "scenario generator diffusion (/api/scenarios/run, CLI quant scenarios; policy scenario.generative)"),
    "src/models/explain.py": ("helper", "permutation importance, no training of a gated model"),
    "src/models/generative.py": ("gated_route", "scenario generators wgan_gp / factor_vae (policy scenario.generative)"),
    "src/models/graph_forecast.py": ("exploratory_only", "no caller; policy graph.forecast has no runner"),
    "src/models/pinn.py": ("exploratory_only", "no caller; policy pinn has no runner"),
    "src/models/representation.py": ("gated_route", "backtest deep_representation via strategies.representation (guard_data)"),
    "src/network/gnn.py": ("gated_route", "/api/network/gnn (policy network.gnn); benchmarks.runners"),
    "src/rl/deep.py": ("exploratory_only", "no route caller in src (scripts only); policy rl.deep has no runner"),
    "src/strategies/deep.py": ("gated_route", "backtest deep_window (guard_data), chronos / timesfm (_tsfm_guard)"),
    "src/strategies/representation.py": ("gated_route", "backtest deep_representation (guard_data)"),
    "src/strategies/factor_models.py": ("gated_route", "ml_factor_model kind=mlp (guard_data policy ml.factor_mlp)"),
    "scripts/baseline_environment.py": ("not_research", "environment report"),
    "scripts/benchmark_gradient_monitoring.py": ("not_research", "training-infrastructure timing"),
    "scripts/benchmark_training.py": ("not_research", "training-infrastructure timing"),
    "scripts/verify_windows_recovery.py": ("not_research", "checkpoint recovery check"),
}
_PAT = re.compile(r"import torch|from torch|stable_baselines3|import gymnasium|from gymnasium|MLPRegressor|MLPClassifier|sklearn\.neural_network")


def test_every_neural_importing_file_in_src_and_scripts_is_classified_by_the_verifier():
    found = sorted(str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if _PAT.search(p.read_text(errors="replace")))
    missing = [f for f in found if f not in CLASSIFICATION]
    stale = [f for f in CLASSIFICATION if not (ROOT / f).exists()]
    assert missing == [], f"neural entry points not classified by this verification: {missing}"
    assert stale == []


def test_every_gated_route_file_calls_a_gate_function_or_is_reached_only_through_one():
    """For the entry points that carry their own guard the call is present in the source (a textual control; the behaviour is exercised by the route tests)."""
    needles = {"src/strategies/deep.py": ("guard_data(", "_tsfm_guard"), "src/strategies/representation.py": ("guard_data(",), "src/strategies/factor_models.py": ("guard_data(",),
               "src/ml/models.py": ("guard_model(",), "src/ml/experiments.py": ("guard(",), "src/webapp/network_api.py": ("research_mode", "gate_inline", "pol."),
               "src/webapp/distributional_api.py": ("gate_inline", "research_mode"), "src/webapp/options_lab_api.py": ("research_mode",), "src/webapp/scenarios_api.py": ("research_mode", "gate_inline"),
               "src/mathlib/demo_nsde.py": ("research_mode",)}
    for f, ns in needles.items():
        text = (ROOT / f).read_text()
        assert all(n in text for n in ns), (f, [n for n in ns if n not in text])


def test_policies_cover_the_architectures_the_dag_registry_gates_and_name_the_unimplemented_ones():
    from src.experiment import REGISTRY

    gated = {REGISTRY.get(i).policy_id for i in REGISTRY.ids() if REGISTRY.get(i).gated}
    assert gated and gated <= set(bp.POLICIES), gated - set(bp.POLICIES)
    assert {"rl.deep", "pinn", "graph.forecast", "sde.neural"} <= {p for p in bp.POLICIES if bp.POLICIES[p].runner_status == "not_implemented"}


@pytest.mark.xfail(strict=True, reason="PIN C1: gate.neural_kinds() (the ML path's neural kinds) contains 'ae', 'rl_ppo', 'rl_recurrent_ppo', 'rl_sac', which NO policy names in its architectures, so "
                   "experiment.verdict.covered_policy_without_gate() (which finds a covered architecture by policy_for(config['model'])) returns None for an UNGATED DAG node (e.g. portfolio.construct) that names "
                   "them, while the same node naming 'ppo', 'sac', 'lstm' is refused by judge_benchmarked")
def test_pin_every_neural_kind_the_gate_knows_is_covered_when_an_ungated_dag_node_names_it():
    from src.experiment.verdict import covered_policy_without_gate
    from src.mllab import gate

    uncovered = sorted(k for k in gate.neural_kinds() if covered_policy_without_gate("portfolio.construct", {"model": k}) is None)
    assert covered_policy_without_gate("portfolio.construct", {"model": "ppo"}) is not None and covered_policy_without_gate("portfolio.construct", {"model": "ridge"}) is None      # controls
    assert uncovered == [], uncovered
