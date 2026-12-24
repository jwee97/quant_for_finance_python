"""The central benchmark policy registry (owner decision 1, Dec 22; MASTER_SPEC 14: "require meaningful benchmarks before complex neural architectures").

ONE registry of task-specific policies, not one forward-return ladder for everything. Each :class:`Policy` states: the architectures and task family it covers, the eligible baselines (and which are REQUIRED), the dataset and
target compatibility, the evaluation metrics, the statistical acceptance criterion, the economic criterion where one applies, the evidence a benchmark record must carry (bound to a hash of the dataset identity), what happens on
failure, and what the result does to model promotion. Policies whose benchmark runner exists say so (``runner_status``); a policy whose runner is NOT implemented is listed as such and its architecture is
exploratory-only (no benchmark is faked).

Four execution tiers (:data:`TIERS`):

1. ``library``: low-level mathematical library execution (``fit_neural_sde``, ``MixtureDensityNetwork.fit``, ``WGANGP``, ...). Always available, needs no certificate, claims nothing.
2. ``exploratory``: training from a research route in an EXPLICIT unvalidated mode (``research_mode: "exploratory"``). Allowed, labelled ``validation_status: "unvalidated"`` in the output, and never silently validated:
   :func:`promotion_check` reads the label and refuses. An explicit operator floor (``QUANT_BENCHMARK_GATE=enforce`` set in the environment) removes this mode.
3. ``formal``: the default for a research route (``research_mode`` absent or ``"formal"``). The route needs the task-appropriate benchmark: either a recorded benchmark on the same data (the forward-return ladder for forecasters,
   see ``mllab.gate``) or a benchmark run INLINE with the candidate on one partition, one information set, one horizon and one tuning budget (:mod:`benchmarks.runners`). A failed benchmark is a PRESERVED negative
   research result that restricts promotion, not an error.
4. ``promotion``: model promotion and downstream strategy eligibility (:func:`promotion_check`, ``ml.gates.authorize_stage``): needs a recorded verdict ``passed`` computed from the evidence, a promotable data source (not a
   simulation) and no unvalidated label. Fail closed.

There are NO universal performance thresholds: the statistical criterion is a paired test of the candidate's loss against the BEST required baseline's on the same evaluation set (level and test recorded with the
evidence), and an economic criterion only where the task has one (hedging: tail loss and certainty equivalent).

This is a policy and integrity control, not a security boundary (the record file is writable by anybody with write access to the app root).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from typing import Any

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

TIERS = ("library", "exploratory", "formal", "promotion")
RESEARCH_MODES = ("formal", "exploratory")
VERSION = 1
FILE = "policy_records.jsonl"
EVENTS = "policy_events.jsonl"
UNVALIDATED = "unvalidated"
PASSED, FAILED, INCOMPLETE = "benchmark_passed", "benchmark_failed", "benchmark_incomplete"


@dataclass(frozen=True)
class Policy:
    id: str
    title: str
    architectures: tuple
    task_family: str
    targets: tuple
    dataset_compat: str
    baselines_required: tuple
    baselines_optional: tuple
    metrics: tuple
    primary_metric: str
    statistical: dict
    economic: dict | None
    evidence_required: tuple
    failure: str
    promotion: str
    runner: str                                    # dotted name of the runner, "ladder" (the forward-return ladder), or "none"
    runner_status: str                             # "implemented" | "reuses_ladder" | "not_implemented"
    baselines_implemented: tuple
    entry_points: tuple                            # ((location, tier behaviour), ...)
    promotable_sources: tuple = ("platform",)      # data sources whose evidence can make a model promotion-eligible (a simulation cannot)
    lower_is_better: bool = True
    notes: str = ""
    ladder_models: tuple = ()                      # for ladder-reusing policies: the models the ladder record must contain

    def as_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


_FAIL = ("fail closed: a missing, incomplete, mismatched or tampered record REFUSES the formal run; a candidate that does not beat the best required baseline is recorded with verdict 'failed' "
         "(a preserved negative result) and the model stays unvalidated and promotion-ineligible")
_EVID = ("policy id and version", "identity.spec and identity.hash (data fingerprints, horizon, partition, seed)", "every required baseline evaluated with every policy metric", "the candidate evaluated on the SAME evaluation set",
         "paired test of the candidate against every baseline on the primary loss", "tuning budget of the candidate and of each baseline", "data source (platform | simulated)", "verdict recomputed from the numbers")
_DM = {"test": "paired one-sided Diebold-Mariano test on the per-observation primary loss (Newey-West, lag = overlap of the targets)", "alpha": 0.05, "against": "the best required baseline by the primary metric",
       "adjustment": "none for the single primary comparison; the comparison with every other baseline is reported, not tested for acceptance"}

POLICIES: dict = {}


def _add(p: Policy) -> Policy:
    POLICIES[p.id] = p
    return p


_add(Policy(
    "ml.forward_return.neural", "Forward-return forecasters: ML experiment path, deep_window, deep_representation, reinforcement-learning agents on the ML path",
    ("lstm", "gru", "tcn", "patchtst", "nbeats", "nhits", "itransformer", "dlinear", "tft", "autoencoder", "vae", "gcn", "gat", "ppo", "sac", "recurrent_ppo", "deep_window", "deep_representation"),
    "forward-return prediction on the platform panel", ("fwd_ret", "excess_ret", "rank", "riskadj", "resid_ret", "sector_ret"),
    "platform source; ladder dataset identity must match: horizon, target FAMILY (a rank ladder does not unlock a riskadj network), universe a subset, dates inside the window, identical price history; sector_ret additionally needs the same group map",
    ("naive", "ridge"), ("lasso", "enet", "forest", "gbm", "mlp"),
    ("rank IC / ICIR (all targets)", "target-specific metrics: see mllab.targets_eval (rank: Spearman IC, rank ICIR, quantile spread, ranking stability; riskadj: association, vol-adjusted spread, risk consistency; resid_ret: residual IC, factor neutrality, residual spread; sector_ret: within-sector IC, sector-neutral spread)"),
    "ic", {"test": "ladder: paired HAC test of daily rank IC, Holm over rungs, one-sided", "alpha": 0.05, "against": "the best simpler rung", "adjustment": "Holm across rungs"}, None,
    ("a ladder record with dataset identity (source platform, horizon, target family, models naive + a linear baseline)", "per-model target metrics", "partition (first test, step, purge = horizon, embargo)"),
    "enforce (default): the build is REFUSED without a ladder on the request's data; 'flag' and 'off' are explicit, labelled opt-downs (status unvalidated); the operator floor QUANT_BENCHMARK_GATE=enforce removes them",
    "a torch model on the ML path is promotion-ineligible until a candidate-versus-ladder runner exists (no runner places a torch model in the ladder with the ladder's protocol): authorize_stage refuses staging and production",
    "ladder", "reuses_ladder", ("naive", "ridge", "lasso", "enet", "forest", "gbm", "mlp"),
    ("ML API routes (mllab.gate.enforce)", "training_api.prepare", "ml.experiments.run_experiment (mllab.gate.guard)", "ml.models.make_model (mllab.gate.guard_model)", "strategies.deep deep_window (guard_data)", "strategies.representation (guard_data)"),
    notes="the ladder panel uses the lab's own price features and a lag-0 label; it is the benchmark of the DATA and label, not of the network's feature set"))

_add(Policy(
    "ml.factor_mlp", "ml_factor_model with kind=mlp (small sklearn multilayer-perceptron regressor on price characteristics)", ("ml_factor_model:mlp",), "monthly cross-sectional return prediction", ("fwd_ret_21",),
    "platform prices, horizon 21: a forward-return ladder at 21 days on these prices that contains naive, ridge and enet",
    ("naive", "ridge", "enet"), ("lasso", "ols"), ("rank IC", "oos R^2 vs zero forecast"), "ic",
    {"test": "ladder paired HAC IC test", "alpha": 0.05, "against": "the best simpler rung", "adjustment": "Holm"}, None,
    ("ladder record at horizon 21 on these prices with models naive, ridge, enet",), "enforce by default: strategies.factor_models refuses an mlp without the ladder; the only opt-downs are the operator's environment (QUANT_BENCHMARK_GATE=flag, labelled unvalidated) (the backtest routes take no request-level exploratory switch)",
    "promotion needs the ladder record AND the candidate in the ladder (mlp rung: record models include 'mlp') with earned_complexity",
    "ladder", "reuses_ladder", ("naive", "ridge", "lasso", "enet", "mlp"), ("strategies.factor_models.MLFactorModel.score (kind=mlp): guard_data policy ml.factor_mlp",),
    ladder_models=("naive", "ridge", "enet"), notes="plain OLS is not a ladder rung (ridge with the platform's penalty is the linear factor baseline); stated, not hidden"))

_add(Policy(
    "tsfm.zero_shot", "Time-series foundation models Chronos-Bolt and TimesFM (zero-shot on the volatility-normalised 252-day window)", ("chronos", "timesfm"), "monthly return forecasting from a price window", ("fwd_ret_21",),
    "platform prices, horizon 21: a ladder on these prices containing naive and ridge (ridge on trailing returns is the classical linear time-series baseline)",
    ("naive", "ridge"), ("enet", "lasso"), ("rank IC",), "ic", {"test": "ladder paired HAC IC test", "alpha": 0.05, "against": "the best simpler rung", "adjustment": "Holm"}, None,
    ("ladder record at horizon 21 on these prices with models naive and ridge",), "enforce by default (strategies.deep guard_data policy tsfm.zero_shot)",
    "promotion needs a candidate-versus-baseline record; none can be produced for a zero-shot forecaster on the ladder protocol yet: promotion-ineligible",
    "ladder", "reuses_ladder", ("naive", "ridge", "lasso"), ("strategies.deep Chronos / TimesFM forecasters (guard_data policy tsfm.zero_shot)",),
    ladder_models=("naive", "ridge"), notes="SEASONAL NAIVE is not applicable (daily returns carry no seasonality the platform claims); a dedicated ARIMA/ETS runner is not implemented: ridge on trailing returns stands in as the classical linear time-series model, stated"))

_add(Policy(
    "dist.mdn_pnn", "Distributional neural networks: MixtureDensityNetwork and ProbabilisticNN (mdn, pnn_normal, pnn_t)", ("mdn", "pnn_normal", "pnn_t", "MixtureDensityNetwork", "ProbabilisticNN"),
    "conditional predictive distribution of h-day returns", ("h-day cumulative log return",),
    "one return series, one horizon, one stride, the same refit schedule and the same features for the candidate and every baseline (distributional.pipeline.walk_forward)",
    ("constant_normal", "constant_student_t", "historical", "vol_scaled_normal"), ("linear_qr", "bayes_linear", "dboost_normal", "dboost_t"),
    ("CRPS on the 19-level quantile approximation, comparable across families (primary)", "log score where a density exists", "PIT KS p-value", "90% coverage", "pinball loss at the 5% level (lower tail)"), "crps",
    {**_DM, "test": "paired one-sided Diebold-Mariano on the per-origin CRPS (distributional.scoring.skill_test, Newey-West lag = ceil(horizon / stride) - 1)"}, None, _EVID, _FAIL,
    "verdict 'passed' on platform returns required; a simulated-world run never makes a model promotion-eligible", "benchmarks.runners.distributional_evidence", "implemented",
    ("constant_normal", "constant_student_t", "historical", "vol_scaled_normal", "linear_qr", "bayes_linear", "dboost_normal", "dboost_t"),
    ("POST /api/distribution/walkforward with a neural model (inline evidence)", "POST /api/distribution/{worlds,audit,ensemble,portfolio,conformal,...} with mdn/pnn: explicit exploratory only (no formal runner for those variants)"),
    notes="the Student-t constant baseline is new (pipeline._ConstantStudentT, fitted by maximum likelihood on the training targets)"))

_add(Policy(
    "scenario.generative", "Scenarios generators wgan_gp, factor_vae, diffusion", ("wgan_gp", "factor_vae", "diffusion"), "unconditional scenario generation of multi-asset h-day paths", ("daily returns, multi-asset",),
    "same asset set, same horizon, same training window and same held-out windows for the candidate and the baselines (scenarios.generators)", ("bootstrap", "copula"), ("historical", "arima_garch", "risk_factor"),
    ("energy score on held-out terminal returns (primary)", "excess kurtosis error", "lower-tail (5%) error", "squared-return autocorrelation error", "dependence: Frobenius error of the correlation matrix"), "energy_score",
    {**_DM, "test": "paired one-sided Diebold-Mariano on the per-window energy score of the terminal h-day return vector"}, None, _EVID, _FAIL,
    "platform evidence with verdict 'passed' required; scenario sets are research objects, a generative model is never used for risk limits on a failed benchmark", "benchmarks.runners.scenario_evidence", "implemented",
    ("bootstrap", "copula", "historical", "arima_garch"), ("POST /api/scenarios/run with wgan_gp / factor_vae / diffusion (inline evidence in the job)",),
    notes="held-out windows are non-overlapping h-day blocks after the training window; the generators are unconditional so one scenario set is scored against every window"))

_add(Policy(
    "network.gnn", "Network GNN (GCN, GAT) node regression", ("gcn", "gat", "NodeGNN"), "node-level prediction on a graph", ("simulated node regression task",),
    "same graph, same features, same train/test split for GNN and baselines", ("ridge_own", "mlp_no_graph", "ridge_neighbour_mean"), ("ols",), ("test mean squared error (primary)", "test R^2"), "mse",
    {**_DM, "test": "paired one-sided Diebold-Mariano on the per-observation squared error"}, None, _EVID, _FAIL,
    "the platform route trains on a SIMULATED task only: evidence is simulated and can never make a model promotion-eligible", "benchmarks.runners.gnn_evidence", "implemented",
    ("ridge_own", "mlp_no_graph", "ridge_neighbour_mean"), ("POST /api/network/gnn (inline evidence)",), promotable_sources=(), notes="'simpler network features' = ridge on the node's own feature plus the mean of its neighbours' features"))

_add(Policy(
    "hedging.deep", "Deep hedging (derivatives.deep_hedging)", ("deep_hedging", "HedgePolicy"), "hedging a short option under proportional costs", ("simulated GBM paths",),
    "same simulated paths, same premium, same costs, same risk aversion for the network and the baselines", ("none", "delta"), ("band", "leland"),
    ("per-path P&L after costs", "hedging error standard deviation", "negative certainty equivalent under exponential utility (primary: the objective the network is trained on)", "CVaR 95% of the loss"), "neg_certainty_equivalent",
    {**_DM, "test": "paired one-sided test on the per-path exponential-utility loss exp(-a * pnl) (independent paths: lag 0); the certainty equivalent is a monotone function of its mean"},
    {"rule": "the candidate's 95% CVaR of the loss must be no worse than the best baseline's (costs are inside the P&L)", "metrics": [["cvar95_loss", "lower"]]}, _EVID, _FAIL,
    "simulated constant-volatility GBM evidence never makes a model promotion-eligible", "benchmarks.runners.hedging_evidence", "implemented", ("none", "delta", "band"),
    ("POST /api/optionslab/hedging kind=deep (inline evidence)",), promotable_sources=(), notes="dynamic programming is not tractable for this hedging problem here (the tabular DP exists for the toy MDP only) and is not run"))

_add(Policy(
    "sde.neural", "Neural SDE (mathlib.neuralsde)", ("neural_sde",), "calibration of a drift/diffusion pair to paths", ("paths",), "same paths, same time grid, same held-out paths",
    ("gbm_mle", "ou_mle"), (), ("held-out path log-likelihood", "terminal distribution distance"), "heldout_nll", {**_DM}, None, _EVID, _FAIL, "promotion-ineligible until a runner exists", "none", "not_implemented", (),
    ("mathlib demo route (library demonstration on simulated paths): tier 1 library execution", "any research use: exploratory-only"), promotable_sources=(), notes="POLICY DEFINED, BENCHMARK RUNNER NOT IMPLEMENTED: exploratory-only"))

_add(Policy(
    "pinn", "Physics-informed networks (models.pinn)", ("BSMPINN", "VasicekPINN", "HestonPINN"), "PDE solution / pricing", ("pricing PDEs",), "same PDE, same domain, same evaluation grid",
    ("analytical", "finite_difference"), (), ("max abs error vs the analytical solution", "PDE residual"), "max_abs_error", {**_DM}, None, _EVID, _FAIL, "promotion-ineligible until a runner exists", "none", "not_implemented", (),
    ("library only (no route imports it): tier 1",), promotable_sources=(), notes="POLICY DEFINED, BENCHMARK RUNNER NOT IMPLEMENTED: exploratory-only; the analytical solutions exist in models.pinn (bsm, vasicek_bond, fourier_call) and would be the baselines"))

_add(Policy(
    "graph.forecast", "Graph forecasting (models.graph_forecast)", ("graph_attention_forecaster",), "cross-sectional return forecasting with a graph", ("fwd_ret",), "same panel, same graph window, same partition",
    ("var", "non_graph_ridge"), (), ("rank IC",), "ic", {**_DM}, None, _EVID, _FAIL, "promotion-ineligible until a runner exists", "none", "not_implemented", (),
    ("library only (no caller in src or scripts): tier 1",), promotable_sources=(), notes="POLICY DEFINED, BENCHMARK RUNNER NOT IMPLEMENTED (no VAR baseline implemented here): exploratory-only"))

_add(Policy(
    "rl.deep", "Deep reinforcement learning (rl.deep: DQN, DDPG, TD3, SAC, PPO)", ("DQN", "DDPG", "TD3", "SAC", "PPO"), "sequential decision / control", ("environments",), "same environment, same seeds, same episode budget",
    ("heuristic_policy", "conventional_control", "simpler_rl"), (), ("mean episode return", "tail return", "seed variance"), "mean_return", {**_DM}, None, _EVID, _FAIL, "promotion-ineligible until a runner exists", "none", "not_implemented", (),
    ("library only (tests and scripts): tier 1",), promotable_sources=(), lower_is_better=False, notes="POLICY DEFINED, BENCHMARK RUNNER NOT IMPLEMENTED: exploratory-only"))


# ------------------------------------------------------------------------------------------------------------------ identity and evidence
def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def identity_hash(spec: dict) -> str:
    return hashlib.sha256(canonical(spec).encode()).hexdigest()[:16]


def array_hash(*arrays) -> str:
    """A 16-hex fingerprint of numeric arrays (float64 bytes and shapes): the data identity runners bind a record to."""
    import numpy as np

    h = hashlib.sha256()
    for a in arrays:
        x = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
        h.update(str(x.shape).encode())
        h.update(x.tobytes())
    return h.hexdigest()[:16]


def get(policy_id: str) -> Policy:
    if policy_id not in POLICIES:
        raise ValueError(f"unknown benchmark policy {policy_id!r}; the registry has {sorted(POLICIES)}")
    return POLICIES[policy_id]


def policy_for(kind: str) -> str | None:
    """The policy covering an architecture name (a model kind, a generator, a class name), or None."""
    k = str(kind)
    for p in POLICIES.values():
        if k in p.architectures:
            return p.id
    return None


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


MIN_EVAL = 30   # observations in the common evaluation set below which evidence is refused as underpowered (the corrected test below is not reliable under 30 paired losses)


@checked_counts(non_negative=('lag',), whole=('lag',))
def paired_loss_test(loss_candidate: Any, loss_baseline: Any, lag: int = 0) -> dict:
    """Paired one-sided test that the candidate's expected loss is LOWER than the baseline's on the same observations. ``mean_diff`` is candidate minus baseline (negative = the candidate is better); ``p_one_sided`` is
    the p-value of 'the candidate is better'.

    Statistic: Diebold-Mariano with the small-sample correction of Harvey, Leybourne and Newbold (1997): ``t_HLN = t_DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)`` with forecast horizon ``h = lag + 1``, referred to Student's t with
    ``n - 1`` degrees of freedom (a normal reference over-rejects in finite samples). Long-run variance: ``lag`` is the overlap order q of the loss differential (``ceil(horizon / stride) - 1``; 0 for independent
    observations; an h-step-ahead forecast has an MA(h - 1) loss differential, so ``lag >= h - 1`` is required). With ``lag > 0`` the rectangular (Hansen-Hodrick) estimator
    ``gamma_0 + 2 sum_{k<=lag} gamma_k`` is used, which is unbiased for an MA(lag) process, where Bartlett weights under-estimate it (size 8 to 10% at a nominal 5% in a Monte Carlo of this repository); if that estimate is not positive the Bartlett estimate at the same lag is
    used. With ``lag = 0`` the variance is the sample variance. Monte Carlo size and power are in KNOWN_LIMITATIONS.md (``tests/test_benchmark_policy.py`` reproduces them)."""
    from scipy import stats

    a, b = np.asarray(loss_candidate, dtype=float).ravel(), np.asarray(loss_baseline, dtype=float).ravel()
    if len(a) != len(b):
        raise ValueError("the two loss series must have the same length")
    d = a - b
    d = d[np.isfinite(d)]
    n, q = len(d), max(0, int(lag))
    if n < 10 or n <= q + 1:
        raise ValueError(f"the paired test needs at least 10 finite paired losses and more than lag + 1 = {q + 1} (got {n})")
    m = float(d.mean())
    e = d - m
    gamma = [float(e[k:] @ e[:n - k]) / n for k in range(q + 1)]
    v = gamma[0] + 2.0 * sum(gamma[1:])
    if q and v <= 0:
        v = gamma[0] + 2.0 * sum((1.0 - k / (q + 1.0)) * gamma[k] for k in range(1, q + 1))
    if not v > 0:
        return {"mean_diff": m, "p_one_sided": float("nan"), "statistic": float("nan"), "n": int(n), "lag": q, "correction": "HLN"}
    hh = q + 1
    t = m / math.sqrt(v / n) * math.sqrt(max((n + 1 - 2 * hh + hh * (hh - 1) / n) / n, 1e-12))
    return {"mean_diff": m, "p_one_sided": float(stats.t.cdf(t, n - 1)), "statistic": float(t), "n": int(n), "lag": q, "correction": "HLN"}


def build_evidence(policy_id: str, spec: dict, baselines: dict, candidate: dict | None, paired: dict, partition: dict, tuning: dict, source: str, notes: Any=()) -> dict:
    """Assemble an evidence record (not yet stored). ``baselines`` / ``candidate``: ``{name: {metric: value}}`` / ``{"name": ..., metric: value}``; ``paired``: ``{baseline: paired_loss_test(...)}``."""
    get(policy_id)
    return {"policy": policy_id, "version": VERSION, "identity": {"spec": spec, "hash": identity_hash(spec)}, "baselines": baselines, "candidate": candidate, "paired": paired, "partition": partition,
            "tuning_budget": tuning, "source": source, "notes": list(notes)}


def validate_evidence(ev: dict) -> list:
    """The problems that make an evidence record unusable, ``[]`` when it is complete and consistent with its policy. Never trusts a stored verdict."""
    out: list = []
    if not isinstance(ev, dict):
        return ["the record is not an object"]
    try:
        p = get(str(ev.get("policy")))
    except ValueError as exc:
        return [str(exc)]
    if ev.get("version") != VERSION:
        out.append(f"version {ev.get('version')!r} is not {VERSION}")
    ident = ev.get("identity")
    if not isinstance(ident, dict) or not isinstance(ident.get("spec"), dict) or ident.get("hash") != identity_hash(ident["spec"]):
        out.append("identity: the spec does not hash to the recorded identity (tampered or missing)")
    base = ev.get("baselines") if isinstance(ev.get("baselines"), dict) else {}
    for b in p.baselines_required:
        row = base.get(b)
        if not isinstance(row, dict):
            out.append(f"baseline {b!r} is required by policy {p.id} and is missing")
            continue
        if not _finite(row.get(p.primary_metric)):
            out.append(f"baseline {b!r} has no finite primary metric {p.primary_metric!r}")
    cand = ev.get("candidate")
    if not isinstance(cand, dict) or not _finite(cand.get(p.primary_metric)):
        out.append(f"the candidate has no finite primary metric {p.primary_metric!r}")
    part = ev.get("partition") if isinstance(ev.get("partition"), dict) else {}
    n = part.get("n_eval")
    if not isinstance(n, int) or n < MIN_EVAL:
        out.append(f"partition.n_eval (observations of the common evaluation set) is missing or below the documented minimum {MIN_EVAL}: the evidence is underpowered and refused")
    for name, row in list(base.items()) + ([("candidate", cand)] if isinstance(cand, dict) else []):
        if isinstance(row, dict) and row.get("n_eval") != n:
            out.append(f"{name} was evaluated on {row.get('n_eval')} observations but the common evaluation set has {n}: not an equivalent comparison")
    if not isinstance(ev.get("tuning_budget"), dict) or not ev["tuning_budget"]:
        out.append("tuning_budget is missing: a comparison needs a controlled, recorded tuning budget for the candidate and the baselines")
    if ev.get("source") not in ("platform", "simulated", "user"):
        out.append("source must be 'platform', 'simulated' or 'user'")
    return out


def evaluate(ev: dict) -> dict:
    """The verdict, recomputed from the numbers of ``ev``: ``passed`` | ``failed`` | ``incomplete``, with the criteria that decided it. No threshold other than the recorded test level."""
    problems = validate_evidence(ev)
    p = POLICIES.get(str(ev.get("policy"))) if isinstance(ev, dict) else None
    if problems or p is None:
        return {"verdict": "incomplete", "problems": problems, "criteria": {}}
    mk = p.primary_metric
    sign = 1.0 if p.lower_is_better else -1.0
    best = min(p.baselines_required, key=lambda b: sign * float(ev["baselines"][b][mk]))
    cand = float(ev["candidate"][mk])
    bv = float(ev["baselines"][best][mk])
    pr = (ev.get("paired") or {}).get(best) or {}
    alpha = float(p.statistical.get("alpha", 0.05))
    better = sign * cand < sign * bv
    pval = pr.get("p_one_sided")
    stat_ok = bool(better and _finite(pval) and float(pval) < alpha)
    criteria = {"statistical": {"metric": mk, "best_baseline": best, "baseline_value": bv, "candidate_value": cand, "candidate_better": bool(better), "p_one_sided": pval, "alpha": alpha, "passed": stat_ok}}
    econ_ok = True
    if p.economic:
        rows = []
        for m, direction in p.economic.get("metrics", []):
            vals = [float(ev["baselines"][b][m]) for b in p.baselines_required if _finite(ev["baselines"][b].get(m))]
            if not vals:
                rows.append({"metric": m, "best_baseline": None, "candidate": None, "passed": False})
                econ_ok = False
                continue
            bb = min(vals) if direction == "lower" else max(vals)
            cv = float(ev["candidate"].get(m, float("nan")))
            ok = _finite(cv) and (cv <= bb if direction == "lower" else cv >= bb)
            rows.append({"metric": m, "direction": direction, "best_baseline": bb, "candidate": cv, "passed": bool(ok)})
            econ_ok = econ_ok and bool(ok)
        criteria["economic"] = {"rule": p.economic["rule"], "checks": rows, "passed": econ_ok}
    verdict = "passed" if (stat_ok and econ_ok) else "failed"
    return {"verdict": verdict, "problems": [], "criteria": criteria}


# ------------------------------------------------------------------------------------------------------------------ the store (append-only JSON lines)
def _path(root, name: str = FILE) -> Path:
    return Path(root) / "benchmarks" / name


def _append(root, name: str, row: dict) -> None:
    p = _path(root, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(row, default=str) + "\n").encode())


def read(root: Any, name: str = FILE) -> list:
    p = _path(root, name)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict):
            rows.append(r)
    return rows


def record(root: Any, ev: dict) -> dict:
    """Validate, evaluate and append an evidence record. An INCOMPLETE record is refused (``ValueError`` naming the problems): a half-evidence benchmark is never stored as if it counted. A complete record is stored with
    the verdict recomputed from its numbers, whatever the verdict (a failed benchmark is preserved)."""
    res = evaluate(ev)
    if res["verdict"] == "incomplete":
        raise ValueError("benchmark evidence is incomplete: " + "; ".join(res["problems"]))
    rec = {**ev, "at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "verdict": res["verdict"], "criteria": res["criteria"]}
    _append(root, FILE, rec)
    return rec


def find_record(root: Any, policy_id: str, ident: str) -> dict | None:
    """The latest stored record of ``policy_id`` bound to identity hash ``ident`` whose stored verdict still equals the verdict recomputed from its numbers (a hand-edited verdict is ignored)."""
    best = None
    for r in read(root):
        if r.get("policy") == policy_id and (r.get("identity") or {}).get("hash") == ident and evaluate(r)["verdict"] == r.get("verdict") and r.get("verdict") in ("passed", "failed"):
            best = r
    return best


def log_event(root: Any, policy_id: str, tier: str, outcome: str, route: str, reason: str | None = None) -> None:
    _append(root, EVENTS, {"at": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "policy": policy_id, "tier": tier, "outcome": outcome, "route": route, **({"reason": reason} if reason else {})})


# ------------------------------------------------------------------------------------------------------------------ modes, status, promotion
def operator_floor() -> bool:
    """True when the operator SET ``QUANT_BENCHMARK_GATE=enforce`` OR set it to any INVALID value (typo 'ENFORCE', padded, 'off', garbage, empty): an unrecognised setting fails CLOSED (the ML path's ``gate.env_mode`` refuses it
    too), so the exploratory (unvalidated) mode is not available on any route. Only an unset variable or the exact value ``flag`` leaves it available."""
    raw = os.environ.get("QUANT_BENCHMARK_GATE")
    return raw is not None and raw != "flag"


def operator_floor_invalid() -> str | None:
    """The raw QUANT_BENCHMARK_GATE value when it is set but is neither 'enforce' nor 'flag' (then treated as the enforce floor), else None."""
    raw = os.environ.get("QUANT_BENCHMARK_GATE")
    return raw if raw is not None and raw not in ("enforce", "flag") else None


def research_mode(body: Any) -> str:
    """The research mode of a request: ``formal`` (default) or ``exploratory`` (explicit opt-in, refused under the operator floor). Raises ``ValueError``."""
    m = (body or {}).get("research_mode", "formal") if isinstance(body, dict) else "formal"
    if not isinstance(m, str) or m not in RESEARCH_MODES:
        raise ValueError(f"research_mode must be one of {list(RESEARCH_MODES)}")
    if m == "exploratory" and operator_floor_invalid() is not None:
        raise ValueError(f"QUANT_BENCHMARK_GATE={operator_floor_invalid()!r} is not a valid value (must be 'flag' or 'enforce'): failing closed as QUANT_BENCHMARK_GATE=enforce, the exploratory (unvalidated) research mode is not available")
    if m == "exploratory" and operator_floor():
        raise ValueError("the operator requires benchmarks before complex neural architectures (QUANT_BENCHMARK_GATE=enforce): the exploratory (unvalidated) research mode is not available")
    return m


def exploratory_status(policy_id: str, reason: str = "") -> dict:
    p = get(policy_id)
    return {"policy": p.id, "tier": "exploratory", "research_mode": "exploratory", "validation_status": UNVALIDATED, "promotion_eligible": False,
            "promotion_blockers": ["unvalidated: trained in the explicit exploratory research mode without a benchmark verdict"], "verdict": None,
            "label": f"UNVALIDATED (exploratory research mode): no benchmark was required or recorded for this {p.title.split(' (')[0]}; the output is not validated and not eligible for promotion or downstream strategy use. {reason}".strip(),
            "runner_status": p.runner_status}


def formal_status(policy_id: str, rec: dict) -> dict:
    p = get(policy_id)
    ok = rec.get("verdict") == "passed"
    blockers = []
    if not ok:
        blockers.append("the candidate did not beat the best required baseline under the policy's acceptance criteria (a preserved negative result)")
    if rec.get("source") not in p.promotable_sources:
        blockers.append(f"the evidence is on {rec.get('source')} data, which cannot make a model promotion-eligible under policy {p.id}")
    return {"policy": p.id, "tier": "formal", "research_mode": "formal", "validation_status": PASSED if ok else FAILED, "promotion_eligible": bool(ok and not blockers), "promotion_blockers": blockers, "verdict": rec.get("verdict"),
            "record_hash": (rec.get("identity") or {}).get("hash"), "criteria": rec.get("criteria"), "baselines": sorted((rec.get("baselines") or {})), "source": rec.get("source"),
            "label": f"benchmark {'PASSED' if ok else 'FAILED'} against the best required baseline ({(rec.get('criteria') or {}).get('statistical', {}).get('best_baseline')}); "
                     f"{'promotion still needs the platform-data evidence and the promotion gates' if ok and blockers else ('eligible for the promotion gates' if ok else 'promotion-ineligible')}",
            "runner_status": p.runner_status}


def promotion_check(status: Any) -> tuple:
    """``(eligible, reason)``. Fail closed: anything but a status with ``validation_status == 'benchmark_passed'``, ``promotion_eligible`` true and no blockers is refused, including a missing or malformed status."""
    if not isinstance(status, dict):
        return False, "no benchmark status is attached to this model: it is not validated"
    if status.get("validation_status") != PASSED:
        return False, f"validation status is {status.get('validation_status')!r}, not {PASSED!r}: " + "; ".join(status.get("promotion_blockers") or ["not validated"])
    if status.get("promotion_eligible") is not True or status.get("promotion_blockers"):
        return False, "; ".join(status.get("promotion_blockers") or ["promotion not eligible"])
    return True, "benchmark passed"


def stamp(result: Any, status: dict) -> Any:
    """Attach the validation status to a response: ``validation_status`` and ``benchmark_policy`` (the full status). Never overwrites a stricter status already present."""
    if isinstance(result, dict):
        prior = result.get("benchmark_policy")
        if isinstance(prior, dict) and prior.get("validation_status") == UNVALIDATED and status.get("validation_status") != UNVALIDATED:
            return result
        return {**result, "validation_status": status["validation_status"], "benchmark_policy": status}
    return result


def gate_inline(root: Any, policy_id: str, body: Any, route: str) -> str:
    """The entry check of a route that trains an architecture covered by an INLINE-evidence policy. Returns the research mode. ``formal`` with a policy whose runner is not implemented is REFUSED (the way forward is named);
    ``exploratory`` is the explicit opt-in. Logs every outcome. Raises ``ValueError``."""
    p = get(policy_id)
    mode = research_mode(body)
    if mode == "formal" and p.runner_status == "not_implemented":
        log_event(root, p.id, "formal", "refused", route, "runner not implemented")
        raise ValueError(f"policy {p.id} is defined but its benchmark runner is NOT implemented, so a formal run cannot be benchmarked: this architecture is exploratory-only. Pass research_mode 'exploratory' for an explicitly UNVALIDATED run")
    log_event(root, p.id, mode, "allowed", route)
    return mode


def finalise_inline(root: Any, ev: dict, route: str) -> dict:
    """Store the evidence of an inline benchmark and return the formal status. Incomplete evidence raises ``ValueError`` (fail closed: the route returns no result as if validated)."""
    try:
        rec = record(root, ev)
    except ValueError as exc:
        log_event(root, str(ev.get("policy")), "formal", "refused", route, str(exc))
        raise
    log_event(root, rec["policy"], "formal", rec["verdict"], route)
    return formal_status(rec["policy"], rec)


# ------------------------------------------------------------------------------------------------------------------ coverage
def coverage() -> list:
    """The coverage table: every policy with its architectures, task family, tiers enforced, runner status, the baselines implemented and the baselines required that are NOT implemented."""
    rows = []
    for p in POLICIES.values():
        missing = [b for b in p.baselines_required if b not in p.baselines_implemented]
        rows.append({"policy": p.id, "title": p.title, "architectures": list(p.architectures), "task_family": p.task_family, "targets": list(p.targets), "runner": p.runner, "runner_status": p.runner_status,
                     "baselines_required": list(p.baselines_required), "baselines_implemented": list(p.baselines_implemented), "baselines_required_not_implemented": missing, "entry_points": list(p.entry_points),
                     "tiers": {"library": "available, no certificate", "exploratory": "explicit research_mode 'exploratory' only (output unvalidated)",
                               "formal": ("benchmark required (default)" if p.runner_status != "not_implemented" else "not available: runner not implemented (exploratory-only)"),
                               "promotion": ("verdict 'passed' on promotable evidence" if p.runner_status != "not_implemented" else "refused: no runner")},
                     "promotable_sources": list(p.promotable_sources), "promotion": p.promotion, "notes": p.notes})
    return rows


# ------------------------------------------------------------------------------------------------------------------ target families and the public report
TARGET_FAMILIES = {
    "excess_ret": {"definition": "forward return minus the date's cross-sectional mean (the ladder's own label; ml.targets excess_ret with the equal-weight benchmark)", "metrics": ["rank IC", "ICIR", "oos R^2"], "unit": "decimal return, demeaned", "point_in_time": "prices only",
                   "executable_as_return": "after a validated mapping only: a relative return is dollar-neutral (contracts._return_forecast)"},
    "rank": {"definition": "cross-sectional percentile rank of the forward return, centred on each date (ml.targets rank)", "metrics": ["Spearman IC", "rank ICIR", "top-minus-bottom quantile spread of realised returns", "ranking stability"], "unit": "rank in (0, 1]: NOT a return",
             "point_in_time": "prices only; the rank uses the date's own cross-section", "executable_as_return": "never: contracts refuse a rank in every return rule and in the allocation path; calibrated_sizing is the explicit validated mapping"},
    "riskadj": {"definition": "forward return over the trailing 63-day volatility scaled to the horizon, volatility known at the decision date (ml.targets riskadj)", "metrics": ["Spearman and Pearson association", "vol-adjusted spread and information ratio", "risk consistency (correlation of the score with trailing volatility; IC against the raw return)"],
                "unit": "return per unit of volatility: NOT a return", "point_in_time": "trailing volatility ends at the decision date: no future volatility in predictors or normalisation (tested by perturbing later prices)", "executable_as_return": "never: refused by contracts and the allocation path"},
    "resid_ret": {"definition": "forward return minus beta times the benchmark's, beta from the trailing 252 daily returns ending at the decision date (ml.targets resid_ret); ONE factor", "metrics": ["residual IC", "factor neutrality (score-beta correlation, long-short portfolio beta)", "residual spread and its information ratio"],
                  "unit": "decimal return relative to beta times the benchmark", "point_in_time": "loading from trailing prices only; size, value and momentum factors are NOT used (no point-in-time factor data on the platform)",
                  "executable_as_return": "only dollar-neutral (signal.net = 0) in the cost-aware optimiser; refused by the allocation path"},
    "sector_ret": {"definition": "forward return minus the mean of the asset's group on the date (ml.targets sector_ret)", "metrics": ["within-group ranking IC", "sector-relative IC", "sector-neutral spread and its information ratio", "sector tilt of the scores"],
                   "unit": "decimal return relative to the group", "point_in_time": "NOT point in time: the platform's group map is static (asset classes of the bundle); a ladder carries classification_pit false and a sector-relative network is promotion-ineligible",
                   "executable_as_return": "only dollar-neutral; refused by the allocation path"},
}

SPEC_DISCREPANCY = {
    "requirement": "MASTER_SPEC S14.0.27 / section 14: \"require meaningful benchmarks before complex neural architectures\"",
    "owner_decision": "Dec 22, decision 1: exploratory training may remain available in an explicitly unvalidated research mode, provided this is compatible with MASTER_SPEC.md; never silently validated or production-eligible",
    "implementation": "The default everywhere is the mandatory benchmark (ML paths: 'enforce'; every other research route: research_mode 'formal'). The unvalidated mode is an EXPLICIT opt-in (research_mode 'exploratory' on the routes of this registry; benchmark_gate 'flag' / 'off' on the ML path, which already existed). MASTER_SPEC.md S14.0.27 was subsequently amended (A-001, see status).",
    "status": "AMENDED (A-001): approved by the owner (Dec 23 directive), applied to MASTER_SPEC.md S14.0.27 on Dec 24 (commit 27f190a); see docs/spec_amendments.md. The mandatory wording now permits exploratory execution only in an explicitly requested research mode whose outputs are labelled unvalidated; the implementation below is unchanged.",
}


def target_coverage(root: Any=None) -> list:
    rows = []
    ladders = []
    if root is not None:
        from ..mllab import gate

        ladders = [r for r in gate.read_records(root) if gate.is_ladder(r)]
    for k, v in TARGET_FAMILIES.items():
        n = 0
        for r in ladders:
            ds = r.get("dataset") or {}
            lad = ds.get("target_kind") or str(ds.get("target") or "excess_ret_1").rsplit("_", 1)[0]
            n += int(lad == k)
        rows.append({"target": k, **v, "ladder_runner": "mllab.ablate.benchmark_ladder via POST /api/mllab/ablation kind=ladder target=" + k, "operator_floor": "QUANT_BENCHMARK_GATE=enforce: a network on this target is unlocked only by a ladder of the same family on the same data identity",
                     "ladders_recorded": n})
    return rows


def report(root: Any) -> dict:
    """``GET /api/ml/benchmark-policies``: the registry, the four tiers, the coverage table by architecture, the target families, the recorded events and what is still not covered."""
    events = read(root, EVENTS)
    counts: dict = {}
    for e in events:
        k = f"{e.get('policy')}|{e.get('tier')}|{e.get('outcome')}"
        counts[k] = counts.get(k, 0) + 1
    records = read(root)
    return {"version": VERSION, "tiers": list(TIERS), "research_modes": list(RESEARCH_MODES), "default_research_mode": "formal", "operator_floor": operator_floor(),
            "tier_rules": {"library": "low-level mathematical library execution: always available, no certificate, claims nothing", "exploratory": "explicit research_mode 'exploratory': allowed, output labelled validation_status 'unvalidated', never promotion-eligible; removed by QUANT_BENCHMARK_GATE=enforce",
                           "formal": "default: the task-specific benchmark is required (a ladder on the same data, or the policy's baselines run inline on one partition); a failed benchmark is a preserved negative result", "promotion": "needs verdict 'passed' on promotable evidence; fail closed (promotion_check, ml.gates.authorize_stage)"},
            "policies": coverage(), "targets": target_coverage(root), "records": {"n": len(records), "verdicts": {v: sum(1 for r in records if r.get("verdict") == v) for v in ("passed", "failed")}},
            "event_counts": counts, "events": events[-30:],
            "remaining_ungated": [p["policy"] for p in coverage() if p["runner_status"] == "not_implemented"] + ["distribution worlds / audit / ensemble with a neural model: exploratory-only (no formal runner for those variants)", "ml.forward_return.neural promotion: refused for every torch model (no candidate-versus-ladder runner)"],
            "spec_discrepancy": SPEC_DISCREPANCY,
            "limits": "A policy and integrity control, not a security boundary: the record files are editable by anybody with write access to the app root. No universal performance thresholds: acceptance is a paired test against the best required baseline at the recorded level."}
