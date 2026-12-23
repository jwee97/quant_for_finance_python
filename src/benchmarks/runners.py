"""The benchmark runners that are implemented (each reuses the repository's own baselines, harnesses and scoring rules; nothing is stubbed).

A runner trains or evaluates the CANDIDATE and the policy's required baselines on ONE evaluation set (same observations, same horizon, same information set, same refit schedule, a recorded tuning budget) and returns
evidence records for :func:`benchmarks.policy.record`. A runner never decides acceptance: :func:`benchmarks.policy.evaluate` recomputes the verdict from the numbers.

* :func:`distributional_evidence` (policy ``dist.mdn_pnn``): ``distributional.pipeline.walk_forward`` with the baselines constant normal, constant Student t, historical quantiles and the volatility-scaled normal.
* :func:`scenario_evidence` (``scenario.generative``): held-out energy score of bootstrap and Student copula against the learned generators.
* :func:`gnn_evidence` (``network.gnn``): ridge on the node's own features, an MLP without the graph and ridge on own plus neighbour-mean features, against GCN / GAT on the same simulated task and split.
* :func:`hedging_evidence` (``hedging.deep``): no hedge and delta hedge (and the Whalley-Wilmott band, reported) against the deep hedger on the SAME paths.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from typing import Any

import math

import numpy as np

from . import policy as pol


def _num(x):
    return None if x is None or not (isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))) else float(x)


def _cvar(loss, level: float = 0.95) -> float:
    x = np.sort(np.asarray(loss, dtype=float))
    k = max(int(math.ceil((1.0 - level) * len(x))), 1)
    return float(x[-k:].mean())


# ------------------------------------------------------------------------------------------------------------------ distributional
DIST_CANDIDATES = ("mdn", "pnn_normal", "pnn_t")


def distributional_evidence(returns: Any, horizon: int = 5, candidates: Any=("mdn",), min_train: int = 750, refit_every: int = 25, stride: int | None = None, seed: int = 0, source: str = "platform",
                            extra_baselines: Any=(), result: dict | None = None) -> list:
    """One evidence record per neural candidate, from ONE walk-forward run that holds the candidates and every required baseline of ``dist.mdn_pnn`` (``result``: a walk-forward result already computed with all of them, so a
    route does not run it twice). The comparison score is the 19-level CRPS approximation (comparable across parametric, quantile and neural forecasts), the loss series the per-origin values."""
    from ..distributional import pipeline as pl
    from ..distributional import scoring as sc

    p = pol.get("dist.mdn_pnn")
    cands = [c for c in candidates if c in DIST_CANDIDATES]
    if not cands:
        raise ValueError(f"candidates must include one of {list(DIST_CANDIDATES)}")
    base = list(dict.fromkeys(list(p.baselines_required) + [b for b in extra_baselines if b in pl.MODELS]))
    r = np.asarray(returns, dtype=float)
    if result is None:
        result = pl.walk_forward(r, horizon, models=tuple(dict.fromkeys(base + cands)), min_train=min_train, refit_every=refit_every, stride=stride, seed=seed)
    series = result["per_origin_crps_q"]
    table = result["models"]
    lag = max(0, math.ceil(horizon / result["stride"]) - 1)
    out = []
    for c in cands:
        names = base + [c]
        if any(m not in series for m in names):
            missing = [m for m in names if m not in series]
            raise ValueError(f"the walk-forward could not fit {missing}: no benchmark can be recorded")
        n = len(series[c])

        def row(m: Any) -> Any:
            t = table[m]
            return {"n_eval": len(series[m]), "crps": float(np.mean(series[m])), "log_score": _num(t.get("log_score")), "pit_ks_p": _num(t.get("pit_ks_p")), "coverage_90": _num(t.get("coverage_90")),
                    "pinball_05": _num((t.get("pinball") or {}).get("0.05"))}
        baselines = {m: row(m) for m in base}
        paired = {m: pol.paired_loss_test(series[c], series[m], lag) for m in base}
        spec = {"series_hash": pol.array_hash(r), "horizon": int(horizon), "stride": int(result["stride"]), "min_train": int(min_train), "refit_every": int(refit_every), "seed": int(seed), "models": names, "score": "crps_q19", "n_returns": int(len(r))}
        out.append(pol.build_evidence("dist.mdn_pnn", spec, baselines, {"name": c, **row(c)}, paired,
                                      {"n_eval": n, "n_origins": int(result["n_origins"]), "first_origin": int(result["first_origin"]), "last_origin": int(result["last_origin"]), "purge": int(horizon), "embargo": 0,
                                       "split": "walk-forward: each model is fitted only on rows whose label had ended by the origin; refit every refit_every origins"},
                                      {"candidate": "fixed architecture and optimiser settings (pipeline.make_model), no hyperparameter search", "baselines": "fixed (closed-form or maximum likelihood), no search", "equal": True},
                                      source, ["the comparison score is the 19-level CRPS approximation for every model; training labels of overlapping horizons are dependent rows (stated, not corrected)"]))
    return out


# ------------------------------------------------------------------------------------------------------------------ scenarios
SCENARIO_CANDIDATES = ("wgan_gp", "factor_vae", "diffusion")


@checked_counts(positive=('horizon',), whole=('horizon',))
def scenario_evidence(returns: Any, candidates: Any, horizon: int = 21, n: int = 200, seed: int = 0, train_fraction: float = 0.7, source: str = "platform") -> list:
    """One evidence record per learned generator: every generator is fitted on the first ``train_fraction`` of ``returns`` (a DataFrame of daily simple returns) and each makes ``n`` scenarios of ``horizon`` days; the
    energy score of the scenario set against every non-overlapping ``horizon``-day block of the held-out remainder (terminal compounded return per asset) is the primary loss. Stylised-fact diagnostics against the held-out
    days are reported (kurtosis ratio, 5% tail ratio, correlation and squared-return autocorrelation errors) but do not decide acceptance."""
    import pandas as pd

    from ..distributional import scoring as sc
    from ..scenarios import generators as gen
    from ..scenarios import quality
    from ..scenarios import report as rep

    p = pol.get("scenario.generative")
    cands = [c for c in candidates if c in SCENARIO_CANDIDATES]
    if not cands:
        raise ValueError(f"candidates must include one of {list(SCENARIO_CANDIDATES)}")
    R = pd.DataFrame(returns).dropna()
    cut = int(train_fraction * len(R))
    train, test = R.iloc[:cut], R.iloc[cut:]
    k = len(test) // horizon
    if k < pol.MIN_EVAL:
        raise ValueError(f"the held-out part has {len(test)} days, which gives {k} non-overlapping {horizon}-day windows; at least {pol.MIN_EVAL} are needed (the documented minimum for the paired test) to compare generators: use a longer history or a shorter horizon")
    T = test.to_numpy(dtype=float)[:k * horizon].reshape(k, horizon, -1)
    y = np.prod(1.0 + T, axis=1) - 1.0                                                                    # terminal compounded return of each held-out window, per asset
    w = 1.0 / np.maximum(train.std(ddof=1).to_numpy() * math.sqrt(horizon), 1e-12)                       # the assets' scales differ: the energy score is computed on volatility-scaled coordinates (the training window's)
    names = list(dict.fromkeys(list(p.baselines_required) + cands))
    losses, stats_ = {}, {}
    for name in names:
        S = gen.generate(name, train, n, horizon, seed, **rep.PRESETS.get(name, {}))
        if not np.all(np.isfinite(S)):
            raise ValueError(f"generator {name} produced values that are not finite")
        term = np.prod(1.0 + S, axis=1) - 1.0                                                              # (n, assets)
        losses[name] = np.array([float(sc.energy_score(term[None], yy[None], weights=w)[0]) for yy in y])
        q = quality.quality_report(test, S)
        stats_[name] = {k2: float(v) for k2, v in q.items()}
    out = []
    for c in cands:
        def row(m: Any) -> Any:
            return {"n_eval": int(len(losses[m])), "energy_score": float(losses[m].mean()), **{f"diag_{a}": b for a, b in stats_[m].items()}}
        paired = {m: pol.paired_loss_test(losses[c], losses[m], 0) for m in p.baselines_required}
        spec = {"series_hash": pol.array_hash(R.to_numpy()), "assets": [str(a) for a in R.columns], "horizon": int(horizon), "n_scenarios": int(n), "train_fraction": float(train_fraction), "seed": int(seed), "models": names, "n_days": int(len(R))}
        out.append(pol.build_evidence("scenario.generative", spec, {m: row(m) for m in p.baselines_required}, {"name": c, **row(c)}, paired,
                                      {"n_eval": int(k), "train_days": int(cut), "heldout_days": int(len(test)), "purge": int(horizon), "embargo": 0, "split": "train on the first part; score on non-overlapping horizon-day blocks of the rest"},
                                      {"candidate": f"scenarios.report.PRESETS[{c!r}]", "baselines": "bootstrap: stationary block 20; copula: Student with empirical margins (scenarios.generators defaults)", "equal": True}, source,
                                      ["unconditional generators: one scenario set is scored against every held-out window", "diagnostics are against the held-out days and are descriptive, not tested"]))
    return out


# ------------------------------------------------------------------------------------------------------------------ GNN
def _ridge_fit_predict(Xtr, ytr, Xte, alpha: float = 1.0):
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
    b = np.linalg.solve(A, Xtr.T @ ytr)
    return Xte @ b


def gnn_evidence(task: dict, kinds: Any=("gcn",), epochs: int = 80, hidden: int = 16, seed: int = 0, graphs: dict | None = None, train_fraction: float = 0.7) -> list:
    """One evidence record per graph model of ``kinds`` (names of ``network.gnn.NodeGNN`` kinds, or ``'gcn_wrong_graph'`` with ``graphs={'gcn_wrong_graph': A_wrong}``), on a task of ``gnn.simulate_gnn_task``. Every model
    is trained on the first ``train_fraction`` of the dates and tested on the rest; the baselines use the SAME graph as the candidate for their network features. The evidence source is ``simulated``."""
    from ..network import gnn

    p = pol.get("network.gnn")
    X, y, A = task["X"], task["y"], task["A"]
    T, N, F = X.shape
    cut = int(train_fraction * T)

    def losses_of(pred: Any) -> Any:
        return ((y[cut:] - pred) ** 2).mean(axis=1)                                                        # one loss per DATE: the nodes of one date share the graph and the noise, so they are not independent observations (design effect up to 2.3 measured)

    def metrics(loss: Any, pred: Any) -> Any:
        yt = y[cut:]
        return {"n_eval": int(len(loss)), "mse": float(loss.mean()), "test_r2": float(1 - np.sum((yt - pred) ** 2) / np.sum((yt - yt.mean()) ** 2))}

    mlp = gnn.NodeGNN("mlp", F, hidden, 2)
    gnn.fit_node_regressor(mlp, X[:cut], A, y[:cut], epochs, 0.01, 1e-4, seed)
    p_mlp = gnn.predict(mlp, X[cut:], A)
    out = []
    for kind in kinds:
        graph = (graphs or {}).get(kind, A)
        base_kind = "gcn" if kind == "gcn_wrong_graph" else kind
        net = gnn.NodeGNN(base_kind, F, hidden, 2)
        gnn.fit_node_regressor(net, X[:cut], graph, y[:cut], epochs, 0.01, 1e-4, seed)
        pc = gnn.predict(net, X[cut:], graph)
        deg = np.maximum(graph.sum(1, keepdims=True), 1.0)
        nb = np.einsum("ij,tjf->tif", graph / deg, X)                                                       # mean of the neighbours' features, the simpler network feature
        own = np.concatenate([X, np.ones((T, N, 1))], axis=2)
        both = np.concatenate([X, nb, np.ones((T, N, 1))], axis=2)
        pr_own = _ridge_fit_predict(own[:cut].reshape(-1, own.shape[2]), y[:cut].ravel(), own[cut:].reshape(-1, own.shape[2])).reshape(T - cut, N)
        pr_nb = _ridge_fit_predict(both[:cut].reshape(-1, both.shape[2]), y[:cut].ravel(), both[cut:].reshape(-1, both.shape[2])).reshape(T - cut, N)
        preds = {"ridge_own": pr_own, "mlp_no_graph": p_mlp, "ridge_neighbour_mean": pr_nb}
        ls = {m: losses_of(v) for m, v in preds.items()}
        lc = losses_of(pc)
        paired = {m: pol.paired_loss_test(lc, ls[m], 0) for m in p.baselines_required}
        spec = {"series_hash": pol.array_hash(X, y, A, graph), "task": task.get("label"), "model": kind, "epochs": int(epochs), "hidden": int(hidden), "seed": int(seed), "train_fraction": float(train_fraction), "n_dates": int(T), "n_assets": int(N)}
        out.append(pol.build_evidence("network.gnn", spec, {m: metrics(ls[m], preds[m]) for m in p.baselines_required}, {"name": kind, **metrics(lc, pc)}, paired,
                                      {"n_eval": int(len(lc)), "train_dates": int(cut), "test_dates": int(T - cut), "purge": 0, "embargo": 0, "split": "chronological: first part trains, the rest tests (the simulated dates are independent)"},
                                      {"candidate": f"{epochs} epochs, hidden {hidden}, lr 0.01, weight decay 1e-4", "baselines": f"mlp_no_graph: the same {epochs} epochs, hidden {hidden}, lr and decay; ridge: closed form (penalty 1.0)", "equal": True}, "simulated",
                                      ["SIMULATED task with a known mechanism: no claim about markets", "the neighbour-feature baseline is given the same graph as the candidate"]))
    return out


# ------------------------------------------------------------------------------------------------------------------ hedging
@checked_counts(positive=('steps', 'n_paths'), whole=('steps', 'n_paths'))
def hedging_evidence(S: float, K: float, T: float, r: float, q: float, sigma: float, cost: float, steps: int, call: bool, risk_aversion: float, premium: float, policy: Any, paths: Any=None, n_paths: int = 6000, seed: int = 0,
                     iterations: int | None = None) -> dict:
    """Evidence for the deep hedger ``policy`` (a trained ``deep_hedging.HedgePolicy``) against the no-hedge and delta-hedge baselines (the Whalley-Wilmott band is evaluated and reported, not required) on the SAME
    ``n_paths`` GBM paths (``costs.gbm_hedging_paths`` with ``default_rng(seed + 1)``, the paths ``costs.simulate_hedging`` uses for the same seed). ``risk_aversion`` is the per-dollar coefficient of the exponential utility
    the network was trained on. Source ``simulated``: it can never make a model promotion-eligible."""
    from ..derivatives import costs, deep_hedging

    p = pol.get("hedging.deep")
    if paths is None:
        paths = costs.gbm_hedging_paths(S, r - q, sigma, T, steps, n_paths, np.random.default_rng(seed + 1))
    n_paths = int(np.asarray(paths).shape[0])
    pnl = {}
    for rule in ("none", "delta", "band"):
        res = costs.simulate_hedging(S, K, T, r, q, sigma, cost, steps, n_paths, rule, call, risk_aversion, seed=seed + 1)
        pnl[rule] = np.asarray(res["pnl"], dtype=float)
    ev = deep_hedging.evaluate(policy, np.asarray(paths), K, T, r, q, sigma, cost, call, premium)
    pnl["deep"] = np.asarray(ev["pnl"], dtype=float)
    a = float(risk_aversion)
    util = {m: np.exp(np.clip(-a * v, -700.0, 700.0)) for m, v in pnl.items()}                              # per-path exponential-utility loss: its mean is a monotone function of the certainty equivalent

    def row(m: Any) -> Any:
        v = pnl[m]
        return {"n_eval": int(len(v)), "mean_pnl": float(v.mean()), "std_pnl": float(v.std(ddof=1)), "cvar95_loss": _cvar(-v), "neg_certainty_equivalent": -float(deep_hedging.certainty_equivalent(v, a)),
                "certainty_equivalent": float(deep_hedging.certainty_equivalent(v, a))}
    paired = {m: pol.paired_loss_test(util["deep"], util[m], 0) for m in ("none", "delta", "band")}
    spec = {"S": S, "K": K, "T": T, "r": r, "q": q, "sigma": sigma, "cost": cost, "steps": int(steps), "call": bool(call), "risk_aversion": a, "premium": float(premium), "n_paths": n_paths, "seed": int(seed), "paths_hash": pol.array_hash(paths)}
    return pol.build_evidence("hedging.deep", spec, {m: row(m) for m in ("none", "delta", "band")}, {"name": "deep", **row("deep")}, paired,
                              {"n_eval": n_paths, "split": "the same simulated paths for every strategy (fresh paths, not the training paths)", "purge": 0, "embargo": 0},
                              {"candidate": f"iterations {iterations}" if iterations is not None else "as trained by the route", "baselines": "delta: Black-Scholes delta; none: no hedge; band: Whalley-Wilmott at the same risk aversion (no tuning)", "equal": True}, "simulated",
                              ["constant-volatility GBM, proportional costs: no claim that the network hedges real markets", "dynamic programming is not tractable here and was not run"])
