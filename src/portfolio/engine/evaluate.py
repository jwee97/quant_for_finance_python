"""Out-of-sample evaluation, feasibility audit and numerical-stability checks of the allocators (MASTER_SPEC section 18: validate feasibility, constraint satisfaction, solver status, numerical stability and
out-of-sample economic performance).

**Walk-forward.**  At each decision date ``i`` (every ``step`` rows once ``window`` rows exist) every method sees ONLY ``returns[i - window : i]`` (the information of the close of day ``i - 1``), forms
its target book, trades from the book actually held (drifted by the realised returns) paying ``cost_bps`` basis points per unit of one-way turnover, and holds until the next decision. The held book's
daily return is the buy-and-hold return of the weights (cash earns zero). A test rewrites every return from ``i`` on and checks that the target at ``i`` does not move.

**Honest comparison.**  Each method is compared with the 1/N benchmark by the paired daily net-return difference: the mean difference with a HAC (Newey-West) interval, and the Sharpe-ratio difference
with a stationary-bootstrap interval; the p-values of the family of comparisons are adjusted by Holm's step-down procedure (:func:`src.ml.comparison.holm`), because comparing ``M`` allocators with
the benchmark and reporting the best one is a search. ``outperforms`` is true only when the adjusted p-value is below 0.05 AND the point difference is positive. Optimised portfolios rarely beat 1/N out
of sample on a small universe with an estimated mean (the estimation error the optimiser maximises is the reason); the harness reports what it measures, including that.

**Audit.**  Per method: the share of decisions that failed (infeasible, not certified, error), the largest constraint violation of any returned book, and for solver-based methods the share of KKT-certified
solves. :func:`numerical_stability` perturbs the inputs by a relative ``1e-8`` and reports the induced weight change (a Lipschitz-type ratio) and the scale-invariance residual (multiplying ``mu`` and
``Sigma`` by the same constant must not change the weights), and :func:`condition_report` gives the covariance's condition number and smallest eigenvalue.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT

import time
from dataclasses import replace

import numpy as np
import pandas as pd

from ...ml.comparison import holm
from ...validation.robustness import stationary_bootstrap_indices
from ..cov_compare import _hac_diff
from .core import EngineConstraints, check_weights
from .methods import Inputs, estimate_inputs, run

ANN = 252.0


@checked_counts(non_negative=('window',), positive=('step',), whole=('window', 'step'))
@checked_counts(finite=('n',), maximum={'n': MAX_COUNT})
def decision_dates(n: int, window: int, step: int, max_dates: int | None = None) -> list[int]:
    pos = list(range(window, n - step + 1, step))
    return pos[-max_dates:] if max_dates else pos


@checked_counts(non_negative=('window',), whole=('window',))
def target_at(returns: pd.DataFrame, i: int, method: str, params: dict, cons: EngineConstraints, *, window: int, horizon: int, cov_method: str, mu_method: str, w0: pd.Series | None = None,
              mu_given=None) -> dict:
    """The target book of ``method`` at row ``i`` from ``returns.iloc[i - window:i]`` only."""
    win = returns.iloc[i - window:i]
    inp = estimate_inputs(win, horizon, cov_method, mu_method, mu_given=mu_given, w0=w0)
    return run(method, inp, cons, **params)


@checked_counts(non_negative=('window', 'n_boot'), positive=('step',), whole=('window', 'step', 'n_boot'))
def walk_forward(returns: pd.DataFrame, specs: dict, cons: EngineConstraints, *, window: int = 504, step: int = 21, cov_method: str = "lw_constant_correlation", mu_method: str = "zero", cost_bps: float = 5.0,
                 max_dates: int | None = None, benchmark: str = "equal_weight", seed: int = 0, n_boot: int = 400, level: float = 0.95, label: str = "") -> dict:
    """Walk-forward comparison of ``specs`` (``{name: (method_id, params)}``; the benchmark must be among them). ``returns`` are simple daily returns, complete rows."""
    R = returns.dropna(how="any")
    if benchmark not in specs:
        raise ValueError("the benchmark must be one of the compared methods")
    pos = decision_dates(len(R), window, step, max_dates)
    if len(pos) < 3:
        raise ValueError(f"{len(R)} rows with a window of {window} and a step of {step} give {len(pos)} decision dates; at least 3 are needed")
    names = list(specs)
    assets = list(R.columns)
    n = len(assets)
    held = {k: pd.Series(0.0, index=assets) for k in names}
    equities = {k: 1.0 for k in names}
    daily = {k: [] for k in names}
    books = {k: [] for k in names}
    audit = {k: {"decisions": 0, "failed": 0, "uncertified": 0, "max_violation": 0.0, "infeasible_constraints": 0, "turnover": [], "cost": []} for k in names}
    t0 = time.perf_counter()
    first = pos[0]
    for p_idx, i in enumerate(pos):
        for k in names:
            m, params = specs[k]
            a = audit[k]
            a["decisions"] += 1
            try:
                res = target_at(R, i, m, params, cons, window=window, horizon=step, cov_method=cov_method, mu_method=mu_method, w0=held[k])
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                res = {"status": "failed", "weights": None, "reason": str(error)}
            w = res.get("weights")
            if res["status"] != "optimal" or w is None:
                a["failed"] += 1
                if res["status"] == "infeasible":
                    a["infeasible_constraints"] += 1
                w = held[k]                                                              # a failed decision holds the book (labelled, counted)
            else:
                if "kkt" in res and res["kkt"] and not res["kkt"].get("ok", True):
                    a["uncertified"] += 1
                a["max_violation"] = max(a["max_violation"], float(res.get("constraint_check", {}).get("max", 0.0)))
            w = w.reindex(assets).fillna(0.0)
            d = w - held[k]
            turnover = float(d.abs().sum())
            a["turnover"].append(turnover)
            a["cost"].append(turnover * cost_bps * 1e-4)
            books[k].append(w)
            end = min(i + step, len(R))
            X = R.iloc[i:end].to_numpy(dtype=float)
            equity = equities[k]
            equity *= 1.0 - turnover * cost_bps * 1e-4                                    # the cost of the trade comes out of equity at the decision
            dollars = w.to_numpy() * equity                                                     # dollar positions; the rest of the equity is cash earning zero
            out = np.empty(len(X))
            for t in range(len(X)):
                start = equity
                pnl = float(dollars @ X[t])
                dollars = dollars * (1.0 + X[t])
                equity = equity + pnl
                out[t] = (equity / start - 1.0)
            out[0] = (1.0 - turnover * cost_bps * 1e-4) * (1.0 + out[0]) - 1.0              # the first day carries the trading cost
            daily[k].append(pd.Series(out, index=R.index[i:end]))
            equities[k] = equity
            held[k] = pd.Series(dollars / equity, index=assets)                                 # weights of the book after the drift, relative to equity
    seconds = time.perf_counter() - t0
    net = pd.DataFrame({k: pd.concat(daily[k]) for k in names})

    def stats(x: pd.Series) -> dict:
        sd = float(x.std(ddof=1))
        eq = (1.0 + x).cumprod()
        return {"ann_return": float(x.mean() * ANN), "ann_vol": sd * np.sqrt(ANN), "sharpe": float(x.mean() / sd * np.sqrt(ANN)) if sd > 0 else float("nan"),
                "max_drawdown": float((1.0 - eq / eq.cummax()).max()), "total_return": float(eq.iloc[-1] - 1.0)}

    table = {}
    for k in names:
        a = audit[k]
        table[k] = {**stats(net[k]), "mean_turnover": float(np.mean(a["turnover"])), "total_cost_bps": float(np.sum(a["cost"]) * 1e4), "failed_decisions": a["failed"], "uncertified_solves": a["uncertified"],
                    "max_constraint_violation": a["max_violation"], "decisions": a["decisions"]}
    rng = np.random.default_rng(seed)
    comps = {}
    base = net[benchmark].to_numpy()
    for k in names:
        if k == benchmark:
            continue
        d = net[k].to_numpy() - base
        hac = _hac_diff(d, level)
        sr = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(ANN) if x.std(ddof=1) > 0 else 0.0   # noqa: E731
        obs = sr(net[k].to_numpy()) - sr(base)
        boots = []
        for _ in range(n_boot):
            ix = stationary_bootstrap_indices(len(d), 21.0, rng)
            boots.append(sr(net[k].to_numpy()[ix]) - sr(base[ix]))
        boots = np.array(boots)
        lo, hi = np.percentile(boots, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
        # two-sided bootstrap p-value of H0: difference = 0, from the bootstrap distribution centred at its mean (add-one correction)
        p_boot = float(((np.abs(boots - boots.mean()) >= abs(obs)).sum() + 1.0) / (n_boot + 1))
        comps[k] = {"mean_diff_daily": hac["mean"], "mean_diff_ci": [hac.get("lower"), hac.get("upper")], "p_hac": hac.get("p_value"), "sharpe_diff": float(obs), "sharpe_diff_ci": [float(lo), float(hi)],
                    "p_bootstrap": min(p_boot, 1.0), "n_days": int(len(d))}
    ks = list(comps)
    adj = holm([comps[k]["p_hac"] if comps[k]["p_hac"] is not None else 1.0 for k in ks])
    adj_b = holm([comps[k]["p_bootstrap"] for k in ks])
    for k, p, pb in zip(ks, adj, adj_b):
        comps[k]["p_hac_holm"] = p
        comps[k]["p_bootstrap_holm"] = pb
        # 'outperforms' is a statement about risk-adjusted performance: the Sharpe difference, tested by the stationary bootstrap, adjusted over the family. The mean-return difference (HAC) is reported next to it:
        # a lower-volatility book can have a much higher Sharpe ratio with no higher mean return.
        comps[k]["outperforms"] = bool(pb < 1.0 - level and comps[k]["sharpe_diff"] > 0)
        comps[k]["underperforms"] = bool(pb < 1.0 - level and comps[k]["sharpe_diff"] < 0)
    return {"table": table, "comparisons": comps, "benchmark": benchmark, "net_returns": net, "books": {k: pd.DataFrame(books[k], index=R.index[pos]) for k in names}, "decision_rows": [int(p) for p in pos],
            "n_decisions": len(pos), "window": window, "step": step, "cost_bps": cost_bps, "seconds": seconds, "cov_method": cov_method, "mu_method": mu_method, "label": label,
            "multiple_testing": f"Holm step-down over {len(ks)} comparisons with the benchmark; 'outperforms' needs an adjusted bootstrap p below {1.0 - level:.2f} for the Sharpe difference"}


def condition_report(cov: pd.DataFrame) -> dict:
    ev = np.linalg.eigvalsh(cov.to_numpy(dtype=float))
    return {"min_eigenvalue": float(ev.min()), "max_eigenvalue": float(ev.max()), "condition_number": float(ev.max() / ev.min()) if ev.min() > 0 else float("inf"), "n_assets": int(len(ev))}


def numerical_stability(inp: Inputs, cons: EngineConstraints, method: str, params: dict | None = None, rel: float = 1e-8, seed: int = 0) -> dict:
    """Weight change under a relative ``rel`` perturbation of ``mu`` and ``Sigma`` (the ratio change / ``rel`` is a local Lipschitz estimate; it is large near a degenerate active set), and the
    scale-invariance residual: the weights for ``(c mu, c Sigma)`` equal the weights for ``(mu, Sigma)`` for the mean-variance family (checked for any method and reported, a deviation is not a defect for
    methods that are not scale free, such as those with absolute cost terms)."""
    params = params or {}
    base = run(method, inp, cons, **params)
    if base["weights"] is None:
        return {"ok": False, "reason": base.get("reason", base["status"])}
    rng = np.random.default_rng(seed)
    n = len(inp.assets)
    E = rng.standard_normal((n, n))
    E = (E + E.T) / 2.0
    cov_p = inp.cov.to_numpy() + rel * np.abs(inp.cov.to_numpy()).max() * E
    mu_p = inp.mu.to_numpy() + rel * np.abs(inp.mu.to_numpy()).max() * rng.standard_normal(n)
    pert = replace(inp, cov=pd.DataFrame(cov_p, index=inp.assets, columns=inp.assets), mu=pd.Series(mu_p, index=inp.assets))
    p = run(method, pert, cons, **params)
    scaled = replace(inp, cov=inp.cov * 7.0, mu=inp.mu * 7.0)
    s = run(method, scaled, cons, **params)
    out = {"condition": condition_report(inp.cov), "perturbation": rel}
    if p["weights"] is not None:
        dw = float(np.abs(p["weights"] - base["weights"]).max())
        out.update(max_weight_change=dw, lipschitz_ratio=dw / rel)
    if s["weights"] is not None:
        out["scale_invariance_residual"] = float(np.abs(s["weights"] - base["weights"]).max())
    out["ok"] = bool(p["weights"] is not None and s["weights"] is not None)
    return out


@checked_counts(non_negative=('window',), whole=('window',))
def feasibility_audit(returns: pd.DataFrame, methods: list, cons_list: list, *, window: int = 252, horizon: int = 21, cov_method: str = "lw_constant_correlation", params: dict | None = None) -> list[dict]:
    """Every method under every constraint set on the latest window: status, KKT certificate, constraint violations of the returned weights, binding constraints. A matrix that shows the engine
    refusing impossible problems (``infeasible`` with the diagnosis) and satisfying possible ones."""
    inp = estimate_inputs(returns.dropna(how="any").iloc[-window:], horizon, cov_method, "zero")
    rows = []
    for ci, cons in enumerate(cons_list):
        for m in methods:
            try:
                r = run(m, inp, cons, **((params or {}).get(m, {})))
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                rows.append({"constraints": ci, "method": m, "status": "error", "reason": str(error)})
                continue
            rows.append({"constraints": ci, "method": m, "status": r["status"], "feasible_book": bool(r.get("constraint_check", {}).get("feasible", False)) if r.get("weights") is not None else None,
                         "max_violation": r.get("constraint_check", {}).get("max") if r.get("weights") is not None else None, "kkt_ok": (r.get("kkt") or {}).get("ok"), "reason": r.get("reason", "")})
    return rows
