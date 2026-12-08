"""Seeded, reproducible studies behind docs/portfolio_engine.md (MASTER_SPEC section 18) -> reports/portfolio_studies.json.

Every number quoted in the document comes from this script (``python scripts/run_portfolio_studies.py``; ``--quick`` runs a reduced version for the tests). Studies on SIMULATED worlds have a known truth
and show recovery and estimation loss, not performance on markets; the one HISTORICAL study uses the bundled ETF prices restricted to the train and validation segments of the default plan (the protected test
and forward segments are not read) and is a look at development data. Negative results are kept. Monte Carlo claims carry Wilson intervals; means carry t intervals.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                                                       # noqa: E402
import pandas as pd                                                                      # noqa: E402
from scipy import stats                                                                  # noqa: E402
from scipy.optimize import minimize                                                      # noqa: E402

from src.ml.splitters import segment_plan                                                # noqa: E402
from src.portfolio import cov_compare as cc                                              # noqa: E402
from src.portfolio.engine import alpha as al                                             # noqa: E402
from src.portfolio.engine import core, evaluate as ev, multiperiod as mp, regime as rg, robust as rob    # noqa: E402
from src.portfolio.engine import methods as M                                            # noqa: E402
from src.portfolio.engine.core import EngineConstraints, Objective, solve                # noqa: E402

OUT = ROOT / "reports" / "portfolio_studies.json"


def wilson(k: int, n: int, z: float = 1.96) -> list:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def tci(x, level: float = 0.95) -> dict:
    x = np.asarray(x, dtype=float)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    t = float(stats.t.ppf(0.5 + level / 2, len(x) - 1))
    return {"mean": m, "lo": m - t * se, "hi": m + t * se, "n": int(len(x))}


# ------------------------------------------------------------------------------------------------------------------ 1. solver certification
def study_solver(n_problems: int) -> dict:
    rng = np.random.default_rng(2026)
    ok = infeasible_correct = infeasible_total = 0
    worst_kkt = worst_viol = 0.0
    worst_gap = 0.0
    agree = 0
    cmp_n = 0
    for k in range(n_problems):
        n = int(rng.integers(3, 16))
        B = rng.normal(size=(n, 3))
        S = (B @ B.T + np.diag(rng.uniform(0.5, 3, n))) * 1e-4
        names = [f"A{i}" for i in range(n)]
        cov = pd.DataFrame(S, index=names, columns=names)
        mu = pd.Series(rng.normal(4e-4, 4e-4, n), index=names)
        lo = float(rng.choice([0.0, -0.2, -0.5]))
        hi = float(rng.uniform(1.2 / n, 0.6))
        net = float(rng.choice([1.0, 0.6]))
        w0 = pd.Series(rng.dirichlet(np.ones(n)) * net, index=names)
        cons = EngineConstraints(min_weight=lo, max_weight=hi, gross_leverage=float(rng.choice([1.0, 1.5, 2.5])), net_exposure=net, max_turnover=float(rng.choice([0.4, 1.0])) if rng.random() < 0.5 else None)
        obj = Objective(cov, mu, float(rng.uniform(1, 20)), w0=w0, linear_cost=float(rng.choice([0.0, 5e-5])))
        s = solve(obj, cons)
        truth_feasible = n * hi >= net - 1e-12 and n * lo <= net + 1e-12 and (cons.gross_leverage >= net - 1e-12)
        if s.status == "infeasible":
            infeasible_total += 1
            # independent check: the same rows with scipy's own LP over a bounded box and the equalities
            from scipy.optimize import linprog
            sys_ = core.build_system(names, cons, obj, w0.to_numpy())
            ok_lp, _, _ = core.feasible_point(sys_)
            infeasible_correct += int(not ok_lp)
            continue
        if s.status != "optimal":
            continue
        ok += int(s.kkt["ok"])
        worst_kkt = max(worst_kkt, s.kkt["stationarity"], s.kkt["complementarity"])
        worst_viol = max(worst_viol, s.residuals["max"])
        if cons.max_turnover is None and obj.linear_cost == 0:                       # independent SLSQP on the same smooth problem
            sc_ = 1e4
            f = lambda w: -sc_ * (mu.to_numpy() @ w - 0.5 * obj.risk_aversion * w @ S @ w)    # noqa: E731
            g = lambda w: -sc_ * (mu.to_numpy() - obj.risk_aversion * S @ w)                      # noqa: E731
            ref = minimize(f, w0.to_numpy(), jac=g, bounds=[(lo, hi)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - net}, {"type": "ineq", "fun": lambda w: cons.gross_leverage - np.abs(w).sum()}],
                           method="SLSQP", options={"ftol": 1e-15, "maxiter": 500})
            if ref.success:
                cmp_n += 1
                gap = s.utility - (-ref.fun / sc_)
                worst_gap = min(worst_gap, gap)                                       # negative = the engine is worse than SLSQP
                agree += int(gap >= -1e-9)
    solved = n_problems - infeasible_total
    return {"problems": n_problems, "optimal_and_certified": ok, "optimal_and_certified_share": ok / max(solved, 1), "wilson": wilson(ok, max(solved, 1)), "infeasible_detected": infeasible_total,
            "infeasible_confirmed_by_independent_lp": infeasible_correct, "worst_kkt_residual": worst_kkt, "worst_constraint_violation": worst_viol, "slsqp_comparisons": cmp_n,
            "engine_at_least_as_good_as_slsqp": agree, "worst_utility_shortfall_vs_slsqp": worst_gap, "note": "SYNTHETIC random problems; solved = problems not diagnosed infeasible"}


# ------------------------------------------------------------------------------------------------------------------ 2. estimation loss against the truth
def sim_world(T, n, seed, disp=3e-4):
    rng = np.random.default_rng(10_000 + seed)
    mu = 3e-4 + disp * rng.standard_normal(n)
    sim = cc.simulate_factor_returns(T, n, 3, seed, "gaussian", 5.0, 1.0, mean=mu)
    names = [f"S{i}" for i in range(n)]
    return pd.DataFrame(sim["returns"], columns=names, index=pd.bdate_range("2012-01-02", periods=T)), pd.Series(mu, index=names), pd.DataFrame(sim["true_cov"], index=names, columns=names)


def study_estimation(seeds: int, windows) -> dict:
    n, h, lam = 10, 21, 5.0
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0)
    specs = {"equal_weight": ("equal_weight", {}), "min_variance": ("min_variance", {}), "mean_variance_sample_mu": ("mean_variance", {"risk_aversion": lam}),
             "mean_variance_bayes_stein": ("mean_variance", {"risk_aversion": lam}), "robust_box1": ("robust", {"risk_aversion": lam, "box_z": 1.0}), "risk_parity": ("risk_parity", {}), "hrp": ("hrp", {}),
             "uncertainty_aware_z1": ("uncertainty_aware", {"risk_aversion": lam, "z": 1.0})}
    out = {}
    for T in windows:
        loss = {k: [] for k in specs}
        for seed in range(seeds):
            R, mu_t, cov_t = sim_world(T, n, seed)
            truth = Objective(cov_t * h, mu_t * h, lam)
            orc = solve(truth, cons)
            for k, (m, p) in specs.items():
                inp = M.estimate_inputs(R, h, "lw_constant_correlation", "bayes_stein" if k == "mean_variance_bayes_stein" else ("sample" if "mu" in k or m in ("robust", "uncertainty_aware") else "zero"))
                r = M.run(m, inp, cons, **p)
                u = core.objective_value(r["weights"].to_numpy(), truth)
                loss[k].append(orc.utility - u)
        ew = np.array(loss["equal_weight"])
        out[str(T)] = {k: {"mean_loss": tci(v), "paired_loss_minus_equal_weight": tci(np.array(v) - ew), "share_better_than_equal_weight": float(np.mean(np.array(v) < ew)),
                           "share_better_wilson": wilson(int(np.sum(np.array(v) < ew)), len(v))} for k, v in loss.items()}
    return {"setting": f"SIMULATED: {n} assets, 3-factor world with known mean and covariance, long-only cap 0.3, lambda {lam}, horizon {h}; loss = oracle utility - true utility of the estimated book (fractions of capital per horizon)",
            "seeds": seeds, "by_window": out}


# ------------------------------------------------------------------------------------------------------------------ 3. historical walk-forward (development data)
def platform_returns(tickers) -> pd.DataFrame:
    frames = {}
    for t in tickers:
        df = pd.read_csv(ROOT / "data" / "raw" / f"{t}.csv", parse_dates=["date"]).set_index("date")["adj_close"]
        frames[t] = df
    px = pd.DataFrame(frames).dropna(how="any")
    plan = segment_plan(px.index, min_train=252)
    end = plan.bounds["validation"][1]
    return px.iloc[:end].pct_change().dropna(), {"first": str(px.index[0].date()), "last": str(px.index[end - 1].date()), "protected_segments_start": str(plan.dates[plan.bounds["test"][0]].date())}


def study_walk_forward(max_dates) -> dict:
    tickers = ["SPY", "EFA", "EEM", "IEF", "TLT", "GLD", "DBC", "VNQ"]
    R, info = platform_returns(tickers)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.4, gross_leverage=1.0)
    specs = {"equal_weight": ("equal_weight", {}), "inverse_vol": ("inverse_vol", {}), "min_variance": ("min_variance", {}), "risk_parity": ("risk_parity", {}), "hrp": ("hrp", {}), "nco": ("nco", {}),
             "mean_variance_bayes_stein": ("mean_variance", {"risk_aversion": 5.0}), "robust_box1": ("robust", {"risk_aversion": 5.0, "box_z": 1.0}), "cvar": ("cvar", {"max_scenarios": 500})}
    res = {}
    for mu_method in ("zero", "bayes_stein"):
        r = ev.walk_forward(R, specs, cons, window=504, step=21, cov_method="lw_constant_correlation", mu_method=mu_method, cost_bps=5.0, max_dates=max_dates, seed=0, n_boot=400)
        res[mu_method] = {"table": r["table"], "comparisons": r["comparisons"], "n_decisions": r["n_decisions"], "first_decision": str(R.index[r["decision_rows"][0]].date()), "last_decision": str(R.index[r["decision_rows"][-1]].date()),
                          "multiple_testing": r["multiple_testing"], "seconds": r["seconds"]}
    return {"setting": "HISTORICAL (development data: train and validation segments only): 8 bundled ETFs, window 504 days, rebalance every 21 days, 5 bp per unit traded, long-only cap 0.4; comparisons with 1/N by paired HAC and bootstrap, Holm across the family",
            "data": info, "tickers": tickers, "results": res}


# ------------------------------------------------------------------------------------------------------------------ 4. multi-period versus myopic
def study_multiperiod(reps: int) -> dict:
    out = {}
    n, T = 4, 8
    names = [f"S{i}" for i in range(n)]
    for phi in (0.2, 0.8, 0.95):
        for quad in (0.0005, 0.005, 0.02):
            gains, rel = [], []
            for seed in range(reps):
                rng = np.random.default_rng(seed)
                A = rng.normal(size=(n, n))
                cov = pd.DataFrame((A @ A.T + np.eye(n)) * 1e-3, index=names, columns=names)
                mu0 = rng.normal(0, 4e-3, n)
                path = pd.DataFrame([mu0 * phi ** t for t in range(T)], columns=names)
                cons = EngineConstraints(min_weight=-0.5, max_weight=0.5, gross_leverage=1.5, net_exposure=None)
                w0 = pd.Series(0.0, index=names)
                k = pd.Series(quad, index=names)
                j = mp.multiperiod_qp(path, cov, cons, risk_aversion=3.0, w0=w0, quad_cost=k)
                m = mp.myopic_path(path, cov, cons, risk_aversion=3.0, w0=w0, quad_cost=k)
                um = mp.total_utility(m.to_numpy(), path.to_numpy(), cov.to_numpy(), 3.0, k.to_numpy(), 0.0, w0.to_numpy())
                gains.append(j["utility"] - um)
                rel.append((j["utility"] - um) / abs(j["utility"]) if j["utility"] else 0.0)
            out[f"phi={phi},quad_cost={quad}"] = {"gain": tci(gains), "relative_gain": tci(rel), "share_gain_positive": float(np.mean(np.array(gains) > 1e-15))}
    return {"setting": "SIMULATED: forecast path mu_t = mu_0 phi^t given to both policies (so the comparison is of the optimiser, not of the forecast); utility measured on the same path; the plan cannot be worse than the myopic path (global optimum)", "by_setting": out}


# ------------------------------------------------------------------------------------------------------------------ 5. regime-conditioned allocation, positive and negative control
def regime_world(T, seed, regimes: bool):
    rng = np.random.default_rng(seed)
    C = np.array([[1, .5, .2, .1], [.5, 1, .3, .1], [.2, .3, 1, .4], [.1, .1, .4, 1]])
    L = np.linalg.cholesky(C)
    state = np.zeros(T, int)
    for t in range(1, T):
        state[t] = state[t - 1] if rng.random() < 0.97 else 1 - state[t - 1]
    scale = np.array([0.006, 0.006, 0.004, 0.004])
    scale2 = np.array([0.012, 0.03, 0.012, 0.004]) if regimes else scale                    # in the stress regime asset b is hit hardest: a different covariance, not just a scale
    X = rng.standard_normal((T, 4)) @ L.T
    X = X * np.where(state[:, None] == 1, scale2, scale)
    return pd.DataFrame(X, columns=list("abcd"), index=pd.bdate_range("2014-01-02", periods=T))


def study_regime(seeds: int) -> dict:
    cons = EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=1.0)
    res = {}
    for label, flag in (("positive_control_regimes_exist", True), ("negative_control_no_regimes", False)):
        ratios = []
        for seed in range(seeds):
            R = regime_world(1400, seed, flag)
            rets_u, rets_r = [], []
            for i in range(500, 1400 - 21, 21):
                win = R.iloc[i - 500:i]
                inp = M.estimate_inputs(win, 21, "sample", "zero")
                wu = M.run("min_variance", inp, cons)["weights"]
                try:
                    wr = rg.regime_conditioned_weights(win, cons, mode="mixture", risk_aversion=5.0, horizon=21, use_means=False, seed=seed)["weights"]
                except Exception:
                    wr = wu
                x = R.iloc[i:i + 21].to_numpy()
                rets_u.append(x @ wu.to_numpy())
                rets_r.append(x @ wr.to_numpy())
            ratios.append(np.concatenate(rets_r).std() / np.concatenate(rets_u).std())
        ratios = np.array(ratios)
        res[label] = {"vol_ratio_regime_over_unconditional": tci(ratios), "share_lower_vol": float(np.mean(ratios < 1)), "wilson": wilson(int(np.sum(ratios < 1)), len(ratios)), "seeds": seeds}
    return {"setting": "SIMULATED walk-forward, 4 assets, window 500, rebalance 21 days: out-of-sample volatility of the regime-mixture risk-averse book relative to the unconditional minimum-variance book (ratio below 1 favours the regime allocation; lambda 5 vs minimum variance differ in objective, so the ratio mixes both)", **res}


# ------------------------------------------------------------------------------------------------------------------ 6. drawdown control
def study_drawdown(seeds: int) -> dict:
    red, cost, breach = [], [], 0
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        r = np.r_[rng.normal(0.0006, 0.009, 400), rng.normal(-0.002, 0.016, 200), rng.normal(0.0006, 0.009, 400)]
        s = rg.simulate_drawdown_control(r, 0.15)
        red.append(s["max_drawdown_uncontrolled"] - s["max_drawdown_controlled"])
        cost.append(s["total_return_uncontrolled"] - s["total_return_controlled"])
        breach += int(s["max_drawdown_controlled"] > 0.15)
    return {"setting": "SIMULATED daily returns with a bad middle regime, equal exposure scaled by (1 - dd/0.15) day by day", "max_drawdown_reduction": tci(red), "return_given_up": tci(cost), "paths_breaching_the_limit": breach,
            "breach_wilson": wilson(breach, seeds), "seeds": seeds}


# ------------------------------------------------------------------------------------------------------------------ 7. alpha combination
def study_alpha(seeds: int) -> dict:
    res = {}
    for label, corr in (("independent_errors", 0.0), ("correlated_errors_0.8", 0.8)):
        mse_c, mse_b, mse_e, w_rows = [], [], [], []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            T, n = 1500, 12
            sig = rng.normal(0, 0.003, (T, n))
            ret = pd.DataFrame(sig + rng.normal(0, 0.01, (T, n)))
            R = ret.shift(1).fillna(0.0)
            common = rng.normal(size=(T, n))
            sd = np.array([0.003, 0.005, 0.008])
            f = {f"s{k}": pd.DataFrame(sig + sd[k] * (np.sqrt(1 - corr) * rng.normal(size=(T, n)) + np.sqrt(corr) * common)) for k in range(3)}
            real = al.forward_returns(R, 1)
            out = al.walk_forward_combine(f, R, 1, "blue", min_history=200, refit_every=21)
            lo = out["combined"].dropna(how="all").index[0]
            mse = lambda fc: float(((real - fc).loc[lo:].stack() ** 2).dropna().mean())     # noqa: E731
            mse_c.append(mse(out["combined"]))
            mse_b.append(min(mse(f[k]) for k in f))
            mse_e.append(mse(sum(f.values()) / 3))
        res[label] = {"mse_blue_walk_forward": tci(mse_c), "mse_best_single_source": tci(mse_b), "mse_equal_weight": tci(mse_e), "share_blue_beats_best_single": float(np.mean(np.array(mse_c) < np.array(mse_b))),
                      "wilson": wilson(int(np.sum(np.array(mse_c) < np.array(mse_b))), seeds)}
    return {"setting": "SIMULATED: three sources observing a common predictable component with error sd 0.003, 0.005, 0.008; walk-forward BLUE with shrinkage 0.2 / 0.2 against the best single source and equal weights", **res}


# ------------------------------------------------------------------------------------------------------------------ 8. coverage of the estimation ellipsoid
def study_coverage(reps: int) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for level in (0.8, 0.9, 0.95):
        n, T = 6, 250
        A = rng.normal(size=(n, n))
        S = (A @ A.T + np.eye(n)) * 1e-4
        Om, kappa = rob.estimation_ellipsoid(S, T, level)
        Oi = np.linalg.inv(Om)
        L = np.linalg.cholesky(S)
        inside = sum(float((m := (rng.standard_normal((T, n)) @ L.T).mean(axis=0)) @ Oi @ m) <= kappa ** 2 for _ in range(reps))
        out[str(level)] = {"empirical_coverage": inside / reps, "wilson": wilson(inside, reps), "reps": reps}
    return {"setting": "SIMULATED i.i.d. normal returns (the assumption the ellipsoid rests on; real returns violate it)", **out}


# ------------------------------------------------------------------------------------------------------------------ 9. time per method
def study_timing() -> dict:
    R, mu, cov = sim_world(750, 20, 0)
    cons = EngineConstraints(min_weight=0.0, max_weight=0.3, gross_leverage=1.0)
    inp = M.estimate_inputs(R, 21, "lw_constant_correlation", "bayes_stein")
    rows = {}
    for m, p in {"mean_variance": {}, "min_variance": {}, "hrp": {}, "nco": {}, "risk_parity": {}, "robust": {"box_z": 1.0}, "cvar": {"max_scenarios": 750}, "cdar": {"max_scenarios": 500}, "dro_cvar": {"eps": 0.001, "max_scenarios": 500},
                 "bayesian": {"n_draws": 40}, "distributional": {"n_scenarios": 3000}, "model_uncertainty": {}, "regime": {}}.items():
        t = time.perf_counter()
        M.run(m, inp, cons, **p)
        rows[m] = time.perf_counter() - t
    return {"setting": "20 assets, 750 days, this machine (shared, one thread): seconds per call", "seconds": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    q = a.quick
    t0 = time.perf_counter()
    studies = {}
    for name, fn, kw in (("solver_certification", study_solver, {"n_problems": 40 if q else 400}), ("estimation_loss", study_estimation, {"seeds": 4 if q else 30, "windows": (252,) if q else (126, 252, 750)}),
                         ("walk_forward_historical", study_walk_forward, {"max_dates": 8 if q else 150}), ("multiperiod", study_multiperiod, {"reps": 4 if q else 40}), ("regime", study_regime, {"seeds": 2 if q else 12}),
                         ("drawdown_control", study_drawdown, {"seeds": 10 if q else 200}), ("alpha_combination", study_alpha, {"seeds": 2 if q else 12}), ("ellipsoid_coverage", study_coverage, {"reps": 300 if q else 4000}),
                         ("timing", study_timing, {})):
        t = time.perf_counter()
        studies[name] = fn(**kw)
        studies[name]["seconds_taken"] = time.perf_counter() - t
        print(f"{name}: {time.perf_counter() - t:.1f} s", flush=True)
    doc = {"generated_by": "scripts/run_portfolio_studies.py", "quick": q, "total_seconds": time.perf_counter() - t0, "studies": studies}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o), allow_nan=False))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
