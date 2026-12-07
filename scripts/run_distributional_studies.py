"""Reproduce every number quoted in docs/distributional_forecasting.md: ``python scripts/run_distributional_studies.py [--only name ...]`` -> ``reports/distributional_studies.json``.

Studies (all seeds are fixed in this file; SIMULATED unless stated):
``propriety``     expected score against the forecast scale for each rule
``worlds``        every model against the oracle in each simulated world (n_train = n_test = 2000, seed 0)
``pooling``       linear pool vs quantile average vs beta-transformed pool (n = 8000, seed 1)
``uncertainty``   aleatoric / epistemic decomposition of a neural ensemble (n = 400 and 3000) and of a bootstrap TREE ensemble (extrapolates flat)
``net_portfolio``  net-of-cost point-in-time portfolio evaluation of distribution-driven books (HISTORICAL; ten ETFs, 21-day horizon; about 10 minutes)
``crps_grid``     error of the level-grid CRPS against the exact CRPS for 5 to 199 levels (N(0, 1))
``conformal``     rolling split / weighted / adaptive conformal after a 3x variance shift (n = 4000, shift at 2000)
``tails``         error of the 0.5% and 0.1% quantile of EVT, the Gaussian and the empirical quantile (30 seeds, n = 1000, 2500, 8000)
``portfolio``     point forecast vs distribution in the Gaussian, mild-skew and severe-skew worlds (n = 1000 and 6000, 12 replications)
``garch``         point-in-time walk-forward on a simulated GARCH-t world (one step ahead, oracle known)
``historical``    point-in-time walk-forward on the platform's bundled daily ETF prices (data/raw/*.csv): HISTORICAL, 5-day and 21-day horizons
Nothing here touches an ML experiment's protected segments or the NVDA/MU holdout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.distributional import conformal as cf  # noqa: E402
from src.distributional import density as dn  # noqa: E402
from src.distributional import ensemble as en  # noqa: E402
from src.distributional import neural as nn  # noqa: E402
from src.distributional import pipeline as pl  # noqa: E402
from src.distributional import portfolio as pf  # noqa: E402
from src.distributional import scoring as sc  # noqa: E402
from src.distributional import sim, tail as tl  # noqa: E402


def propriety():
    return {s: {k: v for k, v in sc.propriety_curve(s, "normal", None, 60000, 7).items() if k in ("argmin", "grid", "mean")} for s in ("crps", "log", "pinball05", "interval90", "squared_error_of_sigma")}


def worlds():
    out = {}
    for w in sim.WORLDS:
        r = pl.evaluate_world(w, 2000, 2000, pl.WORLD_MODELS, seed=0)
        out[w] = {"oracle": {"crps": r["oracle"]["crps"], "log_score": r["oracle"]["log_score"]},
                  "models": {m: {k: v for k, v in row.items() if k in ("crps", "log_score", "crps_excess_over_oracle", "fit_seconds", "note")} | ({"coverage_90": row["coverage"]["0.9"]["coverage"], "pit_ks_p": row["pit"]["ks"]["p_value"]} if "coverage" in row else {}) for m, row in r["models"].items()}}
    return out


def pooling():
    r = en.pooling_experiment(8000, 1)
    return {"forecasters": r["forecasters"], "blp": r["blp"]}


def uncertainty():
    def world(n, seed):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-2, 2, n)
        return x[:, None], np.sin(1.5 * x) + (0.15 + 0.25 * (x > 0)) * rng.standard_normal(n)
    xs = np.r_[np.linspace(-1.5, 1.5, 40), np.linspace(2.3, 3.0, 20)]
    out = {}
    for n in (400, 3000):
        X, y = world(n, 1)
        for name, factory in (("neural", lambda: nn.ProbabilisticNN(epochs=80, seed=3, hidden=(24, 24))), ("trees", lambda: dn.DistributionalBoosting("normal", n_estimators=100, max_depth=3, seed=3))):
            d = en.decompose_uncertainty(en.bootstrap_ensemble(factory, X, y, xs[:, None], n_members=6, seed=2))
            out[f"{name}_n{n}"] = {"aleatoric_inside": float(d["aleatoric"][:40].mean()), "true_noise_inside": float(((0.15 + 0.25 * (xs[:40] > 0)) ** 2).mean()), "epistemic_inside": float(d["epistemic"][:40].mean()), "epistemic_outside": float(d["epistemic"][40:].mean()), "epistemic_unbiased_inside": float(d["epistemic_unbiased"][:40].mean()), "epistemic_unbiased_outside": float(d["epistemic_unbiased"][40:].mean())}
    return out


def crps_grid():
    """Error of the level-grid CRPS approximation (``scoring.crps_quantiles``) against the exact CRPS of N(0, 1) forecasts of N(0, 1) outcomes (200000 draws, seed 0): the sign depends on the grid."""
    from scipy import stats
    y = np.random.default_rng(0).standard_normal(200000)
    exact = float(sc.crps_normal(y, 0.0, 1.0).mean())
    grids = {"5": np.array([0.05, 0.25, 0.5, 0.75, 0.95]), "7": np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]), "9": np.linspace(0.1, 0.9, 9), "19": np.linspace(0.05, 0.95, 19), "39": np.linspace(0.025, 0.975, 39),
             "99": (np.arange(99) + 0.5) / 99, "199": np.linspace(0.005, 0.995, 199)}
    out = {"exact": exact}
    for k, lv in grids.items():
        a = float(sc.crps_quantiles(lv, np.tile(stats.norm.ppf(lv), (len(y), 1)), y).mean())
        out[k] = {"approx": a, "relative_error_percent": 100.0 * (a - exact) / exact}
    return out


def net_portfolio():
    """S10.0.17 part (b): point-in-time walk-forward books sized from forecast DISTRIBUTIONS, run through the authoritative backtest net of costs (HISTORICAL, ten bundled ETFs, 21-day horizon, 5 bps)."""
    from src.distributional import netportfolio as npf
    tickers = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ"]
    px = pd.concat({t: pd.read_csv(ROOT / "data" / "raw" / f"{t}.csv", parse_dates=["date"]).set_index("date")["adj_close"] for t in tickers}, axis=1)
    out = npf.evaluate(px, tickers, horizon=21, models=("constant_normal", "vol_scaled_normal", "bayes_linear", "dboost_normal"), min_train=1000, refit_every=8, cost_bps=5.0, risk_aversion=5.0, max_weight=0.35,
                       n_scenarios=2000, bound=0.05, n_boot=500, n_sharpe_boot=1000, seed=0)
    return out


def conformal():
    rng = np.random.default_rng(4)
    y = np.where(np.arange(4000) < 2000, 1.0, 3.0) * rng.standard_normal(4000)
    out = {}
    for m, kw in (("split", {}), ("weighted", {"decay": 0.99}), ("aci", {"gamma": 0.005})):
        r = cf.online_conformal(y, np.zeros(4000), 0.1, m, window=500, **kw)
        out[m] = {"coverage": r["coverage"], "miss_first_50_after_shift": float(np.nanmean(r["miss"][2000:2050])), "miss_first_200_after_shift": float(np.nanmean(r["miss"][2000:2200])), "miss_last_1000": float(np.nanmean(r["miss"][3000:])), **({"aci_bound": r["aci_bound"], "aci_gap": r["aci_gap"]} if m == "aci" else {})}
    return out


def conformal_shift_seeds():
    """The first-50-day miss rate after a 3x variance shift, averaged over 30 seeds (the single-seed `conformal` study above is one path)."""
    res = {"split": [], "weighted": [], "aci": []}
    for sd in range(30):
        y = np.where(np.arange(4000) < 2000, 1.0, 3.0) * np.random.default_rng(1000 + sd).standard_normal(4000)
        for m, kw in (("split", {}), ("weighted", {"decay": 0.99}), ("aci", {"gamma": 0.005})):
            r = cf.online_conformal(y, np.zeros(4000), 0.1, m, window=500, **kw)
            res[m].append((float(np.nanmean(r["miss"][2000:2050])), float(np.nanmean(r["miss"][2000:2200]))))
    return {m: {"first50_mean": float(np.mean([a for a, _ in v])), "first50_sd": float(np.std([a for a, _ in v])), "first200_mean": float(np.mean([b for _, b in v])), "n_seeds": 30} for m, v in res.items()}


def mz_size():
    """Rejection rate of the TRUE hypothesis (a, b) = (0, 1) by the Mincer-Zarnowitz Wald test under 5-step overlapping targets, nominal 5%: naive variance and Newey-West lags 4 and 8; 1000 replications."""
    out = {}
    for n in (800, 2500):
        rng = np.random.default_rng(19)
        rej = {0: 0, 4: 0, 8: 0}
        reps = 1000
        for _ in range(reps):
            f = np.convolve(rng.standard_normal(n + 4), np.ones(5), "valid")[:n]
            y = f + np.convolve(rng.standard_normal(n + 4), np.ones(5), "valid")[:n]
            for lag in rej:
                rej[lag] += sc.mincer_zarnowitz(y, f, lag)["p_value"] < 0.05
        out[f"n{n}"] = {"reps": reps, **{f"lag{k}": v / reps for k, v in rej.items()}}
    return out


def tails():
    nu = 4.0
    scale = math.sqrt((nu - 2) / nu)
    true = lambda p: stats.t.ppf(p, nu) * scale
    out = {}
    for n in (1000, 2500, 8000):
        err = {"evt": [], "gaussian": [], "empirical": []}
        for s in range(30):
            z = np.random.default_rng(s).standard_t(nu, n) * scale
            m = tl.ConditionalEVT(0.10).fit(z)
            for p in (0.005, 0.001):
                err["evt"].append(math.log(m.zq([p])[0] / true(p)))
                err["gaussian"].append(math.log(stats.norm.ppf(p) * z.std() / true(p)))
                err["empirical"].append(math.log(np.quantile(z, p) / true(p)))
        out[f"n{n}"] = {k: {"mean_log_ratio": float(np.mean(v)), "rmse_log_ratio": float(math.sqrt(np.mean(np.square(v))))} for k, v in err.items()}
    return out


def portfolio():
    out = {}
    for w in ("gaussian", "mild_skew", "skew"):
        for n in (1000, 6000):
            r = pf.compare_point_and_distribution(w, n_train=n, n_rep=12, seed=1, include_cvar=False)
            out[f"{w}_n{n}"] = {"utility_minus_point_ce": r["utility_minus_point_ce"], "books": {k: {m: v[m] for m in ("mean", "std", "cvar", "worst_0.1pct", "crra_certainty_equivalent", "mean_weights")} for k, v in r["books"].items()}}
    return out


def _summ(res):
    return {"n_origins": res["n_origins"], "models": {m: {k: row.get(k) for k in ("crps", "log_score", "crps_skill_vs_baseline", "comparison_score", "coverage_90", "pit_ks_p")} | ({"dm_p": row["dm_vs_baseline"]["p_value"]} if "dm_vs_baseline" in row else {}) for m, row in res["models"].items()}}


def garch():
    w = sim.ar_garch_returns(3200, seed=4, nu=6.0)
    res = pl.walk_forward(w["returns"], horizon=1, models=("constant_normal", "vol_scaled_normal", "linear_qr", "dboost_normal", "dboost_t", "bayes_linear", "pnn_normal"), min_train=800, refit_every=150, stride=2, oracle=w["oracle"])
    return _summ(res)


def historical():
    out = {}
    for t, h in (("SPY", 5), ("TLT", 5), ("GLD", 5), ("SPY", 21)):
        df = pd.read_csv(ROOT / "data" / "raw" / f"{t}.csv", parse_dates=["date"]).sort_values("date")
        r = np.log(df["adj_close"].astype(float)).diff().dropna().to_numpy()[-5000:]
        res = pl.walk_forward(r, horizon=h, models=("constant_normal", "vol_scaled_normal", "historical", "linear_qr", "dboost_normal", "dboost_t", "bayes_linear", "pnn_t"), min_train=1000, refit_every=40, seed=0)
        out[f"{t}_h{h}"] = {"first_date": str(df["date"].iloc[-len(r)].date()), "last_date": str(df["date"].iloc[-1].date()), **_summ(res)}
    return out


STUDIES = {"propriety": propriety, "worlds": worlds, "pooling": pooling, "uncertainty": uncertainty, "conformal": conformal, "conformal_shift_seeds": conformal_shift_seeds, "crps_grid": crps_grid, "net_portfolio": net_portfolio, "mz_size": mz_size, "tails": tails, "portfolio": portfolio, "garch": garch, "historical": historical}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STUDIES))
    a = ap.parse_args()
    path = ROOT / "reports" / "distributional_studies.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name in a.only or STUDIES:
        t = time.time()
        out[name] = STUDIES[name]()
        print(f"{name}: {time.time() - t:.0f} s", flush=True)
        path.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
