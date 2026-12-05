"""Reproduces every number quoted in docs/execution_realism.md: ``python scripts/run_execution_realism_studies.py`` writes ``reports/execution_realism_studies.json`` (about one minute, one CPU thread).

Everything here is SIMULATED (a zero-intelligence order flow, generated prices, typed inputs); the seeds are in the file. No number is calibrated to a market.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.execution_sim import impact as im  # noqa: E402
from src.execution_sim import scenarios as sc  # noqa: E402
from src.execution_sim import studies as st  # noqa: E402
from src.execution_sim.book import Latency  # noqa: E402
from src.microstructure import execution as mx  # noqa: E402


def main(out: str = "reports/execution_realism_studies.json") -> dict:
    t0 = time.time()
    res: dict = {"seeds": "stated per study", "label": "SIMULATED; not calibrated to any market"}
    # 1. the engines on the same decisions, frictions off and with a 5 bp linear cost
    eq = {}
    for kind in ("long_only", "long_short"):
        for seed in (3, 7, 11):
            for cost in (0.0, 5.0):
                r = sc.engine_equivalence(n=60, seed=seed, kind=kind, cost_bps=cost)
                eq[f"{kind}/seed{seed}/cost{cost:g}"] = {"vectorised_vs_adapter": r["max_gap_vectorised_vs_adapter"], "event_vs_adapter": r["max_gap_event_vs_adapter"], "ok": r["ok"]}
    res["engine_equivalence_max_daily_return_gaps"] = eq
    # 2. scenarios: all checks
    res["scenarios"] = {k: {"ok": f()["ok"], "max_abs_error": max(c["abs_error"] for c in f()["checks"])} for k, f in sc.SCENARIOS.items() if k != "engine_equivalence"}
    # 3. queue and fills
    res["queue_estimators_seed2_n1000"] = st.queue_estimator_study(n_rep=1000, seed=2)
    res["passive_fill_probability_seed1_n1000"] = {f"horizon_{h:g}": st.passive_fill_study(n_rep=1000, horizon=h, seed=1)["fill_probability"] for h in (2.0, 5.0, 20.0, 60.0)}
    p20 = st.passive_fill_study(n_rep=1000, horizon=20.0, seed=1)
    res["passive_horizon20_seed1"] = {k: p20[k] for k in ("time_to_first_fill", "queue_ahead_on_arrival", "mid_after_minus_fill_price_ticks")}
    # 4. latency
    res["latency_sweep_seed4_n400"] = st.latency_sweep([0.0, 5.0, 20.0, 60.0, 200.0], n_rep=400, seed=4)
    res["parent_order_twap_seed1_n200"] = {lat: st.parent_order_study(200, 60, 6, 5.0, latency=Latency(data=lat, submit=lat), seed=1) for lat in (0.0, 5.0)}
    for v in res["parent_order_twap_seed1_n200"].values():
        v.pop("example", None)
    # 5. impact
    p = im.ACParams(X=1e5, T=5.0, N=20, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=1e-6)
    xo, xt = im.ac_optimal(p), im.twap(p)
    ac = {}
    for name, x in (("optimal", xo), ("twap", xt)):
        s = im.simulate_ac(p, x, 200_000, seed=7)
        ex = im.ac_cost(p, x)
        ac[name] = {"exact_expected_cost": ex["expected_cost"], "simulated_mean": s["mean"], "se": s["se"], "z": (s["mean"] - ex["expected_cost"]) / s["se"], "exact_std": ex["std"], "simulated_std": s["std"], "objective": ex["objective"], "permanent": ex["permanent"],
                    "temporary": ex["temporary_fixed"] + ex["temporary_linear"], "pathwise_identity_gap": s["identity_gap"]}
    ac["closed_form_vs_linear_solve_max_gap_over_X"] = float(np.abs(xo - im.ac_optimal_numeric(p)).max() / p.X)
    res["almgren_chriss_seed7_200k_paths"] = ac
    gaps = {}
    for N in (5, 50, 500):
        q = im.ACParams(X=1e5, T=5.0, N=N, sigma=0.3, gamma=0.0, eta=2.5e-6, eps=0.0, lam=1e-5)
        old = mx.almgren_chriss_schedule(q.X, q.T, N, q.sigma, q.eta, q.lam)["holdings"].to_numpy()
        gaps[N] = float(np.abs(old - im.ac_optimal(q)).max() / q.X)
    res["platform_continuous_schedule_vs_exact_discrete_max_gap_over_X"] = gaps
    ow = im.ow_optimal(1e5, 1.0, 400, 1e6, 5.0)
    res["obizhaeva_wang_X1e5_T1_q1e6_rho5"] = {"discrete_cost": ow["cost"], "continuous_closed_form_cost": ow["continuous"]["cost"], "even_slices_cost": im.ow_cost(ow["times"], np.full(401, 1e5 / 401), 1e6, 5.0), "single_block_cost": im.ow_cost([0.0], [1e5], 1e6, 5.0)}
    res["kyle_seed3_2e6"] = im.simulate_kyle(1.0, 2.0, 2_000_000, seed=3)
    res["runtime_seconds"] = time.time() - t0
    path = Path(__file__).resolve().parents[1] / out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = main()
    print(f"wrote reports/execution_realism_studies.json in {r['runtime_seconds']:.0f} s")
