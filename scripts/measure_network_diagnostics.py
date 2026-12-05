"""Measured size, power and false-flag rates of three diagnostics of the network code (SYNTHETIC data; every number quoted in docs/network_alpha.md section 11 comes from this script).

``python scripts/measure_network_diagnostics.py`` writes ``reports/network_diagnostics.json`` (about 3 minutes, one CPU thread).

1. The topology break flag (``network.topology.topology_report``): a 10-asset partial-correlation network is replaced completely by another at row 400 of 800 (graphs of 120 rows every 5): share of seeds in
   which a flag falls inside the window after the change (``detected``), share with a flag BEFORE the change (``false_before``), and share of seeds with any flag when the network never changes
   (``flag_without_change``); for consecutive graphs (the default) and for graphs a window apart (``break_lag = 24``).
2. The lead-lag network's any-false-edge rate with NO lead-lag (``lead_lag_network``, BY, q = 0.05, 8 assets, 250 rows): iid Gaussian rows and rows with a persistent COMMON stochastic volatility, classical t statistics against
   the heteroskedasticity-robust default; and the power against one planted link.
3. The share of windows of a pure random walk that pass the Ornstein-Uhlenbeck reversion gate of ``signals.ou_scores`` (``b`` in (0, 1) and a half-life of 1 to 30 periods), with and without the Dickey-Fuller gate.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.network import graphs as gr  # noqa: E402
from src.network import leadlag as ll  # noqa: E402
from src.network import signals as sg  # noqa: E402
from src.network import sim  # noqa: E402
from src.network import topology as tp  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> list:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def topology(n_seeds: int = 30) -> dict:
    out = {}
    for label, lag in (("consecutive_graphs", 1), ("graphs_a_window_apart", 24)):
        det = fa = nochange = 0
        for seed in range(n_seeds):
            a = sim.simulate_network_panel(n_obs=400, n_assets=10, n_factors=0, density=0.25, strength=0.8, seed=seed)
            b = sim.simulate_network_panel(n_obs=400, n_assets=10, n_factors=0, density=0.25, strength=0.8, seed=seed + 100)
            idx = pd.bdate_range("2015-01-01", periods=800)
            cols = a["returns"].columns
            builder = gr.partial_builder(method="ols", q=0.05, min_abs=0.0)
            changed = pd.DataFrame(np.vstack([a["returns"].to_numpy(), b["returns"].to_numpy()]), index=idx, columns=cols)
            # no change: the same planted network all the way (fresh noise for the second half)
            rng = np.random.default_rng(seed + 1000)
            chol = np.linalg.cholesky(np.linalg.inv(a["true_precision"]))
            same = pd.DataFrame(np.vstack([a["returns"].to_numpy(), 0.01 * rng.standard_normal((400, 10)) @ chol.T]), index=idx, columns=cols)
            rep = tp.topology_report(gr.dynamic_graphs(changed, builder, 120, 5), break_lag=lag)
            br = pd.to_datetime(rep["break_dates"])
            det += bool(((br >= idx[400]) & (br <= idx[400] + pd.Timedelta(days=170))).any())
            fa += bool((br < idx[400]).any())
            rep0 = tp.topology_report(gr.dynamic_graphs(same, builder, 120, 5), break_lag=lag)
            nochange += bool(len(rep0["break_dates"]))
        out[label] = {"n_seeds": n_seeds, "detected": det, "detected_ci": wilson(det, n_seeds), "false_before": fa, "false_before_ci": wilson(fa, n_seeds), "flag_without_change": nochange, "flag_without_change_ci": wilson(nochange, n_seeds)}
        print("topology", label, out[label], flush=True)
    return out


def leadlag(reps: int = 300) -> dict:
    out = {}
    for world in ("iid", "common_stochastic_volatility"):
        for robust in (False, True):
            rng = np.random.default_rng(3)
            k = 0
            for _ in range(reps):
                x = rng.normal(size=(250, 8))
                if world != "iid":
                    x = x * np.exp(0.5 * np.cumsum(rng.normal(0, 0.15, 250)))[:, None]
                k += ll.lead_lag_network(x, max_lag=3, q=0.05, fdr="by", robust=robust).n_edges > 0
            out[f"any_false_edge/{world}/{'robust' if robust else 'classical'}"] = {"rate": round(k / reps, 3), "ci": wilson(k, reps), "reps": reps}
            print("leadlag", world, robust, out[f"any_false_edge/{world}/{'robust' if robust else 'classical'}"], flush=True)
    for robust in (False, True):
        rng = np.random.default_rng(5)
        k = 0
        for _ in range(reps // 3):
            x = rng.normal(size=(260, 8))
            x[2:, 1] += 0.25 * x[:-2, 0]
            k += bool(ll.lead_lag_network(x[10:], max_lag=3, q=0.05, fdr="by", robust=robust).edges[0, 1])
        out[f"power_one_link_0.25/{'robust' if robust else 'classical'}"] = {"rate": round(k / (reps // 3), 3), "ci": wilson(k, reps // 3), "reps": reps // 3}
    return out


def ou_gate(reps: int = 400) -> dict:
    rng = np.random.default_rng(0)
    res = pd.DataFrame(rng.normal(0, 0.01, (60 + reps, 1)))                         # white-noise residual returns: the cumulative residual is a random walk
    out = {}
    for label, df in (("sanity_gate_only", None), ("with_dickey_fuller_-2.86", -2.86), ("with_dickey_fuller_-3.4", -3.4)):
        k = n = 0
        for r in range(40):
            w = pd.DataFrame(np.random.default_rng(r).normal(0, 0.01, (60 + reps, 1)))
            o = sg.ou_scores(w, 60, df_critical=df)["s_score"].iloc[59:, 0]
            k += int(o.notna().sum())
            n += len(o)
        out[label] = {"pass_rate": round(k / n, 3), "windows": n}
        print("ou gate", label, out[label], flush=True)
    return out


def main() -> None:
    result = {"label": "SYNTHETIC: measured on simulated data", "topology_break_flag": topology(), "lead_lag_false_edges": leadlag(), "ou_reversion_gate_on_random_walks": ou_gate()}
    path = ROOT / "reports" / "network_diagnostics.json"
    path.write_text(json.dumps(result, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
