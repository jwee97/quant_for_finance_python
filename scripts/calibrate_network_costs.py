"""Time the building blocks behind /api/network/* on this machine and print the constants of ``network_api.COST``.

``python scripts/calibrate_network_costs.py`` (about 2 minutes). The API turns a request into an estimated number of seconds with these constants: at most ``SYNC_SECONDS`` it answers
in the request, up to ``JOB_SECONDS`` it runs as a background job the page polls, beyond that it is refused with the reason. The constants are deliberately generous (the estimate should be
at least the real time on a slow machine): rerun this script after a large change to the numerics and compare with ``COST``. ``--check`` compares the API's estimates with measured times of whole requests.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.network import cointegration as co  # noqa: E402
from src.network import compare as cp  # noqa: E402
from src.network import factors as fm  # noqa: E402
from src.network import graphs as gr  # noqa: E402
from src.network import leadlag as ll  # noqa: E402
from src.network import sim  # noqa: E402
from src.network import signals as sg  # noqa: E402


def timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return time.perf_counter() - t, out


CASES = [
    ("residuals", {"n_obs": 800, "n_assets": 12}), ("residuals", {"n_obs": 4000, "n_assets": 30, "audit": True}), ("residuals", {"n_obs": 4000, "n_assets": 30, "ts_step": 1}),
    ("residuals", {"n_obs": 4000, "n_assets": 30, "residual_model": "cs", "ts_step": 1}), ("residuals", {"n_obs": 4000, "n_assets": 30, "residual_model": "pca", "ts_step": 5}),
    ("graph", {"n_obs": 1500, "n_assets": 20, "type": "glasso_stable", "n_subsamples": 30}), ("graph", {"n_obs": 1500, "n_assets": 30, "type": "glasso"}),
    ("dynamic", {"n_obs": 4000, "n_assets": 30, "type": "glasso", "window": 100, "step": 13}), ("dynamic", {"n_obs": 3000, "n_assets": 20, "type": "partial_ols", "window": 100, "step": 10, "bootstrap": True}),
    ("dynamic", {"n_obs": 4000, "n_assets": 30, "type": "tvgl_filtered", "block": 50}), ("dynamic", {"n_obs": 1500, "n_assets": 12, "type": "tvgl_filtered", "block": 60}),
    ("leadlag", {"scenario": "leadlag", "n_obs": 4000, "n_assets": 20, "method": "granger", "p": 3, "window": 3000}), ("leadlag", {"n_obs": 4000, "n_assets": 20}),
    ("cointegration", {"scenario": "cointegration", "n_obs": 1500, "n_assets": 20, "window": 1500, "johansen": True}),
    ("signals", {"n_obs": 3000, "n_assets": 30, "type": "glasso", "history": 1000}), ("signals", {"n_obs": 1500, "n_assets": 12}),
    ("compare", {"n_obs": 2500, "n_assets": 15}), ("compare", {"n_obs": 1200, "n_assets": 10, "strategies": ["pca_residual", "net_partial_conditional"]}), ("compare", {"n_obs": 3000, "n_assets": 20, "strategies": ["pca_residual", "net_cointegration", "net_leadlag", "ml_ridge"]}),
    ("recovery", {"kind": "partial", "method": "glasso_stable", "n_rep": 25, "n_assets": 24}), ("recovery", {"kind": "partial", "method": "glasso", "n_rep": 25, "n_assets": 24, "n_obs": 3000}), ("recovery", {"kind": "cointegration", "n_rep": 25, "n_assets": 24}), ("recovery", {"kind": "leadlag", "n_rep": 25, "n_assets": 24, "n_obs": 3000}),
    ("gnn", {"n_dates": 900, "n_assets": 20, "epochs": 150}), ("gnn", {"n_dates": 400, "n_assets": 10, "epochs": 40}), ("asynchronous", {"n_rep": 60, "n_fine": 40000, "n_ticks": 6000}), ("asynchronous", {"n_rep": 10}),
    ("audit", {"n_obs": 4000, "n_assets": 30, "construction": "strategy_scores"}), ("audit", {"n_obs": 4000, "n_assets": 30, "construction": "relative_value"}), ("audit", {"n_obs": 700, "n_assets": 10, "construction": "partial_graph", "ts_window": 120, "window": 80}),
    ("audit", {"n_obs": 600, "n_assets": 10, "construction": "strategy_scores", "ts_window": 120, "window": 80}), ("audit", {"n_obs": 4000, "n_assets": 30, "construction": "leadlag_forecast"}),
]


def check(only=None) -> None:
    """Estimated against measured seconds of whole requests (``_est_*`` against ``_run_*``). A ratio estimate / measured below 1 means the estimate is too low."""
    from src.webapp.network_api import NetworkApi
    api = NetworkApi(type("A", (), {"builder": type("B", (), {"default_bundle": staticmethod(lambda: None)})})())
    for route, body in CASES:
        if only and route not in only:
            continue
        body = body if route in ("recovery", "gnn", "asynchronous", "similarity") else {"source": "simulated", **body}
        try:
            est = getattr(api, "_est_" + route)(body)
        except Exception as error:                                                    # noqa: BLE001 - a request over a cap is refused before any work
            print(f"{route:14s} refused: {str(error)[:90]}  {body}", flush=True)
            continue
        t = time.perf_counter()
        try:
            getattr(api, "_run_" + route)(body)
            err = ""
        except Exception as error:                                                    # noqa: BLE001
            err = f"  [{type(error).__name__}: {str(error)[:60]}]"
        dt = time.perf_counter() - t
        print(f"{route:14s} est {est:7.1f}s  measured {dt:7.1f}s  ratio {est / max(dt, 1e-3):5.2f}  {body}{err}", flush=True)


def main() -> None:
    if "--check" in sys.argv:
        check([a for a in sys.argv[1:] if not a.startswith("--")] or None)
        return
    s = sim.simulate_network_panel(n_obs=2000, n_assets=30, n_factors=2, seed=0)
    r = s["returns"]
    f = cp.market_factor(r)
    res = {}
    t, ts = timed(fm.rolling_ts_residuals, r, f, 252, 21, "ols", 0.0, 0.5, 60, "market")
    blocks = len(ts.fit_positions)
    res["ts_per_block_asset"] = t / (blocks * 30)
    t, _ = timed(fm.rolling_ts_residuals, r, f, 252, 21, "ols")
    res["ts_plain_per_block"] = t / blocks
    t, _ = timed(fm.rolling_pca_residuals, r, 3, 252, 21)
    res["pca_per_block_asset3"] = t / (blocks * 30 ** 3) * 1e6
    t, _ = timed(fm.cross_sectional_residuals, r, ts.exposures())
    res["cs_per_row_asset"] = t / (len(r) * 30)
    x = ts.residuals.dropna().to_numpy()
    names = list(r.columns)
    for kind, b in (("correlation", gr.correlation_builder(q=0.05)), ("partial_ols", gr.partial_builder(method="ols", q=0.05)), ("glasso", gr.partial_builder(method="glasso", alpha=0.15)),
                    ("partial_lw", gr.partial_builder(method="ledoit_wolf")), ("glasso_stable", gr.partial_builder(method="glasso_stable", alpha=0.15, n_subsamples=10))):
        t, _ = timed(lambda: [b(x[i:i + 120], names) for i in range(0, 600, 60)])
        res[f"graph_{kind}_per_graph_n30"] = t / 10
    t, _ = timed(ll.lead_lag_network, x[:750], names, 3)
    res["leadlag_corr_n30_750"] = t
    t, _ = timed(ll.granger_network, x[:750], names, 1)
    res["granger_n30_750"] = t
    t, _ = timed(co.cointegration_graph, co.cumulative_levels(x[:300, :20]), names[:20])
    res["coint_n20_300"] = t
    t, _ = timed(sg.ou_scores, ts.residuals.dropna().iloc[:600], 60)
    res["ou_600rows_n30"] = t
    for k, v in res.items():
        print(f"{k:34s} {v:.5f}")


if __name__ == "__main__":
    main()
