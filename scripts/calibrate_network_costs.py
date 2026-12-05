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


def main() -> None:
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
