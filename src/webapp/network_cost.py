"""Estimated running time of a /api/network/* request, in seconds, from its size.

A request whose estimate is at most ``SYNC_SECONDS`` is answered in the request. A longer one that is still within ``JOB_SECONDS`` is run as a background job (``app.submit_task``): the reply is
``{"job": id}`` and the page polls ``/api/job/<id>`` like it does for a backtest. Beyond ``JOB_SECONDS`` it is refused with the reason. The constants below were measured with
``scripts/calibrate_network_costs.py`` on the development machine (one CPU thread) and are deliberately generous: the estimate should not fall below the real time on a slower machine, and an estimate
that is too high only turns a short request into a job. ``scripts/calibrate_network_costs.py --check`` prints the estimate next to the measured time of whole requests so that drift is visible.
"""

from __future__ import annotations

import math

SYNC_SECONDS = 6.0
JOB_SECONDS = 240.0

# seconds per unit; see the calibration script
K = {
    "load": 1.5e-5,                 # per row of a simulated panel (+ 1e-7 per row and asset)
    "ts_block_asset": 4e-5,       # time-series residuals with the leave-one-out market: per refit block and asset
    "ts_row_asset": 2e-6,
    "pca_block": 2e-4, "pca_block_n2": 2e-6, "pca_row_asset": 2e-6,
    "cs_row_asset": 1.5e-5,
    "corr_graph": 2e-4, "corr_graph_n2": 6e-7,
    "ols_graph": 3e-4, "ols_graph_n2": 1.4e-6,
    "lw_graph": 5e-4, "lw_graph_n2": 2e-6,
    "glasso_graph": 5e-3, "glasso_graph_n3": 3.5e-6,
    "stable_graph_n3_sub": 5e-6, "stable_cv_n3": 4e-5,
    "tvgl_block": 0.8, "tvgl_n": 30.0,
    "topo_graph": 4e-4, "topo_graph_n2": 3e-6, "topo_fixed": 0.05,
    "granger_pair_row": 1.5e-7, "leadlag_row_n2": 4e-9,
    "eg_pair_row": 2e-6, "johansen_edge": 6e-3,
    "rv_row": 2e-5, "rv_row_n3": 1e-9, "ou_row_asset": 6e-6, "centrality_graph_n3": 3e-6,
    "gnn_batch": 2.4e-3, "gnn_batch_n": 4e-5,   # per (model x epoch x batch of 64 dates) at hidden 16, plus per asset
    "async_tick": 1e-5, "async_fine": 2e-7,     # per replication: per tick and per fine-grid point
    "audit_runs": 5.0,              # the audited construction runs once, then four more times inside rewrite_future_check
}
STRATEGY = {                         # seconds per 1000 rows and 10 assets (building the scores and the backtest of one strategy; the residual panels are shared)
    "linear_factor": 0.08, "pca_residual": 0.07, "pairs": 0.18, "ml_ridge": 0.18, "ml_gbm": 0.45, "net_corr_neighbour": 0.1, "net_partial_neighbour": 0.5, "net_partial_laplacian": 0.5,
    "net_partial_conditional": 0.5, "net_spillover": 0.5, "net_leadlag": 0.13, "net_cointegration": 1.2, "net_orthogonal": 0.7,
}


def residual_seconds(model: str, rows: int, assets: int, window: int, step: int) -> float:
    """Time of the residual stage (``none`` is free)."""
    if model == "none":
        return 0.0
    blocks = max(0.0, (rows - window) / max(step, 1))
    if model == "pca":
        return blocks * (K["pca_block"] + K["pca_block_n2"] * assets ** 2) + K["pca_row_asset"] * rows * assets
    ts = K["ts_block_asset"] * blocks * assets + K["ts_row_asset"] * rows * assets
    if model == "cs":
        return ts + K["cs_row_asset"] * rows * assets
    return ts


def graph_seconds(kind: str, assets: int, n_subsamples: int = 30) -> float:
    n = float(assets)
    if kind == "correlation":
        return K["corr_graph"] + K["corr_graph_n2"] * n ** 2
    if kind == "partial_ols":
        return K["ols_graph"] + K["ols_graph_n2"] * n ** 2
    if kind == "partial_lw":
        return K["lw_graph"] + K["lw_graph_n2"] * n ** 2
    if kind == "glasso":
        return K["glasso_graph"] + K["glasso_graph_n3"] * n ** 3
    if kind == "glasso_stable":
        return n ** 3 * (K["stable_graph_n3_sub"] * n_subsamples + K["stable_cv_n3"]) + 0.01
    raise ValueError(kind)


def tvgl_seconds(blocks: int, lookback: int, assets: int) -> float:
    return blocks * K["tvgl_block"] * (lookback / 4.0) * (assets / K["tvgl_n"]) ** 1.5


def topology_seconds(n_graphs: int, assets: int) -> float:
    return K["topo_fixed"] + n_graphs * (K["topo_graph"] + K["topo_graph_n2"] * assets ** 2)


def strategy_seconds(names, rows: int, assets: int) -> float:
    scale = (rows / 1000.0) * (assets / 10.0)
    return sum(STRATEGY[n] for n in names) * scale


def gnn_seconds(models: int, epochs: int, dates: int, assets: int, hidden: int = 16) -> float:
    batches = math.ceil(dates / 64.0)
    return models * epochs * batches * (K["gnn_batch"] + K["gnn_batch_n"] * assets) * (hidden / 16.0) ** 0.7


def guard(seconds: float) -> str:
    """'sync', 'job' or 'refuse'."""
    if not math.isfinite(seconds):
        return "refuse"
    return "sync" if seconds <= SYNC_SECONDS else ("job" if seconds <= JOB_SECONDS else "refuse")
