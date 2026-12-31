"""The Network statistical-arbitrage endpoints (MASTER_SPEC section 7): point-in-time factor residuals, residual / partial-correlation / lead-lag / cointegration networks, topology stability, network signals,
the benchmark comparison harness, recovery studies with a planted truth, small GNNs, sector / fundamental / supply-chain networks, and the point-in-time audit.

``GET  /api/network/catalog``       methods, parameters, sources, limits, references (verified or not), the data the platform lacks
``POST /api/network/residuals``     rolling time-series / PCA / cross-sectional residuals; share of variance removed; betas; optional PIT audit
``POST /api/network/graph``         one network at a date (correlation, partial correlation OLS / Ledoit-Wolf / glasso / stability glasso), edges, centrality, recovery against a planted truth
``POST /api/network/dynamic``       a network per step with topology stability (Jaccard against a random-graph null, spectral overlap, edge persistence, breaks, bootstrap); also the filtered time-varying graphical lasso
``POST /api/network/leadlag``       directed lead-lag network (lagged cross-correlation or Granger F tests), leaders and laggers
``POST /api/network/asynchronous``  Hayashi-Yoshida covariation and lead-lag contrast on SIMULATED asynchronous ticks, against previous-tick sampling
``POST /api/network/cointegration`` Engle-Granger pair network on cumulative residuals (FDR), hedge ratios, half-lives, Johansen confirmation
``POST /api/network/signals``       relative-value, OU, centrality and contagion scores for one date, with the series of one asset
``POST /api/network/compare``       the harness: benchmarks against network candidates through the platform backtest, with costs, turnover, capacity, factor neutrality, incremental alpha and evidence
``POST /api/network/recovery``      Monte-Carlo recovery of a planted network (precision, recall, AUC with intervals) - SIMULATED
``POST /api/network/similarity``    sector / industry networks, fundamental-similarity networks, supply-chain (BLOCKED without relationship data)
``POST /api/network/gnn``           GCN / GAT / MLP on a SIMULATED task with a known mechanism
``POST /api/network/audit``         the point-in-time audit of a construction: rewrite the future, require identical output

**Sources** (``source``, echoed with a label): ``simulated`` (planted truth, SYNTHETIC), ``platform`` (the bundled daily ETF prices: historical, 15 ETFs), ``user`` (a ``returns`` matrix you paste). Nothing here reads a saved
experiment: the protected test and forward segments of ML experiments and the NVDA/MU holdout are never touched. Sizes are capped; results are association and prediction, never causation, and no result is a claim of alpha.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..assets import common
from ..network import cointegration as co
from ..network import compare as cp
from ..network import factors as fm
from ..network import gnn
from ..benchmarks import policy as pol
from ..benchmarks import runners as bench_runners
from ..network import graphs as gr
from ..network import leadlag as ll
from ..network import orthogonal as orth
from ..network import pit, sim
from ..network import signals as sg
from ..network import similarity as simi
from ..network import topology as tp
from . import network_cost as nc
from .api import ApiError
from .typed import choice as _choice
from .typed import num_optional as _num
from .typed import boolean_text as _bool
from .typed import only as _only
from .payload import clean
from src.utils.timeparse import as_datetime, as_datetime_index, as_timestamp, utc_clock_timestamp

MAX_ROWS, MAX_ASSETS, MAX_COINT_ASSETS = 4000, 30, 20
COMPARE_BUDGET = 460_000                      # rows x assets x strategies: the hard cap (2500 rows x 15 ETFs x 12 strategies fits); a comparison slower than nc.SYNC_SECONDS runs as a job
GRAPH_TYPES = ("correlation", "partial_ols", "partial_lw", "glasso", "glasso_stable")
DYN_TYPES = ("correlation", "partial_ols", "partial_lw", "glasso", "tvgl_filtered")
RES_MODELS = ("ts", "pca", "cs", "none")
AUDIT_CONSTRUCTIONS = ("residuals", "correlation_graph", "partial_graph", "relative_value", "ou_scores", "leadlag_forecast", "strategy_scores")
ROUTES = ("residuals", "graph", "dynamic", "leadlag", "asynchronous", "cointegration", "signals", "compare", "recovery", "similarity", "gnn", "audit")
SCENARIOS = ("network", "spillover", "reversion", "leadlag", "cointegration")
REFERENCES = {
    "avellaneda_lee": {"ref": "Avellaneda, M. and Lee, J.-H. (2010) Statistical arbitrage in the US equities market, Quantitative Finance 10(7):761-782", "status": "verified (bibliographic record)"},
    "friedman_glasso": {"ref": "Friedman, Hastie, Tibshirani (2008) Biostatistics 9(3):432-441", "status": "verified (earlier work, RESEARCH_REGISTRY RC15)"},
    "meinshausen_buhlmann": {"ref": "Meinshausen and Buhlmann (2010) JRSS B 72(4):417-473", "status": "verified (RC16)"},
    "tvgl": {"ref": "Hallac, Park, Boyd, Leskovec (2017) Network inference via the time-varying graphical lasso, KDD 2017, pp. 205-213", "status": "verified (bibliographic record); implemented from the problem statement, not replicated"},
    "benjamini_yekutieli": {"ref": "Benjamini and Yekutieli (2001) Annals of Statistics 29(4):1165-1188", "status": "verified (bibliographic record)"},
    "hayashi_yoshida": {"ref": "Hayashi and Yoshida (2005) Bernoulli 11(2):359-379", "status": "verified (bibliographic record)"},
    "hry": {"ref": "Hoffmann, Rosenbaum, Yoshida (2013) Bernoulli 19(2):426-461", "status": "verified (bibliographic record); a normalised contrast is implemented"},
    "mackinnon": {"ref": "MacKinnon (2010) Critical values for cointegration tests, QED Working Paper 1227", "status": "verified (bibliographic record); values used through statsmodels"},
    "kipf_welling": {"ref": "Kipf and Welling (2017) Semi-supervised classification with graph convolutional networks, ICLR 2017 (arXiv:1609.02907)", "status": "verified (bibliographic record)"},
    "velickovic": {"ref": "Velickovic et al. (2018) Graph attention networks, ICLR 2018 (arXiv:1710.10903)", "status": "verified (bibliographic record)"},
    "engle_granger_johansen_granger": {"ref": "Engle and Granger (1987) Econometrica 55(2); Johansen (1991) Econometrica 59(6); Granger (1969) Econometrica 37(3)", "status": "NOT verified (classical; cited from memory)"},
}
BLOCKED = {"supply_chain": simi.SUPPLY_CHAIN_REQUIREMENT,
           "fundamental_data": "The platform bundles no fundamentals. Fundamental similarity runs on a metrics table you supply, on a point-in-time export you have built (fundamentals/pitstore), or on simulated clusters."}


SOURCE_KEYS = {"source", "tickers", "rows", "returns", "columns", "n_obs", "n_assets", "n_factors", "density", "strength", "kappa", "scenario", "tails", "nu", "seed", "factor_set", "factor_tickers"}
RES_KEYS = {"residual_model", "ts_window", "ts_step", "pca_k", "estimator", "shrink", "ridge", "as_of"}


ALLOWED = {
    "residuals": SOURCE_KEYS | RES_KEYS | {"audit"},
    "graph": SOURCE_KEYS | RES_KEYS | {"type", "window", "q", "fdr", "min_abs", "alpha", "threshold", "n_subsamples", "halflife", "seed"},
    "dynamic": SOURCE_KEYS | RES_KEYS | {"type", "window", "step", "q", "fdr", "min_abs", "alpha", "threshold", "n_subsamples", "halflife", "block", "lam", "beta", "lookback_blocks", "bootstrap", "n_boot", "seed"},
    "leadlag": SOURCE_KEYS | RES_KEYS | {"method", "max_lag", "p", "q", "fdr", "window"},
    "asynchronous": {"theta", "rho", "n_ticks", "n_fine", "seed", "n_rep"},
    "cointegration": SOURCE_KEYS | RES_KEYS | {"window", "q", "fdr", "johansen"},
    "signals": SOURCE_KEYS | RES_KEYS | {"type", "window", "step", "q", "fdr", "min_abs", "alpha", "horizon", "vol_window", "lam", "contagion_alpha", "hops", "asset", "history"},
    "compare": SOURCE_KEYS | {"strategies", "cost_bps", "signal_lag", "network_residuals", "window", "step", "horizon", "q", "fdr", "pca_k", "n_boot", "seed", "include_gbm"},
    "recovery": {"method", "n_obs", "n_assets", "density", "strength", "n_rep", "seed", "alpha", "q", "tails", "nu", "kind"},
    "similarity": {"kind", "source", "levels", "level_weights", "table", "k", "kernel", "relations", "n_assets", "seed", "clusters"},
    "gnn": {"n_dates", "n_assets", "epochs", "seed", "hidden", "noise", "models", "research_mode"},
    "audit": SOURCE_KEYS | RES_KEYS | {"construction", "cut", "window"},
}


class Data:
    def __init__(self, returns: pd.DataFrame, factors: pd.DataFrame | None, part: str, description: str, truth: dict | None = None, volume: pd.DataFrame | None = None, groups: dict | None = None):
        self.returns, self.factors, self.part, self.description, self.truth, self.volume, self.groups = returns, factors, part, description, truth or {}, volume, groups or {}

    @property
    def data_kind(self) -> str:
        return {"simulated": "synthetic", "platform": "historical", "user_file": "user-supplied"}[self.part]


class NetworkApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/network/catalog": self.catalog}

    def post_routes(self) -> dict:
        p = "/api/network/"
        return {p + n: self._route(n) for n in ROUTES}

    # ------------------------------------------------------------------------------------------------------------------------------ cost: answer now, or run as a job
    def _route(self, name: str):
        run, est = getattr(self, "_run_" + name), getattr(self, "_est_" + name, None)

        def route(body):
            if est is None or not isinstance(body, dict):
                return run(body)
            _only(body, ALLOWED[name], f"/api/network/{name}")
            if name == "gnn":
                self._gnn_policy(body)
            seconds = est(body)                                                                  # validates the numbers that set the size; raises ApiError for a request over a cap
            return self._go(name, seconds, lambda progress: run(body))
        return route

    @staticmethod
    def _graph_models(body: dict) -> list:
        models = body.get("models") or ["mlp", "gcn", "gat", "gcn_wrong_graph"]
        return [m for m in models if m in ("gcn", "gat", "gcn_wrong_graph")] if isinstance(models, list) else []

    def _gnn_policy(self, body: dict) -> None:
        """Benchmark policy ``network.gnn`` (owner decision 1): a graph network is a complex architecture. Formal (default): it runs with its benchmark inline (ridge on its own features, an MLP without the graph, ridge on own plus neighbour-mean features, same split and budget);
        exploratory is the explicit opt-in and labels the response unvalidated."""
        try:
            mode = pol.research_mode(body)
            if self._graph_models(body):
                pol.gate_inline(self.app.root, "network.gnn", body, "/api/network/gnn")
        except ValueError as exc:
            raise ApiError(str(exc)) from None

    def _go(self, name: str, seconds: float, work):
        """``work(progress)`` now when its estimated time is at most ``nc.SYNC_SECONDS``, as a background job (``{"job": id}``, polled at ``/api/job/<id>``) up to ``nc.JOB_SECONDS``, else refused."""
        mode = nc.guard(seconds)
        if mode == "refuse":
            raise ApiError(f"that request would take about {seconds:.0f} s (limit {nc.JOB_SECONDS:.0f} s): use fewer rows, assets, graphs or strategies, or a larger step")
        if mode == "sync":
            return work(lambda text: None)
        return self.app.submit_task(f"network: {name} (~{seconds:.0f} s)", work)

    def _sizes(self, body: dict, max_assets: int = MAX_ASSETS) -> tuple:
        """(rows, assets) of the data a request will use, with the same defaults and bounds as ``_load`` (a malformed source falls back to a nominal size: ``_load`` then raises the real error)."""
        src = body.get("source", "simulated")
        if src == "simulated":
            return _num(body, "n_obs", 1200, 250, MAX_ROWS, integer=True), _num(body, "n_assets", 16, 6, max_assets, integer=True)
        if src == "platform":
            b = self._bundle()
            tickers, ft = body.get("tickers"), body.get("factor_tickers")
            n = len(tickers) if isinstance(tickers, list) and tickers else len(b.prices.columns)
            n = max(n - (len(ft) if isinstance(ft, list) else 0), 1)
            avail = max(len(b.prices) - 1, 150)
            return min(_num(body, "rows", min(avail, 2500), 150, MAX_ROWS, integer=True), avail), n
        raw = body.get("returns")
        if src == "user" and isinstance(raw, list) and raw and isinstance(raw[0], list):
            return len(raw), len(raw[0])
        return 1000, 10

    def _res_plan(self, body: dict, rows: int, default_model: str = "ts") -> tuple:
        """(model, window, step, seconds, valid rows) of the residual stage of a request."""
        model = _choice(body, "residual_model", RES_MODELS, default_model)
        window = _num(body, "ts_window", min(252, max(60, rows // 4)), 60, 1000, integer=True)
        step = _num(body, "ts_step", 21, 1, 252, integer=True)
        return model, window, step, (0 if model == "none" else window)

    def _base(self, body: dict, max_assets: int = MAX_ASSETS, default_model: str = "ts") -> tuple:
        rows, n = self._sizes(body, max_assets)
        scen = body.get("scenario")
        dm = "none" if scen in ("leadlag", "cointegration") else default_model
        model, window, step, lost = self._res_plan(body, rows, dm)
        load = (nc.K["load"] * rows + 1e-7 * rows * n) if body.get("source", "simulated") == "simulated" else 0.05
        return rows, n, nc.residual_seconds(model, rows, n, window, step), max(rows - lost, 0), model, load

    def _est_residuals(self, body: dict) -> float:
        rows, n, res, _, model, load = self._base(body)
        runs = 1 + (nc.K["audit_runs"] - 1 if _bool(body, "audit") and model != "none" else 0)
        return 0.1 + load + res * runs

    def _est_graph(self, body: dict) -> float:
        rows, n, res, _, _, load = self._base(body)
        kind = _choice(body, "type", GRAPH_TYPES, "partial_ols")
        return 0.1 + load + res + nc.graph_seconds(kind, n, _num(body, "n_subsamples", 30, 10, 60, integer=True)) + 0.3 * (kind == "glasso")

    def _est_dynamic(self, body: dict) -> float:
        rows, n, res, valid, _, load = self._base(body)
        kind = _choice(body, "type", DYN_TYPES, "partial_ols")
        window, step = _num(body, "window", 120, 40, 1000, integer=True), _num(body, "step", 10, 1, 250, integer=True)
        if kind == "tvgl_filtered":
            block = _num(body, "block", 40, 20, 250, integer=True)
            blocks = valid // block
            if blocks > 80:
                raise ApiError("too many blocks for a filtered TVGL run: use a larger block or fewer rows")
            lookback = _num(body, "lookback_blocks", 4, 2, 8, integer=True)
            return 0.1 + load + res + nc.tvgl_seconds(blocks, lookback, n) + nc.topology_seconds(blocks, n)
        n_graphs = (valid - window) // step + 1
        if n_graphs > 300 or (kind == "glasso_stable" and n_graphs > 40):
            raise ApiError(f"{n_graphs} graphs requested: raise the step (at most 300 graphs, 40 for stability selection)")
        per = nc.graph_seconds(kind, n)
        boot = _num(body, "n_boot", 30, 10, 80, integer=True) * per if _bool(body, "bootstrap") else 0.0
        return 0.1 + load + res + max(n_graphs, 0) * per + nc.topology_seconds(max(n_graphs, 0), n) + boot

    def _est_leadlag(self, body: dict) -> float:
        rows, n, res, valid, _, load = self._base(body, 20, "ts")
        w = min(valid, _num(body, "window", 750, 100, 3000, integer=True))
        if _choice(body, "method", ("lagged_correlation", "granger"), "lagged_correlation") == "granger":
            return 0.1 + load + res + nc.K["granger_pair_row"] * n * n * w * _num(body, "p", 1, 1, 5, integer=True)
        return 0.1 + load + res + nc.K["leadlag_row_n2"] * n * n * w * _num(body, "max_lag", 3, 1, 10, integer=True)

    def _est_asynchronous(self, body: dict) -> float:
        return 0.1 + _num(body, "n_rep", 20, 1, 60, integer=True) * (nc.K["async_tick"] * _num(body, "n_ticks", 2000, 200, 6000, integer=True) + nc.K["async_fine"] * _num(body, "n_fine", 20000, 5000, 40000, integer=True))

    def _est_cointegration(self, body: dict) -> float:
        rows, n, res, valid, _, load = self._base(body, MAX_COINT_ASSETS)
        window = _num(body, "window", 252, 60, 1500, integer=True)
        pairs = n * (n - 1) / 2.0
        return 0.1 + load + res + nc.K["eg_pair_row"] * window * pairs + (nc.K["johansen_edge"] * 30 if _bool(body, "johansen") else 0.0)

    def _est_signals(self, body: dict) -> float:
        rows, n, res, valid, _, load = self._base(body)
        window, hist = _num(body, "window", 120, 40, 600, integer=True), _num(body, "history", 250, 30, 1000, integer=True)
        sub = min(valid, hist + window + 80)
        step = _num(body, "step", 5, 1, 60, integer=True)
        n_graphs = max((sub - window) // step + 1, 1)
        kind = _choice(body, "type", ("partial_ols", "partial_lw", "glasso", "correlation"), "partial_ols")
        return (0.1 + load + res + n_graphs * nc.graph_seconds(kind, n) + sub * (3 * (nc.K["rv_row"] + nc.K["rv_row_n3"] * n ** 3) + nc.K["ou_row_asset"] * n * 2) + 4 * nc.K["centrality_graph_n3"] * n ** 3 + nc.topology_seconds(0, n))

    def _est_compare(self, body: dict) -> float:
        rows, n = self._sizes(body, 20)
        raw = body.get("strategies")
        names = [s for s in cp.ALL if s != "ml_gbm"] + (["ml_gbm"] if _bool(body, "include_gbm") else []) if raw is None else (list(dict.fromkeys(raw)) if isinstance(raw, list) and all(isinstance(x, str) and x in cp.ALL for x in raw) else None)
        if names is None:
            raise ApiError(f"strategies must be a list of {list(cp.ALL)}")
        cost = rows * n * len(names)
        if cost > COMPARE_BUDGET:
            raise ApiError(f"that comparison would take too long (rows x assets x strategies = {cost:,}, limit {COMPARE_BUDGET:,}): fewer rows, assets or strategies")
        n_boot = _num(body, "n_boot", 300, 100, 1000, integer=True)
        return (0.5 + (nc.K["load"] * rows if body.get("source", "simulated") == "simulated" else 0.05) + nc.residual_seconds("ts", rows, n, 252, 21) + nc.residual_seconds("pca", rows, n, 252, 21)
                + nc.strategy_seconds(names, rows, n) + 0.002 * n_boot * len(names) ** 0.5)

    def _est_recovery(self, body: dict) -> float:
        kind = _choice(body, "kind", ("partial", "leadlag", "cointegration"), "partial")
        n_obs, n = _num(body, "n_obs", 800, 150, 3000, integer=True), _num(body, "n_assets", 12, 6, 24, integer=True)
        n_rep = _num(body, "n_rep", 10, 3, 25, integer=True)
        if kind == "partial":
            method = _choice(body, "method", ("ols", "ledoit_wolf", "glasso", "glasso_stable", "correlation"), "ols")
            if method == "glasso_stable":
                n_rep = min(n_rep, 8)
            per = nc.graph_seconds({"ols": "partial_ols", "ledoit_wolf": "partial_lw", "glasso": "glasso", "glasso_stable": "glasso_stable", "correlation": "correlation"}[method], n, 20)
            per *= 5.0 if method == "glasso" else 1.0                                               # a glasso on a 24-asset sample takes about 0.25 s here
        elif kind == "leadlag":
            per = nc.K["leadlag_row_n2"] * n * n * n_obs * 4
        else:
            per = nc.K["eg_pair_row"] * min(n_obs, 400) * n * (n - 1) / 2.0
        return 0.1 + n_rep * (nc.K["load"] * n_obs + 1e-7 * n_obs * n + per + 0.003)

    def _est_similarity(self, body: dict) -> float:
        return 0.0

    def _est_gnn(self, body: dict) -> float:
        models = body.get("models") or ["mlp", "gcn", "gat", "gcn_wrong_graph"]
        n_models = len(models) if isinstance(models, list) else 4
        return 0.3 + nc.gnn_seconds(n_models, _num(body, "epochs", 80, 10, 150, integer=True), 0.7 * _num(body, "n_dates", 600, 200, 900, integer=True), _num(body, "n_assets", 14, 6, 20, integer=True), _num(body, "hidden", 16, 4, 32, integer=True))

    def _est_audit(self, body: dict) -> float:
        rows, n, res, valid, _, load = self._base(body, MAX_ASSETS, "ts")
        what = _choice(body, "construction", AUDIT_CONSTRUCTIONS, "relative_value")
        window = _num(body, "window", 100, 40, 400, integer=True)
        n_graphs = max((valid - window) // 10 + 1, 1)
        if what == "residuals":
            body_cost = 0.0
        elif what == "correlation_graph":
            body_cost = n_graphs * nc.graph_seconds("correlation", n)
        elif what == "partial_graph":
            body_cost = n_graphs * nc.graph_seconds("partial_ols", n)
        elif what == "relative_value":
            body_cost = n_graphs * nc.graph_seconds("partial_ols", n) + valid * 3 * (nc.K["rv_row"] + nc.K["rv_row_n3"] * n ** 3)
        elif what == "ou_scores":
            body_cost = valid * nc.K["ou_row_asset"] * n
        elif what == "leadlag_forecast":
            body_cost = valid * 6e-7 * n * n
        else:
            names = ["linear_factor", "pca_residual", "pairs", "net_partial_neighbour", "net_partial_conditional", "net_spillover"]
            body_cost = nc.strategy_seconds(names, rows, n) + nc.residual_seconds("pca", rows, n, 126, 21)
        return 0.2 + load + (res + body_cost) * nc.K["audit_runs"]

    # ------------------------------------------------------------------------------------------------------------------------------ data
    def _bundle(self):
        return self.app.builder.default_bundle()

    def _load(self, body: dict, min_assets: int = 6, max_assets: int = MAX_ASSETS) -> Data:
        src = body.get("source", "simulated")
        if src == "simulated":
            scen = _choice(body, "scenario", SCENARIOS, "network")
            n_obs = _num(body, "n_obs", 1200, 250, MAX_ROWS, integer=True)
            n_assets = _num(body, "n_assets", 16, 6, max_assets, integer=True)
            seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
            try:
                if scen == "leadlag":
                    s = sim.simulate_leadlag(n_obs, n_assets, None, 1.0, seed)
                    return Data(s["residuals"], None, "simulated", f"SIMULATED: {n_obs} days of {n_assets} residual series with planted lead-lag links (seed {seed})", {"truth_edges": s["true_edges"], "truth_lags": s["true_lags"], "label": s["label"], "residual_panel": True})
                if scen == "cointegration":
                    s = sim.simulate_cointegrated(n_obs, n_assets, None, 0.7, seed)
                    return Data(s["residuals"], None, "simulated", f"SIMULATED: {n_obs} days of {n_assets} residual series with planted cointegrated pairs (seed {seed})", {"truth_edges": s["true_edges"], "label": s["label"], "residual_panel": True})
                kappa = _num(body, "kappa", 0.0 if scen == "network" else 0.1 if scen == "reversion" else 0.3, 0.0, 0.9)
                s = sim.simulate_network_panel(n_obs=n_obs, n_assets=n_assets, n_factors=_num(body, "n_factors", 2, 0, 6, integer=True), density=_num(body, "density", 0.2, 0.02, 0.8), strength=_num(body, "strength", 0.6, 0.1, 2.0),
                                               kappa=kappa, tails=_choice(body, "tails", ("gaussian", "student"), "gaussian"), nu=_num(body, "nu", 5.0, 2.5, 100.0), seed=seed, dynamics="spillover" if scen == "spillover" else "reversion")
            except ValueError as error:
                raise ApiError(str(error)) from None
            fs = _choice(body, "factor_set", ("market", "true"), "market")
            fac = s["factors"] if fs == "true" and s["factors"].shape[1] else None
            return Data(s["returns"], fac, "simulated", s["label"] + f"; {n_obs} days, {n_assets} assets, seed {seed}; factors: " + ("the TRUE simulated factors (an oracle)" if fac is not None else "the equal-weight market only"),
                        {"truth_edges": s["true_adjacency"], "truth_precision": s["true_precision"], "label": s["label"]})
        if src == "platform":
            b = self._bundle()
            frame = b.prices.pct_change().iloc[1:]
            tickers = body.get("tickers") or list(frame.columns)
            if not isinstance(tickers, list):
                raise ApiError("tickers must be a list")
            tickers = [str(t).upper() for t in tickers]
            ft = body.get("factor_tickers") or []
            if not isinstance(ft, list):
                raise ApiError("factor_tickers must be a list")
            ft = [str(t).upper() for t in ft]
            missing = [t for t in tickers + ft if t not in frame.columns]
            if missing:
                raise ApiError(f"no bundled price file for {missing}; the offline platform data holds {sorted(frame.columns)}")
            tickers = [t for t in tickers if t not in ft]
            if not min_assets <= len(tickers) <= max_assets:
                raise ApiError(f"choose between {min_assets} and {max_assets} test assets (factor tickers are removed from the universe)")
            frame = frame[tickers + ft].dropna(how="any")
            rows = _num(body, "rows", min(len(frame), 2500), 150, MAX_ROWS, integer=True)
            frame = frame.iloc[-rows:]
            fac = frame[ft] if ft else None
            vol = None
            if getattr(b, "volume", None) is not None:
                v = (b.volume * b.prices).reindex(frame.index)[tickers]
                vol = v.rolling(60, min_periods=20).mean().shift(1)
            groups = {t: (b.group.get(t) or b.asset_class.get(t)) for t in tickers}
            return Data(frame[tickers], fac, "platform", f"daily returns of {', '.join(tickers)} from the platform's bundled price files, {frame.index[0].date()} to {frame.index[-1].date()} ({len(frame)} days, adjusted closes); "
                        + (f"factors: {', '.join(ft)}" if ft else "factors: the equal-weight market"), None, vol, groups)
        if src == "user":
            raw = body.get("returns")
            if not isinstance(raw, list) or not raw or not all(isinstance(r, list) for r in raw):
                raise ApiError("returns must be a list of rows (one list of numbers per date, oldest first)")
            if len(raw) > MAX_ROWS or len(raw[0]) > max_assets or len(raw) * len(raw[0]) > 120000:
                raise ApiError(f"at most {MAX_ROWS} rows and {max_assets} columns")
            try:
                x = np.array([[float(v) for v in r] for r in raw], dtype=float)
            except (TypeError, ValueError):
                raise ApiError("returns must contain only numbers") from None
            if x.ndim != 2 or x.shape[1] < min_assets or x.shape[0] < 100:
                raise ApiError(f"returns need at least 100 rows and {min_assets} columns of equal length")
            if not np.all(np.isfinite(x)):
                raise ApiError("returns contain a missing or infinite value; remove or fill it first")
            names = body.get("columns")
            names = [str(c) for c in names] if isinstance(names, list) and len(names) == x.shape[1] else [f"X{i + 1}" for i in range(x.shape[1])]
            idx = pd.bdate_range("2000-01-03", periods=len(x))
            return Data(pd.DataFrame(x, index=idx, columns=names), None, "user_file", f"your {x.shape[0]} x {x.shape[1]} returns matrix (dates are placeholders: business days from 2000-01-03; only the order matters)")
        raise ApiError("source must be simulated, platform or user")

    @staticmethod
    def _stub(kind: str, description: str) -> Data:
        """A data record with no returns, only a provenance label (similarity networks are not built from a return panel)."""
        part = {"simulated": "simulated", "platform": "platform", "user": "user_file", "none": "simulated"}[kind]
        d = Data(pd.DataFrame(), None, part, description)
        return d

    def _factors(self, d: Data) -> pd.DataFrame:
        return d.factors if d.factors is not None else cp.market_factor(d.returns)

    def _residuals(self, d: Data, body: dict) -> tuple:
        model = _choice(body, "residual_model", RES_MODELS, "none" if d.truth.get("residual_panel") else "ts")
        n = len(d.returns)
        window = _num(body, "ts_window", min(252, max(60, n // 4)), 60, 1000, integer=True)
        step = _num(body, "ts_step", 21, 1, 252, integer=True)
        info: dict = {"model": model}
        try:
            if model == "none":
                return d.returns, info, None
            if n <= window + 40:
                raise ApiError(f"{n} rows are too few for a residual window of {window}: use fewer window days or more rows")
            if model == "ts":
                est = _choice(body, "estimator", fm.ESTIMATORS, "ols")
                fac = self._factors(d)
                loo = "market" if "market" in fac.columns and np.allclose(fac["market"].to_numpy(), d.returns.mean(axis=1).to_numpy(), atol=1e-12, equal_nan=True) and est not in ("shrink", "vasicek") else None
                r = fm.rolling_ts_residuals(d.returns, fac, window, step, est, _num(body, "ridge", 0.0, 0.0, 10.0), _num(body, "shrink", 0.5, 0.0, 1.0), loo_column=loo)
                info["leave_one_out_market"] = loo is not None
                info.update({"estimator": est, "factors": r.factor_names, "window": window, "step": step})
                return r.residuals, info, r
            if model == "pca":
                k = body.get("pca_k", 3)
                k = k if k in ("bai_ng", "mp") else _num({"k": k}, "k", 3, 1, 10, integer=True)
                r = fm.rolling_pca_residuals(d.returns, k, window, step)
                info.update({"k": k if isinstance(k, str) else int(k), "k_used": [int(v) for v in r.k_used.unique()], "window": window, "step": step})
                return r.residuals, info, r
            fac = self._factors(d)
            loo = "market" if "market" in fac.columns and np.allclose(fac["market"].to_numpy(), d.returns.mean(axis=1).to_numpy(), atol=1e-12, equal_nan=True) else None
            ts = fm.rolling_ts_residuals(d.returns, fac, window, step, loo_column=loo)
            r = fm.cross_sectional_residuals(d.returns, ts.exposures(), ridge=_num(body, "ridge", 0.0, 0.0, 10.0))
            info.update({"exposures": "rolling time-series betas estimated before each date", "factors": ts.factor_names, "window": window, "step": step})
            return r.residuals, info, r
        except (fm.FactorModelError, gr.GraphError, ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None

    @staticmethod
    def _pos(index: pd.DatetimeIndex, body: dict, first_valid: int) -> int:
        """The row of ``as_of`` in ``index`` (the FULL residual frame, on every route): a whole number is a row (negative counts from the end), a string is a date (the last row on or before it)."""
        raw = body.get("as_of")
        if raw is None:
            return len(index) - 1
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            raise ApiError("as_of must be a row number or a date")
        if isinstance(raw, float) and (not np.isfinite(raw) or raw != int(raw)):
            raise ApiError("as_of must be a whole row number or a date")
        try:
            pos = int(raw) if isinstance(raw, (int, float)) else int(index.searchsorted(utc_clock_timestamp(raw, "as_of", ApiError), side="right") - 1)
        except (ValueError, TypeError):
            raise ApiError("as_of must be a row number or a date") from None
        if pos < 0:
            pos += len(index)
        if not first_valid <= pos < len(index):
            raise ApiError(f"as_of is outside the rows with a residual ({index[first_valid].date()} to {index[-1].date()})")
        return pos

    def _envelope(self, kind: str, d: Data | None, out: dict, notes: list, warnings: list | None = None, as_of=None) -> dict:
        part = d.part if d is not None else "simulated"
        body = {**out, "source_description": d.description if d is not None else "simulated", "data_kind": d.data_kind if d is not None else "synthetic"}
        for reserved in ("notes", "warnings", "source", "sources", "kind", "as_of"):
            if reserved in body:
                body[f"method_{reserved}"] = body.pop(reserved)
        return clean(common.envelope(kind, body, {"network": part}, warnings or [], as_of, notes))

    # ------------------------------------------------------------------------------------------------------------------------------ graph helpers
    @staticmethod
    def _graph_payload(g: gr.Graph, truth: np.ndarray | None = None, max_edges: int = 300) -> dict:
        iu, ju = np.where(np.triu(g.edges, 1))
        order = np.argsort(-g.weights[iu, ju])[:max_edges]
        edges = [{"source": g.names[iu[k]], "target": g.names[ju[k]], "weight": float(g.signed[iu[k], ju[k]]), "p_value": None if g.pvalues is None else float(g.pvalues[iu[k], ju[k]])} for k in order]
        cen = sg.centrality(g.weights, g.edges)
        out = {"nodes": g.names, "edges": edges, "n_edges": g.n_edges, "density": g.density, "method": g.method, "n_obs": g.n_obs, "adjacency": g.signed,
               "centrality": [{"asset": n, **{k: float(cen[k].iloc[i]) for k in cen.columns}} for i, n in enumerate(g.names)],
               "parameters": {k: v for k, v in g.info.items() if isinstance(v, (int, float, str, bool, type(None)))}}
        if truth is not None:
            sc = np.abs(g.signed) + g.weights
            out["recovery"] = sim.recovery_metrics(truth, g.edges, sc)
        return out

    @staticmethod
    def _builder(kind: str, body: dict):
        q = _num(body, "q", 0.05, 0.001, 0.5)
        fdr = _choice(body, "fdr", ("bh", "by"), "bh")
        mn = _num(body, "min_abs", 0.05, 0.0, 0.9)
        if kind == "correlation":
            return gr.correlation_builder(q=q, fdr=fdr, min_abs=mn, halflife=_num(body, "halflife", None, 5, 500))
        if kind == "partial_ols":
            return gr.partial_builder(method="ols", q=q, fdr=fdr, min_abs=mn)
        if kind == "partial_lw":
            return gr.partial_builder(method="ledoit_wolf", min_abs=_num(body, "min_abs", 0.1, 0.0, 0.9))
        if kind == "glasso":
            return gr.partial_builder(method="glasso", alpha=_num(body, "alpha", 0.15, 0.001, 0.9))
        if kind == "glasso_stable":
            return gr.partial_builder(method="glasso_stable", alpha=_num(body, "alpha", 0.15, 0.001, 0.9), threshold=_num(body, "threshold", 0.7, 0.55, 1.0), n_subsamples=_num(body, "n_subsamples", 30, 10, 60, integer=True))
        raise ApiError(f"unknown graph type {kind!r}")

    # ------------------------------------------------------------------------------------------------------------------------------ routes
    def catalog(self, q: dict | None = None) -> dict:
        try:
            tickers = sorted(self._bundle().prices.columns)
        except Exception:                                                             # no bundled data in this checkout: the other sources still work
            tickers = []
        return clean({"sources": ["simulated", "platform", "user"], "platform_tickers": tickers, "scenarios": list(SCENARIOS), "residual_models": list(RES_MODELS), "estimators": list(fm.ESTIMATORS),
                      "graph_types": list(GRAPH_TYPES), "dynamic_types": list(DYN_TYPES), "strategies": [{"name": k, "label": cp.LABELS[k], "family": "network" if k.startswith("net_") else "benchmark"} for k in cp.ALL],
                      "references": REFERENCES, "blocked": BLOCKED, "limits": {"rows": MAX_ROWS, "assets": MAX_ASSETS, "cointegration_assets": MAX_COINT_ASSETS, "compare_budget": COMPARE_BUDGET, "sync_seconds": nc.SYNC_SECONDS, "job_seconds": nc.JOB_SECONDS},
                      "defaults": asdict_cfg(),
                      "notes": ["Every network is built from information up to and including its date; the audit tab rewrites the future to prove it for each construction.",
                                "Simulated results show recovery of a planted structure, not performance on markets. No result here is an alpha claim.",
                                "The platform holds 15 daily ETFs: a small universe in which network effects are weak and costs matter; stock-level evidence needs a stock panel the platform does not bundle.",
                                "A prediction-test edge is association, not causation.",
                                f"A request estimated at more than {nc.SYNC_SECONDS:g} s runs as a background job (the reply is {{job: id}}, polled at /api/job/<id>; the page does this for you); one estimated at more than {nc.JOB_SECONDS:g} s is refused with the reason."]})

    def _run_residuals(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | RES_KEYS | {"audit"}, "/api/network/residuals")
        d = self._load(body, 5)
        res, info, obj = self._residuals(d, body)
        valid = res.dropna(how="all")
        r = d.returns.loc[valid.index]
        removed = (1.0 - res.loc[valid.index].var() / r.var()).clip(lower=-1, upper=1)
        off = ~np.eye(res.shape[1], dtype=bool)
        cr = np.nanmean(np.abs(np.corrcoef(r.dropna().to_numpy(), rowvar=False)[off]))
        rr = res.loc[valid.index].dropna()
        cres = np.nanmean(np.abs(np.corrcoef(rr.to_numpy(), rowvar=False)[off])) if len(rr) > 10 else float("nan")
        out = {"assets": list(res.columns), "model": info["model"], "details": info, "first_residual_date": str(valid.index[0].date()) if len(valid) else None, "n_residual_rows": int(len(valid)),
               "variance_removed": {c: float(removed[c]) for c in res.columns}, "mean_variance_removed": float(removed.mean()), "mean_abs_correlation_returns": float(cr), "mean_abs_correlation_residuals": float(cres),
               "residual_tail": {"dates": [str(i.date()) for i in valid.index[-120:]], "series": {c: valid[c].iloc[-120:].tolist() for c in list(res.columns)[:6]}}}
        if hasattr(obj, "coefficients") and obj is not None:
            B = obj.betas_at(len(res) - 1)
            out["latest_betas"] = {"rows": list(B.index), "columns": list(B.columns), "values": B.to_numpy()}
        if _bool(body, "audit"):
            cut = d.returns.index[int(len(d.returns) * 0.7)]
            data = {"r": d.returns} if d.factors is None else {"r": d.returns, "f": d.factors}          # the default market factor is a function of the returns: derive it INSIDE the construction
            b2 = dict(body)
            def build(x):
                dd = Data(x["r"], x.get("f"), d.part, "", d.truth)
                return self._residuals(dd, b2)[0]
            out["pit_audit"] = pit.rewrite_future_check(build, data, cut) if info["model"] != "none" else {"passed": True, "reason": "no residual stage: the returns are used as given"}
        warnings = []
        if info["model"] == "pca":
            warnings.append("PCA residuals have a rank-deficient correlation matrix: use glasso / Ledoit-Wolf partial correlations on them, not OLS.")
        return self._envelope("network_residuals", d, out, ["Betas use only rows before each block; the residual of a date uses that date's own return and factors (known at its close)."], warnings)

    def _run_graph(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | RES_KEYS | {"type", "window", "q", "fdr", "min_abs", "alpha", "threshold", "n_subsamples", "halflife", "seed"}, "/api/network/graph")
        d = self._load(body, 5)
        res, info, _ = self._residuals(d, body)
        kind = _choice(body, "type", GRAPH_TYPES, "partial_ols")
        window = _num(body, "window", 120, 40, 1500, integer=True)
        first = int(np.argmax(res.notna().all(axis=1).to_numpy())) if res.notna().all(axis=1).any() else None
        if first is None:
            raise ApiError("no row has a residual for every asset: lower the residual window or use fewer rows")
        pos = self._pos(res.index, body, first + window - 1)
        win = res.iloc[pos - window + 1:pos + 1]
        try:
            g = self._builder(kind, body)(win.to_numpy(), list(res.columns))
        except (gr.GraphError, ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        out = {**self._graph_payload(g, d.truth.get("truth_edges")), "type": kind, "window_start": str(win.index[0].date()), "window_end": str(win.index[-1].date()), "residuals": info}
        warnings = []
        if kind != "correlation" and info["model"] == "pca" and kind == "partial_ols":
            warnings.append("PCA residuals are rank deficient")
        return self._envelope("network_graph", d, out, ["The graph at a date uses the window of residuals ending on that date, nothing later.", "Edge = statistical dependence in the window (conditional dependence for partial correlation); it is not causation."], warnings)

    def _run_dynamic(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | RES_KEYS | {"type", "window", "step", "q", "fdr", "min_abs", "alpha", "threshold", "n_subsamples", "halflife", "block", "lam", "beta", "lookback_blocks", "bootstrap", "n_boot", "seed"}, "/api/network/dynamic")
        d = self._load(body, 5)
        res, info, _ = self._residuals(d, body)
        kind = _choice(body, "type", DYN_TYPES, "partial_ols")
        window = _num(body, "window", 120, 40, 1000, integer=True)
        step = _num(body, "step", 10, 1, 250, integer=True)
        res = res.dropna(how="all")
        try:
            if kind == "tvgl_filtered":
                block = _num(body, "block", 40, 20, 250, integer=True)
                if len(res) // block > 80:
                    raise ApiError("too many blocks for a filtered TVGL run: use a larger block or fewer rows")
                full = res.dropna(axis=1)
                series = gr.tvgl_filtered_graphs(full, block, _num(body, "lam", 0.08, 0.005, 0.5), _num(body, "beta", 0.3, 0.0, 5.0), _num(body, "lookback_blocks", 4, 2, 8, integer=True))
            else:
                n_graphs = (len(res) - window) // step + 1
                if n_graphs > 300 or (kind == "glasso_stable" and n_graphs > 40):
                    raise ApiError(f"{n_graphs} graphs requested: raise the step (at most 300 graphs, 40 for stability selection)")
                series = gr.dynamic_graphs(res, self._builder(kind, body), window, step)
            rep = tp.topology_report(series, 3)
        except (gr.GraphError, ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        fr = rep["edge_frequency"]
        names = series.names
        iu, ju = np.where(np.triu(fr > 0, 1))
        top = sorted(((float(fr[i, j]), names[i], names[j]) for i, j in zip(iu, ju)), reverse=True)[:25]
        sp = rep["spectral"]
        out = {"type": kind, "nodes": names, "dates": [str(x.date()) for x in series.dates], "density": rep["density"].tolist(), "jaccard": {"dates": [str(x.date()) for x in rep["jaccard_lag1"].index], "values": rep["jaccard_lag1"].tolist(),
               "random_expectation": rep["jaccard_random_expectation"].tolist()}, "mean_jaccard": rep["mean_jaccard"], "mean_random_jaccard": rep["mean_random_jaccard"], "excess_over_random": rep["jaccard_excess_over_random"],
               "spectral": {"dates": [str(x.date()) for x in sp.index], "overlap": sp["leading_subspace_overlap"].tolist(), "laplacian_distance": sp["laplacian_spectrum_distance"].tolist(), "spectral_radius": sp["spectral_radius"].tolist()},
               "persistence": rep["persistence"], "top_persistent_edges": [{"source": a, "target": b, "frequency": f} for f, a, b in top], "break_dates": rep["break_dates"], "break_rule": rep["break_rule"],
               "edge_frequency": fr, "n_graphs": len(series.graphs), "residuals": info}
        if d.truth.get("truth_edges") is not None:
            out["recovery_of_last_graph"] = sim.recovery_metrics(d.truth["truth_edges"], series.graphs[-1].edges, series.graphs[-1].weights)
        if _bool(body, "bootstrap") and kind != "tvgl_filtered":
            win = res.dropna(axis=1).iloc[-window:]
            bt = tp.bootstrap_edge_stability(win.to_numpy(), self._builder(kind, body), list(win.columns), _num(body, "n_boot", 30, 10, 80, integer=True), 10, _num(body, "seed", 0, 0, 10 ** 6, integer=True))
            out["bootstrap"] = {k: v for k, v in bt.items() if k not in ("base_edges",)}
        notes = ["A graph stamped t uses rows up to and including t." if kind != "tvgl_filtered" else "TVGL here is the FILTERED version: each graph comes from a run over blocks up to its date (the smoother borrows from later blocks and is not point in time).",
                 "Jaccard similarity is compared with the value two independent random graphs of the same density would have."]
        return self._envelope("network_dynamic", d, out, notes)

    def _run_leadlag(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | RES_KEYS | {"method", "max_lag", "p", "q", "fdr", "window"}, "/api/network/leadlag")
        d = self._load(body, 4, 20)
        res, info, _ = self._residuals(d, body)
        method = _choice(body, "method", ("lagged_correlation", "granger"), "lagged_correlation")
        win = res.dropna(how="any")
        win = win.iloc[-_num(body, "window", 750, 100, 3000, integer=True):]
        if len(win) < 100:
            raise ApiError("fewer than 100 complete residual rows")
        q, fdr = _num(body, "q", 0.05, 0.001, 0.5), _choice(body, "fdr", ("by", "bh"), "by")
        try:
            g = ll.lead_lag_network(win.to_numpy(), list(win.columns), _num(body, "max_lag", 3, 1, 10, integer=True), q, fdr) if method == "lagged_correlation" else ll.granger_network(win.to_numpy(), list(win.columns), _num(body, "p", 1, 1, 5, integer=True), q, fdr)
        except (gr.GraphError, ValueError) as error:
            raise ApiError(str(error)) from None
        iu, ju = np.where(g.edges)
        edges = sorted(({"source": g.names[i], "target": g.names[j], "lag": int(g.lags[i, j]), "weight": float(g.signed[i, j]), "p_value": float(g.pvalues[i, j])} for i, j in zip(iu, ju)), key=lambda e: -abs(e["weight"]))[:300]
        out = {"method": g.method, "nodes": g.names, "edges": edges, "n_edges": g.n_edges, "leader_score": g.leader_score().to_dict(), "n_obs": int(len(win)), "parameters": g.info, "residuals": info}
        if d.truth.get("truth_edges") is not None and d.truth["truth_edges"].shape == g.edges.shape:
            out["recovery"] = sim.recovery_metrics(d.truth["truth_edges"], g.edges, g.weights, directed=True)
        return self._envelope("network_leadlag", d, out, ["i -> j: the past of i helps predict j after FDR control over all ordered pairs. Prediction/association, not causation; a common driver reaching i first gives the same edge.",
                                                          "Daily bars that close together are synchronous; for assets with different close times or stale prices part of a lag is non-synchronous trading, not information flow."])

    def _run_asynchronous(self, body: dict) -> dict:
        _only(body, {"theta", "rho", "n_ticks", "n_fine", "seed", "n_rep"}, "/api/network/asynchronous")
        theta = _num(body, "theta", 0.04, 0.0, 0.2)
        rho = _num(body, "rho", 0.6, -0.95, 0.95)
        n_ticks = _num(body, "n_ticks", 2000, 200, 6000, integer=True)
        n_fine = _num(body, "n_fine", 20000, 5000, 40000, integer=True)
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        n_rep = _num(body, "n_rep", 20, 1, 60, integer=True)
        rng = np.random.default_rng(seed)
        dt = 1.0 / n_fine
        t = np.linspace(0, 1, n_fine + 1)
        shift = int(round(theta * n_fine))
        hy, pt, est = [], [], []
        curve = None
        shifts = np.arange(-0.1, 0.1001, 0.005)
        for r in range(n_rep):
            z = rng.normal(size=(n_fine, 2))
            W = np.r_[0.0, np.cumsum(z[:, 0])] * np.sqrt(dt)
            V = np.r_[0.0, np.cumsum(rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1])] * np.sqrt(dt)
            ix = np.unique(np.r_[0, np.sort(rng.choice(np.arange(1, n_fine + 1), n_ticks, replace=False))])
            iy = np.unique(np.r_[0, np.sort(rng.choice(np.arange(1, n_fine + 1), n_ticks, replace=False))])
            hy.append(ll.hayashi_yoshida(t[ix], W[ix], t[iy], V[iy]))
            pt.append(ll.previous_tick_covariance(t[ix], W[ix], t[iy], V[iy], np.linspace(0, 1, 301)))
            Y = np.r_[np.zeros(shift), W[:n_fine + 1 - shift]] * 0.9 + 0.3 * V                      # Y lags X by theta
            c = ll.hy_lead_lag(t[ix], W[ix], t[iy], Y[iy], shifts)
            est.append(c["theta_hat"])
            if curve is None:
                curve = c
        hy, pt, est = np.array(hy), np.array(pt), np.array(est)
        out = {"truth": {"covariance": rho, "lead_lag": theta}, "hayashi_yoshida": {"mean": float(hy.mean()), "sd": float(hy.std(ddof=1)) if n_rep > 1 else None}, "previous_tick": {"mean": float(pt.mean()), "sd": float(pt.std(ddof=1)) if n_rep > 1 else None},
               "lead_lag": {"estimates": est.tolist(), "mean": float(est.mean()), "share_within_0.011": float(np.mean(np.abs(est - theta) <= 0.011))}, "contrast": {"shifts": curve["shifts"], "values": curve["contrast"]}, "n_rep": n_rep, "ticks_per_series": n_ticks}
        return self._envelope("network_asynchronous", None, out, ["SIMULATED: two Brownian motions observed at independent random times. Hayashi-Yoshida needs no synchronisation; previous-tick sampling on a fine grid is biased towards zero (Epps effect).",
                                                                  "The platform holds no tick data: this estimator cannot be applied to the bundled daily prices.", "The contrast is a normalised variant of the published one."],
                              ["Synthetic: no claim about markets."])

    def _run_cointegration(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | RES_KEYS | {"window", "q", "fdr", "johansen"}, "/api/network/cointegration")
        d = self._load(body, 4, MAX_COINT_ASSETS)
        res, info, _ = self._residuals(d, body)
        window = _num(body, "window", 252, 60, 1500, integer=True)
        res = res.dropna(axis=1, how="all")
        first = int(np.argmax(res.notna().all(axis=1).to_numpy())) if res.notna().all(axis=1).any() else None
        if first is None:
            raise ApiError("no row has a residual for every asset")
        pos = self._pos(res.index, body, first + window - 1)
        win = res.iloc[pos - window + 1:pos + 1]
        try:
            g = co.cointegration_graph(co.cumulative_levels(win.to_numpy()), list(win.columns), _num(body, "q", 0.05, 0.001, 0.5), _choice(body, "fdr", ("bh", "by"), "bh"))
        except (gr.GraphError, ValueError) as error:
            raise ApiError(str(error)) from None
        lev = co.cumulative_levels(win.to_numpy())
        iu, ju = np.where(np.triu(g.edges, 1))
        rows = []
        for i, j in zip(iu, ju):
            row = {"source": g.names[i], "target": g.names[j], "p_value": float(g.pvalues[i, j]), "hedge": float(g.info["hedge"][i, j]), "half_life": float(g.info["half_life"][i, j]), "statistic": float(g.info["statistic"][i, j]),
                   "dependent": g.names[int(g.info["dependent"][i, j])]}
            if _bool(body, "johansen") and len(rows) < 30:
                try:
                    row["johansen_rank_95"] = co.johansen_pair(lev[:, i], lev[:, j])["rank"]
                except Exception as error:                                              # noqa: BLE001 - reported per pair
                    row["johansen_error"] = str(error)[:80]
            rows.append(row)
        rows.sort(key=lambda r: r["p_value"])
        crit = co.engle_granger(lev[:, 0], lev[:, 1])["critical_values"]
        out = {"nodes": g.names, "edges": rows[:300], "n_edges": g.n_edges, "n_pairs_tested": g.info["n_pairs_tested"], "window_start": str(win.index[0].date()), "window_end": str(win.index[-1].date()), "engle_granger_critical_values": crit,
               "adjacency": g.weights, "residuals": info}
        if d.truth.get("truth_edges") is not None and d.truth["truth_edges"].shape == g.edges.shape:
            out["recovery"] = sim.recovery_metrics(d.truth["truth_edges"], g.edges, g.weights)
        return self._envelope("network_cointegration", d, out, ["Cumulative residuals over the window; Engle-Granger with MacKinnon critical values that account for the estimated hedge ratio; both orientations tested (p x 2); FDR over pairs.",
                                                                "Cointegration in one window is no promise about the next: see the topology tab for how persistent edges are."])

    def _run_signals(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | RES_KEYS | {"type", "window", "step", "q", "fdr", "min_abs", "alpha", "horizon", "vol_window", "lam", "contagion_alpha", "hops", "asset", "history"}, "/api/network/signals")
        asset_req = body.get("asset")
        if asset_req is not None and not isinstance(asset_req, str):
            raise ApiError("asset must be the name of one asset")
        d = self._load(body, 6)
        res, info, _ = self._residuals(d, body)
        kind = _choice(body, "type", ("partial_ols", "partial_lw", "glasso", "correlation"), "partial_ols")
        window, horizon = _num(body, "window", 120, 40, 600, integer=True), _num(body, "horizon", 5, 1, 63, integer=True)
        hist = _num(body, "history", 250, 30, 1000, integer=True)
        if not res.notna().any().any():
            raise ApiError("no row has a residual: lower the residual window or use more rows")
        first = int(np.argmax(res.notna().any(axis=1).to_numpy()))
        pos = self._pos(res.index, body, first)                                                    # a row of the FULL residual frame, as on /graph and /cointegration
        res = res.iloc[first:pos + 1]
        sub = res.iloc[max(0, len(res) - 1 - hist - window - 80):].dropna(axis=1)
        if len(sub) < window + 40:
            raise ApiError("too few residual rows before as_of for this window")
        try:
            series = gr.dynamic_graphs(sub, self._builder(kind, body), window, _num(body, "step", 5, 1, 60, integer=True))
            state = sg.residual_state(sub, horizon, _num(body, "vol_window", 60, 20, 250, integer=True))
            modes = ["neighbour", "laplacian"] + (["conditional"] if series.graphs[-1].precision is not None else [])
            rv = {m: sg.relative_value_scores(state, series, m, _num(body, "lam", 1.0, 0.0, 100.0)) for m in modes}
            ou = sg.ou_scores(sub, 60)
            cont = sg.contagion_factor(state, series, _num(body, "contagion_alpha", 0.5, 0.0, 0.95), _num(body, "hops", 3, 1, 6, integer=True))
            cent = {k: sg.centrality_panel(series, sub.index[-1:], k).iloc[-1] for k in ("degree", "strength", "eigenvector", "pagerank")}
        except (gr.GraphError, ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        last = sub.index[-1]
        table = [{"asset": a, "state": float(state.loc[last, a]) if np.isfinite(state.loc[last, a]) else None, **{f"score_{m}": float(rv[m].loc[last, a]) if np.isfinite(rv[m].loc[last, a]) else None for m in modes},
                  "ou_s_score": float(ou["s_score"].loc[last, a]) if np.isfinite(ou["s_score"].loc[last, a]) else None, "ou_half_life": float(ou["half_life"].loc[last, a]) if np.isfinite(ou["half_life"].loc[last, a]) else None,
                  "contagion": float(cont.loc[last, a]) if np.isfinite(cont.loc[last, a]) else None, **{k: float(v[a]) for k, v in cent.items()}} for a in sub.columns]
        asset = asset_req if asset_req in sub.columns else sub.columns[0]
        h = sub.index[-min(hist, len(sub)):]
        out = {"modes": modes, "table": table, "asset": asset, "history": {"dates": [str(x.date()) for x in h], "state": state.loc[h, asset].tolist(), **{f"score_{m}": rv[m].loc[h, asset].tolist() for m in modes},
               "ou_s_score": ou["s_score"].loc[h, asset].tolist()}, "convention": "score > 0: expected to rise (long); the hypothesis is reversion towards the neighbour-implied level", "graph_density": series.graphs[-1].density, "residuals": info}
        return self._envelope("network_signals", d, out, ["Scores at a date use the graph stamped on or before it and the state at that date.", "Centrality and contagion are characteristics of the graph / neighbours' shocks, not return forecasts."], as_of=last)

    def _run_compare(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | {"strategies", "cost_bps", "signal_lag", "network_residuals", "window", "step", "horizon", "q", "fdr", "pca_k", "n_boot", "seed", "include_gbm"}, "/api/network/compare")
        d = self._load(body, 8, 20)
        raw = body.get("strategies")
        if raw is None:
            strategies = [s for s in cp.ALL if s != "ml_gbm"] + (["ml_gbm"] if _bool(body, "include_gbm") else [])
        elif isinstance(raw, list) and 1 <= len(raw) <= len(cp.ALL) and all(isinstance(s, str) and s in cp.ALL for s in raw):
            strategies = list(dict.fromkeys(raw))
        else:
            raise ApiError(f"strategies must be a list of {list(cp.ALL)}")
        cost = len(d.returns) * d.returns.shape[1] * len(strategies)
        if cost > COMPARE_BUDGET:
            raise ApiError(f"that comparison would take too long (rows x assets x strategies = {cost:,}, limit {COMPARE_BUDGET:,}): fewer rows, assets or strategies")
        pk = body.get("pca_k", 3)
        cfg = cp.HarnessConfig(window=_num(body, "window", 120, 60, 500, integer=True), step=_num(body, "step", 5, 1, 63, integer=True), horizon=_num(body, "horizon", 5, 1, 21, integer=True), q=_num(body, "q", 0.05, 0.001, 0.5),
                               fdr=_choice(body, "fdr", ("bh", "by"), "bh"), cost_bps=_num(body, "cost_bps", 5.0, 0.0, 200.0), signal_lag=_num(body, "signal_lag", 1, 0, 2, integer=True),
                               network_residuals=_choice(body, "network_residuals", ("ts", "pca"), "pca"), pca_k=pk if pk in ("bai_ng", "mp") else _num({"k": pk}, "k", 3, 1, 8, integer=True),
                               n_boot=_num(body, "n_boot", 300, 100, 1000, integer=True), seed=_num(body, "seed", 7, 0, 10 ** 6, integer=True))
        if len(d.returns) < cfg.ts_window + cfg.window + 100:
            raise ApiError(f"at least {cfg.ts_window + cfg.window + 100} rows are needed for these windows (have {len(d.returns)})")
        adv = d.volume
        try:
            out = cp.run_harness(d.returns, d.factors, strategies, cfg, adv)
        except (gr.GraphError, fm.FactorModelError, ValueError, np.linalg.LinAlgError) as error:
            raise ApiError(str(error)) from None
        rows = []
        for k, r in out["rows"].items():
            ia = r.get("incremental_alpha_vs_benchmarks") or {}
            rows.append({"strategy": k, "label": r["label"], "family": r["family"], "net_sharpe": r["net_sharpe"], "gross_sharpe": r["gross_sharpe"], "net_sharpe_lag0": r["net_sharpe_lag0"], "net_ann_return": r["net_ann_return"], "ann_vol": r["ann_vol"],
                         "max_drawdown": r["max_drawdown"], "annual_turnover": r["annual_turnover"], "cost_drag_ann": r["cost_drag_ann"], "ic": r["rank_ic_next_day"].get("mean"), "ic_t": r["rank_ic_next_day"].get("t"),
                         "alpha_vs_benchmarks": ia.get("alpha_annualised"), "alpha_t": ia.get("t"), "alpha_p": ia.get("p_value"), "mean_abs_book_beta": r["factor_neutrality"].get("mean_abs_book_beta"),
                         "factor_alpha_t": r["factor_neutrality"].get("alpha_t"), "capacity": r["capacity"].get("capacity"), "capacity_note": r["capacity"].get("reason"), "cost_sensitivity": r["cost_sensitivity"]})
        mat = out["streams"]
        thin = max(1, len(mat) // 400)
        cum = (1 + mat).cumprod().iloc[::thin]
        ev = out["evidence"]
        verdict = []
        if ev:
            nrej = ev["sequential"]["e_bh"]["n_rejected"]
            verdict.append(f"Sequential e-BH over all {ev['n_candidates']} candidates rejected {nrej} at FDR 5%." if nrej else f"Sequential e-BH over all {ev['n_candidates']} candidates rejected none: no candidate shows net skill after costs on this sample.")
            dsr = ev["fixed_sample"].get("deflated_sharpe_best")
            if dsr:
                verdict.append(f"Deflated Sharpe probability of the best candidate ({ev['best_by_mean']}): {dsr['probability']:.2f}.")
            pbo = ev["fixed_sample"].get("pbo_cscv")
            if pbo:
                verdict.append(f"Probability of backtest overfitting (CSCV): {pbo.get('pbo', float('nan')):.2f}.")
        body_out = {"rows": rows, "evidence": ev, "verdict": verdict, "curves": {"dates": [str(x.date()) for x in cum.index], "series": {c: cum[c].tolist() for c in cum.columns}}, "config": out["config"], "notes_by_strategy": out["notes"],
                    "execution": f"weights decided at the close of t are held from t + {cfg.signal_lag} (platform BacktestEngine), linear cost {cfg.cost_bps:g} bp per unit turnover, unit gross, dollar neutral"}
        warnings = [v["warning"] for v in out["notes"].values() if isinstance(v, dict) and v.get("warning")]
        if d.part == "simulated":
            warnings.append("SIMULATED data: a planted structure, not a market. Positive results here show the harness can see planted structure; they are not evidence of alpha.")
        if d.part == "platform":
            warnings.append("HISTORICAL backtest on 15 bundled ETFs: small universe, one history, many candidates compared, configuration chosen by you. Not evidence of alpha without the evidence block and a prospective test.")
        return self._envelope("network_compare", d, body_out, ["Capacity needs volumes: shown for platform data, n/a for simulated and pasted returns.", "Each network graph is built on the residuals named in the configuration; benchmarks use their own residual models."], warnings)

    def _run_recovery(self, body: dict) -> dict:
        _only(body, {"method", "n_obs", "n_assets", "density", "strength", "n_rep", "seed", "alpha", "q", "tails", "nu", "kind"}, "/api/network/recovery")
        kind = _choice(body, "kind", ("partial", "leadlag", "cointegration"), "partial")
        n_obs = _num(body, "n_obs", 800, 150, 3000, integer=True)
        n_assets = _num(body, "n_assets", 12, 6, 24, integer=True)
        n_rep = _num(body, "n_rep", 10, 3, 25, integer=True)
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        q = _num(body, "q", 0.05, 0.001, 0.3)
        if kind == "partial":
            method = _choice(body, "method", ("ols", "ledoit_wolf", "glasso", "glasso_stable", "correlation"), "ols")
            if method == "glasso_stable":
                n_rep = min(n_rep, 8)
            density, strength = _num(body, "density", 0.2, 0.03, 0.6), _num(body, "strength", 0.6, 0.2, 2.0)
            tails, nu = _choice(body, "tails", ("gaussian", "student"), "gaussian"), _num(body, "nu", 5.0, 2.5, 100.0)
            alpha = _num(body, "alpha", 0.1, 0.005, 0.8)

            def one(s):
                p = sim.simulate_network_panel(n_obs=n_obs, n_assets=n_assets, n_factors=0, density=density, strength=strength, tails=tails, nu=nu, seed=s)
                x = p["returns"].to_numpy()
                if method == "correlation":
                    g = gr.correlation_graph(x, p["names"], q=q)
                elif method == "ols":
                    g = gr.partial_correlation_graph(x, p["names"], "ols", q=q, min_abs=0.0)
                elif method == "ledoit_wolf":
                    g = gr.partial_correlation_graph(x, p["names"], "ledoit_wolf", min_abs=0.1)
                elif method == "glasso":
                    g = gr.partial_correlation_graph(x, p["names"], "glasso", alpha=alpha)
                else:
                    g = gr.partial_correlation_graph(x, p["names"], "glasso_stable", alpha=alpha, threshold=0.8, n_subsamples=20, seed=s)
                return p["true_adjacency"], g.edges, np.abs(g.signed) + g.weights
            label, directed = f"partial-correlation network, method {method}", False
        elif kind == "leadlag":
            def one(s):
                p = sim.simulate_leadlag(n_obs, n_assets, None, 1.0, s)
                g = ll.lead_lag_network(p["residuals"].to_numpy(), q=q, max_lag=4)
                return p["true_edges"], g.edges, g.weights
            label, directed = "lead-lag network (3 planted links)", True
        else:
            def one(s):
                p = sim.simulate_cointegrated(min(n_obs, 400), n_assets, None, 0.7, s)
                g = co.cointegration_graph(co.cumulative_levels(p["residuals"].to_numpy()), q=q)
                return p["true_edges"], g.edges, g.weights
            label, directed = "cointegration network (3 planted pairs)", False
        try:
            out = sim.recovery_study(one, n_rep, seed, directed)
        except (gr.GraphError, ValueError) as error:
            raise ApiError(str(error)) from None
        return self._envelope("network_recovery", None, {**out, "what": label, "settings": {"n_obs": n_obs, "n_assets": n_assets, "n_rep": n_rep, "q": q, "seed": seed}}, ["SIMULATED: the true network is planted, so precision, recall and AUC are exact. Intervals are over replications (t) and pooled edges (Wilson).",
                                                                                                                                     "Recovery of a planted network says nothing about whether a market network exists or is tradable."], ["Synthetic: no claim about markets."])

    def _run_similarity(self, body: dict) -> dict:
        _only(body, {"kind", "source", "levels", "level_weights", "table", "k", "kernel", "relations", "n_assets", "seed", "clusters"}, "/api/network/similarity")
        kind = _choice(body, "kind", ("labels", "fundamental", "supply_chain"), "labels")
        if kind == "labels":
            src = _choice(body, "source", ("platform", "user"), "platform")
            if src == "platform":
                b = self._bundle()
                levels = {"group": {t: b.group.get(t) for t in b.assets}, "asset_class": {t: b.asset_class.get(t) for t in b.assets}}
                names, label = list(b.assets), "the platform's ETF universe: group and asset class (current classification from config/universe.yaml, not point in time)"
            else:
                levels = body.get("levels")
                if not isinstance(levels, dict) or not levels or not all(isinstance(v, dict) for v in levels.values()):
                    raise ApiError("levels must be an object {level: {asset: label}} from the finest level to the coarsest")
                names, label = sorted(set().union(*[set(map(str, v)) for v in levels.values()])), "your labels (their dates of effect are your responsibility)"
                levels = {k: {str(a): (None if x is None else str(x)) for a, x in v.items()} for k, v in levels.items()}
            lw = body.get("level_weights")
            try:
                g = simi.label_graph(levels, names, lw if isinstance(lw, list) else None)
            except gr.GraphError as error:
                raise ApiError(str(error)) from None
            return self._envelope("network_similarity", None, {**self._graph_payload(g), "kind": "labels", "labels": label, "levels": list(levels)}, ["Sector, industry and group networks are static unless you supply dated labels."], ["Labels are today's classifications: using them to trade the past is a (mild) look-ahead."])
        if kind == "fundamental":
            src = _choice(body, "source", ("simulated", "user"), "simulated")
            if src == "simulated":
                n = _num(body, "n_assets", 30, 9, 60, integer=True)
                cl = _num(body, "clusters", 3, 2, 6, integer=True)
                rng = np.random.default_rng(_num(body, "seed", 0, 0, 10 ** 6, integer=True))
                cen = rng.normal(0, 2, (cl, 6))
                lab = np.arange(n) % cl
                tab = pd.DataFrame(cen[lab] + rng.normal(0, 0.3, (n, 6)), index=[f"F{i + 1}" for i in range(n)], columns=[f"metric{m + 1}" for m in range(6)])
                desc = "SIMULATED fundamentals: assets in planted clusters"
            else:
                raw = body.get("table")
                if not isinstance(raw, dict) or not raw:
                    raise ApiError("table must be an object {asset: {metric: value}} of the figures public on your date")
                try:
                    tab = pd.DataFrame({str(a): {str(m): (np.nan if v is None else float(v)) for m, v in row.items()} for a, row in raw.items()}).T
                except (TypeError, ValueError, AttributeError):
                    raise ApiError("table values must be numbers") from None
                lab, desc = None, "your fundamentals table (you are responsible for it being the figures public on the date)"
            try:
                g = simi.fundamental_similarity_graph(tab, _num(body, "k", 4, 1, 15, integer=True), _choice(body, "kernel", ("cosine", "gaussian"), "cosine"))
            except gr.GraphError as error:
                raise ApiError(str(error)) from None
            out = {**self._graph_payload(g), "kind": "fundamental", "description": desc}
            if lab is not None:
                nm = list(tab.index)
                same = (lab[:, None] == lab[None, :])
                out["planted_cluster_precision"] = float((g.edges & same).sum() / max(g.edges.sum(), 1))
            return self._envelope("network_similarity", self._stub("simulated" if src == "simulated" else "user", desc), out, [BLOCKED["fundamental_data"]], ["No fundamentals are bundled with the platform: this runs on simulated or supplied data."])
        rel = body.get("relations")
        try:
            if rel is None:
                simi.supply_chain_series(None, ["A"], pd.bdate_range("2020-01-01", periods=1))
            frame = pd.DataFrame(rel)
            names = sorted(set(frame["source"]) | set(frame["target"]))
            s = simi.supply_chain_series(frame, names, as_datetime_index([as_datetime(frame["disclosed_at"]).max()]))
            return self._envelope("network_similarity", self._stub("user", "your supply-chain relations"), {**self._graph_payload(s.graphs[-1]), "kind": "supply_chain", "blocked": False}, ["Relations disclosed on or before the date only."], [])
        except simi.DataRequired as error:
            return self._envelope("network_similarity", self._stub("none", "no relationship data supplied"), {"kind": "supply_chain", "blocked": True, "requirement": str(error)}, ["BLOCKED: the data is not on the platform."], ["Supply-chain networks cannot be built from what the platform holds."])
        except (KeyError, ValueError, TypeError) as error:
            raise ApiError(f"relations must be a list of {{source, target, disclosed_at, weight?}}: {error}") from None

    def _run_gnn(self, body: dict) -> dict:
        _only(body, {"n_dates", "n_assets", "epochs", "seed", "hidden", "noise", "models", "research_mode"}, "/api/network/gnn")
        n_dates = _num(body, "n_dates", 600, 200, 900, integer=True)
        n_assets = _num(body, "n_assets", 14, 6, 20, integer=True)
        epochs = _num(body, "epochs", 80, 10, 150, integer=True)
        hidden = _num(body, "hidden", 16, 4, 32, integer=True)
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        task = gnn.simulate_gnn_task(n_dates, n_assets, 0.25, _num(body, "noise", 0.5, 0.1, 2.0), seed)
        models = body.get("models") or ["mlp", "gcn", "gat", "gcn_wrong_graph"]
        if not isinstance(models, list) or not all(m in ("mlp", "gcn", "gat", "gcn_wrong_graph") for m in models):
            raise ApiError("models must be a subset of mlp, gcn, gat, gcn_wrong_graph")
        X, y, A = task["X"], task["y"], task["A"]
        cut = int(0.7 * n_dates)
        rng = np.random.default_rng(seed + 1)
        wrong = np.triu(rng.uniform(size=A.shape) < 0.25, 1)
        wrong = (wrong | wrong.T).astype(float)
        rows = []
        for m in models:
            kind, graph = ("gcn", wrong) if m == "gcn_wrong_graph" else (m, A)
            net = gnn.NodeGNN(kind, 2, hidden, 2)
            losses = gnn.fit_node_regressor(net, X[:cut], graph, y[:cut], epochs, 0.01, 1e-4, seed)
            p = gnn.predict(net, X[cut:], graph)
            yt = y[cut:]
            rows.append({"model": m, "test_r2": 1 - float(np.sum((yt - p) ** 2) / np.sum((yt - yt.mean()) ** 2)), "final_train_loss": losses[-1], "loss_curve": losses[::max(1, len(losses) // 60)]})
        out = {"rows": rows, "task": task["label"], "n_test_dates": n_dates - cut, "mechanism": "y_i = 0.5 x_i + 1.0 x_bar(neighbours of i) + noise", "layers": ["GCN: D^-1/2 (A+I) D^-1/2 H W", "GAT: masked softmax attention over the neighbourhood"]}
        graph_models = self._graph_models(body)
        if graph_models:
            if pol.research_mode(body) == "exploratory":
                st = pol.exploratory_status("network.gnn")
                out["benchmark_policy"], out["validation_status"] = st, st["validation_status"]
            else:
                try:
                    evs = bench_runners.gnn_evidence(task, tuple(graph_models), epochs, hidden, seed, graphs={"gcn_wrong_graph": wrong}, train_fraction=0.7)
                    stat = {e["candidate"]["name"]: pol.finalise_inline(self.app.root, e, "/api/network/gnn") for e in evs}
                except ValueError as exc:
                    raise ApiError(f"the benchmark evidence is incomplete: {exc}") from None
                out["benchmark_policy"] = stat
                out["validation_status"] = pol.PASSED if all(v["validation_status"] == pol.PASSED for v in stat.values()) else pol.FAILED
        return self._envelope("network_gnn", None, out,
                              ["SIMULATED task with a known mechanism: a graph model should beat the MLP when the true graph is given and not when the graph is wrong. This shows the layers can use a graph; it is not a market result.",
                               "Temporal GNN and dynamic spectral embeddings are implemented and tested in src/network/gnn.py (see the documentation); this endpoint trains the static models only."], ["Synthetic: no claim about markets."])

    def _run_audit(self, body: dict) -> dict:
        _only(body, SOURCE_KEYS | RES_KEYS | {"construction", "cut", "window"}, "/api/network/audit")
        d = self._load(body, 6)
        what = _choice(body, "construction", AUDIT_CONSTRUCTIONS, "relative_value")
        n = len(d.returns)
        frac = _num(body, "cut", 0.7, 0.4, 0.9)
        cut = d.returns.index[int(n * frac)]
        window = _num(body, "window", 100, 40, 400, integer=True)
        data = {"r": d.returns} if d.factors is None else {"r": d.returns, "f": d.factors}
        b2 = {**body, "residual_model": body.get("residual_model", "ts"), "ts_window": min(_num(body, "ts_window", 126, 60, 500, integer=True), n // 3), "ts_step": 21}

        def resid(x):
            return self._residuals(Data(x["r"], x.get("f"), d.part, "", d.truth), b2)[0]

        def build(x):
            res = resid(x)
            if what == "residuals":
                return res
            sub = res.dropna(how="all").dropna(axis=1)
            if what == "correlation_graph":
                s = gr.dynamic_graphs(sub, gr.correlation_builder(q=0.05), window, 10)
                return {"dates": s.dates, "values": s.weight_stack()}
            if what == "partial_graph":
                s = gr.dynamic_graphs(sub, gr.partial_builder(method="ols", q=0.05, min_abs=0.0), window, 10)
                return {"dates": s.dates, "values": s.weight_stack()}
            if what == "relative_value":
                s = gr.dynamic_graphs(sub, gr.partial_builder(method="ols", q=0.05, min_abs=0.0), window, 10)
                st = sg.residual_state(sub, 5, 40)
                return {m: sg.relative_value_scores(st, s, m) for m in ("neighbour", "laplacian", "conditional")}
            if what == "ou_scores":
                return sg.ou_scores(sub, 60)
            if what == "leadlag_forecast":
                return cp.leadlag_scores(sub, cp.HarnessConfig(leadlag_window=min(150, len(sub) // 2), step=10, vol_window=40))
            cfg = cp.HarnessConfig(ts_window=b2["ts_window"], ts_step=21, window=window, step=10, vol_window=40, leadlag_window=min(150, n // 3))
            return cp.build_scores(x["r"], x["f"] if "f" in x else cp.market_factor(x["r"]), cfg, ["linear_factor", "pca_residual", "pairs", "net_partial_neighbour", "net_partial_conditional", "net_spillover"])["scores"]
        try:
            r = pit.rewrite_future_check(build, data, cut)
        except (gr.GraphError, fm.FactorModelError, ValueError) as error:
            raise ApiError(str(error)) from None
        return self._envelope("network_audit", d, {"construction": what, "audit": r, "cut": str(cut.date()), "rewrite": "every row after the cut replaced by unrelated random numbers of the column's scale"},
                              ["PASS: every output dated on or before the cut is identical (to 1e-10) when the future is rewritten, and the rewrite changed the outputs at the cut (the check is not vacuous).",
                               "This proves the construction does not read later rows; it cannot prove the INPUTS were known at their stamped dates."])


def asdict_cfg() -> dict:
    from dataclasses import asdict

    return asdict(cp.HarnessConfig())
