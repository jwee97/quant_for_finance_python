"""The comparison harness (MASTER_SPEC 7: compare against linear factor models, PCA-residual strategies, conventional stat arb and non-graph ML benchmarks; evaluate incremental alpha, turnover, capacity,
factor neutrality and cost-adjusted performance).

Every strategy is a SCORE panel (dates x assets, positive = long) built with information up to and including the row's date, turned into dollar-neutral weights of unit gross exposure and run through
the platform's authoritative backtest (``backtest.engine.BacktestEngine``: weights decided at the close of ``t`` are held from ``t + signal_lag``; linear costs per unit of turnover). The engine's
default ``signal_lag = 1`` ('cannot trade the close you measured') is used unless stated; ``signal_lag = 0`` is reported as a sensitivity.

Benchmarks (all PIT):
* ``linear_factor``: time-series factor residuals (market = equal-weight mean of the universe, plus any factors supplied), reversal of the residual state.
* ``pca_residual``:  PCA residuals (``factors.rolling_pca_residuals``), reversal of the residual state.
* ``pairs``:         conventional stat arb: each asset is paired with its most correlated asset (trailing window, refit periodically), the spread ``r_i - beta r_j`` is z-scored and faded.
* ``ml_ridge`` / ``ml_gbm``: NON-graph machine learning: a pooled ridge (or gradient boosting) on the asset's OWN residual-state features (no neighbour information), refit on an expanding window with a purge.
Network candidates (the graph is built on the residuals chosen by ``network_residuals``, default PCA, so the comparison with ``pca_residual`` isolates what the graph adds):
* ``net_corr_neighbour``, ``net_partial_neighbour``, ``net_partial_laplacian``, ``net_partial_conditional``: relative-value scores from the correlation / partial-correlation graph;
* ``net_spillover``: the neighbours' last standardised residual propagated one hop along the partial-correlation graph (contagion factor);
* ``net_leadlag``: the lead-lag network's forecast of the next residual (a prediction from other assets' past residuals);
* ``net_cointegration``: spreads of the cointegration network's pairs;
* ``net_orthogonal``: the conditional-neighbour score orthogonalised (cross-section by cross-section) against the PCA-residual baseline score.

Outputs per strategy: gross and net performance (platform metrics), turnover, cost drag, rank IC, incremental alpha (HAC regression of the network stream on the benchmark streams), factor neutrality
(HAC regression on the factor streams and the average book beta), capacity (when ADV is supplied), and the sequential / fixed-sample evidence of ``validation.evidence_engine.candidate_evidence`` over ALL
candidates (so selection among them is accounted for). Nothing here is an alpha claim: results on simulated data show what a planted structure does to the harness, and results on real data are
historical backtests with all the usual caveats (small universe, in-sample choice of the configuration, multiple candidates).
"""

from __future__ import annotations

from src.utils.timefields import time_fields

from src.utils.numeric import checked_counts

from src.utils.numeric import positive_int

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import cointegration as co
from . import factors as fm
from . import graphs as gr
from . import leadlag as ll
from . import orthogonal as orth
from . import signals as sg

BENCHMARKS = ("linear_factor", "pca_residual", "pairs", "ml_ridge")
NETWORK = ("net_corr_neighbour", "net_partial_neighbour", "net_partial_laplacian", "net_partial_conditional", "net_spillover", "net_leadlag", "net_cointegration", "net_orthogonal")
ALL = BENCHMARKS + ("ml_gbm",) + NETWORK
LABELS = {"linear_factor": "Linear factor residual reversal", "pca_residual": "PCA-residual reversal", "pairs": "Conventional pairs (most-correlated partner)", "ml_ridge": "Non-graph ML: ridge on own features",
          "ml_gbm": "Non-graph ML: boosted trees on own features", "net_corr_neighbour": "Network: correlation graph, neighbour average", "net_partial_neighbour": "Network: partial-correlation graph, neighbour average",
          "net_partial_laplacian": "Network: partial-correlation graph, Laplacian smoothing", "net_partial_conditional": "Network: partial-correlation graph, conditional expectation", "net_spillover": "Network: neighbours' last residual (contagion / spillover)",
          "net_leadlag": "Network: lead-lag forecast", "net_cointegration": "Network: cointegrated pairs", "net_orthogonal": "Network: conditional score orthogonalised to PCA baseline"}


@time_fields(limits=('leadlag_max_lag', 'signal_lag'), optional_limits=('hac_lag',))
@dataclass
class HarnessConfig:
    window: int = 120                 # graph window (rows)
    step: int = 5                     # graph refit step
    horizon: int = 5                  # residual state horizon
    vol_window: int = 60
    ts_window: int = 252
    ts_step: int = 21
    pca_k: int | str = 3
    q: float = 0.05
    fdr: str = "bh"                   # 'bh' (more edges, FDR control under independence / positive dependence) or 'by' (any dependence, conservative)
    cost_bps: float = 5.0
    signal_lag: int = 1
    network_residuals: str = "pca"    # "pca" (robust to an unknown number of factors; rank-deficient, so partial correlations use the graphical lasso) or "ts" (time-series factor residuals)
    laplacian_lam: float = 1.0
    partial_method: str = "auto"      # 'auto': glasso on PCA residuals (their correlation matrix is rank deficient), ols on factor residuals
    glasso_alpha: float = 0.15
    leadlag_window: int = 250
    leadlag_max_lag: int = 2
    coint_window: int = 252
    coint_step: int = 21
    ml_refit: int = 63
    ml_min_train: int = 252
    evidence_bounds: float = 0.05     # declared bound of a daily net return of a unit-gross book
    n_boot: int = 300
    hac_lag: int | None = None
    seed: int = 7

    def validate(self) -> "HarnessConfig":
        positive_int(self.step, "step"), positive_int(self.horizon, "horizon"), positive_int(self.window, "window", 40)         # NaN passes every `<` comparison
        if self.network_residuals not in ("pca", "ts") or self.signal_lag not in (0, 1, 2) or self.cost_bps < 0:
            raise ValueError("invalid harness settings")
        return self


def market_factor(returns: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    f = pd.DataFrame({"market": returns.mean(axis=1)})
    if extra is not None:
        f = f.join(extra.reindex(f.index))
    return f


def scores_to_weights(score: pd.DataFrame, gross: float = 1.0, clip: float = 3.0, min_assets: int = 4) -> pd.DataFrame:
    """Dollar-neutral weights of gross exposure ``gross``: cross-sectional z-score (clipped at ``clip``), demeaned, scaled to ``sum |w| = gross``. A date with fewer than ``min_assets`` scores gets zero weights."""
    z = score.sub(score.mean(axis=1), axis=0).div(score.std(axis=1, ddof=1).replace(0.0, np.nan), axis=0).clip(-clip, clip)
    z = z.sub(z.mean(axis=1), axis=0)
    w = z.div(z.abs().sum(axis=1).replace(0.0, np.nan), axis=0) * gross
    w = w.where(score.notna().sum(axis=1) >= min_assets, 0.0)
    return w.fillna(0.0)


@checked_counts(non_negative=('signal_lag',), whole=('signal_lag',))
def run_backtest(weights: pd.DataFrame, returns: pd.DataFrame, cost_bps: float = 5.0, signal_lag: int = 1, name: str = "strategy"):
    from ..backtest.costs import LinearCostModel
    from ..backtest.engine import BacktestEngine

    eng = BacktestEngine(signal_lag=signal_lag, rebalance="daily", weight_drift=False, min_assets=3, cost_model=LinearCostModel(cost_bps=cost_bps))
    return eng.run(weights, returns, name=name)


@checked_counts(non_negative=('lag',), whole=('lag',))
def rank_ic(score: pd.DataFrame, returns: pd.DataFrame, lag: int = 1) -> pd.Series:
    """Cross-sectional Spearman correlation of the score at ``t`` with the return at ``t + lag`` (``lag = 1``: the next day), over the assets that have both; a date needs at least 5 and a score with
    some dispersion. Vectorised: ranks (average ties) of the common assets of each row, then the Pearson correlation of the ranks."""
    fwd = returns.shift(-lag).reindex(index=score.index, columns=score.columns)
    s, f = score.to_numpy(float), fwd.to_numpy(float)
    ok = np.isfinite(s) & np.isfinite(f)
    sm, fm_ = pd.DataFrame(np.where(ok, s, np.nan), index=score.index), pd.DataFrame(np.where(ok, f, np.nan), index=score.index)
    rs, rf = sm.rank(axis=1).to_numpy(), fm_.rank(axis=1).to_numpy()
    n = ok.sum(axis=1)
    mu_s, mu_f = np.nanmean(np.where(ok, rs, np.nan), axis=1, keepdims=True) if len(rs) else rs, np.nanmean(np.where(ok, rf, np.nan), axis=1, keepdims=True) if len(rf) else rf
    ds, df = np.where(ok, rs - mu_s, 0.0), np.where(ok, rf - mu_f, 0.0)
    den = np.sqrt((ds ** 2).sum(axis=1) * (df ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = (ds * df).sum(axis=1) / den
    ptp = np.where(ok, s, np.nan)
    spread = np.nanmax(ptp, axis=1) - np.nanmin(ptp, axis=1) if s.size else np.zeros(len(s))
    keep = (n >= 5) & (spread > 0) & np.isfinite(ic)
    return pd.Series(ic[keep], index=score.index[keep], dtype=float)


def _hac_mean(x: pd.Series, lag: int | None = None) -> dict:
    x = x.dropna()
    if len(x) < 30:
        return {"mean": float("nan"), "t": float("nan"), "n": int(len(x))}
    r = orth.incremental_alpha(x, None, lag)
    return {"mean": float(x.mean()), "t": r["t"], "p_value": r["p_value"], "n": int(len(x))}


# ------------------------------------------------------------------------------------------------------------------------------------ score builders
def residual_panels(returns: pd.DataFrame, factors: pd.DataFrame, cfg: HarnessConfig) -> dict:
    loo = "market" if "market" in factors.columns and np.allclose(factors["market"].to_numpy(), returns.mean(axis=1).to_numpy(), atol=1e-12, equal_nan=True) else None
    ts = fm.rolling_ts_residuals(returns, factors, cfg.ts_window, cfg.ts_step, loo_column=loo).residuals
    pca = fm.rolling_pca_residuals(returns, cfg.pca_k, cfg.ts_window, cfg.ts_step).residuals
    return {"ts": ts, "pca": pca}


def _reversal(res: pd.DataFrame, cfg: HarnessConfig) -> pd.DataFrame:
    return -sg.residual_state(res, cfg.horizon, cfg.vol_window)


@checked_counts(positive=('horizon',), whole=('horizon',))
def pairs_scores(returns: pd.DataFrame, window: int = 252, refit: int = 21, horizon: int = 5) -> pd.DataFrame:
    """Conventional pairs (see the module docstring). Partners and hedge ratios come from the ``window`` rows before each block of ``refit`` rows."""
    r = returns.to_numpy(float)
    n, N = r.shape
    out = np.zeros((n, N))
    out[:] = np.nan
    for s in range(window, n, refit):
        e = min(s + refit, n)
        w = r[s - window:s]
        if not np.isfinite(w).all():
            continue
        C = np.corrcoef(w, rowvar=False)
        np.fill_diagonal(C, -np.inf)
        part = C.argmax(axis=1)
        out[s:e] = 0.0
        # context rows for the h-day sum: the preceding horizon-1 rows are used (they precede or equal the decision date, never later)
        for i in range(N):
            j = part[i]
            beta = float(np.cov(w[:, i], w[:, j], ddof=1)[0, 1] / np.var(w[:, j], ddof=1))
            spread_daily = r[:, i] - beta * r[:, j]
            sd = float(np.std(w[:, i] - beta * w[:, j], ddof=1)) * np.sqrt(horizon)
            cum = pd.Series(spread_daily).rolling(horizon, min_periods=horizon).sum().to_numpy()
            z = cum[s:e] / sd
            out[s:e, i] += -z
            out[s:e, j] += beta * z
    return pd.DataFrame(out, index=returns.index, columns=returns.columns)


def _ml_features(res: pd.DataFrame, cfg: HarnessConfig) -> tuple:
    vol = res.rolling(cfg.vol_window, min_periods=cfg.vol_window // 2).std(ddof=1)
    z1 = res / vol
    feats = {"z1": z1, "z5": res.rolling(5, min_periods=5).sum() / (vol * np.sqrt(5)), "z21": res.rolling(21, min_periods=21).sum() / (vol * np.sqrt(21)), "vol": vol / vol.mean(axis=1).to_numpy()[:, None]}
    target = z1.shift(-1)                                                               # the next day's standardised residual
    return feats, target


def ml_scores(res: pd.DataFrame, cfg: HarnessConfig, kind: str = "ridge") -> pd.DataFrame:
    """Pooled model on each asset's OWN residual-state features (no neighbour information), refit every ``ml_refit`` rows on rows whose TARGET is already known at the refit date (purge of one row)."""
    feats, target = _ml_features(res, cfg)
    names = list(feats)
    X = np.stack([feats[k].to_numpy(float) for k in names], axis=2)                  # T x N x F
    y = target.to_numpy(float)
    T, N, _ = X.shape
    out = np.full((T, N), np.nan)
    for s in range(cfg.ml_min_train, T, cfg.ml_refit):
        last = s - 2                                                                  # features at tau, target at tau + 1 <= s - 1
        Xt, yt = X[:last + 1].reshape(-1, X.shape[2]), y[:last + 1].reshape(-1)
        ok = np.isfinite(Xt).all(axis=1) & np.isfinite(yt)
        if ok.sum() < 500:
            continue
        if kind == "ridge":
            from sklearn.linear_model import Ridge

            model = Ridge(alpha=10.0).fit(Xt[ok], yt[ok])
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor

            model = HistGradientBoostingRegressor(max_iter=60, max_depth=3, learning_rate=0.1, random_state=cfg.seed).fit(Xt[ok], yt[ok])
        e = min(s + cfg.ml_refit, T)
        blk = X[s:e].reshape(-1, X.shape[2])
        good = np.isfinite(blk).all(axis=1)
        pred = np.full(len(blk), np.nan)
        pred[good] = model.predict(blk[good])
        out[s:e] = pred.reshape(e - s, N)
    return pd.DataFrame(out, index=res.index, columns=res.columns)


def leadlag_scores(res: pd.DataFrame, cfg: HarnessConfig) -> pd.DataFrame:
    """Forecast (in standardised units) of the NEXT residual from the lead-lag network of the last ``leadlag_window`` rows: ``sum_{j -> i} rho_ji z_j[t + 1 - lag_ji]``."""
    vol = res.rolling(cfg.vol_window, min_periods=cfg.vol_window // 2).std(ddof=1)
    z = (res / vol).to_numpy(float)
    arr = res.to_numpy(float)
    T, N = arr.shape
    out = np.full((T, N), np.nan)
    w = cfg.leadlag_window
    cur = None
    for t in range(w - 1, T):
        if (t - (w - 1)) % cfg.step == 0 or cur is None:
            win = arr[t - w + 1:t + 1]
            good = np.isfinite(win).all(axis=0)
            if good.sum() < 4:
                continue
            g = ll.lead_lag_network(win[:, good], np.array(res.columns)[good], max_lag=cfg.leadlag_max_lag, q=cfg.q)
            cur = (np.flatnonzero(good), g)
        idx, g = cur
        f = np.zeros(len(idx))
        for a in range(len(idx)):
            for b in range(len(idx)):
                if g.edges[a, b]:
                    lag = int(g.lags[a, b])
                    f[b] += g.signed[a, b] * z[t + 1 - lag, idx[a]]
        out[t, idx] = f
    return pd.DataFrame(out, index=res.index, columns=res.columns)


def cointegration_scores(res: pd.DataFrame, cfg: HarnessConfig) -> pd.DataFrame:
    """Spread z-scores of the cointegration network's pairs: the dependent asset is shorted when the spread is high (``score_dep -= z / (1 + |b|)``, ``score_ind += b z / (1 + |b|)``). Graph and spread moments
    come from the ``coint_window`` rows ending at the graph date; the spread is then extended with later residuals only as they arrive."""
    series = co.dynamic_cointegration_graphs(res, window=cfg.coint_window, step=cfg.coint_step, q=cfg.q, fdr="bh")
    arr = res.to_numpy(float)
    T, N = arr.shape
    out = np.full((T, N), np.nan)
    w = cfg.coint_window
    for k, p in enumerate(series.positions):
        e = series.positions[k + 1] if k + 1 < len(series.positions) else T
        g = series.graphs[k]
        win = arr[p - w + 1:p + 1]
        L = np.cumsum(arr[p - w + 1:e], axis=0)                                       # levels from the window start, extended only with rows already observed at each later date
        out[p:e] = 0.0
        iu = np.argwhere(np.triu(g.edges, 1))
        for i, j in iu:
            dep = int(g.info["dependent"][i, j])
            ind = j if dep == i else i
            b = float(g.info["hedge"][i, j])
            sp = L[:, dep] - b * L[:, ind]
            m, sd = sp[:w].mean(), sp[:w].std(ddof=1)
            if sd <= 0 or not np.isfinite(sd):
                continue
            z = (sp[w - 1:] - m) / sd
            norm = 1.0 + abs(b)
            out[p:e, dep] += -z / norm
            out[p:e, ind] += b * z / norm
    return pd.DataFrame(out, index=res.index, columns=res.columns)


def build_scores(returns: pd.DataFrame, factors: pd.DataFrame, cfg: HarnessConfig, which: list | tuple) -> dict:
    """The requested strategies' score panels and the graphs behind the network ones. Unknown names raise."""
    bad = [w for w in which if w not in ALL]
    if bad:
        raise ValueError(f"unknown strategies {bad}; the strategies are {list(ALL)}")
    res = residual_panels(returns, factors, cfg)
    net_res = res[cfg.network_residuals]
    scores: dict = {}
    notes: dict = {}
    state = sg.residual_state(net_res, cfg.horizon, cfg.vol_window)
    want = set(which)
    if "linear_factor" in want:
        scores["linear_factor"] = _reversal(res["ts"], cfg)
    if "pca_residual" in want or "net_orthogonal" in want:
        scores["pca_residual"] = _reversal(res["pca"], cfg)
    if "pairs" in want:
        scores["pairs"] = pairs_scores(returns, cfg.ts_window, cfg.ts_step, cfg.horizon)
    if "ml_ridge" in want:
        scores["ml_ridge"] = ml_scores(res["pca"], cfg, "ridge")
    if "ml_gbm" in want:
        scores["ml_gbm"] = ml_scores(res["pca"], cfg, "gbm")
    if "net_corr_neighbour" in want:
        s = gr.dynamic_graphs(net_res, gr.correlation_builder(q=cfg.q, fdr=cfg.fdr), cfg.window, cfg.step)
        scores["net_corr_neighbour"] = sg.relative_value_scores(state, s, "neighbour")
        notes["net_corr_neighbour"] = {"mean_density": float(np.mean([g.density for g in s.graphs]))}
    if want & {"net_partial_neighbour", "net_partial_laplacian", "net_partial_conditional", "net_spillover", "net_orthogonal"}:
        n = net_res.shape[1]
        method = cfg.partial_method if cfg.partial_method != "auto" else ("glasso" if cfg.network_residuals == "pca" else ("ols" if cfg.window > n + 8 else "ledoit_wolf"))
        kw = {"alpha": cfg.glasso_alpha} if method == "glasso" else {"q": cfg.q, "fdr": cfg.fdr, "min_abs": 0.05}
        s = gr.dynamic_graphs(net_res, gr.partial_builder(method=method, **kw), cfg.window, cfg.step)
        dens = float(np.mean([g.density for g in s.graphs]))
        notes["partial_graph"] = {"method": method, "mean_density": dens}
        if dens > 0.8:
            notes["partial_graph"]["warning"] = "the partial-correlation graph is nearly complete: a common factor is probably still in the residuals (the factor model does not span it); the network signals below mostly re-measure that factor"
        if "net_partial_neighbour" in want:
            scores["net_partial_neighbour"] = sg.relative_value_scores(state, s, "neighbour")
        if "net_partial_laplacian" in want:
            scores["net_partial_laplacian"] = sg.relative_value_scores(state, s, "laplacian", cfg.laplacian_lam)
        if "net_spillover" in want:
            scores["net_spillover"] = sg.contagion_factor(sg.residual_state(net_res, 1, cfg.vol_window), s, alpha=0.0, hops=1)
        if want & {"net_partial_conditional", "net_orthogonal"}:
            scores["net_partial_conditional"] = sg.relative_value_scores(state, s, "conditional")
    if "net_leadlag" in want:
        scores["net_leadlag"] = leadlag_scores(net_res, cfg)
    if "net_cointegration" in want:
        scores["net_cointegration"] = cointegration_scores(net_res, cfg)
    if "net_orthogonal" in want:
        o = orth.orthogonalise_signal(scores["net_partial_conditional"], [scores["pca_residual"]])
        scores["net_orthogonal"] = o["orthogonal"]
        notes["net_orthogonal"] = {"mean_r2_with_pca_baseline": o["mean_r2"]}
    return {"scores": {k: scores[k] for k in scores if k in want}, "all_scores": scores, "residuals": res, "notes": notes}


# ------------------------------------------------------------------------------------------------------------------------------------ evaluation
def _market_betas(returns: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Trailing 252-day beta of every asset to the first factor, known at each date (computed once per run)."""
    mk = factors.iloc[:, 0]
    var = mk.rolling(252, min_periods=126).var()
    return pd.DataFrame({c: returns[c].rolling(252, min_periods=126).cov(mk) / var for c in returns.columns})


def _factor_neutrality(net: pd.Series, weights: pd.DataFrame, betas: pd.DataFrame, factors: pd.DataFrame, cfg: HarnessConfig) -> dict:
    out: dict = {}
    try:
        reg = orth.incremental_alpha(net, factors, cfg.hac_lag)
        out = {"alpha_annualised": reg["alpha_annualised"], "alpha_t": reg["t"], "betas": reg["betas"], "beta_t": reg["beta_t"], "r2": reg["r2"]}
    except Exception as error:                                                          # noqa: BLE001 - reported, not hidden
        out = {"error": str(error)}
    b = betas.reindex(weights.index)
    expo = (weights * b).sum(axis=1, min_count=1).dropna()
    out["mean_abs_book_beta"] = float(expo.abs().mean()) if len(expo) else float("nan")
    out["mean_net_exposure"] = float(weights.sum(axis=1).abs().mean())
    return out


def _cost_curve(res) -> dict:
    cs = res.cost_sensitivity((0.0, 5.0, 10.0, 25.0))
    levels = cs["cost_bps"] if "cost_bps" in cs.columns else cs.index
    return {str(float(l)): float(v) for l, v in zip(levels, cs["net_sharpe"])}


def _capacity(result, returns: pd.DataFrame, adv: pd.DataFrame | None, linear_bps: float, grid=(1e5, 1e6, 1e7, 1e8, 1e9)) -> dict:
    """Capacity from the platform's impact curve (``alphalab.capacity``): net Sharpe of the GROSS return stream after the LINEAR cost (``linear_bps`` per unit turnover, the same as the backtest) AND the square-root
    market-impact cost at each capital in ``grid``; the capacity is the capital at which that Sharpe falls to half its value at the smallest capital. A strategy whose Sharpe at the smallest capital is not
    positive has NO capacity (``'n/a'``): capital cannot make a losing strategy work."""
    if adv is None:
        return {"capacity": "n/a", "reason": "no average daily volume supplied: capacity needs volumes (the platform's ETF files hold them; simulated data do not)"}
    from ..alphalab import capacity as cap

    sigma = returns.rolling(60, min_periods=30).std(ddof=1)
    curve = cap.capacity_curve(result.gross_returns, result.trades, grid, sigma, adv.reindex_like(result.trades), linear_bps=linear_bps)
    c = cap.capacity(curve)
    start = c.get("sharpe_at_start")
    reason = "net Sharpe after the linear cost and square-root impact (c = 1); capacity = capital at half the Sharpe of the smallest capital (1e5)"
    if c["capacity"] == "n/a":
        reason = f"net Sharpe at the smallest capital is not positive ({start if start is None else round(float(start), 2)}): no capacity. " + reason
    return {"capacity": c["capacity"], "sharpe_at_start": start, "curve": {str(k): float(v) for k, v in curve["sharpe"].items()}, "reason": reason, "linear_cost_deducted": True}


def run_harness(returns: pd.DataFrame, factors: pd.DataFrame | None = None, strategies=None, cfg: HarnessConfig | None = None, adv: pd.DataFrame | None = None, built: dict | None = None) -> dict:
    """Build the strategies, backtest them with the platform engine, and evaluate (see the module docstring). ``strategies`` defaults to every benchmark except the boosted trees plus every network
    candidate. Returns per-strategy rows and the joint evidence over all candidates."""
    cfg = (cfg or HarnessConfig()).validate()
    if returns.shape[1] < 8 or len(returns) < cfg.ts_window + cfg.window + 60:
        raise ValueError(f"need at least 8 assets and {cfg.ts_window + cfg.window + 60} rows (have {returns.shape[1]} and {len(returns)})")
    which = list(strategies) if strategies else [s for s in ALL if s != "ml_gbm"]
    fac = market_factor(returns) if factors is None else factors.reindex(returns.index)
    b = built or build_scores(returns, fac, cfg, which)
    scores = b["scores"]
    rows, streams, weights_map = {}, {}, {}
    betas = _market_betas(returns, fac)
    for name, sc in scores.items():
        w = scores_to_weights(sc)
        res = run_backtest(w, returns, cfg.cost_bps, cfg.signal_lag, name)
        res0 = run_backtest(w, returns, cfg.cost_bps, 0, name + "_lag0") if cfg.signal_lag != 0 else res
        summ = res.summary()
        ic1, ic2 = rank_ic(sc, returns, 1), rank_ic(sc, returns, 1 + cfg.signal_lag)
        net = res.net_returns
        streams[name] = net
        weights_map[name] = res.weights
        rows[name] = {"label": LABELS[name], "family": "network" if name.startswith("net_") else "benchmark", "n_obs": int(len(net)), "net_sharpe": summ.get("sharpe"), "gross_sharpe": summ.get("gross_sharpe"),
                      "net_ann_return": summ.get("ann_return_arith"), "ann_vol": summ.get("ann_vol"), "max_drawdown": summ.get("max_drawdown"), "annual_turnover": float(res.turnover.mean() * 252),
                      "cost_drag_ann": float(res.costs.mean() * 252), "net_sharpe_lag0": res0.summary().get("sharpe"), "rank_ic_next_day": _hac_mean(ic1, cfg.hac_lag), "rank_ic_at_execution_lag": _hac_mean(ic2, cfg.hac_lag),
                      "factor_neutrality": _factor_neutrality(net, res.weights, betas, fac, cfg), "capacity": _capacity(res, returns, adv, cfg.cost_bps), "cost_sensitivity": _cost_curve(res)}
    bench = [s for s in BENCHMARKS if s in streams]
    for name in streams:
        if name.startswith("net_") and bench:
            try:
                bm = pd.DataFrame({k: streams[k] for k in bench})
                rows[name]["incremental_alpha_vs_benchmarks"] = orth.incremental_alpha(streams[name], bm, cfg.hac_lag)
            except Exception as error:                                                  # noqa: BLE001
                rows[name]["incremental_alpha_vs_benchmarks"] = {"error": str(error)}
    evidence = None
    mat = pd.DataFrame(streams).dropna()
    if mat.shape[0] >= 120 and mat.shape[1] >= 1:
        from ..validation import evidence_engine as ev

        bnd = cfg.evidence_bounds
        evidence = ev.candidate_evidence(mat.to_numpy(), list(mat.columns), -bnd, bnd, 0.05, cfg.n_boot, 21.0, cfg.seed, clip=True, n_effective_trials=mat.shape[1])
        evidence = {k: v for k, v in evidence.items() if k != "log_e_paths"}
        evidence["n_aligned_obs"] = int(mat.shape[0])
    return {"config": asdict(cfg), "rows": rows, "evidence": evidence, "notes": b["notes"], "streams": mat, "weights": weights_map, "scores": scores, "sources": "see label of the data source"}
