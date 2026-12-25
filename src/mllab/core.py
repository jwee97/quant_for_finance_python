"""Core of the ML Lab expansion (MASTER_SPEC 14): panels with a known truth, a point-in-time walk-forward harness, models, and the scores everything else uses.

**Panels.** A panel is ``(date, asset)`` features ``X``, a label ``y`` (the return over the ``horizon`` periods AFTER the date, cross-sectionally demeaned) and, for simulated panels, the truth that generated it.
:func:`simulate_panel` draws features that persist in time (AR(1) with coefficient ``phi_x``) and a label ``y = s g(x) / sd(g) + e`` with ``e ~ N(0, 1)``, so the population correlation between the signal
``g(x)`` and ``y`` is ``s / sqrt(1 + s^2)`` (the closed form the tests use). ``truth`` selects ``g``: ``linear`` (a weighted sum of the informative features), ``nonlinear`` (an interaction and an even threshold, uncorrelated with every feature, so a linear model cannot find it) or ``null`` (``g = 0``: nothing to find). Shifts after a fraction of the sample: ``covariate_shift`` (the features' mean moves) and ``concept_shift`` (the
signal's coefficients change sign), the two ways a model's world changes.

**Walk-forward.** :func:`walk_forward` refits at each block start on rows whose label window had ENDED (a purge of ``horizon`` dates before every test block, from :mod:`src.ml.splitters`), fits any scaler
inside the training rows, predicts only the block, and returns the out-of-sample predictions. Nothing the test block contains reaches the fit.

**Scores.** Daily rank IC (Spearman across assets, per date), its HAC t (Newey-West with ``horizon - 1`` lags: overlapping label windows make neighbouring ICs dependent) and the out-of-sample R^2 against the
zero (demeaned) forecast. These are PREDICTION statistics: association between forecasts and later returns.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from ..alphalab.signal_eval import hac_mean
from ..ml.splitters import walk_forward_splits
from src.utils.timeparse import as_datetime_index, as_timestamp

MODEL_NAMES = ("naive", "ridge", "lasso", "enet", "tree", "forest", "gbm", "mlp", "rff")
MAX_ROWS = 150_000


@dataclass
class Panel:
    X: pd.DataFrame
    y: pd.Series
    horizon: int
    dates: pd.DatetimeIndex
    assets: list
    truth: dict = field(default_factory=dict)
    source: str = "simulated"
    signal: pd.Series | None = None                     # the true g(x), simulated panels only
    features_info: dict = field(default_factory=dict)
    prices: pd.DataFrame | None = None                  # platform panels: the raw price window the panel was built from (what a benchmark ladder's data identity fingerprints)
    target: str = "excess_ret"                          # the label family (``excess_ret`` for every simulated panel; platform panels may carry rank, riskadj, resid_ret or sector_ret)
    aux: dict = field(default_factory=dict)             # platform panels of the four target families: the realised forward return (``fwd``), trailing volatility (``vol``), benchmark loading (``beta``) and the ``groups`` map the target metrics need
    target_info: dict = field(default_factory=dict)     # what the label means: definition, unit, transform, lag, point-in-time status

    @property
    def n_rows(self) -> int:
        return int(len(self.X))


def panel_fingerprint(panel: "Panel") -> str:
    """A 16-hex content fingerprint of the panel actually used: the feature matrix, the label and the first and last date. The run manifest's ``data_hash`` and a benchmark ladder's ``panel_hash`` are this."""
    import hashlib

    h = hashlib.sha256()
    h.update(np.ascontiguousarray(panel.X.to_numpy(dtype=np.float64)).tobytes())
    h.update(np.ascontiguousarray(panel.y.to_numpy(dtype=np.float64)).tobytes())
    h.update(str(panel.dates[0]).encode() + str(panel.dates[-1]).encode())
    return h.hexdigest()[:16]


def _g(truth: str, Z: np.ndarray, n_true: int, sign: np.ndarray | None = None) -> np.ndarray:
    """The signal function of the standardised features ``Z`` (rows x features)."""
    if truth == "null":
        return np.zeros(len(Z))
    sg = np.ones(Z.shape[1]) if sign is None else sign
    if truth == "linear":
        w = np.linspace(1.0, 0.5, max(n_true, 1))
        return (Z[:, :n_true] * sg[:n_true]) @ w
    if truth == "nonlinear":
        return Z[:, 0] * Z[:, 1] * sg[0] + 1.5 * sg[2] * ((np.abs(Z[:, 2]) > 1.0) - 0.317)             # an interaction and an EVEN threshold: both uncorrelated with every feature, so no linear model sees them
    if truth == "mixed":
        return 0.6 * Z[:, 0] * sg[0] + 0.8 * Z[:, 1] * Z[:, 2] * sg[1]
    raise ValueError("truth must be linear, nonlinear, mixed or null")


@checked_counts(positive=('n_features',), whole=('n_features',))
def simulate_panel(n_assets: int = 40, n_days: int = 800, n_features: int = 6, n_true: int = 3, truth: str = "linear", strength: float = 0.15, phi_x: float = 0.9, horizon: int = 1, covariate_shift: float = 0.0,
                   concept_shift: bool = False, shift_at: float = 0.6, seed: int = 0, start: str = "2014-01-02") -> Panel:
    """A seeded panel with a known truth (see the module docstring). ``strength`` is ``s``: population correlation of signal and label ``s / sqrt(1 + s^2)``. The label of date ``t`` is the SUM of the next
    ``horizon`` one-period returns, each driven by the features of its own date; features are known at ``t``."""
    if truth in ("nonlinear",) and n_features < 3:
        raise ValueError("the nonlinear truth needs at least 3 features")
    if truth == "mixed" and n_features < 3:
        raise ValueError("the mixed truth needs at least 3 features")
    rng = np.random.default_rng(seed)
    if not 1 <= int(horizon) <= 63:
        raise ValueError("horizon must be between 1 and 63")
    T, N, F = int(n_days) + 64 + 1, int(n_assets), int(n_features)             # the same length for every horizon, so a seed gives the same noise whatever the horizon
    Z = np.zeros((T, N, F))
    Z[0] = rng.standard_normal((N, F))
    for t in range(1, T):
        Z[t] = phi_x * Z[t - 1] + np.sqrt(1 - phi_x ** 2) * rng.standard_normal((N, F))
    t_shift = int(shift_at * T)
    Zraw = Z.copy()
    if covariate_shift:
        Z[t_shift:] += covariate_shift
    sign = np.ones(F)
    g = np.zeros((T, N))
    for t in range(T):
        sgn = -sign if (concept_shift and t >= t_shift) else sign
        g[t] = _g(truth, Z[t], n_true, sgn)
    sd = g[: t_shift].std() if truth != "null" else 1.0
    sd = sd if sd > 0 else 1.0
    r = np.zeros((T, N))
    r[1:] = strength * g[:-1] / sd + rng.standard_normal((T - 1, N))                       # the return of date t+1 is driven by the features of date t
    cs = np.cumsum(r, axis=0)
    Y = np.full((T, N), np.nan)
    for t in range(T - horizon - 1):
        Y[t] = cs[t + horizon] - cs[t]
    Yd = Y.copy()
    Yd[: int(n_days)] = Y[: int(n_days)] - Y[: int(n_days)].mean(axis=1, keepdims=True)
    idx = pd.bdate_range(as_timestamp(start, name="start", naive=True, required=True), periods=T)
    n_days = int(n_days)
    cols = [f"f{j}" for j in range(F)]
    assets = [f"A{i:03d}" for i in range(N)]
    mi = pd.MultiIndex.from_product([idx[:n_days], assets], names=["date", "asset"])
    X = pd.DataFrame(Z[:n_days].reshape(-1, F), index=mi, columns=cols)
    y = pd.Series(Yd[:n_days].reshape(-1), index=mi, name="y")
    sig = pd.Series(g[:n_days].reshape(-1) / sd, index=mi, name="g")
    truth_d = {"truth": truth, "strength": float(strength), "population_corr_signal_label": float(strength / np.sqrt(1 + strength ** 2)) if truth != "null" else 0.0, "n_true": int(n_true) if truth == "linear" else 3 if truth != "null" else 0,
               "horizon": int(horizon), "covariate_shift": float(covariate_shift), "concept_shift": bool(concept_shift), "shift_date": str(idx[t_shift].date()) if (covariate_shift or concept_shift) else None,
               "informative": [] if truth == "null" else cols[: (n_true if truth == "linear" else 3)], "note": "SYNTHETIC panel: the numbers describe the assumptions above, not a market."}
    return Panel(X, y, int(horizon), idx[:n_days], assets, truth_d, "simulated", sig, {"phi_x": phi_x})


@checked_counts(positive=('horizon',), whole=('horizon',))
def platform_panel(prices: pd.DataFrame, horizon: int = 5, cs_rank: bool = True, target: str = "excess_ret", groups: dict | None = None, benchmark: str = "equal_weight") -> Panel:
    """Features and label from bundled prices: trailing returns over 1, 5, 21 and 63 days, volatilities over 21 and 63 days, the 12-month-skip-1-month momentum and the distance below the 126-day high; each
    known at the close of its date; the label is the return over the next ``horizon`` days, cross-sectionally demeaned. ``cs_rank`` replaces every feature by its cross-sectional rank (within the date) mapped
    to a standard normal, which uses only the date's own cross-section.

    ``target`` (owner decision 2): ``excess_ret`` (the default, the label above), or one of the forward-return-derived families ``rank``, ``riskadj``, ``resid_ret``, ``sector_ret`` whose definitions are those of
    :mod:`ml.targets` at ``lag = 0`` (the label window starts at the close of the decision date, as for ``excess_ret``); the label is then centred on each date, and the panel carries what the family's metrics need
    in ``aux`` (:mod:`mllab.targets_eval`). ``sector_ret`` needs ``groups`` (asset to group): a static map is not point in time and the panel says so."""
    r = prices.pct_change()
    feats = {"ret_1": r, "ret_5": prices.pct_change(5), "ret_21": prices.pct_change(21), "ret_63": prices.pct_change(63), "vol_21": r.rolling(21).std(), "vol_63": r.rolling(63).std(),
             "mom_252_21": prices.shift(21) / prices.shift(252) - 1.0, "dist_high_126": prices / prices.rolling(126).max() - 1.0}
    fwd = prices.shift(-int(horizon)) / prices - 1.0
    info = {"kind": target, "horizon": int(horizon), "lag": 0, "unit": "decimal return over the window, cross-sectionally demeaned on each date", "label_transform": "minus the date's cross-sectional mean"}
    aux_wide: dict = {}
    if target == "excess_ret":
        lab = fwd.sub(fwd.mean(axis=1), axis=0)
    else:
        from ..ml import targets as tg

        if target not in ("rank", "riskadj", "resid_ret", "sector_ret"):
            raise ValueError("target must be excess_ret, rank, riskadj, resid_ret or sector_ret")
        if target == "sector_ret" and not groups:
            raise ValueError("a sector_ret panel needs a group map (asset to group); the platform's bundle map is static and is not point in time")
        raw = tg.make_target(f"{target}_{int(horizon)}", prices, r, lag=0, benchmark=benchmark, groups=dict(groups) if groups else None)
        lab = raw.sub(raw.mean(axis=1), axis=0)
        aux_wide = {"fwd": tg.forward_return(prices, int(horizon), 0), "vol": r.rolling(63, min_periods=40).std(ddof=1)}
        info.update(tg.describe(f"{target}_{int(horizon)}", dict(groups) if groups else None, benchmark, 0))
        info["label_transform"] = "the target of ml.targets at lag 0, minus the date's cross-sectional mean"
        if target == "resid_ret":
            aux_wide["beta"] = tg.rolling_beta(r, tg.benchmark_daily(r, benchmark))
        if target == "rank":
            info["unit"] = "cross-sectional percentile rank in (0, 1], centred on each date: NOT a return"
        if target == "riskadj":
            info["unit"] = "forward return over trailing 63-day volatility scaled by sqrt(horizon): NOT a return"
        if target == "sector_ret":
            info["classification"] = {"point_in_time": False, "source": "a static group map", "groups": sorted({str(v) for v in (groups or {}).values() if v})}
    stackd = {k: v.stack() for k, v in feats.items()}
    X = pd.DataFrame(stackd)
    y = lab.stack().rename("y")
    both = X.join(y, how="inner").dropna()
    X, y = both[list(feats)], both["y"]
    if cs_rank:
        def z(s):
            rk = s.groupby(level=0).rank(pct=True)
            n = s.groupby(level=0).transform("count")
            return pd.Series(stats.norm.ppf(((rk * n) - 0.5) / n), index=s.index)
        X = X.apply(z)
    X.index.names, y.index.names = ["date", "asset"], ["date", "asset"]
    dates = as_datetime_index(sorted(X.index.get_level_values(0).unique()))
    aux = {k: v.stack().reindex(y.index) for k, v in aux_wide.items()}
    for v in aux.values():
        v.index.names = ["date", "asset"]
    if target == "sector_ret":
        aux["groups"] = dict(groups)
    return Panel(X, y, int(horizon), dates, sorted(set(X.index.get_level_values(1))), {"note": "HISTORICAL features from bundled prices, train and validation segments only"}, "platform", prices=prices, target=target, aux=aux, target_info=info)


def make_model(name: str, complexity: float | None = None, seed: int = 0):
    """A scikit-learn estimator by name; ``complexity`` is the one knob that matters for the family (ridge/lasso/enet: penalty; tree/forest/gbm: depth; mlp: hidden units; rff: number of random Fourier features). The scaler is part of the pipeline,
    so it is refitted inside every training block."""
    c = complexity
    if name == "naive":
        return DummyRegressor(strategy="mean")
    if name == "ridge":
        est = Ridge(alpha=float(c) if c is not None else 100.0)
    elif name == "lasso":
        est = Lasso(alpha=float(c) if c is not None else 0.01, max_iter=5000)
    elif name == "enet":
        est = ElasticNet(alpha=float(c) if c is not None else 0.01, l1_ratio=0.5, max_iter=5000)
    elif name == "tree":
        est = DecisionTreeRegressor(max_depth=int(c) if c is not None else 4, min_samples_leaf=100, random_state=seed)
    elif name == "forest":
        est = RandomForestRegressor(n_estimators=40, max_depth=int(c) if c is not None else 5, min_samples_leaf=100, max_features=0.6, n_jobs=1, random_state=seed)
    elif name == "gbm":
        est = HistGradientBoostingRegressor(max_depth=int(c) if c is not None else 3, max_iter=60, learning_rate=0.06, min_samples_leaf=100, l2_regularization=1.0, random_state=seed)
    elif name == "mlp":
        est = MLPRegressor(hidden_layer_sizes=(int(c) if c is not None else 16,), alpha=1e-1, max_iter=120, learning_rate_init=0.01, random_state=seed, early_stopping=False)
    elif name == "rff":
        from ..ml.complexity import RandomFeatureRidge

        est = RandomFeatureRidge(components=int(c) if c is not None else 64, bandwidth=1.0, alpha=1.0, draws=1, random_state=seed)
    else:
        raise ValueError(f"model must be one of {MODEL_NAMES}")
    return make_pipeline(StandardScaler(), est)


def block_plan(n_dates: int, horizon: int, first_test: int | None = None, step: int = 42, window: str = "expanding", rolling: int = 756):
    first = int(first_test if first_test is not None else max(int(0.4 * n_dates), 120))
    if first + step > n_dates:
        raise ValueError("too few dates for a walk-forward test: need at least first_test + one block")
    return walk_forward_splits(n_dates, first, int(step), purge=int(horizon), embargo=0, window=window, rolling_days=int(rolling))


def walk_forward(panel: Panel, factory, features=None, first_test: int | None = None, step: int = 42, window: str = "expanding", sample_weight_fn=None, return_models: bool = False, rolling: int = 756):
    """Out-of-sample predictions for every date from ``first_test`` on. ``factory()`` returns a fresh estimator. At each block the model is fitted on dates before the block minus ``horizon`` (rows whose label
    window had ended) and predicts the block. ``features`` selects columns; ``sample_weight_fn(train_X, train_dates, test_X)`` may return fit weights (used by importance weighting). Returns the prediction
    Series aligned to ``panel.y`` (NaN before the first test date)."""
    cols = list(features) if features is not None else list(panel.X.columns)
    dates = panel.dates
    splits = block_plan(len(dates), panel.horizon, first_test, step, window, rolling)
    Xv = panel.X[cols]
    d_idx = Xv.index.get_level_values(0)
    pos = pd.Series(np.arange(len(dates)), index=dates)
    row_pos = pos.reindex(d_idx).to_numpy()
    yv = panel.y.to_numpy(dtype=float)
    pred = np.full(len(Xv), np.nan)
    models = []
    for sp in splits:
        tr = np.isin(row_pos, sp.train) & np.isfinite(yv)
        te = np.isin(row_pos, sp.test)
        if tr.sum() < 100 or te.sum() == 0:
            continue
        est = factory()
        if sample_weight_fn is not None:
            w = sample_weight_fn(Xv.iloc[np.where(tr)[0]], Xv.iloc[np.where(te)[0]])
            last = list(est.named_steps)[-1] if hasattr(est, "named_steps") else None
            est.fit(Xv.to_numpy()[tr], yv[tr], **({f"{last}__sample_weight": w} if last else {"sample_weight": w}))
        else:
            est.fit(Xv.to_numpy()[tr], yv[tr])
        pred[te] = est.predict(Xv.to_numpy()[te])
        if return_models:
            models.append((sp, est))
    out = pd.Series(pred, index=Xv.index, name="pred")
    return (out, models) if return_models else out


@checked_counts(non_negative=('min_assets',), whole=('min_assets',))
def daily_ic(pred: pd.Series, y: pd.Series, method: str = "spearman", min_assets: int = 5) -> pd.Series:
    """Cross-sectional correlation of forecasts and labels on each date (the date's own cross-section). A date on which the forecast is constant (the naive model) scores 0."""
    df = pd.concat([pred.rename("p"), y.rename("y")], axis=1).dropna()
    if df.empty:
        return pd.Series(dtype=float)
    if method == "spearman":
        df = df.groupby(level=0).rank()
    g = df.groupby(level=0)
    n = g["p"].transform("count")
    df = df[n >= min_assets]
    dm = df - df.groupby(level=0).transform("mean")
    num = (dm["p"] * dm["y"]).groupby(level=0).sum()
    den = np.sqrt((dm["p"] ** 2).groupby(level=0).sum() * (dm["y"] ** 2).groupby(level=0).sum())
    out = num / den.replace(0, np.nan)
    out[den == 0] = 0.0                                                                       # a constant forecast (or label) has no ranking skill: IC 0, not undefined
    return out.dropna()


def score(pred: pd.Series, y: pd.Series, horizon: int = 1) -> dict:
    """Mean daily rank IC with HAC inference, the IC information ratio, and the out-of-sample R^2 against the zero forecast (the labels are demeaned by date)."""
    ic = daily_ic(pred, y)
    h = hac_mean(ic.to_numpy(), max(int(horizon) - 1, 0))
    ok = pred.notna() & y.notna()
    sse0 = float((y[ok] ** 2).sum())
    r2 = float(1 - ((y[ok] - pred[ok]) ** 2).sum() / sse0) if sse0 > 0 and ok.any() else float("nan")
    sd = float(ic.std(ddof=1)) if len(ic) > 2 else float("nan")
    return {"ic": h["mean"], "ic_t": h["t"], "ic_se": h["se"], "n_dates": int(len(ic)), "ic_ir": float(ic.mean() / sd) if sd and sd > 0 else float("nan"), "oos_r2": r2}


def paired_ic_test(a: pd.Series, b: pd.Series, y: pd.Series, horizon: int = 1) -> dict:
    """Is model ``a`` better than ``b``? The date-by-date difference of the two daily rank ICs with a HAC t (``horizon - 1`` lags). Positive mean: ``a`` ranks better."""
    ia, ib = daily_ic(a, y), daily_ic(b, y)
    d = (ia - ib).dropna()
    h = hac_mean(d.to_numpy(), max(int(horizon) - 1, 0))
    return {"mean_ic_difference": h["mean"], "t": h["t"], "p_two_sided": h["p"], "n_dates": h["n"], "se": h["se"]}


def clone_model(est):
    return clone(est)
