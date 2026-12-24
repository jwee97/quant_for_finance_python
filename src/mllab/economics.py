"""Economic loss functions, utility-aware training and regime-conditioned evaluation (MASTER_SPEC 14).

**Losses.** A forecast is used to take a position; what matters is what the position earns. :func:`economic_scores` evaluates one set of out-of-sample forecasts under several losses side by side: squared error,
absolute error, a directional loss (the size of the return when the sign is wrong), and the realised mean-variance utility of the position ``w = cap tanh(pred / (gamma sigma^2) / cap)`` net of a proportional
cost on position changes. The ranking of models can differ between losses: a model with the smaller squared error need not earn more.

**Utility-aware training.** :func:`train_utility` fits a linear forecaster by maximising, over the training rows, the mean of ``w y - (gamma/2) sigma^2 w^2 - c |dw|`` with position ``w = x'beta`` (or ``cap tanh(x'beta/cap)``).
In the plain case (linear position, no cost) the optimum is EXACTLY ``beta = beta_OLS / (gamma sigma^2)``: training for utility and training for squared error coincide up to scale, which the tests verify to
1e-7. They differ only when something breaks the quadratic structure: a position cap, a cost on trading, an asymmetric objective. Whether that difference pays out of sample is an empirical question answered
by :func:`utility_comparison`, including when it does not.

**Regime-conditioned evaluation.** :func:`regime_ic` reports a model's out-of-sample daily rank IC by bins of a causal state (expanding quantiles of its own past: no bin uses the future) with HAC t's; the
regime is a description of the past, and an IC difference between regimes is an association, not a cause.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..alphalab.signal_eval import conditional_ic
from . import core as cm


def _wide(s: pd.Series) -> pd.DataFrame:
    return s.unstack("asset") if isinstance(s.index, pd.MultiIndex) else s.to_frame()


def positions(pred: pd.Series, gamma: float, sigma2: float, cap: float, squash: str = "tanh") -> pd.Series:
    """The mean-variance position ``pred / (gamma sigma^2)`` bounded by ``cap``: smoothly (``cap tanh(. / cap)``, the map utility training optimises) or by clipping."""
    raw = pred / (gamma * sigma2)
    return cap * np.tanh(raw / cap) if squash == "tanh" else raw.clip(-cap, cap)


@checked_counts(positive=('horizon',), non_negative=('burn_in',), whole=('horizon','burn_in'))
def pit_sigma2(y: pd.Series, horizon: int = 1, burn_in: int = 20) -> pd.Series:
    """The variance of the labels KNOWN at each date (pooled over assets): the expanding variance of the labels of dates ``u <= t - horizon`` of the evaluated sample (the label of date ``u`` is known only
    ``horizon`` dates later), per row; ``NaN`` for the first ``burn_in + horizon - 1`` dates, which only supply the estimate. A position sized with it never uses a label realised after the decision."""
    d = y.index.get_level_values(0)
    g = pd.DataFrame({"y": y.to_numpy(float), "d": d})
    g["y2"] = g["y"] ** 2
    per = g.groupby("d").agg(n=("y", "size"), s1=("y", "sum"), s2=("y2", "sum")).sort_index()
    cum = per.cumsum().shift(int(horizon))                                           # known at date t: the labels of dates <= t - horizon
    var = (cum["s2"] / cum["n"] - (cum["s1"] / cum["n"]) ** 2) * cum["n"] / (cum["n"] - 1.0)
    var[np.arange(len(var)) < int(burn_in) + int(horizon) - 1] = np.nan
    return pd.Series(var.reindex(d).to_numpy(), index=y.index, name="sigma2")


@checked_counts(positive=('horizon',), whole=('horizon',))
def economic_scores(pred: pd.Series, y: pd.Series, gamma: float = 5.0, cost_bps: float = 5.0, cap: float = 1.0, horizon: int = 1, sigma2: float | pd.Series | None = None, burn_in: int = 20) -> dict:
    """Out-of-sample losses of one forecast set: ``mse``, ``mae``, ``directional`` (mean of ``|y|`` where the sign is wrong), and for the positions ``w = cap tanh(pred / (gamma sigma^2) / cap)``. ``sigma2``
    sizes the positions and must be known at the decision: pass the TRAINING-window variance (a number, or a Series aligned to ``pred`` with the variance of each row's training window); by default it is
    the expanding variance of the labels known at each date (:func:`pit_sigma2`; the first ``burn_in`` dates only supply the estimate and are not scored), never the variance of all the evaluated labels (which
    would let a position at date t depend on labels realised after t). ``utility`` (mean of ``w y - gamma/2 sigma^2 w^2 - cost |dw|`` per asset-date), ``gross_return``, ``turnover`` and the annualised ``sharpe`` of the equal-weight
    book of positions (periods = dates; for ``horizon`` > 1 the labels overlap and the Sharpe is indicative only)."""
    ok = pred.notna() & y.notna()
    if sigma2 is None:
        s2_all = pit_sigma2(y[ok], horizon, burn_in).reindex(pred.index)
    elif isinstance(sigma2, pd.Series):
        s2_all = sigma2.reindex(pred.index)
    else:
        s2_all = pd.Series(float(sigma2), index=pred.index)
    ok = ok & s2_all.notna()
    p, t, s2 = pred[ok], y[ok], s2_all[ok]
    w = positions(p, gamma, s2, cap)
    W = _wide(w)
    dw = W.diff().abs().fillna(0.0)
    c = cost_bps * 1e-4 * dw.stack().reindex(w.index).fillna(0.0)
    u = w * t - 0.5 * gamma * s2 * w ** 2 - c
    book = (w * t - c).groupby(level=0).mean()
    return {"mse": float(((p - t) ** 2).mean()), "mae": float((p - t).abs().mean()), "directional": float((t.abs() * (np.sign(p) != np.sign(t))).mean()), "utility": float(u.mean()), "gross_return": float((w * t).mean()),
            "turnover": float(dw.stack().mean()), "sharpe": float(book.mean() / book.std(ddof=1) * np.sqrt(252)) if book.std(ddof=1) > 0 else float("nan"), "n": int(ok.sum()), "sigma2": float(s2.iloc[0]) if len(s2) else float("nan"), "sigma2_last": float(s2.iloc[-1]) if len(s2) else float("nan")}


def _objective(beta, X, y, W_shape, gamma, sigma2, cost, cap, smooth=1e-4):
    z = X @ beta
    w = z if cap is None else cap * np.tanh(z / cap)
    u = np.mean(w * y - 0.5 * gamma * sigma2 * w ** 2)
    if cost > 0:
        Wm = w.reshape(W_shape)                                                              # dates x assets, in time order
        d = np.diff(Wm, axis=0)
        u -= cost * np.mean(np.sqrt(d ** 2 + smooth ** 2) - smooth)
    return -u


def train_utility(X: np.ndarray, y: np.ndarray, gamma: float = 5.0, sigma2: float | None = None, cost: float = 0.0, cap: float | None = None, W_shape: tuple | None = None, beta0=None) -> dict:
    """Maximise the mean-variance utility of ``w = x'beta`` (``cap tanh(x'beta / cap)`` if ``cap``) over rows ordered date by date with ``W_shape = (n_dates, n_assets)`` (needed only when ``cost > 0``: trading
    cost is charged on changes of an asset's position from one date to the next, with a smoothed absolute value). Returns ``beta`` (L-BFGS-B), the utility reached and the OLS ``beta / (gamma sigma^2)``."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    s2 = float(np.var(y)) if sigma2 is None else float(sigma2)
    if cost > 0 and (W_shape is None or W_shape[0] * W_shape[1] != len(y)):
        raise ValueError("a trading cost needs W_shape = (n_dates, n_assets) matching the rows")
    ols = np.linalg.lstsq(X, y, rcond=None)[0] / (gamma * s2)
    b0 = ols.copy() if beta0 is None else np.asarray(beta0, float)
    if cost == 0 and cap is None:
        beta = ols                                                                            # the exact solution: no iteration needed
        return {"beta": beta, "utility": -_objective(beta, X, y, W_shape, gamma, s2, 0.0, None), "ols_over_gamma_sigma2": ols, "converged": True}
    r = minimize(_objective, b0, args=(X, y, W_shape, gamma, s2, cost, cap), method="L-BFGS-B", options={"maxiter": 200})
    return {"beta": r.x, "utility": float(-r.fun), "ols_over_gamma_sigma2": ols, "converged": bool(r.success)}


def utility_comparison(panel: cm.Panel, gamma: float = 5.0, cost_bps: float = 20.0, cap: float = 1.0, first_test: int | None = None, step: int = 42, seed: int = 0) -> dict:
    """Walk-forward: a ridge forecaster trained for squared error (same position map) against a linear forecaster trained for NET utility (tanh cap, cost on position changes) on the
    same training windows; both scored out of sample by :func:`economic_scores`. Features are standardised on the training rows only."""
    cols = list(panel.X.columns)
    splits = cm.block_plan(len(panel.dates), panel.horizon, first_test, step)
    pos = pd.Series(np.arange(len(panel.dates)), index=panel.dates).reindex(panel.X.index.get_level_values(0)).to_numpy()
    Xv, yv = panel.X.to_numpy(float), panel.y.to_numpy(float)
    n_assets = len(panel.assets)
    pm, pu = np.full(len(yv), np.nan), np.full(len(yv), np.nan)
    s2row = np.full(len(yv), np.nan)                                                         # the TRAINING-window variance that sized each test row's position
    c = cost_bps * 1e-4
    for sp in splits:
        tr = np.isin(pos, sp.train) & np.isfinite(yv)
        te = np.isin(pos, sp.test)
        mu, sd = Xv[tr].mean(0), Xv[tr].std(0) + 1e-12
        Z = (Xv - mu) / sd
        s2 = float(yv[tr].var())
        nd = int(tr.sum() // n_assets)
        if tr.sum() % n_assets or nd < 30:
            continue
        ols = np.linalg.lstsq(Z[tr], yv[tr], rcond=None)[0]
        s2row[te] = s2
        pm[te] = Z[te] @ ols
        u = train_utility(Z[tr], yv[tr], gamma, s2, c, cap, (nd, n_assets), ols / (gamma * s2))
        pu[te] = (Z[te] @ u["beta"]) * (gamma * s2)                                          # so that positions() recovers the trained position exactly
    idx = panel.X.index
    pm, pu, s2row = pd.Series(pm, index=idx), pd.Series(pu, index=idx), pd.Series(s2row, index=idx)
    return {"mse_trained": economic_scores(pm, panel.y, gamma, cost_bps, cap, panel.horizon, s2row), "utility_trained": economic_scores(pu, panel.y, gamma, cost_bps, cap, panel.horizon, s2row),
            "ic_mse": cm.score(pm, panel.y, panel.horizon)["ic"], "ic_utility": cm.score(pu, panel.y, panel.horizon)["ic"]}


@checked_counts(non_negative=('lag',), whole=('lag',))
def regime_ic(pred: pd.Series, y: pd.Series, state: pd.Series, n_bins: int = 3, horizon: int = 1, lag: int = 1, min_history: int = 60) -> dict:
    """Daily rank IC of ``pred`` against ``y`` split by a causal state (expanding-quantile bins of ``state`` lagged ``lag`` dates): per bin the count, mean IC and HAC t; top minus bottom; the IC-on-state regression."""
    ic = cm.daily_ic(pred, y)
    return conditional_ic(ic, state, n_bins, horizon, lag, min(min_history, max(len(ic) // 4, 20)))
