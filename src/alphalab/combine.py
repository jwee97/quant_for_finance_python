"""Combining alphas (MASTER_SPEC 13: alpha combination, Bayesian alpha weighting, regime-conditioned alpha weighting).

**Combination.** Signals ``z_k`` (cross-sectionally standardised each date) with correlation matrix ``C`` and correlations ``rho_k`` with the next return. The linear combination ``w'z`` has IC
``w'rho / sqrt(w'Cw)``, maximised by ``w* proportional to C^(-1) rho`` with ``IC*^2 = rho' C^(-1) rho``. When the return is ``y = beta'z + noise`` then ``rho = C beta / sd(y)`` and ``w* proportional to beta``: the
optimal weights are the regression coefficients, NOT the ICs (IC weighting is optimal only when the signals are uncorrelated). :func:`walk_forward_combination` forms weights at each refit date from information
that was known then (the IC of date ``u`` needs the return up to ``u + horizon`` and is used only from ``u + horizon`` on), applies them until the next refit and reports every method's out-of-sample IC.

**Bayesian weighting.** ICs are noisy: with 200 dates and a cross-section of 50 the standard error of a mean IC is about 0.0015 against typical means of 0.02-0.05, and across many signals the best-looking
mean is biased upward. :func:`bayes_ic` treats the mean ICs ``theta_k`` as draws from a common normal distribution (empirical Bayes, normal-normal): ``theta_k ~ N(mu0, tau^2)``, estimate
``theta_hat_k ~ N(theta_k, s_k^2)``; the posterior mean shrinks each estimate by ``B_k = s_k^2 / (s_k^2 + tau^2)`` towards ``mu0`` and the posterior variance is ``(1 - B_k) s_k^2``, with ``mu0`` and ``tau^2``
estimated from the cross-section of estimates (method of moments). The hyper-parameter uncertainty is ignored, so the intervals are slightly too narrow when there are few signals. :func:`local_level_filter` is the
dynamic version: ``theta_t = theta_(t-1) + eta_t`` (random-walk IC) observed with noise, the Kalman filter, filtered only.

**Regime-conditioned weighting.** :func:`regime_weights` estimates each signal's mean IC separately in each regime, weighting each past date's IC by the regime's FILTERED probability on that date (filtered, never
smoothed: probabilities known at ``u`` use observations to ``u`` only) and mixes the regime-specific IC vectors with today's filtered probabilities. It is a prediction device: the regime-IC link is an
association estimated on the past, and a regime filter that is wrong (or an IC that does not depend on the regime) leaves it no better than the unconditional weights; the negative control is in the tests.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from scipy import stats

from ..models.regression import cross_sectional_ic
from . import ic as icm


def zscore_rows(frame: pd.DataFrame) -> pd.DataFrame:
    sd = frame.std(axis=1, ddof=0).replace(0, np.nan)
    return frame.sub(frame.mean(axis=1), axis=0).div(sd, axis=0)


def optimal_ic_weights(corr, rho, ridge: float = 0.0) -> np.ndarray:
    """``w proportional to (C + ridge I)^(-1) rho``, scaled to ``sum|w| = 1``; ``C`` the cross-sectional correlation matrix of the signals, ``rho`` their ICs."""
    C, r = np.asarray(corr, float), np.asarray(rho, float)
    w = np.linalg.solve(C + ridge * np.eye(len(r)), r)
    s = np.abs(w).sum()
    return w / s if s > 0 else w


def combined_ic(corr, rho, w) -> float:
    """The population IC of the combination ``w'z``: ``w'rho / sqrt(w'Cw)``."""
    C, r, w = np.asarray(corr, float), np.asarray(rho, float), np.asarray(w, float)
    return float(w @ r / np.sqrt(w @ C @ w))


def apply_weights(signals: dict[str, pd.DataFrame], weights: pd.DataFrame) -> pd.DataFrame:
    """The combined signal ``sum_k w[t, k] z_k[t]`` from standardised signals and a dates x signals weight frame (a date with a missing weight, or any missing signal, is missing)."""
    names = list(signals)
    idx = weights.index
    out = None
    for k in names:
        z = zscore_rows(signals[k]).reindex(idx)
        term = z.mul(weights[k], axis=0)
        out = term if out is None else out + term
    return out


def ic_matrix(signals: dict[str, pd.DataFrame], forward: pd.DataFrame, method: str = "pearson", min_assets: int = 8) -> pd.DataFrame:
    """The IC of every signal on every date (dates x signals); the IC of date ``u`` is KNOWN only at ``u + horizon``."""
    return pd.DataFrame({k: cross_sectional_ic(v, forward, method, min_assets) for k, v in signals.items()})


@checked_counts(positive=('step',), whole=('step',))
def signal_corr_known(zs: dict[str, pd.DataFrame], upto: int, step: int = 5) -> np.ndarray:
    """The mean cross-sectional correlation matrix of the standardised signals over dates ``0 .. upto`` (signals only: nothing about returns)."""
    names = list(zs)
    mats = []
    for i in range(0, upto + 1, step):
        M = np.column_stack([zs[n].iloc[i].to_numpy() for n in names])
        ok = np.isfinite(M).all(axis=1)
        if ok.sum() >= 8:
            mats.append(np.corrcoef(M[ok], rowvar=False))
    return np.nanmean(np.stack(mats), axis=0) if mats else np.eye(len(names))


@checked_counts(positive=('horizon', 'min_history', 'refit_every', 'window'), whole=('horizon', 'min_history', 'refit_every', 'window'))
def walk_forward_combination(signals: dict[str, pd.DataFrame], forward: pd.DataFrame, horizon: int = 1, methods=("equal", "ic", "icir", "optimal"), min_history: int = 250, refit_every: int = 21,
                             ridge: float = 0.1, window: int | None = None, ic_method: str = "pearson", min_assets: int = 8) -> dict:
    """Out-of-sample combination of signals. At a refit date ``r`` the IC of each signal is estimated from dates ``u <= r - horizon`` (``window`` of them if given, else all since the start), and the weights are held
    until the next refit. Methods: ``equal`` (equal weights), ``ic`` (proportional to the mean IC), ``icir`` (to mean/sd of the IC), ``optimal`` (``C^(-1) rho`` with ridge ``ridge`` on the standardised ``C``;
    ``C`` from signal values to date ``r``), ``bayes`` (the same with the empirical-Bayes POSTERIOR mean ICs of :func:`bayes_ic` in place of the raw means: ``(C + ridge I)^(-1) theta_post``, at least 3 signals). Negative weights are allowed (a signal with a negative IC is used inverted). Returns the weights by method, the combined signals' ICs (``ic_oos``) from
    the first refit on, and a summary table with each single signal for comparison."""
    names = list(signals)
    if len(names) < 2:
        raise ValueError("need at least two signals to combine")
    zs = {k: zscore_rows(v) for k, v in signals.items()}
    ics = ic_matrix(signals, forward, ic_method, min_assets)
    idx = ics.index
    n = len(idx)
    if n < min_history + 60:
        raise ValueError(f"need at least {min_history + 60} dates with an IC, got {n}")
    W = {m: pd.DataFrame(np.nan, index=idx, columns=names) for m in methods}
    for r in range(min_history, n, refit_every):
        hi = r - int(horizon) + 1                                            # IC dates u <= r - horizon  (positions 0 .. r - horizon)
        lo = 0 if window is None else max(0, hi - int(window))
        past = ics.iloc[lo:hi]
        mu = past.mean().to_numpy()
        sd = past.std(ddof=1).to_numpy()
        for m in methods:
            if m == "equal":
                w = np.full(len(names), 1.0 / len(names))
            elif m == "ic":
                w = mu / np.abs(mu).sum() if np.abs(mu).sum() > 0 else np.full(len(names), 1.0 / len(names))
            elif m == "icir":
                z = np.where(sd > 0, mu / sd, 0.0)
                w = z / np.abs(z).sum() if np.abs(z).sum() > 0 else np.full(len(names), 1.0 / len(names))
            elif m == "optimal":
                C = signal_corr_known(zs, r)
                w = optimal_ic_weights(C, mu, ridge)
            elif m == "bayes":
                if len(names) < 3:
                    raise ValueError("the 'bayes' method needs at least 3 signals (empirical Bayes estimates the spread of the true ICs)")
                post = bayes_ic(past, horizon, n_draws=200)["table"]["posterior_mean"].to_numpy()            # ICs known at r only (the same `past` as every other method)
                w = bayes_weights(post, signal_corr_known(zs, r), ridge)
            else:
                raise ValueError(f"unknown method {m!r}")
            W[m].iloc[r: r + refit_every] = w
    out, rows = {}, {}
    for m in methods:
        comb = apply_weights(signals, W[m])
        out[m] = cross_sectional_ic(comb, forward, ic_method, min_assets).dropna()
    for k in names:
        out[k] = ics[k].iloc[min_history:].dropna()
    for k, s in out.items():
        h = icm.ic_summary(s, horizon)
        rows[k] = {"mean_ic": h["mean"], "t": h["t"], "ir": h["ir"], "n": h["n"], "kind": "combination" if k in methods else "single signal"}
    return {"weights": W, "ic_oos": out, "summary": pd.DataFrame(rows).T, "min_history": int(min_history), "refit_every": int(refit_every), "horizon": int(horizon)}


@checked_counts(finite=('horizon',))
def bayes_ic(ic: pd.DataFrame, horizon: int = 1, n_draws: int = 4000, seed: int = 0) -> dict:
    """Empirical-Bayes shrinkage of the mean ICs of the columns of ``ic`` (dates x signals).

    ``estimate`` ``theta_hat_k`` and its HAC standard error ``s_k`` (Newey-West, ``horizon - 1`` lags); ``mu0`` the mean of the estimates; ``tau2 = max(0, var(theta_hat) - mean(s^2))`` (method of moments;
    ``var`` with ddof=1); ``shrinkage`` ``B_k = s_k^2 / (s_k^2 + tau2)``; ``posterior_mean = B_k mu0 + (1 - B_k) theta_hat_k``; ``posterior_sd = sqrt((1 - B_k) s_k^2)``; ``p_positive`` the posterior probability that the
    true mean IC is positive; ``p_best`` the probability (from ``n_draws`` posterior draws) that the signal has the largest true mean IC. Needs at least 3 signals."""
    X = ic.dropna(how="all")
    K = X.shape[1]
    if K < 3:
        raise ValueError("empirical Bayes shrinkage needs at least 3 signals to estimate the spread of the true ICs")
    est = X.mean().to_numpy()
    se = np.array([icm._newey_west_se(X[c].dropna().to_numpy(), max(int(horizon) - 1, 0)) for c in X.columns])
    mu0 = float(est.mean())
    tau2 = float(max(0.0, est.var(ddof=1) - np.mean(se ** 2)))
    B = se ** 2 / (se ** 2 + tau2) if tau2 > 0 else np.ones(K)
    pm = B * mu0 + (1 - B) * est
    psd = np.sqrt((1 - B) * se ** 2) if tau2 > 0 else np.zeros(K)
    p_pos = np.where(psd > 0, stats.norm.cdf(pm / np.where(psd > 0, psd, 1)), (pm > 0).astype(float))
    rng = np.random.default_rng(seed)
    draws = pm[None, :] + psd[None, :] * rng.standard_normal((n_draws, K))
    p_best = np.bincount(draws.argmax(axis=1), minlength=K) / n_draws
    tab = pd.DataFrame({"estimate": est, "se": se, "shrinkage": B, "posterior_mean": pm, "posterior_sd": psd, "ci95_low": pm - 1.96 * psd, "ci95_high": pm + 1.96 * psd, "p_positive": p_pos, "p_best": p_best}, index=X.columns)
    return {"table": tab, "mu0": mu0, "tau": float(np.sqrt(tau2)), "tau2": tau2, "mean_se2": float(np.mean(se ** 2)), "n_signals": int(K), "note": "hyper-parameter uncertainty is ignored: intervals are slightly too narrow for few signals"}


def bayes_weights(post_mean, corr=None, ridge: float = 0.1) -> np.ndarray:
    """Weights from posterior mean ICs: ``w proportional to (C + ridge I)^(-1) theta`` if the signal correlation matrix ``C`` is given, else proportional to ``theta``; scaled to ``sum|w| = 1``."""
    th = np.asarray(post_mean, float)
    if corr is None:
        w = th.copy()
    else:
        w = np.linalg.solve(np.asarray(corr, float) + ridge * np.eye(len(th)), th)
    s = np.abs(w).sum()
    return w / s if s > 0 else np.full(len(th), 1.0 / len(th))


def local_level_filter(x, obs_var: float | None = None, state_var: float = 0.0, prior_var: float = 1e6) -> pd.DataFrame:
    """The Kalman filter of the local-level model ``theta_t = theta_(t-1) + eta_t`` (variance ``state_var``), ``x_t = theta_t + eps_t`` (variance ``obs_var``): the filtered mean and variance of ``theta_t``
    given ``x_1 .. x_t`` (diffuse start; ``prior_var`` is kept for compatibility and unused). With ``state_var = 0`` it is the running mean; with ``state_var`` large it follows the latest observation. ``obs_var=None`` (default) uses the EXPANDING sample variance
    of ``x_1 .. x_t`` at each date (point in time: a rewritten future never changes an earlier filtered value; the variance at the first date is undefined, NaN); pass a number to fix it."""
    s = pd.Series(x).dropna()
    v = np.asarray(s, float)
    out = np.full((len(v), 2), np.nan)
    m, p = 0.0, 1.0                                                          # p = P / r: the state variance in units of the observation variance (the gain depends on this ratio only)
    for t, y in enumerate(v):
        if obs_var is not None:
            r = float(obs_var)
        elif t >= 1:
            r = max(float(np.var(v[: t + 1], ddof=1)), 1e-300)               # expanding, point in time
        else:
            r = float("nan")
        if t == 0:
            m, p = y, 1.0
            out[t] = (m, r)
            continue
        pp = p + state_var / r
        K = pp / (pp + 1.0)
        m = m + K * (y - m)
        p = (1.0 - K) * pp
        out[t] = (m, p * r)
    return pd.DataFrame(out, index=s.index, columns=["mean", "var"])


@checked_counts(positive=('horizon',), whole=('horizon',))
def regime_weights(ic: pd.DataFrame, probs: pd.DataFrame, horizon: int = 1, min_history: int = 250, min_mass: float = 30.0, normalise: str = "abs") -> dict:
    """Weights at each date from regime-specific mean ICs and the date's filtered regime probabilities.

    For regime ``s`` and signal ``k``, at date ``t``: ``theta_ks(t) = sum_{u <= t - horizon} p[u, s] IC[u, k] / sum_{u <= t - horizon} p[u, s]`` (probabilities known at ``u``). The expected IC today is
    ``sum_s p[t, s] theta_ks(t)`` and the weights are proportional to it (sum of absolute values 1). A regime with probability mass below ``min_mass`` on the past is replaced by the unconditional mean. Returns
    ``weights``, ``expected_ic``, the unconditional weights (``base``) built the same way without the regime split, and ``theta`` (regime IC vectors at the last date)."""
    P = probs.reindex(ic.index)
    if not np.isfinite(P.to_numpy()).any():
        raise ValueError("no regime probabilities on the IC dates")
    names, S = list(ic.columns), P.shape[1]
    X = ic.to_numpy(dtype=float)
    Pv = P.to_numpy(dtype=float)
    n, K = X.shape
    W = np.full((n, K), np.nan)
    Wb = np.full((n, K), np.nan)
    E = np.full((n, K), np.nan)
    theta_last = None
    okrow = np.isfinite(X).all(axis=1) & np.isfinite(Pv).all(axis=1)
    cum_x = np.zeros((S, K))
    cum_p = np.zeros(S)
    cum_all = np.zeros(K)
    cnt = 0
    for t in range(n):
        u = t - int(horizon)                                                  # the IC of date u becomes known at t: add it now (positions 0 .. t - horizon)
        if u >= 0 and okrow[u]:
            for s in range(S):
                cum_x[s] += Pv[u, s] * X[u]
                cum_p[s] += Pv[u, s]
            cum_all += X[u]
            cnt += 1
        if t < min_history or cnt < min_history // 2 or not np.isfinite(Pv[t]).all():
            continue
        base = cum_all / cnt
        theta = np.array([cum_x[s] / cum_p[s] if cum_p[s] >= min_mass else base for s in range(S)])
        e = Pv[t] @ theta
        E[t] = e
        for tgt, vec in ((W, e), (Wb, base)):
            d = np.abs(vec).sum() if normalise == "abs" else 1.0
            tgt[t] = vec / d if d > 0 else 1.0 / K
        theta_last = theta
    return {"weights": pd.DataFrame(W, index=ic.index, columns=names), "base": pd.DataFrame(Wb, index=ic.index, columns=names), "expected_ic": pd.DataFrame(E, index=ic.index, columns=names),
            "theta_last": None if theta_last is None else pd.DataFrame(theta_last, index=list(P.columns), columns=names)}


def pit_state_labels(series: pd.Series, n: int = 2, min_history: int = 120) -> pd.DataFrame:
    """One-hot regime indicators from a state variable by expanding quantiles of its own past (point in time): a deterministic stand-in for filtered probabilities when no model-based filter is available."""
    from .signal_eval import expanding_bins

    b = expanding_bins(series, n, min_history)
    return pd.DataFrame({f"regime_{j}": (b == j).astype(float).where(b.notna()) for j in range(n)})
