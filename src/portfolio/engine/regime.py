"""Regime-conditioned allocation and dynamic risk budgets (MASTER_SPEC section 18).

**Regime-conditioned moments.**  With regime probabilities ``p_t`` (one column per state) the regime-``k`` mean and covariance are the probability-weighted sample moments

    mu_k = sum_t p_tk r_t / sum_t p_tk,   Sigma_k = sum_t p_tk (r_t - mu_k)(r_t - mu_k)' / sum_t p_tk,

shrunk toward the full-sample covariance in proportion to how few observations the regime has (``Sigma_k <- (1 - s_k) Sigma_k + s_k Sigma_all`` with ``s_k = N / (N + n_eff,k)``: a stated heuristic, not
an estimator with a derivation). For next-period probabilities ``q`` the next return is a mixture and its first two moments are exact (the law of total variance):

    mu_bar = sum_k q_k mu_k,    Sigma_bar = sum_k q_k (Sigma_k + (mu_k - mu_bar)(mu_k - mu_bar)').

:func:`mixture_moments` implements this and the tests check it against the moments of a large simulation from the mixture.

**Probabilities are filtered, never smoothed.**  :func:`filtered_regimes` fits a Gaussian hidden Markov model (:func:`src.models.regime_hmm.fit_sticky_hmm`) to the market series **of the window only**,
filters ``P(S_t | x_1..x_t)`` through the window (:func:`filter_hmm`) and propagates with the transition matrix: ``q = (1/h) sum_(j=1..h) p_T A^j``, the average probability of each state over the ``h`` days of the holding period (``h = 1``: the next day). The mixture moments below treat the days of the period as exchangeable draws from that mixture, which ignores the serial dependence of a regime path within the period. Nothing after the decision date enters, so a test that rewrites the
future must leave the decision unchanged. The regime-return link is an *association* estimated on the past (it predicts, it does not explain), a mis-specified filter leaves the allocation no better than
the unconditional one, and the negative control (a world without regimes) is in the tests.

**Allocations.**  ``mixture`` optimises mean-variance on the mixture moments; ``blend`` forms the probability-weighted average ``sum_k q_k w_k`` of the regime-optimal books (a different object: it is not
the optimum of the mixture and the tests show the two differ); ``current`` uses the most likely regime only.

**Dynamic risk budgets.**  :func:`dynamic_risk_budget` blends per-regime risk budgets with the probabilities and solves the risk-budgeting problem exactly (:func:`src.portfolio.risk_parity.risk_parity_weights`,
Spinu's convex formulation), optionally scaling the book to a regime-dependent volatility target; :func:`drawdown_scale` is the exposure multiplier ``clip((1 - dd / dd_max)^p, floor, 1)`` of a book that
de-risks as its own drawdown deepens (a rule, not an optimum; its effect on a simulated path is measured, not assumed).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT

import numpy as np
import pandas as pd

from ...models import regime_hmm as hmm
from ..risk_parity import risk_parity_weights
from .core import EngineConstraints, Objective, solve


def regime_moments(returns: pd.DataFrame, probs: np.ndarray, shrink: bool = True) -> dict:
    """Probability-weighted ``(mu_k, Sigma_k)`` for each state (see the module notes). ``probs`` is ``T x K`` aligned with ``returns``."""
    X = returns.to_numpy(dtype=float)
    P = np.asarray(probs, dtype=float)
    if P.shape[0] != X.shape[0]:
        raise ValueError("one row of probabilities per row of returns")
    T, n = X.shape
    K = P.shape[1]
    full = np.cov(X, rowvar=False).reshape(n, n)
    mus, covs, neff = [], [], []
    for k in range(K):
        w = P[:, k]
        sw = float(w.sum())
        if sw < 1e-9:
            mus.append(X.mean(axis=0))
            covs.append(full.copy())
            neff.append(0.0)
            continue
        mu = (w[:, None] * X).sum(axis=0) / sw
        D = X - mu
        S = (w[:, None] * D).T @ D / sw
        n_eff = sw ** 2 / float((w ** 2).sum())
        if shrink:
            s = n / (n + n_eff)
            S = (1.0 - s) * S + s * full
        mus.append(mu)
        covs.append((S + S.T) / 2.0)
        neff.append(n_eff)
    return {"mu": np.array(mus), "cov": np.array(covs), "n_eff": np.array(neff), "full_cov": full}


def mixture_moments(q, mus, covs) -> tuple[np.ndarray, np.ndarray]:
    """``mu_bar = sum q_k mu_k`` and ``Sigma_bar = sum q_k (Sigma_k + (mu_k - mu_bar)(mu_k - mu_bar)')``."""
    q = np.asarray(q, dtype=float)
    if (q < -1e-12).any() or abs(q.sum() - 1.0) > 1e-8:
        raise ValueError("the regime probabilities must be non-negative and sum to one")
    mus, covs = np.asarray(mus, dtype=float), np.asarray(covs, dtype=float)
    mu = q @ mus
    dev = mus - mu
    cov = np.einsum("k,kij->ij", q, covs) + np.einsum("k,ki,kj->ij", q, dev, dev)
    return mu, (cov + cov.T) / 2.0


@checked_counts(positive=('horizon',), whole=('horizon',))
@checked_counts(positive=('n_init',), finite=('n_states', 'horizon'), maximum={'n_init': MAX_COUNT, 'horizon': MAX_COUNT})
def filtered_regimes(returns: pd.DataFrame, n_states: int = 2, *, kappa: float = 10.0, seed: int = 0, n_init: int = 3, horizon: int = 1) -> dict:
    """Fit a Gaussian HMM on the equal-weight market series of ``returns`` (the window ONLY), filter through the window and propagate one step. Returns the filtered probabilities of every row
    (``probs``, causal), the next-period probabilities ``q`` and the fit."""
    mkt = returns.mean(axis=1).to_numpy(dtype=float)[:, None]
    res = hmm.fit_sticky_hmm(mkt, n_states=n_states, kappa=kappa, n_init=n_init, seed=seed)
    flt = hmm.filter_hmm(mkt, res.fit)
    P = np.asarray(flt["probs"], dtype=float)
    A = res.fit.transmat
    step, acc, cur = P[-1], np.zeros(P.shape[1]), P[-1]
    for _ in range(max(int(horizon), 1)):                                                   # the holding period spans `horizon` days: average the 1..h-step-ahead probabilities
        cur = cur @ A
        acc += cur
    q = acc / max(int(horizon), 1)
    q = q / q.sum()
    vol = np.sqrt(np.array([float(c[0, 0]) for c in res.fit.covars]))
    return {"probs": P, "q": q, "fit": res.fit, "transition": res.fit.transmat, "state_mean": res.fit.means[:, 0], "state_vol": vol, "degenerate": bool(res.fit.is_degenerate), "converged": bool(res.fit.converged)}


@checked_counts(positive=('horizon',), whole=('horizon',))
def path_regimes(returns: pd.DataFrame, path: pd.DataFrame, horizon: int = 1) -> dict:
    """The regime objects of :func:`filtered_regimes` from an EXTERNAL filtered probability path (one row per date, one column per state), e.g. the real-time filtered probabilities of the regime lab.

    Only the rows of ``returns`` whose date is on the path are used (the path must be a subset of the window's dates). The transition matrix is estimated from the path by soft counts over pairs of
    consecutive window days, ``A_ij = sum_t p_t(i) p_(t+1)(j) / sum_t p_t(i)`` (a pair that skips a window day is not counted), and the next-period probabilities propagate the LAST path row, ``q = (1/h) sum_(j=1..h)
    p_T A^j``, exactly as for the internal filter. Nothing dated after the last path row is used. Raises ``ValueError`` if a path date is not a date of the window."""
    clean = returns.dropna(how="any")
    missing = path.index.difference(clean.index)
    if len(missing):
        raise ValueError(f"{len(missing)} date(s) of the regime path are not rows of the window")
    X = clean.loc[path.index]
    P = path.to_numpy(dtype=float)
    K = P.shape[1]
    pos = clean.index.get_indexer(path.index)
    num, den = np.zeros((K, K)), np.zeros(K)
    for t in range(len(P) - 1):
        if pos[t + 1] - pos[t] == 1:
            num += np.outer(P[t], P[t + 1])
            den += P[t]
    A = np.where(den[:, None] > 1e-9, num / np.maximum(den[:, None], 1e-300), np.full((K, K), 1.0 / K))
    A = A / A.sum(axis=1, keepdims=True)
    cur, acc = P[-1], np.zeros(K)
    for _ in range(max(int(horizon), 1)):
        cur = cur @ A
        acc += cur
    q = acc / max(int(horizon), 1)
    q = q / q.sum()
    w = P / np.maximum(P.sum(axis=0, keepdims=True), 1e-12)
    state_mean = np.array([float((w[:, k] * X.mean(axis=1).to_numpy()).sum()) for k in range(K)])
    state_vol = np.sqrt(np.array([float((w[:, k] * (X.mean(axis=1).to_numpy() - state_mean[k]) ** 2).sum()) for k in range(K)]))
    return {"probs": P, "q": q, "returns": X, "transition": A, "state_mean": state_mean, "state_vol": state_vol, "degenerate": False, "converged": True, "external": True}


@checked_counts(positive=('horizon',), whole=('horizon',))
@checked_counts(finite=('n_states', 'horizon'), maximum={'horizon': MAX_COUNT})
def regime_conditioned_weights(returns: pd.DataFrame, cons: EngineConstraints | None = None, *, n_states: int = 2, mode: str = "mixture", risk_aversion: float = 5.0, horizon: int = 21,
                               use_means: bool = True, kappa: float = 10.0, seed: int = 0, w0: pd.Series | None = None, linear_cost: float = 0.0, external_path: pd.DataFrame | None = None) -> dict:
    """Allocation from regime-conditioned moments of the window ``returns`` (period = one day; moments scaled by ``horizon`` days). ``use_means=False`` takes the regime means as zero, so only the covariance is
    regime-dependent (the usual honest default: regime means are the least reliable inputs)."""
    if mode not in ("mixture", "blend", "current"):
        raise ValueError("mode must be mixture, blend or current")
    clean = returns.dropna(how="any")
    assets = list(clean.columns)
    if external_path is not None:
        reg = path_regimes(clean, external_path, horizon=horizon)
        clean = reg["returns"]                                                          # the rows on the path: probabilities are known there, and only there
    else:
        reg = filtered_regimes(clean, n_states, kappa=kappa, seed=seed, horizon=horizon)
    mom = regime_moments(clean, reg["probs"])
    mus = mom["mu"] * horizon if use_means else np.zeros_like(mom["mu"])
    covs = mom["cov"] * horizon
    cons = cons or EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None)
    q = reg["q"]

    def one(mu, cov):
        return solve(Objective(cov=pd.DataFrame(cov, index=assets, columns=assets), mu=pd.Series(mu, index=assets), risk_aversion=risk_aversion, w0=w0, linear_cost=linear_cost), cons)

    per_regime = [one(mus[k], covs[k]) for k in range(len(q))]
    if mode == "mixture":
        mu_bar, cov_bar = mixture_moments(q, mus, covs)
        sol = one(mu_bar, cov_bar)
        weights = sol.weights
    elif mode == "current":
        k = int(np.argmax(q))
        sol = per_regime[k]
        weights = sol.weights
    else:
        if any(s.status != "optimal" for s in per_regime):
            bad = next(s for s in per_regime if s.status != "optimal")
            return {"status": bad.status, "reason": bad.reason, "weights": None, "regimes": reg, "per_regime": per_regime}
        weights = sum(q[k] * per_regime[k].weights for k in range(len(q)))
        sol = per_regime[int(np.argmax(q))]
    status = "optimal" if weights is not None and all(s.status == "optimal" for s in ([sol] if mode != "blend" else per_regime)) else (sol.status if sol else "failed")
    return {"status": status, "reason": getattr(sol, "reason", ""), "weights": weights, "next_probabilities": q, "state_mean": reg["state_mean"], "state_vol": reg["state_vol"], "transition": reg["transition"],
            "regime_weights": {k: (s.weights if s.weights is not None else None) for k, s in enumerate(per_regime)}, "n_eff": mom["n_eff"], "degenerate": reg["degenerate"], "converged": reg["converged"], "mode": mode,
            "solution": sol, "use_means": use_means, "external_path": external_path is not None}


def dynamic_risk_budget(cov: pd.DataFrame, q, budgets: dict, *, vol_targets: dict | None = None, vol_floor_cap: float | None = None) -> dict:
    """Weights whose risk contributions equal the probability-blended budget ``b = sum_k q_k b_k`` (Spinu risk budgeting, exact), then scaled to the blended volatility target
    ``sigma* = sum_k q_k sigma*_k`` when targets are given (``vol_floor_cap`` caps the gross exposure of that scaling; the remainder is cash). Budgets are normalised to sum to one."""
    assets = list(cov.columns)
    q = np.asarray(q, dtype=float)
    keys = list(budgets)
    if len(q) != len(keys):
        raise ValueError("one probability per budget vector")
    B = np.array([pd.Series(budgets[k]).reindex(assets).to_numpy(dtype=float) for k in keys])
    if (B < 0).any() or np.isnan(B).any() or (B.sum(axis=1) <= 0).any():
        raise ValueError("risk budgets must be non-negative, complete and not all zero")
    B = B / B.sum(axis=1, keepdims=True)
    b = q @ B
    w = risk_parity_weights(cov, pd.Series(b, index=assets))
    vol = float(np.sqrt(w.to_numpy() @ cov.to_numpy() @ w.to_numpy()))
    scale = 1.0
    target = None
    if vol_targets is not None:
        target = float(q @ np.array([float(vol_targets[k]) for k in keys]))
        scale = target / vol if vol > 0 else 1.0
        if vol_floor_cap is not None:
            scale = min(scale, float(vol_floor_cap))
    book = w * scale
    return {"weights": book, "budget": pd.Series(b, index=assets), "unit_weights": w, "scale": float(scale), "volatility_before_scaling": vol, "volatility_after": float(vol * scale), "target": target,
            "cash": float(1.0 - book.sum())}


def drawdown_scale(drawdown: float, max_drawdown: float, power: float = 1.0, floor: float = 0.0) -> float:
    """Exposure multiplier ``clip((1 - dd / dd_max)^power, floor, 1)`` for a book currently ``drawdown`` below its peak (both as positive fractions)."""
    if max_drawdown <= 0 or power <= 0 or not 0.0 <= floor <= 1.0 or drawdown < 0:
        raise ValueError("max_drawdown and power are positive, the floor is in [0, 1] and the drawdown is not negative")
    return float(np.clip(max(1.0 - drawdown / max_drawdown, 0.0) ** power, floor, 1.0))


def simulate_drawdown_control(returns: np.ndarray, max_drawdown: float, power: float = 1.0, floor: float = 0.0) -> dict:
    """Apply :func:`drawdown_scale` day by day to a book with the given daily returns (the exposure at ``t`` uses the drawdown through ``t - 1`` only) and report both paths' maximum drawdown
    (compounded). A path in which the control did nothing is reported as such."""
    r = np.asarray(returns, dtype=float)
    eq, peak, scales, out = 1.0, 1.0, [], []
    for x in r:
        dd = 1.0 - eq / peak
        s = drawdown_scale(dd, max_drawdown, power, floor)
        scales.append(s)
        eq *= 1.0 + s * x
        peak = max(peak, eq)
        out.append(s * x)
    out = np.array(out)

    def mdd(x):
        e = np.cumprod(1.0 + x)
        return float((1.0 - e / np.maximum.accumulate(e)).max())

    return {"controlled_returns": out, "scales": np.array(scales), "max_drawdown_uncontrolled": mdd(r), "max_drawdown_controlled": mdd(out), "mean_scale": float(np.mean(scales)), "n_days": int(len(r)),
            "total_return_uncontrolled": float(np.prod(1 + r) - 1), "total_return_controlled": float(np.prod(1 + out) - 1)}
