"""Regime uncertainty, adaptive model weighting, regime-conditioned covariance / alpha / risk budgets, and changepoint-driven retraining, risk and execution *recommendations* (MASTER_SPEC section 9).

Everything here is a pure function of **real-time (filtered)** regime evidence. Functions that feed an allocation, a retraining decision or an execution rule take either a plain probability array (the
caller asserts it is filtered) or a ``RegimePath``, in which case ``require_realtime`` is called and a smoothed path (or a filtered path with full-sample parameters) raises ``LookAheadError``.

The policies return documented *recommendations* (dataclasses with the inputs that produced them and a ``reason``): nothing is retrained, resized or traded here. They are heuristics with
stated parameters, **not** estimates of a profit improvement; no claim about profit is made, and none may be made without out-of-sample evidence (``docs/bayesian_regimes.md``).

Mathematics.

* Regime entropy H(p) = -sum_k p_k log p_k, normalised by log K; effective number of regimes exp(H); margin = p_(1) - p_(2).
* **Adaptive model weights** (dynamic model averaging with forgetting, Raftery, Karny and Ettler 2010): w_{t|t-1,m} proportional to w_{t-1|t-1,m}^lambda, w_{t|t,m} proportional to
  w_{t|t-1,m} p_m(y_t). lambda = 1 is Bayesian model averaging (the weights are the posterior model probabilities), lambda -> 0 forgets everything but the latest likelihood. ``predictive``
  weights are the ones a forecast made *before* y_t may use.
* **Mixture covariance** (law of total covariance): Sigma_mix = sum_k p_k Sigma_k + sum_k p_k (mu_k - mu_bar)(mu_k - mu_bar)', mu_bar = sum_k p_k mu_k. It is PSD whenever every Sigma_k is.
* **Soft-assignment moments**: mu_k = sum_t p_tk x_t / sum_t p_tk and Sigma_k analogously, with the *effective sample size* (sum w)^2 / sum w^2 reported.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from dataclasses import asdict, dataclass, field

import numpy as np

from .regime_bayes import RegimePath, as_probs

__all__ = ["regime_entropy", "regime_uncertainty", "adaptive_model_weights", "combine_forecasts", "regime_model_weights", "mixture_covariance", "regime_weighted_moments", "regime_conditional_alpha",
           "fit_apply_regime_alpha", "blend_alpha", "risk_scale", "blend_risk_budgets", "volatility_target_scale", "retrain_signal", "retrain_signal_path", "execution_urgency", "RiskScale",
           "RetrainRecommendation", "UrgencyRecommendation"]


# ------------------------------------------------------------------------------------------------------------------------------------ uncertainty
def regime_entropy(probs, normalised: bool = True) -> np.ndarray:
    """Shannon entropy (nats) of each row; divided by log K if ``normalised`` (0 = certain, 1 = uniform). Works for filtered or smoothed rows: it describes the probabilities it is given."""
    p = np.atleast_2d(np.asarray(probs.probs if isinstance(probs, RegimePath) else probs, float))
    h = -(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0.0)).sum(1)
    return h / np.log(p.shape[1]) if normalised and p.shape[1] > 1 else h


def regime_uncertainty(probs) -> dict:
    p = np.atleast_2d(np.asarray(probs.probs if isinstance(probs, RegimePath) else probs, float))
    srt = np.sort(p, axis=1)[:, ::-1]
    H = regime_entropy(p, normalised=False)
    return {"entropy": H, "normalised_entropy": regime_entropy(p, True), "max_prob": srt[:, 0], "margin": srt[:, 0] - (srt[:, 1] if p.shape[1] > 1 else 0.0), "effective_regimes": np.exp(H),
            "map_state": p.argmax(1)}


# ------------------------------------------------------------------------------------------------------------------------------------ adaptive weighting
def adaptive_model_weights(loglik, forgetting: float = 0.99, prior=None) -> dict:
    """Online model weights from per-model predictive log-likelihoods ``loglik[t, m]`` (log p_m(y_t | y_{<t})).

    Returns ``posterior[t]`` (weights after seeing y_t) and ``predictive[t]`` (weights usable *before* y_t: row t depends on y_{<t} only). Rows sum to one. Filtered by construction.
    """
    L = np.asarray(loglik, float)
    if L.ndim != 2 or L.shape[1] < 1 or not np.isfinite(L).all():
        raise ValueError("loglik must be a finite (T, M) array")
    if not 0.0 < forgetting <= 1.0:
        raise ValueError("forgetting must be in (0, 1]")
    T, M = L.shape
    w = np.full(M, 1.0 / M) if prior is None else np.asarray(prior, float) / np.sum(prior)
    if w.shape != (M,) or np.any(w <= 0):
        raise ValueError("prior must be a positive vector with one entry per model")
    pred, post = np.empty((T, M)), np.empty((T, M))
    for t in range(T):
        lw = forgetting * np.log(w)
        lw -= lw.max()
        wp = np.exp(lw)
        wp /= wp.sum()
        pred[t] = wp
        lw = np.log(wp) + L[t]
        lw -= lw.max()
        w = np.exp(lw)
        w /= w.sum()
        w = np.maximum(w, 1e-300)
        post[t] = w
    return {"predictive": pred, "posterior": post, "forgetting": forgetting, "kind": "filtered"}


def combine_forecasts(forecasts, weights) -> np.ndarray:
    """Weighted combination of model forecasts ``forecasts[t, m]`` with ``weights[t, m]`` (use the *predictive* weights)."""
    f, w = np.asarray(forecasts, float), np.asarray(weights, float)
    if f.shape != w.shape:
        raise ValueError("forecasts and weights must have the same shape")
    return (f * w).sum(1)


def regime_model_weights(regime_probs, table) -> np.ndarray:
    """Model weights implied by the regime posterior: w_t = p_t @ table, ``table[k, m]`` the weight of model m in regime k (rows sum to one). The result sums to one."""
    p = as_probs(regime_probs, "model weighting")
    tb = np.asarray(table, float)
    if tb.ndim != 2 or tb.shape[0] != p.shape[1] or np.any(tb < 0) or np.any(np.abs(tb.sum(1) - 1) > 1e-8):
        raise ValueError("table must be (K, M) with non-negative rows summing to one")
    return p @ tb


# ------------------------------------------------------------------------------------------------------------------------------------ conditioned covariance, alpha
def mixture_covariance(covs, probs, means=None) -> dict:
    """Mixture covariance (and mean) of a K-regime model. ``covs``: list/array of K covariances (d, d); ``probs``: (K,) or (T, K) real-time probabilities; ``means``: optional (K, d) regime means
    (omitting them sets the between-regime term to zero, i.e. all regimes share one mean)."""
    S = np.asarray(covs, float)
    if S.ndim != 3 or S.shape[1] != S.shape[2]:
        raise ValueError("covs must be a list of K square matrices")
    p = as_probs(probs, "a regime-mixture covariance")
    K, d = S.shape[0], S.shape[1]
    if p.shape[1] != K:
        raise ValueError("probs must have one column per regime covariance")
    for k in range(K):
        if not np.allclose(S[k], S[k].T, atol=1e-10) or np.linalg.eigvalsh(0.5 * (S[k] + S[k].T)).min() < -1e-10:
            raise ValueError(f"regime covariance {k} is not symmetric positive semi-definite")
    mu = np.zeros((K, d)) if means is None else np.asarray(means, float)
    if mu.shape != (K, d):
        raise ValueError("means must be (K, d)")
    mbar = p @ mu                                                                          # (T, d)
    within = np.tensordot(p, S, axes=1)                                                    # (T, d, d)
    dev = mu[None, :, :] - mbar[:, None, :]                                                # (T, K, d)
    between = np.einsum("tk,tki,tkj->tij", p, dev, dev)
    cov = 0.5 * (within + between + np.swapaxes(within + between, 1, 2))
    return {"cov": cov[0] if len(p) == 1 else cov, "mean": mbar[0] if len(p) == 1 else mbar, "within": within[0] if len(p) == 1 else within}


def regime_weighted_moments(returns, probs, ridge: float = 1e-10) -> dict:
    """Probability-weighted mean and covariance per regime from the rows given (pass **training rows only**); ``n_eff[k]`` = (sum w)^2 / sum w^2 and ``mass[k]`` = sum w."""
    X = np.asarray(returns, float)
    X = X[:, None] if X.ndim == 1 else X
    P = np.asarray(probs, float)
    if P.shape[0] != X.shape[0] or not np.isfinite(X).all():
        raise ValueError("returns and probs need the same number of finite rows")
    K, d = P.shape[1], X.shape[1]
    mu, cov, neff, mass = np.empty((K, d)), np.empty((K, d, d)), np.empty(K), P.sum(0)
    for k in range(K):
        w = P[:, k]
        s = w.sum()
        if s <= 1e-9:
            raise ValueError(f"regime {k} has no probability mass in these rows")
        mu[k] = w @ X / s
        c = X - mu[k]
        cov[k] = (c * w[:, None]).T @ c / s + ridge * np.eye(d)
        neff[k] = s ** 2 / np.sum(w ** 2)
    return {"mean": mu, "cov": cov, "n_eff": neff, "mass": mass}


def _wcorr(a, b, w):
    s = w.sum()
    ma, mb = w @ a / s, w @ b / s
    va, vb = w @ (a - ma) ** 2 / s, w @ (b - mb) ** 2 / s
    return float(w @ ((a - ma) * (b - mb)) / s / np.sqrt(va * vb)) if va > 0 and vb > 0 else float("nan")


def regime_conditional_alpha(signal, fwd_returns, probs, level: float = 0.95) -> dict:
    """Per-regime probability-weighted mean forward return, weighted IC (Pearson, signal vs forward return) with a Fisher-z interval on the effective sample size, and the weighted OLS slope.

    ``signal[t]`` and ``probs[t]`` are known at t; ``fwd_returns[t]`` is realised after t. This is a *description of an evaluation sample*: to forecast use ``fit_apply_regime_alpha``, which fits on
    rows whose outcomes were already known. It measures association, not causation."""
    from scipy import stats

    s, r, P = np.asarray(signal, float), np.asarray(fwd_returns, float), np.asarray(probs, float)
    if not (len(s) == len(r) == len(P)) or not np.isfinite(s).all() or not np.isfinite(r).all():
        raise ValueError("signal, fwd_returns and probs need the same number of finite rows")
    z = stats.norm.ppf(0.5 + level / 2)
    rows = []
    for k in range(P.shape[1]):
        w = P[:, k]
        mass = float(w.sum())
        neff = mass ** 2 / float(np.sum(w ** 2)) if mass > 0 else 0.0
        row = {"regime": k, "mass": mass, "n_eff": neff}
        if neff < 10:
            rows.append({**row, "note": "insufficient effective sample (< 10)"})
            continue
        ic = _wcorr(s, r, w)
        row.update({"mean_forward_return": float(w @ r / mass), "ic": ic})
        if np.isfinite(ic) and abs(ic) < 1 and neff > 4:
            zc, se = np.arctanh(ic), 1.0 / np.sqrt(neff - 3)
            row["ic_interval"] = [float(np.tanh(zc - z * se)), float(np.tanh(zc + z * se))]
        sm, rm = w @ s / mass, w @ r / mass
        den = w @ (s - sm) ** 2
        row["slope"] = float(w @ ((s - sm) * (r - rm)) / den) if den > 0 else float("nan")
        rows.append(row)
    return {"regimes": rows, "level": level, "kind": "association"}


@checked_counts(positive=('horizon',), whole=('horizon',))
def fit_apply_regime_alpha(signal, fwd_returns, probs, train_end: int, horizon: int = 1) -> dict:
    """Regime-mixture alpha forecast with no look-ahead: per-regime slopes (weighted OLS through the weighted mean) are fitted on rows ``< train_end - horizon`` (outcomes of rows closer than
    ``horizon`` to the end of training were not yet known at ``train_end``) and applied to rows ``>= train_end`` as alpha_t = sum_k p_tk (a_k + b_k s_t). Needs real-time ``probs``."""
    P = as_probs(probs, "a regime-conditioned alpha forecast")
    s, r = np.asarray(signal, float), np.asarray(fwd_returns, float)
    n = len(s)
    cut = int(train_end) - int(horizon)
    if not (len(r) == len(P) == n) or cut < 30 or train_end >= n:
        raise ValueError("need at least 30 usable training rows and some rows after train_end")
    K = P.shape[1]
    a, b = np.zeros(K), np.zeros(K)
    for k in range(K):
        w = P[:cut, k]
        m = w.sum()
        if m <= 1e-9:
            continue
        sm, rm = w @ s[:cut] / m, w @ r[:cut] / m
        den = w @ (s[:cut] - sm) ** 2
        b[k] = (w @ ((s[:cut] - sm) * (r[:cut] - rm)) / den) if den > 0 else 0.0
        a[k] = rm - b[k] * sm
    forecast = (P[train_end:] * (a[None, :] + b[None, :] * s[train_end:, None])).sum(1)
    return {"intercepts": a, "slopes": b, "forecast": forecast, "train_rows": cut, "forecast_start": int(train_end)}


def blend_alpha(alpha_by_regime, probs) -> np.ndarray:
    """Mixture alpha sum_k p_k alpha_k (real-time probabilities)."""
    p = as_probs(probs, "blending regime alphas")
    a = np.asarray(alpha_by_regime, float)
    if a.shape[0] != p.shape[1]:
        raise ValueError("one alpha per regime is required")
    return p @ a


# ------------------------------------------------------------------------------------------------------------------------------------ risk budgets
@dataclass
class RiskScale:
    scale: float
    expected_budget: float
    uncertainty: float
    clipped: bool
    bounds: tuple
    mode: str
    reason: str
    kind: str = "recommendation"

    def to_dict(self) -> dict:
        return asdict(self)


def risk_scale(regime_probs, budgets, *, lo: float = 0.25, hi: float = 1.5, uncertainty_haircut: float = 0.0, mode: str = "expected", threshold: float = 0.2) -> RiskScale:
    """The multiplier on gross risk recommended by the latest real-time regime probabilities.

    ``budgets[k]`` is the risk multiplier assigned to regime k (e.g. calm 1.0, stressed 0.4). ``mode='expected'``: sum_k p_k b_k; ``'conservative'``: the smallest budget among regimes with
    p_k >= ``threshold``. ``uncertainty_haircut`` in [0, 1] multiplies by (1 - haircut * normalised entropy). The result is clipped to [lo, hi]. ``regime_probs`` may be a vector, a (T, K) array
    (the last row is used) or a ``RegimePath`` (must be real-time)."""
    p = as_probs(regime_probs, "a risk scale")[-1]
    b = np.asarray(budgets, float)
    if b.shape != p.shape or not np.isfinite(b).all() or np.any(b < 0):
        raise ValueError("budgets must be non-negative with one entry per regime")
    if not 0 < lo <= hi or not 0.0 <= uncertainty_haircut <= 1.0 or mode not in ("expected", "conservative"):
        raise ValueError("need 0 < lo <= hi, haircut in [0, 1] and mode expected|conservative")
    if mode == "expected":
        base = float(p @ b)
    else:
        mask = p >= threshold
        if not mask.any():
            raise ValueError(f"conservative mode: no regime has probability >= threshold {threshold:g} (the largest is {p.max():.3f}); lower the threshold")
        base = float(b[mask].min())
    h = float(regime_entropy(p[None, :])[0])
    raw = base * (1.0 - uncertainty_haircut * h)
    s = float(np.clip(raw, lo, hi))
    return RiskScale(s, base, h, bool(abs(s - raw) > 1e-15), (lo, hi), mode, f"{mode} budget {base:.3f} x (1 - {uncertainty_haircut:g} x entropy {h:.2f}) = {raw:.3f}, bounded to [{lo:g}, {hi:g}] -> {s:.3f}")


def blend_risk_budgets(budget_matrix, probs, floor: float = 0.0) -> np.ndarray:
    """Per-asset risk-contribution budgets that depend on the regime: ``budget_matrix[k]`` is the budget vector of regime k (each non-negative); the blend sum_k p_k budget_k is renormalised to sum
    to one (and each entry is at least ``floor`` before renormalising)."""
    B = np.asarray(budget_matrix, float)
    p = as_probs(probs, "regime risk budgets")[-1]
    if B.ndim != 2 or B.shape[0] != len(p) or np.any(B < 0) or np.any(B.sum(1) <= 0):
        raise ValueError("budget_matrix must be (K, n_assets) with non-negative rows that have a positive sum")
    B = B / B.sum(1, keepdims=True)
    mix = np.maximum(p @ B, floor)
    return mix / mix.sum()


def volatility_target_scale(weights, regime_covs, probs, target_vol: float, *, lo: float = 0.25, hi: float = 1.5, periods_per_year: float = 252.0) -> dict:
    """Scale that brings the portfolio's mixture-covariance volatility to ``target_vol`` (annualised): s = target / sqrt(periods w' Sigma_mix w), bounded to [lo, hi]."""
    w = np.asarray(weights, float)
    mix = mixture_covariance(regime_covs, as_probs(probs, "a volatility target")[-1:])["cov"]
    vol = float(np.sqrt(periods_per_year * w @ mix @ w))
    if not vol > 0 or target_vol <= 0 or not 0 < lo <= hi:
        raise ValueError("need a positive portfolio variance, target_vol > 0 and 0 < lo <= hi")
    raw = target_vol / vol
    s = float(np.clip(raw, lo, hi))
    return {"scale": s, "unscaled_vol": vol, "raw_scale": raw, "clipped": bool(abs(s - raw) > 1e-15), "bounds": (lo, hi), "kind": "recommendation"}


# ------------------------------------------------------------------------------------------------------------------------------------ changepoint policies
@dataclass
class RetrainRecommendation:
    action: str                      # none | watch | propose
    score: float
    consecutive: int
    threshold: float
    persistence: int
    cooldown_active: bool
    reason: str
    kind: str = "recommendation"

    def to_dict(self) -> dict:
        return asdict(self)


def retrain_signal(short_run_mass, *, threshold: float = 0.5, persistence: int = 3, cooldown_days: int = 21, days_since_last: int | None = None) -> RetrainRecommendation:
    """Retraining recommendation from **filtered** changepoint evidence: ``short_run_mass[t]`` = P(r_t <= s | x_{1:t}) up to the present (``BOCPDOutput.short_mass[s]``).

    ``propose`` when the mass has been at least ``threshold`` on ``persistence`` consecutive days and no retraining happened within ``cooldown_days``; ``watch`` when the latest value is at least
    half the threshold (or the cooldown suppressed a proposal); otherwise ``none``. A proposal is not a retraining: a person approves it (see ``ml/adaptive_retrain``)."""
    m = np.asarray(short_run_mass, float).ravel()
    if len(m) == 0 or not np.isfinite(m).all() or np.any((m < -1e-9) | (m > 1 + 1e-9)):
        raise ValueError("short_run_mass must be probabilities")
    if not 0 < threshold <= 1 or persistence < 1 or cooldown_days < 0:
        raise ValueError("need 0 < threshold <= 1, persistence >= 1 and cooldown_days >= 0")
    run = 0
    for v in m[::-1]:
        if v >= threshold:
            run += 1
        else:
            break
    cooldown = days_since_last is not None and days_since_last < cooldown_days
    if run >= persistence and not cooldown:
        a, why = "propose", f"changepoint mass {m[-1]:.2f} >= {threshold:g} on {run} consecutive days (>= {persistence})"
    elif run >= persistence and cooldown:
        a, why = "watch", f"persistent changepoint evidence ({run} days) but the last retraining was {days_since_last} days ago (< {cooldown_days}): suppressed"
    elif m[-1] >= 0.5 * threshold:
        a, why = "watch", f"changepoint mass {m[-1]:.2f} is at least half the threshold {threshold:g} but has not persisted ({run} of {persistence} days)"
    else:
        a, why = "none", f"changepoint mass {m[-1]:.2f} is below half the threshold {threshold:g}"
    return RetrainRecommendation(a, float(m[-1]), run, threshold, persistence, bool(cooldown), why)


def retrain_signal_path(short_run_mass, **kw) -> list[str]:
    """The recommendation at every date, each computed from the series up to that date only."""
    m = np.asarray(short_run_mass, float).ravel()
    return [retrain_signal(m[: t + 1], **kw).action for t in range(len(m))]


@dataclass
class UrgencyRecommendation:
    multiplier: float
    base: float
    change_adjustment: float
    bounds: tuple
    side: str
    reason: str
    kind: str = "recommendation"

    def to_dict(self) -> dict:
        return asdict(self)


def execution_urgency(change_prob: float, regime_probs=None, *, urgency_by_regime=None, side: str = "neutral", sensitivity: float = 1.0, bounds: tuple = (0.5, 2.0)) -> UrgencyRecommendation:
    """A multiplier on the participation rate / execution aggressiveness (1 = the desk's default schedule).

    base = sum_k p_k u_k (default 1). ``change_prob`` in [0, 1] is filtered changepoint evidence (e.g. P(r_t <= s)). A *risk-reducing* trade (``side='derisk'``) is hurried when a change is
    likely: x (1 + sensitivity * change_prob); a *risk-adding* trade is slowed: x (1 - 0.5 * sensitivity * change_prob); ``neutral`` is unchanged. The result is clipped to ``bounds``.
    A heuristic with explicit parameters: its effect on implementation shortfall is not estimated here."""
    if not 0.0 <= change_prob <= 1.0 or side not in ("derisk", "add_risk", "neutral") or sensitivity < 0 or not 0 < bounds[0] <= bounds[1]:
        raise ValueError("change_prob in [0, 1], side derisk|add_risk|neutral, sensitivity >= 0 and 0 < bounds[0] <= bounds[1] are required")
    base = 1.0
    if regime_probs is not None and urgency_by_regime is not None:
        p = as_probs(regime_probs, "execution urgency")[-1]
        u = np.asarray(urgency_by_regime, float)
        if u.shape != p.shape or np.any(u <= 0):
            raise ValueError("urgency_by_regime must be positive with one entry per regime")
        base = float(p @ u)
    adj = {"derisk": 1.0 + sensitivity * change_prob, "add_risk": max(1.0 - 0.5 * sensitivity * change_prob, 0.0), "neutral": 1.0}[side]
    raw = base * adj
    m = float(np.clip(raw, *bounds))
    return UrgencyRecommendation(m, base, adj, tuple(bounds), side, f"base {base:.3f} x change adjustment {adj:.3f} ({side}) = {raw:.3f}, bounded to [{bounds[0]:g}, {bounds[1]:g}] -> {m:.3f}")
