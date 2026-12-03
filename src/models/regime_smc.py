"""Particle filtering / sequential Monte Carlo for nonlinear, non-Gaussian and regime-switching state-space models (MASTER_SPEC section 9).

A state-space model is x_1 ~ p_1, x_t | x_{t-1} ~ f_t, y_t | x_t ~ g_t. The **bootstrap particle filter** (Gordon, Salmond and Smith 1993) propagates N particles through f_t, weights them by g_t
and resamples when the effective sample size ESS = 1 / sum_i W_i^2 falls below ``threshold * N`` (``ess_threshold``; 1.0 resamples every step). The **auxiliary particle filter** (Pitt and
Shephard 1999) first resamples the previous particles by W_{t-1,i} q_t(x_{t-1,i}) (q_t the *first-stage* function: by default g_t evaluated at a point prediction of the next state, or the
exact p(y_t | x_{t-1}) where a model supplies it), propagates, and corrects with the second-stage weights g_t(y_t | x_t) / q_t(x_{t-1, a}); it resamples every step.

The likelihood estimate p-hat(y_{1:T}) = prod_t [sum_i W_{t-1,i} w_{t,i}] is unbiased (so E[exp(loglik-hat)] = exp(loglik)); the log of it is biased downwards by about var/2, which the
convergence tests show shrinking like 1/N. All outputs are **filtered**: row t uses y_1..y_t only. There is no smoother here (a particle smoother would be a look-ahead estimate).

Resampling: ``systematic`` (default, lowest variance of the common schemes), ``stratified``, ``residual``, ``multinomial``.

Models: ``LinearGaussianModel`` (exact reference: the Kalman filter), ``HMMModel`` (a discrete-state model: exact reference the HMM filter), ``SVModel`` (stochastic volatility, y_t = exp(h_t / 2) e_t;
Taylor 1982 / Kim, Shephard and Chib 1998 form; reference: a fine-grid filter), ``RegimeSVModel`` (a regime-switching log-volatility: the regime s_t is a Markov chain and h_t | h_{t-1}, s_t
is AR(1) with regime-specific mean, persistence and volatility; reference: the grid filter on (s, h)). ``grid_filter`` is the numerical-integration filter used as ground truth for the
one-dimensional continuous models: exact up to the grid resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

__all__ = ["resample_indices", "particle_filter", "PFResult", "LinearGaussianModel", "HMMModel", "SVModel", "RegimeSVModel", "grid_filter", "ess_of"]


def ess_of(logw) -> float:
    w = np.exp(logw - logsumexp(logw))
    return float(1.0 / np.sum(w ** 2))


# ------------------------------------------------------------------------------------------------------------------------------------ resampling
def resample_indices(weights, rng: np.random.Generator, scheme: str = "systematic") -> np.ndarray:
    """Ancestor indices for N particles from normalised weights."""
    w = np.asarray(weights, float)
    N = len(w)
    w = w / w.sum()
    if scheme == "multinomial":
        return rng.choice(N, size=N, p=w)
    if scheme == "systematic":
        u = (rng.random() + np.arange(N)) / N
        return np.minimum(np.searchsorted(np.cumsum(w), u), N - 1)
    if scheme == "stratified":
        u = (rng.random(N) + np.arange(N)) / N
        return np.minimum(np.searchsorted(np.cumsum(w), u), N - 1)
    if scheme == "residual":
        counts = np.floor(N * w).astype(int)
        idx = np.repeat(np.arange(N), counts)
        m = N - counts.sum()
        if m > 0:
            resid = N * w - counts
            idx = np.concatenate([idx, rng.choice(N, size=m, p=resid / resid.sum())])
        return idx
    raise ValueError("scheme must be systematic, stratified, residual or multinomial")


# ------------------------------------------------------------------------------------------------------------------------------------ models
class _Model:
    """Interface: particles are arrays of shape (N, dx)."""

    dx = 1

    def init_sample(self, N, rng):                                     # pragma: no cover
        raise NotImplementedError

    def transition(self, x, t, rng):                                   # pragma: no cover
        raise NotImplementedError

    def obs_logpdf(self, y, x, t):                                     # pragma: no cover
        raise NotImplementedError

    def predict_point(self, x, t):
        """A deterministic prediction of x_t from x_{t-1} (used by the auxiliary filter's first stage)."""
        raise NotImplementedError

    def first_stage(self, y, x, t):
        return self.obs_logpdf(y, self.predict_point(x, t), t)

    n_regimes = 0

    def regime_of(self, x):
        raise NotImplementedError


class LinearGaussianModel(_Model):
    """x_1 ~ N(m0, P0); x_t = F x_{t-1} + c + w, w ~ N(0, Q); y_t = H x_t + v, v ~ N(0, R). Same convention as ``econometrics.statespace.StateSpace`` (a0 = m0, P0 = P0 describe x_1)."""

    def __init__(self, F, H, Q, R, m0, P0, c=None):
        self.F, self.H, self.Q, self.R = (np.atleast_2d(np.asarray(a, float)) for a in (F, H, Q, R))
        self.m0, self.P0 = np.atleast_1d(np.asarray(m0, float)), np.atleast_2d(np.asarray(P0, float))
        self.c = np.zeros(len(self.m0)) if c is None else np.asarray(c, float)
        self.dx = len(self.m0)
        self._LQ = np.linalg.cholesky(self.Q)
        self._LP = np.linalg.cholesky(self.P0)
        self._Rinv = np.linalg.inv(self.R)
        self._logdetR = np.linalg.slogdet(self.R)[1]

    def init_sample(self, N, rng):
        return self.m0 + rng.standard_normal((N, self.dx)) @ self._LP.T

    def transition(self, x, t, rng):
        return x @ self.F.T + self.c + rng.standard_normal(x.shape) @ self._LQ.T

    def predict_point(self, x, t):
        return x @ self.F.T + self.c

    def obs_logpdf(self, y, x, t):
        r = np.atleast_1d(y) - x @ self.H.T
        m = r.shape[1]
        return -0.5 * (m * np.log(2 * np.pi) + self._logdetR + np.einsum("ni,ij,nj->n", r, self._Rinv, r))


class HMMModel(_Model):
    """A discrete regime model with Gaussian emissions: the particle is the regime index. The exact filter is the HMM forward recursion."""

    def __init__(self, pi, A, mu, sigma):
        self.pi, self.A = np.asarray(pi, float), np.asarray(A, float)
        self.mu, self.sigma = np.asarray(mu, float), np.asarray(sigma, float)
        self.n_regimes = len(self.pi)

    def init_sample(self, N, rng):
        return rng.choice(self.n_regimes, size=N, p=self.pi)[:, None].astype(float)

    def transition(self, x, t, rng):
        s = x[:, 0].astype(int)
        u = rng.random(len(s))
        c = np.cumsum(self.A[s], axis=1)
        return np.minimum((u[:, None] > c).sum(1), self.n_regimes - 1)[:, None].astype(float)

    def _logb(self, y):
        return -0.5 * (np.log(2 * np.pi * self.sigma ** 2) + (y - self.mu) ** 2 / self.sigma ** 2)

    def obs_logpdf(self, y, x, t):
        return self._logb(float(np.ravel(y)[0]))[x[:, 0].astype(int)]

    def predict_point(self, x, t):                                       # not used: the exact first stage below replaces it
        return x

    def first_stage(self, y, x, t):
        """log p(y_t | s_{t-1}) = log sum_j A[s, j] b_j(y_t): exact (the auxiliary filter is then fully informed about the next observation)."""
        lb = self._logb(float(np.ravel(y)[0]))
        per_state = logsumexp(np.log(np.maximum(self.A, 1e-300)) + lb[None, :], axis=1)
        return per_state[x[:, 0].astype(int)]

    def regime_of(self, x):
        return x[:, 0].astype(int)


class SVModel(_Model):
    """Stochastic volatility: h_1 ~ N(mu, sigma^2 / (1 - phi^2)); h_t = mu + phi (h_{t-1} - mu) + sigma eta_t; y_t ~ N(0, exp(h_t))."""

    def __init__(self, mu: float, phi: float, sigma: float):
        if not (abs(phi) < 1 and sigma > 0):
            raise ValueError("need |phi| < 1 and sigma > 0")
        self.mu, self.phi, self.sigma = float(mu), float(phi), float(sigma)

    def init_sample(self, N, rng):
        return self.mu + self.sigma / np.sqrt(1 - self.phi ** 2) * rng.standard_normal((N, 1))

    def transition(self, x, t, rng):
        return self.mu + self.phi * (x - self.mu) + self.sigma * rng.standard_normal(x.shape)

    def predict_point(self, x, t):
        return self.mu + self.phi * (x - self.mu)

    def obs_logpdf(self, y, x, t):
        h = x[:, 0]
        return -0.5 * (np.log(2 * np.pi) + h + float(np.ravel(y)[0]) ** 2 * np.exp(-h))


class RegimeSVModel(_Model):
    """Regime-switching stochastic volatility: particles are (s, h). s_t ~ Markov(trans) (s_0 ~ w0 so s_1 ~ w0 trans... here s_1 ~ w0), h_t | h_{t-1}, s_t ~ N(mu_s + phi_s (h_{t-1} - mu_s), sig_s^2)."""

    dx = 2

    def __init__(self, mu, phi, sigma, trans, w0):
        self.mu, self.phi, self.sigma = (np.asarray(a, float) for a in (mu, phi, sigma))
        self.trans, self.w0 = np.asarray(trans, float), np.asarray(w0, float)
        self.n_regimes = len(self.w0)
        if np.any(np.abs(self.phi) >= 1) or np.any(self.sigma <= 0):
            raise ValueError("need |phi| < 1 and sigma > 0 in every regime")

    def init_sample(self, N, rng):
        s = rng.choice(self.n_regimes, size=N, p=self.w0)
        h = self.mu[s] + self.sigma[s] / np.sqrt(1 - self.phi[s] ** 2) * rng.standard_normal(N)
        return np.column_stack([s, h])

    def transition(self, x, t, rng):
        s = x[:, 0].astype(int)
        u = rng.random(len(s))
        c = np.cumsum(self.trans[s], axis=1)
        s2 = np.minimum((u[:, None] > c).sum(1), self.n_regimes - 1)
        h = self.mu[s2] + self.phi[s2] * (x[:, 1] - self.mu[s2]) + self.sigma[s2] * rng.standard_normal(len(s))
        return np.column_stack([s2, h])

    def predict_point(self, x, t):
        s = x[:, 0].astype(int)
        sbar = np.argmax(self.trans[s], axis=1)                                 # the most probable next regime
        return np.column_stack([sbar, self.mu[sbar] + self.phi[sbar] * (x[:, 1] - self.mu[sbar])])

    def obs_logpdf(self, y, x, t):
        return -0.5 * (np.log(2 * np.pi) + x[:, 1] + float(np.ravel(y)[0]) ** 2 * np.exp(-x[:, 1]))

    def regime_of(self, x):
        return x[:, 0].astype(int)


# ------------------------------------------------------------------------------------------------------------------------------------ the filter
@dataclass
class PFResult:
    filtered_mean: np.ndarray                  # (T, dx)
    filtered_var: np.ndarray                   # (T, dx)
    regime_probs: np.ndarray | None            # (T, K) for models with regimes
    ess: np.ndarray                            # effective sample size before any resampling at t
    resampled: np.ndarray                      # bool per step
    log_pred: np.ndarray                       # log p-hat(y_t | y_{1:t-1})
    loglik: float
    n_particles: int
    method: str
    scheme: str
    kind: str = "filtered"
    settings: dict = field(default_factory=dict)


def particle_filter(y, model: _Model, N: int = 1000, *, method: str = "bootstrap", scheme: str = "systematic", ess_threshold: float = 0.5, seed: int = 0) -> PFResult:
    """Bootstrap or auxiliary particle filter. Every output row t uses y_1..y_t only."""
    if method not in ("bootstrap", "auxiliary"):
        raise ValueError("method must be bootstrap or auxiliary")
    if N < 10:
        raise ValueError("use at least 10 particles")
    if not 0.0 <= ess_threshold <= 1.0:
        raise ValueError("ess_threshold is a fraction of N in [0, 1]")
    y = np.asarray(y, float)
    y = y[:, None] if y.ndim == 1 else y
    if not np.isfinite(y).all():
        raise ValueError("y contains a missing or infinite value")
    if np.abs(y).max() > 1e100:
        raise ValueError("an observation larger than 1e100 in magnitude would overflow the squares in the likelihood: refused")
    T = len(y)
    rng = np.random.default_rng(seed)
    x = model.init_sample(N, rng)
    logW = np.full(N, -np.log(N))
    mean = np.empty((T, model.dx))
    var = np.empty((T, model.dx))
    probs = np.empty((T, model.n_regimes)) if model.n_regimes else None
    ess = np.empty(T)
    res = np.zeros(T, bool)
    logp = np.empty(T)
    for t in range(T):
        if method == "bootstrap":
            if t > 0:
                x = model.transition(x, t, rng)
            incr = model.obs_logpdf(y[t], x, t)
            tot = logsumexp(logW + incr)
            logp[t] = tot
            logW = logW + incr - tot
        else:
            if t == 0:
                incr = model.obs_logpdf(y[t], x, t)
                tot = logsumexp(logW + incr)
                logp[t] = tot
                logW = logW + incr - tot
            else:
                q = model.first_stage(y[t], x, t)
                lam = logW + q
                first = logsumexp(lam)
                a = resample_indices(np.exp(lam - first), rng, scheme)
                x = model.transition(x[a], t, rng)
                lw = model.obs_logpdf(y[t], x, t) - q[a]
                logp[t] = first + logsumexp(lw) - np.log(N)
                logW = lw - logsumexp(lw)
        w = np.exp(logW)
        mean[t] = w @ x
        var[t] = w @ (x - mean[t]) ** 2
        if probs is not None:
            probs[t] = np.bincount(model.regime_of(x), weights=w, minlength=model.n_regimes)
        ess[t] = 1.0 / np.sum(w ** 2)
        if method == "bootstrap" and ess[t] < ess_threshold * N:
            a = resample_indices(w, rng, scheme)
            x = x[a]
            logW = np.full(N, -np.log(N))
            res[t] = True
        elif method == "auxiliary":
            res[t] = t > 0
    return PFResult(mean, var, probs, ess, res, logp, float(logp.sum()), N, method, scheme, "filtered", {"ess_threshold": ess_threshold, "seed": seed})


# ------------------------------------------------------------------------------------------------------------------------------------ numerical-integration reference
def grid_filter(y, model, M: int = 600, width: float = 7.0) -> dict:
    """Exact (up to grid resolution) filter for ``SVModel`` and ``RegimeSVModel``: densities on a uniform h-grid for every regime, propagated by the Gaussian transition kernel."""
    y = np.asarray(y, float).ravel()
    if isinstance(model, SVModel):
        K, mu, phi, sig = 1, np.array([model.mu]), np.array([model.phi]), np.array([model.sigma])
        trans, w0 = np.ones((1, 1)), np.ones(1)
    elif isinstance(model, RegimeSVModel):
        K, mu, phi, sig, trans, w0 = model.n_regimes, model.mu, model.phi, model.sigma, model.trans, model.w0
    else:
        raise TypeError("grid_filter supports SVModel and RegimeSVModel")
    sd = sig / np.sqrt(1 - phi ** 2)
    lo, hi = float((mu - width * sd).min()), float((mu + width * sd).max())
    g = np.linspace(lo, hi, M)
    dg = g[1] - g[0]

    def npdf(x, m, s):
        return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))

    # kernel[j][h', h] = N(h; mu_j + phi_j (h' - mu_j), sig_j^2)
    ker = np.stack([npdf(g[None, :], mu[j] + phi[j] * (g[:, None] - mu[j]), sig[j]) for j in range(K)])      # (K, M, M)
    p = np.stack([w0[j] * npdf(g, mu[j], sd[j]) for j in range(K)])                                               # density over (j, h) of x_1 before y_1
    probs = np.empty((len(y), K))
    mean_h = np.empty(len(y))
    logp = np.empty(len(y))
    for t, yt in enumerate(y):
        if t > 0:
            prev = p                                                                                              # (K, M) density of (s_{t-1}, h_{t-1})
            pred = np.empty_like(p)
            for j in range(K):
                pred[j] = sum(trans[i, j] * (prev[i] @ ker[j]) * dg for i in range(K))
            p = pred
        lik = np.exp(-0.5 * (np.log(2 * np.pi) + g + yt ** 2 * np.exp(-g)))
        p = p * lik[None, :]
        z = p.sum() * dg
        logp[t] = np.log(z)
        p = p / z
        probs[t] = p.sum(1) * dg
        mean_h[t] = (p * g[None, :]).sum() * dg
    return {"regime_probs": probs, "mean_h": mean_h, "log_pred": logp, "loglik": float(logp.sum()), "grid": g}
