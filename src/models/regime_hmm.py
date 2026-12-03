"""Markov and semi-Markov regime models (MASTER_SPEC section 9): sticky HMM, hidden semi-Markov (explicit duration), time-varying transition probabilities, regime duration
modelling, a hierarchical (sticky HDP-HMM, weak limit) Gibbs sampler and Gaussian switching state-space filters (GPB1, GPB2/Kim, IMM).

Everything that produces probabilities says whether they are ``filtered`` (row t uses y_1..y_t) or ``smoothed`` (row t uses the whole sample). Parameters are estimated by the function
that fits them, on the data it is given: filtering a *longer* series with parameters fitted on a shorter prefix (``filter_*`` with ``fit`` from ``fit_*(y[:n])``) is the out-of-sample
use, and ``regime_path`` marks the parameter provenance accordingly.

Mathematics, in the order of the file.

**Scaled forward-backward.** alpha_t(k) = P(S_t=k | y_{1:t}); with c_t = p(y_t | y_{1:t-1}); beta_t(i) = sum_j A_{t+1}(i,j) b_{t+1}(j) beta_{t+1}(j) / c_{t+1}; gamma = alpha * beta;
xi_t(i,j) = alpha_t(i) A_{t+1}(i,j) b_{t+1}(j) beta_{t+1}(j) / c_{t+1}. ``A`` may be time-varying (A[t] = the matrix for the move into day t).

**Sticky HMM** (finite-state version of the sticky HDP-HMM of Fox, Sudderth, Jordan and Willsky 2011; the infinite-state model is *not* implemented here). The rows of the transition matrix
have Dirichlet(alpha + kappa * e_i) priors: kappa extra pseudo-observations on the self transition. EM with the MAP M-step A_ij proportional to sum_t xi_t(i,j) + (alpha - 1) + kappa * 1[i=j]
maximises loglik + sum_ij (alpha - 1 + kappa 1[i=j]) log A_ij, which increases at every iteration (checked). kappa = 0, alpha = 1 is maximum likelihood (Baum-Welch; Hamilton 1989).

**Hidden semi-Markov model** (explicit duration, Yu 2010). A segment in state k lasts d ~ p_k(d), d = 1..D, then jumps to j != k with probability A_kj (A has a zero diagonal). The model is
an HMM on the augmented state (k, r) with r the remaining time (r -> r-1 deterministically; r = 1 -> a new (j, d) with probability A_kj p_j(d)), so the forward-backward recursions are exact
and cost O(T K D). The first segment starts at t = 1 (no left censoring) with (k, d) ~ pi_k p_k(d); the last segment may run past T (right censoring is automatic). Durations are
non-parametric, geometric (lumped tail: p(D) = P(duration >= D); with D >= T this is exactly an HMM) or shifted Poisson.

**Time-varying transition probabilities.** P(S_t = j | S_{t-1} = i, z_{t-1}) = softmax_j(theta_ij . [1, z_{t-1}]) with theta_i0 = 0. The covariate that moves the chain into day t is the one known at the
end of day t-1, so the filter is causal by construction (a test rewrites the future covariates). The M-step solves a convex ridge-penalised weighted multinomial regression per origin state
(L-BFGS with the analytic gradient, which the tests check against finite differences).

**Durations.** Spells of a label path with right censoring (the open last spell) and the left-censored first spell excluded; Kaplan-Meier survival, empirical hazard, geometric and discrete
Weibull fits by censored maximum likelihood, AIC.

**Hierarchical Bayesian regimes.** Weak-limit sticky HDP-HMM (Fox et al. 2011): beta ~ Dir(gamma/L), pi_j ~ Dir(alpha beta + kappa e_j), Normal-Inverse-Gamma emissions, forward-filtering
backward-sampling for the path (exact: checked against enumeration), the auxiliary table counts and the sticky override of the paper's Gibbs sampler for beta. Hyperparameters are fixed, not
sampled. Posterior summaries are smoothed (they condition on the whole sample).

**Switching linear state space** (Gaussian; the exact filter has K^t components). GPB1 collapses to one Gaussian each step, GPB2 (the Kim filter, Kim 1994) collapses on the previous regime
(K^2 updates), IMM (Blom and Bar-Shalom 1988) mixes the K regime-conditional estimates before each step and runs K filters. All three are approximations; the tests quantify their error against
enumeration of all K^T paths and show they are exact where theory says (K = 1; regime-independent dynamics; one or two observations for GPB2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.special import gammaln, logsumexp

from . import regimes as mr
from .regime_bayes import RegimePath

__all__ = ["forward", "backward", "forward_backward", "fit_sticky_hmm", "filter_hmm", "smooth_hmm", "HMMEMResult", "HSMMFit", "fit_hsmm", "hsmm_forward", "hsmm_posteriors", "hsmm_loglik",
           "simulate_hsmm", "simulate_hmm", "TVTPFit", "fit_tvtp", "tvtp_matrices", "filter_tvtp", "duration_summary", "hsmm_duration_summary", "GibbsResult", "sticky_hdp_hmm_gibbs",
           "SwitchingSSM", "switching_filter", "regime_path"]

TINY = 1e-300


# ------------------------------------------------------------------------------------------------------------------------------------ emissions
def _emission(X, mu, cov) -> np.ndarray:
    """log N(x_t; mu_k, cov_k) for every day and state; X is (T, d) (or (T,)), mu (K, d), cov (K, d, d)."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    K, d = mu.shape
    out = np.empty((len(X), K))
    for k in range(K):
        L = np.linalg.cholesky(0.5 * (cov[k] + cov[k].T))
        z = np.linalg.solve(L, (X - mu[k]).T)
        out[:, k] = -0.5 * (d * np.log(2 * np.pi) + (z ** 2).sum(0)) - np.log(np.diag(L)).sum()
    return out


def _as_2d(X) -> np.ndarray:
    a = np.asarray(X, float)
    a = a[:, None] if a.ndim == 1 else a
    if a.ndim != 2 or len(a) < 3:
        raise ValueError("X must be a (T, d) array with at least 3 rows")
    if not np.isfinite(a).all():
        raise ValueError("X contains a missing or infinite value")
    return a


def _m_step_emission(X, gamma, reg: float):
    K = gamma.shape[1]
    d = X.shape[1]
    w = gamma.sum(0) + 1e-12
    mu = (gamma.T @ X) / w[:, None]
    floor = reg * np.maximum(np.diag(np.cov(X, rowvar=False).reshape(d, d)), 1e-12).mean() * np.eye(d)
    cov = np.empty((K, d, d))
    for k in range(K):
        diff = X - mu[k]
        cov[k] = (gamma[:, k, None] * diff).T @ diff / w[k] + floor
    return mu, cov


# ------------------------------------------------------------------------------------------------------------------------------------ forward-backward
def forward(log_b: np.ndarray, pi: np.ndarray, A: np.ndarray):
    """Scaled forward pass. Returns alpha (filtered), per-step log predictive log c_t, the loglik and P(S_t != S_{t-1} | y_{1:t}) (NaN at t = 0), plus the per-step shifts used."""
    T, K = log_b.shape
    A = np.asarray(A, float)
    alpha = np.empty((T, K))
    logc = np.empty(T)
    p_change = np.full(T, np.nan)
    peaks = log_b.max(1)
    bs = np.exp(log_b - peaks[:, None])
    csc = np.empty(T)
    for t in range(T):
        if t == 0:
            pred = np.asarray(pi, float)
        else:
            At = A if A.ndim == 2 else A[t]
            pred = alpha[t - 1] @ At
        w = pred * bs[t]
        c = w.sum()
        if not c > 0:
            raise FloatingPointError("a day has zero likelihood under every state")
        alpha[t] = w / c
        csc[t] = c
        logc[t] = np.log(c) + peaks[t]
        if t > 0:
            p_change[t] = 1.0 - float((alpha[t - 1] * np.diag(At) * bs[t]).sum() / c)
    return alpha, logc, float(logc.sum()), p_change, bs, csc


def backward(bs: np.ndarray, csc: np.ndarray, A: np.ndarray) -> np.ndarray:
    T, K = bs.shape
    beta = np.ones((T, K))
    A = np.asarray(A, float)
    for t in range(T - 2, -1, -1):
        At = A if A.ndim == 2 else A[t + 1]
        beta[t] = At @ (bs[t + 1] * beta[t + 1]) / csc[t + 1]
    return beta


def forward_backward(log_b, pi, A, want_xi: bool = True) -> dict:
    alpha, logc, loglik, p_change, bs, csc = forward(np.asarray(log_b, float), pi, A)
    beta = backward(bs, csc, A)
    gamma = alpha * beta
    gamma /= gamma.sum(1, keepdims=True)
    out = {"alpha": alpha, "beta": beta, "gamma": gamma, "loglik": loglik, "log_pred": logc, "p_change": p_change}
    if want_xi and len(alpha) > 1:
        A = np.asarray(A, float)
        Aseq = np.broadcast_to(A, (len(alpha), *A.shape)) if A.ndim == 2 else A
        out["xi"] = alpha[:-1, :, None] * Aseq[1:] * (bs[1:] * beta[1:])[:, None, :] / csc[1:, None, None]
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ sticky HMM (EM)
@dataclass
class HMMEMResult:
    fit: mr.HMMFit
    history: list = field(default_factory=list)        # the penalised objective at every iteration (non-decreasing)
    kappa: float = 0.0
    alpha: float = 1.0
    log_prior: float = 0.0
    n_starts: int = 1

    @property
    def objective(self) -> float:
        return self.fit.loglik + self.log_prior


def _kmeans_init(X, K, seed, persistence=0.9):
    from sklearn.cluster import KMeans

    d = X.shape[1]
    km = KMeans(K, n_init=1, random_state=seed).fit(X)
    lab = km.labels_
    mu = np.array([X[lab == k].mean(0) if (lab == k).any() else X[np.random.default_rng(seed + k).integers(len(X))] for k in range(K)])
    cov = np.array([np.cov(X[lab == k], rowvar=False).reshape(d, d) + 1e-6 * np.eye(d) if (lab == k).sum() > d + 1 else np.cov(X, rowvar=False).reshape(d, d) + 1e-6 * np.eye(d) for k in range(K)])
    A = np.full((K, K), (1 - persistence) / max(K - 1, 1))
    np.fill_diagonal(A, persistence)
    return np.full(K, 1.0 / K), A, mu, cov


def fit_sticky_hmm(X, n_states: int = 2, *, kappa: float = 0.0, alpha: float = 1.0, n_init: int = 4, n_iter: int = 300, tol: float = 1e-7, seed: int = 0, reg: float = 1e-6,
                   label_column: int = 0, init: mr.HMMFit | None = None) -> HMMEMResult:
    """MAP-EM for a Gaussian HMM with Dirichlet(alpha + kappa e_i) rows (see the module docstring); best of ``n_init`` starts by the penalised objective."""
    X = _as_2d(X)
    K = int(n_states)
    if K < 1 or kappa < 0 or alpha < 1:
        raise ValueError("n_states >= 1, kappa >= 0 and alpha >= 1 are required")
    C = (alpha - 1.0) + kappa * np.eye(K)
    best: HMMEMResult | None = None
    starts = [init] if init is not None else []
    for i in range(n_init if init is None else max(n_init - 1, 0)):
        starts.append(_kmeans_init(X, K, seed + 17 * (i + 1)))
    for s in starts:
        pi, A, mu, cov = (s.startprob.copy(), s.transmat.copy(), s.means.copy(), s.covars.copy()) if isinstance(s, mr.HMMFit) else s
        hist: list = []
        prev = -np.inf
        converged = False
        ll = -np.inf
        for it in range(int(n_iter)):
            fb = forward_backward(_emission(X, mu, cov), pi, A)
            ll = fb["loglik"]
            obj = ll + float((C * np.log(np.maximum(A, TINY))).sum())
            hist.append(obj)
            if obj - prev < tol * (1 + abs(obj)) and it > 0:
                converged = True
                break
            prev = obj
            counts = fb["xi"].sum(0) + C
            A = counts / counts.sum(1, keepdims=True)
            pi = fb["gamma"][0] + 1e-12
            pi /= pi.sum()
            mu, cov = _m_step_emission(X, fb["gamma"], reg)
        fit = mr.HMMFit(pi, A, mu, cov, float(ll), len(hist), converged).ordered(label_column)
        res = HMMEMResult(fit, hist, float(kappa), float(alpha), float((C * np.log(np.maximum(fit.transmat, TINY))).sum()), len(starts))
        if np.isfinite(res.objective):
            if best is None or (best.fit.is_degenerate and not fit.is_degenerate) or (best.fit.is_degenerate == fit.is_degenerate and res.objective > best.objective):
                best = res
    if best is None:
        raise RuntimeError("no start produced a finite likelihood")
    return best


def filter_hmm(X, fit: mr.HMMFit) -> dict:
    """Filtered P(S_t | x_1..x_t) of ``X`` under fixed parameters, with P(change at t) and the log predictive densities (causal)."""
    X = _as_2d(X)
    alpha, logc, loglik, p_change, _, _ = forward(_emission(X, fit.means, fit.covars), fit.startprob, fit.transmat)
    return {"probs": alpha, "p_change": p_change, "log_pred": logc, "loglik": loglik, "kind": "filtered"}


def smooth_hmm(X, fit: mr.HMMFit) -> dict:
    """Smoothed P(S_t | x_1..x_T): retrospective, uses the future of every day."""
    X = _as_2d(X)
    fb = forward_backward(_emission(X, fit.means, fit.covars), fit.startprob, fit.transmat, want_xi=False)
    return {"probs": fb["gamma"], "loglik": fb["loglik"], "kind": "smoothed"}


def simulate_hmm(T: int, pi, A, mu, sigma, seed: int = 0):
    """A Gaussian HMM path (univariate emissions): returns (states, y)."""
    rng = np.random.default_rng(seed)
    A = np.asarray(A, float)
    K = len(pi)
    s = np.empty(T, int)
    s[0] = rng.choice(K, p=pi)
    for t in range(1, T):
        s[t] = rng.choice(K, p=A[s[t - 1]])
    return s, rng.normal(np.asarray(mu, float)[s], np.asarray(sigma, float)[s])


# ------------------------------------------------------------------------------------------------------------------------------------ hidden semi-Markov (explicit duration)
@dataclass
class HSMMFit:
    pi: np.ndarray
    A: np.ndarray                    # (K, K), zero diagonal
    dur: np.ndarray                  # (K, D) pmf over durations 1..D
    mu: np.ndarray
    cov: np.ndarray
    loglik: float
    history: list = field(default_factory=list)
    family: str = "nonparametric"
    params: dict = field(default_factory=dict)       # parametric duration parameters

    @property
    def n_states(self) -> int:
        return len(self.pi)

    @property
    def max_duration(self) -> int:
        return self.dur.shape[1]

    def mean_durations(self) -> np.ndarray:
        return self.dur @ np.arange(1, self.max_duration + 1)


def hsmm_forward(log_b, pi, A, dur):
    """Exact filter of the explicit-duration model on the (state, remaining time) chain. Returns alpha (T, K, D), the state marginals, log c, the loglik and P(a new segment starts at t)."""
    log_b = np.asarray(log_b, float)
    T, K = log_b.shape
    D = dur.shape[1]
    peaks = log_b.max(1)
    bs = np.exp(log_b - peaks[:, None])
    alpha = np.empty((T, K, D))
    csc = np.empty(T)
    logc = np.empty(T)
    p_new = np.full(T, np.nan)
    inflow = np.zeros((T, K))
    for t in range(T):
        if t == 0:
            pred = pi[:, None] * dur
            p_new[0] = 1.0
        else:
            prev = alpha[t - 1]
            inf = prev[:, 0] @ A                                                   # mass entering state j with a fresh duration
            inflow[t] = inf
            pred = np.zeros((K, D))
            pred[:, : D - 1] = prev[:, 1:]
            pred += inf[:, None] * dur
        w = pred * bs[t][:, None]
        c = w.sum()
        if not c > 0:
            raise FloatingPointError("a day has zero likelihood under every state")
        alpha[t] = w / c
        csc[t] = c
        logc[t] = np.log(c) + peaks[t]
        if t > 0:
            p_new[t] = float((inflow[t] * bs[t]).sum() / c)
    return alpha, alpha.sum(2), logc, float(logc.sum()), p_new, bs, csc, inflow


def _hsmm_backward(bs, csc, A, dur):
    T, K = bs.shape
    D = dur.shape[1]
    beta = np.ones((T, K, D))
    for t in range(T - 2, -1, -1):
        u = bs[t + 1][:, None] * beta[t + 1]                                       # b_k(y_{t+1}) beta_{t+1}[k, r]
        g = (dur * u).sum(1)                                                       # value of starting a fresh segment in j
        beta[t, :, 0] = A @ g                                                      # r = 1: the segment ends here, jump to j != k
        beta[t, :, 1:] = u[:, : D - 1]                                             # r > 1: same state with r - 1 left
        beta[t] /= csc[t + 1]
    return beta


def hsmm_posteriors(X, fit: HSMMFit) -> dict:
    """Filtered and smoothed state probabilities of the HSMM (and the log-likelihood)."""
    X = _as_2d(X)
    alpha, filt, logc, ll, p_new, bs, csc, _ = hsmm_forward(_emission(X, fit.mu, fit.cov), fit.pi, fit.A, fit.dur)
    beta = _hsmm_backward(bs, csc, fit.A, fit.dur)
    gam = alpha * beta
    smooth = gam.sum(2)
    smooth /= smooth.sum(1, keepdims=True)
    return {"filtered": filt, "smoothed": smooth, "loglik": ll, "p_new_segment": p_new, "log_pred": logc}


def hsmm_loglik(X, fit: HSMMFit) -> float:
    X = _as_2d(X)
    return hsmm_forward(_emission(X, fit.mu, fit.cov), fit.pi, fit.A, fit.dur)[3]


def _geometric_pmf(a: float, D: int) -> np.ndarray:
    d = np.arange(1, D + 1)
    p = (1 - a) * a ** (d - 1.0)
    p[-1] = a ** (D - 1.0)                                                         # the lumped tail: P(duration >= D)
    return p


def _poisson_pmf(lam: float, D: int) -> np.ndarray:
    d = np.arange(0, D)
    lp = d * np.log(max(lam, 1e-12)) - lam - gammaln(d + 1.0)
    p = np.exp(lp - logsumexp(lp))
    return p


def _fit_duration(counts, family, D, smoothing):
    """M-step for the duration pmf of one state from expected counts m(d), d = 1..D."""
    if family == "nonparametric":
        p = counts + smoothing
        return p / p.sum(), {}
    d = np.arange(1, D + 1)
    if family == "geometric":
        f = lambda a: -(counts * np.log(np.maximum(_geometric_pmf(a, D), TINY))).sum()
        r = optimize.minimize_scalar(f, bounds=(1e-6, 1 - 1e-6), method="bounded")
        return _geometric_pmf(r.x, D), {"stay_probability": float(r.x)}
    if family == "poisson":
        f = lambda lam: -(counts * np.log(np.maximum(_poisson_pmf(lam, D), TINY))).sum()
        r = optimize.minimize_scalar(f, bounds=(1e-3, float(D)), method="bounded")
        return _poisson_pmf(r.x, D), {"lambda": float(r.x)}
    raise ValueError("duration family must be nonparametric, geometric or poisson")


def fit_hsmm(X, n_states: int = 2, max_duration: int = 40, *, family: str = "nonparametric", n_iter: int = 100, tol: float = 1e-6, seed: int = 0, reg: float = 1e-6, smoothing: float = 1e-3,
             label_column: int = 0, init_hmm: HMMEMResult | None = None) -> HSMMFit:
    """EM for the explicit-duration HSMM with Gaussian emissions (exact E-step on the augmented chain). Initialised from a fitted HMM (its emissions, its off-diagonal jumps, geometric durations)."""
    X = _as_2d(X)
    K, D = int(n_states), int(max_duration)
    if K < 2 or D < 2:
        raise ValueError("an HSMM needs at least two states and max_duration >= 2")
    h = init_hmm or fit_sticky_hmm(X, K, seed=seed, n_init=3, label_column=label_column)
    A0 = h.fit.transmat.copy()
    stay = np.diag(A0).copy()
    A = A0.copy()
    np.fill_diagonal(A, 0.0)
    A /= A.sum(1, keepdims=True)
    dur = np.array([_geometric_pmf(min(max(a, 1e-3), 1 - 1e-3), D) for a in stay])
    if family != "geometric":
        dur = np.array([_fit_duration(dur[k] * 100.0, family, D, smoothing)[0] for k in range(K)])      # start inside the family so that EM is monotone from the first step
    pi, mu, cov = h.fit.startprob.copy(), h.fit.means.copy(), h.fit.covars.copy()
    hist: list = []
    params: dict = {}
    prev = -np.inf
    ll = -np.inf
    for it in range(int(n_iter)):
        alpha, filt, logc, ll, p_new, bs, csc, inflow = hsmm_forward(_emission(X, mu, cov), pi, A, dur)
        hist.append(ll)
        if ll - prev < tol * (1 + abs(ll)) and it > 0:
            break
        prev = ll
        beta = _hsmm_backward(bs, csc, A, dur)
        gam = alpha * beta
        occupancy = gam.sum(2)
        occupancy /= occupancy.sum(1, keepdims=True)
        # expected jump counts and duration counts of fresh segments started at t+1 (t >= 1), plus the initial segment
        u = bs[1:, :, None] * beta[1:]                                              # (T-1, K, D)
        g = (dur[None] * u).sum(2)                                                  # (T-1, K)
        n_jump = np.einsum("tk,kj,tj->kj", alpha[:-1, :, 0], A, g / csc[1:, None])
        m_dur = np.einsum("tj,jd,tjd->jd", inflow[1:], dur, u / csc[1:, None, None])
        init = alpha[0] * beta[0]
        init /= init.sum()
        m_dur = m_dur + init
        pi = init.sum(1) + 1e-12
        pi /= pi.sum()
        A = n_jump + 1e-12
        np.fill_diagonal(A, 0.0)
        A /= A.sum(1, keepdims=True)
        fitted = [_fit_duration(m_dur[k], family, D, smoothing) for k in range(K)]
        dur = np.array([f[0] for f in fitted])
        params = {"duration_parameters": [f[1] for f in fitted]}
        mu, cov = _m_step_emission(X, occupancy, reg)
    order = np.argsort([float(c[label_column, label_column]) for c in cov], kind="stable")
    A = A[np.ix_(order, order)]
    dp = params.get("duration_parameters", [{}] * K)
    return HSMMFit(pi[order], A, dur[order], mu[order], cov[order], float(ll), hist, family, {"duration_parameters": [dp[i] for i in order]})


def simulate_hsmm(T: int, pi, A, dur, mu, sigma, seed: int = 0):
    """A path of the explicit-duration model; returns (states, y, segment_starts)."""
    rng = np.random.default_rng(seed)
    A, dur = np.asarray(A, float), np.asarray(dur, float)
    K, D = dur.shape
    s = np.empty(T, int)
    starts = []
    t, k = 0, int(rng.choice(K, p=pi))
    while t < T:
        d = int(rng.choice(np.arange(1, D + 1), p=dur[k]))
        starts.append(t)
        s[t: t + d] = k
        t += d
        k = int(rng.choice(K, p=A[k]))
    return s[:T], rng.normal(np.asarray(mu, float)[s[:T]], np.asarray(sigma, float)[s[:T]]), starts


# ------------------------------------------------------------------------------------------------------------------------------------ time-varying transition probabilities
def _softmax_rows(logits):
    z = logits - logits.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def tvtp_matrices(Zs: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """A[t] = transition matrix into day t, from the covariates of day t-1: shape (T, K, K). ``Zs`` is the (T, p) standardised covariate array; ``theta`` is (K, K, p + 1) with theta[i, 0] = 0."""
    T = len(Zs)
    K = theta.shape[0]
    X = np.concatenate([np.ones((T, 1)), Zs], axis=1)                                # (T, q): row t holds [1, z_t]
    logits = np.einsum("ijq,tq->tij", theta, X)                                       # logits[t] uses z_t
    P = _softmax_rows(logits)
    A = np.empty((T, K, K))
    A[1:] = P[:-1]                                                                    # into day t: the covariates of day t-1
    A[0] = P[0]                                                                       # unused (day 0 starts from pi)
    return A


@dataclass
class TVTPFit:
    pi: np.ndarray
    theta: np.ndarray
    mu: np.ndarray
    cov: np.ndarray
    z_mean: np.ndarray
    z_std: np.ndarray
    loglik: float
    history: list = field(default_factory=list)
    ridge: float = 0.0

    def standardise(self, Z) -> np.ndarray:
        return (np.asarray(Z, float) - self.z_mean) / self.z_std


def _tvtp_objective(flat, i, K, X, W, ridge):
    """-sum_t sum_j W[t, j] log softmax_j(theta_i . x_t) + ridge/2 ||slopes||^2 and its gradient; flat is theta[i, 1:, :] (K-1, q)."""
    q = X.shape[1]
    th = np.zeros((K, q))
    th[1:] = flat.reshape(K - 1, q)
    logits = X @ th.T
    lse = logsumexp(logits, axis=1)
    mass = W.sum(1)
    val = -(W * (logits - lse[:, None])).sum()
    P = np.exp(logits - lse[:, None])
    grad = -((W - mass[:, None] * P).T @ X)[1:]
    pen_mask = np.ones(q)
    pen_mask[0] = 0.0                                                                # the intercept is not penalised
    val += 0.5 * ridge * ((th[1:] * pen_mask) ** 2).sum()
    grad = grad + ridge * th[1:] * pen_mask
    return float(val), grad.ravel()


def fit_tvtp(X, Z, n_states: int = 2, *, ridge: float = 1e-2, n_iter: int = 80, tol: float = 1e-6, seed: int = 0, reg: float = 1e-6, label_column: int = 0, init: HMMEMResult | None = None) -> TVTPFit:
    """EM for a Gaussian HMM whose transition probabilities are a multinomial logit of the covariates known at the end of the previous day (``Z``: (T, p))."""
    X = _as_2d(X)
    Z = np.asarray(Z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    if len(Z) != len(X) or not np.isfinite(Z).all():
        raise ValueError("Z must be finite with one row per observation")
    K = int(n_states)
    z_mean, z_std = Z.mean(0), Z.std(0)
    if np.any(z_std <= 0):
        raise ValueError("a covariate is constant: drop it (the intercept is included automatically)")
    Zs = (Z - z_mean) / z_std
    T, p = Zs.shape
    q = p + 1
    h = init or fit_sticky_hmm(X, K, seed=seed, n_init=3, label_column=label_column)
    pi, mu, cov = h.fit.startprob.copy(), h.fit.means.copy(), h.fit.covars.copy()
    theta = np.zeros((K, K, q))
    theta[:, :, 0] = np.log(np.maximum(h.fit.transmat, 1e-12)) - np.log(np.maximum(h.fit.transmat[:, :1], 1e-12))
    Xd = np.concatenate([np.ones((T, 1)), Zs], axis=1)
    hist: list = []
    prev = -np.inf
    ll = -np.inf
    for it in range(int(n_iter)):
        A = tvtp_matrices(Zs, theta)
        fb = forward_backward(_emission(X, mu, cov), pi, A)
        ll = fb["loglik"]
        pen = 0.5 * ridge * (theta[:, 1:, 1:] ** 2).sum()
        hist.append(ll - pen)
        if ll - pen - prev < tol * (1 + abs(ll)) and it > 0:
            break
        prev = ll - pen
        xi = fb["xi"]                                                                # (T-1, K, K): the move into day t+1, driven by Zs[t]
        for i in range(K):
            res = optimize.minimize(_tvtp_objective, theta[i, 1:].ravel(), args=(i, K, Xd[:-1], xi[:, i, :], ridge), jac=True, method="L-BFGS-B", options={"maxiter": 200})
            theta[i, 1:] = res.x.reshape(K - 1, q)
        pi = fb["gamma"][0] + 1e-12
        pi /= pi.sum()
        mu, cov = _m_step_emission(X, fb["gamma"], reg)
    order = np.argsort([float(c[label_column, label_column]) for c in cov], kind="stable")
    # relabel states, keeping theta[i, 0] = 0 as the reference column: re-reference each row to its new first column
    th = theta[np.ix_(order, order)]
    th = th - th[:, :1, :]
    return TVTPFit(pi[order], th, mu[order], cov[order], z_mean, z_std, float(ll), hist, float(ridge))


def filter_tvtp(X, Z, fit: TVTPFit) -> dict:
    """Filtered state probabilities with time-varying transitions driven by Z (causal: day t uses Z up to day t-1 and X up to day t)."""
    X = _as_2d(X)
    Z = np.asarray(Z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    if len(Z) != len(X):
        raise ValueError("Z must have one row per observation")
    A = tvtp_matrices(fit.standardise(Z), fit.theta)
    alpha, logc, loglik, p_change, _, _ = forward(_emission(X, fit.mu, fit.cov), fit.pi, A)
    return {"probs": alpha, "p_change": p_change, "loglik": loglik, "log_pred": logc, "transition": A, "kind": "filtered"}


# ------------------------------------------------------------------------------------------------------------------------------------ durations
def _spells(labels) -> list[dict]:
    lab = np.asarray(labels)
    ok = ~np.isnan(lab.astype(float)) if lab.dtype.kind == "f" else np.ones(len(lab), bool)
    lab = lab[ok].astype(int)
    out: list[dict] = []
    if len(lab) == 0:
        return out
    start = 0
    for t in range(1, len(lab) + 1):
        if t == len(lab) or lab[t] != lab[start]:
            out.append({"state": int(lab[start]), "length": t - start, "left_censored": start == 0, "right_censored": t == len(lab)})
            start = t
    return out


def _weibull_negll(params, d, event):
    k, s = np.exp(params)
    surv_prev = np.exp(-((d - 1.0) / s) ** k)
    surv = np.exp(-(d / s) ** k)
    ll_event = np.log(np.maximum(surv_prev - surv, TINY))
    ll_cens = np.log(np.maximum(surv_prev, TINY))
    return -float(np.where(event, ll_event, ll_cens).sum())


def duration_summary(labels, n_states: int | None = None) -> dict:
    """Empirical regime-duration distribution of a hard-label path: per state, spells (the left-censored first spell is excluded, the right-censored last spell is a censored observation),
    Kaplan-Meier survival, empirical hazard, geometric and discrete-Weibull fits by censored maximum likelihood with AIC, mean/median. Labels are those of whatever path you pass:
    durations of *filtered* labels are causal but flicker; durations of smoothed labels are retrospective (the caller says which)."""
    sp = _spells(labels)
    K = n_states if n_states is not None else (max((s["state"] for s in sp), default=-1) + 1)
    out = {"n_spells": len(sp), "left_censored_excluded": int(bool(sp and sp[0]["left_censored"])), "states": []}
    for k in range(K):
        mine = [s for s in sp if s["state"] == k and not s["left_censored"]]
        d = np.array([s["length"] for s in mine], float)
        event = np.array([not s["right_censored"] for s in mine], bool)
        row: dict = {"state": k, "n_spells": int(len(d)), "n_completed": int(event.sum()), "n_censored": int((~event).sum())}
        if len(d) == 0:
            out["states"].append({**row, "note": "no usable spell"})
            continue
        grid = np.arange(1, int(d.max()) + 1)
        at_risk = np.array([(d >= g).sum() for g in grid], float)
        events = np.array([((d == g) & event).sum() for g in grid], float)
        haz = np.where(at_risk > 0, events / np.maximum(at_risk, 1), 0.0)
        km = np.cumprod(1.0 - haz)
        row.update({"grid": grid.tolist(), "hazard": haz.tolist(), "survival": km.tolist(), "mean_observed": float(d.mean()), "max": int(d.max())})
        below = np.flatnonzero(km <= 0.5)
        row["median_km"] = float(grid[below[0]]) if len(below) else None
        n_ev = max(int(event.sum()), 0)
        if n_ev >= 1:
            p_hat = n_ev / (n_ev + float((d - 1).sum()))
            ll_g = float(np.where(event, np.log(p_hat) + (d - 1) * np.log1p(-p_hat), (d - 1) * np.log1p(-p_hat)).sum()) if p_hat < 1 else float("nan")
            row["geometric"] = {"stay_probability": 1 - p_hat, "mean_duration": 1.0 / p_hat, "loglik": ll_g, "aic": 2 - 2 * ll_g if np.isfinite(ll_g) else None}
        if n_ev >= 3 and len(np.unique(d[event])) >= 2:
            r = optimize.minimize(_weibull_negll, x0=np.log([1.0, max(d.mean(), 1.0)]), args=(d, event), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000})
            k_hat, s_hat = np.exp(r.x)
            row["weibull"] = {"shape": float(k_hat), "scale": float(s_hat), "loglik": float(-r.fun), "aic": float(4 + 2 * r.fun),
                              "hazard_is": "rising" if k_hat > 1.05 else ("falling" if k_hat < 0.95 else "about constant")}
        out["states"].append(row)
    return out


def hsmm_duration_summary(fit: HSMMFit) -> dict:
    """Mean, median, survival and hazard of each state's fitted duration pmf (model-based, no label path involved)."""
    out = []
    d = np.arange(1, fit.max_duration + 1)
    for k in range(fit.n_states):
        p = fit.dur[k]
        surv = 1 - np.cumsum(p) + p                                          # P(D >= d)
        surv_gt = np.concatenate((surv[1:], [0.0]))                          # P(D > d)
        h = np.where(surv > 1e-12, p / np.maximum(surv, 1e-300), 1.0)
        out.append({"state": k, "pmf": p.tolist(), "survival": surv_gt.tolist(), "hazard": h.tolist(), "mean": float(p @ d), "median": int(d[np.searchsorted(np.cumsum(p), 0.5)]),
                    "stay_probability_equivalent": float(1 - 1.0 / max(p @ d, 1.0))})
    return {"states": out, "family": fit.family}


# ------------------------------------------------------------------------------------------------------------------------------------ hierarchical Bayesian regimes (Gibbs)
@dataclass
class GibbsResult:
    """Posterior summaries of the weak-limit sticky HDP-HMM. Every probability here is **smoothed** (it conditions on the whole sample)."""

    L: int
    n_draws: int
    prob_by_rank: np.ndarray            # (T, L) P(day t is in the state of variance rank r | y), over draws (rank among the occupied states); smoothed
    change_prob: np.ndarray             # (T,) P(z_t != z_{t-1} | y); smoothed
    n_active: dict                      # number of occupied states -> posterior probability
    persistence: np.ndarray             # per-draw mean self-transition probability of the occupied states
    sigma_by_rank: np.ndarray           # (n_draws, L) NaN where fewer than r+1 states are occupied
    mu_by_rank: np.ndarray
    loglik: np.ndarray                  # per-draw log p(y | z, theta)
    kind: str = "smoothed"
    settings: dict = field(default_factory=dict)
    prob_other: np.ndarray | None = None  # (T,) 1 - sum of prob_by_rank: P(the day is in a state whose share of days is below ``active_share``)


def _ffbs(log_b, pi0, P, rng):
    T, K = log_b.shape
    alpha = np.empty((T, K))
    a = pi0 * np.exp(log_b[0] - log_b[0].max())
    alpha[0] = a / a.sum()
    for t in range(1, T):
        a = (alpha[t - 1] @ P) * np.exp(log_b[t] - log_b[t].max())
        alpha[t] = a / a.sum()
    z = np.empty(T, int)
    z[-1] = rng.choice(K, p=alpha[-1])
    for t in range(T - 2, -1, -1):
        w = alpha[t] * P[:, z[t + 1]]
        z[t] = rng.choice(K, p=w / w.sum())
    return z


def sticky_hdp_hmm_gibbs(y, L: int = 4, *, alpha: float = 5.0, kappa: float = 20.0, gamma: float = 2.0, n_iter: int = 300, burn: int = 100, seed: int = 0, active_share: float = 0.03,
                         prior: dict | None = None) -> GibbsResult:
    """Gibbs sampler for the weak-limit sticky HDP-HMM with univariate Normal-Inverse-Gamma emissions (see the module docstring). ``prior``: m0, k0, a0, b0 (defaults from the data scale)."""
    y = np.asarray(y, float).ravel()
    T = len(y)
    if T < 10 or not np.isfinite(y).all():
        raise ValueError("need at least 10 finite observations")
    if L < 1 or n_iter <= burn or burn < 0 or alpha <= 0 or kappa < 0 or gamma <= 0:
        raise ValueError("L >= 1, n_iter > burn >= 0, alpha > 0, kappa >= 0 and gamma > 0 are required")
    rng = np.random.default_rng(seed)
    pr = {"m0": float(y.mean()), "k0": 0.05, "a0": 2.0, "b0": 2.0 * float(y.var() + 1e-12) / 2.0, **(prior or {})}
    from sklearn.cluster import KMeans

    z = KMeans(L, n_init=1, random_state=seed).fit(y[:, None]).labels_ if L > 1 else np.zeros(T, int)
    beta = np.full(L, 1.0 / L)
    sigma2 = np.full(L, y.var() + 1e-12)
    mu = np.full(L, y.mean())
    P = np.full((L, L), 1.0 / L)
    rho = kappa / (alpha + kappa)
    keep = n_iter - burn
    prob_rank = np.zeros((T, L))
    change = np.zeros(T)
    n_active_counts: dict = {}
    pers = np.empty(keep)
    sig_rank = np.full((keep, L), np.nan)
    mu_rank = np.full((keep, L), np.nan)
    ll_draw = np.empty(keep)
    for it in range(n_iter):
        # 1. emissions | z (conjugate NIG)
        for k in range(L):
            yk = y[z == k]
            n = len(yk)
            if n:
                xb = yk.mean()
                kn = pr["k0"] + n
                mn = (pr["k0"] * pr["m0"] + n * xb) / kn
                an = pr["a0"] + 0.5 * n
                bn = pr["b0"] + 0.5 * ((yk - xb) ** 2).sum() + 0.5 * pr["k0"] * n * (xb - pr["m0"]) ** 2 / kn
            else:
                kn, mn, an, bn = pr["k0"], pr["m0"], pr["a0"], pr["b0"]
            sigma2[k] = bn / rng.gamma(an)
            mu[k] = rng.normal(mn, np.sqrt(sigma2[k] / kn))
        # 2. z | rest by forward-filter backward-sample
        log_b = -0.5 * (np.log(2 * np.pi * sigma2)[None, :] + (y[:, None] - mu[None, :]) ** 2 / sigma2[None, :])
        z = _ffbs(log_b, beta, P, rng)
        # 3. transition counts, auxiliary table counts m_jk, sticky override, beta | m, pi | beta, n
        n_jk = np.zeros((L, L))
        np.add.at(n_jk, (z[:-1], z[1:]), 1.0)
        m_jk = np.zeros((L, L))
        for j in range(L):
            for k in range(L):
                n = int(n_jk[j, k])
                if n:
                    a = alpha * beta[k] + (kappa if j == k else 0.0)
                    m_jk[j, k] = float((rng.random(n) < a / (a + np.arange(n))).sum())
        m_bar = m_jk.copy()
        for j in range(L):
            if m_jk[j, j] > 0 and kappa > 0:
                w = rng.binomial(int(m_jk[j, j]), rho / (rho + beta[j] * (1 - rho)))
                m_bar[j, j] = m_jk[j, j] - w
        beta = rng.dirichlet(gamma / L + m_bar.sum(0))
        beta = np.maximum(beta, 1e-12)
        beta /= beta.sum()
        for j in range(L):
            P[j] = rng.dirichlet(alpha * beta + kappa * (np.arange(L) == j) + n_jk[j] + 1e-12)
        if it >= burn:
            i = it - burn
            occ = np.bincount(z, minlength=L) / T
            active = np.flatnonzero(occ > active_share)
            n_act = len(active)
            n_active_counts[n_act] = n_active_counts.get(n_act, 0) + 1
            order = active[np.argsort(sigma2[active])]
            rank = np.full(L, -1)
            rank[order] = np.arange(len(order))
            r = rank[z]
            ok = r >= 0
            prob_rank[np.flatnonzero(ok), r[ok]] += 1
            change[1:] += (z[1:] != z[:-1])
            pers[i] = float(np.mean([P[k, k] for k in active])) if n_act else np.nan
            sig_rank[i, : len(order)] = np.sqrt(sigma2[order])
            mu_rank[i, : len(order)] = mu[order]
            ll_draw[i] = float(log_b[np.arange(T), z].sum())
    prob_rank /= keep
    change /= keep
    other = np.clip(1.0 - prob_rank.sum(1), 0.0, 1.0)
    return GibbsResult(L, keep, prob_rank, change, {k: v / keep for k, v in sorted(n_active_counts.items())}, pers, sig_rank, mu_rank, ll_draw, "smoothed",
                       {"alpha": alpha, "kappa": kappa, "gamma": gamma, "n_iter": n_iter, "burn": burn, "seed": seed, "active_share": active_share, **{f"prior_{k}": v for k, v in pr.items()}}, other)


# ------------------------------------------------------------------------------------------------------------------------------------ switching linear state space
@dataclass
class SwitchingSSM:
    """x_t = F_k x_{t-1} + c_k + w_t, w ~ N(0, Q_k); y_t = H_k x_t + d_k + v_t, v ~ N(0, R_k); k = s_t follows a Markov chain with transition matrix ``trans`` and s_0 ~ ``w0``; x_0 ~ N(m0, P0)."""

    F: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    R: np.ndarray
    trans: np.ndarray
    w0: np.ndarray
    m0: np.ndarray
    P0: np.ndarray
    c: np.ndarray | None = None
    d: np.ndarray | None = None

    def __post_init__(self):
        self.F, self.Q, self.H, self.R = (np.asarray(a, float) for a in (self.F, self.Q, self.H, self.R))
        self.trans, self.w0, self.m0, self.P0 = (np.asarray(a, float) for a in (self.trans, self.w0, self.m0, self.P0))
        K, n, _ = self.F.shape
        m = self.H.shape[1]
        if self.Q.shape != (K, n, n) or self.H.shape != (K, m, n) or self.R.shape != (K, m, m) or self.trans.shape != (K, K) or self.w0.shape != (K,):
            raise ValueError("inconsistent switching state-space dimensions")
        if np.any(np.abs(self.trans.sum(1) - 1) > 1e-8) or abs(self.w0.sum() - 1) > 1e-8 or np.any(self.trans < 0) or np.any(self.w0 < 0):
            raise ValueError("trans rows and w0 must be probability vectors")
        for k in range(K):
            if np.linalg.eigvalsh(0.5 * (self.R[k] + self.R[k].T)).min() <= 0:
                raise ValueError("every observation noise covariance must be positive definite")
        self.c = np.zeros((K, n)) if self.c is None else np.asarray(self.c, float)
        self.d = np.zeros((K, m)) if self.d is None else np.asarray(self.d, float)

    @property
    def K(self) -> int:
        return self.F.shape[0]


def _kf_update(m, P, mod: SwitchingSSM, k, y):
    y = np.atleast_1d(np.asarray(y, float))
    mp = mod.F[k] @ m + mod.c[k]
    Pp = mod.F[k] @ P @ mod.F[k].T + mod.Q[k]
    v = y - (mod.H[k] @ mp + mod.d[k])
    S = mod.H[k] @ Pp @ mod.H[k].T + mod.R[k]
    S = 0.5 * (S + S.T)
    L = np.linalg.cholesky(S)
    Kg = np.linalg.solve(S, mod.H[k] @ Pp).T
    mf = mp + Kg @ v
    I = np.eye(len(m))
    IKH = I - Kg @ mod.H[k]
    Pf = IKH @ Pp @ IKH.T + Kg @ mod.R[k] @ Kg.T                                  # Joseph form
    z = np.linalg.solve(L, v)
    ll = -0.5 * (len(y) * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + z @ z)
    return mf, 0.5 * (Pf + Pf.T), float(ll)


def _collapse(w, ms, Ps):
    """Moment-match a Gaussian mixture (weights w) to one Gaussian."""
    w = np.asarray(w, float)
    w = w / w.sum()
    m = np.tensordot(w, ms, axes=1)
    diff = ms - m
    P = np.tensordot(w, Ps + diff[:, :, None] * diff[:, None, :], axes=1)
    return m, 0.5 * (P + P.T)


def switching_filter(y, model: SwitchingSSM, method: str = "gpb2") -> dict:
    """Filtered regime probabilities, filtered state mean and the approximate log-likelihood of a Gaussian switching state-space model.

    ``gpb1``  one Gaussian is carried (all K x K hypotheses collapsed to one each step);
    ``gpb2``  the Kim (1994) filter: K Gaussians, collapsed over the previous regime each step (K^2 updates);
    ``imm``   interacting multiple model: mix the K estimates by the regime transition, then K updates (Blom and Bar-Shalom 1988).
    All are approximations to the exact (K^t-component) filter and return **filtered** quantities (row t uses y_1..y_t).
    """
    if method not in ("gpb1", "gpb2", "imm"):
        raise ValueError("method must be gpb1, gpb2 or imm")
    y = np.asarray(y, float)
    y = y[:, None] if y.ndim == 1 else y
    if not np.isfinite(y).all():
        raise ValueError("y contains a missing or infinite value")
    K, n = model.K, len(model.m0)
    T = len(y)
    probs = np.empty((T, K))
    means = np.empty((T, n))
    logc = np.empty(T)
    # state: weights w (K), per-regime means/covs; gpb1 keeps one shared Gaussian
    w = model.w0.copy()
    ms = np.tile(model.m0, (K, 1))
    Ps = np.tile(model.P0, (K, 1, 1))
    for t in range(T):
        if method == "gpb2":
            lj = np.empty((K, K))
            mf = np.empty((K, K, n))
            Pf = np.empty((K, K, n, n))
            for i in range(K):
                for j in range(K):
                    mf[i, j], Pf[i, j], ll = _kf_update(ms[i], Ps[i], model, j, y[t])
                    lj[i, j] = np.log(max(w[i], TINY)) + np.log(max(model.trans[i, j], TINY)) + ll
        elif method == "imm":
            cbar = w @ model.trans                                                  # P(s_t = j | y_{1:t-1})
            lj = np.empty(K)
            mf = np.empty((K, n))
            Pf = np.empty((K, n, n))
            for j in range(K):
                mix = w * model.trans[:, j] / max(cbar[j], TINY)
                m0j, P0j = _collapse(mix, ms, Ps)
                mf[j], Pf[j], ll = _kf_update(m0j, P0j, model, j, y[t])
                lj[j] = np.log(max(cbar[j], TINY)) + ll
        else:
            cbar = w @ model.trans
            lj = np.empty(K)
            mf = np.empty((K, n))
            Pf = np.empty((K, n, n))
            for j in range(K):
                mf[j], Pf[j], ll = _kf_update(ms[0], Ps[0], model, j, y[t])
                lj[j] = np.log(max(cbar[j], TINY)) + ll
        total = float(logsumexp(lj))
        logc[t] = total
        post = np.exp(lj - total)
        if method == "gpb2":
            w = post.sum(0)
            for j in range(K):
                ms[j], Ps[j] = _collapse(post[:, j], mf[:, j], Pf[:, j]) if w[j] > 1e-300 else (ms[j], Ps[j])
        elif method == "imm":
            w = post
            ms, Ps = mf.copy(), Pf.copy()
        else:
            w = post
            m1, P1 = _collapse(post, mf, Pf)
            ms = np.tile(m1, (K, 1))
            Ps = np.tile(P1, (K, 1, 1))
        probs[t] = w
        means[t] = w @ ms if method != "gpb1" else ms[0]
    return {"probs": probs, "state_mean": means, "log_pred": logc, "loglik": float(logc.sum()), "method": method, "kind": "filtered",
            "approximation": {"gpb1": "one Gaussian is carried: all K x K hypotheses are collapsed each step", "gpb2": "K Gaussians: hypotheses collapsed over the previous regime each step (Kim filter)",
                              "imm": "K Gaussians: the regime estimates are mixed before each step, then K filters run"}[method]}


# ------------------------------------------------------------------------------------------------------------------------------------ contract helpers
def regime_path(probs, kind: str, parameters: str, names=None, index=None, source: str = "unspecified") -> RegimePath:
    """Wrap probabilities with their information set (see ``regime_bayes.RegimePath``)."""
    K = np.asarray(probs).shape[1]
    return RegimePath(np.asarray(probs, float), kind, parameters, None if index is None else tuple(index), tuple(names) if names is not None else tuple(f"state_{k}" for k in range(K)), source)
