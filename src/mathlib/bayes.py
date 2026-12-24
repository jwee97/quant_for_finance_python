"""Bayesian computation demonstrations (MASTER_SPEC 17.6): particle filters checked against the exact Kalman filter, a tempered sequential Monte Carlo sampler (log evidence and posterior of a conjugate regression checked
against the closed forms), mean-field Gaussian variational inference (ADVI-style reparameterisation gradients, checked against the exact posterior and the known mean-field optimum) and posterior predictive checks.

Reuse: the particle filter itself is ``src/models/regime_smc.py`` (bootstrap and auxiliary filters, resampling schemes, stochastic-volatility and regime models; unchanged) and the exact reference is
``src/econometrics/statespace.py``'s Kalman filter. What is new here is the SMC *sampler* (not a filter), the variational inference, the posterior predictive checks and the comparisons.

Conjugate reference model (Bayesian linear regression with known noise variance): y = X w + e, e ~ N(0, s2 I), w ~ N(0, t2 I). Posterior N(m, S) with S^-1 = X'X/s2 + I/t2, m = S X'y/s2, and the log evidence is
log N(y; 0, s2 I + t2 X X'). All formulas are exact, so every sampler or approximation here can be checked against them.

Mean-field facts used as checks: for a Gaussian posterior with precision matrix L the optimal diagonal-Gaussian approximation has the exact mean and variances 1/L_ii, which are *smaller* than the true marginal variances whenever
the posterior is correlated (the well-known underestimation of uncertainty by mean-field VI); the ELBO equals log evidence minus the KL divergence from q to the posterior.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
from scipy.special import logsumexp

from ..models.regime_smc import LinearGaussianModel, particle_filter, resample_indices


# ------------------------------------------------------------------------------------------------------------------------------------------ conjugate reference
def blr_posterior(X, y, s2: float, t2: float) -> dict:
    """Exact posterior N(m, S) and log evidence of the Bayesian linear regression with known noise variance s2 and prior N(0, t2 I)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, d = X.shape
    if s2 <= 0 or t2 <= 0 or len(y) != n:
        raise ValueError("variances must be positive and X, y consistent")
    L = X.T @ X / s2 + np.eye(d) / t2
    S = np.linalg.inv(L)
    m = S @ X.T @ y / s2
    C = s2 * np.eye(n) + t2 * X @ X.T
    sign, logdet = np.linalg.slogdet(C)
    log_ev = float(-0.5 * (n * np.log(2 * np.pi) + logdet + y @ np.linalg.solve(C, y)))
    return {"mean": m, "cov": S, "precision": L, "log_evidence": log_ev}


def blr_log_joint(X, y, s2: float, t2: float):
    """log p(y, w) up to nothing (normalised) and its gradient in w."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, d = X.shape
    c = -0.5 * n * np.log(2 * np.pi * s2) - 0.5 * d * np.log(2 * np.pi * t2)

    def logp(w):
        w = np.atleast_2d(w)
        r = y[None, :] - w @ X.T
        return c - 0.5 * (r ** 2).sum(1) / s2 - 0.5 * (w ** 2).sum(1) / t2

    def grad(w):
        w = np.atleast_2d(w)
        return (y[None, :] - w @ X.T) @ X / s2 - w / t2
    return logp, grad


# ------------------------------------------------------------------------------------------------------------------------------------------ particle filter against the exact Kalman filter
def particle_filter_vs_kalman(y, F, H, Q, R, m0, P0, N: int = 2000, method: str = "bootstrap", seed: int = 0) -> dict:
    """Run the existing bootstrap or auxiliary particle filter and the exact Kalman filter (src/econometrics/statespace.py) on the same linear-Gaussian data and compare filtered means, variances and the log likelihood."""
    from ..econometrics.statespace import StateSpace

    y = np.asarray(y, float)
    y = y[:, None] if y.ndim == 1 else y
    model = LinearGaussianModel(F, H, Q, R, m0, P0)
    pf = particle_filter(y, model, N, method=method, seed=seed)
    ss = StateSpace(T=np.atleast_2d(F), Z=np.atleast_2d(H), H=np.atleast_2d(R), Q=np.atleast_2d(Q), a0=np.atleast_1d(m0), P0=np.atleast_2d(P0)).filter(y)
    km = np.asarray(ss.filtered_state)
    kv = np.stack([np.diag(P) for P in np.asarray(ss.filtered_cov)])
    return {"pf_mean": pf.filtered_mean, "pf_var": pf.filtered_var, "kalman_mean": km, "kalman_var": kv, "pf_loglik": float(pf.loglik), "kalman_loglik": float(ss.loglik), "ess": pf.ess,
            "mean_rmse": float(np.sqrt(np.mean((pf.filtered_mean - km) ** 2))), "resampled": int(pf.resampled.sum())}


# ------------------------------------------------------------------------------------------------------------------------------------------ tempered SMC sampler
def smc_sampler(log_prior, sample_prior, log_lik, dim: int, N: int = 1000, ess_frac: float = 0.5, n_mh: int = 5, seed: int = 0, max_stages: int = 200) -> dict:
    """Tempered sequential Monte Carlo sampler (Del Moral, Doucet and Jasra 2006): particles from the prior move through pi_lambda proportional to prior x likelihood^lambda, lambda from 0 to 1.

    At each stage the next lambda is found by bisection so that the effective sample size of the incremental weights is ``ess_frac * N``; weights are updated, particles are resampled (systematic, from
    src/models/regime_smc.py) and moved by ``n_mh`` random-walk Metropolis steps invariant for pi_lambda with a proposal covariance proportional to the weighted particle covariance (2.38^2/dim). The log of the
    normalising constant is the sum over stages of log sum_i W_i L_i^(delta lambda): an unbiased estimate of the evidence Z (the log is biased downward by a term of order 1/N).
    ``log_prior(x)`` and ``log_lik(x)`` take (N, dim) arrays; ``sample_prior(N, rng)`` returns (N, dim).
    """
    if N < 50 or dim < 1 or not 0.1 <= ess_frac <= 0.95:
        raise ValueError("N >= 50, dim >= 1, ess_frac in [0.1, 0.95]")
    rng = np.random.default_rng(seed)
    x = sample_prior(N, rng)
    ll = log_lik(x)
    lam, log_z, temps, ess_hist, acc_hist = 0.0, 0.0, [0.0], [], []
    logW = np.full(N, -np.log(N))
    for stage in range(max_stages):
        if lam >= 1.0:
            break

        def ess_at(l2):
            lw = logW + (l2 - lam) * ll
            w = np.exp(lw - logsumexp(lw))
            return 1.0 / np.sum(w ** 2)
        if ess_at(1.0) >= ess_frac * N:
            new = 1.0
        else:
            lo, hi = lam, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if ess_at(mid) < ess_frac * N:
                    hi = mid
                else:
                    lo = mid
            new = max(hi, lam + 1e-12)
        lw = logW + (new - lam) * ll
        log_z += float(logsumexp(lw))
        logW = lw - logsumexp(lw)
        w = np.exp(logW)
        ess_hist.append(float(1.0 / np.sum(w ** 2)))
        lam = new
        idx = resample_indices(w, rng, "systematic")
        x, ll = x[idx], ll[idx]
        logW = np.full(N, -np.log(N))
        mean = x.mean(0)
        cov = np.atleast_2d(np.cov(x.T)) + 1e-12 * np.eye(dim)
        Lc = np.linalg.cholesky(2.38 ** 2 / dim * cov)
        acc = 0.0
        for _ in range(n_mh):
            prop = x + rng.standard_normal((N, dim)) @ Lc.T
            ll_p = log_lik(prop)
            log_a = log_prior(prop) + lam * ll_p - log_prior(x) - lam * ll
            ok = np.log(rng.uniform(size=N)) < log_a
            x[ok], ll[ok] = prop[ok], ll_p[ok]
            acc += ok.mean() / n_mh
        acc_hist.append(float(acc))
        temps.append(float(lam))
    return {"particles": x, "log_evidence": float(log_z), "temperatures": temps, "ess": ess_hist, "acceptance": acc_hist, "mean": x.mean(0), "cov": np.atleast_2d(np.cov(x.T)), "n_stages": len(temps) - 1, "reached_one": lam >= 1.0}


# ------------------------------------------------------------------------------------------------------------------------------------------ variational inference
def advi_mean_field(logp_fn, grad_fn, dim: int, n_iter: int = 800, n_mc: int = 20, lr: float = 0.05, seed: int = 0, init_mean=None) -> dict:
    """Mean-field Gaussian variational inference by stochastic gradient ascent on the ELBO with the reparameterisation w = mu + exp(omega) * eps (Kucukelbir et al. 2017, here for an unconstrained target with a
    supplied gradient). ELBO(mu, omega) = E[log p(mu + exp(omega) eps)] + sum(omega) + const; gradients: d/dmu = E[grad], d/domega = E[grad * eps] exp(omega) + 1. Adam steps, ``n_mc`` samples per step, Polyak averaging of
    the last quarter of the iterates. Returns the variational mean and standard deviations and the ELBO trace (the entropy constant d/2 log(2 pi e) is included)."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(dim) if init_mean is None else np.asarray(init_mean, float).copy()
    om = np.zeros(dim)
    m1, v1, m2, v2 = np.zeros(dim), np.zeros(dim), np.zeros(dim), np.zeros(dim)
    b1, b2, eps_ = 0.9, 0.999, 1e-8
    elbo, mus, oms = [], [], []
    for t in range(1, n_iter + 1):
        e = rng.standard_normal((n_mc, dim))
        w = mu + np.exp(om) * e
        g = grad_fn(w)
        gm = g.mean(0)
        go = (g * e).mean(0) * np.exp(om) + 1.0
        for k, (p, gr) in enumerate(((mu, gm), (om, go))):
            if k == 0:
                m1 = b1 * m1 + (1 - b1) * gr
                v1 = b2 * v1 + (1 - b2) * gr ** 2
                p += lr * (m1 / (1 - b1 ** t)) / (np.sqrt(v1 / (1 - b2 ** t)) + eps_)
            else:
                m2 = b1 * m2 + (1 - b1) * gr
                v2 = b2 * v2 + (1 - b2) * gr ** 2
                p += lr * (m2 / (1 - b1 ** t)) / (np.sqrt(v2 / (1 - b2 ** t)) + eps_)
        if t % 10 == 0:
            elbo.append(float(logp_fn(mu + np.exp(om) * e).mean() + om.sum() + 0.5 * dim * np.log(2 * np.pi * np.e)))
        if t > 0.75 * n_iter:
            mus.append(mu.copy())
            oms.append(om.copy())
    mu_f, om_f = np.mean(mus, 0), np.mean(oms, 0)
    big = rng.standard_normal((20000, dim))
    elbo_final = float(logp_fn(mu_f + np.exp(om_f) * big).mean() + om_f.sum() + 0.5 * dim * np.log(2 * np.pi * np.e))
    return {"mean": mu_f, "sd": np.exp(om_f), "elbo": elbo_final, "elbo_trace": elbo}


def mean_field_optimum(posterior_mean, posterior_precision) -> dict:
    """The exact optimal diagonal Gaussian for a Gaussian posterior: the posterior mean and variances 1/L_ii (never larger than the true marginal variances)."""
    m, L = np.asarray(posterior_mean, float), np.asarray(posterior_precision, float)
    return {"mean": m, "sd": 1.0 / np.sqrt(np.diag(L))}


def gaussian_kl_diag_vs_full(q_mean, q_sd, p_mean, p_cov) -> float:
    """KL(q || p) for a diagonal Gaussian q and a full Gaussian p."""
    q_mean, q_sd, p_mean, p_cov = np.asarray(q_mean, float), np.asarray(q_sd, float), np.asarray(p_mean, float), np.asarray(p_cov, float)
    d = len(q_mean)
    Pinv = np.linalg.inv(p_cov)
    dm = p_mean - q_mean
    return float(0.5 * (np.trace(Pinv @ np.diag(q_sd ** 2)) + dm @ Pinv @ dm - d + np.linalg.slogdet(p_cov)[1] - 2 * np.log(q_sd).sum()))


# ------------------------------------------------------------------------------------------------------------------------------------------ posterior predictive checks
STATISTICS = {"mean": np.mean, "sd": lambda a: np.std(a, ddof=1), "max": np.max, "min": np.min,
              "skewness": lambda a: float(np.mean(((a - a.mean()) / a.std()) ** 3)), "excess_kurtosis": lambda a: float(np.mean(((a - a.mean()) / a.std()) ** 4) - 3.0),
              "lag1_autocorrelation": lambda a: float(np.corrcoef(a[:-1], a[1:])[0, 1])}


@checked_counts(positive=('n_rep',), whole=('n_rep',))
def normal_posterior_predictive(y, prior_mean: float = 0.0, prior_sd: float = 100.0, known_sd: float | None = None, n_rep: int = 1000, seed: int = 0) -> np.ndarray:
    """Replicated datasets y_rep (n_rep x n) from the posterior predictive of an i.i.d. normal model: with ``known_sd`` the mean has a conjugate normal posterior; otherwise the standard noninformative prior on (mu, sigma^2) gives
    sigma^2 | y ~ (n-1) s^2 / chi2_{n-1}, mu | sigma^2, y ~ N(ybar, sigma^2 / n)."""
    y = np.asarray(y, float)
    n = len(y)
    rng = np.random.default_rng(seed)
    if n < 5 or not np.all(np.isfinite(y)):
        raise ValueError("at least 5 finite observations")
    if known_sd is not None:
        prec = 1 / prior_sd ** 2 + n / known_sd ** 2
        mu_p = (prior_mean / prior_sd ** 2 + y.sum() / known_sd ** 2) / prec
        mu = mu_p + rng.standard_normal(n_rep) / np.sqrt(prec)
        sd = np.full(n_rep, known_sd)
    else:
        s2 = (n - 1) * y.var(ddof=1) / rng.chisquare(n - 1, n_rep)
        sd = np.sqrt(s2)
        mu = y.mean() + sd / np.sqrt(n) * rng.standard_normal(n_rep)
    return mu[:, None] + sd[:, None] * rng.standard_normal((n_rep, n))


def posterior_predictive_check(y, y_rep, statistics=("mean", "sd", "max", "min", "skewness", "excess_kurtosis", "lag1_autocorrelation")) -> dict:
    """Posterior predictive p-values (Gelman, Meng and Stern 1996): ppp = P(T(y_rep) >= T(y) | y) for each statistic, with the replicated statistics. A ppp near 0 or 1 flags a feature of the data that the model does not reproduce.
    These p-values are *not* uniform under a correct model (they are conservative, concentrated towards 0.5), so only extreme values are informative."""
    y, y_rep = np.asarray(y, float), np.asarray(y_rep, float)
    out = {}
    for name in statistics:
        f = STATISTICS[name]
        obs = float(f(y))
        rep = np.array([f(r) for r in y_rep])
        out[name] = {"observed": obs, "ppp": float(np.mean(rep >= obs)), "replicated_mean": float(rep.mean()), "replicated_sd": float(rep.std(ddof=1)), "replicated": rep}
    return out
