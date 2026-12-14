"""Bayesian online change-point detection (BOCPD) and the filtered/smoothed contract for regime estimates (MASTER_SPEC section 9).

Module map (all new; ``models/regimes.py`` is extended, never changed):

* ``regime_bayes``  (this file) BOCPD with Gaussian, Student-t and multivariate-t predictives, hazard functions and their estimation, and the ``RegimePath`` contract.
* ``regime_hmm``    sticky HMM, hidden semi-Markov, time-varying transition probabilities, duration summaries, the Gibbs sampler, switching state space.
* ``regime_smc``    bootstrap and auxiliary particle filters and the regime-switching particle filter.
* ``regime_breaks`` CUSUM, Chow, sup-F, Bai-Perron-style dynamic programming.
* ``regime_policy`` regime uncertainty, adaptive model weights, regime-conditioned covariance/alpha/risk budgets, retraining / risk / execution policies.
* ``regime_sim``    simulated regime data with known truth and the detection / calibration / recovery studies.

**BOCPD** (Adams and MacKay 2007, arXiv:0710.3742). The run length r_t is the number of observations since the last change after seeing x_t; r_t = 0 means a run just ended. With
H(r) = P(run ends after its (r+1)-th observation | it has lasted r),

    P(r_t = r+1, x_{1:t}) = P(r_{t-1} = r, x_{1:t-1}) * pi_r(x_t) * (1 - H(r))
    P(r_t = 0,   x_{1:t}) = sum_r P(r_{t-1} = r, x_{1:t-1}) * pi_r(x_t) * H(r)

where pi_r(x_t) = p(x_t | the r observations of the current run) is the conjugate posterior predictive. Normalising by p(x_t | x_{1:t-1}) = sum_r P(r_{t-1}=r | x_{1:t-1}) pi_r(x_t) gives
the run-length posterior. Everything here is **filtered**: row t uses x_1..x_t only.

With a constant hazard, P(r_t = 0 | x_{1:t}) = h *exactly* for every t (the normaliser absorbs the likelihood), so it carries no information; the information is in the mass on short runs,
P(r_t <= s), and in the MAP run length. With a run-length dependent hazard (Weibull) P(r_t = 0) is informative. Both are returned.

Predictives (all conjugate, so the posterior predictive is closed form):

* ``gaussian``   known variance s2, prior mean N(mu0, tau0^2): predictive N(mu_n, s2 + tau_n^2).
* ``student_t``  Normal-Inverse-Gamma(mu0, kappa0, alpha0, beta0): predictive Student-t with 2*alpha_n d.o.f., location mu_n, scale^2 beta_n (kappa_n + 1) / (alpha_n kappa_n)
                 (Murphy 2007, "Conjugate Bayesian analysis of the Gaussian distribution"). A change in the mean OR the variance is a change.
* ``multivariate`` Normal-Inverse-Wishart(mu0, kappa0, nu0, Psi0): predictive multivariate-t with nu_n - d + 1 d.o.f., location mu_n, scale Psi_n (kappa_n + 1) / (kappa_n (nu_n - d + 1)).

The NIW with d = 1 equals the NIG with alpha = nu / 2 and beta = Psi / 2 (checked in the tests).

Approximations, stated: (i) with ``max_run`` set, only the ``max_run`` most probable run lengths are retained at each step (pruning; the dropped mass is reported and the rest renormalised) - with
``max_run=None`` the recursion is exact; (ii) the prior of the conjugate model is *chosen from data* (``prior_from_sample``): it is an empirical-Bayes prior fixed from an initial sample that is then NOT
re-used as data by ``bocpd_online``, so every row remains a function of the past; (iii) the hazard grid used in ``learn_*_hazard`` is a finite set, and the posterior over it is a
mixture, not a continuous posterior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.special import gammaln
from scipy.special import logsumexp as _scipy_logsumexp

__all__ = ["LookAheadError", "RegimePath", "GaussianKnownVariance", "StudentT", "MultivariateT", "ConstantHazard", "WeibullHazard", "ArrayHazard", "hazard_from_durations",
           "run_bocpd", "bocpd_online", "prior_from_sample", "make_model", "learn_constant_hazard", "learn_weibull_hazard", "alarm_times", "BOCPDOutput", "HazardGridResult"]

LOG_EPS = 1e-300


def logsumexp(a) -> float:
    """``log(sum(exp(a)))`` of a one-dimensional float array, computed as scipy does (shift by the maximum, sum the exponentials, take the logarithm, shift back).

    scipy's version spends most of its time on array-API dispatch and input promotion (about 0.4 ms per call here, 1,800 calls per 600 observations of the recursion below); this one does the arithmetic
    only. A maximum that is not finite (all ``-inf``, or an ``inf`` / NaN present) is handed to scipy so that its conventions for those cases are kept. ``scripts/benchmark_methods.py`` times the two
    on the recursion and ``tests/test_benchmarks.py`` checks that the outputs are identical."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return float(_scipy_logsumexp(a))
    m = a.max()
    if not np.isfinite(m):
        return float(_scipy_logsumexp(a))
    return float(np.log(np.exp(a - m).sum()) + m)


# ------------------------------------------------------------------------------------------------------------------------------------ the contract
class LookAheadError(ValueError):
    """A smoothed (or full-sample-parameter) regime estimate was offered where a real-time one is required."""


@dataclass(frozen=True)
class RegimePath:
    """Probabilities of K regimes over T dates, with the information set they were computed from.

    ``kind``        ``"filtered"``: row t is P(S_t | x_1..x_t); ``"smoothed"``: row t is P(S_t | x_1..x_T) (retrospective, look-ahead).
    ``parameters``  how the model parameters were obtained: ``"known"`` (simulation truth or fixed by the user), ``"estimated_before"`` (fitted on data strictly before the rows they
                    are applied to), ``"estimated_full_sample"`` (fitted on the whole sample: a parameter look-ahead even if the filter itself is causal).
    ``realtime``    True only for a filtered path whose parameters do not use the future. Allocation, retraining and execution policies call ``require_realtime`` and a smoothed
                    path raises ``LookAheadError``: a smoothed probability can never be returned where a real-time one is required.
    """

    probs: np.ndarray
    kind: str
    parameters: str = "known"
    index: tuple | None = None
    names: tuple = ()
    source: str = "unspecified"                       # simulated | historical | user_file | ...

    def __post_init__(self):
        p = np.asarray(self.probs, float)
        if p.ndim != 2 or p.shape[0] < 1 or p.shape[1] < 1:
            raise ValueError("probs must be a (T, K) array")
        if not np.all(np.isfinite(p)) or np.any(p < -1e-12) or np.any(np.abs(p.sum(1) - 1) > 1e-6):
            raise ValueError("every row of probs must be a probability vector")
        if self.kind not in ("filtered", "smoothed"):
            raise ValueError("kind must be 'filtered' or 'smoothed'")
        if self.parameters not in ("known", "estimated_before", "estimated_full_sample"):
            raise ValueError("parameters must be 'known', 'estimated_before' or 'estimated_full_sample'")
        if self.index is not None and len(self.index) != p.shape[0]:
            raise ValueError("index must have one entry per row")
        object.__setattr__(self, "probs", np.clip(p, 0.0, 1.0))

    @property
    def realtime(self) -> bool:
        return self.kind == "filtered" and self.parameters != "estimated_full_sample"

    def require_realtime(self, what: str = "this use") -> "RegimePath":
        if self.kind != "filtered":
            raise LookAheadError(f"{what} needs real-time (filtered) regime probabilities; this path is {self.kind}: row t uses data after t")
        if self.parameters == "estimated_full_sample":
            raise LookAheadError(f"{what} needs real-time regime probabilities; the filter is causal but its parameters were estimated on the whole sample (parameter look-ahead)")
        return self

    def realtime_probs(self, what: str = "this use") -> np.ndarray:
        return self.require_realtime(what).probs

    def as_of(self, t: int) -> "RegimePath":
        """The path truncated to rows 0..t. A smoothed path cannot be truncated: its rows already use data after ``t``."""
        if self.kind != "filtered":
            raise LookAheadError("a smoothed path cannot be restricted to what was known at t: its rows already use later data")
        n = int(t) + 1
        return RegimePath(self.probs[:n], self.kind, self.parameters, None if self.index is None else tuple(self.index[:n]), self.names, self.source)

    def last(self) -> np.ndarray:
        return self.probs[-1]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "parameters": self.parameters, "realtime": self.realtime, "source": self.source, "names": list(self.names) or [f"state_{k}" for k in range(self.probs.shape[1])],
                "probabilities": self.probs.tolist()}


def as_probs(p, what: str = "regime probabilities") -> np.ndarray:
    """Probabilities from a ``RegimePath`` (which must be real-time) or from a plain array (the caller asserts it is real-time)."""
    if isinstance(p, RegimePath):
        return p.realtime_probs(what)
    a = np.asarray(p, float)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or not np.all(np.isfinite(a)) or np.any(a < -1e-12) or np.any(np.abs(a.sum(1) - 1) > 1e-6):
        raise ValueError(f"{what} must be probability vectors (rows summing to one)")
    return np.clip(a, 0.0, 1.0)


# ------------------------------------------------------------------------------------------------------------------------------------ hazards
class ConstantHazard:
    """H(r) = 1/lam for every run length: geometric run lengths with mean ``lam`` (Adams and MacKay 2007)."""

    def __init__(self, lam: float):
        if not np.isfinite(lam) or lam < 1.0:
            raise ValueError("the mean run length lam must be at least 1")
        self.lam = float(lam)

    def h(self, r: np.ndarray) -> np.ndarray:
        return np.full(np.shape(r), 1.0 / self.lam)

    def describe(self) -> dict:
        return {"family": "constant", "mean_run_length": self.lam, "informative_change_probability": False}


class WeibullHazard:
    """Discrete Weibull run lengths: P(duration > r) = exp(-(r/scale)^shape), so H(r) = 1 - exp(-(((r+1)/scale)^shape - (r/scale)^shape)).

    shape = 1 is the geometric (constant hazard) with H = 1 - exp(-1/scale); shape > 1 means the hazard rises with the age of the run (changes become more likely the longer a regime
    has lasted), shape < 1 means a falling hazard (a run that has survived is likely to survive).
    """

    def __init__(self, shape: float, scale: float):
        if not (np.isfinite(shape) and np.isfinite(scale)) or shape <= 0 or scale <= 0:
            raise ValueError("shape and scale must be positive")
        self.shape, self.scale = float(shape), float(scale)

    def h(self, r: np.ndarray) -> np.ndarray:
        r = np.asarray(r, float)
        return -np.expm1(-(((r + 1.0) / self.scale) ** self.shape - (r / self.scale) ** self.shape))

    def survival(self, r) -> np.ndarray:
        return np.exp(-((np.asarray(r, float) / self.scale) ** self.shape))

    def describe(self) -> dict:
        return {"family": "weibull", "shape": self.shape, "scale": self.scale, "informative_change_probability": True}


class ArrayHazard:
    """A tabulated hazard H(0), H(1), ...; run lengths beyond the table use the last entry."""

    def __init__(self, values):
        v = np.asarray(values, float)
        if v.ndim != 1 or len(v) == 0 or not np.all(np.isfinite(v)) or np.any(v < 0) or np.any(v >= 1):
            raise ValueError("a tabulated hazard is a non-empty vector with entries in [0, 1)")
        self.values = v

    def h(self, r: np.ndarray) -> np.ndarray:
        return self.values[np.minimum(np.asarray(r, int), len(self.values) - 1)]

    def describe(self) -> dict:
        return {"family": "tabulated", "length": int(len(self.values)), "informative_change_probability": bool(np.ptp(self.values) > 0)}


def hazard_from_durations(pmf) -> ArrayHazard:
    """H(r) = p(r+1) / P(D > r) from a duration pmf p(1), p(2), ...; the final entry (no mass beyond) is set to 1 - 1e-6 so that the table stays a valid hazard."""
    p = np.asarray(pmf, float)
    if p.ndim != 1 or len(p) == 0 or np.any(p < 0) or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("pmf must be a non-negative vector with a positive sum")
    p = p / p.sum()
    surv = np.cumsum(p[::-1])[::-1]                                                      # P(D > r) = sum_{d >= r+1} p(d), exact in relative terms
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(surv > 1e-12, p / np.maximum(surv, 1e-300), 1.0)
    return ArrayHazard(np.clip(h, 0.0, 1.0 - 1e-6))


# ------------------------------------------------------------------------------------------------------------------------------------ conjugate observation models
class _Model:
    """Sufficient statistics for every current run length (index 0 is the empty run, which predicts from the prior)."""

    dim = 1
    vector = False                                                                    # True when one observation is a vector

    def log_pred(self, x) -> np.ndarray:                                             # pragma: no cover - interface
        raise NotImplementedError

    def update(self, x) -> None:                                                      # pragma: no cover - interface
        raise NotImplementedError

    def select(self, idx: np.ndarray) -> None:                                        # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> dict:                                                       # pragma: no cover - interface
        raise NotImplementedError

    def clone(self) -> "_Model":
        raise NotImplementedError


class GaussianKnownVariance(_Model):
    """x | mu ~ N(mu, s2) with s2 known and mu ~ N(mu0, tau0sq). The change is a change of the mean only."""

    def __init__(self, mu0: float = 0.0, tau0sq: float = 1.0, s2: float = 1.0):
        if not (tau0sq > 0 and s2 > 0 and np.isfinite(mu0)):
            raise ValueError("tau0sq and s2 must be positive")
        self.mu0, self.tau0sq, self.s2 = float(mu0), float(tau0sq), float(s2)
        self.mu = np.array([self.mu0])
        self.tau2 = np.array([self.tau0sq])

    def clone(self):
        return GaussianKnownVariance(self.mu0, self.tau0sq, self.s2)

    def log_pred(self, x):
        var = self.tau2 + self.s2
        with np.errstate(over="ignore"):
            q = np.minimum((x - self.mu) ** 2 / var, 1e300)                          # an observation beyond ~1e154 would overflow the square to inf and make the whole posterior NaN: the cap keeps it finite (it is then ~ -1e300 for every run alike, so only runs that do not contain it keep their weight)
        return -0.5 * (np.log(2 * np.pi * var) + q)

    def update(self, x):
        prec = 1.0 / self.tau2 + 1.0 / self.s2
        new_tau2 = 1.0 / prec
        new_mu = new_tau2 * (self.mu / self.tau2 + x / self.s2)
        self.mu = np.concatenate(([self.mu0], new_mu))
        self.tau2 = np.concatenate(([self.tau0sq], new_tau2))

    def select(self, idx):
        self.mu, self.tau2 = self.mu[idx], self.tau2[idx]

    def describe(self):
        return {"model": "gaussian", "predictive": "Normal (known variance)", "mu0": self.mu0, "tau0sq": self.tau0sq, "s2": self.s2}


class StudentT(_Model):
    """Normal-Inverse-Gamma prior on (mean, variance); the posterior predictive is Student-t (unknown mean and variance: a change in either counts)."""

    def __init__(self, mu0: float = 0.0, kappa0: float = 1.0, alpha0: float = 1.0, beta0: float = 1.0):
        if not (kappa0 > 0 and alpha0 > 0 and beta0 > 0 and np.isfinite(mu0)):
            raise ValueError("kappa0, alpha0 and beta0 must be positive")
        self.mu0, self.kappa0, self.alpha0, self.beta0 = float(mu0), float(kappa0), float(alpha0), float(beta0)
        self.mu, self.kappa, self.alpha, self.beta = (np.array([v]) for v in (self.mu0, self.kappa0, self.alpha0, self.beta0))

    def clone(self):
        return StudentT(self.mu0, self.kappa0, self.alpha0, self.beta0)

    def log_pred(self, x):
        nu = 2.0 * self.alpha
        scale2 = self.beta * (self.kappa + 1.0) / (self.alpha * self.kappa)
        z = (x - self.mu) ** 2 / (nu * scale2)
        return gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(nu * np.pi * scale2) - ((nu + 1.0) / 2.0) * np.log1p(z)

    def update(self, x):
        new_mu = (self.kappa * self.mu + x) / (self.kappa + 1.0)
        new_beta = self.beta + self.kappa * (x - self.mu) ** 2 / (2.0 * (self.kappa + 1.0))
        self.mu = np.concatenate(([self.mu0], new_mu))
        self.kappa = np.concatenate(([self.kappa0], self.kappa + 1.0))
        self.alpha = np.concatenate(([self.alpha0], self.alpha + 0.5))
        self.beta = np.concatenate(([self.beta0], new_beta))

    def select(self, idx):
        self.mu, self.kappa, self.alpha, self.beta = self.mu[idx], self.kappa[idx], self.alpha[idx], self.beta[idx]

    def describe(self):
        return {"model": "student_t", "predictive": "Student-t (Normal-Inverse-Gamma conjugate)", "mu0": self.mu0, "kappa0": self.kappa0, "alpha0": self.alpha0, "beta0": self.beta0}


class MultivariateT(_Model):
    """Normal-Inverse-Wishart prior on (mean vector, covariance); the posterior predictive is a multivariate t. A change in the mean vector or the covariance counts."""

    def __init__(self, mu0, kappa0: float = 1.0, nu0: float | None = None, psi0=None):
        mu0 = np.asarray(mu0, float).ravel()
        d = len(mu0)
        nu0 = float(d + 2 if nu0 is None else nu0)
        psi0 = np.eye(d) if psi0 is None else np.asarray(psi0, float)
        if psi0.shape != (d, d) or not np.allclose(psi0, psi0.T) or np.linalg.eigvalsh(psi0).min() <= 0:
            raise ValueError("psi0 must be a symmetric positive-definite d x d matrix")
        if nu0 <= d - 1 or kappa0 <= 0:
            raise ValueError("need nu0 > d - 1 and kappa0 > 0")
        self.dim, self.mu0, self.kappa0, self.nu0, self.psi0 = d, mu0, float(kappa0), nu0, psi0
        self.vector = True
        self.mu, self.kappa, self.nu, self.psi = mu0[None, :].copy(), np.array([self.kappa0]), np.array([self.nu0]), psi0[None, :, :].copy()

    def clone(self):
        return MultivariateT(self.mu0, self.kappa0, self.nu0, self.psi0)

    def log_pred(self, x):
        d = self.dim
        df = self.nu - d + 1.0
        diff = np.asarray(x, float)[None, :] - self.mu                                                  # (R, d)
        chol = np.linalg.cholesky(self.psi)                                                              # (R, d, d)
        sol = np.linalg.solve(chol, diff[:, :, None])[:, :, 0]                                           # L^{-1} diff
        quad = (sol ** 2).sum(1)                                                                         # diff' Psi^{-1} diff
        logdet_psi = 2.0 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(1)
        logdet_scale = logdet_psi + d * np.log((self.kappa + 1.0) / (self.kappa * df))                  # S = Psi (kappa+1) / (kappa df)
        m_over_df = quad * self.kappa / (self.kappa + 1.0) / 1.0                                         # diff' S^{-1} diff / df  with S^{-1} = Psi^{-1} kappa df / (kappa+1)
        return gammaln((df + d) / 2.0) - gammaln(df / 2.0) - 0.5 * d * np.log(df * np.pi) - 0.5 * logdet_scale - 0.5 * (df + d) * np.log1p(m_over_df)

    def update(self, x):
        x = np.asarray(x, float)
        diff = x[None, :] - self.mu
        new_mu = (self.kappa[:, None] * self.mu + x[None, :]) / (self.kappa[:, None] + 1.0)
        new_psi = self.psi + (self.kappa / (self.kappa + 1.0))[:, None, None] * diff[:, :, None] * diff[:, None, :]
        self.mu = np.concatenate((self.mu0[None, :], new_mu))
        self.kappa = np.concatenate(([self.kappa0], self.kappa + 1.0))
        self.nu = np.concatenate(([self.nu0], self.nu + 1.0))
        self.psi = np.concatenate((self.psi0[None, :, :], new_psi))

    def select(self, idx):
        self.mu, self.kappa, self.nu, self.psi = self.mu[idx], self.kappa[idx], self.nu[idx], self.psi[idx]

    def describe(self):
        return {"model": "multivariate", "predictive": "multivariate Student-t (Normal-Inverse-Wishart conjugate)", "dimension": self.dim, "kappa0": self.kappa0, "nu0": self.nu0}


def prior_from_sample(sample, kind: str = "student_t", alpha0: float = 1.0, kappa0: float = 1.0, nu_extra: float = 2.0):
    """An empirical-Bayes prior from an initial sample (use only data that the recursion will NOT see again).

    student_t: mu0 = sample mean, beta0 = alpha0 * sample variance (so the prior mean of the variance is about the sample variance);
    gaussian: mu0 = sample mean, s2 = sample variance, tau0sq = sample variance;
    multivariate: mu0 = sample mean, Psi0 = (nu0 - d - 1) * sample covariance with nu0 = d + nu_extra + 1 (prior mean of the covariance = sample covariance).
    """
    s = np.asarray(sample, float)
    if kind == "multivariate":
        if s.ndim != 2 or s.shape[0] < s.shape[1] + 2:
            raise ValueError("the prior sample needs at least d + 2 rows")
        d = s.shape[1]
        nu0 = d + nu_extra + 1.0
        cov = np.cov(s, rowvar=False).reshape(d, d) + 1e-12 * np.eye(d)
        return MultivariateT(s.mean(0), kappa0, nu0, (nu0 - d - 1.0) * cov)
    s = s.ravel()
    if len(s) < 3 or not np.isfinite(s).all():
        raise ValueError("the prior sample needs at least 3 finite values")
    var = float(s.var(ddof=1))
    if var <= 0:
        raise ValueError("the prior sample has no variance")
    if kind == "student_t":
        return StudentT(float(s.mean()), kappa0, alpha0, alpha0 * var)
    if kind == "gaussian":
        return GaussianKnownVariance(float(s.mean()), var, var)
    raise ValueError("kind must be gaussian, student_t or multivariate")


def make_model(kind: str, **prior) -> _Model:
    if kind == "gaussian":
        return GaussianKnownVariance(**prior)
    if kind == "student_t":
        return StudentT(**prior)
    if kind == "multivariate":
        return MultivariateT(**prior)
    raise ValueError("kind must be gaussian, student_t or multivariate")


# ------------------------------------------------------------------------------------------------------------------------------------ the recursion
@dataclass
class BOCPDOutput:
    """Filtered run-length posteriors. Row t of every array uses x_1..x_t only (``kind`` is always ``"filtered"``)."""

    cp_prob: np.ndarray                         # P(r_t = 0 | x_1..x_t)
    expected_run_length: np.ndarray             # E[r_t | x_1..x_t]
    map_run_length: np.ndarray
    short_mass: dict                            # s -> P(r_t <= s | x_1..x_t)
    log_pred: np.ndarray                        # log p(x_t | x_1..x_{t-1})
    log_marginal: float                         # sum of log_pred = log p(x_1..x_T)
    run_length_posterior: np.ndarray | None     # (T, T+1) zero-padded, or None when not kept
    binned: np.ndarray | None                   # (T, n_bins) mass in the run-length bins
    bin_edges: tuple
    truncated_mass: float                       # total posterior mass pruned by max_run (0 for the exact recursion)
    hazard: dict
    model: dict
    kind: str = "filtered"
    extra: dict = field(default_factory=dict)

    @property
    def estimated_change_index(self) -> np.ndarray:
        """t - MAP run length: where the most probable current run began (filtered, so it is revised only forward in time as evidence accrues)."""
        return np.arange(len(self.cp_prob)) - self.map_run_length


def _as_obs(x, dim: int) -> np.ndarray:
    a = np.asarray(x, float)
    if dim == 1:
        a = a.reshape(len(a), -1) if a.ndim == 2 else a[:, None]
        if a.shape[1] != 1:
            raise ValueError("a univariate model needs a one-dimensional series")
    elif a.ndim != 2 or a.shape[1] != dim:
        raise ValueError(f"a {dim}-dimensional model needs an array with {dim} columns")
    if not np.isfinite(a).all():
        raise ValueError("the series contains a missing or infinite value")
    return a


class _Recursion:
    """One step at a time of the Adams-MacKay recursion (shared by ``run_bocpd`` and the lockstep hazard mixture)."""

    def __init__(self, model: _Model, hazard, max_run: int | None):
        self.model, self.hazard, self.max_run = model, hazard, max_run
        self.log_r = np.array([0.0])                         # P(r_0 = 0) = 1 before the first observation
        self.lens = np.array([0])                            # the run length each retained entry stands for (differs from its index only after pruning)
        self.dropped = 0.0

    def step(self, xt) -> float:
        """Advance by one observation; returns log p(x_t | x_{1:t-1})."""
        model = self.model
        lj = self.log_r + model.log_pred(xt)
        top = float(lj.max())
        if not np.isfinite(top):
            raise FloatingPointError("an observation has zero (or non-finite) likelihood under every run length")
        lj0 = lj - top                                           # subtract the largest BEFORE adding anything of order one: when the log joint is ~ -1e16 (a huge outlier) adding O(1) terms to it is lost to rounding
        lse0 = float(logsumexp(lj0))
        evid = top + lse0
        h = np.clip(self.hazard.h(self.lens), 0.0, 1.0 - 1e-12)
        log_cp = float(logsumexp(lj0 + np.log(np.maximum(h, LOG_EPS)))) - lse0
        new = np.concatenate(([log_cp], lj0 + np.log1p(-h) - lse0))
        lens = np.concatenate(([0], self.lens + 1))
        model.update(xt)
        if self.max_run is not None and len(new) > self.max_run + 1:
            # prune the least probable run lengths (the new run, index 0, is always kept) and renormalise; the dropped mass is reported
            order = np.argsort(-new[1:], kind="stable")[: self.max_run] + 1
            idx = np.sort(np.concatenate(([0], order)))
            gone = np.ones(len(new), bool)
            gone[idx] = False
            self.dropped += float(np.exp(logsumexp(new[gone])))
            new, lens = new[idx], lens[idx]
            new -= logsumexp(new)
            model.select(idx)
        self.log_r, self.lens = new, lens
        return evid


def run_bocpd(x, model: _Model, hazard, *, max_run: int | None = None, short_runs: tuple = (0, 5, 10), keep: str = "full", bins: tuple = (0, 1, 3, 6, 11, 21, 41, 81, 161, 321)) -> BOCPDOutput:
    """Adams-MacKay recursion with run-length dependent hazard. ``keep``: ``"full"`` (dense T x (T+1) posterior), ``"binned"`` (mass in ``bins``) or ``"none"``.

    ``model`` is consumed (its statistics are advanced); pass ``model.clone()`` to reuse a prior.
    """
    obs = _as_obs(x, model.dim)
    T = len(obs)
    if T < 1:
        raise ValueError("the series is empty")
    if keep not in ("full", "binned", "none"):
        raise ValueError("keep must be 'full', 'binned' or 'none'")
    if max_run is not None and max_run < 2:
        raise ValueError("max_run must be at least 2")
    edges = tuple(int(b) for b in bins)
    cp = np.empty(T)
    erl = np.empty(T)
    maprl = np.empty(T, int)
    short = {int(s): np.empty(T) for s in short_runs}
    logp = np.empty(T)
    full = np.zeros((T, T + 1)) if keep == "full" else None
    binned = np.zeros((T, len(edges))) if keep == "binned" else None
    rec = _Recursion(model, hazard, max_run)
    for t in range(T):
        logp[t] = rec.step(obs[t] if model.vector else obs[t, 0])
        lens, p = rec.lens, np.exp(rec.log_r)
        cp[t] = p[0]
        erl[t], maprl[t] = float(p @ lens), int(lens[np.argmax(p)])
        for s in short:
            short[s][t] = min(float(p[lens <= s].sum()), 1.0)
        if full is not None:
            full[t, lens] = p
        if binned is not None:
            hi = list(edges[1:]) + [np.inf]
            for j, (lo, up) in enumerate(zip(edges, hi)):
                binned[t, j] = p[(lens >= lo) & (lens < up)].sum()
    dropped = rec.dropped
    return BOCPDOutput(cp, erl, maprl, short, logp, float(logp.sum()), full, binned, edges, dropped, hazard.describe(), model.describe())


def bocpd_online(x, kind: str = "student_t", hazard=None, burn_in: int = 30, *, prior_kwargs: dict | None = None, **kw) -> BOCPDOutput:
    """BOCPD on a series with an empirical-Bayes prior from its first ``burn_in`` observations; the recursion runs on the rest, so the prior never uses a date it is applied to.

    The output's arrays start at observation ``burn_in`` (``output.extra['start']``).
    """
    a = np.asarray(x, float)
    if len(a) <= burn_in + 5:
        raise ValueError("the series must be longer than the burn-in sample plus 5 observations")
    model = prior_from_sample(a[:burn_in], kind, **(prior_kwargs or {}))
    out = run_bocpd(a[burn_in:], model, hazard if hazard is not None else ConstantHazard(100.0), **kw)
    out.extra["start"] = int(burn_in)
    out.extra["prior"] = model.describe()
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ hazard estimation
@dataclass
class HazardGridResult:
    """Marginal-likelihood estimate of the hazard over a finite grid (uniform prior over the grid).

    ``log_marginal[g]`` = log p(x_{1:T} | hazard g) (the sum of the BOCPD predictive log densities; hindsight if used to pick one hazard). ``weights_over_time[t, g]`` = P(hazard g | x_{1:t}): filtered, row t uses x_{1:t} only.
    ``posterior_cp_prob`` / ``posterior_expected_run_length`` are the model-averaged filtered summaries sum_g w_t(g) * (.) under that posterior.
    """

    grid: list
    log_marginal: np.ndarray
    weights_final: np.ndarray
    weights_over_time: np.ndarray
    best: dict
    posterior_cp_prob: np.ndarray
    posterior_expected_run_length: np.ndarray
    posterior_short_mass: np.ndarray
    kind: str = "filtered"
    posterior_map_run_length: np.ndarray | None = None     # most probable run length of the grid-averaged filtered run-length posterior
    mixture_log_pred: np.ndarray | None = None             # log sum_g w_{t-1}(g) p_g(x_t | past): the filtered (Bayesian-model-average) predictive density
    mixture_log_marginal: float | None = None
    pruned_mass: float | None = None                       # pruned mass summed over steps, weighted by the final grid weights
    binned: np.ndarray | None = None                       # (T, n_bins) mass of the grid-averaged filtered posterior in the run-length bins
    bin_edges: tuple = ()


def _grid_run(x, model_factory: Callable[[], _Model], hazards: list, grid: list, short: int, max_run: int | None, bins: tuple = (0, 1, 3, 6, 11, 21, 41, 81, 161, 321)) -> HazardGridResult:
    """All hazards advance in lockstep; at every date the run-length posteriors are averaged with the weights P(hazard | x_{1:t}), so *every* output row (change probability, expected and most
    probable run length, short-run mass, binned posterior, predictive density) is filtered: it uses data up to t only. ``best`` (the hazard with the highest whole-sample marginal likelihood) is
    hindsight and is the only quantity that is not."""
    probe = model_factory()
    obs = _as_obs(x, probe.dim)
    T, G = len(obs), len(hazards)
    recs = [_Recursion(probe if g == 0 else model_factory(), hz, max_run) for g, hz in enumerate(hazards)]
    logw = np.full(G, -np.log(G))
    cum = np.zeros(G)
    W = np.empty((T, G))
    cp, erl, sm = np.empty(T), np.empty(T), np.empty(T)
    maprl = np.empty(T, int)
    mix_lp = np.empty(T)
    edges = tuple(int(b) for b in bins)
    hi = list(edges[1:]) + [np.inf]
    binned = np.zeros((T, len(edges)))
    for t in range(T):
        xt = obs[t] if probe.vector else obs[t, 0]
        ev = np.array([r.step(xt) for r in recs])
        tot = float(logsumexp(logw + ev))
        logw = logw + ev - tot
        cum += ev
        mix_lp[t], W[t] = tot, np.exp(logw)
        dist = np.zeros(t + 2)
        for g, r in enumerate(recs):
            dist += np.bincount(r.lens, weights=W[t, g] * np.exp(r.log_r), minlength=t + 2)
        lens = np.arange(len(dist))
        cp[t], erl[t], maprl[t] = dist[0], float(dist @ lens), int(np.argmax(dist))
        sm[t] = min(float(dist[: short + 1].sum()), 1.0)
        for j, (lo, up) in enumerate(zip(edges, hi)):
            binned[t, j] = dist[(lens >= lo) & (lens < up)].sum()
    j = int(np.argmax(cum))
    best = {"index": j, "hazard": grid[j], "log_marginal": float(cum[j]), "note": "hindsight: the whole-sample optimum"}
    return HazardGridResult(grid, cum.copy(), W[-1].copy(), W, best, cp, erl, sm, "filtered", maprl, mix_lp, float(mix_lp.sum()), float(sum(r.dropped * W[-1, g] for g, r in enumerate(recs))), binned, edges)


def learn_constant_hazard(x, model_factory: Callable[[], _Model], lambdas=(10, 20, 40, 80, 160, 320, 640), *, short: int = 5, max_run: int | None = None) -> HazardGridResult:
    """The constant hazard 1/lambda chosen by marginal likelihood over a grid of mean run lengths. ``model_factory()`` returns a fresh model with its prior."""
    lam = [float(v) for v in lambdas]
    if len(lam) < 2 or any(v < 1 for v in lam):
        raise ValueError("the grid needs at least two mean run lengths, each at least 1")
    return _grid_run(x, model_factory, [ConstantHazard(v) for v in lam], [{"family": "constant", "mean_run_length": v} for v in lam], short, max_run)


def learn_weibull_hazard(x, model_factory: Callable[[], _Model], shapes=(0.7, 1.0, 1.5, 2.5), scales=(20, 50, 120, 300), *, short: int = 5, max_run: int | None = None) -> HazardGridResult:
    """A discrete-Weibull (run-length dependent) hazard chosen by marginal likelihood over a (shape, scale) grid; shape = 1 is the constant hazard."""
    pairs = [(float(k), float(s)) for k in shapes for s in scales]
    if len(pairs) < 2:
        raise ValueError("the grid needs at least two (shape, scale) pairs")
    return _grid_run(x, model_factory, [WeibullHazard(k, s) for k, s in pairs], [{"family": "weibull", "shape": k, "scale": s} for k, s in pairs], short, max_run)


# ------------------------------------------------------------------------------------------------------------------------------------ alarms
def alarm_times(statistic, threshold: float, min_gap: int = 5) -> list[int]:
    """Indices where the statistic first rises above the threshold, with at least ``min_gap`` quiet steps between alarms (so one change gives one alarm)."""
    s = np.asarray(statistic, float)
    out: list[int] = []
    last = -10 ** 9
    for t in np.flatnonzero(s >= threshold):
        if t - last > min_gap:
            out.append(int(t))
        last = int(t)
    return out
