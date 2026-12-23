"""Distributional ensembles (S10.0.13) and aleatoric / epistemic uncertainty (S10.0.14).

Combining predictive distributions
----------------------------------
``linear_pool``   ``F = sum_k w_k F_k`` (the mixture of the forecasts). Exact closed forms when every member is a normal or a normal mixture (the pool is a ``MixtureNormal``); otherwise a sample from
                  the mixture (``Samples``, approximate, flagged).
``quantile_average``   ``Q(tau) = sum_k w_k Q_k(tau)`` (Vincentization, Ratcliff 1979; Lichtendahl, Grushka-Cockayne and Winkler 2013): a ``QuantileSet`` on a fine grid of levels.
``BetaLinearPool``     ``F = B_{a, b}(sum_k w_k F_k)`` with the beta CDF fitted by maximum likelihood on earlier forecasts (Ranjan and Gneiting 2010; Gneiting and Ranjan 2013): the usual repair of the linear pool.

The known pathology, demonstrated in ``pooling_experiment`` and the tests: the linear pool of individually calibrated forecasts is NOT calibrated and, unless the members are identical, is over-dispersed
(too wide: a hump-shaped PIT; Hora 2004; Ranjan and Gneiting 2010 prove a linear pool of calibrated forecasts that differ is uncalibrated). In the simulated world of ``pooling_experiment``
(members that each see half the information) the quantile average is over-dispersed too, a little less (PIT variance 0.069 against 0.061 for a calibrated 0.083, coverage of the 90% interval 94.6% against 96.3%
at n = 8000, seed 1); the beta-transformed pool restores calibration. Which one scores better depends on how the members are wrong; the experiment reports both
with numbers and no side is assumed to win. ``optimise_weights`` picks the simplex weights that minimise a training CRPS (or log score) of the combination; weights are fitted on EARLIER forecasts.

Aleatoric and epistemic uncertainty
-----------------------------------
For an ensemble of ``M`` members with predictive means ``m_k(x)`` and variances ``v_k(x)`` the law of total variance gives ``Var(y | x) = mean_k v_k(x) [aleatoric: the noise each member believes in] +
Var_k m_k(x) [epistemic: the disagreement of the members about the mean]`` (Kendall and Gal 2017; Lakshminarayanan, Pritzel and Blundell 2017 for deep ensembles). ``decompose_uncertainty`` computes it; the
estimate is exact for the law of total variance and an approximation to the Bayesian posterior spread: a bootstrap ensemble of trees extrapolates FLAT and so shows little epistemic uncertainty outside the data
(measured in ``scripts/run_distributional_studies.py``), neural members do. ``bootstrap_ensemble`` refits a model on resampled rows (an i.i.d. row bootstrap is valid only for exchangeable rows; ``block`` resamples
blocks for dependent data). The conjugate model in ``density.BayesianLinear`` gives the analytic decomposition the ensemble estimates are checked against.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
from scipy import optimize, stats

from . import scoring as sc
from .predictive import MixtureNormal, Normal, Predictive, QuantileSet, Samples

GRID = np.linspace(0.005, 0.995, 199)


def _weights(w, k: int) -> np.ndarray:
    if w is None:
        return np.full(k, 1.0 / k)
    w = sc.as_vector(w, "weights")
    if len(w) != k or np.any(w < 0) or not np.isclose(w.sum(), 1.0, atol=1e-8):
        raise ValueError("weights must be non-negative, one per member, summing to one")
    return w


def _members(preds) -> list:
    if not isinstance(preds, (list, tuple)) or len(preds) < 2 or not all(isinstance(p, Predictive) for p in preds):
        raise ValueError("preds must be a list of at least two Predictive objects")
    m = len(preds[0])
    if any(len(p) != m for p in preds):
        raise ValueError("every member must forecast the same rows")
    return list(preds)


def linear_pool(preds, weights=None, n_draws: int = 2000, seed: int = 0) -> Predictive:
    preds = _members(preds)
    w = _weights(weights, len(preds))
    if all(isinstance(p, (Normal, MixtureNormal)) for p in preds):
        comps_w, comps_m, comps_s = [], [], []
        for wk, p in zip(w, preds):
            if isinstance(p, Normal):
                comps_w.append(wk * np.ones((len(p), 1)))
                comps_m.append(p.mu[:, None])
                comps_s.append(p.sigma[:, None])
            else:
                comps_w.append(wk * p.w)
                comps_m.append(p.mu)
                comps_s.append(p.s)
        return MixtureNormal(np.hstack(comps_w), np.hstack(comps_m), np.hstack(comps_s))
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_draws, w)
    parts = [p.sample(int(c), seed=seed + 1 + i) for i, (p, c) in enumerate(zip(preds, counts)) if c > 0]
    return Samples(np.hstack(parts))


def quantile_average(preds, weights=None, levels=GRID) -> QuantileSet:
    preds = _members(preds)
    w = _weights(weights, len(preds))
    lv = sc.as_vector(levels, "levels", min_len=2)
    return QuantileSet(lv, sum(wk * p.quantile(lv) for wk, p in zip(w, preds)))


class _PooledCDF(Predictive):
    """The CDF, density and quantile of a linear pool of arbitrary members that have a ``cdf`` (and ``logpdf`` where available): used by the beta-transformed pool."""

    family = "pool"

    def __init__(self, preds, w):
        self.preds, self.w = preds, w

    def __len__(self):
        return len(self.preds[0])

    def cdf(self, y):
        return np.clip(sum(wk * p.cdf(y) for wk, p in zip(self.w, self.preds)), 0.0, 1.0)

    def logpdf(self, y):
        from scipy.special import logsumexp

        return logsumexp(np.vstack([np.log(max(wk, 1e-300)) + p.logpdf(y) for wk, p in zip(self.w, self.preds)]), axis=0)

    def quantile(self, levels):
        lv = np.atleast_1d(np.asarray(levels, dtype=float))
        lo = np.min([p.quantile([1e-7])[:, 0] for p in self.preds], axis=0)
        hi = np.max([p.quantile([1 - 1e-7])[:, 0] for p in self.preds], axis=0)
        out = np.empty((len(self), len(lv)))
        for k, t in enumerate(lv):
            a, b = lo.copy(), hi.copy()
            for _ in range(70):
                mid = 0.5 * (a + b)
                below = self.cdf(mid) < t
                a, b = np.where(below, mid, a), np.where(below, b, mid)
            out[:, k] = 0.5 * (a + b)
        return out


class _BLP(Predictive):
    family = "beta_linear_pool"

    def __init__(self, pool: _PooledCDF, a: float, b: float):
        self.pool, self.a, self.b = pool, a, b

    def __len__(self):
        return len(self.pool)

    def cdf(self, y):
        return stats.beta.cdf(np.clip(self.pool.cdf(y), 1e-12, 1 - 1e-12), self.a, self.b)

    def logpdf(self, y):
        u = np.clip(self.pool.cdf(y), 1e-12, 1 - 1e-12)
        return stats.beta.logpdf(u, self.a, self.b) + self.pool.logpdf(y)

    def quantile(self, levels):
        lv = np.atleast_1d(np.asarray(levels, dtype=float))
        return self.pool.quantile(stats.beta.ppf(lv, self.a, self.b))

    def crps(self, y):
        """Approximate: the quantile-grid form on 199 levels (``scoring.crps_quantiles``); tails beyond 0.5% / 99.5% are not scored."""
        return sc.crps_quantiles(GRID, self.quantile(GRID), y)

    def mean(self):
        return (self.quantile(GRID) * np.diff(np.r_[0.0, (GRID[1:] + GRID[:-1]) / 2.0, 1.0])).sum(axis=1)

    def std(self):
        q = self.quantile(GRID)
        w = np.diff(np.r_[0.0, (GRID[1:] + GRID[:-1]) / 2.0, 1.0])
        m = (q * w).sum(axis=1)
        return np.sqrt((((q - m[:, None]) ** 2) * w).sum(axis=1))

    def sample(self, n, seed=0):
        u = np.random.default_rng(seed).beta(self.a, self.b, (len(self), n))
        return np.column_stack([self._q_col(u[:, j]) for j in range(n)])

    def _q_col(self, u):
        out = np.empty(len(self))
        lo = np.min([p.quantile([1e-7])[:, 0] for p in self.pool.preds], axis=0)
        hi = np.max([p.quantile([1 - 1e-7])[:, 0] for p in self.pool.preds], axis=0)
        a, b = lo.copy(), hi.copy()
        for _ in range(60):
            mid = 0.5 * (a + b)
            below = self.pool.cdf(mid) < u
            a, b = np.where(below, mid, a), np.where(below, b, mid)
        out[:] = 0.5 * (a + b)
        return out


class BetaLinearPool:
    """Maximum-likelihood ``(a, b)`` of the beta transform of the equally (or given-) weighted linear pool, fitted on EARLIER forecasts with ``predict`` applied to later ones. ``a = b = 1`` is the plain pool; ``a, b > 1`` sharpens an over-dispersed pool."""

    def __init__(self, weights=None):
        self.weights = weights

    def fit(self, preds, y):
        preds = _members(preds)
        y = sc.as_vector(y, "y", min_len=100)
        if len(y) != len(preds[0]):
            raise ValueError("one outcome per forecast row")
        self.w_ = _weights(self.weights, len(preds))
        pool = _PooledCDF(preds, self.w_)
        u = np.clip(pool.cdf(y), 1e-12, 1 - 1e-12)
        res = optimize.minimize(lambda t: -stats.beta.logpdf(u, math.exp(t[0]), math.exp(t[1])).sum(), np.zeros(2), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000})
        self.a_, self.b_ = float(math.exp(res.x[0])), float(math.exp(res.x[1]))
        return self

    def predict(self, preds) -> Predictive:
        return _BLP(_PooledCDF(_members(preds), self.w_), self.a_, self.b_)


def optimise_weights(preds, y, objective: str = "crps", method: str = "linear") -> dict:
    """Simplex weights minimising the mean CRPS (``objective='crps'``) or log score (``'log'``, linear pool only) of the linear pool (``method='linear'``) or the quantile average (``'quantile'``) on ``(preds, y)``.
    Fit on earlier forecasts and evaluate on later ones: these weights are in-sample here."""
    preds = _members(preds)
    y = sc.as_vector(y, "y", min_len=30)
    if objective not in ("crps", "log") or method not in ("linear", "quantile") or (objective == "log" and method == "quantile"):
        raise ValueError("objective crps or log (log needs the linear pool); method linear or quantile")
    k = len(preds)

    def loss(w):
        w = np.maximum(w, 0.0)
        w = w / w.sum()
        if method == "linear":
            pool = linear_pool(preds, w)
            return float(pool.crps(y).mean() if objective == "crps" else (-pool.logpdf(y)).mean())
        return float(quantile_average(preds, w).crps(y).mean())

    best = None
    for start in [np.full(k, 1.0 / k)] + [np.eye(k)[i] * 0.6 + 0.4 / k for i in range(k)]:
        r = optimize.minimize(loss, start, method="SLSQP", bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}], options={"ftol": 1e-10, "maxiter": 200})
        if best is None or r.fun < best.fun:
            best = r
    w = np.maximum(best.x, 0.0)
    w /= w.sum()
    return {"weights": w.tolist(), "loss": float(best.fun), "equal_weight_loss": loss(np.full(k, 1.0 / k)), "objective": objective, "method": method}


def pooling_experiment(n: int = 6000, seed: int = 0) -> dict:
    """SIMULATED, known truth (Gneiting and Ranjan 2013 style). ``Z1, Z2 ~ N(0, 1)`` independent, ``y = Z1 + Z2 + e``, ``e ~ N(0, 1)``. Forecaster 1 sees only ``Z1`` and says ``N(Z1, 2)``, forecaster 2 only
    ``Z2`` and says ``N(Z2, 2)`` (each is exactly calibrated); the ideal forecaster ``N(Z1 + Z2, 1)`` uses both. Reports for the members, the equal-weight linear pool, the equal-weight quantile average, the
    beta-transformed pool (fitted on the first half) and the ideal: mean CRPS and log score and the PIT variance / KS p-value on the second half."""
    rng = np.random.default_rng(seed)
    z1, z2, e = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    y = z1 + z2 + e
    s2 = math.sqrt(2.0)
    f1, f2, ideal = Normal(z1, np.full(n, s2)), Normal(z2, np.full(n, s2)), Normal(z1 + z2, np.ones(n))
    h = n // 2
    idx = lambda a, b: np.arange(a, b)
    lp = linear_pool([f1, f2])
    qa = quantile_average([f1, f2])
    blp = BetaLinearPool().fit([f1.subset(idx(0, h)), f2.subset(idx(0, h))], y[:h]).predict([f1.subset(idx(h, n)), f2.subset(idx(h, n))])
    test = idx(h, n)
    yt = y[h:]
    rows = {}
    for name, p in (("member_1", f1.subset(test)), ("member_2", f2.subset(test)), ("linear_pool", lp.subset(test)), ("quantile_average", qa.subset(test)), ("beta_linear_pool", blp), ("ideal", ideal.subset(test))):
        pit = p.pit(yt)
        row = {"crps": float(p.crps(yt).mean()), "pit_variance": float(np.var(pit, ddof=1)), "pit_ks_p": float(stats.kstest(pit, "uniform").pvalue), "pit_ks_stat": float(stats.kstest(pit, "uniform").statistic), "coverage_90": float(np.mean((yt >= p.interval(0.9)[0]) & (yt <= p.interval(0.9)[1])))}
        try:
            row["log_score"] = float((-p.logpdf(yt)).mean())
        except NotImplementedError:
            row["log_score"] = None
        rows[name] = row
    return {"world": "SIMULATED: y = Z1 + Z2 + e; member k sees only Z_k and is calibrated; the ideal forecaster sees both", "n": n, "seed": seed, "uniform_pit_variance": 1.0 / 12.0, "forecasters": rows,
            "blp": {"a": blp.a, "b": blp.b}}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ uncertainty decomposition
def decompose_uncertainty(members) -> dict:
    """Law of total variance over ``M`` ensemble members (``Predictive`` objects, or ``(mean, variance)`` arrays), EXACT for the equally weighted LINEAR POOL of the members:
    ``Var(pool) = mean_k var_k + (1/M) sum_k (m_k - mean m)^2``, returned as ``total = aleatoric + epistemic`` with ``aleatoric = mean_k var_k`` and ``epistemic`` the POPULATION variance of the member means
    (``ddof = 0``). ``epistemic_unbiased`` is the same with ``ddof = 1`` (larger by ``M / (M - 1)``): the right estimator when the members are ``M`` random draws of a predictor whose variance is wanted
    (bootstrap or Bayesian comparisons); then ``total_unbiased = aleatoric + epistemic_unbiased`` is NOT the variance of the pool. ``epistemic_share = epistemic / total``."""
    if not isinstance(members, (list, tuple)) or len(members) < 2:
        raise ValueError("an ensemble needs at least two members")
    means = np.array([m.mean() if isinstance(m, Predictive) else np.asarray(m[0], dtype=float) for m in members])
    var = np.array([m.std() ** 2 if isinstance(m, Predictive) else np.asarray(m[1], dtype=float) for m in members])
    if means.shape != var.shape or not (np.isfinite(means).all() and np.isfinite(var).all()) or np.any(var < 0):
        raise ValueError("members must give finite means and non-negative variances for the same rows")
    ale, epi, epi_u = var.mean(axis=0), means.var(axis=0, ddof=0), means.var(axis=0, ddof=1)
    total = ale + epi
    return {"aleatoric": ale, "epistemic": epi, "epistemic_unbiased": epi_u, "total": total, "total_unbiased": ale + epi_u, "epistemic_share": epi / np.maximum(total, 1e-300), "mean": means.mean(axis=0),
            "n_members": len(members)}


def bootstrap_ensemble(factory, X, y, X_pred, n_members: int = 8, seed: int = 0, block: int = 1) -> list:
    """Fit ``factory()`` (an object with ``fit(X, y)`` and ``predict(X)``) on ``n_members`` bootstrap resamples (blocks of length ``block`` for dependent rows) and return the members' forecasts at ``X_pred``."""
    X, y = np.asarray(X, dtype=float), sc.as_vector(y, "y", min_len=50)
    if X.ndim == 1:
        X = X[:, None]
    if len(X) != len(y) or not (isinstance(n_members, int) and 2 <= n_members <= 30) or not (isinstance(block, int) and 1 <= block <= len(y) // 5):
        raise ValueError("X and y must have the same length; n_members 2..30; block a whole number up to a fifth of the rows")
    rng = np.random.default_rng(seed)
    n = len(y)
    out = []
    for _ in range(n_members):
        if block == 1:
            idx = rng.integers(0, n, n)
        else:
            starts = rng.integers(0, n - block + 1, int(math.ceil(n / block)))
            idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out.append(factory().fit(X[idx], y[idx]).predict(X_pred))
    return out


@checked_counts(positive=('n_draws',), whole=('n_draws',))
def mc_dropout_decompose(model, X, n_draws: int = 30, seed: int = 0) -> dict:
    """Aleatoric / epistemic split of a ``ProbabilisticNN`` trained with dropout: the mean of the passes' variances and the variance of their means (an approximation to a Bayesian posterior: Gal and Ghahramani 2016)."""
    mc = model.predict_mc(X, n_draws, seed)
    var = mc["scale"] ** 2 * (model.nu_ / (model.nu_ - 2.0) if model.family == "student_t" else 1.0)
    return decompose_uncertainty([(mc["mu"][i], var[i]) for i in range(n_draws)])
