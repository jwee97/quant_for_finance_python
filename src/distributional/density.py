"""Conditional density estimation (S10.0.09), distributional boosting (S10.0.03) and Bayesian predictive distributions (S10.0.06).

Conditional kernel density (``ConditionalKDE``)
-----------------------------------------------
``f(y | x) = sum_i w_i(x) N(y; y_i, b^2)`` with Nadaraya-Watson weights ``w_i(x) proportional to exp(-||z - z_i||^2 / (2 h^2))`` over the ``k`` nearest training rows (``z`` the standardised features).
It returns a ``MixtureNormal`` with ``k`` components, so every score has a closed form. ``h`` and ``b`` are chosen by the log score on a chronological validation block that is the LAST part of the training
sample (never the data being forecast); the grid and the choice are returned. The estimator is consistent for a smooth conditional density but suffers the curse of dimensionality: with more than a
handful of informative features the neighbours are not near, which the effective number of neighbours (``ess``) in the diagnostics reveals.

Distributional boosting (``DistributionalBoosting``)
----------------------------------------------------
An own implementation of natural-gradient boosting of a location-scale family (the idea of NGBoost, Duan et al. 2020, and of GAMLSS boosting, Mayr et al. 2012; NGBoost itself is not installed here).
The parameters are ``(mu, s = log sigma)``; at each round a shallow regression tree is fitted to the NEGATIVE NATURAL GRADIENT of the negative log likelihood for each parameter and added with a learning rate.
For the normal: ``-ng_mu = y - mu``, ``-ng_s = ((y - mu)^2 / sigma^2 - 1) / 2``. For the Student t with ``nu`` fixed (``u = (y - mu) / sigma``): ``-ng_mu = (nu + 3) sigma u / (nu + u^2)``,
``-ng_s = ((nu + 1) u^2 / (nu + u^2) - 1)(nu + 3) / (2 nu)``. The analytic gradients are checked against finite differences in the tests. The last ``validation_fraction`` of the rows (rows are assumed in
time order) monitors the validation likelihood; the iteration with the lowest validation likelihood is kept (early stopping, no refit on the validation block).

Bayesian linear model (``BayesianLinear``)
-------------------------------------------
Conjugate normal-inverse-gamma regression: ``y | beta, sigma2 ~ N(X beta, sigma2 I)``, ``beta | sigma2 ~ N(0, sigma2 V0)``, ``sigma2 ~ IG(a0, b0)``. The posterior is ``N(m_n, sigma2 V_n)`` x ``IG(a_n, b_n)`` with
``V_n^{-1} = V0^{-1} + X'X``, ``m_n = V_n X'y``, ``a_n = a0 + n/2``, ``b_n = b0 + (y'y - m_n' V_n^{-1} m_n) / 2``, and the posterior predictive of a new row is the Student t with ``2 a_n`` degrees of freedom, location
``x' m_n`` and scale^2 ``(b_n / a_n)(1 + x' V_n x)`` (Gelman et al., Bayesian Data Analysis, chapter 14). ``decompose`` splits the predictive variance into the aleatoric part ``E[sigma2]`` and the epistemic
part ``E[sigma2] x' V_n x`` (parameter uncertainty), which the tests compare with the ensemble estimates. ``posterior_predictive_check`` simulates replicated data from the posterior predictive and reports
Bayesian p-values of test statistics aimed at the usual failures (variance, tails, serial correlation, volatility clustering, heteroskedasticity in a feature). ``simulation_based_calibration`` (Talts et
al. 2018) draws parameters from the prior, simulates data, fits and checks that the rank of the true parameter among posterior draws is uniform: a test of the implementation, run in the tests.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
from scipy import stats

from . import scoring as sc
from .predictive import MixtureNormal, Normal, StudentT

MAX_TRAIN = 20000


def _xy(X, y, min_rows: int = 30):
    X = np.asarray(X)
    if X.dtype == bool or X.dtype.kind not in "iuf":
        raise ValueError("X must be numbers")
    X = X.astype(float)
    if X.ndim == 1:
        X = X[:, None]
    y = sc.as_vector(y, "y", min_len=min_rows)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("X must be a finite (n, p) array with one row per outcome")
    if len(y) > MAX_TRAIN:
        raise ValueError(f"at most {MAX_TRAIN} training rows")
    return X, y


def _X(X, p: int) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] != p or not np.isfinite(X).all():
        raise ValueError(f"X must be a finite array with {p} columns")
    return X


class _Std:
    def fit(self, X):
        self.m, sd = X.mean(axis=0), X.std(axis=0)
        self.s = np.where(sd > 1e-12, sd, 1.0)
        return self

    def __call__(self, X):
        return (X - self.m) / self.s


# --------------------------------------------------------------------------------------------------------------------------------------------------------- conditional KDE
class ConditionalKDE:
    name = "conditional_kde"

    def __init__(self, k: int = 60, bandwidth_x: float | None = None, bandwidth_y: float | None = None, validation_fraction: float = 0.25):
        if not (isinstance(k, int) and 5 <= k <= 200):
            raise ValueError("k must be a whole number from 5 to 200")
        for name, v in (("bandwidth_x", bandwidth_x), ("bandwidth_y", bandwidth_y)):
            if v is not None and not (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 and math.isfinite(v)):
                raise ValueError(f"{name} must be positive")
        if not 0.1 <= validation_fraction <= 0.5:
            raise ValueError("validation_fraction must be between 0.1 and 0.5")
        self.k, self.hx, self.by, self.vf = k, bandwidth_x, bandwidth_y, float(validation_fraction)

    def _weights(self, Zq, Zt, h, k):
        d2 = ((Zq[:, None, :] - Zt[None, :, :]) ** 2).sum(axis=2) if len(Zq) * len(Zt) * Zq.shape[1] < 4e7 else None
        if d2 is None:                                                                                    # chunk
            parts = []
            for a in range(0, len(Zq), 200):
                parts.append(self._weights(Zq[a:a + 200], Zt, h, k))
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        idx = np.argpartition(d2, kth=min(k, d2.shape[1] - 1), axis=1)[:, :k]
        dd = np.take_along_axis(d2, idx, axis=1)
        logw = -dd / (2.0 * h * h)
        logw -= logw.max(axis=1, keepdims=True)
        w = np.exp(logw)
        return idx, w / w.sum(axis=1, keepdims=True)

    def _predict_with(self, Zq, Zt, yt, h, b, k) -> MixtureNormal:
        idx, w = self._weights(Zq, Zt, h, min(k, len(Zt)))
        return MixtureNormal(w, yt[idx], np.full(w.shape, b))

    def fit(self, X, y):
        X, y = _xy(X, y, 60)
        self.std_ = _Std().fit(X)
        Z = self.std_(X)
        cut = int(len(y) * (1.0 - self.vf))
        self.selection_ = None
        if self.hx is None or self.by is None:
            hs = [self.hx] if self.hx else [0.25, 0.5, 0.8, 1.2, 2.0]
            bs = [self.by] if self.by else [f * float(y[:cut].std()) for f in (0.1, 0.2, 0.35, 0.5, 0.8)]
            best, rows = None, []
            for h in hs:
                for b in bs:
                    ls = float(-self._predict_with(Z[cut:], Z[:cut], y[:cut], h, b, self.k).logpdf(y[cut:]).mean())
                    rows.append({"bandwidth_x": float(h), "bandwidth_y": float(b), "validation_log_score": ls})
                    if best is None or ls < best[0]:
                        best = (ls, h, b)
            self.h_, self.b_ = float(best[1]), float(best[2])
            self.selection_ = {"grid": rows, "chosen": {"bandwidth_x": self.h_, "bandwidth_y": self.b_}, "validation_rows": int(len(y) - cut)}
        else:
            self.h_, self.b_ = float(self.hx), float(self.by)
        self.Z_, self.y_ = Z, y
        self.n_train_, self.p_ = len(y), X.shape[1]
        return self

    def predict(self, X) -> MixtureNormal:
        Zq = self.std_(_X(X, self.p_))
        return self._predict_with(Zq, self.Z_, self.y_, self.h_, self.b_, self.k)

    def diagnostics(self, X=None) -> dict:
        out = {"bandwidth_x": self.h_, "bandwidth_y": self.b_, "k": self.k, "n_train": self.n_train_, "selection": self.selection_}
        if X is not None:
            _, w = self._weights(self.std_(_X(X, self.p_)), self.Z_, self.h_, min(self.k, self.n_train_))
            out["effective_neighbours_mean"] = float((1.0 / (w ** 2).sum(axis=1)).mean())
        return out


# --------------------------------------------------------------------------------------------------------------------------------------------------------- distributional boosting
def nll_and_grad(family: str, y, mu, s, nu: float = 5.0):
    """Negative log likelihood per row and its gradient with respect to ``(mu, s = log sigma)`` for the normal and the (fixed-``nu``) Student t. Used by the booster and by the finite-difference tests."""
    y, mu, s = np.asarray(y, dtype=float), np.asarray(mu, dtype=float), np.asarray(s, dtype=float)
    sig = np.exp(s)
    u = (y - mu) / sig
    if family == "normal":
        nll = 0.5 * math.log(2 * math.pi) + s + 0.5 * u * u
        return nll, -u / sig, 1.0 - u * u
    if family == "student_t":
        nll = -(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)) + s + 0.5 * (nu + 1) * np.log1p(u * u / nu)
        return nll, -(nu + 1) * u / (sig * (nu + u * u)), 1.0 - (nu + 1) * u * u / (nu + u * u)
    raise ValueError("family must be normal or student_t")


def negative_natural_gradient(family: str, y, mu, s, nu: float = 5.0):
    """``(-ng_mu, -ng_s)``: the targets the trees are fitted to (see the module docstring)."""
    sig = np.exp(s)
    u = (y - mu) / sig
    if family == "normal":
        return y - mu, 0.5 * (u * u - 1.0)
    return (nu + 3.0) * sig * u / (nu + u * u), ((nu + 1.0) * u * u / (nu + u * u) - 1.0) * (nu + 3.0) / (2.0 * nu)


class DistributionalBoosting:
    name = "distributional_boosting"

    def __init__(self, family: str = "normal", n_estimators: int = 200, learning_rate: float = 0.05, max_depth: int = 3, min_samples_leaf: int = 30, nu: float = 5.0,
                 validation_fraction: float = 0.2, seed: int = 0, subsample: float = 1.0):
        if family not in ("normal", "student_t"):
            raise ValueError("family must be normal or student_t")
        if not (isinstance(n_estimators, int) and 5 <= n_estimators <= 1000) or not 0.0 < learning_rate <= 1.0 or not (isinstance(max_depth, int) and 1 <= max_depth <= 8) \
                or not (isinstance(min_samples_leaf, int) and min_samples_leaf >= 5) or not 0.05 <= validation_fraction <= 0.5 or not 0.2 <= subsample <= 1.0:
            raise ValueError("n_estimators 5..1000, learning_rate (0, 1], max_depth 1..8, min_samples_leaf >= 5, validation_fraction 0.05..0.5, subsample 0.2..1")
        if family == "student_t" and not (isinstance(nu, (int, float)) and nu > 2.0):
            raise ValueError("nu must exceed 2")
        self.family, self.T, self.lr, self.depth, self.leaf, self.nu, self.vf, self.seed, self.sub = family, n_estimators, float(learning_rate), max_depth, min_samples_leaf, float(nu), validation_fraction, seed, subsample

    def _score(self, X, F_mu, F_s):
        return F_mu, F_s

    def fit(self, X, y):
        from sklearn.tree import DecisionTreeRegressor

        X, y = _xy(X, y, 60)
        n = len(y)
        cut = int(n * (1.0 - self.vf))
        Xt, yt, Xv, yv = X[:cut], y[:cut], X[cut:], y[cut:]
        rng = np.random.default_rng(self.seed)
        self.mu0_, self.s0_ = float(yt.mean()), float(math.log(yt.std() + 1e-12))
        mu_t, s_t = np.full(cut, self.mu0_), np.full(cut, self.s0_)
        mu_v, s_v = np.full(len(yv), self.mu0_), np.full(len(yv), self.s0_)
        self.trees_: list = []
        self.train_nll_, self.val_nll_ = [], []
        for t in range(self.T):
            gm, gs = negative_natural_gradient(self.family, yt, mu_t, s_t, self.nu)
            rows = np.arange(cut) if self.sub >= 1.0 else rng.choice(cut, int(self.sub * cut), replace=False)
            tm = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=self.leaf, random_state=self.seed + t).fit(Xt[rows], gm[rows])
            ts = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=self.leaf, random_state=self.seed + 10007 + t).fit(Xt[rows], gs[rows])
            mu_t, s_t = mu_t + self.lr * tm.predict(Xt), s_t + self.lr * ts.predict(Xt)
            mu_v, s_v = mu_v + self.lr * tm.predict(Xv), s_v + self.lr * ts.predict(Xv)
            self.trees_.append((tm, ts))
            self.train_nll_.append(float(nll_and_grad(self.family, yt, mu_t, s_t, self.nu)[0].mean()))
            self.val_nll_.append(float(nll_and_grad(self.family, yv, mu_v, s_v, self.nu)[0].mean()))
        self.best_iteration_ = int(np.argmin(self.val_nll_)) + 1
        self.trees_ = self.trees_[:self.best_iteration_]
        self.p_, self.n_train_ = X.shape[1], n
        return self

    def _params(self, X):
        X = _X(X, self.p_)
        mu, s = np.full(len(X), self.mu0_), np.full(len(X), self.s0_)
        for tm, ts in self.trees_:
            mu, s = mu + self.lr * tm.predict(X), s + self.lr * ts.predict(X)
        return mu, s

    def predict(self, X):
        mu, s = self._params(X)
        sig = np.exp(s)
        if self.family == "normal":
            return Normal(mu, sig)
        return StudentT(mu, sig, self.nu)

    def diagnostics(self) -> dict:
        return {"family": self.family, "nu": self.nu if self.family == "student_t" else None, "best_iteration": self.best_iteration_, "n_estimators_max": self.T, "learning_rate": self.lr,
                "train_nll": self.train_nll_, "validation_nll": self.val_nll_, "n_train": self.n_train_,
                "implementation": "own natural-gradient boosting of (mu, log sigma) with regression trees; NGBoost is not installed and was not used"}


# --------------------------------------------------------------------------------------------------------------------------------------------------------- Bayesian linear regression
class BayesianLinear:
    name = "bayesian_linear"

    def __init__(self, a0: float = 2.0, b0: float = 1.0, prior_scale: float = 3.0, intercept_scale: float = 10.0, standardise: bool = True):
        if not (a0 > 0 and b0 > 0 and prior_scale > 0 and intercept_scale > 0):
            raise ValueError("a0, b0 and the prior scales must be positive")
        self.a0, self.b0, self.tau, self.tau0, self.standardise = float(a0), float(b0), float(prior_scale), float(intercept_scale), standardise

    def _design(self, X):
        Z = self.std_(X) if self.standardise else X
        return np.column_stack([np.ones(len(Z)), Z])

    def _prior_precision(self, p):
        return np.diag(np.r_[1.0 / self.tau0 ** 2, np.full(p, 1.0 / self.tau ** 2)])

    def fit(self, X, y):
        X, y = _xy(X, y, 10)
        self.std_ = _Std().fit(X)
        D = self._design(X)
        p = X.shape[1]
        L = self._prior_precision(p) + D.T @ D
        self.Vn_ = np.linalg.inv(L)
        self.mn_ = self.Vn_ @ (D.T @ y)
        self.an_ = self.a0 + len(y) / 2.0
        self.bn_ = self.b0 + 0.5 * float(y @ y - self.mn_ @ L @ self.mn_)
        if self.bn_ <= 0:
            raise ValueError("the posterior scale is not positive: the data are degenerate")
        self.p_, self.n_train_ = p, len(y)
        return self

    def predict(self, X) -> StudentT:
        D = self._design(_X(X, self.p_))
        loc = D @ self.mn_
        leverage = np.einsum("ij,jk,ik->i", D, self.Vn_, D)
        return StudentT(loc, np.sqrt(self.bn_ / self.an_ * (1.0 + leverage)), 2.0 * self.an_) if 2 * self.an_ > 2.0 else Normal(loc, np.sqrt(self.bn_ / self.an_))

    def decompose(self, X) -> dict:
        """Aleatoric ``E[sigma2]`` and epistemic ``E[sigma2] x' V_n x`` variance of the predictive (``E[sigma2] = b_n / (a_n - 1)``, finite for ``a_n > 1``)."""
        D = self._design(_X(X, self.p_))
        es2 = self.bn_ / (self.an_ - 1.0)
        leverage = np.einsum("ij,jk,ik->i", D, self.Vn_, D)
        return {"aleatoric": np.full(len(D), es2), "epistemic": es2 * leverage}

    def posterior_samples(self, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """``n`` draws ``(beta, sigma2)``: sigma2 ~ IG(a_n, b_n), beta | sigma2 ~ N(m_n, sigma2 V_n)."""
        rng = np.random.default_rng(seed)
        s2 = self.bn_ / rng.gamma(self.an_, 1.0, n)
        L = np.linalg.cholesky(self.Vn_)
        beta = self.mn_[None, :] + np.sqrt(s2)[:, None] * (rng.standard_normal((n, len(self.mn_))) @ L.T)
        return beta, s2

    @checked_counts(positive=('n_rep',), whole=('n_rep',))
    def posterior_predictive_check(self, X, y, n_rep: int = 500, seed: int = 0) -> dict:
        """Bayesian p-values ``P(T(y_rep) >= T(y))`` of five statistics, replicating the data at the training features from posterior draws. A p-value below 0.025 or above 0.975 flags a misfit of that kind."""
        X, y = _xy(X, y, 10)
        D = self._design(X)
        beta, s2 = self.posterior_samples(n_rep, seed)
        rng = np.random.default_rng(seed + 1)
        rep = D @ beta.T + np.sqrt(s2)[None, :] * rng.standard_normal((len(y), n_rep))            # (n, n_rep)
        mean_fit = D @ self.mn_
        z = X[:, 0] if X.shape[1] else np.zeros(len(y))

        def stats_of(v):
            r = v - mean_fit[:, None] if v.ndim == 2 else v - mean_fit
            ax = 0
            out = {"variance": r.var(axis=ax), "max_abs": np.abs(r).max(axis=ax), "kurtosis": (r ** 4).mean(axis=ax) / (r ** 2).mean(axis=ax) ** 2}
            rc = r - r.mean(axis=ax)
            out["lag1_autocorrelation"] = (rc[1:] * rc[:-1]).sum(axis=ax) / (rc ** 2).sum(axis=ax)
            a = np.abs(r)
            zc = (z - z.mean())[:, None] if v.ndim == 2 else (z - z.mean())
            out["heteroskedasticity_in_x0"] = (zc * (a - a.mean(axis=ax))).sum(axis=ax) / (np.sqrt((zc ** 2).sum(axis=ax)) * np.sqrt(((a - a.mean(axis=ax)) ** 2).sum(axis=ax)) + 1e-300)
            return out

        obs, sim = stats_of(y), stats_of(rep)
        res = {}
        for k in obs:
            p = float((sim[k] >= obs[k]).mean())
            res[k] = {"observed": float(obs[k]), "replicated_mean": float(sim[k].mean()), "p_value": p, "flag": bool(p < 0.025 or p > 0.975)}
        return {"statistics": res, "n_rep": n_rep, "note": "Bayesian p-values are not uniform under the model (they are conservative); read a value near 0 or 1 as a misfit, not as a test of size 0.05"}

    def diagnostics(self) -> dict:
        return {"posterior_mean": self.mn_.tolist(), "a_n": float(self.an_), "b_n": float(self.bn_), "n_train": self.n_train_, "predictive": "Student t, 2 a_n degrees of freedom",
                "prior": {"a0": self.a0, "b0": self.b0, "scale": self.tau, "intercept_scale": self.tau0}}


@checked_counts(positive=('n_rep', 'n_draws'), whole=('n_rep', 'n_draws'))
def simulation_based_calibration(n_rep: int = 300, n: int = 30, p: int = 2, n_draws: int = 99, seed: int = 0, a0: float = 2.0, b0: float = 1.0, prior_scale: float = 3.0, intercept_scale: float = 10.0) -> dict:
    """Talts et al. (2018): draw ``sigma2 ~ IG(a0, b0)``, ``beta | sigma2 ~ N(0, sigma2 V0)``, ``X`` standard normal, ``y`` from the model, fit, and take the rank of each true parameter among ``n_draws``
    posterior draws. Ranks are uniform on ``0..n_draws`` when the posterior is computed correctly; reported with the chi-square test of uniformity per parameter (cells = ``n_draws + 1`` merged to 10 bins)."""
    rng = np.random.default_rng(seed)
    names = ["intercept"] + [f"beta{j}" for j in range(p)] + ["sigma2"]
    ranks = np.empty((n_rep, p + 2), dtype=int)
    for r in range(n_rep):
        s2 = b0 / rng.gamma(a0, 1.0)
        sd = np.sqrt(s2) * np.r_[intercept_scale, np.full(p, prior_scale)]
        beta = rng.standard_normal(p + 1) * sd
        X = rng.standard_normal((n, p))
        y = beta[0] + X @ beta[1:] + math.sqrt(s2) * rng.standard_normal(n)
        m = BayesianLinear(a0, b0, prior_scale, intercept_scale, standardise=False).fit(X, y)
        bd, sd2 = m.posterior_samples(n_draws, seed=int(rng.integers(1 << 30)))
        ranks[r, :p + 1] = (bd < beta[None, :]).sum(axis=0)
        ranks[r, p + 1] = int((sd2 < s2).sum())
    out = {}
    for j, nm in enumerate(names):
        counts = np.histogram(ranks[:, j], bins=10, range=(0, n_draws + 1))[0]
        chi = float(((counts - n_rep / 10.0) ** 2 / (n_rep / 10.0)).sum())
        out[nm] = {"counts": counts.tolist(), "chi2": chi, "p_value": float(stats.chi2.sf(chi, 9))}
    return {"n_rep": n_rep, "n": n, "n_draws": n_draws, "parameters": out, "min_p_value": min(v["p_value"] for v in out.values())}
