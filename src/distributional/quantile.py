"""Quantile regression (S10.0.01) and quantile gradient boosting (S10.0.02).

Linear quantile regression
--------------------------
For each level ``tau`` the coefficients minimise the pinball loss ``sum_i rho_tau(y_i - x_i' b)``, ``rho_tau(u) = u (tau - 1{u < 0})`` (Koenker and Bassett 1978). This is a linear programme
(``u = u+ - u-``: minimise ``tau 1'u+ + (1 - tau) 1'u-`` subject to ``X b + u+ - u- = y``), solved exactly by HiGHS; the tests compare it with statsmodels' IRLS ``QuantReg``, with the sample quantile
(no regressors) and with the subgradient optimality condition. Features are standardised with the training mean and standard deviation (a model that has seen the features of ``t`` only).

Levels are fitted separately, so the fitted quantile functions can cross. The repair is the monotone rearrangement (sorting the quantiles of each row; Chernozhukov, Fernandez-Val and Galichon 2010):
their result is that the rearranged curve is no farther (in any L^p distance) from a true monotone quantile function than the original estimate (not re-proved here), and the share of rows that crossed is reported with the model.

Quantile gradient boosting
--------------------------
Gradient boosting of the pinball loss per level (LightGBM when installed and requested, otherwise scikit-learn's histogram gradient boosting): ``n_estimators`` shallow trees on the loss gradient, a
learning rate and a minimum leaf size. The same rearrangement is applied. Boosting a quantile loss is NOT consistent for the conditional quantile at a fixed number of rounds in small samples:
the tests compare it with the known conditional quantiles of the simulated worlds and report the gap to the oracle's CRPS.

Both return a ``QuantileSet`` (``K`` quantiles per row; no density and no mean): scores that need a density are not available for them and the payloads say so. ``crps_quantiles`` approximates the CRPS
from the levels and ignores the tail beyond the outer ones.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from . import scoring as sc
from .predictive import QuantileSet

DEFAULT_LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
MAX_ROWS_LP = 6000


def _check_xy(X, y, min_rows: int = 30) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X)
    if X.dtype == bool or X.dtype.kind not in "iuf":
        raise ValueError("X must be numbers")
    X = X.astype(float)
    if X.ndim == 1:
        X = X[:, None]
    y = sc.as_vector(y, "y", min_len=min_rows)
    if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
        raise ValueError("X must be a finite (n, p) array with one row per outcome")
    return X, y


def _levels(levels) -> np.ndarray:
    lv = sc.as_vector(levels, "levels", min_len=1)
    if np.any(lv <= 0) or np.any(lv >= 1) or np.any(np.diff(lv) <= 0):
        raise ValueError("levels must be strictly increasing inside (0, 1)")
    if len(lv) > 25:
        raise ValueError("at most 25 levels")
    return lv


class _Scaler:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.sd_


def fit_qr_level(Z: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    """Coefficients (intercept first) of the ``tau``-quantile regression of ``y`` on the columns of ``Z`` by linear programming."""
    n, p = Z.shape
    A = np.column_stack([np.ones(n), Z])
    # variables: b (p + 1, free), u+ (n), u- (n)
    c = np.concatenate([np.zeros(p + 1), np.full(n, tau), np.full(n, 1.0 - tau)])
    Aeq = np.hstack([A, np.eye(n), -np.eye(n)])
    bounds = [(None, None)] * (p + 1) + [(0.0, None)] * (2 * n)
    res = linprog(c, A_eq=Aeq, b_eq=y, bounds=bounds, method="highs")
    if not res.success:
        raise ValueError(f"the quantile regression for tau = {tau:g} did not solve: {res.message}")
    return res.x[:p + 1]


class LinearQuantileRegression:
    """``Q_tau(y | x) = a_tau + b_tau' x`` for every level, fitted separately; crossing quantiles are rearranged and the share that crossed is kept in ``crossing_rate_``."""

    name = "linear_qr"

    def __init__(self, levels=DEFAULT_LEVELS):
        self.levels = _levels(levels)

    def fit(self, X, y):
        X, y = _check_xy(X, y)
        if len(y) > MAX_ROWS_LP:
            raise ValueError(f"at most {MAX_ROWS_LP} training rows for the exact linear programme")
        self.scaler_ = _Scaler().fit(X)
        Z = self.scaler_.transform(X)
        self.coef_ = np.vstack([fit_qr_level(Z, y, float(t)) for t in self.levels])         # (K, p + 1)
        self.n_train_ = len(y)
        raw = self._raw(X)
        self.crossing_rate_ = float((np.diff(raw, axis=1) < 0).any(axis=1).mean())
        return self

    def _raw(self, X) -> np.ndarray:
        Z = self.scaler_.transform(np.atleast_2d(np.asarray(X, dtype=float)))
        return self.coef_[:, 0][None, :] + Z @ self.coef_[:, 1:].T

    def predict(self, X) -> QuantileSet:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.coef_.shape[1] - 1 or not np.isfinite(X).all():
            raise ValueError("X must be a finite array with the training number of columns")
        return QuantileSet(self.levels, self._raw(X))

    def diagnostics(self) -> dict:
        return {"levels": self.levels.tolist(), "crossing_rate_train": self.crossing_rate_, "n_train": self.n_train_, "coef_standardised": self.coef_.tolist(),
                "repair": "monotone rearrangement (sorting); the share of rows that crossed is reported"}


class QuantileBoosting:
    """One gradient-boosted model of the pinball loss per level; LightGBM if ``engine == 'lightgbm'`` and importable, else scikit-learn's ``HistGradientBoostingRegressor``."""

    name = "quantile_gbm"

    def __init__(self, levels=DEFAULT_LEVELS, n_estimators: int = 120, learning_rate: float = 0.05, max_depth: int = 3, min_samples_leaf: int = 30, engine: str = "sklearn", seed: int = 0):
        self.levels = _levels(levels)
        if engine not in ("sklearn", "lightgbm"):
            raise ValueError("engine must be sklearn or lightgbm")
        if not (isinstance(n_estimators, int) and 5 <= n_estimators <= 1000) or not 0.0 < learning_rate <= 1.0 or not (isinstance(max_depth, int) and 1 <= max_depth <= 8) or not (isinstance(min_samples_leaf, int) and min_samples_leaf >= 5):
            raise ValueError("n_estimators 5..1000, learning_rate in (0, 1], max_depth 1..8, min_samples_leaf >= 5")
        self.n_estimators, self.lr, self.depth, self.leaf, self.engine, self.seed = n_estimators, float(learning_rate), max_depth, min_samples_leaf, engine, seed

    def _make(self, tau: float):
        if self.engine == "lightgbm":
            import lightgbm as lgb

            return lgb.LGBMRegressor(objective="quantile", alpha=tau, n_estimators=self.n_estimators, learning_rate=self.lr, max_depth=self.depth, num_leaves=2 ** self.depth,
                                     min_child_samples=self.leaf, n_jobs=1, random_state=self.seed, verbosity=-1, force_row_wise=True)
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(loss="quantile", quantile=tau, max_iter=self.n_estimators, learning_rate=self.lr, max_depth=self.depth, min_samples_leaf=self.leaf, random_state=self.seed,
                                             early_stopping=False)

    def fit(self, X, y):
        X, y = _check_xy(X, y)
        self.models_ = [self._make(float(t)).fit(X, y) for t in self.levels]
        self.p_ = X.shape[1]
        raw = self._raw(X)
        self.crossing_rate_ = float((np.diff(raw, axis=1) < 0).any(axis=1).mean())
        self.n_train_ = len(y)
        return self

    def _raw(self, X) -> np.ndarray:
        return np.column_stack([m.predict(X) for m in self.models_])

    def predict(self, X) -> QuantileSet:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.p_ or not np.isfinite(X).all():
            raise ValueError("X must be a finite array with the training number of columns")
        return QuantileSet(self.levels, self._raw(X))

    def diagnostics(self) -> dict:
        return {"levels": self.levels.tolist(), "engine": self.engine, "crossing_rate_train": self.crossing_rate_, "n_estimators": self.n_estimators, "learning_rate": self.lr, "max_depth": self.depth,
                "n_train": self.n_train_}
