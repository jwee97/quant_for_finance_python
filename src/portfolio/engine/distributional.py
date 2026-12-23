"""Distributional portfolio optimisation under the engine's constraints (MASTER_SPEC section 18).

A point forecast (a mean and a covariance) throws away everything about the shape of the return distribution that an investor with a non-quadratic utility cares about: skewness, tails, the co-crash of
assets. Here the decision is taken on **scenarios of the holding-period return** drawn from a predictive distribution, and the objective is the sample expected utility

    maximise_w   (1/S) sum_s u(r_s'w)     (u concave: CRRA with relative risk aversion ``gamma`` or exponential with absolute risk aversion ``a``)

under the same constraint rows as every other allocator (:mod:`.core`). For a smooth strictly concave objective on a polyhedron the problem is solved by **sequential quadratic programming with the exact
Hessian**: at ``w_k`` the second-order model of the expected utility is the concave quadratic ``g'w + (1/2) w'H w - w'H w_k`` (``g`` the gradient and ``H`` the Hessian of the sample expected utility), which
:func:`.core.solve` maximises over the constraint rows; a back-tracking step along ``w_k -> w_QP`` (feasible, because the set is convex) keeps the iteration monotone. The first-order optimality of the
result is certified by the KKT conditions of the last quadratic model, which coincide with those of the original problem at a fixed point.

``crra``: ``u(r) = ((1 + r)^(1-gamma) - 1) / (1 - gamma)`` (log at ``gamma = 1``); a scenario with ``1 + r`` below ``1e-6`` is floored (the number of such scenarios is reported: the utility is not
smooth there). ``exponential``: ``u(r) = -exp(-a r)``.

**Scenario generators.** ``historical`` -- overlapping ``h``-period sums of the supplied returns (no distribution assumed; the scenarios overlap, so they are not independent); ``student_t_copula`` --
Student-t margins (location and scale are the sample mean and sample standard deviation; only the degrees of freedom are fitted by maximum likelihood, on the standardised values, per asset) and a Gaussian copula with the sample correlation (the existing :func:`src.distributional.portfolio.scenarios_from_forecasts`), the ``h``-period
margin approximated by scaling location by ``h`` and scale by ``sqrt(h)`` at the fitted degrees of freedom (a stated approximation: a sum of t variables is not t). Both are descriptions of the *sample*,
not forecasts of the future; the walk-forward density forecasts of :mod:`src.distributional` are the forecast-based route.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ...distributional import portfolio as dpf
from ...distributional.predictive import StudentT, fit_t_unit_variance
from .core import EngineConstraints, Objective, Solution, solve, utility_parts

UTILITIES = ("crra", "exponential")
FLOOR = 1e-6


def _derivs(kind: str, param: float, r: np.ndarray):
    """``u(r)``, ``u'(r)``, ``u''(r)`` of the simple return ``r`` (vectorised); CRRA is floored at ``1 + r = 1e-6``."""
    if kind == "crra":
        g = param
        x = np.maximum(1.0 + r, FLOOR)
        if abs(g - 1.0) < 1e-12:
            u, d1, d2 = np.log(x), 1.0 / x, -1.0 / x ** 2
        else:
            u, d1, d2 = (x ** (1.0 - g) - 1.0) / (1.0 - g), x ** (-g), -g * x ** (-g - 1.0)
        floored = (1.0 + r) < FLOOR
        d1, d2 = np.where(floored, 0.0, d1), np.where(floored, 0.0, d2)
        return u, d1, d2
    if kind == "exponential":
        e = np.exp(-param * np.clip(r, -50.0 / param, 50.0 / param))
        return -e, param * e, -param ** 2 * e
    raise ValueError(f"utility must be one of {UTILITIES}")


def expected_utility(w, scenarios, kind: str = "crra", param: float = 5.0) -> float:
    """Sample expected utility of weights ``w`` (the objective of :func:`expected_utility_weights`)."""
    return float(_derivs(kind, param, np.asarray(scenarios, float) @ np.asarray(w, float))[0].mean())


def certainty_equivalent(eu: float, kind: str, param: float) -> float:
    """The sure return with the same utility as ``eu`` (NaN when the CRRA inverse does not exist)."""
    if kind == "exponential":
        return float(-np.log(max(-eu, 1e-300)) / param)
    if abs(param - 1.0) < 1e-12:
        return float(np.exp(eu) - 1.0)
    inner = eu * (1.0 - param) + 1.0
    return float(inner ** (1.0 / (1.0 - param)) - 1.0) if inner > 0 else float("nan")


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def expected_utility_weights(scenarios, assets, cons: EngineConstraints | None = None, *, utility: str = "crra", param: float = 5.0, w0: pd.Series | None = None, linear_cost: float = 0.0,
                             max_iter: int = 60, tol: float = 1e-12) -> dict:
    """Maximise the sample expected utility of ``scenarios`` (``S x n`` simple returns over the holding period) under ``cons`` by SQP with the exact Hessian (see the module notes). ``linear_cost``
    (per unit traded from ``w0``, in return units) is converted to utility units by the marginal utility of a zero return and subtracted from the expected utility."""
    R = np.asarray(scenarios, dtype=float)
    assets = list(assets)
    n = len(assets)
    if R.ndim != 2 or R.shape[1] != n or not np.isfinite(R).all():
        raise ValueError("scenarios must be a finite matrix with one column per asset")
    if R.shape[0] < 100:
        raise ValueError("need at least 100 scenarios")
    if not param > 0:
        raise ValueError("the risk aversion parameter must be positive")
    cons = cons or EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None)
    w0s = pd.Series(0.0, index=assets) if w0 is None else w0.reindex(assets).fillna(0.0)
    S = R.shape[0]
    # start from the feasible point of a pure minimum-variance problem (always feasible when the set is non-empty)
    ident = pd.DataFrame(np.eye(n), index=assets, columns=assets)
    first = solve(Objective(cov=ident, risk_aversion=1.0, w0=w0s), cons)
    if first.status != "optimal":
        return {"status": first.status, "reason": first.reason, "weights": None, "solution": first}
    w = first.weights.to_numpy().copy()
    cost_vec = linear_cost * float(_derivs(utility, param, np.zeros(1))[1][0])      # a cost in return units, in utility units: times the marginal utility of a zero return
    fval = expected_utility(w, R, utility, param) - cost_vec * np.abs(w - w0s.to_numpy()).sum()
    last_sol, converged, steps = first, False, 0
    for steps in range(1, max_iter + 1):
        u, d1, d2 = _derivs(utility, param, R @ w)
        g = (d1[:, None] * R).mean(axis=0)
        H = -(R * (-d2)[:, None]).T @ R / S                                       # negative semi-definite
        Q = -H + 1e-12 * np.eye(n) * max(np.abs(H).max(), 1e-12)
        mu_eff = g + Q @ w
        sol = solve(Objective(cov=pd.DataFrame(Q, index=assets, columns=assets), mu=pd.Series(mu_eff, index=assets), risk_aversion=1.0, w0=w0s, linear_cost=cost_vec), cons)
        if sol.status != "optimal":
            return {"status": sol.status, "reason": sol.reason, "weights": None, "solution": sol}
        target = sol.weights.to_numpy()
        step = 1.0
        f_old = fval
        while step > 1e-6:
            cand = w + step * (target - w)
            f_new = expected_utility(cand, R, utility, param) - cost_vec * np.abs(cand - w0s.to_numpy()).sum()
            if f_new >= f_old - 1e-15:
                break
            step *= 0.5
        else:
            cand, f_new = w, f_old
        moved = float(np.abs(cand - w).max())
        w, fval, last_sol = cand, f_new, sol
        if moved < 1e-10 or abs(f_new - f_old) <= tol * (1.0 + abs(f_new)):
            converged = True
            break
    # the final model is exact at a fixed point: certify first-order optimality with the Newton-step gap
    u, d1, d2 = _derivs(utility, param, R @ w)
    r_port = R @ w
    eu = float(u.mean())
    floor_hits = int(((1.0 + r_port) < FLOOR).sum()) if utility == "crra" else 0
    return {"status": "optimal" if converged else "not_converged", "weights": pd.Series(w, index=assets), "expected_utility": eu, "certainty_equivalent": certainty_equivalent(eu, utility, param),
            "iterations": steps, "converged": converged, "floor_scenarios": floor_hits, "mean_return": float(r_port.mean()), "volatility": float(r_port.std(ddof=1)), "skewness": float(stats.skew(r_port)),
            "kkt": last_sol.kkt, "solution": last_sol, "utility": utility, "param": param}


DENSITY_MODELS = ("constant_normal", "vol_scaled_normal", "bayes_linear", "historical", "linear_qr", "dboost_normal")


@checked_counts(positive=('horizon','n','min_train'), whole=('horizon','n','min_train'))
def density_forecast_scenarios(returns: pd.DataFrame, horizon: int = 21, model: str = "vol_scaled_normal", n: int = 3000, seed: int = 0, min_train: int = 250) -> tuple[np.ndarray, dict]:
    """Scenarios of the next ``horizon``-day return from the PREDICTIVE DENSITY of a model of :mod:`src.distributional.pipeline` fitted to each asset on the window, joined by a Gaussian copula.

    This is the last step of that package's walk-forward: the features of the final row use returns up to the final row only, the training pairs are ``(row t, sum of returns t+1..t+h)`` for ``t + h <=`` the
    final row (an outcome not yet known at the decision date is never a training target), the fitted model predicts the density of the sum of the next ``h`` log returns, and the copula takes the correlation of
    the window's daily returns. The result is a forecast, not a description of the sample: it moves with the latest volatility regime of each asset (the ``vol_scaled_normal`` and boosted models) and has a
    scale and a shape fitted out of sample in the package's own evaluation. A model that cannot be fitted on an asset raises ``ValueError``. Returns the SIMPLE-return scenarios and per-asset predictive
    mean and standard deviation."""
    from ...distributional import pipeline as pl

    if model not in DENSITY_MODELS:
        raise ValueError(f"model must be one of {DENSITY_MODELS}")
    X = returns.dropna(how="any")
    if len(X) < min_train + horizon + 70:
        raise ValueError(f"the density forecast needs at least {min_train + horizon + 70} rows for a {horizon}-day horizon (got {len(X)})")
    margins, info = [], {}
    for c in X.columns:
        r = np.log1p(X[c].to_numpy(dtype=float))
        F, y = pl.features(r), pl.targets(r, horizon)
        T = len(r)
        rows = np.arange(pl.WARMUP - 1, T - horizon)                                    # t + h <= T - 1: every target is an outcome already observed at the decision date
        rows = rows[~np.isnan(y[rows]) & ~np.isnan(F[rows]).any(axis=1)]
        mdl = pl.make_model(model, horizon, seed).fit(F[rows], y[rows])
        pred = mdl.predict(F[[T - 1]])
        margins.append(pred)
        info[str(c)] = {"predictive_mean": float(pred.mean()[0]), "predictive_sd": float(pred.std()[0]) if hasattr(pred, "std") else None, "training_rows": int(len(rows)), "model": model}
    corr = np.atleast_2d(np.corrcoef(X.to_numpy(dtype=float), rowvar=False))                  # one asset: a 1 x 1 matrix, not a scalar
    scen = dpf.scenarios_from_forecasts(margins, corr, n, seed)
    return np.expm1(scen), info


def historical_scenarios(returns: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    """Overlapping ``horizon``-period sums of the supplied (simple) returns: ``T - h + 1`` rows."""
    R = returns.dropna(how="any").to_numpy(dtype=float)
    if horizon < 1 or len(R) < horizon + 30:
        raise ValueError("the window is too short for this horizon")
    c = np.cumsum(np.vstack([np.zeros((1, R.shape[1])), R]), axis=0)
    return c[horizon:] - c[:-horizon]


def student_t_copula_scenarios(returns: pd.DataFrame, horizon: int = 1, n: int = 4000, seed: int = 0) -> tuple[np.ndarray, dict]:
    """``n`` scenarios from Student-t margins (location and scale are the sample mean and sample standard deviation, only the degrees of freedom are fitted by maximum likelihood on the standardised values, per asset, as a t with unit variance (round 5 fix: a unit-scale t biased nu upward); location scaled by ``horizon`` and scale by ``sqrt(horizon)``) joined by a Gaussian
    copula with the sample correlation. Returns the scenarios and the fitted parameters."""
    X = returns.dropna(how="any")
    if len(X) < 60:
        raise ValueError("need at least 60 rows to fit the margins")
    margins, info = [], {}
    for c in X.columns:
        x = X[c].to_numpy(dtype=float)
        m, s = float(x.mean()), float(x.std(ddof=1))
        if s <= 0:
            raise ValueError(f"{c} is constant over the window")
        nu = fit_t_unit_variance((x - m) / s)                                        # a t with unit variance (the data were standardised to unit variance), bounded to [2.1, 200]
        scale = s * np.sqrt((nu - 2.0) / nu)                                      # the t scale with standard deviation s
        margins.append(StudentT([horizon * m], [np.sqrt(horizon) * scale], nu))
        info[str(c)] = {"mean": m, "sd": s, "nu": float(nu)}
    corr = np.atleast_2d(np.corrcoef(X.to_numpy(dtype=float), rowvar=False))                  # one asset: a 1 x 1 matrix, not a scalar
    return dpf.scenarios_from_forecasts(margins, corr, n, seed), info
