"""The allocation methods of the engine behind one interface (MASTER_SPEC section 18).

Every method takes the same :class:`Inputs` (a window of period returns, the estimated moments scaled to the holding horizon, the book now held) and the same
:class:`.core.EngineConstraints`, and returns the same dictionary: ``status``, ``weights``, the utility split (return, volatility, costs), the constraint check of the returned weights
(:func:`.core.check_weights`, so a heuristic book is reported against the limits it ignores and never repaired silently) and method-specific ``details``.

Units: ``mu`` and ``cov`` are for the holding horizon (``horizon`` periods of the supplied returns: the daily moments times ``horizon``); the risk aversion ``lambda`` is the usual annualised-style number
(the optimal weights for ``lambda`` do not depend on the scale of the horizon: ``mu`` and ``Sigma`` scale together); trading costs are fractions of capital per unit traded per rebalance.

Existing estimators are wrapped, not copied: Black-Litterman (:mod:`src.portfolio.black_litterman`), the normal-inverse-Wishart posterior (:mod:`src.portfolio.bayesian`), hierarchical risk parity
(:mod:`src.portfolio.hierarchical`), nested clustered optimisation (:mod:`src.portfolio.nco`), risk budgeting (:mod:`src.portfolio.risk_parity`) and the covariance estimators of
:mod:`src.portfolio.cov_registry`. What the engine adds is the single constraint model (every method is checked against it; the optimisers solve under it) and the solver certificates.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .. import bayesian as bay
from .. import black_litterman as bl
from .. import cov_registry as creg
from .. import hierarchical as hier
from .. import nco as nco_mod
from .. import risk_parity as rp
from . import distributional as dist
from . import regime as reg
from . import robust as rob
from . import scenario as scen
from .core import EngineConstraints, Objective, Solution, check_weights, solve, utility_parts

MU_METHODS = ("zero", "sample", "bayes_stein", "given")


@dataclass
class Inputs:
    returns: pd.DataFrame                    # window of period (daily) returns, oldest first, complete rows
    mu: pd.Series                            # expected return over the horizon
    cov: pd.DataFrame                        # covariance over the horizon
    horizon: int = 1
    w0: pd.Series | None = None
    market_weights: pd.Series | None = None
    cov_method: str = "sample"
    mu_method: str = "zero"
    notes: list = field(default_factory=list)

    @property
    def assets(self) -> list:
        return list(self.cov.columns)


def bayes_stein_mean(returns: pd.DataFrame) -> pd.Series:
    """Jorion's Bayes-Stein mean ``(1 - w) xbar + w m0 1`` with ``m0`` the minimum-variance portfolio's mean and ``w = (N + 2) / (N + 2 + T (xbar - m0)' S^-1 (xbar - m0))`` (as in :func:`src.portfolio.bayesian.jorion_prior`)."""
    X = returns.dropna(how="any").to_numpy(dtype=float)
    xbar = X.mean(axis=0)
    S = np.cov(X, rowvar=False)
    m0, w = bay.jorion_prior(xbar, S, len(X))
    return pd.Series((1.0 - w) * xbar + w * m0, index=returns.columns)


@checked_counts(positive=('horizon',), whole=('horizon',))
def estimate_inputs(returns: pd.DataFrame, horizon: int = 21, cov_method: str = "lw_constant_correlation", mu_method: str = "zero", mu_given: pd.Series | None = None, w0: pd.Series | None = None,
                    market_weights: pd.Series | None = None, cov_params: dict | None = None) -> Inputs:
    """Moments of the window for the holding horizon. ``cov_method`` is any estimator of :mod:`src.portfolio.cov_registry`; ``mu_method``: ``zero`` (none: honest default, the historical mean of a
    few years is a very noisy forecast), ``sample``, ``bayes_stein`` or ``given`` (``mu_given`` is a per-horizon expected return, e.g. a model forecast or the combination of :mod:`.alpha`)."""
    clean = returns.dropna(how="any")
    if len(clean) < 60 or clean.shape[1] < 2:
        raise ValueError("need at least 60 complete rows and two assets")
    if mu_method not in MU_METHODS:
        raise ValueError(f"mu_method must be one of {MU_METHODS}")
    est, check = creg.estimate(cov_method, clean.to_numpy(dtype=float), cov_params)
    cov = pd.DataFrame(est.cov * horizon, index=clean.columns, columns=clean.columns)
    notes = []
    if check.repaired:
        notes.append("the covariance estimate was repaired to be positive definite: " + "; ".join(check.notes))
    if mu_method == "zero":
        mu = pd.Series(0.0, index=clean.columns)
    elif mu_method == "sample":
        mu = clean.mean() * horizon
    elif mu_method == "bayes_stein":
        mu = bayes_stein_mean(clean) * horizon
    else:
        if mu_given is None:
            raise ValueError("mu_method 'given' needs mu_given")
        mu = mu_given.reindex(clean.columns)
        if mu.isna().any():
            raise ValueError("mu_given misses " + str(list(mu.index[mu.isna()])))
    return Inputs(clean, mu, cov, int(horizon), w0, market_weights, cov_method, mu_method, notes)


def _pack(method: str, inp: Inputs, cons: EngineConstraints, weights: pd.Series | None, status: str = "optimal", reason: str = "", sol: Solution | None = None, details: dict | None = None,
          risk_aversion: float | None = None, linear_cost: float = 0.0) -> dict:
    out = {"method": method, "status": status, "reason": reason, "weights": weights, "details": details or {}}
    if weights is not None:
        w0 = inp.w0
        ra = 0.0 if risk_aversion is None else risk_aversion
        parts = utility_parts(weights.to_numpy(dtype=float), Objective(cov=inp.cov, mu=inp.mu, risk_aversion=ra, w0=w0, linear_cost=linear_cost), (np.zeros(len(weights)) if w0 is None else w0.reindex(weights.index).fillna(0.0).to_numpy()), list(weights.index))
        out["components"] = parts
        out["constraint_check"] = check_weights(weights, cons, w0)
    if sol is not None:
        out.update(kkt=sol.kkt, binding=sol.binding, solver=sol.solver, residuals=sol.residuals, infeasibility=sol.infeasibility)
    return out


def _objective(inp: Inputs, risk_aversion: float, linear_cost, quad_cost=0.0, borrow=0.0, **kw) -> Objective:
    return Objective(cov=inp.cov, mu=inp.mu, risk_aversion=risk_aversion, w0=inp.w0, linear_cost=linear_cost, quad_cost=quad_cost, borrow_cost=borrow, **kw)


# ------------------------------------------------------------------------------------------------------------------------------------------------
# the methods
# ------------------------------------------------------------------------------------------------------------------------------------------------
def equal_weight(inp: Inputs, cons: EngineConstraints, **_) -> dict:
    n = len(inp.assets)
    return _pack("equal_weight", inp, cons, pd.Series(1.0 / n, index=inp.assets), details={"note": "the 1/N benchmark: no estimation error"})


def inverse_vol(inp: Inputs, cons: EngineConstraints, **_) -> dict:
    iv = 1.0 / np.sqrt(np.diag(inp.cov.to_numpy()))
    return _pack("inverse_vol", inp, cons, pd.Series(iv / iv.sum(), index=inp.assets), details={"note": "ignores correlations"})


def mean_variance(inp: Inputs, cons: EngineConstraints, risk_aversion: float = 5.0, linear_cost: float = 0.0, quad_cost: float = 0.0, borrow_cost: float = 0.0, **_) -> dict:
    sol = solve(_objective(inp, risk_aversion, linear_cost, quad_cost, borrow_cost), cons)
    return _pack("mean_variance", inp, cons, sol.weights, sol.status, sol.reason, sol, risk_aversion=risk_aversion, linear_cost=linear_cost)


def min_variance(inp: Inputs, cons: EngineConstraints, linear_cost: float = 0.0, **_) -> dict:
    sol = solve(Objective(cov=inp.cov, mu=None, risk_aversion=1.0, w0=inp.w0, linear_cost=linear_cost), cons)
    return _pack("min_variance", inp, cons, sol.weights, sol.status, sol.reason, sol, risk_aversion=1.0, linear_cost=linear_cost)


def frontier(inp: Inputs, cons: EngineConstraints, n_points: int = 25, risk_free: float = 0.0, **_) -> dict:
    """The constrained efficient frontier by sweeping the risk aversion, and the maximum-Sharpe point on it. The maximum-Sharpe portfolio of a convex constraint set with positive excess return is
    mean-variance efficient (it maximises a quasi-concave function of a point of the efficient set), so a search along the frontier finds it; the search is a golden-section refinement on log lambda."""
    mu_ex = inp.mu - risk_free
    base = Objective(cov=inp.cov, mu=mu_ex, risk_aversion=1.0)
    s_max = float(np.abs(mu_ex).max())
    scale = float(np.trace(inp.cov.to_numpy()) / len(inp.cov))
    lam0 = max(s_max / scale, 1e-6)                                         # weights ~ Sigma^-1 mu / lambda are of order one at lambda ~ mu / sigma^2

    def book(lam):
        return solve(replace(base, risk_aversion=float(lam)), cons)

    rows, best = [], None
    for lam in np.geomspace(lam0 * 1e-3, lam0 * 1e3, n_points):
        s = book(lam)
        if s.status != "optimal":
            continue
        ret, vol = float(mu_ex @ s.weights), s.components["volatility"]
        sr = ret / vol if vol > 1e-14 else np.nan
        rows.append({"risk_aversion": float(lam), "expected_return": ret, "volatility": vol, "sharpe": sr})
        if np.isfinite(sr) and (best is None or sr > best[0]):
            best = (sr, lam, s)
    if best is None:
        return {"method": "frontier", "status": "failed", "reason": "no point of the frontier could be solved", "weights": None, "details": {"frontier": rows}}

    def neg(loglam):
        s = book(np.exp(loglam))
        vol = s.components["volatility"] if s.status == "optimal" else np.inf
        return -(float(mu_ex @ s.weights) / vol) if s.status == "optimal" and vol > 1e-14 else 1e9

    # The best grid point is refined inside the interval one factor of three either side of it. A BOUNDED search needs no strict bracket: where the constraints bind, the Sharpe ratio is flat (equal at the
    # grid point and its neighbours) or the optimum sits at the grid's edge, and a bracketing search (scipy >= 1.18 checks f(xb) < f(xa), f(xb) < f(xc) strictly) then refuses with an error. The refined
    # point is used only if it is at least as good as the grid's best.
    r = minimize_scalar(neg, bounds=(np.log(best[1] / 3), np.log(best[1] * 3)), method="bounded", options={"xatol": 1e-8}) if best[0] > 0 else None
    lam_star = float(np.exp(r.x)) if r is not None and r.fun < 1e8 and -r.fun >= best[0] else float(best[1])
    s = book(lam_star)
    if s.status != "optimal":
        s, lam_star = best[2], float(best[1])
    out = _pack("max_sharpe", inp, cons, s.weights, s.status, s.reason, s, risk_aversion=lam_star)
    out["details"] = {"frontier": rows, "risk_aversion_at_max_sharpe": lam_star, "sharpe_per_horizon": float(mu_ex @ s.weights / s.components["volatility"]) if s.components["volatility"] > 0 else None,
                      "note": "Sharpe is per holding horizon, not annualised; it is a plug-in value on estimated inputs, an in-sample figure"}
    return out


@checked_counts(positive=('signal_lookback',), whole=('signal_lookback',))
def black_litterman(inp: Inputs, cons: EngineConstraints, risk_aversion: float = 5.0, tau: float = 0.05, view_confidence: float = 0.3, views: list | None = None, signal_lookback: int = 126,
                    view_spread: float = 0.03, market_risk_aversion: float = 2.5, linear_cost: float = 0.0, **_) -> dict:
    """Black-Litterman: reverse optimisation ``Pi = lambda_m Sigma w_mkt`` (``w_mkt`` supplied, else equal weight: STATED), posterior by :func:`src.portfolio.black_litterman.black_litterman_posterior`,
    then the engine's constrained optimisation on the posterior mean. ``views``: list of ``{'weights': {name: coef}, 'q': return over the horizon, 'variance': optional}``; none given -> relative views from a
    trailing-return signal (an EXAMPLE signal of the existing module, not a forecast with evidence behind it)."""
    assets = inp.assets
    mkt = inp.market_weights if inp.market_weights is not None else pd.Series(1.0 / len(assets), index=assets)
    pi = bl.implied_equilibrium_returns(inp.cov, mkt, market_risk_aversion)
    if views:
        P = pd.DataFrame([{a: float(v.get("weights", {}).get(a, 0.0)) for a in assets} for v in views], index=[f"view{i + 1}" for i in range(len(views))])
        Q = pd.Series([float(v["q"]) for v in views], index=P.index)
        vv = None
        if all("variance" in v for v in views):
            vv = pd.Series([float(v["variance"]) for v in views], index=P.index)
        post = bl.black_litterman_posterior(inp.cov, pi, P, Q, tau, view_confidence, vv)
        view_info = {"source": "supplied views", "n_views": len(views)}
    else:
        sig = (inp.returns.iloc[-signal_lookback:].sum() if len(inp.returns) >= signal_lookback else inp.returns.sum())
        P, Q = bl.views_from_signal(sig, assets, view_spread)
        post = bl.black_litterman_posterior(inp.cov, pi, P, Q, tau, view_confidence)
        view_info = {"source": f"example signal: trailing {signal_lookback}-day return (relative views, spread {view_spread:g})", "n_views": int(len(P))}
    sol = solve(Objective(cov=inp.cov, mu=post, risk_aversion=risk_aversion, w0=inp.w0, linear_cost=linear_cost), cons)
    out = _pack("black_litterman", inp, cons, sol.weights, sol.status, sol.reason, sol, risk_aversion=risk_aversion, linear_cost=linear_cost)
    out["details"] = {"equilibrium_return": pi, "posterior_return": post, "tau": tau, "market_weights": "supplied" if inp.market_weights is not None else "equal weight (no market-cap data on the platform: an assumption)",
                      "views": view_info, "prior_shift": float((post - pi).abs().max())}
    return out


def bayesian(inp: Inputs, cons: EngineConstraints, risk_aversion: float = 5.0, nu0: float = 126.0, n_draws: int = 100, seed: int = 11, linear_cost: float = 0.0, **_) -> dict:
    """Bayesian allocation: normal-inverse-Wishart posterior of ``(mu, Sigma)`` from the window; the weights are the mean over posterior draws of the constrained optimum (the Bayes decision under
    estimation risk for the mean-variance utility the optimiser maximises) and, for contrast, the optimum at the posterior mean (Bayes-Stein plug-in). The dispersion of the draws' optima is the
    uncertainty about the allocation itself."""
    post = bay.niw_posterior(inp.returns, nu0)
    h = inp.horizon
    assets = inp.assets
    rng = np.random.default_rng(seed)
    mus, sigmas = post.draw(n_draws, rng)
    books = []
    for m, s in zip(mus, sigmas):
        sol = solve(Objective(cov=pd.DataFrame(s * h, index=assets, columns=assets), mu=pd.Series(m * h, index=assets), risk_aversion=risk_aversion, w0=inp.w0, linear_cost=linear_cost), cons)
        if sol.status == "infeasible":
            return _pack("bayesian", inp, cons, None, "infeasible", sol.reason, sol)
        if sol.status == "optimal":
            books.append(sol.weights.to_numpy())
    if len(books) < max(5, n_draws // 2):
        return _pack("bayesian", inp, cons, None, "failed", f"only {len(books)} of {n_draws} posterior draws could be optimised")
    B = np.array(books)
    mean_w = pd.Series(B.mean(axis=0), index=assets)
    plug = solve(Objective(cov=pd.DataFrame(post.mean_covariance() * h, index=assets, columns=assets), mu=pd.Series(post.mean * h, index=assets), risk_aversion=risk_aversion, w0=inp.w0, linear_cost=linear_cost), cons)
    out = _pack("bayesian", inp, cons, mean_w, "optimal", "", None, risk_aversion=risk_aversion, linear_cost=linear_cost)
    out["details"] = {"posterior_mean_return": pd.Series(post.mean * h, index=assets), "shrinkage_to_common_mean": float(post.prior_weight), "weights_posterior_mean_plug_in": plug.weights,
                      "weight_p05": pd.Series(np.percentile(B, 5, axis=0), index=assets), "weight_p95": pd.Series(np.percentile(B, 95, axis=0), index=assets), "draws_used": int(len(B)),
                      "note": "the mean of constraint-satisfying books satisfies the convex constraints (convex combination); turnover and cost terms are evaluated for the mean book"}
    return out


def hrp(inp: Inputs, cons: EngineConstraints, linkage: str = "single", **_) -> dict:
    w = hier.hrp_weights(inp.cov, linkage)
    return _pack("hrp", inp, cons, w, details={"linkage": linkage, "note": "a heuristic book: long-only, fully invested, ignores the limits (reported)"})


def herc(inp: Inputs, cons: EngineConstraints, linkage: str = "ward", **_) -> dict:
    w = hier.herc_weights(inp.cov, linkage)
    return _pack("herc", inp, cons, w, details={"linkage": linkage})


def nco(inp: Inputs, cons: EngineConstraints, objective: str = "min_variance", n_clusters: int | None = None, **_) -> dict:
    w, det = nco_mod.nco_weights(inp.cov, inp.mu if objective == "max_sharpe" else None, objective, n_clusters, details=True)
    return _pack("nco", inp, cons, w, details={"objective": objective, "labels": dict(zip(inp.assets, [int(x) for x in det["labels"]])), "outer_weights": det["outer"], "note": "long-only; limits are reported, not enforced"})


def risk_parity(inp: Inputs, cons: EngineConstraints, budget: dict | None = None, constrained: bool = False, **_) -> dict:
    b = None if budget is None else pd.Series(budget, dtype=float).reindex(inp.assets).fillna(0.0)
    w = rp.risk_parity_weights(inp.cov, b, "slsqp" if constrained else "newton", cons if constrained else None)
    rc = rp.risk_contributions(w.to_numpy(), inp.cov.to_numpy(), normalise=True)
    tgt = np.full(len(w), 1.0 / len(w)) if b is None else (b / b.sum()).to_numpy()
    out = _pack("risk_parity", inp, cons, w, details={"risk_share": pd.Series(rc, index=inp.assets), "target_share": pd.Series(tgt, index=inp.assets), "max_share_error": float(np.abs(rc - tgt).max()),
                                                      "note": "exact (Spinu) when unconstrained; with constraints=True SLSQP minimises the share error and the error is reported (risk parity under position limits has no exact solution in general)"})
    return out


def robust(inp: Inputs, cons: EngineConstraints, risk_aversion: float = 5.0, box_z: float = 0.0, ellipsoid_level: float = 0.0, cov_eps: float = 0.0, linear_cost: float = 0.0, **_) -> dict:
    """Robust mean-variance (module notes of :mod:`.robust`): a box of half-width ``box_z * se_i`` (``se_i`` the standard error of the sample mean, ``sd_i * sqrt(horizon / T)`` in horizon units) and/or the
    estimation ellipsoid ``Sigma / T`` at confidence ``ellipsoid_level``, and covariance inflation ``cov_eps``."""
    T = len(inp.returns)
    se = pd.Series(np.sqrt(np.diag(inp.cov.to_numpy()) / T * inp.horizon), index=inp.assets)
    delta = box_z * se.to_numpy() if box_z > 0 else 0.0
    omega, kappa = (None, 0.0)
    if ellipsoid_level > 0:
        omega, kappa = rob.estimation_ellipsoid(inp.cov.to_numpy(), T, ellipsoid_level)
        omega = omega * inp.horizon                                         # the horizon-scaled sample mean h*xbar has covariance h^2 Sigma_daily / T = h Sigma_h / T
    res = rob.robust_mean_variance(_objective(inp, risk_aversion, linear_cost), cons, delta=delta, kappa=kappa, omega=omega, cov_eps=cov_eps)
    sol = res["solution"]
    out = _pack("robust", inp, cons, sol.weights, sol.status, sol.reason, sol, risk_aversion=risk_aversion, linear_cost=linear_cost)
    out["details"] = {"box_z": box_z, "standard_error": se, "ellipsoid_level": ellipsoid_level, "kappa": kappa, "cov_eps": cov_eps, "iterations": res["iterations"], "converged": res["converged"],
                      "worst_case_return": None if res["worst_case"] is None else res["worst_case"]["value"], "nominal_return": None if res["worst_case"] is None else res["worst_case"]["nominal"],
                      "robust_objective": res["objective"]}
    return out


def uncertainty_aware(inp: Inputs, cons: EngineConstraints, risk_aversion: float = 5.0, z: float = 1.0, level: float = 0.0, linear_cost: float = 0.0, **_) -> dict:
    T = len(inp.returns)
    se = pd.Series(np.sqrt(np.diag(inp.cov.to_numpy()) / T * inp.horizon), index=inp.assets)
    res = rob.uncertainty_aware(_objective(inp, risk_aversion, linear_cost), cons, se=se, z=z, n_obs=T if level > 0 else None, level=level if level > 0 else None)
    sol = res["solution"]
    out = _pack("uncertainty_aware", inp, cons, sol.weights, sol.status, sol.reason, sol, risk_aversion=risk_aversion, linear_cost=linear_cost)
    out["details"] = {"standard_error": se, "z": z, "level": level, "delta": pd.Series(res["delta"], index=inp.assets), "kappa": res["kappa"], "worst_case_return": None if res["worst_case"] is None else res["worst_case"]["value"]}
    return out


def _scenario_method(kind: str, inp: Inputs, cons: EngineConstraints, alpha: float, return_weight: float, eps: float, max_scenarios: int, linear_cost: float, target_return: float | None, label: str) -> dict:
    R = dist.historical_scenarios(inp.returns, inp.horizon if kind in ("cvar", "dro_cvar") else 1)[-max_scenarios:]
    mu = inp.mu / inp.horizon if kind not in ("cvar", "dro_cvar") else inp.mu
    res = scen.solve_scenario(kind, R, inp.assets, cons, alpha=alpha, mu=mu if return_weight > 0 or target_return is not None else None, theta=return_weight, target_return=target_return, w0=inp.w0, linear_cost=linear_cost,
                              eps=eps)
    if res["status"] != "optimal":
        return _pack(label, inp, cons, None, res["status"], res.get("reason", ""), None, details={"infeasibility": res.get("infeasibility")})
    out = _pack(label, inp, cons, res["weights"], "optimal", "", None, linear_cost=linear_cost)
    out["residuals"] = res["residuals"]
    out["solver"] = res["solver"]
    d = {k: res[k] for k in ("cvar", "cdar", "max_drawdown", "expected_return") if k in res}
    unit = f"overlapping {inp.horizon}-day sums" if kind in ("cvar", "dro_cvar") else "daily returns in time order"
    d.update(alpha=alpha, scenarios=int(len(R)), scenario_unit=unit, lp_objective=res["lp_objective"])
    if kind == "dro_cvar":
        d.update(worst_case_cvar=res["worst_case_cvar"], eps=eps, cutting_plane_gap=res["cutting_plane_gap"])
    out["details"] = d
    return out


def cvar(inp, cons, alpha: float = 0.95, return_weight: float = 0.0, max_scenarios: int = 2500, linear_cost: float = 0.0, target_return: float | None = None, **_) -> dict:
    return _scenario_method("cvar", inp, cons, alpha, return_weight, 0.0, max_scenarios, linear_cost, target_return, "cvar")


def cdar(inp, cons, alpha: float = 0.95, return_weight: float = 0.0, max_scenarios: int = 1000, linear_cost: float = 0.0, target_return: float | None = None, **_) -> dict:
    return _scenario_method("cdar", inp, cons, alpha, return_weight, 0.0, max_scenarios, linear_cost, target_return, "cdar")


def maxdd(inp, cons, return_weight: float = 0.0, max_scenarios: int = 1000, linear_cost: float = 0.0, target_return: float | None = None, **_) -> dict:
    return _scenario_method("maxdd", inp, cons, 0.95, return_weight, 0.0, max_scenarios, linear_cost, target_return, "maxdd")


def dro_cvar(inp, cons, alpha: float = 0.95, eps: float = 0.001, return_weight: float = 0.0, max_scenarios: int = 1500, linear_cost: float = 0.0, **_) -> dict:
    return _scenario_method("dro_cvar", inp, cons, alpha, return_weight, eps, max_scenarios, linear_cost, None, "dro_cvar")


def distributional(inp: Inputs, cons: EngineConstraints, utility: str = "crra", param: float = 5.0, scenarios: str = "student_t_copula", n_scenarios: int = 4000, seed: int = 0, linear_cost: float = 0.0,
                   center: str = "inputs", density_model: str = "vol_scaled_normal", **_) -> dict:
    if scenarios == "historical":
        R = dist.historical_scenarios(inp.returns, inp.horizon)
        info = {"generator": f"historical overlapping {inp.horizon}-day sums", "n": int(len(R))}
    elif scenarios == "density_forecast":
        R, margins = dist.density_forecast_scenarios(inp.returns, inp.horizon, density_model, n_scenarios, seed)
        info = {"generator": f"predictive density of '{density_model}' (src/distributional) + Gaussian copula", "n": int(len(R)), "margins": margins}
    elif scenarios == "student_t_copula":
        R, margins = dist.student_t_copula_scenarios(inp.returns, inp.horizon, n_scenarios, seed)
        info = {"generator": "Student-t margins + Gaussian copula", "n": int(len(R)), "margins": margins}
    else:
        raise ValueError("scenarios must be historical, student_t_copula or density_forecast")
    if center not in ("inputs", "sample"):
        raise ValueError("center must be inputs or sample")
    if center == "inputs":                                                                  # the scenario means become the expected returns every other method sees; the shape of the distribution is kept
        R = R - R.mean(axis=0, keepdims=True) + inp.mu.to_numpy(dtype=float)[None, :]
    res = dist.expected_utility_weights(R, inp.assets, cons, utility=utility, param=param, w0=inp.w0, linear_cost=linear_cost)
    if res["weights"] is None:
        return _pack("distributional", inp, cons, None, res["status"], res.get("reason", ""), None)
    out = _pack("distributional", inp, cons, res["weights"], res["status"], "" if res["converged"] else "the SQP iteration did not converge", res["solution"], linear_cost=linear_cost)
    out["details"] = {"scenarios": info, **{k: res[k] for k in ("expected_utility", "certainty_equivalent", "iterations", "floor_scenarios", "mean_return", "volatility", "skewness")}, "utility": utility, "param": param}
    levels = (0.05, 0.25, 0.5, 0.75, 0.95)                                                  # the distribution the book was optimised against, for the research contracts (not displayed as a table)
    out["scenario_summary"] = {"levels": list(levels), "assets": list(inp.assets), "asset_quantiles": np.quantile(R, levels, axis=0).T.tolist(), "portfolio_quantiles": np.quantile(R @ res["weights"].to_numpy(), levels).tolist(),
                               "n": int(len(R)), "mean_retained": center == "sample"}
    return out


def regime(inp: Inputs, cons: EngineConstraints, mode: str = "mixture", n_states: int = 2, risk_aversion: float = 5.0, use_means: bool = False, seed: int = 0, linear_cost: float = 0.0, external_path=None, **_) -> dict:
    res = reg.regime_conditioned_weights(inp.returns, cons, n_states=n_states, mode=mode, risk_aversion=risk_aversion, horizon=inp.horizon, use_means=use_means, seed=seed, w0=inp.w0, linear_cost=linear_cost,
                                         external_path=external_path)
    if res["weights"] is None:
        return _pack("regime", inp, cons, None, res["status"], res.get("reason", ""), None)
    sol = res.get("solution")
    out = _pack("regime", inp, cons, res["weights"], res["status"], res.get("reason", ""), sol if mode != "blend" else None, risk_aversion=risk_aversion, linear_cost=linear_cost)
    out["details"] = {"mode": mode, "next_probabilities": res["next_probabilities"], "state_volatility_daily": res["state_vol"], "state_mean_daily": res["state_mean"], "transition": res["transition"],
                      "effective_observations": res["n_eff"], "filter_degenerate": res["degenerate"], "regime_books": {int(k): v for k, v in res["regime_weights"].items() if v is not None}, "uses_regime_means": use_means,
                      "regime_source": "external filtered path (real-time, from the regime lab)" if external_path is not None else "the engine's own hidden-Markov filter on the window",
                      "note": "filtered probabilities only (the window's own information); the regime-return link is an association"}
    return out


def model_uncertainty(inp: Inputs, cons: EngineConstraints, criterion: str = "maximin", risk_aversion: float = 5.0, cov_methods=("sample", "lw_constant_correlation", "ewma"), mu_methods=("zero", "bayes_stein"),
                      linear_cost: float = 0.0, **_) -> dict:
    """Candidate models = (covariance estimator x mean estimator) on the same window; allocate by ``criterion`` (:func:`.robust.model_uncertainty`). The candidate set is a modelling choice and is listed."""
    models, labels = [], []
    for cm in cov_methods:
        for mm in mu_methods:
            try:
                m = estimate_inputs(inp.returns, inp.horizon, cm, mm)
            except ValueError:
                continue
            models.append({"mu": m.mu, "cov": m.cov})
            labels.append(f"{cm} + {mm}")
    if len(models) < 2:
        raise ValueError("fewer than two candidate models could be estimated")
    res = rob.model_uncertainty(models, cons, risk_aversion=risk_aversion, criterion=criterion, w0=inp.w0, linear_cost=linear_cost)
    if res["status"] != "optimal":
        return _pack("model_uncertainty", inp, cons, None, res["status"], res.get("reason", ""), None)
    out = _pack("model_uncertainty", inp, cons, res["weights"], "optimal", "", res["solution"], risk_aversion=risk_aversion, linear_cost=linear_cost)
    out["details"] = {"criterion": criterion, "models": labels, "model_utilities": dict(zip(labels, [float(x) for x in res["model_utilities"]])), "model_optima": dict(zip(labels, [float(x) for x in res["model_optima"]])),
                      "regret": dict(zip(labels, [float(x) for x in res["regret"]])), "worst_case_utility": res["worst_case_utility"], "max_regret": res["max_regret"],
                      "model_weights_dual": None if "model_weights_dual" not in res else dict(zip(labels, [float(x) for x in res["model_weights_dual"]])), "duality_gap": res.get("duality_gap")}
    return out


METHODS = {"equal_weight": equal_weight, "inverse_vol": inverse_vol, "mean_variance": mean_variance, "min_variance": min_variance, "max_sharpe": frontier, "black_litterman": black_litterman,
           "bayesian": bayesian, "hrp": hrp, "herc": herc, "nco": nco, "risk_parity": risk_parity, "robust": robust, "uncertainty_aware": uncertainty_aware, "cvar": cvar, "cdar": cdar, "maxdd": maxdd,
           "dro_cvar": dro_cvar, "distributional": distributional, "regime": regime, "model_uncertainty": model_uncertainty}


def run(method: str, inp: Inputs, cons: EngineConstraints, **params) -> dict:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; the methods are {sorted(METHODS)}")
    return METHODS[method](inp, cons, **params)
