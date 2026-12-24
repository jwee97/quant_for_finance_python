"""Robust, uncertainty-aware and model-uncertainty allocation (MASTER_SPEC section 18: robust optimisation, uncertainty-aware construction, model uncertainty).

**Uncertainty sets for the expected return.**  The worst expected return of weights ``w`` when ``mu`` is only known to lie in ``mu_hat + B + E`` with the box ``B = {|d_i| <= delta_i}`` and the ellipsoid
``E = {e : e' Omega^-1 e <= kappa^2}`` (a Minkowski sum) is the support function

    min_(mu in set) w'mu = w'mu_hat - delta'|w| - kappa sqrt(w' Omega w),

attained at ``mu* = mu_hat - delta * sign(w) - kappa Omega w / sqrt(w'Omega w)`` (:func:`worst_case_return`, which the tests check against random points of the set). The robust problem

    max_w  w'mu_hat - delta'|w| - kappa sqrt(w'Omega w) - (lambda/2) w'Sigma w - costs

is a second-order cone programme. The box term is linear in ``|w|`` and enters :func:`.core.solve` as a holding penalty; the ellipsoid term is handled by a majorise-minimise iteration that is exact for
this convex problem: ``sqrt(x) = min_(theta > 0) (x / (2 theta) + theta / 2)`` with equality at ``theta = sqrt(x)``, so for ``theta_k = sqrt(w_k' Omega w_k)`` each step is the convex QP with the extra
quadratic term ``(kappa / (2 theta_k)) w'Omega w``, the objective improves monotonically, and a fixed point satisfies the KKT conditions of the cone programme (the tests compare it with an independent
smooth solve of the epigraph form). ``kappa = 0``, ``delta = 0`` is mean-variance.

**Estimation-error sets** (:func:`estimation_ellipsoid`): the sample mean of ``T`` independent returns with covariance ``Sigma`` has covariance ``Sigma / T``, so ``(mu_hat - mu)' (Sigma/T)^-1 (mu_hat - mu)`` is
chi-squared with ``N`` degrees of freedom under normality and ``kappa = sqrt(chi2_N(level))`` is a confidence ellipsoid for ``mu``; its coverage is checked by simulation (Wilson interval). The assumption (i.i.d.
normal returns) is false for markets; the ellipsoid is a calibrated *statement about sampling error*, not about the future.

**Covariance uncertainty** (:func:`inflated_covariance`): for a long-only book the worst case of ``w'Sigma w`` over the entrywise box ``|Sigma_ij - S0_ij| <= eps |S0_ij|`` is ``w'(S0 + eps |S0|) w``
because every product ``w_i w_j`` is non-negative; the matrix attaining it need not be positive semi-definite, so this is a *relaxation* (an upper bound over the box, possibly conservative). It is refused
for books that may be short.

**Model uncertainty** (:func:`model_uncertainty`): ``K`` candidate models ``(mu_m, Sigma_m)`` with prior weights ``p_m``. ``average`` maximises the probability-weighted utility (Bayesian model
averaging: the mixture has mean ``sum p_m mu_m`` and second moment ``sum p_m (Sigma_m + mu_m mu_m')``); ``maximin`` maximises the worst model's utility; ``minimax_regret`` minimises the worst regret
``max_m U_m(w_m*) - U_m(w)``. Utilities are concave in ``w`` and linear in the model weights, so maximin is ``min_p max_w sum_m p_m U_m(w)`` (a saddle point): the outer problem over the simplex is convex with
gradient ``U_m(w*(p))`` (envelope theorem), solved here by SLSQP on the simplex with exact inner QPs, and reported with the duality gap
(the dual value ``g(p)`` against the worst model's utility of the final weights; zero at a saddle point). Equalisation of the utilities of the models that carry weight is the checkable signature.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from .core import EngineConstraints, Objective, Solution, solve, utility_parts


def estimation_ellipsoid(cov, n_obs: int, level: float = 0.95) -> tuple[np.ndarray, float]:
    """``(Omega, kappa)`` with ``Omega = Sigma / T`` and ``kappa = sqrt(chi2.ppf(level, N))``: the confidence ellipsoid of the sample mean of ``T`` i.i.d. normal returns."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if n_obs < 2:
        raise ValueError("need at least two observations")
    S = np.asarray(cov, dtype=float)
    return S / float(n_obs), float(np.sqrt(stats.chi2.ppf(level, S.shape[0])))


def worst_case_return(w, mu, delta=None, kappa: float = 0.0, omega=None) -> dict:
    """``w'mu - delta'|w| - kappa sqrt(w'Omega w)`` and the adversarial ``mu*`` that attains it."""
    w, m = np.asarray(w, dtype=float), np.asarray(mu, dtype=float)
    d = np.zeros_like(w) if delta is None else (np.full_like(w, float(delta)) if np.isscalar(delta) else np.asarray(delta, dtype=float))
    adv = m - d * np.sign(w)
    norm = 0.0
    if kappa > 0 and omega is not None:
        Om = np.asarray(omega, dtype=float)
        norm = float(np.sqrt(max(w @ Om @ w, 0.0)))
        if norm > 0:
            adv = adv - kappa * (Om @ w) / norm
    return {"value": float(w @ m - d @ np.abs(w) - kappa * norm), "adversary": adv, "nominal": float(w @ m)}


def inflated_covariance(cov, eps: float, lower_bounds=None) -> np.ndarray:
    """``S0 + eps |S0|`` (entrywise absolute value): the worst case of ``w'Sigma w`` over the box ``|Sigma_ij - S0_ij| <= eps |S0_ij|`` for ``w >= 0``. Refused when a name may be short, and when the
    inflated matrix is not positive semi-definite (the relaxation would then not be a convex problem)."""
    S0 = np.asarray(cov, dtype=float)
    if eps < 0:
        raise ValueError("the covariance uncertainty eps is not negative")
    if lower_bounds is not None and (np.asarray(lower_bounds, dtype=float) < 0).any():
        raise ValueError("covariance uncertainty on entries is bounded for long-only books only (a short position makes w_i w_j negative and the worst case non-convex)")
    out = S0 + eps * np.abs(S0)
    if np.linalg.eigvalsh((out + out.T) / 2.0).min() < -1e-12 * max(np.abs(out).max(), 1.0):
        raise ValueError("the inflated covariance is not positive semi-definite; use a smaller eps")
    return (out + out.T) / 2.0


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def robust_mean_variance(obj: Objective, cons: EngineConstraints | None = None, *, delta=0.0, kappa: float = 0.0, omega=None, cov_eps: float = 0.0, max_iter: int = 200,
                         tol: float = 1e-11) -> dict:
    """Solve ``max U(w) - delta'|w| - kappa sqrt(w'Omega w)`` (see the module notes). Returns the :class:`Solution` of the last quadratic programme as ``solution`` (its KKT certificate is the cone
    programme's KKT at a fixed point), the number of majorise-minimise steps, ``converged`` and the worst-case return and its adversary."""
    assets = list(obj.cov.columns)
    n = len(assets)
    if kappa < 0:
        raise ValueError("kappa is not negative")
    if kappa > 0 and omega is None:
        raise ValueError("an ellipsoidal uncertainty set needs omega")
    if kappa > 0 and obj.risk_aversion <= 0:
        raise ValueError("the ellipsoidal term is folded into the risk term and needs risk_aversion > 0")
    cons = cons or EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None)
    base_cov = obj.cov
    if cov_eps > 0:
        base_cov = pd.DataFrame(inflated_covariance(obj.cov.to_numpy(), cov_eps, cons.lower_vec(assets)), index=assets, columns=assets)
    d_vec = obj.vec("holding_penalty", assets) + (np.full(n, float(delta)) if np.isscalar(delta) else np.asarray(delta, dtype=float))
    work = replace(obj, cov=base_cov, holding_penalty=pd.Series(d_vec, index=assets))
    sol = solve(work, cons)
    if sol.status != "optimal" or kappa == 0.0:
        wc = None if sol.weights is None else worst_case_return(sol.weights.to_numpy(), obj.mu.reindex(assets).fillna(0.0).to_numpy() if obj.mu is not None else np.zeros(n), d_vec, 0.0, None)
        return {"solution": sol, "iterations": 1, "converged": sol.status == "optimal", "worst_case": wc, "objective": None if sol.weights is None else _robust_value(sol.weights.to_numpy(), obj, base_cov, d_vec, 0.0, None)}
    Om = np.asarray(omega, dtype=float)
    Om = (Om + Om.T) / 2.0
    cov_np = base_cov.to_numpy(dtype=float)
    w = sol.weights.to_numpy()
    last = _robust_value(w, obj, base_cov, d_vec, kappa, Om)
    converged = False
    for it in range(1, max_iter + 1):
        theta = max(float(np.sqrt(max(w @ Om @ w, 0.0))), 1e-9)
        eff = pd.DataFrame(cov_np + kappa / (obj.risk_aversion * theta) * Om, index=assets, columns=assets)
        nxt = solve(replace(work, cov=eff), cons)
        if nxt.status != "optimal":
            return {"solution": nxt, "iterations": it, "converged": False, "worst_case": None, "objective": None}
        w_new = nxt.weights.to_numpy()
        val = _robust_value(w_new, obj, base_cov, d_vec, kappa, Om)
        step = float(np.abs(w_new - w).max())
        w, sol = w_new, nxt
        if abs(val - last) <= tol * (1.0 + abs(val)) and step < 1e-8:
            last, converged = val, True
            break
        last = val
    mu_np = obj.mu.reindex(assets).fillna(0.0).to_numpy() if obj.mu is not None else np.zeros(n)
    return {"solution": sol, "iterations": it, "converged": converged, "worst_case": worst_case_return(w, mu_np, d_vec, kappa, Om), "objective": last,
            "fixed_point_gap": float(abs(np.sqrt(max(w @ Om @ w, 0.0)) - theta))}


def _robust_value(w, obj: Objective, cov: pd.DataFrame, delta_vec, kappa: float, omega) -> float:
    """The robust utility ``U(w) - delta'|w| - kappa sqrt(w'Omega w)`` (``U`` with the (possibly inflated) covariance; ``delta`` already included once, not twice)."""
    assets = list(obj.cov.columns)
    base = replace(obj, cov=cov, holding_penalty=pd.Series(delta_vec, index=assets))
    w0 = np.zeros(len(assets)) if obj.w0 is None else obj.w0.reindex(assets).fillna(0.0).to_numpy()
    u = utility_parts(w, base, w0, assets)["utility"]
    if kappa > 0 and omega is not None:
        u -= kappa * float(np.sqrt(max(w @ np.asarray(omega) @ w, 0.0)))
    return float(u)


# ------------------------------------------------------------------------------------------------------------------------------------------------
# uncertainty-aware construction
# ------------------------------------------------------------------------------------------------------------------------------------------------
def uncertainty_aware(obj: Objective, cons: EngineConstraints | None, *, se=None, z: float = 1.0, n_obs: int | None = None, level: float | None = None, cov_eps: float = 0.0) -> dict:
    """Allocation that charges for the estimation error of the expected return: a box of half-width ``z * se_i`` around each forecast (``se`` per name: the standard error of the forecast, e.g. the
    forecast error scale over the square root of the sample size, or a model's posterior standard deviation) and/or the estimation-error ellipsoid ``Sigma / n_obs`` at confidence ``level``.
    ``z = 0`` with no ellipsoid is plain mean-variance. A name with a larger standard error is penalised more, and a name with ``se = inf`` is not held (its penalty exceeds any finite forecast)."""
    assets = list(obj.cov.columns)
    n = len(assets)
    delta = np.zeros(n)
    if se is not None:
        s = se.reindex(assets).to_numpy(dtype=float) if isinstance(se, pd.Series) else np.asarray(se, dtype=float)
        if (s < 0).any() or np.isnan(s).any():
            raise ValueError("standard errors are not negative and not missing")
        delta = z * np.where(np.isfinite(s), s, 1e6)
    kappa, omega = 0.0, None
    if level is not None:
        if n_obs is None:
            raise ValueError("the estimation-error ellipsoid needs the number of observations")
        omega, kappa = estimation_ellipsoid(obj.cov.to_numpy(), n_obs, level)
    out = robust_mean_variance(obj, cons, delta=delta, kappa=kappa, omega=omega, cov_eps=cov_eps)
    out["delta"] = delta
    out["kappa"] = kappa
    return out


def parameter_uncertainty_report(w, mu_draws, cov_draws, risk_aversion: float) -> dict:
    """The distribution of what weights ``w`` deliver across draws of the parameters (a Bayesian posterior, a bootstrap): expected utility, its quantiles, the Sharpe ratio, the probability that the
    expected return is negative. A description of *parameter* uncertainty only: the returns themselves are not simulated here."""
    w = np.asarray(w, dtype=float)
    mu_d, cov_d = np.asarray(mu_draws, dtype=float), np.asarray(cov_draws, dtype=float)
    ret = mu_d @ w
    var = np.einsum("i,kij,j->k", w, cov_d, w)
    util = ret - 0.5 * risk_aversion * var
    sharpe = ret / np.sqrt(np.maximum(var, 1e-18))
    q = lambda v: {str(p): float(np.quantile(v, p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)}   # noqa: E731
    return {"n_draws": int(len(ret)), "utility_mean": float(util.mean()), "utility_quantiles": q(util), "sharpe_quantiles": q(sharpe), "prob_negative_expected_return": float((ret < 0).mean()),
            "return_quantiles": q(ret)}


# ------------------------------------------------------------------------------------------------------------------------------------------------
# model uncertainty
# ------------------------------------------------------------------------------------------------------------------------------------------------
def _mixture(models: list, p: np.ndarray, assets) -> tuple[pd.Series, pd.DataFrame]:
    mu = sum(pm * m["mu"].reindex(assets).to_numpy(dtype=float) for pm, m in zip(p, models))
    cov = sum(pm * m["cov"].reindex(index=assets, columns=assets).to_numpy(dtype=float) for pm, m in zip(p, models))
    return pd.Series(mu, index=assets), pd.DataFrame(cov, index=assets, columns=assets)


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def model_uncertainty(models: list, cons: EngineConstraints | None = None, *, risk_aversion: float = 5.0, probabilities=None, criterion: str = "maximin", w0: pd.Series | None = None,
                      linear_cost: float = 0.0, max_iter: int = 400, tol: float = 1e-10) -> dict:
    """Allocate across ``K`` models ``{'name', 'mu', 'cov'}``.

    ``average`` -- probability-weighted utility (the mixture: mean ``sum p mu_m``, covariance ``sum p Sigma_m``; the between-model spread of the means is NOT added to the variance here because the
    utility is linear in the model weights: the average of the model utilities equals the utility of the averaged moments).
    ``maximin`` -- ``max_w min_m U_m(w)``; ``minimax_regret`` -- ``min_w max_m (U_m* - U_m(w))``.
    The two robust criteria are solved through their saddle-point dual over the simplex of model weights."""
    if criterion not in ("average", "maximin", "minimax_regret"):
        raise ValueError("criterion must be average, maximin or minimax_regret")
    K = len(models)
    if K < 1:
        raise ValueError("at least one model")
    assets = list(models[0]["cov"].columns)
    pr = np.full(K, 1.0 / K) if probabilities is None else np.asarray(probabilities, dtype=float)
    if len(pr) != K or (pr < 0).any() or abs(pr.sum() - 1.0) > 1e-9:
        raise ValueError("probabilities must be K non-negative numbers summing to one")
    cons = cons or EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None)
    w0v = pd.Series(0.0, index=assets) if w0 is None else w0
    objs = [Objective(cov=m["cov"], mu=m["mu"], risk_aversion=risk_aversion, w0=w0v, linear_cost=linear_cost) for m in models]
    w0a = w0v.reindex(assets).fillna(0.0).to_numpy()

    def util(w, k):
        return utility_parts(w, objs[k], w0a, assets)["utility"]

    best = [solve(o, cons) for o in objs]
    if any(b.status != "optimal" for b in best):
        bad = next(b for b in best if b.status != "optimal")
        return {"status": bad.status, "reason": bad.reason, "solution": bad}
    star = np.array([b.utility for b in best])
    shift = star if criterion == "minimax_regret" else np.zeros(K)

    def inner(p):
        mu, cov = _mixture(models, p, assets)
        s = solve(Objective(cov=cov, mu=mu, risk_aversion=risk_aversion, w0=w0v, linear_cost=linear_cost), cons)
        return s

    if criterion == "average":
        s = inner(pr)
        w = s.weights
        u_models = np.array([util(w.to_numpy(), k) for k in range(K)])
        return {"status": s.status, "weights": w, "model_utilities": u_models, "model_optima": star, "regret": star - u_models, "worst_case_utility": float(u_models.min()), "max_regret": float((star - u_models).max()),
                "probabilities": pr, "iterations": 1, "duality_gap": 0.0, "solution": s}
    # saddle point: min over the simplex of g(p) = max_w sum_m p_m (U_m(w) - shift_m); g is convex and, because the inner problem has a unique solution, differentiable with gradient
    # U_m(w*(p)) - shift_m (envelope theorem). SLSQP on K <= 8 variables with exact inner quadratic programmes.
    from scipy.optimize import minimize

    cache: dict = {}

    def at(p):
        key = np.round(p, 14).tobytes()
        if key not in cache:
            s = inner(np.clip(p, 0.0, None) / max(np.clip(p, 0.0, None).sum(), 1e-300))
            if s.status != "optimal":
                raise ValueError(s.reason or "the inner quadratic programme failed")
            u = np.array([util(s.weights.to_numpy(), k) for k in range(K)]) - shift
            cache[key] = (s, u, float(np.clip(p, 0.0, None) @ u / max(np.clip(p, 0.0, None).sum(), 1e-300)))
        return cache[key]

    p0 = np.full(K, 1.0 / K)
    try:
        res = minimize(lambda p: at(p)[2], p0, jac=lambda p: at(p)[1], bounds=[(0.0, 1.0)] * K, constraints=[{"type": "eq", "fun": lambda p: p.sum() - 1.0, "jac": lambda p: np.ones(K)}],
                       method="SLSQP", options={"maxiter": max_iter, "ftol": tol})
    except ValueError as error:
        return {"status": "failed", "reason": str(error), "solution": None}
    best_p = np.clip(res.x, 0.0, None)
    best_p = best_p / best_p.sum()
    s, u, g = at(best_p)
    w = s.weights
    u_models = u + shift
    worst_primal = float(u.min())
    return {"status": "optimal", "weights": w, "model_utilities": u_models, "model_optima": star, "regret": star - u_models, "worst_case_utility": float(u_models.min()), "max_regret": float((star - u_models).max()),
            "probabilities": pr, "model_weights_dual": best_p, "iterations": int(res.nit), "dual_value": float(g), "primal_value": worst_primal, "duality_gap": float(g - worst_primal), "solution": s,
            "criterion": criterion}
