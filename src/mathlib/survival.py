"""Survival, competing risks, sensitivity to unobserved confounding and stochastic programming (MASTER_SPEC 17.8, 17.9, 17.7): Kaplan-Meier, Nelson-Aalen, Cox proportional hazards by Newton-Raphson on the partial
likelihood (Breslow ties), cumulative incidence under competing risks, the E-value and the omitted-variable-bias robustness value, an orthogonal-score demonstration, scenario stochastic programming (newsvendor, CVaR
portfolio by linear programming) and Gaussian chance constraints.

Assumptions
-----------
* Survival: right-censoring that is independent of the event time given the covariates (non-informative); the Kaplan-Meier and Aalen-Johansen estimators are nonparametric; Cox's model assumes the hazard ratio between
  covariate values is constant in time (proportional hazards) and log-linear in the covariates. Event times in a financial setting (default, drawdown breach, delisting) are rarely independent of the censoring
  mechanism: the demonstrations are on generated data.
* E-value (VanderWeele and Ding 2017): the minimum strength of association, on the risk-ratio scale, that an unmeasured confounder must have with both treatment and outcome, conditional on the measured covariates, to explain
  away an observed risk ratio RR >= 1: E = RR + sqrt(RR (RR - 1)) (for RR < 1 use 1/RR). Robustness value (Cinelli and Hazlett 2020): the partial R^2 an omitted variable would need with both treatment and outcome
  to bring the estimate to zero in a linear regression, RV = (sqrt(f^4 + 4 f^2) - f^2)/2 with f^2 = t^2/df. Both are *sensitivity* statements: they do not identify the effect.
* Stochastic programming: finite scenarios with known probabilities; the optimum is optimal for the scenarios, not for the true distribution (sample-average approximation). Chance constraints are evaluated under a
  Gaussian model for the returns; the result is only as good as that assumption (tails are not Gaussian).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.stats import chi2, norm, t as t_dist


def _check_surv(time, event, binary: bool = True):
    time, event = np.asarray(time, float), np.asarray(event, float)
    if time.ndim != 1 or event.shape != time.shape or len(time) < 5 or not np.all(np.isfinite(time)) or np.any(time < 0) or not np.all(np.isfinite(event)):
        raise ValueError("time and event must be equal-length vectors (at least 5 observations) with finite non-negative times")
    if binary and not np.all((event == 0) | (event == 1)):
        raise ValueError("event flags must be 0 (censored) or 1 (event): other values would act as case weights")
    if not binary and (np.any(event < 0) or np.any(event != np.round(event))):
        raise ValueError("cause codes must be whole numbers: 0 for censored, 1, 2, ... for the causes")
    return time, event


# ------------------------------------------------------------------------------------------------------------------------------------------ Kaplan-Meier, Nelson-Aalen
def kaplan_meier(time, event, alpha: float = 0.05) -> dict:
    """Product-limit estimator S(t) = prod_{t_i <= t} (1 - d_i/n_i) with Greenwood's variance and the log-log pointwise confidence interval."""
    time, event = _check_surv(time, event)
    event = event.astype(int)
    ts = np.unique(time[event == 1])
    n_risk = np.array([np.sum(time >= u) for u in ts], float)
    d = np.array([np.sum((time == u) & (event == 1)) for u in ts], float)
    S = np.cumprod(1 - d / n_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.cumsum(d / (n_risk * (n_risk - d)))
        se_ll = np.sqrt(gw) / np.abs(np.log(S))
    z = norm.ppf(1 - alpha / 2)
    with np.errstate(invalid="ignore", over="ignore"):
        lo = S ** np.exp(z * se_ll)
        hi = S ** np.exp(-z * se_ll)
    return {"times": ts, "survival": S, "n_risk": n_risk, "events": d, "greenwood_var": np.where(S > 0, S ** 2 * np.where(np.isfinite(gw), gw, 0.0), 0.0), "lower": np.where(np.isfinite(lo), lo, S), "upper": np.where(np.isfinite(hi), hi, S)}


def nelson_aalen(time, event) -> dict:
    """Cumulative hazard H(t) = sum d_i / n_i; exp(-H) approximates the survival function."""
    time, event = _check_surv(time, event)
    ts = np.unique(time[event.astype(int) == 1])
    n = np.array([np.sum(time >= u) for u in ts], float)
    d = np.array([np.sum((time == u) & (event.astype(int) == 1)) for u in ts], float)
    return {"times": ts, "cumulative_hazard": np.cumsum(d / n)}


def survival_at(km: dict, t: float) -> float:
    i = np.searchsorted(km["times"], t, side="right") - 1
    return 1.0 if i < 0 else float(km["survival"][i])


# ------------------------------------------------------------------------------------------------------------------------------------------ Cox
def _cox_terms(beta, time, event, X):
    """Breslow partial log-likelihood, gradient and Hessian."""
    eta = X @ beta
    w = np.exp(eta - eta.max())
    order = np.argsort(-time, kind="stable")                     # descending times: risk-set sums by cumulative sums over the sorted order
    t_s, w_s, X_s, e_s = time[order], w[order], X[order], event[order]
    S0 = np.cumsum(w_s)
    S1 = np.cumsum(w_s[:, None] * X_s, axis=0)
    S2 = np.cumsum(w_s[:, None, None] * X_s[:, :, None] * X_s[:, None, :], axis=0)
    # tied times share the risk set containing all of them: use the value at the last index of each tie block
    last = np.r_[t_s[1:] != t_s[:-1], True]
    idx = np.where(last)[0]
    block = np.cumsum(np.r_[0, last[:-1]])                        # block id per row
    S0b, S1b, S2b = S0[idx][block], S1[idx][block], S2[idx][block]
    ll = float(np.sum(e_s * ((eta[order] - eta.max()) - np.log(S0b))))
    grad = (e_s[:, None] * (X_s - S1b / S0b[:, None])).sum(0)
    hess = -(e_s[:, None, None] * (S2b / S0b[:, None, None] - (S1b / S0b[:, None])[:, :, None] * (S1b / S0b[:, None])[:, None, :])).sum(0)
    return ll, grad, hess


@checked_counts(positive=('max_iter',), whole=('max_iter',))
def cox_ph(time, event, X, max_iter: int = 50, tol: float = 1e-10) -> dict:
    """Cox proportional-hazards regression by Newton-Raphson on the Breslow partial likelihood (no baseline hazard needed for the coefficients). Returns coefficients, standard errors from the observed information,
    hazard ratios, Wald z, p-values, the log partial likelihood, the likelihood-ratio test against beta = 0, and the Breslow cumulative baseline hazard."""
    time, event = _check_surv(time, event)
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    if len(X) != len(time) or not np.all(np.isfinite(X)) or int(event.sum()) < 5:
        raise ValueError("X must match the number of observations and be finite; at least 5 events are needed")
    event = event.astype(float)
    p = X.shape[1]
    beta = np.zeros(p)
    ll0 = _cox_terms(beta, time, event, X)[0]
    for it in range(max_iter):
        ll, g, H = _cox_terms(beta, time, event, X)
        step = np.linalg.solve(-H, g)
        new = beta + step
        for _ in range(30):                                      # step halving keeps the likelihood increasing
            if _cox_terms(new, time, event, X)[0] >= ll - 1e-12:
                break
            step = step / 2
            new = beta + step
        beta = new
        if np.max(np.abs(step)) < tol:
            break
    ll, g, H = _cox_terms(beta, time, event, X)
    cov = np.linalg.inv(-H)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    lr = 2 * (ll - ll0)
    warnings = []
    sd = X.std(axis=0)                                                                      # separation is judged on the standardised scale (per standard deviation of each covariate), so that a covariate measured in small units does not trigger it
    if not np.all(np.isfinite(se)) or np.max(np.abs(beta) * sd) > 15 or np.max(se * sd) > 1e3 or it + 1 >= max_iter:
        warnings.append("The Cox fit did not converge to finite estimates: the partial likelihood is monotone in at least one coefficient (perfect or quasi-perfect separation: a covariate that orders the event times exactly), "
                        "so the coefficient and its standard error are not identified; do not read the numbers.")
    ts = np.unique(time[event == 1])
    eta = np.exp(X @ beta)
    base = np.cumsum([event[time == u].sum() / eta[time >= u].sum() for u in ts])
    return {"beta": beta, "se": se, "hazard_ratio": np.exp(beta), "z": z, "p_value": 2 * norm.sf(np.abs(z)), "loglik": ll, "loglik_null": ll0, "lr_stat": float(lr), "lr_p": float(chi2.sf(lr, p)),
            "iterations": it + 1, "warnings": warnings, "gradient_norm": float(np.abs(g).max()), "baseline_times": ts, "baseline_cumhaz": base, "covariance": cov}


def cox_partial_loglik_bruteforce(beta, time, event, X) -> float:
    """The Breslow partial log-likelihood by explicit loops (the reference for ``cox_ph``): sum over events of eta_i - log sum_{j: t_j >= t_i} exp(eta_j)."""
    beta, time, event, X = np.asarray(beta, float), np.asarray(time, float), np.asarray(event), np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    eta = X @ beta
    return float(sum(eta[i] - np.log(np.sum(np.exp(eta[time >= time[i]]))) for i in range(len(time)) if event[i]))


# ------------------------------------------------------------------------------------------------------------------------------------------ competing risks
def cumulative_incidence(time, cause) -> dict:
    """Aalen-Johansen cumulative incidence of each cause with censoring coded 0: CIF_k(t) = sum_{t_i <= t} S(t_i-) d_{k,i} / n_i, with S the Kaplan-Meier survival of 'any event'. CIFs plus S sum to one."""
    time, cause = _check_surv(time, cause, binary=False)
    cause = cause.astype(int)
    if not np.any(cause > 0):
        raise ValueError("no event: every cause code is 0 (censored); at least one observation must carry a cause 1, 2, ...")
    ts = np.unique(time[cause > 0])
    n = np.array([np.sum(time >= u) for u in ts], float)
    d_all = np.array([np.sum((time == u) & (cause > 0)) for u in ts], float)
    S_prev = np.concatenate([[1.0], np.cumprod(1 - d_all / n)[:-1]])
    causes = sorted(set(cause[cause > 0].tolist()))
    cif = {}
    for k in causes:
        dk = np.array([np.sum((time == u) & (cause == k)) for u in ts], float)
        cif[k] = np.cumsum(S_prev * dk / n)
    return {"times": ts, "cif": cif, "survival": np.cumprod(1 - d_all / n)}


def simulate_competing(n: int, lam1: float, lam2: float, censor_rate: float, seed: int = 0):
    """Constant cause-specific hazards lam1, lam2 and exponential censoring: returns (time, cause) with cause 0 = censored."""
    r = np.random.default_rng(seed)
    t1, t2 = r.exponential(1 / lam1, n), r.exponential(1 / lam2, n)
    c = r.exponential(1 / censor_rate, n) if censor_rate > 0 else np.full(n, np.inf)
    t = np.minimum.reduce([t1, t2, c])
    cause = np.where(t == c, 0, np.where(t1 < t2, 1, 2))
    return t, cause


def simulate_cox(n: int, beta, shape: float = 1.5, scale: float = 1.0, censor: float = 2.0, seed: int = 0):
    """Weibull baseline hazard h0(t) = (shape/scale)(t/scale)^(shape-1) times exp(x beta), x standard normal columns, uniform censoring on (0, censor): returns (time, event, X)."""
    r = np.random.default_rng(seed)
    beta = np.atleast_1d(np.asarray(beta, float))
    X = r.standard_normal((n, len(beta)))
    u = r.uniform(size=n)
    T = scale * (-np.log(u) / np.exp(X @ beta)) ** (1 / shape)
    C = r.uniform(0, censor, n)
    return np.minimum(T, C), (T <= C).astype(int), X


# ------------------------------------------------------------------------------------------------------------------------------------------ sensitivity to unobserved confounding
def e_value(rr: float, ci_limit: float | None = None) -> dict:
    """E-value for a risk ratio (VanderWeele and Ding 2017): RR + sqrt(RR(RR-1)) after inverting RR < 1; for the confidence limit closest to the null (``ci_limit``) the same formula, and 1 if the interval contains 1."""
    if rr <= 0:
        raise ValueError("a risk ratio must be positive")
    f = lambda x: (x + np.sqrt(x * (x - 1))) if x >= 1 else (1 / x + np.sqrt(1 / x * (1 / x - 1)))  # noqa: E731
    out = {"rr": float(rr), "e_value": float(f(rr))}
    if ci_limit is not None:
        if ci_limit <= 0:
            raise ValueError("a confidence limit must be positive")
        if (rr >= 1 and ci_limit > rr) or (rr < 1 and ci_limit < rr):
            raise ValueError("the confidence limit closest to the null cannot lie beyond the estimate: for a risk ratio above 1 give the lower limit (at most the estimate), below 1 the upper limit (at least the estimate)")
        out["ci_limit"] = float(ci_limit)
        out["e_value_ci"] = 1.0 if (rr >= 1 and ci_limit <= 1) or (rr < 1 and ci_limit >= 1) else float(f(ci_limit))
    return out


def rr_from_odds_or_hazard_ratio(ratio: float, rare: bool = True, common_outcome: bool = False, kind: str = "hazard") -> float:
    """Approximate risk ratio from an odds ratio or a hazard ratio (VanderWeele and Ding 2017). For a *rare* outcome (about 15% or less) RR ~ OR ~ HR. For a *common* outcome (``common_outcome=True``):
    an odds ratio gives RR ~ sqrt(OR) (``kind='odds'``), a hazard ratio gives RR ~ (1 - 0.5^sqrt(HR)) / (1 - 0.5^sqrt(1/HR)) (``kind='hazard'``, the default). The two are different conversions: pass the right ``kind``."""
    if ratio <= 0:
        raise ValueError("a ratio must be positive")
    if kind not in ("odds", "hazard"):
        raise ValueError("kind must be 'odds' or 'hazard'")
    if not common_outcome:
        return float(ratio)
    if kind == "odds":
        return float(np.sqrt(ratio))
    return float((1 - 0.5 ** np.sqrt(ratio)) / (1 - 0.5 ** np.sqrt(1 / ratio)))


def robustness_value(t_stat: float, df: int, q: float = 1.0, alpha: float | None = None) -> float:
    """Cinelli-Hazlett robustness value: the partial R^2 that an omitted variable would need with both treatment and outcome to reduce the estimate by the fraction q (q = 1: to zero).

    Without ``alpha``: RV_q = (sqrt(f^4 + 4 f^2) - f^2)/2 with f = q |t|/sqrt(df). With ``alpha``, the value that also makes the estimate statistically insignificant at that level, following the sensemakr
    ``robustness_value`` definition (R/sensitivity_stats.R, read 2026-12-03): f_q = q|t|/sqrt(df), f_crit = t*_{alpha, df-1}/sqrt(df-1), f_qa = f_q - f_crit; 0 if f_qa <= 0; the *extreme* value
    (f_q^2 - f_crit^2)/(1 + f_q^2) when f_q > 1/f_crit (the significance constraint is not binding); otherwise 2/(1 + sqrt(1 + 4/f_qa^2)).
    """
    if df < 2:
        raise ValueError("df must be at least 2")
    fq = q * abs(t_stat) / np.sqrt(df)
    if alpha is None:
        return float(0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2))
    fcrit = t_dist.ppf(1 - alpha / 2, df - 1) / np.sqrt(df - 1)
    fqa = fq - fcrit
    if fqa <= 0:
        return 0.0
    if fq > 1 / fcrit:
        return float((fq ** 2 - fcrit ** 2) / (1 + fq ** 2))
    return float(2 / (1 + np.sqrt(1 + 4 / fqa ** 2)))


def ovb_bias(se_short: float, df_short: int, r2_y: float, r2_d: float) -> float:
    """Absolute omitted-variable bias of the treatment coefficient (Cinelli and Hazlett 2020): |beta_short - beta_long| = se_short sqrt(df_short R2_{Y~Z|D,X} R2_{D~Z|X} / (1 - R2_{D~Z|X})), an exact in-sample identity (checked in the tests)."""
    if not (0 <= r2_y <= 1 and 0 <= r2_d < 1):
        raise ValueError("partial R^2 values must lie in [0, 1) (and [0, 1] for the outcome)")
    return float(se_short * np.sqrt(df_short * r2_y * r2_d / (1 - r2_d)))


def partial_r2(y, d, Z) -> float:
    """Partial R^2 of d in the regression of y on (1, d, Z): t^2/(t^2 + df)."""
    y, d = np.asarray(y, float), np.asarray(d, float)
    Z = np.asarray(Z, float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    A = np.column_stack([np.ones(len(y)), d, Z])
    beta, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    df = len(y) - A.shape[1]
    s2 = resid @ resid / df
    se = np.sqrt(s2 * np.linalg.inv(A.T @ A)[1, 1])
    t = beta[1] / se
    return float(t ** 2 / (t ** 2 + df))


def ols_t(y, d, Z=None) -> dict:
    """Coefficient, standard error, t-statistic and residual degrees of freedom of d in the regression of y on (1, d, Z)."""
    y, d = np.asarray(y, float), np.asarray(d, float)
    cols = [np.ones(len(y)), d] + ([] if Z is None else [np.asarray(Z, float)[:, None] if np.ndim(Z) == 1 else np.asarray(Z, float)])
    A = np.column_stack(cols)
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - A @ beta
    df = len(y) - A.shape[1]
    se = np.sqrt(resid @ resid / df * np.linalg.inv(A.T @ A)[1, 1])
    return {"coef": float(beta[1]), "se": float(se), "t": float(beta[1] / se), "df": int(df)}


# ------------------------------------------------------------------------------------------------------------------------------------------ stochastic programming
def newsvendor_lp(demand, prob, cost: float, price: float, salvage: float = 0.0) -> dict:
    """Two-stage newsvendor over scenarios by linear programming: choose x (first stage) to maximise -c x + sum_k pi_k (p y_k + s (x - y_k)) with sales y_k <= min(x, d_k). Compare ``critical_fractile``."""
    d, pi = np.asarray(demand, float), np.asarray(prob, float)
    K = len(d)
    if K < 2 or abs(pi.sum() - 1) > 1e-9 or np.any(pi < 0) or not (price > cost > salvage >= 0):
        raise ValueError("need at least two scenarios with probabilities summing to 1 and price > cost > salvage >= 0")
    c = np.concatenate([[cost - salvage], -(price - salvage) * pi])               # minimise (c - s) x - (p - s) sum pi_k y_k  (s sum pi (x) is constant in the constants)
    A = np.zeros((K, K + 1))
    A[:, 0] = -1.0
    A[np.arange(K), 1 + np.arange(K)] = 1.0                                       # y_k - x <= 0
    res = linprog(c, A_ub=A, b_ub=np.zeros(K), bounds=[(0, None)] + [(0, dk) for dk in d], method="highs")
    if res.status != 0:
        raise ValueError(f"the programme did not solve: {res.message}")
    x = float(res.x[0])
    y = res.x[1:]
    profit = float(-cost * x + np.sum(pi * (price * y + salvage * (x - y))))
    return {"order": x, "expected_profit": profit, "sales": y}


def critical_fractile(demand, prob, cost: float, price: float, salvage: float = 0.0) -> float:
    """The newsvendor optimum for a discrete demand: the smallest demand value d with P(D <= d) >= (p - c)/(p - s)."""
    d, pi = np.asarray(demand, float), np.asarray(prob, float)
    order = np.argsort(d)
    cum = np.cumsum(pi[order])
    ratio = (price - cost) / (price - salvage)
    return float(d[order][np.searchsorted(cum, ratio - 1e-12)])


def empirical_cvar(losses, alpha: float, prob=None) -> float:
    """CVaR_alpha of scenario losses: the probability-weighted mean of the worst (1 - alpha) tail (with fractional weight on the boundary scenario)."""
    l = np.asarray(losses, float)
    p = np.full(len(l), 1 / len(l)) if prob is None else np.asarray(prob, float)
    order = np.argsort(-l)
    l, p = l[order], p[order]
    tail = 1 - alpha
    cum = np.cumsum(p)
    w = np.clip(tail - (cum - p), 0, p)
    return float((w * l).sum() / tail)


def cvar_portfolio_lp(returns, alpha: float = 0.95, target_return: float | None = None, long_only: bool = True) -> dict:
    """Minimise the CVaR_alpha of the portfolio loss -w'r over scenarios (Rockafellar and Uryasev 2000): min zeta + sum_k pi_k u_k / (1 - alpha), u_k >= -w'r_k - zeta, u_k >= 0, sum w = 1, optional mean-return floor."""
    R = np.asarray(returns, float)
    K, n = R.shape
    if K < 20 or n < 2 or not 0.5 <= alpha < 1 or not np.all(np.isfinite(R)):
        raise ValueError("need at least 20 finite scenarios of at least 2 assets and alpha in [0.5, 1)")
    pi = np.full(K, 1 / K)
    c = np.concatenate([np.zeros(n), [1.0], pi / (1 - alpha)])
    A = np.hstack([-R, -np.ones((K, 1)), -np.eye(K)])                              # -w'r_k - zeta - u_k <= 0
    b = np.zeros(K)
    if target_return is not None:
        A = np.vstack([A, np.concatenate([-R.mean(0), [0.0], np.zeros(K)])])
        b = np.concatenate([b, [-target_return]])
    Aeq = np.concatenate([np.ones(n), [0.0], np.zeros(K)])[None]
    bounds = [(0 if long_only else None, None)] * n + [(None, None)] + [(0, None)] * K
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[1.0], bounds=bounds, method="highs")
    if res.status != 0:
        raise ValueError(f"the programme did not solve ({res.message}); the return floor may be infeasible")
    w = res.x[:n]
    return {"weights": w, "cvar": float(res.fun), "var": float(res.x[n]), "cvar_check": empirical_cvar(-R @ w, alpha), "mean_return": float(R.mean(0) @ w)}


def gaussian_chance_portfolio(mu, cov, loss_limit: float, eps: float, long_only: bool = True) -> dict:
    """Maximise mu'w subject to the Gaussian chance constraint P(-w'r > L) <= eps, i.e. -mu'w + z_{1-eps} sqrt(w'Sw) <= L, sum w <= 1 (the rest in cash at zero), w >= 0."""
    mu, cov = np.asarray(mu, float), np.asarray(cov, float)
    n = len(mu)
    if cov.shape != (n, n) or not 0 < eps < 0.5 or loss_limit <= 0 or np.linalg.eigvalsh(cov).min() < -1e-12:
        raise ValueError("cov must be a PSD n x n matrix; eps in (0, 0.5); the loss limit positive")
    z = norm.ppf(1 - eps)
    if long_only and mu.max() <= 0:                                           # nothing to gain from risk: all cash (at mu = 0 the objective is flat and every feasible weight ties)
        return {"weights": np.zeros(n), "expected_return": 0.0, "var_limit_lhs": float(-0.0), "z": float(z), "cash": 1.0, "degenerate": "no asset has a positive mean return: the optimum is all cash (ties at zero mean)"}
    if n == 1 and long_only:                                                  # closed form: w <= L/(z sigma - mu), w <= 1
        sd = float(np.sqrt(cov[0, 0]))
        w1 = 1.0 if z * sd <= mu[0] else min(1.0, loss_limit / (z * sd - mu[0]))
        return {"weights": np.array([w1]), "expected_return": float(mu[0] * w1), "var_limit_lhs": float(-mu[0] * w1 + z * sd * w1), "z": float(z), "cash": float(1 - w1), "degenerate": None}
    scale = float(np.max(np.abs(mu))) or 1.0                                   # a rescaled objective: SLSQP's tolerances otherwise stop at the start when the means are tiny
    cons = [{"type": "ineq", "fun": lambda w: loss_limit + mu @ w - z * np.sqrt(w @ cov @ w + 1e-18)}, {"type": "ineq", "fun": lambda w: 1.0 - w.sum()}]
    best = None
    for w0 in (np.full(n, 0.5 / n), np.full(n, 1e-3)):
        r = minimize(lambda w: -(mu / scale) @ w, w0, constraints=cons, bounds=[(0, 1) if long_only else (-1, 1)] * n, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise ValueError("the chance-constrained programme did not solve")
    w = best.x
    return {"weights": w, "expected_return": float(mu @ w), "var_limit_lhs": float(-mu @ w + z * np.sqrt(w @ cov @ w)), "z": float(z), "cash": float(1 - w.sum()), "degenerate": None}
