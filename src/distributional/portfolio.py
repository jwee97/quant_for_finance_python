"""Distributional portfolio optimisation (S10.0.16) and feeding forecast distributions to the portfolio decision engine (S10.0.18).

From forecasts to scenarios: ``scenarios_from_forecasts`` draws joint scenarios of the next-period returns of ``d`` assets from their MARGINAL predictive distributions (one ``Predictive`` row per asset) joined by a
Gaussian copula with a correlation matrix (``Z ~ N(0, R)``, ``x_j = F_j^{-1}(Phi(Z_j))``; Sklar). The margins carry skew and tails, the copula carries linear dependence only: tail dependence is NOT modelled
(a Gaussian copula has none), which understates joint crashes, and the payload says so. When the marginal forecast is a pool of ensemble members (``ensemble.linear_pool``) the scenarios integrate the members'
disagreement: the epistemic uncertainty enters the decision through the fatter margins rather than through a separate heuristic.

Decision rules on the scenarios (long-only, fully invested, per-asset cap; the platform's own limits object is used where it exists):

``cvar``              maximise ``mu'w - kappa CVaR_alpha(w)`` over the DE-MEANED scenarios (Rockafellar and Uryasev 2000): this is ``ml.portfolio_alloc._cvar_lp`` itself (not re-implemented), called with a
                      ``Limits`` / ``AllocConfig``. ``kappa = risk_aversion / 2`` in that module's convention.
``utility``           maximise ``mean_k u(1 + s_k'w)`` with ``u`` the CRRA utility ``((1 + r)^(1 - g) - 1) / (1 - g)`` (``g = 1``: log) or the exponential ``-exp(-a r)``, SLSQP from several starts. Scenario losses of
                      100% or more are floored (a CRRA book cannot lose more than everything: the floor is reported).
``mean_variance``     the POINT-FORECAST rule: only the mean and covariance of the scenarios (or of a point forecast and a covariance estimate) are used: ``ml.portfolio_alloc._solve``.

``compare_point_and_distribution`` is the simulated-truth study: when does using the whole distribution change the decision, and does it help? It draws a large sample from the TRUE joint law and evaluates each
book there. When the truth is Gaussian the two rules give the same book up to estimation noise; when an asset has the same mean and variance as another but a crash tail, mean-variance cannot tell them apart and the
distributional rules can. Both outcomes are reported, including the finite-sample cost of estimating a tail: with few training observations the distribution-aware book can lose.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ..ml import portfolio_alloc as pa
from . import scoring as sc
from .predictive import Predictive

MAX_ASSETS = 25
MAX_SCENARIOS = 20000


def nearest_correlation(R) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or not np.isfinite(R).all() or not np.allclose(R, R.T, atol=1e-8) or not np.allclose(np.diag(R), 1.0, atol=1e-8) or np.abs(R).max() > 1 + 1e-8:
        raise ValueError("the correlation matrix must be a finite symmetric square matrix with a unit diagonal and entries in [-1, 1]")
    w, V = np.linalg.eigh((R + R.T) / 2)
    if w[0] < 1e-10:
        w = np.maximum(w, 1e-8)
        R = V @ np.diag(w) @ V.T
        d = np.sqrt(np.diag(R))
        R = R / np.outer(d, d)
    return R


def scenarios_from_forecasts(margins, corr=None, n: int = 4000, seed: int = 0) -> np.ndarray:
    """``(n, d)`` scenarios from ``d`` single-row ``Predictive`` margins and a correlation matrix (identity when ``None``: independent assets)."""
    if not isinstance(margins, (list, tuple)) or not 1 <= len(margins) <= MAX_ASSETS or not all(isinstance(m, Predictive) and len(m) == 1 for m in margins):
        raise ValueError(f"margins must be a list of 1 to {MAX_ASSETS} single-row Predictive objects")
    if not (isinstance(n, int) and 200 <= n <= MAX_SCENARIOS):
        raise ValueError(f"n must be a whole number from 200 to {MAX_SCENARIOS}")
    d = len(margins)
    R = np.eye(d) if corr is None else nearest_correlation(corr)
    if R.shape != (d, d):
        raise ValueError("the correlation matrix must be d x d for d margins")
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, d)) @ np.linalg.cholesky(R).T
    U = np.clip(stats.norm.cdf(Z), 1e-6, 1 - 1e-6)
    return np.column_stack([m.quantile(U[:, j])[0] for j, m in enumerate(margins)])


def _limits(long_only: bool = True, max_weight: float = 1.0, min_weight: float = 0.0) -> "pa.Limits":
    if not long_only:
        raise ValueError("the distributional books here are long-only and fully invested; short books are not implemented in this module")
    if not (0.0 <= min_weight <= max_weight <= 1.0) or max_weight <= 0:
        raise ValueError("need 0 <= min_weight <= max_weight <= 1 and max_weight > 0")
    return pa.Limits(long_only=True, cash_allowed=False, min_weight=min_weight, max_weight=max_weight, gross_max=1.0)


def _check_scen(S) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    if S.ndim != 2 or S.shape[0] < 100 or not 1 <= S.shape[1] <= MAX_ASSETS or not np.isfinite(S).all():
        raise ValueError(f"scenarios must be a finite (K >= 100, 1..{MAX_ASSETS}) array")
    if S.shape[0] > MAX_SCENARIOS:
        raise ValueError(f"at most {MAX_SCENARIOS} scenarios")
    return S


def _feasible(d: int, lo: float, hi: float) -> None:
    if d * hi < 1.0 - 1e-12 or d * lo > 1.0 + 1e-12:
        raise ValueError(f"no fully invested book exists with {d} assets and weights between {lo:g} and {hi:g}")


def cvar_book(scenarios, risk_aversion: float = 5.0, alpha: float = 0.95, max_weight: float = 1.0, min_weight: float = 0.0, names=None, w_prev=None, cost_bps: float = 0.0) -> dict:
    """Maximise ``mu'w - (risk_aversion / 2) CVaR_alpha`` on the de-meaned scenarios through the platform's linear programme (``portfolio_alloc._cvar_lp``)."""
    S = _check_scen(scenarios)
    d = S.shape[1]
    _feasible(d, min_weight, max_weight)
    if not 0.5 <= alpha < 1.0 or not risk_aversion >= 0:
        raise ValueError("alpha in [0.5, 1) and risk_aversion >= 0")
    names = [f"a{j}" for j in range(d)] if names is None else list(names)
    mu = pd.Series(S.mean(axis=0), index=names)
    cfg = pa.AllocConfig(allocator="cvar", risk_aversion=float(risk_aversion), cvar_alpha=float(alpha), cost_bps=float(cost_bps), limits=_limits(True, max_weight, min_weight))
    pa.check_config(cfg)
    w0 = pd.Series(np.full(d, 1.0 / d) if w_prev is None else np.asarray(w_prev, dtype=float), index=names)
    res = pa._cvar_lp(mu, S - S.mean(axis=0, keepdims=True), w0, cfg, None)
    if res.weights is None:
        return {"status": res.status, "reason": res.reason, "weights": None}
    return {"status": res.status, "weights": res.weights.to_numpy(), "names": names, "detail": res.detail, "rule": "cvar", "convention": "de-meaned scenarios; the forecast mean is the expected return (ml.portfolio_alloc)"}


def mean_variance_book(mu, cov, risk_aversion: float = 5.0, max_weight: float = 1.0, min_weight: float = 0.0, names=None) -> dict:
    """The point-forecast rule: ``mu'w - (risk_aversion / 2) w' Sigma w`` through ``portfolio_alloc._solve``."""
    mu = sc.as_vector(mu, "mu")
    cov = np.asarray(cov, dtype=float)
    d = len(mu)
    if cov.shape != (d, d) or not np.isfinite(cov).all():
        raise ValueError("cov must be d x d and finite")
    if min_weight != 0.0:
        raise ValueError("the platform's mean-variance solver has no weight floor: min_weight must be 0 for the point-forecast rule")
    _feasible(d, min_weight, max_weight)
    names = [f"a{j}" for j in range(d)] if names is None else list(names)
    cfg = pa.AllocConfig(allocator="mean_variance", risk_aversion=float(risk_aversion), cost_bps=0.0, limits=_limits(True, max_weight, min_weight))
    pa.check_config(cfg)
    res = pa._solve(pd.Series(mu, index=names), pd.DataFrame(cov, index=names, columns=names), pd.Series(np.full(d, 1.0 / d), index=names), cfg, None)
    if res.weights is None:
        return {"status": res.status, "reason": res.reason, "weights": None}
    return {"status": res.status, "weights": res.weights.to_numpy(), "names": names, "rule": "mean_variance"}


def utility(kind: str, param: float):
    """``u(r)`` of a simple return ``r``: ``crra`` with relative risk aversion ``param`` (log utility at 1) or ``exponential`` with absolute risk aversion ``param`` (on the return)."""
    if kind == "crra":
        if not param > 0:
            raise ValueError("CRRA risk aversion must be positive")
        if abs(param - 1.0) < 1e-9:
            return lambda r: np.log(np.maximum(1.0 + r, 1e-6))
        return lambda r: (np.maximum(1.0 + r, 1e-6) ** (1.0 - param) - 1.0) / (1.0 - param)
    if kind == "exponential":
        if not param > 0:
            raise ValueError("exponential risk aversion must be positive")
        return lambda r: -np.exp(-param * r)
    raise ValueError("utility must be crra or exponential")


def utility_book(scenarios, kind: str = "crra", param: float = 5.0, max_weight: float = 1.0, min_weight: float = 0.0) -> dict:
    """Maximise the sample expected utility of the scenarios (long-only, fully invested, per-asset bounds) by SLSQP from the equal-weight book and from each vertex. Returns the weights, the expected utility, the
    certainty-equivalent return and how many scenarios hit the CRRA floor (a loss of 100% or more)."""
    S = _check_scen(scenarios)
    d = S.shape[1]
    _feasible(d, min_weight, max_weight)
    u = utility(kind, param)
    floor_hits = int((S.min(axis=1) <= -1.0).sum()) if kind == "crra" else 0
    f = lambda w: -float(u(S @ w).mean())
    best = None
    starts = [np.full(d, 1.0 / d)] + [np.clip(np.eye(d)[j] * 0.7 + 0.3 / d, min_weight, max_weight) for j in range(d)]
    for w0 in starts:
        w0 = w0 / w0.sum()
        r = optimize.minimize(f, w0, method="SLSQP", bounds=[(min_weight, max_weight)] * d, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}], options={"ftol": 1e-12, "maxiter": 400})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return {"status": "failed", "weights": None, "reason": "the utility maximisation did not converge"}
    w = np.clip(best.x, min_weight, max_weight)
    w = w / w.sum()
    eu = float(u(S @ w).mean())
    ce = _certainty_equivalent(kind, param, eu)
    return {"status": "optimal", "weights": w, "expected_utility": eu, "certainty_equivalent_return": ce, "crra_floor_scenarios": floor_hits, "rule": f"utility_{kind}", "param": param}


def _certainty_equivalent(kind: str, param: float, eu: float) -> float:
    if kind == "crra":
        if abs(param - 1.0) < 1e-9:
            return math.exp(eu) - 1.0
        inner = eu * (1.0 - param) + 1.0
        return inner ** (1.0 / (1.0 - param)) - 1.0 if inner > 0 else float("nan")
    return -math.log(max(-eu, 1e-300)) / param


def book_metrics(w, truth, alpha: float = 0.95, crra: float = 5.0) -> dict:
    """Evaluate a book on scenarios drawn from the TRUE law: mean, standard deviation, CVaR (loss, in the stated convention), worst 0.1% outcome, CRRA expected utility and its certainty equivalent."""
    w = np.asarray(w, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if truth.ndim != 2 or truth.shape[1] != len(w) or not np.isfinite(truth).all():
        raise ValueError("truth must be a finite (K, d) array matching the weights")
    r = truth @ w
    losses = np.sort(-r)                                                                       # ascending: the last k are the worst losses
    k = max(1, int(math.ceil((1 - alpha) * len(r))))
    u = utility("crra", crra)
    eu = float(u(r).mean())
    return {"mean": float(r.mean()), "std": float(r.std()), "cvar": float(losses[-k:].mean()), "worst_0.1pct": float(np.quantile(r, 0.001)), "crra_expected_utility": eu,
            "crra_certainty_equivalent": _certainty_equivalent("crra", crra, eu), "weights": w.tolist()}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the simulated-truth study
CRASH = {"mild_skew": (0.02, -0.20, 0.05), "skew": (0.01, -0.45, 0.05)}                       # (probability, crash mean, crash sd) of asset 1's crash component
MEAN0, SD0 = 0.012, 0.05


def _crash_params(world: str) -> tuple:
    p, m2, s2 = CRASH[world]
    m1 = (MEAN0 - p * m2) / (1 - p)                                                                # match the mean of asset 0
    s1 = math.sqrt((SD0 ** 2 - p * s2 ** 2 - p * (1 - p) * (m1 - m2) ** 2) / (1 - p))              # total variance = (1-p) s1^2 + p s2^2 + p (1-p)(m1 - m2)^2: match SD0^2 exactly
    return p, m1, s1, m2, s2


def true_sampler(world: str):
    """Independent three-asset worlds with KNOWN laws, returning ``draw(n, rng) -> (n, 3)`` of simple returns and a description. Assets 0 and 1 have the SAME mean (0.012) and standard deviation (0.05) in the skewed
    worlds; asset 2 is a calm N(0.006, 0.03^2) diversifier. ``gaussian``: all three Gaussian (the null for 'does the distribution matter'): mean-variance is then (near) optimal. ``mild_skew``: asset 1 is a mixture
    that crashes by 20% with probability 2%. ``skew``: it crashes by 45% with probability 1%. The mixture's mean and variance are matched exactly to asset 0's (``crash_margin(world)`` gives it as a forecast)."""
    if world == "gaussian":
        def draw(n, rng):
            return np.column_stack([rng.normal(MEAN0, SD0, n), rng.normal(MEAN0, SD0, n), rng.normal(0.006, 0.03, n)])
        return draw, "three independent Gaussians; assets 0 and 1 identical"
    if world in CRASH:
        p, m1, s1, m2, s2 = _crash_params(world)

        def draw(n, rng):
            crash = rng.random(n) < p
            a1 = np.where(crash, rng.normal(m2, s2, n), rng.normal(m1, s1, n))
            return np.column_stack([rng.normal(MEAN0, SD0, n), a1, rng.normal(0.006, 0.03, n)])
        return draw, f"assets 0 and 1 have mean {MEAN0} and sd {SD0}; asset 1 crashes by {abs(m2):.0%} with probability {p:.0%} (mean and variance matched exactly), asset 2 is a calm N(0.006, 0.03^2)"
    raise ValueError("world must be gaussian, mild_skew or skew")


def crash_margin(world: str = "skew"):
    """The crash asset of a skewed world as a one-row ``MixtureNormal`` forecast."""
    from .predictive import MixtureNormal

    p, m1, s1, m2, s2 = _crash_params(world)
    return MixtureNormal([[1 - p, p]], [[m1, m2]], [[s1, s2]])


def compare_point_and_distribution(world: str = "skew", n_train: int = 3000, n_rep: int = 20, risk_aversion: float = 5.0, n_truth: int = 200000, seed: int = 0, max_weight: float = 1.0, include_cvar: bool = True) -> dict:
    """For each replication draw ``n_train`` observations of the true law, form (a) the POINT book: mean-variance on the sample mean and covariance, (b) the DISTRIBUTION book: CRRA expected utility
    (``g = risk_aversion``) and the CVaR book, both on the empirical scenarios (the bootstrap of the training sample), (c) the ORACLE book: CRRA utility maximised on a large sample of the true law. Books are evaluated
    on ``n_truth`` draws of the TRUE law. Returns the mean metrics over replications and the paired differences with their standard errors."""
    if not (isinstance(n_train, int) and 100 <= n_train <= 20000) or not (isinstance(n_rep, int) and 2 <= n_rep <= 60) or not (isinstance(n_truth, int) and 20000 <= n_truth <= 400000):
        raise ValueError("n_train 100..20000, n_rep 2..60, n_truth 20000..400000")
    draw, desc = true_sampler(world)
    rng = np.random.default_rng(seed)
    truth = draw(n_truth, np.random.default_rng(seed + 1))
    oracle_w = utility_book(draw(min(n_truth, 20000), np.random.default_rng(seed + 2)), "crra", risk_aversion, max_weight)["weights"]
    keys = ("point", "utility", "cvar") if include_cvar else ("point", "utility")
    acc = {k: [] for k in keys}
    for r in range(n_rep):
        train = draw(n_train, rng)
        mv = mean_variance_book(train.mean(axis=0), np.cov(train, rowvar=False), risk_aversion, max_weight)["weights"]
        ut = utility_book(train, "crra", risk_aversion, max_weight)["weights"]
        cv = cvar_book(train, risk_aversion, 0.95, max_weight)["weights"] if include_cvar else None
        for k, w in zip(keys, (mv, ut, cv)):
            if w is None:
                continue
            acc[k].append(book_metrics(w, truth, 0.95, risk_aversion))
    out = {"world": world, "description": desc, "n_train": n_train, "n_rep": n_rep, "risk_aversion": risk_aversion, "label": "SIMULATED: the evaluation sample is drawn from the true law", "books": {}}
    for k in keys:
        out["books"][k] = {m: float(np.mean([a[m] for a in acc[k]])) for m in ("mean", "std", "cvar", "worst_0.1pct", "crra_expected_utility", "crra_certainty_equivalent")}
        out["books"][k]["mean_weights"] = np.mean([a["weights"] for a in acc[k]], axis=0).tolist()
    out["books"]["oracle"] = {m: v for m, v in book_metrics(oracle_w, truth, 0.95, risk_aversion).items() if m != "weights"}
    out["books"]["oracle"]["mean_weights"] = np.asarray(oracle_w).tolist()
    diff = np.array([a["crra_certainty_equivalent"] for a in acc["utility"]]) - np.array([a["crra_certainty_equivalent"] for a in acc["point"]])
    out["utility_minus_point_ce"] = {"mean": float(diff.mean()), "se": float(diff.std(ddof=1) / math.sqrt(len(diff))), "share_replications_utility_better": float((diff > 0).mean())}
    if include_cvar:
        cdiff = np.array([a["cvar"] for a in acc["point"]]) - np.array([a["cvar"] for a in acc["cvar"]])
        out["point_minus_cvar_book_cvar"] = {"mean": float(cdiff.mean()), "se": float(cdiff.std(ddof=1) / math.sqrt(len(cdiff))), "share_replications_cvar_book_less_risky": float((cdiff > 0).mean())}
    return out


def decision_changes(margins, corr=None, risk_aversion: float = 5.0, n: int = 6000, seed: int = 0) -> dict:
    """For one set of forecast margins: the book a POINT forecast would give (mean and covariance of the scenarios, risk aversion ``g``) against the CRRA utility book of the same ``g`` on the whole distribution:
    ``decision_differs_from_point_forecast`` is true when their L1 distance exceeds 0.05. The CVaR book is reported too but expresses a DIFFERENT risk preference (a penalty on the tail of de-meaned
    scenarios), so it is not a like-for-like comparison and does not enter the flag. States plainly when the books coincide (the distribution adds nothing to this decision)."""
    S = scenarios_from_forecasts(margins, corr, n, seed)
    mv = mean_variance_book(S.mean(axis=0), np.cov(S, rowvar=False), risk_aversion)
    ut = utility_book(S, "crra", risk_aversion)
    cv = cvar_book(S[:3000], risk_aversion, 0.95)                                               # the linear programme is dense: at most 3000 scenarios (about 2 s)
    books = {"mean_variance": mv.get("weights"), "utility": ut.get("weights"), "cvar": cv.get("weights")}
    ok = {k: v for k, v in books.items() if v is not None}
    l1 = {f"{a}_vs_{b}": float(np.abs(ok[a] - ok[b]).sum()) for a in ok for b in ok if a < b}
    differ = bool("mean_variance" in ok and "utility" in ok and np.abs(ok["mean_variance"] - ok["utility"]).sum() > 0.05)          # the same CRRA preference, point versus whole distribution
    return {"books": {k: (None if v is None else v.tolist()) for k, v in books.items()}, "l1_distances": l1, "decision_differs_from_point_forecast": differ,
            "note": "scenarios come from the margins joined by a Gaussian copula: no tail dependence is modelled", "scenario_moments": {"mean": S.mean(axis=0).tolist(), "std": S.std(axis=0).tolist(), "skew": stats.skew(S, axis=0).tolist()}}
