"""Liquidity-adjusted VaR / ES and portfolio liquidation horizon (MASTER_SPEC S12.0.16, S12.0.20, S12.0.05).

Liquidity-adjusted VaR (Bangia, Diebold, Schuermann, Stroughair 1999). Market risk splits into return risk (the mid price) and liquidity risk (the cost of crossing the spread). The paper's EXOGENOUS part, which
this module implements from the formula ``LVaR = VaR + COL`` with the cost of liquidation ``COL = sum_i (V_i / 2) (mu_i + k sigma_i)`` for relative spreads (ask - bid)/mid with mean ``mu_i`` and standard
deviation ``sigma_i`` and a scale ``k`` that is the spread's own tail quantile (normal z, or an empirical quantile), adds the spread cost of selling everything at once. Summing the per-asset costs treats the
spreads as perfectly correlated (the conservative choice); ``spread_correlation`` < 1 is an ASSUMPTION that lowers the dispersion part. The ENDOGENOUS part (the trader's own size moves the price) is
priced with the platform's liquidation model (``src.algo.liquidation``: spread, power-law temporary impact, permanent impact, constant participation) and the timing risk of the days it takes:
``LVaR_endogenous = z_alpha sqrt(sum_t r_t' Sigma r_t) + cost``, where ``r_t`` is the vector of values still held at the end of day ``t``.

Liquidity-adjusted ES adds the expected spread cost in the tail to the normal ES; the sum of two tail expectations is an UPPER BOUND on the ES of the sum (they are comonotone only in the worst case): it is
labelled so. Everything here is parametric (normal) unless a historical VaR is supplied; none of it is calibrated to a market, and the platform holds no bid/ask history, so the spread moments are USER-SUPPLIED
(ASSUMED) unless you derive them from your own quotes.

Portfolio liquidation horizon. ``liquidation_horizon`` of ``src.algo.liquidation`` (bisection) is verified against the exact piecewise-linear inversion ``horizon_exact`` below: with every position sold in
parallel at its own rate ``r_i = p_i ADV_i`` the value raised by day ``t`` is ``F(t) = sum_i min(x_i, r_i t)`` (piecewise linear, concave, increasing), and the days needed to raise a share ``s`` of gross value
is the exact inverse ``F^{-1}(s gross)``. ``horizon_with_limits`` extends it with a PARTICIPATION LIMIT per position, a stressed volume (ADV scaled by ``1 - adv_haircut``) and an impact budget that caps the
participation so that spread plus temporary impact stay within ``cost_budget_bps`` (permanent impact does not depend on the rate and is reported separately).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from ..algo.liquidation import liquidation_horizon, liquidation_profile
from .measures import SystemicError

MAX_DAYS = 400


def _vec(v, n: int, name: str, positive: bool = False, nonneg: bool = False) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise SystemicError(f"{name} must be a finite number or a list of {n} finite numbers")
    if positive and not np.all(a > 0):
        raise SystemicError(f"{name} must be positive")
    if nonneg and not np.all(a >= 0):
        raise SystemicError(f"{name} must not be negative")
    return a


def _psd(cov, n: int, name: str = "cov") -> np.ndarray:
    c = np.asarray(cov, dtype=float)
    if c.shape != (n, n) or not np.all(np.isfinite(c)) or not np.allclose(c, c.T, atol=1e-10 * max(1.0, np.abs(c).max())):
        raise SystemicError(f"{name} must be a finite symmetric {n} x {n} matrix")
    if np.linalg.eigvalsh(0.5 * (c + c.T)).min() < -1e-10 * max(1.0, np.abs(c).max()):
        raise SystemicError(f"{name} is not positive semi-definite")
    return 0.5 * (c + c.T)


def _alpha(a) -> float:
    if isinstance(a, bool) or not isinstance(a, (int, float)) or not 0.5 < a < 1.0:
        raise SystemicError("alpha must be a confidence level in (0.5, 1)")
    return float(a)


# ---------------------------------------------------------------------------------------------------------------------------------------------- exogenous LVaR / LES
def lvar_exogenous(values, cov_daily, spread_mean, spread_sd, alpha: float = 0.99, horizon: int = 1, spread_quantile: float | None = None, spread_correlation: float = 1.0, mean_daily=None) -> dict:
    """The Bangia et al. exogenous liquidity adjustment of a parametric normal VaR and ES.

    ``values`` are signed dollar positions, ``cov_daily`` the daily return covariance, ``spread_mean`` / ``spread_sd`` the mean and standard deviation of the RELATIVE spread (0.001 = 10 bp of price) per
    asset, ``horizon`` the holding period in days (square-root-of-time), ``spread_quantile`` the multiplier ``k`` of the spread's sd (default: the normal quantile ``z_alpha``), and ``spread_correlation``
    in [0, 1] the ASSUMED common correlation between the assets' spreads (1 = the paper's additive, conservative sum). Returns the value at risk ``var``, the cost of liquidation ``cost`` and
    ``lvar = var + cost``, and the same for expected shortfall (``les`` is a conservative bound, see the module docstring)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if values.ndim != 1 or n < 1 or not np.all(np.isfinite(values)):
        raise SystemicError("values must be a list of finite dollar positions")
    cov = _psd(cov_daily, n, "cov_daily")
    mu_s, sd_s = _vec(spread_mean, n, "spread_mean", nonneg=True), _vec(spread_sd, n, "spread_sd", nonneg=True)
    alpha = _alpha(alpha)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 250:
        raise SystemicError("horizon must be a whole number of days between 1 and 250")
    if isinstance(spread_correlation, bool) or not isinstance(spread_correlation, (int, float)) or not 0.0 <= spread_correlation <= 1.0:
        raise SystemicError("spread_correlation must be between 0 and 1")
    mu = _vec(0.0 if mean_daily is None else mean_daily, n, "mean_daily")
    z = float(stats.norm.ppf(alpha))
    k = z if spread_quantile is None else float(spread_quantile)
    if not math.isfinite(k) or k < 0:
        raise SystemicError("spread_quantile must be a non-negative number")
    sig = math.sqrt(float(values @ cov @ values) * horizon)
    m = float(values @ mu) * horizon
    var = -m + z * sig
    es = -m + sig * float(stats.norm.pdf(z)) / (1.0 - alpha)
    half = 0.5 * np.abs(values)
    cost_mean = float(half @ mu_s)
    a = half * sd_s
    disp = math.sqrt(float(a @ (spread_correlation * np.ones((n, n)) + (1 - spread_correlation) * np.eye(n)) @ a))
    cost = cost_mean + k * disp
    cost_es = cost_mean + disp * float(stats.norm.pdf(z)) / (1.0 - alpha)               # the spread cost's own expected shortfall under normality
    return {"alpha": alpha, "horizon": horizon, "var": var, "es": es, "cost_mean": cost_mean, "cost_dispersion": k * disp, "cost": cost, "lvar": var + cost, "cost_es": cost_es, "les_upper_bound": es + cost_es,
            "liquidity_share_of_lvar": cost / (var + cost) if var + cost > 0 else float("nan"), "spread_quantile_used": k, "spread_correlation_assumed": float(spread_correlation),
            "gross": float(np.abs(values).sum())}


# ---------------------------------------------------------------------------------------------------------------------------------------------- liquidation schedule and endogenous LVaR
def liquidation_schedule(values, adv, participation) -> np.ndarray:
    """The value still held at the end of each day (rows: days 1..D, columns: assets) when each position is sold at ``participation x ADV`` dollars a day (constant rate, the last day partial).
    The same slicing as ``src.algo.liquidation.liquidation_profile``. Refuses more than ``MAX_DAYS`` days and positions that cannot be sold (no volume) BEFORE allocating."""
    x = np.abs(np.asarray(values, dtype=float))
    n = len(x)
    adv = _vec(adv, n, "adv", nonneg=True)
    part = _vec(participation, n, "participation", positive=True)
    if np.any(part > 1):
        raise SystemicError("participation must be at most 1 (a share of the day's dollar volume)")
    rate = part * adv
    if np.any((x > 0) & (rate <= 0)):
        raise SystemicError("a position with no traded volume cannot be liquidated: give it a positive ADV")
    with np.errstate(divide="ignore", invalid="ignore"):
        days = np.where(x > 0, np.ceil(x / np.where(rate > 0, rate, 1.0) - 1e-12), 0).astype(int)
    d = int(days.max()) if n else 0
    if d > MAX_DAYS:
        raise SystemicError(f"the slowest position takes {d} days; the schedule is limited to {MAX_DAYS} days: raise the participation or the ADV, or split the book")
    t = np.arange(1, d + 1)[:, None]
    return np.maximum(x[None, :] - rate[None, :] * t, 0.0)


def lvar_endogenous(values, cov_daily, adv, sigma_daily=None, alpha: float = 0.99, participation=0.10, spread=0.0004, eta: float = 0.142, beta: float = 0.6, gamma: float = 0.30, adv_haircut: float = 0.0,
                    vol_multiplier: float = 1.0) -> dict:
    """Liquidity-adjusted VaR with ENDOGENOUS impact: the cost of selling the book over the days it takes at the participation rate (spread, temporary and permanent impact of
    ``src.algo.liquidation.liquidation_profile``) plus the normal timing-risk quantile ``z_alpha sqrt(sum_t r_t' Sigma r_t)`` of the value still held after each day, ``Sigma`` the daily covariance scaled by
    ``vol_multiplier^2``. ``adv_haircut`` in [0, 0.95) is a STRESS ASSUMPTION: the volume available shrinks to ``(1 - haircut) ADV`` (it lengthens the horizon and raises the impact). ``sigma_daily`` defaults to
    the diagonal of ``cov_daily`` (the impact coefficient's volatility). The parameters ``eta``, ``beta``, ``gamma`` default to the platform's own (ASSUMED) values, not to calibrated ones."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if values.ndim != 1 or n < 1 or not np.all(np.isfinite(values)):
        raise SystemicError("values must be a list of finite dollar positions")
    cov = _psd(cov_daily, n, "cov_daily")
    alpha = _alpha(alpha)
    if isinstance(adv_haircut, bool) or not isinstance(adv_haircut, (int, float)) or not 0.0 <= adv_haircut < 0.95:
        raise SystemicError("adv_haircut must be in [0, 0.95)")
    if isinstance(vol_multiplier, bool) or not isinstance(vol_multiplier, (int, float)) or not 0.1 <= vol_multiplier <= 10:
        raise SystemicError("vol_multiplier must be between 0.1 and 10")
    adv_s = _vec(adv, n, "adv", nonneg=True) * (1.0 - adv_haircut)
    part = _vec(participation, n, "participation", positive=True)
    if np.any(part > 1):
        raise SystemicError("participation must be at most 1")
    sched = liquidation_schedule(values, adv_s, part)                                   # refuses over-long schedules before pricing
    sig = np.sqrt(np.diag(cov)) * vol_multiplier if sigma_daily is None else _vec(sigma_daily, n, "sigma_daily", nonneg=True)
    spread_v = _vec(spread, n, "spread", nonneg=True)
    rows = []
    for i in range(n):                                                                    # positions are priced one by one: the platform's cost model has no cross-position term
        rows.append(liquidation_profile(pd.Series([values[i]], index=[i]), pd.Series([adv_s[i]], index=[i]), pd.Series([sig[i]], index=[i]), spread=float(spread_v[i]), participation=float(part[i]), eta=eta, beta=beta,
                                        gamma=gamma))
    prof = pd.concat(rows)
    cost = float(prof["dollars"].sum())
    cov_s = cov * vol_multiplier ** 2
    var_path = float(np.einsum("ti,ij,tj->", sched, cov_s, sched)) if len(sched) else 0.0
    z = float(stats.norm.ppf(alpha))
    risk = z * math.sqrt(max(var_path, 0.0))
    return {"alpha": alpha, "days": int(len(sched)), "cost": cost, "cost_bps_of_gross": 1e4 * cost / float(np.abs(values).sum()) if np.abs(values).sum() > 0 else 0.0, "timing_risk_quantile": risk,
            "timing_risk_sd": math.sqrt(max(var_path, 0.0)), "lvar_endogenous": risk + cost, "by_asset": prof.reset_index(drop=True).assign(asset=range(n)).to_dict("records"), "adv_haircut": float(adv_haircut),
            "vol_multiplier": float(vol_multiplier)}


# ---------------------------------------------------------------------------------------------------------------------------------------------- liquidation horizon
def horizon_exact(values, adv, participation, shares=(0.5, 0.9, 0.99, 1.0)) -> dict:
    """Exact days to raise each share of the gross value: the inverse of ``F(t) = sum_i min(x_i, r_i t)``, ``r_i = participation_i ADV_i`` (a positive rate; positions with no rate never liquidate, so a
    share the sellable positions cannot reach is ``inf``). Piecewise linear: sort the exhaustion times ``x_i / r_i`` and solve on the segment that holds the target."""
    x = np.abs(np.asarray(values, dtype=float))
    n = len(x)
    if x.ndim != 1 or n < 1 or not np.all(np.isfinite(x)):
        raise SystemicError("values must be a list of finite positions")
    adv = _vec(adv, n, "adv", nonneg=True)
    part = _vec(participation, n, "participation", positive=True)
    if np.any(part > 1):
        raise SystemicError("participation must be at most 1")
    rate = part * adv
    gross = float(x.sum())
    out = {}
    for s in shares:
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not 0.0 <= s <= 1.0:
            raise SystemicError("each share must be between 0 and 1")
        if gross <= 0 or s == 0:
            out[float(s)] = 0.0
            continue
        target = s * gross
        sell = rate > 0
        if x[sell].sum() < target * (1 - 1e-12):
            out[float(s)] = float("inf")
            continue
        t_ex = x[sell] / rate[sell]
        order = np.argsort(t_ex)
        t_sorted, xs, rs = t_ex[order], x[sell][order], rate[sell][order]
        done_value, active_rate, t_prev, answer = 0.0, rs.sum(), 0.0, None
        for j in range(len(t_sorted)):
            reach = done_value + active_rate * (t_sorted[j] - t_prev)             # value raised by the time the next position is exhausted
            if reach >= target - 1e-12 * gross:
                answer = t_prev + (target - done_value) / active_rate
                break
            done_value, t_prev = reach, t_sorted[j]
            active_rate -= rs[j]
        out[float(s)] = float(answer if answer is not None else t_sorted[-1])
    return out


def horizon_with_limits(values, adv, participation=0.10, shares=(0.5, 0.9, 0.99, 1.0), adv_haircut: float = 0.0, cost_budget_bps=None, sigma_daily=None, spread=0.0004, eta: float = 0.142, beta: float = 0.6,
                        gamma: float = 0.30) -> dict:
    """Liquidation horizon with per-position PARTICIPATION LIMITS (a number or one per position), a stressed volume and an optional IMPACT BUDGET.

    The rate of position ``i`` is ``p_i (1 - adv_haircut) ADV_i`` with ``p_i`` the participation limit, lowered (if ``cost_budget_bps`` is given) to the largest rate at which ``spread/2 + eta sigma p^beta`` (the
    spread and temporary impact of the platform's constant-rate cost model) stays within the budget: ``p_cost = ((budget - spread/2)/(eta sigma))^(1/beta)``. A budget at or below the half spread cannot be met at any
    rate: that position is reported ``unsellable_within_budget`` and counts as never liquidated. The permanent impact ``gamma sigma x/(2 ADV)`` does not depend on the rate and is reported but not capped."""
    x = np.abs(np.asarray(values, dtype=float))
    n = len(x)
    if x.ndim != 1 or n < 1 or not np.all(np.isfinite(x)):
        raise SystemicError("values must be a list of finite positions")
    if isinstance(adv_haircut, bool) or not isinstance(adv_haircut, (int, float)) or not 0.0 <= adv_haircut < 0.95:
        raise SystemicError("adv_haircut must be in [0, 0.95)")
    adv_s = _vec(adv, n, "adv", nonneg=True) * (1.0 - adv_haircut)
    plim = _vec(participation, n, "participation", positive=True)
    if np.any(plim > 1):
        raise SystemicError("participation must be at most 1")
    used = plim.copy()
    binding = np.array(["participation_limit"] * n, dtype=object)
    sp = _vec(spread, n, "spread", nonneg=True)
    sig = None
    if cost_budget_bps is not None:
        if isinstance(cost_budget_bps, bool) or not isinstance(cost_budget_bps, (int, float)) or not 0 < cost_budget_bps <= 10_000:
            raise SystemicError("cost_budget_bps must be in (0, 10000]")
        if sigma_daily is None:
            raise SystemicError("an impact budget needs sigma_daily (the daily volatility of each position)")
        sig = _vec(sigma_daily, n, "sigma_daily", positive=True)
        room = cost_budget_bps * 1e-4 - 0.5 * sp
        with np.errstate(invalid="ignore", divide="ignore"):
            p_cost = np.where(room > 0, (np.maximum(room, 0) / (eta * sig)) ** (1.0 / beta), 0.0)
        cut = p_cost < plim
        used = np.where(cut, p_cost, plim)
        binding = np.where(cut, "impact_budget", binding)
        binding = np.where(room <= 0, "unsellable_within_budget", binding)
    rate_part = np.where(used > 0, used, 0.0)
    rate = rate_part * adv_s
    hz = horizon_exact(x, rate, np.ones(n), shares)                                   # the rates are in dollars a day: participation 1 of 'ADV = rate'
    rows = []
    for i in range(n):
        d = float(x[i] / rate[i]) if x[i] > 0 and rate[i] > 0 else (0.0 if x[i] == 0 else float("inf"))
        perm = gamma * (sig[i] if sig is not None else float("nan")) * x[i] / (2 * adv_s[i]) if adv_s[i] > 0 and sig is not None else None
        rows.append({"position": i, "value": float(x[i]), "participation_used": float(used[i]), "binding": str(binding[i]), "rate_per_day": float(rate[i]), "days": d, "permanent_impact_bps": None if perm is None else 1e4 * perm})
    return {"horizon_days": hz, "positions": rows, "gross": float(x.sum()), "adv_haircut": float(adv_haircut), "cost_budget_bps": cost_budget_bps,
            "never_liquidated_value": float(x[(rate <= 0) & (x > 0)].sum())}


def compare_with_existing_horizon(values, adv, participation: float = 0.10, shares=(0.5, 0.9, 0.99)) -> dict:
    """The platform's ``src.algo.liquidation.liquidation_horizon`` (bisection) beside ``horizon_exact`` (exact inverse) for the same inputs: the verification of the existing row. A positive gap beyond the
    bisection tolerance, or any NaN position, is a finding (the existing function does not validate its input; this module refuses NaN)."""
    v = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(v)):
        raise SystemicError("values must be finite (the existing bisection silently returns a finite number for a NaN position)")
    old = liquidation_horizon(pd.Series(v), pd.Series(np.asarray(adv, dtype=float)), participation=participation, shares=shares)
    new = horizon_exact(v, adv, participation, shares)
    return {"existing": {float(k): float(x) for k, x in old.items()}, "exact": new,
            "max_relative_gap": float(max((abs(old[s] - new[float(s)]) / new[float(s)] if np.isfinite(new[float(s)]) and new[float(s)] > 0 else 0.0) for s in shares))}
