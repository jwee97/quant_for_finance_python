"""Model risk and risk attribution for options (MASTER_SPEC S16.0.23 - S16.0.27).

``calibration_stability``       how well the quotes pin the parameters: re-calibration on perturbed quotes (a parametric bootstrap, SIMULATED noise of a stated size), dispersion of the parameters and of an
                                extrapolated price, the Jacobian condition number and least-squares standard errors the calibration already returns, and the dispersion over multiple random starts
``pricing_disagreement``        one product priced under every calibrated model (re-uses ``assets.option_models`` pricing rows) summarised as a range, a model-risk reserve and the share that is not explained
                                by a mere difference in fit (the same models' range on the vanilla at that strike)
``joint_scenarios``             full revaluation of a book on a grid of joint spot, volatility and rate shocks with sticky-strike or sticky-delta volatility, and a Monte Carlo of correlated shocks (VaR / ES) beside
                                the delta-normal approximation; every shock parameter is HYPOTHETICAL unless the caller says where it was estimated
``mot_bounds``                  model-independent bounds on the price of a path-dependent payoff of two dates, from the two marginals alone, by linear programming (Beiglboeck, Henry-Labordere and
                                Penkner 2013): the primal over martingale couplings, the dual (super-hedge) read from the multipliers
``pnl_attribution``             the P&L of a hedged option book over one step split into delta, gamma, vega, volga, vanna, theta, rho, carry, costs and an UNEXPLAINED residual (never forced to zero)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from . import calibration as cal
from . import levy
from .greeks import bsm_greeks
from .pricing import bsm_price


# ===================================================================================================== calibration stability
def quotes_from_model(model: levy.Model, S: float, r: float, q: float, expiries, k_grid, noise: float = 0.0, seed: int = 0) -> cal.Quotes:
    """SIMULATED calibration quotes: the model's own implied volatilities at ``K = F e^k`` for each expiry and log-moneyness, with additive Gaussian noise of standard deviation ``noise`` (volatility
    units, 0.002 = 0.2 point) so that the true parameters are known. Quotes whose model volatility does not exist are dropped."""
    T = np.repeat(np.asarray(expiries, float), len(k_grid))
    k = np.tile(np.asarray(k_grid, float), len(expiries))
    K = S * np.exp((r - q) * T + k)
    tmp = cal.Quotes(S, r, q, T, K, np.full(len(T), 0.2))
    iv = cal.model_ivs(model, tmp)
    ok = np.isfinite(iv) & (iv > 0.01)
    rng = np.random.default_rng(seed)
    iv = iv + noise * rng.standard_normal(len(iv))
    ok &= iv > 0.01
    return cal.Quotes(S, r, q, T[ok], K[ok], iv[ok])


def calibration_stability(model: str, quotes: cal.Quotes, n_boot: int = 20, noise: float | None = None, n_random_starts: int = 0, seed: int = 0, extrapolate_k: float = 0.3,
                          max_nfev: int = 80) -> dict:
    """Calibration stability of ``model`` to ``quotes``.

    * the base fit with its Jacobian condition number and least-squares standard errors (``calibration.calibrate``);
    * a parametric bootstrap: each replicate adds i.i.d. Gaussian noise (standard deviation ``noise`` in volatility units, default ``max(base rmse, 0.001)``) to the quotes and re-calibrates from the base
      parameters; the dispersion of each parameter, its coefficient of variation, the parameter correlations, and the dispersion of the model's price of a vanilla at ``extrapolate_k`` (a strike
      OUTSIDE the quoted range if the quotes stop short of it): how much parameter uncertainty does to a price you did not calibrate to;
    * ``n_random_starts`` calibrations from random starting points inside the bounds: the spread of the final fit error and parameters (distinct local minima or a flat direction show as a spread of
      parameters at equal error).
    The bootstrap measures sensitivity to ``noise``, which is an ASSUMPTION: it is not an estimate of the market's own quote uncertainty."""
    if n_boot < 0 or n_random_starts < 0 or n_boot > 200 or n_random_starts > 50:
        raise ValueError("n_boot <= 200 and n_random_starts <= 50 (non-negative)")
    base = cal.calibrate(model, quotes, n_starts=2, max_nfev=max_nfev)
    names = list(base.model.params)
    sd_noise = max(base.rmse, 1e-3) if noise is None else float(noise)
    rng = np.random.default_rng(seed)
    rows, ex_prices = [], []
    ex_q = cal.Quotes(quotes.S, quotes.r, quotes.q, np.full(3, float(np.median(quotes.maturities))), quotes.S * np.exp((quotes.r - quotes.q) * np.median(quotes.maturities) + np.array([-extrapolate_k, 0.0, extrapolate_k])),
                      np.full(3, 0.2))
    for b in range(int(n_boot)):
        pert = cal.Quotes(quotes.S, quotes.r, quotes.q, quotes.T, quotes.K, np.maximum(quotes.iv + sd_noise * rng.standard_normal(len(quotes.iv)), 0.01))
        try:
            c = cal.calibrate(model, pert, start=dict(base.model.params), n_starts=1, max_nfev=max_nfev)
        except ValueError:
            continue
        rows.append([c.model.params[n] for n in names] + [c.rmse])
        ex_prices.append(float(cal.model_otm_prices(c.model, ex_q)[-1]))
    out = {"model": model, "base": base.summary(), "noise": sd_noise, "n_boot_requested": int(n_boot), "n_boot_ok": len(rows), "param_names": names}
    if rows:
        arr = np.array(rows)
        P = arr[:, :-1]
        mean, sd = P.mean(axis=0), P.std(axis=0, ddof=1) if len(P) > 1 else np.zeros(P.shape[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(P.T) if len(P) > 2 else np.full((P.shape[1], P.shape[1]), np.nan)
        out["bootstrap"] = {"mean": dict(zip(names, mean.tolist())), "sd": dict(zip(names, sd.tolist())), "cv": {n: float(s / abs(m)) if m != 0 else float("nan") for n, s, m in zip(names, sd, mean)},
                            "q05": dict(zip(names, np.quantile(P, 0.05, axis=0).tolist())), "q95": dict(zip(names, np.quantile(P, 0.95, axis=0).tolist())),
                            "correlation": np.nan_to_num(corr, nan=0.0).tolist(), "rmse_mean": float(arr[:, -1].mean()),
                            "extrapolated_price": {"k": extrapolate_k, "mean": float(np.mean(ex_prices)), "sd": float(np.std(ex_prices, ddof=1)) if len(ex_prices) > 1 else 0.0,
                                                   "relative_sd": float(np.std(ex_prices, ddof=1) / abs(np.mean(ex_prices))) if len(ex_prices) > 1 and np.mean(ex_prices) != 0 else float("nan")}}
        out["bootstrap_over_asymptotic_se"] = {n: float(s / base.std_errors[n]) if np.isfinite(base.std_errors.get(n, np.nan)) and base.std_errors[n] > 0 else None for n, s in zip(names, sd)}
    if n_random_starts:
        cls = levy.MODELS[model]
        starts = []
        for _ in range(int(n_random_starts)):
            s = {}
            for n in names:
                lo, hi = cls.bounds[n]
                s[n] = float(np.exp(rng.uniform(np.log(max(lo, 1e-6)), np.log(hi)))) if lo > 0 else float(rng.uniform(lo, hi))
            starts.append(s)
        res = []
        for s in starts:
            try:
                c = cal.calibrate(model, quotes, start=s, n_starts=1, max_nfev=max_nfev)
            except ValueError:
                continue
            res.append([c.model.params[n] for n in names] + [c.rmse])
        if res:
            arr = np.array(res)
            best = arr[:, -1].min()
            near = arr[arr[:, -1] <= best + max(0.5 * best, 5e-4)]
            out["multi_start"] = {"n": len(res), "rmse_min": float(best), "rmse_median": float(np.median(arr[:, -1])), "rmse_max": float(arr[:, -1].max()),
                                  "share_within_tolerance_of_best": float(len(near) / len(arr)), "param_sd_among_near_best": dict(zip(names, near[:, :-1].std(axis=0).tolist()))}
    out["reading"] = {"condition": base.condition, "ill_conditioned": bool(not np.isfinite(base.condition) or base.condition > 1e4), "at_bounds": list(base.at_bounds)}
    return out


# ================================================================================================================ disagreement
def pricing_disagreement(chain, product: str = "barrier", models=("merton", "kou", "vg", "nig", "heston"), dte: float = 90.0, strike_pct: float = 100.0, paths: int = 20000, seed: int = 0, **spec_kw) -> dict:
    """One product priced under every calibrated model by the platform's own pricing rows (``assets.option_models``), reduced to: the prices, the range, the half-range as a MODEL-RISK RESERVE,
    the range as a share of the Black-Scholes (ATM-vol) price, the same models' range on the vanilla at the same strike (the part that is just a difference in fit) and the excess of the product's
    range over it. ``chain`` is the platform's chain table (e.g. ``SyntheticMarket.chain(date)``): on a simulated chain this measures how much the answer depends on the model family, nothing about a market."""
    from ..assets import option_models as om
    quotes = om.select_quotes(chain)
    results = {}
    failed = {}
    for m in models:
        try:
            results[m] = cal.calibrate(m, quotes, n_starts=1, max_nfev=80)
        except ValueError as exc:
            failed[m] = str(exc)
    if len(results) < 2:
        raise ValueError("at least two models must calibrate to compare their prices")
    spec = om.product_spec(chain, product, dte=dte, strike_pct=strike_pct, paths=paths, seed=seed, **spec_kw)
    data, warnings, notes = om.price_report("chain", chain, spec, quotes, results, failed, simulated=True)
    priced = [r for r in data["models"] if r["price"] is not None]
    prices = np.array([r["price"] for r in priced])
    summ = data["summary"] or {}
    reserve = float((prices.max() - prices.min()) / 2.0) if len(prices) else float("nan")
    excess = None
    if summ.get("vanilla_range_share") is not None and summ.get("range_share") is not None:
        excess = float(summ["range_share"] - summ["vanilla_range_share"])
    prices_by_id = {r["id"]: r["price"] for r in priced}
    se_range, ratio, significant = summ.get("mc_se_of_range"), summ.get("range_over_mc_se"), summ.get("range_distinguishable_from_mc_noise")
    return {"product": product, "spec": data["spec"], "prices": prices_by_id, "se": {r["id"]: r["se"] for r in priced}, "fit_error": {r["id"]: r["fit_error"] for r in priced},
            "range": float(prices.max() - prices.min()) if len(prices) else None, "reserve_half_range": reserve, "mc_se_of_range": se_range, "range_over_mc_se": ratio, "range_distinguishable_from_mc_noise": significant, "range_share_of_bs": summ.get("range_share"), "vanilla_range_share": summ.get("vanilla_range_share"),
            "excess_over_vanilla": excess, "bs_price": summ.get("bs_price"), "failed": failed, "warnings": warnings, "notes": notes, "n_models": len(priced)}


# ================================================================================================================== scenarios
def _leg_value(legs, S, r, q, vols, tau_shift):
    v = np.zeros(np.broadcast(np.asarray(S, float), np.asarray(r, float)).shape)
    for leg, sg in zip(legs, vols):
        T = max(leg["T"] - tau_shift, 1e-6)
        v = v + leg["qty"] * bsm_price(S, leg["K"], T, r, q, sg, bool(leg.get("call", True)))
    return v


def scenario_vols(legs, S0, sigma_atm0, d_sigma, S1, rule: str, skew: float):
    """Each leg's volatility after a spot move to ``S1`` and a parallel move ``d_sigma`` of the at-the-money volatility. The smile is ``sigma(K) = sigma_atm + skew ln(K / S)`` (skew in volatility per unit
    log-moneyness; negative for equities). ``sticky_strike``: the volatility of a given STRIKE does not move with the spot: ``sigma_i + d_sigma``. ``sticky_delta``: the volatility depends on the
    moneyness ``K / S``, so the smile slides with the spot: ``sigma_atm0 + d_sigma + skew ln(K / S1)``."""
    if rule not in ("sticky_strike", "sticky_delta"):
        raise ValueError("rule is sticky_strike or sticky_delta")
    out = []
    for leg in legs:
        s_i0 = leg.get("iv", sigma_atm0 + skew * math.log(leg["K"] / S0))
        out.append(max(s_i0 + d_sigma, 1e-3) if rule == "sticky_strike" else max(sigma_atm0 + d_sigma + skew * math.log(leg["K"] / S1), 1e-3))
    return out


def joint_scenarios(legs: list[dict], S0: float, sigma_atm: float, r: float, q: float = 0.0, spot_shocks=(-0.1, -0.05, 0.0, 0.05, 0.1), vol_shocks=(-0.05, 0.0, 0.05, 0.1), rate_shocks=(-0.01, 0.0, 0.01),
                    rule: str = "sticky_strike", skew: float = -0.1, days: float = 0.0, mc: dict | None = None) -> dict:
    """Full revaluation of ``legs`` (``{"K", "T", "qty", "call", optional "iv"}``) for every combination of spot shock (relative), parallel volatility shock (absolute) and rate shock (absolute), after
    ``days`` calendar days. Returns the P&L cube and the two heat-map slices (spot x volatility at no rate shock; spot x rate at no volatility shock).

    ``mc`` = ``{"n", "horizon_days", "vol_spot": annual vol of spot, "vol_vol": annual vol of the ATM volatility (absolute), "vol_rate": annual vol of the rate (absolute), "corr": 3x3 matrix of
    (spot return, volatility change, rate change), "df": degrees of freedom or None for Gaussian, "seed", "source": "hypothetical" or text describing the estimation}``: draws joint shocks over the
    horizon, revalues in full and reports VaR and ES at 95% and 99% beside the delta-gamma-vega-rho Taylor approximation (the 'delta-normal-plus' number) so that the nonlinearity is visible. The
    correlation matrix is checked to be symmetric and positive semi-definite; the parameters are labelled HYPOTHETICAL unless ``source`` says otherwise."""
    if not legs or len(legs) > 50:
        raise ValueError("1 to 50 legs")
    for leg in legs:
        if not (leg["K"] > 0 and leg["T"] > 0 and leg["qty"] != 0 and math.isfinite(leg["qty"])):
            raise ValueError("every leg needs K > 0, T > 0 and a non-zero finite qty")
    if not (S0 > 0 and sigma_atm > 0):
        raise ValueError("S0 and sigma_atm must be positive")
    tau = days / 365.0
    vols0 = scenario_vols(legs, S0, sigma_atm, 0.0, S0, "sticky_strike", skew)
    base = float(_leg_value(legs, S0, r, q, vols0, 0.0))
    ss, vs, rs = list(spot_shocks), list(vol_shocks), list(rate_shocks)
    cube = np.empty((len(ss), len(vs), len(rs)))
    for i, s in enumerate(ss):
        S1 = S0 * (1 + s)
        for j, v in enumerate(vs):
            vols = scenario_vols(legs, S0, sigma_atm, v, S1, rule, skew)
            for k, dr in enumerate(rs):
                cube[i, j, k] = float(_leg_value(legs, S1, r + dr, q, vols, tau)) - base
    j0 = vs.index(0.0) if 0.0 in vs else int(np.argmin(np.abs(vs)))
    k0 = rs.index(0.0) if 0.0 in rs else int(np.argmin(np.abs(rs)))
    out = {"base_value": base, "spot_shocks": ss, "vol_shocks": vs, "rate_shocks": rs, "pnl": cube.tolist(), "spot_vol": cube[:, :, k0].tolist(), "spot_rate": cube[:, j0, :].tolist(), "rule": rule, "skew": skew,
           "days": days, "worst": float(cube.min()), "best": float(cube.max())}
    if mc:
        out["monte_carlo"] = _joint_mc(legs, S0, sigma_atm, r, q, rule, skew, mc, base, vols0)
    return out


def _joint_mc(legs, S0, sigma_atm, r, q, rule, skew, mc, base, vols0) -> dict:
    n = int(mc.get("n", 5000))
    if not 200 <= n <= 100_000:
        raise ValueError("mc.n must be between 200 and 100,000")
    h = float(mc.get("horizon_days", 10.0)) / 365.0
    corr = np.array(mc.get("corr", [[1, -0.7, 0.1], [-0.7, 1, -0.05], [0.1, -0.05, 1]]), float)
    if corr.shape != (3, 3) or not np.allclose(corr, corr.T, atol=1e-9) or np.any(np.diag(corr) != 1.0) or np.min(np.linalg.eigvalsh(corr)) < -1e-9 or np.any(np.abs(corr) > 1 + 1e-12):
        raise ValueError("corr must be a symmetric 3x3 correlation matrix that is positive semi-definite")
    vol = np.array([mc.get("vol_spot", 0.18), mc.get("vol_vol", 0.6), mc.get("vol_rate", 0.01)], float) * math.sqrt(h)
    if np.any(vol <= 0):
        raise ValueError("the shock volatilities must be positive")
    df = mc.get("df")
    rng = np.random.default_rng(int(mc.get("seed", 0)))
    L = np.linalg.cholesky(corr + 1e-12 * np.eye(3))
    z = rng.standard_normal((n, 3)) @ L.T
    if df is not None:
        if not df > 2:
            raise ValueError("df must exceed 2")
        z = z * np.sqrt((df - 2.0) / rng.chisquare(df, n))[:, None]               # multivariate Student t scaled to unit variance
    sh = z * vol
    S1 = S0 * np.exp(sh[:, 0] - 0.5 * vol[0] ** 2)
    dv, dr = sh[:, 1], sh[:, 2]
    tau = h
    pnl = np.empty(n)
    for i in range(n):
        vols = scenario_vols(legs, S0, sigma_atm, float(dv[i]), float(S1[i]), rule, skew)
        pnl[i] = float(_leg_value(legs, float(S1[i]), r + float(dr[i]), q, vols, tau)) - base
    # Taylor approximation (delta, gamma, vega, rho, theta) of the same shocks
    g = {k: 0.0 for k in ("delta", "gamma", "vega", "rho", "theta")}
    for leg, s0 in zip(legs, vols0):
        gg = bsm_greeks(S0, leg["K"], leg["T"], r, q, s0, bool(leg.get("call", True)))
        for k in g:
            g[k] += leg["qty"] * float(gg[k])
    dS = S1 - S0
    taylor = g["delta"] * dS + 0.5 * g["gamma"] * dS ** 2 + g["vega"] * dv + g["rho"] * dr + g["theta"] * tau
    lin = g["delta"] * dS + g["vega"] * dv + g["rho"] * dr + g["theta"] * tau

    def tail(x, a):
        v = float(np.quantile(x, 1 - a))
        return {"var": -v, "es": float(-x[x <= v].mean())}
    return {"n": n, "horizon_days": h * 365.0, "full_revaluation": {"mean": float(pnl.mean()), "sd": float(pnl.std(ddof=1)), "p95": tail(pnl, 0.95), "p99": tail(pnl, 0.99)},
            "taylor_gamma": {"mean": float(taylor.mean()), "sd": float(taylor.std(ddof=1)), "p95": tail(taylor, 0.95), "p99": tail(taylor, 0.99)},
            "delta_normal": {"mean": float(lin.mean()), "sd": float(lin.std(ddof=1)), "p95": tail(lin, 0.95), "p99": tail(lin, 0.99)},
            "taylor_rmse_vs_full": float(np.sqrt(np.mean((taylor - pnl) ** 2))), "delta_normal_rmse_vs_full": float(np.sqrt(np.mean((lin - pnl) ** 2))), "greeks": g, "parameters": {"vol_spot": mc.get("vol_spot", 0.18), "vol_vol": mc.get("vol_vol", 0.6), "vol_rate": mc.get("vol_rate", 0.01),
                                                                                                          "corr": corr.tolist(), "df": df, "source": mc.get("source", "hypothetical")},
            "label": "HYPOTHETICAL joint distribution: not estimated from data unless 'source' says where; a scenario loss is not a forecast"}


# ====================================================================================================================== MOT
def _call_potential(F: float, strikes: np.ndarray, sigma: float, T: float) -> np.ndarray:
    d1 = (np.log(F / strikes) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
    return F * norm.cdf(d1) - strikes * norm.cdf(d1 - sigma * math.sqrt(T))


def _convex_minorant(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Greatest convex minorant of the points ``(x_i, c_i)`` evaluated at the nodes (lower convex hull). It is monotone (``c1 <= c2`` implies ``hull(c1) <= hull(c2)``), so it preserves the convex order of two
    marginals, and it leaves a convex function unchanged: it only repairs the tail nodes where tying the end values to the intrinsic value and to zero would make the call function slightly non-convex."""
    hull: list[int] = []
    for i in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (c[b] - c[a]) * (x[i] - x[a]) >= (c[i] - c[a]) * (x[b] - x[a]):          # b lies on or above the chord a-i: drop it
                hull.pop()
            else:
                break
        hull.append(i)
    return np.interp(x, x[hull], c[hull])


def marginal_from_calls(strikes: np.ndarray, calls: np.ndarray) -> np.ndarray:
    """Atoms of the discrete distribution on the nodes ``strikes`` whose call function (at the nodes) is ``calls`` (second differences). The end values are set so that the mean is the
    forward: ``calls[0] = F - strikes[0]`` is the caller's responsibility (see ``mot_bounds``). Raises ``ValueError`` if the call function is not convex (negative mass) beyond ``1e-12``."""
    K, c = np.asarray(strikes, float), np.asarray(calls, float)
    h = np.diff(K)
    slope = np.diff(c) / h
    m = np.empty(len(K))
    m[0] = 1.0 + slope[0]
    m[1:-1] = slope[1:] - slope[:-1]
    m[-1] = -slope[-1]
    if m.min() < -1e-12:
        raise ValueError("the call prices are not convex in the strike on this grid: the marginal has negative mass")
    return np.maximum(m, 0.0)


def mot_bounds(payoff, sigma1: float, T1: float, sigma2: float, T2: float, F: float = 1.0, n: int = 61, width: float = 4.0, mu1=None, mu2=None) -> dict:
    """Lower and upper bounds on ``E[payoff(X, Y)]`` over all martingale couplings of ``X = S_{T1}`` and ``Y = S_{T2}`` (``E[Y | X] = X``) with the given marginals, by linear programming.

    Marginals: unless ``mu1`` / ``mu2`` (``(nodes, masses)``) are supplied, the Black-Scholes laws with volatilities ``sigma1``, ``sigma2`` discretised on a common grid of ``n`` nodes in ``F e^{[-w, w]}``
    with ``w = width * sigma2 sqrt(T2)`` by the call-function (second-difference) construction, which preserves the convex order of the two laws exactly (``c1 <= c2`` at the nodes) and gives both the same mean
    ``F`` (the end values of the call functions are tied to the intrinsic value and to zero). ``payoff(x, y)`` is vectorised over node arrays.

    Primal: maximise / minimise ``sum_ij pi_ij payoff(x_i, y_j)`` s.t. ``sum_j pi_ij = mu1_i``, ``sum_i pi_ij = mu2_j``, ``sum_j pi_ij (y_j - x_i) = 0`` for each ``i``, ``pi >= 0``. The dual
    certificate: the multipliers give ``phi(y) + psi(x) + h(x)(y - x) >= payoff(x, y)`` for all nodes (``dual_violation`` is the largest violation, round-off) with value equal to the primal."""
    if n < 11 or n > 161 or not (sigma1 > 0 and sigma2 > 0 and T1 > 0 and T2 > T1 and F > 0):
        raise ValueError("11 <= n <= 161, positive volatilities, 0 < T1 < T2 and F > 0")
    if mu1 is None:
        w = width * sigma2 * math.sqrt(T2)
        x = F * np.exp(np.linspace(-w, w, n))
        c1 = _call_potential(F, x, sigma1, T1)
        c2 = _call_potential(F, x, sigma2, T2)
        if np.any(c1 > c2 + 1e-12):
            raise ValueError("the first marginal is not smaller than the second in convex order (need sigma1^2 T1 <= sigma2^2 T2)")
        for c in (c1, c2):
            c[0], c[-1] = F - x[0], 0.0
        c1, c2 = _convex_minorant(x, c1), _convex_minorant(x, c2)
        c1 = np.minimum(c1, c2)                                                          # round-off only: the minorants are already ordered
        m1, m2 = marginal_from_calls(x, c1), marginal_from_calls(x, c2)
        xs = ys = x
    else:
        xs, m1 = (np.asarray(a, float) for a in mu1)
        ys, m2 = (np.asarray(a, float) for a in mu2)
        if abs(m1.sum() - 1) > 1e-8 or abs(m2.sum() - 1) > 1e-8 or abs(xs @ m1 - ys @ m2) > 1e-8:
            raise ValueError("the marginals must have unit mass and the same mean")
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    f = np.asarray(payoff(X, Y), float)
    if f.shape != X.shape or not np.all(np.isfinite(f)):
        raise ValueError("the payoff must return a finite array over the grid")
    # the exact programme is tried first. If the solver calls it infeasible (round-off of 1e-14 in the discretised marginals can do that although a coupling exists in exact arithmetic) it is re-solved
    # with L1 slack on the second marginal and on the martingale rows at a penalty of ten times the payoff's scale per unit; the slack total is REPORTED (``feasibility_slack``, ``relaxed``) and a value above 1e-6 is refused.
    nrow = nx + ny + nx
    A = np.zeros((nrow, nx * ny))
    b = np.concatenate([m1, m2, np.zeros(nx)])
    for i in range(nx):
        A[i, i * ny:(i + 1) * ny] = 1.0
        A[nx:nx + ny, i * ny:(i + 1) * ny] += np.eye(ny)
        A[nx + ny + i, i * ny:(i + 1) * ny] = ys - xs[i]
    slack_rows = np.arange(nx, nrow)
    S = np.zeros((nrow, 2 * len(slack_rows)))
    S[slack_rows, np.arange(len(slack_rows))] = 1.0
    S[slack_rows, len(slack_rows) + np.arange(len(slack_rows))] = -1.0
    A_full = np.hstack([A, S])
    penalty = 10.0 * (float(np.max(np.abs(f))) + 1.0)                          # above any dual multiplier of the payoff's scale: the slack is never worth using
    out = {}
    tol = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    for sense, sign in (("lower", 1.0), ("upper", -1.0)):
        res = linprog(sign * f.reshape(-1), A_eq=A, b_eq=b, bounds=(0, None), method="highs", options=tol)         # the exact programme first
        relaxed = res.status != 0
        if relaxed:
            cost = np.concatenate([sign * f.reshape(-1), np.full(S.shape[1], penalty)])
            res = linprog(cost, A_eq=A_full, b_eq=b, bounds=(0, None), method="highs", options=tol)
        if res.status != 0:
            raise ValueError(f"the linear programme could not be solved: {res.message}")
        slack = float(np.abs(res.x[nx * ny:]).sum()) if relaxed else 0.0
        if slack > 1e-6:
            raise ValueError(f"the marginals are not (numerically) in convex order on this grid: the coupling violates them by {slack:.2e}")
        pi = res.x[:nx * ny].reshape(nx, ny)
        val = float((f * pi).sum())
        mult = res.eqlin.marginals
        psi, phi, hh = mult[:nx], mult[nx:nx + ny], mult[nx + ny:]
        cert = sign * (psi[:, None] + phi[None, :] + hh[:, None] * (ys[None, :] - xs[:, None]))      # dual feasibility: sign*cert-form <= sign*f
        viol = float(np.max(f - cert)) if sense == "upper" else float(np.max(cert - f))
        out[sense] = {"value": val, "dual_value": float(sign * (b @ mult)), "dual_violation": viol, "coupling": pi, "feasibility_slack": slack, "relaxed": bool(relaxed), "status": "optimal"}
    return {"lower": out["lower"], "upper": out["upper"], "x": xs, "y": ys, "mu1": m1, "mu2": m2, "n": int(nx), "mean": float(xs @ m1), "variances": [float((xs ** 2) @ m1 - (xs @ m1) ** 2), float((ys ** 2) @ m2 - (ys @ m2) ** 2)]}


# ================================================================================================================ attribution
def pnl_attribution(legs: list[dict], S0: float, S1: float, r0: float, r1: float, q: float, dt_days: float, sigma0, sigma1, shares: float = 0.0, costs: float = 0.0) -> dict:
    """Split of the P&L of a book of options plus ``shares`` of the underlying held over one interval of ``dt_days`` calendar days.

    ``legs`` are ``{"K", "T" (years to expiry at the start), "call", "qty"}``; ``sigma0`` / ``sigma1`` the implied volatility of each leg at the start and the end (a list, or one number for all), ``r0`` / ``r1``
    the rate at the start and end. Actual P&L: ``V1 - V0 + shares (S1 - S0 + q S0 dt) - r0 dt (V0 + shares S0) - costs`` (the last term is the interest on the cash that funds the book; ``costs``
    are the trading costs paid, given). Components (BSM Greeks at the START, all per leg then summed): ``delta`` (``(Delta + shares) dS``), ``gamma`` (``Gamma dS^2 / 2``), ``vega`` (``vega d sigma``), ``volga``
    (``volga d sigma^2 / 2``), ``vanna`` (``vanna dS d sigma``), ``theta`` (``theta dt``), ``rho`` (``rho dr``), ``carry`` (``shares q S0 dt - r0 dt (V0 + shares S0)``), ``costs`` (``-costs``). The
    ``unexplained`` residual is whatever remains: the rate-spot cross term (``dS dr``, second order in the shocks: the Greeks are taken at the start rate, so the end-state rate effect is not the linear ``rho dr``), charm (``dS dt``), third-order terms and any model error. It is NOT adjusted to zero;
    ``residual_share`` reports ``|residual| / sum |components|``."""
    if not (S0 > 0 and S1 > 0 and dt_days >= 0 and legs):
        raise ValueError("S0, S1 positive, dt_days >= 0 and at least one leg")
    dt = dt_days / 365.0
    s0 = np.broadcast_to(np.asarray(sigma0, float), (len(legs),)).copy()
    s1 = np.broadcast_to(np.asarray(sigma1, float), (len(legs),)).copy()
    if np.any(s0 <= 0) or np.any(s1 <= 0):
        raise ValueError("volatilities must be positive")
    V0 = V1 = 0.0
    comp = {k: 0.0 for k in ("delta", "gamma", "vega", "volga", "vanna", "theta", "rho")}
    for leg, a, b in zip(legs, s0, s1):
        call = bool(leg.get("call", True))
        if leg["T"] <= dt:
            raise ValueError("each leg must expire after the interval")
        g = bsm_greeks(S0, leg["K"], leg["T"], r0, q, a, call)
        V0 += leg["qty"] * float(bsm_price(S0, leg["K"], leg["T"], r0, q, a, call))
        V1 += leg["qty"] * float(bsm_price(S1, leg["K"], leg["T"] - dt, r1, q, b, call))
        dS, dv, dr = S1 - S0, b - a, r1 - r0
        qn = leg["qty"]
        comp["delta"] += qn * float(g["delta"]) * dS
        comp["gamma"] += 0.5 * qn * float(g["gamma"]) * dS ** 2
        comp["vega"] += qn * float(g["vega"]) * dv
        comp["volga"] += 0.5 * qn * float(g["volga"]) * dv ** 2
        comp["vanna"] += qn * float(g["vanna"]) * dS * dv
        comp["theta"] += qn * float(g["theta"]) * dt
        comp["rho"] += qn * float(g["rho"]) * dr
    comp["delta"] += shares * (S1 - S0)
    comp["carry"] = shares * q * S0 * dt - r0 * dt * (V0 + shares * S0)
    comp["costs"] = -float(costs)
    actual = (V1 - V0) + shares * (S1 - S0 + q * S0 * dt) - r0 * dt * (V0 + shares * S0) - costs
    explained = sum(comp.values())
    resid = actual - explained
    scale = sum(abs(v) for v in comp.values())
    return {"actual": float(actual), "components": {k: float(v) for k, v in comp.items()}, "explained": float(explained), "unexplained": float(resid), "residual_share": float(abs(resid) / scale) if scale > 0 else float("nan"),
            "v0": float(V0), "v1": float(V1)}
