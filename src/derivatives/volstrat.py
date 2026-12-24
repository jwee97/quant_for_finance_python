"""Variance and volatility swaps, model-free implied variance, the variance risk premium, skew / term-structure / dispersion strategies and cross-asset volatility relationships
(MASTER_SPEC section 16, rows S16.0.12 - S16.0.18).

All quantities are ANNUALISED VARIANCE unless a name says volatility. Everything that is computed on a date ``t`` uses information available at ``t`` (tests rewrite the future).
The platform holds no historical option quotes: option-based statistics are computed on the seeded synthetic market of ``synthetic.py`` (SIMULATED: a model with a variance premium built in,
so results show whether code recovers what was put in, not what a market pays) or on quotes typed in by the user; underlying-only statistics (realised variance, cross-asset volatility)
can use the platform's bundled daily prices (HISTORICAL, daily data, see the limits in the docstrings).

Contents
    ``heston_*``                  exact Heston variance swap and VOLATILITY swap strikes (the volatility swap by the Laplace-transform identity for ``E sqrt(X)``) and Brockhaus-Long's convexity approximation
    ``variance_swap_value``       mark-to-market of a seasoned variance swap
    ``replication_bracket``       model-free implied variance from a strip of options with the truncation effect separated
    ``hac_mean`` / ``har_forecast`` / ``vrp_estimates``  variance risk premium, ex post and ex ante (point in time), with HAC and block-bootstrap inference
    ``smile_signals`` / ``SignalTimed``  skew and term-structure signals from a chain and a wrapper that trades an existing strategy only while the signal is extreme (expanding-window z-score)
    ``dispersion_study``          repeated dispersion backtests in worlds with and without an implied-correlation premium
    ``vol_panel`` / ``lead_lag`` / ``connectedness``  cross-asset volatility: correlations, lead-lag with block-bootstrap bands and Diebold-Yilmaz generalised connectedness
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import math

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.stats import norm

from .backtest import Order, OptionStrategy, StrategyContext
from .pricing import bsm_price
from src.utils.timeparse import as_timestamp


# ============================================================================================================ Heston swaps
def heston_laplace_integrated_variance(s, T: float, v0: float, kappa: float, theta: float, xi: float):
    """``E exp(-s int_0^T v_t dt)`` for the Heston/CIR variance, ``s >= 0`` (array): ``exp(-A - B v0)``, ``gamma = sqrt(kappa^2 + 2 xi^2 s)``, ``D = (gamma + kappa) + (gamma - kappa) e^{-gamma T}``,
    ``B = 2 s (1 - e^{-gamma T}) / D``, ``A = kappa theta [(gamma - kappa) T + 2 ln(D / (2 gamma))] / xi^2``. (Derived here from the Riccati equations ``B' = s - kappa B - xi^2 B^2/2``, ``A' = kappa theta B``;
    checked against numerical integration of the ODEs, a Monte Carlo of the CIR process and the first two moments in the tests.)"""
    s = np.atleast_1d(np.asarray(s, float))
    g = np.sqrt(kappa ** 2 + 2.0 * xi ** 2 * s)
    e = np.exp(-g * T)
    D = (g + kappa) + (g - kappa) * e
    B = np.where(s > 0, 2.0 * s * (1.0 - e) / D, 0.0)
    A = kappa * theta * ((g - kappa) * T + 2.0 * np.log(D / (2.0 * g))) / xi ** 2
    return np.exp(-A - B * v0)


def heston_variance_swap_strike(T: float, v0: float, kappa: float, theta: float, xi: float = 0.0) -> float:
    """``E[(1/T) int_0^T v dt] = theta + (v0 - theta)(1 - e^{-kappa T})/(kappa T)``: the fair variance-swap strike (annualised variance); independent of ``xi``."""
    return float(theta + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / (kappa * T))


def heston_variance_of_integrated_variance(T: float, v0: float, kappa: float, theta: float, xi: float) -> float:
    """``Var(int_0^T v dt)`` of the CIR variance in closed form: ``Cov(v_s, v_u) = e^{-kappa (u - s)} Var(v_s)`` for ``u >= s`` with
    ``Var(v_s) = (v0 xi^2 / kappa)(e^{-kappa s} - e^{-2 kappa s}) + (theta xi^2 / (2 kappa))(1 - e^{-kappa s})^2``, hence
    ``Var = 2 int_0^T Var(v_s) (1 - e^{-kappa (T - s)}) / kappa ds``. The integrand is smooth and written with ``expm1`` so that there is no cancellation for small ``xi`` or ``kappa T``;
    it is integrated by 64-point Gauss-Legendre (exact to round-off for these smooth integrands). The result is non-negative by construction. (An earlier version differenced the Laplace
    transform numerically and lost all accuracy, even the sign, for ``xi`` near 1e-4; it is compared in the tests with a Monte Carlo of the CIR process and with the exact ``xi -> 0`` limit.)"""
    if not (T > 0 and v0 >= 0 and kappa > 0 and theta >= 0 and xi >= 0):
        raise ValueError("T, kappa > 0 and v0, theta, xi >= 0 are required")
    x, w = np.polynomial.legendre.leggauss(64)
    s = 0.5 * T * (x + 1.0)
    em = np.expm1(-kappa * s)                                   # e^{-kappa s} - 1 (<= 0)
    var_v = xi ** 2 / kappa * (v0 * np.exp(-kappa * s) * (-em) + 0.5 * theta * em ** 2)
    kernel = -np.expm1(-kappa * (T - s)) / kappa
    return float(max(0.0, 2.0 * 0.5 * T * np.sum(w * var_v * kernel)))


def heston_volatility_swap_strike(T: float, v0: float, kappa: float, theta: float, xi: float) -> dict:
    """Fair VOLATILITY-swap strike ``E sqrt(RV)`` with ``RV = (1/T) int v dt``, exact up to quadrature, by ``sqrt(x) = (1 / (2 sqrt(pi))) int_0^inf (1 - e^{-s x}) s^{-3/2} ds`` and the Laplace
    transform of the integrated variance. Also returns Brockhaus and Long's (2000) approximation ``sqrt(K_var) - Var(RV) / (8 K_var^{3/2})`` and the concavity gap ``sqrt(K_var) - E sqrt(RV)`` (Jensen)."""
    kvar = heston_variance_swap_strike(T, v0, kappa, theta)

    def f(u):                                          # s = u / kvar so that the integrand's natural scale is 1; E exp(-s RV) = L(s / T)
        s = u / kvar
        return (1.0 - float(heston_laplace_integrated_variance(s / T, T, v0, kappa, theta, xi)[0])) * s ** -1.5 / kvar
    val = integrate.quad(f, 0.0, 1.0, limit=400, epsabs=1e-14, epsrel=1e-12)[0] + integrate.quad(f, 1.0, np.inf, limit=400, epsabs=1e-14, epsrel=1e-12)[0]
    ev = val / (2.0 * math.sqrt(math.pi))
    var_rv = heston_variance_of_integrated_variance(T, v0, kappa, theta, xi) / T ** 2
    approx = math.sqrt(kvar) - var_rv / (8.0 * kvar ** 1.5)
    return {"volatility_swap_strike": float(ev), "sqrt_variance_strike": math.sqrt(kvar), "convexity_gap": math.sqrt(kvar) - float(ev), "brockhaus_long": float(approx), "variance_of_rv": float(var_rv),
            "approximation_error": float(approx - ev)}


def variance_swap_value(t: float, T: float, realised_var_to_t: float, forward_var_t_T: float, strike_var: float, notional_var: float = 1.0, r: float = 0.0) -> float:
    """Value at time ``t`` (``0 <= t <= T``) of a long variance swap struck at ``strike_var`` with variance notional ``notional_var`` (payoff ``N (RV_{0,T} - K)``): ``RV_{0,T} = (t RV_{0,t} +
    (T - t) fwd) / T`` with ``fwd`` the fair forward variance of ``[t, T]`` observed at ``t``; discounted at ``r``. At ``t = 0`` it is ``N e^{-rT}(fwd - K)``: zero at the fair strike."""
    if not (0.0 <= t <= T and T > 0):
        raise ValueError("0 <= t <= T and T > 0 are required")
    exp_rv = (t * realised_var_to_t + (T - t) * forward_var_t_T) / T
    return float(notional_var * math.exp(-r * (T - t)) * (exp_rv - strike_var))


def vega_to_variance_notional(vega_notional: float, strike_vol: float) -> float:
    """Variance notional of a swap with vega notional ``vega_notional`` per volatility point-equivalent: ``N_var = N_vega / (2 K_vol)`` (so that a one-point move of volatility around the strike pays ``N_vega``)."""
    if not strike_vol > 0:
        raise ValueError("strike_vol must be positive")
    return float(vega_notional / (2.0 * strike_vol))


# ======================================================================================================= model-free variance
def replication_bracket(F: float, T: float, r: float, strikes, otm_prices) -> dict:
    """Fair variance strike (annualised variance) by static replication on a strip of out-of-the-money prices (puts below ``F``, calls above, the average of both at the first strike ``K0 <= F``),
    with the effect of the finite strip made visible:

    * ``strike_variance`` is the CBOE / Demeterfi et al. formula ``(2 e^{rT}/T) sum Q(K_i) dK_i / K_i^2 - (F/K0 - 1)^2 / T`` with trapezoidal ``dK`` (as ``surface.variance_swap_strike``);
    * ``tails`` adds the integrals of Black-Scholes prices at the volatility implied by the OUTERMOST option on each side from the edge to 0 and infinity (a flat-volatility extrapolation of the wings);
      ``with_flat_wings`` is the strike including them. The wings the strip omits contribute a NON-NEGATIVE amount, so ``strike_variance`` is a lower estimate of the exact value.
    """
    K = np.asarray(strikes, float)
    Q = np.asarray(otm_prices, float)
    if K.ndim != 1 or K.shape != Q.shape or K.size < 5 or np.any(K <= 0) or np.any(np.diff(K) <= 0) or np.any(Q < 0) or not (T > 0 and F > 0):
        raise ValueError("need at least five increasing positive strikes with one non-negative price each, F > 0 and T > 0")
    if not K[0] < F < K[-1]:
        raise ValueError("the strikes must straddle the forward")
    disc = math.exp(r * T)
    k0 = K[K <= F].max()
    dK = np.gradient(K)
    base = float((2.0 * disc / T) * np.sum(Q * dK / K ** 2) - (F / k0 - 1.0) ** 2 / T)
    # implied vols of the outermost quotes (zero-rate Black on the forward, undiscounted prices)
    from scipy.optimize import brentq

    def iv_of(price, strike, call):
        und = price / math.exp(-r * T)
        f = lambda s: _black(F, strike, T, s, call) - und        # noqa: E731
        try:
            return brentq(f, 1e-4, 6.0)
        except ValueError:
            return float("nan")
    sl, sh = iv_of(Q[0], K[0], False), iv_of(Q[-1], K[-1], True)
    tail_lo = tail_hi = 0.0
    if np.isfinite(sl):
        tail_lo = integrate.quad(lambda x: _black(F, math.exp(x), T, sl, False) * math.exp(-x), math.log(K[0]) - 10.0, math.log(K[0]), limit=200)[0]
    if np.isfinite(sh):
        tail_hi = integrate.quad(lambda x: _black(F, math.exp(x), T, sh, True) * math.exp(-x), math.log(K[-1]), math.log(K[-1]) + 10.0, limit=200)[0]
    tails = (2.0 * disc / T) * math.exp(-r * T) * (tail_lo + tail_hi)
    return {"strike_variance": base, "tails": float(tails), "with_flat_wings": float(base + tails), "wing_vols": [None if not np.isfinite(sl) else float(sl), None if not np.isfinite(sh) else float(sh)],
            "strikes_range": [float(K[0]), float(K[-1])], "n_strikes": int(K.size)}


def _black(F, K, T, sigma, call):
    """Undiscounted Black price on the forward; the put is computed from ``N(-d)`` (not by parity) so that deep out-of-the-money values keep their relative accuracy."""
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    if call:
        return F * norm.cdf(d1) - K * norm.cdf(d1 - sd)
    return K * norm.cdf(-(d1 - sd)) - F * norm.cdf(-d1)


# =========================================================================================================== variance premium
@checked_counts(non_negative=('lags',), whole=('lags',))
def hac_mean(x, lags: int | None = None) -> dict:
    """Mean of ``x`` with a Newey-West (Bartlett kernel) long-run standard error: for overlapping horizon-``h`` differences use ``lags >= h - 1`` (default ``floor(4 (n/100)^{2/9})``)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 10:
        raise ValueError("at least 10 observations are needed")
    L = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0))) if lags is None else int(lags)
    e = x - x.mean()
    lr = float(e @ e) / n
    for j in range(1, min(L, n - 1) + 1):
        lr += 2.0 * (1.0 - j / (L + 1.0)) * float(e[j:] @ e[:-j]) / n
    se = math.sqrt(max(lr, 0.0) / n)
    return {"mean": float(x.mean()), "se": se, "t": float(x.mean() / se) if se > 0 else float("nan"), "n": int(n), "lags": L}


def _har_design(rv_daily: np.ndarray):
    s = pd.Series(rv_daily)
    return np.column_stack([np.ones(len(s)), s, s.rolling(5).mean(), s.rolling(22).mean()])


@checked_counts(positive=('horizon',), whole=('horizon',))
def har_forecast(spot: pd.Series, horizon: int = 21, refit: int = 21, min_train: int = 252) -> pd.Series:
    """Point-in-time forecast ``E_t[RV_{t -> t+h}]`` (average annualised daily squared log return over the NEXT ``h`` days) from a HAR-RV regression (Corsi 2009 form: daily, weekly and monthly
    averages of past squared returns). The regression at date ``t`` uses only target windows that ENDED by ``t`` (rows ``s <= t - h``) and regressors known at ``s``; refitted every ``refit`` days on an
    expanding window. Returns NaN until ``min_train`` completed targets exist. Changing returns after ``t`` does not change the value at ``t`` (tested)."""
    r2 = (np.log(spot).diff() ** 2).to_numpy() * 252.0
    n = len(r2)
    X = _har_design(np.nan_to_num(r2, nan=0.0))
    X[:22] = np.nan
    fwd = np.full(n, np.nan)
    c = np.nancumsum(np.nan_to_num(r2, nan=0.0))
    for t in range(n - horizon):
        fwd[t] = (c[t + horizon] - c[t]) / horizon                                  # RV over days t+1 .. t+h
    out = np.full(n, np.nan)
    beta = None
    last_fit = -10 ** 9
    for t in range(n):
        ready = t - horizon                                                          # targets of rows <= ready are fully realised at t
        if ready < 22 + min_train - 1:
            continue
        if beta is None or t - last_fit >= refit:
            rows = np.arange(22, ready + 1)
            ok = np.isfinite(X[rows]).all(axis=1) & np.isfinite(fwd[rows])
            A, y = X[rows][ok], fwd[rows][ok]
            if len(y) < 30:
                continue
            beta = np.linalg.lstsq(A, y, rcond=None)[0]
            last_fit = t
        if np.isfinite(X[t]).all():
            out[t] = max(float(X[t] @ beta), 1e-8)
    return pd.Series(out, index=spot.index, name="har_forecast")


@checked_counts(positive=('horizon',), whole=('horizon',))
def realised_forward(spot: pd.Series, horizon: int = 21) -> pd.Series:
    """Realised variance over the days ``t+1 .. t+h`` (annualised): known only at ``t + h``; the ex post comparison."""
    r2 = np.log(spot).diff() ** 2 * 252.0
    return r2.rolling(horizon).mean().shift(-horizon)


@checked_counts(positive=('horizon',), whole=('horizon',))
def vrp_estimates(implied_var: pd.Series, spot: pd.Series, horizon: int = 21, n_boot: int = 0, block: int = 21, seed: int = 0, min_train: int = 252) -> dict:
    """Variance risk premium of an implied-variance series (annualised variance, the horizon-``h`` implied variance of each date) against the spot:

    * EX POST: ``implied_t - RV_{t -> t+h}``: what a short variance swap held from ``t`` earned (available only after ``t + h``);
    * EX ANTE: ``implied_t - HAR_t``: the premium against a point-in-time forecast of the realised variance (a model-dependent object);
    * TRAILING: ``implied_t - RV_{t-h -> t}`` (what a trailing-window rule sees).
    The mean of each with a HAC (Newey-West, ``h - 1`` lags) standard error and, with ``n_boot``, a stationary-ish moving-block bootstrap interval; the annualised Sharpe ratio of the ex post
    short-variance P&L ``(implied - RV)`` per unit of implied (the return of selling the swap per unit strike) on NON-overlapping windows."""
    idx = implied_var.dropna().index.intersection(spot.index)
    iv = implied_var.reindex(idx).astype(float)
    exp = realised_forward(spot, horizon).reindex(idx)
    har = har_forecast(spot, horizon, min_train=min_train).reindex(idx)
    trail = (np.log(spot).diff() ** 2 * 252.0).rolling(horizon).mean().reindex(idx)
    series = {"ex_post": iv - exp, "ex_ante": iv - har, "trailing": iv - trail}
    out = {}
    rng = np.random.default_rng(seed)
    for name, x in series.items():
        x = x.dropna()
        if len(x) < 30:
            out[name] = {"n": int(len(x)), "note": "too few observations"}
            continue
        h = hac_mean(x.to_numpy(), lags=max(horizon - 1, 1))
        if n_boot:
            arr = x.to_numpy()
            nb = max(len(arr) // block, 1)
            m = [np.concatenate([arr[s:s + block] for s in rng.integers(0, max(len(arr) - block + 1, 1), nb)]).mean() for _ in range(int(n_boot))]
            h["ci95_bootstrap"] = [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]
        out[name] = h
    ex = (iv - exp).dropna()
    ratio = (ex / iv.reindex(ex.index)).iloc[::horizon]
    out["short_variance_return_per_window"] = {"mean": float(ratio.mean()), "sd": float(ratio.std(ddof=1)), "n": int(len(ratio)),
                                              "sharpe_annualised": float(ratio.mean() / ratio.std(ddof=1) * math.sqrt(252.0 / horizon)) if len(ratio) > 2 and ratio.std(ddof=1) > 0 else float("nan")}
    out["horizon"] = int(horizon)
    return out


# ======================================================================================================= smile signals, strategies
def _otm_smile(chain: pd.DataFrame, expiry) -> tuple[np.ndarray, np.ndarray, float]:
    g = chain[(chain["expiry"] == expiry) & (chain["bid"] > 0) & np.isfinite(chain["iv"])]
    otm = g[((g["right"] == "P") & (g["k"] <= 0)) | ((g["right"] == "C") & (g["k"] > 0))].sort_values("k")
    return otm["k"].to_numpy(), otm["iv"].to_numpy(), float(g["T"].iloc[0]) if len(g) else float("nan")


def _bracket(chain: pd.DataFrame, target_days: float):
    exp = chain.drop_duplicates("expiry")[["expiry", "T"]].sort_values("T")
    days = exp["T"].to_numpy() * 365.0
    lo, hi = exp[days <= target_days], exp[days > target_days]
    if lo.empty or hi.empty:
        return None
    return lo.iloc[-1], hi.iloc[0]


def atm_vol_at(chain: pd.DataFrame, target_days: float) -> float:
    """ATM implied volatility at a constant maturity: linear interpolation of ATM TOTAL variance in ``T`` between the two bracketing expiries (NaN if the chain does not bracket ``target_days``)."""
    br = _bracket(chain, target_days)
    if br is None:
        return float("nan")
    ws = []
    for e in br:
        k, iv, T = _otm_smile(chain, e["expiry"])
        if len(k) < 5 or not (k.min() < 0 < k.max()):
            return float("nan")
        ws.append((float(e["T"]), float(np.interp(0.0, k, iv)) ** 2 * float(e["T"])))
    (t1, w1), (t2, w2) = ws
    t = target_days / 365.0
    w = w1 + (w2 - w1) * (t - t1) / (t2 - t1)
    return float(math.sqrt(max(w, 0.0) / t))


def smile_signals(chain: pd.DataFrame, front_days: float = 30.0, back_days: float = 90.0, wing: float = 0.67) -> dict:
    """Quantities observable from ONE date's chain: ``atm_front``, ``atm_back`` (constant-maturity ATM vols), ``term_slope = atm_back - atm_front``, ``forward_vol`` (``sqrt((w_back - w_front) /
    (T_back - T_front))``: the volatility implied for the period between them; NaN when total variance falls, i.e. a calendar arbitrage in the quotes), and for the front expiry bracket the
    risk reversal ``rr = iv(+wing) - iv(-wing)`` and butterfly ``bf``, with the wings placed at ``+- wing * atm * sqrt(T)`` in log-moneyness (about 25-delta for ``wing = 0.67``) by linear
    interpolation of the OTM implied volatilities; the skew ``rr`` is negative for equities. NaN where the chain cannot support the number."""
    out = {k: float("nan") for k in ("atm_front", "atm_back", "term_slope", "forward_vol", "rr", "bf")}
    f, b = atm_vol_at(chain, front_days), atm_vol_at(chain, back_days)
    out["atm_front"], out["atm_back"] = f, b
    if np.isfinite(f) and np.isfinite(b):
        out["term_slope"] = b - f
        tf, tb = front_days / 365.0, back_days / 365.0
        dw = b * b * tb - f * f * tf
        out["forward_vol"] = float(math.sqrt(dw / (tb - tf))) if dw > 0 else float("nan")
    br = _bracket(chain, front_days)
    if br is not None and np.isfinite(f):
        rrs, bfs = [], []
        for e in br:
            k, iv, T = _otm_smile(chain, e["expiry"])
            if len(k) < 5 or not np.isfinite(f):
                rrs, bfs = [], []
                break
            kw = wing * f * math.sqrt(float(e["T"]))
            if kw >= k.max() or -kw <= k.min():
                rrs, bfs = [], []
                break
            up, dn, a0 = float(np.interp(kw, k, iv)), float(np.interp(-kw, k, iv)), float(np.interp(0.0, k, iv))
            rrs.append(up - dn)
            bfs.append(0.5 * (up + dn) - a0)
        if len(rrs) == 2:
            lam = (front_days / 365.0 - float(br[0]["T"])) / (float(br[1]["T"]) - float(br[0]["T"]))
            out["rr"] = float(rrs[0] + lam * (rrs[1] - rrs[0]))
            out["bf"] = float(bfs[0] + lam * (bfs[1] - bfs[0]))
    return out


def market_chains(market) -> dict:
    """``{date: chain}`` of a ``SyntheticMarket`` (only the dates that were quoted: a market generated with ``every > 1`` has chains on a subset of its dates) or of a dict."""
    if hasattr(market, "_by_date"):
        return {as_timestamp(d): c for d, c in sorted(market._by_date.items())}
    return {as_timestamp(d): c for d, c in sorted(market.items())}


def signal_series(market, **kw) -> pd.DataFrame:
    """``smile_signals`` for every date of a market (``SyntheticMarket`` or ``{date: chain}``)."""
    chains = market_chains(market)
    rows = {as_timestamp(d): smile_signals(c, **kw) for d, c in chains.items()}
    return pd.DataFrame(rows).T.sort_index()


@checked_counts(non_negative=('min_obs',), whole=('min_obs',))
def expanding_zscore(x: pd.Series, min_obs: int = 60) -> pd.Series:
    """z-score of each value against the mean and standard deviation of the values STRICTLY BEFORE it (expanding window): point in time, no look-ahead."""
    mean = x.expanding(min_obs).mean().shift(1)
    sd = x.expanding(min_obs).std(ddof=1).shift(1)
    return (x - mean) / sd.replace(0.0, np.nan)


class SignalTimed(OptionStrategy):
    """Trade ``inner`` only while the point-in-time z-score of ``signal`` is on the chosen side of ``threshold`` (``direction`` +1: z >= threshold, -1: z <= -threshold). The signal history is
    built from the chains the strategy has been SHOWN, in order, so nothing from later dates can enter. Closes the position (and any hedge) when the condition ends."""

    def __init__(self, inner: OptionStrategy, signal: str = "rr", threshold: float = 0.5, direction: int = 1, min_obs: int = 60, front_days: float = 30.0, back_days: float = 90.0):
        if direction not in (-1, 1) or signal not in ("rr", "bf", "term_slope", "forward_vol", "atm_front"):
            raise ValueError("direction must be +1 or -1 and signal one of rr, bf, term_slope, forward_vol, atm_front")
        self.inner, self.signal, self.threshold, self.direction, self.min_obs = inner, signal, float(threshold), direction, int(min_obs)
        self.front_days, self.back_days = front_days, back_days
        self.values: list[float] = []
        self.name = f"{signal}_timed_{inner.name}"
        self.z_history: list[float] = []

    def zscore_now(self, ctx: StrategyContext) -> float:
        v = smile_signals(ctx.chain, self.front_days, self.back_days)[self.signal]
        past = np.array([x for x in self.values if np.isfinite(x)])
        self.values.append(v)
        if not np.isfinite(v) or past.size < self.min_obs or past.std(ddof=1) == 0:
            return float("nan")
        return float((v - past.mean()) / past.std(ddof=1))

    def on_date(self, ctx: StrategyContext) -> list:
        z = self.zscore_now(ctx)
        self.z_history.append(z)
        on = np.isfinite(z) and self.direction * z >= self.threshold
        if on:
            return self.inner.on_date(ctx)
        from .backtest import Hedge
        if ctx.positions or ctx.underlying_units:
            return [Order(k[0], k[1], k[2], -q) for k, q in ctx.positions.items()] + ([Hedge(0.0)] if ctx.underlying_units else [])
        return []


@checked_counts(positive=('horizon',), whole=('horizon',))
def signal_predictiveness(signals: pd.Series, target: pd.Series, horizon: int, min_obs: int = 60) -> dict:
    """Does the point-in-time z-score of a signal predict the FORWARD change of ``target`` over ``horizon`` dates? OLS of ``target_{t+h} - target_t`` on ``z_t`` with a HAC standard error
    (``h - 1`` lags): the slope, its t-statistic, the number of observations and the correlation. An association in the sample, not a trading rule: the forward change uses dates after ``t``,
    the signal does not."""
    z = expanding_zscore(signals, min_obs)
    fwd = target.shift(-horizon) - target
    d = pd.concat([z, fwd], axis=1, keys=["z", "fwd"]).dropna()
    if len(d) < 30:
        raise ValueError("too few observations with both a signal and a forward change")
    x, y = d["z"].to_numpy(), d["fwd"].to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    L = max(horizon - 1, 1)
    n = len(y)
    xe = X * res[:, None]
    S = xe.T @ xe / n
    for j in range(1, L + 1):
        G = xe[j:].T @ xe[:-j] / n
        S += (1 - j / (L + 1.0)) * (G + G.T)
    Sxx = np.linalg.inv(X.T @ X / n)
    cov = Sxx @ S @ Sxx / n
    se = float(math.sqrt(cov[1, 1]))
    return {"slope": float(beta[1]), "se": se, "t": float(beta[1] / se) if se > 0 else float("nan"), "n": int(n), "corr": float(np.corrcoef(x, y)[0, 1]), "horizon": int(horizon)}


# =========================================================================================================== dispersion
def dispersion_study(n_worlds: int = 12, n_assets: int = 10, n_days: int = 1260, implied_corr_premium: float = 0.1, cost_vol_points: float = 0.5, realised_corr: float = 0.35, seed: int = 0,
                     period: int = 21) -> dict:
    """Repeat the dispersion backtest of ``volatility.dispersion_backtest`` on ``n_worlds`` independent simulated worlds with the given implied-correlation premium. Per world the mean
    per-period P&L (per unit of index vega, in volatility units) before and after costs; across worlds the mean and a t interval of the world means, the share of worlds with a positive mean
    with its Wilson interval, and the implied-correlation premium recovered from the backtest rows (mean implied minus mean realised correlation). With ``implied_corr_premium = 0`` and
    constant correlation the backtest is a clean null: the study then measures the false-positive rate of 'mean P&L before cost > 0 at the 5% level'."""
    from .volatility import dispersion_backtest, simulate_dispersion_world
    rows = []
    for i in range(int(n_worlds)):
        w = simulate_dispersion_world(n_assets=n_assets, n_days=n_days, realised_corr=realised_corr, implied_corr_premium=implied_corr_premium, seed=seed * 1000 + i)
        bt = dispersion_backtest(w, period=period, cost_vol_points=cost_vol_points)
        h = hac_mean(bt["pnl_before_cost"].to_numpy(), lags=1)
        rows.append({"mean_before_cost": float(bt["pnl_before_cost"].mean()), "mean_after_cost": float(bt["pnl"].mean()), "t_before_cost": h["t"], "implied_minus_realised_corr": float((bt["implied_corr"] - bt["realised_corr"]).mean()),
                     "n_periods": int(len(bt))})
    d = pd.DataFrame(rows)
    m, sd, n = d["mean_before_cost"].mean(), d["mean_before_cost"].std(ddof=1), len(d)
    pos = int((d["mean_before_cost"] > 0).sum())
    sig = int((d["t_before_cost"] > 1.645).sum())
    return {"worlds": rows, "mean_before_cost": float(m), "se_before_cost": float(sd / math.sqrt(n)), "mean_after_cost": float(d["mean_after_cost"].mean()),
            "share_positive_before_cost": pos / n, "wilson_positive": wilson(pos, n), "share_significant_5pct_one_sided": sig / n, "wilson_significant": wilson(sig, n),
            "recovered_corr_premium": float(d["implied_minus_realised_corr"].mean()), "true_corr_premium": float(implied_corr_premium), "n_worlds": int(n)}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


# ====================================================================================================== cross-asset volatility
@checked_counts(non_negative=('window',), whole=('window',))
def vol_panel(returns: pd.DataFrame, window: int = 21, log: bool = True) -> pd.DataFrame:
    """Trailing realised volatility (annualised) of every column over ``window`` days, in logs by default: the value at ``t`` uses returns up to ``t`` only."""
    v = returns.rolling(window).std(ddof=1) * math.sqrt(252.0)
    return np.log(v) if log else v


@checked_counts(non_negative=('max_lag',), whole=('max_lag',))
def lead_lag(x: pd.Series, y: pd.Series, max_lag: int = 10, n_boot: int = 0, block: int = 20, seed: int = 0, differences: bool = True) -> dict:
    """Cross-correlation ``corr(x_t, y_{t+lag})`` of two volatility series for ``lag`` in ``-max_lag..max_lag`` (positive lag: ``x`` leads), on first differences by default (levels of volatility are
    persistent and give spurious cross-correlation). With ``n_boot`` a circular block bootstrap of one series gives a 95% band under 'no lead-lag relation' (the dependence of each series
    on its own past is preserved): a lag is flagged when its correlation lies outside the band. Association, not causation."""
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    if differences:
        d = d.diff().dropna()
    if len(d) < 5 * max_lag + 30:
        raise ValueError("series too short for this many lags")
    xv, yv = d["x"].to_numpy(), d["y"].to_numpy()
    lags = list(range(-max_lag, max_lag + 1))

    def cc(a, b):
        out = []
        for L in lags:
            if L >= 0:
                u, v = a[: len(a) - L], b[L:]
            else:
                u, v = a[-L:], b[: len(b) + L]
            out.append(float(np.corrcoef(u, v)[0, 1]))
        return np.array(out)
    base = cc(xv, yv)
    res = {"lags": lags, "corr": base.tolist(), "n": int(len(xv)), "peak_lag": int(lags[int(np.argmax(np.abs(base)))])}
    if n_boot:
        rng = np.random.default_rng(seed)
        n = len(xv)
        nb = -(-n // block)
        sims = []
        for _ in range(int(n_boot)):
            starts = rng.integers(0, n, nb)
            idx = ((starts[:, None] + np.arange(block)[None, :]) % n).reshape(-1)[:n]
            sims.append(cc(xv[idx], yv))
        sims = np.array(sims)
        lo, hi = np.quantile(sims, 0.025, axis=0), np.quantile(sims, 0.975, axis=0)
        res.update(band_low=lo.tolist(), band_high=hi.tolist(), significant_lags=[int(L) for L, c, a, b in zip(lags, base, lo, hi) if c < a or c > b])
    return res


def fit_var(Y: np.ndarray, p: int = 1) -> dict:
    """Least-squares VAR(p) with intercept: ``Y_t = c + sum_j A_j Y_{t-j} + e_t``; returns ``A`` (list of matrices), the intercept and the residual covariance (degrees-of-freedom corrected)."""
    Y = np.asarray(Y, float)
    T, m = Y.shape
    if p < 1 or T <= m * p + 10:
        raise ValueError("too few observations for this VAR")
    X = np.column_stack([np.ones(T - p)] + [Y[p - j - 1:T - j - 1] for j in range(p)])
    B = np.linalg.lstsq(X, Y[p:], rcond=None)[0]
    E = Y[p:] - X @ B
    Sigma = E.T @ E / (T - p - m * p - 1)
    return {"c": B[0], "A": [B[1 + j * m:1 + (j + 1) * m].T for j in range(p)], "Sigma": Sigma, "p": p}


def generalized_fevd(A: list, Sigma: np.ndarray, H: int = 10) -> np.ndarray:
    """Pesaran-Shin generalised forecast-error variance decomposition as normalised by Diebold and Yilmaz (2012): ``theta_ij(H) = sigma_jj^{-1} sum_h (e_i' Psi_h Sigma e_j)^2 / sum_h (e_i' Psi_h Sigma
    Psi_h' e_i)``, then each row divided by its sum. ``Psi_h`` are the moving-average coefficients of the VAR."""
    m = Sigma.shape[0]
    p = len(A)
    Psi = [np.eye(m)]
    for h in range(1, H):
        Psi.append(sum(A[j] @ Psi[h - 1 - j] for j in range(min(p, h))))
    num = np.zeros((m, m))
    den = np.zeros(m)
    for P in Psi:
        PS = P @ Sigma
        num += PS ** 2 / np.diag(Sigma)[None, :]
        den += np.diag(PS @ P.T)
    theta = num / den[:, None]
    return theta / theta.sum(axis=1, keepdims=True)


@checked_counts(non_negative=('n_boot',), whole=('n_boot',))
def connectedness(vols: pd.DataFrame, p: int = 1, H: int = 10, n_boot: int = 0, seed: int = 0, differences: bool = False) -> dict:
    """Diebold-Yilmaz total connectedness of a panel of volatilities (log volatilities recommended): the share of forecast-error variance that comes from OTHER series, ``100 * (sum of
    off-diagonals) / m``, with the directional 'from' and 'to' measures and the net. ``n_boot`` re-estimates on a bootstrap of the VAR residuals for a percentile interval. The statistic is non-negative and biased upwards in finite samples, so near zero the percentile interval lies ABOVE the point estimate (independent series: estimate 0.11, interval 0.13-2): read the interval's upper edge, not its centre. Association
    in the forecast-error sense: it does not say that one market causes another."""
    Y = vols.dropna().diff().dropna().to_numpy() if differences else vols.dropna().to_numpy()
    names = list(vols.columns)
    fit = fit_var(Y, p)
    th = generalized_fevd(fit["A"], fit["Sigma"], H)
    m = len(names)
    off = th.sum() - np.trace(th)
    out = {"names": names, "table": th.tolist(), "total": float(100.0 * off / m), "from_others": (100.0 * (1 - np.diag(th))).tolist(), "to_others": (100.0 * (th.sum(axis=0) - np.diag(th))).tolist(), "p": p, "H": H,
           "n": int(Y.shape[0])}
    out["net"] = (np.array(out["to_others"]) - np.array(out["from_others"])).tolist()
    if n_boot:
        rng = np.random.default_rng(seed)
        T = Y.shape[0]
        E = Y[p:] - np.column_stack([np.ones(T - p)] + [Y[p - j - 1:T - j - 1] for j in range(p)]) @ np.vstack([fit["c"]] + [a.T for a in fit["A"]])
        vals = []
        for _ in range(int(n_boot)):
            idx = rng.integers(0, len(E), len(E))
            Yb = np.empty_like(Y)
            Yb[:p] = Y[:p]
            for t in range(p, T):
                Yb[t] = fit["c"] + sum(fit["A"][j] @ Yb[t - 1 - j] for j in range(p)) + E[idx[t - p]]
            try:
                f2 = fit_var(Yb, p)
                t2 = generalized_fevd(f2["A"], f2["Sigma"], H)
                vals.append(100.0 * (t2.sum() - np.trace(t2)) / m)
            except (ValueError, np.linalg.LinAlgError):
                continue
        if vals:
            out["total_ci95"] = [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
    return out
