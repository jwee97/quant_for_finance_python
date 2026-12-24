"""Forward variance curves, rough Bergomi, rough Heston and volatility-of-volatility estimation (MASTER_SPEC section 16, rows S16.0.07 - S16.0.10).

Conventions: time in years, ``F`` the forward (rates and dividends enter only through the forward), ``w = sigma^2 T`` total variance, ``k = ln(K/F)``.

Forward variance (S16.0.09)
    The forward variance curve ``xi_0(t) = d/dt E[<ln S>_t]`` is the derivative of the MODEL-FREE total variance ``W(T) = -2 E[ln(S_T / F_T)]`` (the log-contract, i.e. the fair variance-swap strike
    times ``T``); ``model_free_total_variance`` replicates it from a surface by the strip of out-of-the-money options and ``forward_variance_curve`` differentiates it (monotone
    interpolation, so a non-negative curve exists iff ``W`` is non-decreasing; a negative forward variance IS calendar arbitrage in the quotes and is reported, not repaired).

Rough Bergomi (S16.0.07; Bayer, Friz and Gatheral 2016)
    ``V_t = xi_0(t) exp(eta W~_t - eta^2 t^{2H} / 2)``, ``W~_t = sqrt(2H) int_0^t (t-s)^{H-1/2} dW_s``, ``dS/S = sqrt(V) (rho dW + sqrt(1-rho^2) dW_perp)``. The joint Gaussian vector
    ``(W~_{t_i}, W_{t_i})`` is simulated EXACTLY by a Cholesky factor of its covariance (no discretisation of the kernel): ``Cov(W~_s, W~_t) = 2H t^a s^{a+1} / (a+1) 2F1(-a, 1; a+2; s/t)`` for
    ``s <= t``, ``a = H - 1/2`` (derived here from the Euler transformation of the hypergeometric function of the direct integral; checked against numerical quadrature in the tests), and
    ``Cov(W~_t, W_s) = sqrt(2H) / (H + 1/2) (t^{H+1/2} - (t-s)_+^{H+1/2})``. Only the time discretisation of the stock (left-point variance on the grid) is approximate. Option prices use the
    conditional Monte Carlo estimator ``E[ BS(F e^{x}, K, (1-rho^2) int V) ]``, ``x = rho int sqrt(V) dW - rho^2/2 int V``, which integrates the independent Brownian motion out analytically,
    corrected so that ``E[F e^x]`` equals ``F`` exactly in the sample (martingale correction). The standard errors reported are those of the sample mean (no claim about discretisation bias).

Rough Heston (S16.0.08; El Euch and Rosenbaum 2019)
    ``V_t = V_0 + 1/Gamma(alpha) int_0^t (t-s)^{alpha-1} [lam (theta - V_s) ds + nu sqrt(V_s) dW_s]``, ``alpha = H + 1/2``. Its characteristic function is
    ``E exp(i a X_t) = exp(lam theta int_0^t h(a,s) ds + V_0 I^{1-alpha} h(a,t))`` where ``h`` solves the fractional Riccati equation
    ``D^alpha h = (-a^2 - i a)/2 + (i a rho nu - lam) h + nu^2 h^2 / 2``, ``h(0) = 0``. It is solved by the Adams predictor-corrector scheme of Diethelm, Ford and Freed (vectorised over ``a``);
    for ``alpha = 1`` this is the Heston Riccati equation and the characteristic function equals ``levy.Heston.cf`` (tested). The mean variance is ``theta + (V_0 - theta) E_alpha(-lam t^alpha)``
    (Mittag-Leffler), which is the forward variance curve of the model.

Volatility of volatility (S16.0.10)
    * implied: ``vol_of_vol_from_smile`` inverts the small-maturity lognormal stochastic-volatility smile ``sigma(k) = alpha + rho nu k / 2 + (2 - 3 rho^2) nu^2 k^2 / (12 alpha)`` (the expansion of
      Hagan's formula for ``beta = 1``; checked against ``pricing.sabr_vol``): skew ``s = rho nu / 2``, curvature ``c = (2 - 3 rho^2) nu^2 / (6 alpha)``, hence ``nu^2 = 3 alpha c + 6 s^2``.
      It is the vol-of-vol of a lognormal-volatility model that reproduces the smile; it is NOT a market quantity (there are no VVIX-type options on the platform).
    * realised: ``realised_vol_of_vol`` of a series of realised variances with the bias from the sampling noise of squared returns removed under the stated assumption, with a block bootstrap
      interval; ``estimate_hurst`` is the log-volatility increment scaling regression of Gatheral, Jaisson and Rosenbaum (2018) and is biased towards zero when the log-volatility proxy is noisy
      (shown in the tests and the docs: estimates from daily-return proxies are NOT evidence of rough volatility).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
from scipy import integrate, interpolate, special
from scipy.stats import norm

from .arbfree import forward_call
from .pricing import bsm_price


# ================================================================================================================ forward variance
def model_free_total_variance(w_fun, T: float, k_half_width: float | None = None, n: int = 4001) -> dict:
    """``W(T) = -2 E[ln(S_T/F_T)] = 2 int (OTM option price per unit forward) / K^2 dK`` evaluated on the surface ``w_fun(k, T)``: puts for ``K < F``, calls for ``K > F``, in the variable
    ``k = ln K`` (``dK / K^2 = e^{-k} dk``). The grid ``|k| <= k_half_width`` (default ``12 sqrt(w_ATM) + 3``) truncates the integral from below (the missing tails are non-negative), so the value
    returned is a LOWER bound; ``truncation_bound`` adds the part of the integral outside the grid under the assumption that the edge total variance persists, an upper estimate."""
    if not T > 0:
        raise ValueError("T must be positive")
    w0 = float(w_fun(np.array([0.0]), T)[0])
    if not w0 > 0:
        raise ValueError("the surface must have positive total variance at the money")
    hw = k_half_width if k_half_width is not None else 12.0 * math.sqrt(w0) + 3.0
    k = np.linspace(-hw, hw, int(n))
    w = np.asarray(w_fun(k, T), float)
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("the surface must have finite positive total variance on the whole grid")
    c = forward_call(k, w)
    otm = np.where(k >= 0, c, c - (1.0 - np.exp(k)))                              # put by parity below the forward
    integrand = 2.0 * otm * np.exp(-k)
    val = float(integrate.simpson(integrand, x=k))
    # tails beyond the grid: puts decay like e^{k} (small), calls like e^{-k}; evaluate the edge integrand and assume it decays geometrically with rate 1
    tail = float(integrand[0] + integrand[-1])
    return {"total_variance": val, "truncation_bound": val + tail, "k_grid": [float(k[0]), float(k[-1]), int(n)], "T": float(T), "fair_variance_strike": val / T}


def forward_variance_curve(T, total_var) -> dict:
    """Forward variance ``xi_0(t) = dW/dt`` from model-free total variances ``W(T_i)`` (``T`` increasing, ``W(0) = 0`` implied).

    A monotone cubic (PCHIP) interpolant of ``W`` through ``(0, 0), (T_i, W_i)``, differentiated: when ``W`` is non-decreasing the curve is non-negative everywhere. A DECREASING ``W`` between
    two expiries gives a negative forward variance on that interval: ``negative_intervals`` lists them (calendar arbitrage in the quotes) and the curve is then built from the cumulative
    maximum so that downstream code can run, with ``repaired = True``."""
    T = np.asarray(T, float)
    W = np.asarray(total_var, float)
    if T.ndim != 1 or T.shape != W.shape or len(T) < 2 or np.any(np.diff(T) <= 0) or np.any(T <= 0) or not np.all(np.isfinite(W)) or np.any(W <= 0):
        raise ValueError("forward_variance_curve needs at least two increasing positive expiries and positive finite total variances")
    neg = [{"from": float(T[i]), "to": float(T[i + 1]), "forward_variance": float((W[i + 1] - W[i]) / (T[i + 1] - T[i]))} for i in range(len(T) - 1) if W[i + 1] < W[i]]
    first = float(W[0] / T[0])
    Wm = np.maximum.accumulate(W)
    interp = interpolate.PchipInterpolator(np.r_[0.0, T], np.r_[0.0, Wm])
    deriv = interp.derivative()

    def xi0(t):
        t = np.asarray(t, float)
        return np.where(t <= T[-1], deriv(np.minimum(t, T[-1])), deriv(T[-1]))
    fwd_between = [{"from": float(T[i]), "to": float(T[i + 1]), "forward_variance": float((W[i + 1] - W[i]) / (T[i + 1] - T[i]))} for i in range(len(T) - 1)]
    return {"xi0": xi0, "negative_intervals": neg, "repaired": bool(neg), "forward_between_expiries": fwd_between, "first_interval_forward": first,
            "integrated": lambda t: np.asarray(interp(np.minimum(np.asarray(t, float), T[-1]))) + np.maximum(np.asarray(t, float) - T[-1], 0) * float(deriv(T[-1]))}


# ================================================================================================================== rough Bergomi
def volterra_cov(s, t, H: float):
    """``Cov(W~_s, W~_t)`` of the Riemann-Liouville process ``W~_t = sqrt(2H) int_0^t (t-u)^{H-1/2} dW_u`` (broadcasting; symmetric): ``2H t^a s^{a+1}/(a+1) 2F1(-a, 1; a+2; s/t)``, ``s <= t``,
    ``a = H - 1/2``; equals ``t^{2H}`` on the diagonal."""
    s, t = np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float))
    lo, hi = np.minimum(s, t), np.maximum(s, t)
    a = H - 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hi > 0, lo / np.where(hi > 0, hi, 1.0), 0.0)
        val = 2.0 * H * hi ** a * lo ** (a + 1.0) / (a + 1.0) * special.hyp2f1(-a, 1.0, a + 2.0, ratio)
    return np.where(lo <= 0, 0.0, np.where(hi == lo, hi ** (2 * H), val))


def volterra_w_cov(t, s, H: float):
    """``Cov(W~_t, W_s) = sqrt(2H)/(H+1/2) (t^{H+1/2} - (t-s)_+^{H+1/2})`` for ``s <= t`` and ``sqrt(2H)/(H+1/2) t^{H+1/2}`` is the value at ``s >= t``... ``(t - s)_+`` is the positive part; for
    ``s >= t`` the integral stops at ``t``."""
    t, s = np.broadcast_arrays(np.asarray(t, float), np.asarray(s, float))
    c = math.sqrt(2 * H) / (H + 0.5)
    return c * (t ** (H + 0.5) - np.maximum(t - s, 0.0) ** (H + 0.5))


class RoughBergomi:
    """``V_t = xi0(t) exp(eta W~_t - eta^2 t^{2H}/2)``; ``xi0`` is a float (flat) or a callable forward-variance curve."""

    def __init__(self, H: float, eta: float, rho: float, xi0=0.04):
        if not (0.0 < H < 1.0 and eta >= 0 and -1.0 < rho < 1.0):
            raise ValueError("rough Bergomi needs 0 < H < 1, eta >= 0 and -1 < rho < 1")
        self.H, self.eta, self.rho = float(H), float(eta), float(rho)
        self.xi0 = xi0 if callable(xi0) else (lambda t, c=float(xi0): np.full_like(np.asarray(t, float), c))
        if not callable(xi0) and not xi0 > 0:
            raise ValueError("xi0 must be positive")

    def _chol(self, grid):
        t = grid[1:]
        m = len(t)
        cov = np.zeros((2 * m, 2 * m))
        cov[:m, :m] = volterra_cov(t[:, None], t[None, :], self.H)
        cov[m:, m:] = np.minimum(t[:, None], t[None, :])
        cwz = volterra_w_cov(t[:, None], t[None, :], self.H)                          # [i, j] = Cov(W~_{t_i}, W_{t_j})
        cov[:m, m:] = cwz
        cov[m:, :m] = cwz.T
        jitter = 1e-12 * np.trace(cov) / (2 * m)
        for _ in range(6):
            try:
                return np.linalg.cholesky(cov + jitter * np.eye(2 * m))
            except np.linalg.LinAlgError:
                jitter *= 100
        raise np.linalg.LinAlgError("the covariance of the Volterra process is not numerically positive definite at this grid")

    def simulate(self, T: float, n_steps: int, n_paths: int, seed: int = 0, antithetic: bool = True, chunk: int = 20000) -> dict:
        """Cumulative quantities on the grid ``t_i = i T / n_steps`` for each path: ``x_i`` (``rho sum sqrt(V) dW - rho^2/2 sum V dt``), ``iv_i`` (``sum V dt``), and the left-point variances
        (``V`` at the grid, shape ``[n_paths, n_steps + 1]``, not stored beyond the mean to bound memory unless ``n_paths`` is small). Returns arrays of shape ``[n_paths, n_steps + 1]`` for
        ``x`` and ``int_v`` and the Monte Carlo mean of ``V_t`` for the check ``E V_t = xi0(t)``."""
        if not (T > 0 and 2 <= n_steps <= 600 and 2 <= n_paths <= 2_000_000):
            raise ValueError("T > 0, 2 <= n_steps <= 600 and 2 <= n_paths <= 2,000,000 are needed")
        grid = np.linspace(0.0, T, n_steps + 1)
        L = self._chol(grid)
        m = n_steps
        dt = T / n_steps
        rng = np.random.default_rng(seed)
        x_all, v_all = np.empty((n_paths, n_steps + 1)), np.empty((n_paths, n_steps + 1))
        meanV = np.zeros(n_steps + 1)
        xi = self.xi0(grid)
        if np.any(xi <= 0) or not np.all(np.isfinite(xi)):
            raise ValueError("the forward variance curve must be positive and finite on [0, T]")
        done = 0
        while done < n_paths:
            nb = min(chunk, n_paths - done)
            half = (nb + 1) // 2 if antithetic else nb
            z = rng.standard_normal((2 * m, half))
            if antithetic:
                z = np.concatenate([z, -z], axis=1)[:, :nb]
            g = L @ z                                                              # rows: W~ at t_1..t_m, then W at t_1..t_m
            wt = np.vstack([np.zeros((1, nb)), g[:m]])                             # [n_steps + 1, nb]
            w = np.vstack([np.zeros((1, nb)), g[m:]])
            dW = np.diff(w, axis=0)
            V = xi[:, None] * np.exp(self.eta * wt - 0.5 * self.eta ** 2 * grid[:, None] ** (2 * self.H))
            Vl = V[:-1]
            inc_x = self.rho * np.sqrt(Vl) * dW - 0.5 * self.rho ** 2 * Vl * dt       # left-point
            x_all[done:done + nb, 1:] = np.cumsum(inc_x, axis=0).T
            v_all[done:done + nb, 1:] = np.cumsum(Vl * dt, axis=0).T
            x_all[done:done + nb, 0] = 0.0
            v_all[done:done + nb, 0] = 0.0
            meanV += V.sum(axis=1)
            done += nb
        return {"grid": grid, "x": x_all, "int_v": v_all, "mean_V": meanV / n_paths, "xi0": xi, "n_paths": n_paths, "antithetic": bool(antithetic), "seed": int(seed)}

    def price_from(self, sim: dict, idx: int, K, F: float = 1.0, call: bool = True, martingale_correction: bool = True) -> dict:
        """Prices at grid index ``idx`` (maturity ``grid[idx]``) for strikes ``K`` by the conditional Monte Carlo estimator, with standard errors, implied volatilities and the standard
        error of the implied volatility (delta method through the Black vega)."""
        K = np.atleast_1d(np.asarray(K, float))
        T = float(sim["grid"][idx])
        x = sim["x"][:, idx]
        v = (1.0 - self.rho ** 2) * sim["int_v"][:, idx]
        e = np.exp(x)
        scale = 1.0 / e.mean() if martingale_correction else 1.0
        S = F * e * scale
        prices, ses = [], []
        for kk in K:
            b = _black_total(S, kk, v, call)
            prices.append(float(b.mean()))
            ses.append(float(b.std(ddof=1) / math.sqrt(len(b))))
        prices, ses = np.array(prices), np.array(ses)
        iv = np.array([_implied_vol(p, F, kk, T, call) for p, kk in zip(prices, K)])
        vega = np.array([_vega(F, kk, T, s) if s == s else float("nan") for kk, s in zip(K, iv)])
        return {"T": T, "strikes": K, "price": prices, "se": ses, "iv": iv, "iv_se": ses / vega, "martingale_scale": float(scale)}

    def price(self, K, T: float, n_steps: int = 100, n_paths: int = 100_000, F: float = 1.0, call: bool = True, seed: int = 0) -> dict:
        sim = self.simulate(T, n_steps, n_paths, seed)
        return self.price_from(sim, n_steps, K, F, call)


def _black_total(S, K, v, call=True):
    """Black price (zero rates) of an option on ``S`` with total variance ``v`` (arrays), vectorised, intrinsic value where ``v = 0``."""
    sv = np.sqrt(np.maximum(v, 1e-300))
    d1 = (np.log(S / K) + 0.5 * v) / sv
    d2 = d1 - sv
    c = S * norm.cdf(d1) - K * norm.cdf(d2)
    p = c - S + K
    out = c if call else p
    return np.where(v > 1e-14, out, np.maximum(S - K, 0.0) if call else np.maximum(K - S, 0.0))


def _implied_vol(price, F, K, T, call=True):
    """Black implied volatility (zero rates) by bracketing; NaN outside the no-arbitrage bounds."""
    from scipy.optimize import brentq
    intr = max(F - K, 0.0) if call else max(K - F, 0.0)
    upper = F if call else K
    if not (intr + 1e-14 < price < upper - 1e-14):
        return float("nan")
    f = lambda s: float(_black_total(np.array([F]), K, np.array([s * s * T]), call)[0]) - price   # noqa: E731
    try:
        return float(brentq(f, 1e-6, 5.0, xtol=1e-12))
    except ValueError:
        return float("nan")


def _vega(F, K, T, sigma):
    d1 = (math.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
    return F * norm.pdf(d1) * math.sqrt(T)


def atm_skew_term_structure(sim: dict, rb: RoughBergomi, indices, h: float = 0.04, F: float = 1.0) -> dict:
    """At-the-money skew ``psi(T) = |d sigma / d k|`` at ``k = 0`` by a central difference of implied volatilities at ``k = +-h`` (the same simulation for every maturity: common random
    numbers), for the grid indices ``indices``; and the log-log slope against ``T`` (the Bayer-Friz-Gatheral / Fukasawa prediction for the model is ``H - 1/2``)."""
    Ts, psi, se = [], [], []
    for i in indices:
        r = rb.price_from(sim, int(i), [F * math.exp(-h), F * math.exp(h)], F, call=True)
        Ts.append(r["T"])
        psi.append(abs((r["iv"][1] - r["iv"][0]) / (2 * h)))
        se.append(float(math.hypot(r["iv_se"][0], r["iv_se"][1]) / (2 * h)))
    Ts, psi = np.array(Ts), np.array(psi)
    ok = np.isfinite(psi) & (psi > 0)
    slope = float(np.polyfit(np.log(Ts[ok]), np.log(psi[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")
    return {"T": Ts, "skew": psi, "skew_se": np.array(se), "loglog_slope": slope}


# =================================================================================================================== rough Heston
class RoughHeston:
    """Rough Heston with ``V_0 = v0``, mean reversion ``lam`` towards ``theta``, vol-of-vol ``nu``, correlation ``rho`` and Hurst index ``H`` (``alpha = H + 1/2`` in ``(1/2, 1]``)."""

    def __init__(self, v0: float, lam: float, theta: float, nu: float, rho: float, H: float):
        if not (v0 > 0 and lam >= 0 and theta > 0 and nu > 0 and -1 < rho < 1 and 0 < H <= 0.5):
            raise ValueError("rough Heston needs v0, theta, nu > 0, lam >= 0, -1 < rho < 1 and 0 < H <= 1/2")
        self.v0, self.lam, self.theta, self.nu, self.rho, self.H = (float(x) for x in (v0, lam, theta, nu, rho, H))
        self.alpha = self.H + 0.5

    # ------------------------------------------------------------------------------------------------------------------ Riccati
    def riccati(self, a, T: float, n_steps: int = 200):
        """``h(a, t_j)`` on ``t_j = j T / n_steps`` by the Adams predictor-corrector scheme: array ``[n_steps + 1, len(a)]`` (complex ``a`` allowed)."""
        a = np.atleast_1d(np.asarray(a, dtype=complex))
        al, n = self.alpha, int(n_steps)
        dt = T / n
        c1 = 0.5 * (-a * a - 1j * a)
        c2 = 1j * a * self.rho * self.nu - self.lam
        c3 = 0.5 * self.nu ** 2
        F = lambda h: c1 + c2 * h + c3 * h * h       # noqa: E731
        h = np.zeros((n + 1, a.size), dtype=complex)
        Fh = np.zeros_like(h)
        Fh[0] = F(h[0])
        g1, g2 = math.gamma(al), math.gamma(al + 2.0)
        dta = dt ** al
        j = np.arange(n + 1, dtype=float)
        err = np.errstate(all="ignore")
        err.__enter__()
        for m in range(n):                                                           # compute h_{m+1}; for large |a| the explicit scheme can overflow: the caller checks finiteness
            idx = np.arange(m + 1)
            b = dta / al * ((m + 1 - idx) ** al - (m - idx) ** al)
            pred = (b @ Fh[:m + 1]) / g1
            aw = np.empty(m + 1)
            aw[0] = m ** (al + 1) - (m - al) * (m + 1) ** al
            if m >= 1:
                jj = np.arange(1, m + 1)
                aw[1:] = (m - jj + 2) ** (al + 1) + (m - jj) ** (al + 1) - 2 * (m - jj + 1) ** (al + 1)
            h[m + 1] = dta / g2 * (F(pred) + aw @ Fh[:m + 1])
            Fh[m + 1] = F(h[m + 1])
        err.__exit__(None, None, None)
        return h

    def _integrals(self, h, T: float):
        """``int_0^T h ds`` (trapezoid, second order) and ``I^{1-alpha} h (T)`` (product integration of the piecewise-linear interpolant, exact weights)."""
        n = h.shape[0] - 1
        dt = T / n
        i1 = dt * (0.5 * h[0] + h[1:-1].sum(axis=0) + 0.5 * h[-1])
        p = 1.0 - self.alpha                                                          # order of the fractional integral, in [0, 1/2)
        if p <= 1e-14:
            return i1, h[-1]
        # I^p h(T) = 1/Gamma(p) int_0^T (T - s)^{p-1} h(s) ds ; h linear on [t_j, t_{j+1}]; u = T - s
        u0 = (n - np.arange(n)) * dt                  # T - t_j
        u1 = (n - np.arange(n) - 1) * dt              # T - t_{j+1}
        m0 = (u0 ** p - u1 ** p) / p                  # int u^{p-1} du over the cell
        m1 = (u0 ** (p + 1) - u1 ** (p + 1)) / (p + 1)         # int u^p du
        # h(s) = h_j + (h_{j+1} - h_j) (s - t_j)/dt, s - t_j = u0 - u
        wl = (u0 * m0 - m1) / dt                      # weight of the slope term:  int (u0 - u) u^{p-1} du / dt
        coef_hj = m0 - wl
        coef_hj1 = wl
        val = (coef_hj[:, None] * h[:-1] + coef_hj1[:, None] * h[1:]).sum(axis=0) / math.gamma(p)
        return i1, val

    def cf(self, a, T: float, n_steps: int = 200):
        """``E exp(i a X_T)`` with ``X = ln(S_T / F_T)`` (so the characteristic function of the log-forward-moneyness; martingale: value 1 at ``a = -i``)."""
        a = np.atleast_1d(np.asarray(a, dtype=complex))
        h = self.riccati(a, T, n_steps)
        with np.errstate(all="ignore"):
            i1, ip = self._integrals(h, T)
            return np.exp(self.lam * self.theta * i1 + self.v0 * ip)

    # ------------------------------------------------------------------------------------------------------------ mean variance
    def mean_variance(self, t):
        """``E V_t = theta + (V_0 - theta) E_alpha(-lam t^alpha)`` with the Mittag-Leffler function ``E_alpha`` (series; exact for the arguments the platform uses, ``lam t^alpha <= 30``)."""
        t = np.atleast_1d(np.asarray(t, float))
        z = -self.lam * t ** self.alpha
        return self.theta + (self.v0 - self.theta) * mittag_leffler(self.alpha, z)

    def forward_variance_curve(self, t):
        return self.mean_variance(t)

    # --------------------------------------------------------------------------------------------------------------- prices
    def call_prices(self, K, T: float, F: float = 1.0, n_steps: int = 200, n_u: int = 160, u_max: float | None = None) -> np.ndarray:
        """Undiscounted call prices by the Lewis (2001) formula ``C = F - sqrt(F K)/pi int_0^inf Re[e^{i u x} phi(u - i/2)] / (u^2 + 1/4) du``, ``x = ln(F/K)``, ``phi`` the
        characteristic function of ``ln(S_T/F)``; Gauss-Legendre on ``[0, u_max]`` (default chosen from the Heston-like decay ``exp(-sqrt(v0)... )`` conservatively: 120)."""
        K = np.atleast_1d(np.asarray(K, float))
        ub = 120.0 if u_max is None else float(u_max)
        x, w = np.polynomial.legendre.leggauss(n_u)
        u = 0.5 * ub * (x + 1.0)
        wu = 0.5 * ub * w
        phi = self.cf(u - 0.5j, T, n_steps)
        bad = ~np.isfinite(phi)
        if bad.any():                                                                  # the explicit scheme overflowed for large |u|: acceptable only where the characteristic function is already negligible
            first = int(np.argmax(bad))
            if first == 0 or np.max(np.abs(phi[max(first - 3, 0):first])) > 1e-4:
                raise ValueError("the fractional Riccati scheme is unstable at these frequencies for this many steps: increase n_steps or lower u_max")
            phi = np.where(np.arange(len(u)) >= first, 0.0, np.nan_to_num(phi))
        elif abs(phi[-1]) > 1e-7 * ub:
            raise ValueError("the characteristic function has not decayed at u_max: raise u_max (the integral would be truncated)")
        xk = np.log(F / K)
        integ = np.real(np.exp(1j * np.outer(xk, u)) * phi[None, :]) / (u ** 2 + 0.25)[None, :]
        return F - np.sqrt(F * K) / math.pi * (integ @ wu)

    def implied_vols(self, K, T: float, F: float = 1.0, **kw) -> np.ndarray:
        c = self.call_prices(K, T, F, **kw)
        return np.array([_implied_vol(float(p), F, float(k), T, True) for p, k in zip(c, np.atleast_1d(K))])


def mittag_leffler(alpha: float, z) -> np.ndarray:
    """``E_alpha(z) = sum_k z^k / Gamma(alpha k + 1)`` for ``z <= 0`` and ``alpha in (0, 1]``.

    The power series loses ``exp(|z|^{1/alpha})`` in cancellation, so it is used only while ``|z|^{1/alpha} <= 10`` (error below 1e-11). Beyond that the complete-monotonicity integral
    ``E_alpha(-t^alpha) = (sin(alpha pi) / pi) int_0^inf r^{alpha-1} e^{-r t} / (r^{2 alpha} + 2 r^alpha cos(alpha pi) + 1) dr`` (Mainardi; checked in the tests against the closed form
    ``E_{1/2}(-x) = e^{x^2} erfc(x)`` and the series) is integrated by adaptive quadrature."""
    z = np.atleast_1d(np.asarray(z, float))
    if np.any(z > 0) or not (0.0 < alpha <= 1.0) or not np.all(np.isfinite(z)):
        raise ValueError("mittag_leffler is implemented for finite z <= 0 and 0 < alpha <= 1")
    out = np.empty_like(z)
    for i, zz in enumerate(z):
        if alpha == 1.0:
            out[i] = math.exp(zz)
        elif zz == 0.0:
            out[i] = 1.0
        elif abs(zz) ** (1.0 / alpha) <= 10.0:
            k = np.arange(0, 200)
            out[i] = float(np.sum(zz ** k / special.gamma(alpha * k + 1.0)))
        else:
            t = abs(zz) ** (1.0 / alpha)
            c = math.cos(alpha * math.pi)
            f = lambda r: r ** (alpha - 1.0) * math.exp(-r * t) / (r ** (2 * alpha) + 2 * r ** alpha * c + 1.0)      # noqa: E731
            # substitute r = u^(1/alpha) to remove the integrable singularity r^(alpha-1) at the origin: dr = u^(1/alpha - 1)/alpha du, r^(alpha-1) dr = du / alpha
            g = lambda u: math.exp(-(u ** (1.0 / alpha)) * t) / (u ** 2 + 2 * u * c + 1.0) / alpha          # noqa: E731
            val = integrate.quad(g, 0.0, 1.0, limit=200, epsabs=1e-14, epsrel=1e-12)[0] + integrate.quad(g, 1.0, np.inf, limit=200, epsabs=1e-14, epsrel=1e-12)[0]
            out[i] = math.sin(alpha * math.pi) / math.pi * val
    return out


# ===================================================================================================== volatility of volatility
def vol_of_vol_from_smile(k, iv, window: float = 0.12, min_points: int = 5) -> dict:
    """Implied lognormal vol-of-vol, correlation, ATM vol and skew from one short-maturity smile: a quadratic ``sigma(k) = alpha + s k + c k^2/2`` is fitted to the quotes with ``|k| <= window``
    and ``nu^2 = 3 alpha c + 6 s^2``, ``rho = 2 s / nu`` (see the module docstring). ``valid`` is False when ``nu^2 <= 0`` (a smile flatter than the lognormal-SV expansion allows) or
    ``|rho| > 1``. Only meaningful for short maturities: the expansion is to second order in ``k`` and first order in ``T``."""
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    sel = np.abs(k) <= window
    if sel.sum() < min_points or not np.all(np.isfinite(iv[sel])):
        raise ValueError(f"need at least {min_points} finite quotes with |k| <= {window}")
    A = np.vander(k[sel], 3, increasing=True)
    coef, res, *_ = np.linalg.lstsq(A, iv[sel], rcond=None)
    alpha, s, c = float(coef[0]), float(coef[1]), float(2 * coef[2])
    nu2 = 3.0 * alpha * c + 6.0 * s * s
    nu = math.sqrt(nu2) if nu2 > 0 else float("nan")
    rho = 2.0 * s / nu if nu2 > 0 else float("nan")
    return {"atm_vol": alpha, "skew": s, "curvature": c, "vol_of_vol": nu, "rho": rho, "valid": bool(nu2 > 0 and abs(rho) <= 1.0), "n_points": int(sel.sum()),
            "heston_xi_equivalent": float(2.0 * nu * alpha) if nu2 > 0 else float("nan")}


@checked_counts(non_negative=('n_boot',), positive=('step', 'block'), whole=('step', 'n_boot', 'block'))
def realised_vol_of_vol(rv, window: int, step: int | None = None, periods_per_year: float = 252.0, correct_noise: bool = True, n_boot: int = 0, block: int = 5, seed: int = 0,
                        smoothing_correction: bool = True) -> dict:
    """Annualised vol-of-vol of ``ln RV`` from a series of realised variances ``rv`` each computed from ``window`` consecutive squared daily returns.

    Non-overlapping observations ``ln RV_i`` spaced ``step = window`` days apart (default); ``Var(Delta ln RV) = nu^2 step / P + 2 * 2/window`` for Gaussian returns with constant variance
    inside each window (``Var(ln chi^2_w / w) ~ 2/w`` for each of the two windows), so with ``correct_noise`` the second term is subtracted (floored at zero: ``nu = 0`` when the
    observed variance is not larger than the noise). A window average smooths the variance process: for a Brownian log-variance the difference of two ADJACENT window means has variance
    ``2/3`` of the point increment at lag ``window`` (``int int (w - |s - u|) / w^2 = 2w/3``), so with ``smoothing_correction`` the signal variance is multiplied by ``3/2`` (an assumption
    about the dynamics: mean reversion within a window makes it slightly too large; the tests measure the residual bias). ``periods_per_year`` converts ``step`` days into years. ``n_boot > 0`` adds a moving-block bootstrap interval for ``nu``."""
    r = np.asarray(rv, float)
    r = r[np.isfinite(r)]
    st = int(window if step is None else step)
    if r.size < 5 * st or np.any(r <= 0) or window < 2 or st < 1:
        raise ValueError("need positive realised variances, window >= 2 and at least 5 observations spaced step days apart")
    x = np.log(r)[::st]
    d = np.diff(x)

    def nu_of(dd):
        v = float(np.var(dd, ddof=1))
        noise = 4.0 / window if correct_noise else 0.0
        return math.sqrt(max(v - noise, 0.0) * (1.5 if smoothing_correction else 1.0) * periods_per_year / st)

    out = {"vol_of_vol": nu_of(d), "naive": float(math.sqrt(np.var(d, ddof=1) * periods_per_year / st)), "n_increments": int(d.size), "noise_variance": float(4.0 / window) if correct_noise else 0.0, "smoothing_correction": bool(smoothing_correction)}
    if n_boot:
        rng = np.random.default_rng(seed)
        nb = max(d.size // block, 1)
        vals = []
        for _ in range(int(n_boot)):
            starts = rng.integers(0, max(d.size - block + 1, 1), nb)
            vals.append(nu_of(np.concatenate([d[s:s + block] for s in starts])))
        out["ci95"] = [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
    return out


@checked_counts(positive=('dt',))
def simulate_fbm(H: float, n: int, seed: int = 0, dt: float = 1.0) -> np.ndarray:
    """Exact fractional Brownian motion ``B^H`` at ``dt, 2dt, ..., n dt`` by the Cholesky factor of ``(t^{2H} + s^{2H} - |t-s|^{2H}) / 2``: ``n <= 4000``."""
    if not (0 < H < 1 and 2 <= n <= 4000):
        raise ValueError("0 < H < 1 and 2 <= n <= 4000")
    t = dt * np.arange(1, n + 1, dtype=float)
    cov = 0.5 * (t[:, None] ** (2 * H) + t[None, :] ** (2 * H) - np.abs(t[:, None] - t[None, :]) ** (2 * H))
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(n))
    return np.r_[0.0, L @ np.random.default_rng(seed).standard_normal(n)]


def estimate_hurst(log_vol, lags=(1, 2, 3, 4, 5, 6, 8, 10), qs=(0.5, 1.0, 1.5, 2.0)) -> dict:
    """Gatheral, Jaisson and Rosenbaum (2018): ``m(q, D) = mean |x_{t+D} - x_t|^q ~ D^{q H}``. For each ``q`` the slope of ``ln m`` on ``ln D`` is ``zeta_q``; ``H`` is the slope of ``zeta_q``
    on ``q`` (through the origin). Returns ``H`` and the ``zeta_q``. Biased towards 0 when ``x`` is a noisy proxy of the log-volatility."""
    x = np.asarray(log_vol, float)
    x = x[np.isfinite(x)]
    lags = [int(d) for d in lags if 0 < d < x.size // 4]
    if len(lags) < 3 or x.size < 50:
        raise ValueError("need at least 50 observations and three usable lags")
    zeta = []
    for q in qs:
        m = [np.mean(np.abs(x[d:] - x[:-d]) ** q) for d in lags]
        zeta.append(np.polyfit(np.log(lags), np.log(m), 1)[0])
    zeta = np.array(zeta)
    qa = np.array(qs, float)
    H = float(np.sum(qa * zeta) / np.sum(qa * qa))
    return {"H": H, "zeta": {str(q): float(z) for q, z in zip(qs, zeta)}, "lags": lags}
