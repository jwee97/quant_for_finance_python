"""Realised covariance and realised kernels from **intraday** returns (MASTER_SPEC section 8).

**Daily OHLCV data cannot support these estimators.** Realised covariance sums the outer products of returns over many short intervals inside a day; with one return per day there is one term and nothing
to estimate that the daily return does not already say. The platform's data directory (``data/raw``) holds daily bars only (ETF OHLCV, daily crypto perpetuals), so **no empirical validation of this
module is possible with data the repository holds** and none is claimed: it is implemented on supplied high-frequency return arrays and validated on simulated data with a known integrated covariance and
microstructure noise. ``require_intraday`` is the guard the API uses to refuse daily series.

Definitions (Barndorff-Nielsen, Hansen, Lunde and Shephard; formulas checked against the CREATES working-paper version 2008-63 of the multivariate paper, *not* against the published Journal of
Econometrics 162(2):149-169 (2011) version, and against nothing of the 2008 Econometrica univariate paper beyond its title and pages):

* **realised covariance** ``RC = sum_j x_j x_j'`` over synchronised high-frequency return vectors ``x_j``; consistent for the integrated covariance when there is no noise, and **biased upwards by**
  ``2 n Omega`` (``Omega`` the noise covariance) when the prices carry iid microstructure noise, which is why it is computed on sparse (e.g. 5-minute) grids, optionally subsampled;
* **realised kernel** ``K(X) = sum_{h=-n}^{n} k(h/(H+1)) Gamma_h`` with the realised autocovariances ``Gamma_h = sum_{j=h+1}^n x_j x_{j-h}'`` (``Gamma_{-h} = Gamma_h'``) and a weight function ``k`` with ``k(0) = 1``,
  ``k'(0) = 0`` and a non-negative Fourier transform (Parzen, quadratic spectral, Fejer, ...): **positive semi-definite by construction** (Bochner), consistent for the integrated covariance under iid noise,
  with end effects removed by *jittering* (the first and last ``m`` prices are averaged);
* **bandwidth** ``H* = c* xi^{4/5} n^{3/5}``, ``xi^2 = omega^2 / sqrt(IQ)``, ``c* = (k''(0)^2 / k_{0,0})^{1/5}`` with ``k_{0,0} = int_0^inf k(x)^2 dx`` (``3.5117`` for Parzen; the paper's text prints ``3.51`` and ``3.5134`` follows only from
  a rounded ``k_{0,0} = 0.269``; ``1.7445`` for the quadratic spectral weight, ``k''(0) = -36 pi^2 / 125``, ``k_{0,0} = 1/2``: computed from the same formula, the paper's own value for it is not checked here) with ``omega^2``
  the noise variance estimated by ``RV_dense / (2 n)`` and ``IQ`` the integrated quarticity estimated from sparse returns; in the multivariate case the mean of the assets' univariate bandwidths (an approximation of this
  module, disclosed in the result). The **Bartlett** weight has ``k'(0) = -1 != 0``, so the BNHLS rate theory does not apply (it is not consistent under iid noise); its bandwidth is a **heuristic of this module**: the
  minimiser of ``MSE(H) = (2 n omega^2 / (H+1))^2 + 12 n omega^4 / (H+1)^2 + (4/3) H IQ / n`` (noise bias, noise variance and the variance of the efficient part, for Gaussian white efficient returns with constant
  volatility), i.e. ``H + 1 = (6 n^2 (n + 3) omega^4 / IQ)^{1/3}``, which grows in proportion to ``n`` (the estimator stays inconsistent) and is capped at ``n - 1``;
* **refresh-time sampling** (the synchronisation step for non-synchronous trading): ``tau_1 = max_i t_i^(1)`` and ``tau_{j+1}`` the first time at which every asset has traded after ``tau_j``; the price of asset
  ``i`` at ``tau_j`` is its last trade at or before ``tau_j``.

Everything is per day (the integration interval is the length of the supplied sample); the caller scales.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np

DAILY_ONLY_MESSAGE = ("realised covariance and realised kernels need intraday returns: at least tens of returns inside each day. A daily OHLCV series has one return per day, so there is nothing inside "
                      "the day to sum; the platform holds no intraday data, so these estimators run only on high-frequency return arrays you supply (or on simulations)")


def require_intraday(x, min_obs: int = 60) -> np.ndarray:
    """Refuse a series that cannot be an intraday sample: fewer than ``min_obs`` returns, or non-finite values."""
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] < min_obs:
        raise ValueError(f"{DAILY_ONLY_MESSAGE} (got {a.shape[0] if a.ndim else 0} returns, at least {min_obs} are needed for one interval)")
    if not np.all(np.isfinite(a)):
        raise ValueError("intraday returns contain NaN or infinity")
    return a


# ------------------------------------------------------------------------------------------------------------------------------------ weight functions
def parzen(x):
    x = np.abs(np.asarray(x, dtype=float))
    return np.where(x <= 0.5, 1.0 - 6.0 * x ** 2 + 6.0 * x ** 3, np.where(x <= 1.0, 2.0 * (1.0 - x) ** 3, 0.0))


def bartlett(x):
    return np.clip(1.0 - np.abs(np.asarray(x, dtype=float)), 0.0, None)


def quadratic_spectral(x):
    x = np.abs(np.asarray(x, dtype=float))
    out = np.ones_like(x)
    nz = x > 1e-8
    z = 6.0 * np.pi * x[nz] / 5.0
    out[nz] = 25.0 / (12.0 * np.pi ** 2 * x[nz] ** 2) * (np.sin(z) / z - np.cos(z))
    return out


KERNELS = {"parzen": parzen, "quadratic_spectral": quadratic_spectral, "bartlett": bartlett}


def parzen_bandwidth_constant() -> float:
    """``c* = (k''(0)^2 / k_{0,0})^{1/5}`` for the Parzen weight: ``k''(0) = -12`` and ``k_{0,0} = int_0^1 k_P(x)^2 dx = 151/560 = 0.26964...`` by quadrature, giving ``c* = 3.5117``. (The paper's text prints ``3.51``;
    a printed ``3.5134`` follows only from rounding ``k_{0,0}`` to 0.269; the difference in ``H*`` is 0.05%.)"""
    from scipy.integrate import quad

    k00 = quad(lambda u: float(parzen(u)) ** 2, 0.0, 1.0, points=[0.5])[0]
    return float((144.0 / k00) ** 0.2)


def quadratic_spectral_bandwidth_constant() -> float:
    """``c* = (k''(0)^2 / k_{0,0})^{1/5}`` for the quadratic spectral weight: ``k''(0) = -36 pi^2 / 125`` (from the Taylor series ``k = 1 - z^2/10 + ...``, ``z = 6 pi x / 5``) and
    ``k_{0,0} = int_0^inf k_QS(x)^2 dx = 1/2`` (quadrature), so ``c* = 1.7445``. The BNHLS formula is applied to a kernel of infinite support truncated at ``H``; that is this module's use of it."""
    from scipy.integrate import quad

    k00 = quad(lambda u: float(quadratic_spectral(u)) ** 2, 0.0, np.inf, limit=400)[0]
    return float(((36.0 * np.pi ** 2 / 125.0) ** 2 / k00) ** 0.2)


# ------------------------------------------------------------------------------------------------------------------------------------ realised covariance
@checked_counts(finite=('step',))
def realised_covariance(x, step: int = 1, subsample: bool = True) -> np.ndarray:
    """``sum_j x_j x_j'`` of the (synchronised) return rows ``x`` (n x N). ``step > 1`` sparse-samples: returns are summed over ``step`` consecutive rows (a ``step``-times coarser grid); with ``subsample`` the
    estimate is averaged over the ``step`` possible starting offsets (the 'subsampled RV' of Zhang, Mykland and Ait-Sahalia, 2005; the idea, not their exact corrections), which uses all the data
    while keeping the coarser grid's noise bias. The result is symmetric and positive semi-definite."""
    a = require_intraday(x, 4)
    n = len(a)
    step = int(step)
    if step < 1 or step > n // 2:
        raise ValueError("step must be between 1 and n/2")
    if step == 1:
        return a.T @ a
    offsets = range(step) if subsample else [0]
    acc = np.zeros((a.shape[1], a.shape[1]))
    for o in offsets:
        m = (n - o) // step
        if m < 2:
            continue
        b = a[o:o + m * step].reshape(m, step, -1).sum(axis=1)
        acc += b.T @ b
    return acc / len(list(offsets))


# ------------------------------------------------------------------------------------------------------------------------------------ prices and sampling
def returns_from_prices(prices, jitter: int = 0) -> np.ndarray:
    """First differences of the (synchronised) price rows; with ``jitter = m >= 1`` the first and the last ``m`` prices are replaced by their averages (BNHLS section 2.1: ``X_0 = mean(X_1..X_m)`` and
    ``X_n = mean(X_{N-m+1}..X_N)``), so that the end points record the efficient price with the noise averaged away; the interior prices are kept and ``n = N - 2m + 1`` returns result."""
    p = np.asarray(prices, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if jitter and jitter > 0:
        m = int(jitter)
        if len(p) < 2 * m + 3:
            raise ValueError("too few prices for that much jittering")
        x0 = p[:m].mean(axis=0, keepdims=True)
        xn = p[-m:].mean(axis=0, keepdims=True)
        p = np.vstack([x0, p[m:len(p) - m], xn])
    return np.diff(p, axis=0)


def refresh_time_prices(times: list, prices: list) -> tuple[np.ndarray, np.ndarray]:
    """Refresh-time synchronisation of non-synchronous trades. ``times[i]`` (increasing) and ``prices[i]`` are asset ``i``'s trade times and prices. ``tau_1`` is the latest of the first trade times; ``tau_{j+1}`` is the
    first time every asset has traded strictly after ``tau_j`` (the maximum over assets of the first trade time after ``tau_j``). The price of asset ``i`` at ``tau_j`` is its last trade at or before ``tau_j``.
    Returns ``(tau, P)`` with ``P`` of shape ``(len(tau), N)``. Data are thrown away (the number of refresh times is at most the smallest trade count): the price of synchronisation."""
    n_assets = len(times)
    ts = [np.asarray(t, dtype=float) for t in times]
    ps = [np.asarray(p, dtype=float) for p in prices]
    if any(np.any(np.diff(t) <= 0) for t in ts):
        raise ValueError("trade times must be strictly increasing within each asset")
    tau = [max(t[0] for t in ts)]
    while True:
        nxt = []
        for t in ts:
            k = np.searchsorted(t, tau[-1], side="right")
            if k >= len(t):
                nxt = None
                break
            nxt.append(t[k])
        if nxt is None:
            break
        tau.append(max(nxt))
    tau = np.array(tau)
    out = np.empty((len(tau), n_assets))
    for i in range(n_assets):
        idx = np.searchsorted(ts[i], tau, side="right") - 1
        if (idx < 0).any():
            raise ValueError(f"the refresh time grid starts before the first observation of asset {i}")
        out[:, i] = ps[i][idx]
    return tau, out


# ------------------------------------------------------------------------------------------------------------------------------------ realised kernel
def realised_autocovariance(x: np.ndarray, h: int) -> np.ndarray:
    """``Gamma_h = sum_{j=h+1}^{n} x_j x_{j-h}'`` for ``h >= 0``."""
    a = np.asarray(x, dtype=float)
    if h == 0:
        return a.T @ a
    return a[h:].T @ a[:-h]


def realised_kernel(x, bandwidth: int | None = None, kernel: str = "parzen", noise_variance: float | None = None) -> dict:
    """The multivariate realised kernel ``K(X) = Gamma_0 + sum_{h=1}^{H} k(h/(H+1)) (Gamma_h + Gamma_h')`` of the return rows ``x`` (n x N; synchronised, ideally jittered by ``returns_from_prices``).

    ``bandwidth=None`` uses ``choose_bandwidth`` (``H* = c* xi^{4/5} n^{3/5}`` for Parzen and quadratic spectral; a heuristic MSE rule for Bartlett). The result is positive semi-definite *by construction* for the Parzen
    and Bartlett weights (non-negative Fourier transform, support inside the lags summed). The quadratic spectral weight has infinite support and is **truncated** at ``H``: the truncated sum is not guaranteed to be
    positive semi-definite (``psd_guaranteed`` is False for it; ``min_eigenvalue`` is reported). The Bartlett weight is allowed but is **not** consistent in this setting (BNHLS: ``k'(0) = 0`` is critical) and is offered only to show that. Returns ``covariance``, ``bandwidth``, ``kernel``, ``n`` and the
    smallest eigenvalue."""
    a = require_intraday(x, 20)
    n, p = a.shape
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {list(KERNELS)}")
    info = {}
    if bandwidth is None:
        info = choose_bandwidth(a, kernel=kernel)
        h = info["H"]
    else:
        h = int(bandwidth)
    h = int(min(max(h, 0), n - 1))
    k = KERNELS[kernel]
    out = realised_autocovariance(a, 0)
    for lag in range(1, h + 1):
        w = float(k(lag / (h + 1.0)))
        if w == 0.0:
            continue
        g = realised_autocovariance(a, lag)
        out = out + w * (g + g.T)
    out = (out + out.T) / 2.0
    return {"covariance": out, "bandwidth": h, "kernel": kernel, "n": int(n), "min_eigenvalue": float(np.linalg.eigvalsh(out).min()), "bandwidth_details": info,
            "psd_guaranteed": kernel in ("parzen", "bartlett")}


@checked_counts(positive=('n_sparse',))
def integrated_quarticity(x: np.ndarray, n_sparse: int = 50) -> np.ndarray:
    """Per asset ``IQ = (n_s / 3) sum r^4`` of ``n_s``-return sparse (summed) returns, averaged over all starting offsets (a subsampled realised quarticity), for a unit integration interval."""
    a = require_intraday(x, 20)
    n = len(a)
    step = max(1, n // int(n_sparse))
    iq = np.zeros(a.shape[1])
    for o in range(step):
        m = (n - o) // step
        b = a[o:o + m * step].reshape(m, step, -1).sum(axis=1)
        iq += (m / 3.0) * np.sum(b ** 4, axis=0)
    return iq / step


@checked_counts(positive=('n_sparse',))
def choose_bandwidth(x, kernel: str = "parzen", n_sparse: int = 50) -> dict:
    """The kernel bandwidth ``H`` from the data, per weight function.

    * ``parzen`` and ``quadratic_spectral``: ``H* = c* xi^{4/5} n^{3/5}`` with ``xi^2 = omega^2 / sqrt(IQ)`` and ``c* = (k''(0)^2 / k_{0,0})^{1/5}`` (BNHLS 2008, Econometrica 76(6); working paper CREATES 2008-63);
      ``omega^2 = RV_dense / (2 n)`` per asset (BNHLS section 3.3.1 uses a variant of this) and ``IQ`` from ``integrated_quarticity``.
    * ``bartlett``: ``k'(0) = -1`` violates the BNHLS condition, so there is no published rate; this is a **heuristic of this module**: ``H + 1 = (6 n^2 (n + 3) omega^4 / IQ)^{1/3}`` minimises
      ``(2 n omega^2 / (H+1))^2 + 12 n omega^4 / (H+1)^2 + (4/3) H IQ / n`` (noise bias and variance plus the variance of the efficient part, for Gaussian white efficient returns and constant volatility). It grows
      with ``n`` (inconsistent estimator) and is capped at ``n - 1``.

    The same ``H`` is used for all assets (the mean of the univariate ones), which is an approximation of this module."""
    a = require_intraday(x, 20)
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {list(KERNELS)}")
    n = len(a)
    omega2 = np.sum(a ** 2, axis=0) / (2.0 * n)
    iq = np.maximum(integrated_quarticity(a, n_sparse), 1e-300)
    if kernel == "bartlett":
        h_i = np.cbrt(6.0 * n ** 2 * (n + 3.0) * omega2 ** 2 / iq) - 1.0
        cstar = None
        ref = "heuristic of this module (MSE minimiser for k'(0) = -1; not in BNHLS, which requires k'(0) = 0)"
    else:
        xi2 = omega2 / np.sqrt(iq)
        cstar = parzen_bandwidth_constant() if kernel == "parzen" else quadratic_spectral_bandwidth_constant()
        h_i = cstar * xi2 ** 0.4 * n ** 0.6
        ref = "BNHLS CREATES 2008-63, proposition 3 (checked against the working paper)" + ("; quadratic spectral: the same formula with its own c*, truncated at H" if kernel == "quadratic_spectral" else "")
    h = int(max(1, round(float(np.mean(h_i)))))
    return {"H": min(h, n - 1), "H_by_asset": h_i, "noise_variance": omega2, "integrated_quarticity": iq, "c_star": cstar, "kernel": kernel, "reference": ref}


# ------------------------------------------------------------------------------------------------------------------------------------ simulation
def simulate_noisy_prices(n: int, cov_daily: np.ndarray, noise_sd, seed: int = 0, n_days: int = 1, drift: float = 0.0) -> dict:
    """Efficient log prices with constant integrated covariance ``cov_daily`` per day, observed with iid Gaussian microstructure noise of standard deviation ``noise_sd`` (scalar or per asset) at ``n`` equally spaced
    times per day. Returns ``efficient`` and ``observed`` price arrays of shape ``(n_days, n + 1, N)`` (start of day at row 0). The integrated covariance of each day is ``cov_daily`` in expectation; the
    day's *realised* integrated covariance (sum of the efficient increments' outer products) is returned as ``realised_truth``: the target of an estimator on that sample path is ``cov_daily``, the
    random variation of the efficient increments around it is part of the estimator's error and is what repeated days average out."""
    rng = np.random.default_rng(seed)
    cov = np.asarray(cov_daily, dtype=float)
    p = len(cov)
    chol = np.linalg.cholesky(cov)
    noise = np.broadcast_to(np.asarray(noise_sd, dtype=float), (p,))
    eff = np.empty((n_days, n + 1, p))
    obs = np.empty_like(eff)
    for d in range(n_days):
        inc = rng.standard_normal((n, p)) @ chol.T / np.sqrt(n) + drift / n
        path = np.vstack([np.zeros((1, p)), np.cumsum(inc, axis=0)])
        eff[d] = path
        obs[d] = path + rng.standard_normal(path.shape) * noise
    return {"efficient": eff, "observed": obs, "cov_daily": cov, "noise_sd": noise, "n": n}
