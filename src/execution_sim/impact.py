"""Market impact: Almgren-Chriss temporary and permanent impact in discrete time (exact), transient impact with resilience (Obizhaeva-Wang), Kyle's lambda, and the square-root law (S19.0.05, S19.0.06).

Almgren-Chriss (2000), discrete time, a program that SELLS ``X`` shares in ``N`` intervals of length ``tau = T / N`` (a buy program is the mirror image). Holdings ``x_0 = X, x_1, ..., x_N = 0``,
trades ``n_k = x_{k-1} - x_k``::

    S_k   = S_{k-1} + sigma sqrt(tau) xi_k - gamma n_k                     (permanent impact: linear, gamma per share sold)
    S~_k  = S_{k-1} - (eps sgn(n_k) + (eta / tau) n_k)                       (the price actually received: temporary impact eps per share plus eta per unit of trading rate)

The implementation shortfall ``C = X S_0 - sum n_k S~_k`` is, path by path, an exact sum of three parts (:func:`simulate_ac`):

    C = - sum_k n_k sum_{j<k} sigma sqrt(tau) xi_j        market noise            (mean 0)
        + gamma sum_k n_k sum_{j<k} n_j                    permanent impact        = (gamma / 2)(X^2 - sum n_k^2)
        + sum_k n_k (eps sgn(n_k) + (eta / tau) n_k)       temporary impact        = eps sum|n_k| + (eta / tau) sum n_k^2

so ``E[C] = gamma X^2 / 2 + eps sum|n_k| + (eta~ / tau) sum n_k^2`` with ``eta~ = eta - gamma tau / 2`` (the form of the paper), and ``Var[C] = sigma^2 tau sum_{k=1}^{N-1} x_k^2``.
**The permanent part is attributed by origin**: earlier trades move the prices at which later trades happen. In the continuous limit it is ``gamma X^2 / 2`` whatever the schedule; at finite ``N`` it
depends on the schedule through ``sum n_k^2`` (it is smaller for a faster, more concentrated program).

The schedule that minimises ``E[C] + lambda Var[C]`` satisfies ``x_{k-1} - 2 x_k + x_{k+1} = kappa~^2 tau^2 x_k`` with ``kappa~^2 = lambda sigma^2 / eta~``, i.e. ``x_j = X sinh(kappa (T - t_j)) /
sinh(kappa T)`` with ``cosh(kappa tau) = 1 + kappa~^2 tau^2 / 2`` (the DISCRETE kappa). ``src/microstructure/execution.py`` uses the continuous ``kappa = sqrt(lambda sigma^2 / eta)`` and ``eta`` in place
of ``eta~``: the two agree as ``tau -> 0``; :func:`ac_optimal` is exact at any ``N`` and is checked against a direct linear solve of the first-order conditions (an independent computation).

Obizhaeva-Wang (2013): a block-shaped book with depth ``q`` (price moves ``x / q`` for ``x`` shares), a deviation that decays at rate ``rho`` (resilience). For purchases ``x_i`` at times ``t_i`` the cost
above the undisturbed price is ``(1/(2q)) x' E x`` with ``E_ij = exp(-rho |t_i - t_j|)``. The cost-minimising program for a fixed total ``X`` is ``x = X E^{-1} 1 / (1' E^{-1} 1)`` with cost
``X^2 / (2 q (1' E^{-1} 1))``; on an equally spaced grid ``1' E^{-1} 1 = 1 + N tanh(rho T / (2N))`` (N intervals, N+1 dates) which tends to ``(rho T + 2) / 2``: a block ``X / (rho T + 2)`` at the start and
at the end and the rate ``rho X / (rho T + 2)`` in between, at the cost ``X^2 / (q (rho T + 2))``. Implemented and checked here from this definition of the model (derived and verified numerically), not copied
from the paper.

Kyle (1985): in the one-period equilibrium with an informed trader and noise traders the price is linear in the order flow, with slope ``lambda = sigma_v / (2 sigma_u)``.

Square-root law (empirical regularity of metaorders): the price concession per share is ``Y sigma sqrt(Q / V)``; ``Y`` is order one and is an ASSUMPTION unless calibrated (``src/backtest/impact.py``, ``src/ml/realism.py``).

References (verification status in docs/execution_realism.md): Almgren and Chriss (2000) Journal of Risk 3(2):5-39; Obizhaeva and Wang (2013) Journal of Financial Markets 16(1):1-32; Kyle (1985)
Econometrica 53(6):1315-1335.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ACParams:
    """Almgren-Chriss parameters for selling ``X`` shares in ``N`` steps over ``T``."""

    X: float
    T: float
    N: int
    sigma: float          # price volatility per unit of sqrt(time), in price units
    gamma: float          # permanent impact per share sold
    eta: float            # temporary impact per unit of trading rate (price per share per share-per-time)
    eps: float = 0.0      # fixed temporary cost per share (half the spread)
    lam: float = 0.0      # risk aversion

    def __post_init__(self):
        if not (self.X > 0 and self.T > 0 and self.N >= 1 and self.sigma >= 0 and self.gamma >= 0 and self.eta > 0 and self.eps >= 0 and self.lam >= 0):
            raise ValueError("ACParams: X, T, eta must be positive; N >= 1; sigma, gamma, eps, lam non-negative")
        if self.eta_tilde <= 0:
            raise ValueError(f"eta~ = eta - gamma tau / 2 = {self.eta_tilde:g} must be positive (the program would profit from trading faster): reduce gamma or the step")

    @property
    def tau(self) -> float:
        return self.T / self.N

    @property
    def eta_tilde(self) -> float:
        return self.eta - 0.5 * self.gamma * self.tau


def ac_kappa(p: ACParams) -> float:
    """The discrete kappa: ``cosh(kappa tau) = 1 + kappa~^2 tau^2 / 2`` with ``kappa~^2 = lam sigma^2 / eta~`` (0 when there is no risk aversion)."""
    kt2 = p.lam * p.sigma ** 2 / p.eta_tilde
    return float(np.arccosh(1.0 + 0.5 * kt2 * p.tau ** 2) / p.tau)


def ac_optimal(p: ACParams) -> np.ndarray:
    """The holdings ``x_0..x_N`` minimising ``E[C] + lam Var[C]``: the exact discrete solution (a linear schedule when ``lam = 0``)."""
    t = np.linspace(0.0, p.T, p.N + 1)
    k = ac_kappa(p)
    if k * p.T < 1e-9:
        return p.X * (1.0 - t / p.T)
    return p.X * np.sinh(k * (p.T - t)) / np.sinh(k * p.T)


def ac_optimal_numeric(p: ACParams) -> np.ndarray:
    """The same minimiser from the first-order conditions solved as a linear system (tridiagonal): the independent check of :func:`ac_optimal`. ``U = (eta~/tau) sum (x_{k-1}-x_k)^2 + lam sigma^2 tau sum_{k<N} x_k^2``."""
    n = p.N - 1
    if n == 0:
        return np.array([p.X, 0.0])
    a = p.eta_tilde / p.tau
    b = p.lam * p.sigma ** 2 * p.tau
    M = np.zeros((n, n))
    rhs = np.zeros(n)
    for i in range(n):
        M[i, i] = 2.0 * a + b
        if i > 0:
            M[i, i - 1] = -a
        if i < n - 1:
            M[i, i + 1] = -a
    rhs[0] = a * p.X
    x = np.linalg.solve(M, rhs)
    return np.concatenate([[p.X], x, [0.0]])


def ac_trades(x: np.ndarray) -> np.ndarray:
    return -np.diff(np.asarray(x, dtype=float))


def ac_cost(p: ACParams, x: np.ndarray) -> dict:
    """Expected shortfall with its origin-based split, the variance and the mean-variance objective of the holdings ``x`` (x_0 = X, x_N = 0). All exact."""
    x = np.asarray(x, dtype=float)
    if len(x) != p.N + 1 or abs(x[0] - p.X) > 1e-9 * p.X or abs(x[-1]) > 1e-9 * p.X:
        raise ValueError("holdings must have N+1 entries with x_0 = X and x_N = 0")
    n = ac_trades(x)
    perm = 0.5 * p.gamma * (p.X ** 2 - float((n ** 2).sum()))
    temp_fixed = p.eps * float(np.abs(n).sum())
    temp_lin = (p.eta / p.tau) * float((n ** 2).sum())
    var = p.sigma ** 2 * p.tau * float((x[1:-1] ** 2).sum())
    e = perm + temp_fixed + temp_lin
    return {"permanent": perm, "temporary_fixed": temp_fixed, "temporary_linear": temp_lin, "expected_cost": e, "variance": var, "std": float(np.sqrt(var)), "objective": e + p.lam * var,
            "paper_form": 0.5 * p.gamma * p.X ** 2 + temp_fixed + (p.eta_tilde / p.tau) * float((n ** 2).sum()), "permanent_continuous_limit": 0.5 * p.gamma * p.X ** 2}


@checked_counts(positive=('n_paths',), whole=('n_paths',))
def simulate_ac(p: ACParams, x: np.ndarray, n_paths: int, seed: int = 0) -> dict:
    """Simulate the sale of the schedule ``x`` on the price process above, path by path, and return the shortfall with its three exact parts (noise, permanent, temporary). The shortfall is also
    recomputed from the prices actually received (``X S_0 - sum n_k S~_k``) so that the identity is checked against the definition, not against itself."""
    x = np.asarray(x, dtype=float)
    n = ac_trades(x)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((n_paths, p.N))
    S0 = 100.0
    steps = p.sigma * np.sqrt(p.tau) * xi
    S_prev = np.empty((n_paths, p.N))                 # S_{k-1}
    price = np.full(n_paths, S0)
    received = np.zeros(n_paths)
    for k in range(p.N):
        S_prev[:, k] = price
        h = p.eps * np.sign(n[k]) + p.eta / p.tau * n[k]
        received += n[k] * (price - h)
        price = price + steps[:, k] - p.gamma * n[k]
    shortfall = p.X * S0 - received
    cum = np.cumsum(steps, axis=1) - steps            # sum_{j<k} of the noise
    noise = -(cum * n[None, :]).sum(axis=1)
    cn = np.cumsum(n) - n                             # sum_{j<k} n_j
    permanent = p.gamma * float((n * cn).sum()) * np.ones(n_paths)
    temporary = np.full(n_paths, p.eps * float(np.abs(n).sum()) + (p.eta / p.tau) * float((n ** 2).sum()))
    return {"shortfall": shortfall, "noise": noise, "permanent": permanent, "temporary": temporary, "mean": float(shortfall.mean()), "std": float(shortfall.std(ddof=1)),
            "se": float(shortfall.std(ddof=1) / np.sqrt(n_paths)), "identity_gap": float(np.abs(shortfall - (noise + permanent + temporary)).max())}


def twap(p: ACParams) -> np.ndarray:
    return p.X * (1.0 - np.arange(p.N + 1) / p.N)


# ----------------------------------------------------------------------------------------------------------------------------------- Obizhaeva-Wang
def ow_cost(times, shares, q: float, rho: float) -> float:
    """The cost above the undisturbed price of buying ``shares[i]`` at ``times[i]`` in a block book of depth ``q`` with resilience ``rho``: ``sum_i x_i (D_i + x_i / (2q))`` with ``D_i`` the deviation
    still present before trade ``i`` (``D_i = (1/q) sum_{j<i} x_j exp(-rho (t_i - t_j))``)."""
    t, x = np.asarray(times, dtype=float), np.asarray(shares, dtype=float)
    if q <= 0 or rho < 0 or len(t) != len(x) or np.any(np.diff(t) < 0):
        raise ValueError("q > 0, rho >= 0, equal lengths, non-decreasing times")
    cost, D = 0.0, 0.0
    for i in range(len(x)):
        if i:
            D *= np.exp(-rho * (t[i] - t[i - 1]))
        cost += x[i] * (D + x[i] / (2.0 * q))
        D += x[i] / q
    return float(cost)


def ow_optimal(X: float, T: float, n: int, q: float, rho: float) -> dict:
    """The cost-minimising purchase of ``X`` shares on ``n + 1`` equally spaced dates (including both ends) and its cost; plus the continuous-time program and cost."""
    if X <= 0 or T <= 0 or n < 1 or q <= 0 or rho < 0:
        raise ValueError("X, T, q > 0, n >= 1, rho >= 0")
    t = np.linspace(0.0, T, n + 1)
    cont_block = X / (rho * T + 2.0)
    if rho * T < 1e-6:                                                  # no resilience: E is all ones (singular) and EVERY split of X costs X^2 / (2q); the program is the continuous one, a half at each end
        x = np.zeros(n + 1)
        x[0] += X / 2.0
        x[-1] += X / 2.0
        return {"times": t, "shares": x, "cost": X ** 2 / (2.0 * q), "ones_Einv_ones": 1.0, "closed_form_S": 1.0, "degenerate": "rho = 0: every split of X has the same cost; the continuous-time program is returned",
                "continuous": {"initial_block": cont_block, "final_block": cont_block, "rate": rho * X / (rho * T + 2.0), "cost": X ** 2 / (q * (rho * T + 2.0))}}
    E = np.exp(-rho * np.abs(t[:, None] - t[None, :]))
    w = np.linalg.solve(E, np.ones(n + 1))
    S = float(w.sum())
    x = X * w / S
    return {"times": t, "shares": x, "cost": X ** 2 / (2.0 * q * S), "ones_Einv_ones": S, "closed_form_S": 1.0 + n * np.tanh(rho * T / (2.0 * n)),
            "continuous": {"initial_block": cont_block, "final_block": cont_block, "rate": rho * X / (rho * T + 2.0), "cost": X ** 2 / (q * (rho * T + 2.0))}}


# ----------------------------------------------------------------------------------------------------------------------------------- Kyle and the square-root law
def kyle_lambda(sigma_v: float, sigma_u: float) -> float:
    """The one-period Kyle (1985) price-impact slope ``sigma_v / (2 sigma_u)`` (value standard deviation over twice the noise-trading standard deviation)."""
    if not (sigma_v > 0 and sigma_u > 0):
        raise ValueError("standard deviations must be positive")
    return sigma_v / (2.0 * sigma_u)


def simulate_kyle(sigma_v: float, sigma_u: float, n: int, seed: int = 0) -> dict:
    """One-period Kyle equilibrium: value ``v ~ N(0, sigma_v^2)``, noise ``u ~ N(0, sigma_u^2)``, the insider trades ``x = beta v`` with ``beta = sigma_u / sigma_v`` and the market maker sets ``p = E[v | y]`` for the
    total order flow ``y = x + u``. Returns the regression slope of ``v`` on ``y`` (which is ``lambda``) with its standard error, and the insider's expected profit (``sigma_u sigma_v / 2``)."""
    rng = np.random.default_rng(seed)
    v, u = rng.normal(0, sigma_v, n), rng.normal(0, sigma_u, n)
    beta = sigma_u / sigma_v
    y = beta * v + u
    slope = float((v * y).sum() / (y * y).sum())
    resid = v - slope * y
    se = float(np.sqrt((resid ** 2).sum() / (n - 1) / (y * y).sum()))
    profit = float(((v - slope * y) * beta * v).mean())
    return {"slope": slope, "se": se, "lambda": kyle_lambda(sigma_v, sigma_u), "insider_profit": profit, "insider_profit_theory": sigma_u * sigma_v / 2.0}


def sqrt_impact_bps(quantity: float, adv: float, sigma_daily: float, Y: float = 0.5) -> float:
    """The square-root concession in basis points of price: ``1e4 Y sigma sqrt(Q / ADV)`` (same unit for Q and ADV); an assumed coefficient unless calibrated."""
    if not (quantity >= 0 and adv > 0 and sigma_daily >= 0 and Y >= 0):
        raise ValueError("quantity >= 0, adv > 0, sigma >= 0, Y >= 0")
    return float(1e4 * Y * sigma_daily * np.sqrt(quantity / adv))
