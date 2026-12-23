"""Stochastic calculus integrated with financial models (MASTER_SPEC 17.1 and 17.7): Girsanov change of measure, Feynman-Kac (PDE against Monte Carlo), Malliavin-weight Greeks, and multilevel Monte Carlo.

Setting and assumptions
-----------------------
Black-Scholes: dS = mu S dt + sigma S dW under P, constant rate r, S_T = S0 exp((mu - sigma^2/2) T + sigma W_T).
* **Girsanov.** With theta = (mu - r)/sigma the density dQ/dP on F_T is Z_T = exp(-theta W_T - theta^2 T/2) (Novikov holds for constant theta) and W~_t = W_t + theta t is a Q-Brownian motion, under which
  S has drift r. Hence price = E^Q[e^{-rT} f(S_T)] = E^P[Z_T e^{-rT} f(S_T)]. The same identity with an *arbitrary* shift theta is importance sampling: simulating the drifted path and weighting by the density gives
  the same expectation with a different variance (``girsanov_price``).
* **Feynman-Kac.** u(t,x) = E[exp(-int_t^T c(X_s) ds) g(X_T) | X_t = x] solves u_t + mu(x) u_x + sigma(x)^2 u_xx / 2 - c(x) u = 0, u(T,.) = g. ``fk_solve`` solves the equivalent forward problem in tau = T - t by
  Crank-Nicolson finite differences with linear-extrapolation boundaries (second order in space and time for smooth data; the call's kink at the strike limits the observed order); the Monte Carlo side simulates the SDE.
* **Malliavin / likelihood-ratio Greeks.** For d/dtheta E[f(S_T)] with no derivative of f needed: delta = e^{-rT} E[f(S_T) W_T/(S0 sigma T)], gamma = e^{-rT} E[f(S_T) (W_T^2/(sigma T) - W_T - 1/sigma) / (S0^2 sigma T)]
  (Fournie et al. 1999; for a one-dimensional Black-Scholes European payoff the Malliavin weight coincides with the likelihood-ratio score). The pathwise estimator needs f differentiable: it is unbiased for the call
  delta, lower variance than the weights, and **fails** (estimates zero) for a digital payoff. The weights are unbiased for both but have larger variance.
* **Multilevel Monte Carlo** (Giles 2008). With Euler paths P_l on 2^l steps, E[P_L] = E[P_0] + sum_{l>=1} E[P_l - P_{l-1}] (telescoping; the fine and coarse paths of one sample share the same Brownian increments, so the
  correction terms have small variance V_l ~ h_l for a Lipschitz payoff). ``mlmc`` follows the standard adaptive algorithm: N_l proportional to sqrt(V_l / C_l), levels added until the weak-error estimate
  |E[Y_L]| < (M - 1) eps / sqrt(2) (M = 2), and the mean-square error target eps^2 is split equally between variance and squared bias. The discretisation bias of the finest level is estimated, not eliminated.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
from scipy.linalg import solve_banded
from scipy.stats import norm

MAX_PATHS = 2_000_000


# ------------------------------------------------------------------------------------------------------------------------------------------ Black-Scholes closed forms
def bs_call(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return float(S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - sigma * np.sqrt(T)))


def bs_greeks(S0: float, K: float, r: float, sigma: float, T: float) -> dict:
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return {"delta": float(norm.cdf(d1)), "gamma": float(norm.pdf(d1) / (S0 * sigma * np.sqrt(T))), "digital_price": float(np.exp(-r * T) * norm.cdf(d2)),
            "digital_delta": float(np.exp(-r * T) * norm.pdf(d2) / (S0 * sigma * np.sqrt(T))), "vega": float(S0 * norm.pdf(d1) * np.sqrt(T))}


def _check(n: int):
    if not 100 <= n <= MAX_PATHS:
        raise ValueError(f"the number of paths must be between 100 and {MAX_PATHS}")


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


# ------------------------------------------------------------------------------------------------------------------------------------------ Girsanov
def girsanov_density(W_T, theta: float, T: float):
    """Z_T = exp(-theta W_T - theta^2 T / 2): dQ/dP on F_T when W~ = W + theta t is the Q-Brownian motion."""
    return np.exp(-theta * np.asarray(W_T) - 0.5 * theta ** 2 * T)


def girsanov_price(S0: float, K: float, r: float, mu: float, sigma: float, T: float, n: int, mu_sim: float | None = None, seed: int = 0, payoff: str = "call") -> dict:
    """Price E^Q[e^{-rT} f(S_T)] by simulating S with drift ``mu_sim`` (default: the physical drift ``mu``) and weighting by the likelihood ratio of the risk-neutral law (drift r) to the simulating law.

    With W ~ N(0,T) the driving Brownian value, S_T = S0 exp((mu_sim - sigma^2/2) T + sigma W) and the likelihood ratio is the Girsanov density Z = exp(-theta W - theta^2 T/2), theta = (mu_sim - r)/sigma: for
    mu_sim = mu it is the physical-to-risk-neutral change of measure, for any other mu_sim it is importance sampling by a drift change. The expectation is the same; only the variance differs.
    Returns the estimate, its standard error, the mean of the weights (E[Z] = 1) and the effective sample size.
    """
    _check(n)
    if sigma <= 0 or T <= 0 or S0 <= 0 or K <= 0 or payoff not in ("call", "digital"):
        raise ValueError("S0, K, sigma and T must be positive; payoff is call or digital")
    rng = np.random.default_rng(seed)
    mu_sim = mu if mu_sim is None else float(mu_sim)
    W = np.sqrt(T) * rng.standard_normal(n)
    S_T = S0 * np.exp((mu_sim - 0.5 * sigma ** 2) * T + sigma * W)
    th = (mu_sim - r) / sigma
    Z = girsanov_density(W, th, T)
    pay = np.maximum(S_T - K, 0.0) if payoff == "call" else (S_T > K).astype(float)
    m, se = _mean_se(np.exp(-r * T) * Z * pay)
    return {"price": m, "se": se, "weight_mean": float(Z.mean()), "weight_se": float(Z.std(ddof=1) / np.sqrt(n)), "ess": float(Z.sum() ** 2 / (Z ** 2).sum()), "theta": float(th), "mu_simulated": mu_sim}


def girsanov_rare_call(S0: float, K: float, r: float, sigma: float, T: float, n: int, seed: int = 0) -> dict:
    """Deep out-of-the-money call: plain risk-neutral Monte Carlo against importance sampling by a Girsanov drift change that centres S_T at the strike. Both estimate the same price."""
    _check(n)
    rng = np.random.default_rng(seed)
    plain_W = np.sqrt(T) * rng.standard_normal(n)
    S_plain = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * plain_W)
    plain = np.exp(-r * T) * np.maximum(S_plain - K, 0.0)
    # extra drift d on W (W = W0 + d t, W0 ~ N(0,T) under the sampling law): density of Q relative to the sampling law = exp(-d W0 - d^2 T / 2) with W0 the simulated Brownian value
    d = (np.log(K / S0) - (r - 0.5 * sigma ** 2) * T) / (sigma * T)
    W0 = np.sqrt(T) * rng.standard_normal(n)
    S_is = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * (W0 + d * T))
    w = np.exp(-d * W0 - 0.5 * d ** 2 * T)
    is_vals = np.exp(-r * T) * np.maximum(S_is - K, 0.0) * w
    (m1, s1), (m2, s2) = _mean_se(plain), _mean_se(is_vals)
    return {"plain": m1, "plain_se": s1, "importance": m2, "importance_se": s2, "variance_ratio": float((s1 / s2) ** 2) if s2 > 0 else float("inf"), "drift_shift": float(d), "exact": bs_call(S0, K, r, sigma, T)}


# ------------------------------------------------------------------------------------------------------------------------------------------ Feynman-Kac
def fk_solve(x, mu, sig, c, g, T: float, n_t: int) -> np.ndarray:
    """Crank-Nicolson solution of u_tau = (sig(x)^2/2) u_xx + mu(x) u_x - c(x) u, u(0, x) = g(x), on the grid x (uniform), tau in [0, T] with n_t steps; linear extrapolation (u_xx = 0) at both ends. Returns u(T, .)."""
    x = np.asarray(x, float)
    n = len(x)
    h = x[1] - x[0]
    if n < 5 or not np.allclose(np.diff(x), h) or n_t < 1:
        raise ValueError("a uniform grid with at least 5 points and at least one time step is needed")
    dt = T / n_t
    a = 0.5 * sig(x) ** 2
    b = mu(x)
    lo, di, up = a / h ** 2 - b / (2 * h), -2 * a / h ** 2 - c(x), a / h ** 2 + b / (2 * h)       # coefficients of u_{i-1}, u_i, u_{i+1} in the spatial operator
    u = g(x).astype(float).copy()
    # linear extrapolation u_0 = 2u_1 - u_2 (and the mirror at the right end) is eliminated from the interior stencil below
    inner = slice(1, n - 1)
    A = np.zeros((3, n - 2))
    d_in, u_in, l_in = di[inner].copy(), up[inner].copy(), lo[inner].copy()
    d_in[0] += 2 * l_in[0]                                                                          # u_0 = 2u_1 - u_2
    u_in[0] += -l_in[0]
    d_in[-1] += 2 * u_in[-1]                                                                        # u_{n-1} = 2u_{n-2} - u_{n-3}
    l_in[-1] += -u_in[-1]
    A[0, 1:], A[1], A[2, :-1] = (-0.5 * dt * u_in[:-1]), 1 - 0.5 * dt * d_in, (-0.5 * dt * l_in[1:])
    for _ in range(n_t):
        v = u[inner]
        rhs = v + 0.5 * dt * (d_in * v)
        rhs[:-1] += 0.5 * dt * u_in[:-1] * v[1:]
        rhs[1:] += 0.5 * dt * l_in[1:] * v[:-1]
        new = solve_banded((1, 1), A, rhs)
        u[inner] = new
        u[0], u[-1] = 2 * u[1] - u[2], 2 * u[-2] - u[-3]
    return u


def fk_black_scholes(S0: float, K: float, r: float, sigma: float, T: float, n_x: int = 400, n_t: int = 200) -> float:
    """Call price by the Black-Scholes PDE (Feynman-Kac with X = log S: dX = (r - sigma^2/2) dt + sigma dW, discount rate r, payoff (e^x - K)^+), interpolated at log S0."""
    lo, hi = np.log(S0) - 6 * sigma * np.sqrt(T) - abs(r) * T - 1.0, np.log(S0) + 6 * sigma * np.sqrt(T) + abs(r) * T + 1.0
    x = np.linspace(lo, hi, n_x)
    u = fk_solve(x, lambda z: np.full_like(z, r - 0.5 * sigma ** 2), lambda z: np.full_like(z, sigma), lambda z: np.full_like(z, r), lambda z: np.maximum(np.exp(z) - K, 0.0), T, n_t)
    return float(np.interp(np.log(S0), x, u))


def ou_exp_integral_exact(x0: float, kappa: float, theta: float, sigma: float, lam: float, T: float) -> float:
    """E exp(-lam int_0^T X_s ds) for the OU process dX = kappa (theta - X) dt + sigma dW: int X is Gaussian with mean m = theta T + (x0 - theta)(1 - e^{-kappa T})/kappa and variance
    v = sigma^2/kappa^2 [T - 2(1 - e^{-kappa T})/kappa + (1 - e^{-2 kappa T})/(2 kappa)], so the value is exp(-lam m + lam^2 v / 2)."""
    m = theta * T + (x0 - theta) * (1 - np.exp(-kappa * T)) / kappa
    v = sigma ** 2 / kappa ** 2 * (T - 2 * (1 - np.exp(-kappa * T)) / kappa + (1 - np.exp(-2 * kappa * T)) / (2 * kappa))
    return float(np.exp(-lam * m + 0.5 * lam ** 2 * v))


def fk_ou(x0: float, kappa: float, theta: float, sigma: float, lam: float, T: float, n_x: int = 600, n_t: int = 300) -> float:
    """The same functional by the Feynman-Kac PDE u_tau = sigma^2/2 u_xx + kappa(theta - x) u_x - lam x u, u(0,.) = 1."""
    s = sigma / np.sqrt(2 * kappa)
    x = np.linspace(theta - 10 * s - abs(x0 - theta), theta + 10 * s + abs(x0 - theta), n_x)
    u = fk_solve(x, lambda z: kappa * (theta - z), lambda z: np.full_like(z, sigma), lambda z: lam * z, lambda z: np.ones_like(z), T, n_t)
    return float(np.interp(x0, x, u))


@checked_counts(positive=('steps',), whole=('steps',))
def mc_ou_exp_integral(x0: float, kappa: float, theta: float, sigma: float, lam: float, T: float, n: int, steps: int = 200, seed: int = 0) -> tuple[float, float]:
    """Monte Carlo of E exp(-lam int X ds) with the exact OU transition and the trapezoid rule for the integral."""
    _check(n)
    rng = np.random.default_rng(seed)
    h = T / steps
    e = np.exp(-kappa * h)
    sd = sigma * np.sqrt((1 - e * e) / (2 * kappa))
    X = np.full(n, x0, float)
    integral = np.zeros(n)
    for _ in range(steps):
        Xn = theta + (X - theta) * e + sd * rng.standard_normal(n)
        integral += 0.5 * h * (X + Xn)
        X = Xn
    return _mean_se(np.exp(-lam * integral))


# ------------------------------------------------------------------------------------------------------------------------------------------ Malliavin / likelihood-ratio Greeks
def greeks_estimators(S0: float, K: float, r: float, sigma: float, T: float, n: int, seed: int = 0, bump: float = 0.01) -> dict:
    """Delta (and gamma) of a call and of a digital by pathwise, Malliavin-weight (= likelihood-ratio for Black-Scholes) and bump-and-revalue-with-common-random-numbers estimators, with standard errors."""
    _check(n)
    rng = np.random.default_rng(seed)
    W = np.sqrt(T) * rng.standard_normal(n)
    S = S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * W)
    df = np.exp(-r * T)
    call, dig = df * np.maximum(S - K, 0.0), df * (S > K)
    wd = W / (S0 * sigma * T)                                                    # Malliavin delta weight
    wg = (W ** 2 / (sigma * T) - W - 1.0 / sigma) / (S0 ** 2 * sigma * T)        # Malliavin gamma weight
    out = {}
    out["call_delta"] = {"pathwise": _mean_se(df * (S > K) * S / S0), "malliavin": _mean_se(call * wd)}
    out["call_gamma"] = {"malliavin": _mean_se(call * wg)}
    out["digital_delta"] = {"pathwise": _mean_se(np.zeros(n)), "malliavin": _mean_se(dig * wd)}
    out["digital_gamma"] = {"malliavin": _mean_se(dig * wg)}
    Sp, Sm = S * (1 + bump), S * (1 - bump)                                      # S_T is proportional to S0: a relative bump with common random numbers
    fd = lambda f: (f(Sp) - f(Sm)) / (2 * S0 * bump)  # noqa: E731
    out["call_delta"]["bump_crn"] = _mean_se(fd(lambda s: df * np.maximum(s - K, 0.0)))
    out["digital_delta"]["bump_crn"] = _mean_se(fd(lambda s: df * (s > K)))
    out["exact"] = {"call_delta": bs_greeks(S0, K, r, sigma, T)["delta"], "call_gamma": bs_greeks(S0, K, r, sigma, T)["gamma"], "digital_delta": bs_greeks(S0, K, r, sigma, T)["digital_delta"]}
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------ multilevel Monte Carlo
def euler_level(l: int, N: int, S0: float, r: float, sigma: float, T: float, K: float, payoff: str, rng) -> tuple[np.ndarray, np.ndarray]:
    """N samples of the level-l Euler payoff P_l and, for l > 0, of the coarse payoff P_{l-1} computed from the same Brownian increments (pairs summed). Level l has 2^l steps (level 0: one step)."""
    nf = 2 ** l
    hf = T / nf
    dW = np.sqrt(hf) * rng.standard_normal((N, nf))

    def run(dw, h):
        S = np.full(N, S0, float)
        area = np.zeros(N)
        for k in range(dw.shape[1]):
            Sn = S * (1 + r * h + sigma * dw[:, k])
            area += 0.5 * h * (S + Sn)
            S = Sn
        return S, area / T

    def pay(S, avg):
        if payoff == "european":
            return np.exp(-r * T) * np.maximum(S - K, 0.0)
        if payoff == "asian":
            return np.exp(-r * T) * np.maximum(avg - K, 0.0)
        if payoff == "identity":
            return np.exp(-r * T) * S
        raise ValueError("payoff must be european, asian or identity")

    Sf, af = run(dW, hf)
    Pf = pay(Sf, af)
    if l == 0:
        return Pf, np.zeros(N)
    Sc, ac = run(dW[:, 0::2] + dW[:, 1::2], 2 * hf)
    return Pf, pay(Sc, ac)


def euler_expectation_identity(S0: float, r: float, T: float, l: int) -> float:
    """E[e^{-rT} S_T] for the level-l Euler scheme on 2^l steps: S0 e^{-rT} (1 + r h)^(2^l) (exact)."""
    h = T / 2 ** l
    return float(S0 * np.exp(-r * T) * (1 + r * h) ** (2 ** l))


def mlmc(S0: float, r: float, sigma: float, T: float, K: float, eps: float, payoff: str = "european", seed: int = 0, L_max: int = 9, N0: int = 2000, M: int = 2) -> dict:
    """Giles' adaptive multilevel Monte Carlo for E[payoff] under Euler discretisation to a root-mean-square accuracy ``eps`` (variance and squared bias share eps^2 equally). Returns the estimate, per-level means,
    variances, sample counts and costs (in Euler steps, fine plus coarse path), and the cost of standard Monte Carlo at the finest level for the same accuracy."""
    if not 1e-4 <= eps <= 5.0 or L_max < 2 or N0 < 100:
        raise ValueError("eps must lie in [1e-4, 5], L_max >= 2, N0 >= 100")
    rng = np.random.default_rng(seed)
    sums = {}

    spent = [0.0]

    def sample(l, n):
        spent[0] += n * 2.0 ** l * 1.5
        chunk = max(100, int(4e6 // 2 ** l))                                       # bounds the (paths x steps) array of Brownian increments
        done_ = 0
        while done_ < n:
            m_ = min(chunk, n - done_)
            P, Pc = euler_level(l, m_, S0, r, sigma, T, K, payoff, rng)
            Y = P - Pc
            s = sums.setdefault(l, [0.0, 0.0, 0])
            s[0] += Y.sum(); s[1] += (Y ** 2).sum(); s[2] += m_
            s_p = sums.setdefault(("P", l), [0.0, 0.0, 0])
            s_p[0] += P.sum(); s_p[1] += (P ** 2).sum(); s_p[2] += m_
            done_ += m_

    def stats(l):
        sm, sq, n = sums[l]
        mean = sm / n
        return mean, max(sq / n - mean ** 2, 1e-30), n

    L = 2
    for l in range(L + 1):
        sample(l, N0)
    while True:
        ls = np.arange(L + 1)
        V = np.array([stats(l)[1] for l in ls])
        Cl = np.array([2.0 ** l * (1 + (0.5 if l > 0 else 0.0)) for l in ls])
        Ntarget = np.ceil(2 * eps ** -2 * np.sqrt(V / Cl) * np.sum(np.sqrt(V * Cl))).astype(int)
        if spent[0] + float(np.sum(np.maximum(Ntarget - np.array([stats(l)[2] for l in ls]), 0) * 2.0 ** ls)) * 1.5 > 2.5e8:
            need = (spent[0] + float(np.sum(np.maximum(Ntarget - np.array([stats(l)[2] for l in ls]), 0) * 2.0 ** ls)) * 1.5)
            raise ValueError(f"this accuracy needs about {need / 1e6:.0f} million Euler steps for these parameters (the request limit is 250 million; the work grows like 1/eps^2 and with the payoff's variance, which is large for a high volatility, a long maturity or a large spot): "
                             f"use eps of about {eps * np.sqrt(need / 2.5e8) * 1.1:.3g} or larger (eps is in price units)")
        done = True
        for l in ls:
            extra = int(Ntarget[l] - stats(l)[2])
            if extra > 0:
                sample(l, extra)
                done = False
        if not done:
            continue
        means = np.array([stats(l)[0] for l in ls])
        rem = max(abs(means[-1]), abs(means[-2]) / M) / (M - 1) if L >= 2 else 1.0
        if rem > eps / np.sqrt(2) and L < L_max:
            L += 1
            sample(L, N0)
            continue
        break
    ls = np.arange(L + 1)
    means = np.array([stats(l)[0] for l in ls])
    V = np.array([stats(l)[1] for l in ls])
    N = np.array([stats(l)[2] for l in ls])
    est = float(means.sum())
    var_est = float(np.sum(V / N))
    steps = np.array([n * 2.0 ** l * (1 + (0.5 if l > 0 else 0.0)) for l, n in zip(ls, N)])
    sp = sums[("P", L)]
    PL_var = max(sp[1] / sp[2] - (sp[0] / sp[2]) ** 2, 1e-30)
    std_cost = float(2 * PL_var / eps ** 2 * 2 ** L)                       # N = 2 Var(P_L)/eps^2 paths (variance share eps^2/2), each 2^L Euler steps
    return {"estimate": est, "se": float(np.sqrt(var_est)), "levels": ls.tolist(), "level_means": means.tolist(), "level_variances": V.tolist(), "samples": N.tolist(), "cost_steps": float(steps.sum()), "cost_by_level": steps.tolist(),
            "standard_mc_cost_steps": std_cost, "speedup": float(std_cost / steps.sum()), "L": int(L), "eps": eps, "payoff": payoff, "var_decay_slope": float(np.polyfit(ls[1:], np.log2(V[1:]), 1)[0]) if L >= 2 else float("nan"),
            "telescoping_sum_of_level_means": est}
