"""Simulated worlds with a KNOWN conditional distribution of the outcome.

Probabilistic claims (a model's coverage, its PIT, whether a combination is calibrated) can be checked against the truth only where the truth is known. Each world gives features ``X`` and outcomes ``y``
drawn from ``y | x ~ F(. | x)`` and the ORACLE predictive distribution ``F(. | x)`` as a ``Predictive``, so a method is scored against the best possible forecast (its expected CRPS and log score are the
lowest attainable; any model's excess over the oracle is its estimation and misspecification cost). Everything is SYNTHETIC: it shows how a method behaves when its assumptions hold or fail, not that it
works on markets.

Worlds (``x`` has ``p`` standard normal columns; only the first two matter):

``hetero``      ``y ~ N(0.5 x0, exp(0.5 x1)^2)``                    location and scale both move with the features
``student``     ``y ~ 0.3 x0 + exp(0.4 x1) t_4 * sqrt(1/2)``       conditional heavy tails (t with 4 df scaled to unit variance), the scale moves
``bimodal``     two components at ``+-1.5 + 0.4 x0`` with sd 0.5   a conditional mixture: a Gaussian forecast with the right mean and variance is badly calibrated
``regime``      weight ``sigmoid(2 x0)`` on N(1, 0.8) vs N(-1, 0.4)   the mixture weights move with the features
``noise``       ``y ~ N(0, 1)`` independent of ``x``                the null world: no model should beat the unconditional distribution
"""

from __future__ import annotations

import numpy as np

from .predictive import MixtureNormal, Normal, Predictive, StudentT

WORLDS = ("hetero", "student", "bimodal", "regime", "noise")
DESCRIPTIONS = {
    "hetero": "y | x ~ N(0.5 x0, exp(0.5 x1)^2): the mean and the scale depend on the features",
    "student": "y | x ~ 0.3 x0 + exp(0.4 x1) * t(4) scaled to unit variance: heavy tails and a moving scale",
    "bimodal": "y | x ~ 0.5 N(-1.5 + 0.4 x0, 0.5^2) + 0.5 N(1.5 + 0.4 x0, 0.5^2): two modes, the mean sits in the gap",
    "regime": "y | x ~ s(2 x0) N(1, 0.8^2) + (1 - s(2 x0)) N(-1, 0.4^2), s the logistic function: the mixture weights depend on the features",
    "noise": "y ~ N(0, 1) independent of the features: the null world",
}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def oracle(world: str, X: np.ndarray) -> Predictive:
    """The true conditional distribution at the rows of ``X``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    m = len(X)
    if world == "hetero":
        return Normal(0.5 * X[:, 0], np.exp(0.5 * X[:, 1]))
    if world == "student":
        return StudentT(0.3 * X[:, 0], np.exp(0.4 * X[:, 1]) * np.sqrt(2.0 / 4.0), 4.0)             # t(4) has variance 2: scale sqrt(1/2) gives unit variance
    if world == "bimodal":
        c = 0.4 * X[:, 0]
        return MixtureNormal(np.full((m, 2), 0.5), np.column_stack([c - 1.5, c + 1.5]), np.full((m, 2), 0.5))
    if world == "regime":
        w = sigmoid(2.0 * X[:, 0])
        return MixtureNormal(np.column_stack([w, 1.0 - w]), np.column_stack([np.full(m, 1.0), np.full(m, -1.0)]), np.column_stack([np.full(m, 0.8), np.full(m, 0.4)]))
    if world == "noise":
        return Normal(np.zeros(m), np.ones(m))
    raise ValueError(f"world must be one of {list(WORLDS)}")


def simulate(world: str, n: int, p: int = 3, seed: int = 0) -> dict:
    """``X`` ``(n, p)``, ``y`` ``(n,)`` and the oracle ``Predictive`` for the rows. ``p >= 2``."""
    if world not in WORLDS:
        raise ValueError(f"world must be one of {list(WORLDS)}")
    if not (isinstance(n, int) and 20 <= n <= 200000) or not (isinstance(p, int) and 2 <= p <= 30):
        raise ValueError("n must be a whole number from 20 to 200000 and p from 2 to 30")
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    o = oracle(world, X)
    if world == "student":
        y = o.mu + o.scale * rng.standard_t(4.0, n)
    else:
        y = o.sample(1, seed=seed + 7919)[:, 0]
    return {"X": X, "y": np.asarray(y, dtype=float), "oracle": o, "world": world, "description": DESCRIPTIONS[world], "seed": seed, "label": f"SIMULATED: {DESCRIPTIONS[world]} (seed {seed})"}


def ar_garch_returns(n: int, seed: int = 0, omega: float = 0.05, alpha: float = 0.10, beta: float = 0.85, nu: float | None = 6.0, mu: float = 0.0) -> dict:
    """A GARCH(1,1) return series with Student-t (or normal) innovations and its TRUE one-step conditional distribution: ``r_t | F_{t-1} ~ mu + sigma_t z_t``, ``sigma_t^2 = omega + alpha eps_{t-1}^2 + beta sigma_{t-1}^2``.
    Returns the series, the true conditional sigma (a function of the PAST only) and the oracle ``Predictive``."""
    if not (omega > 0 and alpha >= 0 and beta >= 0 and alpha + beta < 1):
        raise ValueError("need omega > 0, alpha, beta >= 0 and alpha + beta < 1")
    rng = np.random.default_rng(seed)
    burn = 500
    N = n + burn
    z = rng.standard_normal(N) if nu is None else rng.standard_t(nu, N) * np.sqrt((nu - 2.0) / nu)
    h = np.empty(N)
    e = np.empty(N)
    h[0] = omega / (1 - alpha - beta)
    for t in range(N):
        if t:
            h[t] = omega + alpha * e[t - 1] ** 2 + beta * h[t - 1]
        e[t] = np.sqrt(h[t]) * z[t]
    r, s = mu + e[burn:], np.sqrt(h[burn:])
    o = Normal(np.full(n, mu), s) if nu is None else StudentT(np.full(n, mu), s * np.sqrt((nu - 2.0) / nu), nu)
    return {"returns": r, "sigma": s, "oracle": o, "nu": nu, "label": f"SIMULATED: GARCH(1,1) with {'normal' if nu is None else f't({nu:g})'} innovations (seed {seed})"}


__all__ = ["WORLDS", "DESCRIPTIONS", "oracle", "simulate", "ar_garch_returns"]
