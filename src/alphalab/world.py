"""Seeded SYNTHETIC alpha worlds: panels in which the true predictive structure is known, so a method can be checked against what was put in.

Nothing here is a market. Every number a method returns on a world is a statement about the world's assumptions (stated in the returned ``truth``), not about any asset.

The return of asset ``i`` on date ``t`` is::

    r[i, t] = sum_k  b_k(t) * sum_{j=1..K} w_k(j) * s_k[i, t-j]   +   m[t]   +   sigma * e[i, t]

``s_k`` are unit-variance signals, AR(1) in time with coefficient ``phi_k`` (independent across assets and, unless ``redundant_of`` says otherwise, across signals). ``w_k(j) = exp(-(j-1)/tau_k)``
spreads a signal's effect over the following periods (``tau = 0`` is the one-period effect ``w(1)=1``, ``w(j>1)=0``) and ``b_k(t)`` is a constant or switches with a hidden Markov regime. ``m`` is a
common market return (it adds nothing to a cross-sectional IC). Because the signals are independent with unit variance, the population correlation of a signal with the next-period return is
``b_k / sqrt(sum_k b_k^2 + sigma^2)`` for ``tau = 0`` and constant ``b``: the closed form the tests compare against.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd
from src.utils.timeparse import as_timestamp


def hmm_path(n: int, stay: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """A two-state Markov chain with the given probabilities of staying in states 0 and 1, started from its stationary law."""
    p01, p10 = 1.0 - stay[0], 1.0 - stay[1]
    pi1 = p01 / (p01 + p10)
    s = np.zeros(n, dtype=int)
    s[0] = int(rng.random() < pi1)
    u = rng.random(n)
    for t in range(1, n):
        s[t] = s[t - 1] if u[t] < stay[s[t - 1]] else 1 - s[t - 1]
    return s


def hmm_filter(loglik: np.ndarray, stay: tuple[float, float]) -> np.ndarray:
    """The exact forward filter ``P(state_t = j | observations up to t)`` for a two-state chain, from per-date log-likelihoods (``n x 2``). Uses information up to ``t`` only (filtered, not smoothed)."""
    n = len(loglik)
    P = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
    p01, p10 = 1 - stay[0], 1 - stay[1]
    prior = np.array([p10, p01]) / (p01 + p10)
    out = np.zeros((n, 2))
    for t in range(n):
        pred = prior if t == 0 else out[t - 1] @ P
        a = pred * np.exp(loglik[t] - loglik[t].max())
        out[t] = a / a.sum()
    return out


@checked_counts(positive=('n_days','n_assets'), whole=('n_days','n_assets'), maximum={'n_days': 10_000_000, 'n_assets': 1_000_000})
def simulate_alpha_world(n_assets: int = 60, n_days: int = 1500, betas=(0.04, 0.03, 0.0), phi=(0.9, 0.5, 0.5), sigma: float = 1.0, tau=None, redundant_of: dict | None = None, redundancy_noise: float = 0.3,
                         regime_betas: dict | None = None, regime_stay=(0.98, 0.98), regime_obs_noise: float = 0.7, market_vol: float = 0.0, scale: float = 0.01, start: str = "2012-01-02", seed: int = 0) -> dict:
    """A seeded alpha world. ``betas[k]`` is signal k's loading (``b_k``), ``phi[k]`` its persistence, ``tau[k]`` (optional) the decay time constant of its effect. ``redundant_of={k: j}`` makes signal k a noisy
    copy of signal j (``s_k = s_j + redundancy_noise * e`` re-standardised) with ITS OWN loading ``betas[k]`` still applied to it. ``regime_betas={k: (b_state0, b_state1)}`` switches signal k's loading with a hidden
    Markov regime (``regime_stay``); ``obs`` is then a noisy observable of the regime known at each date (``state + regime_obs_noise * N(0,1)``: think of a volatility or spread indicator). Returns ``prices``, ``returns`` (one-period, dated ``t`` = the return earned over (t-1, t]), ``signals`` (known at the close of ``t``, predicting the return of ``t+1``), ``forward`` (the
    one-period return after each date) and ``truth``."""
    rng = np.random.default_rng(int(seed))
    K = len(betas)
    T, N = int(n_days), int(n_assets)
    idx = pd.bdate_range(as_timestamp(start, name="start", naive=True, required=True), periods=T)
    cols = [f"S{i:03d}" for i in range(N)]
    sig = []
    for k in range(K):
        s = np.zeros((T, N))
        s[0] = rng.standard_normal(N)
        a = float(phi[k])
        for t in range(1, T):
            s[t] = a * s[t - 1] + np.sqrt(max(1.0 - a * a, 0.0)) * rng.standard_normal(N)
        sig.append(s)
    for k, j in (redundant_of or {}).items():
        mix = sig[int(j)] + float(redundancy_noise) * rng.standard_normal((T, N))
        sig[int(k)] = mix / mix.std()
    state = hmm_path(T, regime_stay, rng) if regime_betas else np.zeros(T, dtype=int)
    eff = np.zeros((T, N))                                                                  # the part of the return of date t that the signals explain
    for k in range(K):
        b_t = np.full(T, float(betas[k]))
        if regime_betas and k in regime_betas:
            b_t = np.where(state == 0, float(regime_betas[k][0]), float(regime_betas[k][1]))
        tk = 0.0 if tau is None or tau[k] in (None, 0) else float(tau[k])
        if tk <= 0:
            eff[1:] += b_t[1:, None] * sig[k][:-1]                                          # b of the date the return is earned: the signal was known the date before
        else:
            L = int(min(max(8 * tk, 5), T - 1))
            for j in range(1, L + 1):
                eff[j:] += (b_t[j:, None] * np.exp(-(j - 1) / tk)) * sig[k][:-j]
    mkt = market_vol * rng.standard_normal(T)
    ret = scale * (eff + mkt[:, None] + sigma * rng.standard_normal((T, N)))
    ret[0] = 0.0
    returns = pd.DataFrame(ret, index=idx, columns=cols)
    prices = 100.0 * (1.0 + returns).cumprod()
    signals = {f"signal_{k}": pd.DataFrame(sig[k], index=idx, columns=cols) for k in range(K)}
    forward = returns.shift(-1)
    sb = float(np.sqrt(sum(b * b for b in betas) + sigma ** 2))
    truth = {"betas": list(map(float, betas)), "phi": list(map(float, phi)), "sigma": float(sigma), "tau": None if tau is None else list(tau), "redundant_of": {str(k): int(v) for k, v in (redundant_of or {}).items()},
             "regime_betas": None if not regime_betas else {str(k): list(v) for k, v in regime_betas.items()}, "population_ic_one_period": [float(b / sb) for b in betas],
             "note": "SYNTHETIC world: the numbers describe the assumptions above, not a market."}
    obs = pd.Series(state + float(regime_obs_noise) * rng.standard_normal(T), index=idx, name="regime_obs")
    truth["regime_stay"] = list(regime_stay)
    truth["regime_obs_noise"] = float(regime_obs_noise)
    return {"prices": prices, "returns": returns, "signals": signals, "forward": forward, "state": pd.Series(state, index=idx, name="regime"), "obs": obs, "truth": truth}
