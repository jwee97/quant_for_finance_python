"""Wave 4y: per-(N, T) FACTS for P29.4.01 measured with seeds written here (not the implementer's), recorded as tests; they do not decide what 'adequate N, T' means (the row leaves it undefined).
Offline measurement (200 replications each, AR(0.5) factors, N(0,1) loadings and noise, Wilson 95 percent intervals; seeds [424242, r, N]):
  IC2 selects the planted r in 200/200 at N=T in {100, 200, 300, 400} for r in {1, 3, 5} (Wilson lower 0.981) and 199/200 (r=5) or 200/200 (r=1, 3) at N=T=50; IC1 200/200 from N=T=100, 196/200 at (50, r=3) and 174/200 at (50, r=5);
  IC3: r=1: 0/200 at 50, 0.76 at 100, 1.0 from 200; r=3: 0, 0.005, 0.33, 0.89, 0.995 at 50, 100, 200, 300, 400; r=5: 0, 0, 0.115, 0.295, 0.50 at 50, 100, 200, 300, 400.
Production Bai-Ng equals a hand-coded SVD implementation in every one of 3000 replications. Synthetic data only."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles

import src.econometrics.factor as FA


def wilson(h, n, z=1.96):
    p = h / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w


def panel(N, T, r, rng):
    f = np.zeros((T + 50, r))
    e = rng.standard_normal((T + 50, r))
    for t in range(1, T + 50):
        f[t] = 0.5 * f[t - 1] + e[t]
    f = f[50:]
    L = rng.standard_normal((N, r))
    return f, L, f @ L.T + rng.standard_normal((T, N))


def hand(X, kmax):
    T, N = X.shape
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    s = np.linalg.svd(Z, compute_uv=False)
    C2 = min(N, T)
    pens = {"ic1": lambda k: k * (N + T) / (N * T) * np.log(N * T / (N + T)), "ic2": lambda k: k * (N + T) / (N * T) * np.log(C2), "ic3": lambda k: k * np.log(C2) / C2}
    return {n: int(np.argmin([np.log((s[k:] ** 2).sum() / (N * T)) + f(k) for k in range(1, kmax + 1)])) + 1 for n, f in pens.items()}


def rates(NT, r, reps=200, seed=424242):
    rng = np.random.default_rng([seed, r, NT])
    hit = {"ic1": 0, "ic2": 0, "ic3": 0}
    for _ in range(reps):
        X = panel(NT, NT, r, rng)[2]
        t = FA.bai_ng_criteria(pd.DataFrame(X, index=pd.bdate_range("2000-01-03", periods=NT)), 8)
        h = hand(X, 8)
        for c in hit:
            p = int(t[c].idxmin())
            assert p == h[c]
            hit[c] += p == r
    return hit


@pytest.mark.parametrize("NT,r", [(100, 3), (200, 3), (200, 5), (100, 1)])
def test_ic2_selects_the_planted_r_in_at_least_95_percent_of_200_replications_with_wilson_lower_bound_above_95(NT, r):
    hit = rates(NT, r)
    assert wilson(hit["ic2"], 200)[0] > 0.95 and hit["ic1"] >= 190


def test_ic3_fact_at_n_t_200_r_3_is_far_below_95_percent_documented_measured():
    hit = rates(200, 3)
    assert wilson(hit["ic3"], 200)[1] < 0.5                    # measured 0.33 (0.269, 0.398): the criterion's own weak penalty, formula checked against the paper by Wave 4x


def test_ic1_is_below_95_percent_at_n_t_50_r_5_fact():
    hit = rates(50, 5)
    assert wilson(hit["ic1"], 200)[1] < 0.95 and wilson(hit["ic2"], 200)[0] > 0.95


def test_factor_space_angle_to_the_truth_shrinks_as_n_t_grow_median_over_replications():
    med = {}
    for NT in (50, 100, 200):
        rng = np.random.default_rng([99, 3, NT])
        a = []
        for _ in range(8):
            f, L, X = panel(NT, NT, 3, rng)
            fit = FA.fit_dynamic_factor(pd.DataFrame(X, index=pd.bdate_range("2000-01-03", periods=NT)), 3, 1)
            a.append(np.degrees(subspace_angles(f, fit.smoothed_factors.to_numpy()).max()))
        med[NT] = float(np.median(a))
    assert med[50] > med[100] > med[200], med                  # measured medians 21.6, 18.4, 11.3 degrees (r = 3); at N = T = 400 6.1
    assert med[200] < 0.75 * med[50]
