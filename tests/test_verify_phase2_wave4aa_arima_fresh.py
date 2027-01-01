"""Wave 4aa INDEPENDENT verification, P29.2.02: a fresh ARMA(3,2) series (seed 88000033, n = 100, linear trend added) on which ``fit_arima`` ends 1.54 log-likelihood units below a point that statsmodels'
best-of search (Nelder-Mead from the Hannan-Rissanen-like SARIMAX start, 3 methods x 3 starts + NM polish) reaches and that is a valid stationary / invertible ARMA (inverse AR root 0.852, inverse MA root 0.9999999934).
The likelihood is evaluated with OUR engine at that point (-134.6763915326), so the comparison does not depend on statsmodels' likelihood convention."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from src.econometrics.arima import _max_inv_root, arma_loglik, fit_arima


def poly_from_roots(rng, k, mod):
    roots = []
    while len(roots) < k:
        if k - len(roots) >= 2 and rng.random() < 0.5:
            r = mod * rng.uniform(0.3, 1.0)
            th = rng.uniform(0.1, np.pi - 0.1)
            roots += [r * np.exp(1j * th), r * np.exp(-1j * th)]
        else:
            roots.append(mod * rng.uniform(-1, 1) * rng.choice([1.0, 1.0]))
    return np.poly(roots[:k]).real


def series_88000033():
    seed = 88_000_033
    rng = np.random.default_rng(seed)
    combos = [(p, q) for p in range(4) for q in range(4) if p + q >= 1]
    p, q = combos[seed % len(combos)]
    n = [100, 200, 500, 1000][(seed // len(combos)) % 4]
    near = rng.random() < 0.35
    mar = rng.uniform(0.98, 0.9995) if near else rng.uniform(0.3, 0.97)
    mma = rng.uniform(0.98, 0.9995) if (near and rng.random() < 0.5) else rng.uniform(0.2, 0.95)
    arp = poly_from_roots(rng, p, mar) if p else np.r_[1.0]
    mac = poly_from_roots(rng, q, mma) if q else np.r_[1.0]
    e = rng.standard_normal(n + 500) * rng.uniform(0.5, 3)
    y = lfilter(mac, arp, e)[500:]
    y = y + rng.uniform(-5, 5)
    kind = rng.choice(["plain", "trend", "outlier", "both"])
    if kind in ("trend", "both"):
        y = y + rng.uniform(-1, 1) * np.arange(n) / n * np.std(y)
    if kind in ("outlier", "both"):
        idx = rng.choice(n, size=max(1, n // 100), replace=False)
        y[idx] += rng.choice([-1, 1], len(idx)) * rng.uniform(4, 8) * np.std(y)
    return p, q, pd.Series(y, index=pd.bdate_range("2001-01-01", periods=n))


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 numerical: fit_arima ARMA(3,2) n=100 (fresh seed 88000033) stops at loglik -136.217, 1.54 below a valid invertible point (-134.676) found by statsmodels' best-of search. Fails under --runxfail.")
def test_pin_fit_arima_reaches_the_best_known_point_on_fresh_arma32_series_88000033():
    p, q, y = series_88000033()
    assert (p, q, len(y)) == (3, 2, 100)
    bp = np.array([-0.17254660319383588, 1.5986900901740648, -0.6236422873323146, -0.045114639597060455, -1.998953743626496, 0.999999986854751, 0.7983891404529114])
    ar, ma, s2 = bp[1:4], bp[4:6], bp[-1]
    mu = bp[0] / (1 - ar.sum())
    assert _max_inv_root(ar) < 1 and _max_inv_root(-ma) < 1
    best_known = arma_loglik(y.to_numpy() - mu, ar, ma, s2)
    r = fit_arima(y, (3, 0, 2))
    assert r.loglik >= best_known - 1e-6, (r.loglik, best_known, r.fit_info)
