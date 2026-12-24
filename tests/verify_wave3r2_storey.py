"""Round-2 verifier's own Storey q-value implementation (textbook, fixed lambda), independent of src.stats.inference."""
from __future__ import annotations
import numpy as np


def my_storey_q(p, lam=0.5):
    p = np.asarray(p, float)
    m = len(p)
    pi0 = min(1.0, max(1.0 / m, (p > lam).sum() / ((1 - lam) * m)))
    o = np.argsort(p)
    q = pi0 * m * p[o] / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1.0)
    return out, pi0
