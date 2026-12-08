"""Helpers of the independent verification tests of the portfolio engine (S18). Nothing here imports the engine's solver: the reference solvers are written from scratch."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def world(n=6, seed=0, k=3, mu_scale=0.01, cov_scale=0.01):
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(n, k))
    S = (B @ B.T + np.diag(rng.uniform(0.5, 2.0, n))) / (k + 2) * cov_scale
    names = [f"A{i}" for i in range(n)]
    return pd.DataFrame(S, index=names, columns=names), pd.Series(rng.normal(mu_scale, mu_scale, n), index=names)


def brute_qp(P, q, Aeq, beq, G, h, tol=1e-9):
    """Exact solution of ``min 1/2 x'Px + q'x  s.t. Aeq x = beq, G x <= h`` for a strictly convex ``P`` by enumerating active sets: for every subset S of the inequality rows treated as equalities solve
    the KKT linear system, accept the first point that is primal feasible with non-negative multipliers (for strictly convex P the KKT point is unique, so any accepted subset gives THE solution).
    Exponential in the number of inequality rows: used for 4-6 variables and at most about 14 rows only."""
    n = len(q)
    m = len(h)
    pe = len(beq)
    best = None
    for r in range(0, min(m, n) + 1):
        for S in itertools.combinations(range(m), r):
            rows = list(S)
            A = np.vstack([Aeq, G[rows]]) if pe + r else np.zeros((0, n))
            b = np.concatenate([beq, h[rows]]) if pe + r else np.zeros(0)
            K = np.block([[P, A.T], [A, np.zeros((len(b), len(b)))]])
            rhs = np.concatenate([-q, b])
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                continue
            x, lam = sol[:n], sol[n:]
            if (G @ x - h).max(initial=-1) > tol:
                continue
            mu = lam[pe:]
            if (mu < -tol).any():
                continue
            val = 0.5 * x @ P @ x + q @ x
            if best is None or val < best[1] - 1e-14:
                best = (x, val, lam)
    return best
