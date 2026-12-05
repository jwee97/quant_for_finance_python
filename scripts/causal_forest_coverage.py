"""Coverage of the causal-forest intervals by simulation (MASTER_SPEC 17.9), committed so that the numbers quoted on the page and in docs/mathematical_research_library.md can be reproduced.

    python scripts/causal_forest_coverage.py [--reps 40] [--out reports/causal_forest_coverage.json] [--only smooth]

Data: n = 1500 units, 4 covariates uniform on (-1, 1), treatment w ~ Bernoulli(0.5), y = 2 x2 + w tau(x) + N(0, 1).
Effects: ``smooth`` tau = 1 + x1; ``constant`` tau = 1.5; ``step`` tau = 1 + 2 (x1 > 0) (evaluated on the grid x1 in {-0.6, ..., 0.6} with the three points nearest the jump dropped: coverage at the jump itself is poorer and is reported separately as ``step_at_jump``).
Grid: the 7 points x1 = -0.6, -0.4, ..., 0.6 with the other covariates 0. Forest: 160 trees, groups of 4, min_leaf 8, default mtry. Replication r uses data seed 500 + r and forest seed r (the same as tests/test_verify_mathlib_wave2_forest_nsde.py).
For each factor in WIDEN the interval is tau_hat +- 1.96 * factor * se; ``coverage`` is the share of (replication, point) pairs whose interval contains the true effect and ``wilson`` its 95 % Wilson interval (pairs within one replication are
correlated, so the Wilson interval is narrower than the true uncertainty: it is a guide, not exact). ``bias`` and ``sd`` are per point over replications; ``mean_se`` is the mean reported standard error.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from src.mathlib.causalforest import CausalForest
from src.validation.sequential_sim import wilson

WIDEN = (1.0, 1.15, 1.3, 1.4, 1.5, 1.75, 2.0)
EFFECTS = {"smooth": lambda X: 1 + X[:, 0], "constant": lambda X: np.full(len(X), 1.5), "step": lambda X: 1 + 2.0 * (X[:, 0] > 0)}


def data(n, seed, tau, p=4, noise=1.0):
    r = np.random.default_rng(seed)
    X = r.uniform(-1, 1, (n, p))
    w = r.binomial(1, 0.5, n)
    return X, 2 * X[:, 1] + w * tau(X) + noise * r.standard_normal(n), w


def run(name, reps, n=1500, trees=160):
    tau = EFFECTS[name]
    g = np.zeros((7, 4)); g[:, 0] = np.linspace(-0.6, 0.6, 7)
    T, S = [], []
    for rep in range(reps):
        X, y, w = data(n, 500 + rep, tau)
        pr = CausalForest(trees, seed=rep, min_leaf=8, widen=1.0).fit(X, y, w).predict(g)
        T.append(pr["tau"]); S.append(pr["se"])
    T, S, truth = np.array(T), np.array(S), tau(g)
    out = {"effect": name, "n": n, "trees": trees, "reps": reps, "grid_x1": g[:, 0].tolist(), "bias": (T.mean(0) - truth).tolist(), "sd": T.std(0, ddof=1).tolist(), "mean_se": S.mean(0).tolist(), "coverage": {}}
    sets = {"all": np.ones(7, bool)}
    if name == "step":
        sets = {"away_from_jump": np.abs(g[:, 0]) > 0.3, "step_at_jump": np.abs(g[:, 0]) <= 0.3}
    for label, mask in sets.items():
        for f in WIDEN:
            hit = (np.abs(T[:, mask] - truth[mask]) <= 1.96 * f * S[:, mask])
            _, lo, hi = wilson(int(hit.sum()), int(hit.size))
            out["coverage"][f"{label}@{f}"] = {"coverage": float(hit.mean()), "wilson": [float(lo), float(hi)], "pairs": int(hit.size)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--out", default="reports/causal_forest_coverage.json")
    ap.add_argument("--only", choices=list(EFFECTS))
    a = ap.parse_args()
    res = []
    for name in ([a.only] if a.only else list(EFFECTS)):
        t0 = time.time()
        res.append(run(name, a.reps))
        print(name, "done in %.0f s" % (time.time() - t0), {k: round(v["coverage"], 3) for k, v in res[-1]["coverage"].items() if k.endswith("@1.0") or k.endswith("@1.4")}, flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"note": "simulated data; see the module docstring for the design", "results": res}, open(a.out, "w"), indent=1)
