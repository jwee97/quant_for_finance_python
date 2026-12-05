"""Demonstration of the honest causal forest (MASTER_SPEC 17.9). Generated data are ``simulated`` (the true effect is known); typed data are ``user_file`` and carry an unconfoundedness warning."""

from __future__ import annotations

import numpy as np

from .causalforest import CausalForest
from .registry import check, integer, line, method, num, select, series, table


@method("causal", "forest", "Causal forest: heterogeneous treatment effects with intervals", "A simplified honest causal forest on randomised generated data with a known effect (step, smooth or none), with its estimate, interval and the truth along the effect-modifying covariate; or on your own (x, outcome, treated) triples.",
        [select("effect", "True effect", [("step", "Step: 1 for x < 0 and 3 for x > 0"), ("smooth", "Smooth: 1 + x"), ("none", "Constant: 1.5 (no heterogeneity)")]), integer("n", "Observations", 1500, 400, 2500), integer("trees", "Trees", 160, 40, 240), num("noise", "Outcome noise sd", 1.0, 0.1, 3.0),
         num("propensity", "Treatment probability", 0.5, 0.1, 0.9), num("widen", "Interval widening factor (1 = plain standard-error interval, 1.5 = conservative default)", 1.5, 1.0, 3.0), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your covariate", max_len=2500), series("y", "Your outcome", max_len=2500), series("z", "Your treatment indicator (0 or 1)", max_len=2500)],
        ["Estimated effects are conditional associations that equal causal effects only under unconfoundedness and overlap: true by design for the generated randomised data; an assumption, not a test, for your data (a treatment chosen on information that also drives the outcome biases every estimate).",
         "Honest trees (the data that choose the splits never estimate the leaf effects), groups of trees sharing half-samples for the variance (bootstrap of little bags). This is a simplified forest, not grf, and its intervals are NOT approximately valid in general. Measured (scripts/causal_forest_coverage.py, 60 simulations, nominal 95%): the plain interval (widening 1) covers 83.6% for the smooth effect 1 + x1 (Wilson 0.80-0.87), 87.9% for a constant effect, 73% at interior points of a step effect and 38% at the grid points next to the jump, because the forest estimate is biased towards a smoother function and the standard error ignores that bias. The widening 1.5 (the default on this page; the library default is 1) measured 93.6%, 94.8%, 90.0% and 59%: an empirical calibration on these designs, not a guarantee, and no remedy at jumps or boundaries.",
         "With a fixed number of trees the standard error has a Monte-Carlo floor and need not shrink with the sample size."], ["wager2018", "athey2016", "sexton2009"], "S17.9.04")
def forest(p):
    r = np.random.default_rng(p["seed"])
    if p["x"] or p["y"] or p["z"]:
        x, y, w = np.array(p["x"]), np.array(p["y"]), np.array(p["z"])
        if not (len(x) == len(y) == len(w)) or len(x) < 400 or not set(np.unique(w)) <= {0, 1}:
            raise ValueError("x, outcome and treatment need the same length (at least 400) and the treatment must be 0 or 1")
        src, truth_fn = "user_file", None
        X = x[:, None]
    else:
        n = p["n"]
        X = r.uniform(-1, 1, (n, 4))
        w = r.binomial(1, p["propensity"], n)
        truth_fn = {"step": lambda Z: 1 + 2 * (Z[:, 0] > 0), "smooth": lambda Z: 1 + Z[:, 0], "none": lambda Z: np.full(len(Z), 1.5)}[p["effect"]]
        y = 2 * X[:, 1] + truth_fn(X) * w + p["noise"] * r.standard_normal(n)
        src = "simulated"
    f = CausalForest(p["trees"], seed=p["seed"], min_leaf=8, widen=p["widen"]).fit(X, y, w)
    g = np.zeros((25, X.shape[1]))
    lo, hi = np.quantile(X[:, 0], [0.05, 0.95])
    g[:, 0] = np.linspace(lo, hi, 25)
    pr = f.predict(g)
    out = {"summary": [{"label": "Average of the estimated effects", "value": float(pr["tau"].mean())}, {"label": "Mean standard error", "value": float(pr["se"].mean())}, {"label": "Share of splits on covariate 1", "value": float(f.importance()[0])}, {"label": "Trees", "value": f.B}],
           "tables": [table("Estimated effect along covariate 1", ["x1", "Estimate", "Lower (nominal 95%, widened)", "Upper (nominal 95%, widened)"] + (["Truth"] if truth_fn else []), [[float(g[i, 0]), float(pr["tau"][i]), float(pr["lower"][i]), float(pr["upper"][i])] + ([float(truth_fn(g[i:i + 1])[0])] if truth_fn else []) for i in range(25)])],
           "charts": [line("Estimated effect with 95% interval", g[:, 0], {"estimate": pr["tau"], "lower": pr["lower"], "upper": pr["upper"], **({"truth": truth_fn(g)} if truth_fn else {})}, "x1", "effect")], "checks": [], "source": src}
    if truth_fn:
        tr = truth_fn(g)
        interior = np.abs(g[:, 0]) < 0.6
        cover = float(np.mean(((pr["lower"] <= tr) & (tr <= pr["upper"]))[interior]))
        rmse = float(np.sqrt(np.mean((pr["tau"] - tr) ** 2)))
        const = float(np.sqrt(np.mean((tr.mean() - tr) ** 2)))
        out["summary"] += [{"label": "RMSE of the forest effect along x1", "value": rmse}, {"label": "RMSE of a single average effect", "value": const}, {"label": "Interval coverage in the interior |x1| < 0.6 (one dataset)", "value": cover}]
        out["checks"].append(check("RMSE against a constant effect (step/smooth effects: the forest should be better)", 0.0, max(0.0, rmse - (const if p["effect"] != "none" else 0.45)), 0.0 if p["effect"] != "none" else 0.0))
        out["notes"] = ["The truth is known only because the data were generated; coverage from a single dataset is noisy."]
    else:
        out["warnings"] = ["Your data: the estimates are effects of the treatment on the outcome only if the treatment is unconfounded given the covariate shown (and overlap holds). Nothing here tests that; a confounded treatment gives a biased 'effect'."]
    return out
