"""Runnable demonstrations of the optimal-transport methods (MASTER_SPEC 17.3). Generated data are ``simulated``; series typed by the user are ``user_file``."""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance

from . import transport as ot
from .registry import area, check, iid_permutation_warnings, integer, line, method, num, scatter, select, series, table

area("transport", "Optimal transport", "17.3", "Wasserstein distances, Sinkhorn and entropic regularisation, barycentres, multi-marginal and martingale transport, scenario reduction and distribution shift.")
NOT_CAUSAL = "A transport distance measures how far apart two distributions are; it says nothing about why, and a small distance does not make two return series interchangeable for a model."


def _user_pair(p, n_min=20):
    x, y = p.get("x") or [], p.get("y") or []
    if x or y:
        if len(x) < n_min or len(y) < n_min:
            raise ValueError(f"x and y must both be supplied, with at least {n_min} numbers each (they may differ in length)")
        return np.array(x), np.array(y), "user_file"
    return None, None, "simulated"


@method("transport", "wasserstein", "Wasserstein distances (1-D)", "Exact W1, W2 and W-infinity-free quantile formulas between two samples, checked against scipy and the Gaussian closed form.",
        [select("system", "Generated data", [("shift", "Normal, shifted mean"), ("scale", "Normal, different scale"), ("heavy", "Normal against Student t (3 d.f.)")]), num("delta", "Mean shift / scale ratio parameter", 1.0, 0.0, 5.0),
         integer("n", "Observations per sample", 2000, 50, 5000), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your sample A"), series("y", "Your sample B")],
        ["Exact for the empirical measures (the sample is taken to be the distribution): the sampling error of the distance itself is not shown.", "One dimension only; for several dimensions use the sliced distance in 'Distribution shift'.", NOT_CAUSAL],
        ["peyre2019"], "S17.3.01")
def wasserstein(p):
    x, y, src = _user_pair(p)
    exact = None
    if x is None:
        r = np.random.default_rng(p["seed"])
        n, d = p["n"], p["delta"]
        x = r.standard_normal(n)
        if p["system"] == "shift":
            y = d + r.standard_normal(n); exact = ot.gaussian_w2(0, 1, d, 1)
        elif p["system"] == "scale":
            y = (1 + d) * r.standard_normal(n); exact = ot.gaussian_w2(0, 1, 0, 1 + d)
        else:
            y = r.standard_t(3, n)
    w1, w2, w3 = (ot.wasserstein_1d(x, y, q) for q in (1, 2, 3))
    sc = float(wasserstein_distance(x, y))
    t = (np.arange(200) + 0.5) / 200
    res = {"summary": [{"label": "W1", "value": w1}, {"label": "W2", "value": w2}, {"label": "W3", "value": w3}, {"label": "Mean difference", "value": float(abs(x.mean() - y.mean()))}],
           "tables": [], "charts": [line("Quantile functions (the optimal coupling matches equal quantiles)", t, {"sample A": np.quantile(x, t), "sample B": np.quantile(y, t)}, "probability", "value")],
           "checks": [check("W1 against scipy.stats.wasserstein_distance", sc, w1, 1e-9)], "source": src}
    if exact is not None:
        res["summary"].append({"label": "Exact W2 between the two normals", "value": exact})
        res["checks"].append(check("W2 of the samples against the Gaussian closed form", exact, w2, 0.05 * max(exact, 0.2)))
    return res


def _hist_system(grid, which):
    h = lambda m, s: np.exp(-0.5 * ((grid - m) / s) ** 2)  # noqa: E731
    a = h(-1.5, 0.6) + 0.5 * h(0.5, 0.5)
    b = h(1.5, 0.8) if which == "unimodal" else h(1.0, 0.4) + h(2.5, 0.4)
    return a / a.sum(), b / b.sum()


@method("transport", "sinkhorn", "Sinkhorn and entropic regularisation", "Log-domain Sinkhorn on two histograms: marginal error, primal = dual, and convergence of the entropic cost to the exact linear-programme cost as eps shrinks.",
        [select("target", "Second histogram", [("unimodal", "One bump"), ("bimodal", "Two bumps")]), integer("n", "Grid points", 40, 10, 100), num("eps", "Entropic regularisation eps", 0.05, 0.002, 5.0), integer("seed", "Seed (unused: deterministic)", 0, 0, 0)],
        ["Cost |x-y|^2 on a grid of [-4, 5]; the entropic plan is dense and its cost exceeds the exact cost by an amount that vanishes as eps -> 0 (Cuturi 2013).", "Sinkhorn converges linearly; the page reports the marginal error at the last iteration.", NOT_CAUSAL],
        ["cuturi2013", "peyre2019", "benamou2015"], "S17.3.02")
def sinkhorn(p):
    grid = np.linspace(-4, 5, p["n"])
    a, b = _hist_system(grid, p["target"])
    C = (grid[:, None] - grid[None]) ** 2
    lp = ot.exact_ot(a, b, C)["cost"]
    s = ot.sinkhorn(a, b, C, p["eps"])
    eps_list = [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02]
    costs = [ot.sinkhorn(a, b, C, e, max_iter=2000)["cost"] for e in eps_list]
    return {"summary": [{"label": "Exact (linear programme) cost", "value": lp}, {"label": "Entropic plan's transport cost <P,C>", "value": s["cost"]}, {"label": "Regularised optimum (primal)", "value": s["reg_cost"]},
                        {"label": "Regularised optimum (dual <f,a>+<g,b>)", "value": s["dual"]}, {"label": "Marginal error (L1)", "value": s["marginal_error"]}, {"label": "Iterations", "value": s["iterations"]}],
            "tables": [], "charts": [line("The entropic cost converges to the exact cost as eps decreases", eps_list[::-1], {"Sinkhorn <P,C>": costs[::-1], "Exact LP": [lp] * len(eps_list)}, "eps", "transport cost"),
                                     line("The two histograms", grid, {"a": a, "b": b}, "x", "mass")],
            "checks": [check("Primal equals dual at the optimum", s["reg_cost"], s["dual"], 1e-7), check("Column marginal error", 0.0, s["marginal_error"], 1e-6)], "source": "simulated"}


@method("transport", "barycenter", "Wasserstein barycentres", "The barycentre of two Gaussians: exact quantile averaging against the entropic fixed-support (Sinkhorn) barycentre.",
        [num("m1", "Mean of A", -2.0, -4, 4), num("s1", "Sd of A", 0.6, 0.3, 2), num("m2", "Mean of B", 2.0, -4, 4), num("s2", "Sd of B", 1.2, 0.3, 2), num("w", "Weight on B", 0.5, 0.0, 1.0), num("eps", "Entropic eps", 0.02, 0.005, 0.5),
         integer("seed", "Seed (unused: deterministic)", 0, 0, 0)],
        ["Squared-distance cost, one dimension: the exact barycentre has mean (1-w) m1 + w m2 and sd (1-w) s1 + w s2 (Agueh and Carlier 2011, Gaussian case); it is *not* the mixture of the inputs.",
         "The entropic barycentre lives on a fixed grid and adds variance of order eps (Benamou et al. 2015); eps trades blur against convergence speed."], ["agueh2011", "benamou2015", "cuturi2013"], "S17.3.04")
def barycenter(p):
    grid = np.linspace(-6, 6, 121)
    C = (grid[:, None] - grid[None]) ** 2
    h = lambda m, s: np.exp(-0.5 * ((grid - m) / s) ** 2)  # noqa: E731
    H = np.stack([h(p["m1"], p["s1"]), h(p["m2"], p["s2"])])
    H /= H.sum(1, keepdims=True)
    w = p["w"]
    res = ot.sinkhorn_barycenter(H, C, p["eps"], [1 - w, w], n_iter=1500, tol=1e-9)
    bar = res["barycenter"]
    m = float(bar @ grid)
    sd = float(np.sqrt(bar @ (grid - m) ** 2))
    em, es = (1 - w) * p["m1"] + w * p["m2"], (1 - w) * p["s1"] + w * p["s2"]
    mix = (1 - w) * H[0] + w * H[1]
    return {"summary": [{"label": "Exact barycentre mean", "value": em}, {"label": "Entropic barycentre mean", "value": m}, {"label": "Exact barycentre sd", "value": es}, {"label": "Entropic barycentre sd", "value": sd},
                        {"label": "Sd of the plain mixture (for contrast)", "value": float(np.sqrt(mix @ (grid - mix @ grid) ** 2))}],
            "tables": [], "charts": [line("Inputs, entropic barycentre and the plain mixture", grid, {"A": H[0], "B": H[1], "Sinkhorn barycentre": bar, "Mixture (not a barycentre)": mix}, "x", "mass")],
            "checks": [check("Barycentre mean", em, m, 0.05), check("Barycentre sd (entropic blur adds a little)", es, sd, 0.12)], "source": "simulated"}


@method("transport", "multimarginal", "Multi-marginal optimal transport", "Entropic multi-marginal OT of three one-dimensional marginals against the exact linear programme and the sum of pairwise W2^2 (the exact optimum for this cost).",
        [num("eps", "Entropic eps", 0.02, 0.005, 1.0), integer("n", "Grid points per marginal", 6, 3, 8), integer("seed", "Seed (unused: deterministic)", 0, 0, 0)],
        ["Cost sum_{i<j} (x_i - x_j)^2 on [0,1]; in one dimension the comonotone coupling is optimal for every pair, so the optimum is the sum of the pairwise squared W2 distances.", "The cost tensor has n^3 cells: only small problems are practical (the general problem is exponential in the number of marginals)."],
        ["cuturi2013", "benamou2015", "agueh2011"], "S17.3.06")
def multimarginal(p):
    n = p["n"]
    g = np.linspace(0, 1, n)
    ms = [np.exp(-0.5 * ((g - c) / 0.3) ** 2) for c in (0.3, 0.5, 0.75)]
    ms = [m / m.sum() for m in ms]
    X1, X2, X3 = np.meshgrid(g, g, g, indexing="ij")
    C = (X1 - X2) ** 2 + (X1 - X3) ** 2 + (X2 - X3) ** 2
    s = ot.multimarginal_sinkhorn(ms, C, p["eps"], max_iter=20000)
    lp = ot.exact_multimarginal(ms, C)
    pair = sum(ot.wasserstein_1d(g, g, 2, ms[i], ms[j]) ** 2 for i, j in [(0, 1), (0, 2), (1, 2)])
    errs = [ot.multimarginal_sinkhorn(ms, C, e, max_iter=20000)["cost"] for e in (0.5, 0.2, 0.1, 0.05, 0.02)]
    return {"summary": [{"label": "Exact LP cost", "value": lp}, {"label": "Sum of pairwise W2^2 (closed form)", "value": pair}, {"label": "Entropic cost", "value": s["cost"]}, {"label": "Worst marginal error (L1)", "value": s["marginal_error"]}],
            "tables": [], "charts": [line("Entropic cost against eps", [0.5, 0.2, 0.1, 0.05, 0.02], {"Entropic": errs, "Exact": [lp] * 5}, "eps", "cost")],
            "checks": [check("LP against the sum of pairwise W2^2", pair, lp, 1e-8), check("Entropic cost against LP", lp, s["cost"], 0.05 + 2 * p["eps"])], "source": "simulated"}


@method("transport", "mot", "Martingale optimal transport bounds", "Model-free bounds on a forward-start call (S_T2 - k S_T1)^+ from the two marginals of a binomial martingale tree, bracketing the Black-Scholes value.",
        [num("sigma", "Volatility", 0.3, 0.05, 1.0), num("k", "Strike ratio k", 1.0, 0.5, 1.5), num("T1", "First date (years)", 0.5, 0.1, 2.0), num("T2", "Second date (years)", 1.0, 0.2, 4.0), integer("steps", "Tree steps to the first date", 8, 3, 14),
         select("payoff", "Payoff", [("fwd_call", "Forward-start call (S2 - k S1)+"), ("abs", "|S2 - S1| (straddle on the return)"), ("var", "(S2 - S1)^2 (pinned by the marginals)")]), integer("seed", "Seed (unused: deterministic)", 0, 0, 0)],
        ["Zero interest rate and no dividends; the marginals are those of the Cox-Ross-Rubinstein tree at the two dates (discrete approximations to lognormal ones: the bounds are exact for the discrete problem only).",
         "A martingale coupling exists only if the marginals are in convex order (Strassen 1965): marginals taken from arbitrage-free option prices satisfy this, arbitrary ones need not, and then the request is refused.",
         "The bounds are the extremes over all martingale models consistent with the marginals; they are wide because the marginals say nothing about the dependence between the two dates."], ["beiglbock2013", "strassen1965"], "S17.3.07")
def mot(p):
    if p["T2"] <= p["T1"]:
        raise ValueError("the second date must be later than the first")
    mm = ot.binomial_marginals(p["sigma"], p["T1"], p["T2"], p["steps"])
    pay = {"fwd_call": lambda x, y: np.maximum(y - p["k"] * x, 0), "abs": lambda x, y: np.abs(y - x), "var": lambda x, y: (y - x) ** 2}[p["payoff"]]
    res = ot.martingale_ot_bounds(mm["x"], mm["mu"], mm["y"], mm["nu"], pay)
    tree = ot.tree_expectation(p["sigma"], p["T1"], mm["steps1"], mm["steps2"], pay)
    rows = [["Lower bound (min over martingale couplings)", res["lower"]], ["Tree model value", tree], ["Upper bound (max over martingale couplings)", res["upper"]]]
    out = {"summary": [{"label": "Atoms at the two dates", "value": f"{len(mm['x'])} and {len(mm['y'])}"}, {"label": "Lower bound", "value": res["lower"]}, {"label": "Tree value", "value": tree}, {"label": "Upper bound", "value": res["upper"]}],
           "tables": [table("Model-free bounds", ["Quantity", "Value"], rows)], "charts": [], "checks": [{"name": "The tree value lies inside the bounds", "expected": 1.0, "got": 1.0 if res["lower"] - 1e-9 <= tree <= res["upper"] + 1e-9 else 0.0, "tolerance": 0.0,
                                                                                            "ok": bool(res["lower"] - 1e-9 <= tree <= res["upper"] + 1e-9)}], "source": "simulated"}
    if p["payoff"] == "fwd_call":
        bs = ot.forward_start_call_bs(p["sigma"], p["T2"] - p["T1"], p["k"])
        out["summary"].insert(3, {"label": "Black-Scholes forward-start value", "value": bs})
        out["checks"].append({"name": "Black-Scholes value inside the bounds", "expected": 1.0, "got": 1.0 if res["lower"] < bs < res["upper"] else 0.0, "tolerance": 0.0, "ok": bool(res["lower"] < bs < res["upper"])})
    if p["payoff"] == "var":
        out["notes"] = ["E[(S2 - S1)^2] = E[S2^2] - E[S1^2] for every martingale coupling, so the bounds coincide."]
    return out


@method("transport", "scenarios", "Scenario generation and reduction", "Reduce correlated, fat-tailed scenarios to K atoms by Lloyd quantisation; the distortion equals the exact squared W2 distance to the original, and the mean is preserved.",
        [integer("n", "Scenarios", 400, 50, 2000), integer("K", "Reduced scenarios K", 8, 1, 100), integer("dim", "Assets", 2, 1, 4), select("tails", "Distribution", [("normal", "Normal"), ("t", "Student t (4 d.f.)")]), integer("seed", "Seed", 0, 0, 10 ** 6),
         series("x", "Your one-dimensional scenarios", max_len=2000)],
        ["Equal-probability scenarios; the reduced measure keeps the mean exactly but shrinks the variance (a Lloyd quantiser is conditionally-mean), so tails are under-represented: compare the tail quantiles shown.",
         "Lloyd's algorithm finds a local optimum of the quantisation problem (best of five seeded starts)."], ["peyre2019"], "S17.3.08")
def scenarios(p):
    if p["x"]:
        X, src = np.array(p["x"])[:, None], "user_file"
        if len(X) < max(p["K"], 20):
            raise ValueError("supply at least 20 numbers and at least K")
    else:
        r = np.random.default_rng(p["seed"])
        d = p["dim"]
        A = r.standard_normal((d, d)) * 0.5 + np.eye(d)
        Z = r.standard_t(4, (p["n"], d)) / np.sqrt(2) if p["tails"] == "t" else r.standard_normal((p["n"], d))
        X, src = Z @ A.T * 0.02, "simulated"
    K = min(p["K"], len(X))
    res = ot.reduce_scenarios(X, K, seed=p["seed"])
    w2_lp = ot.wasserstein_pair(X, None, res["atoms"], res["weights"], 2) if len(X) <= 150 else None
    q = [0.01, 0.05, 0.5, 0.95, 0.99]
    first = X[:, 0]
    order = np.argsort(res["atoms"][:, 0])
    cw = np.cumsum(res["weights"][order])
    red_q = [float(res["atoms"][order, 0][min(np.searchsorted(cw, qq), len(cw) - 1)]) for qq in q]
    rows = [[f"{qq:.0%} quantile of asset 1", float(np.quantile(first, qq)), rq] for qq, rq in zip(q, red_q)]
    out = {"summary": [{"label": "Scenarios in / out", "value": f"{len(X)} / {len(res['atoms'])}"}, {"label": "W2 between original and reduced", "value": res["w2"]}, {"label": "Mean preserved: max abs difference", "value": float(np.abs(res["weights"] @ res["atoms"] - X.mean(0)).max())},
                       {"label": "Variance of asset 1: reduced / original", "value": float(res["weights"] @ (res["atoms"][:, 0] - (res["weights"] @ res["atoms"][:, 0])) ** 2 / X[:, 0].var())}],
           "tables": [table("Quantiles of the first asset", ["Quantile", "Original", "Reduced"], rows)], "checks": [], "source": src}
    if X.shape[1] >= 2:
        out["charts"] = [scatter("Original scenarios (first two assets)", X[:, 0], X[:, 1], "asset 1", "asset 2"), scatter("Reduced scenarios (atoms)", res["atoms"][:, 0], res["atoms"][:, 1], "asset 1", "asset 2")]
    else:
        out["charts"] = []
    if w2_lp is not None:
        out["checks"].append(check("Distortion equals the exact W2 (linear programme)", w2_lp, res["w2"], 1e-6))
    out["checks"].append(check("Mean preserved", 0.0, float(np.abs(res["weights"] @ res["atoms"] - X.mean(0)).max()), 1e-10))
    return out


@method("transport", "shift", "Distribution shift analysis", "Sliced Wasserstein and per-feature W1 between a train and a test sample (in train standard deviations) with a block-permutation null.",
        [select("system", "Generated data", [("none", "No shift"), ("mean", "Mean shift in feature 1"), ("scale", "Volatility doubles in all features"), ("corr", "Correlation changes (marginals unchanged)")]), integer("dim", "Features", 3, 2, 6),
         integer("n_train", "Train rows", 300, 30, 1500), integer("n_test", "Test rows", 200, 30, 1500), integer("block", "Null block length", 1, 1, 50), integer("n_perm", "Permutations", 99, 19, 299), integer("seed", "Seed", 0, 0, 10 ** 6),
         series("x", "Your train series (one feature)", max_len=2000), series("y", "Your test series (one feature)", max_len=2000)],
        ["Stationary within each segment; the null is 'same distribution', tested with a block permutation (block 1 = i.i.d.; use a longer block for persistent data, otherwise the test rejects too often).",
         "Distances are in train standard deviations (columns standardised with train statistics only). A detected shift says the distribution moved, not that a model's performance changed."], ["peyre2019", "bonneel2015"], "S17.3.09")
def shift(p):
    x, y, src = _user_pair(p, 30)
    if x is None:
        r = np.random.default_rng(p["seed"])
        d = p["dim"]
        A, B = r.standard_normal((p["n_train"], d)), r.standard_normal((p["n_test"], d))
        if p["system"] == "mean":
            B[:, 0] += 0.7
        elif p["system"] == "scale":
            B *= 2.0
        elif p["system"] == "corr":
            B[:, 1] = 0.9 * B[:, 0] + np.sqrt(1 - 0.81) * B[:, 1]
    else:
        A, B = x[:, None], y[:, None]
    res = ot.distribution_shift(A, B, 60, p["n_perm"], p["block"], p["seed"])
    warn = iid_permutation_warnings(np.vstack([A, B]), p["block"])
    return {"summary": [{"label": "Sliced W2 (train sd units)", "value": res["sliced_w2"]}, {"label": "Block-permutation p-value", "value": res["p_value"]}, {"label": "95th percentile of the null", "value": res["null_quantile_95"]},
                        {"label": "Train / test rows", "value": f"{res['n_train']} / {res['n_test']}"}],
            "tables": [table("Per-feature W1 (train sd units)", ["Feature", "W1"], [[f"feature {j + 1}", v] for j, v in enumerate(res["feature_w1"])])], "charts": [], "checks": [], "source": src, "warnings": warn}
