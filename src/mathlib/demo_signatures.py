"""Runnable demonstrations of path signatures and rough-path tools (MASTER_SPEC 17.2). Generated data are ``simulated``; typed series are ``user_file``."""

from __future__ import annotations

import numpy as np

from . import signatures as sg
from .registry import area, check, integer, line, method, num, scatter, select, series, table

area("signatures", "Path signatures and rough paths", "17.2", "Signatures, log-signatures, lead-lag transforms, signature kernels, features for irregular series, a neural controlled differential equation and rough-volatility tools.")
SYN = "Regression and network demonstrations use synthetic random-walk paths with a known path-dependent target: they show what the method can represent, not that any market quantity is predictable."


def _path(p, d_default=2):
    x, y = p.get("x") or [], p.get("y") or []
    if x or y:
        if len(x) != len(y) or len(x) < 3:
            raise ValueError("x and y must both be supplied with the same length (at least 3): they are the two coordinates of your path")
        return np.column_stack([x, y]), "user_file"
    r = np.random.default_rng(p["seed"])
    n = p["n"]
    if p["system"] == "circle":
        th = np.linspace(0, 2 * np.pi, n + 1)
        return np.column_stack([np.cos(th), np.sin(th)]), "simulated"
    return np.cumsum(r.standard_normal((n + 1, d_default)) / np.sqrt(n), axis=0), "simulated"


@method("signatures", "signature", "Signature and log-signature", "The depth-N signature of a planar path with Chen's identity, the shuffle identity, the closed form for a straight line and the log-signature in the Lyndon basis.",
        [select("system", "Generated path", [("walk", "2-d random walk"), ("circle", "Unit circle (polygon)")]), integer("n", "Segments", 40, 4, 400), integer("depth", "Depth", 4, 1, 5), integer("seed", "Seed", 0, 0, 10 ** 6),
         series("x", "Your path, first coordinate", max_len=400), series("y", "Your path, second coordinate", max_len=400)],
        ["The path is the piecewise-linear interpolation of the points; the signature is exact for that path and says nothing about the process between observations.",
         "Invariant to translation and to inserting points on a segment (reparametrisation); to keep the starting level and the clock, add a base point and a time channel (see 'Features').", "Level 2's antisymmetric part is the Levy area; the log-signature lies in the free Lie algebra."],
        ["chen1958", "lyons1998", "chevyrev2016"], "S17.2.01")
def signature(p):
    x, src = _path(p)
    d = p["depth"]
    S = sg.signature(x, d)
    mid = len(x) // 2
    head, tail = x[:mid + 1], x[mid:]
    prod = sg.tensor_mul(sg.signature(head, d), sg.signature(tail, d), d)
    chen = max(float(np.abs(a - b).max()) for a, b in zip(S, prod))
    shuffle = abs(S[1][0] * S[1][1] - (S[2][0, 1] + S[2][1, 0])) if d >= 2 else 0.0
    ls = sg.log_signature(x, d)
    back = sg.tensor_exp_element(ls["tensor"], d)
    rt = max(float(np.abs(a - b).max()) for a, b in zip(S, back))
    rows = [[f"S{''.join(map(str, idx))}", float(S[k][idx])] for k in range(1, min(d, 3) + 1) for idx in np.ndindex(*(2,) * k)]
    lrows = [["".join(map(str, w)), float(c)] for w, c in zip(ls["words"], ls["coordinates"])]
    line_path = np.array([x[0], x[-1]])
    Sl = sg.signature(line_path, d)
    inc = x[-1] - x[0]
    ex = np.array(1.0)
    errs = []
    for k in range(1, d + 1):
        ex = np.multiply.outer(ex, inc) / k
        errs.append(float(np.abs(Sl[k] - ex).max()))
    return {"summary": [{"label": "Segments", "value": len(x) - 1}, {"label": "Level-1 (increment x, y)", "value": f"{S[1][0]:.4g}, {S[1][1]:.4g}"}, {"label": "Levy area", "value": sg.levy_area(x)},
                        {"label": "Log-signature dimensions by level (Witt)", "value": ", ".join(map(str, ls["dimension"]))}, {"label": "Log-signature coordinates", "value": len(ls["coordinates"])}],
            "tables": [table("Signature coordinates (levels up to 3)", ["Word", "Value"], rows), table("Log-signature in the Lyndon basis", ["Lyndon word", "Coefficient"], lrows)],
            "charts": [scatter("The path", x[:, 0], x[:, 1], "x", "y", max_points=400)],
            "checks": [check("Chen's identity: S(path) = S(first half) (x) S(second half), max abs error", 0.0, chen, 1e-9), check("Shuffle identity S^0 S^1 = S^01 + S^10", 0.0, float(shuffle), 1e-10),
                       check("Straight line: S equals the tensor exponential of the increment (max error)", 0.0, max(errs), 1e-12), check("exp(log S) = S (max error)", 0.0, rt, 1e-8), check("Log-signature is a Lie element (basis fit residual)", 0.0, ls["residual"], 1e-8)],
            "source": src}


@method("signatures", "leadlag", "Lead-lag transform", "The lead-lag path of a series and the identity: the Levy area of the lead-lag path equals half the sum of squared increments.",
        [integer("n", "Observations", 60, 5, 400), num("vol", "Volatility of the generated random walk", 1.0, 0.01, 10.0), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your series", max_len=400)],
        ["Piecewise-linear interpolation of the series; the area identity is exact for that path (it is Itô's quadratic variation in discrete form).", "The transform doubles the dimension: depth costs grow accordingly."],
        ["chevyrev2016"], "S17.2.03")
def leadlag(p):
    src = "user_file" if p["x"] else "simulated"
    if p["x"]:
        if len(p["x"]) < 5:
            raise ValueError("supply at least 5 numbers")
        x = np.array(p["x"])[:, None]
    else:
        x = np.cumsum(np.random.default_rng(p["seed"]).standard_normal(p["n"]) * p["vol"])[:, None]
    ll = sg.lead_lag(x)
    qv = float(np.sum(np.diff(x[:, 0]) ** 2))
    area_ = abs(sg.levy_area(ll))
    return {"summary": [{"label": "Observations", "value": len(x)}, {"label": "Points of the lead-lag path", "value": len(ll)}, {"label": "Sum of squared increments (quadratic variation)", "value": qv}, {"label": "|Levy area| of the lead-lag path", "value": area_}],
            "tables": [], "charts": [scatter("Lead-lag path (lag on the horizontal axis, lead on the vertical)", ll[:, 1], ll[:, 0], "lag", "lead", max_points=600)],
            "checks": [check("|Levy area| = half the quadratic variation", 0.5 * qv, area_, 1e-9 * max(1.0, qv))], "source": src}


@method("signatures", "kernel", "Signature kernel (truncated and Goursat PDE)", "The signature kernel of two paths by the truncated sum and by the Goursat PDE at several refinements; the Gram matrix of several paths is positive semi-definite.",
        [integer("n", "Segments per path", 6, 3, 12), num("scale", "Step size of the random walks", 0.3, 0.05, 1.0), integer("depth", "Truncation depth", 6, 2, 6), integer("seed", "Seed", 0, 0, 10 ** 6)],
        ["Kernel on paths with piecewise-linear interpolation. The truncated kernel converges quickly only when the paths are short (small increments); long or rough paths need a normalisation or the PDE form.",
         "The PDE solver here is a finite-difference scheme whose accuracy is limited by the refinement: first-order and second-order versions are shown."], ["kiraly2019", "salvi2021"], "S17.2.04")
def kernel(p):
    r = np.random.default_rng(p["seed"])
    a, b = (np.cumsum(r.standard_normal((p["n"], 2)) * p["scale"], axis=0) for _ in range(2))
    depths = list(range(1, p["depth"] + 1))
    tr = [sg.signature_kernel_truncated(a, b, d) for d in depths]
    exact = tr[-1]
    refs = [1, 2, 4, 8]
    p2 = [sg.signature_kernel_pde(a, b, m, 2) for m in refs]
    p1 = [sg.signature_kernel_pde(a, b, m, 1) for m in refs]
    G = sg.signature_kernel_gram([np.cumsum(r.standard_normal((p["n"], 2)) * p["scale"], axis=0) for _ in range(6)], min(p["depth"], 5))
    mine = float(np.linalg.eigvalsh(G).min())
    return {"summary": [{"label": f"Truncated kernel (depth {p['depth']})", "value": exact}, {"label": "PDE, second order, refinement 8", "value": p2[-1]}, {"label": "PDE, first order, refinement 8", "value": p1[-1]}, {"label": "Smallest Gram eigenvalue (6 paths)", "value": mine}],
            "tables": [table("Kernel value by method", ["Refinement m", "PDE first order", "PDE second order"], [[m, a1, a2] for m, a1, a2 in zip(refs, p1, p2)])],
            "charts": [line("Truncated kernel against depth", depths, {"truncated kernel": tr}, "depth", "k(x, y)"), line("PDE solution against refinement", refs, {"first order": p1, "second order": p2, f"truncated, depth {p['depth']}": [exact] * len(refs)}, "refinement m", "k(x, y)")],
            "checks": [check("Second-order PDE (m = 8) against the truncated sum", exact, p2[-1], 2e-3 + 1e-3 * abs(exact)), check("Gram matrix is positive semi-definite (smallest eigenvalue >= 0)", 0.0, max(0.0, -mine), 1e-9)], "source": "simulated"}


@method("signatures", "features", "Signature features for irregular series", "Signature features of an irregularly sampled series (time channel, base point, optional lead-lag), and the check that inserting points on the interpolated path changes nothing.",
        [integer("n", "Observations", 30, 5, 300), integer("depth", "Depth", 3, 1, 4), select("lead_lag", "Lead-lag transform", [("no", "No"), ("yes", "Yes")]), select("time", "Time channel", [("yes", "Yes (sampling times matter)"), ("no", "No (invariant to the sampling times)")]),
         integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your values", max_len=300), series("y", "Your observation times (increasing; empty = generated irregular times)", max_len=300)],
        ["The path is the linear interpolation of the observations; features are exact for that path. Missing data and sampling irregularity are handled by the interpolation, which is an assumption (it is not a model of the process between observations).",
         "Without a time channel the features ignore *when* the observations happened; without a base point they ignore the starting level."], ["chevyrev2016", "chen1958", "kidger2020"], "S17.2.06")
def features(p):
    src = "user_file" if p["x"] else "simulated"
    r = np.random.default_rng(p["seed"])
    if p["x"]:
        v = np.array(p["x"])
        t = np.array(p["y"]) if p["y"] else np.sort(r.uniform(0, 1, len(v)))
        if len(v) < 5 or len(t) != len(v) or np.any(np.diff(t) <= 0):
            raise ValueError("supply at least 5 values and, optionally, as many strictly increasing times")
    else:
        t = np.sort(r.uniform(0, 1, p["n"]))
        v = np.cumsum(r.standard_normal(p["n"]) * 0.2)
    kw = dict(depth=p["depth"], lead_lag_transform=p["lead_lag"] == "yes", time_channel=p["time"] == "yes")
    f = sg.signature_features(v[:, None], t, **kw)
    tt, vv = [t[0]], [v[0]]
    for i in range(len(v) - 1):
        lam = r.uniform(0.2, 0.8)
        tt += [t[i] * (1 - lam) + t[i + 1] * lam, t[i + 1]]
        vv += [v[i] * (1 - lam) + v[i + 1] * lam, v[i + 1]]
    f2 = sg.signature_features(np.array(vv)[:, None], np.array(tt), **kw)
    diff = float(np.abs(f["features"] - f2["features"]).max()) if kw["lead_lag_transform"] is False else None
    top = np.argsort(-np.abs(f["features"]))[:10]
    out = {"summary": [{"label": "Observations", "value": len(v)}, {"label": "Channels of the path", "value": f["dimension"]}, {"label": "Features", "value": len(f["features"])}],
           "tables": [table("Ten largest features", ["Coordinate", "Value"], [[f["names"][i], float(f["features"][i])] for i in top])],
           "charts": [line("The series and its (irregular) observation times", t, {"value": v}, "time", "value")], "checks": [], "source": src}
    if diff is not None:
        out["checks"].append(check("Inserting extra points on the interpolated path leaves the features unchanged (max difference)", 0.0, diff, 1e-9))
    else:
        out["notes"] = ["With the lead-lag transform the invariance to inserted points does not hold (the transform depends on the sampling), so no invariance check is shown."]
    return out


@method("signatures", "regression", "Signature regression (synthetic)", "Ridge regression of a path-dependent target on signature features against an end-point baseline, on generated random-walk paths with a known target.",
        [select("target", "Target (computed from the path)", [("levy_area", "Levy area of a 2-d walk"), ("integral", "Integral of the walk over time"), ("quadratic_variation", "Quadratic variation (needs lead-lag)"), ("max", "Running maximum (not linear in the signature)")]),
         integer("depth", "Depth", 3, 1, 4), integer("n_train", "Training paths", 300, 50, 600), integer("n_test", "Test paths", 300, 50, 600), integer("length", "Steps per path", 24, 8, 60), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "Linear functionals of the signature are universal approximators of path functionals on compact sets, so a nonlinear target (the maximum) is approached only as the depth grows; a target linear in the signature (area, integral, quadratic variation) is recovered up to the ridge penalty.",
         "Test paths are independent draws: there is no time ordering to protect here. With real series the training window must precede the test window."], ["chevyrev2016", "chen1958"], "S17.2.02")
def regression(p):
    res = sg.signature_regression(p["target"], p["n_train"], p["n_test"], p["length"], p["depth"], p["seed"])
    yt, pr = res["y_test"], res["pred_test"]
    return {"summary": [{"label": "Test R^2, signature features", "value": res["r2_signature"]}, {"label": "Test R^2, end point only", "value": res["r2_end_point"]}, {"label": "Test R^2, forecast of the training mean", "value": res["r2_mean_forecast"]},
                        {"label": "Features", "value": res["n_features"]}, {"label": "Ridge penalty chosen on the last quarter of the training paths", "value": res["lambda"]}],
            "tables": [], "charts": [scatter("Test targets against signature predictions", yt, pr, "target", "prediction")],
            "checks": [], "source": "simulated", "notes": [SYN]}


@method("signatures", "ncde", "Neural controlled differential equation", "A small neural CDE dz = f(z) dX trained on generated paths to predict the running maximum, against an end-point baseline (PyTorch).",
        [select("target", "Target", [("max", "Running maximum of the walk"), ("integral", "Integral of the walk over time"), ("quadratic_variation", "Quadratic variation")]), integer("epochs", "Epochs", 50, 10, 100), integer("hidden", "Hidden size", 8, 4, 16),
         integer("substeps", "Solver substeps per segment", 1, 1, 3), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "The control is the piecewise-linear interpolation of the time-augmented path; the equation is solved by the explicit midpoint rule (second order, checked against matrix exponentials for a linear field). Training is full-batch Adam on a small sample: a demonstration of expressiveness, not tuned.",
         "Requires PyTorch (installed here)."], ["kidger2020", "lyons1998"], "S17.2.05")
def ncde(p):
    res = sg.train_neural_cde(p["target"], epochs=p["epochs"], hidden=p["hidden"], substeps=p["substeps"], seed=p["seed"])
    c = res["training_loss"]
    return {"summary": [{"label": "Test R^2, neural CDE", "value": res["r2_neural_cde"]}, {"label": "Test R^2, end point only", "value": res["r2_end_point"]}, {"label": "Test R^2, mean forecast", "value": res["r2_mean_forecast"]}, {"label": "Parameters", "value": res["parameters"]},
                        {"label": "Training loss: first / last epoch", "value": f"{c[0]:.4g} / {c[-1]:.4g}"}],
            "tables": [], "charts": [line("Training loss (standardised target)", range(1, len(c) + 1), {"loss": c}, "epoch", "mean squared error")], "checks": [], "source": "simulated", "notes": [SYN]}


@method("signatures", "rough", "Rough volatility: fractional Brownian motion and Hurst scaling", "Simulate a fractional Brownian log-volatility (the rough fractional stochastic volatility model) and recover its Hurst exponent from the scaling of increments.",
        [num("H", "True Hurst exponent H", 0.1, 0.02, 0.98), integer("n", "Points per path", 500, 100, 1000), integer("n_paths", "Paths", 20, 1, 100), num("q", "Moment order q", 2.0, 0.5, 4.0), integer("max_lag", "Largest lag", 20, 5, 60), integer("seed", "Seed", 0, 0, 10 ** 6),
         series("x", "Your log-volatility proxy series (replaces the simulation)", max_len=1000)],
        ["Exact simulation of fBm by Cholesky. The estimator regresses log E|x_{t+D} - x_t|^q on log D; applied to a *noisy proxy* of log-volatility (realised variance with estimation error) it is biased upward, which is the first-order difficulty with real data and is not corrected here.",
         "H < 1/2 gives rougher-than-Brownian paths; Gatheral, Jaisson and Rosenbaum (2018) report H of about 0.1 for log-volatility proxies of equity indices. Their numbers are not reproduced here. Rough-Bergomi pricing is not implemented."], ["gatheral2018"], "S17.2.07")
def rough(p):
    if p["x"]:
        x = np.array(p["x"])
        res = sg.hurst_scaling(x, p["q"], min(p["max_lag"], max(2, len(x) // 5)))
        return {"summary": [{"label": "Estimated H (your series)", "value": res["H"]}, {"label": "Observations", "value": len(x)}], "tables": [], "charts": [line("log moment against log lag", np.log(res["lags"]), {"data": res["log_moment"]}, "log lag", "log E|dx|^q")], "checks": [], "source": "user_file"}
    B = sg.fbm_cholesky(p["H"], p["n"], 1.0, p["seed"], p["n_paths"])
    ests = [sg.hurst_scaling(b, p["q"], p["max_lag"]) for b in B]
    Hs = np.array([e["H"] for e in ests])
    e0 = ests[0]
    return {"summary": [{"label": "True H", "value": p["H"]}, {"label": "Mean estimate over paths", "value": float(Hs.mean())}, {"label": "Std. dev. of the estimate across paths", "value": float(Hs.std(ddof=1)) if len(Hs) > 1 else None}],
            "tables": [], "charts": [line("Scaling regression (first path): slope / q estimates H", np.log(e0["lags"]), {"log E|dx|^q": e0["log_moment"], "fitted": e0["intercept"] + e0["slope"] * np.log(e0["lags"])}, "log lag", "log moment"),
                                     line("A simulated log-volatility path", np.arange(len(B[0])) / p["n"], {"log sigma_t (fBm)": B[0]}, "t", "value")],
            "checks": [check("Mean Hurst estimate against the truth", p["H"], float(Hs.mean()), 0.05)], "source": "simulated"}
