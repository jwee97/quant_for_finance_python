"""Runnable demonstrations of the information-theory methods (MASTER_SPEC 17.4) for the API and the page. Generated data are labelled ``simulated``; a series the user supplies is labelled ``user_file``."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import infotheory as it
from .registry import area, check, integer, line, method, num, scatter, select, series, table

area("infotheory", "Information theory", "17.4", "Mutual information, conditional mutual information, transfer entropy, directed information, information-theoretic feature selection and nonlinear dependence.")

COMMON = ["Observations are treated as exchangeable for the estimate itself; for time series the significance is judged by surrogates that keep the series' own autocorrelation (circular shifts, block shuffles), never by an i.i.d. formula.",
          "Information measures are statements about statistical dependence and prediction, not about causation or the direction of a physical effect."]


def _user_pair(p: dict, n_min: int = 30):
    x, y = p.get("x") or [], p.get("y") or []
    if x or y:
        if len(x) != len(y) or len(x) < n_min:
            raise ValueError(f"x and y must both be supplied, with the same length of at least {n_min}")
        return np.array(x), np.array(y), "user_file"
    return None, None, "simulated"


def _pair_system(system: str, n: int, rho: float, rng) -> tuple[np.ndarray, np.ndarray, str]:
    x = rng.standard_normal(n)
    if system == "gaussian":
        return x, rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal(n), "bivariate normal"
    if system == "quadratic":
        return x, x ** 2 + 0.2 * rng.standard_normal(n), "y = x^2 + noise (zero correlation, strong dependence)"
    if system == "independent":
        return x, rng.standard_normal(n), "independent normals"
    raise ValueError("unknown system")


@method("infotheory", "mi", "Mutual information", "KSG nearest-neighbour, binned (Miller-Madow) and Gaussian estimates of I(X;Y), with a permutation null.",
        [select("system", "Generated data", [("gaussian", "Bivariate normal (exact answer known)"), ("quadratic", "y = x^2 + noise (nonlinear)"), ("independent", "Independent normals")]),
         num("rho", "Correlation (bivariate normal)", 0.7, -0.99, 0.99), integer("n", "Observations", 1000, 100, 4000), integer("k", "Neighbours k (KSG)", 4, 1, 20), integer("bins", "Bins (binned estimator)", 8, 2, 30),
         integer("n_perm", "Null shifts", 99, 19, 149), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your x", max_len=4000), series("y", "Your y", max_len=4000)],
        ["i.i.d. observations for the estimators' accuracy statements; continuous variables with a density for KSG; each variable is standardised so the estimate does not depend on scale.", COMMON[1],
         "The null is a circular shift of y (keeps y's autocorrelation); it is a test of independence, not an interval for the estimate."], ["ksg2004"], "S17.4.01")
def mi(p: dict) -> dict:
    x, y, src = _user_pair(p)
    exact, label = None, "your data"
    if x is None:
        x, y, label = _pair_system(p["system"], p["n"], p["rho"], np.random.default_rng(p["seed"]))
        exact = it.gaussian_mi_from_correlation(p["rho"]) if p["system"] == "gaussian" else (0.0 if p["system"] == "independent" else None)
    rows = [["KSG (k=%d)" % p["k"], it.mutual_information_ksg(x, y, k=p["k"], seed=p["seed"])], ["Binned, plug-in", it.mutual_information_binned(x, y, p["bins"], "none")],
            ["Binned, Miller-Madow", it.mutual_information_binned(x, y, p["bins"])], ["Gaussian (assumes joint normality)", it.mutual_information_gaussian(x, y)]]
    null = it.permutation_null_mi(x, y, method="ksg", n_perm=p["n_perm"], seed=p["seed"], k=p["k"])
    res = {"summary": [{"label": "Data", "value": label}, {"label": "Observations", "value": len(x)}, {"label": "Pearson correlation", "value": float(np.corrcoef(x, y)[0, 1])},
                       {"label": "KSG estimate (nats)", "value": rows[0][1]}, {"label": "Permutation p-value (KSG, circular shift)", "value": null["p_value"]}, {"label": "95th percentile of the null", "value": null["null_quantile_95"]}],
           "tables": [table("Estimates of I(X;Y) in nats", ["Estimator", "Estimate"], rows)], "charts": [scatter("The sample", x, y, "x", "y")], "checks": [], "source": src}
    if exact is not None:
        res["summary"].append({"label": "Exact value (nats)", "value": exact})
        res["checks"].append(check("KSG against the exact value", exact, rows[0][1], 0.06))
    return res


@method("infotheory", "cmi", "Conditional mutual information", "I(X;Y|Z) by Frenzel-Pompe KSG, binned and Gaussian estimates for a common cause, a collider and a chain.",
        [select("system", "Structure", [("common_cause", "Common cause: X <- Z -> Y (X and Y independent given Z)"), ("collider", "Collider: X -> Z <- Y (dependent given Z)"), ("chain", "Chain: X -> Z -> Y (independent given Z)")]),
         integer("n", "Observations", 1500, 200, 4000), integer("k", "Neighbours k", 4, 1, 20), integer("seed", "Seed", 0, 0, 10 ** 6)],
        ["Continuous variables with a density; a dependence that disappears on conditioning does not rule out a causal link between X and Y (a chain's X still causes Y through Z)."] + COMMON[1:], ["frenzel2007", "ksg2004"], "S17.4.02")
def cmi(p: dict) -> dict:
    r = np.random.default_rng(p["seed"])
    n = p["n"]
    if p["system"] == "common_cause":
        z = r.standard_normal(n); x = z + 0.5 * r.standard_normal(n); y = z + 0.5 * r.standard_normal(n)
    elif p["system"] == "collider":
        x, y = r.standard_normal(n), r.standard_normal(n); z = x + y + 0.5 * r.standard_normal(n)
    else:
        x = r.standard_normal(n); z = x + 0.5 * r.standard_normal(n); y = z + 0.5 * r.standard_normal(n)
    rxy, rxz, ryz = (np.corrcoef(a, b)[0, 1] for a, b in ((x, y), (x, z), (y, z)))
    pc = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    exact = float(-0.5 * np.log(1 - pc ** 2))
    ksg = it.conditional_mutual_information_ksg(x, y, z, k=p["k"], seed=p["seed"])
    rows = [["I(X;Y), KSG", it.mutual_information_ksg(x, y, k=p["k"], seed=p["seed"])], ["I(X;Y|Z), KSG (Frenzel-Pompe)", ksg], ["I(X;Y|Z), binned (4 bins, Miller-Madow)", it.conditional_mutual_information_binned(x, y, z, 4)],
            ["I(X;Y|Z), Gaussian (partial correlation)", it.gaussian_cmi(x, y, z)], ["Exact for these linear-normal systems (sample partial correlation)", exact]]
    return {"summary": [{"label": "I(X;Y) KSG", "value": rows[0][1]}, {"label": "I(X;Y|Z) KSG", "value": ksg}, {"label": "Partial correlation", "value": float(pc)}], "tables": [table("Mutual information, with and without conditioning (nats)", ["Quantity", "Estimate"], rows)],
            "charts": [scatter("X against Y", x, y, "x", "y")], "checks": [check("KSG conditional MI against the partial-correlation formula", exact, ksg, 0.08)], "source": "simulated"}


def _var_te(a, b, c):
    A = np.array([[a, c], [0.0, b]])
    S = solve_discrete_lyapunov(A, np.eye(2))
    S1 = A @ S @ A.T + np.eye(2)
    return float(0.5 * np.log((S1[0, 0] - (A @ S)[0, 0] ** 2 / S[0, 0]) / 1.0))


@method("infotheory", "te", "Transfer entropy", "TE in both directions with lag embedding and a surrogate test, for a linear VAR, coupled logistic maps, independent AR(1)s or your own two series.",
        [select("system", "Generated data", [("var", "Linear VAR: y drives x (exact TE known)"), ("logistic", "Coupled logistic maps: y drives x"), ("independent", "Independent AR(1) series")]),
         num("coupling", "Coupling strength", 0.5, 0.0, 0.9), integer("n", "Observations", 1000, 200, 1500), integer("k", "Target history k", 1, 1, 2), integer("l", "Source history l", 1, 1, 2), integer("delay", "Embedding delay", 1, 1, 5),
         integer("lag", "Prediction lag", 1, 1, 6), select("method", "Estimator", [("ksg", "KSG nearest neighbour"), ("gaussian", "Gaussian (linear, Granger-equivalent)"), ("binned", "Binned (3 bins)")]),
         select("surrogate", "Surrogate", [("circular", "Circular shift of the source"), ("block", "Block shuffle of the source"), ("iid", "i.i.d. permutation (invalid for autocorrelated series)")]),
         integer("n_surrogates", "Surrogates", 39, 19, 79), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your series A (the 'source' for A to B)", max_len=1500), series("y", "Your series B (the 'target' for A to B)", max_len=1500)],
        ["Stationary series; the target's own past and the source's past (to the stated embedding) capture the relevant history; no unobserved common driver.",
         "The surrogate p-value tests 'no information from the source beyond the target's past'; the i.i.d. surrogate also destroys the source's autocorrelation and is shown only so its invalidity can be seen.", COMMON[1],
         "With a hidden common driver or a nonstationary mean TE is positive without any transfer between the series."], ["schreiber2000", "marschinski2002", "ksg2004"], "S17.4.03")
def te(p: dict) -> dict:
    a, b, src = _user_pair(p, 60)
    r = np.random.default_rng(p["seed"])
    n, c, exact, label = p["n"], p["coupling"], None, "your two series (A to B and B to A)"
    if a is None:
        if p["system"] == "var":
            x, y = np.zeros(n), np.zeros(n)
            for t in range(n - 1):
                y[t + 1] = 0.6 * y[t] + r.standard_normal(); x[t + 1] = 0.5 * x[t] + c * y[t] + r.standard_normal()
            exact, label = _var_te(0.5, 0.6, c), "linear VAR: y drives x"
        elif p["system"] == "logistic":
            x, y = np.zeros(n), np.zeros(n); x[0], y[0] = r.uniform(0.2, 0.8, 2)
            f = lambda v: 3.8 * v * (1 - v)  # noqa: E731
            e = min(c, 0.5)
            for t in range(n - 1):
                y[t + 1] = f(y[t]); x[t + 1] = (1 - e) * f(x[t]) + e * f(y[t])
            label = "coupled logistic maps (r = 3.8): y drives x"
        else:
            x, y = np.zeros(n), np.zeros(n)
            for t in range(1, n):
                x[t] = 0.7 * x[t - 1] + r.standard_normal(); y[t] = 0.7 * y[t - 1] + r.standard_normal()
            exact, label = 0.0, "independent AR(1) series"
        src_s, tgt_s, src_name, tgt_name = y, x, "y", "x"
        rev_s, rev_t = x, y
    else:
        src_s, tgt_s, src_name, tgt_name, rev_s, rev_t = a, b, "A", "B", b, a
    kw = dict(k=p["k"], l=p["l"], delay=p["delay"], lag=p["lag"], method=p["method"], surrogate=p["surrogate"], n_surrogates=p["n_surrogates"], seed=p["seed"])
    fwd = it.transfer_entropy_test(src_s, tgt_s, **kw)
    rev = it.transfer_entropy_test(rev_s, rev_t, **kw)
    lags = list(range(1, 9))
    curve_f = [it.transfer_entropy(src_s, tgt_s, k=p["k"], l=p["l"], delay=p["delay"], lag=g, method="gaussian") for g in lags]
    curve_r = [it.transfer_entropy(rev_s, rev_t, k=p["k"], l=p["l"], delay=p["delay"], lag=g, method="gaussian") for g in lags]
    rows = [[f"{src_name} to {tgt_name}", fwd["te"], fwd["surrogate_mean"], fwd["surrogate_quantile_95"], fwd["p_value"]], [f"{tgt_name} to {src_name}", rev["te"], rev["surrogate_mean"], rev["surrogate_quantile_95"], rev["p_value"]]]
    res = {"summary": [{"label": "Data", "value": label}, {"label": f"TE {src_name} to {tgt_name} (nats)", "value": fwd["te"]}, {"label": "Surrogate p-value", "value": fwd["p_value"]},
                       {"label": f"TE {tgt_name} to {src_name} (nats)", "value": rev["te"]}, {"label": "Surrogate p-value (reverse)", "value": rev["p_value"]}, {"label": "Valid for autocorrelated series", "value": str(fwd["valid_for_autocorrelated_series"])}],
           "tables": [table("Transfer entropy and its surrogate null", ["Direction", "TE", "Surrogate mean", "Surrogate 95th percentile", "p-value"], rows)],
           "charts": [line("Linear (Gaussian) transfer entropy against the prediction lag", lags, {f"{src_name} to {tgt_name}": curve_f, f"{tgt_name} to {src_name}": curve_r}, "lag", "nats")], "checks": [], "source": src}
    if exact is not None and p["method"] in ("gaussian", "ksg") and p["lag"] == 1 and p["k"] == 1 and p["l"] == 1 and p["system"] in ("var", "independent") and src == "simulated":
        res["summary"].append({"label": "Exact TE (nats)", "value": exact})
        res["checks"].append(check("TE y to x against the closed form", exact, fwd["te"], 0.05))
    return res


@method("infotheory", "di", "Directed information", "Massey's directed information rate of a linear filter, next to transfer entropy; shows what the contemporaneous term changes.",
        [num("gain", "Gain c of x on y (same step)", 0.8, 0.0, 2.0), num("noise", "Noise sd of y", 0.7, 0.1, 2.0), integer("memory", "Memory m", 3, 1, 6), integer("n", "Observations", 3000, 300, 6000),
         select("method", "Estimator", [("gaussian", "Gaussian"), ("ksg", "KSG nearest neighbour")]), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your x (the input)"), series("y", "Your y (the output)")],
        ["Joint stationarity and Markov memory m for both series: a longer true memory is under-counted. The estimator is the per-step rate of the finite-memory sum, which includes the same-step term x_i -> y_i that transfer entropy leaves out.",
         "The reverse DI is not zero when the series are instantaneously related; Massey's reverse term is the delayed one (transfer entropy of y to x).", COMMON[1]], ["massey1990", "schreiber2000"], "S17.4.04")
def di(p: dict) -> dict:
    a, b, src = _user_pair(p, 60)
    exact = None
    if a is None:
        r = np.random.default_rng(p["seed"])
        n = p["n"]
        a = r.standard_normal(n)
        b = np.zeros(n)
        for t in range(1, n):
            b[t] = 0.6 * b[t - 1] + p["gain"] * a[t] + p["noise"] * r.standard_normal()
        exact = float(0.5 * np.log(1 + p["gain"] ** 2 / p["noise"] ** 2))
    d = it.directed_information_rate(a, b, p["memory"], p["method"], seed=p["seed"])
    rows = [["DI rate x to y (includes same step)", d], ["Transfer entropy x to y (strictly past)", it.transfer_entropy(a, b, method=p["method"])],
            ["Delayed reverse term: TE y to x", it.transfer_entropy(b, a, method=p["method"])], ["DI rate y to x (undelayed: not a measure of reverse flow here)", it.directed_information_rate(b, a, p["memory"], p["method"], seed=p["seed"])]]
    res = {"summary": [{"label": "Directed information rate x to y (nats/step)", "value": d}, {"label": "Observations", "value": len(a)}], "tables": [table("Directed information and transfer entropy (nats per step)", ["Quantity", "Estimate"], rows)],
           "charts": [], "checks": [], "source": src}
    if exact is not None:
        res["summary"].append({"label": "Exact rate for this filter (nats)", "value": exact})
        res["checks"].append(check("DI rate against 0.5 log(1 + c^2/sigma^2)", exact, d, 0.06))
    return res


@method("infotheory", "feature_selection", "Feature selection (mRMR, CMIM), time-ordered", "Greedy selection among generated features using only the rows known at the training end; shows that rewriting the future leaves the selection unchanged.",
        [select("algorithm", "Algorithm", [("mrmr", "mRMR (binned MI)"), ("mrmr_ksg", "mRMR (KSG MI)"), ("cmim", "CMIM (binned)")]), integer("n_select", "Features to select", 3, 1, 8), integer("n", "Rows", 1200, 300, 3000),
         integer("train_end", "Training ends at row", 800, 100, 3000), integer("horizon", "Label horizon (rows purged)", 1, 1, 20), integer("seed", "Seed", 0, 0, 10 ** 6)],
        ["Planted structure: y = x0^2 + x1 + noise; x2 is a near-copy of x0; x3..x7 are noise. Greedy pairwise-redundancy selection can miss purely synergistic features (XOR).",
         "Only rows before the training end (less the label horizon) are read; the check rewrites every later row with adversarial values and requires the identical selection.", "Selection is a statistical screen, not a causal statement, and must be repeated inside each fold of any later validation."], ["peng2005", "fleuret2004", "ksg2004"], "S17.4.05")
def feature_selection(p: dict) -> dict:
    r = np.random.default_rng(p["seed"])
    n = p["n"]
    X = r.standard_normal((n, 8))
    X[:, 2] = X[:, 0] + 0.1 * r.standard_normal(n)
    y = X[:, 0] ** 2 + X[:, 1] + 0.3 * r.standard_normal(n)
    if p["train_end"] > n or p["train_end"] - p["horizon"] + 1 < 50:
        raise ValueError("the training end must lie inside the sample and leave at least 50 usable rows")
    names = [f"x{j}" for j in range(8)]
    algo, kw = ("cmim", {}) if p["algorithm"] == "cmim" else ("mrmr", {"method": "ksg"} if p["algorithm"] == "mrmr_ksg" else {})
    sel = it.time_ordered_selection(X, y, p["train_end"], p["n_select"], p["horizon"], algo, names=names, seed=p["seed"], **kw) if algo == "mrmr" else it.time_ordered_selection(X, y, p["train_end"], p["n_select"], p["horizon"], algo, names=names)
    X2, y2 = X.copy(), y.copy()
    X2[p["train_end"]:] = r.standard_normal(X2[p["train_end"]:].shape) * 50
    y2[p["train_end"]:] = X2[p["train_end"]:, 7] * 10 + 1e6
    sel2 = it.time_ordered_selection(X2, y2, p["train_end"], p["n_select"], p["horizon"], algo, names=names, seed=p["seed"], **kw) if algo == "mrmr" else it.time_ordered_selection(X2, y2, p["train_end"], p["n_select"], p["horizon"], algo, names=names)
    same = sel["selected"] == sel2["selected"]
    return {"summary": [{"label": "Selected, in order", "value": ", ".join(sel["names"])}, {"label": "Rows used", "value": sel["rows_used"]}, {"label": "Purge gap (rows)", "value": sel["purge_gap"]},
                        {"label": "Selection unchanged when the future is rewritten", "value": "yes" if same else "NO: a leak"}],
            "tables": [table("Selection steps", ["Step", "Feature", "Score"], [[i + 1, sel["names"][i], sel["scores"][i]] for i in range(len(sel["selected"]))]),
                       table("Relevance I(feature; y) on the training rows", ["Feature", "Relevance (nats)"], [[names[j], v] for j, v in enumerate(sel["relevance"])])],
            "charts": [], "checks": [{"name": "Future rewritten, selection identical", "expected": 1.0, "got": 1.0 if same else 0.0, "tolerance": 0.0, "ok": same}], "source": "simulated"}


@method("infotheory", "dependence", "Nonlinear dependence (distance correlation, HSIC)", "Distance correlation and HSIC with permutation tests beside Pearson correlation, for linear, nonlinear and independent relationships.",
        [select("system", "Generated data", [("quadratic", "y = x^2 + noise"), ("cosine", "y = cos(3x) + noise"), ("circle", "Points on a noisy circle"), ("linear", "y = 0.5 x + noise"), ("independent", "Independent")]),
         integer("n", "Observations", 300, 50, 1000), integer("n_perm", "Permutations", 99, 19, 299), select("test", "Null", [("circular", "Circular shift (time series)"), ("permute", "i.i.d. permutation (exchangeable data)")]),
         integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your x", max_len=1000), series("y", "Your y", max_len=1000)],
        ["Both statistics are zero in the population if and only if the variables are independent (HSIC: for a characteristic kernel such as the Gaussian); their power in finite samples depends on the alternative.",
         "HSIC uses a Gaussian kernel with the median-heuristic bandwidth; the heuristic is a convention, not an optimum. The i.i.d. permutation null is valid only for exchangeable observations."], ["szekely2007", "szekely2014", "gretton2005", "song2012"], "S17.4.06")
def dependence(p: dict) -> dict:
    x, y, src = _user_pair(p, 20)
    label = "your data"
    if x is None:
        r = np.random.default_rng(p["seed"])
        n = p["n"]
        x = r.standard_normal(n)
        s = p["system"]
        if s == "quadratic":
            y, label = x ** 2 + 0.2 * r.standard_normal(n), "y = x^2 + noise"
        elif s == "cosine":
            y, label = np.cos(3 * x) + 0.2 * r.standard_normal(n), "y = cos(3x) + noise"
        elif s == "circle":
            th = r.uniform(0, 2 * np.pi, n); x, y, label = np.cos(th) + 0.05 * r.standard_normal(n), np.sin(th) + 0.05 * r.standard_normal(n), "noisy circle"
        elif s == "linear":
            y, label = 0.5 * x + r.standard_normal(n), "y = 0.5 x + noise"
        else:
            y, label = r.standard_normal(n), "independent"
    d = it.dependence_test(x, y, "dcor", p["test"], p["n_perm"], p["seed"])
    h = it.dependence_test(x, y, "hsic", p["test"], p["n_perm"], p["seed"])
    rows = [["Pearson correlation", d["pearson_correlation"], None], ["Distance correlation (bias-corrected)", d["value"], d["p_value"]], ["Distance correlation (raw)", it.distance_correlation(x, y), None], ["HSIC (unbiased, Gaussian kernel)", h["value"], h["p_value"]],
            ["KSG mutual information (nats)", it.mutual_information_ksg(x, y), None]]
    return {"summary": [{"label": "Data", "value": label}, {"label": "Pearson correlation", "value": d["pearson_correlation"]}, {"label": "Distance correlation p-value", "value": d["p_value"]}, {"label": "HSIC p-value", "value": h["p_value"]}],
            "tables": [table("Dependence measures", ["Measure", "Value", "Permutation p-value"], rows)], "charts": [scatter("The sample", x, y, "x", "y")], "checks": [], "source": src}
