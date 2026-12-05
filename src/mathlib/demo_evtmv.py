"""Demonstrations of multivariate extremes, tail dependence and conditional extremes (MASTER_SPEC 17.8). Generated data are ``simulated``; typed pairs are ``user_file``."""

from __future__ import annotations

import numpy as np

from . import evtmv as ev
from .registry import area, check, integer, line, method, num, scatter, select, series, table

area("extremes", "Multivariate extremes and tail dependence", "17.8", "Tail-dependence coefficients, chi and chi-bar, the Pickands dependence function and Heffernan-Tawn conditional extremes, checked against models with known tail behaviour.")
SYN = "Generated from a copula with known tail behaviour so that the estimate can be compared with the truth."
FINITE = "Tail estimators use only the most extreme few percent of the sample and are noisy and biased at finite k: read the estimate against k, not at a single k. Real return pairs are neither stationary nor exactly in any parametric family."


def _pair(p, n_min=300):
    x, y = p.get("x") or [], p.get("y") or []
    if x or y:
        if len(x) != len(y) or len(x) < n_min:
            raise ValueError(f"x and y need the same length, at least {n_min}")
        u = ev.to_uniform(np.column_stack([x, y]))
        return u, "user_file", np.array(x), np.array(y)
    return None, "simulated", None, None


def _sample(p):
    fam = p["family"]
    if fam == "gumbel":
        return ev.gumbel_copula_sample(p["theta"], p["n"], p["seed"]), ev.gumbel_tail_dependence(p["theta"])
    if fam == "student":
        from ..probability.dynamic_copula import student_tail_dependence
        return ev.t_copula_sample(p["rho"], p["nu"], p["n"], p["seed"]), float(student_tail_dependence(p["rho"], p["nu"]))
    if fam == "gaussian":
        return ev.gaussian_copula_sample(p["rho"], p["n"], p["seed"]), 0.0
    return np.random.default_rng(p["seed"]).uniform(size=(p["n"], 2)), 0.0


FAMILY = select("family", "Generated copula", [("gumbel", "Gumbel-Hougaard (asymptotically dependent)"), ("student", "Student t (tail dependent)"), ("gaussian", "Gaussian (asymptotically independent)"), ("independent", "Independent")])
COPULA_PARAMS = [num("theta", "Gumbel theta (>= 1)", 2.0, 1.0, 6.0), num("rho", "Correlation (t and Gaussian)", 0.6, -0.9, 0.95), num("nu", "t degrees of freedom", 4.0, 1.5, 30.0), integer("n", "Observations", 20000, 1000, 100000), integer("seed", "Seed", 0, 0, 10 ** 6)]


@method("extremes", "tail_dependence", "Tail dependence: lambda, chi and chi-bar", "Rank-based tail-dependence estimates against the number of tail observations k, with chi(q) and chi-bar(q) at several levels, for a copula with known tail behaviour or for your own pair of series (upper or lower tail).",
        [FAMILY] + COPULA_PARAMS + [select("tail", "Tail", [("upper", "Upper (joint large values)"), ("lower", "Lower (joint large losses when x, y are returns)")]), series("x", "Your series x", max_len=20000), series("y", "Your series y", max_len=20000)],
        [SYN, FINITE, "lambda = lim P(V > u | U > u) as u -> 1: nonzero only for asymptotically dependent pairs; chi-bar < 1 signals asymptotic independence (the Gaussian copula has chi-bar = rho although its joint exceedances are positively dependent at any finite level), so a small lambda-hat can hide strong sub-asymptotic dependence.",
         "Pairs are treated as exchangeable observations: serial dependence and clustering of extremes widen the real uncertainty."], ["coles1999", "ledford1996"], "S17.8.03")
def tail_dependence(p):
    u, src, x, y = _pair(p)
    truth = None
    if u is None:
        u, truth = _sample(p)
        if p["tail"] == "lower" and p["family"] == "gumbel":
            truth = 0.0                                                                                    # the Gumbel copula has no lower tail dependence
    upper = p["tail"] == "upper"
    n = len(u)
    ks = np.unique(np.geomspace(max(20, n // 1000), max(40, n // 8), 12).astype(int))
    lam = ev.tail_dependence_curve(u[:, 0], u[:, 1], ks, upper)
    qs = [0.9, 0.95, 0.975, 0.99]
    rows = []
    for q in qs:
        try:
            c = ev.chi_chibar(u[:, 0], u[:, 1], q, upper)
            rows.append([q, c["chi"], c["chibar"], c["joint_exceedances"]])
        except ValueError:
            rows.append([q, None, None, 0])
    out = {"summary": [{"label": "lambda-hat at the smallest k", "value": float(lam[0])}, {"label": "lambda-hat at the median k", "value": float(lam[len(lam) // 2])}, {"label": "Smallest k used", "value": int(ks[0])},
                       {"label": "Pearson correlation (for contrast)", "value": float(np.corrcoef(*(ev.to_uniform(np.column_stack([u[:, 0], u[:, 1]])).T))[0, 1])}],
           "tables": [table("chi and chi-bar", ["Level q", "chi(q)", "chi-bar(q)", "Joint exceedances"], rows)],
           "charts": [line("Tail-dependence estimate against k (the number of tail observations)", ks, {"lambda-hat(k)": lam, **({"truth": [truth] * len(ks)} if truth is not None else {})}, "k", "lambda")], "checks": [], "source": src}
    if truth is not None:
        out["summary"].insert(0, {"label": "True lambda", "value": truth})
        if p["family"] in ("gumbel", "student"):
            out["checks"].append(check("lambda-hat at k = n/50-ish against the truth (finite-k bias allowed)", truth, float(lam[np.argmin(np.abs(ks - n / 40))]), 0.06 + 0.15 * truth))
        else:
            out["checks"].append(check("lambda-hat at a small k against 0 (asymptotic independence: the estimate falls with k)", 0.0, float(lam[0]), 0.2 if p["family"] == "gaussian" else 0.05))
    return out


@method("extremes", "pickands", "Multivariate EVT: the Pickands dependence function", "Nonparametric Capera-Fougeres-Genest (or rank-exponential) estimate of the Pickands dependence function of a bivariate extreme-value copula, with the extremal coefficient and the implied tail-dependence coefficient, against the Gumbel truth.",
        [select("method", "Estimator", [("cfg", "Capera-Fougeres-Genest"), ("pickands", "Exponential-rate (Pickands form)")]), num("theta", "Gumbel theta (>= 1)", 2.0, 1.0, 6.0), integer("n", "Observations", 20000, 500, 100000), integer("seed", "Seed", 0, 0, 10 ** 6),
         series("x", "Your series x", max_len=20000), series("y", "Your series y", max_len=20000)],
        [SYN, "A(t) is the dependence function of the exponent measure of a bivariate extreme-value copula: A = 1 is independence, max(t, 1-t) is complete dependence, and lambda_U = 2 (1 - A(1/2)). The estimator presumes the pair is in the domain of attraction of an extreme-value copula (asymptotic dependence or exact independence); it does not detect asymptotic independence of the Gaussian type, for which it estimates a different object.",
         FINITE], ["caperaa1997", "coles1999"], "S17.8.01")
def pickands(p):
    u, src, x, y = _pair(p, 500)
    truth_lam = None
    if u is None:
        u = ev.gumbel_copula_sample(p["theta"], p["n"], p["seed"])
        truth_lam = ev.gumbel_tail_dependence(p["theta"])
    t = np.linspace(0, 1, 51)
    est = ev.pickands_function(u[:, 0], u[:, 1], t, p["method"])
    series_ = {"estimate": est["A"], "independence A = 1": np.ones_like(t), "complete dependence max(t, 1-t)": np.maximum(t, 1 - t)}
    out = {"summary": [{"label": "Extremal coefficient 2 A(1/2) (1 = complete dependence, 2 = independence)", "value": est["extremal_coefficient"]}, {"label": "Implied lambda_U = 2 (1 - A(1/2))", "value": est["lambda_upper"]}],
           "tables": [], "charts": [line("Pickands dependence function", t, series_ if truth_lam is None else {**series_, "Gumbel truth": ev.pickands_gumbel(t, p["theta"])}, "t", "A(t)")], "checks": [], "source": src}
    if truth_lam is not None:
        out["summary"].insert(0, {"label": "True lambda_U", "value": truth_lam})
        out["checks"].append(check("Pickands function: largest error against the Gumbel truth", 0.0, float(np.max(np.abs(est["A"] - ev.pickands_gumbel(t, p["theta"])))), 0.03 + 5 / np.sqrt(p["n"])))
        out["checks"].append(check("lambda_U implied by A(1/2)", truth_lam, est["lambda_upper"], 0.04 + 5 / np.sqrt(p["n"])))
    return out


@method("extremes", "conditional", "Conditional extremes (Heffernan-Tawn)", "Fit Y = aX + X^b Z for Y given a large X in Laplace margins: the parameters separate asymptotic dependence (a near 1, b near 0) from independence (a near 0) and the Gaussian case (a = rho^2); conditional quantiles of Y given an extreme X.",
        [FAMILY] + COPULA_PARAMS + [num("threshold_q", "Threshold quantile of X (Laplace scale)", 0.9, 0.7, 0.98), num("x0", "Condition on X = x0 (Laplace scale) for the quantiles", 6.0, 3.0, 12.0), series("x", "Your series x", max_len=20000), series("y", "Your series y", max_len=20000)],
        [SYN, "Heffernan-Tawn working assumption: for X above a high threshold, (Y - aX)/X^b is independent of X with a common law, estimated here by a Gaussian working likelihood and kept non-parametric through the residuals. The limiting values for a Gaussian copula are a = rho^2, b = 1/2 and converge slowly (b is typically biased low at finite thresholds). Margins are the empirical Laplace transform, which is only reliable up to about the sample's own extremes.",
         FINITE], ["heffernan2004", "keef2013"], "S17.8.02")
def conditional(p):
    u, src, x, y = _pair(p, 1000)
    truth = None
    if u is None:
        u, _ = _sample(p)
        x, y = u[:, 0], u[:, 1]
        truth = {"gumbel": (1.0, 0.0), "student": (None, None), "gaussian": (p["rho"] ** 2 if p["rho"] > 0 else None, 0.5 if p["rho"] > 0 else None), "independent": (0.0, 0.0)}[p["family"]]
    fit = ev.fit_conditional_extremes(x, y, p["threshold_q"])
    draws = ev.simulate_conditional_extremes(fit, p["x0"], 5000, p["seed"])
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    out = {"summary": [{"label": "a", "value": fit["a"]}, {"label": "b", "value": fit["b"]}, {"label": "mu of the residuals", "value": fit["mu"]}, {"label": "sigma of the residuals", "value": fit["sigma"]}, {"label": "Exceedances used", "value": fit["n_exceedances"]}],
           "tables": [table(f"Quantiles of Y given X = {p['x0']:g} (Laplace scale)", ["Probability", "Quantile of Y"], [[q, float(np.quantile(draws, q))] for q in qs])],
           "charts": [scatter("Laplace-scale exceedances (X above the threshold)", fit["X"][fit["X"] > fit["threshold"]], fit["Y"][fit["X"] > fit["threshold"]], "X", "Y")], "checks": [], "source": src}
    if truth and truth[0] is not None:
        out["summary"] = [{"label": "Reference a (Gumbel 1, independent 0, Gaussian rho^2)", "value": truth[0]}, {"label": "Reference b (Gumbel 0, independent 0, Gaussian 1/2)", "value": truth[1]}] + out["summary"]
        out["checks"].append(check("a against its limiting value", truth[0], fit["a"], 0.12))
    return out
