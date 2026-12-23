"""Demonstrations of survival analysis (17.8), causal sensitivity and orthogonal scores (17.9) and stochastic programming (17.7). Generated data are ``simulated``; typed series are ``user_file``."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from . import survival as sv
from .registry import area, check, integer, line, method, num, scatter, select, series, table

area("survival", "Survival and competing risks", "17.8", "Kaplan-Meier, Cox proportional hazards, competing risks and financial event-time models.")
area("causal", "Causal sensitivity and identification", "17.9", "Confounder-adjusted estimation, orthogonal scores, sensitivity to unobserved confounding (E-value, robustness value) and identification strategies.")
area("optimisation", "Stochastic programming and chance constraints", "17.7", "Scenario stochastic programming (newsvendor, CVaR portfolio) and Gaussian chance constraints.")
CENSOR = "Censoring is assumed independent of the event time given the covariates; delisting, merger or data-vendor cut-offs in real financial data frequently violate this."
SYN = "Generated data: the true hazards or effects are known, which is what lets the estimates be checked; they say nothing about any real firm or market."


@method("survival", "hazard", "Hazard models: Kaplan-Meier and Cox", "Kaplan-Meier curves and a Cox proportional-hazards fit on generated Weibull event times with covariates, or on your own durations, event flags and one covariate.",
        [num("beta1", "True log hazard ratio of covariate 1 (e.g. leverage)", 0.5, -2.0, 2.0), num("beta2", "True log hazard ratio of covariate 2 (e.g. volatility)", -0.3, -2.0, 2.0), integer("n", "Observations", 1000, 50, 5000), num("shape", "Weibull shape (1 = constant hazard)", 1.5, 0.5, 4.0),
         num("censor", "Censoring horizon", 2.0, 0.3, 10.0), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your durations", max_len=5000), series("y", "Your event flags (1 = event, 0 = censored)", max_len=5000), series("z", "Your covariate (optional)", max_len=5000)],
        [SYN, "Cox: the hazard ratio between covariate values is constant in time and log-linear in the covariates; Breslow handling of ties; standard errors from the observed information.", CENSOR], ["kaplan1958", "cox1972"], "S17.8.05")
def hazard(p):
    if p["x"]:
        t, e = np.array(p["x"]), np.array(p["y"])
        if len(t) != len(e) or len(t) < 10 or (p["z"] and len(p["z"]) != len(t)):
            raise ValueError("durations and event flags need the same length (at least 10), and the covariate too if supplied")
        X, truth, src = (np.array(p["z"])[:, None] if p["z"] else None), None, "user_file"
    else:
        t, e, X = sv.simulate_cox(p["n"], [p["beta1"], p["beta2"]], p["shape"], 1.0, p["censor"], p["seed"])
        truth, src = np.array([p["beta1"], p["beta2"]]), "simulated"
    km = sv.kaplan_meier(t, e)
    out = {"summary": [{"label": "Observations", "value": len(t)}, {"label": "Events", "value": int(e.sum())}, {"label": "Median survival (Kaplan-Meier)", "value": float(km["times"][np.argmax(km["survival"] <= 0.5)]) if (km["survival"] <= 0.5).any() else None}],
           "tables": [], "charts": [line("Kaplan-Meier survival with 95% interval", km["times"], {"survival": km["survival"], "lower": km["lower"], "upper": km["upper"]}, "time", "S(t)")], "checks": [], "source": src}
    if X is not None:
        f = sv.cox_ph(t, e, X)
        names = [f"covariate {i + 1}" for i in range(X.shape[1])]
        out["tables"].append(table("Cox proportional hazards", ["Covariate", "Coefficient", "Std. error", "Hazard ratio", "p-value"] + (["True coefficient"] if truth is not None else []),
                                   [[names[i], float(f["beta"][i]), float(f["se"][i]), float(f["hazard_ratio"][i]), float(f["p_value"][i])] + ([float(truth[i])] if truth is not None else []) for i in range(len(names))]))
        out["summary"].append({"label": "Likelihood-ratio test p-value (all coefficients zero)", "value": f["lr_p"]})
        if f["warnings"]:
            out["warnings"] = list(f["warnings"])
        if truth is not None:
            out["checks"].append(check("Largest standardised coefficient error (in standard errors)", 0.0, float(np.max(np.abs(f["beta"] - truth) / f["se"])), 3.5))
    return out


@method("survival", "competing", "Competing risks: cumulative incidence", "Aalen-Johansen cumulative incidence of two competing causes against the closed form for constant cause-specific hazards, and the bias of treating the other cause as censoring.",
        [num("lam1", "Hazard of cause 1 (e.g. default)", 0.6, 0.05, 3.0), num("lam2", "Hazard of cause 2 (e.g. acquisition)", 0.3, 0.05, 3.0), num("censor", "Censoring rate", 0.2, 0.0, 2.0), integer("n", "Observations", 5000, 100, 20000), integer("seed", "Seed", 0, 0, 10 ** 6),
         series("x", "Your durations", max_len=5000), series("y", "Your cause codes (0 = censored, 1, 2, ...)", max_len=5000)],
        [SYN, "Cumulative incidence needs the cause-specific hazards of *all* causes; one minus the Kaplan-Meier curve of one cause, with the other cause treated as censoring, overstates its incidence. The estimator makes no assumption about dependence between the latent cause times beyond what the observed data identify; their joint law is not identified.", CENSOR],
        ["aalen1978", "kaplan1958"], "S17.8.06")
def competing(p):
    if p["x"]:
        t, c = np.array(p["x"]), np.array(p["y"], float)
        if len(t) != len(c) or len(t) < 10:
            raise ValueError("durations and cause codes need the same length (at least 10)")
        if np.any(c < 0) or np.any(c != np.round(c)):
            raise ValueError("cause codes must be whole numbers: 0 for censored, 1, 2, ... for the causes (fractional or negative codes are not truncated)")
        c = c.astype(int)
        src, l1, l2 = "user_file", None, None
    else:
        t, c = sv.simulate_competing(p["n"], p["lam1"], p["lam2"], p["censor"], p["seed"])
        src, l1, l2 = "simulated", p["lam1"], p["lam2"]
    ci = sv.cumulative_incidence(t, c)
    causes = sorted(ci["cif"])
    series_ = {f"cause {k}": ci["cif"][k] for k in causes}
    out = {"summary": [{"label": "Observations", "value": len(t)}] + [{"label": f"Events of cause {k}", "value": int((c == k).sum())} for k in causes], "tables": [], "checks": [], "source": src,
           "charts": [line("Cumulative incidence by cause", ci["times"], series_, "time", "incidence")]}
    tgrid = float(np.quantile(t[c > 0], 0.6))
    rows = []
    for k in causes:
        i = np.searchsorted(ci["times"], tgrid, side="right") - 1
        if (i < 0).any():
            raise ValueError("the evaluation grid starts before the first event time of the cumulative incidence")
        km = sv.kaplan_meier(t, (c == k).astype(int))
        naive = 1 - sv.survival_at(km, tgrid)
        row = [f"cause {k}", float(ci["cif"][k][i]), float(naive)]
        if l1 is not None:
            lam, tot = (l1, l1 + l2) if k == 1 else (l2, l1 + l2)
            ex = lam / tot * (1 - np.exp(-tot * tgrid))
            row.append(float(ex))
            out["checks"].append(check(f"Cause {k} incidence at t = {tgrid:.2f} against the closed form", ex, float(ci["cif"][k][i]), 0.02 + 3 / np.sqrt(len(t))))
        rows.append(row)
    out["tables"].append(table(f"Incidence at t = {tgrid:.2f}", ["Cause", "Aalen-Johansen", "1 - Kaplan-Meier (other cause censored: biased)"] + (["Closed form"] if l1 is not None else []), rows))
    return out


@method("survival", "events", "Financial event survival (synthetic firms)", "Cause-specific Cox models and incidence curves for generated firms with two exits (default, takeover) driven by leverage and volatility.",
        [num("b_lev_default", "Log hazard ratio of leverage for default", 0.7, -1.0, 2.0), num("b_vol_default", "Log hazard ratio of volatility for default", 0.4, -1.0, 2.0), num("b_lev_takeover", "Log hazard ratio of leverage for takeover", -0.3, -1.0, 2.0), integer("n", "Firms", 3000, 200, 10000),
         num("horizon", "Observation window (years)", 5.0, 1.0, 20.0), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN + " Real default or delisting studies need point-in-time covariates (known at the start of each interval, with delisting returns) and survivorship-free universes; none of that is modelled here.",
         "Each cause is modelled by a Cox regression treating the other as censoring: the coefficients are cause-specific hazard ratios, which are not effects on the cumulative incidence (use the incidence curves for that).", CENSOR],
        ["cox1972", "aalen1978"], "S17.8.07")
def events(p):
    r = np.random.default_rng(p["seed"])
    n = p["n"]
    lev, vol = r.standard_normal(n), r.standard_normal(n)
    h1 = 0.08 * np.exp(p["b_lev_default"] * lev + p["b_vol_default"] * vol)
    h2 = 0.05 * np.exp(p["b_lev_takeover"] * lev)
    t1, t2 = r.exponential(1 / h1), r.exponential(1 / h2)
    cens = np.minimum(p["horizon"], r.exponential(10.0, n))
    t = np.minimum.reduce([t1, t2, cens])
    cause = np.where(t == cens, 0, np.where(t1 < t2, 1, 2))
    X = np.column_stack([lev, vol])
    f1 = sv.cox_ph(t, (cause == 1).astype(int), X)
    f2 = sv.cox_ph(t, (cause == 2).astype(int), X)
    ci = sv.cumulative_incidence(t, cause)
    truth1, truth2 = np.array([p["b_lev_default"], p["b_vol_default"]]), np.array([p["b_lev_takeover"], 0.0])
    return {"summary": [{"label": "Firms", "value": n}, {"label": "Defaults", "value": int((cause == 1).sum())}, {"label": "Takeovers", "value": int((cause == 2).sum())}, {"label": "Censored at the window end", "value": int((cause == 0).sum())}],
            "tables": [table("Cause-specific Cox models", ["Cause", "Covariate", "Coefficient", "Std. error", "True"], [["default", "leverage", float(f1["beta"][0]), float(f1["se"][0]), float(truth1[0])], ["default", "volatility", float(f1["beta"][1]), float(f1["se"][1]), float(truth1[1])],
                                                                                                            ["takeover", "leverage", float(f2["beta"][0]), float(f2["se"][0]), float(truth2[0])], ["takeover", "volatility", float(f2["beta"][1]), float(f2["se"][1]), float(truth2[1])]])],
            "charts": [line("Cumulative incidence of each exit", ci["times"], {"default": ci["cif"][1], "takeover": ci["cif"][2]}, "years", "incidence")],
            "checks": [check("Default model: largest standardised error (in standard errors)", 0.0, float(np.max(np.abs(f1["beta"] - truth1) / f1["se"])), 3.5), check("Takeover model: largest standardised error (in standard errors)", 0.0, float(np.max(np.abs(f2["beta"] - truth2) / f2["se"])), 3.5)], "source": "simulated"}


@method("causal", "sensitivity", "Sensitivity to unobserved confounding", "E-value for a risk ratio and the Cinelli-Hazlett robustness value for a regression coefficient, and an exact omitted-variable-bias demonstration on generated data with a hidden confounder.",
        [num("rr", "Observed risk ratio (or approximate RR from an odds or hazard ratio)", 2.0, 0.05, 20.0), num("rr_ci", "Confidence limit closest to 1 (0 = none)", 1.4, 0.0, 20.0), num("t_stat", "t-statistic of the treatment coefficient", 5.0, -50.0, 50.0), integer("df", "Residual degrees of freedom", 500, 5, 100000),
         num("true_effect", "True effect in the generated example", 1.0, -3.0, 3.0), num("conf_d", "Confounder strength on the treatment", 0.6, 0.0, 2.0), num("conf_y", "Confounder strength on the outcome", 0.8, 0.0, 2.0), integer("n", "Observations in the example", 3000, 200, 20000), integer("seed", "Seed", 0, 0, 10 ** 6)],
        ["Sensitivity analyses do not identify an effect: they say how strong an unmeasured confounder would have to be (E-value: risk-ratio association with both treatment and outcome; robustness value: partial R^2 with both) to explain the estimate away. A large value is not evidence that there is no confounding.",
         "The generated example has a hidden confounder Z that is then revealed: the short and long regressions differ by exactly the omitted-variable-bias formula (an in-sample identity), and a confounder with partial R^2 equal to the robustness value would remove the whole estimate."], ["vanderweele2017", "cinelli2020"], "S17.9.06")
def sensitivity(p):
    ev = sv.e_value(p["rr"], p["rr_ci"] or None)
    rv = sv.robustness_value(p["t_stat"], p["df"])
    rv_a = sv.robustness_value(p["t_stat"], p["df"], alpha=0.05)
    r = np.random.default_rng(p["seed"])
    n = p["n"]
    x, z = r.standard_normal(n), r.standard_normal(n)
    d = p["conf_d"] * z + 0.3 * x + r.standard_normal(n)
    y = p["true_effect"] * d + p["conf_y"] * z + 0.5 * x + r.standard_normal(n)
    short, long_ = sv.ols_t(y, d, x), sv.ols_t(y, d, np.column_stack([x, z]))

    def resid(v, cols):
        A = np.column_stack([np.ones(len(v))] + cols)
        return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    rd, rz = resid(d, [x]), resid(z, [x])
    r2d = float((rd @ rz) ** 2 / ((rd @ rd) * (rz @ rz)))
    ry, rz2 = resid(y, [d, x]), resid(z, [d, x])
    r2y = float((ry @ rz2) ** 2 / ((ry @ ry) * (rz2 @ rz2)))
    rv_s = sv.robustness_value(short["t"], short["df"])
    return {"summary": [{"label": "E-value for the point estimate", "value": ev["e_value"]}] + ([{"label": "E-value for the confidence limit", "value": ev["e_value_ci"]}] if "e_value_ci" in ev else []) +
                       [{"label": "Robustness value (estimate to zero)", "value": rv}, {"label": "Robustness value (not significant at 5%)", "value": rv_a},
                        {"label": "Example: short regression coefficient (confounder omitted)", "value": short["coef"]}, {"label": "Example: long regression coefficient (confounder included)", "value": long_["coef"]}, {"label": "Example: true effect", "value": p["true_effect"]},
                        {"label": "Example: robustness value of the short regression", "value": rv_s}],
            "tables": [table("Omitted-variable bias in the example", ["Quantity", "Value"], [["Partial R^2 of Z with the treatment (given X)", r2d], ["Partial R^2 of Z with the outcome (given treatment, X)", r2y], ["|short - long| (actual)", abs(short["coef"] - long_["coef"])],
                                                                                          ["Formula: se sqrt(df R2y R2d / (1 - R2d))", sv.ovb_bias(short["se"], short["df"], r2y, r2d)]])],
            "charts": [], "checks": [check("Omitted-variable-bias identity (exact)", abs(short["coef"] - long_["coef"]), sv.ovb_bias(short["se"], short["df"], r2y, r2d), 1e-9),
                                     check("A confounder with partial R^2 = RV on both sides removes the estimate", abs(short["coef"]), sv.ovb_bias(short["se"], short["df"], rv_s, rv_s), 1e-9)], "source": "simulated"}


@method("causal", "confounding", "Prediction versus causation: confounder-adjusted estimation", "A generated example in which the predictive coefficient differs from the causal effect: naive regression, regression adjusting for the observed confounder, double machine learning (existing estimator), and the case of a hidden confounder.",
        [num("effect", "True causal effect of D on Y", 1.0, -3.0, 3.0), num("conf", "Confounding strength (X drives both D and Y)", 1.0, 0.0, 3.0), integer("n", "Observations", 1500, 300, 4000), select("hidden", "Confounder X observed?", [("observed", "Yes"), ("hidden", "No: it is omitted")]), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN + " The causal effect is known only because the data were generated with it.", "A prediction model can use a confounded association perfectly well and still say nothing about what happens if D is changed. Adjustment removes only *measured* confounding: with the confounder hidden, every estimator here is biased and only a sensitivity analysis (see 'Sensitivity') or a design (below) can help.",
         "Financial identification designs (not run here): event studies around dated, exogenous events; difference-in-differences with parallel pre-trends; instrumental variables with a credible exclusion restriction; regression discontinuity at rules with sharp cut-offs. The platform already has `causal/estimators.py` for DML, DiD and 2SLS; each needs its own identifying assumption checked."],
        ["vanderweele2017", "cinelli2020"], "S17.9.05")
def confounding(p):
    from threadpoolctl import threadpool_limits

    from ..causal.estimators import dml_plr, naive_ols
    from ..utils.threads import blas_serial
    r = np.random.default_rng(p["seed"])
    n = p["n"]
    X = r.standard_normal((n, 3))
    d = p["conf"] * (X[:, 0] + 0.5 * X[:, 1] ** 2) + r.standard_normal(n)
    y = p["effect"] * d + p["conf"] * (1.5 * X[:, 0] + X[:, 1] ** 2) + 0.5 * X[:, 2] + r.standard_normal(n)
    Xo = X[:, 2:3] if p["hidden"] == "hidden" else X                                 # hidden: only an irrelevant covariate is observed
    naive = naive_ols(y, d)
    lin = naive_ols(y, d, Xo)
    with blas_serial(), threadpool_limits(limits=1, user_api="openmp"):          # tiny boosted trees: threading only adds contention (BLAS through the process-wide governor, OpenMP separately)
        dml = dml_plr(y, d, Xo, learner="gbm", folds=3, seed=p["seed"])
    rows = [["Naive regression of Y on D (predictive association)", naive["theta"], naive["se"]], ["Linear regression adjusting for the observed covariates", lin["theta"], lin["se"]], ["Double machine learning (cross-fitted gradient boosting)", dml["theta"], dml["se"]], ["True causal effect", p["effect"], None]]
    ids = [["Event study", "An exogenous, dated event; no anticipation; a valid counterfactual return model", "not implemented here"], ["Difference-in-differences", "Parallel trends absent the treatment; no spillovers", "`causal/estimators.py: did_2x2`"],
           ["Instrumental variables", "Relevance, exogeneity and the exclusion restriction of the instrument", "`causal/estimators.py: iv_2sls`"], ["Regression discontinuity", "Continuity of potential outcomes at the cut-off; no manipulation of the running variable", "not implemented"]]
    out = {"summary": [{"label": "True effect", "value": p["effect"]}, {"label": "Naive coefficient", "value": naive["theta"]}, {"label": "Linear adjustment", "value": lin["theta"]}, {"label": "DML", "value": dml["theta"]}],
           "tables": [table("Estimates of the effect of D on Y", ["Method", "Estimate", "Std. error"], rows), table("Identification strategies for financial questions", ["Design", "Needs", "In the platform"], ids)], "charts": [], "checks": [], "source": "simulated"}
    if p["hidden"] == "observed":
        if p["conf"] > 0:
            out["checks"].append(check("DML estimate against the true effect (in standard errors)", 0.0, abs(dml["theta"] - p["effect"]) / dml["se"], 4.0))
        out["notes"] = ["The confounders are observed: DML adjusts flexibly for the nonlinear confounding that the linear adjustment only partly removes."]
    else:
        out["notes"] = ["The confounders are hidden (only an irrelevant covariate is observed): every estimate stays biased however flexible the learner is. Adjustment cannot remove confounding that was not measured."]
    return out


@method("causal", "orthogonal", "Orthogonal scores and cross-fitting", "Why double machine learning uses a Neyman-orthogonal score: error of the estimate of a treatment effect when the nuisance functions are perturbed, for an orthogonal score and a non-orthogonal regression-adjustment moment.",
        [num("effect", "True effect theta", 1.0, -3.0, 3.0), num("delta_max", "Largest nuisance perturbation delta", 0.5, 0.05, 2.0), integer("n", "Observations (large: the study is of bias, not noise)", 200000, 20000, 500000), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "Partially linear model Y = theta D + g(X) + e, D = m(X) + v. Orthogonal (partialling-out) score: (Y - l(X) - theta (D - m(X)))(D - m(X)) with l = E[Y|X]. Perturbing both nuisance functions by delta h(X) changes theta_hat by O(delta^2) for this score and by O(delta) for the moment D (Y - theta D - g(X)) that adjusts for g only.",
         "Cross-fitting (fit nuisance functions on other folds) removes the own-observation overfitting bias that a flexible learner would otherwise put into the residuals; it is implemented in `causal/estimators.py` (`cross_fit_residuals`) and is not re-implemented here."], ["chernozhukov2018"], "S17.9.02")
def orthogonal(p):
    r = np.random.default_rng(p["seed"])
    n = p["n"]
    x = r.standard_normal(n)
    m, g = np.sin(x), np.cos(x) + 0.5 * x
    d = m + r.standard_normal(n)
    y = p["effect"] * d + g + r.standard_normal(n)
    ell = p["effect"] * m + g
    deltas = np.linspace(0, p["delta_max"], 6)[1:]
    h1, h2 = np.tanh(x) + 0.3, np.cos(2 * x)

    def errors(dl):
        ry, rd = y - (ell + dl * h1), d - (m + dl * h2)
        return float((rd @ ry) / (rd @ rd)), float((d @ (y - (g + dl * h1))) / (d @ d))

    o0, n0 = errors(0.0)                                                                  # the sampling error at delta = 0 is removed: the study is of the bias caused by the nuisance error
    orth = [errors(dl)[0] - o0 for dl in deltas]
    naive = [errors(dl)[1] - n0 for dl in deltas]
    slope = lambda e: float(np.polyfit(np.log(deltas), np.log(np.abs(e)), 1)[0])  # noqa: E731
    return {"summary": [{"label": "Log-log slope of |error| against delta, orthogonal score (theory: 2)", "value": slope(orth)}, {"label": "Log-log slope, non-orthogonal moment (theory: 1)", "value": slope(naive)},
                        {"label": "Error at the largest delta: orthogonal / non-orthogonal", "value": f"{orth[-1]:.4f} / {naive[-1]:.4f}"}],
            "tables": [table("Error of the effect estimate under nuisance perturbation", ["delta", "Orthogonal score", "Non-orthogonal moment"], [[float(a), o, b] for a, o, b in zip(deltas, orth, naive)])],
            "charts": [line("Estimation error against the size of the nuisance error", deltas, {"orthogonal score": np.abs(orth), "non-orthogonal moment": np.abs(naive)}, "delta", "|error|")],
            "checks": [check("Orthogonal score: log-log slope", 2.0, slope(orth), 0.4), check("Non-orthogonal moment: log-log slope", 1.0, slope(naive), 0.3)], "source": "simulated"}


@method("optimisation", "newsvendor", "Stochastic programming: newsvendor", "A two-stage newsvendor over demand scenarios by linear programming, against the critical-fractile solution.",
        [num("cost", "Unit cost c", 4.0, 0.1, 100.0), num("price", "Selling price p", 10.0, 0.2, 200.0), num("salvage", "Salvage value s", 1.0, 0.0, 50.0), integer("n", "Scenarios", 200, 10, 2000), num("mean", "Mean demand", 100.0, 10.0, 1000.0), num("cv", "Coefficient of variation of demand", 0.4, 0.05, 1.0),
         integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "Scenario (sample-average) programme: the order is optimal for the sampled scenarios; the true-distribution optimum differs by sampling error (shown against the lognormal critical quantile).", "Requires price > cost > salvage >= 0."], ["rockafellar2000"], "S17.7.01")
def newsvendor(p):
    if not p["price"] > p["cost"] > p["salvage"]:
        raise ValueError("need price > cost > salvage")
    r = np.random.default_rng(p["seed"])
    s2 = np.log(1 + p["cv"] ** 2)
    d = np.sort(np.exp(np.log(p["mean"]) - s2 / 2 + np.sqrt(s2) * r.standard_normal(p["n"])))
    pi = np.full(len(d), 1 / len(d))
    lp = sv.newsvendor_lp(d, pi, p["cost"], p["price"], p["salvage"])
    cf = sv.critical_fractile(d, pi, p["cost"], p["price"], p["salvage"])
    ratio = (p["price"] - p["cost"]) / (p["price"] - p["salvage"])
    true_q = float(np.exp(np.log(p["mean"]) - s2 / 2 + np.sqrt(s2) * norm.ppf(ratio)))
    xs = np.linspace(0.3 * p["mean"], 2 * p["mean"], 120)
    prof = [float(-p["cost"] * x + np.sum(pi * (p["price"] * np.minimum(x, d) + p["salvage"] * np.maximum(x - d, 0)))) for x in xs]
    return {"summary": [{"label": "Critical ratio (p - c)/(p - s)", "value": ratio}, {"label": "LP optimal order", "value": lp["order"]}, {"label": "Critical-fractile order", "value": cf}, {"label": "True-distribution optimum (lognormal quantile)", "value": true_q},
                        {"label": "Expected profit (scenarios)", "value": lp["expected_profit"]}], "tables": [],
            "charts": [line("Expected profit against the order quantity (scenario average)", xs, {"expected profit": prof}, "order", "profit")], "checks": [check("LP order against the critical fractile", cf, lp["order"], 1e-6)], "source": "simulated"}


@method("optimisation", "cvar", "Stochastic programming: CVaR portfolio", "Minimum-CVaR portfolio over return scenarios by linear programming (Rockafellar-Uryasev), against the empirical tail mean of the optimal portfolio and an equal-weight portfolio.",
        [num("alpha", "CVaR level", 0.95, 0.8, 0.99), num("floor", "Required mean return per period (0 = none)", 0.0, 0.0, 0.01), integer("assets", "Assets", 4, 2, 8), integer("n", "Scenarios", 600, 100, 3000), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN + " Scenarios are fat-tailed (Student t, 4 d.f.) draws, not historical returns.", "The LP is exact for the scenarios; CVaR estimated from few tail scenarios is noisy and the optimum overfits them (in-sample optimisation).", "Long-only, fully invested; the mean-return floor may be infeasible."], ["rockafellar2000"], "S17.7.01")
def cvar(p):
    r = np.random.default_rng(p["seed"])
    n_a = p["assets"]
    vol = np.linspace(0.015, 0.006, n_a)
    R = r.standard_t(4, (p["n"], n_a)) / np.sqrt(2) * vol + np.linspace(0.0003, 0.0009, n_a)
    res = sv.cvar_portfolio_lp(R, p["alpha"], p["floor"] or None)
    eq = sv.empirical_cvar(-R @ np.full(n_a, 1 / n_a), p["alpha"])
    return {"summary": [{"label": "Minimum CVaR (LP)", "value": res["cvar"]}, {"label": "VaR at the optimum (the LP's zeta)", "value": res["var"]}, {"label": "Equal-weight CVaR", "value": eq}, {"label": "Mean return of the optimum", "value": res["mean_return"]}],
            "tables": [table("Optimal weights", ["Asset", "Weight", "Volatility used"], [[f"asset {i + 1}", float(res["weights"][i]), float(vol[i])] for i in range(n_a)])], "charts": [],
            "checks": [check("LP objective against the empirical tail mean of the optimal portfolio", res["cvar_check"], res["cvar"], 1e-8)], "source": "simulated"}


@method("optimisation", "chance", "Chance constraints (Gaussian)", "A portfolio maximising expected return subject to P(loss > L) <= eps under Gaussian returns, against the closed form for one risky asset and a Monte Carlo check of the constraint.",
        [num("mu", "Mean return of the risky asset", 0.0005, -0.01, 0.01), num("sigma", "Volatility of the risky asset", 0.02, 0.002, 0.2), num("limit", "Loss limit L", 0.03, 0.002, 0.5), num("eps", "Allowed probability of exceeding L", 0.05, 0.001, 0.4), integer("seed", "Seed", 0, 0, 10 ** 6)],
        ["Degenerate cases are stated, not solved numerically: a mean return <= 0 means risk cannot raise the expected return, so the optimum is all cash (w = 0; at mu = exactly 0 every feasible weight ties and cash is reported); a tiny positive mean is solved on a rescaled objective. Single risky asset plus cash at zero return: the constraint -w mu + z_{1-eps} w sigma <= L gives w* = L/(z sigma - mu), capped at 1; with mu <= 0 expected return cannot be improved by risk, so w* = 0. The constraint holds exactly for Gaussian returns; real returns have fatter tails, so the true probability of exceeding L is larger (shown against Student-t draws).", SYN],
        ["rockafellar2000"], "S17.7.02")
def chance(p):
    z = norm.ppf(1 - p["eps"])
    # maximising mu w: a non-positive mean return leaves nothing to gain from risk (w = 0); otherwise the constraint -w mu + z w sigma <= L caps w at L/(z sigma - mu) (no cap if z sigma <= mu), and w <= 1
    exact = 0.0 if p["mu"] <= 0 else (p["limit"] / (z * p["sigma"] - p["mu"]) if z * p["sigma"] > p["mu"] else 1.0)
    res = sv.gaussian_chance_portfolio([p["mu"]], [[p["sigma"] ** 2]], p["limit"], p["eps"])
    w = float(res["weights"][0])
    r = np.random.default_rng(p["seed"])
    n = 400000
    g = -w * (p["mu"] + p["sigma"] * r.standard_normal(n))
    tdf = 4
    tt = -w * (p["mu"] + p["sigma"] * r.standard_t(tdf, n) / np.sqrt(tdf / (tdf - 2)))
    return {"summary": [{"label": "Optimal risky weight (solver)", "value": w}, {"label": "Closed form min(1, L/(z sigma - mu))", "value": min(1.0, exact)}, {"label": "P(loss > L), Gaussian (Monte Carlo)", "value": float(np.mean(g > p["limit"]))},
                        {"label": "P(loss > L), Student t (4 d.f.) with the same mean and variance", "value": float(np.mean(tt > p["limit"]))}, {"label": "Expected return", "value": res["expected_return"]}], "tables": [], "charts": [],
            "checks": [check("Weight against the closed form", min(1.0, exact), w, 1e-4)], "source": "simulated", "notes": ([res["degenerate"]] if res.get("degenerate") else [])}
