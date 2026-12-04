"""Demonstrations of Bayesian computation (MASTER_SPEC 17.6): particle filters against the Kalman filter, a tempered SMC sampler, mean-field variational inference and posterior predictive checks."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from . import bayes as bs
from .registry import area, check, integer, line, method, num, scatter, select, series, table, zscore

area("bayes", "Bayesian computation", "17.6", "Particle filters and sequential Monte Carlo, variational inference and posterior predictive checks, each checked against an exact conjugate or Kalman answer.")
SYN = "Generated data from a model whose exact posterior is known: that is what allows the approximation to be checked; a good match here does not validate it on a model without a closed form."


def _regression(p, d):
    r = np.random.default_rng(p["seed"])
    X = r.standard_normal((p["n"], d))
    if d > 1:
        X[:, 1] = p["rho"] * X[:, 0] + np.sqrt(1 - p["rho"] ** 2) * X[:, 1]
    w = np.array([1.0, -0.5, 0.3, 0.8][:d])
    s2, t2 = 0.5, 4.0
    return X, X @ w + np.sqrt(s2) * r.standard_normal(p["n"]), s2, t2


@method("bayes", "particle_filter", "Particle filter against the Kalman filter", "The existing bootstrap or auxiliary particle filter (regime_smc.py) on a linear-Gaussian local model, against the exact Kalman filter: filtered means, variances and log likelihood.",
        [num("phi", "State persistence phi", 0.9, -0.99, 0.99), num("q", "State noise sd", 0.5, 0.05, 2.0), num("r", "Observation noise sd", 0.4, 0.05, 2.0), integer("T", "Time steps", 100, 20, 400), integer("N", "Particles", 2000, 50, 6000),
         select("method", "Filter", [("bootstrap", "Bootstrap (Gordon et al.)"), ("auxiliary", "Auxiliary (Pitt-Shephard)")]), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your observations (replaces the simulation)", max_len=400)],
        [SYN, "Outputs are filtered (row t uses y_1..y_t only). The log of the unbiased likelihood estimate is biased downward by about var/2; the error of the filtered mean falls like 1/sqrt(N). The state model for your own series is the same AR(1) with the parameters above (they are not estimated)."],
        ["gordon1993"], "S17.6.03")
def particle_filter(p):
    r = np.random.default_rng(p["seed"])
    src = "user_file" if p["x"] else "simulated"
    if p["x"]:
        y = np.array(p["x"])
        if len(y) < 20:
            raise ValueError("supply at least 20 observations")
    else:
        T = p["T"]
        x, y = np.zeros(T), np.zeros(T)
        for t in range(T):
            x[t] = (p["phi"] * x[t - 1] if t else 0.0) + p["q"] * r.standard_normal()
            y[t] = x[t] + p["r"] * r.standard_normal()
    P0 = p["q"] ** 2 / (1 - p["phi"] ** 2)
    res = bs.particle_filter_vs_kalman(y, [[p["phi"]]], [[1.0]], [[p["q"] ** 2]], [[p["r"] ** 2]], [0.0], [[P0]], p["N"], p["method"], p["seed"])
    t = np.arange(len(y))
    out = {"summary": [{"label": "RMSE of the filtered mean against the Kalman filter", "value": res["mean_rmse"]}, {"label": "Particle log likelihood", "value": res["pf_loglik"]}, {"label": "Kalman log likelihood", "value": res["kalman_loglik"]},
                       {"label": "Resampling steps", "value": res["resampled"]}, {"label": "Mean ESS / N", "value": float(res["ess"].mean() / p["N"])}],
           "tables": [], "charts": [line("Filtered state: particle filter and Kalman filter", t, {"particle filter": res["pf_mean"][:, 0], "Kalman": res["kalman_mean"][:, 0]}, "t", "state"), line("Effective sample size", t, {"ESS": res["ess"]}, "t", "ESS")], "source": src,
           "checks": [check("Log likelihood: particle against Kalman (the estimate is biased down by about var/2)", res["kalman_loglik"], res["pf_loglik"], 1.5 + 0.02 * len(y))]}
    out["checks"].append(check("Filtered mean RMSE against the Kalman filter", 0.0, res["mean_rmse"], 0.05 + 6 / np.sqrt(p["N"]) * float(np.sqrt(np.mean(res["kalman_var"])))))
    return out


@method("bayes", "smc", "Sequential Monte Carlo sampler (tempering)", "A tempered SMC sampler for a Bayesian regression: log evidence, posterior mean and variances against the closed forms, with the temperature schedule.",
        [integer("dim", "Number of regression weights", 3, 1, 4), integer("n", "Observations", 80, 20, 400), num("rho", "Correlation of the first two regressors", 0.8, 0.0, 0.95), integer("N", "Particles", 1500, 100, 3000),
         num("ess_frac", "Target ESS fraction per stage", 0.5, 0.2, 0.9), integer("n_mh", "Metropolis moves per stage", 5, 1, 10), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "Del Moral-Doucet-Jasra tempering: the evidence estimate is unbiased (its log is biased down by O(1/N)); the random-walk moves use a proposal scaled to the weighted covariance, so the sampler degrades in high dimension or for multimodal targets (not tested here)."],
        ["delmoral2006"], "S17.6.04")
def smc(p):
    d = p["dim"]
    X, y, s2, t2 = _regression(p, d)
    logp, _ = bs.blr_log_joint(X, y, s2, t2)
    lp = lambda z: -0.5 * (z ** 2).sum(1) / t2 - 0.5 * d * np.log(2 * np.pi * t2)  # noqa: E731
    ex = bs.blr_posterior(X, y, s2, t2)
    out = bs.smc_sampler(lp, lambda n, g: np.sqrt(t2) * g.standard_normal((n, d)), lambda z: logp(z) - lp(z), d, p["N"], p["ess_frac"], p["n_mh"], p["seed"])
    sd_ex = np.sqrt(np.diag(ex["cov"]))
    sd_sm = np.sqrt(np.diag(out["cov"]))
    return {"summary": [{"label": "Exact log evidence", "value": ex["log_evidence"]}, {"label": "SMC log evidence", "value": out["log_evidence"]}, {"label": "Stages", "value": out["n_stages"]}, {"label": "Reached lambda = 1", "value": str(out["reached_one"])}],
            "tables": [table("Posterior of the weights", ["Weight", "Exact mean", "SMC mean", "Exact sd", "SMC sd"], [[f"w{i + 1}", float(ex["mean"][i]), float(out["mean"][i]), float(sd_ex[i]), float(sd_sm[i])] for i in range(d)])],
            "charts": [line("Temperature schedule", range(len(out["temperatures"])), {"lambda": out["temperatures"]}, "stage", "lambda"), line("ESS of the incremental weights at each stage", range(1, len(out["ess"]) + 1), {"ESS": out["ess"]}, "stage", "ESS")],
            "checks": [check("Log evidence against the closed form", ex["log_evidence"], out["log_evidence"], 0.4 + 2 / np.sqrt(p["N"]) * out["n_stages"] ** 0.5), check("Posterior mean (largest error, in exact sds)", 0.0, float(np.max(np.abs(out["mean"] - ex["mean"]) / sd_ex)), 0.3 + 6 / np.sqrt(p["N"]))], "source": "simulated"}


@method("bayes", "vi", "Variational inference (mean-field Gaussian)", "ADVI-style mean-field Gaussian approximation of a Bayesian regression posterior against the exact posterior and the known mean-field optimum: the mean is right, the uncertainty is understated when weights are correlated.",
        [integer("dim", "Number of regression weights", 3, 2, 4), integer("n", "Observations", 80, 20, 400), num("rho", "Correlation of the first two regressors", 0.8, 0.0, 0.95), integer("n_iter", "Iterations", 1200, 200, 2500), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "Mean-field VI minimises KL(q || posterior) over diagonal Gaussians: for a Gaussian posterior with precision L the optimum is the exact mean with variances 1/L_ii, which are never larger than the true marginal variances (and are much smaller when the weights are correlated). ELBO = log evidence - KL(q || posterior).",
         "Stochastic optimisation: Adam with reparameterisation gradients and Polyak averaging; the convergence check compares with the exact optimum, which exists only for this conjugate model."], ["kucukelbir2017"], "S17.6.05")
def vi(p):
    d = p["dim"]
    X, y, s2, t2 = _regression(p, d)
    ex = bs.blr_posterior(X, y, s2, t2)
    logp, grad = bs.blr_log_joint(X, y, s2, t2)
    v = bs.advi_mean_field(logp, grad, d, p["n_iter"], seed=p["seed"])
    opt = bs.mean_field_optimum(ex["mean"], ex["precision"])
    true_sd = np.sqrt(np.diag(ex["cov"]))
    kl = bs.gaussian_kl_diag_vs_full(opt["mean"], opt["sd"], ex["mean"], ex["cov"])
    return {"summary": [{"label": "ELBO (estimated)", "value": v["elbo"]}, {"label": "Log evidence - KL at the mean-field optimum", "value": ex["log_evidence"] - kl}, {"label": "Log evidence", "value": ex["log_evidence"]}, {"label": "KL(q || posterior) at the optimum", "value": kl}],
            "tables": [table("Posterior of the weights", ["Weight", "Exact mean", "VI mean", "Exact sd", "Mean-field optimum sd", "VI sd"], [[f"w{i + 1}", float(ex["mean"][i]), float(v["mean"][i]), float(true_sd[i]), float(opt["sd"][i]), float(v["sd"][i])] for i in range(d)])],
            "charts": [line("ELBO along the optimisation (every 10 iterations)", np.arange(1, len(v["elbo_trace"]) + 1) * 10, {"ELBO": v["elbo_trace"]}, "iteration", "ELBO")],
            "checks": [check("VI mean against the exact posterior mean (largest error in exact sds)", 0.0, float(np.max(np.abs(v["mean"] - ex["mean"]) / true_sd)), 0.15), check("VI sd against the mean-field optimum (largest relative error)", 0.0, float(np.max(np.abs(v["sd"] / opt["sd"] - 1))), 0.1),
                       check("ELBO against log evidence - KL", ex["log_evidence"] - kl, v["elbo"], 0.25)], "source": "simulated"}


@method("bayes", "ppc", "Posterior predictive checks", "Posterior predictive p-values for an i.i.d. normal model fitted to generated or typed data: statistics the model should reproduce (mean, sd, maximum, skewness, kurtosis, serial correlation).",
        [select("data", "Generated data", [("normal", "Normal (the model is right)"), ("student", "Student t, 3 d.f. (heavy tails)"), ("ar1", "AR(1), phi = 0.7 (serial dependence)"), ("skew", "Lognormal (skewed)")]), integer("n", "Observations", 300, 30, 2000),
         integer("n_rep", "Replicated datasets", 1000, 100, 3000), integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your data (replaces the generated data)", max_len=2000)],
        ["Posterior predictive p-values (Gelman, Meng and Stern 1996) are P(T(y_rep) >= T(y) | y): values near 0 or 1 flag a feature the model fails to reproduce. They are conservative under a correct model (concentrated toward 0.5), so only extreme values mean anything, and several statistics are looked at at once (no multiplicity correction).",
         "Model: i.i.d. normal with the standard noninformative prior on (mu, sigma^2). A failed check says what the model misses, not what a better model is."], ["gelman1996"], "S17.6.06")
def ppc(p):
    r = np.random.default_rng(p["seed"])
    src = "user_file" if p["x"] else "simulated"
    if p["x"]:
        y = np.array(p["x"])
        if len(y) < 30:
            raise ValueError("supply at least 30 numbers")
    else:
        n = p["n"]
        if p["data"] == "normal":
            y = r.standard_normal(n)
        elif p["data"] == "student":
            y = r.standard_t(3, n)
        elif p["data"] == "skew":
            y = np.exp(0.7 * r.standard_normal(n))
        else:
            y = np.zeros(n)
            for t in range(1, n):
                y[t] = 0.7 * y[t - 1] + r.standard_normal()
    res = bs.posterior_predictive_check(y, bs.normal_posterior_predictive(y, n_rep=p["n_rep"], seed=p["seed"]))
    rows = [[k, v["observed"], v["replicated_mean"], v["replicated_sd"], v["ppp"], "flag (extreme)" if (v["ppp"] < 0.025 or v["ppp"] > 0.975) else "-"] for k, v in res.items()]
    first = next(iter(res))
    return {"summary": [{"label": "Statistics flagged (ppp < 0.025 or > 0.975)", "value": int(sum(1 for r_ in rows if r_[5] != "-"))}, {"label": "Observations", "value": len(y)}],
            "tables": [table("Posterior predictive p-values", ["Statistic", "Observed", "Replicated mean", "Replicated sd", "ppp", "Flag"], rows)],
            "charts": [line("Replicated maxima (sorted) against the observed maximum", np.arange(len(res["max"]["replicated"])), {"replicated max (sorted)": np.sort(res["max"]["replicated"]), "observed max": [res["max"]["observed"]] * len(res["max"]["replicated"])}, "replication", "max")], "checks": [], "source": src,
            "notes": ["Several statistics are checked at once: a single flag among seven is weak evidence."]}
