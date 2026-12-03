"""Runnable demonstrations of stochastic calculus tools integrated with Black-Scholes pricing (MASTER_SPEC 17.1 and 17.7). All data are generated: results are ``simulated``."""

from __future__ import annotations

import numpy as np

from . import calculus as ca
from .registry import area, check, integer, line, method, num, select, table, zscore

area("calculus", "Stochastic calculus and multilevel Monte Carlo", "17.1", "Girsanov, Feynman-Kac and Malliavin calculus applied to Black-Scholes pricing and Greeks, and multilevel Monte Carlo.")
BS = [num("S0", "Spot S0", 100.0, 1.0, 1000.0), num("K", "Strike K", 100.0, 1.0, 2000.0), num("r", "Interest rate r", 0.03, -0.02, 0.2), num("sigma", "Volatility sigma", 0.2, 0.05, 1.0), num("T", "Maturity T (years)", 1.0, 0.1, 5.0)]
MODEL = "Black-Scholes model (constant volatility and rate, no dividends, lognormal prices): a modelling assumption that real markets violate; these are mathematical identities and numerical checks, not a statement about market prices."


@method("calculus", "girsanov", "Girsanov: change of measure", "Price a call by simulating physical-measure paths with drift mu and weighting by the Girsanov density, verify E[Z] = 1, and cut the variance of a deep out-of-the-money call by a drift change.",
        BS + [num("mu", "Physical drift mu", 0.12, -0.2, 0.5), num("mu_sim", "Simulating drift for importance sampling (equal to mu = none)", 0.12, -0.5, 1.0), integer("n", "Paths", 200000, 1000, 1000000), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [MODEL, "Z_T = exp(-theta W_T - theta^2 T/2) with theta = (mu - r)/sigma is a density because Novikov's condition holds for constant theta; Q is the unique measure under which discounted prices are martingales in this model.",
         "Importance sampling by a drift change leaves the expectation unchanged and changes only the variance: a drift that centres the simulated paths near the strike helps deep out-of-the-money options and can hurt others."], ["girsanov_ks"], "S17.1.01")
def girsanov(p):
    exact = ca.bs_call(p["S0"], p["K"], p["r"], p["sigma"], p["T"])
    base = ca.girsanov_price(p["S0"], p["K"], p["r"], p["mu"], p["sigma"], p["T"], p["n"], None, p["seed"])
    alt = ca.girsanov_price(p["S0"], p["K"], p["r"], p["mu"], p["sigma"], p["T"], p["n"], p["mu_sim"], p["seed"])
    rng = np.random.default_rng(p["seed"])
    W = np.sqrt(p["T"]) * rng.standard_normal(p["n"])
    naive = float(np.exp(-p["r"] * p["T"]) * np.maximum(p["S0"] * np.exp((p["mu"] - 0.5 * p["sigma"] ** 2) * p["T"] + p["sigma"] * W) - p["K"], 0).mean())
    rare = ca.girsanov_rare_call(p["S0"], max(1.7 * p["S0"], p["K"]), p["r"], p["sigma"], p["T"], p["n"], p["seed"])
    rows = [["Black-Scholes closed form", exact, None], ["Physical paths, no density (wrong)", naive, None], ["Physical paths x Girsanov density", base["price"], base["se"]], [f"Simulated with drift {p['mu_sim']:g}, density-weighted", alt["price"], alt["se"]]]
    return {"summary": [{"label": "theta = (mu - r)/sigma", "value": base["theta"]}, {"label": "Mean of the density (should be 1)", "value": base["weight_mean"]}, {"label": "Effective sample size of the weights", "value": base["ess"]},
                        {"label": "Variance reduction for a deep OTM call (strike 1.7 S0), plain / importance", "value": rare["variance_ratio"]}],
            "tables": [table("Call price (the same number four ways)", ["Method", "Estimate", "Standard error"], rows),
                       table(f"Deep out-of-the-money call, strike {max(1.7 * p['S0'], p['K']):.0f}", ["Estimator", "Estimate", "Standard error"], [["Exact", rare["exact"], None], ["Plain risk-neutral MC", rare["plain"], rare["plain_se"]], [f"Girsanov drift shift ({rare['drift_shift']:.2f})", rare["importance"], rare["importance_se"]]])],
            "charts": [], "checks": [check("Girsanov-weighted physical paths against Black-Scholes (in standard errors)", 0.0, zscore(base["price"] - exact, base["se"], exact), 4.0), check("Mean density equals one (in standard errors)", 0.0, zscore(base["weight_mean"] - 1, base["weight_se"]), 4.0),
                                     check("Drift-shifted estimate against Black-Scholes (in standard errors)", 0.0, zscore(alt["price"] - exact, alt["se"], exact), 4.5)], "source": "simulated"}


@method("calculus", "feynman_kac", "Feynman-Kac: PDE against Monte Carlo", "The Black-Scholes call and an Ornstein-Uhlenbeck functional by Crank-Nicolson finite differences, Monte Carlo and closed form, with the convergence of the PDE in the grid.",
        BS + [num("kappa", "OU mean reversion kappa", 1.5, 0.1, 5.0), num("theta", "OU long-run level", 0.2, -1.0, 1.0), num("vol", "OU volatility", 0.4, 0.05, 1.5), num("lam", "Discount weight lambda on the OU path", 0.8, 0.0, 3.0), integer("n", "Monte Carlo paths", 100000, 1000, 500000), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [MODEL, "Feynman-Kac: u(t,x) = E[exp(-int c(X) ds) g(X_T) | X_t = x] solves a linear parabolic PDE; the Crank-Nicolson scheme is second order for smooth data and the call's kink limits the observed order. Boundaries use linear extrapolation on a grid wide enough that the error there is negligible.",
         "OU functional: E exp(-lambda int_0^T X ds) is Gaussian-exponential, so a closed form exists to check both numerical methods."], ["kac1949"], "S17.1.02")
def feynman_kac(p):
    exact = ca.bs_call(p["S0"], p["K"], p["r"], p["sigma"], p["T"])
    grids = [(100, 50), (200, 100), (400, 200), (800, 400)]
    pde = [ca.fk_black_scholes(p["S0"], p["K"], p["r"], p["sigma"], p["T"], nx, nt) for nx, nt in grids]
    errs = [abs(v - exact) for v in pde]
    ou_exact = ca.ou_exp_integral_exact(0.5, p["kappa"], p["theta"], p["vol"], p["lam"], p["T"])
    ou_pde = ca.fk_ou(0.5, p["kappa"], p["theta"], p["vol"], p["lam"], p["T"])
    ou_mc, ou_se = ca.mc_ou_exp_integral(0.5, p["kappa"], p["theta"], p["vol"], p["lam"], p["T"], p["n"], 100, p["seed"])
    return {"summary": [{"label": "Black-Scholes call, closed form", "value": exact}, {"label": "PDE, finest grid (800 x 400)", "value": pde[-1]}, {"label": "OU functional, closed form (x0 = 0.5)", "value": ou_exact}, {"label": "OU functional, PDE", "value": ou_pde}, {"label": "OU functional, Monte Carlo", "value": ou_mc}],
            "tables": [table("Call price by PDE grid", ["Space x time points", "PDE price", "Absolute error"], [[f"{nx} x {nt}", v, e] for (nx, nt), v, e in zip(grids, pde, errs)]),
                       table("OU functional E exp(-lambda int X ds), x0 = 0.5", ["Method", "Value", "Standard error"], [["Closed form", ou_exact, None], ["PDE (Crank-Nicolson)", ou_pde, None], ["Monte Carlo", ou_mc, ou_se]])],
            "charts": [line("PDE error against grid refinement", range(len(grids)), {"|PDE - closed form|": errs}, "refinement (grid doubled each step)", "error")],
            "checks": [check("PDE call price (finest grid) against Black-Scholes", exact, pde[-1], 2e-3 * max(1.0, exact / 10)), check("OU PDE against closed form", ou_exact, ou_pde, 1e-3 * ou_exact), check("OU Monte Carlo against closed form (in standard errors)", 0.0, zscore(ou_mc - ou_exact, ou_se, ou_exact), 4.0)], "source": "simulated"}


@method("calculus", "malliavin", "Malliavin-weight Greeks", "Delta and gamma of a call and of a digital by pathwise, Malliavin-weight (likelihood-ratio) and bump-and-revalue estimators against the analytic Greeks, with their standard errors.",
        BS + [integer("n", "Paths", 200000, 1000, 1000000), num("bump", "Relative bump for finite differences", 0.01, 0.0001, 0.2), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [MODEL, "Weights come from the integration-by-parts formula of Malliavin calculus (Fournie et al. 1999) and need no derivative of the payoff: they stay unbiased for discontinuous payoffs where the pathwise estimator returns zero, at the price of a larger variance for smooth payoffs. For Black-Scholes European payoffs the delta weight W_T/(S0 sigma T) coincides with the likelihood-ratio score.",
         "The bump estimator uses common random numbers; its bias is O(bump^2) for smooth payoffs and its variance grows as the bump shrinks for a digital."], ["fournie1999"], "S17.1.03")
def malliavin(p):
    g = ca.greeks_estimators(p["S0"], p["K"], p["r"], p["sigma"], p["T"], p["n"], p["seed"], p["bump"])
    ex = g["exact"]
    rows = []
    for name in ("call_delta", "digital_delta", "call_gamma", "digital_gamma"):
        for est, (m, se) in g[name].items():
            rows.append([name.replace("_", " "), est, m, se, ex.get(name)])
    checks = [check(f"{n.replace('_', ' ')} ({e}) against the analytic value, in standard errors", 0.0, zscore(g[n][e][0] - ex[n], g[n][e][1], ex[n]), 4.5) for n, e in (("call_delta", "malliavin"), ("call_delta", "pathwise"), ("digital_delta", "malliavin"), ("call_gamma", "malliavin"))]
    return {"summary": [{"label": "Analytic call delta", "value": ex["call_delta"]}, {"label": "Analytic call gamma", "value": ex["call_gamma"]}, {"label": "Analytic digital delta", "value": ex["digital_delta"]},
                        {"label": "Std. error, call delta: pathwise / Malliavin", "value": f"{g['call_delta']['pathwise'][1]:.2g} / {g['call_delta']['malliavin'][1]:.2g}"}, {"label": "Pathwise digital delta (biased: derivative of an indicator is 0)", "value": g["digital_delta"]["pathwise"][0]}],
            "tables": [table("Estimators", ["Greek", "Estimator", "Estimate", "Standard error", "Analytic"], rows)], "charts": [], "checks": checks, "source": "simulated"}


@method("calculus", "mlmc", "Multilevel Monte Carlo (Giles)", "Adaptive MLMC with Euler discretisation for a European or Asian call: level variances and sample counts, the telescoping sum, and the cost against standard Monte Carlo for the same accuracy.",
        BS + [select("payoff", "Payoff", [("european", "European call"), ("asian", "Asian (arithmetic average) call")]), num("eps", "Target accuracy eps (RMSE, in price units)", 0.02, 0.005, 2.0), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [MODEL, "Euler scheme with 2^l steps at level l; the fine and coarse paths of one sample share Brownian increments, so Var(P_l - P_{l-1}) falls like the step size for a Lipschitz payoff (strong order 1/2) and the number of samples at fine levels is small. Levels are added until the weak-error estimate is below eps/sqrt(2) (eps^2 is split equally between variance and squared bias).",
         "The Euler bias of the finest level is estimated through the level means, not removed; the estimate's own standard error shown is the sampling part only. The standard-MC cost is N = 2 Var(P_L)/eps^2 paths of 2^L steps."], ["giles2008"], "S17.7.05")
def mlmc(p):
    res = ca.mlmc(p["S0"], p["r"], p["sigma"], p["T"], p["K"], p["eps"], p["payoff"], p["seed"])
    ls = res["levels"]
    out = {"summary": [{"label": "MLMC estimate", "value": res["estimate"]}, {"label": "Sampling standard error", "value": res["se"]}, {"label": "Finest level L", "value": res["L"]}, {"label": "Cost, MLMC (Euler steps)", "value": res["cost_steps"]},
                       {"label": "Cost, standard MC at the same accuracy", "value": res["standard_mc_cost_steps"]}, {"label": "Speed-up", "value": res["speedup"]}, {"label": "Slope of log2 Var(P_l - P_{l-1}) in l", "value": res["var_decay_slope"]}],
           "tables": [table("Levels", ["Level l", "Steps 2^l", "Mean of P_l - P_{l-1}", "Variance", "Samples N_l", "Cost (steps)"], [[l, 2 ** l, m, v, n, c] for l, m, v, n, c in zip(ls, res["level_means"], res["level_variances"], res["samples"], res["cost_by_level"])]),
                      table("Telescoping sum", ["Quantity", "Value"], [["E[P_0] + sum_l E[P_l - P_{l-1}]", res["estimate"]]])],
           "charts": [line("Level variances: P_l - P_{l-1} against levels", ls[1:], {"log2 variance": list(np.log2(res["level_variances"][1:]))}, "level", "log2 Var"), line("Samples per level", ls, {"log2 N_l": list(np.log2(res["samples"]))}, "level", "log2 N")], "checks": [], "source": "simulated"}
    if p["payoff"] == "european":
        exact = ca.bs_call(p["S0"], p["K"], p["r"], p["sigma"], p["T"])
        out["summary"].insert(1, {"label": "Black-Scholes closed form (continuous-time price)", "value": exact})
        out["checks"].append(check("MLMC estimate against Black-Scholes (error includes the Euler bias, target eps)", exact, res["estimate"], 2 * p["eps"] + 3 * res["se"]))
    return out
