"""Demonstrations of differentiable optimisation, adjoint differentiation and Riemannian / SPD optimisation (MASTER_SPEC 17.7). All data are generated: results are ``simulated``."""

from __future__ import annotations

import numpy as np

from . import calculus as ca
from . import optdiff as od
from ..portfolio import cov_spd
from .registry import check, integer, line, method, num, select, table, zscore

SYN = "Generated data: the point is the mathematics (the gradient is checked against finite differences), not the portfolio."


@method("optimisation", "diffqp", "Differentiable optimisation: gradient through a QP", "Solve a mean-variance QP (long-only, fully invested) and differentiate the optimal weights with respect to the expected returns, the covariance and the risk aversion by the implicit function theorem, against finite differences.",
        [integer("assets", "Assets", 5, 2, 8), num("risk_aversion", "Risk aversion gamma", 5.0, 0.5, 50.0), select("loss", "Loss L(x*)", [("track", "Squared distance to equal weights"), ("variance", "Realised variance under a second covariance")]), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "Strictly convex QP solved exactly by active-set enumeration; the gradient is the derivative on the current active set (OptNet: Amos and Kolter 2017) and is one-sided when a constraint is active with a zero multiplier (reported as degenerate). It is a local derivative: it does not see an active-set change.",
         "Decision-focused learning would use exactly this gradient to train a return forecast on the loss of the resulting portfolio."], ["amos2017"], "S17.7.03")
def diffqp(p):
    r = np.random.default_rng(p["seed"])
    n = p["assets"]
    B = r.standard_normal((n, n))
    cov = B @ B.T / n + 0.1 * np.eye(n)
    cov2 = (lambda C: C @ C.T / n + 0.1 * np.eye(n))(r.standard_normal((n, n)))
    mu = r.standard_normal(n) * 0.5
    target = np.full(n, 1.0 / n)
    g_ = p["risk_aversion"]
    sol = od.portfolio_qp(mu, cov, g_)
    dLdx = 2 * (sol["x"] - target) if p["loss"] == "track" else 2 * cov2 @ sol["x"]
    L = lambda x: float(np.sum((x - target) ** 2)) if p["loss"] == "track" else float(x @ cov2 @ x)  # noqa: E731
    back = od.qp_backward(sol, dLdx)
    d_mu = -back["c"]
    d_cov = g_ * back["Q"]
    d_gamma = float(np.sum(back["Q"] * cov))
    eps = 1e-6
    fd_mu = np.array([(L(od.portfolio_qp(mu + eps * e, cov, g_)["x"]) - L(od.portfolio_qp(mu - eps * e, cov, g_)["x"])) / (2 * eps) for e in np.eye(n)])
    fd_gamma = (L(od.portfolio_qp(mu, cov, g_ + eps)["x"]) - L(od.portfolio_qp(mu, cov, g_ - eps)["x"])) / (2 * eps)
    E = np.zeros((n, n))
    E[0, 1] = E[1, 0] = 1.0
    fd_cov01 = (L(od.portfolio_qp(mu, cov + eps * E, g_)["x"]) - L(od.portfolio_qp(mu, cov - eps * E, g_)["x"])) / (2 * eps)
    an_cov01 = d_cov[0, 1] + d_cov[1, 0]
    rows = [[f"asset {i + 1}", float(sol["x"][i]), float(d_mu[i]), float(fd_mu[i])] for i in range(n)]
    return {"summary": [{"label": "Loss at the optimum", "value": L(sol["x"])}, {"label": "Active (zero-weight) assets", "value": len(sol["active"])}, {"label": "Degenerate optimum (zero multiplier on an active constraint)", "value": str(sol["degenerate"])},
                        {"label": "dL/d gamma: implicit / finite difference", "value": f"{d_gamma:.6g} / {fd_gamma:.6g}"}, {"label": "dL/d Sigma_12 (symmetric): implicit / finite difference", "value": f"{an_cov01:.6g} / {fd_cov01:.6g}"}],
            "tables": [table("Weights and the gradient of the loss with respect to the expected returns", ["Asset", "Optimal weight", "Implicit gradient", "Finite difference"], rows)], "charts": [],
            "checks": [check("dL/d mu: largest error against finite differences", 0.0, float(np.max(np.abs(d_mu - fd_mu))), 1e-5 * max(1.0, float(np.max(np.abs(fd_mu))))), check("dL/d gamma", fd_gamma, d_gamma, 1e-5 * max(1.0, abs(fd_gamma))),
                       check("dL/d Sigma_12", fd_cov01, an_cov01, 1e-5 * max(1.0, abs(fd_cov01)))], "source": "simulated"}


@method("optimisation", "adjoint", "Adjoint (reverse-mode) differentiation of a Monte Carlo price", "Delta, vega and rho of an Euler Monte Carlo price of a European or Asian call from ONE backward sweep, against central finite differences of the same simulation and the Black-Scholes Greeks.",
        [num("S0", "Spot S0", 100.0, 10.0, 500.0), num("K", "Strike K", 100.0, 10.0, 500.0), num("r", "Interest rate", 0.03, 0.0, 0.2), num("sigma", "Volatility", 0.2, 0.05, 1.0), num("T", "Maturity (years)", 1.0, 0.1, 5.0),
         select("payoff", "Payoff", [("european", "European call"), ("asian", "Asian (arithmetic average) call")]), integer("steps", "Time steps", 50, 5, 200), integer("n", "Paths", 100000, 1000, 300000), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "The adjoint gives the exact pathwise derivative of the *discretised* payoff for every input at the cost of about two to three pricings; bumping needs one extra pricing per input. It needs a payoff that is differentiable almost everywhere (a call: yes; a digital: the derivative is zero almost everywhere and the estimate would be wrong; use the Malliavin weights).",
         "The difference between the adjoint estimate and the Black-Scholes Greek contains the Monte Carlo error and the Euler discretisation bias (European only; the Asian call has no closed form here)."], ["giles2006"], "S17.7.04")
def adjoint(p):
    dW = np.sqrt(p["T"] / p["steps"]) * np.random.default_rng(p["seed"]).standard_normal((p["steps"], p["n"]))
    a = od.adjoint_greeks(p["S0"], p["r"], p["sigma"], p["T"], p["K"], p["steps"], dW, p["payoff"])
    f = od.fd_greeks(p["S0"], p["r"], p["sigma"], p["T"], p["K"], p["steps"], dW, p["payoff"])
    rows = []
    out_checks = []
    ex = ca.bs_greeks(p["S0"], p["K"], p["r"], p["sigma"], p["T"]) if p["payoff"] == "european" else None
    for k in ("delta", "vega", "rho"):
        m, se = float(a[k].mean()), float(a[k].std(ddof=1) / np.sqrt(len(a[k])))
        rows.append([k, m, se, float(f[k].mean()), None if ex is None or k == "rho" else ex[k]])
        out_checks.append(check(f"{k}: adjoint against finite differences of the same simulation (largest per-path difference)", 0.0, float(np.max(np.abs(a[k] - f[k]))), 1e-3 * max(1.0, float(np.max(np.abs(f[k]))))))
        if ex is not None and k != "rho":
            out_checks.append(check(f"{k}: adjoint against Black-Scholes (in standard errors, Euler bias allowed)", 0.0, zscore(m - ex[k], se, ex[k]), 4.0 + 0.02 * abs(ex[k]) / max(se, 1e-12)))
    return {"summary": [{"label": "Price (Monte Carlo)", "value": float(a["price"].mean())}] + [{"label": f"{k} (adjoint)", "value": float(a[k].mean())} for k in ("delta", "vega", "rho")],
            "tables": [table("Greeks", ["Greek", "Adjoint (mean over paths)", "Standard error", "Finite difference (same paths)", "Black-Scholes"], rows)], "charts": [], "checks": out_checks, "source": "simulated"}


@method("optimisation", "riemannian", "Riemannian optimisation (sphere and SPD manifold)", "Riemannian gradient descent on the sphere (the smallest eigenpair of a symmetric matrix) and on the SPD manifold with the affine-invariant metric (maximum-likelihood covariance), against eigh and the sample covariance.",
        [integer("dim", "Dimension", 6, 2, 12), integer("n_obs", "Observations for the covariance", 300, 30, 2000), num("scale", "Scale of the target covariance (start far away if large)", 10.0, 0.01, 1000.0), integer("n_iter", "Iterations", 400, 20, 3000), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "Sphere: x'Ax with the projected gradient and a normalising retraction (Absil, Mahony and Sepulchre 2008) converges to an eigenvector of the smallest eigenvalue from a generic start. SPD: the Gaussian negative log likelihood is geodesically convex under the affine-invariant metric (Pennec, Fillard and Ayache 2006), so the stationary point, the sample covariance, is the global minimum; steps use the exponential map with backtracking.",
         "The SPD geometry (exponential and logarithm maps) is the platform's existing src/portfolio/cov_spd.py."], ["absil2008", "pennec2006"], "S17.7.11")
def riemannian(p):
    r = np.random.default_rng(p["seed"])
    d = p["dim"]
    M = r.standard_normal((d, d))
    A = (M + M.T) / 2
    sph = od.sphere_min_rayleigh(A, p["n_iter"], p["seed"])
    w, V = np.linalg.eigh(A)
    L = r.standard_normal((d, d)) / np.sqrt(d) + np.eye(d)
    X = r.standard_normal((p["n_obs"], d)) @ L.T * np.sqrt(p["scale"])
    S = X.T @ X / p["n_obs"]
    spd = od.spd_gaussian_mle(S, p["n_iter"])
    return {"summary": [{"label": "Smallest eigenvalue (eigh)", "value": float(w[0])}, {"label": "Riemannian gradient descent on the sphere", "value": sph["value"]}, {"label": "Sphere iterations", "value": sph["iterations"]},
                        {"label": "SPD iterations", "value": spd["iterations"]}, {"label": "Largest |Sigma - sample covariance| relative to the largest entry", "value": float(np.max(np.abs(spd["sigma"] - S)) / np.max(np.abs(S)))}],
            "tables": [], "charts": [line("Rayleigh quotient along the sphere iteration", range(len(sph["trace"])), {"x'Ax": sph["trace"], "smallest eigenvalue": [float(w[0])] * len(sph["trace"])}, "iteration", "value"),
                                     line("Negative log likelihood along the SPD iteration", range(len(spd["trace"])), {"objective": spd["trace"]}, "iteration", "value")],
            "checks": [check("Sphere minimum against the smallest eigenvalue", float(w[0]), sph["value"], 1e-6 * max(1.0, abs(float(w[0])))), check("Overlap with the eigenvector (1 - |cos|)", 0.0, float(1 - abs(sph["x"] @ V[:, 0])), 1e-4),
                       check("SPD solution against the sample covariance (relative to the largest entry)", 0.0, float(np.max(np.abs(spd["sigma"] - S)) / np.max(np.abs(S))), 1e-3)], "source": "simulated"}


@method("optimisation", "spd", "SPD manifold: Frechet mean of covariance matrices", "The affine-invariant Frechet mean of several covariance matrices by Riemannian gradient descent, against the platform's cov_spd.frechet_mean, with the arithmetic mean for contrast and the congruence invariance of the distance.",
        [integer("dim", "Dimension", 4, 2, 8), integer("k", "Number of matrices", 5, 2, 12), num("spread", "Dispersion of the matrices (log scale)", 0.5, 0.05, 1.5), integer("seed", "Seed", 0, 0, 10 ** 6)],
        [SYN, "The Frechet mean minimises the weighted sum of squared affine-invariant distances; it is the geometric mean (it equals exp of the mean of the logs when the matrices commute) and, unlike the arithmetic mean, is invariant to a change of basis A -> B A B' and has determinant equal to the geometric mean of the determinants.",
         "The mean is found by a Riemannian Newton iteration (closed-form Hessian of the squared-distance objective, Armijo backtracking, started at the log-Euclidean mean): quadratic convergence, and the result reports a converged flag and the Karcher residual. The platform's existing cov_spd.frechet_mean uses unit steps without damping and does not converge (converged = False) on the more dispersed sets of this range; the page then says so and does not compare with it (the Karcher condition is the check)."], ["pennec2006", "absil2008"], "S17.7.12")
def spd(p):
    r = np.random.default_rng(p["seed"])
    d = p["dim"]
    base = r.standard_normal((d, d))
    base = base @ base.T / d + 0.5 * np.eye(d)
    mats = []
    for _ in range(p["k"]):
        S = r.standard_normal((d, d)) * p["spread"]
        mats.append(cov_spd.powm_spd(base, 0.5) @ cov_spd.expm_sym((S + S.T) / 2) @ cov_spd.powm_spd(base, 0.5))
    mine = od.spd_frechet_mean_rgd(mats)
    ref = cov_spd.frechet_mean(mats)
    arith = sum(mats) / len(mats)
    B = r.standard_normal((d, d)) + 2 * np.eye(d)
    inv_err = abs(cov_spd.airm_distance(B @ mats[0] @ B.T, B @ mats[1] @ B.T) - cov_spd.airm_distance(mats[0], mats[1]))
    logdet_gap = abs(np.linalg.slogdet(mine["mean"])[1] - np.mean([np.linalg.slogdet(M)[1] for M in mats]))
    checks = [check("Karcher condition at the Frechet mean: norm of the mean of log(X^-1/2 A X^-1/2) (zero at the mean)", 0.0, float(mine["karcher_residual"]), 1e-9)]
    if ref["converged"]:
        checks.append(check("Frechet mean against cov_spd.frechet_mean (largest entry difference)", 0.0, float(np.max(np.abs(mine["mean"] - ref["mean"]))), 1e-8 * max(1.0, float(np.max(np.abs(ref["mean"]))))))
    checks += [check("Congruence invariance of the distance", 0.0, float(inv_err), 1e-8 * max(1.0, cov_spd.airm_distance(mats[0], mats[1]))),
               check("det of the Frechet mean = geometric mean of the determinants (log scale)", 0.0, float(logdet_gap), 1e-6)]
    notes = [] if ref["converged"] else ["cov_spd.frechet_mean did not converge on this set (unit steps without damping, 200 iterations, gradient norm %.3g): it is not used as a reference here." % ref["gradient_norm"]]
    return {"summary": [{"label": "Iterations", "value": mine["iterations"]}, {"label": "Converged", "value": str(mine["converged"])}, {"label": "Karcher residual", "value": mine["karcher_residual"]}, {"label": "cov_spd.frechet_mean converged", "value": str(ref["converged"])}, {"label": "Sum of squared distances at the Frechet mean", "value": mine["objective"]},
                        {"label": "Sum of squared distances at the arithmetic mean", "value": float(sum(cov_spd.airm_distance(arith, M) ** 2 for M in mats) / len(mats))}, {"label": "log det of the Frechet mean minus mean of the log dets", "value": float(logdet_gap)}],
            "tables": [], "charts": [],
            "checks": checks, "notes": notes, "source": "simulated"}
