"""Differentiable optimisation, adjoint differentiation and Riemannian optimisation (MASTER_SPEC 17.7).

* **Differentiable QP** (Amos and Kolter 2017, OptNet): the strictly convex quadratic programme  min 1/2 x'Qx + c'x  s.t. Ax = b, Gx <= h  is solved *exactly* by enumerating active sets (small problems: at most 10
  inequality constraints) and the solution is differentiated by the implicit function theorem on the KKT conditions of the active set. ``qp_backward`` returns dL/dQ, dL/dc, dL/dA, dL/db, dL/dG, dL/dh for any scalar
  loss L(x*) given dL/dx*, from ONE linear solve with the KKT matrix; the tests compare every block with finite differences. The result is the gradient on the current active set: at a *degenerate* optimum (an
  active constraint with zero multiplier) the solution is only piecewise smooth and the gradient is one-sided: the solver reports ``degenerate`` instead of hiding it.
* **Adjoint differentiation** (Giles and Glasserman 2006): the reverse sweep through the Euler scheme of geometric Brownian motion gives the pathwise derivative of the *discretised* payoff with respect to *all* inputs
  (S0, sigma, r) from one backward pass; checked against central finite differences of the same simulation with common random numbers, the Black-Scholes Greeks, and (if installed) PyTorch autograd. A payoff with a
  discontinuity (digital) has a zero pathwise derivative almost everywhere and is NOT handled by this method (use the likelihood-ratio/Malliavin weights in ``calculus.py``).
* **Riemannian optimisation** (Absil, Mahony and Sepulchre 2008): gradient descent with a retraction, on the unit sphere (Rayleigh quotient: the smallest eigenpair) and on the manifold of symmetric positive definite matrices
  with the affine-invariant metric (maximum-likelihood covariance: the Gaussian log likelihood is geodesically convex there, and the Frechet mean of several SPD matrices). The SPD geometry is that of
  ``src/portfolio/cov_spd.py`` (reused for the exponential/logarithm maps and the reference Frechet mean).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..portfolio import cov_spd


# ------------------------------------------------------------------------------------------------------------------------------------------ differentiable QP
def solve_qp(Q, c, A=None, b=None, G=None, h=None, tol: float = 1e-9) -> dict:
    """Exact solution of min 1/2 x'Qx + c'x s.t. Ax = b, Gx <= h for positive definite Q by enumeration of active sets (at most 10 inequality constraints). Returns x, the multipliers and the active set."""
    Q = np.asarray(Q, float)
    c = np.asarray(c, float)
    n = len(c)
    A = np.zeros((0, n)) if A is None else np.atleast_2d(np.asarray(A, float))
    b = np.zeros(0) if b is None else np.atleast_1d(np.asarray(b, float))
    G = np.zeros((0, n)) if G is None else np.atleast_2d(np.asarray(G, float))
    h = np.zeros(0) if h is None else np.atleast_1d(np.asarray(h, float))
    if Q.shape != (n, n) or n > 30 or A.shape[1] != n or G.shape[1] != n or len(b) != len(A) or len(h) != len(G) or len(G) > 10:
        raise ValueError("Q must be n x n (n <= 30) and the constraint matrices consistent with it (at most 10 inequality constraints)")
    if np.linalg.eigvalsh((Q + Q.T) / 2).min() <= 1e-10:
        raise ValueError("Q must be positive definite (strictly convex programme)")
    Q = (Q + Q.T) / 2
    p, m = len(A), len(G)
    for size in range(m + 1):
        for act in combinations(range(m), size):
            Ga, ha = G[list(act)], h[list(act)]
            K = np.block([[Q, A.T, Ga.T], [A, np.zeros((p, p)), np.zeros((p, size))], [Ga, np.zeros((size, p)), np.zeros((size, size))]])
            rhs = np.concatenate([-c, b, ha])
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                continue
            x, lam, nu = sol[:n], sol[n:n + p], sol[n + p:]
            if np.all(G @ x <= h + tol) and np.all(nu >= -tol):
                full_nu = np.zeros(m)
                full_nu[list(act)] = nu
                degenerate = bool(np.any(np.abs(nu) <= 1e-7)) or bool(np.any(np.abs(G @ x - h)[[i for i in range(m) if i not in act]] <= 1e-9)) if m else False
                return {"x": x, "lambda": lam, "nu": full_nu, "active": list(act), "objective": float(0.5 * x @ Q @ x + c @ x), "degenerate": degenerate, "Q": Q, "c": c, "A": A, "b": b, "G": G, "h": h}
    raise ValueError("the quadratic programme is infeasible")


def qp_backward(sol: dict, dL_dx) -> dict:
    """Gradients of a scalar loss L(x*) with respect to the QP data by implicit differentiation of the KKT system of the active set (Amos and Kolter 2017): one solve K d = [dL/dx; 0; 0], then
    dL/dc = -d_x, dL/dQ = -(d_x x' + x d_x')/2, dL/db = d_lambda, dL/dA = -(d_lambda x' + lambda d_x'), dL/dh_a = d_nu, dL/dG_a = -(d_nu x' + nu d_x') (rows of the active constraints only), with d = K^-1 [dL/dx; 0; 0]: the signs follow from differentiating Qx + c + A'lambda + G'nu = 0, Ax = b, G_a x = h_a."""
    x, lam, nu = sol["x"], sol["lambda"], sol["nu"]
    Q, A, G = sol["Q"], sol["A"], sol["G"]
    act = [i for i in sol["active"] if nu[i] > 1e-9]                                             # strictly active constraints (positive multiplier)
    n, p, k = len(x), len(A), len(act)
    Ga = G[act]
    K = np.block([[Q, A.T, Ga.T], [A, np.zeros((p, p)), np.zeros((p, k))], [Ga, np.zeros((k, p)), np.zeros((k, k))]])
    d = np.linalg.solve(K, np.concatenate([np.asarray(dL_dx, float), np.zeros(p + k)]))        # K is symmetric: d = K^-1 [dL/dx; 0; 0]; differentiating the KKT conditions gives dL = -d' (perturbation of their right-hand side)
    dx, dlam, dnu = d[:n], d[n:n + p], d[n + p:]
    dG, dh = np.zeros_like(G), np.zeros(len(G))
    for j, i in enumerate(act):
        dG[i] = -(dnu[j] * x + nu[i] * dx)
        dh[i] = dnu[j]
    return {"c": -dx, "Q": -0.5 * (np.outer(dx, x) + np.outer(x, dx)), "b": dlam, "A": -(np.outer(dlam, x) + np.outer(lam, dx)) if p else np.zeros((0, n)), "G": dG, "h": dh}


def portfolio_qp(mu, cov, risk_aversion: float = 5.0, long_only: bool = True) -> dict:
    """max mu'x - (gamma/2) x' Sigma x subject to 1'x = 1 (and x >= 0): the mean-variance QP in the standard form Q = gamma Sigma, c = -mu, G = -I, h = 0."""
    mu, cov = np.asarray(mu, float), np.asarray(cov, float)
    n = len(mu)
    return solve_qp(risk_aversion * cov, -mu, np.ones((1, n)), np.array([1.0]), -np.eye(n) if long_only else None, np.zeros(n) if long_only else None)


# ------------------------------------------------------------------------------------------------------------------------------------------ adjoint differentiation
def euler_gbm_paths(S0: float, r: float, sigma: float, T: float, n_steps: int, dW: np.ndarray) -> np.ndarray:
    """Euler paths S_{n+1} = S_n (1 + r h + sigma dW_n) for given Brownian increments dW (n_steps x n_paths); returns (n_steps + 1, n_paths)."""
    h = T / n_steps
    S = np.empty((n_steps + 1, dW.shape[1]))
    S[0] = S0
    for n in range(n_steps):
        S[n + 1] = S[n] * (1 + r * h + sigma * dW[n])
    return S


def discounted_payoff(S: np.ndarray, r: float, T: float, K: float, payoff: str) -> np.ndarray:
    h = T / (len(S) - 1)
    if payoff == "european":
        raw = np.maximum(S[-1] - K, 0.0)
    elif payoff == "asian":
        avg = h * (S[:-1].sum(0) + S[1:].sum(0)) * 0.5 / T                                    # trapezoid average
        raw = np.maximum(avg - K, 0.0)
    else:
        raise ValueError("payoff must be european or asian")
    return np.exp(-r * T) * raw


def adjoint_greeks(S0: float, r: float, sigma: float, T: float, K: float, n_steps: int, dW: np.ndarray, payoff: str = "european") -> dict:
    """Pathwise adjoint (reverse-mode) derivatives of the discounted payoff of the Euler scheme with respect to S0, sigma and r from ONE backward sweep, for every path; returns the per-path derivatives and their means."""
    S = euler_gbm_paths(S0, r, sigma, T, n_steps, dW)
    h = T / n_steps
    disc = np.exp(-r * T)
    if payoff == "european":
        raw = np.maximum(S[-1] - K, 0.0)
        Sbar = np.zeros_like(S)
        Sbar[-1] = disc * (S[-1] > K)
    elif payoff == "asian":
        avg = h * (S[:-1].sum(0) + S[1:].sum(0)) * 0.5 / T
        raw = np.maximum(avg - K, 0.0)
        w = np.full(n_steps + 1, h / T)
        w[0] = w[-1] = h / (2 * T)
        Sbar = disc * (avg > K)[None, :] * w[:, None]                                          # direct dependence of the payoff on every S_n
    else:
        raise ValueError("payoff must be european or asian")
    sig_bar = np.zeros(dW.shape[1])
    r_bar = -T * disc * raw                                                                    # d/dr of the discount factor
    for n in range(n_steps - 1, -1, -1):
        a = 1 + r * h + sigma * dW[n]
        sig_bar += Sbar[n + 1] * S[n] * dW[n]
        r_bar += Sbar[n + 1] * S[n] * h
        Sbar[n] += Sbar[n + 1] * a
    return {"price": disc * raw, "delta": Sbar[0], "vega": sig_bar, "rho": r_bar}


def fd_greeks(S0: float, r: float, sigma: float, T: float, K: float, n_steps: int, dW: np.ndarray, payoff: str = "european", bump: float = 1e-6) -> dict:
    """Central finite differences of the same Euler simulation with common random numbers (the reference for the adjoint)."""
    def price(s0, rr, sg):
        return discounted_payoff(euler_gbm_paths(s0, rr, sg, T, n_steps, dW), rr, T, K, payoff)
    return {"delta": (price(S0 * (1 + bump), r, sigma) - price(S0 * (1 - bump), r, sigma)) / (2 * S0 * bump), "vega": (price(S0, r, sigma + bump) - price(S0, r, sigma - bump)) / (2 * bump),
            "rho": (price(S0, r + bump, sigma) - price(S0, r - bump, sigma)) / (2 * bump)}


# ------------------------------------------------------------------------------------------------------------------------------------------ Riemannian optimisation
def sphere_min_rayleigh(A, n_iter: int = 500, seed: int = 0, tol: float = 1e-10) -> dict:
    """Riemannian gradient descent with Armijo backtracking on the unit sphere for f(x) = x'Ax (symmetric A): the Riemannian gradient is the projection (I - xx') 2Ax of the Euclidean gradient and the retraction
    normalises. Converges to an eigenvector of the smallest eigenvalue (the minimum of the Rayleigh quotient) from a generic start; returns the trace of the objective and the Riemannian gradient norm."""
    A = np.asarray(A, float)
    A = (A + A.T) / 2
    n = len(A)
    x = np.random.default_rng(seed).standard_normal(n)
    x /= np.linalg.norm(x)
    f = lambda v: float(v @ A @ v)  # noqa: E731
    trace, gnorm = [], []
    t0 = 1.0 / max(np.linalg.norm(A, 2), 1e-12)
    for _ in range(n_iter):
        g = 2 * (A @ x)
        g -= (x @ g) * x                                                                         # Riemannian gradient
        gn = float(np.linalg.norm(g))
        trace.append(f(x))
        gnorm.append(gn)
        if gn < tol:
            break
        t = t0 * 4
        while True:
            y = x - t * g
            y /= np.linalg.norm(y)
            if f(y) <= f(x) - 1e-4 * t * gn ** 2 or t < 1e-14:
                break
            t /= 2
        x = y
    return {"x": x, "value": f(x), "trace": trace, "grad_norm": gnorm, "iterations": len(trace)}


def spd_gaussian_mle(S, n_iter: int = 200, step: float = 1.0, tol: float = 1e-12) -> dict:
    """Maximum-likelihood covariance by Riemannian gradient descent on the SPD manifold with the affine-invariant metric (reusing cov_spd for the maps): f(Sigma) = (log det Sigma + tr(Sigma^-1 S))/2. The Riemannian
    gradient is (Sigma - S)/2, the exponential-map step Sigma <- Sigma^(1/2) exp(-step (I - M)/2) Sigma^(1/2) with M = Sigma^(-1/2) S Sigma^(-1/2). f is geodesically convex, so the unique stationary point Sigma = S is the global minimum."""
    S = cov_spd.check_spd(np.asarray(S, float), "S")
    d = len(S)
    X = np.eye(d) * float(np.trace(S) / d)                                                   # scale-matched start (the identity would be far from a covariance of very different scale)
    obj = lambda M: 0.5 * (np.linalg.slogdet(M)[1] + np.trace(np.linalg.solve(M, S)))  # noqa: E731
    trace = []
    for _ in range(n_iter):
        f0 = float(obj(X))
        trace.append(f0)
        Xh, Xmh = cov_spd.powm_spd(X, 0.5), cov_spd.powm_spd(X, -0.5)
        Mmat = Xmh @ S @ Xmh
        direction = 0.5 * (np.eye(d) - Mmat)                                                    # = X^-1/2 rgrad X^-1/2 with rgrad = (X - S)/2
        if np.linalg.norm(direction) < tol:
            break
        t = min(step, 5.0 / max(float(np.linalg.norm(direction, 2)), 1e-300))                    # at most a factor e^5 per step in any eigen-direction
        gsq = float(np.sum(direction ** 2))                                                      # squared Riemannian norm of the gradient in the affine-invariant metric
        while True:                                                                              # Armijo backtracking: a unit step can overshoot far from the target
            try:
                Xn = Xh @ cov_spd.expm_sym(-t * direction) @ Xh
                Xn = (Xn + Xn.T) / 2
                ok = float(obj(Xn)) <= f0 - 1e-4 * t * gsq or t < 1e-12
            except (ValueError, np.linalg.LinAlgError):
                ok = False
            if ok:
                break
            t /= 2
        X = Xn
    return {"sigma": X, "trace": trace, "iterations": len(trace), "gradient_norm": float(np.linalg.norm(0.5 * (X - S))), "objective": float(obj(X))}


def _karcher_terms(X, mats, w):
    """Whitened Karcher gradient T = sum_i w_i log(X^-1/2 A_i X^-1/2), the weighted objective sum_i w_i d(X, A_i)^2 and the Hessian of (1/2) of that objective (an operator on the whitened tangent space, as a d^2 x d^2 matrix)."""
    d = X.shape[0]
    Xh, Xmh = cov_spd.powm_spd(X, 0.5), cov_spd.powm_spd(X, -0.5)
    T = np.zeros((d, d)); f = 0.0; H = np.zeros((d * d, d * d))
    for wi, M in zip(w, mats):
        lam, U = np.linalg.eigh(cov_spd._sym(Xmh @ M @ Xmh))
        lg = np.log(lam)
        T += wi * (U * lg) @ U.T
        f += wi * float(np.sum(lg ** 2))
        x = (lg[:, None] - lg[None, :]) / 2.0
        with np.errstate(invalid="ignore", divide="ignore"):
            h = np.where(np.abs(x) < 1e-8, 1.0 + x ** 2 / 3.0, x / np.tanh(x))                 # x coth x: the Hessian of d^2/2 along the pair (i, j) of eigen-directions of log
        UU = np.kron(U, U)
        H += wi * (UU * h.reshape(1, -1)) @ UU.T
    return Xh, cov_spd._sym(T), f, H


def spd_frechet_mean_rgd(matrices, weights=None, n_iter: int = 100, tol: float = 1e-11, solver: str = "newton") -> dict:
    """Frechet (Karcher) mean of SPD matrices under the affine-invariant metric, the minimiser of f(X) = sum_i w_i d(X, A_i)^2 (geodesically convex, so unique).

    ``solver='newton'`` (default): the Riemannian Newton direction V = H^-1 T, with T = sum_i w_i Log_X(A_i) (whitened) and H the Hessian of f/2, whose block for the matrix A_i is diagonal in the eigenbasis of log(X^-1/2 A_i X^-1/2)
    with entries x coth x, x = (l_j - l_k)/2; the step is X <- X^1/2 exp(t V) X^1/2 with Armijo backtracking on f (t = 1 is accepted near the solution, which gives quadratic convergence). Starting point: the log-Euclidean mean.
    ``solver='gradient'``: the same with V = T (the unit-step fixed point of the platform's ``cov_spd.frechet_mean``, with Armijo backtracking added); linear convergence, slow for dispersed sets.
    Returns ``mean``, ``converged`` (Karcher residual below ``tol``), ``karcher_residual`` (the Frobenius norm of T at the returned point, zero at the mean), ``iterations``, ``gradient_norm_trace``, ``objective`` and ``solver``.
    The line search only ever accepts a decrease of f, so the objective never increases; if the step shrinks below 1e-12 the loop stops with ``converged = False``."""
    if solver not in ("newton", "gradient"):
        raise ValueError("solver must be 'newton' or 'gradient'")
    mats = [cov_spd.check_spd(np.asarray(M, float), f"matrix {i}") for i, M in enumerate(matrices)]
    k = len(mats)
    if k == 0:
        raise ValueError("need at least one matrix")
    w = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, float).ravel()
    if len(w) != k or np.any(w < 0) or w.sum() <= 0 or not np.all(np.isfinite(w)):
        raise ValueError("weights must be non-negative, finite, not all zero and match the matrices")
    w = w / w.sum()
    X = cov_spd.expm_sym(sum(wi * cov_spd.logm_spd(M) for wi, M in zip(w, mats)))
    trace = []
    Xh, T, f, H = _karcher_terms(X, mats, w)
    converged = False
    for _ in range(n_iter):
        g = float(np.linalg.norm(T))
        trace.append(g)
        if g < tol:
            converged = True
            break
        V = cov_spd._sym(np.linalg.solve(H, T.reshape(-1)).reshape(T.shape)) if solver == "newton" else T
        slope = 2.0 * float(np.sum(T * V))                                                      # minus the directional derivative of f along V (positive: V is a descent direction)
        t = 1.0
        while True:
            Xn = cov_spd._sym(Xh @ cov_spd.expm_sym(t * V) @ Xh)
            try:
                Xh2, T2, f2, H2 = _karcher_terms(Xn, mats, w)
                ok = f2 <= f - 1e-4 * t * slope + 1e-14 * max(1.0, f) or (f2 <= f + 1e-12 * max(1.0, f) and np.linalg.norm(T2) < (1.0 - 1e-4 * t) * g)   # below the rounding noise of f the residual itself decides
            except (np.linalg.LinAlgError, ValueError):
                ok = False
            if ok:
                break
            t /= 2.0
            if t < 1e-12:
                break
        if not ok:
            break
        X, Xh, T, f, H = Xn, Xh2, T2, f2, H2
    else:
        trace.append(float(np.linalg.norm(T)))
        converged = trace[-1] < tol
    return {"mean": X, "converged": bool(converged), "karcher_residual": float(np.linalg.norm(T)), "gradient_norm_trace": trace, "iterations": len(trace), "objective": float(sum(wi * cov_spd.airm_distance(X, M) ** 2 for wi, M in zip(w, mats))), "solver": solver}
