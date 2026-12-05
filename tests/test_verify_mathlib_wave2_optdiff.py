"""Independent verification of src/mathlib/optdiff.py (MASTER_SPEC 17.7): QP implicit gradients against sensitivities derived by hand from the KKT conditions and against finite differences on random problems;
adjoint Euler Greeks against an independent forward-mode derivative of the same scheme and against Black-Scholes; Riemannian descent on the sphere and the SPD manifold against eigh, scipy.sqrtm and the
Karcher-mean stationarity condition."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import sqrtm
from scipy.stats import norm

from src.mathlib import optdiff as od


# ---------------------------------------------------------------------------------------------------------------------------------------------- differentiable QP
def test_qp_gradients_equal_the_hand_derived_kkt_sensitivities_for_an_equality_constrained_problem():
    q = np.array([2.0, 5.0]); Q = np.diag(q); c = np.array([0.3, -0.7]); A = np.array([[1.0, 1.0]]); b = np.array([1.0])
    sol = od.solve_qp(Q, c, A, b)
    # x = Q^-1 (-c - A' lam), A x = b  =>  lam = -(b + A Q^-1 c)/(A Q^-1 A')
    Qi = np.diag(1 / q); M = (A @ Qi @ A.T)[0, 0]
    lam = -(b[0] + (A @ Qi @ c)[0]) / M
    assert np.allclose(sol["x"], Qi @ (-c - A[0] * lam)) and sol["lambda"][0] == pytest.approx(lam)
    g = np.array([0.7, -1.3])                                                                                  # an arbitrary loss gradient dL/dx*
    back = od.qp_backward(sol, g)
    dxdb = (Qi @ A.T / M).ravel()                                                                              # dx/db = Q^-1 A' / (A Q^-1 A')
    dxdc = -Qi + Qi @ A.T @ A @ Qi / M                                                                         # dx/dc = -Q^-1 + Q^-1 A'(A Q^-1 A')^-1 A Q^-1
    assert back["b"][0] == pytest.approx(g @ dxdb, abs=1e-12) and np.allclose(back["c"], dxdc.T @ g, atol=1e-12)
    eps = 1e-6
    E = np.zeros((2, 2)); E[0, 0] = 1.0
    fd = (g @ od.solve_qp(Q + eps * E, c, A, b)["x"] - g @ od.solve_qp(Q - eps * E, c, A, b)["x"]) / (2 * eps)
    assert back["Q"][0, 0] == pytest.approx(fd, abs=1e-7)


def test_qp_gradients_with_one_active_inequality_follow_the_hand_derivation_and_inactive_constraints_get_zero_gradient():
    q = np.array([2.0, 5.0]); Q = np.diag(q); A = np.array([[1.0, 1.0]]); b = np.array([1.0])
    G = np.array([[-1.0, 0.0], [0.0, -1.0]]); h = np.array([0.0, 0.0])                                         # x >= 0
    c = np.array([20.0, -0.7])                                                                                 # pushes x1 to its bound
    sol = od.solve_qp(Q, c, A, b, G, h)
    assert sol["active"] == [0] and sol["x"][0] == pytest.approx(0.0, abs=1e-12) and sol["x"][1] == pytest.approx(1.0) and sol["nu"][0] > 0
    g = np.array([0.7, -1.3])
    back = od.qp_backward(sol, g)
    # x1 = -h1 (active), x2 = b - x1 = b + h1  =>  dx1/dh1 = -1, dx2/dh1 = +1, dx/db = (0, 1), dx/dc = 0
    assert back["h"][0] == pytest.approx(-g[0] + g[1], abs=1e-12) and back["h"][1] == 0.0
    assert back["b"][0] == pytest.approx(g[1], abs=1e-12) and np.allclose(back["c"], 0.0, atol=1e-12) and np.allclose(back["G"][1], 0.0)


def test_qp_gradients_equal_central_finite_differences_for_every_data_block_on_random_problems_with_inequalities():
    n = 4
    worst = 0.0
    for seed in range(8):
        r = np.random.default_rng(seed)
        B = r.standard_normal((n, n))
        P = dict(Q=B @ B.T + np.eye(n), c=r.standard_normal(n), A=r.standard_normal((1, n)), b=np.array([0.3]), G=r.standard_normal((3, n)), h=np.abs(r.standard_normal(3)) * 0.2)
        gx = np.random.default_rng(100 + seed).standard_normal(n)
        s = od.solve_qp(**P)
        bk = od.qp_backward(s, gx)
        L = lambda P_: gx @ od.solve_qp(**P_)["x"]  # noqa: E731
        for key in ("c", "b", "h", "A", "G", "Q"):
            E = np.random.default_rng(7).standard_normal(np.shape(P[key]))
            if key == "Q":
                E = (E + E.T) / 2
            Pp, Pm = {k: v.copy() for k, v in P.items()}, {k: v.copy() for k, v in P.items()}
            Pp[key] = P[key] + 1e-6 * E; Pm[key] = P[key] - 1e-6 * E
            fd = (L(Pp) - L(Pm)) / 2e-6
            worst = max(worst, abs(fd - float((bk[key] * E).sum())) / max(1.0, abs(fd)))
    assert worst < 1e-6


def test_qp_solver_satisfies_the_kkt_conditions_is_optimal_against_random_feasible_points_and_flags_degeneracy_and_infeasibility():
    r = np.random.default_rng(3)
    Bm = r.standard_normal((5, 5)); Q = Bm @ Bm.T + np.eye(5); c = r.standard_normal(5)
    G = np.vstack([-np.eye(5), np.ones((1, 5))]); h = np.r_[np.zeros(5), 2.0]
    s = od.solve_qp(Q, c, None, None, G, h)
    x, nu = s["x"], s["nu"]
    assert np.all(G @ x <= h + 1e-9) and np.all(nu >= -1e-9) and np.allclose(Q @ x + c + G.T @ nu, 0, atol=1e-8) and np.allclose(nu * (G @ x - h), 0, atol=1e-8)
    pts = r.uniform(0, 2, (20000, 5)); pts = pts[pts.sum(1) <= 2]
    assert (0.5 * np.einsum("ij,jk,ik->i", pts, Q, pts) + pts @ c).min() >= s["objective"] - 1e-9
    deg = od.solve_qp(np.eye(2), np.array([0.0, -1.0]), None, None, np.array([[-1.0, 0.0]]), np.array([0.0]))        # unconstrained optimum (0, 1) sits exactly on the boundary x1 >= 0
    assert deg["degenerate"] is True
    with pytest.raises(ValueError, match="infeasible"):
        od.solve_qp(np.eye(1), np.array([0.0]), None, None, np.array([[1.0], [-1.0]]), np.array([-1.0, -1.0]))      # x <= -1 and x >= 1
    with pytest.raises(ValueError):
        od.solve_qp(np.array([[1.0, 0.0], [0.0, -1.0]]), np.zeros(2))                                           # not positive definite
    with pytest.raises(ValueError):
        od.solve_qp(np.eye(2), np.zeros(2), None, None, np.ones((11, 2)), np.ones(11))                          # more than 10 inequality constraints


def test_portfolio_qp_matches_the_closed_form_minimum_variance_weights_when_the_budget_is_the_only_active_constraint():
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]]); mu = np.array([0.05, 0.06, 0.07]); g = 4.0
    sol = od.portfolio_qp(mu, cov, g, long_only=False)
    one = np.ones(3); Ci = np.linalg.inv(g * cov)
    lam = (one @ Ci @ mu - 1) / (one @ Ci @ one)                                                                # maximise mu'x - g/2 x'Sx s.t. 1'x = 1:  x = (g S)^-1 (mu - lam 1)
    assert np.allclose(sol["x"], Ci @ (mu - lam * one), atol=1e-10)
    lo = od.portfolio_qp(mu, cov, g, long_only=True)
    assert np.all(lo["x"] >= -1e-12) and lo["x"].sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------- adjoint differentiation
def _forward_mode(S0, r, sg, T, K, steps, dW):
    h = T / steps
    S = np.full(dW.shape[1], S0); dS0 = np.ones(dW.shape[1]); dsig = np.zeros(dW.shape[1]); dr = np.zeros(dW.shape[1])
    for k in range(steps):
        a = 1 + r * h + sg * dW[k]
        dsig = dsig * a + S * dW[k]; dr = dr * a + S * h; dS0 = dS0 * a
        S = S * a
    disc, itm = np.exp(-r * T), S > K
    return {"delta": disc * itm * dS0, "vega": disc * itm * dsig, "rho": disc * itm * dr - T * disc * np.maximum(S - K, 0)}


def test_adjoint_greeks_equal_an_independent_forward_mode_derivative_path_by_path_and_the_black_scholes_greeks_in_expectation():
    S0, r, sg, T, K, steps = 100.0, 0.03, 0.25, 1.0, 100.0, 100
    rng = np.random.default_rng(0)
    dW = np.sqrt(T / steps) * rng.standard_normal((steps, 20000))
    adj = od.adjoint_greeks(S0, r, sg, T, K, steps, dW)
    fwd = _forward_mode(S0, r, sg, T, K, steps, dW)
    for k in fwd:
        assert np.abs(adj[k] - fwd[k]).max() < 1e-9, k
    fd = od.fd_greeks(S0, r, sg, T, K, steps, dW)
    assert np.abs(fd["delta"] - adj["delta"]).max() < 1e-6 and np.abs(fd["vega"] - adj["vega"]).max() < 1e-4 and np.abs(fd["rho"] - adj["rho"]).max() < 1e-3
    big = od.adjoint_greeks(S0, r, sg, T, K, steps, np.sqrt(T / steps) * rng.standard_normal((steps, 200000)))
    d1 = (np.log(S0 / K) + (r + 0.5 * sg ** 2) * T) / (sg * np.sqrt(T))
    bs = {"delta": norm.cdf(d1), "vega": S0 * norm.pdf(d1) * np.sqrt(T), "rho": K * T * np.exp(-r * T) * norm.cdf(d1 - sg * np.sqrt(T))}
    for k in bs:
        assert abs(big[k].mean() - bs[k]) < 4.5 * big[k].std() / np.sqrt(200000) + 0.02 * abs(bs[k]), k                    # 4.5 standard errors plus the Euler weak error (about 2 % at 100 steps)
    assert abs(big["delta"].mean() - bs["delta"]) < 0.01 and abs(big["vega"].mean() - bs["vega"]) < 1.0 and abs(big["rho"].mean() - bs["rho"]) < 1.0
    assert big["price"].mean() == pytest.approx(S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - sg * np.sqrt(T)), abs=0.1)


def test_adjoint_asian_greeks_equal_finite_differences_and_a_digital_payoff_is_refused():
    rng = np.random.default_rng(1)
    S0, r, sg, T, K, steps = 100.0, 0.03, 0.25, 1.0, 100.0, 50
    dW = np.sqrt(T / steps) * rng.standard_normal((steps, 5000))
    a, f = od.adjoint_greeks(S0, r, sg, T, K, steps, dW, "asian"), od.fd_greeks(S0, r, sg, T, K, steps, dW, "asian")
    assert np.abs(a["delta"] - f["delta"]).max() < 1e-6 and np.abs(a["vega"] - f["vega"]).max() < 1e-4 and np.abs(a["rho"] - f["rho"]).max() < 1e-3
    with pytest.raises(ValueError):
        od.adjoint_greeks(S0, r, sg, T, K, steps, dW, "digital")


# ---------------------------------------------------------------------------------------------------------------------------------------------- Riemannian optimisation
def test_sphere_descent_finds_the_smallest_eigenpair_and_the_riemannian_gradient_vanishes():
    rng = np.random.default_rng(0)
    for n in (4, 8, 12):
        A = rng.standard_normal((n, n)); A = A + A.T
        res = od.sphere_min_rayleigh(A, n_iter=4000, seed=1)
        w, V = np.linalg.eigh(A)
        assert res["value"] == pytest.approx(w[0], abs=1e-7) and abs(res["x"] @ V[:, 0]) > 1 - 1e-6 and np.linalg.norm(res["x"]) == pytest.approx(1.0)
        assert all(a >= b - 1e-12 for a, b in zip(res["trace"], res["trace"][1:]))                          # monotone decrease (Armijo)


def test_spd_gaussian_mle_returns_the_sample_covariance_at_any_scale_and_the_objective_decreases():
    rng = np.random.default_rng(1)
    B = rng.standard_normal((5, 5)); S = B @ B.T + 0.1 * np.eye(5)
    for scale in (1e-3, 1.0, 1e3):
        res = od.spd_gaussian_mle(scale * S)
        assert np.abs(res["sigma"] - scale * S).max() / scale < 1e-8 and np.all(np.linalg.eigvalsh(res["sigma"]) > 0)
        assert all(a >= b - 1e-9 * abs(a) for a, b in zip(res["trace"], res["trace"][1:]))
    with pytest.raises(ValueError):
        od.spd_gaussian_mle(np.array([[1.0, 2.0], [2.0, 1.0]]))                                              # indefinite input refused


def _spd_pow(M, p):
    w, V = np.linalg.eigh(M)
    return (V * w ** p) @ V.T


def test_frechet_mean_satisfies_the_karcher_condition_equals_the_reference_midpoint_and_the_geometric_mean_for_commuting_matrices():
    from src.portfolio import cov_spd
    rng = np.random.default_rng(2)
    mats = [(lambda B: B @ B.T + 0.5 * np.eye(4))(rng.standard_normal((4, 4))) for _ in range(5)]
    X = od.spd_frechet_mean_rgd(mats)["mean"]
    Xmh = _spd_pow(X, -0.5)
    logm = lambda M: (lambda w, V: (V * np.log(w)) @ V.T)(*np.linalg.eigh(M))  # noqa: E731
    assert np.abs(sum(logm(Xmh @ M @ Xmh) for M in mats) / 5).max() < 1e-10                                    # Karcher condition: the mean of the logs in the tangent space at X is zero
    ref = cov_spd.frechet_mean(mats)
    ref = ref if isinstance(ref, np.ndarray) else (ref["mean"] if isinstance(ref, dict) else ref[0])
    assert np.abs(X - ref).max() < 1e-8
    P1, P2 = mats[0], mats[1]
    Ah = np.real(sqrtm(P1)); Aih = np.linalg.inv(Ah)
    assert np.abs(od.spd_frechet_mean_rgd([P1, P2])["mean"] - Ah @ np.real(sqrtm(Aih @ P2 @ Aih)) @ Ah).max() < 1e-9      # the geodesic midpoint A # B = A^(1/2) (A^(-1/2) B A^(-1/2))^(1/2) A^(1/2)
    D = [np.diag(rng.uniform(0.5, 3, 4)) for _ in range(4)]
    assert np.abs(np.diag(od.spd_frechet_mean_rgd(D)["mean"]) - np.exp(np.mean([np.log(np.diag(d)) for d in D], 0))).max() < 1e-10
    w = od.spd_frechet_mean_rgd(mats, weights=[1, 0, 0, 0, 0])["mean"]
    assert np.abs(w - mats[0]).max() < 1e-9                                                                    # all weight on one matrix: that matrix
    assert od.spd_frechet_mean_rgd(mats)["objective"] <= min(sum(cov_spd.airm_distance(M0, M) ** 2 for M in mats) / 5 for M0 in mats) + 1e-9


def _dispersed_spd_set(dim, k, spread, seed):
    from src.portfolio import cov_spd
    r = np.random.default_rng(seed)
    base = r.standard_normal((dim, dim)); base = base @ base.T / dim + 0.5 * np.eye(dim)
    out = []
    for _ in range(k):
        S = r.standard_normal((dim, dim)) * spread
        out.append(cov_spd.powm_spd(base, 0.5) @ cov_spd.expm_sym((S + S.T) / 2) @ cov_spd.powm_spd(base, 0.5))
    return out


def test_frechet_mean_descent_converges_for_moderately_dispersed_sets():
    for args in ((4, 5, 0.5, 0), (8, 12, 1.0, 3)):
        mats = _dispersed_spd_set(*args)
        X = od.spd_frechet_mean_rgd(mats)
        Xmh = _spd_pow(X["mean"], -0.5)
        logm = lambda M: (lambda w, V: (V * np.log(w)) @ V.T)(*np.linalg.eigh(M))  # noqa: E731
        assert X["iterations"] < 500 and np.linalg.norm(sum(logm(Xmh @ M @ Xmh) for M in mats) / len(mats)) < 1e-9


@pytest.mark.xfail(strict=True, reason="DEFECT (medium): spd_frechet_mean_rgd takes unit steps with no damping or line search and does not converge for dispersed sets that the API range allows: dim 8, k 6, spread 1.0 "
                   "(seed 2) ends after the 500-iteration cap with Karcher-condition residual 1.87, and dim 8, k 12, spread 1.5 with residual 8.7 (the reference cov_spd.frechet_mean also fails, converged = False). The result carries "
                   "no converged flag; the demo reports a non-optimal 'Frechet mean' and only the 'against cov_spd' check shows red. Docstring discloses the limitation, the parameter range does not respect it.")
def test_frechet_mean_descent_converges_for_the_dispersed_sets_inside_the_advertised_parameter_range():
    mats = _dispersed_spd_set(8, 6, 1.0, 2)
    X = od.spd_frechet_mean_rgd(mats)
    Xmh = _spd_pow(X["mean"], -0.5)
    logm = lambda M: (lambda w, V: (V * np.log(w)) @ V.T)(*np.linalg.eigh(M))  # noqa: E731
    assert np.linalg.norm(sum(logm(Xmh @ M @ Xmh) for M in mats) / len(mats)) < 1e-6
