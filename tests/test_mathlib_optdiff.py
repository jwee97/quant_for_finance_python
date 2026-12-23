"""Differentiable QP (implicit differentiation against finite differences), adjoint differentiation (against finite differences, Black-Scholes and autograd) and Riemannian optimisation (against eigh, the sample
covariance and the existing Frechet mean) in src/mathlib/optdiff.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from src.mathlib import calculus as ca
from src.mathlib import optdiff as od
from src.portfolio import cov_spd


# ------------------------------------------------------------------------------------------------------------------------------------------ QP solution
def _qp(seed=0, n=4, h=(0.3, 5.0, -0.1)):
    r = np.random.default_rng(seed)
    M = r.standard_normal((n, n))
    return dict(Q=M @ M.T + np.eye(n), c=r.standard_normal(n), A=r.standard_normal((1, n)), b=np.array([0.5]), G=r.standard_normal((3, n)), h=np.array(h)), r


def test_the_qp_solver_satisfies_kkt_and_agrees_with_a_generic_optimiser():
    from scipy.optimize import minimize
    data, _ = _qp()
    sol = od.solve_qp(**data)
    x = sol["x"]
    Q, c, A, G = data["Q"], data["c"], data["A"], data["G"]
    assert np.allclose(Q @ x + c + A.T @ sol["lambda"] + G.T @ sol["nu"], 0, atol=1e-9)             # stationarity
    assert np.allclose(A @ x, data["b"], atol=1e-10) and np.all(G @ x <= data["h"] + 1e-9)             # primal feasibility
    assert np.all(sol["nu"] >= -1e-12) and np.allclose(sol["nu"] * (G @ x - data["h"]), 0, atol=1e-9)  # dual feasibility and complementary slackness
    ref = minimize(lambda z: 0.5 * z @ Q @ z + c @ z, np.zeros(4), constraints=[{"type": "eq", "fun": lambda z: A @ z - data["b"]}, {"type": "ineq", "fun": lambda z: data["h"] - G @ z}], method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    assert sol["objective"] == pytest.approx(ref.fun, abs=1e-7) and np.allclose(x, ref.x, atol=1e-5)
    with pytest.raises(ValueError):
        od.solve_qp(-np.eye(2), np.zeros(2))
    with pytest.raises(ValueError, match="infeasible"):
        od.solve_qp(np.eye(1), np.zeros(1), None, None, np.array([[1.0], [-1.0]]), np.array([-1.0, -1.0]))


def test_an_unconstrained_qp_has_the_closed_form_solution():
    Q = np.array([[2.0, 0.3], [0.3, 1.0]])
    c = np.array([-1.0, 0.5])
    sol = od.solve_qp(Q, c)
    assert np.allclose(sol["x"], np.linalg.solve(Q, -c)) and sol["active"] == []


# ------------------------------------------------------------------------------------------------------------------------------------------ implicit differentiation
@pytest.mark.parametrize("seed, h", [(0, (0.3, 5.0, -0.1)), (1, (0.2, 0.1, 5.0)), (2, (5.0, 5.0, 5.0))])
def test_implicit_gradients_of_every_qp_parameter_match_finite_differences(seed, h):
    data, r = _qp(seed, 4, h)
    sol = od.solve_qp(**data)
    t = r.standard_normal(4)
    loss = lambda s: float(t @ s["x"] + 0.5 * (s["x"] ** 2).sum())  # noqa: E731
    g = od.qp_backward(sol, t + sol["x"])
    eps = 1e-6
    for name in ("c", "b", "h", "A", "G", "Q"):
        arr = data[name]
        fd = np.zeros_like(arr, dtype=float)
        for idx in np.ndindex(*arr.shape):
            up, dn = arr.astype(float).copy(), arr.astype(float).copy()
            up[idx] += eps
            dn[idx] -= eps
            if name == "Q":
                up[idx[::-1]], dn[idx[::-1]] = up[idx], dn[idx]                                       # keep Q symmetric
            fd[idx] = (loss(od.solve_qp(**{**data, name: up})) - loss(od.solve_qp(**{**data, name: dn}))) / (2 * eps)
        an = g[name] + g[name].T - np.diag(np.diag(g[name])) if name == "Q" else g[name]
        assert np.allclose(an, fd, atol=1e-6 * max(1.0, np.abs(fd).max())), (name, seed)


def test_decision_focused_gradient_of_a_portfolio_with_respect_to_expected_returns():
    r = np.random.default_rng(3)
    n = 5
    B = r.standard_normal((n, n))
    cov = B @ B.T / n + 0.1 * np.eye(n)
    mu = r.standard_normal(n) * 0.5
    target = np.full(n, 1.0 / n)
    sol = od.portfolio_qp(mu, cov, 5.0)
    assert sol["x"].sum() == pytest.approx(1.0) and sol["x"].min() >= -1e-10
    g = od.qp_backward(sol, 2 * (sol["x"] - target))["c"] * -1                                        # c = -mu: dL/dmu = -dL/dc
    fd = np.zeros(n)
    for i in range(n):
        up, dn = mu.copy(), mu.copy()
        up[i] += 1e-6
        dn[i] -= 1e-6
        fd[i] = (np.sum((od.portfolio_qp(up, cov, 5.0)["x"] - target) ** 2) - np.sum((od.portfolio_qp(dn, cov, 5.0)["x"] - target) ** 2)) / 2e-6
    assert np.allclose(g, fd, atol=1e-6)


# ------------------------------------------------------------------------------------------------------------------------------------------ adjoint differentiation
def _increments(n_paths, n_steps, T, seed):
    return np.sqrt(T / n_steps) * np.random.default_rng(seed).standard_normal((n_steps, n_paths))


@pytest.mark.parametrize("payoff", ["european", "asian"])
def test_the_adjoint_sweep_equals_finite_differences_of_the_same_simulation_path_by_path(payoff):
    dW = _increments(2000, 20, 1.0, 0)
    a = od.adjoint_greeks(100.0, 0.03, 0.2, 1.0, 100.0, 20, dW, payoff)
    f = od.fd_greeks(100.0, 0.03, 0.2, 1.0, 100.0, 20, dW, payoff)
    for k in ("delta", "vega", "rho"):
        assert np.allclose(a[k], f[k], rtol=1e-4, atol=1e-5), k
    assert np.allclose(a["price"], od.discounted_payoff(od.euler_gbm_paths(100.0, 0.03, 0.2, 1.0, 20, dW), 0.03, 1.0, 100.0, payoff))


def test_the_adjoint_greeks_converge_to_the_black_scholes_greeks_for_a_european_call():
    dW = _increments(300_000, 50, 1.0, 1)
    a = od.adjoint_greeks(100.0, 0.03, 0.2, 1.0, 105.0, 50, dW)
    ex = ca.bs_greeks(100.0, 105.0, 0.03, 0.2, 1.0)
    for k, ref in (("delta", ex["delta"]), ("vega", ex["vega"])):
        m, se = a[k].mean(), a[k].std(ddof=1) / np.sqrt(a[k].size)
        assert abs(m - ref) < 4 * se + 0.01 * abs(ref), k                                           # the Euler discretisation adds a small bias on top of the Monte Carlo error
    from scipy.stats import norm
    d1 = (np.log(100 / 105) + (0.03 + 0.02) * 1.0) / 0.2
    d2 = d1 - 0.2
    rho_ex = 105 * np.exp(-0.03) * norm.cdf(d2)
    assert abs(a["rho"].mean() - rho_ex) < 4 * a["rho"].std() / np.sqrt(a["rho"].size) + 0.02 * rho_ex


def test_the_adjoint_matches_autograd_when_torch_is_available():
    torch = pytest.importorskip("torch")
    dW = _increments(500, 12, 1.0, 2)
    a = od.adjoint_greeks(100.0, 0.03, 0.2, 1.0, 100.0, 12, dW, "asian")
    S0, r_, sg = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (100.0, 0.03, 0.2))
    d = torch.tensor(dW)
    h = 1.0 / 12
    S = [S0.expand(500)]
    for n in range(12):
        S.append(S[-1] * (1 + r_ * h + sg * d[n]))
    St = torch.stack(S)
    avg = h * (St[:-1].sum(0) + St[1:].sum(0)) * 0.5
    p = torch.exp(-r_) * torch.clamp(avg - 100.0, min=0.0)
    p.sum().backward()
    assert S0.grad.item() == pytest.approx(a["delta"].sum(), rel=1e-9) and sg.grad.item() == pytest.approx(a["vega"].sum(), rel=1e-9) and r_.grad.item() == pytest.approx(a["rho"].sum(), rel=1e-9)


def test_the_adjoint_rejects_an_unknown_payoff():
    with pytest.raises(ValueError):
        od.adjoint_greeks(100.0, 0.03, 0.2, 1.0, 100.0, 5, _increments(10, 5, 1.0, 0), "digital")


# ------------------------------------------------------------------------------------------------------------------------------------------ Riemannian optimisation
def test_riemannian_gradient_descent_on_the_sphere_finds_the_smallest_eigenpair():
    r = np.random.default_rng(0)
    M = r.standard_normal((8, 8))
    A = (M + M.T) / 2
    res = od.sphere_min_rayleigh(A, 5000, seed=1)
    w, V = np.linalg.eigh(A)
    assert res["value"] == pytest.approx(w[0], abs=1e-8) and abs(abs(res["x"] @ V[:, 0]) - 1) < 1e-6 and np.linalg.norm(res["x"]) == pytest.approx(1.0)
    assert all(b <= a + 1e-12 for a, b in zip(res["trace"], res["trace"][1:])) and res["grad_norm"][-1] < 1e-7


def test_riemannian_gradient_descent_on_spd_finds_the_sample_covariance():
    r = np.random.default_rng(1)
    X = r.standard_normal((400, 4)) @ np.linalg.cholesky(np.array([[1, .5, 0, 0], [.5, 2, .3, 0], [0, .3, 1.5, .2], [0, 0, .2, 1]]))
    S = X.T @ X / 400
    res = od.spd_gaussian_mle(S, 300)
    assert np.allclose(res["sigma"], S, atol=1e-8) and np.all(np.linalg.eigvalsh(res["sigma"]) > 0)
    assert all(b <= a + 1e-12 for a, b in zip(res["trace"], res["trace"][1:]))                      # the objective decreases at every step
    big = od.spd_gaussian_mle(100.0 * S, 300, step=1.0)                                             # a start far from the target in the affine-invariant sense still converges (geodesic convexity)
    assert np.allclose(big["sigma"], 100 * S, atol=1e-6 * 100)
    with pytest.raises(ValueError):
        od.spd_gaussian_mle(np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_riemannian_frechet_mean_equals_the_existing_implementation_and_the_commuting_closed_form():
    r = np.random.default_rng(2)
    mats = []
    for _ in range(5):
        B = r.standard_normal((3, 3))
        mats.append(B @ B.T + 0.5 * np.eye(3))
    mine = od.spd_frechet_mean_rgd(mats)["mean"]
    ref = cov_spd.frechet_mean(mats)
    ref = ref["mean"] if isinstance(ref, dict) else ref
    assert np.allclose(mine, ref, atol=1e-8)
    w = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
    assert np.allclose(od.spd_frechet_mean_rgd(mats, w)["mean"], cov_spd.frechet_mean(mats, w)["mean"], atol=1e-8)
    D = [np.diag(r.uniform(0.5, 3, 3)) for _ in range(4)]                                           # commuting matrices: exp of the mean of the logs
    assert np.allclose(od.spd_frechet_mean_rgd(D)["mean"], np.diag(np.exp(np.mean([np.log(np.diag(d)) for d in D], axis=0))), atol=1e-9)
    assert od.spd_frechet_mean_rgd([mats[0]])["mean"] == pytest.approx(mats[0])


def _dispersed(dim, k, spread, seed):
    r = np.random.default_rng(seed)
    base = r.standard_normal((dim, dim)); base = base @ base.T / dim + 0.5 * np.eye(dim)
    out = []
    for _ in range(k):
        S = r.standard_normal((dim, dim)) * spread
        out.append(cov_spd.powm_spd(base, 0.5) @ cov_spd.expm_sym((S + S.T) / 2) @ cov_spd.powm_spd(base, 0.5))
    return out


def test_the_frechet_mean_newton_iteration_converges_over_the_whole_api_range_and_reports_the_karcher_residual():
    for dim, k, spread, seed in ((8, 6, 1.0, 2), (8, 12, 1.5, 0), (8, 12, 1.5, 9), (2, 12, 1.5, 3), (5, 2, 1.5, 4), (8, 12, 0.05, 5)):
        res = od.spd_frechet_mean_rgd(_dispersed(dim, k, spread, seed))
        assert res["converged"] and res["karcher_residual"] < 1e-9 and res["iterations"] <= 15 and res["solver"] == "newton", (dim, k, spread, seed)
    mats = _dispersed(6, 7, 1.2, 8)
    w = np.array([3.0, 1, 0, 2, 1, 1, 4])
    res = od.spd_frechet_mean_rgd(mats, weights=w)                                              # weighted, one zero weight
    logm = lambda M: (lambda lam, V: (V * np.log(lam)) @ V.T)(*np.linalg.eigh(M))  # noqa: E731
    Xmh = cov_spd.powm_spd(res["mean"], -0.5)
    assert np.linalg.norm(sum(wi * logm(Xmh @ M @ Xmh) for wi, M in zip(w / w.sum(), mats))) < 1e-9
    assert res["objective"] <= sum(wi * cov_spd.airm_distance(mats[0], M) ** 2 for wi, M in zip(w / w.sum(), mats))


def test_the_gradient_solver_is_slow_for_dispersed_sets_and_says_so():
    mats = _dispersed(8, 12, 1.5, 0)
    g = od.spd_frechet_mean_rgd(mats, solver="gradient", n_iter=20)                              # (was 30: the residual after 30 steps, ~5e-12 to 1e-11, sits on the tolerance and which side it lands on depends on the LAPACK build; 20 steps are far from it)
    assert not g["converged"] and g["karcher_residual"] > 1e-9                                   # the unit-step fixed point is slow for dispersed sets: reported, not hidden
    n = od.spd_frechet_mean_rgd(mats)
    slow = od.spd_frechet_mean_rgd(mats, solver="gradient", n_iter=100)
    assert n["converged"] and n["iterations"] <= 8 and slow["iterations"] >= 3 * n["iterations"]   # given room it gets there, in several times the Newton iterations
    assert n["objective"] <= g["objective"] * (1 + 1e-9)
    easy = od.spd_frechet_mean_rgd(_dispersed(3, 4, 0.3, 1), solver="gradient")
    assert easy["converged"] and np.allclose(easy["mean"], od.spd_frechet_mean_rgd(_dispersed(3, 4, 0.3, 1))["mean"], atol=1e-8)
    with pytest.raises(ValueError):
        od.spd_frechet_mean_rgd(mats, solver="other")
    with pytest.raises(ValueError):
        od.spd_frechet_mean_rgd(mats, weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        od.spd_frechet_mean_rgd([])


def test_the_spd_demo_converges_at_the_maxima_of_its_range_and_flags_a_reference_that_does_not():
    from src.mathlib import catalog, registry                                                  # noqa: F401
    out = registry.run("optimisation.spd", {"dim": 8, "k": 12, "spread": 1.5, "seed": 0})
    flags = {s["label"]: s["value"] for s in out["summary"]}
    assert flags["Converged"] == "True" and flags["cov_spd.frechet_mean converged"] in ("True", "False") and all(c["ok"] for c in out["checks"])
    if flags["cov_spd.frechet_mean converged"] == "False":
        assert out["notes"] and "did not converge" in out["notes"][0] and len(out["checks"]) == 3
    else:
        assert len(out["checks"]) == 4
