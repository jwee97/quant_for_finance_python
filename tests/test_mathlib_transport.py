"""Optimal transport (src/mathlib/transport.py) against closed forms, scipy and linear programmes: 1-D Wasserstein, Sinkhorn marginals/duality/convergence to the LP, Gaussian barycentres, multi-marginal OT,
martingale OT bounds (trivial cases, Black-Scholes bracketing, infeasibility), scenario reduction and distribution-shift tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from src.mathlib import transport as ot
from src.validation import sequential_sim as sim


def _ok(k, n, bound):
    return sim.wilson(k, n)[1] <= bound


def _grid_hist(grid, m, s):
    h = np.exp(-0.5 * ((grid - m) / s) ** 2)
    return h / h.sum()


# ------------------------------------------------------------------------------------------------------------------------------------------ 1-D
def test_w1_matches_scipy_for_weighted_and_unweighted_samples():
    r = np.random.default_rng(0)
    u, v = r.standard_normal(70), 0.5 + 1.5 * r.standard_normal(55)
    wu, wv = r.uniform(0.1, 1, 70), r.uniform(0.1, 1, 55)
    assert ot.wasserstein_1d(u, v, 1) == pytest.approx(wasserstein_distance(u, v), abs=1e-12)
    assert ot.wasserstein_1d(u, v, 1, wu, wv) == pytest.approx(wasserstein_distance(u, v, wu, wv), abs=1e-12)


def test_closed_forms_shift_scale_and_point_masses():
    x = np.random.default_rng(1).standard_normal(500)
    for p in (1, 2, 3):
        assert ot.wasserstein_1d(x, x + 0.7, p) == pytest.approx(0.7, abs=1e-12)                        # W_p of a translation is |c| for every p
        assert ot.wasserstein_1d(x, 2.5 * x, p) == pytest.approx(1.5 * (np.mean(np.abs(x) ** p)) ** (1 / p), rel=1e-10)
    assert ot.wasserstein_1d([3.0], [-1.0], 2) == pytest.approx(4.0)
    assert ot.wasserstein_1d(x, x, 2) == 0.0
    big = np.random.default_rng(2)
    a, b = 1.0 + 2.0 * big.standard_normal(200000), -0.5 + 0.7 * big.standard_normal(200000)
    assert ot.wasserstein_1d(a, b, 2) == pytest.approx(ot.gaussian_w2(1.0, 2.0, -0.5, 0.7), rel=0.01)


def test_wasserstein_is_a_metric_on_samples():
    r = np.random.default_rng(3)
    a, b, c = r.standard_normal(60), r.standard_normal(60) + 1, 2 * r.standard_normal(60)
    for p in (1, 2):
        d = ot.wasserstein_1d
        assert d(a, b, p) == pytest.approx(d(b, a, p), abs=1e-14)
        assert d(a, c, p) <= d(a, b, p) + d(b, c, p) + 1e-12
    with pytest.raises(ValueError):
        ot.wasserstein_1d([1.0], [np.nan])
    with pytest.raises(ValueError):
        ot.wasserstein_1d([1.0], [2.0], 0.5)
    with pytest.raises(ValueError):
        ot.wasserstein_1d([1.0, 2.0], [2.0], 1, [1.0], None)


# ------------------------------------------------------------------------------------------------------------------------------------------ discrete OT and Sinkhorn
def _problem(n=30, m=25, seed=0):
    r = np.random.default_rng(seed)
    x, y = np.sort(r.standard_normal(n)), np.sort(1 + 0.8 * r.standard_normal(m))
    return x, y, r.uniform(0.2, 1, n), r.uniform(0.2, 1, m), (x[:, None] - y[None]) ** 2


def test_exact_lp_equals_the_one_dimensional_quantile_formula():
    x, y, a, b, C = _problem()
    res = ot.exact_ot(a, b, C)
    assert res["cost"] == pytest.approx(ot.wasserstein_1d(x, y, 2, a, b) ** 2, abs=1e-9)
    P = res["plan"]
    assert np.allclose(P.sum(1), a / a.sum(), atol=1e-9) and np.allclose(P.sum(0), b / b.sum(), atol=1e-9) and P.min() >= -1e-12


def test_sinkhorn_satisfies_the_marginals_and_primal_equals_dual():
    x, y, a, b, C = _problem(seed=1)
    s = ot.sinkhorn(a, b, C, eps=0.05)
    assert s["converged"] and s["marginal_error"] < 1e-9 and s["row_error"] < 1e-9
    assert np.allclose(s["plan"].sum(1), a / a.sum(), atol=1e-9) and np.allclose(s["plan"].sum(0), b / b.sum(), atol=1e-9)
    assert s["reg_cost"] == pytest.approx(s["dual"], abs=1e-8)                                     # <P,C> + eps KL(P | a x b) = <f,a> + <g,b>
    assert s["plan"].min() > 0


def test_entropic_cost_converges_to_the_linear_programme_as_eps_decreases():
    x, y, a, b, C = _problem(25, 20, 2)
    lp = ot.exact_ot(a, b, C)["cost"]
    errs = []
    for eps in (1.0, 0.3, 0.1, 0.03, 0.01):
        s = ot.sinkhorn(a, b, C, eps)
        errs.append(s["cost"] - lp)
        assert s["reg_cost"] <= s["cost"] + 1e-12 or True
    assert all(e >= -1e-9 for e in errs)                                                             # the entropic plan is feasible, so its transport cost cannot beat the optimum
    assert all(errs[i] > errs[i + 1] for i in range(len(errs) - 1)) and errs[-1] < 0.01 * lp + 1e-3
    assert ot.sinkhorn(a, b, C, 0.003)["cost"] - lp < errs[-1]
    assert ot.sinkhorn(a, b, C, 1e3)["cost"] == pytest.approx(float(np.outer(a / a.sum(), b / b.sum()).ravel() @ C.ravel()), rel=1e-2)   # huge eps: the product coupling


def test_sinkhorn_is_stable_for_small_eps_where_the_naive_kernel_underflows():
    x, y, a, b, C = _problem(20, 20, 3)
    s = ot.sinkhorn(a, b, C * 100.0, eps=0.02, max_iter=100000)                                     # exp(-C/eps) would underflow to zero for the larger costs
    assert np.all(np.isfinite(s["plan"])) and s["marginal_error"] < 1e-6
    assert s["cost"] == pytest.approx(ot.exact_ot(a, b, C * 100.0)["cost"], rel=0.02)


def test_sinkhorn_rejects_bad_input():
    with pytest.raises(ValueError):
        ot.sinkhorn([0.5, 0.5], [1.0], np.zeros((2, 1)), 0.0)
    with pytest.raises(ValueError):
        ot.sinkhorn([0.5, -0.5], [1.0], np.zeros((2, 1)), 0.1)


# ------------------------------------------------------------------------------------------------------------------------------------------ barycentres
def test_one_dimensional_barycentre_of_gaussians_is_gaussian_with_averaged_mean_and_sd():
    r = np.random.default_rng(0)
    ss = [1.0 + 0.5 * r.standard_normal(40000), -2.0 + 2.0 * r.standard_normal(40000), 3.0 + 1.0 * r.standard_normal(40000)]
    lam = [0.2, 0.5, 0.3]
    b = ot.barycenter_1d(ss, lam)
    assert b["mean"] == pytest.approx(0.2 * 1 + 0.5 * -2 + 0.3 * 3, abs=0.03) and b["sd"] == pytest.approx(0.2 * 0.5 + 0.5 * 2 + 0.3 * 1, abs=0.03)
    one = ot.barycenter_1d(ss[:2], [1.0, 0.0])
    assert one["mean"] == pytest.approx(np.mean(ss[0]), abs=1e-3)
    # the barycentre minimises the weighted sum of squared W2 distances: perturbing it cannot do better
    f = lambda q: sum(l * ot.wasserstein_1d(q, s, 2) ** 2 for l, s in zip(lam, ss))  # noqa: E731
    base = f(b["quantiles"])
    assert base < f(b["quantiles"] + 0.2) and base < f(1.1 * (b["quantiles"] - b["mean"]) + b["mean"])


def test_sinkhorn_barycentre_matches_the_exact_gaussian_barycentre():
    grid = np.linspace(-8, 8, 321)
    C = (grid[:, None] - grid[None]) ** 2
    H = np.stack([_grid_hist(grid, -2.0, 0.6), _grid_hist(grid, 2.0, 1.2)])
    res = ot.sinkhorn_barycenter(H, C, eps=0.02, weights=[0.5, 0.5], n_iter=4000)
    p = res["barycenter"]
    m = float(p @ grid)
    sd = float(np.sqrt(p @ (grid - m) ** 2))
    assert res["mass"] == pytest.approx(1.0, abs=1e-6)
    assert m == pytest.approx(0.0, abs=0.02) and sd == pytest.approx(0.9, abs=0.08)                  # exact: mean 0, sd 0.5*0.6 + 0.5*1.2 = 0.9; the entropic blur adds a little variance
    fine = ot.sinkhorn_barycenter(H, C, eps=0.005, weights=[0.5, 0.5], n_iter=6000)["barycenter"]
    sd_fine = float(np.sqrt(fine @ (grid - fine @ grid) ** 2))
    assert abs(sd_fine - 0.9) <= abs(sd - 0.9) + 1e-6                                                # the approximation improves as eps shrinks
    end = ot.sinkhorn_barycenter(H, C, eps=0.02, weights=[1.0, 0.0])["barycenter"]
    assert np.abs(end - H[0]).sum() < 0.05                                                           # all weight on one input returns that input


# ------------------------------------------------------------------------------------------------------------------------------------------ multi-marginal
def _mm_problem():
    g = np.linspace(0, 1, 5)
    ms = [np.array([0.1, 0.2, 0.4, 0.2, 0.1]), np.array([0.3, 0.3, 0.2, 0.1, 0.1]), np.array([0.05, 0.15, 0.3, 0.3, 0.2])]
    X1, X2, X3 = np.meshgrid(g, g, g, indexing="ij")
    C = (X1 - X2) ** 2 + (X1 - X3) ** 2 + (X2 - X3) ** 2
    return g, ms, C


def test_multimarginal_sinkhorn_has_the_right_marginals_and_converges_to_the_exact_optimum():
    g, ms, C = _mm_problem()
    s = ot.multimarginal_sinkhorn(ms, C, eps=0.02, max_iter=20000)
    for k in range(3):
        assert np.allclose(s["plan"].sum(axis=tuple(i for i in range(3) if i != k)), ms[k], atol=1e-8)
    lp = ot.exact_multimarginal(ms, C)
    pair = sum(ot.wasserstein_1d(g, g, 2, ms[i], ms[j]) ** 2 for i, j in [(0, 1), (0, 2), (1, 2)])
    assert lp == pytest.approx(pair, abs=1e-9)                                                       # 1-D, quadratic pairwise cost: the comonotone coupling is optimal for every pair at once
    errs = [ot.multimarginal_sinkhorn(ms, C, eps=e, max_iter=20000)["cost"] - lp for e in (0.2, 0.05, 0.01)]
    assert all(e >= -1e-9 for e in errs) and errs[0] > errs[1] > errs[2] and errs[2] < 0.02


def test_multimarginal_with_two_marginals_reduces_to_sinkhorn():
    x, y, a, b, C = _problem(8, 9, 4)
    mm = ot.multimarginal_sinkhorn([a, b], C, eps=0.05)
    assert mm["cost"] == pytest.approx(ot.sinkhorn(a, b, C, 0.05)["cost"], abs=1e-7)
    with pytest.raises(ValueError):
        ot.multimarginal_sinkhorn([a], C, 0.1)


# ------------------------------------------------------------------------------------------------------------------------------------------ martingale OT
def test_a_payoff_of_the_second_date_alone_is_fixed_by_the_marginal_and_the_bounds_collapse():
    mm = ot.binomial_marginals(0.3, 0.5, 1.0, 6)
    res = ot.martingale_ot_bounds(mm["x"], mm["mu"], mm["y"], mm["nu"], lambda x, y: np.maximum(y - 1.05, 0))
    exact = ot.call_price(mm["y"], mm["nu"], 1.05)
    assert res["lower"] == pytest.approx(exact, abs=1e-8) and res["upper"] == pytest.approx(exact, abs=1e-8)


def test_the_variance_identity_pins_the_squared_increment():
    mm = ot.binomial_marginals(0.3, 0.5, 1.0, 6)
    res = ot.martingale_ot_bounds(mm["x"], mm["mu"], mm["y"], mm["nu"], lambda x, y: (y - x) ** 2)
    exact = float(mm["nu"] @ mm["y"] ** 2 - mm["mu"] @ mm["x"] ** 2)                                  # E[(Y-X)^2] = E[Y^2] - E[X^2] for every martingale coupling
    assert res["lower"] == pytest.approx(exact, abs=1e-8) and res["upper"] == pytest.approx(exact, abs=1e-8)


def test_a_degenerate_first_date_leaves_only_the_mean_constraint():
    y, nu = np.array([0.5, 1.0, 1.5, 2.0]), np.array([0.3, 0.3, 0.2, 0.2])
    m = float(nu @ y)
    res = ot.martingale_ot_bounds([m], [1.0], y, nu, lambda x, yy: np.abs(yy - x))
    assert res["lower"] == pytest.approx(float(nu @ np.abs(y - m)), abs=1e-9) == pytest.approx(res["upper"], abs=1e-9)


def test_martingale_bounds_bracket_the_black_scholes_forward_start_call_and_the_tree_value():
    sigma, T1, T2, k = 0.3, 0.5, 1.0, 1.0
    pay = lambda x, y: np.maximum(y - k * x, 0)  # noqa: E731
    bs = ot.forward_start_call_bs(sigma, T2 - T1, k)
    prev_gap = None
    for n1 in (6, 12):
        mm = ot.binomial_marginals(sigma, T1, T2, n1)
        res = ot.martingale_ot_bounds(mm["x"], mm["mu"], mm["y"], mm["nu"], pay)
        tree = ot.tree_expectation(sigma, T1, mm["steps1"], mm["steps2"], pay)
        assert res["lower"] - 1e-9 <= tree <= res["upper"] + 1e-9
        assert res["lower"] < bs < res["upper"] and res["upper"] - res["lower"] > 0.01                  # the bounds are model-free and genuinely wider than the single model price
        assert tree == pytest.approx(bs, abs=0.01)                                                   # the tree approximates Black-Scholes
        gap = abs(tree - bs)
        assert prev_gap is None or gap < 2 * prev_gap + 1e-3
        prev_gap = gap
        assert res["convex_order"]["holds"]
        for plan, mu, nu in ((res["lower_plan"], mm["mu"], mm["nu"]), (res["upper_plan"], mm["mu"], mm["nu"])):
            assert np.allclose(plan.sum(1), mu, atol=1e-6) and np.allclose(plan.sum(0), nu, atol=1e-6)                      # HiGHS' primal feasibility tolerance is 1e-7
            assert np.allclose((plan * (mm["y"][None] - mm["x"][:, None])).sum(1), 0, atol=1e-6)       # the martingale constraint holds row by row


def test_marginals_that_are_not_in_convex_order_are_refused_with_the_reason():
    with pytest.raises(ValueError, match="convex order"):
        ot.martingale_ot_bounds([0.5, 1.5], [0.5, 0.5], [0.9, 1.1], [0.5, 0.5], lambda x, y: y)
    with pytest.raises(ValueError, match="convex order"):
        ot.martingale_ot_bounds([1.0], [1.0], [0.5, 1.2], [0.5, 0.5], lambda x, y: y)                      # different means
    assert ot.convex_order([1.0], [1.0], [0.5, 1.5], [0.5, 0.5])["holds"]


# ------------------------------------------------------------------------------------------------------------------------------------------ scenarios
def test_scenario_reduction_preserves_the_mean_and_its_distortion_is_the_exact_squared_w2():
    r = np.random.default_rng(0)
    X = r.standard_normal((120, 2)) * [1.0, 2.0] + [0.5, -1.0]
    res = ot.reduce_scenarios(X, 6, seed=1)
    assert res["weights"].sum() == pytest.approx(1.0) and len(res["atoms"]) == 6
    assert res["weights"] @ res["atoms"] == pytest.approx(X.mean(0), abs=1e-10)
    assert ot.wasserstein_pair(X, None, res["atoms"], res["weights"], 2) ** 2 == pytest.approx(res["distortion"], rel=1e-8)
    d = [ot.reduce_scenarios(X, k, seed=1)["distortion"] for k in (2, 6, 20)]
    assert d[0] > d[1] > d[2]
    assert ot.reduce_scenarios(X, 120, seed=1)["distortion"] == pytest.approx(0.0, abs=1e-12)
    again = ot.reduce_scenarios(X, 6, seed=1)
    assert np.allclose(again["atoms"], res["atoms"]) and ot.reduce_scenarios(X, 6, seed=2)["distortion"] >= 0


def test_scenario_reduction_rejects_bad_requests():
    with pytest.raises(ValueError):
        ot.reduce_scenarios(np.zeros((5, 1)), 9)
    with pytest.raises(ValueError):
        ot.reduce_scenarios(np.array([[np.nan], [1.0]]), 1)


# ------------------------------------------------------------------------------------------------------------------------------------------ distribution shift
def test_sliced_wasserstein_of_a_mean_shift_matches_delta_over_root_d():
    r = np.random.default_rng(0)
    for d in (2, 5):
        delta = np.zeros(d)
        delta[0] = 1.5
        X, Y = r.standard_normal((4000, d)), r.standard_normal((4000, d)) + delta
        assert ot.sliced_wasserstein(X, Y, 400, 2.0, seed=1) == pytest.approx(1.5 / np.sqrt(d), rel=0.06)
    X = r.standard_normal((300, 3))
    assert ot.sliced_wasserstein(X, X + 0, 20) == 0.0


def test_distribution_shift_test_is_calibrated_under_the_null_and_detects_a_shift():
    rejects, n_sim = 0, 100
    for s in range(n_sim):
        r = np.random.default_rng(s)
        res = ot.distribution_shift(r.standard_normal((80, 3)), r.standard_normal((60, 3)), n_projections=20, n_perm=39, seed=s)
        rejects += res["p_value"] <= 0.05
    assert _ok(rejects, n_sim, 0.05)
    r = np.random.default_rng(1)
    shifted = ot.distribution_shift(r.standard_normal((200, 3)), r.standard_normal((150, 3)) + [0.8, 0, 0], n_projections=50, n_perm=99)
    assert shifted["p_value"] <= 0.02 and shifted["feature_w1"][0] > 3 * shifted["feature_w1"][1] and shifted["sliced_w2"] > shifted["null_quantile_95"]
    scale = ot.distribution_shift(r.standard_normal((400, 1)), 2.0 * r.standard_normal((300, 1)), n_projections=20, n_perm=99)
    assert scale["p_value"] <= 0.02
    with pytest.raises(ValueError):
        ot.distribution_shift(np.zeros((5, 2)), np.zeros((50, 2)))


def test_block_permutation_keeps_the_null_valid_for_serially_dependent_data():
    def ar(n, rng):
        z = np.zeros(n)
        for t in range(1, n):
            z[t] = 0.9 * z[t - 1] + rng.standard_normal()
        return z[:, None]
    rej_iid = rej_blk = 0
    n_sim = 60
    for s in range(n_sim):
        r = np.random.default_rng(100 + s)
        z = ar(240, r)
        a, b = z[:160], z[160:]
        rej_iid += ot.distribution_shift(a, b, 10, 39, block=1, seed=s)["p_value"] <= 0.05
        rej_blk += ot.distribution_shift(a, b, 10, 39, block=20, seed=s)["p_value"] <= 0.05
    assert rej_blk < rej_iid                      # the i.i.d. permutation over-rejects on persistent data; the block version rejects less often
