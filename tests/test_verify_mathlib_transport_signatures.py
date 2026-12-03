"""Independent verification (adversarial) of src/mathlib/transport.py and src/mathlib/signatures.py against references written here: scipy, a hand-built linear programme, a dictionary-based tensor algebra,
explicit iterated-integral formulas, the Baker-Campbell-Hausdorff expansion and closed forms for Gaussians / fractional Brownian motion."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import linprog
from scipy.stats import norm, wasserstein_distance

from src.mathlib import signatures as sg
from src.mathlib import transport as tr


def _lp_cost(a, b, C):
    n, m = C.shape
    A = np.zeros((n + m, n * m))
    for i in range(n):
        A[i, i * m:(i + 1) * m] = 1
    for j in range(m):
        A[n + j, j::m] = 1
    return linprog(C.ravel(), A_eq=A, b_eq=np.r_[a, b], bounds=(0, None), method="highs").fun


# ---------------------------------------------------------------------------------------------------------------------------------------------- optimal transport
def test_weighted_one_dimensional_wasserstein_matches_scipy_and_a_hand_built_lp_for_several_orders_including_zero_weights():
    r = np.random.default_rng(0)
    for _ in range(6):
        u, v = r.standard_normal(7), 2 * r.standard_normal(11) + 1
        wu, wv = r.random(7), r.random(11)
        assert tr.wasserstein_1d(u, v, 1, wu, wv) == pytest.approx(wasserstein_distance(u, v, wu, wv), abs=1e-12)
    for p in (1.5, 2.0, 3.0):
        u, v = r.standard_normal(9), 2 * r.standard_normal(6) + 1
        wu, wv = r.random(9), r.random(6)
        ref = _lp_cost(wu / wu.sum(), wv / wv.sum(), np.abs(u[:, None] - v[None]) ** p) ** (1 / p)
        assert tr.wasserstein_1d(u, v, p, wu, wv) == pytest.approx(ref, rel=1e-9)
    assert tr.wasserstein_1d([0, 1, 2], [0, 1], 2, [1, 0, 1], [1, 1]) == pytest.approx(math.sqrt(0.5), abs=1e-12)    # the atom at 1 carries no mass
    with pytest.raises(ValueError):
        tr.wasserstein_1d([0.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError):
        tr.wasserstein_1d([0.0, 1.0], [1.0, 2.0], p=0.5)


def test_sinkhorn_converges_to_the_lp_optimum_has_exact_marginals_and_equal_primal_and_dual_values():
    r = np.random.default_rng(1)
    n = 12
    x, y = r.standard_normal(n), r.standard_normal(n) + 1
    C = (x[:, None] - y[None]) ** 2
    a, b = r.random(n), r.random(n)
    a, b = a / a.sum(), b / b.sum()
    lp = _lp_cost(a, b, C)
    gaps = []
    for eps in (1.0, 0.3, 0.1, 0.03):
        s = tr.sinkhorn(a, b, C, eps)
        assert s["converged"] and np.abs(s["plan"].sum(0) - b).sum() < 1e-9 and np.abs(s["plan"].sum(1) - a).sum() < 1e-9
        assert s["reg_cost"] == pytest.approx(s["dual"], abs=1e-8)
        assert s["cost"] >= lp - 1e-9                                                       # a feasible plan cannot beat the optimum
        gaps.append(s["cost"] - lp)
    assert all(g1 > g2 for g1, g2 in zip(gaps, gaps[1:])) and gaps[-1] < 0.01 * lp          # monotone convergence as eps -> 0


def test_sinkhorn_handles_zero_weight_atoms_and_never_reports_convergence_when_the_marginals_are_violated():
    a = np.array([0.5, 0.0, 0.5]); b = np.array([0.25, 0.75])
    C = np.array([[0.0, 5.0], [3.0, 2.0], [5.0, 0.0]])
    s = tr.sinkhorn(a, b, C, 0.01)
    assert s["converged"] and np.all(np.isfinite(s["plan"])) and s["plan"][1].sum() == pytest.approx(0.0, abs=1e-12)
    assert np.abs(s["plan"].sum(0) - b).sum() < 1e-8 and s["cost"] == pytest.approx(_lp_cost(a, b, C), abs=0.02)
    hard = tr.sinkhorn(a, b, np.array([[0.0, 1e4], [3.0, 2.0], [1e4, 0.0]]), 0.01)                  # exp(-1e6) underflows: the plan cannot meet the marginals in double precision
    assert np.all(np.isfinite(hard["plan"])) and (hard["converged"] or hard["marginal_error"] > 1e-6)   # ... and the result must say so rather than pretend


def test_gaussian_barycentre_has_the_weighted_mean_and_sd_and_the_entropic_one_approaches_it_as_eps_shrinks():
    r = np.random.default_rng(2)
    s1, s2 = r.normal(-2, .5, 20000), r.normal(3, 1.5, 20000)
    b = tr.barycenter_1d([s1, s2], [0.3, 0.7])
    assert b["mean"] == pytest.approx(0.3 * -2 + 0.7 * 3, abs=0.03) and b["sd"] == pytest.approx(0.3 * 0.5 + 0.7 * 1.5, abs=0.03)
    g = np.linspace(-6, 8, 140)
    C = (g[:, None] - g[None]) ** 2
    H = np.vstack([norm.pdf(g, -2, .5), norm.pdf(g, 3, 1.5)])
    sds = []
    for eps in (0.2, 0.05, 0.02):
        p = tr.sinkhorn_barycenter(H, C, eps, [0.3, 0.7], n_iter=3000)["barycenter"]
        m = (g * p).sum()
        sds.append(np.sqrt(((g - m) ** 2 * p).sum()))
        assert m == pytest.approx(1.5, abs=0.02)
    assert sds[0] > sds[1] > sds[2] > 1.2 - 0.01 and sds[2] == pytest.approx(1.2, abs=0.03)       # the entropic blur adds variance and shrinks with eps


def _independent_mot_bounds(x, mu, y, nu, payoff):
    n, m = len(x), len(y)
    rows, rhs = [], []
    for i in range(n):
        z = np.zeros((n, m)); z[i] = 1; rows.append(z.ravel()); rhs.append(mu[i])
    for j in range(m):
        z = np.zeros((n, m)); z[:, j] = 1; rows.append(z.ravel()); rhs.append(nu[j])
    for i in range(n):
        z = np.zeros((n, m)); z[i] = y - x[i]; rows.append(z.ravel()); rhs.append(0.0)
    c = payoff(x[:, None], y[None]).ravel()
    lo = linprog(c, A_eq=np.array(rows), b_eq=rhs, bounds=(0, None), method="highs").fun
    hi = -linprog(-c, A_eq=np.array(rows), b_eq=rhs, bounds=(0, None), method="highs").fun
    return lo, hi


def test_martingale_ot_bounds_equal_an_independent_lp_bracket_the_tree_and_black_scholes_and_refuse_non_convex_order():
    mm = tr.binomial_marginals(0.3, 1.0, 2.0, 6, 12)
    pay = lambda X, Y: np.maximum(Y - X, 0.0)  # noqa: E731
    res = tr.martingale_ot_bounds(mm["x"], mm["mu"], mm["y"], mm["nu"], pay)
    lo, hi = _independent_mot_bounds(mm["x"], mm["mu"], mm["y"], mm["nu"], pay)
    assert res["lower"] == pytest.approx(lo, abs=1e-9) and res["upper"] == pytest.approx(hi, abs=1e-9)
    tree = tr.tree_expectation(0.3, 1.0, 6, 12, pay)
    assert lo - 1e-9 <= tree <= hi + 1e-9
    bs = tr.forward_start_call_bs(0.3, 1.0, 1.0)                                                  # (S2 - S1)^+ with tau = 1: verified by Monte Carlo below
    r = np.random.default_rng(0)
    S1 = np.exp(-0.045 + 0.3 * r.standard_normal(1_000_000)); S2 = S1 * np.exp(-0.045 + 0.3 * r.standard_normal(1_000_000))
    mc = np.maximum(S2 - S1, 0).mean()
    assert bs == pytest.approx(mc, abs=4 * np.maximum(S2 - S1, 0).std() / 1000)
    for P in (res["lower_plan"], res["upper_plan"]):                                         # constraints of the optimal plans
        assert np.allclose(P.sum(1), mm["mu"], atol=1e-9) and np.allclose(P.sum(0), mm["nu"], atol=1e-9) and np.allclose(P @ mm["y"], mm["mu"] * mm["x"], atol=1e-9)
    with pytest.raises(ValueError, match="convex order"):
        tr.martingale_ot_bounds([0.9, 1.1], [0.5, 0.5], [0.95, 1.05], [0.5, 0.5], pay)      # the second marginal is less dispersed than the first
    with pytest.raises(ValueError):
        tr.martingale_ot_bounds([1.0], [1.0], [0.9, 1.2], [0.5, 0.5], pay)                  # means differ


def test_multimarginal_lp_equals_the_pairwise_w2_sum_in_one_dimension_and_an_independent_lp_and_the_entropic_cost_converges():
    r = np.random.default_rng(0)
    n = 6
    xs = [np.sort(r.standard_normal(n)) * s + m for s, m in ((1, 0), (2, 1), (0.5, -1))]
    C = np.zeros((n, n, n))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        C = C + (xs[i].reshape([-1 if k == i else 1 for k in range(3)]) - xs[j].reshape([-1 if k == j else 1 for k in range(3)])) ** 2
    eq = [np.full(n, 1 / n)] * 3
    lp = tr.exact_multimarginal(eq, C)
    assert lp == pytest.approx(sum(tr.wasserstein_1d(xs[i], xs[j], 2) ** 2 for i, j in ((0, 1), (0, 2), (1, 2))), abs=1e-9)    # comonotone coupling is optimal for this cost
    w = [r.dirichlet(np.ones(n)) for _ in range(3)]
    idx = np.indices(C.shape).reshape(3, -1)
    A_eq = np.array([(idx[k] == a) for k in range(3) for a in range(n)], float)
    assert tr.exact_multimarginal(w, C) == pytest.approx(linprog(C.ravel(), A_eq=A_eq, b_eq=np.concatenate(w), bounds=(0, None), method="highs").fun, abs=1e-9)
    costs = [tr.multimarginal_sinkhorn(eq, C, eps)["cost"] for eps in (0.5, 0.1, 0.02)]
    assert costs[0] > costs[1] > costs[2] >= lp - 1e-3 and costs[2] - lp < 0.01 * lp
    assert tr.multimarginal_sinkhorn(eq, C, 0.5)["marginal_error"] < 1e-8


def test_scenario_reduction_preserves_the_mean_and_its_distortion_is_the_squared_w2_distance_to_the_original():
    r = np.random.default_rng(3)
    X = np.vstack([r.normal(0, 1, (120, 2)), r.normal(4, 0.5, (80, 2))])
    red = tr.reduce_scenarios(X, 6, seed=0)
    assert np.allclose(red["weights"] @ red["atoms"], X.mean(0), atol=1e-12) and red["weights"].sum() == pytest.approx(1.0)
    w2 = tr.wasserstein_pair(X, np.full(len(X), 1 / len(X)), red["atoms"], red["weights"], 2.0)
    assert w2 ** 2 == pytest.approx(red["distortion"], rel=1e-6)


def test_sliced_wasserstein_of_a_mean_shift_matches_delta_over_sqrt_d_and_distribution_shift_is_calibrated_under_the_null():
    r = np.random.default_rng(4)
    d = 5
    X, Y = r.standard_normal((4000, d)), r.standard_normal((4000, d)) + np.array([1, 1, 0, 0, 0.])
    assert tr.sliced_wasserstein(X, Y, 1000) == pytest.approx(np.sqrt(2) / np.sqrt(d), rel=0.05)
    ps = [tr.distribution_shift(r.standard_normal((60, 2)), r.standard_normal((60, 2)), n_projections=20, n_perm=39, seed=s)["p_value"] for s in range(60)]
    assert np.mean(np.array(ps) <= 0.1) < 0.2                                                # nominal 10 %; 60 replications: generous but would catch a gross over-rejection
    shift = tr.distribution_shift(r.standard_normal((200, 2)), r.standard_normal((200, 2)) + 1.0, n_projections=30, n_perm=49)
    assert shift["p_value"] <= 0.04


def test_exact_solvers_are_capped_and_garbage_weights_are_refused():
    with pytest.raises(ValueError):
        tr.exact_ot(None, None, np.zeros((201, 201)))
    with pytest.raises(ValueError):
        tr.sinkhorn([0.5, -0.5], [1.0], np.zeros((2, 1)), 1.0)
    with pytest.raises(ValueError):
        tr.sinkhorn([0.5, 0.5], [0.5, 0.5], np.zeros((2, 2)), 0.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------- signatures
def _word_mul(A, B, depth):
    out = {}
    for u, a in A.items():
        for v, b in B.items():
            if len(u) + len(v) <= depth:
                out[u + v] = out.get(u + v, 0.0) + a * b
    return out


def _word_exp(vec, depth):
    out = {(): 1.0}
    for k in range(1, depth + 1):
        for w in itertools.product(range(len(vec)), repeat=k):
            out[w] = float(np.prod([vec[i] for i in w])) / math.factorial(k)
    return out


def test_signature_and_log_signature_equal_an_independent_dictionary_tensor_algebra_to_machine_precision():
    r = np.random.default_rng(0)
    d, depth = 3, 4
    path = np.cumsum(r.standard_normal((6, d)), axis=0)
    S = {(): 1.0}
    for inc in np.diff(path, axis=0):
        S = _word_mul(S, _word_exp(inc, depth), depth)
    mine = sg.signature(path, depth)
    assert max(abs(mine[len(w)][w] - c) for w, c in S.items() if w) < 1e-12
    X = {w: c for w, c in S.items() if w}
    L, P = {}, dict(X)
    for n in range(1, depth + 1):
        for w, c in P.items():
            L[w] = L.get(w, 0.0) + (-1) ** (n + 1) / n * c
        P = _word_mul(P, X, depth)
    ls = sg.log_signature(path, depth)
    assert max(abs(ls["tensor"][len(w)][w] - c) for w, c in L.items()) < 1e-12 and ls["residual"] < 1e-10
    assert ls["dimension"] == [3, 3, 8, 18] and len(ls["words"]) == 32 and len(set(ls["words"])) == 32


def test_shuffle_product_identities_chen_concatenation_reversal_and_the_explicit_level_two_formula():
    r = np.random.default_rng(1)
    path = np.cumsum(r.standard_normal((7, 3)), axis=0)
    S = sg.signature(path, 4)

    def shuffles(u, v):
        if not u:
            return [v]
        if not v:
            return [u]
        return [(u[0],) + s for s in shuffles(u[1:], v)] + [(v[0],) + s for s in shuffles(u, v[1:])]
    for u, v in (((0,), (1,)), ((0,), (1, 2)), ((0, 1), (2, 0)), ((2,), (0, 1, 1))):
        lhs = S[len(u)][u] * S[len(v)][v]
        assert lhs == pytest.approx(sum(S[len(s)][s] for s in shuffles(u, v)), abs=1e-9)
    a, b = path[:4], path[3:]                                                              # concatenation at the shared point = tensor product (Chen)
    prod = sg.tensor_mul(sg.signature(a, 4), sg.signature(b, 4), 4)
    assert all(np.allclose(prod[k], S[k], atol=1e-9) for k in range(5))
    inv = sg.tensor_mul(S, sg.signature(path[::-1], 4), 4)
    assert all(np.abs(inv[k]).max() < 1e-9 for k in range(1, 5))
    p2 = np.cumsum(r.standard_normal((9, 2)), axis=0)
    dx = np.diff(p2, axis=0)
    s12 = sum(dx[i, 0] * dx[j, 1] for i in range(len(dx)) for j in range(i + 1, len(dx))) + 0.5 * (dx[:, 0] * dx[:, 1]).sum()
    assert sg.signature(p2, 2)[2][0, 1] == pytest.approx(s12, abs=1e-12)


def test_log_signature_of_two_segments_follows_the_baker_campbell_hausdorff_expansion_in_the_lyndon_basis():
    a, b = np.array([0.7, -0.4]), np.array([0.2, 0.9])
    ls = sg.log_signature(np.array([[0.0, 0.0], a, a + b]), 3)
    coord = dict(zip(ls["words"], ls["coordinates"]))
    c = a[0] * b[1] - a[1] * b[0]
    assert coord[(0,)] == pytest.approx(a[0] + b[0]) and coord[(1,)] == pytest.approx(a[1] + b[1])
    assert coord[(0, 1)] == pytest.approx(0.5 * c, abs=1e-12)                                 # (1/2)[a, b]
    assert coord[(0, 0, 1)] == pytest.approx(c * (a[0] - b[0]) / 12, abs=1e-12)               # (1/12)([a,[a,b]] + [b,[b,a]]) in the basis [e0,[e0,e1]], [[e0,e1],e1]
    assert coord[(0, 1, 1)] == pytest.approx(-c * (a[1] - b[1]) / 12, abs=1e-12)


def test_lead_lag_levy_area_equals_half_the_realised_quadratic_variation_and_the_path_has_the_stated_shape():
    x = np.cumsum(np.random.default_rng(2).standard_normal(40))
    ll = sg.lead_lag(x)
    assert ll.shape == (2 * 39 + 1, 2)
    assert sg.levy_area(ll) == pytest.approx(0.5 * np.sum(np.diff(x) ** 2), rel=1e-12)
    assert np.allclose(ll[0], [x[0], x[0]]) and np.allclose(ll[-1], [x[-1], x[-1]])
    assert np.allclose(ll[1::2, 0], x[1:]) and np.allclose(ll[1::2, 1], x[:-1])             # the lead copy moves first: (x_{i+1}, x_i) after each odd step


def test_signature_kernel_pde_converges_to_the_truncated_sum_second_order_faster_and_gram_matrix_is_psd():
    r = np.random.default_rng(3)
    x = np.cumsum(0.15 * r.standard_normal((6, 2)), axis=0); y = np.cumsum(0.15 * r.standard_normal((5, 2)), axis=0)
    ex = sg.signature_kernel_truncated(x, y, 6)
    e1 = [abs(sg.signature_kernel_pde(x, y, m, 1) - ex) for m in (2, 8)]
    e2 = [abs(sg.signature_kernel_pde(x, y, m, 2) - ex) for m in (2, 8)]
    assert e2[1] < 1e-5 and e2[1] < e1[1] and e1[1] < e1[0]
    G = sg.signature_kernel_gram([np.cumsum(0.2 * r.standard_normal((6, 2)), axis=0) for _ in range(8)], 4)
    assert np.allclose(G, G.T) and np.linalg.eigvalsh(G).min() > -1e-10


def test_signature_features_depend_on_observation_times_only_through_the_time_channel_and_not_on_inserted_collinear_points():
    r = np.random.default_rng(4)
    v = np.cumsum(r.standard_normal((10, 1)), axis=0); t = np.sort(r.uniform(0, 5, 10))
    f0 = sg.signature_features(v, t, 3, time_channel=False, base_point=False)["features"]
    f1 = sg.signature_features(v, np.linspace(0, 1, 10), 3, time_channel=False, base_point=False)["features"]
    assert np.allclose(f0, f1)                                                              # without a clock channel the sampling times are invisible
    ft = sg.signature_features(v, t, 3)["features"]
    assert not np.allclose(ft, sg.signature_features(v, np.linspace(0, 5, 10), 3)["features"])
    mid = np.vstack([v[:1], 0.5 * (v[0] + v[1]), v[1:]])
    assert np.allclose(sg.signature(v, 3)[2], sg.signature(mid, 3)[2])                        # reparametrisation invariance


def test_cde_midpoint_solver_is_second_order_for_a_linear_vector_field():
    A = np.array([[0.0, 1.0], [-1.0, -0.2]])
    G = lambda z: (z @ A.T)[..., None]  # noqa: E731    dz = A z dX with a scalar control: F(z) has shape (..., H, C) = (..., 2, 1)
    X = np.array([[0.0], [0.7]])
    z0 = np.array([1.0, 0.5])
    exact = expm(A * 0.7) @ z0
    errs = [np.abs(sg.cde_solve(G, z0, X, substeps=k) - exact).max() for k in (4, 8, 16)]
    assert errs[0] / errs[1] == pytest.approx(4, rel=0.15) and errs[1] / errs[2] == pytest.approx(4, rel=0.15)


def test_fractional_brownian_motion_has_the_stated_increment_variance_and_the_hurst_scaling_estimator_is_nearly_unbiased():
    H, n = 0.3, 64
    B = sg.fbm_cholesky(H, n, 1.0, seed=1, n_paths=500)
    t = np.arange(n + 1) / n
    for s, u in ((5, 6), (10, 30), (0, 64)):
        var = np.var(B[:, u] - B[:, s])
        assert var == pytest.approx((t[u] - t[s]) ** (2 * H), rel=0.2)
    for H in (0.1, 0.5, 0.7):
        est = [sg.hurst_scaling(sg.fbm_cholesky(H, 500, 1.0, seed=s)[0], 2.0, 20)["H"] for s in range(20)]
        assert abs(np.mean(est) - H) < 0.03
    with pytest.raises(ValueError):
        sg.fbm_cholesky(1.0, 100)
    with pytest.raises(ValueError):
        sg.hurst_scaling(np.arange(10.0), max_lag=20)


def test_signature_input_validation_and_caps():
    with pytest.raises(ValueError):
        sg.signature([[0.0, 0.0]], 2)
    with pytest.raises(ValueError):
        sg.signature(np.zeros((5, 7)), 2)
    with pytest.raises(ValueError):
        sg.signature(np.zeros((5, 2)), 7)
    with pytest.raises(ValueError):
        sg.signature(np.zeros((5, 2)), 2.5)
    with pytest.raises(ValueError):
        sg.signature([[0, 0], [np.nan, 1]], 2)


@pytest.mark.xfail(strict=True, raises=IndexError, reason="DEFECT (low): multimarginal_sinkhorn with more marginals than cost-tensor axes raises IndexError (from cost.shape[i]) instead of the intended ValueError, "
                   "because the marginals are validated before the count is compared with cost.ndim.")
def test_multimarginal_sinkhorn_reports_a_marginal_count_mismatch_as_a_value_error():
    with pytest.raises(ValueError):
        tr.multimarginal_sinkhorn([[0.5, 0.5]] * 3, np.zeros((2, 2)), 0.1)
