"""Path signatures (src/mathlib/signatures.py): Chen's identity, straight-line closed form, shuffle identities, invariances, log-signature in the Lyndon basis (Witt dimensions, Lie membership, round trip),
lead-lag, truncated and Goursat-PDE signature kernels, signature regression on synthetic path-dependent targets, controlled differential equations (against matrix exponentials) and rough-volatility tools."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from src.mathlib import signatures as sg


def _walk(n, d, seed, scale=1.0):
    return np.cumsum(np.random.default_rng(seed).standard_normal((n, d)) * scale, axis=0)


# ------------------------------------------------------------------------------------------------------------------------------------------ signature
def test_the_signature_of_a_straight_line_is_the_tensor_exponential_of_its_increment():
    v = np.array([0.7, -1.2, 0.4])
    S = sg.signature(np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0] + v]), 4)
    for k in range(1, 5):
        expected = np.array(1.0)
        for _ in range(k):
            expected = np.multiply.outer(expected, v)
        assert np.allclose(S[k], expected / float(np.prod(np.arange(1, k + 1))), atol=1e-14)


def test_chens_identity_the_signature_of_a_concatenation_is_the_tensor_product():
    x, y = _walk(7, 2, 1), _walk(6, 2, 2)
    joined = np.vstack([x, x[-1] + (y[1:] - y[0])])
    lhs = sg.signature(joined, 4)
    rhs = sg.tensor_mul(sg.signature(x, 4), sg.signature(y, 4), 4)
    for a, b in zip(lhs, rhs):
        assert np.allclose(a, b, atol=1e-10)


def test_level_one_is_the_increment_and_level_two_has_the_area_decomposition():
    x = _walk(9, 2, 3)
    S = sg.signature(x, 3)
    assert np.allclose(S[1], x[-1] - x[0])
    assert np.allclose(S[2] + S[2].T, np.outer(S[1], S[1]))                                      # symmetric part of level 2 is half the square of the increment (shuffle identity at level (1,1))
    assert sg.levy_area(x) == pytest.approx(0.5 * (S[2][0, 1] - S[2][1, 0]))


def test_shuffle_product_identities_at_low_depth():
    S = sg.signature(_walk(10, 3, 4), 3)
    for i in range(3):
        for j in range(3):
            assert S[1][i] * S[1][j] == pytest.approx(S[2][i, j] + S[2][j, i], abs=1e-12)           # S^i S^j = S^{ij} + S^{ji}
            for k in range(3):
                assert S[1][i] * S[2][j, k] == pytest.approx(S[3][i, j, k] + S[3][j, i, k] + S[3][j, k, i], abs=1e-12)     # S^i S^{jk} = S^{ijk} + S^{jik} + S^{jki}


def test_invariances_translation_reparametrisation_and_reversal():
    x = _walk(8, 2, 5)
    S = sg.signature(x, 4)
    shifted = sg.signature(x + [5.0, -3.0], 4)
    assert all(np.allclose(a, b) for a, b in zip(S, shifted))
    refined = np.vstack([np.vstack([x[i], 0.3 * x[i] + 0.7 * x[i + 1]]) for i in range(len(x) - 1)] + [x[-1:]])      # extra points on every segment
    assert all(np.allclose(a, b, atol=1e-12) for a, b in zip(S, sg.signature(refined, 4)))
    inverse = sg.tensor_mul(S, sg.signature(x[::-1], 4), 4)                                      # the reversed path has the inverse signature
    assert np.allclose(inverse[0], 1) and all(np.allclose(l, 0, atol=1e-10) for l in inverse[1:])


def test_signature_rejects_bad_input():
    with pytest.raises(ValueError):
        sg.signature([[0.0, 0.0]], 2)
    with pytest.raises(ValueError):
        sg.signature(np.zeros((5, 2)), 9)
    with pytest.raises(ValueError):
        sg.signature(np.array([[0.0], [np.nan]]), 2)


# ------------------------------------------------------------------------------------------------------------------------------------------ log-signature
def test_lyndon_words_and_witt_dimensions():
    assert [len([w for w in sg.lyndon_words(2, 4) if len(w) == n]) for n in range(1, 5)] == [2, 1, 2, 3]
    assert [len([w for w in sg.lyndon_words(3, 4) if len(w) == n]) for n in range(1, 5)] == [3, 3, 8, 18]
    assert [sg.witt_dimension(2, n) for n in range(1, 7)] == [2, 1, 2, 3, 6, 9]


def test_log_signature_is_a_lie_element_with_witt_many_coordinates():
    for d, dims in ((2, [2, 1, 2, 3]), (3, [3, 3, 8, 18])):
        ls = sg.log_signature(_walk(10, d, d), 4)
        assert ls["dimension"] == dims and len(ls["coordinates"]) == sum(dims) and ls["residual"] < 1e-9
    L = sg.log_signature(_walk(10, 2, 7), 3)["tensor"]
    assert np.allclose(L[2] + L[2].T, 0, atol=1e-12)                                              # level 2 of a log-signature is antisymmetric: it is the Levy area


def test_log_signature_of_a_line_is_its_increment_and_exp_log_round_trips():
    line = np.array([[0.0, 0.0], [1.0, 2.0]])
    ls = sg.log_signature(line, 4)
    assert np.allclose(ls["tensor"][1], [1.0, 2.0]) and all(np.allclose(l, 0, atol=1e-12) for l in ls["tensor"][2:])
    x = _walk(9, 2, 8, 0.5)
    S = sg.signature(x, 4)
    back = sg.tensor_exp_element(sg.log_signature(x, 4)["tensor"], 4)
    assert all(np.allclose(a, b, atol=1e-10) for a, b in zip(S, back))
    area = sg.log_signature(x, 2)
    assert area["coordinates"][area["words"].index((0, 1))] == pytest.approx(sg.levy_area(x), abs=1e-10)     # [e0, e1] has tensor coordinate +1 at (0,1) and -1 at (1,0): its coefficient is the Levy area


# ------------------------------------------------------------------------------------------------------------------------------------------ lead-lag, features
def test_the_levy_area_of_the_lead_lag_path_is_half_the_quadratic_variation():
    x = _walk(25, 1, 9)
    ll = sg.lead_lag(x)
    assert ll.shape == (2 * 24 + 1, 2)
    assert abs(sg.levy_area(ll)) == pytest.approx(0.5 * np.sum(np.diff(x[:, 0]) ** 2), rel=1e-12)
    assert np.allclose(sg.signature(ll, 1)[1], [x[-1, 0] - x[0, 0]] * 2)


def test_features_are_invariant_to_inserting_points_on_segments_even_with_irregular_times():
    r = np.random.default_rng(0)
    t = np.sort(r.uniform(0, 1, 12))
    x = r.standard_normal((12, 2))
    f0 = sg.signature_features(x, t, 3)
    tt, xx = [t[0]], [x[0]]
    for i in range(11):
        lam = r.uniform(0.2, 0.8)
        tt += [t[i] * (1 - lam) + t[i + 1] * lam, t[i + 1]]
        xx += [x[i] * (1 - lam) + x[i + 1] * lam, x[i + 1]]
    f1 = sg.signature_features(np.array(xx), np.array(tt), 3)
    assert np.allclose(f0["features"], f1["features"], atol=1e-10) and len(f0["names"]) == len(f0["features"]) == 3 + 9 + 27
    no_time = sg.signature_features(x, t, 2, time_channel=False)
    other = sg.signature_features(x, np.cumsum(r.uniform(0.5, 2, 12)), 2, time_channel=False)
    assert np.allclose(no_time["features"], other["features"])                                  # without a time channel the sampling times do not matter
    assert not np.allclose(sg.signature_features(x, t, 2)["features"], sg.signature_features(x, np.linspace(0, 1, 12), 2)["features"])
    with pytest.raises(ValueError):
        sg.signature_features(x, np.arange(12.0)[::-1], 2)


# ------------------------------------------------------------------------------------------------------------------------------------------ kernels
def test_the_truncated_kernel_is_an_inner_product_psd_and_converges_with_depth():
    paths = [_walk(6, 2, s, 0.3) for s in range(6)]
    a, b = paths[0], paths[1]
    f = lambda p, d: np.concatenate([[1.0], sg.flatten(sg.signature(p, d))])  # noqa: E731
    assert sg.signature_kernel_truncated(a, b, 5) == pytest.approx(f(a, 5) @ f(b, 5))
    assert sg.signature_kernel_truncated(a, b, 4) == pytest.approx(sg.signature_kernel_truncated(b, a, 4))
    G = sg.signature_kernel_gram(paths, 5)
    assert np.allclose(G, G.T) and np.linalg.eigvalsh(G).min() > -1e-10
    deltas = [abs(sg.signature_kernel_truncated(a, b, d + 1) - sg.signature_kernel_truncated(a, b, d)) for d in (1, 2, 3, 4, 5)]
    assert all(deltas[i + 1] < deltas[i] for i in range(4)) and deltas[-1] < 1e-3


def test_the_goursat_pde_solution_converges_to_the_truncated_signature_kernel():
    a, b = _walk(6, 2, 11, 0.3), _walk(5, 2, 12, 0.3)
    exact = sg.signature_kernel_truncated(a, b, 6)
    e1 = [abs(sg.signature_kernel_pde(a, b, m, 1) - exact) for m in (1, 4, 16)]
    e2 = [abs(sg.signature_kernel_pde(a, b, m, 2) - exact) for m in (1, 2, 4, 8)]
    assert e1[0] > e1[1] > e1[2] and e1[2] < 0.05                                                   # first order: converges slowly
    assert e2[3] < 2e-3 and e2[3] < e2[0] and e2[3] < e1[2]                                         # the second-order scheme is much more accurate
    assert sg.signature_kernel_pde(a, a, 8, 2) >= 1.0                                                # k(x,x) >= 1 (a sum of squares including level 0)
    with pytest.raises(ValueError):
        sg.signature_kernel_pde(a, _walk(5, 3, 1), 2)


# ------------------------------------------------------------------------------------------------------------------------------------------ regression
@pytest.mark.parametrize("target, floor", [("levy_area", 0.999), ("integral", 0.999), ("quadratic_variation", 0.999), ("max", 0.9)])
def test_signature_regression_learns_path_dependent_targets_that_the_end_point_cannot(target, floor):
    res = sg.signature_regression(target, n_train=300, n_test=300, length=24, depth=3, seed=1)
    assert res["synthetic"] and res["r2_signature"] > floor and res["r2_signature"] > res["r2_end_point"] + 0.05
    assert abs(res["r2_mean_forecast"]) < 0.05


def test_the_dataset_targets_have_the_stated_definitions():
    paths, t, y = sg.make_path_dataset(5, 20, "integral", 0)
    assert y[0] == pytest.approx(float(np.sum(0.5 * (paths[0, 1:, 0] + paths[0, :-1, 0]) * np.diff(t))))
    _, _, ymax = sg.make_path_dataset(5, 20, "max", 0)
    assert np.all(ymax >= 0)
    with pytest.raises(ValueError):
        sg.make_path_dataset(5, 20, "nope")


# ------------------------------------------------------------------------------------------------------------------------------------------ controlled differential equations
def test_the_cde_solver_converges_to_the_product_of_matrix_exponentials_for_a_linear_field():
    r = np.random.default_rng(0)
    A = r.standard_normal((2, 3, 3)) * 0.4                                                          # dz = (A_0 dX^0 + A_1 dX^1) z
    X = np.cumsum(r.standard_normal((6, 2)) * 0.5, axis=0)
    F = lambda z: np.stack([A[0] @ z, A[1] @ z], axis=-1)  # noqa: E731
    z0 = np.array([1.0, -0.5, 0.3])
    exact = z0.copy()
    for dx in np.diff(X, axis=0):
        exact = expm(A[0] * dx[0] + A[1] * dx[1]) @ exact
    errs = [np.abs(sg.cde_solve(F, z0, X, m) - exact).max() for m in (1, 2, 4, 8)]
    assert all(errs[i + 1] < errs[i] for i in range(3)) and errs[3] < 1e-3
    assert errs[1] < 0.35 * errs[0] and errs[2] < 0.35 * errs[1]                                    # second-order midpoint rule


@pytest.mark.skipif(not sg.HAS_TORCH, reason="PyTorch is not installed")
def test_a_neural_cde_learns_a_path_dependent_target_and_is_reproducible():
    res = sg.train_neural_cde("max", seed=0)
    assert res["synthetic"] and res["training_loss"][-1] < 0.5 * res["training_loss"][0]
    assert res["r2_neural_cde"] > res["r2_end_point"] and res["r2_neural_cde"] > 0.7
    again = sg.train_neural_cde("max", seed=0)
    assert again["r2_neural_cde"] == pytest.approx(res["r2_neural_cde"], abs=1e-12)


# ------------------------------------------------------------------------------------------------------------------------------------------ rough volatility
def test_fractional_brownian_motion_has_the_exact_increment_variance_and_h_half_is_brownian():
    for H in (0.2, 0.5, 0.8):
        B = sg.fbm_cholesky(H, 200, T=1.0, seed=3, n_paths=400)
        inc = B[:, 100] - B[:, 40]
        assert inc.var() == pytest.approx((60 / 200) ** (2 * H), rel=0.2)                          # Var(B_t - B_s) = |t-s|^(2H)
        assert B[:, 0].max() == 0.0
    W = sg.fbm_cholesky(0.5, 300, seed=1, n_paths=300)
    assert np.corrcoef(np.diff(W, axis=1)[:, 10], np.diff(W, axis=1)[:, 11])[0, 1] == pytest.approx(0.0, abs=0.12)    # independent increments


@pytest.mark.parametrize("H", [0.1, 0.3, 0.5, 0.7])
def test_the_scaling_estimator_recovers_the_hurst_exponent(H):
    B = sg.fbm_cholesky(H, 600, seed=5, n_paths=20)
    est = [sg.hurst_scaling(p, 2.0, 20)["H"] for p in B]
    assert np.mean(est) == pytest.approx(H, abs=0.03)
    assert sg.hurst_scaling(B[0], 1.0, 20)["H"] == pytest.approx(H, abs=0.12)


def test_rough_volatility_helpers_reject_bad_input():
    with pytest.raises(ValueError):
        sg.fbm_cholesky(1.2, 100)
    with pytest.raises(ValueError):
        sg.hurst_scaling(np.zeros(10), 2.0, 20)
