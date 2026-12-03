"""Independent verification (adversarial) of src/mathlib/dynamics.py and src/mathlib/topology.py: linear-system spectra, scikit-learn kernel ridge, the closed-form Gaussian MMD, and persistent homology
against a brute-force Z/2 reduction of the *full* boundary matrix (all simplices, written here) on random and tie-heavy point clouds."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from sklearn.kernel_ridge import KernelRidge

from src.mathlib import dynamics as dy
from src.mathlib import topology as tp


# ---------------------------------------------------------------------------------------------------------------------------------------------- DMD / Koopman
def _orbit(A, x0, m):
    X = np.zeros((len(x0), m + 1)); X[:, 0] = x0
    for k in range(m):
        X[:, k + 1] = A @ X[:, k]
    return X


def test_dmd_recovers_the_eigenvalues_continuous_exponents_and_the_extrapolation_of_a_linear_system():
    A = np.array([[0.9, -0.3, 0.0], [0.3, 0.9, 0.0], [0.0, 0.1, 0.5]])
    X = _orbit(A, np.random.default_rng(0).standard_normal(3), 59)
    m = dy.dmd(X, dt=0.1)
    assert np.allclose(np.sort_complex(m["eigenvalues"]), np.sort_complex(np.linalg.eigvals(A)), atol=1e-10)
    assert np.allclose(np.sort_complex(m["omega"]), np.sort_complex(np.log(np.linalg.eigvals(A).astype(complex)) / 0.1), atol=1e-9)
    assert np.allclose(dy.dmd_forecast(m, 70), _orbit(A, X[:, 0], 70), atol=1e-9)
    assert np.allclose(m["growth_rate"], m["omega"].real) and np.allclose(m["frequency"], m["omega"].imag / (2 * np.pi))


def test_dmd_reports_only_the_excited_subspace_for_a_rank_deficient_orbit_and_refuses_garbage():
    X = _orbit(np.diag([0.5, 0.7, 0.9]), np.array([1.0, 0.0, 0.0]), 39)
    m = dy.dmd(X)
    assert m["rank"] == 1 and np.allclose(m["eigenvalues"], [0.5])
    with pytest.raises(ValueError):
        dy.dmd(np.ones((3, 2)))
    with pytest.raises(ValueError):
        dy.dmd(np.array([[1.0, np.nan, 2.0, 3.0]]))
    with pytest.raises(ValueError):
        dy.dmd(X, dt=0.0)
    with pytest.raises(ValueError):
        dy.dmd(np.zeros((3, 10)))


def test_measurement_noise_pulls_dmd_eigenvalues_towards_zero_the_documented_errors_in_variables_bias():
    A = np.array([[0.95, -0.2], [0.2, 0.95]])
    rho = np.abs(np.linalg.eigvals(A))[0]
    clean = _orbit(A, np.array([1.0, 0.0]), 400)
    noisy = clean + 0.1 * np.random.default_rng(1).standard_normal(clean.shape)
    assert np.abs(dy.dmd(noisy)["eigenvalues"]).max() < rho - 0.005


def test_edmd_recovers_the_exact_spectrum_of_a_system_with_a_finite_invariant_dictionary():
    mu, lam = 0.9, 0.5
    F = lambda Z: np.column_stack([mu * Z[:, 0], lam * (Z[:, 1] - Z[:, 0] ** 2)])  # noqa: E731
    Z = np.random.default_rng(2).uniform(-1, 1, (300, 2))
    e = dy.edmd(Z, F(Z), lambda W: np.column_stack([W[:, 0], W[:, 1], W[:, 0] ** 2]))
    assert np.allclose(np.sort(e["eigenvalues"].real), np.sort([mu, lam, mu ** 2]), atol=1e-8)
    fc = dy.edmd_forecast(e, np.array([0.8, -0.3]), 10)
    orbit = [np.array([0.8, -0.3])]
    for _ in range(10):
        orbit.append(F(orbit[-1][None])[0])
    assert np.allclose(fc, np.array(orbit), atol=1e-8)


# ---------------------------------------------------------------------------------------------------------------------------------------------- kernels
def test_kernel_ridge_equals_scikit_learn_and_the_polynomial_kernel_matches_its_definition():
    r = np.random.default_rng(3)
    X = r.standard_normal((80, 2)); y = np.sin(X[:, 0]) + 0.1 * r.standard_normal(80)
    m = dy.kernel_ridge_fit(X, y, lam=1e-2, length=1.0)
    sk = KernelRidge(alpha=80 * 1e-2, kernel="rbf", gamma=0.5).fit(X, y - y.mean())
    Xn = r.standard_normal((10, 2))
    assert np.allclose(dy.kernel_ridge_predict(m, Xn), sk.predict(Xn) + y.mean(), atol=1e-10)
    K = dy.kernel_matrix(X[:5], X[5:9], "polynomial", 1.5, 3)
    assert np.allclose(K, (1 + X[:5] @ X[5:9].T / 1.5 ** 2) ** 3)


def test_kernel_ridge_loo_residuals_equal_brute_force_when_the_centring_mean_is_held_fixed():
    r = np.random.default_rng(4)
    X = r.standard_normal((60, 2)); y = np.sin(X[:, 0]) + 0.2 * r.standard_normal(60)
    m = dy.kernel_ridge_fit(X, y, lam=1e-2, length=1.0)
    K, n = m["K"], 60
    brute = np.empty(n)
    for i in range(n):
        idx = np.delete(np.arange(n), i)
        al = np.linalg.solve(K[np.ix_(idx, idx)] + n * 1e-2 * np.eye(n - 1), y[idx] - m["mean"])
        brute[i] = y[i] - (m["mean"] + K[i, idx] @ al)
    assert np.allclose(dy.kernel_ridge_loo(m, y), brute, atol=1e-10)


def test_kernel_ridge_loo_is_exact_when_the_intercept_is_refit_without_the_left_out_row():
    """Round 2: the fixer kept the default as the fixed-mean hat-matrix shortcut (documented) and added refit_mean=True. My round-1 xfail asserted that the DEFAULT refits the mean, which contradicts the passing
    fixed-mean test above; the defect was the unqualified claim of exactness, so the correct assertion is that the documented exact option equals brute-force leave-one-out refits."""
    r = np.random.default_rng(4)
    X = r.standard_normal((60, 2)); y = np.sin(X[:, 0]) + 0.2 * r.standard_normal(60)
    m = dy.kernel_ridge_fit(X, y, lam=1e-2, length=1.0)
    K, n = m["K"], 60
    brute = np.empty(n)
    for i in range(n):
        idx = np.delete(np.arange(n), i)
        mu = y[idx].mean()
        al = np.linalg.solve(K[np.ix_(idx, idx)] + n * 1e-2 * np.eye(n - 1), y[idx] - mu)
        brute[i] = y[i] - (mu + K[i, idx] @ al)
    assert np.allclose(dy.kernel_ridge_loo(m, y, refit_mean=True), brute, atol=1e-8)
    assert not np.allclose(dy.kernel_ridge_loo(m, y), brute, atol=1e-8) and "refit_mean" in dy.kernel_ridge_loo.__doc__


def test_unbiased_mmd_tracks_the_closed_form_for_gaussians_and_the_permutation_test_has_power_and_size():
    r = np.random.default_rng(5)
    vals = [dy.mmd2(r.normal(0, 1, 400), r.normal(0.8, 1.5, 400), length=1.0) for _ in range(30)]
    exact = dy.gaussian_mmd2(0, 1, 0.8, 1.5, 1.0)
    assert abs(np.mean(vals) - exact) < 4 * np.std(vals) / np.sqrt(30)
    assert dy.gaussian_mmd2(1, 2, 1, 2, 0.7) == pytest.approx(0.0, abs=1e-15)
    ps = [dy.mmd_test(r.standard_normal(40), r.standard_normal(40), n_perm=49, seed=s)["p_value"] for s in range(60)]
    assert np.mean(np.array(ps) <= 0.1) < 0.2
    assert dy.mmd_test(r.standard_normal(80), r.standard_normal(80) + 1.0, n_perm=99)["p_value"] <= 0.02


# ---------------------------------------------------------------------------------------------------------------------------------------------- persistent homology
def _brute_ph(P):
    """Persistence of the Vietoris-Rips filtration by the standard algorithm over Z/2 on the full boundary matrix of vertices, edges and triangles (independent of the library's shortcut)."""
    P = np.asarray(P, float)
    n = len(P)
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    simp = [(0.0, 0, (i,)) for i in range(n)]
    simp += [(D[i, j], 1, (i, j)) for i, j in itertools.combinations(range(n), 2)]
    simp += [(max(D[i, j], D[i, k], D[j, k]), 2, (i, j, k)) for i, j, k in itertools.combinations(range(n), 3)]
    simp.sort(key=lambda s: (s[0], s[1], s[2]))
    index = {s[2]: t for t, s in enumerate(simp)}
    cols = [set() if dim == 0 else {index[v[:a] + v[a + 1:]] for a in range(len(v))} for _, dim, v in simp]
    low, paired = {}, set()
    out = {0: [], 1: []}
    for c in range(len(cols)):
        col = cols[c]
        while col:
            l = max(col)
            if l in low:
                col = col ^ cols[low[l]]
            else:
                low[l] = c
                break
        cols[c] = col
    for l, c in low.items():
        paired |= {l, c}
        dim = simp[l][1]
        if dim in out and simp[c][0] > simp[l][0]:
            out[dim].append((simp[l][0], simp[c][0]))
    for t, s in enumerate(simp):
        if t not in paired and s[1] in out:
            out[s[1]].append((s[0], np.inf))
    return {k: np.array(sorted(v)).reshape(-1, 2) for k, v in out.items()}


@pytest.mark.parametrize("trial", range(10))
def test_rips_persistence_equals_the_full_boundary_matrix_reduction_on_random_and_tie_heavy_clouds(trial):
    r = np.random.default_rng(100 + trial)
    n = int(r.integers(5, 14))
    P = r.standard_normal((n, 2)) if trial % 2 == 0 else np.round(r.standard_normal((n, 2)), 1)     # rounded: many equal distances and some duplicate points
    mine, ref = tp.rips_persistence(P, 1), _brute_ph(P)
    h0 = np.array(sorted(map(tuple, mine["h0"])))
    assert h0.shape == ref[0].shape and np.allclose(h0, ref[0])
    assert mine["h1"].shape == ref[1].shape and np.allclose(mine["h1"], ref[1])


def test_circle_two_clusters_and_scale_dependent_betti_numbers_match_geometry():
    th = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    h1 = tp.rips_persistence(np.c_[np.cos(th), np.sin(th)])["h1"]
    assert h1.shape == (1, 2) and h1[0] == pytest.approx([2 * np.sin(np.pi / 12), 2 * np.sin(4 * np.pi / 12)])
    r = np.random.default_rng(7)
    two = np.vstack([r.normal(0, .1, (15, 2)), r.normal(5, .1, (15, 2))])
    h0 = tp.rips_persistence(two)["h0"]
    finite = np.sort(h0[np.isfinite(h0[:, 1]), 1])
    assert finite[-1] > 4 and finite[-2] < 0.5 and np.isinf(h0[:, 1]).sum() == 1
    assert tp.betti_at_scale(np.c_[np.cos(th), np.sin(th)], 0.7) == {"b0": 1, "b1": 1, "edges": 12}              # only neighbouring chords (0.518) are present: a hollow 12-cycle
    assert tp.betti_at_scale(np.c_[np.cos(th), np.sin(th)], 1.8)["b1"] == 0                                    # the loop is filled once chords reach 2 sin(4 pi/12) = 1.73
    assert tp.betti_at_scale(two, 1.0)["b0"] == 2


def test_degenerate_clouds_and_size_limits():
    h = tp.rips_persistence(np.zeros((5, 2)))
    assert len(h["h0"]) == 1 and np.isinf(h["h0"][0, 1]) and len(h["h1"]) == 0                       # identical points: one component, no loop, no crash
    with pytest.raises(ValueError):
        tp.rips_persistence(np.zeros((51, 2)))
    with pytest.raises(ValueError):
        tp.rips_persistence(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        tp.rips_persistence(np.array([[0.0, np.nan]] * 5))
    with pytest.raises(ValueError):
        tp.delay_embedding(np.arange(5.0), 4, 3)
