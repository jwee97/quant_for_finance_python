"""Koopman / DMD / EDMD (known spectra), kernel methods (ridge regression against scikit-learn, closed-form Gaussian MMD, permutation calibration) and persistent homology (circle, blobs, regular polygons,
an independent Betti-number cross-check) in src/mathlib/dynamics.py and topology.py."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.kernel_ridge import KernelRidge

from src.mathlib import dynamics as dy
from src.mathlib import topology as tp
from src.validation import sequential_sim as sim


def _ok(k, n, bound):
    return sim.wilson(k, n)[1] <= bound


def _rot(theta, rho):
    return rho * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


# ------------------------------------------------------------------------------------------------------------------------------------------ DMD
def test_exact_dmd_recovers_the_eigenvalues_frequency_and_growth_of_a_linear_system():
    A = _rot(0.3, 0.95)
    x = np.zeros((2, 40))
    x[:, 0] = [1.0, 0.0]
    for k in range(39):
        x[:, k + 1] = A @ x[:, k]
    m = dy.dmd(x, dt=0.5)
    exact = 0.95 * np.exp(1j * 0.3)
    assert np.allclose(sorted(m["eigenvalues"], key=lambda z: z.imag), sorted([exact, exact.conjugate()], key=lambda z: z.imag), atol=1e-10)
    assert m["frequency"].max() == pytest.approx(0.3 / (2 * np.pi * 0.5), abs=1e-10) and m["growth_rate"] == pytest.approx(np.log(0.95) / 0.5, abs=1e-10)
    fc = dy.dmd_forecast(m, 60)
    truth = np.zeros((2, 61))
    truth[:, 0] = [1, 0]
    for k in range(60):
        truth[:, k + 1] = A @ truth[:, k]
    assert np.allclose(fc, truth, atol=1e-8)                                                       # reconstruction and extrapolation are exact for noise-free linear dynamics


def test_dmd_on_a_high_dimensional_low_rank_system_finds_the_rank_and_the_true_modes():
    r = np.random.default_rng(0)
    Q, _ = np.linalg.qr(r.standard_normal((30, 2)))
    A_low = _rot(0.5, 0.98)
    z = np.zeros((2, 60))
    z[:, 0] = [1.0, 0.5]
    for k in range(59):
        z[:, k + 1] = A_low @ z[:, k]
    m = dy.dmd(Q @ z)
    assert m["rank"] == 2 and np.allclose(sorted(np.abs(m["eigenvalues"])), [0.98, 0.98], atol=1e-10)
    assert np.allclose(np.sort(np.angle(m["eigenvalues"])), [-0.5, 0.5], atol=1e-10)


def test_dmd_is_biased_towards_zero_by_measurement_noise_and_truncation_helps():
    r = np.random.default_rng(1)
    A = _rot(0.4, 0.97)
    x = np.zeros((2, 400))
    x[:, 0] = [1, 0]
    for k in range(399):
        x[:, k + 1] = A @ x[:, k]
    clean = np.abs(dy.dmd(x)["eigenvalues"]).max()
    noisy = np.abs(dy.dmd(x + 0.1 * r.standard_normal(x.shape))["eigenvalues"]).max()
    assert clean == pytest.approx(0.97, abs=1e-9) and noisy < 0.97 - 0.005                         # the documented errors-in-variables bias
    assert dy.dmd(np.vstack([x, x * 0.0]), rank=1)["rank"] == 1


def test_dmd_rejects_bad_input():
    with pytest.raises(ValueError):
        dy.dmd(np.ones((3, 2)))
    with pytest.raises(ValueError):
        dy.dmd(np.array([[1.0, np.nan, 3.0]]))
    with pytest.raises(ValueError):
        dy.dmd(np.ones((2, 5)), dt=0)
    with pytest.raises(ValueError):
        dy.dmd(np.zeros((2, 5)))


# ------------------------------------------------------------------------------------------------------------------------------------------ EDMD
def test_edmd_recovers_the_exact_koopman_spectrum_of_a_system_with_an_invariant_subspace():
    mu, lam = 0.9, 0.5                                                                              # x+ = mu x, y+ = lam (y - x^2): the span of (x, y, x^2) is Koopman invariant
    F = lambda Z: np.column_stack([mu * Z[:, 0], lam * (Z[:, 1] - Z[:, 0] ** 2)])  # noqa: E731
    Z = np.random.default_rng(0).uniform(-1, 1, (300, 2))
    e = dy.edmd(Z, F(Z), lambda Z_: np.column_stack([Z_[:, 0], Z_[:, 1], Z_[:, 0] ** 2]))
    assert np.allclose(np.sort(e["eigenvalues"].real), sorted([mu, lam, mu ** 2]), atol=1e-9) and e["train_residual"] < 1e-9
    lin = dy.dmd(Z.T, Y=F(Z).T)                                                                      # plain DMD misses the eigenvalue mu^2 and cannot represent y
    A_lin = F(Z).T @ np.linalg.pinv(Z.T)                                                            # the best linear map on the state does not reproduce the dynamics
    assert np.linalg.norm(A_lin @ Z.T - F(Z).T) > 0.1 * np.linalg.norm(F(Z))
    fc = dy.edmd_forecast(e, [0.8, -0.3], 6)
    x = np.array([0.8, -0.3])
    for k in range(6):
        x = F(x[None])[0]
    assert np.allclose(fc[-1], x, atol=1e-8)                                                         # forecast by iterating the Koopman matrix equals the true orbit


def test_edmd_finds_the_koopman_eigenvalues_of_the_logistic_map_at_its_attracting_fixed_point():
    r_, rng = 2.8, np.random.default_rng(0)
    xs = 1 - 1 / r_                                                                                  # fixed point; f'(x*) = 2 - r = -0.8; Koopman eigenvalues there are (f')^k
    X = xs + rng.uniform(-0.03, 0.03, (300, 1))
    base = dy.monomial_dictionary(5)(1)[0]
    e = dy.edmd(X, r_ * X * (1 - X), lambda Z: base(Z - xs), ridge=1e-14)
    top = dy.sorted_by_modulus(e["eigenvalues"], 3)
    assert np.allclose(top.real, [-0.8, 0.64, -0.512], atol=0.02) and np.abs(top.imag).max() < 1e-6


def test_edmd_beats_linear_dmd_on_a_forecast_of_a_nonlinear_system():
    F = lambda Z: np.column_stack([Z[:, 0] + 0.1 * Z[:, 1], Z[:, 1] - 0.1 * (Z[:, 0] + 0.5 * Z[:, 0] ** 3 + 0.2 * Z[:, 1])])  # noqa: E731    a damped Duffing-type step
    r = np.random.default_rng(2)
    Z = r.uniform(-2, 2, (600, 2))
    W = F(Z)
    lin_model = dy.edmd(Z, W, lambda Z_: Z_)
    nl_model = dy.edmd(Z, W, dy.monomial_dictionary(3)(2)[0])
    x0 = np.array([1.5, 0.5])
    truth = [x0]
    for _ in range(8):
        truth.append(F(truth[-1][None])[0])
    truth = np.array(truth)
    err = lambda m: np.abs(dy.edmd_forecast(m, x0, 8) - truth).max()  # noqa: E731
    assert err(nl_model) < 0.3 * err(lin_model)                                                    # the cubic dictionary is not invariant (powers grow under composition), so the gain is large but not total


# ------------------------------------------------------------------------------------------------------------------------------------------ kernels
def test_kernel_ridge_matches_scikit_learn_and_the_closed_form_loo_residuals_match_brute_force():
    r = np.random.default_rng(0)
    X = r.uniform(-3, 3, (80, 1))
    y = np.sin(X[:, 0]) + 0.1 * r.standard_normal(80)
    m = dy.kernel_ridge_fit(X, y, lam=1e-2, length=0.8)
    sk = KernelRidge(alpha=80 * 1e-2, kernel="rbf", gamma=1 / (2 * 0.8 ** 2)).fit(X, y - y.mean())
    Xn = np.linspace(-3, 3, 25)[:, None]
    assert np.allclose(dy.kernel_ridge_predict(m, Xn), sk.predict(Xn) + y.mean(), atol=1e-8)
    assert np.sqrt(np.mean((dy.kernel_ridge_predict(m, Xn) - np.sin(Xn[:, 0])) ** 2)) < 0.1
    loo = dy.kernel_ridge_loo(m, y)
    brute = np.empty(80)
    for i in range(80):
        keep = np.arange(80) != i
        mi = dy.kernel_ridge_fit(X[keep], y[keep], lam=1e-2 * 80 / 79, length=0.8)                  # n*lam is held fixed when a row is removed
        brute[i] = y[i] - dy.kernel_ridge_predict(mi, X[i:i + 1])[0]
    assert np.corrcoef(loo, brute)[0, 1] > 0.999 and np.abs(loo - brute).max() < 0.02          # the default shortcut holds the centring mean fixed: close to a true refit but not equal to it
    true_loo = np.empty(80)
    for i in range(80):
        keep = np.arange(80) != i
        mu = y[keep].mean()
        al = np.linalg.solve(m["K"][np.ix_(keep, keep)] + 80 * 1e-2 * np.eye(79), y[keep] - mu)
        true_loo[i] = y[i] - (mu + m["K"][i, keep] @ al)
    assert np.allclose(dy.kernel_ridge_loo(m, y, refit_mean=True), true_loo, atol=1e-9)             # the exact leave-one-out residual with the mean refitted
    with pytest.raises(ValueError):
        dy.kernel_ridge_fit(X, y[:-1])


def test_kernel_matrices_are_symmetric_psd_with_unit_diagonal():
    X = np.random.default_rng(1).standard_normal((40, 3))
    for kind in ("gaussian", "laplace"):
        K = dy.kernel_matrix(X, None, kind, 1.3)
        assert np.allclose(K, K.T) and np.allclose(np.diag(K), 1.0) and np.linalg.eigvalsh(K).min() > -1e-9
    assert np.linalg.eigvalsh(dy.kernel_matrix(X, None, "polynomial", 2.0, 2)).min() > -1e-8
    with pytest.raises(ValueError):
        dy.kernel_matrix(X, None, "magic")


def test_gaussian_mmd_matches_the_closed_form_and_is_zero_for_identical_laws():
    r = np.random.default_rng(0)
    x, y = r.normal(0, 1, 1900), r.normal(1, 1.5, 1900)
    exact = dy.gaussian_mmd2(0, 1, 1, 1.5, 1.0)
    assert dy.mmd2(x, y, 1.0) == pytest.approx(exact, rel=0.1)
    assert dy.gaussian_mmd2(0, 1, 0, 1, 0.7) == pytest.approx(0.0, abs=1e-15)
    same = [dy.mmd2(r.normal(0, 1, 300), r.normal(0, 1, 300), 1.0) for _ in range(60)]
    assert abs(np.mean(same)) < 3.5 * np.std(same, ddof=1) / np.sqrt(60)                          # the unbiased estimator is centred at zero under H0


def test_the_mmd_permutation_test_is_calibrated_and_powerful():
    rej, n_sim = 0, 100
    for s in range(n_sim):
        r = np.random.default_rng(s)
        rej += dy.mmd_test(r.standard_normal(60), r.standard_normal(50), n_perm=39, seed=s)["p_value"] <= 0.05
    assert _ok(rej, n_sim, 0.05)
    r = np.random.default_rng(3)
    assert dy.mmd_test(r.standard_normal(100), 0.8 + r.standard_normal(100), n_perm=99)["p_value"] <= 0.02
    assert dy.mmd_test(r.standard_normal(150), 2.0 * r.standard_normal(150), n_perm=99)["p_value"] <= 0.02          # a change of scale alone is detected
    with pytest.raises(ValueError):
        dy.mmd2([1.0, 2.0], [1.0, 2.0, 3.0, 4.0])


# ------------------------------------------------------------------------------------------------------------------------------------------ persistent homology
def test_a_regular_polygon_has_one_h1_bar_with_the_analytically_known_birth_and_death():
    n = 12
    th = np.arange(n) * 2 * np.pi / n
    res = tp.rips_persistence(np.column_stack([np.cos(th), np.sin(th)]))
    assert len(res["h1"]) == 1
    assert res["h1"][0, 0] == pytest.approx(2 * np.sin(np.pi / n), abs=1e-12)                      # born when neighbouring points are joined
    assert res["h1"][0, 1] == pytest.approx(2 * np.sin(4 * np.pi / n), abs=1e-12)                  # dies at k/n = 1/3 of the circle (Rips complexes of an evenly spaced circle stay a circle while k/n < 1/3)
    assert np.isfinite(res["h1"][0]).all() and len(res["h0"]) == n and np.isinf(res["h0"][:, 1]).sum() == 1


def test_a_noisy_circle_has_one_long_h1_bar_and_a_filled_disc_has_none():
    r = np.random.default_rng(0)
    th = r.uniform(0, 2 * np.pi, 40)
    circle = np.column_stack([np.cos(th), np.sin(th)]) + r.normal(0, 0.03, (40, 2))
    bars = tp.rips_persistence(circle)["h1"]
    pers = bars[:, 1] - bars[:, 0]
    assert pers.max() > 0.8 and np.sort(pers)[-2] < 0.25 * pers.max()
    disc = r.uniform(-1, 1, (40, 2))
    disc = disc[np.linalg.norm(disc, axis=1) < 1][:35]
    assert tp.max_persistence(tp.rips_persistence(disc)["h1"]) < 0.4


def test_two_blobs_have_one_long_h0_bar_and_h0_deaths_are_the_mst_edge_lengths():
    from scipy.sparse.csgraph import minimum_spanning_tree
    r = np.random.default_rng(1)
    pts = np.vstack([r.normal(0, 0.1, (15, 2)), r.normal(5, 0.1, (15, 2))])
    h0 = tp.rips_persistence(pts)["h0"]
    fin = np.sort(h0[np.isfinite(h0[:, 1]), 1])
    assert fin[-1] > 4.5 and fin[-2] < 0.5 and np.isinf(h0[:, 1]).sum() == 1
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    mst = np.sort(minimum_spanning_tree(D).data)
    assert np.allclose(fin, mst, atol=1e-12)


def test_persistence_bars_agree_with_independent_betti_number_computations():
    r = np.random.default_rng(2)
    th = r.uniform(0, 2 * np.pi, 22)
    clouds = [np.column_stack([np.cos(th), np.sin(th)]) + r.normal(0, 0.05, (22, 2)), r.standard_normal((18, 2)), np.vstack([r.normal(0, 0.2, (10, 2)), r.normal(3, 0.2, (10, 2))])]
    for cloud in clouds:
        res = tp.rips_persistence(cloud)
        for eps in np.quantile(np.sqrt(((cloud[:, None] - cloud[None]) ** 2).sum(-1)), [0.05, 0.15, 0.3, 0.5]):
            b = tp.betti_at_scale(cloud, eps)
            alive0 = int(np.sum((res["h0"][:, 0] <= eps) & (res["h0"][:, 1] > eps)))
            alive1 = int(np.sum((res["h1"][:, 0] <= eps) & (res["h1"][:, 1] > eps)))
            assert (alive0, alive1) == (b["b0"], b["b1"]), (eps, alive0, alive1, b)


def test_persistence_is_invariant_to_rigid_motions_and_scales_with_dilation():
    r = np.random.default_rng(4)
    th = r.uniform(0, 2 * np.pi, 25)
    c = np.column_stack([np.cos(th), np.sin(th)])
    Q = np.array([[0.6, -0.8], [0.8, 0.6]])
    a, b, d = tp.rips_persistence(c)["h1"], tp.rips_persistence(c @ Q + [3, -2])["h1"], tp.rips_persistence(2.5 * c)["h1"]
    assert np.allclose(a, b, atol=1e-10) and np.allclose(2.5 * a, d, atol=1e-10)


def test_delay_embedding_of_a_sine_wave_is_a_loop_and_the_test_does_not_overreach():
    t = np.arange(240)
    s = np.sin(2 * np.pi * t / 30) + 0.02 * np.random.default_rng(0).standard_normal(240)
    E = tp.delay_embedding(s, 3, 7)
    assert E.shape == (240 - 14, 3) and np.allclose(E[5], [s[5], s[12], s[19]])
    cloud = tp.farthest_point_sample(E / s.std(), 40)
    assert tp.max_persistence(tp.rips_persistence(cloud)["h1"]) > 0.5                              # a periodic signal makes a loop
    iid = tp.persistence_null_test(s, 3, 7, 40, 19, "shuffle")
    assert iid["p_value"] <= 0.1                                                                    # against shuffled noise the loop is clear
    ph = tp.persistence_null_test(s, 3, 7, 40, 19, "phase")
    assert ph["p_value"] > 0.05                                                                     # but a sinusoid is a linear process: its phase surrogates have the same loop, so no rejection
    noise = np.random.default_rng(1).standard_normal(240)
    assert tp.persistence_null_test(noise, 3, 1, 40, 19, "shuffle")["p_value"] > 0.05
    with pytest.raises(ValueError):
        tp.delay_embedding(np.arange(5.0), 4, 3)
    with pytest.raises(ValueError):
        tp.rips_persistence(np.zeros((60, 2)))
