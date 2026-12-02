"""SPD manifold methods (cov_spd), realised covariance and kernels (cov_realised) and dynamic copulas (dynamic_copula): analytical identities, parameter recovery on simulated data, point-in-time checks."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.portfolio import cov_realised as cr
from src.portfolio import cov_spd as spd
from src.probability import copulas as cp
from src.probability import dynamic_copula as dcp


def _spd(rng, n=4, spread=1.0):
    a = rng.standard_normal((n, n))
    return a @ a.T / n + spread * np.eye(n) * 0.3


def _commuting(rng, n=4, k=3):
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return [(q * np.exp(rng.standard_normal(n))) @ q.T for _ in range(k)], q


# ------------------------------------------------------------------------------------------------------------------------ Riemannian geometry
@pytest.mark.parametrize("metric", spd.METRICS)
def test_metric_axioms_on_random_spd_matrices(metric):
    rng = np.random.default_rng(0)
    mats = [_spd(rng) for _ in range(6)]
    r = spd.metric_axioms_report(mats, metric)
    assert r["symmetry_max_error"] < 1e-10 and r["identity_max_error"] < 1e-6 and r["triangle_max_violation"] <= 1e-9
    assert r["congruence_max_error"] < 1e-8, "affine-invariant: every congruence; log-Euclidean: orthogonal congruence"
    assert r["inversion_max_error"] < 1e-8


def test_log_euclidean_is_not_invariant_under_a_general_congruence_but_affine_invariant_is():
    rng = np.random.default_rng(1)
    a, b = _spd(rng), _spd(rng)
    g = rng.standard_normal((4, 4)) + 3 * np.eye(4)
    assert spd.airm_distance(g @ a @ g.T, g @ b @ g.T) == pytest.approx(spd.airm_distance(a, b), rel=1e-9)
    assert abs(spd.log_euclidean_distance(g @ a @ g.T, g @ b @ g.T) - spd.log_euclidean_distance(a, b)) > 1e-3


def test_distances_for_scalars_and_commuting_matrices_are_the_log_ratio():
    assert spd.airm_distance(np.array([[2.0]]), np.array([[8.0]])) == pytest.approx(np.log(4.0))
    assert spd.log_euclidean_distance(np.array([[2.0]]), np.array([[8.0]])) == pytest.approx(np.log(4.0))
    rng = np.random.default_rng(2)
    (a, b, _), _q = _commuting(rng)
    _, q = _commuting(np.random.default_rng(2))               # the same generator state: the same common eigenbasis
    la, lb = np.diag(q.T @ a @ q), np.diag(q.T @ b @ q)       # commuting matrices: eigenvalues pair up in the common basis
    expected = np.sqrt(np.sum((np.log(la) - np.log(lb)) ** 2))
    assert spd.log_euclidean_distance(a, b) == pytest.approx(expected) and spd.airm_distance(a, b) == pytest.approx(expected)
    assert spd.airm_distance(a, a) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("metric", spd.METRICS)
def test_geodesic_endpoints_midpoint_and_constant_speed(metric):
    rng = np.random.default_rng(3)
    a, b = _spd(rng), _spd(rng)
    assert np.allclose(spd.geodesic(a, b, 0.0, metric), a) and np.allclose(spd.geodesic(a, b, 1.0, metric), b)
    d = spd.distance(a, b, metric)
    mid = spd.geodesic(a, b, 0.5, metric)
    assert spd.distance(a, mid, metric) == pytest.approx(d / 2, rel=1e-7) and spd.distance(mid, b, metric) == pytest.approx(d / 2, rel=1e-7)
    for t in (0.2, 0.7):
        assert spd.distance(a, spd.geodesic(a, b, t, metric), metric) == pytest.approx(t * d, rel=1e-7)
        assert np.linalg.eigvalsh(spd.geodesic(a, b, t, metric)).min() > 0


def test_geometric_mean_of_two_solves_the_riccati_equation_and_is_symmetric():
    rng = np.random.default_rng(4)
    a, b = _spd(rng), _spd(rng)
    g = spd.geometric_mean_two(a, b)
    assert np.allclose(g @ np.linalg.inv(a) @ g, b, atol=1e-9) and np.allclose(g, spd.geometric_mean_two(b, a), atol=1e-9)
    assert np.linalg.det(g) == pytest.approx(np.sqrt(np.linalg.det(a) * np.linalg.det(b)), rel=1e-9)


@pytest.mark.parametrize("metric", spd.METRICS)
def test_frechet_mean_of_identical_matrices_and_of_one_matrix_is_that_matrix(metric):
    a = _spd(np.random.default_rng(5))
    assert np.allclose(spd.frechet_mean([a, a, a], metric=metric)["mean"], a, atol=1e-10)
    assert np.allclose(spd.frechet_mean([a], metric=metric)["mean"], a, atol=1e-12)


def test_frechet_mean_gradient_vanishes_and_it_relates_to_the_arithmetic_and_log_euclidean_means():
    rng = np.random.default_rng(6)
    mats = [_spd(rng) for _ in range(5)]
    w = np.array([0.1, 0.3, 0.2, 0.25, 0.15])
    r = spd.frechet_mean(mats, w)
    m = r["mean"]
    assert r["converged"] and r["gradient_norm"] < 1e-10
    mi = spd.powm_spd(m, -0.5)
    grad = sum(wi * spd.logm_spd(mi @ a @ mi) for wi, a in zip(w, mats))
    assert np.linalg.norm(grad) < 1e-9, "the Karcher condition: sum w_i log(M^-1/2 A_i M^-1/2) = 0"
    le = spd.frechet_mean(mats, w, "log_euclidean")["mean"]
    arith = sum(wi * a for wi, a in zip(w, mats))
    detg = np.exp(sum(wi * np.linalg.slogdet(a)[1] for wi, a in zip(w, mats)))
    assert np.linalg.det(m) == pytest.approx(detg, rel=1e-8) and np.linalg.det(le) == pytest.approx(detg, rel=1e-8), "both means have the weighted geometric-mean determinant"
    assert np.linalg.eigvalsh(arith - m).min() > -1e-10 and np.linalg.eigvalsh(arith - le).min() > -1e-10, "matrix AM-GM: below the arithmetic mean in the Loewner order"
    # minimiser of the sum of squared distances
    f = lambda x: sum(wi * spd.airm_distance(x, a) ** 2 for wi, a in zip(w, mats))
    for _ in range(5):
        pert = m + 1e-3 * _spd(rng)
        assert f(pert) >= f(m) - 1e-12


def test_frechet_mean_of_commuting_matrices_is_the_geometric_mean_in_both_geometries():
    rng = np.random.default_rng(7)
    mats, q = _commuting(rng)
    expected = (q * np.exp(np.mean([np.log(np.diag(q.T @ a @ q)) for a in mats], axis=0))) @ q.T
    for metric in spd.METRICS:
        assert np.allclose(spd.frechet_mean(mats, metric=metric)["mean"], expected, atol=1e-9)


def test_interpolation_hits_the_knots_keeps_positive_definiteness_and_beats_the_chord_on_the_determinant():
    rng = np.random.default_rng(8)
    mats = [_spd(rng) for _ in range(4)]
    times = [0.0, 1.0, 2.5, 4.0]
    for metric in spd.METRICS:
        at_knots = spd.spd_interpolate(times, mats, times, metric)
        assert all(np.allclose(x, m, atol=1e-9) for x, m in zip(at_knots, mats))
        path = spd.spd_interpolate(times, mats, np.linspace(0, 4, 17), metric)
        assert all(np.linalg.eigvalsh(p).min() > 0 for p in path)
    assert np.allclose(spd.spd_interpolate(times, mats, [-5.0, 9.0])[0], mats[0]) and np.allclose(spd.spd_interpolate(times, mats, [-5.0, 9.0])[1], mats[-1])
    s = spd.interpolation_summary(mats[0], mats[1], 9)
    assert np.all(s["logdet_chord"] >= s["logdet_geodesic"] - 1e-12), "the chord swells the volume (log-concavity of the determinant)"
    assert np.allclose(np.diff(s["logdet_geodesic"], 2), 0.0, atol=1e-9), "log det is linear along the geodesic"
    with pytest.raises(ValueError):
        spd.spd_interpolate([0.0, 0.0], mats[:2], [0.5])


def test_non_spd_input_is_refused_with_a_pointer_to_the_repair():
    with pytest.raises(ValueError, match="not positive definite"):
        spd.airm_distance(np.array([[1.0, 2.0], [2.0, 1.0]]), np.eye(2))
    with pytest.raises(ValueError, match="symmetric"):
        spd.logm_spd(np.array([[1.0, 0.5], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        spd.frechet_mean([np.eye(2), np.eye(3)])
    with pytest.raises(ValueError):
        spd.frechet_mean([np.eye(2)], weights=[-1.0])


# ------------------------------------------------------------------------------------------------------------------------ realised covariance and kernels
def test_weight_functions_and_the_parzen_bandwidth_constant():
    assert float(cr.parzen(0.0)) == 1.0 and float(cr.parzen(1.0)) == 0.0 and float(cr.parzen(0.5)) == pytest.approx(0.25)
    assert float(cr.parzen(0.5 - 1e-9)) == pytest.approx(float(cr.parzen(0.5 + 1e-9)), abs=1e-6), "continuous at 1/2"
    assert float(cr.quadratic_spectral(0.0)) == 1.0 and float(cr.bartlett(1.0)) == 0.0
    # k'(0) = 0 for Parzen (finite difference), k'(0) = -1 for Bartlett (the reason the latter is not consistent here)
    h = 1e-6
    assert abs((float(cr.parzen(h)) - 1.0) / h) < 1e-4 and (float(cr.bartlett(h)) - 1.0) / h == pytest.approx(-1.0, abs=1e-6)
    assert cr.parzen_bandwidth_constant() == pytest.approx(3.5134, abs=0.005), "the paper's c* = 3.5134 is computed with k_{0,0} rounded to 0.269"
    # k_{0,0} = int_0^1 k_P^2 = 0.2698..., k''(0) = -12
    h2 = 1e-3
    assert (float(cr.parzen(h2)) - 1.0) / (h2 ** 2 / 2) == pytest.approx(-12.0, rel=1e-2)


def test_daily_series_are_refused_with_the_reason():
    with pytest.raises(ValueError, match="intraday"):
        cr.realised_kernel(np.random.default_rng(0).standard_normal((10, 2)) * 0.01)
    with pytest.raises(ValueError, match="platform holds no intraday data"):
        cr.require_intraday(np.zeros((5, 1)))
    with pytest.raises(ValueError):
        cr.require_intraday(np.full((100, 1), np.nan))


def test_returns_from_prices_jittering_arithmetic():
    p = np.arange(1.0, 11.0)[:, None] ** 2          # 10 prices
    r = cr.returns_from_prices(p, jitter=2)
    x0, xn = p[:2].mean(), p[-2:].mean()
    interior = p[2:8, 0]
    expected = np.diff(np.r_[x0, interior, xn])
    assert r[:, 0] == pytest.approx(expected) and len(r) == 10 - 2 * 2 + 1
    assert len(cr.returns_from_prices(p)) == 9
    with pytest.raises(ValueError):
        cr.returns_from_prices(p[:4], jitter=3)


def test_refresh_time_sampling_on_a_hand_worked_example():
    times = [[1.0, 2.0, 4.0, 7.0, 8.0], [2.5, 3.0, 5.0, 9.0]]
    prices = [[10.0, 11.0, 12.0, 13.0, 14.0], [20.0, 21.0, 22.0, 23.0]]
    tau, p = cr.refresh_time_prices(times, prices)
    # tau1 = max(1, 2.5) = 2.5; next: asset 1's first trade after 2.5 is 4 and asset 2's is 3 -> 4; then 7 and 5 -> 7; then 8 and 9 -> 9; asset 1 has nothing after 9 -> stop
    assert tau.tolist() == [2.5, 4.0, 7.0, 9.0]
    assert p[3].tolist() == [14.0, 23.0]
    assert p[0].tolist() == [11.0, 20.0], "last trades at or before 2.5"
    assert p[1].tolist() == [12.0, 21.0] and p[2].tolist() == [13.0, 22.0]
    with pytest.raises(ValueError):
        cr.refresh_time_prices([[1.0, 1.0]], [[1.0, 2.0]])


def test_realised_covariance_identities():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((120, 3)) * 0.001
    assert np.allclose(cr.realised_covariance(x), x.T @ x)
    c = cr.realised_covariance(x, step=4, subsample=False)
    b = x[:120].reshape(30, 4, 3).sum(axis=1)
    assert np.allclose(c, b.T @ b)
    sub = cr.realised_covariance(x, step=4, subsample=True)
    assert np.allclose(sub, sub.T) and np.linalg.eigvalsh(sub).min() >= -1e-15
    with pytest.raises(ValueError):
        cr.realised_covariance(x, step=100)


def test_realised_kernel_is_psd_and_with_bandwidth_zero_equals_realised_covariance():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 3)) * 0.001
    assert np.allclose(cr.realised_kernel(x, bandwidth=0)["covariance"], x.T @ x)
    for h in (1, 5, 40):
        r = cr.realised_kernel(x, bandwidth=h)
        assert np.allclose(r["covariance"], r["covariance"].T) and r["min_eigenvalue"] > -1e-15 and r["psd_guaranteed"]
    for seed in range(15):
        y = np.random.default_rng(seed).standard_normal((300, 4)) * 0.001 + np.random.default_rng(seed + 99).standard_normal((300, 1)) * 0.0005
        assert cr.realised_kernel(y)["min_eigenvalue"] > -1e-14
    with pytest.raises(ValueError):
        cr.realised_kernel(x, kernel="nope")


SIGMA = np.array([[1.0, 0.5], [0.5, 1.0]]) * 1e-4        # daily covariance: 1% daily volatility, correlation 0.5


def _days(n_days=40, noise=2e-4, seed=1, n=23400):
    return cr.simulate_noisy_prices(n, SIGMA, noise, seed=seed, n_days=n_days)


def test_realised_variance_bias_under_noise_matches_2_n_omega2_and_the_kernel_recovers_the_integrated_covariance():
    n, omega = 23400, 2e-4
    sim = _days(40, omega, 1, n)
    rv = np.array([cr.realised_covariance(np.diff(o, axis=0))[0, 0] for o in sim["observed"]])
    # E[RV] = IV + 2 n omega^2 (iid noise): 1e-4 + 2 * 23400 * 4e-8 = 1.9720e-3
    assert rv.mean() == pytest.approx(1e-4 + 2 * n * omega ** 2, rel=0.02)
    rks = np.array([cr.realised_kernel(cr.returns_from_prices(o, jitter=2))["covariance"] for o in sim["observed"]])
    assert rks[:, 0, 0].mean() / 1e-4 == pytest.approx(1.0, abs=0.06), "parameter recovery: variance"
    assert rks[:, 0, 1].mean() / 5e-5 == pytest.approx(1.0, abs=0.08), "parameter recovery: covariance"
    corr = rks[:, 0, 1] / np.sqrt(rks[:, 0, 0] * rks[:, 1, 1])
    assert corr.mean() == pytest.approx(0.5, abs=0.04)
    assert all(np.linalg.eigvalsh(m).min() > 0 for m in rks)
    rv5 = np.array([cr.realised_covariance(np.diff(o, axis=0), step=300, subsample=False)[0, 0] for o in sim["observed"]])
    rmse = lambda a: np.sqrt(np.mean((a - 1e-4) ** 2))
    assert rmse(rks[:, 0, 0]) < rmse(rv5), "the kernel is more precise than 5-minute realised variance (as the paper reports on its data)"


def test_without_noise_realised_variance_is_unbiased_and_the_kernel_is_close():
    sim = cr.simulate_noisy_prices(23400, SIGMA, 0.0, seed=5, n_days=30)
    rv = np.array([cr.realised_covariance(np.diff(o, axis=0))[0, 0] for o in sim["observed"]])
    assert rv.mean() / 1e-4 == pytest.approx(1.0, abs=0.03)
    rk = np.array([cr.realised_kernel(cr.returns_from_prices(o, jitter=1))["covariance"][0, 0] for o in sim["observed"]])
    assert rk.mean() / 1e-4 == pytest.approx(1.0, abs=0.06)


def test_bandwidth_choice_uses_the_noise_to_signal_ratio_and_the_epps_effect_is_visible_without_synchronisation():
    quiet = cr.choose_bandwidth(cr.returns_from_prices(_days(1, 5e-5, 2)["observed"][0]))
    noisy = cr.choose_bandwidth(cr.returns_from_prices(_days(1, 4e-4, 2)["observed"][0]))
    assert noisy["H"] > quiet["H"] and quiet["c_star"] == pytest.approx(3.5117, abs=0.005)
    # asynchronous trading: last-tick sampling on a calendar grid attenuates the correlation (Epps effect); refresh time keeps it
    rng = np.random.default_rng(3)
    n = 20000
    z = rng.standard_normal((n, 2)) @ np.linalg.cholesky(np.array([[1.0, 0.7], [0.7, 1.0]])).T * 1e-3
    eff = np.cumsum(z, axis=0)
    ta = np.sort(rng.choice(n, 4000, replace=False)).astype(float)
    tb = np.sort(rng.choice(n, 4000, replace=False)).astype(float)
    pa, pb = eff[ta.astype(int), 0], eff[tb.astype(int), 1]
    grid = np.arange(0, n, 1.0)
    ga = pa[np.clip(np.searchsorted(ta, grid, side="right") - 1, 0, None)]
    gb = pb[np.clip(np.searchsorted(tb, grid, side="right") - 1, 0, None)]
    rc = np.diff(np.column_stack([ga, gb]), axis=0)
    cal = cr.realised_covariance(rc)
    cal_corr = cal[0, 1] / np.sqrt(cal[0, 0] * cal[1, 1])
    tau, pr = cr.refresh_time_prices([ta, tb], [pa, pb])
    rt = cr.realised_covariance(np.diff(pr, axis=0))
    rt_corr = rt[0, 1] / np.sqrt(rt[0, 0] * rt[1, 1])
    # true correlation 0.7: the calendar-grid estimate collapses (~0.07 here); refresh time recovers much of it (~0.5) but plain realised covariance on refresh-time returns stays attenuated
    assert cal_corr < 0.2 and rt_corr > cal_corr + 0.3 and rt_corr < 0.7, (cal_corr, rt_corr)
    assert len(tau) < 4000, "synchronisation discards data"


# ------------------------------------------------------------------------------------------------------------------------ dynamic copulas
def _tcop(rng, t, rho, nu=5.0):
    z = rng.standard_normal((t, 2))
    x2 = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    w = np.sqrt(rng.chisquare(nu, t) / nu)
    return np.column_stack([z[:, 0], x2]) / w[:, None] * 0.01


def test_predictive_pit_is_point_in_time_and_approximately_uniform():
    rng = np.random.default_rng(0)
    x = rng.standard_t(4, 3000) * 0.01
    u = dcp.predictive_pit(x, window=300)
    assert np.isnan(u[:49]).all() and np.isfinite(u[50:]).all()
    y = x.copy()
    y[2000:] = 100.0 * rng.standard_normal(1000)
    assert np.array_equal(u[:2000], dcp.predictive_pit(y, window=300)[:2000], equal_nan=True), "rewriting the future cannot move an earlier score"
    assert stats.kstest(u[300:], "uniform").pvalue > 0.01
    assert (u[50:] > 0).all() and (u[50:] < 1).all()


def test_bivariate_copula_density_matches_the_existing_copula_class_and_tail_formula():
    rng = np.random.default_rng(1)
    u = rng.uniform(0.02, 0.98, (200, 2))
    for rho in (-0.4, 0.3, 0.8):
        r = np.array([[1.0, rho], [rho, 1.0]])
        assert np.allclose(dcp.bivariate_copula_logpdf(u[:, 0], u[:, 1], rho, "gaussian"), cp.Copula("gaussian", {"corr": r}, 2).logpdf(u), atol=1e-9)
        for nu in (3.0, 8.0):
            c = cp.Copula("student", {"corr": r, "df": nu}, 2)
            assert np.allclose(dcp.bivariate_copula_logpdf(u[:, 0], u[:, 1], rho, "student", nu), c.logpdf(u), atol=1e-9)
            assert float(dcp.student_tail_dependence(rho, nu)) == pytest.approx(c.tail_dependence()["lower"], abs=1e-12)
    v = dcp.bivariate_copula_logpdf(u[:, 0], u[:, 1], np.linspace(-0.5, 0.5, 200), "student", np.full(200, 6.0))
    assert v.shape == (200,) and np.isfinite(v).all(), "time-varying rho and nu as arrays"
    with pytest.raises(ValueError):
        dcp.bivariate_copula_logpdf(u[:, 0], u[:, 1], 0.3, "student", 1.5)


def test_dcc_copula_tracks_time_varying_correlation_and_is_point_in_time():
    rng = np.random.default_rng(6)
    t = 2200
    rho = 0.5 + 0.35 * np.sin(2 * np.pi * np.arange(t) / 900.0)
    z = rng.standard_normal((t, 2))
    x = np.column_stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]]) / np.sqrt(rng.chisquare(5, t) / 5)[:, None] * 0.01
    path = dcp.dcc_copula_path(x, "student", min_train=750, refit_every=126)
    ok = np.isfinite(path["rho"])
    assert ok.sum() > 1000 and np.corrcoef(path["rho"][ok], rho[ok])[0, 1] > 0.8
    assert (path["tail"][ok] > 0).all() and (path["tail"][ok] < 1).all() and all(b["a"] + b["b"] < 1 for b in path["blocks"])
    g = dcp.dcc_copula_path(x, "gaussian", min_train=750, refit_every=126)
    assert np.nanmax(g["tail"]) == 0.0, "a Gaussian copula has no tail dependence"
    cut = 1500
    y = x.copy()
    y[cut + 1:] = 5.0 * rng.standard_normal((t - cut - 1, 2)) * 0.01
    path2 = dcp.dcc_copula_path(y, "student", min_train=750, refit_every=126)
    assert np.array_equal(path["rho"][:cut + 1], path2["rho"][:cut + 1], equal_nan=True), "rho_t for t <= cut is unchanged by rewriting everything after cut"
    assert np.array_equal(path["tail"][:cut + 1], path2["tail"][:cut + 1], equal_nan=True)
    with pytest.raises(ValueError):
        dcp.dcc_copula_path(x[:600], "student", min_train=750)


def test_rolling_dependence_separates_a_tail_dependent_copula_from_a_gaussian_one():
    rng = np.random.default_rng(2)
    t = 4000
    z = rng.standard_normal((t, 2))
    gauss = np.column_stack([z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]])
    heavy = _tcop(rng, t, 0.6, nu=3.0)
    rg = dcp.rolling_dependence(gauss, window=1000, step=500, q=0.05, fit_student=False)
    rh = dcp.rolling_dependence(heavy, window=1000, step=500, q=0.05, fit_student=True)
    assert rh["lower_tail"].mean() > rg["lower_tail"].mean() + 0.1
    assert np.nanmean(rh["student_df"]) < 10 and np.nanmean(rh["student_tail"]) > 0.2
    assert np.allclose(rg["rho"], 0.6, atol=0.08) and rg["index"][0] == 999
    with pytest.raises(ValueError):
        dcp.rolling_dependence(gauss, window=5000)
    with pytest.raises(ValueError):
        dcp.rolling_dependence(gauss[:, :1], window=100)


def test_dependence_model_evaluation_prefers_the_dynamic_student_copula_when_the_truth_is_dynamic_and_has_intervals():
    rng = np.random.default_rng(6)
    t = 2200
    rho = 0.5 + 0.35 * np.sin(2 * np.pi * np.arange(t) / 900.0)
    z = rng.standard_normal((t, 2))
    x = np.column_stack([z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]]) / np.sqrt(rng.chisquare(5, t) / 5)[:, None] * 0.01
    ev = dcp.evaluate_dependence_models(x, min_train=750, refit_every=126)
    m = ev["models"]
    assert m["dcc_student"]["mean_log_score"] > m["static_student"]["mean_log_score"] > m["static_gaussian"]["mean_log_score"]
    iv = m["dcc_student"]["versus_static_gaussian"]
    assert iv["lower"] > 0 and iv["lags"] >= 1 and ev["n_oos"] > 1000 and "descriptive" in ev["claim"]
    assert m["static_gaussian"]["versus_static_gaussian"] is None
