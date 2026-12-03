"""Round-two independent verification of the covariance fixes (written by the verifier, with its own computations: no helper or expected value of the fixer's tests is reused)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from src.portfolio import cov_advanced as ca
from src.portfolio import cov_compare as cc
from src.portfolio import cov_realised as cr
from src.portfolio import cov_registry as reg
from src.portfolio import covariance as pc

warnings.filterwarnings("ignore")
SQ5 = np.sqrt(5.0)


def test_quadratic_spectral_bandwidth_constant_from_an_independent_k_double_prime_and_the_papers_table():
    zz = lambda x: 6 * np.pi * x / 5
    qs = lambda x: 25 / (12 * np.pi ** 2 * x ** 2) * (np.sin(zz(x)) / zz(x) - np.cos(zz(x)))
    k00 = integrate.quad(lambda u: qs(u) ** 2, 1e-9, 400, limit=4000)[0]
    e = 1e-3
    k2 = (2 * qs(e) - 2.0) / e ** 2                                                    # finite-difference k''(0), k(0) = 1
    assert abs(k00 - 0.5) < 1e-3 and abs(k2 + 36 * np.pi ** 2 / 125) < 1e-3
    assert np.isclose(cr.quadratic_spectral_bandwidth_constant(), (k2 ** 2 / k00) ** 0.2, rtol=2e-3)       # 1.7445 (independent 1.7446)
    # BNHLS table 1 reports the efficiency constant (|k''(0)| k_00^2)^(1/5) = 0.93 for QS: reproduced (0.934) from the same two numbers
    assert abs((abs(k2) * k00 ** 2) ** 0.2 - 0.93) < 0.01
    assert abs(cr.parzen_bandwidth_constant() - 3.5117) < 1e-3


def test_bartlett_heuristic_bandwidth_is_near_the_best_grid_bandwidth_and_qs_works_on_simulated_noisy_prices():
    cov = np.array([[1e-4, 0.5e-4], [0.5e-4, 1e-4]])
    om, n = 2e-4, 2000
    grid = [2, 5, 10, 20, 40, 80, 160]
    res = {h: [] for h in grid}
    heur, qs, dense, hs = [], [], [], []
    for s in range(16):
        sim = cr.simulate_noisy_prices(n, cov, om, seed=s)
        x = cr.returns_from_prices(sim["observed"][0], jitter=2)
        hs.append(cr.choose_bandwidth(x, "bartlett")["H"])
        heur.append(cr.realised_kernel(x, kernel="bartlett")["covariance"][0, 0] / cov[0, 0])
        qs.append(cr.realised_kernel(x, kernel="quadratic_spectral")["covariance"][0, 0] / cov[0, 0])
        dense.append(cr.realised_covariance(np.diff(sim["observed"][0], axis=0))[0, 0] / cov[0, 0])
        for h in grid:
            res[h].append(cr.realised_kernel(x, bandwidth=h, kernel="bartlett")["covariance"][0, 0] / cov[0, 0])
    rmse = lambda v: np.sqrt(np.mean((np.array(v) - 1) ** 2))
    best = min(rmse(v) for v in res.values())
    # measured (30 days, n = 2000): heuristic H median 26, RMSE 0.158 vs best grid RMSE 0.158 (H = 20); dense RV RMSE 1.59; QS (c* = 1.7445) RMSE 0.108, H median 9
    assert rmse(heur) < best * 1.35 and rmse(heur) < 0.25 * rmse(dense)
    assert rmse(qs) < 0.3 and abs(np.mean(qs) - 1) < 0.15
    assert 1 <= min(hs) and max(hs) <= n - 1


def test_bartlett_rule_is_the_minimiser_of_the_stated_mse():
    omega2, iq, n = 3e-8, 1e-8, 5000
    f = lambda m: (2 * n * omega2 / m) ** 2 + 12 * n * omega2 ** 2 / m ** 2 + (4.0 / 3.0) * (m - 1) * iq / n
    m_star = (6 * n ** 2 * (n + 3) * omega2 ** 2 / iq) ** (1 / 3)
    ms = np.linspace(m_star * 0.5, m_star * 1.5, 2001)
    assert abs(ms[np.argmin(f(ms))] / m_star - 1) < 2e-3


def _pv_hilbert_at_zero(centres, h):
    """(1/pi) PV int f(t)/(t - 0) dt for f the mean of Epanechnikov kernels of half-width sqrt5 h c centred at c, by Cauchy-weighted quadrature when the pole lies inside the support."""
    epa = lambda x: 3 / (4 * SQ5) * np.maximum(1 - x * x / 5, 0)
    tot = 0.0
    for c in centres:
        lo, hi = c * (1 - SQ5 * h), c * (1 + SQ5 * h)
        g = lambda t: epa((t - c) / (c * h)) / (c * h)
        v = integrate.quad(g, lo, hi, weight="cauchy", wvar=0.0, epsabs=1e-13, epsrel=1e-13)[0] if lo < 0 < hi else integrate.quad(lambda t: g(t) / t, lo, hi, epsabs=1e-13, epsrel=1e-13)[0]
        tot += v / np.pi
    return tot / len(centres)


@pytest.mark.parametrize("exponent,beyond", [(1 / 3, False), (0.25, False), (0.2, True), (0.1, True)])
def test_nonlinear_shrinkage_null_space_eigenvalue_equals_direct_principal_value_quadrature_and_flags_the_regime(exponent, beyond):
    x = np.random.default_rng(3).standard_normal((30, 60))
    est = ca.analytical_nonlinear_shrinkage(x, bandwidth_exponent=exponent)
    n, p = 29, 60
    lam = est.info["sample_eigenvalues"][p - n:]
    h = n ** -exponent
    d0 = 1.0 / (np.pi * (p - n) / n * _pv_hilbert_at_zero(lam, h))
    assert np.isclose(est.info["shrunk_eigenvalues"][0], d0, rtol=1e-6) and np.all(np.isfinite(est.cov))
    assert est.info["bandwidth_beyond_paper_regime"] is beyond and est.info["verified"] is (not beyond)


def test_nonlinear_shrinkage_refuses_when_the_wide_bandwidth_gives_a_non_positive_null_eigenvalue_instead_of_nan():
    rng = np.random.default_rng(5)
    refused = finite = 0
    for _ in range(12):
        x = rng.standard_normal((int(rng.integers(14, 40)), 60))
        for ex in (0.05, 0.1, 0.15):
            try:
                est = ca.analytical_nonlinear_shrinkage(x, bandwidth_exponent=ex)
            except ValueError:
                refused += 1
                continue
            assert np.all(np.isfinite(est.cov)) and est.info["shrunk_eigenvalues"].min() > 0         # never a silent NaN or a non-positive eigenvalue
            finite += 1
    assert refused + finite == 36


@pytest.mark.parametrize("n_assets", [10, 20, 30, 40])
def test_sparse_pairs_truth_is_pd_for_every_seed_and_differs_from_the_plain_truth_only_by_the_added_pairs(n_assets):
    for seed in range(25):
        a = cc.simulate_factor_returns(50, n_assets, 3, seed, sparse_pairs=True)["true_cov"]
        b = cc.simulate_factor_returns(50, n_assets, 3, seed, sparse_pairs=False)["true_cov"]
        assert np.linalg.eigvalsh(a).min() > 0
        d = a - b
        mask = np.zeros((n_assets, n_assets), bool)
        for i in range(0, n_assets - 1, 2):
            mask[i, i + 1] = mask[i + 1, i] = True
        assert np.all(np.abs(d[~mask]) < 1e-15) and np.all(d[mask] > 0)                                # added, not overwritten


def test_glasso_stability_selection_diagonal_and_precision_conventions():
    z = np.random.default_rng(3).standard_normal((200, 6))
    none = ca.glasso_stability_selection(z, alpha=5.0, n_subsamples=10)
    assert np.allclose(np.diag(none.cov), np.var(z, 0, ddof=1), rtol=1e-12) and none.info["stable_edges"] == 0       # the platform's per-period (T - 1) convention
    many = ca.glasso_stability_selection(z, alpha=0.01, n_subsamples=10, threshold=0.5)
    assert np.allclose(np.diag(many.cov), np.var(z, 0, ddof=1), rtol=1e-8)                                           # the MLE keeps the sample variances on the diagonal
    assert np.abs(many.info["precision"] @ many.cov - np.eye(6)).max() < 1e-9
    # the overall scale of the matrix is T-1 throughout: a pure rescaling of the data rescales the output by the square
    scaled = ca.glasso_stability_selection(z * 3.0, alpha=5.0, n_subsamples=10)
    assert np.allclose(scaled.cov, 9.0 * none.cov)


def test_ledoit_wolf_identity_options_are_backward_compatible_unbiased_and_honour_delta():
    from sklearn.covariance import LedoitWolf

    df = pd.DataFrame(np.random.default_rng(4).standard_normal((120, 6)) * 0.01)
    c0, d0 = pc.ledoit_wolf_shrinkage(df, "identity", annualise=False)
    lw = LedoitWolf().fit(df.to_numpy())
    assert np.allclose(c0.to_numpy(), lw.covariance_, rtol=1e-12) and d0 == lw.shrinkage_                           # default unchanged
    s1 = df.cov().to_numpy()
    m = np.trace(s1) / 6
    c1, d1 = pc.ledoit_wolf_shrinkage(df, "identity", annualise=False, unbiased=True)
    assert d1 == d0 and np.allclose(c1.to_numpy(), d0 * m * np.eye(6) + (1 - d0) * s1)
    assert np.isclose(np.trace(c1.to_numpy()) / np.trace(c0.to_numpy()), 120 / 119)
    c2, d2 = pc.ledoit_wolf_shrinkage(df, "identity", delta=0.3, annualise=False)
    assert d2 == 0.3 and np.allclose(c2.to_numpy(), 0.3 * m * np.eye(6) + 0.7 * s1)
    c3, d3 = pc.ledoit_wolf_shrinkage(df, "identity", delta=0.0, annualise=False)
    assert np.allclose(c3.to_numpy(), s1) and d3 == 0.0
    c4, _ = pc.ledoit_wolf_shrinkage(df, "identity", delta=5.0, annualise=False)                                    # clipped to [0, 1] like the other targets
    assert np.allclose(c4.to_numpy(), m * np.eye(6))
    for tg in ("diagonal", "constant_correlation"):                                                                 # the other targets are untouched by the new flag
        a, da = pc.ledoit_wolf_shrinkage(df, tg, annualise=False, unbiased=True)
        b, db = pc.ledoit_wolf_shrinkage(df, tg, annualise=False)
        assert np.array_equal(a.to_numpy(), b.to_numpy()) and da == db
    ann, _ = pc.ledoit_wolf_shrinkage(df, "identity")
    assert np.allclose(ann.to_numpy(), c0.to_numpy() * pc.ANN)


def test_registry_converts_numerical_breakdowns_to_value_errors_and_keeps_good_results():
    for name in ("factor_informed", "tyler"):
        with pytest.raises(ValueError):
            reg.estimate(name, np.zeros((200, 12)))
    rng = np.random.default_rng(6)
    c = rng.standard_normal((200, 6))
    c[:, 1] = c[:, 0]
    for name in ("graphical_lasso", "glasso_stable"):
        try:
            est, chk = reg.estimate(name, c)
        except ValueError:
            continue
        assert np.all(np.isfinite(est.cov)) and chk.psd
    est, chk = reg.estimate("tyler", rng.standard_normal((200, 6)) * 0.01)
    assert chk.psd and not chk.repaired
