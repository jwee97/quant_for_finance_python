"""Tests written with the fixes of the defects found by the independent verification of section 8 (covariance): they check the *new* behaviour beyond what the verifier's pinned tests assert."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.portfolio import cov_advanced as ca
from src.portfolio import cov_compare as cc
from src.portfolio import cov_realised as cr
from src.portfolio import covariance as pc

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------------------------------------------------- 1. bandwidth per kernel
def test_quadratic_spectral_constant_is_the_bnhls_formula_with_exact_inputs():
    k2 = -36.0 * np.pi ** 2 / 125.0                                                   # k''(0) from the series k = 1 - z^2/10, z = 6 pi x / 5
    e = 1e-3
    assert 2.0 * (float(cr.quadratic_spectral(e)) - 1.0) / e ** 2 == pytest.approx(k2, rel=1e-4)
    assert cr.quadratic_spectral_bandwidth_constant() == pytest.approx((k2 ** 2 / 0.5) ** 0.2, rel=1e-6)          # k_{0,0} = int_0^inf k^2 = 1/2 (Parseval: the Fourier transform is a box)


@pytest.mark.parametrize("kernel", ["parzen", "quadratic_spectral", "bartlett"])
def test_choose_bandwidth_serves_every_kernel_and_realised_kernel_uses_it(kernel):
    cov = np.array([[1e-4, 0.5e-4], [0.5e-4, 1e-4]])
    x = cr.returns_from_prices(cr.simulate_noisy_prices(2000, cov, 2e-4, seed=1)["observed"][0], jitter=2)
    info = cr.choose_bandwidth(x, kernel=kernel)
    assert 1 <= info["H"] <= len(x) - 1 and info["kernel"] == kernel and np.all(info["H_by_asset"] > 0)
    out = cr.realised_kernel(x, kernel=kernel)
    assert out["bandwidth"] == info["H"] and np.all(np.isfinite(out["covariance"]))
    with pytest.raises(ValueError):
        cr.choose_bandwidth(x, kernel="zzz")


def test_quadratic_spectral_bandwidth_scales_as_the_formula_says():
    cov = np.array([[1e-4, 0.5e-4], [0.5e-4, 1e-4]])
    x = cr.returns_from_prices(cr.simulate_noisy_prices(3000, cov, 4e-4, seed=2)["observed"][0], jitter=2)
    qs, pz = cr.choose_bandwidth(x, "quadratic_spectral"), cr.choose_bandwidth(x, "parzen")
    assert np.allclose(qs["H_by_asset"] / pz["H_by_asset"], cr.quadratic_spectral_bandwidth_constant() / cr.parzen_bandwidth_constant())


def test_bartlett_heuristic_bandwidth_is_near_the_empirical_mse_minimiser():
    """The rule minimises the stated MSE; on simulated iid-noise prices the realised-kernel error as a function of H should be minimal in the same region (within a factor 2.5), and the rule must beat H = 1."""
    cov = np.array([[1e-4]])
    n, om = 400, 1.2e-3                                                                 # noisy enough that the optimum is well above 1
    errs = {}
    hs = [1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 90, 130]
    rule = []
    for s in range(120):
        sim = cr.simulate_noisy_prices(n, cov, om, seed=s)["observed"][0]
        x = np.diff(sim, axis=0)
        rule.append(cr.choose_bandwidth(x, "bartlett")["H"])
        for h in hs:
            errs.setdefault(h, []).append((cr.realised_kernel(x, bandwidth=h, kernel="bartlett")["covariance"][0, 0] - cov[0, 0]) ** 2)
    mse = {h: float(np.mean(v)) for h, v in errs.items()}
    best = min(mse, key=mse.get)
    h_rule = int(np.median(rule))
    assert best / 2.5 <= h_rule <= best * 2.5, (best, h_rule, mse)
    assert np.interp(h_rule, hs, [mse[h] for h in hs]) < mse[1] * 0.5


def test_psd_guarantee_flag_is_true_only_where_it_holds():
    rng = np.random.default_rng(0)
    x = np.diff(cr.simulate_noisy_prices(600, np.array([[1e-4, 0.5e-4, 0.2e-4], [0.5e-4, 1e-4, 0.3e-4], [0.2e-4, 0.3e-4, 1e-4]]), 2e-3, seed=3)["observed"][0], axis=0)
    flags = {k: cr.realised_kernel(x, bandwidth=50, kernel=k) for k in cr.KERNELS}
    assert flags["parzen"]["psd_guaranteed"] and flags["bartlett"]["psd_guaranteed"] and not flags["quadratic_spectral"]["psd_guaranteed"]
    for k in ("parzen", "bartlett"):
        assert flags[k]["min_eigenvalue"] >= -1e-12 * np.abs(flags[k]["covariance"]).max()
    assert rng is not None


# ---------------------------------------------------------------------------------------------------------------------- 3. sparse_pairs truth
@pytest.mark.parametrize("n_assets", [5, 6, 13, 20, 40])
def test_sparse_pairs_truth_is_positive_definite_for_every_seed_and_keeps_the_factor_part(n_assets):
    for seed in range(25):
        sim = cc.simulate_factor_returns(60, n_assets, 3, seed, sparse_pairs=True)
        s = sim["true_cov"]
        assert np.linalg.eigvalsh(s).min() > 0
        plain = cc.simulate_factor_returns(60, n_assets, 3, seed)["true_cov"]
        # same B and D draws: the two truths differ only in the pair entries (before the common rescaling, ratio of the traces is 1)
        diff = s - plain
        mask = np.zeros_like(diff, bool)
        for i in range(0, n_assets - 1, 2):
            mask[i, i + 1] = mask[i + 1, i] = True
        assert np.allclose(diff[~mask], 0.0, atol=1e-18) and np.all(diff[mask] > 0)                    # added, not overwritten (and the factor entries are untouched)
        d = np.diag(s)
        r = diff[0, 1] / np.sqrt(d[0] * d[1])                                                          # the added residual covariance is 0.3 sqrt(d_0 d_1) on the d-scale of the residuals
        assert 0.0 < r < 0.3 + 1e-12


def test_sparse_pairs_false_is_unchanged():
    a = cc.simulate_factor_returns(50, 8, 3, 4)
    b = cc.simulate_factor_returns(50, 8, 3, 4, sparse_pairs=False)
    assert np.array_equal(a["true_cov"], b["true_cov"]) and np.array_equal(a["returns"], b["returns"])


# ---------------------------------------------------------------------------------------------------------------------- 5. glasso stability selection
def test_glasso_stability_selection_without_edges_is_the_sample_variance_ddof1_and_precision_inverts_it():
    z = np.random.default_rng(5).standard_normal((300, 5)) * np.array([1.0, 2.0, 0.5, 3.0, 1.5])
    est = ca.glasso_stability_selection(z, alpha=10.0, n_subsamples=10)
    assert np.allclose(np.diag(est.cov), np.var(z, 0, ddof=1), rtol=1e-9)
    assert np.allclose(est.cov @ est.info["precision"], np.eye(5), atol=1e-8)


# ---------------------------------------------------------------------------------------------------------------------- 8. nonlinear shrinkage, p > n
def test_nonlinear_shrinkage_singular_branch_small_exponent_is_finite_positive_and_flagged():
    x = np.random.default_rng(1).standard_normal((30, 60))
    ok = ca.analytical_nonlinear_shrinkage(x)
    assert ok.info["verified"] and not ok.info["bandwidth_beyond_paper_regime"]
    wide = ca.analytical_nonlinear_shrinkage(x, bandwidth_exponent=0.2)
    assert np.all(np.isfinite(wide.cov)) and np.linalg.eigvalsh(wide.cov).min() > 0
    assert not wide.info["verified"] and wide.info["bandwidth_beyond_paper_regime"] and "not verified" in wide.info["reference"]


def test_nonlinear_shrinkage_null_space_value_equals_direct_principal_value_quadrature_even_beyond_the_regime():
    from scipy import integrate

    x = np.random.default_rng(2).standard_normal((30, 60))
    e = 0.2
    est = ca.analytical_nonlinear_shrinkage(x, bandwidth_exponent=e)
    n, p = 29, 60
    h = n ** -e
    lam = est.info["sample_eigenvalues"][p - n:]
    epa = lambda u: 3.0 / (4.0 * np.sqrt(5.0)) * max(1.0 - u * u / 5.0, 0.0)
    hf0 = 0.0
    for c in lam:
        g = lambda t: epa((t - c) / (c * h)) / (c * h)
        lo, hi = c * (1 - np.sqrt(5.0) * h), c * (1 + np.sqrt(5.0) * h)
        hf0 += integrate.quad(g, lo, hi, weight="cauchy", wvar=0.0, epsabs=1e-12, epsrel=1e-12)[0] / np.pi if lo < 0.0 < hi else integrate.quad(lambda t: g(t) / t, lo, hi, epsabs=1e-12, epsrel=1e-12)[0] / np.pi
    hf0 /= len(lam)
    assert np.isclose(est.info["shrunk_eigenvalues"][0], 1.0 / (np.pi * (p - n) / n * hf0), rtol=1e-6)


# ---------------------------------------------------------------------------------------------------------------------- 9. Ledoit-Wolf identity target
def _returns(seed=3, t=80, p=6):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.standard_normal((t, p)) * 0.01 * np.linspace(1, 3, p))


def test_identity_target_default_is_unchanged_and_unbiased_option_and_given_delta_use_t_minus_1():
    from sklearn.covariance import LedoitWolf

    df = _returns()
    base, d0 = pc.ledoit_wolf_shrinkage(df, "identity", annualise=False)
    ref = LedoitWolf().fit(df.to_numpy())
    assert np.array_equal(base.to_numpy(), ref.covariance_) and d0 == float(ref.shrinkage_)                      # backward compatible, bit for bit
    ub, d1 = pc.ledoit_wolf_shrinkage(df, "identity", annualise=False, unbiased=True)
    s1 = df.cov(ddof=1).to_numpy()
    m = np.trace(s1) / 6
    assert d1 == d0 and np.allclose(ub.to_numpy(), d0 * m * np.eye(6) + (1 - d0) * s1)
    assert np.isclose(np.trace(ub.to_numpy()), np.trace(s1))
    given, d2 = pc.ledoit_wolf_shrinkage(df, "identity", delta=0.3, annualise=False)
    assert d2 == 0.3 and np.allclose(given.to_numpy(), 0.3 * m * np.eye(6) + 0.7 * s1)
    assert pc.ledoit_wolf_shrinkage(df, "identity", delta=1.7, annualise=False)[1] == 1.0
