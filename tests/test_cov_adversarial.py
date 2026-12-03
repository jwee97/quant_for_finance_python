"""Independent verification of MASTER_SPEC section 8 (covariance and dependence estimation).

Written by the verifier, not the implementer: no helper of the author's tests is reused, and each check is a re-derivation (direct numerical integration, brute-force iteration, optimisation, Monte Carlo
conjugacy, closed forms from the papers read for this verification) rather than a comparison of the code with itself. Measured numbers are recorded in comments (seeded; Monte Carlo noise noted).
Defects found are pinned with ``xfail(strict=True)`` and described in ``tracking/updates/verify_covariance.json``; nothing in ``src`` was edited.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize
from scipy import stats as sps
from scipy.linalg import fractional_matrix_power, logm

from src.portfolio import cov_advanced as ca
from src.portfolio import cov_compare as cc
from src.portfolio import cov_realised as cr
from src.portfolio import cov_registry as reg
from src.portfolio import cov_spd as spd
from src.portfolio import covariance as pc
from src.probability import dynamic_copula as dcop

warnings.filterwarnings("ignore")
SQ5 = np.sqrt(5.0)


def _rotation(p, rng):
    q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    return q


def _population(p, kind, rng):
    ev = {"two": np.r_[np.full(p // 2, 1.0), np.full(p - p // 2, 3.0)], "spiked": np.r_[[8.0, 5.0, 4.0], np.ones(p - 3)], "id": np.ones(p)}[kind]
    q = _rotation(p, rng)
    return (q * ev) @ q.T


def _draw(sig, n, rng):
    return rng.standard_normal((n, len(sig))) @ np.linalg.cholesky(sig).T


def _fro2(a, b):
    return float(np.sum((a - b) ** 2))


# ======================================================================================================================================================
# 1. analytical nonlinear shrinkage against the paper's equations, computed by quadrature (Ledoit-Wolf 2020, eqs 4.3, 4.7, 4.8, C.4, C.5, C.8)
# ======================================================================================================================================================
def _epa(x):
    return 3.0 / (4.0 * SQ5) * np.maximum(1.0 - x * x / 5.0, 0.0)


def _density_and_hilbert(x, centres, h):
    """f(x) = mean_j k((x - c_j)/(c_j h))/(c_j h) and its Hilbert transform (1/pi) PV int f(t)/(t - x) dt (the paper's definition 2, eq. 3.1: positive when mass lies just above x), the latter by Cauchy-weighted
    quadrature of every kernel component (no closed form used)."""
    f = np.mean([_epa((x - c) / (c * h)) / (c * h) for c in centres])
    hf = 0.0
    for c in centres:
        lo, hi = c * (1 - SQ5 * h), c * (1 + SQ5 * h)
        g = lambda t: _epa((t - c) / (c * h)) / (c * h)
        if lo < x < hi:
            val = integrate.quad(g, lo, hi, weight="cauchy", wvar=x, epsabs=1e-13, epsrel=1e-13)[0]         # PV int g(t)/(t - x) dt
        else:
            val = integrate.quad(lambda t: g(t) / (t - x), lo, hi, epsabs=1e-13, epsrel=1e-13)[0]
        hf += val / np.pi
    return f, hf / len(centres)


def test_nonlinear_shrinkage_equals_the_papers_formula_evaluated_by_direct_quadrature_p_below_n():
    rng = np.random.default_rng(10)
    x = _draw(_population(30, "two", rng), 91, rng)                         # T = 91 -> n = 90, c = 1/3, h = 90^(-1/3) = 0.2231
    est = ca.analytical_nonlinear_shrinkage(x)
    lam = est.info["sample_eigenvalues"]
    n, p = 90, 30
    c, h = p / n, n ** (-1 / 3)
    d_ref = []
    for li in lam:
        f, hf = _density_and_hilbert(li, lam, h)
        d_ref.append(li / ((np.pi * c * li * f) ** 2 + (1 - c - np.pi * c * li * hf) ** 2))
    # measured max relative difference ~1e-9 (quadrature tolerance)
    assert np.allclose(est.info["shrunk_eigenvalues"], d_ref, rtol=1e-6)


def test_nonlinear_shrinkage_singular_branch_equals_appendix_C_evaluated_by_direct_quadrature():
    """p > n (appendix C of the working paper, eqs C.4, C.5 and C.8): nonzero eigenvalues d_i = lam/(pi^2 lam^2 (f^2 + Hf^2)) with the density of the n nonzero eigenvalues, null space
    d_0 = 1/(pi (p - n)/n Hf(0)). Appendix C was read for this verification (econwp264.pdf); the implementer had it 'as remembered'."""
    rng = np.random.default_rng(11)
    x = _draw(_population(40, "two", rng), 21, rng)                          # n = 20 < p = 40, c = 2, h = 20^(-1/3) = 0.368 (< 1/sqrt5)
    est = ca.analytical_nonlinear_shrinkage(x)
    lam = est.info["sample_eigenvalues"]
    p, n = 40, 20
    h = n ** (-1 / 3)
    nz = lam[p - n:]
    d1 = []
    for li in nz:
        f, hf = _density_and_hilbert(li, nz, h)
        d1.append(li / (np.pi ** 2 * li ** 2 * (f * f + hf * hf)))
    hf0 = np.mean([integrate.quad(lambda t, c_=c: _epa((t - c_) / (c_ * h)) / (c_ * h) / (t - 0.0), c * (1 - SQ5 * h), c * (1 + SQ5 * h), epsabs=1e-13, epsrel=1e-13)[0] for c in nz]) / np.pi
    d0 = 1.0 / (np.pi * (p - n) / n * hf0)
    d = est.info["shrunk_eigenvalues"]
    assert not est.info["verified"]                                          # the implementer's flag is stale: the branch agrees with the paper (kept as is, reported)
    assert np.allclose(d[:p - n], d0, rtol=1e-6) and np.allclose(d[p - n:], d1, rtol=1e-6)


@pytest.mark.parametrize("kind,p,t,max_ratio,min_sample_ratio", [("two", 100, 401, 1.25, 2.0), ("spiked", 100, 401, 1.30, 2.5), ("two", 150, 81, 1.30, 4.0), ("spiked", 150, 81, 1.30, 4.0)])
def test_nonlinear_shrinkage_is_close_to_the_oracle_rotation_equivariant_estimator_for_p_below_and_above_n(kind, p, t, max_ratio, min_sample_ratio):
    # measured (6 reps, p/n up to 5): est/oracle 1.03-1.12 (p<n) and 1.05-1.09 (p>n); sample/oracle 2.8-4.2 (p<n) and 8-20 (p>n)
    rng = np.random.default_rng(12)
    sig = _population(p, kind, rng)
    e, s, o = [], [], []
    for _ in range(4):
        x = _draw(sig, t, rng)
        samp = ca.sample_covariance_array(x)
        _, u = np.linalg.eigh(samp)
        o.append(_fro2(ca.oracle_nonlinear_shrinkage(u, sig), sig))
        e.append(_fro2(ca.analytical_nonlinear_shrinkage(x).cov, sig))
        s.append(_fro2(samp, sig))
    assert np.mean(e) / np.mean(o) < max_ratio and np.mean(s) / np.mean(o) > min_sample_ratio


def test_nonlinear_shrinkage_recovers_an_identity_population_and_the_oracle_is_exact_there():
    rng = np.random.default_rng(13)
    x = rng.standard_normal((401, 100))
    d = ca.analytical_nonlinear_shrinkage(x).info["shrunk_eigenvalues"]
    # sample eigenvalues span ~0.25..2.3 here; the shrunk ones stay within a few percent of 1 (measured mean |d - 1| ~ 0.03)
    assert np.mean(np.abs(d - 1)) < 0.06 and np.max(np.abs(d - 1)) < 0.2


def test_nonlinear_shrinkage_near_the_boundary_c_equal_one_is_better_than_the_sample_but_far_from_the_oracle():
    # measured at p = n = 200 (two-point population, 6 reps): est/oracle 2.58, sample/oracle 5.3: the estimator degrades as c -> 1; the documentation's claims are about c well inside (0, 1)
    rng = np.random.default_rng(14)
    sig = _population(120, "two", rng)
    e = s = 0.0
    for _ in range(3):
        x = _draw(sig, 121, rng)
        e += _fro2(ca.analytical_nonlinear_shrinkage(x).cov, sig)
        s += _fro2(ca.sample_covariance_array(x), sig)
    assert e < s


def test_nonlinear_shrinkage_returns_nan_silently_for_a_small_bandwidth_exponent_in_the_singular_branch():
    """DEFECT (low): for c > 1 and ``bandwidth_exponent`` <~ 0.25 the term log((1 + sqrt5 h)/(1 - sqrt5 h)) has a non-positive argument (h = n^-e > 1/sqrt5) and the covariance comes back NaN with no error
    (measured: finite for e = 1/3, NaN for e = 0.2 and 0.1 with n = 29, p = 60). The registry does not expose the parameter, so only direct callers are exposed."""
    x = np.random.default_rng(1).standard_normal((30, 60))
    est = ca.analytical_nonlinear_shrinkage(x, bandwidth_exponent=0.2)
    assert np.all(np.isfinite(est.cov))


test_nonlinear_shrinkage_returns_nan_silently_for_a_small_bandwidth_exponent_in_the_singular_branch = pytest.mark.xfail(
    strict=True, reason="p > n branch: log of a non-positive number when h > 1/sqrt(5): NaN covariance returned without error")(test_nonlinear_shrinkage_returns_nan_silently_for_a_small_bandwidth_exponent_in_the_singular_branch)


# ======================================================================================================================================================
# 2. linear shrinkage: the intensity re-derived, and the platform's own divisor inconsistency
# ======================================================================================================================================================
def _lw_identity_intensity(x):
    t, p = x.shape
    y = x - x.mean(0)
    s = y.T @ y / t
    m = np.trace(s) / p
    d2 = np.sum((s - m * np.eye(p)) ** 2) / p
    b2 = sum(np.sum((np.outer(r, r) - s) ** 2) / p for r in y) / t ** 2
    return min(b2, d2) / d2


def test_linear_shrinkage_identity_intensity_matches_the_papers_formula_and_is_near_the_oracle_intensity():
    rng = np.random.default_rng(15)
    sig = _population(20, "spiked", rng) * 1e-4
    x0 = _draw(sig, 60, rng)
    from sklearn.covariance import LedoitWolf

    assert abs(_lw_identity_intensity(x0) - LedoitWolf().fit(x0).shrinkage_) < 1e-9
    assert abs(ca.linear_shrinkage_reference(x0, "identity")["intensity"] - _lw_identity_intensity(x0)) < 1e-9
    # the intensity estimated from data should be close to the loss-minimising intensity of the population (averaged over many samples)
    grid = np.linspace(0, 1, 41)
    risk = np.zeros(len(grid))
    est = []
    for _ in range(150):
        x = _draw(sig, 60, rng)
        s = x.T @ x / 60 - np.outer(x.mean(0), x.mean(0))
        m = np.trace(s) / 20
        risk += [_fro2(a * m * np.eye(20) + (1 - a) * s, sig) for a in grid]
        est.append(_lw_identity_intensity(x))
    # measured: oracle intensity 0.40 (+-0.025 grid), mean estimated intensity 0.38
    assert abs(grid[np.argmin(risk)] - np.mean(est)) < 0.1


def test_platform_identity_target_uses_divisor_T_while_the_other_targets_use_T_minus_1():
    """Confirms the implementer's finding (existing code, not a defect of the new modules): ``ledoit_wolf_shrinkage(..., 'identity')`` returns scikit-learn's matrix (divisor T)."""
    rng = np.random.default_rng(16)
    df = pd.DataFrame(_draw(_population(8, "spiked", rng) * 1e-4, 80, rng))
    cov_id, delta = pc.ledoit_wolf_shrinkage(df, "identity", annualise=False)
    s0 = np.cov(df.to_numpy().T, ddof=0)
    m = np.trace(s0) / 8
    assert np.allclose(cov_id.to_numpy(), delta * m * np.eye(8) + (1 - delta) * s0)             # divisor T
    cov_dg, d2 = pc.ledoit_wolf_shrinkage(df, "diagonal", delta=0.0, annualise=False)
    assert np.allclose(cov_dg.to_numpy(), df.cov(ddof=1).to_numpy())                            # divisor T - 1
    assert np.isclose(np.trace(cov_id.to_numpy()), np.trace(s0))                                # severity: (T-1)/T = 1.25% at T = 80, 0.4% at T = 250; intensity itself unaffected


@pytest.mark.xfail(strict=True, reason="existing portfolio.covariance.ledoit_wolf_shrinkage ignores the ``delta`` argument for target='identity' (returns before using it) and uses divisor T")
def test_platform_identity_target_honours_a_given_intensity():
    df = pd.DataFrame(_draw(np.eye(5) * 1e-4, 60, np.random.default_rng(2)))
    out, d = pc.ledoit_wolf_shrinkage(df, "identity", delta=0.0, annualise=False)
    assert d == 0.0 and np.allclose(out.to_numpy(), df.cov(ddof=1).to_numpy())


# ======================================================================================================================================================
# 3. Marchenko-Pastur (q > 1 included), eigenvalue cleaning, RIE
# ======================================================================================================================================================
@pytest.mark.parametrize("n_assets,t", [(200, 800), (200, 200), (400, 100)])
def test_mp_edges_and_density_against_simulated_pure_noise_including_q_above_one(n_assets, t):
    rng = np.random.default_rng(17)
    sigma2 = 2.5
    x = rng.standard_normal((t, n_assets)) * np.sqrt(sigma2)
    lam = np.linalg.eigvalsh(x.T @ x / t)
    q = n_assets / t
    lo, hi = ca.mp_edges(q, sigma2)
    assert abs(lam.max() / hi - 1) < 0.06                              # Tracy-Widom fluctuations: measured within 2-3 % at these sizes
    nz = lam[lam > 1e-9]
    assert len(nz) == min(n_assets, t)
    assert nz.min() > lo * 0.8 - 1e-9 if q < 1 else True
    mass = integrate.quad(lambda u: float(ca.mp_density(np.array([u]), q, sigma2)[0]), lo, hi, limit=400, points=[lo + 1e-9])[0]
    assert abs(mass - min(1.0, 1.0 / q)) < 1e-3                         # the continuous part has mass 1 (q <= 1) or 1/q (q > 1; the rest is the atom at zero)
    # the continuous part's mean (q <= 1: sigma2) against the sample
    mean_cont = integrate.quad(lambda u: u * float(ca.mp_density(np.array([u]), q, sigma2)[0]), lo, hi, limit=400)[0] / mass
    assert abs(mean_cont - sigma2) < 1e-3 * sigma2 or q > 1
    assert abs(nz.mean() / mean_cont - 1) < 0.05


def test_fit_noise_variance_recovers_sigma2_and_counts_spikes():
    rng = np.random.default_rng(18)
    n, t = 200, 600
    sig = np.diag(np.r_[np.full(3, 40.0), np.full(n - 3, 2.5)])
    x = rng.standard_normal((t, n)) @ np.sqrt(sig)
    lam = np.linalg.eigvalsh(np.cov(x.T))
    s2, k = ca.fit_noise_variance(lam, n / (t - 1))
    assert k == 3 and abs(s2 / 2.5 - 1) < 0.03                            # measured 2.5 within ~1 %


@pytest.mark.parametrize("n,t", [(60, 240), (150, 100)])
def test_rmt_clipping_is_psd_trace_preserving_and_beats_the_sample_on_a_spiked_population_including_q_above_one(n, t):
    rng = np.random.default_rng(19)
    sig = np.diag(np.r_[[12.0, 8.0, 6.0], np.ones(n - 3)])
    x = rng.standard_normal((t, n)) @ np.sqrt(sig)
    est = ca.rmt_clip_covariance(x, on="covariance")
    s = ca.sample_covariance_array(x)
    assert np.isclose(np.trace(est.cov), np.trace(s), rtol=1e-10)
    assert np.linalg.eigvalsh(est.cov).min() >= -1e-10
    assert est.info["n_signal"] == 3
    assert _fro2(est.cov, sig) < 0.6 * _fro2(s, sig)                      # measured ratio ~0.05-0.2


def test_rie_beats_the_sample_and_is_near_the_oracle_and_recovers_identity():
    rng = np.random.default_rng(20)
    p, t = 100, 401
    sig = _population(p, "two", rng)
    e = s = o = 0.0
    for _ in range(4):
        x = _draw(sig, t, rng)
        samp = ca.sample_covariance_array(x)
        # work on the correlation scale like the estimator does: compare covariances after the same volatility rescaling
        _, u = np.linalg.eigh(samp)
        o += _fro2(ca.oracle_nonlinear_shrinkage(u, sig), sig)
        e += _fro2(ca.rie_cleaning(x).cov, sig)
        s += _fro2(samp, sig)
    assert e < 0.6 * s and e / o < 2.5                                     # measured below in the record (see json)
    ident = ca.rie_cleaning(rng.standard_normal((801, 100)))
    xi = ident.info["cleaned_eigenvalues"]
    assert np.mean(np.abs(xi - np.mean(xi))) < 0.1 * np.mean(xi) + 0.05


# ======================================================================================================================================================
# 4. eigenvector overlap, spiked theory, regularised eigenvectors (own construction)
# ======================================================================================================================================================
def test_overlap_matrix_rows_and_columns_sum_to_one_and_spike_theory_matches_simulation():
    rng = np.random.default_rng(21)
    q = rng.standard_normal((30, 30))
    v1, v2 = np.linalg.qr(q)[0], np.linalg.qr(rng.standard_normal((30, 30)))[0]
    o = ca.eigenvector_overlap(v1, v2)
    assert np.allclose(o.sum(0), 1) and np.allclose(o.sum(1), 1)
    n, t, ell = 200, 800, 3.0                                              # q = 1/4
    sig = np.eye(n)
    sig[0, 0] = ell
    vals = []
    for _ in range(12):
        x = rng.standard_normal((t, n)) * np.sqrt(np.diag(sig))
        w, v = np.linalg.eigh(np.cov(x.T))
        vals.append((w[-1], v[0, -1] ** 2))
    th = ca.spike_overlap_theory(ell, n / (t - 1))
    m = np.mean(vals, 0)
    assert abs(m[0] / th["eigenvalue"] - 1) < 0.03 and abs(m[1] - th["overlap"]) < 0.03       # measured 0.836 vs 0.833 for the overlap
    # BBP threshold: just below 1 + sqrt(q) the leading eigenvector carries ~no information about the spike
    sub = ca.spike_overlap_theory(1.0 + np.sqrt(0.25) - 0.05, 0.25)
    assert sub["overlap"] == 0.0 and not sub["detectable"]
    ev = []
    for _ in range(8):
        sig2 = np.eye(n)
        sig2[0, 0] = 1.0 + 0.5 - 0.3
        x = rng.standard_normal((t, n)) * np.sqrt(np.diag(sig2))
        w, v = np.linalg.eigh(np.cov(x.T))
        ev.append(v[0, -1] ** 2)
    assert np.mean(ev) < 0.05                                              # subcritical: overlap near 1/n scale, measured ~0.01-0.02


def test_regularised_eigenvectors_psd_trace_and_noise_reduction_in_a_spiked_population():
    rng = np.random.default_rng(22)
    n, t = 40, 150
    sig = np.diag(np.r_[[10.0, 6.0], np.ones(n - 2)])
    q = _rotation(n, rng)
    sig = q @ sig @ q.T
    sample_loss, boot_loss = [], []
    for _ in range(6):
        x = _draw(sig, t, rng)
        est = ca.regularised_eigenvector_covariance(x, n_signal=2, method="bootstrap", n_boot=25, seed=1)
        s = ca.sample_covariance_array(x)
        assert np.linalg.eigvalsh(est.cov).min() > 0 and est.info["trace_preserved"]
        assert np.isclose(np.trace(est.cov), np.trace(s), rtol=1e-9)
        sample_loss.append(_fro2(s, sig))
        boot_loss.append(_fro2(est.cov, sig))
    # measured: bootstrap-regularised loss ~0.25 of the sample's. This is the module's own construction: the test checks what it claims (PSD, trace, less noise), not a published result
    assert np.mean(boot_loss) < 0.6 * np.mean(sample_loss)


# ======================================================================================================================================================
# 5. factor models and POET: parameter recovery on a known approximate factor model
# ======================================================================================================================================================
def _factor_model(n, t, k, rng, residual_pairs=True, strength=1.0):
    b = rng.standard_normal((n, k)) * strength
    d = rng.uniform(0.5, 1.5, n)
    r = np.diag(d)
    if residual_pairs:
        for i in range(0, n - 1, 2):
            r[i, i + 1] = r[i + 1, i] = 0.4 * np.sqrt(d[i] * d[i + 1])
    sig = b @ b.T + r
    x = rng.standard_normal((t, k)) @ b.T + rng.standard_normal((t, n)) @ np.linalg.cholesky(r).T
    return x, sig, b, r


def test_bai_ng_and_pca_factors_recover_the_number_of_factors():
    rng = np.random.default_rng(23)
    for k in (1, 2, 4):
        x, *_ = _factor_model(60, 300, k, rng, strength=1.0)
        assert ca.bai_ng_number_of_factors(x)["k"] == k


def test_poet_recovers_factor_count_loadings_space_and_residual_sparsity_and_beats_the_sample():
    rng = np.random.default_rng(24)
    n, t, k = 60, 200, 2
    x, sig, b, r = _factor_model(n, t, k, rng)
    est = ca.poet_covariance(x, c="cv", seed=1)
    s = ca.sample_covariance_array(x)
    assert est.info["n_factors"] == k
    w, v = np.linalg.eigh(est.cov)
    wb, vb = np.linalg.eigh(b @ b.T)
    ang = np.linalg.norm(v[:, -k:].T @ vb[:, -k:]) ** 2 / k                    # mean squared cosine of principal angles with the true loadings space
    assert ang > 0.97
    truth_zero = np.abs(r) < 1e-12
    np.fill_diagonal(truth_zero, False)
    sw, sv = np.linalg.eigh(s)
    zeroed = np.abs(est.cov - (sv[:, -k:] * sw[-k:]) @ sv[:, -k:].T) < 1e-14
    assert zeroed[truth_zero].mean() > 0.8                                       # share of truly-zero residual entries set to zero: measured 0.91 (C = 0.5 by cross-validation); 0.0 of the truly non-zero ones
    assert zeroed[~truth_zero & ~np.eye(n, dtype=bool)].mean() < 0.2
    assert np.linalg.eigvalsh(est.cov).min() > 0
    assert _fro2(est.cov, sig) < _fro2(s, sig)                                   # measured POET 0.96 x the sample's squared Frobenius loss (strong factors, T = 200, N = 60: the gain is small)


@pytest.mark.parametrize("threshold", ["soft", "hard"])
def test_poet_threshold_formulas_on_a_hand_checkable_residual(threshold):
    rng = np.random.default_rng(25)
    x, *_ = _factor_model(30, 150, 2, rng)
    est = ca.poet_covariance(x, n_factors=2, c=1.0, threshold=threshold, adaptive=False)
    s, low, r, scale, omega = ca._poet_parts(x, 2, False)
    omega_ref = 1 / np.sqrt(30) + np.sqrt(np.log(30) / 150)
    assert np.isclose(omega, omega_ref)
    tau = 1.0 * omega_ref * np.sqrt(np.outer(np.diag(r), np.diag(r)))
    ref = np.where(np.abs(r) > tau, np.sign(r) * (np.abs(r) - tau), 0.0) if threshold == "soft" else np.where(np.abs(r) >= tau, r, 0.0)
    ref[np.diag_indices(30)] = np.diag(r)
    assert np.allclose(est.cov, low + ref)


def test_factor_informed_recovers_known_loadings_with_observed_factors():
    rng = np.random.default_rng(26)
    t, n, k = 4000, 8, 2
    f = rng.standard_normal((t, k)) * [0.02, 0.01]
    b = rng.standard_normal((n, k))
    d = rng.uniform(0.5, 1.0, n) * 1e-4
    x = f @ b.T + rng.standard_normal((t, n)) * np.sqrt(d)
    est = ca.factor_informed_covariance(x, factors=f)
    truth = b @ np.diag([0.02 ** 2, 0.01 ** 2]) @ b.T + np.diag(d)
    assert np.linalg.norm(est.cov - truth) / np.linalg.norm(truth) < 0.05


def test_dynamic_factor_tracks_a_volatility_shift_that_the_static_factor_covariance_misses_and_uses_only_rows_given():
    rng = np.random.default_rng(27)
    n, t = 25, 700
    b = rng.standard_normal((n, 2)) / np.sqrt(2)
    vol = np.r_[np.full(400, 1.0), np.full(300, 3.0)]
    f = rng.standard_normal((t, 2)) * vol[:, None]
    x = (f @ b.T + rng.standard_normal((t, n)) * 0.7) * 0.01
    truth_end = (b @ b.T * 9.0 + 0.49 * np.eye(n)) * 1e-4
    dyn = ca.dynamic_factor_covariance(x, n_factors=2, window=252, halflife=20.0).cov
    stat = ca.factor_informed_covariance(x[:700], n_factors=2).cov                       # whole-sample static
    assert _fro2(dyn, truth_end) < 0.5 * _fro2(stat, truth_end)                           # measured ratio ~0.3
    y = x.copy()
    y[500:] = rng.standard_normal((200, n))                                              # rewrite the future after row 500
    a1 = ca.dynamic_factor_covariance(x[:500], n_factors=2).cov
    a2 = ca.dynamic_factor_covariance(y[:500], n_factors=2).cov
    assert np.array_equal(a1, a2)


# ======================================================================================================================================================
# 6. robust scatter
# ======================================================================================================================================================
def test_tyler_equals_a_brute_force_fixed_point_is_scale_free_and_affine_equivariant():
    rng = np.random.default_rng(28)
    n, t = 6, 400
    a = rng.standard_normal((n, n))
    sig = a @ a.T + np.eye(n)
    x = rng.standard_normal((t, n)) @ np.linalg.cholesky(sig).T * np.sqrt(3 / rng.chisquare(3, t))[:, None]
    est = ca.tyler_scatter(x, center="zero", tol=1e-13)
    v = np.eye(n)
    for _ in range(50000):
        dd = np.einsum("ti,ij,tj->t", x, np.linalg.inv(v), x)
        vn = n / t * (x / dd[:, None]).T @ x
        vn *= n / np.trace(vn)
        if np.abs(vn - v).max() < 1e-15:
            v = vn
            break
        v = vn
    assert np.abs(est.info["shape"] - v).max() < 1e-10                                    # measured 6e-14
    assert np.isclose(np.trace(est.info["shape"]), n)
    e2 = ca.tyler_scatter(x * rng.uniform(0.1, 10, t)[:, None], center="zero", tol=1e-13)
    assert np.abs(e2.info["shape"] - est.info["shape"]).max() < 1e-9                       # invariant to per-observation rescaling (measured 1e-16)
    g = rng.standard_normal((n, n)) + 3 * np.eye(n)
    e3 = ca.tyler_scatter(x @ g.T, center="zero", tol=1e-13)
    expect = g @ v @ g.T
    expect *= n / np.trace(expect)
    assert np.abs(e3.info["shape"] - expect).max() < 1e-7 * np.abs(expect).max()


def test_tyler_shape_is_more_accurate_than_the_sample_covariance_under_t3_tails_and_unchanged_by_the_tail():
    rng = np.random.default_rng(29)
    n, t = 8, 300
    a = rng.standard_normal((n, n))
    sig = a @ a.T + np.eye(n)
    shape_true = sig * n / np.trace(sig)
    err_t, err_s, err_g = [], [], []
    for _ in range(40):
        z = rng.standard_normal((t, n)) @ np.linalg.cholesky(sig).T
        xt = z * np.sqrt(3 / rng.chisquare(3, t))[:, None]
        for x, store in ((xt, err_t), (z, err_g)):
            sh = ca.tyler_scatter(x, center="mean").info["shape"]
            store.append(np.linalg.norm(sh - shape_true))
        s = np.cov(xt.T)
        err_s.append(np.linalg.norm(s * n / np.trace(s) - shape_true))
    # measured (40 reps, N = 8, T = 300): median shape error Tyler t(3) 0.55, sample covariance t(3) 1.07, Tyler Gaussian ~0.5: distribution-free (the documentation's 0.52 vs 1.51 is for another design)
    assert np.median(err_t) < 0.7 * np.median(err_s) and abs(np.median(err_t) / np.median(err_g) - 1) < 0.35


def test_huber_is_consistent_at_the_gaussian_and_resists_contamination():
    rng = np.random.default_rng(30)
    n = 4
    a = rng.standard_normal((n, n))
    sig = a @ a.T + np.eye(n)
    x = rng.standard_normal((30000, n)) @ np.linalg.cholesky(sig).T
    est = ca.huber_covariance(x)
    assert est.info["converged"] and np.linalg.norm(est.cov - sig) / np.linalg.norm(sig) < 0.03        # measured ~0.01
    y = x[:3000].copy()
    y[:150] = rng.standard_normal((150, n)) * 12 + 20                                                  # 5 % gross outliers
    hub = ca.huber_covariance(y).cov
    smp = np.cov(y.T)
    assert np.linalg.norm(hub - sig) < 0.3 * np.linalg.norm(smp - sig)


def test_student_t_em_recovers_nu_and_the_covariance_and_satisfies_the_score_equation():
    rng = np.random.default_rng(31)
    n, nu = 3, 4.0
    a = rng.standard_normal((n, n))
    psi = a @ a.T + np.eye(n)
    x = rng.standard_normal((40000, n)) @ np.linalg.cholesky(psi).T / np.sqrt(rng.chisquare(nu, 40000) / nu)[:, None]
    est = ca.student_t_covariance(x)
    assert abs(est.info["nu"] - nu) <= 1.0                                                              # grid 3,4,5: measured 4
    assert np.linalg.norm(est.info["scatter"] - psi) / np.linalg.norm(psi) < 0.05
    mu, ps = est.info["location"], est.info["scatter"]
    z = x - mu
    d2 = np.einsum("ti,ij,tj->t", z, np.linalg.inv(ps), z)
    w = (est.info["nu"] + n) / (est.info["nu"] + d2)
    assert np.abs(ps - (w[:, None] * z).T @ z / len(x)).max() < 1e-6 * np.abs(ps).max()                 # fixed point of the EM = ML score equation for the scatter
    assert np.allclose(est.cov, ps * est.info["nu"] / (est.info["nu"] - 2))


# ======================================================================================================================================================
# 7. sparse precision, stability selection, constrained MLE
# ======================================================================================================================================================
def test_constrained_mle_has_the_right_zero_pattern_and_matches_the_empirical_moments_on_the_edges():
    rng = np.random.default_rng(32)
    n = 6
    s = np.cov(rng.standard_normal((200, n)).T)
    adj = np.zeros((n, n), bool)
    for i, j in [(0, 1), (1, 2), (3, 4), (0, 5)]:
        adj[i, j] = adj[j, i] = True
    w = ca.constrained_gaussian_mle(s, adj)
    th = np.linalg.inv(w)
    off = ~np.eye(n, dtype=bool)
    assert np.abs(th[off & ~adj]).max() < 1e-7 and np.allclose(np.diag(w), np.diag(s), atol=1e-8) and np.allclose(w[adj], s[adj], atol=1e-8)
    # the constrained MLE maximises the Gaussian likelihood over matrices with that zero pattern: a random feasible competitor must not do better
    ll = lambda t_: np.linalg.slogdet(t_)[1] - np.trace(s @ t_)
    comp = th + 0.01 * (adj | np.eye(n, dtype=bool)) * rng.standard_normal((n, n))
    comp = (comp + comp.T) / 2 + 0 * comp
    if np.linalg.eigvalsh(comp).min() > 0:
        assert ll(th) >= ll(comp) - 1e-12


def test_graphical_lasso_kkt_hold_for_the_platform_solver_and_two_variable_case_is_analytic():
    from sklearn.covariance import GraphicalLasso

    rng = np.random.default_rng(33)
    z = rng.standard_normal((300, 5))
    z[:, 1] += 0.6 * z[:, 0]
    z[:, 3] += 0.5 * z[:, 2]
    z = (z - z.mean(0)) / z.std(0, ddof=1)
    g = GraphicalLasso(alpha=0.1, tol=1e-10, max_iter=2000).fit(z)
    sig, th, s = g.covariance_, g.precision_, np.cov(z.T, ddof=0)
    off = ~np.eye(5, dtype=bool)
    nz = off & (np.abs(th) > 1e-8)
    assert np.abs(sig[nz] - s[nz] - 0.1 * np.sign(th[nz])).max() < 1e-4
    zer = off & ~nz
    assert (np.abs(sig[zer] - s[zer]) <= 0.1 + 1e-4).all()
    # two variables, correlation r: off-diagonal precision is zero iff |r| <= alpha (the diagonal is not penalised in scikit-learn)
    for r, expect_zero in ((0.05, True), (0.3, False)):
        x2 = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], 5000)
        x2 = (x2 - x2.mean(0)) / x2.std(0)
        s2 = np.cov(x2.T, ddof=0)
        zero = abs(GraphicalLasso(alpha=0.1, tol=1e-10).fit(x2).precision_[0, 1]) < 1e-8
        assert zero == (abs(s2[0, 1]) <= 0.1) == expect_zero


def test_glasso_stability_selection_recovers_a_known_graph_and_reports_the_bound():
    rng = np.random.default_rng(34)
    n, t = 8, 600
    th = np.eye(n) * 2
    for i, j in [(0, 1), (2, 3), (4, 5)]:
        th[i, j] = th[j, i] = 0.9
    x = rng.multivariate_normal(np.zeros(n), np.linalg.inv(th), t)
    est = ca.glasso_stability_selection(x, alpha=0.08, n_subsamples=30, threshold=0.8, seed=1)
    freq = est.info["selection_frequency"]
    for i, j in [(0, 1), (2, 3), (4, 5)]:
        assert freq[i, j] > 0.9
    assert est.info["stable_edges"] <= 5
    q, pairs, thr = est.info["edges_per_subsample"], est.info["candidate_pairs"], 0.8
    assert np.isclose(est.info["expected_false_edges_bound"], q ** 2 / ((2 * thr - 1) * pairs))        # Meinshausen-Buhlmann (2010) theorem 1: E[V] <= q^2 / ((2 pi_thr - 1) p)


@pytest.mark.xfail(strict=True, reason="glasso_stability_selection deflates the variances twice: standardised data have divisor-T covariance (T-1)/T on the diagonal AND the result is multiplied by (T-1)/T again")
def test_glasso_stability_selection_diagonal_equals_a_sample_variance():
    z = np.random.default_rng(3).standard_normal((200, 6))
    est = ca.glasso_stability_selection(z, alpha=5.0, n_subsamples=10)                    # a penalty this large selects no edge: the estimate must be the diagonal sample variance
    d = np.diag(est.cov)
    v1, v0 = np.var(z, 0, ddof=1), np.var(z, 0, ddof=0)
    assert np.allclose(d, v1) or np.allclose(d, v0)                                       # measured diag/var(ddof=1) = (199/200)^2 = 0.990025


# ======================================================================================================================================================
# 8. Bayesian NIW: conjugacy by density identity and by Monte Carlo
# ======================================================================================================================================================
def test_niw_posterior_is_conjugate_log_prior_plus_loglik_minus_log_posterior_is_constant():
    rng = np.random.default_rng(35)
    n, t = 3, 25
    x = rng.standard_normal((t, n)) * 0.02 + 0.001
    k0, kappa0 = 6.0, 4.0
    tgt = np.diag([4e-4, 5e-4, 3e-4])
    est = ca.bayesian_covariance(x, prior_obs=k0, prior_target=tgt, kappa0=kappa0)
    nu0 = n + 1 + k0
    nut = est.info["posterior_df"]
    psit = est.cov * (nut - n - 1)
    kt = kappa0 + t
    mut = est.info["posterior_location"]
    mu0 = np.zeros(n)
    assert np.isclose(nut, nu0 + t)

    def log_joint_minus_post(mu, sg):
        lp = sps.invwishart(df=nu0, scale=k0 * tgt).logpdf(sg) + sps.multivariate_normal(mu0, sg / kappa0).logpdf(mu)
        ll = sum(sps.multivariate_normal(mu, sg).logpdf(r) for r in x)
        post = sps.invwishart(df=nut, scale=psit).logpdf(sg) + sps.multivariate_normal(mut, sg / kt).logpdf(mu)
        return lp + ll - post

    vals = []
    for _ in range(5):
        a = rng.standard_normal((n, n)) * 0.01
        sg = a @ a.T + np.diag([3e-4, 4e-4, 5e-4])
        vals.append(log_joint_minus_post(rng.standard_normal(n) * 0.01, sg))
    assert np.ptp(vals) < 1e-6                                                                # the marginal-likelihood constant: identical for every (mu, Sigma)


def test_niw_credible_intervals_are_calibrated_when_the_prior_is_true():
    rng = np.random.default_rng(36)
    n, nu0, k0 = 3, 3 + 1 + 7, 7.0
    tgt = np.eye(3) * 4e-4
    hits = 0
    reps = 300
    for r in range(reps):
        sg = sps.invwishart(df=nu0, scale=k0 * tgt).rvs(random_state=int(rng.integers(1 << 30)))
        xx = rng.multivariate_normal(np.zeros(3), sg, 60)
        e = ca.bayesian_covariance(xx, prior_obs=k0, prior_target=tgt, n_draws=300, seed=r)
        hits += e.info["lower"][0, 0] <= sg[0, 0] <= e.info["upper"][0, 0]
    assert 0.83 <= hits / reps <= 0.95                                                          # nominal 0.90; measured 0.885 (binomial sd 0.017)


# ======================================================================================================================================================
# 9. SPD geometry
# ======================================================================================================================================================
def _spd(n, rng, cond=1e3):
    q = _rotation(n, rng)
    w = np.exp(rng.uniform(0, np.log(cond), n))
    return (q * w) @ q.T


def test_airm_distance_matches_the_matrix_logarithm_definition_and_is_a_metric_invariant_under_congruence_and_inversion():
    rng = np.random.default_rng(37)
    ms = [_spd(5, rng, c) for c in (10, 1e3, 1e8, 1e10)]
    for a in ms:
        for b in ms:
            ah = fractional_matrix_power(a, -0.5)
            ref = np.linalg.norm(logm(ah @ b @ ah).real)
            assert np.isclose(spd.airm_distance(a, b), ref, rtol=1e-6, atol=1e-8)
            g = rng.standard_normal((5, 5)) + 4 * np.eye(5)
            if np.linalg.cond(g) < 20:
                assert np.isclose(spd.airm_distance(g @ a @ g.T, g @ b @ g.T), spd.airm_distance(a, b), rtol=1e-6, atol=1e-8)
            assert np.isclose(spd.airm_distance(np.linalg.inv(a), np.linalg.inv(b)), spd.airm_distance(a, b), rtol=1e-6, atol=1e-8)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                assert spd.airm_distance(ms[i], ms[k]) <= spd.airm_distance(ms[i], ms[j]) + spd.airm_distance(ms[j], ms[k]) + 1e-8
                assert spd.log_euclidean_distance(ms[i], ms[k]) <= spd.log_euclidean_distance(ms[i], ms[j]) + spd.log_euclidean_distance(ms[j], ms[k]) + 1e-8
    # log-Euclidean is invariant under orthogonal but NOT general congruence
    a, b = ms[1], ms[2]
    g = np.diag([1.0, 5.0, 0.2, 1.0, 3.0])
    assert abs(spd.log_euclidean_distance(g @ a @ g, g @ b @ g) - spd.log_euclidean_distance(a, b)) > 1e-3
    qo = _rotation(5, rng)
    assert np.isclose(spd.log_euclidean_distance(qo @ a @ qo.T, qo @ b @ qo.T), spd.log_euclidean_distance(a, b), rtol=1e-8)


def test_geodesic_endpoints_constant_speed_and_riccati_midpoint():
    rng = np.random.default_rng(38)
    a, b = _spd(4, rng, 50), _spd(4, rng, 200)
    for metric in spd.METRICS:
        assert np.allclose(spd.geodesic(a, b, 0.0, metric), a, rtol=1e-8, atol=1e-10) and np.allclose(spd.geodesic(a, b, 1.0, metric), b, rtol=1e-8, atol=1e-10)
        total = spd.distance(a, b, metric)
        for t in (0.2, 0.5, 0.9):
            g = spd.geodesic(a, b, t, metric)
            assert np.isclose(spd.distance(a, g, metric), t * total, rtol=1e-7) and np.isclose(spd.distance(g, b, metric), (1 - t) * total, rtol=1e-7)
            assert np.linalg.eigvalsh(g).min() > 0
    m = spd.geometric_mean_two(a, b)
    assert np.allclose(m @ np.linalg.inv(a) @ m, b, rtol=1e-8, atol=1e-10)                      # Riccati: X A^-1 X = B


def test_frechet_mean_equals_a_generic_optimiser_and_the_two_means_share_the_determinant():
    rng = np.random.default_rng(39)
    mats = [_spd(5, rng, 30) for _ in range(4)]
    w = np.array([0.1, 0.2, 0.3, 0.4])
    fm = spd.frechet_mean(mats, w)
    assert fm["converged"] and fm["gradient_norm"] < 1e-10
    f = lambda m_: sum(wi * spd.airm_distance(m_, a) ** 2 for wi, a in zip(w, mats))

    def par(v):
        l = np.zeros((5, 5))
        l[np.tril_indices(5)] = v
        return l @ l.T + 1e-9 * np.eye(5)

    r = optimize.minimize(lambda v: f(par(v)), np.linalg.cholesky(fm["mean"] + 0.3 * np.eye(5))[np.tril_indices(5)], method="BFGS", options={"gtol": 1e-9, "maxiter": 3000})
    assert f(fm["mean"]) <= r.fun + 1e-9 and abs(f(fm["mean"]) - r.fun) < 1e-6                 # measured 6.683126884646 vs 6.683126884646
    le = spd.frechet_mean(mats, w, metric="log_euclidean")["mean"]
    assert np.isclose(np.linalg.slogdet(le)[1], np.linalg.slogdet(fm["mean"])[1], rtol=1e-9)
    assert np.isclose(np.linalg.slogdet(le)[1], sum(wi * np.linalg.slogdet(a)[1] for wi, a in zip(w, mats)))
    am = sum(wi * a for wi, a in zip(w, mats))
    assert np.linalg.eigvalsh(am - fm["mean"]).min() > -1e-9                                     # AM >= Frechet mean in the Loewner order
    # near-singular input still gives an SPD mean
    ns = [_spd(5, rng, 1e12) for _ in range(3)]
    assert np.linalg.eigvalsh(spd.frechet_mean(ns)["mean"]).min() > 0


def test_spd_interpolation_validation_and_refusals():
    rng = np.random.default_rng(40)
    a, b = _spd(3, rng), _spd(3, rng)
    with pytest.raises(ValueError):
        spd.spd_interpolate([0, 0], [a, b], [0.5])
    with pytest.raises(ValueError):
        spd.airm_distance(a, -b)
    with pytest.raises(ValueError):
        spd.airm_distance(a, np.full((3, 3), np.nan))
    out = spd.spd_interpolate([0.0, 1.0], [a, b], [-1.0, 0.5, 2.0])
    assert np.allclose(out[0], a) and np.allclose(out[2], b) and np.allclose(out[1], spd.geometric_mean_two(a, b))


# ======================================================================================================================================================
# 10. regime mixtures
# ======================================================================================================================================================
def test_mixture_arithmetic_is_the_law_of_total_covariance_and_weighted_moments_are_scale_free():
    rng = np.random.default_rng(41)
    covs = [np.diag([1.0, 2.0]), np.array([[3.0, 1.0], [1.0, 2.0]])]
    means = [np.array([0.0, 0.0]), np.array([1.0, -1.0])]
    pi = np.array([0.3, 0.7])
    est = ca.regime_mixture_covariance(covs, pi, means=means)
    comp = rng.choice(2, 400000, p=pi)
    draw = np.vstack([rng.multivariate_normal(means[c], covs[c], int(np.sum(comp == c))) for c in range(2)])
    assert np.abs(np.cov(draw.T) - est.cov).max() < 0.02
    x = rng.standard_normal((300, 3))
    p = rng.dirichlet([1, 1], 300)
    m1, c1, _ = ca.probability_weighted_covariances(x, p)
    m2, c2, _ = ca.probability_weighted_covariances(x, p * 7.0)
    assert all(np.allclose(a, b) for a, b in zip(c1, c2))
    onehot = np.zeros((300, 2))
    onehot[:100, 0] = 1
    onehot[100:, 1] = 1
    _, c3, _ = ca.probability_weighted_covariances(x, onehot)
    assert np.allclose(c3[0], np.cov(x[:100].T)) and np.allclose(c3[1], np.cov(x[100:].T))
    # a Frechet mixture of identical regimes is that regime; log-Euclidean det = geometric mean of dets, below the arithmetic one
    a, b = np.diag([1.0, 4.0]), np.diag([9.0, 1.0])
    for kind in ("log_euclidean", "affine_invariant"):
        mix = ca.regime_mixture_covariance([a, b], [0.5, 0.5], kind=kind).cov
        assert np.isclose(np.linalg.det(mix), np.sqrt(np.linalg.det(a) * np.linalg.det(b)), rtol=1e-8)
    with pytest.raises(ValueError):
        ca.regime_mixture_covariance([a, b], [0.5, 0.6])


def test_regime_mixture_forecast_uses_only_the_rows_given():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((400, 3)) * 0.01
    p = rng.dirichlet([1, 1], 400)
    base = ca.regime_mixture_forecast(x[:300], p[:300]).cov
    x2, p2 = x.copy(), p.copy()
    x2[300:] = rng.standard_normal((100, 3))
    p2[300:] = 0.5
    assert np.array_equal(base, ca.regime_mixture_forecast(x2[:300], p2[:300]).cov)


# ======================================================================================================================================================
# 11. realised covariance and kernels
# ======================================================================================================================================================
def _brute_kernel(x, h_bw, kfun):
    n = len(x)
    out = np.zeros((x.shape[1],) * 2)
    for h in range(-h_bw, h_bw + 1):
        w = float(kfun(abs(h) / (h_bw + 1.0)))
        g = sum(np.outer(x[j], x[j - abs(h)]) for j in range(abs(h), n))
        out += w * (g if h >= 0 else g.T)
    return out


def test_realised_kernel_equals_a_brute_force_double_loop_and_parzen_is_the_papers_function():
    x = np.random.default_rng(43).standard_normal((120, 3)) * 0.01
    for kern, f in (("parzen", cr.parzen), ("bartlett", cr.bartlett), ("quadratic_spectral", cr.quadratic_spectral)):
        res = cr.realised_kernel(x, bandwidth=7, kernel=kern)
        assert np.allclose(res["covariance"], _brute_kernel(x, 7, f), rtol=1e-12, atol=1e-18)
    u = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    assert np.allclose(cr.parzen(u), [1.0, 1 - 6 * 0.0625 + 6 * 0.015625, 0.25, 2 * 0.25 ** 3, 0.0, 0.0])
    # k(0) = 1, k'(0) = 0, k''(0) = -12 for Parzen
    e = 1e-4
    assert abs((cr.parzen(e) - 1) / e) < 1e-3 and abs((cr.parzen(e) - 2 + cr.parzen(-e)) / e ** 2 + 12) < 1e-2
    c = cr.parzen_bandwidth_constant()
    k00 = 151.0 / 560.0                                                                        # exact int_0^1 k_P^2
    assert np.isclose(c, (144.0 / k00) ** 0.2) and abs(c - 3.5117) < 1e-3                       # the paper prints k_{.0,0} = 0.269 -> 3.51 (text) ; 3.5134 only from the rounded constant


def test_realised_variance_noise_bias_formula_and_kernel_consistency_on_simulated_noisy_prices():
    cov = np.array([[1e-4, 0.5e-4], [0.5e-4, 1e-4]])
    om, nn = 2e-4, 23400
    rv, rk, rv5 = [], [], []
    for s in range(14):
        sim = cr.simulate_noisy_prices(nn, cov, om, seed=s)
        obs = sim["observed"][0]
        rv.append(cr.realised_covariance(np.diff(obs, axis=0))[0, 0] / cov[0, 0])
        rv5.append(cr.realised_covariance(np.diff(obs, axis=0), step=300)[0, 0] / cov[0, 0])
        rk.append(cr.realised_kernel(cr.returns_from_prices(obs, jitter=2))["covariance"][0, 0] / cov[0, 0])
    theory = 1 + 2 * nn * om ** 2 / cov[0, 0]                                                   # E[RV] = IV + 2 n omega^2
    assert abs(np.mean(rv) / theory - 1) < 0.01                                                 # measured 19.70 against 19.72
    assert abs(np.mean(rk) - 1) < 0.08 and abs(np.mean(rv5) - 1) < 0.15                         # measured RK 1.03 (sd ~0.06), 5-minute (300-tick) subsampled RV 1.06 +- 0.1 (documented 1.06)
    assert np.std(rk) < np.std(rv5) * 1.5 or np.std(rk) < 0.1


def test_realised_kernel_is_positive_semidefinite_for_parzen_and_bartlett_across_random_noisy_inputs():
    rng = np.random.default_rng(44)
    worst = np.inf
    for s in range(40):
        n = int(rng.integers(40, 400))
        p = int(rng.integers(2, 7))
        a = rng.standard_normal((p, p))
        cov = (a @ a.T + 0.1 * np.eye(p)) * 1e-4
        x = np.diff(cr.simulate_noisy_prices(n, cov, 1e-3, seed=s)["observed"][0], axis=0)
        for kern in ("parzen", "bartlett"):
            r = cr.realised_kernel(x, bandwidth=int(rng.integers(1, n // 3)), kernel=kern)
            worst = min(worst, r["min_eigenvalue"] / np.abs(r["covariance"]).max())
    assert worst > -1e-10


def test_quadratic_spectral_kernel_psd_claim():
    """DEFECT (low-medium, over-claim): ``realised_kernel`` returns ``psd_guaranteed = True`` for the quadratic-spectral weight, but the QS function has infinite support and the sum is truncated at H:
    the truncated sum is not positive semi-definite (measured: smallest eigenvalue -5.5e-5 against Parzen +5.9e-5 at n = 600, H = 50, 3 assets). The returned ``min_eigenvalue`` is honest;
    the flag is not."""
    rng = np.random.default_rng(3)
    cov = np.array([[1e-4, 0.5e-4, 0.2e-4], [0.5e-4, 1e-4, 0.3e-4], [0.2e-4, 0.3e-4, 1e-4]])
    x = np.diff(cr.simulate_noisy_prices(600, cov, 2e-3, seed=3)["observed"][0], axis=0)
    r = cr.realised_kernel(x, bandwidth=50, kernel="quadratic_spectral")
    assert r["min_eigenvalue"] >= 0 or not r["psd_guaranteed"]


test_quadratic_spectral_kernel_psd_claim = pytest.mark.xfail(strict=True, reason="psd_guaranteed is True for a truncated quadratic-spectral kernel whose smallest eigenvalue is negative")(test_quadratic_spectral_kernel_psd_claim)


def test_refresh_time_matches_the_definition_by_brute_force_and_jittering_follows_the_paper():
    rng = np.random.default_rng(45)
    times = [np.sort(rng.uniform(0, 1, k)) for k in (40, 25, 60)]
    prices = [np.cumsum(rng.standard_normal(len(t))) for t in times]
    tau, pr = cr.refresh_time_prices(times, prices)
    assert np.isclose(tau[0], max(t[0] for t in times))
    for j in range(len(tau) - 1):
        for t in times:
            assert np.any((t > tau[j]) & (t <= tau[j + 1] + 1e-15))                                # every asset trades in (tau_j, tau_{j+1}]
        for t in times:                                                                            # tau_{j+1} is the earliest such time: no earlier time has every asset refreshed
            earlier = max(t[t > tau[j]][0] for t in times)
            assert np.isclose(earlier, tau[j + 1])
    for i, (t, p) in enumerate(zip(times, prices)):
        idx = np.searchsorted(t, tau, side="right") - 1
        assert np.allclose(pr[:, i], p[idx])
    # jittering, BNHLS section 2.1: X_0 = mean of first m prices, X_n = mean of last m, n - 1 + 2m = N prices
    p = np.cumsum(rng.standard_normal(30))
    m = 3
    ret = cr.returns_from_prices(p, jitter=m)
    n = 30 - 2 * m + 1
    assert len(ret) == n
    x = np.r_[p[:m].mean(), p[m:30 - m], p[-m:].mean()]
    assert np.allclose(ret.ravel(), np.diff(x))


def test_realised_covariance_sparse_subsample_equals_hand_computation():
    x = np.random.default_rng(46).standard_normal((12, 2))
    rc = cr.realised_covariance(x, step=3, subsample=True)
    ref = np.zeros((2, 2))
    for o in range(3):
        m = (12 - o) // 3
        b = x[o:o + 3 * m].reshape(m, 3, 2).sum(1)
        ref += b.T @ b
    assert np.allclose(rc, ref / 3)
    with pytest.raises(ValueError):
        cr.realised_covariance(np.zeros((3, 2)))                 # daily-length input refused
    with pytest.raises(ValueError):
        cr.realised_kernel(np.zeros((10, 2)))
    with pytest.raises(ValueError):
        cr.realised_kernel(np.full((100, 2), np.nan))


# ======================================================================================================================================================
# 12. copulas and tail dependence
# ======================================================================================================================================================
def test_copula_densities_integrate_to_one_and_equal_the_joint_over_marginals():
    from scipy.stats import multivariate_t

    for fam, nu in (("gaussian", None), ("student", 5.0)):
        for rho in (-0.6, 0.0, 0.7):
            g = np.linspace(0.0005, 0.9995, 700)
            u1, u2 = np.meshgrid(g, g, indexing="ij")
            dens = np.exp(dcop.bivariate_copula_logpdf(u1, u2, rho, fam, nu))
            mass = integrate.simpson(integrate.simpson(dens, x=g, axis=1), x=g)
            assert abs(mass - 1) < 0.02
    rho, nu = 0.5, 5.0
    u = np.array([0.1, 0.4, 0.9]), np.array([0.2, 0.5, 0.95])
    x1, x2 = sps.t.ppf(u[0], nu), sps.t.ppf(u[1], nu)
    joint = multivariate_t(loc=[0, 0], shape=[[1, rho], [rho, 1]], df=nu).logpdf(np.c_[x1, x2])
    assert np.allclose(dcop.bivariate_copula_logpdf(u[0], u[1], rho, "student", nu), joint - sps.t.logpdf(x1, nu) - sps.t.logpdf(x2, nu))


def test_student_tail_dependence_closed_form_and_empirical_lower_tail_of_a_gaussian_copula():
    # lambda = 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho))); at rho = 0, nu = 4: 2 t_5(-sqrt 5)
    assert np.isclose(float(dcop.student_tail_dependence(0.0, 4.0)), 2 * sps.t.cdf(-np.sqrt(5), 5))
    assert float(dcop.student_tail_dependence(0.9, 4.0)) > float(dcop.student_tail_dependence(0.1, 4.0))
    rng = np.random.default_rng(47)
    rho, q = 0.5, 0.05
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 60000)
    from src.probability import copulas as cp

    td = cp.empirical_tail_dependence(cp.pseudo_observations(z), q)
    exact = sps.multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([sps.norm.ppf(q)] * 2) / q            # C(q, q)/q for the Gaussian copula
    assert abs(td["lower"] - exact) < 0.02 and abs(td["upper"] - exact) < 0.02


def test_dependence_and_dcc_copula_use_no_future_rows():
    rng = np.random.default_rng(48)
    t = 1400
    z = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], t) * 0.01
    cut = 1100
    z2 = z.copy()
    z2[cut:] = rng.standard_normal((t - cut, 2)) * 0.05                                         # rewrite the future
    u1, u2 = dcop.predictive_pit(z), dcop.predictive_pit(z2)
    assert np.array_equal(np.nan_to_num(u1[:cut], nan=-1), np.nan_to_num(u2[:cut], nan=-1))
    r1 = dcop.rolling_dependence(z[:cut], window=300, step=50, fit_student=False)
    r2 = dcop.rolling_dependence(z2[:cut], window=300, step=50, fit_student=False)
    assert np.array_equal(r1["kendall_tau"], r2["kendall_tau"]) and np.array_equal(r1["lower_tail"], r2["lower_tail"])
    p1 = dcop.dcc_copula_path(z, "gaussian", min_train=600, refit_every=100, pit_window=300)
    p2 = dcop.dcc_copula_path(z2, "gaussian", min_train=600, refit_every=100, pit_window=300)
    assert np.array_equal(np.nan_to_num(p1["rho"][:cut], nan=-9), np.nan_to_num(p2["rho"][:cut], nan=-9))
    assert np.isfinite(p1["rho"][700:]).all() and np.abs(p1["rho"][np.isfinite(p1["rho"])]).max() < 1


def test_dcc_copula_filtered_correlation_tracks_a_sinusoidal_truth():
    rng = np.random.default_rng(49)
    t = 2600
    rho_true = 0.45 * np.sin(2 * np.pi * np.arange(t) / 500.0) + 0.1
    e = rng.standard_normal((t, 2))
    x = np.c_[e[:, 0], rho_true * e[:, 0] + np.sqrt(1 - rho_true ** 2) * e[:, 1]]
    path = dcop.dcc_copula_path(x, "gaussian", min_train=800, refit_every=150, pit_window=400)
    ok = np.isfinite(path["rho"])
    c = np.corrcoef(path["rho"][ok], rho_true[ok])[0, 1]
    assert c > 0.6                                                                              # measured 0.8-0.9: a statement about recovery of a known structure, not about markets
    flat = np.corrcoef(np.full(ok.sum(), path["rho"][ok].mean()) + 1e-12 * rng.standard_normal(ok.sum()), rho_true[ok])[0, 1]
    assert c > abs(flat) + 0.3


# ======================================================================================================================================================
# 13. comparison harness: hand-computed definitions and no look-ahead
# ======================================================================================================================================================
def test_estimation_losses_equal_hand_computation():
    rng = np.random.default_rng(50)
    a = rng.standard_normal((4, 4))
    truth = a @ a.T + np.eye(4)
    b = rng.standard_normal((4, 4))
    est = truth + 0.1 * (b @ b.T)
    ld = cc.estimation_losses(est, truth)
    assert np.isclose(ld["frobenius"], np.trace((est - truth) @ (est - truth).T) / np.trace(truth @ truth.T))
    ev = np.linalg.eigvals(np.linalg.inv(est) @ truth).real
    assert np.isclose(ld["stein"], np.mean(ev - np.log(ev) - 1))
    ei = np.linalg.inv(est)
    assert np.isclose(ld["min_variance"], np.trace(ei @ truth @ ei) / np.trace(ei) ** 2 - 1 / np.trace(np.linalg.inv(truth)))
    z = cc.estimation_losses(truth, truth)
    assert abs(z["frobenius"]) < 1e-20 and abs(z["stein"]) < 1e-12 and abs(z["min_variance"]) < 1e-12


def test_harness_metrics_equal_a_hand_computation_for_the_sample_estimator():
    rng = np.random.default_rng(51)
    t, n, window, step = 200, 4, 60, 40
    x = rng.standard_normal((t, n)) * [0.01, 0.015, 0.02, 0.012] + 0.0003
    res = cc.compare_covariance_estimators(x, ["sample"], window=window, step=step, hold=step)
    dates = list(range(window, t - step + 1, step))
    rets, fv, rv, ws, enb, dr = [], [], [], [], [], []
    for d in dates:
        s = np.cov(x[d - window:d].T)
        w = np.linalg.solve(s, np.ones(n))
        w /= w.sum()
        fut = x[d:d + step]
        rp = fut @ w
        rets.append(rp)
        fv.append(w @ s @ w)
        rv.append(np.mean(rp ** 2))
        ws.append((w, fut))
        lam, e = np.linalg.eigh(s)
        c = (e.T @ w) ** 2 * lam
        pk = c / c.sum()
        enb.append(np.exp(-np.sum(pk * np.log(pk))))
        dr.append(np.abs(w) @ np.sqrt(np.diag(s)) / np.sqrt(w @ s @ w))
    oos = np.concatenate(rets)
    fv, rv = np.array(fv), np.array(rv)
    row = res["methods"]["sample"]
    assert np.isclose(row["oos_vol_annualised"], oos.std(ddof=1) * np.sqrt(252))
    assert np.isclose(row["forecast_vol_annualised"], np.sqrt(fv.mean()) * np.sqrt(252))
    assert np.isclose(row["calibration_ratio_mean"], np.mean(rv / fv))
    assert np.isclose(row["qlike"], np.mean(rv / fv - np.log(rv / fv) - 1))
    assert np.isclose(row["effective_bets"], np.mean(enb)) and np.isclose(row["diversification_ratio"], np.mean(dr))
    turn = []
    for (w0, f0), (w1, _) in zip(ws[:-1], ws[1:]):
        drift = w0 * np.prod(1 + f0, axis=0)
        drift /= drift.sum()
        turn.append(0.5 * np.abs(w1 - drift).sum())
    assert np.isclose(row["turnover_one_way"], np.mean(turn))
    worst = np.sort(-oos)[::-1]
    k = int(np.ceil(round(0.05 * len(oos), 9)))
    assert np.isclose(row["cvar95_daily"]["cvar"], worst[:k].mean()) and row["cvar95_daily"]["n_tail"] == k
    assert res["first_decision_row"] == dates[0] and res["last_decision_row"] == dates[-1]


def test_harness_has_no_look_ahead_rewriting_the_future_changes_nothing_earlier():
    rng = np.random.default_rng(52)
    t, n, window, step, cut = 320, 5, 60, 20, 200
    x = rng.standard_normal((t, n)) * 0.01
    y = x.copy()
    y[cut:] = rng.standard_normal((t - cut, n)) * 0.1 + 0.05
    methods = ["sample", "lw_identity", "tyler", "rmt_clipping"]
    a = cc.compare_covariance_estimators(x, methods, window=window, step=step)
    b = cc.compare_covariance_estimators(y, methods, window=window, step=step)
    for m in methods:
        da = np.array(a["series"][m]["dates"])
        keep = da + step <= cut                                         # decisions whose estimation window AND holding period lie before the cut
        assert keep.sum() >= 5
        assert np.array_equal(np.array(a["series"][m]["forecast_vol"])[keep], np.array(b["series"][m]["forecast_vol"])[keep])
        assert np.array_equal(np.array(a["series"][m]["realised_vol"])[keep], np.array(b["series"][m]["realised_vol"])[keep])
        later = da <= cut                                               # the forecast made at the last decision before the cut sees no row from the cut on
        assert np.array_equal(np.array(a["series"][m]["forecast_vol"])[later], np.array(b["series"][m]["forecast_vol"])[later])


# ======================================================================================================================================================
# 14. the contract: every estimator refuses or repairs visibly; never a silent non-PSD / NaN / asymmetric matrix
# ======================================================================================================================================================
def _inputs():
    rng = np.random.default_rng(60)
    t, n = 200, 12
    base = rng.standard_normal((t, n)) * 0.01
    out = {"gaussian": base, "wide_p_gt_n": rng.standard_normal((40, 60)) * 0.01, "p_close_n": rng.standard_normal((62, 60)) * 0.01}
    c = base.copy()
    c[:, 3] = 0.0
    out["zero_variance_column"] = c
    c = base.copy()
    c[:, 3] = 0.02
    out["constant_nonzero_column"] = c
    c = base.copy()
    c[:, 4] = c[:, 5]
    out["duplicate_column"] = c
    c = base.copy()
    c[:, 4] = 2 * c[:, 5]
    out["collinear_column"] = c
    out["heavy_tail_t2p5"] = rng.standard_t(2.5, (t, n)) * 0.01
    c = base.copy()
    c[10, 2], c[150, 7] = 5.0, -4.0
    out["gross_outliers"] = c
    out["tiny_n"] = rng.standard_normal((12, 15)) * 0.01
    out["scale_1e-8"] = base * 1e-6
    out["scale_1e10"] = base * 1e10
    out["mixed_scales"] = base * np.logspace(-6, 2, n)
    out["low_rank"] = rng.standard_normal((t, 2)) @ rng.standard_normal((2, n)) * 0.01
    out["ties"] = np.round(base * 200) / 200
    out["all_zero"] = np.zeros((t, n))
    return out


@pytest.mark.parametrize("name", [m for m in reg.SPECS if m not in ("dcc_garch", "mcd", "glasso_stable", "graphical_lasso", "eigenvector_regularised")])
def test_every_estimator_returns_a_finite_symmetric_psd_matrix_with_the_repair_reported_or_refuses(name):
    # measured over 14 adversarial inputs x 21 estimators: no silent NaN / negative eigenvalue / asymmetry; refusals are ValueError/LinAlgError except the two classes pinned in the xfail test below
    for label, x in _inputs().items():
        try:
            est, chk = reg.estimate(name, x)
        except (ValueError, np.linalg.LinAlgError):
            continue
        except (FloatingPointError, ZeroDivisionError):
            continue                                                  # pinned separately (not a visible refusal in the library's own vocabulary)
        c = est.cov
        assert np.all(np.isfinite(c)), (name, label)
        assert np.abs(c - c.T).max() <= 1e-12 * max(np.abs(c).max(), 1e-300), (name, label)
        w = np.linalg.eigvalsh(c)
        assert w.min() >= -1e-9 * max(abs(w.max()), 1e-300), (name, label)
        assert chk.finite and chk.psd and chk.min_eigenvalue >= -1e-9 * max(abs(chk.max_eigenvalue), 1e-300)
        if not chk.repaired:
            assert chk.min_eigenvalue_raw > 0
        else:
            assert chk.notes and chk.repair_relative_change >= 0


@pytest.mark.parametrize("name", ["dcc_garch", "mcd", "glasso_stable", "graphical_lasso", "eigenvector_regularised"])
def test_slow_estimators_return_finite_symmetric_psd_matrices_or_refuse(name):
    rng = np.random.default_rng(61)
    base = rng.standard_normal((260, 6)) * 0.01
    cases = {"gaussian": base, "heavy_tail": rng.standard_t(2.5, (260, 6)) * 0.01, "outliers": np.where(rng.random(base.shape) < 0.01, 0.2, base), "mixed_scales": base * np.logspace(-5, 1, 6)}
    for label, x in cases.items():
        try:
            est, chk = reg.estimate(name, x)
        except (ValueError, np.linalg.LinAlgError):
            continue
        w = np.linalg.eigvalsh(est.cov)
        assert np.all(np.isfinite(est.cov)) and np.abs(est.cov - est.cov.T).max() <= 1e-12 * np.abs(est.cov).max() and w.min() >= -1e-9 * abs(w.max()), (name, label)


def test_unclassified_exceptions_escape_the_registry_for_degenerate_input():
    """DEFECT (low): ``reg.estimate`` documents ``ValueError`` for an estimator that cannot be applied, but all-zero data makes ``factor_informed`` raise ZeroDivisionError and ``tyler`` raise
    ZeroDivisionError, and collinear columns make ``graphical_lasso`` / ``glasso_stable`` raise FloatingPointError (measured). ``covariance_api.estimate`` and the harness catch only ValueError/LinAlgError
    (the harness also FloatingPointError), so the API answers with an unclassified server error instead of a 400-style refusal."""
    x = np.zeros((200, 12))
    for name in ("factor_informed", "tyler"):
        with pytest.raises((ValueError, np.linalg.LinAlgError)):
            reg.estimate(name, x)


test_unclassified_exceptions_escape_the_registry_for_degenerate_input = pytest.mark.xfail(strict=True, reason="ZeroDivisionError / FloatingPointError escape reg.estimate instead of ValueError")(test_unclassified_exceptions_escape_the_registry_for_degenerate_input)


def test_check_and_repair_is_never_silent_and_reports_a_singular_matrix():
    rng = np.random.default_rng(62)
    a = rng.standard_normal((5, 3))
    sing = a @ a.T                                        # rank 3
    fixed, chk = ca.check_and_repair(sing)
    assert chk.repaired and chk.notes and chk.min_eigenvalue_raw < 1e-10 * np.trace(sing) / 5
    assert np.linalg.eigvalsh(fixed).min() > 0 and np.allclose(np.diag(fixed), np.diag(sing))
    good = np.cov(rng.standard_normal((100, 4)).T)
    _, chk2 = ca.check_and_repair(good)
    assert not chk2.repaired and chk2.repair_relative_change == 0.0
    with pytest.raises(ValueError):
        ca.check_and_repair(np.array([[1.0, np.nan], [np.nan, 1.0]]))
    for bad in (np.zeros((200, 4)), np.full((5, 4), np.nan)):
        with pytest.raises(ValueError):
            ca._as_array(bad[:3] if bad.shape[0] == 5 else np.full((200, 4), np.inf))


def test_estimator_outputs_are_reproducible_for_a_seed_and_input_validation_rejects_nan():
    x = np.random.default_rng(63).standard_normal((150, 8)) * 0.01
    for name in ("poet", "eigenvector_regularised", "mcd", "bayes_niw"):
        a, _ = reg.estimate(name, x)
        b, _ = reg.estimate(name, x)
        assert np.array_equal(a.cov, b.cov), name
    y = x.copy()
    y[5, 2] = np.nan
    for name in reg.SPECS:
        if name in ("dcc_garch",):
            continue
        with pytest.raises(ValueError):
            reg.estimate(name, y)


# ======================================================================================================================================================
# 15. DCC-GARCH (existing code, wrapped) and the existing PCA denoiser: parameter recovery on simulated data with known parameters
# ======================================================================================================================================================
def _simulate_dcc(t, a, b, rng, rho_bar=0.5, omega=(2e-6, 3e-6), alpha=(0.08, 0.06), beta=(0.88, 0.90)):
    n = 2
    qbar = np.array([[1.0, rho_bar], [rho_bar, 1.0]])
    q = qbar.copy()
    h = np.array(omega) / (1 - np.array(alpha) - np.array(beta))
    z_prev = np.zeros(n)
    x = np.empty((t, n))
    eps_prev = np.zeros(n)
    for i in range(t):
        h = np.array(omega) + np.array(alpha) * eps_prev ** 2 + np.array(beta) * h
        q = (1 - a - b) * qbar + a * np.outer(z_prev, z_prev) + b * q
        d = np.sqrt(np.diag(q))
        r = q / np.outer(d, d)
        z = np.linalg.cholesky(r) @ rng.standard_normal(n)
        x[i] = np.sqrt(h) * z
        eps_prev = x[i]
        z_prev = z
    return x


def test_dcc_garch_wrapper_recovers_known_dcc_parameters_and_returns_a_valid_forecast():
    rng = np.random.default_rng(70)
    est_a, est_b = [], []
    for s in range(4):
        x = _simulate_dcc(3000, 0.05, 0.90, np.random.default_rng(700 + s))
        est, chk = reg.estimate("dcc_garch", x)
        est_a.append(est.info["dcc_a"])
        est_b.append(est.info["dcc_b"])
        assert chk.psd and est.info["converged"]
        assert est.info["dcc_a"] + est.info["dcc_b"] < 1.0
    # DCC is a quasi-ML two-step estimator: a is recovered to within ~0.03, a + b (the persistence) to within ~0.05 (4 simulated paths of 3000 days; record in the json)
    assert abs(np.mean(est_a) - 0.05) < 0.03 and abs(np.mean(np.array(est_a) + np.array(est_b)) - 0.95) < 0.05
    # no look-ahead: the forecast at the end of the first 2000 rows does not change if later rows are rewritten
    x = _simulate_dcc(2400, 0.05, 0.90, rng)
    y = x.copy()
    y[2000:] = rng.standard_normal((400, 2)) * 0.1
    assert np.array_equal(reg.estimate("dcc_garch", x[:2000])[0].cov, reg.estimate("dcc_garch", y[:2000])[0].cov)


def test_existing_pca_denoiser_keeps_spikes_and_averages_the_noise_bulk():
    rng = np.random.default_rng(71)
    n, t = 50, 600
    sd = rng.uniform(0.01, 0.02, n)
    corr = np.eye(n)
    u = rng.standard_normal(n)
    u /= np.linalg.norm(u)
    corr = 0.6 * np.outer(u, u) * n / 3 * 0 + corr                                            # identity correlation plus one strong common factor below
    f = rng.standard_normal((t, 1)) * 0.8
    x = (f @ np.ones((1, n)) + rng.standard_normal((t, n))) * sd
    est, chk = reg.estimate("pca_denoised", x)
    c = est.cov
    dd = np.sqrt(np.diag(c))
    ev = np.linalg.eigvalsh(c / np.outer(dd, dd))
    assert chk.psd and np.isclose(np.trace(c / np.outer(dd, dd)), n, rtol=1e-6)               # a correlation matrix: the cleaning must preserve the unit diagonal
    assert ev[-1] > 10 and np.ptp(ev[:-1]) < 1e-6 * ev[-1] + 0.25                              # one spike kept, the bulk collapsed to (almost) one value
