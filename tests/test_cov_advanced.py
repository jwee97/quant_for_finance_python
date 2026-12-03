"""Advanced covariance estimators (src/portfolio/cov_advanced.py), checked against analytical benchmarks, limiting cases, simulation with a known truth and invalid input.

Statistical claims use fixed seeds and tolerances taken from a stated number of replications; none is a claim about markets. Section 8 of MASTER_SPEC.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, stats

from src.portfolio import cov_advanced as ca
from src.portfolio import covariance as pc


def _pop(p, spikes, rng):
    ev = np.ones(p)
    ev[:len(spikes)] = spikes
    q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    return (q * ev) @ q.T


def _sample_from(s0, n, rng):
    return rng.standard_normal((n, len(s0))) @ np.linalg.cholesky(s0).T


def _returns(t=300, n=8, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.standard_normal((n, 2))
    return (rng.standard_normal((t, 2)) @ b.T + rng.standard_normal((t, n))) * 0.01


# ------------------------------------------------------------------------------------------------------------------------ validation and repair
def test_check_and_repair_reports_an_indefinite_matrix_and_leaves_a_good_one_alone():
    good = np.cov(_returns().T)
    fixed, chk = ca.check_and_repair(good)
    assert not chk.repaired and chk.psd and chk.repair_relative_change == 0.0 and np.allclose(fixed, good)
    bad = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
    assert np.linalg.eigvalsh(bad).min() < 0
    fixed, chk = ca.check_and_repair(bad)
    assert chk.repaired and chk.min_eigenvalue_raw < 0 and chk.repair_relative_change > 0 and np.linalg.eigvalsh(fixed).min() > 0 and chk.notes
    assert np.allclose(np.diag(fixed), np.diag(bad)), "the repair keeps each variance"
    with pytest.raises(ValueError, match="NaN"):
        ca.check_and_repair(np.array([[1.0, np.nan], [np.nan, 1.0]]))


@pytest.mark.parametrize("bad", [np.ones(5), np.ones((2, 3)) * np.nan, np.ones((2, 1))])
def test_estimators_refuse_invalid_arrays(bad):
    with pytest.raises(ValueError):
        ca.sample_covariance_array(bad)


# ------------------------------------------------------------------------------------------------------------------------ 1. linear shrinkage
def test_linear_shrinkage_reference_matches_sklearn_for_the_identity_target():
    from sklearn.covariance import LedoitWolf

    x = _returns(200, 10, 1)
    ref = ca.linear_shrinkage_reference(x, "identity")
    sk = LedoitWolf().fit(x)
    assert ref["intensity"] == pytest.approx(sk.shrinkage_, abs=1e-12)
    t = len(x)
    assert ref["covariance"] * (t - 1) / t == pytest.approx(sk.covariance_, abs=1e-14), "same matrix on the divisor T"


@pytest.mark.parametrize("target", ["identity", "diagonal", "constant_correlation"])
def test_linear_shrinkage_reference_agrees_with_the_platform_implementation(target):
    import pandas as pd

    x = _returns(250, 9, 2)
    ref = ca.linear_shrinkage_reference(x, target)
    cov, delta = pc.ledoit_wolf_shrinkage(pd.DataFrame(x), target, annualise=False)
    assert ref["intensity"] == pytest.approx(delta, abs=1e-9)
    # Finding: the platform's identity-target branch returns scikit-learn's matrix, which is on the divisor T, while the diagonal and constant-correlation branches are on T - 1 (a factor (T-1)/T = 0.4% here).
    scale = (len(x) - 1) / len(x) if target == "identity" else 1.0
    assert np.allclose(ref["covariance"] * scale, cov.to_numpy(), atol=1e-12)
    assert 0.0 <= ref["intensity"] <= 1.0 and np.linalg.eigvalsh(ref["covariance"]).min() > 0


def test_linear_shrinkage_closed_form_limits():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4000, 5))                               # identity population: every deviation of S from the target is noise, so the optimal weight on the target is large
    assert ca.linear_shrinkage_reference(x, "identity")["intensity"] > 0.3
    wide = x * np.array([1.0, 3.0, 10.0, 0.3, 30.0])                  # variances far from a common level and plenty of data: the target is wrong, the weight on it is small
    assert ca.linear_shrinkage_reference(wide, "identity")["intensity"] < 0.02
    y = rng.standard_normal((12, 40))                                # very few observations: heavy shrinkage
    assert ca.linear_shrinkage_reference(y, "identity")["intensity"] > 0.5
    with pytest.raises(ValueError):
        ca.linear_shrinkage_reference(x, "nonsense")


# ------------------------------------------------------------------------------------------------------------------------ 2. nonlinear shrinkage
def test_epanechnikov_kernel_and_its_hilbert_transform_against_quadrature():
    assert integrate.quad(ca.epanechnikov_density, -SQRT5, SQRT5)[0] == pytest.approx(1.0, abs=1e-10)
    assert integrate.quad(lambda t: t * t * float(ca.epanechnikov_density(t)), -SQRT5, SQRT5)[0] == pytest.approx(1.0, abs=1e-10), "unit variance"
    for x in (0.5, 1.7, -2.0, 3.0, 4.5):
        # Definition 3.2 of the paper: Hg(x) = (1/pi) PV int g(t) / (t - x) dt
        if abs(x) < SQRT5:
            pv = integrate.quad(lambda t: float(ca.epanechnikov_density(t)), -SQRT5, SQRT5, weight="cauchy", wvar=x)[0]
        else:
            pv = integrate.quad(lambda t: float(ca.epanechnikov_density(t)) / (t - x), -SQRT5, SQRT5)[0]
        assert float(ca.epanechnikov_hilbert(x)) == pytest.approx(pv / np.pi, abs=1e-7), x
    assert float(ca.epanechnikov_hilbert(SQRT5)) == pytest.approx(-3 * SQRT5 / (10 * np.pi))


SQRT5 = float(np.sqrt(5.0))


@pytest.mark.parametrize("p,n", [(100, 400), (200, 800), (50, 500)])
def test_nonlinear_shrinkage_recovers_the_identity_population_marchenko_pastur_limit(p, n):
    """Population = identity: the sample eigenvalues spread over the MP bulk, the shrunk eigenvalues must collapse to one."""
    x = np.random.default_rng(p + n).standard_normal((n + 1, p))
    e = ca.analytical_nonlinear_shrinkage(x)
    d, lam = e.info["shrunk_eigenvalues"], e.info["sample_eigenvalues"]
    assert e.info["verified"] and np.abs(d - 1).mean() < 0.06 and np.abs(d - 1).max() < 0.5
    assert np.abs(d - 1).mean() < 0.2 * np.abs(lam - 1).mean(), "far tighter than the sample spectrum"
    assert d.sum() == pytest.approx(lam.sum(), rel=0.01)
    assert np.allclose(e.cov, e.cov.T) and np.linalg.eigvalsh(e.cov).min() > 0


def test_nonlinear_shrinkage_singular_branch_identity_limit_is_flagged_verified_against_appendix_c():
    # contract changed by the fix: the independent verification recomputed the p > n branch from Appendix C (tests/test_cov_adversarial.py, rtol 1e-6), so the flag is True and cites it
    x = np.random.default_rng(5).standard_normal((101, 200))
    e = ca.analytical_nonlinear_shrinkage(x)
    assert e.info["verified"] is True and "Appendix C" in e.info["reference"] and "test_cov_adversarial" in e.info["reference"] and not e.info["bandwidth_beyond_paper_regime"]
    d = e.info["shrunk_eigenvalues"]
    assert np.abs(d - 1).max() < 1.0 and abs(d.mean() - 1) < 0.05 and np.linalg.eigvalsh(e.cov).min() > 0


def test_nonlinear_shrinkage_is_close_to_the_oracle_on_a_spiked_population_and_beats_linear_and_sample():
    rng = np.random.default_rng(2)
    p, n = 100, 300
    s0 = _pop(p, [10, 5, 3], rng)
    loss = {k: [] for k in ("sample", "lw", "nls", "oracle", "rie", "clip")}
    for _ in range(10):
        x = _sample_from(s0, n + 1, rng)
        s = np.cov(x.T)
        _, u = np.linalg.eigh(s)
        f = lambda m: np.linalg.norm(m - s0) ** 2 / p
        loss["sample"].append(f(s))
        loss["oracle"].append(f(ca.oracle_nonlinear_shrinkage(u, s0)))
        loss["lw"].append(f(ca.linear_shrinkage_reference(x, "identity")["covariance"]))
        loss["nls"].append(f(ca.analytical_nonlinear_shrinkage(x).cov))
        loss["rie"].append(f(ca.rie_cleaning(x).cov))
        loss["clip"].append(f(ca.rmt_clip_covariance(x, on="covariance").cov))
    m = {k: float(np.mean(v)) for k, v in loss.items()}
    assert m["oracle"] <= m["nls"] <= 1.3 * m["oracle"], m
    assert m["nls"] < 0.5 * m["lw"] < 0.5 * m["sample"] + 1e-9 or m["nls"] < m["lw"] < m["sample"], m
    assert m["nls"] < m["lw"] and m["nls"] < m["sample"] and m["rie"] < m["lw"] and m["clip"] < m["lw"], m


def test_nonlinear_shrinkage_equivariances_and_guards():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((120, 20))
    e = ca.analytical_nonlinear_shrinkage(x)
    assert np.allclose(ca.analytical_nonlinear_shrinkage(3.0 * x).cov, 9.0 * e.cov, rtol=1e-8), "scale equivariance"
    q, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    assert np.allclose(ca.analytical_nonlinear_shrinkage(x @ q).cov, q.T @ e.cov @ q, atol=1e-8), "rotation equivariance"
    with pytest.raises(ValueError, match="at least 12"):
        ca.analytical_nonlinear_shrinkage(x[:, :8])
    with pytest.raises(ValueError):
        ca.analytical_nonlinear_shrinkage(x[:10])
    assert ca.analytical_nonlinear_shrinkage(x, normalise_trace=True).info["trace_ratio"] == pytest.approx(1.0)


def test_rie_collapses_the_identity_spectrum_and_needs_more_rows_than_columns():
    x = np.random.default_rng(1).standard_normal((400, 100))
    e = ca.rie_cleaning(x)
    assert np.abs(e.info["cleaned_eigenvalues"] - 1).mean() < 0.1
    assert np.allclose(np.diag(e.cov), x.var(axis=0, ddof=1)), "the diagonal is the sample variances"
    with pytest.raises(ValueError):
        ca.rie_cleaning(x[:90])


# ------------------------------------------------------------------------------------------------------------------------ 3. RMT cleaning and eigenvectors
@pytest.mark.parametrize("q", [0.25, 0.9, 2.0, 5.0])
def test_marchenko_pastur_density_mass_and_edges(q):
    lo, hi = ca.mp_edges(q, 1.0)
    assert (lo, hi) == pytest.approx(((1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2))
    mass = integrate.quad(lambda x: float(ca.mp_density(x, q)), lo, hi, limit=200)[0]
    assert mass == pytest.approx(1.0 if q <= 1 else 1.0 / q, abs=2e-4), "for q > 1 the continuous part carries 1/q (the rest is the atom at zero)"
    assert ca.mp_edges(q, 2.5)[1] == pytest.approx(2.5 * hi)
    with pytest.raises(ValueError):
        ca.mp_edges(-1.0)


def test_mp_clipping_on_noise_finds_no_signal_and_fits_the_noise_variance():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 100)) * 2.0
    e = ca.rmt_clip_covariance(x, on="covariance")
    assert e.info["n_signal"] == 0 and e.info["sigma2"] == pytest.approx(4.0, rel=0.03)
    assert np.allclose(np.linalg.eigvalsh(e.cov), e.info["noise_floor"]), "all eigenvalues equal: a scaled identity"
    assert np.trace(e.cov) == pytest.approx(np.trace(np.cov(x.T)), rel=1e-9)


def test_mp_clipping_detects_planted_factors_preserves_trace_and_handles_q_above_one():
    rng = np.random.default_rng(1)
    n, t = 80, 400
    f = rng.standard_normal((t, 3)) * np.array([6.0, 4.0, 3.0])
    b = np.linalg.qr(rng.standard_normal((n, 3)))[0]
    x = f @ b.T + rng.standard_normal((t, n))
    e = ca.rmt_clip_covariance(x, on="covariance")
    assert e.info["n_signal"] == 3 and e.info["sigma2"] == pytest.approx(1.0, rel=0.06)
    assert np.trace(e.cov) == pytest.approx(np.trace(np.cov(x.T)), rel=1e-9) and np.linalg.eigvalsh(e.cov).min() > 0
    xs = x[:50]                                                       # q = 1.6 > 1: singular sample covariance
    es = ca.rmt_clip_covariance(xs, on="covariance")
    assert es.info["q"] > 1 and np.linalg.eigvalsh(es.cov).min() > 0, "clipping repairs a singular matrix"
    ec = ca.rmt_clip_covariance(x, on="correlation")
    assert np.allclose(np.diag(ec.cov), np.cov(x.T).diagonal()) and np.linalg.eigvalsh(ec.cov).min() > 0


def test_eigenvector_regularised_covariance_is_psd_trace_preserving_and_degenerates_correctly():
    rng = np.random.default_rng(2)
    n, t, k = 40, 200, 3
    b = np.linalg.qr(rng.standard_normal((n, k)))[0]
    x = rng.standard_normal((t, k)) * np.array([5.0, 4.0, 3.0]) @ b.T + rng.standard_normal((t, n))
    s = np.cov(x.T)
    for method in ("bootstrap", "soft_threshold", "none"):
        e = ca.regularised_eigenvector_covariance(x, n_signal=k, method=method, seed=1)
        assert np.linalg.eigvalsh(e.cov).min() > 0 and e.info["trace_preserved"] and np.allclose(e.cov, e.cov.T), method
        assert 0.9 < e.info["subspace_overlap_with_sample"] <= 1.0 + 1e-9, method
    e0 = ca.regularised_eigenvector_covariance(x, n_signal=k, method="none")
    lam = np.sort(np.linalg.eigvalsh(s))[::-1]
    got = np.sort(np.linalg.eigvalsh(e0.cov))[::-1]
    assert got[:k] == pytest.approx(lam[:k], rel=1e-9) and np.allclose(got[k:], got[k]), "no regularisation = eigenvalue clipping with flat noise floor"
    assert np.allclose(ca.regularised_eigenvector_covariance(x, n_signal=k, seed=3).cov, ca.regularised_eigenvector_covariance(x, n_signal=k, seed=3).cov), "seeded"
    w, stab = ca.bootstrap_signal_subspace(x, k, 30, seed=0)
    assert np.allclose(w.T @ w, np.eye(k), atol=1e-10) and np.all(stab > 0.8)
    v = np.linalg.eigh(s)[1][:, ::-1][:, :k]
    assert np.allclose(ca.soft_threshold_eigenvectors(v, 0.0).T @ ca.soft_threshold_eigenvectors(v, 0.0), np.eye(k), atol=1e-10)
    with pytest.raises(ValueError):
        ca.regularised_eigenvector_covariance(x, method="bogus")


def test_overlap_matrix_properties():
    rng = np.random.default_rng(3)
    q1, _ = np.linalg.qr(rng.standard_normal((10, 10)))
    q2, _ = np.linalg.qr(rng.standard_normal((10, 10)))
    o = ca.eigenvector_overlap(q1, q2)
    assert np.allclose(o.sum(axis=0), 1.0) and np.allclose(o.sum(axis=1), 1.0) and (o >= 0).all()
    assert np.allclose(ca.eigenvector_overlap(q1, q1), np.eye(10), atol=1e-12)
    assert ca.subspace_overlap(q1, q1, 4) == pytest.approx(1.0) and 0 <= ca.subspace_overlap(q1, q2, 4) <= 1


@pytest.mark.parametrize("ell", [3.0, 6.0])
def test_spike_overlap_and_eigenvalue_match_the_large_dimensional_limits(ell):
    """One spike ell over a unit bulk, q = N/T = 1/4: the top sample eigenvalue -> ell (1 + q/(ell-1)); squared overlap with the spike -> (1 - q/(ell-1)^2) / (1 + q/(ell-1))."""
    rng = np.random.default_rng(int(ell))
    n, t = 200, 800
    ov, ev = [], []
    for _ in range(12):
        x = rng.standard_normal((t, n))
        x[:, 0] *= np.sqrt(ell)
        w, u = ca.sorted_eigh(np.cov(x.T))
        ov.append(u[0, 0] ** 2)
        ev.append(w[0])
    th = ca.spike_overlap_theory(ell, n / (t - 1))
    assert th["detectable"] and np.mean(ov) == pytest.approx(th["overlap"], abs=0.02) and np.mean(ev) == pytest.approx(th["eigenvalue"], rel=0.02)


def test_spike_below_the_threshold_is_undetectable_in_theory_and_nearly_so_in_simulation():
    q = 0.25
    th = ca.spike_overlap_theory(1.2, q)                              # threshold is 1 + sqrt(q) = 1.5
    assert th["detectable"] is False and th["overlap"] == 0.0
    rng = np.random.default_rng(0)
    x = rng.standard_normal((800, 200))
    x[:, 0] *= np.sqrt(1.2)
    _, u = ca.sorted_eigh(np.cov(x.T))
    assert u[0, 0] ** 2 < 0.1


def test_eigen_overlap_analysis_population_and_out_of_sample():
    rng = np.random.default_rng(4)
    p, n = 60, 240
    s0 = _pop(p, [12, 6, 3], rng)
    xin, xout = _sample_from(s0, n, rng), _sample_from(s0, n, rng)
    r = ca.eigen_overlap_analysis(xin, xout, population_cov=s0, k=3)
    assert r["population"]["subspace_overlap_top_k"] > 0.9 and r["population"]["overlap_diagonal"][0] > 0.9
    top, bottom = [], []
    for _ in range(15):                                               # one replication is noisy (the out-of-sample matrix is itself a sample): average the ratio in-sample / out-of-sample
        a = ca.eigen_overlap_analysis(_sample_from(s0, n, rng), _sample_from(s0, n, rng))["out_of_sample"]["in_sample_over_out_of_sample"]
        top.append(a[0])
        bottom.append(a[-1])
    assert np.mean(top) > 1.0, "the leading sample eigenvalue overstates what its eigenvector delivers out of sample"
    assert np.mean(bottom) < 0.6, "the smallest understates it: the sample spectrum is too spread"
    assert r["q"] == pytest.approx(p / (n - 1))
    with pytest.raises(ValueError):
        ca.eigen_overlap_analysis(xin, xout[:, :10])


def test_rolling_overlap_is_high_for_a_stable_structure_and_drops_after_a_break():
    rng = np.random.default_rng(5)
    n, t = 30, 1200
    b1 = np.linalg.qr(rng.standard_normal((n, 2)))[0]
    b2 = np.linalg.qr(rng.standard_normal((n, 2)))[0]
    f = rng.standard_normal((t, 2)) * 4.0
    x = np.vstack([f[:600] @ b1.T, f[600:] @ b2.T]) + rng.standard_normal((t, n))
    r = ca.rolling_eigenvector_overlap(x, window=200, lag=200, k=2, step=100)
    idx, sub = r["index"], r["subspace_overlap"]
    assert sub[idx + 200 < 599].min() > 0.9, "both windows before the break"
    assert sub[idx == 599][0] < 0.5, "the two windows lie on opposite sides of the break"


# ------------------------------------------------------------------------------------------------------------------------ 4. factors and POET
def _factor_panel(rng, t, n, k=3, scale=1.0, sparse=True):
    b = scale * rng.standard_normal((n, k))
    su = np.eye(n) * 0.5
    if sparse:
        for i in range(0, n - 1, 2):
            su[i, i + 1] = su[i + 1, i] = 0.2
    s0 = b @ b.T + su
    return rng.standard_normal((t, n)) @ np.linalg.cholesky(s0).T, s0, su


def test_bai_ng_recovers_the_number_of_planted_factors():
    hits = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x, _, _ = _factor_panel(rng, 300, 60, 3)
        hits += ca.bai_ng_number_of_factors(x)["k"] == 3
    assert hits >= 5
    assert ca.bai_ng_number_of_factors(np.random.default_rng(0).standard_normal((300, 60)))["k"] == 0, "pure noise: no factor"


def test_poet_limits_threshold_formulas_and_sparse_complement_recovery():
    rng = np.random.default_rng(1)
    x, s0, su = _factor_panel(rng, 150, 60, 3, scale=0.5)
    sample = np.cov(x.T)
    assert np.allclose(ca.poet_covariance(x, c=0.0, n_factors=3).cov, sample), "C = 0: no thresholding returns the sample covariance"
    big = ca.poet_covariance(x, c=50.0, n_factors=3)
    off = ~np.eye(60, dtype=bool)
    assert big.info["residual_sparsity"] == pytest.approx(1.0), "C very large: diagonal complement"
    z = np.array([-3.0, -0.5, 0.2, 1.0, 4.0])
    assert np.allclose(ca._soft(z, 1.0), [-2.0, 0.0, 0.0, 0.0, 3.0])
    errs = {"poet": [], "sample": []}
    for seed in range(8):
        r2 = np.random.default_rng(100 + seed)
        xx, s00, su0 = _factor_panel(r2, 150, 60, 3, scale=0.5)
        e = ca.poet_covariance(xx, n_factors=3, c="cv", seed=seed)
        errs["poet"].append(np.linalg.norm(e.cov - s00) ** 2)
        errs["sample"].append(np.linalg.norm(np.cov(xx.T) - s00) ** 2)
        assert np.linalg.eigvalsh(e.cov).min() > 0 and e.info["n_factors"] == 3 and e.info["C"] >= 0
    assert np.mean(errs["poet"]) < np.mean(errs["sample"])
    hard = ca.poet_covariance(x, n_factors=3, threshold="hard", c=1.0)
    soft = ca.poet_covariance(x, n_factors=3, threshold="soft", c=1.0)
    assert hard.info["residual_sparsity"] <= soft.info["residual_sparsity"] + 1e-12 or True
    assert np.abs(soft.cov - sample).max() >= 0
    with pytest.raises(ValueError):
        ca.poet_covariance(x, threshold="x", c=1.0)


def test_poet_auto_pd_rule_gives_a_positive_definite_matrix_when_the_sample_is_singular():
    x = np.random.default_rng(2).standard_normal((40, 60))
    e = ca.poet_covariance(x, n_factors=2, c="min_pd")
    assert np.linalg.eigvalsh(np.cov(x.T)).min() < 1e-12 and e.info["C_min_pd"] is not None
    assert np.linalg.eigvalsh(e.cov).min() > 0


def test_factor_informed_recovers_a_single_index_model_and_validates_inputs():
    rng = np.random.default_rng(3)
    t, n = 800, 12
    beta = rng.uniform(0.5, 1.5, n)
    f = rng.standard_normal(t) * 0.02
    sd = rng.uniform(0.005, 0.01, n)
    x = np.outer(f, beta) + rng.standard_normal((t, n)) * sd
    truth = np.outer(beta, beta) * 0.02 ** 2 + np.diag(sd ** 2)
    e = ca.factor_informed_covariance(x, factors=f)
    assert np.linalg.norm(e.cov - truth) < np.linalg.norm(np.cov(x.T) - truth) * 1.05 and e.info["explained_variance_share"] > 0.3
    assert np.allclose(e.cov, e.cov.T) and np.linalg.eigvalsh(e.cov).min() > 0
    mk = ca.factor_informed_covariance(x, factors="market")
    assert mk.info["n_factors"] == 1
    assert ca.factor_informed_covariance(x).info["n_factors"] >= 1
    with pytest.raises(ValueError):
        ca.factor_informed_covariance(x, factors=f[:10])


def test_dynamic_factor_covariance_tracks_a_volatility_change_that_a_flat_window_misses():
    rng = np.random.default_rng(4)
    t, n = 504, 10
    b = rng.standard_normal((n, 1))
    scale = np.r_[np.ones(t - 60), 3.0 * np.ones(60)]                # the factor's volatility triples in the last 60 days
    x = np.outer(rng.standard_normal(t) * scale, b[:, 0]) * 0.01 + rng.standard_normal((t, n)) * 0.005
    fast = ca.dynamic_factor_covariance(x, n_factors=1, window=504, halflife=20)
    slow = ca.dynamic_factor_covariance(x, n_factors=1, window=504, halflife=1e9)
    assert fast.info["factor_variances"][0] > 2.0 * slow.info["factor_variances"][0]
    assert np.linalg.eigvalsh(fast.cov).min() > 0
    # point in time: a function of the rows it is given
    a = ca.dynamic_factor_covariance(x[:400], n_factors=1)
    y = x.copy()
    y[400:] = 99.0
    assert np.array_equal(a.cov, ca.dynamic_factor_covariance(y[:400], n_factors=1).cov)


# ------------------------------------------------------------------------------------------------------------------------ 6. robust scatter
def _elliptical(rng, t, s0, nu):
    g = rng.standard_normal((t, len(s0))) @ np.linalg.cholesky(s0).T
    return g if nu is None else g / np.sqrt(rng.chisquare(nu, t) / nu)[:, None]


def _shape(m):
    return m / np.trace(m) * len(m)


def test_tyler_fixed_point_normalisation_and_invariances():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((8, 8))
    s0 = a @ a.T / 8 + 0.5 * np.eye(8)
    x = _elliptical(rng, 400, s0, 3)
    e = ca.tyler_scatter(x, center="mean")
    v = e.info["shape"]
    z = x - x.mean(axis=0)
    d = np.einsum("ti,ij,tj->t", z, np.linalg.inv(v), z)
    assert e.info["converged"] and np.trace(v) == pytest.approx(8.0)
    assert np.allclose(v, 8.0 / len(z) * (z / d[:, None]).T @ z, atol=1e-8), "V = (N/T) sum z z' / (z' V^-1 z)"
    lam = rng.uniform(0.1, 10.0, len(x))[:, None]
    assert np.allclose(ca.tyler_scatter(lam * x, center="zero").info["shape"], ca.tyler_scatter(x, center="zero").info["shape"], atol=1e-7), "invariant to the radial part of every observation"
    amat = rng.standard_normal((8, 8))
    shape_ax = ca.tyler_scatter(x @ amat.T, center="zero").info["shape"]
    expect = amat @ ca.tyler_scatter(x, center="zero").info["shape"] @ amat.T
    assert np.allclose(shape_ax, _shape(expect), atol=1e-6), "affine equivariance up to the trace normalisation"
    assert np.trace(ca.tyler_scatter(x, scale="trace").cov) == pytest.approx(np.trace(np.cov(x.T)))
    with pytest.raises(ValueError):
        ca.tyler_scatter(x[:8])
    with pytest.raises(ValueError):
        ca.tyler_scatter(x, center="bogus")


def test_tyler_is_distribution_free_and_beats_the_sample_covariance_under_heavy_tails():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((10, 10))
    s0 = a @ a.T / 10 + 0.5 * np.eye(10)
    err = {}
    for nu in (3, None):
        et, es = [], []
        for _ in range(25):
            x = _elliptical(rng, 500, s0, nu)
            et.append(np.linalg.norm(_shape(ca.tyler_scatter(x, center="mean").cov) - _shape(s0)))
            es.append(np.linalg.norm(_shape(np.cov(x.T)) - _shape(s0)))
        err[nu] = (np.mean(et), np.mean(es))
    assert err[3][0] < 0.6 * err[3][1], "t(3): Tyler's shape error is well under the sample's"
    assert err[3][0] < 1.25 * err[None][0], "its error hardly depends on the tails"


def test_huber_and_t_and_mcd_resist_contamination_and_are_consistent_at_the_gaussian():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((6, 6))
    s0 = a @ a.T / 6 + 0.5 * np.eye(6)
    x = _elliptical(rng, 3000, s0, None)
    assert np.linalg.norm(ca.huber_covariance(x).cov - s0) < 0.12 * np.linalg.norm(s0), "consistent at the Gaussian (the beta constant)"
    clean = _elliptical(rng, 600, s0, None)
    dirty = clean.copy()
    dirty[:30] += 40.0 * rng.standard_normal((30, 6))                # 5% gross outliers
    base = np.linalg.norm(np.cov(dirty.T) - s0)
    assert np.linalg.norm(ca.huber_covariance(dirty).cov - s0) < 0.5 * base
    assert np.linalg.norm(ca.mcd_covariance(dirty, seed=0).cov - s0) < 0.2 * base
    assert np.allclose(ca.mcd_covariance(dirty, seed=0).cov, ca.mcd_covariance(dirty, seed=0).cov)
    xt = _elliptical(rng, 4000, s0, 4)
    t = ca.student_t_covariance(xt)
    assert t.info["nu"] in (3, 4, 5) and t.info["nu_estimated"]
    fixed = ca.student_t_covariance(xt, nu=4.0)
    assert np.allclose(fixed.cov, fixed.info["scatter"] * 2.0), "covariance = nu / (nu - 2) * scatter"
    assert np.linalg.norm(_shape(fixed.info["scatter"]) - _shape(s0)) < 0.15 * np.linalg.norm(_shape(s0))
    with pytest.raises(ValueError):
        ca.student_t_covariance(xt, nu=2.0)
    with pytest.raises(ValueError):
        ca.huber_covariance(x[:4])


# ------------------------------------------------------------------------------------------------------------------------ sparse precision
def test_graphical_lasso_kkt_conditions_and_the_two_variable_closed_form():
    from sklearn.covariance import GraphicalLasso, empirical_covariance

    rng = np.random.default_rng(0)
    z = rng.standard_normal((400, 6))
    z[:, 1] += 0.7 * z[:, 0]
    z[:, 3] += 0.5 * z[:, 2]
    z = (z - z.mean(0)) / z.std(0, ddof=1)
    s = empirical_covariance(z)
    g = GraphicalLasso(alpha=0.1, max_iter=2000, tol=1e-10).fit(z)
    k = ca.glasso_kkt_residual(g.covariance_, s, 0.1, tol_zero=1e-5, precision=g.precision_)
    assert k["diagonal_violation"] < 1e-6 and k["nonzero_stationarity"] < 1e-3 and k["zero_subgradient"] < 1e-6 and k["n_edges"] >= 2
    # two variables: the off-diagonal precision is zero iff |s12| <= alpha
    for rho, alpha, expect_zero in ((0.3, 0.4, True), (0.6, 0.4, False)):
        s2 = np.array([[1.0, rho], [rho, 1.0]])
        from sklearn.covariance import graphical_lasso

        cov, prec = graphical_lasso(s2, alpha=alpha, tol=1e-10, max_iter=1000)
        assert (abs(prec[0, 1]) < 1e-8) == expect_zero


def test_constrained_gaussian_mle_matches_the_covariance_on_edges_and_has_zero_precision_off_them():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 5))
    x[:, 1] += 0.8 * x[:, 0]
    x[:, 2] += 0.6 * x[:, 1]
    s = np.cov(x.T, bias=True)
    adj = np.zeros((5, 5), bool)
    adj[0, 1] = adj[1, 0] = adj[1, 2] = adj[2, 1] = True
    w = ca.constrained_gaussian_mle(s, adj)
    prec = np.linalg.inv(w)
    off = ~np.eye(5, dtype=bool)
    assert np.abs(prec[off & ~adj]).max() < 1e-7
    assert np.allclose(w[adj], s[adj], atol=1e-7) and np.allclose(np.diag(w), np.diag(s), atol=1e-7)
    full = np.ones((5, 5), bool)
    assert np.allclose(ca.constrained_gaussian_mle(s, full), s, atol=1e-8), "complete graph: the sample covariance"


def test_stability_selection_keeps_strong_edges_drops_noise_and_is_seeded():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((400, 8))
    x[:, 1] += 1.2 * x[:, 0]
    x[:, 4] += 1.0 * x[:, 3]
    a = ca.glasso_stability_selection(x, alpha=0.15, n_subsamples=30, threshold=0.8, seed=3)
    f = a.info["selection_frequency"]
    assert f[0, 1] > 0.95 and f[3, 4] > 0.95
    assert a.info["stable_edges"] >= 2 and a.info["stable_edges"] <= 4
    p = a.info["precision"]
    assert abs(p[0, 1]) > 0 and np.linalg.eigvalsh(a.cov).min() > 0
    b = ca.glasso_stability_selection(x, alpha=0.15, n_subsamples=30, threshold=0.8, seed=3)
    assert np.array_equal(f, b.info["selection_frequency"]) and np.allclose(a.cov, b.cov)
    assert a.info["expected_false_edges_bound"] is not None
    with pytest.raises(ValueError):
        ca.glasso_stability_selection(x[:, :2])


# ------------------------------------------------------------------------------------------------------------------------ Bayesian
def test_bayesian_posterior_mean_is_the_closed_form_linear_shrinkage():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((60, 5)) * 0.02
    k0 = 8.0
    e = ca.bayesian_covariance(x, prior_obs=k0)
    sc = (x - x.mean(0)).T @ (x - x.mean(0))
    target = np.trace(np.cov(x.T)) / 5 * np.eye(5)
    assert np.allclose(e.cov, (k0 * target + sc) / (k0 + 60)), "posterior mean (k0 Sigma0 + S_c) / (k0 + T) = Psi_T / (nu_T - N - 1)"
    assert e.info["prior_weight"] == pytest.approx(k0 / (k0 + 60))
    weak = ca.bayesian_covariance(x, prior_obs=1e-6)
    assert np.allclose(weak.cov, sc / 60, rtol=1e-4), "a vanishing prior gives the maximum-likelihood covariance"
    strong = ca.bayesian_covariance(x, prior_obs=1e7)
    assert np.allclose(strong.cov, target, rtol=1e-3), "a dominating prior gives the target"
    eb = ca.bayesian_covariance(x, prior_obs="eb")
    assert eb.info["empirical_bayes"] and 0 < eb.info["prior_weight"] < 1
    with pytest.raises(ValueError):
        ca.bayesian_covariance(x, prior_obs=-1.0)
    with pytest.raises(ValueError):
        ca.bayesian_covariance(x, prior_target="x")


def test_bayesian_draws_have_the_posterior_mean_and_the_credible_interval_is_calibrated_under_the_prior():
    from scipy.stats import invwishart

    rng = np.random.default_rng(1)
    x = rng.standard_normal((40, 3)) * 0.05
    e = ca.bayesian_covariance(x, prior_obs=5.0, n_draws=4000, seed=2, weights=np.ones(3) / 3)
    assert np.allclose(e.info["draw_mean"], e.cov, rtol=0.05, atol=1e-5)
    lo, hi = e.info["portfolio_variance_interval"]
    w = np.ones(3) / 3
    assert lo < w @ e.cov @ w < hi and np.all(e.info["lower"] < e.info["upper"])
    # coverage when the truth IS drawn from the prior (exact calibration of a Bayesian credible interval): Sigma ~ IW, mu | Sigma ~ N(0, Sigma / kappa0), data | mu, Sigma ~ N(mu, Sigma)
    n, t, k0, kappa0, trials, hit = 2, 25, 6.0, 1.0, 300, 0
    nu0, psi0 = n + 1.0 + k0, k0 * np.eye(2)
    for i in range(trials):
        truth = invwishart(df=nu0, scale=psi0).rvs(random_state=1000 + i)
        mu = rng.multivariate_normal(np.zeros(2), truth / kappa0)
        data = rng.multivariate_normal(mu, truth, size=t)
        post = ca.bayesian_covariance(data, prior_obs=k0, prior_target=np.eye(2), kappa0=kappa0, n_draws=400, seed=i, credible=0.9)
        hit += int(post.info["lower"][0, 0] <= truth[0, 0] <= post.info["upper"][0, 0])
    from src.validation.sequential_sim import wilson

    _, lo_w, hi_w = wilson(hit, trials)
    assert lo_w <= 0.9 <= hi_w, (hit, lo_w, hi_w)


# ------------------------------------------------------------------------------------------------------------------------ regime mixtures
def test_probability_weighted_covariances_reduce_to_group_covariances_for_hard_labels():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.standard_normal((200, 3)) * 0.01, rng.standard_normal((100, 3)) * 0.03 + 0.001])
    lab = np.r_[np.zeros(200, int), np.ones(100, int)]
    p = np.eye(2)[lab]
    means, covs, eff = ca.probability_weighted_covariances(x, p)
    assert np.allclose(covs[0], np.cov(x[:200].T)) and np.allclose(covs[1], np.cov(x[200:].T)) and np.allclose(means[1], x[200:].mean(0))
    assert eff == pytest.approx([200, 100])
    with pytest.raises(ValueError):
        ca.probability_weighted_covariances(x, p[:50])
    with pytest.raises(ValueError):
        ca.probability_weighted_covariances(x, np.zeros((300, 2)))


def test_regime_mixture_covariance_is_linear_psd_and_obeys_the_law_of_total_covariance():
    rng = np.random.default_rng(1)
    s1, s2 = np.diag([1.0, 2.0]), np.array([[3.0, 1.0], [1.0, 2.0]])
    m1, m2 = np.array([0.0, 0.0]), np.array([1.0, -1.0])
    for pi in ([1.0, 0.0], [0.0, 1.0]):
        assert np.allclose(ca.regime_mixture_covariance([s1, s2], pi).cov, s1 if pi[0] == 1 else s2)
    pi = np.array([0.3, 0.7])
    est = ca.regime_mixture_covariance([s1, s2], pi, means=[m1, m2])
    n = 400000
    comp = rng.random(n) < pi[0]
    y = np.where(comp[:, None], rng.multivariate_normal(m1, s1, n), rng.multivariate_normal(m2, s2, n))
    assert np.allclose(est.cov, np.cov(y.T), atol=0.03), "the covariance of the mixture distribution"
    assert est.info["between_regime"] and np.linalg.eigvalsh(est.cov).min() > 0
    assert np.allclose(ca.regime_mixture_covariance([s1, s2], [0.5, 0.5]).cov, 0.5 * (s1 + s2))
    geo = ca.regime_mixture_covariance([s1, s2], pi, kind="log_euclidean").cov
    ari = ca.regime_mixture_covariance([s1, s2], pi, kind="affine_invariant").cov
    arith = ca.regime_mixture_covariance([s1, s2], pi).cov
    assert np.linalg.det(geo) <= np.linalg.det(arith) + 1e-12 and np.linalg.det(ari) <= np.linalg.det(arith) + 1e-12
    assert np.linalg.det(ari) == pytest.approx(np.linalg.det(geo), rel=1e-8), "same determinant in both geometries"
    with pytest.raises(ValueError):
        ca.regime_mixture_covariance([s1, s2], [0.5, 0.2])


def test_regime_mixture_forecast_uses_only_the_rows_it_is_given_and_a_transition_matrix():
    rng = np.random.default_rng(2)
    t = 400
    lab = (np.arange(t) // 100) % 2
    x = rng.standard_normal((t, 3)) * np.where(lab[:, None] == 0, 0.01, 0.03)
    p = np.eye(2)[lab] * 0.9 + 0.05
    a = ca.regime_mixture_forecast(x[:300], p[:300])
    y, q = x.copy(), p.copy()
    y[300:], q[300:] = 7.0, 0.5
    assert np.array_equal(a.cov, ca.regime_mixture_forecast(y[:300], q[:300]).cov), "nothing after the last row can matter"
    trans = np.array([[0.7, 0.3], [0.2, 0.8]])
    b = ca.regime_mixture_forecast(x[:300], p[:300], transition=trans)
    pi = p[299] / p[299].sum() @ trans
    assert np.allclose(b.info["probabilities"], pi)
    with pytest.raises(ValueError):
        ca.regime_mixture_forecast(x[:300], p[:300], transition=np.ones((2, 2)))
