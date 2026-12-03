"""Information theory (src/mathlib/infotheory.py) against analytical results: Gaussian mutual information, partial correlation, the transfer entropy of a linear VAR, directed information of a linear
filter, invariances, finite-sample bias, null calibration through Wilson intervals, leak-free feature selection, and the definitions of distance correlation and HSIC."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

from src.mathlib import infotheory as it
from src.validation import sequential_sim as sim


def _ok(k, n, bound):
    return sim.wilson(k, n)[1] <= bound


def _gauss(rho, n, seed):
    r = np.random.default_rng(seed)
    x = r.standard_normal(n)
    return x, rho * x + np.sqrt(1 - rho ** 2) * r.standard_normal(n)


def _var(n, a=0.5, b=0.6, c=0.5, seed=0):
    r = np.random.default_rng(seed)
    x, y = np.zeros(n), np.zeros(n)
    for t in range(n - 1):
        y[t + 1] = b * y[t] + r.standard_normal()
        x[t + 1] = a * x[t] + c * y[t] + r.standard_normal()
    return x, y


def _ar1(n, phi, seed):
    r = np.random.default_rng(seed)
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + r.standard_normal()
    return z


# ------------------------------------------------------------------------------------------------------------------------------------------ mutual information
@pytest.mark.parametrize("rho", [0.3, 0.6, 0.9])
def test_ksg_recovers_the_gaussian_mutual_information(rho):
    x, y = _gauss(rho, 4000, 1)
    assert it.mutual_information_ksg(x, y, k=4) == pytest.approx(it.gaussian_mi_from_correlation(rho), abs=0.05)
    assert it.mutual_information_gaussian(x, y) == pytest.approx(it.gaussian_mi_from_correlation(rho), abs=0.02)


def test_the_closed_form_is_the_textbook_value():
    assert it.gaussian_mi_from_correlation(0.0) == 0.0
    assert it.gaussian_mi_from_correlation(0.8) == pytest.approx(-0.5 * np.log(1 - 0.64), abs=1e-14)
    with pytest.raises(ValueError):
        it.gaussian_mi_from_correlation(1.0)


def test_ksg_error_shrinks_with_sample_size():
    rho, errs = 0.7, []
    for n in (200, 3000):
        errs.append(np.mean([abs(it.mutual_information_ksg(*_gauss(rho, n, s)) - it.gaussian_mi_from_correlation(rho)) for s in range(6)]))
    assert errs[1] < errs[0] and errs[1] < 0.04


def test_ksg_handles_a_multivariate_gaussian_pair():
    r = np.random.default_rng(3)
    x = r.standard_normal((3000, 2))
    y = x @ np.array([[0.6, 0.2], [0.1, 0.5]]) + 0.7 * r.standard_normal((3000, 2))
    assert it.mutual_information_ksg(x, y) == pytest.approx(it.mutual_information_gaussian(x, y), abs=0.08)


def test_independence_gives_about_zero():
    r = np.random.default_rng(5)
    vals = [it.mutual_information_ksg(r.standard_normal(1500), r.standard_normal(1500)) for _ in range(8)]
    assert abs(np.mean(vals)) < 0.02 and max(abs(v) for v in vals) < 0.06


def test_ksg_is_invariant_to_affine_rescaling_and_binned_to_monotone_maps():
    x, y = _gauss(0.6, 1500, 2)
    base = it.mutual_information_ksg(x, y, seed=1)
    assert it.mutual_information_ksg(100 * x + 5, 0.01 * y - 3, seed=1) == pytest.approx(base, abs=1e-6)
    b = it.mutual_information_binned(x, y, bins=6)
    assert it.mutual_information_binned(np.exp(x), y ** 3, bins=6) == pytest.approx(b, abs=1e-12)
    assert it.mutual_information_binned(x, y, bins=6) == pytest.approx(it.mutual_information_binned(y, x, bins=6), abs=1e-12)            # symmetry


def test_mutual_information_detects_a_nonlinear_dependence_that_correlation_misses():
    r = np.random.default_rng(7)
    x = r.standard_normal(2500)
    y = x ** 2 + 0.2 * r.standard_normal(2500)
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.06
    assert it.mutual_information_ksg(x, y) > 0.5 and it.mutual_information_binned(x, y, bins=8) > 0.4
    assert it.mutual_information_gaussian(x, y) < 0.01                                      # a parametric (linear) estimate cannot see it


def test_the_plug_in_bias_of_the_binned_estimator_matches_theory_and_miller_madow_removes_it():
    n, bins, reps = 400, 6, 120
    plug, mm = [], []
    for s in range(reps):
        r = np.random.default_rng(s)
        x, y = r.standard_normal(n), r.standard_normal(n)
        plug.append(it.mutual_information_binned(x, y, bins, correction="none"))
        mm.append(it.mutual_information_binned(x, y, bins, correction="miller_madow"))
    theory = (bins - 1) ** 2 / (2 * n)
    assert np.mean(plug) == pytest.approx(theory, rel=0.2)
    assert abs(np.mean(mm)) < 0.25 * theory
    assert abs(np.mean(mm)) < abs(np.mean(plug))


def test_permutation_null_is_calibrated_by_simulation():
    rejects, n_sim = 0, 150
    for s in range(n_sim):
        r = np.random.default_rng(1000 + s)
        res = it.permutation_null_mi(r.standard_normal(200), r.standard_normal(200), method="binned", bins=4, n_perm=39, seed=s, shift=False)
        rejects += res["p_value"] <= 0.05
    assert _ok(rejects, n_sim, 0.05)
    x, y = _gauss(0.5, 300, 3)
    assert it.permutation_null_mi(x, y, method="binned", bins=4, n_perm=39)["p_value"] <= 0.05


def test_circular_shift_null_stays_calibrated_for_autocorrelated_independent_series():
    rejects, n_sim = 0, 80
    for s in range(n_sim):
        res = it.permutation_null_mi(_ar1(300, 0.9, s), _ar1(300, 0.9, 5000 + s), method="gaussian", n_perm=39, seed=s, shift=True)
        rejects += res["p_value"] <= 0.05
    assert _ok(rejects, n_sim, 0.05)


# ------------------------------------------------------------------------------------------------------------------------------------------ conditional mutual information
def test_cmi_of_a_common_cause_is_zero_while_the_marginal_mi_is_not():
    r = np.random.default_rng(4)
    z = r.standard_normal(3000)
    x, y = z + 0.5 * r.standard_normal(3000), z + 0.5 * r.standard_normal(3000)
    assert it.mutual_information_ksg(x, y) > 0.4
    assert abs(it.conditional_mutual_information_ksg(x, y, z)) < 0.04
    assert it.conditional_mutual_information_binned(x, y, z, bins=4) < 0.05


def test_cmi_matches_the_partial_correlation_formula_for_a_collider():
    r = np.random.default_rng(6)
    x, y = r.standard_normal(4000), r.standard_normal(4000)
    z = x + y + 0.5 * r.standard_normal(4000)
    rxy, rxz, ryz = (np.corrcoef(a, b)[0, 1] for a, b in ((x, y), (x, z), (y, z)))
    pc = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    exact = -0.5 * np.log(1 - pc ** 2)
    assert exact > 0.3
    assert it.conditional_mutual_information_ksg(x, y, z) == pytest.approx(exact, abs=0.08)
    assert it.gaussian_cmi(x, y, z) == pytest.approx(exact, abs=1e-9)


# ------------------------------------------------------------------------------------------------------------------------------------------ transfer entropy
def _analytic_var_te(a, b, c):
    A = np.array([[a, c], [0.0, b]])
    S = solve_discrete_lyapunov(A, np.eye(2))
    S1 = A @ S @ A.T + np.eye(2)
    v_restricted = S1[0, 0] - (A @ S)[0, 0] ** 2 / S[0, 0]
    return 0.5 * np.log(v_restricted / 1.0)


def test_transfer_entropy_of_a_linear_var_matches_the_closed_form():
    exact = _analytic_var_te(0.5, 0.6, 0.5)
    x, y = _var(6000, seed=3)
    assert it.transfer_entropy(y, x, method="gaussian") == pytest.approx(exact, abs=0.015)
    assert it.transfer_entropy(y, x, method="ksg") == pytest.approx(exact, abs=0.04)
    assert abs(it.transfer_entropy(x, y, method="gaussian")) < 0.01                             # no coupling in the other direction
    assert abs(it.transfer_entropy(x, y, method="ksg")) < 0.03


def test_the_surrogate_test_finds_the_driver_and_not_the_follower():
    x, y = _var(1500, seed=11)
    fwd = it.transfer_entropy_test(y, x, method="ksg", n_surrogates=39, seed=1)
    rev = it.transfer_entropy_test(x, y, method="ksg", n_surrogates=39, seed=1)
    assert fwd["p_value"] <= 0.05 and rev["p_value"] > 0.05 and fwd["valid_for_autocorrelated_series"]
    assert fwd["te"] > fwd["surrogate_quantile_95"] and fwd["effective_te"] == pytest.approx(fwd["te"] - fwd["surrogate_mean"])
    blk = it.transfer_entropy_test(y, x, method="gaussian", surrogate="block", n_surrogates=99, seed=2)
    assert blk["p_value"] <= 0.05


def test_transfer_entropy_surrogate_test_is_calibrated_for_independent_autocorrelated_series():
    rejects, n_sim = 0, 100
    for s in range(n_sim):
        res = it.transfer_entropy_test(_ar1(300, 0.8, s), _ar1(300, 0.8, 7000 + s), method="gaussian", n_surrogates=39, seed=s)
        rejects += res["p_value"] <= 0.05
    assert _ok(rejects, n_sim, 0.05)


def test_the_iid_surrogate_is_flagged_as_invalid_for_dependent_series():
    x, y = _var(300, seed=2)
    assert it.transfer_entropy_test(y, x, method="gaussian", surrogate="iid", n_surrogates=19)["valid_for_autocorrelated_series"] is False


def test_transfer_entropy_is_reproducible_with_a_seed():
    x, y = _var(500, seed=1)
    a = it.transfer_entropy_test(y, x, method="ksg", n_surrogates=19, seed=5)
    b = it.transfer_entropy_test(y, x, method="ksg", n_surrogates=19, seed=5)
    assert a == b


def test_transfer_entropy_with_a_longer_lag_finds_the_true_delay():
    r = np.random.default_rng(8)
    n = 4000
    y = r.standard_normal(n)
    x = np.zeros(n)
    for t in range(3, n):
        x[t] = 0.4 * x[t - 1] + 0.8 * y[t - 3] + r.standard_normal() * 0.5
    te = [it.transfer_entropy(y, x, lag=g, method="gaussian") for g in (1, 2, 3, 4)]
    assert int(np.argmax(te)) == 2 and te[2] > 0.3


def test_coupled_logistic_maps_show_the_direction_of_the_coupling():
    n = 1200
    r = np.random.default_rng(0)
    x, y = np.zeros(n), np.zeros(n)
    x[0], y[0] = r.uniform(0.2, 0.8, 2)
    f = lambda v: 3.8 * v * (1 - v)  # noqa: E731
    eps = 0.25                                                                                    # y drives x
    for t in range(n - 1):
        y[t + 1] = f(y[t])
        x[t + 1] = (1 - eps) * f(x[t]) + eps * f(y[t])
    fwd = it.transfer_entropy_test(y, x, method="ksg", n_surrogates=39, seed=1)
    rev = it.transfer_entropy_test(x, y, method="ksg", n_surrogates=39, seed=1)
    assert fwd["te"] > rev["te"] and fwd["p_value"] <= 0.05


def test_transfer_entropy_rejects_bad_inputs():
    with pytest.raises(ValueError):
        it.transfer_entropy(np.zeros(100), np.zeros(90))
    with pytest.raises(ValueError):
        it.transfer_entropy(np.zeros(10), np.zeros(10))
    with pytest.raises(ValueError):
        it.transfer_entropy(np.zeros(100), np.zeros(100), method="magic")
    with pytest.raises(ValueError):
        it.mutual_information_ksg([1.0, np.nan, 2.0, 3.0, 4.0, 5.0], np.arange(6.0))


# ------------------------------------------------------------------------------------------------------------------------------------------ directed information
def test_directed_information_rate_of_a_linear_filter_is_the_closed_form_and_exceeds_transfer_entropy():
    a, c, se = 0.6, 0.8, 0.7
    r = np.random.default_rng(2)
    n = 8000
    x = r.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = a * y[t - 1] + c * x[t] + se * r.standard_normal()
    exact = 0.5 * np.log(1 + c ** 2 / se ** 2)
    assert it.directed_information_rate(x, y, memory=3, method="gaussian") == pytest.approx(exact, abs=0.02)
    assert it.directed_information_rate(x, y, memory=2, method="ksg") == pytest.approx(exact, abs=0.06)
    assert abs(it.transfer_entropy(x, y, method="gaussian")) < 0.01                               # the effect is contemporaneous: transfer entropy starts one step later
    assert abs(it.transfer_entropy(y, x, method="gaussian")) < 0.01                               # nothing flows back with a delay (Massey's reverse term is the delayed one)
    assert it.directed_information_rate(y, x, memory=3) > 0.2                                    # the undelayed reverse quantity is NOT zero: y_i contains x_i, so DI(Y->X) is a statement about coincidence, not about direction


# ------------------------------------------------------------------------------------------------------------------------------------------ feature selection
def _panel(n=1200, seed=0):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, 8))
    X[:, 2] = X[:, 0] + 0.1 * r.standard_normal(n)                                               # a near-copy of feature 0
    y = X[:, 0] ** 2 + X[:, 1] + 0.3 * r.standard_normal(n)
    return X, y


def test_mrmr_finds_the_relevant_features_and_drops_the_redundant_copy():
    X, y = _panel()
    res = it.mrmr(X, y, 2)
    assert 1 in res["selected"] and len({0, 2} & set(res["selected"])) == 1
    res3 = it.mrmr(X, y, 3)
    assert set(res3["selected"][:2]) <= {0, 1, 2} and res3["selected"][2] not in (0, 1, 2) or len({0, 1, 2} & set(res3["selected"])) == 3
    ksg = it.mrmr(X, y, 2, method="ksg")
    assert 1 in ksg["selected"]
    assert it.cmim(X, y, 2)["selected"].count(1) == 1


def test_selection_never_reads_rows_after_the_training_end():
    X, y = _panel(1000, 1)
    base = it.time_ordered_selection(X, y, 600, 3, horizon=1)
    X2, y2 = X.copy(), y.copy()
    r = np.random.default_rng(99)
    X2[600:] = r.standard_normal(X2[600:].shape) * 50
    y2[600:] = X2[600:, 7] * 10 + 1e6                                                              # the rewritten future is adversarial: perfectly related to a noise feature
    again = it.time_ordered_selection(X2, y2, 600, 3, horizon=1)
    assert again["selected"] == base["selected"] and again["scores"] == base["scores"] and base["rows_used"] == 600
    for algo in ("cmim",):
        assert it.time_ordered_selection(X2, y2, 600, 3, algorithm=algo)["selected"] == it.time_ordered_selection(X, y, 600, 3, algorithm=algo)["selected"]


def test_the_label_horizon_purges_the_last_rows_whose_labels_look_into_the_future():
    X, y = _panel(1000, 2)
    base = it.time_ordered_selection(X, y, 600, 2, horizon=5)
    assert base["rows_used"] == 596 and base["purge_gap"] == 4
    X2, y2 = X.copy(), y.copy()
    X2[596:600] = 1e3
    y2[596:600] = -1e3
    assert it.time_ordered_selection(X2, y2, 600, 2, horizon=5)["selected"] == base["selected"]


def test_walk_forward_selection_uses_expanding_past_only():
    X, y = _panel(1000, 3)
    folds = it.walk_forward_selection(X, y, 3, 2)
    assert [f["train_end"] for f in folds] == sorted(f["train_end"] for f in folds) and all(f["rows_used"] <= f["train_end"] for f in folds)
    assert all(1 in f["selected"] for f in folds)


def test_selection_rejects_bad_requests():
    X, y = _panel(200)
    with pytest.raises(ValueError):
        it.mrmr(X, y, 20)
    with pytest.raises(ValueError):
        it.time_ordered_selection(X, y, 20, 2)
    with pytest.raises(ValueError):
        it.mrmr(X, y, 2, scheme="x")


# ------------------------------------------------------------------------------------------------------------------------------------------ distance correlation and HSIC
def test_distance_correlation_matches_the_definition_on_a_tiny_sample():
    x = np.array([1.0, 2.5, 3.0, 4.2, 7.0, 8.1])
    y = np.array([2.0, 1.0, 4.0, 3.5, 9.0, 5.0])
    n = len(x)
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    B = b - b.mean(0) - b.mean(1)[:, None] + b.mean()
    dcov2, dvx, dvy = (A * B).sum() / n ** 2, (A * A).sum() / n ** 2, (B * B).sum() / n ** 2
    assert it.distance_correlation(x, y) == pytest.approx(np.sqrt(dcov2 / np.sqrt(dvx * dvy)), abs=1e-12)


def test_distance_correlation_properties():
    r = np.random.default_rng(1)
    x = r.standard_normal(400)
    assert it.distance_correlation(x, 3 * x - 2) == pytest.approx(1.0, abs=1e-9)
    y = x ** 2
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.15 and it.distance_correlation(x, y) > 0.4
    xs = r.standard_normal((300, 2))
    q = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    z = r.standard_normal(300)
    assert it.distance_correlation(xs @ q, z + xs[:, 0]) == pytest.approx(it.distance_correlation(xs, z + xs[:, 0]), abs=1e-9)         # rotation invariance
    assert it.distance_correlation(5 * xs, z) == pytest.approx(it.distance_correlation(xs, z), abs=1e-9)                                  # scale invariance
    indep = [it.distance_correlation(r.standard_normal(200), r.standard_normal(200), bias_corrected=True) for _ in range(40)]
    assert abs(np.mean(indep)) < 0.02                                                                                                   # the bias-corrected version is centred at zero
    biased = [it.distance_correlation(r.standard_normal(60), r.standard_normal(60)) for _ in range(40)]
    assert np.mean(biased) > 0.08                                                                                                       # the raw statistic is biased upward


def test_hsic_is_unbiased_under_independence_and_detects_dependence():
    vals = [it.hsic(np.random.default_rng(s).standard_normal(120), np.random.default_rng(10 ** 4 + s).standard_normal(120)) for s in range(150)]
    se = np.std(vals, ddof=1) / np.sqrt(len(vals))
    assert abs(np.mean(vals)) < 3.5 * se
    r = np.random.default_rng(2)
    x = r.standard_normal(300)
    assert it.hsic(x, np.cos(2 * x) + 0.1 * r.standard_normal(300)) > 20 * abs(np.mean(vals))
    assert it.hsic(x, x, unbiased=False) > 0
    b = it.median_bandwidth(x)
    d = np.abs(x[:, None] - x[None, :])[np.triu_indices(300, 1)]
    assert b == pytest.approx(np.median(d), rel=1e-12)


def test_dependence_tests_are_calibrated_and_powerful():
    for stat in ("dcor", "hsic"):
        rejects, n_sim = 0, 80
        for s in range(n_sim):
            res = it.dependence_test(_ar1(120, 0.7, s), _ar1(120, 0.7, 9000 + s), statistic=stat, test="circular", n_perm=39, seed=s)
            rejects += res["p_value"] <= 0.05
        assert _ok(rejects, n_sim, 0.05), stat
        r = np.random.default_rng(1)
        x = r.standard_normal(150)
        res = it.dependence_test(x, x ** 2 + 0.2 * r.standard_normal(150), statistic=stat, n_perm=99)
        assert res["p_value"] <= 0.02 and abs(res["pearson_correlation"]) < 0.3
    with pytest.raises(ValueError):
        it.dependence_test(np.arange(10.0), np.arange(10.0), statistic="x")


# ------------------------------------------------------------------------------------------------------------------------------------------ ties and discrete data (regression tests for the tie-aware binning)
def test_discretise_never_splits_a_tied_value_and_codes_discrete_data_natively():
    x = np.array([1.0] * 30 + [2.0] * 50 + [3.0] * 20)
    c = it.discretise(x, 8)
    assert len(np.unique(c)) == 3 and all(len(set(c[x == v])) == 1 for v in (1.0, 2.0, 3.0))
    mixed = np.concatenate([np.zeros(500), np.random.default_rng(0).standard_normal(500)])           # a big tie group plus a continuous part
    cm = it.discretise(mixed, 8)
    assert len(set(cm[:500])) == 1
    z = np.random.default_rng(1).standard_normal(3000)
    assert np.array_equal(it.discretise(z, 6), it.discretise(np.exp(z), 6)) and np.bincount(it.discretise(z, 6)).std() < 5   # monotone invariance and balanced bins


def test_binned_conditional_mi_and_transfer_entropy_are_right_for_binary_series():
    r = np.random.default_rng(5)
    n = 4000
    z = r.integers(0, 2, n)
    x = np.where(r.random(n) < 0.8, z, 1 - z)
    y = np.where(r.random(n) < 0.8, z, 1 - z)                                                      # X and Y independent given Z, dependent marginally
    assert it.mutual_information_binned(x, y, 4) > 0.05
    assert abs(it.conditional_mutual_information_binned(x, y, z, 4)) < 0.01
    t = np.arange(n, dtype=float)
    assert abs(it.conditional_mutual_information_binned(r.integers(0, 2, n), r.integers(0, 2, n), t, 4)) < 0.05
    src = r.integers(0, 2, n)
    tgt = np.zeros(n, int)
    for i in range(1, n):
        tgt[i] = src[i - 1] if r.random() < 0.9 else r.integers(0, 2)                              # the target copies the source's previous value 90% of the time
    assert it.transfer_entropy(src.astype(float), tgt.astype(float), method="binned", bins=2) > 0.3
    assert abs(it.transfer_entropy(tgt.astype(float), src.astype(float), method="binned", bins=2)) < 0.02
