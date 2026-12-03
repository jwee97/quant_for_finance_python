"""Independent verification (adversarial) of src/mathlib/infotheory.py: closed forms for Gaussians, a brute-force distance correlation, null calibration of the unbiased statistics, a future-rewrite test
of the time-ordered feature selection, and pinned defects (strict xfail) found by trying to break the binned estimators.

Everything here is written by the verifier from the definitions, not copied from the implementer's tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

from src.mathlib import infotheory as it


def _var1(a, b, c, n, seed):
    """x_{t+1} = a x_t + c y_t + e, y_{t+1} = b y_t + u (unit noise)."""
    r = np.random.default_rng(seed)
    x, y = np.zeros(n), np.zeros(n)
    for t in range(n - 1):
        y[t + 1] = b * y[t] + r.standard_normal()
        x[t + 1] = a * x[t] + c * y[t] + r.standard_normal()
    return x, y


def _te_closed_form(a, b, c):
    A = np.array([[a, c], [0.0, b]])
    S = solve_discrete_lyapunov(A, np.eye(2))
    S1 = A @ S @ A.T + np.eye(2)
    return 0.5 * np.log(S1[0, 0] - (A @ S)[0, 0] ** 2 / S[0, 0])           # Var(x_{t+1} | x_t) over the innovation variance 1


# ---------------------------------------------------------------------------------------------------------------------------------------------- closed forms
def test_multivariate_gaussian_mi_ksg_and_parametric_match_the_log_determinant_formula():
    Sig = np.array([[1, .5, .3, 0], [.5, 1, .2, .4], [.3, .2, 1, .1], [0, .4, .1, 1]])
    Z = np.random.default_rng(1).multivariate_normal(np.zeros(4), Sig, 3000)
    X, Y = Z[:, :2], Z[:, 2:]
    s = np.cov(Z.T)                                                                    # the sample covariance: the parametric estimate must equal the formula applied to it exactly
    formula = 0.5 * np.log(np.linalg.det(s[:2, :2]) * np.linalg.det(s[2:, 2:]) / np.linalg.det(s))
    assert it.mutual_information_gaussian(X, Y) == pytest.approx(formula, abs=1e-12)
    assert abs(it.mutual_information_ksg(X, Y, k=4) - formula) < 0.03


def test_transfer_entropy_of_a_linear_var_matches_the_lyapunov_closed_form_and_vanishes_in_reverse():
    a, b, c = 0.5, 0.6, 0.5
    x, y = _var1(a, b, c, 8000, 2)
    exact = _te_closed_form(a, b, c)
    assert it.transfer_entropy(y, x, method="gaussian") == pytest.approx(exact, abs=0.02)
    assert it.transfer_entropy(y, x, method="ksg") == pytest.approx(exact, abs=0.03)
    assert abs(it.transfer_entropy(x, y, method="gaussian")) < 0.01
    assert abs(it.transfer_entropy(x, y, method="ksg")) < 0.02


def test_directed_information_rate_of_an_instantaneous_linear_channel():
    r = np.random.default_rng(3)
    x = r.standard_normal(6000)
    y = 0.8 * x + 0.5 * r.standard_normal(6000)
    exact = 0.5 * np.log(1 + 0.8 ** 2 / 0.5 ** 2)
    assert it.directed_information_rate(x, y, memory=2) == pytest.approx(exact, abs=0.03)
    assert it.directed_information_rate(x, y, memory=2, method="ksg") == pytest.approx(exact, abs=0.05)


def test_conditional_mi_with_a_vector_conditioning_set_equals_the_partial_correlation_formula():
    r = np.random.default_rng(4)
    n = 3000
    Z = r.standard_normal((n, 2))
    x = Z @ np.array([[1.0], [0.5]]) + 0.7 * r.standard_normal((n, 1))
    y = 0.6 * x + Z @ np.array([[0.2], [-0.4]]) + 0.7 * r.standard_normal((n, 1))
    S = np.cov(np.hstack([x, y, Z]).T)
    Sxy_z = S[:2, :2] - S[:2, 2:] @ np.linalg.inv(S[2:, 2:]) @ S[2:, :2]
    rho = Sxy_z[0, 1] / np.sqrt(Sxy_z[0, 0] * Sxy_z[1, 1])
    exact = -0.5 * np.log(1 - rho ** 2)
    assert it.gaussian_cmi(x, y, Z) == pytest.approx(exact, abs=1e-10)
    assert abs(it.conditional_mutual_information_ksg(x, y, Z, k=4) - exact) < 0.025


def test_distance_correlation_matches_a_brute_force_double_centred_computation_and_unbiased_versions_are_centred_at_zero():
    r = np.random.default_rng(5)
    x = r.standard_normal(250)
    y = x ** 2 + 0.3 * r.standard_normal(250)
    a = np.abs(x[:, None] - x[None]); b = np.abs(y[:, None] - y[None])
    A = a - a.mean(0) - a.mean(1)[:, None] + a.mean(); B = b - b.mean(0) - b.mean(1)[:, None] + b.mean()
    assert it.distance_correlation(x, y) == pytest.approx(float(np.sqrt((A * B).mean() / np.sqrt((A * A).mean() * (B * B).mean()))), abs=1e-12)
    assert it.distance_correlation(x, y) > 0.4 and abs(np.corrcoef(x, y)[0, 1]) < 0.2                      # dependence without linear correlation
    vals = np.array([it.distance_correlation(r.standard_normal(40), r.standard_normal(40), bias_corrected=True) for _ in range(300)])
    h = np.array([it.hsic(r.standard_normal(40), r.standard_normal(40)) for _ in range(300)])
    assert abs(vals.mean()) < 4 * vals.std() / np.sqrt(300) and abs(h.mean()) < 4 * h.std() / np.sqrt(300)    # both are U-statistics: mean zero under independence


def test_ksg_and_gaussian_mi_are_invariant_to_affine_rescaling_and_binned_to_monotone_maps():
    r = np.random.default_rng(6)
    x = r.standard_normal(800); y = 0.6 * x + r.standard_normal(800)
    assert it.mutual_information_ksg(x, y) == pytest.approx(it.mutual_information_ksg(10 * x + 3, 0.01 * y - 7), abs=1e-6)
    assert it.mutual_information_binned(x, y) == pytest.approx(it.mutual_information_binned(np.exp(x), y ** 3), abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------------------------------------- leakage
def test_time_ordered_selection_never_reads_rows_at_or_after_the_cut_for_both_algorithms_and_every_fold():
    r = np.random.default_rng(7)
    n, p = 600, 6
    X = r.standard_normal((n, p))
    y = X[:, 2] + 0.5 * X[:, 4] + 0.5 * r.standard_normal(n)
    for algorithm in ("mrmr", "cmim"):
        for horizon in (1, 5):
            base = it.time_ordered_selection(X, y, 300, 3, horizon=horizon, algorithm=algorithm)
            X2, y2 = X.copy(), y.copy()
            last = 300 - (horizon - 1)
            X2[last:] = r.standard_normal((n - last, p)) * 100
            y2[last:] = -y2[last:] * 7 + 1e3
            again = it.time_ordered_selection(X2, y2, 300, 3, horizon=horizon, algorithm=algorithm)
            assert base["selected"] == again["selected"] and base["scores"] == again["scores"] and base["rows_used"] == 300 - (horizon - 1)
    folds = it.walk_forward_selection(X, y, 3, 2, horizon=3)
    X3, y3 = X.copy(), y.copy()
    cut = folds[0]["train_end"]
    X3[cut:] = 1e6
    y3[cut:] = -1e6
    again = it.walk_forward_selection(X3, y3, 3, 2, horizon=3)
    assert again[0]["selected"] == folds[0]["selected"]                                                    # the first fold cannot see anything after its own train end


# ---------------------------------------------------------------------------------------------------------------------------------------------- input validation
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_estimators_refuse_missing_and_infinite_values(bad):
    x = np.random.default_rng(0).standard_normal(100)
    y = x.copy(); y[3] = bad
    for fn in (it.mutual_information_ksg, it.mutual_information_binned, it.mutual_information_gaussian, it.distance_correlation, it.hsic):
        with pytest.raises(ValueError):
            fn(x, y)


def test_estimators_refuse_mismatched_lengths_and_impossible_neighbour_counts():
    x = np.random.default_rng(0).standard_normal(50)
    with pytest.raises(ValueError):
        it.mutual_information_ksg(x, x[:-1])
    with pytest.raises(ValueError):
        it.mutual_information_ksg(x, x, k=50)
    with pytest.raises(ValueError):
        it.transfer_entropy(x, x[:-1])
    with pytest.raises(ValueError):
        it.mutual_information_binned(x, x, bins=1)
    with pytest.raises(ValueError):
        it.gaussian_mi_from_correlation(1.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------- pinned defects
@pytest.mark.xfail(strict=True, reason="DEFECT (high): discretise() ranks with ties broken by array position, so for discrete / tied data the 'equal-frequency' cells split a tied value by time order; "
                   "a binary x that is independent of a trending y gets I(x;y) of about 1.3 nats (true value 0). Affects mutual_information_binned, conditional_mutual_information_binned, mrmr, cmim.")
def test_binned_mi_of_a_binary_variable_independent_of_a_trend_is_near_zero():
    r = np.random.default_rng(1)
    n = 2000
    x = r.integers(0, 2, n).astype(float)
    y = np.arange(n, dtype=float)
    assert abs(it.mutual_information_binned(x, y, bins=8)) < 0.05


@pytest.mark.xfail(strict=True, reason="DEFECT (high): same tie-breaking-by-position flaw: two independent-in-time binary series, or one dependent pair, give a binned MI far above the exact value at the default bins (8): "
                   "exact I = log 2 - H(0.8) = 0.193 nats, estimate about 1.4.")
def test_binned_mi_of_discrete_data_matches_the_exact_value():
    r = np.random.default_rng(2)
    n, p = 2000, 0.8
    x = r.integers(0, 2, n)
    y = np.where(r.random(n) < p, x, 1 - x)
    H = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    assert it.mutual_information_binned(x.astype(float), y.astype(float), bins=8) == pytest.approx(np.log(2) - H, abs=0.05)


def test_binned_mi_is_fine_for_continuous_data_so_the_defect_is_confined_to_ties():
    r = np.random.default_rng(3)
    x = r.standard_normal(3000)
    y = 0.8 * x + 0.6 * r.standard_normal(3000)
    exact = -0.5 * np.log(1 - 0.8 ** 2)
    assert 0.38 < it.mutual_information_binned(x, y, bins=8) < exact + 0.02                                  # discretisation to 8 cells loses some information: below the exact value, never above
    assert abs(it.mutual_information_binned(x, r.standard_normal(3000))) < 0.02


@pytest.mark.xfail(strict=True, reason="DEFECT (high, consequence of the tie-breaking flaw): with a binary direction label (sign of a return) mRMR and CMIM rank an irrelevant random-walk LEVEL feature (binned relevance 0.49 / 0.25 nats) "
                   "above the true signal (0.18 / 0.16), because the label's ties are split by time order and the trending feature follows time. KSG gives 0.003 for the random walk and 0.19 for the signal.")
@pytest.mark.parametrize("algorithm", ["mrmr", "cmim"])
def test_feature_selection_with_a_sign_label_prefers_the_true_signal_to_a_random_walk(algorithm):
    r = np.random.default_rng(0)
    n = 2000
    walk = np.cumsum(r.standard_normal(n))
    sig = r.standard_normal(n)
    y = np.sign(sig + r.standard_normal(n))
    X = np.column_stack([sig, walk, r.standard_normal(n)])
    res = it.mrmr(X, y, 1) if algorithm == "mrmr" else it.cmim(X, y, 1)
    assert res["selected"][0] == 0


def test_ksg_relevance_is_not_fooled_by_the_same_data():
    r = np.random.default_rng(0)
    n = 2000
    walk = np.cumsum(r.standard_normal(n))
    sig = r.standard_normal(n)
    y = np.sign(sig + r.standard_normal(n))
    assert it.mutual_information_ksg(sig, y) > 0.1 and it.mutual_information_ksg(walk, y) < 0.05
    assert it.mrmr(np.column_stack([sig, walk, r.standard_normal(n)]), y, 1, method="ksg")["selected"][0] == 0
