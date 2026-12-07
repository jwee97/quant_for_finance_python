"""Independent verification of MASTER_SPEC S13.0.07-.12 (orthogonalisation, neutralisation, marginal contribution, redundancy, nonlinear interactions, factor timing) and the new parts of S13.0.13-.15
(comomentum, independent bets). Expected values come from numpy / scipy / statsmodels or from closed forms derived in the comments, not from the implementation's own tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.linalg as sla
from scipy import stats

from src.alphalab import crowding as cr
from src.alphalab import interact as it
from src.alphalab import orthogonal as og
from src.models.regression import cross_sectional_ic
from src.portfolio.cov_compare import effective_number_of_bets


def _panel(rng, T, N, K=1):
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    return [pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=cols) for _ in range(K)]


def _std(v):
    return (v - v.mean()) / v.std()


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.07 orthogonalise
def test_sequential_orthogonalisation_equals_independent_gram_schmidt_by_least_squares_and_keeps_the_first_signal():
    rng = np.random.default_rng(1)
    a, b, c = _panel(rng, 30, 25, 3)
    b = 0.7 * a + 0.5 * b
    c = 0.4 * a - 0.5 * b + 0.3 * c
    out = og.orthogonalise({"a": a, "b": b, "c": c}, "sequential")
    for t in (0, 11, 29):
        Z = np.column_stack([_std(x.iloc[t].to_numpy()) for x in (a, b, c)])
        # independent: residual of each column on the previous (standardised) columns by lstsq, then re-scaled to unit population variance
        for k in range(3):
            v = Z[:, k]
            if k:
                coef = np.linalg.lstsq(Z[:, :k], v, rcond=None)[0]
                v = v - Z[:, :k] @ coef
            v = v / np.sqrt((v ** 2).mean())
            got = [out["a"], out["b"], out["c"]][k].iloc[t].to_numpy()
            # Z was standardised with ddof=1 (pandas) while the implementation uses ddof=0 (numpy) before projecting: the projection residual direction is the same, only the scale differs, and both are rescaled
            assert np.allclose(got, v, atol=1e-10) or np.allclose(got, -v, atol=1e-10), (t, k)
    Zc = np.stack([out[k].iloc[5].to_numpy() for k in "abc"], axis=1)
    assert np.allclose(Zc.T @ Zc / 25, np.eye(3), atol=1e-10)                  # orthonormal under the date's cross-section
    # the first signal is only standardised, never changed in direction
    assert np.corrcoef(out["a"].iloc[5], a.iloc[5])[0, 1] == pytest.approx(1.0, abs=1e-12)


def test_symmetric_orthogonalisation_is_loewdin_Z_G_inverse_sqrt_and_is_the_closest_orthonormal_set_and_order_free():
    rng = np.random.default_rng(2)
    a, b, c = _panel(rng, 20, 30, 3)
    b = 0.8 * a + 0.4 * b
    sig = {"a": a, "b": b, "c": c}
    out = og.orthogonalise(sig, "symmetric")
    out_perm = og.orthogonalise({"c": c, "a": a, "b": b}, "symmetric")
    for t in (0, 7, 19):
        Z = np.column_stack([x.iloc[t].to_numpy() for x in (a, b, c)])
        Z = (Z - Z.mean(0)) / Z.std(0)
        n = len(Z)
        G = Z.T @ Z / n
        Q = Z @ np.real(sla.fractional_matrix_power(G, -0.5))
        got = np.column_stack([out[k].iloc[t].to_numpy() for k in "abc"])
        assert np.allclose(got, Q, atol=1e-9)
        assert np.allclose(got.T @ got / n, np.eye(3), atol=1e-9)
        # closest in Frobenius norm: beats Gram-Schmidt in either order and random rotations of the Loewdin set
        gs = og.orthogonalise(sig, "sequential")
        gs_mat = np.column_stack([gs[k].iloc[t].to_numpy() for k in "abc"])
        d_loewdin = np.linalg.norm(got - Z)
        assert d_loewdin < np.linalg.norm(gs_mat - Z)
        for s in range(20):
            R = np.linalg.qr(np.random.default_rng(s).standard_normal((3, 3)))[0]
            assert d_loewdin <= np.linalg.norm(got @ R - Z) + 1e-9
        for k in "abc":
            assert np.allclose(out[k].iloc[t].to_numpy(), out_perm[k].iloc[t].to_numpy(), atol=1e-12)


def test_gram_schmidt_depends_on_the_order_and_collinear_or_thin_dates_are_left_missing_not_filled_with_noise():
    rng = np.random.default_rng(3)
    a, b = _panel(rng, 10, 20, 2)
    b = 0.9 * a + 0.3 * b
    ab = og.orthogonalise({"a": a, "b": b}, "sequential", order=["a", "b"])
    ba = og.orthogonalise({"a": a, "b": b}, "sequential", order=["b", "a"])
    assert not np.allclose(ab["a"].iloc[0], ba["a"].iloc[0])
    exact = og.orthogonalise({"a": a, "b": 3.0 * a + 2.0}, "sequential")       # b is an affine copy of a: nothing is left of it
    assert exact["b"].isna().all().all()
    exact_sym = og.orthogonalise({"a": a, "b": 3.0 * a + 2.0}, "symmetric")
    assert exact_sym["b"].isna().all().all()
    thin = og.orthogonalise({"a": a.iloc[:, :6], "b": b.iloc[:, :6]}, "sequential", min_assets=8)
    assert thin["a"].isna().all().all()
    with pytest.raises(ValueError):
        og.orthogonalise({"a": a}, "sequential")
    with pytest.raises(ValueError):
        og.orthogonalise({"a": a, "b": b}, "qr")


def test_orthogonalise_and_neutralise_are_date_by_date_so_rewriting_other_dates_changes_nothing():
    rng = np.random.default_rng(4)
    a, b = _panel(rng, 40, 25, 2)
    base = og.orthogonalise({"a": a, "b": b}, "symmetric")
    a2, b2 = a.copy(), b.copy()
    a2.iloc[21:] = rng.standard_normal(a2.iloc[21:].shape) * 9
    b2.iloc[21:] = rng.standard_normal(b2.iloc[21:].shape) * 9
    new = og.orthogonalise({"a": a2, "b": b2}, "symmetric")
    for k in "ab":
        pd.testing.assert_frame_equal(base[k].iloc[:21], new[k].iloc[:21], check_exact=True)
    expo = {"x": _panel(rng, 40, 25)[0]}
    expo2 = {"x": expo["x"].copy()}
    expo2["x"].iloc[21:] = 5.0 * rng.standard_normal(expo2["x"].iloc[21:].shape)
    n1 = og.neutralise(a, expo)
    n2 = og.neutralise(a2, expo2)
    pd.testing.assert_frame_equal(n1.iloc[:21], n2.iloc[:21], check_exact=True)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.08 neutralise
def test_neutralise_equals_statsmodels_wls_residual_with_exposures_groups_and_weights_and_is_exactly_orthogonal():
    import statsmodels.api as sm

    rng = np.random.default_rng(5)
    T, N = 12, 40
    y, e1, e2, wts = _panel(rng, T, N, 4)
    wts = wts.abs() + 0.1
    sector = pd.Series(rng.integers(0, 4, N), index=y.columns).map(lambda v: f"s{v}")
    # exposures + intercept, weighted
    out = og.neutralise(y, {"e1": e1, "e2": e2}, weights=wts)
    for t in (0, 5, 11):
        X = sm.add_constant(np.column_stack([e1.iloc[t], e2.iloc[t]]))
        res = sm.WLS(y.iloc[t].to_numpy(), X, weights=wts.iloc[t].to_numpy()).fit().resid
        assert np.allclose(out.iloc[t].to_numpy(), res, atol=1e-10)
        w = wts.iloc[t].to_numpy()
        for e in (e1, e2):
            assert abs(np.sum(w * out.iloc[t].to_numpy() * e.iloc[t].to_numpy())) < 1e-9          # weighted orthogonality
        assert abs(np.sum(w * out.iloc[t].to_numpy())) < 1e-9
    # group dummies (sector) + one exposure; dummies span the intercept
    outg = og.neutralise(y, {"e1": e1}, groups=sector)
    D = pd.get_dummies(sector).to_numpy(dtype=float)
    for t in (2, 9):
        X = np.column_stack([e1.iloc[t].to_numpy(), D])
        res = sm.OLS(y.iloc[t].to_numpy(), X).fit().resid
        assert np.allclose(outg.iloc[t].to_numpy(), res, atol=1e-10)
        for s in sector.unique():
            assert abs(outg.iloc[t][sector == s].sum()) < 1e-9                                  # zero within every sector


def test_neutralising_a_combination_of_the_controls_leaves_nothing_missing_not_rounding_noise():
    rng = np.random.default_rng(6)
    y, e1, e2 = _panel(rng, 15, 30, 3)
    combo = 2.0 * e1 - 0.5 * e2 + 7.0
    out = og.neutralise(combo, {"e1": e1, "e2": e2})
    assert out.isna().all().all()
    part = og.neutralise(combo + 0.2 * y, {"e1": e1, "e2": e2})
    t = 3
    assert np.corrcoef(part.iloc[t].dropna(), y.iloc[t])[0, 1] > 0.9           # what is left is the unexplained piece
    short = og.neutralise(y, {"e1": e1.iloc[:5]})                              # exposures that do not cover a date leave that date missing, never silently filled
    assert short.iloc[5:].isna().all().all() and short.iloc[:5].notna().all().all()


def test_neutralising_removes_a_contaminating_exposure_from_the_ic_and_restores_the_true_ic():
    rng = np.random.default_rng(7)
    T, N = 600, 60
    s0, e, beta0 = _panel(rng, T, N, 3)
    b = pd.DataFrame(np.tile(rng.standard_normal(N), (T, 1)), index=s0.index, columns=s0.columns)
    shock = pd.Series(2.0 * rng.standard_normal(T), index=s0.index)
    ret_next = 0.1 * s0 + e + b.mul(shock.shift(-1).fillna(0), axis=0)             # a common shock loads on beta and moves returns
    dirty = s0 + 1.5 * b
    ic_dirty = cross_sectional_ic(dirty, ret_next, "pearson", 8).dropna()
    clean = og.neutralise(dirty, {"beta": b})
    ic_clean = cross_sectional_ic(clean, ret_next, "pearson", 8).dropna()
    ic_true = cross_sectional_ic(s0, ret_next, "pearson", 8).dropna()
    # the contaminated signal's IC swings with the common shock (it is partly the exposure, which the shock moves); the neutralised signal is orthogonal to the exposure on every date, so its IC does not
    assert ic_dirty.std() > 1.5 * ic_clean.std()
    se_mean = ic_clean.std() / np.sqrt(len(ic_clean))
    assert ic_clean.mean() > ic_dirty.mean() + 0.0                              # the dirty signal's IC is diluted by the exposure it carries
    assert ic_clean.mean() == pytest.approx(0.1 / np.sqrt(1.01 + 0.0), rel=0.2) or abs(ic_clean.mean() - ic_true.mean()) < 6 * se_mean


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.09 marginal contribution
def _max_sr2(X):
    mu = X.mean(0)
    S = np.cov(X, rowvar=False, ddof=1)
    return float(mu @ np.linalg.solve(np.atleast_2d(S), mu))


def test_marginal_sharpe_identity_holds_to_machine_precision_for_many_shapes_and_the_t_equals_statsmodels():
    import statsmodels.api as sm

    rng = np.random.default_rng(8)
    for T, K in ((60, 1), (120, 3), (400, 5), (30, 4)):
        X = rng.standard_normal((T, K)) * 0.01 + 0.0005
        y = 0.4 * X[:, 0] + rng.standard_normal(T) * 0.01 + 0.0003
        ex = pd.DataFrame(X, columns=[f"e{i}" for i in range(K)])
        r = og.marginal_sharpe(ex, pd.Series(y))
        want = _max_sr2(np.column_stack([X, y])) - _max_sr2(X)
        assert r["gain_sr2"] == pytest.approx(want, rel=1e-9, abs=1e-12), (T, K)
        res = sm.OLS(y, sm.add_constant(X)).fit()
        assert r["alpha_per_period"] == pytest.approx(float(res.params[0]), rel=1e-9)
        assert r["t"] == pytest.approx(float(res.tvalues[0]), rel=1e-9)
        assert r["p"] == pytest.approx(float(res.pvalues[0]), rel=1e-7)
        assert r["sr2_with_new"] - r["sr2_existing"] == pytest.approx(r["gain_sr2"], rel=1e-9, abs=1e-12)
        # mean = alpha + beta' mean(X): the share explained by the existing streams plus alpha / mean = 1
        assert r["alpha_per_period"] / y.mean() + r["mean_explained_by_existing"] == pytest.approx(1.0, abs=1e-9)
    res_h = og.marginal_sharpe(ex, pd.Series(y), hac_lags=4)
    ols = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": False})
    assert res_h["t"] == pytest.approx(float(ols.tvalues[0]), rel=1e-9)


def test_leave_one_out_marginal_equals_alpha_over_sigma_eps_squared_of_each_book_on_all_the_others():
    rng = np.random.default_rng(9)
    T, K = 500, 4
    X = rng.standard_normal((T, K)) * 0.01 + np.array([0.0004, 0.0002, 0.0, 0.0006])
    X[:, 1] += 0.5 * X[:, 0]
    R = pd.DataFrame(X, columns=list("abcd"))
    loo = og.leave_one_out(R)
    for i, c in enumerate(R.columns):
        others = R.drop(columns=c)
        m = og.marginal_sharpe(others, R[c])
        assert loo.loc[c, "marginal_sr2"] == pytest.approx(m["gain_sr2"], rel=1e-9)
        assert loo.loc[c, "standalone_sr2"] == pytest.approx(R[c].mean() ** 2 / R[c].var(ddof=1), rel=1e-12)
    assert loo.attrs["sr2_all"] == pytest.approx(_max_sr2(X), rel=1e-12)


def test_a_stream_that_is_pure_beta_to_existing_streams_adds_nothing_and_a_pure_alpha_adds_its_own_squared_sharpe():
    rng = np.random.default_rng(10)
    T = 4000
    x = rng.standard_normal(T) * 0.01 + 0.0004
    eps = rng.standard_normal(T) * 0.01
    ex = pd.DataFrame({"x": x})
    beta_only = pd.Series(1.5 * x + 1e-5 * eps)                              # alpha ~ 0 (an EXACT multiple makes the covariance singular, see below)
    r = og.marginal_sharpe(ex, beta_only)
    assert r["gain_sr2"] < 6.0 / T and abs(r["t"]) < 3          # alpha = 0: the gain is the sampling noise t^2 / T, not a Sharpe
    assert r["mean_explained_by_existing"] == pytest.approx(1.0, abs=1e-3)
    alpha_only = pd.Series(0.0005 + eps)                                      # independent of x
    r2 = og.marginal_sharpe(ex, alpha_only)
    assert r2["gain_sr2"] == pytest.approx(alpha_only.mean() ** 2 / alpha_only.var(ddof=1), rel=0.02)    # nearly orthogonal: the gain is its own squared Sharpe
    with pytest.raises(ValueError):
        og.marginal_sharpe(ex.iloc[:5], alpha_only.iloc[:5])


def test_marginal_alpha_false_positive_rate_is_nominal_when_alpha_is_exactly_zero():
    rng = np.random.default_rng(11)
    fp, reps = 0, 400
    for _ in range(reps):
        X = rng.standard_normal((250, 2)) * 0.01 + 0.0005
        y = 0.5 * X[:, 0] + rng.standard_normal(250) * 0.01                    # the true intercept against the existing streams is exactly zero
        fp += abs(og.marginal_sharpe(pd.DataFrame(X, columns=["a", "b"]), pd.Series(y))["t"]) > 1.96
    lo = stats.binomtest(fp, reps, 0.05).proportion_ci(0.99)
    assert lo.low <= 0.05 <= lo.high, fp


def test_incremental_ic_equals_an_independent_per_date_regression_and_collapses_for_a_noisy_copy():
    rng = np.random.default_rng(12)
    T, N = 200, 50
    s1, s2, e = _panel(rng, T, N, 3)
    fwd = 0.15 * s1 + e
    new = s1 + 0.15 * s2                                                      # almost a copy of s1
    r = og.incremental_ic(new, {"s1": s1}, fwd, 8, 1)
    ics = []
    for t in range(T):
        A = np.column_stack([np.ones(N), s1.iloc[t]])
        res = new.iloc[t].to_numpy() - A @ np.linalg.lstsq(A, new.iloc[t].to_numpy(), rcond=None)[0]
        ics.append(stats.spearmanr(res, fwd.iloc[t])[0])
    assert r["ic_after"]["mean"] == pytest.approx(np.mean(ics), abs=1e-10)
    full = np.mean([stats.spearmanr(new.iloc[t], fwd.iloc[t])[0] for t in range(T)])
    assert r["ic_before"]["mean"] == pytest.approx(full, abs=1e-10)
    assert r["share_kept"] == pytest.approx(r["ic_after"]["mean"] / r["ic_before"]["mean"], rel=1e-12)
    assert r["share_kept"] < 0.25 and r["mean_r2_on_existing"] > 0.9


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.10 redundancy
def test_redundancy_report_matches_independent_mean_correlation_vif_and_finds_the_planted_duplicate():
    rng = np.random.default_rng(13)
    T, N = 200, 60
    a, c, d = _panel(rng, T, N, 3)
    b = a + 0.3 * _panel(rng, T, N)[0]
    sig = {"a": a, "b": b, "c": c, "d": d}
    r = og.redundancy_report(sig, threshold=0.7)
    # independent: mean over every 5th date of the Spearman correlation matrix
    mats = [np.array(stats.spearmanr(np.column_stack([sig[k].iloc[t] for k in sig]))[0]) for t in range(0, T, 5)]
    C = np.mean(mats, axis=0)
    assert np.allclose(r["corr"].to_numpy(), C, atol=1e-10)
    assert np.allclose(r["vif"].to_numpy(), np.diag(np.linalg.inv(C)), atol=1e-8)
    assert r["effective_number"] == pytest.approx(16 / C.sum(), rel=1e-10)
    assert r["redundant"] == ["b"] or r["redundant"] == ["a"]
    assert sorted(map(sorted, r["clusters"])) == [["a", "b"], ["c"], ["d"]]
    assert 2.5 < r["effective_number"] < 2.9 and r["participation_ratio"] < 3.2          # 16 / (4 + 2 * 0.96) = 2.7


@pytest.mark.xfail(strict=True, reason="DEFECT (minor): redundancy_report.effective_number = K^2 / sum(C) uses SIGNED correlations, so a signal that is the exact negative of another (the same information, opposite sign: the cluster step flags it redundant) "
                                       "makes the 'effective number of distinct signals' exceed K (here about 9 for 3 signals)")
def test_effective_number_of_signals_never_exceeds_the_number_of_signals_when_one_is_the_negative_of_another():
    rng = np.random.default_rng(14)
    a, c = _panel(rng, 150, 40, 2)
    b = -a + 0.01 * _panel(rng, 150, 40)[0]
    r = og.redundancy_report({"a": a, "b": b, "c": c})
    assert r["redundant"] == ["b"]
    assert r["effective_number"] <= 3.0 + 1e-9


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.11 interactions
def _rank_z(v):
    r = stats.rankdata(v)
    return stats.norm.ppf(np.clip((r - 0.5) / len(v), 1e-6, 1 - 1e-6))


def _interaction_world(rng, T, N, k_ab=0.0, k_a=0.1, k_b=0.1):
    a, b, e = _panel(rng, T, N, 3)
    fwd = k_a * a + k_b * b + k_ab * a * b + e
    return a, b, fwd


def test_fama_macbeth_product_coefficient_equals_an_independent_loop_and_both_tests_find_a_planted_interaction():
    rng = np.random.default_rng(15)
    a, b, f = _interaction_world(rng, 400, 60, 0.35)
    r = it.interaction_study(a, b, f, 3, 20, 1)
    coefs = []
    for t in range(400):
        x1, x2, y = _rank_z(a.iloc[t].to_numpy()), _rank_z(b.iloc[t].to_numpy()), _rank_z(f.iloc[t].to_numpy())
        coefs.append(np.linalg.lstsq(np.column_stack([np.ones(60), x1, x2, x1 * x2]), y, rcond=None)[0])
    C = np.array(coefs)
    assert r["fama_macbeth"]["a_x_b"]["mean"] == pytest.approx(C[:, 3].mean(), abs=1e-12)
    assert r["fama_macbeth"]["a"]["mean"] == pytest.approx(C[:, 1].mean(), abs=1e-12)
    assert r["fama_macbeth"]["a_x_b"]["t"] > 6
    assert r["double_sort"]["contrast"]["mean"] > 0 and r["double_sort"]["contrast"]["t"] > 3
    assert r["agree"]
    # independent dependent double sort: bins of b, then bins of a inside the extreme bins of b
    spread = []
    for side in ("hi", "lo"):
        s = []
        for t in range(400):
            x1, x2, y = _rank_z(a.iloc[t].to_numpy()), _rank_z(b.iloc[t].to_numpy()), _rank_z(f.iloc[t].to_numpy())
            edges = np.quantile(x2, [1 / 3, 2 / 3])
            bb = (x2[:, None] >= edges[None, :]).sum(axis=1)
            m = bb == (2 if side == "hi" else 0)
            ea = np.quantile(x1[m], [1 / 3, 2 / 3])
            ba = (x1[m][:, None] >= ea[None, :]).sum(axis=1)
            s.append(y[m][ba == 2].mean() - y[m][ba == 0].mean())
        spread.append(np.mean(s))
    assert r["double_sort"]["spread_a_when_b_high"]["mean"] == pytest.approx(spread[0], abs=1e-12)
    assert r["double_sort"]["spread_a_when_b_low"]["mean"] == pytest.approx(spread[1], abs=1e-12)


def test_additive_world_gives_no_interaction_at_about_the_nominal_rate_and_invariance_to_monotone_transforms():
    rng = np.random.default_rng(16)
    fp, reps = 0, 80
    for _ in range(reps):
        a, b, f = _interaction_world(rng, 120, 40, 0.0, 0.2, 0.2)
        fp += abs(it.interaction_study(a, b, f, 3, 20, 1)["fama_macbeth"]["a_x_b"]["t"]) > 1.96
    assert stats.binomtest(fp, reps, 0.05).proportion_ci(0.99).low <= 0.05 <= stats.binomtest(fp, reps, 0.05).proportion_ci(0.99).high, fp
    a, b, f = _interaction_world(np.random.default_rng(17), 100, 40, 0.3)
    r1 = it.interaction_study(a, b, f, 3, 20, 1)
    r2 = it.interaction_study(np.exp(a), b ** 3 + 5 * b, f * 7 - 1, 3, 20, 1)         # monotone transforms leave ranks, hence everything, unchanged
    assert r1["fama_macbeth"]["a_x_b"]["mean"] == pytest.approx(r2["fama_macbeth"]["a_x_b"]["mean"], abs=1e-12)


def test_double_sort_with_few_assets_runs_with_two_bins_agrees_in_sign_and_says_when_it_cannot():
    rng = np.random.default_rng(18)
    a, b, f = _interaction_world(rng, 700, 12, 0.6)
    r = it.interaction_study(a, b, f, 2, 7, 1)
    assert r["fama_macbeth"]["a_x_b"]["mean"] > 0 and r["double_sort"]["contrast"]["mean"] > 0
    with pytest.raises(ValueError, match="too thin|at least"):
        it.interaction_study(*_interaction_world(rng, 100, 6, 0.6), 3, 5, 1)
    with pytest.raises(ValueError):
        it.interaction_study(a, b, f, 1, 7, 1)


def test_double_sort_and_product_term_are_calibrated_on_a_nine_asset_universe_with_two_bins():
    """The platform's bundled universe has 9-15 assets: the API drops to 2 bins; under an additive null both tests must keep a sane size (measured here: FM 3%, double sort 6% at 9 assets, 150 worlds), and both must have power."""
    rng = np.random.default_rng(40)
    fp_fm = fp_ds = pw_fm = 0
    reps = 100
    for _ in range(reps):
        a, b, f = _interaction_world(rng, 250, 9, 0.0, 0.2, 0.2)
        r = it.interaction_study(a, b, f, 2, 7, 1)
        fp_fm += abs(r["fama_macbeth"]["a_x_b"]["t"]) > 1.96
        fp_ds += abs(r["double_sort"]["contrast"]["t"]) > 1.96
        a, b, f = _interaction_world(rng, 250, 9, 0.5, 0.2, 0.2)
        pw_fm += it.interaction_study(a, b, f, 2, 7, 1)["fama_macbeth"]["a_x_b"]["t"] > 1.96
    assert fp_fm / reps <= 0.12 and fp_ds / reps <= 0.14, (fp_fm, fp_ds)
    assert pw_fm / reps > 0.9


def test_friedman_h2_closed_forms_and_matches_an_independent_brute_force_implementation():
    rng = np.random.default_rng(19)
    X = rng.standard_normal((300, 3))
    additive = lambda Z: Z[:, 0] + 2 * Z[:, 1] + Z[:, 2] ** 2                  # noqa: E731
    product = lambda Z: Z[:, 0] * Z[:, 1]                                      # noqa: E731
    mixed = lambda Z: Z[:, 0] + Z[:, 1] + Z[:, 0] * Z[:, 1]                    # noqa: E731
    assert it.friedman_h2(additive, X, 0, 1, 300)["h2"] < 1e-9
    assert it.friedman_h2(product, X, 0, 1, 300)["h2"] == pytest.approx(1.0, abs=0.02)         # exactly 1 only for a zero-mean sample; the sample means of 300 rows are not zero
    assert it.friedman_h2(mixed, X, 0, 1, 300)["h2"] == pytest.approx(1 / 3, abs=0.06)       # E over x: Var(x1 x2) / Var(f) = 1/3 for independent standard normals; sampling error of 300 rows
    # a pair that is not involved in the interaction has H^2 = 0 even if other features interact
    assert it.friedman_h2(product, X, 0, 2, 300)["h2"] < 1e-9
    # brute force with every row used (n_sub = len(X)): H^2 = sum (PDjk - PDj - PDk)^2 / sum PDjk^2
    Xs = X[:60]
    f = lambda Z: np.sin(Z[:, 0] * Z[:, 1]) + Z[:, 0]                           # noqa: E731

    def pd_(cols):
        out = np.array([np.mean(f(np.where(np.isin(np.arange(3), cols)[None, :], Xs[i][None, :], Xs))) for i in range(60)])
        return out - out.mean()
    pjk, pj, pk = pd_([0, 1]), pd_([0]), pd_([1])
    want = ((pjk - pj - pk) ** 2).sum() / (pjk ** 2).sum()
    assert it.friedman_h2(f, Xs, 0, 1, 60)["h2"] == pytest.approx(want, rel=1e-9)
    with pytest.raises(ValueError):
        it.friedman_h2(f, Xs, 1, 1)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.12 factor timing
def _timing_series(rng, n, b, phi=0.7):
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal()
    r = np.zeros(n)
    r[1:] = 0.01 * (b * x[:-1] + rng.standard_normal(n - 1))
    idx = pd.bdate_range("2010-01-04", periods=n)
    return pd.Series(r, index=idx), pd.Series(x, index=idx, name="x")


def test_timing_oos_r2_is_the_campbell_thompson_ratio_cost_accounting_is_exact_and_planted_predictability_is_found():
    f, x = _timing_series(np.random.default_rng(20), 3000, 0.2)
    r = it.factor_timing(f, x, 250, 21, None, 3.0)
    F = r["forecasts"]
    ev = F["model"].notna() & F["benchmark"].notna()
    y, fm, fb = F.loc[ev, "realised"], F.loc[ev, "model"], F.loc[ev, "benchmark"]
    assert r["oos_r2"] == pytest.approx(1 - ((y - fm) ** 2).sum() / ((y - fb) ** 2).sum(), abs=1e-12)
    assert r["n_oos"] == int(ev.sum())
    # the benchmark at t+1 is the expanding mean of returns up to t
    t = F.index[1500]
    assert F.loc[t, "benchmark"] == pytest.approx(f.iloc[:1500].mean(), abs=1e-14)
    # net = position * return - |position change| * cost, recomputed from the returned position
    pos = r["position"]
    net = pos * f - pos.diff().abs().fillna(0.0) * 3.0e-4
    assert np.allclose(r["net_returns"].to_numpy(), net.to_numpy(), atol=1e-14)
    assert (pos.abs() <= 2.0 + 1e-12).all()
    # population R^2 of the planted predictor is b^2/(1+b^2) = 0.0385: the OOS R^2 is positive, below it, and Clark-West rejects
    assert 0.0 < r["oos_r2"] < 0.0385 + 0.005 and r["clark_west"]["p_value"] < 0.01


def test_timing_with_no_predictability_has_negative_mean_oos_r2_and_clark_west_is_not_liberal():
    rej, r2s, reps = 0, [], 70
    for k in range(reps):
        f, x = _timing_series(np.random.default_rng(300 + k), 900, 0.0)
        o = it.factor_timing(f, x)
        r2s.append(o["oos_r2"])
        rej += o["clark_west"]["p_value"] < 0.05
    assert np.mean(r2s) < 0.0
    assert rej / reps < 0.12, rej                                              # nominal 5%; Clark-West is known to be mildly conservative or close to nominal


def test_factor_timing_forecasts_and_positions_never_use_the_future_rewrite_the_future():
    f, x = _timing_series(np.random.default_rng(21), 1200, 0.2)
    cut = 800
    f2, x2 = f.copy(), x.copy()
    rng = np.random.default_rng(22)
    f2.iloc[cut + 1:] = rng.standard_normal(len(f) - cut - 1) * 0.1
    x2.iloc[cut + 1:] = rng.standard_normal(len(f) - cut - 1) * 5
    a = it.factor_timing(f, x)
    b = it.factor_timing(f2, x2)
    pd.testing.assert_frame_equal(a["forecasts"].iloc[: cut + 1], b["forecasts"].iloc[: cut + 1], check_exact=True)
    pd.testing.assert_series_equal(a["position"].iloc[: cut + 1], b["position"].iloc[: cut + 1], check_exact=True)
    pd.testing.assert_series_equal(a["net_returns"].iloc[: cut + 1], b["net_returns"].iloc[: cut + 1], check_exact=True)


def test_sign_restriction_zeroes_a_wrong_signed_slope_and_short_samples_are_refused():
    f, x = _timing_series(np.random.default_rng(23), 1500, -0.3)              # the truth has a NEGATIVE slope
    free = it.factor_timing(f, x, expected_sign=None)
    restricted = it.factor_timing(f, x, expected_sign={"x": 1})
    assert free["oos_r2"] > 0
    assert abs(restricted["coefficients_last"]["x"]) == 0.0
    with pytest.raises(ValueError):
        it.factor_timing(f.iloc[:200], x.iloc[:200])


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.13 comomentum
def _crowded(rng, T, N, g_idx, lam, offset=0):
    R = 0.01 * rng.standard_normal((T, N))
    R[:, g_idx] += 0.01 * lam * rng.standard_normal(T)[:, None]
    idx = pd.bdate_range("2014-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    sig = np.zeros(N)
    return pd.DataFrame(R, index=idx, columns=cols), idx, cols


def test_comomentum_recovers_the_planted_pairwise_correlation_and_puts_it_in_the_right_group():
    rng = np.random.default_rng(24)
    T, N, g = 600, 60, 18
    for lam, expected in ((1.0, 0.5), (2.0, 0.8), (0.0, 0.0)):
        R, idx, cols = _crowded(rng, T, N, np.arange(g), lam)
        s = np.r_[np.linspace(1, 2, g), np.linspace(-0.5, 0.5, N - g)]          # the crowded 18 assets are exactly the winners
        sig = pd.DataFrame(np.tile(s, (T, 1)), index=idx, columns=cols)
        out = cr.comomentum(R, sig, 250, 0.3, 25)
        # pairwise correlation of two assets with loading lam on a common unit factor: lam^2 / (1 + lam^2)
        assert out["winner"].mean() == pytest.approx(expected, abs=0.04), lam
        assert abs(out["loser"].mean()) < 0.06
        assert abs(out["all"].mean()) < 0.1
    # the same factor on assets in the MIDDLE of the signal does not show up in either extreme group
    R, idx, cols = _crowded(rng, T, N, np.arange(40, 58), 2.0)               # indices 36-59 are the middle of this signal: neither winners (0-17) nor losers (18-35)
    s = np.r_[np.linspace(1, 2, g), np.linspace(-0.5, 0.5, N - g)]
    out = cr.comomentum(R, pd.DataFrame(np.tile(s, (T, 1)), index=idx, columns=cols), 250, 0.3, 25)
    assert abs(out["winner"].mean()) < 0.1 and abs(out["loser"].mean()) < 0.1
    # reversing the signal moves the crowding to the losers
    R3, idx, cols = _crowded(rng, T, N, np.arange(g), 2.0)
    out_rev = cr.comomentum(R3, pd.DataFrame(np.tile(-np.r_[np.linspace(1, 2, g), np.linspace(-0.5, 0.5, N - g)], (T, 1)), index=idx, columns=cols), 250, 0.3, 25)
    assert out_rev["loser"].mean() > 0.6 and abs(out_rev["winner"].mean()) < 0.1


def test_comomentum_is_point_in_time_and_validates_its_inputs():
    rng = np.random.default_rng(25)
    T, N, g = 500, 40, 12
    R, idx, cols = _crowded(rng, T, N, np.arange(g), 1.5)
    s = pd.DataFrame(np.tile(np.r_[np.linspace(1, 2, g), np.linspace(-0.5, 0.5, N - g)], (T, 1)), index=idx, columns=cols)
    a = cr.comomentum(R, s, 126, 0.3, 10)
    R2 = R.copy()
    R2.iloc[301:] = rng.standard_normal(R2.iloc[301:].shape)
    s2 = s.copy()
    s2.iloc[301:] = rng.standard_normal(s2.iloc[301:].shape)
    b = cr.comomentum(R2, s2, 126, 0.3, 10)
    pd.testing.assert_frame_equal(a.loc[: idx[300]], b.loc[: idx[300]], check_exact=True)
    with pytest.raises(ValueError):
        cr.comomentum(R, s, 126, 0.7, 10)
    with pytest.raises(ValueError):
        cr.comomentum(R.iloc[:100], s.iloc[:100], 126, 0.3, 10)


# ------------------------------------------------------------------------------------------------------------------------------ S13.0.14/15 independent bets
def test_alpha_bets_effective_number_equals_k_squared_over_sum_corr_and_is_k_for_independent_and_one_for_copies():
    rng = np.random.default_rng(26)
    T, K = 5000, 4
    base = rng.standard_normal((T, K))
    idx = pd.bdate_range("2000-01-03", periods=T)
    ind = pd.DataFrame(base * 0.01 + 0.0003, index=idx, columns=list("abcd"))
    r = cr.alpha_bets(ind)
    assert r["n_effective"] == pytest.approx(K ** 2 / r["corr"].to_numpy().sum(), rel=1e-12)
    assert r["n_effective"] == pytest.approx(K, rel=0.02)
    rho = 0.5
    eq = np.sqrt(rho) * rng.standard_normal((T, 1)) + np.sqrt(1 - rho) * base
    r2 = cr.alpha_bets(pd.DataFrame(eq * 0.01 + 0.0003, index=idx, columns=list("abcd")))
    assert r2["n_effective"] == pytest.approx(K ** 2 / (K + K * (K - 1) * rho), rel=0.03)      # 16/8 = 2
    ev = np.linalg.eigvalsh(r2["corr"].to_numpy())
    assert r2["participation_ratio"] == pytest.approx(ev.sum() ** 2 / (ev ** 2).sum(), rel=1e-12)
    copies = pd.DataFrame(np.tile(base[:, :1], (1, 3)) * 0.01 * np.array([1.0, 2.0, 3.0]) + 0.0003, index=idx, columns=list("abc"))
    r3 = cr.alpha_bets(copies)
    assert r3["n_effective"] == pytest.approx(1.0, abs=1e-9)
    # for equal-IR, equal-risk streams the IR of the equal-risk combination implies exactly n_effective bets: ir_eq / mean_ir = K / sqrt(sum C)
    eq_ir = pd.DataFrame(eq * 0.01 + 0.0003, index=idx, columns=list("abcd"))
    sd = eq_ir.std(ddof=1)
    adj = (eq_ir - eq_ir.mean()) / sd * 0.01 + 0.0003                          # identical mean and sd for every stream: equal IR and equal risk
    r4 = cr.alpha_bets(adj)
    assert r4["n_implied_by_ir"] == pytest.approx(r4["n_effective"], rel=1e-6)
    with pytest.raises(ValueError):
        cr.alpha_bets(ind.iloc[:20])


def test_meucci_effective_number_of_bets_matches_the_pca_entropy_definition_and_limits():
    rng = np.random.default_rng(27)
    A = rng.standard_normal((6, 6))
    S = A @ A.T + 0.5 * np.eye(6)
    w = np.abs(rng.standard_normal(6))
    lam, E = np.linalg.eigh(S)
    p = (E.T @ w) ** 2 * lam
    p = p / p.sum()
    assert effective_number_of_bets(w, S) == pytest.approx(float(np.exp(-(p * np.log(p)).sum())), rel=1e-12)
    D = np.diag([1.0, 4.0, 9.0])
    assert effective_number_of_bets(np.array([1.0, 0.5, 1 / 3]), D) == pytest.approx(3.0, rel=1e-9)     # equal risk contributions of uncorrelated assets: K bets
    assert effective_number_of_bets(np.array([1.0, 0.0, 0.0]), D) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.xfail(strict=True, reason="DEFECT (S13.0.09/.10): marginal_sharpe of a book that is an exact multiple of an existing book divides rounding noise by rounding noise (alpha 5e-19 / sigma_eps 4e-19) and reports gain_sr2 = 1.46 "
                                       "and t = 76 (a hugely significant marginal alpha for a pure duplicate), while sr2_with_new - sr2_existing is ~6e-6; other multiples raise a bare LinAlgError. There is no relative-singularity guard.")
def test_an_exact_duplicate_book_adds_nothing_it_must_not_be_reported_as_a_highly_significant_marginal_alpha():
    rng = np.random.default_rng(10)
    x = rng.standard_normal(4000) * 0.01 + 0.0004
    try:
        r = og.marginal_sharpe(pd.DataFrame({"x": x}), pd.Series(1.5 * x))
    except (ValueError, np.linalg.LinAlgError):
        return                                                                   # failing loudly is acceptable
    assert not (r["gain_sr2"] > 1e-3 and abs(r["t"]) > 5)
