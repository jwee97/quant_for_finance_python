"""Rolling factor residualisation (section 7, S07.0.01 / S07.0.02 / S07.0.22): analytical benchmarks, point-in-time proofs, limiting cases of the shrinkage, orthogonality, agreement with the existing PCA code."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.network import factors as fm
from src.network import pit
from src.signals.pca_strategy import rolling_residuals as existing_pca_residuals


def _panel(n=400, N=12, K=2, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    F = pd.DataFrame(rng.normal(0, 0.01, (n, K)), index=idx, columns=[f"f{k}" for k in range(K)])
    B = rng.normal(1.0, 0.5, (N, K))
    a = rng.normal(0, 1e-4, N)
    e = rng.normal(0, 0.01 * noise, (n, N))
    R = pd.DataFrame(a + F.to_numpy() @ B.T + e, index=idx, columns=[f"A{i}" for i in range(N)])
    return R, F, B, a, e


def test_noiseless_factor_model_has_zero_residuals_and_recovers_betas():
    R, F, B, a, _ = _panel(noise=0.0)
    out = fm.rolling_ts_residuals(R, F, window=100, step=21)
    assert np.nanmax(np.abs(out.residuals.iloc[100:].to_numpy())) < 1e-12
    assert out.residuals.iloc[:100].isna().all().all()
    np.testing.assert_allclose(out.betas_at(150).to_numpy(), B, atol=1e-10)


def test_ols_block_equals_numpy_lstsq_and_uses_only_rows_before_the_block():
    R, F, *_ = _panel(seed=3)
    out = fm.rolling_ts_residuals(R, F, window=120, step=30)
    s = 150
    X = np.column_stack([np.ones(120), F.iloc[s - 120:s].to_numpy()])
    coef = np.linalg.lstsq(X, R.iloc[s - 120:s].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(out.coefficients[1], coef, atol=1e-12)
    expected = R.iloc[s + 5].to_numpy() - np.r_[1.0, F.iloc[s + 5].to_numpy()] @ coef
    np.testing.assert_allclose(out.residuals.iloc[s + 5].to_numpy(), expected, atol=1e-12)
    assert out.fit_positions[1] == s


@pytest.mark.parametrize("estimator,kw", [("ols", {}), ("ridge", {"ridge": 0.3}), ("shrink", {"shrink": 0.5}), ("vasicek", {})])
def test_time_series_residuals_are_point_in_time(estimator, kw):
    R, F, *_ = _panel(n=300, seed=1)
    data = {"R": R, "F": F}
    cut = R.index[220]
    out = pit.rewrite_future_check(lambda d: fm.rolling_ts_residuals(d["R"], d["F"], window=100, step=7, estimator=estimator, **kw).residuals, data, cut)
    assert out["passed"], out
    assert out["n_compared"] > 1000 and out["rewrite_effective"]


def test_the_audit_catches_a_lookahead():
    R, F, *_ = _panel(n=300)
    cut = R.index[200]
    bad = lambda d: d - d.mean()                                          # a full-sample demeaning uses the future
    res = pit.rewrite_future_check(bad, R, cut)
    assert not res["passed"] and "look-ahead" in res["reason"]
    vacuous = pit.rewrite_future_check(lambda d: d.iloc[:0], R, cut)
    assert not vacuous["passed"]


def test_shrinkage_limits():
    R, F, *_ = _panel(seed=4)
    ols = fm.rolling_ts_residuals(R, F, window=100, step=50)
    s0 = fm.rolling_ts_residuals(R, F, window=100, step=50, estimator="shrink", shrink=0.0)
    s1 = fm.rolling_ts_residuals(R, F, window=100, step=50, estimator="shrink", shrink=1.0)
    r0 = fm.rolling_ts_residuals(R, F, window=100, step=50, estimator="ridge", ridge=0.0)
    np.testing.assert_allclose(s0.residuals.to_numpy(), ols.residuals.to_numpy(), atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(r0.residuals.to_numpy(), ols.residuals.to_numpy(), atol=1e-12, equal_nan=True)
    slopes = s1.coefficients[:, 1:, :]
    assert np.allclose(slopes, slopes[:, :, :1], atol=1e-12)                # all assets share the cross-sectional mean slope
    # the intercept keeps the window residual at mean zero
    s = s1.fit_positions[0]
    win = R.iloc[s - 100:s].to_numpy() - np.column_stack([np.ones(100), F.iloc[s - 100:s].to_numpy()]) @ s1.coefficients[0]
    assert np.abs(win.mean(axis=0)).max() < 1e-12
    big = fm.rolling_ts_residuals(R, F, window=100, step=50, estimator="ridge", ridge=1e6)
    assert np.abs(big.coefficients[:, 1:, :]).max() < 1e-3                  # a huge ridge removes the slopes


def test_shrinkage_reduces_beta_error_when_betas_are_noisy():
    """Planted truth: true betas are nearly identical across assets, windows are short, so the cross-sectional-mean target helps. Mean squared beta error is compared over seeds with a paired t interval."""
    diffs = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n, N = 160, 30
        idx = pd.bdate_range("2019-01-01", periods=n)
        F = pd.DataFrame(rng.normal(0, 0.01, (n, 1)), index=idx, columns=["m"])
        B = 1.0 + rng.normal(0, 0.05, (N, 1))
        R = pd.DataFrame(F.to_numpy() @ B.T + rng.normal(0, 0.02, (n, N)), index=idx, columns=[f"A{i}" for i in range(N)])
        err = {}
        for est in ("ols", "vasicek"):
            o = fm.rolling_ts_residuals(R, F, window=60, step=100, estimator=est)
            err[est] = float(np.mean((o.coefficients[0, 1, :] - B[:, 0]) ** 2))
        diffs.append(err["ols"] - err["vasicek"])
    d = np.array(diffs)
    lo = d.mean() - 2.2 * d.std(ddof=1) / np.sqrt(len(d))
    assert lo > 0, (d.mean(), lo)


def test_missing_values_leave_nan_not_zero_and_other_assets_unaffected():
    R, F, *_ = _panel(seed=2)
    R2 = R.copy()
    R2.iloc[150:155, 3] = np.nan
    a = fm.rolling_ts_residuals(R, F, window=100, step=21).residuals
    b = fm.rolling_ts_residuals(R2, F, window=100, step=21).residuals
    assert b.iloc[150:155, 3].isna().all()
    other = [c for c in R.columns if c != "A3"]
    # the other assets use their own complete windows; slopes of A3 only change shrink-free OLS for A3
    np.testing.assert_allclose(a[other].to_numpy(), b[other].to_numpy(), atol=1e-12, equal_nan=True)


def test_invalid_inputs():
    R, F, *_ = _panel()
    with pytest.raises(fm.FactorModelError):
        fm.rolling_ts_residuals(R, F, estimator="lasso")
    with pytest.raises(fm.FactorModelError):
        fm.rolling_ts_residuals(R.iloc[:50], F.iloc[:50], window=100)
    with pytest.raises(fm.FactorModelError):
        fm.rolling_ts_residuals(R, F, shrink=1.5)
    with pytest.raises(fm.FactorModelError):
        fm.cross_sectional_residuals(R, [1, 2])


def test_cross_sectional_residuals_are_orthogonal_to_exposures_and_recover_factor_returns():
    rng = np.random.default_rng(5)
    n, N, K = 120, 40, 3
    idx = pd.bdate_range("2020-01-01", periods=n)
    X = pd.DataFrame(rng.normal(size=(N, K)), index=[f"A{i}" for i in range(N)], columns=list("xyz"))
    g = rng.normal(0, 0.01, (n, K))
    R = pd.DataFrame(g @ X.to_numpy().T, index=idx, columns=X.index)
    exact = fm.cross_sectional_residuals(R, X)
    assert np.abs(exact.residuals.to_numpy()).max() < 1e-12
    np.testing.assert_allclose(exact.factor_returns.to_numpy(), g, atol=1e-12)
    noisy = R + rng.normal(0, 0.01, R.shape)
    w = pd.DataFrame(rng.uniform(0.5, 2, R.shape), index=idx, columns=X.index)
    out = fm.cross_sectional_residuals(noisy, X, weights=w, intercept=True)
    for t in (0, 50, 119):
        e = out.residuals.iloc[t].to_numpy()
        Xi = np.column_stack([np.ones(N), X.to_numpy()])
        np.testing.assert_allclose(Xi.T @ (w.iloc[t].to_numpy() * e), 0.0, atol=1e-12)
    assert (out.r2 > 0).all() and (out.r2 < 1).all()


def test_cross_sectional_with_collinear_group_dummies_and_unlabelled_assets():
    idx = pd.bdate_range("2021-01-01", periods=60)
    labels = {"A": "s1", "B": "s1", "C": "s2", "D": "s2", "E": "s3", "F": "s3", "G": None}
    X = fm.group_dummies(labels)
    assert X.loc["G"].sum() == 0
    rng = np.random.default_rng(1)
    R = pd.DataFrame(rng.normal(0, 0.01, (60, 7)), index=idx, columns=list("ABCDEFG"))
    out = fm.cross_sectional_residuals(R, X, intercept=True)          # dummies + intercept are collinear: the pseudo-inverse copes
    assert out.residuals["G"].isna().all()                          # no label, no residual: never a guessed group
    # with sector dummies the residual of each sector sums to zero on every date
    s1 = out.residuals[["A", "B"]].sum(axis=1)
    assert np.abs(s1).max() < 1e-12


def test_cross_sectional_is_point_in_time_with_ts_betas_as_exposures():
    R, F, *_ = _panel(n=260, seed=7)

    def build(d):
        ts = fm.rolling_ts_residuals(d, F.reindex(d.index), window=80, step=5)
        return fm.cross_sectional_residuals(d, ts.exposures()).residuals
    cut = R.index[200]
    # F is not rewritten here, only the returns: the factors are known data; rewriting returns must not change the past
    out = pit.rewrite_future_check(build, R, cut)
    assert out["passed"], out


def test_pca_residuals_match_the_existing_implementation_exactly():
    R, *_ = _panel(n=330, N=10, K=3, seed=8)
    mine = fm.rolling_pca_residuals(R, k=3, window=120, step=21).residuals
    old = existing_pca_residuals(R, n_components=3, window=120, step=21)
    np.testing.assert_allclose(mine.to_numpy(), old.to_numpy(), atol=1e-10, equal_nan=True)


def test_pca_residuals_vanish_for_an_exact_k_factor_model_and_k_selection_finds_k():
    R, *_ = _panel(n=400, N=15, K=3, noise=0.0, seed=9)
    out = fm.rolling_pca_residuals(R, k=3, window=150, step=10)
    assert np.nanmax(np.abs(out.residuals.to_numpy())) < 1e-9
    R2, *_ = _panel(n=400, N=25, K=3, noise=0.3, seed=9)
    auto = fm.rolling_pca_residuals(R2, k="bai_ng", window=250, step=50)
    assert set(auto.k_used.astype(int)) <= {2, 3, 4}
    mp = fm.rolling_pca_residuals(R2, k="mp", window=250, step=50)
    assert mp.k_used.min() >= 1


def test_pca_residuals_are_point_in_time_and_orthogonal_to_loadings():
    R, *_ = _panel(n=300, N=10, seed=10)
    cut = R.index[230]
    assert pit.rewrite_future_check(lambda d: fm.rolling_pca_residuals(d, 2, 100, 10).residuals, R, cut)["passed"]
    out = fm.rolling_pca_residuals(R, 2, 100, 20)
    s = list(out.loadings)[1]
    names, V = out.loadings[s]
    win = R.iloc[s - 100:s][names]
    sd = win.std().to_numpy()
    z = out.residuals.iloc[s + 3][names].to_numpy() / sd
    np.testing.assert_allclose(V.T @ z, 0.0, atol=1e-10)           # nothing of the removed components is left
