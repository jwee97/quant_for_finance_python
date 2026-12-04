"""INDEPENDENT verification of section 7 factor residualisation (S07.0.01, S07.0.02, S07.0.22).

Everything here is written from the mathematical definitions (own loops, statsmodels, numpy), never by calling the code under test to produce the reference. The point-in-time claims are tested by
perturbing the future with my own rewrite (not ``network.pit``) and requiring bit-identical output on or before the cut.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.network import factors as fm
from src.network import pit
from src.network import sim

warnings.filterwarnings("ignore")


def _world(seed=0, n=420, N=10, K=2, noise=0.6, same_beta=False):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-01", periods=n)
    F = pd.DataFrame(rng.normal(0, 0.01, (n, K)), index=idx, columns=[f"f{k}" for k in range(K)])
    B = np.ones((N, K)) if same_beta else rng.normal(1.0, 0.5, (N, K))
    e = rng.normal(0, 0.01 * noise, (n, N))
    a = rng.normal(0, 2e-4, N)
    R = pd.DataFrame(a + F.to_numpy() @ B.T + e, index=idx, columns=[f"A{i}" for i in range(N)])
    return R, F, B


def _future_rewrite(df: pd.DataFrame, cut_pos: int, seed=5, scale=4.0):
    """Rows strictly after position ``cut_pos`` replaced by unrelated large noise."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out.iloc[cut_pos + 1:] = rng.normal(0, scale * df.std().to_numpy(), out.iloc[cut_pos + 1:].shape)
    return out


# ---------------------------------------------------------------------------------------------------------------------------- time-series model vs statsmodels
def test_ols_block_coefficients_and_residuals_equal_statsmodels_per_asset():
    R, F, _ = _world(1)
    window, step = 120, 17
    out = fm.rolling_ts_residuals(R, F, window, step)
    for s in (window, window + step, window + 5 * step):
        X = sm.add_constant(F.iloc[s - window:s].to_numpy())
        for j in (0, 4, 9):
            fit = sm.OLS(R.iloc[s - window:s, j].to_numpy(), X).fit()
            e = min(s + step, len(R))
            pred = sm.add_constant(F.iloc[s:e].to_numpy(), has_constant="add") @ fit.params
            np.testing.assert_allclose(out.residuals.iloc[s:e, j].to_numpy(), R.iloc[s:e, j].to_numpy() - pred, atol=1e-12)
    # rows before the first window are NaN, rows from `window` on are finite
    assert out.residuals.iloc[:window].isna().all().all() and out.residuals.iloc[window:].notna().all().all()


@pytest.mark.parametrize("estimator,kw", [("ols", {}), ("ridge", {"ridge": 0.4}), ("shrink", {"shrink": 0.3}), ("vasicek", {})])
def test_future_perturbation_leaves_every_residual_on_or_before_the_cut_bit_identical(estimator, kw):
    R, F, _ = _world(2, n=360)
    window, step = 100, 21
    base = fm.rolling_ts_residuals(R, F, window, step, estimator, **kw).residuals
    for cut in (150, 200, 201, 220):                                                  # inside, at the start and the end of blocks (blocks start at 100, 121, 142, 163, 184, 205, ...)
        R2, F2 = _future_rewrite(R, cut), _future_rewrite(F, cut)
        alt = fm.rolling_ts_residuals(R2, F2, window, step, estimator, **kw).residuals
        a, b = base.iloc[:cut + 1].to_numpy(), alt.iloc[:cut + 1].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), (estimator, cut)
        assert not np.allclose(base.iloc[cut + 1:].to_numpy(), alt.iloc[cut + 1:].to_numpy())   # the rewrite is not vacuous


def test_ridge_equals_the_stated_closed_form_and_its_limits():
    R, F, _ = _world(3)
    lam, window, step = 0.7, 110, 30
    out = fm.rolling_ts_residuals(R, F, window, step, "ridge", ridge=lam)
    s = window
    X = np.column_stack([np.ones(window), F.iloc[s - window:s].to_numpy()])
    pen = np.r_[0.0, lam * window * X[:, 1:].var(axis=0)]                              # documented: lambda * n * var(f_k) on the slopes, intercept free
    B = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ R.iloc[s - window:s].to_numpy())
    np.testing.assert_allclose(out.coefficients[0], B, atol=1e-10)
    # a huge penalty sends slopes to zero and the intercept to the window mean
    big = fm.rolling_ts_residuals(R, F, window, step, "ridge", ridge=1e9)
    assert np.abs(big.coefficients[0][1:]).max() < 1e-6
    np.testing.assert_allclose(big.coefficients[0][0], R.iloc[s - window:s].mean().to_numpy(), atol=1e-6)


def test_shrink_and_vasicek_equal_independent_implementations():
    R, F, _ = _world(4, N=12, noise=1.5)
    window, step, w = 100, 40, 0.35
    s = window
    Xw = np.column_stack([np.ones(window), F.iloc[s - window:s].to_numpy()])
    Yw = R.iloc[s - window:s].to_numpy()
    ols = np.linalg.lstsq(Xw, Yw, rcond=None)[0]
    slopes = ols[1:]
    # --- fixed shrinkage
    sh = fm.rolling_ts_residuals(R, F, window, step, "shrink", shrink=w)
    new = (1 - w) * slopes + w * slopes.mean(axis=1, keepdims=True)
    icpt = Yw.mean(axis=0) - Xw[:, 1:].mean(axis=0) @ new
    np.testing.assert_allclose(sh.coefficients[0][1:], new, atol=1e-10)
    np.testing.assert_allclose(sh.coefficients[0][0], icpt, atol=1e-10)
    # --- Vasicek: se^2_ik = s_i^2 [(X'X)^-1]_kk, tau^2_k = max(var(slopes_k) - mean_i se^2_ik, tiny), weight = se^2/(se^2+tau^2)
    va = fm.rolling_ts_residuals(R, F, window, step, "vasicek")
    resid = Yw - Xw @ ols
    s2 = (resid ** 2).sum(axis=0) / (window - Xw.shape[1])
    d = np.diag(np.linalg.inv(Xw.T @ Xw))[1:]
    se2 = np.outer(d, s2)
    tau2 = np.maximum(slopes.var(axis=1, ddof=1) - se2.mean(axis=1), 1e-12)
    wt = se2 / (se2 + tau2[:, None])
    exp = (1 - wt) * slopes + wt * slopes.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(va.coefficients[0][1:], exp, atol=1e-9)
    # limits: identical true betas + noise -> tau^2 ~ clamp -> everyone gets (nearly) the cross-sectional mean slope; dispersed betas + tiny noise -> OLS
    Rs, Fs, _ = _world(5, N=14, noise=2.0, same_beta=True)
    vs = fm.rolling_ts_residuals(Rs, Fs, 100, 40, "vasicek").coefficients[0][1:]
    ols_s = np.linalg.lstsq(np.column_stack([np.ones(100), Fs.iloc[:100].to_numpy()]), Rs.iloc[:100].to_numpy(), rcond=None)[0][1:]
    assert vs.std(axis=1).max() < 0.25 * ols_s.std(axis=1).min()                          # slopes collapse towards a common value
    Rd, Fd, _ = _world(6, N=14, noise=0.01)
    Rd = Rd + 0.0
    vd = fm.rolling_ts_residuals(Rd, Fd, 100, 40, "vasicek").coefficients[0][1:]
    od = fm.rolling_ts_residuals(Rd, Fd, 100, 40, "ols").coefficients[0][1:]
    np.testing.assert_allclose(vd, od, atol=1e-3)


# ---------------------------------------------------------------------------------------------------------------------------- leave-one-out market column
def test_market_regression_forces_zero_sum_residuals_and_loo_breaks_it_with_an_independent_reference():
    R, _, _ = _world(7, N=9)
    mk = pd.DataFrame({"market": R.mean(axis=1)})
    plain = fm.rolling_ts_residuals(R, mk, 100, 21).residuals
    assert np.abs(plain.iloc[100:].sum(axis=1)).max() < 1e-12                           # the documented degeneracy (sum of OLS slopes = N)
    loo = fm.rolling_ts_residuals(R, mk, 100, 21, loo_column="market").residuals
    assert np.abs(loo.iloc[100:].sum(axis=1)).max() > 1e-4
    # independent reference for one asset and one block
    j, s, window, step = 3, 142, 100, 21
    others = R.drop(columns=R.columns[j]).mean(axis=1).to_numpy()
    X = np.column_stack([np.ones(len(R)), others])
    coef = np.linalg.lstsq(X[s - window:s], R.iloc[s - window:s, j].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(loo.iloc[s:s + step, j].to_numpy(), R.iloc[s:s + step, j].to_numpy() - X[s:s + step] @ coef, atol=1e-12)
    # and it is also point in time
    cut = 190
    alt = fm.rolling_ts_residuals(_future_rewrite(R, cut), pd.DataFrame({"market": _future_rewrite(R, cut).mean(axis=1)}), 100, 21, loo_column="market").residuals
    assert np.array_equal(loo.iloc[:cut + 1].to_numpy(), alt.iloc[:cut + 1].to_numpy(), equal_nan=True)


def test_loo_refuses_a_column_that_is_not_the_universe_mean():
    R, _, _ = _world(8, N=8)
    with pytest.raises(fm.FactorModelError):
        fm.rolling_ts_residuals(R, pd.DataFrame({"market": R.mean(axis=1) * 1.01}), 100, 21, loo_column="market")


# ---------------------------------------------------------------------------------------------------------------------------- cross-sectional model
def test_cross_sectional_equals_weighted_least_squares_and_is_orthogonal_to_exposures():
    rng = np.random.default_rng(9)
    n, N, K = 60, 14, 3
    idx = pd.bdate_range("2020-01-01", periods=n)
    X = pd.DataFrame(rng.normal(size=(N, K)), index=[f"A{i}" for i in range(N)], columns=list("abc"))
    R = pd.DataFrame(rng.normal(0, 0.01, (n, N)), index=idx, columns=X.index)
    W = pd.DataFrame(rng.uniform(0.5, 2.0, (n, N)), index=idx, columns=X.index)
    out = fm.cross_sectional_residuals(R, X, weights=W)
    for t in (0, 17, 59):
        w = W.iloc[t].to_numpy()
        g = np.linalg.solve(X.to_numpy().T @ (w[:, None] * X.to_numpy()), X.to_numpy().T @ (w * R.iloc[t].to_numpy()))
        e = R.iloc[t].to_numpy() - X.to_numpy() @ g
        np.testing.assert_allclose(out.residuals.iloc[t].to_numpy(), e, atol=1e-12)
        np.testing.assert_allclose(X.to_numpy().T @ (w * e), 0.0, atol=1e-12)
        np.testing.assert_allclose(out.factor_returns.iloc[t].to_numpy(), g, atol=1e-12)
    # ridge: documented penalty ridge * n_assets * I
    rg = fm.cross_sectional_residuals(R, X, ridge=0.2)
    t = 5
    A = X.to_numpy().T @ X.to_numpy() + 0.2 * N * np.eye(K)
    g = np.linalg.solve(A, X.to_numpy().T @ R.iloc[t].to_numpy())
    np.testing.assert_allclose(rg.residuals.iloc[t].to_numpy(), R.iloc[t].to_numpy() - X.to_numpy() @ g, atol=1e-12)


def test_cross_sectional_residual_of_a_date_ignores_every_other_date_and_leaves_unlabelled_assets_out():
    rng = np.random.default_rng(10)
    n, N = 40, 12
    idx = pd.bdate_range("2020-01-01", periods=n)
    labels = {f"A{i}": ("g1" if i < 4 else "g2" if i < 8 else "g3" if i < 11 else None) for i in range(N)}
    D = fm.group_dummies(labels, [f"A{i}" for i in range(N)])
    R = pd.DataFrame(rng.normal(0, 0.01, (n, N)), index=idx, columns=D.index)
    base = fm.cross_sectional_residuals(R, D).residuals
    R2 = R.copy()
    R2.iloc[:20] = rng.normal(0, 0.5, R2.iloc[:20].shape)                              # destroy another set of dates
    alt = fm.cross_sectional_residuals(R2, D).residuals
    assert np.array_equal(base.iloc[20:].to_numpy(), alt.iloc[20:].to_numpy(), equal_nan=True)
    assert base["A11"].isna().all() and base[[c for c in base.columns if c != "A11"]].notna().all().all()   # the unlabelled asset: NaN, never a guessed group


# ---------------------------------------------------------------------------------------------------------------------------- PCA residuals
def _pca_reference(R: pd.DataFrame, k: int, window: int, step: int) -> np.ndarray:
    y = R.to_numpy()
    out = np.full_like(y, np.nan)
    for s in range(window, len(y), step):
        w = y[s - window:s]
        mu, sd = w.mean(0), w.std(0, ddof=1)
        C = np.corrcoef(w, rowvar=False)
        vals, vecs = np.linalg.eigh(C)
        V = vecs[:, ::-1][:, :k]
        z = (y[s:s + step] - mu) / sd
        out[s:s + step] = (z - z @ V @ V.T) * sd
    return out


def test_pca_residuals_equal_independent_eigen_projection_and_are_orthogonal_to_loadings():
    R, _, _ = _world(11, N=12, K=3, noise=0.4)
    out = fm.rolling_pca_residuals(R, k=3, window=120, step=21)
    np.testing.assert_allclose(out.residuals.to_numpy(), _pca_reference(R, 3, 120, 21), atol=1e-11, equal_nan=True)
    s = 141                                                                            # a block start
    blocks = [p for p in out.loadings if p == 120 + 21]
    assert blocks
    assets, V = out.loadings[120 + 21]
    sd = R.iloc[21:141].std(ddof=1).to_numpy()
    z = out.residuals.iloc[141:162].to_numpy() / sd
    np.testing.assert_allclose(z @ V, 0.0, atol=1e-10)


@pytest.mark.parametrize("k", [2, "mp", "bai_ng"])
def test_pca_residuals_are_point_in_time_including_the_data_driven_choice_of_k(k):
    R, _, _ = _world(12, N=14, K=3, n=340)
    base = fm.rolling_pca_residuals(R, k, 100, 21).residuals
    for cut in (160, 190):
        alt = fm.rolling_pca_residuals(_future_rewrite(R, cut), k, 100, 21).residuals
        assert np.array_equal(base.iloc[:cut + 1].to_numpy(), alt.iloc[:cut + 1].to_numpy(), equal_nan=True), (k, cut)


def test_pca_k_equal_to_number_of_assets_minus_one_still_finite_and_k_capped():
    R, _, _ = _world(13, N=6)
    out = fm.rolling_pca_residuals(R, k=50, window=100, step=21)                         # requested k beyond the universe: capped at N - 1, not an exception
    assert out.k_used.max() == 5 and np.isfinite(out.residuals.iloc[100:].to_numpy()).all()


# ---------------------------------------------------------------------------------------------------------------------------- missing data and adversarial inputs
def test_missing_values_stay_local_and_never_leak_future_information():
    R, F, _ = _world(14)
    R.iloc[130:140, 2] = np.nan
    out = fm.rolling_ts_residuals(R, F, 100, 21).residuals
    assert out.iloc[130:140, 2].isna().all() and out.iloc[140:, 2].notna().all()
    assert out.iloc[100:, [0, 1, 3]].notna().all().all()
    F2 = F.copy()
    F2.iloc[250, 0] = np.nan
    o2 = fm.rolling_ts_residuals(R, F2, 100, 21).residuals
    assert o2.iloc[250].isna().all()                                                    # a missing factor makes that date's residual NaN (documented)
    assert np.array_equal(o2.iloc[:250].to_numpy(), out.iloc[:250].to_numpy(), equal_nan=True)


@pytest.mark.parametrize("kwargs", [dict(window=10), dict(window=100, step=0), dict(window=100, ridge=-1.0), dict(window=100, estimator="nope"), dict(window=100, shrink=1.5)])
def test_invalid_settings_raise_factor_model_error(kwargs):
    R, F, _ = _world(15)
    with pytest.raises(fm.FactorModelError):
        fm.rolling_ts_residuals(R, F, **kwargs)


def test_inputs_that_are_not_frames_or_have_too_many_factors_are_refused():
    R, F, _ = _world(16)
    with pytest.raises(fm.FactorModelError):
        fm.rolling_ts_residuals(R.to_numpy(), F, 100, 21)
    many = pd.DataFrame(np.random.default_rng(0).normal(size=(len(R), 40)), index=R.index)
    with pytest.raises(fm.FactorModelError):
        fm.rolling_ts_residuals(R, many, 100, 21)


def test_constant_asset_and_duplicated_factor_do_not_crash_and_do_not_produce_inf():
    R, F, _ = _world(17)
    R["A0"] = 0.001                                                                     # a constant return
    F2 = F.copy()
    F2["dup"] = F2["f0"]                                                                # perfectly collinear factors
    out = fm.rolling_ts_residuals(R, F2, 100, 21).residuals
    assert np.isfinite(out.iloc[100:].to_numpy()).all()
    assert np.abs(out["A0"].iloc[100:]).max() < 1e-12                                   # the constant is fitted exactly


@pytest.mark.xfail(strict=True, reason="DEFECT (low): rolling_ts_residuals accepts an index that is not strictly increasing; point in time is defined by row order, so a shuffled index silently re-defines before/after")
def test_unsorted_or_duplicated_index_is_refused_because_point_in_time_depends_on_order():
    """Point-in-time = row order. An unsorted index silently re-defines 'before'."""
    R, F, _ = _world(18)
    bad = R.iloc[np.r_[0:200, 300:260:-1, 200:259]]                                     # a shuffled stretch
    try:
        fm.rolling_ts_residuals(bad, F.reindex(bad.index), 100, 21)
    except Exception:                                                                    # any refusal is fine
        return
    pytest.fail("an index that is not strictly increasing was accepted silently")


# ---------------------------------------------------------------------------------------------------------------------------- the platform's own audit helper is not vacuous
def test_network_pit_audit_detects_a_planted_lookahead_in_a_residual_construction():
    R, F, _ = _world(19, n=300)

    def leaky(d):                                                                        # demeaning with the FULL-sample mean: classic look-ahead
        return d["R"] - d["R"].mean()

    cut = R.index[200]
    assert not pit.rewrite_future_check(leaky, {"R": R}, cut)["passed"]
    ok = pit.rewrite_future_check(lambda d: fm.rolling_ts_residuals(d["R"], d["F"], 100, 21).residuals, {"R": R, "F": F}, cut)
    assert ok["passed"]


def test_simulated_world_ground_truth_residuals_are_recovered_up_to_estimation_error():
    s = sim.simulate_network_panel(n_obs=900, n_assets=10, n_factors=2, density=0.2, kappa=0.0, seed=3)
    out = fm.rolling_ts_residuals(s["returns"], s["factors"], 250, 21).residuals
    truth = s["true_residuals"]
    err = (out.iloc[250:] - truth.iloc[250:]).abs().to_numpy()
    assert err.mean() < 0.15 * truth.iloc[250:].abs().to_numpy().mean() + 1e-3        # estimated residual ~ true residual when the true factors are used
