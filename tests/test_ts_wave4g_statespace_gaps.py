"""Wave 4g: interior missing observations in the state-space fit helpers are marginalised (the update is skipped), not compressed.

Oracle: statsmodels (UnobservedComponents and a generic MLEModel with a time-varying design) evaluated at the fitted parameters; production is the in-repo Kalman filter."""
import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.structural import UnobservedComponents

import src.econometrics.statespace as S


def _series(n=250, gaps=(20, 21, 22, 90, 150, 151), seed=5):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, .3, n)) + rng.normal(0, 1.0, n)
    s = pd.Series(x, index=pd.date_range("2020-01-01", periods=n, freq="D"))
    s.iloc[list(gaps)] = np.nan
    return s


def test_local_level_gap_loglik_and_smoother_match_statsmodels():
    s = _series()
    r = S.local_level(s)
    assert len(r.smoothed) == 250 and len(r.filtered) == 250 and r.smoothed.index.equals(s.index)
    uc = UnobservedComponents(s.to_numpy(), "llevel")
    p = [r.params["sigma2_eps"], r.params["sigma2_eta"]]
    assert abs(r.loglik - uc.loglike(p)) < 1e-4
    assert np.allclose(r.smoothed["level"], uc.smooth(p).smoothed_state[0], atol=1e-4)


def test_local_linear_trend_gap_loglik_and_smoother_match_statsmodels():
    s = _series()
    r = S.local_linear_trend(s)
    assert len(r.smoothed) == 250
    uc = UnobservedComponents(s.to_numpy(), "lltrend")
    p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
    assert abs(r.loglik - uc.loglike(p)) < 1e-3
    assert np.allclose(r.smoothed["level"], uc.smooth(p).smoothed_state[0], atol=1e-3)


def test_edge_missing_values_are_trimmed_not_filled():
    s = _series(gaps=(40,))
    s.iloc[:4] = np.nan
    s.iloc[-2:] = np.nan
    r = S.local_level(s)
    assert r.smoothed.index[0] == s.index[4] and r.smoothed.index[-1] == s.index[-3] and len(r.smoothed) == 244


def test_all_missing_is_refused():
    with pytest.raises(ValueError):
        S.local_level(pd.Series([np.nan] * 10, index=pd.date_range("2020", periods=10)))


class _TVR(MLEModel):
    def __init__(self, y, Z, k):
        super().__init__(y, k_states=k, k_posdef=k, initialization="approximate_diffuse", loglikelihood_burn=k)
        self["design"] = Z.T[None, :, :] if Z.ndim == 2 else Z
        self["transition"] = np.eye(k)
        self["selection"] = np.eye(k)

    def update(self, params, **kw):
        params = super().update(params, **kw)
        self["obs_cov", 0, 0] = params[0]
        self["state_cov"] = np.eye(self.k_states) * params[1]


def test_time_varying_regression_gap_matches_marginal_likelihood_oracle():
    rng = np.random.default_rng(2)
    n = 220
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    X = pd.DataFrame({"a": rng.normal(size=n)}, index=idx)
    y = pd.Series(0.5 + np.cumsum(rng.normal(0, .05, n)) + X.a * 1.0 + rng.normal(0, .3, n), index=idx)
    y.iloc[[10, 11, 60]] = np.nan
    X.iloc[100, 0] = np.nan
    r = S.time_varying_regression(y, X)
    assert len(r["filtered"]) == n and r["filtered"].index.equals(idx)
    Z = np.column_stack([np.ones(n), np.nan_to_num(X.a.to_numpy())])
    yy = y.to_numpy().copy()
    yy[100] = np.nan
    m = _TVR(yy, Z, 2)
    ref = m.loglike([r["sigma2"], r["sigma2"] * r["q"] ** 2])
    assert abs(r["loglik"] - ref) < 1e-3
    assert r["standardised_errors"].isna().sum() == 4          # three missing y and one missing regressor are unobserved dates


def test_time_varying_regression_edges_trimmed_and_hedge_ratio_keeps_gap_dates():
    rng = np.random.default_rng(3)
    n = 150
    idx = pd.date_range("2021-01-01", periods=n, freq="D")
    x = pd.Series(rng.normal(size=n), index=idx)
    y = 0.8 * x + pd.Series(rng.normal(0, .2, n), index=idx)
    y.iloc[:2] = np.nan
    y.iloc[70] = np.nan
    h = S.kalman_hedge_ratio(y, x)
    assert h["beta"].index[0] == idx[2] and len(h["beta"]) == n - 2
    assert np.isnan(h["spread"].loc[idx[70]])
