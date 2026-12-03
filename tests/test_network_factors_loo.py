"""A finding pinned as a test: regressing every asset on the equal-weight mean of the same universe makes the residuals sum to exactly zero (so their correlation matrix is singular and partial
correlations are meaningless); the leave-one-out market breaks that identity (S07.0.01, S07.0.02)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.network import factors as fm
from src.network import pit
from tests.test_network_factors import _panel


def test_universe_mean_factor_gives_zero_sum_residuals_and_leave_one_out_does_not():
    R, *_ = _panel(n=300, N=10, K=1, noise=1.0, seed=11)
    mkt = pd.DataFrame({"market": R.mean(axis=1)})
    plain = fm.rolling_ts_residuals(R, mkt, window=100, step=21)
    assert np.abs(plain.residuals.iloc[100:].sum(axis=1)).max() < 1e-12
    loo = fm.rolling_ts_residuals(R, mkt, window=100, step=21, loo_column="market")
    assert np.abs(loo.residuals.iloc[100:].sum(axis=1)).max() > 1e-4
    ev = np.linalg.eigvalsh(np.corrcoef(loo.residuals.iloc[100:].to_numpy(), rowvar=False))
    assert ev[0] > 1e-3 * ev[-1]
    j, s = 3, 121
    others = R.drop(columns=R.columns[j]).mean(axis=1)                       # block 1 starts at row 121 (window 100, step 21)
    X = np.column_stack([np.ones(100), others.iloc[s - 100:s]])
    coef = np.linalg.lstsq(X, R.iloc[s - 100:s, j].to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(loo.coefficients[1][:, j], coef, atol=1e-12)
    cut = R.index[230]

    def build(d):
        m = pd.DataFrame({"market": d.mean(axis=1)})
        return fm.rolling_ts_residuals(d, m, window=100, step=7, loo_column="market").residuals
    assert pit.rewrite_future_check(build, R, cut)["passed"]
    with pytest.raises(fm.FactorModelError, match="equal-weight mean"):
        fm.rolling_ts_residuals(R, mkt * 2.0, window=100, step=21, loo_column="market")
    with pytest.raises(fm.FactorModelError, match="shrinkage"):
        fm.rolling_ts_residuals(R, mkt, window=100, step=21, estimator="vasicek", loo_column="market")
    with pytest.raises(fm.FactorModelError, match="not a factor column"):
        fm.rolling_ts_residuals(R, mkt, window=100, step=21, loo_column="nope")
