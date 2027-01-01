"""Wave 4aa INDEPENDENT verification, P29.2.02 state-space: the local linear trend ML fit against the statsmodels UnobservedComponents optimum (seed 88700059, ARIMA-free). On this series our own likelihood is HIGHER at the
parameters statsmodels' L-BFGS/Nelder-Mead reach than at the parameters ``local_linear_trend`` returns, i.e. the structural optimiser stops short on its own surface."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src.econometrics.statespace import StateSpace, local_linear_trend


def series():
    rng = np.random.default_rng(88_700_059)
    n = 400
    se = rng.uniform(0.2, 2)
    sl = se * 10 ** rng.uniform(-4, 0.5) if rng.random() > 0.2 else 0.0
    sb = sl * 10 ** rng.uniform(-3, -0.5) if rng.random() > 0.2 else 0.0
    lev = np.cumsum(rng.standard_normal(n) * sl)
    lev = lev + np.cumsum(np.cumsum(rng.standard_normal(n) * sb))
    return pd.Series(rng.uniform(-50, 50) + lev + rng.standard_normal(n) * se, index=pd.bdate_range("2001-01-01", periods=n))


def our_ll(y, par):
    m = StateSpace([[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]], [[par[0]]], np.diag([par[1], par[2]]), a0=[y.mean(), 0.0], P0=np.diag([1e7 * y.std() ** 2] * 2))
    return m.filter(y.to_numpy(), 2).loglik


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 numerical: local_linear_trend stops 8.8e-3 log-likelihood units below its own likelihood at the statsmodels optimum on this series (fresh seed 88700059). Fails under --runxfail.")
def test_pin_local_linear_trend_reaches_the_likelihood_at_the_statsmodels_optimum_on_its_own_surface():
    y = series()
    p = local_linear_trend(y).params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = UnobservedComponents(y.to_numpy(), "lltrend").fit(disp=0, method="nm", maxiter=3000)
    assert our_ll(y, list(f.params[:3])) - our_ll(y, [p["sigma2_eps"], p["sigma2_level"], p["sigma2_slope"]]) < 1e-4
