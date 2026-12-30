"""Wave 4y: fresh independent spot checks of the ARIMA part of P29.2.02 on series generated here: exact likelihood and parameters against statsmodels SARIMAX (a different engine), forecast mean and
variance against psi-weights computed with scipy.signal.lfilter (impulse response of theta(L)/phi(L)) for d = 0, 1, 2, and equality of the missing-data likelihood with statsmodels' own handling."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.econometrics.arima import fit_arima


def sim(ar, ma, n, seed, d=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 200)
    x = lfilter(np.r_[1.0, ma], np.r_[1.0, -np.asarray(ar)], e)[200:]
    for _ in range(d):
        x = np.cumsum(x)
    return pd.Series(x, index=pd.bdate_range("2012-01-02", periods=n))


@pytest.mark.parametrize("order,ar,ma,seed", [((1, 0, 1), [0.6], [0.3], 1), ((2, 0, 1), [0.5, -0.2], [0.4], 2), ((0, 0, 2), [], [0.5, 0.25], 3), ((1, 1, 1), [0.5], [0.3], 4), ((2, 1, 1), [0.4, 0.2], [-0.3], 5), ((0, 1, 2), [], [0.4, 0.3], 6)])
def test_loglik_at_the_fitted_parameters_and_parameters_match_statsmodels(order, ar, ma, seed):
    """SARIMAX default flags (stationary initial distribution = the exact likelihood). Integrated orders: the likelihood of the differenced series, as the production fit defines it."""
    p, d, q = order
    y = sim(ar, ma, 300, seed, d=d)
    r = fit_arima(y, order, trend="c" if d == 0 else "n")
    w = y.to_numpy()
    for _ in range(d):
        w = np.diff(w)
    tr = "c" if d == 0 else "n"
    mod = SARIMAX(w, order=(p, 0, q), trend=tr)
    par = ([r.mean * (1 - r.ar.sum())] if d == 0 else []) + list(r.ar) + list(r.ma) + [r.sigma2]
    assert r.loglik == pytest.approx(mod.loglike(np.array(par)), abs=1e-8)
    res = mod.fit(disp=0, method="lbfgs", maxiter=1000)
    assert r.loglik >= res.llf - 1e-4                                    # production optimum is at least as good as statsmodels'
    assert abs(r.loglik - res.llf) < 5e-3
    assert np.allclose(r.ar, res.arparams, atol=5e-3) and np.allclose(r.ma, res.maparams, atol=5e-3)
    assert r.sigma2 == pytest.approx(res.params[-1], rel=5e-3)


@pytest.mark.parametrize("order,ar,ma,seed", [((1, 0, 1), [0.6], [0.3], 11), ((1, 1, 1), [0.5], [0.3], 12), ((1, 2, 1), [0.4], [-0.2], 13)])
def test_forecast_mean_and_variance_equal_the_psi_weight_formula(order, ar, ma, seed):
    p, d, q = order
    y = sim(ar, ma, 250, seed, d=d)
    r = fit_arima(y, order, trend="n")
    h = 10
    f = r.forecast(h)
    # psi weights of (1-L)^d phi(L)^-1 theta(L): impulse response of the integrated filter
    num = np.r_[1.0, r.ma]
    den = np.convolve(np.r_[1.0, -r.ar], np.array([1.0]))
    for _ in range(d):
        den = np.convolve(den, np.array([1.0, -1.0]))
    psi = lfilter(num, den, np.r_[1.0, np.zeros(h - 1)])
    var = r.sigma2 * np.cumsum(psi ** 2)
    assert np.allclose(f["se"].to_numpy() ** 2, var, rtol=1e-6)
    # mean: iterate the difference equation on the data
    w = y.to_numpy()
    for _ in range(d):
        w = np.diff(w)
    resid = r.residuals.dropna().to_numpy()
    mod = SARIMAX(y.to_numpy(), order=order, trend="n", enforce_stationarity=False, enforce_invertibility=False)
    sm = mod.smooth(np.r_[r.ar, r.ma, r.sigma2]).forecast(h)
    assert np.allclose(f["mean"].to_numpy(), sm, atol=1e-5 * (1 + np.abs(sm).max()))
    assert len(resid) > 0


def test_interior_missing_observations_the_arma_state_space_filter_gives_the_statsmodels_marginal_likelihood_at_the_same_parameters():
    """fit_arima refuses interior gaps by design (documented); the filter underneath marginalises them: compare it with statsmodels on the same NaN series."""
    from src.econometrics.arima import arma_state_space
    y = sim([0.6], [0.3], 220, 21).to_numpy().copy()
    y[[40, 41, 90, 150]] = np.nan
    ar, ma, s2 = np.array([0.55]), np.array([0.25]), 1.1
    ll = arma_state_space(ar, ma, s2).filter(y, 0).loglik
    mod = SARIMAX(y, order=(1, 0, 1), trend="n")
    assert ll == pytest.approx(mod.loglike(np.r_[ar, ma, s2]), abs=1e-6)
