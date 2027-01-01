"""Wave 4aa INDEPENDENT verification, P29.2.02: ARIMA(p,d,q) with d = 1, 2, a constant, missing values and forecasts/intervals against statsmodels evaluated AT OUR PARAMETERS (fresh seeds 8880xxxx). Synthetic data only."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.econometrics.arima import fit_arima


def sim(ar, ma, n, seed, mu=0.0):
    r = np.random.default_rng(seed)
    e = r.standard_normal(n + 300)
    return lfilter(np.r_[1.0, ma], np.r_[1.0, -np.asarray(ar)], e)[300:] + mu


def frame(x):
    return pd.Series(np.asarray(x), index=pd.bdate_range("2011-01-03", periods=len(x)))


def sm_best(y, order, trend):
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SARIMAX(y, order=order, trend=trend)
        for meth in ("lbfgs", "nm", "powell"):
            r = m.fit(disp=0, method=meth, maxiter=3000)
            if best is None or r.llf > best.llf:
                best = r
    return m, best


@pytest.mark.parametrize("seed,d,ar,ma,n", [(88_100_001, 1, [0.5], [0.3], 300), (88_100_002, 1, [0.4, -0.2], [0.5], 400), (88_100_003, 2, [0.3], [0.4], 300), (88_100_004, 2, [], [0.5, 0.2], 250), (88_100_005, 1, [0.6], [], 200)])
def test_integrated_fits_reach_the_statsmodels_optimum_and_forecasts_and_intervals_equal_statsmodels_at_our_parameters(seed, d, ar, ma, n):
    w = sim(ar, ma, n, seed)
    y = frame(np.cumsum(w) if d == 1 else np.cumsum(np.cumsum(w)))
    r = fit_arima(y, (len(ar), d, len(ma)), "n")
    m, best = sm_best(y.to_numpy(), (len(ar), d, len(ma)), "n")
    par = np.r_[r.ar, r.ma, r.sigma2]
    # for d >= 1 statsmodels' approximate-diffuse initial state shifts its log-likelihood by a constant (~1e-6) against ours, so the optimum is compared ON statsmodels' surface: its optimum minus its value at our parameters
    assert best.llf - m.loglike(par) < 1e-6, (m.loglike(par), best.llf)
    # statsmodels' forecast at OUR parameters: same mean, se and interval
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = m.smooth(par).get_forecast(8)
    fc = r.forecast(8, 0.05)
    assert np.allclose(fc["mean"].to_numpy(), f.predicted_mean, rtol=1e-7, atol=1e-7 * np.abs(f.predicted_mean).max())
    ci = np.asarray(f.conf_int(alpha=0.05))
    assert np.allclose(fc["lower"].to_numpy(), ci[:, 0], rtol=1e-6, atol=1e-6 * np.abs(ci).max())
    assert np.allclose(fc["upper"].to_numpy(), ci[:, 1], rtol=1e-6, atol=1e-6 * np.abs(ci).max())


@pytest.mark.parametrize("seed,ar,ma,mu", [(88_100_011, [0.5], [0.3], 7.0), (88_100_012, [0.4, 0.2], [], -3.0), (88_100_013, [], [0.6], 100.0)])
def test_constant_mean_fits_reach_the_statsmodels_optimum_and_forecast_equals_statsmodels(seed, ar, ma, mu):
    y = frame(sim(ar, ma, 300, seed, mu))
    r = fit_arima(y, (len(ar), 0, len(ma)), "c")
    m, best = sm_best(y.to_numpy(), (len(ar), 0, len(ma)), "c")
    assert r.loglik >= best.llf - 1e-6
    par = np.r_[r.mean * (1 - np.sum(r.ar)), r.ar, r.ma, r.sigma2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = m.smooth(par).get_forecast(6)
    fc = r.forecast(6, 0.05)
    assert np.allclose(fc["mean"].to_numpy(), f.predicted_mean, rtol=1e-8, atol=1e-8)
    assert np.allclose(fc["se"].to_numpy(), np.sqrt(np.asarray(f.var_pred_mean)), rtol=1e-6)


def test_interior_missing_values_are_refused_typed_and_edge_missing_values_are_trimmed_equal_to_the_trimmed_fit():
    y = frame(sim([0.5], [0.3], 300, 88_100_021))
    bad = y.copy()
    bad.iloc[100] = np.nan
    with pytest.raises(ValueError):
        fit_arima(bad, (1, 0, 1))
    edge = y.copy()
    edge.iloc[:4] = np.nan
    edge.iloc[-2:] = np.nan
    a, b = fit_arima(edge, (1, 0, 1)), fit_arima(y.iloc[4:-2], (1, 0, 1))
    assert a.loglik == pytest.approx(b.loglik, abs=1e-10) and np.allclose(a.ar, b.ar) and np.allclose(a.ma, b.ma)


def test_fit_info_reports_stationary_invertible_optimum():
    r = fit_arima(frame(sim([0.5, -0.25], [0.4, 0.2], 400, 88_100_031, 1.0)), (2, 0, 2))
    assert r.fit_info["max_ar_root_modulus_inverse"] < 1 and r.fit_info["max_ma_root_modulus_inverse"] < 1 and "winning_start" in r.fit_info


def test_no_exogenous_regressors_are_offered_by_fit_arima():
    import inspect
    assert "exog" not in inspect.signature(fit_arima).parameters          # 'exog' in the verification brief: not offered, so not verified (documented gap)
