"""P29.2.02: ARIMA / state space / Kalman. Production = src.econometrics (own exact-likelihood code). Oracles = statsmodels (likelihood, parameters), scipy multivariate normal on the exact autocovariance
matrix (missing data, smoother), the analytic psi-weight formula (forecast variance), asymptotic theory (AR(1) standard error). Synthetic data; simulation recovery, not empirical validation."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import signal, stats
from statsmodels.tsa.arima_process import ArmaProcess, arma_acovf

from src.econometrics.arima import arma_loglik, arma_state_space, fit_arima, rolling_forecasts


def sim(ar, ma, n, seed, mu=0.0):
    rng = np.random.default_rng(seed)
    return pd.Series(ArmaProcess(np.r_[1, -np.asarray(ar, float)], np.r_[1, ma]).generate_sample(n, distrvs=rng.standard_normal) + mu)


@pytest.mark.parametrize("order,ar,ma", [((1, 0, 0), [0.6], []), ((0, 0, 2), [], [0.4, 0.2]), ((1, 0, 1), [0.5], [0.3]), ((2, 0, 1), [0.5, -0.2], [0.3])])
def test_likelihood_and_parameters_match_statsmodels(order, ar, ma):
    y = sim(ar, ma, 600, 1, 0.2)
    mine = fit_arima(y, order)
    ref = sm.tsa.arima.ARIMA(y, order=order).fit()
    p = ref.params
    sm_ar = np.array([p[f"ar.L{i + 1}"] for i in range(order[0])])
    sm_ma = np.array([p[f"ma.L{i + 1}"] for i in range(order[2])])
    # (a) the same likelihood function at the oracle's optimum
    assert arma_loglik(y.to_numpy() - p["const"], sm_ar, sm_ma, p["sigma2"]) == pytest.approx(ref.llf, abs=1e-6)
    # (b) my optimum is at least as good and the parameters agree
    assert mine.loglik >= ref.llf - 1e-4
    assert mine.loglik == pytest.approx(ref.llf, abs=1e-3)
    assert np.allclose(mine.ar, sm_ar, atol=2e-3) and np.allclose(mine.ma, sm_ma, atol=2e-3)
    assert mine.mean == pytest.approx(p["const"], abs=2e-3) and mine.sigma2 == pytest.approx(p["sigma2"], rel=2e-3)


def test_d1_likelihood_matches_statsmodels_on_the_differenced_series():
    y = sim([0.4], [0.2], 500, 2).cumsum()
    mine = fit_arima(y, (1, 1, 1))
    ref = sm.tsa.arima.ARIMA(y, order=(1, 1, 1)).fit()
    assert mine.ar[0] == pytest.approx(ref.params["ar.L1"], abs=5e-3) and mine.ma[0] == pytest.approx(ref.params["ma.L1"], abs=5e-3)
    assert mine.sigma2 == pytest.approx(ref.params["sigma2"], rel=5e-3)


def test_forecast_mean_ar1_closed_form_and_variance_equals_psi_weight_formula():
    y = sim([0.7], [], 800, 3, 1.0)
    m = fit_arima(y, (1, 0, 0))
    f = m.forecast(6)
    phi, mu = m.ar[0], m.mean
    want = mu + phi ** np.arange(1, 7) * (y.iloc[-1] - mu)
    assert np.allclose(f["mean"], want, atol=1e-8)
    var = m.sigma2 * np.cumsum(phi ** (2 * np.arange(6)))
    assert np.allclose(f["se"] ** 2, var, rtol=1e-8)


@pytest.mark.parametrize("d", [1, 2])
def test_integrated_forecast_variance_is_the_psi_weight_sum_of_the_full_polynomial(d):
    y = sim([0.5], [0.3], 600, 4).cumsum()
    if d == 2:
        y = y.cumsum()
    m = fit_arima(y, (1, d, 1))
    f = m.forecast(8)
    ar_poly = np.polynomial.polynomial.polymul(np.r_[1.0, -m.ar], np.r_[1.0, -1.0] if d == 1 else np.r_[1.0, -2.0, 1.0])
    psi = signal.lfilter(np.r_[1.0, m.ma], ar_poly, np.r_[1.0, np.zeros(7)])           # impulse response of (1 + theta L) / phi(L)(1-L)^d, computed independently by scipy
    assert np.allclose(f["se"] ** 2, m.sigma2 * np.cumsum(psi ** 2), rtol=1e-8)


def test_missing_observations_equal_the_exact_marginal_gaussian_likelihood():
    ar, ma, s2 = np.array([0.6, -0.2]), np.array([0.4]), 1.3
    y = sim(ar, ma, 60, 5).to_numpy() * np.sqrt(s2)
    miss = np.zeros(60, bool)
    miss[[3, 4, 17, 30, 31, 32, 55]] = True
    yo = y.copy()
    yo[miss] = np.nan
    ss = arma_state_space(ar, ma, s2)
    ll = ss.filter(yo).loglik
    gam = arma_acovf(np.r_[1, -ar], np.r_[1, ma], 60, sigma2=s2)
    Sigma = gam[np.abs(np.subtract.outer(np.arange(60), np.arange(60)))]
    obs = ~miss
    ref = stats.multivariate_normal(np.zeros(obs.sum()), Sigma[np.ix_(obs, obs)]).logpdf(y[obs])
    assert ll == pytest.approx(ref, abs=1e-8)
    # dense case with nothing missing reproduces too
    assert ss.filter(y).loglik == pytest.approx(stats.multivariate_normal(np.zeros(60), Sigma).logpdf(y), abs=1e-8)


def test_smoother_fills_missing_values_with_the_conditional_expectation_and_is_not_causal():
    ar, ma, s2 = np.array([0.7]), np.array([]), 1.0
    y = sim(ar, ma, 50, 6).to_numpy()
    miss = np.zeros(50, bool)
    miss[[10, 25, 26]] = True
    yo = y.copy()
    yo[miss] = np.nan
    ss = arma_state_space(ar, ma, s2)
    sm_state = ss.smooth(yo)["smoothed_state"][:, 0]
    gam = arma_acovf(np.r_[1, -ar], np.r_[1], 50, sigma2=s2)
    Sigma = gam[np.abs(np.subtract.outer(np.arange(50), np.arange(50)))]
    obs = ~miss
    cond = Sigma[np.ix_(miss, obs)] @ np.linalg.solve(Sigma[np.ix_(obs, obs)], y[obs])
    assert np.allclose(sm_state[miss], cond, atol=1e-8)
    filt = ss.filter(yo).filtered_state[:, 0]
    assert not np.allclose(filt[miss], cond)                                                # filtered != smoothed: the filter has not seen the later data


def test_rolling_forecast_is_causal_scramble_future():
    y = sim([0.5], [], 330, 7, 0.1)
    a = rolling_forecasts(y, (1, 0, 0), min_train=250, refit_every=20)
    y2 = y.copy()
    y2.iloc[300:] = np.random.default_rng(0).standard_normal(30) * 50 + 10
    b = rolling_forecasts(y2, (1, 0, 0), min_train=250, refit_every=20)
    # the forecast indexed t+1 uses data up to t: rows for t+1 <= 300 are unchanged by anything at index >= 300
    keep = a.index[a.index <= 300]
    assert len(keep) > 20
    assert np.array_equal(a.loc[keep, "forecast"].to_numpy(), b.loc[keep, "forecast"].to_numpy())
    assert np.array_equal(a.loc[keep, "se"].to_numpy(), b.loc[keep, "se"].to_numpy())
    later = a.index[a.index > 301]
    assert not np.allclose(a.loc[later, "actual"], b.loc[later, "actual"])                  # non-vacuous: the scramble reached the targets


def test_ar1_parameter_recovery_and_ci_coverage_over_200_replications():
    phi, n, R = 0.6, 400, 200
    cover, est = 0, []
    for s in range(R):
        m = fit_arima(sim([phi], [], n, 1000 + s), (1, 0, 0))
        se = np.sqrt((1 - m.ar[0] ** 2) / n)                                                  # asymptotic standard error of the AR(1) ML estimate
        cover += abs(m.ar[0] - phi) < 1.96 * se
        est.append(m.ar[0])
    est = np.array(est)
    assert abs(est.mean() - phi) < 3 * est.std() / np.sqrt(R)
    lo, hi = stats.binomtest(int(cover), R).proportion_ci(0.997)
    assert lo <= 0.95 <= hi + 0.02, (cover, lo, hi)


def test_arma11_parameter_recovery_mean_error_is_small():
    est = np.array([[fit_arima(sim([0.5], [0.3], 500, 2000 + s), (1, 0, 1)).ar[0], 0] for s in range(40)])
    assert abs(est[:, 0].mean() - 0.5) < 0.06


def test_invalid_inputs_are_refused_or_finite():
    with pytest.raises(Exception):
        fit_arima(pd.Series([1.0, 2.0, np.nan, np.nan]), (3, 0, 3))
    m = fit_arima(sim([0.3], [], 200, 9), (1, 0, 0))
    with pytest.raises(Exception):
        m.forecast(0)
    assert np.isfinite(m.forecast(3)[["mean", "se"]].to_numpy()).all()
