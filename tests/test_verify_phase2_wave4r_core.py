"""Wave 4r independent re-verification (after the Wave 4c fixes) of P29.2.02/.03/.04/.05, P29.3.02, P29.4.01. Fresh oracles written by the verifier; production code is only the object under test.
Synthetic data only. Strict xfail pins fail under --runxfail for the stated reason."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.econometrics.arima import arma_state_space, fit_arima, rolling_forecasts
from src.econometrics.garch import fit_garch
from src.econometrics.var import fit_var, johansen
from tests.test_verify_phase2_wave4e_arima import exact_ll, acov


# ------------------------------------------------------------------------------------------------ smoother vs the exact Gaussian conditional mean
def dense_conditional(ss, y):
    """E[a_t | observed y] and Var[a_t | observed y] for the stationary linear-Gaussian system a_{t+1} = T a_t + R eta, y = Z a (no measurement noise), a_0 ~ N(0, P0), by conditioning ONE joint
    Gaussian over all states (no filter, no RTS recursion): Cov(a_s, a_t) = T^{s-t} P0 for s >= t."""
    T, Z, P0 = ss.T, np.atleast_2d(ss.Z), ss._initial_cov()
    n, k = len(y), T.shape[0]
    pw = [np.eye(k)]
    for _ in range(n):
        pw.append(T @ pw[-1])
    C = np.zeros((n * k, n * k))
    for s in range(n):
        for t in range(s + 1):
            blk = pw[s - t] @ P0
            C[s * k:(s + 1) * k, t * k:(t + 1) * k] = blk
            C[t * k:(t + 1) * k, s * k:(s + 1) * k] = blk.T
    obs = np.flatnonzero(np.isfinite(y))
    Zb = np.zeros((len(obs), n * k))
    for i, t in enumerate(obs):
        Zb[i, t * k:(t + 1) * k] = Z[0]
    Cy = Zb @ C @ Zb.T
    G = C @ Zb.T
    mean = G @ np.linalg.solve(Cy, y[obs])
    cov = C - G @ np.linalg.solve(Cy, G.T)
    return mean.reshape(n, k), np.stack([cov[t * k:(t + 1) * k, t * k:(t + 1) * k] for t in range(n)])


def simulate_ss(ss, n, rng):
    k = ss.T.shape[0]
    a = np.linalg.cholesky(ss._initial_cov() + 1e-14 * np.eye(k)) @ rng.standard_normal(k)
    out = np.empty(n)
    for t in range(n):
        out[t] = np.atleast_2d(ss.Z)[0] @ a
        a = ss.T @ a + ss.R[:, 0] * np.sqrt(ss.Q[0, 0]) * rng.standard_normal()
    return out


CASES = {
    "MA(2) r=3": ([], [0.5, 0.3], 1.0),
    "ARMA(2,2) r=3": ([0.5, -0.2], [0.4, 0.3], 0.7),
    "ARMA(1,3) r=4": ([0.6], [0.3, 0.2, 0.1], 2.0),
    "AR(4) seasonal-lag r=4": ([0.2, 0.0, 0.0, 0.5], [], 1.0),
    "AR(1)+seasonal MA(4) r=5": ([0.5], [0.0, 0.0, 0.0, 0.6], 1.0),
    "non-invertible MA(1) theta=1 r=2": ([], [1.0], 1.0),
    "non-invertible MA(2) r=3": ([], [1.0, 1.0], 0.5),
    "tiny sigma2 r=3": ([0.5, -0.2], [0.4, 0.3], 1e-8),
}


@pytest.mark.parametrize("name,gaps", [(n, False) for n in CASES] + [(n, True) for n in CASES if n not in ("ARMA(1,3) r=4", "ARMA(2,2) r=3", "MA(2) r=3")])
def test_smoother_equals_exact_gaussian_conditional_mean_and_covariance(name, gaps):
    ar, ma, s2 = CASES[name]
    ss = arma_state_space(np.array(ar), np.array(ma), s2)
    rng = np.random.default_rng(sum(map(ord, name)))
    y = simulate_ss(ss, 36, rng)
    if gaps:
        y[rng.choice(np.arange(3, 33), 6, replace=False)] = np.nan
    sm = ss.smooth(y)
    mean, cov = dense_conditional(ss, y)
    scale = max(1.0, np.abs(mean).max())
    assert np.allclose(sm["smoothed_state"], mean, atol=1e-7 * scale, rtol=1e-6), (name, np.abs(sm["smoothed_state"] - mean).max())
    assert np.allclose(sm["smoothed_cov"], cov, atol=1e-7 * max(1.0, s2) * scale, rtol=1e-5), (name, np.abs(sm["smoothed_cov"] - cov).max())
    ok = np.isfinite(y)
    assert np.allclose(sm["smoothed_state"][ok, 0], y[ok], atol=1e-6 * scale)                           # noise-free observation: smoothed y equals y where observed


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 (smoother numerical accuracy with gaps): with interior missing observations and a state dimension of 3-4 the RTS gain uses pinv(P_pred, rcond=1e-12) on a predicted covariance "
                   "whose smallest eigenvalues are 1e-12..1e-8 of the largest, so rounding is amplified: the smoothed state differs from the exact Gaussian conditional mean (checked against a 40-digit mpmath "
                   "evaluation of the same conditioning) by up to 0.06 for ARMA(1,3), 2e-5 for ARMA(2,2), 5e-6 for MA(2), over 12 seeds, 6 gaps in 36 observations; the filter likelihood and the last filtered state are exact. "
                   "Fails under --runxfail on the 1e-6 tolerance.")
def test_pin_smoother_with_interior_gaps_is_exact_for_state_dimension_3_and_4():
    worst = 0.0
    for name in ("ARMA(1,3) r=4", "ARMA(2,2) r=3", "MA(2) r=3"):
        ar, ma, s2 = CASES[name]
        ss = arma_state_space(np.array(ar), np.array(ma), s2)
        for seed in range(12):
            rng = np.random.default_rng(seed)
            y = simulate_ss(ss, 36, rng)
            y[rng.choice(np.arange(3, 33), 6, replace=False)] = np.nan
            worst = max(worst, float(np.abs(ss.smooth(y)["smoothed_state"] - dense_conditional(ss, y)[0]).max()))
    assert worst < 1e-6, worst


def test_filter_with_interior_gaps_equals_exact_marginal_likelihood_of_the_observed_subset():
    ar, ma, s2 = [0.5, -0.2], [0.4, 0.3], 0.8
    ss = arma_state_space(np.array(ar), np.array(ma), s2)
    rng = np.random.default_rng(5)
    y = simulate_ss(ss, 60, rng)
    miss = rng.choice(np.arange(5, 55), 12, replace=False)
    y[miss] = np.nan
    obs = np.flatnonzero(np.isfinite(y))
    g = acov(np.array(ar), np.array(ma), s2, 60)
    S = g[np.abs(np.subtract.outer(obs, obs))]                                                         # Cov(y_s, y_t) = gamma(|s - t|) at the TRUE times
    from scipy import linalg
    c = np.linalg.cholesky(S)
    z = linalg.solve_triangular(c, y[obs], lower=True)
    ll = -0.5 * (len(obs) * np.log(2 * np.pi) + 2 * np.log(np.diag(c)).sum() + z @ z)
    assert ss.filter(y).loglik == pytest.approx(ll, abs=1e-8)


# ------------------------------------------------------------------------------------------------ refusals (judged against the row text)
def _ar1(n, rng, phi=0.5):
    e = rng.standard_normal(n + 100)
    x = np.zeros(n + 100)
    for t in range(1, n + 100):
        x[t] = phi * x[t - 1] + e[t]
    return x[100:]


def test_fit_arima_refuses_interior_gaps_but_trims_leading_and_trailing_nan_to_the_same_fit():
    rng = np.random.default_rng(1)
    ix = pd.date_range("2020-01-01", periods=200, freq="D")
    y = pd.Series(_ar1(200, rng), index=ix)
    gap = y.copy()
    gap.iloc[100] = np.nan
    with pytest.raises(ValueError, match="inside the sample"):
        fit_arima(gap, (1, 0, 0))
    padded = y.copy()
    padded.iloc[:3] = np.nan
    padded.iloc[-2:] = np.nan
    a, b = fit_arima(padded, (1, 0, 0)), fit_arima(y.iloc[3:-2], (1, 0, 0))
    assert a.loglik == pytest.approx(b.loglik, abs=1e-9)


def test_fit_arima_refuses_constant_and_constant_after_differencing_and_short_samples():
    ix = pd.date_range("2020-01-01", periods=50, freq="D")
    for bad, order in ((pd.Series(3.0, index=ix), (1, 0, 0)), (pd.Series(np.arange(50) * 0.5, index=ix), (1, 1, 0)), (pd.Series(np.arange(5.0)), (3, 0, 3))):
        with pytest.raises(ValueError):
            fit_arima(bad, order)


@pytest.mark.parametrize("fn", ["arima", "rolling", "garch", "var"])
def test_all_four_entry_points_refuse_a_descending_or_duplicated_datetime_index(fn):
    rng = np.random.default_rng(2)
    n = 700
    ix = pd.date_range("2018-01-01", periods=n, freq="D")
    s = pd.Series(rng.standard_normal(n) * 0.01, index=ix)
    run = {"arima": lambda x: fit_arima(x, (1, 0, 0)), "rolling": lambda x: rolling_forecasts(x, (1, 0, 0), min_train=300, refit_every=50),
           "garch": lambda x: fit_garch(x, "garch", "normal"), "var": lambda x: fit_var(pd.DataFrame({"a": x, "b": x.shift(1).fillna(0) + rng.standard_normal(len(x))}), 1)}[fn]
    run(s)                                                                                               # ascending is fine
    with pytest.raises(ValueError):
        run(s.iloc[::-1])
    dup = s.copy()
    dup.index = dup.index.where(np.arange(n) != 10, dup.index[9])
    with pytest.raises(ValueError):
        run(dup)
    sh = s.sample(frac=1.0, random_state=0)
    with pytest.raises(ValueError):
        run(sh)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 (ordering hardening): the strictly-increasing validator checks only a DatetimeIndex. A DESCENDING PeriodIndex (or an object index of date strings) is a calendar index too "
                   "but is accepted by fit_arima (checked), so position-as-time lets later periods inform earlier ones. Fails under --runxfail: no exception raised.")
def test_pin_period_index_descending_is_refused():
    rng = np.random.default_rng(3)
    ix = pd.period_range("2018-01", periods=300, freq="D")
    s = pd.Series(rng.standard_normal(300), index=ix[::-1])
    with pytest.raises(ValueError):
        fit_arima(s, (1, 0, 0))


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 (gap hardening): rolling_forecasts compresses interior NaN with dropna() and treats the survivors as consecutive days; the forecast stamped for date t+1 is then a forecast "
                   "for the NEXT OBSERVED row, not for the next calendar day, and no error or warning is raised (fit_arima refuses the same input). Fails under --runxfail: no exception raised.")
def test_pin_rolling_forecasts_refuses_interior_gaps_like_fit_arima():
    rng = np.random.default_rng(4)
    ix = pd.date_range("2019-01-01", periods=700, freq="D")
    s = pd.Series(rng.standard_normal(700), index=ix)
    s.iloc[400] = np.nan
    with pytest.raises(ValueError):
        rolling_forecasts(s, (1, 0, 0), min_train=300, refit_every=50)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.03 (gap hardening): fit_var drops any row with a NaN (data.dropna()) and then builds lags across the hole, so y_{t-1} for the row after a missing day is the value from two "
                   "days earlier, silently. fit_arima refuses interior gaps; fit_var does not. Fails under --runxfail: no exception raised.")
def test_pin_fit_var_refuses_interior_missing_rows():
    rng = np.random.default_rng(6)
    ix = pd.date_range("2019-01-01", periods=300, freq="D")
    d = pd.DataFrame(rng.standard_normal((300, 2)), index=ix, columns=["a", "b"])
    d.iloc[150, 0] = np.nan
    with pytest.raises(ValueError):
        fit_var(d, 1)
