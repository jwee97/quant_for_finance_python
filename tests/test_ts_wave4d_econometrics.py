"""Wave 4d: smoother exactness with gaps up to state dimension 5, descending Period/Timedelta indices, interior-gap refusal in the multivariate fitters, constant-series refusal in Phillips-Perron.
The oracle of the smoother is the dense joint-Gaussian conditional mean of the verifier's helper (a different computation from the recursion under test)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.econometrics import var as ev
from src.econometrics.arima import arma_state_space, fit_arima, rolling_forecasts
from src.stats import timeseries as ts
from tests.test_verify_phase2_wave4r_core import dense_conditional, simulate_ss


@pytest.mark.parametrize("ar,ma,s2", [([0.5], [0.4, 0.3, 0.2, 0.1], 1.0), ([0.6, -0.2], [0.3, 0.2, 0.1], 0.5), ([0.3], [0.5, 0.25, 0.1], 2.0), ([0.9], [0.8, 0.6, 0.4], 1e-4)])
def test_smoother_with_gaps_matches_the_dense_conditional_mean_for_state_dimension_up_to_5(ar, ma, s2):
    ss = arma_state_space(np.array(ar), np.array(ma), s2)
    assert ss.k >= 4
    worst_m = worst_c = 0.0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        y = simulate_ss(ss, 40, rng)
        y[rng.choice(np.arange(3, 37), 8, replace=False)] = np.nan
        sm = ss.smooth(y)
        mean, cov = dense_conditional(ss, y)
        scale = max(1.0, np.abs(mean).max(), np.sqrt(s2))
        worst_m = max(worst_m, float(np.abs(sm["smoothed_state"] - mean).max()) / scale)
        worst_c = max(worst_c, float(np.abs(sm["smoothed_cov"] - cov).max()) / max(1.0, s2))
    assert worst_m < 1e-8 and worst_c < 1e-8, (worst_m, worst_c)


def test_smoother_handles_a_run_of_missing_values_at_the_start_and_end_and_all_missing_rows():
    ss = arma_state_space(np.array([0.5]), np.array([0.4, 0.3]), 1.0)
    rng = np.random.default_rng(1)
    y = simulate_ss(ss, 30, rng)
    y[:4] = np.nan
    y[-3:] = np.nan
    sm = ss.smooth(y)
    mean, _ = dense_conditional(ss, y)
    assert np.allclose(sm["smoothed_state"], mean, atol=1e-8)


@pytest.mark.parametrize("make", [lambda n: pd.period_range("2018-01-01", periods=n, freq="D"), lambda n: pd.timedelta_range("1D", periods=n, freq="D")])
def test_descending_period_and_timedelta_indices_are_refused_by_every_fitter(make):
    rng = np.random.default_rng(3)
    ix = make(400)
    s = pd.Series(rng.standard_normal(400), index=ix)
    fit_arima(s, (1, 0, 0))
    for bad in (s.iloc[::-1], s.sample(frac=1.0, random_state=0)):
        with pytest.raises(ValueError):
            fit_arima(bad, (1, 0, 0))
        with pytest.raises(ValueError):
            rolling_forecasts(bad, (1, 0, 0), min_train=300, refit_every=20)
        with pytest.raises(ValueError):
            ev.fit_var(pd.DataFrame({"a": bad, "b": bad.shift(1).fillna(0)}), 1)


def test_multivariate_fitters_refuse_interior_missing_rows_but_trim_edges():
    rng = np.random.default_rng(2)
    ix = pd.date_range("2019-01-01", periods=300, freq="D")
    d = pd.DataFrame(rng.standard_normal((300, 2)).cumsum(axis=0), index=ix, columns=["a", "b"])
    gap = d.copy()
    gap.iloc[100, 1] = np.nan
    for f in (lambda x: ev.fit_var(x, 1), lambda x: ev.select_var_order(x, 3), lambda x: ev.johansen(x), lambda x: ev.fit_vecm(x, 1, 1)):
        with pytest.raises(ValueError, match="inside the sample"):
            f(gap)
    padded = d.copy()
    padded.iloc[:3] = np.nan
    padded.iloc[-2:] = np.nan
    assert ev.fit_var(padded, 1).loglik == pytest.approx(ev.fit_var(d.iloc[3:-2], 1).loglik, abs=1e-9)


def test_phillips_perron_refuses_constant_series_and_still_runs_a_normal_one():
    with pytest.raises(ValueError, match="non-constant"):
        ts.phillips_perron(np.ones(60))
    with pytest.raises(ValueError):
        ts.phillips_perron(np.full(60, 3.7))
    assert np.isfinite(ts.phillips_perron(np.cumsum(np.random.default_rng(0).standard_normal(200))).statistic)
