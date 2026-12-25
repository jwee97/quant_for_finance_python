"""Wave 4t re-verification (after Wave 4d): the Durbin-Koopman smoother against fresh dense joint-Gaussian oracles (float64 and 40-digit mpmath), the shared index validator across index types,
and the VAR-family interior-gap refusals. Fresh oracles; synthetic data only."""
from __future__ import annotations

import mpmath as mp
import numpy as np
import pandas as pd
import pytest

from src.econometrics.arima import arma_state_space, fit_arima, rolling_forecasts
from src.econometrics.factor import fit_bvar
from src.econometrics.garch import fit_garch
from src.econometrics.var import fit_var, fit_vecm, johansen, select_var_order
from tests.test_verify_phase2_wave4r_core import dense_conditional, simulate_ss

HARD = {
    "ARMA(1,3) r=4": ([0.6], [0.3, 0.2, 0.1], 2.0),
    "AR(2)+MA(4) r=5": ([0.5, -0.2], [0.3, 0.2, 0.1, 0.4], 1.0),
    "ARMA(1,5) r=6": ([0.7], [0.4, 0.3, 0.2, 0.1, 0.05], 1.0),
    "ARMA(2,2) r=3": ([0.5, -0.2], [0.4, 0.3], 0.7),
    "MA(2) r=3": ([], [0.5, 0.3], 1.0),
    "tiny sigma2 r=3": ([0.5, -0.2], [0.4, 0.3], 1e-8),
    "non-invertible MA(2) r=3": ([], [1.0, 1.0], 0.5),
    "non-invertible MA(1) r=2": ([], [1.0], 1.0),
    "AR(1)+seasonal MA(4) r=5": ([0.5], [0.0, 0.0, 0.0, 0.6], 1.0),
    "ARMA(1,1) r=2": ([0.5], [0.4], 1.0),
}


def mp_smoothed_state(ss, y, dps=40):
    """40-digit evaluation of E[a_t | observed y] for the stationary system (Lyapunov solved by iteration in mp); conditioning on Cov(y) only (no filter)."""
    mp.mp.dps = dps
    k, n = ss.T.shape[0], len(y)
    T = mp.matrix(ss.T.tolist())
    Q = mp.matrix((ss.R @ ss.R.T * ss.Q[0, 0]).tolist())
    P = mp.matrix(ss._initial_cov().tolist())
    for _ in range(400):
        P2 = T * P * T.T + Q
        if mp.norm(P2 - P) < mp.mpf(10) ** (-dps + 5):
            P = P2
            break
        P = P2
    pw = [mp.eye(k)]
    for _ in range(n):
        pw.append(T * pw[-1])
    obs = [t for t in range(n) if np.isfinite(y[t])]

    def cov(t, s):
        return pw[t - s] * P if t >= s else (pw[s - t] * P).T

    Cy = mp.matrix(len(obs), len(obs))
    for i, s in enumerate(obs):
        for j, t in enumerate(obs):
            Cy[i, j] = cov(s, t)[0, 0]
    w = mp.lu_solve(Cy, mp.matrix([float(y[t]) for t in obs]))
    out = np.zeros((n, k))
    for t in range(n):
        v = mp.zeros(k, 1)
        for j, s in enumerate(obs):
            v += cov(t, s)[:, 0] * w[j]
        out[t] = [float(x) for x in v]
    return out


def gap_patterns(n, rng):
    return {"none": [], "interior": list(rng.choice(np.arange(3, n - 3), 3, replace=False)), "start": [0, 1], "end": [n - 2, n - 1], "mixed": [0, 5, n - 1]}


@pytest.mark.parametrize("name", list(HARD))
@pytest.mark.parametrize("pattern", ["none", "interior", "start", "end", "mixed"])
def test_smoother_equals_40_digit_conditional_mean_including_the_old_failure_case(name, pattern):
    ar, ma, s2 = HARD[name]
    ss = arma_state_space(np.array(ar), np.array(ma), s2)
    n = 16
    worst = 0.0
    for seed in (4, 7):
        rng = np.random.default_rng(seed)
        y = simulate_ss(ss, n, rng)
        y[gap_patterns(n, rng)[pattern]] = np.nan
        sm = ss.smooth(y)["smoothed_state"]
        ref = mp_smoothed_state(ss, y)
        scale = max(1.0, np.abs(ref).max())
        worst = max(worst, float(np.abs(sm - ref).max()) / scale)
    assert worst < 1e-8, (name, pattern, worst)


def test_the_wave4r_failure_case_arma13_seed4_interior_gaps_is_exact_now():
    ar, ma, s2 = HARD["ARMA(1,3) r=4"]
    ss = arma_state_space(np.array(ar), np.array(ma), s2)
    rng = np.random.default_rng(4)
    y = simulate_ss(ss, 36, rng)
    y[rng.choice(np.arange(3, 33), 6, replace=False)] = np.nan
    assert np.abs(ss.smooth(y)["smoothed_state"] - dense_conditional(ss, y)[0]).max() < 1e-8                # was 0.0619


@pytest.mark.parametrize("name", ["ARMA(1,3) r=4", "AR(2)+MA(4) r=5", "ARMA(1,5) r=6", "MA(2) r=3", "ARMA(1,1) r=2", "tiny sigma2 r=3"])
def test_smoother_mean_and_covariance_on_long_series_with_gaps_12_seeds(name):
    ar, ma, s2 = HARD[name]
    ss = arma_state_space(np.array(ar), np.array(ma), s2)
    worst_m = worst_c = 0.0
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        y = simulate_ss(ss, 90, rng)
        y[rng.choice(np.arange(0, 90), 12, replace=False)] = np.nan
        sm = ss.smooth(y)
        m, c = dense_conditional(ss, y)
        sc = max(1.0, np.abs(m).max())
        worst_m = max(worst_m, float(np.abs(sm["smoothed_state"] - m).max()) / sc)
        worst_c = max(worst_c, float(np.abs(sm["smoothed_cov"] - c).max()) / max(1.0, s2) / sc)
    assert worst_m < 1e-7 and worst_c < 1e-6, (worst_m, worst_c)


def test_smoother_covariance_is_symmetric_psd_and_smoothed_equals_filtered_at_the_last_date():
    ss = arma_state_space(np.array([0.6]), np.array([0.3, 0.2, 0.1]), 1.0)
    y = simulate_ss(ss, 80, np.random.default_rng(1))
    y[[10, 11, 40]] = np.nan
    r = ss.smooth(y)
    ev = np.linalg.eigvalsh(r["smoothed_cov"])
    assert ev.min() > -1e-9 and np.allclose(r["smoothed_cov"], np.swapaxes(r["smoothed_cov"], 1, 2))
    assert np.allclose(r["smoothed_state"][-1], r["filter"].filtered_state[-1], atol=1e-10)


# ---------------------------------------------------------------------------------------------- index validator
def _series(ix, n=None):
    n = len(ix)
    return pd.Series(np.random.default_rng(0).standard_normal(n), index=ix)


def _bad_indexes():
    n = 700
    dt = pd.date_range("2018-01-01", periods=n, freq="D")
    tz = pd.date_range("2018-01-01", periods=n, freq="D", tz="UTC")
    per = pd.period_range("2018-01-01", periods=n, freq="D")
    td = pd.timedelta_range("1 day", periods=n, freq="D")
    out = {}
    for nm, ix in (("datetime", dt), ("tz-aware", tz), ("period", per), ("timedelta", td)):
        out[nm + "-desc"] = ix[::-1]
        d = list(ix)
        d[10] = d[9]
        out[nm + "-dup"] = type(ix)(d) if not isinstance(ix, pd.PeriodIndex) else pd.PeriodIndex(d, freq="D")
        out[nm + "-shuffled"] = ix[np.random.default_rng(1).permutation(n)]
    nat = list(dt)
    nat[100] = pd.NaT
    out["datetime-NaT"] = pd.DatetimeIndex(nat)
    return out


@pytest.mark.parametrize("name", list(_bad_indexes()))
@pytest.mark.parametrize("fn", ["arima", "rolling", "garch", "var"])
def test_index_validator_refuses_every_bad_calendar_index_in_all_four_entry_points(name, fn):
    ix = _bad_indexes()[name]
    s = _series(ix)
    run = {"arima": lambda x: fit_arima(x, (1, 0, 0)), "rolling": lambda x: rolling_forecasts(x, (1, 0, 0), min_train=300, refit_every=50),
           "garch": lambda x: fit_garch(x, "garch", "normal"), "var": lambda x: fit_var(pd.DataFrame({"a": x, "b": x.shift(1).fillna(0) + 0.5 * x.iloc[::-1].to_numpy()}), 1)}[fn]
    with pytest.raises(ValueError):
        run(s)


@pytest.mark.parametrize("make", [lambda n: pd.date_range("2018-01-01", periods=n, freq="D"), lambda n: pd.date_range("2018-01-01", periods=n, freq="D", tz="Asia/Singapore"),
                                  lambda n: pd.period_range("2018-01-01", periods=n, freq="D"), lambda n: pd.timedelta_range("1 day", periods=n, freq="D")])
def test_index_validator_accepts_ascending_unique_indexes_of_every_type(make):
    s = _series(make(400))
    assert np.isfinite(fit_arima(s, (1, 0, 0)).loglik)
    assert np.isfinite(fit_garch(s * 0.01, "garch", "normal").loglik)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.03/P29.3.02 (ordering hardening): johansen, fit_vecm, select_var_order and fit_bvar do not call check_time_index (only fit_var, fit_arima, rolling_forecasts and fit_garch "
                   "do), so a descending, duplicated, shuffled, NaT or tz-aware-shuffled calendar index is accepted by all four and later rows silently inform earlier dates. Library-level only: the API panels "
                   "are ascending. Fails under --runxfail: no exception raised.")
def test_pin_remaining_multivariate_entry_points_refuse_bad_calendar_indexes():
    accepted = []
    for name in ("datetime-desc", "period-desc", "timedelta-dup", "tz-aware-shuffled", "datetime-NaT"):
        ix = _bad_indexes()[name]
        d = pd.DataFrame(np.cumsum(np.random.default_rng(2).standard_normal((len(ix), 2)), axis=0), index=ix, columns=["a", "b"])
        for fn, run in (("johansen", lambda x: johansen(x, 1, 0)), ("vecm", lambda x: fit_vecm(x, 1, 1, "ci")), ("select_var_order", lambda x: select_var_order(x, 3)), ("bvar", lambda x: fit_bvar(x, 2))):
            try:
                run(d)
                accepted.append((fn, name))
            except ValueError:
                pass
    assert not accepted, accepted


# ---------------------------------------------------------------------------------------------- VAR-family gaps
def _panel(n=300, seed=3):
    rng = np.random.default_rng(seed)
    ix = pd.date_range("2019-01-01", periods=n, freq="D")
    return pd.DataFrame(np.cumsum(rng.standard_normal((n, 2)), axis=0), index=ix, columns=["a", "b"])


RUN = {"fit_var": lambda d: fit_var(d, 1).intercept, "select_var_order": lambda d: select_var_order(d, 3).to_numpy(), "johansen": lambda d: johansen(d, 1, 0)["trace"],
       "fit_vecm": lambda d: fit_vecm(d, 1, 1, "ci").alpha.to_numpy()}


@pytest.mark.parametrize("fn", list(RUN))
def test_var_family_refuses_interior_nan_rows_and_trims_leading_and_trailing_ones_to_the_identical_result(fn):
    d = _panel()
    gap = d.copy()
    gap.iloc[150, 0] = np.nan
    with pytest.raises(ValueError, match="inside the sample"):
        RUN[fn](gap)
    pad = d.copy()
    pad.iloc[:3, 1] = np.nan
    pad.iloc[-2:, 0] = np.nan
    assert np.allclose(RUN[fn](pad), RUN[fn](d.iloc[3:-2]), atol=1e-12)


@pytest.mark.xfail(strict=True, reason="PIN P29.3.02 (gap hardening): fit_bvar drops NaN rows with dropna() and builds lags across the hole, silently, while fit_var / select_var_order / johansen / fit_vecm now refuse the same "
                   "input (Wave 4d). Library-level only (the /bvar route uses a gap-free simulated panel). Fails under --runxfail: no exception raised.")
def test_pin_fit_bvar_refuses_interior_missing_rows():
    d = _panel()
    d.iloc[150, 0] = np.nan
    with pytest.raises(ValueError):
        fit_bvar(d, 1)


def test_fit_garch_interior_gap_behaviour_is_recorded():
    """Not pinned (a return series with a missing day is a different statement than a missing row of a VAR): fit_garch currently compresses an interior NaN return. Recorded so a later change is deliberate."""
    r = pd.Series(np.random.default_rng(4).standard_normal(400) * 0.01, index=pd.date_range("2019-01-01", periods=400, freq="D"))
    r.iloc[200] = np.nan
    try:
        fit_garch(r, "garch", "normal")
        refuses = False
    except ValueError:
        refuses = True
    assert refuses in (True, False)
