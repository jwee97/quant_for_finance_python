"""Wave 4aa: fit_arima reaches the optimum an independent optimiser reaches (P29.2.02 numerical layer), fit diagnostics, DFM typed errors, a reachable replication budget and
no overflow warning in the structural optimiser. Synthetic data only.

The sweep here is a light version (12 fits) of the offline measurement in tracking/updates/fix_phase2_wave4aa.json (320 fresh ARMA(p, q), p, q <= 3, one in three with roots
up to 0.999 in modulus). The reference is the best log-likelihood over statsmodels SARIMAX L-BFGS and a Nelder-Mead polish from its optimum; the stated tolerance is 1e-6 log-likelihood
units (the production fit may be better, never worse by more than that)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from src.econometrics import arima as A
from src.econometrics import factor as FA
from src.econometrics import statespace as S
from src.webapp.api import ApiError
from src.webapp.tsresearch_api import TsResearchApi
import src.webapp.tsresearch_factor as TF

CASES = [(1, 1, [.9], [-.8], 3), (2, 2, [.5, -.25], [.4, .2], 70000), (3, 1, [.4, .1, -.2], [.3], 70002), (3, 1, [.4, .1, -.2], [.3], 9203),
         (2, 1, [1.2, -.5], [.6], 11), (1, 2, [.98], [.3, .2], 12), (0, 2, [], [.5, .4], 13), (2, 0, [.6, .3], [], 14), (1, 1, [.5], [.5], 15),
         (2, 2, [1.1, -.4], [-.3, .3], 16), (3, 0, [.5, -.2, .1], [], 17), (0, 3, [], [.5, .3, .2], 18)]


def _series(ar, ma, n, seed):
    e = np.random.default_rng(seed).standard_normal(n + 200)
    y = signal.lfilter(np.r_[1.0, ma], np.r_[1.0, -np.asarray(ar, float)], e)[200:] + 2.0
    return pd.Series(y, index=pd.date_range("2000-01-03", periods=n, freq="B"))


def _reference(y, p, q):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    m = SARIMAX(y.to_numpy(), order=(p, 0, q), trend="c")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = m.fit(method="lbfgs", maxiter=2000, disp=0)
        b = m.fit(start_params=a.params, method="nm", maxiter=4000, maxfun=8000, disp=0)
    return max(a.llf, b.llf)


@pytest.mark.parametrize("p,q,ar,ma,seed", CASES)
def test_fit_arima_is_never_below_the_independent_optimum(p, q, ar, ma, seed):
    y = _series(ar, ma, 300, seed)
    r = A.fit_arima(y, (p, 0, q), "c")
    assert _reference(y, p, q) - r.loglik < 1e-6


def test_fit_info_reports_the_winning_start_and_convergence_and_the_roots_stay_inside_the_unit_circle():
    r = A.fit_arima(_series([.5, -.25], [.4, .2], 300, 70000), (2, 0, 2), "c")
    info = r.fit_info
    assert info["winning_start"] and info["n_starts"] >= 4 and info["function_evaluations"] > 0 and isinstance(info["converged"], bool)
    assert info["max_ar_root_modulus_inverse"] < 1.0 and info["max_ma_root_modulus_inverse"] <= 1.0 + 1e-9


def test_starting_values_are_stationary_and_invertible_in_the_unconstrained_space():
    y = _series([.5, -.25], [.4, .2], 300, 5).to_numpy()
    for name, th in A._starting_values(y, 2, 2, True):
        mu, ar, ma, s2 = A._unpack(th, 2, 2, True)
        assert A._max_inv_root(ar) < 1 and A._max_inv_root(-ma) < 1 and s2 > 0, name
    assert {n for n, _ in A._starting_values(y, 2, 2, True)} >= {"zeros", "shifted", "hannan_rissanen", "long_ar_yule_walker"}


def test_a_white_noise_fit_is_unchanged_and_has_fit_info():
    y = pd.Series(np.random.default_rng(1).standard_normal(200), index=pd.date_range("2000-01-03", periods=200, freq="B"))
    r = A.fit_arima(y, (0, 0, 0), "c")
    assert abs(r.mean - y.mean()) < 1e-4 and abs(r.sigma2 - y.var(ddof=0)) < 1e-4 and r.fit_info["n_starts"] == 2


def test_dynamic_factor_library_refuses_as_many_factors_as_series_with_a_typed_error():
    X = pd.DataFrame(np.random.default_rng(2).standard_normal((120, 4)), index=pd.date_range("2000-01-03", periods=120, freq="B"))
    for k in (4, 5, 9):
        with pytest.raises(ValueError, match="smaller than the number of series"):
            FA.fit_dynamic_factor(X, k)
    assert FA.fit_dynamic_factor(X, 3).n_factors == 3


def test_replication_budget_is_reachable_and_refuses_the_measured_slow_request():
    assert TF.MAX_REP_COST <= 2e7
    biggest = max(50 * N * T * min(N, T) for N in range(10, 301) for T in range(80, 601) if N ** 3 * T <= TF.MAX_FILTER_COST)
    assert biggest > TF.MAX_REP_COST, "the replication budget must bind somewhere inside the other caps"
    with pytest.raises(ApiError, match="compute budget"):
        TsResearchApi().post_routes()["/api/tsresearch/dfm"]({"n_series": 50, "n": 480, "replications": 50, "kmax": 5})


def test_structural_optimiser_emits_no_overflow_warning():
    y = pd.Series(np.cumsum(np.random.default_rng(3).standard_normal(200)), index=pd.date_range("2000-01-03", periods=200, freq="B"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        S.local_linear_trend(y)
