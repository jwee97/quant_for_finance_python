"""Wave 4z INDEPENDENT verification, P29.2.02: the ARIMA ML fit against statsmodels' optimum on series generated here (not the wave 4e / 4y series).
The likelihood function is exact (it equals statsmodels' at the same parameters to 5e-13, tests/test_verify_phase2_wave4z_oracle.py), but ``fit_arima`` (BFGS from two starts, ``src/econometrics/arima.py``)
can stop at a worse local optimum on plain, moderately parameterised ARMA data: in a sweep of 120 fresh series (ARMA(1,1), (2,1), (2,2), (3,1), n = 300) 3 fits ended 0.29, 3.79 and 4.65 log-likelihood
units below the optimum that statsmodels' L-BFGS and Nelder-Mead both reach, with an MA root at 0.99998 or an AR root near -0.97. The criterion asks 'likelihood and parameters match statsmodels to stated tolerance'.
Strict xfail pins: they fail under --runxfail until the optimiser is fixed (more starts / a polish from the statsmodels-style starting values, or a Nelder-Mead polish like the state-space fit has)."""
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
    return pd.Series(lfilter(np.r_[1.0, ma], np.r_[1.0, -np.asarray(ar)], e)[300:] + mu, index=pd.bdate_range("2013-01-01", periods=n))


def _gap(y, p, q):
    r = fit_arima(y, (p, 0, q))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(y.to_numpy(), order=(p, 0, q), trend="c").fit(disp=0, method="lbfgs", maxiter=2000)
    return res.llf - r.loglik, r, res


@pytest.mark.parametrize("p,q,ar,ma,seed", [(2, 2, [.5, -.25], [.4, .2], 70000), (3, 1, [.4, .1, -.2], [.3], 70002), (3, 1, [.4, .1, -.2], [.3], 9203)])
@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 backend/numerical: fit_arima stops at a local optimum 0.3 to 4.7 log-likelihood units below the optimum statsmodels' L-BFGS (and Nelder-Mead) reach on these plain ARMA(2,2)/(3,1) series "
                                         "(n 300-400, seeds 70000, 70002, 9203; 3 of 120 fresh fits). Fails under --runxfail.")
def test_pin_fit_arima_reaches_the_statsmodels_optimum_on_fresh_arma_series(p, q, ar, ma, seed):
    mu = 2.0
    y = sim(ar, ma, 400 if seed == 9203 else 300, seed, mu)
    gap, r, res = _gap(y, p, q)
    assert gap < 1e-3, (gap, r.ar, r.ma, res.arparams, res.maparams)
