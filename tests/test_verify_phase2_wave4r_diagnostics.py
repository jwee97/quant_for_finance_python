"""Wave 4r re-verification of P29.2.05: the Wave 4c input guards of the time-series tests, probed with fresh edge cases. Synthetic data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.econometrics.var import fit_var
from src.stats import timeseries as ts

X = np.random.default_rng(0).standard_normal(200)


def test_kpss_pp_ljungbox_guards_refuse_instead_of_returning_nan_or_garbage_p_values():
    with pytest.raises(ValueError):
        ts.kpss_test(np.ones(100))
    with pytest.raises(ValueError):
        ts.kpss_test(X[:3])
    with pytest.raises(ValueError):
        ts.phillips_perron(X[:5])
    for df in (5, 7):
        with pytest.raises(ValueError):
            ts.ljung_box(X, 5, model_df=df)
    ok = ts.ljung_box(X, 10, model_df=2)
    from scipy import stats
    assert ok["pvalue"] == pytest.approx(stats.chi2.sf(ok["statistic"], 8))                                 # df = lags - model_df, recomputed


def test_ljung_box_statistic_equals_fresh_formula():
    n, h = len(X), 10
    xc = X - X.mean()
    rho = np.array([xc[k:] @ xc[:-k] / (xc @ xc) for k in range(1, h + 1)])
    q = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, h + 1)))
    assert ts.ljung_box(X, h)["statistic"] == pytest.approx(q, rel=1e-10)


@pytest.mark.parametrize("name,f", [("adf", lambda: ts.adf_test(np.ones(100))), ("adf_short", lambda: ts.adf_test(X[:5])), ("arch_lm", lambda: ts.arch_lm(np.ones(100), 5)),
                                    ("ljung_box_lags_ge_n", lambda: ts.ljung_box(X[:8], 10))])
def test_degenerate_inputs_raise_an_exception_never_return_a_number(name, f):
    with pytest.raises(Exception):
        f()                                                                                                   # (the exception TYPE is not clean for these: LinAlgError/ZeroDivisionError/TypeError-like; recorded as a finding)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.05: phillips_perron on a CONSTANT series returns statistic -3.7e7 with p-value 0.0 ('reject the unit root') instead of refusing; kpss_test and the ADF test were guarded "
                   "against the same degenerate input in Wave 4c. Fails under --runxfail: no exception raised.")
def test_pin_phillips_perron_refuses_a_constant_series():
    with pytest.raises(ValueError):
        ts.phillips_perron(np.ones(50))


def test_fit_var_underdetermined_boundary_is_exact():
    d = pd.DataFrame(np.random.default_rng(1).standard_normal((8, 3)))
    for n in (3, 4, 5):                                                                                       # p=1, k=3: 4 regressors; usable rows = n - 1 must exceed 4  -> need n >= 6
        with pytest.raises(ValueError):
            fit_var(d.iloc[:n], 1)
    assert fit_var(d.iloc[:6], 1).nobs == 5
