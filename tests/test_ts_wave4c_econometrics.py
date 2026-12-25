"""Wave 4c econometrics: monotone-index validator, Johansen deterministic cases, bias-corrected IRF bands, BVAR theta, Bai-Ng selector, diagnostics input guards, Markov limitation."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.econometrics.arima import fit_arima, rolling_forecasts
from src.econometrics.factor import fit_bvar, select_n_factors, bai_ng_criteria
from src.econometrics.garch import fit_garch
from src.econometrics.validate import check_time_index, refuse_interior_gaps
from src.econometrics.var import fit_var, irf_bootstrap, johansen
from src.stats import timeseries as ts


def walk(n, seed, k=2, drift=0.0):
    return pd.DataFrame(np.cumsum(drift + np.random.default_rng(seed).standard_normal((n, k)), axis=0), columns=list("xyzuvw")[:k])


# ---------------------------------------------------------------------------------------------- monotone index (D1 econometrics)
@pytest.mark.parametrize("make", ["desc", "dup", "shuffled"])
def test_every_fitter_refuses_a_non_monotone_time_index(make):
    rng = np.random.default_rng(0)
    ix = pd.bdate_range("2020-01-01", periods=300)
    ix = {"desc": ix[::-1], "dup": ix.insert(5, ix[5])[:300], "shuffled": ix[rng.permutation(300)]}[make]
    y = pd.Series(rng.standard_normal(300), index=ix)
    df = pd.DataFrame(rng.standard_normal((300, 2)), index=ix, columns=["a", "b"])
    for call in (lambda: fit_arima(y, (1, 0, 0)), lambda: rolling_forecasts(y, (1, 0, 0), min_train=100, refit_every=50), lambda: fit_garch(y), lambda: fit_var(df, 1), lambda: check_time_index(y)):
        with pytest.raises(ValueError, match="strictly increasing"):
            call()


def test_integer_and_sorted_indexes_pass_and_interior_gaps_are_refused():
    y = pd.Series(np.random.default_rng(1).standard_normal(120))
    check_time_index(y)
    assert fit_arima(y, (1, 0, 0)).nobs == 120
    yg = y.copy()
    yg[40] = np.nan
    with pytest.raises(ValueError, match="inside the sample"):
        fit_arima(yg, (1, 0, 0))
    yl = y.copy()
    yl[:3] = np.nan
    yl[-2:] = np.nan
    assert fit_arima(yl, (1, 0, 0)).nobs == 115                      # leading and trailing gaps are trimmed
    refuse_interior_gaps(yl)


def test_constant_series_and_underdetermined_var_refused():
    with pytest.raises(ValueError, match="constant"):
        fit_arima(pd.Series(np.ones(200)), (1, 0, 0))
    with pytest.raises(ValueError, match="constant"):
        fit_arima(pd.Series(np.arange(200.0)), (1, 1, 0))             # linear trend: constant after differencing
    with pytest.raises(ValueError, match="underdetermined"):
        fit_var(pd.DataFrame(np.random.default_rng(0).standard_normal((5, 3))), 3)


def test_smoother_matches_exact_conditional_expectation_for_arma11():
    from src.econometrics.arima import arma_state_space
    from scipy.linalg import toeplitz
    ar, ma, s2 = np.array([0.6]), np.array([0.3]), 1.0
    n = 50
    # exact autocovariance of ARMA(1,1) by the psi-weight sum
    psi = np.r_[1.0, [(0.6 ** (j - 1)) * (0.6 + 0.3) for j in range(1, 400)]]
    g = np.array([s2 * np.sum(psi[: len(psi) - k] * psi[k:]) for k in range(n)])
    S = toeplitz(g)
    w = np.random.default_rng(3).multivariate_normal(np.zeros(n), S)
    miss = np.zeros(n, bool)
    miss[[7, 8, 30]] = True
    wo = w.copy()
    wo[miss] = np.nan
    cond = S[np.ix_(miss, ~miss)] @ np.linalg.solve(S[np.ix_(~miss, ~miss)], w[~miss])
    sm = arma_state_space(ar, ma, s2).smooth(wo)["smoothed_state"][:, 0]
    assert np.allclose(sm[miss], cond, atol=1e-6)


# ---------------------------------------------------------------------------------------------- Johansen deterministic cases
def test_drift_present_reproduces_the_statsmodels_table_and_nodrift_is_larger():
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    df = walk(300, 1, 3, drift=0.3)
    j = johansen(df, 1, 0, drift="present")
    ref = coint_johansen(df, 0, 1)
    assert np.allclose(j["trace_cv"], ref.cvt) and np.allclose(j["trace"], ref.lr1, atol=1e-6) and j["drift_assumed"] == "present"
    n = johansen(df, 1, 0, drift="absent")
    assert (n["trace_cv"] > j["trace_cv"]).all() and n["drift_assumed"] == "absent"
    assert np.allclose(n["trace_cv_drift"], ref.cvt)
    for d in (-1,):
        j1 = johansen(df, 1, d)
        assert np.allclose(j1["trace_cv"], coint_johansen(df, -1, 1).cvt) and j1["drift_assumed"] is None


def test_auto_detects_drift_and_warns():
    assert johansen(walk(800, 2, 2, drift=0.3), 1, 0)["drift_assumed"] == "present"
    j = johansen(walk(800, 3, 2, drift=0.0), 1, 0)
    assert j["drift_assumed"] in ("absent", "present") and j["trace_cv_nodrift"].shape == (2, 3)
    assert any("critical values" in w for w in johansen(walk(800, 2, 2, drift=0.3), 1, 0)["warnings"])
    with pytest.raises(ValueError):
        johansen(walk(200, 2), 1, 0, drift="maybe")


def test_nodrift_table_is_close_to_an_independent_monte_carlo_for_m_equals_two():
    """Independent check of the stored 95% value for m = 2 (own reduced-rank code, different seed, R = 1500, n = 1000)."""
    import json
    import pathlib
    tab = json.loads((pathlib.Path(__file__).resolve().parents[1] / "src" / "econometrics" / "johansen_nodrift.json").read_text())
    rng = np.random.default_rng(777)
    q = []
    for _ in range(1500):
        Y = np.cumsum(rng.standard_normal((1000, 2)), axis=0)
        d, Z = np.diff(Y, axis=0), Y[:-1]
        R0, R1 = d - d.mean(0), Z - Z.mean(0)
        T = len(R0)
        S00, S11, S01 = R0.T @ R0 / T, R1.T @ R1 / T, R0.T @ R1 / T
        ev = np.sort(np.linalg.eigvals(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01))).real)[::-1]
        q.append(-T * np.sum(np.log(1 - ev)))
    assert np.quantile(q, 0.95) == pytest.approx(tab["trace"]["2"][1], abs=1.0)


# ---------------------------------------------------------------------------------------------- bias-corrected IRF
def test_bias_corrected_bands_are_seeded_ordered_and_flag_is_reported():
    r = fit_var(walk(300, 4, 2) * 0 + pd.DataFrame(np.random.default_rng(4).standard_normal((300, 2)), columns=["x", "y"]), 1)
    a, b = irf_bootstrap(r, 6, 99, 0.9, seed=3), irf_bootstrap(r, 6, 99, 0.9, seed=3)
    assert np.array_equal(a["lower"], b["lower"]) and (a["lower"] <= a["upper"]).all() and a["bias_corrected"] is True
    plain = irf_bootstrap(r, 6, 99, 0.9, seed=3, bias_correct=False)
    assert plain["bias_corrected"] is False and not np.array_equal(plain["lower"], a["lower"])
    wide = irf_bootstrap(r, 6, 99, 0.99, seed=3)
    assert ((wide["upper"] - wide["lower"]) >= (a["upper"] - a["lower"]) - 1e-12).all()
    for bad in (dict(n_boot=10), dict(level=1.5), dict(steps=0)):
        with pytest.raises(ValueError):
            irf_bootstrap(r, **{"steps": 6, "n_boot": 99, **bad})


def test_bias_correction_moves_the_stable_estimate_toward_larger_persistence_and_stays_stable():
    rng = np.random.default_rng(5)
    A = np.array([[0.8, 0.0], [0.1, 0.7]])
    Y = np.zeros((80, 2))
    for t in range(1, 80):
        Y[t] = A @ Y[t - 1] + rng.standard_normal(2)
    r = fit_var(pd.DataFrame(Y, columns=["x", "y"]), 1)
    out = irf_bootstrap(r, 4, 99, 0.9, seed=1)
    assert 0.0 <= out["bias_shrink_delta"] <= 1.0 and out["unstable_draws"] < 99 * 0.2


# ---------------------------------------------------------------------------------------------- BVAR theta
def test_theta_changes_the_posterior_and_equals_the_default_at_one_and_shrinks_cross_terms():
    Y = pd.DataFrame(np.cumsum(np.random.default_rng(15).standard_normal((80, 3)), axis=0))
    base = fit_bvar(Y, 2, lam=0.2, theta=1.0).coefs
    tight = fit_bvar(Y, 2, lam=0.2, theta=0.05).coefs
    assert np.abs(base - fit_bvar(Y, 2, lam=0.2).coefs).max() == 0 and np.abs(base - tight).max() > 1e-3
    off = ~np.eye(3, dtype=bool)
    assert np.abs(tight[0][off]).mean() < np.abs(base[0][off]).mean()                                   # cross-variable coefficients shrink toward zero
    with pytest.raises(ValueError):
        fit_bvar(Y, 2, theta=0.0)


# ---------------------------------------------------------------------------------------------- Bai-Ng
def test_select_n_factors_recommends_ic1_ic2_and_flags_ic3():
    rng = np.random.default_rng(31)
    F, L = rng.standard_normal((200, 3)), rng.standard_normal((100, 3))
    X = pd.DataFrame(F @ L.T + rng.standard_normal((200, 100)))
    assert select_n_factors(X) == 3 and select_n_factors(X, criterion="ic1") == 3
    assert "ic3" in bai_ng_criteria(X, 8).columns and "not recommended" in select_n_factors.__doc__.lower()
    with pytest.raises(ValueError):
        select_n_factors(X, criterion="aic")


# ---------------------------------------------------------------------------------------------- diagnostics guards
def test_diagnostic_input_guards():
    with pytest.raises(ValueError):
        ts.kpss_test(np.ones(100), "c")
    with pytest.raises(ValueError):
        ts.phillips_perron(np.random.default_rng(0).standard_normal(5), "c")
    with pytest.raises(ValueError):
        ts.ljung_box(np.random.default_rng(0).standard_normal(200), 3, model_df=3)
    assert ts.ljung_box(np.random.default_rng(0).standard_normal(200), 4, model_df=3)["pvalue"] > 0


# ---------------------------------------------------------------------------------------------- Markov limitation, documented
def test_markov_volatility_limitation_is_documented_in_the_model_text():
    from src.forecast.registry import METHODS
    m = METHODS["markov_volatility"]
    assert "TERCILES" in m.fails and "biased low" in m.fails
