"""Wave 4u independent verification of P29.2.02 (ARIMA / state space), P29.2.03 (VAR / VECM / Johansen) and P29.3.02 (BVAR). Oracles: statsmodels (allowed oracle, never the production path),
direct dense Gaussian algebra and a closed-form conjugate Minnesota posterior built from the prior variances (not from dummy rows). Synthetic data only."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.econometrics.arima import fit_arima, rolling_forecasts, arma_loglik
from src.econometrics.factor import fit_bvar
from src.econometrics.var import fit_var, fit_vecm, irf_bootstrap, johansen, select_var_order

warnings.filterwarnings("ignore")
IDX = lambda n: pd.bdate_range("2012-01-02", periods=n)  # noqa: E731


def sim_arma(ar, ma, n, seed, mu=0.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n + 300)
    y = np.zeros(n + 300)
    for t in range(n + 300):
        y[t] = e[t] + sum(a * y[t - i - 1] for i, a in enumerate(ar) if t - i - 1 >= 0) + sum(m * e[t - j - 1] for j, m in enumerate(ma) if t - j - 1 >= 0)
    return y[300:] + mu


# ----------------------------------------------------------------------------------------------------------------- ARIMA
ORDERS = [((1, 0, 0), [.6], [], 1.0), ((0, 0, 1), [], [.5], 0.0), ((2, 0, 1), [.5, -.3], [.4], 0.5), ((1, 0, 2), [.7], [.3, .2], 0.0), ((3, 0, 0), [.4, .2, -.2], [], 0.3)]


@pytest.mark.parametrize("order,ar,ma,mu", ORDERS)
def test_exact_loglik_at_fitted_params_equals_statsmodels_and_params_agree(order, ar, ma, mu):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = pd.Series(sim_arma(ar, ma, 500, 11, mu), index=IDX(500))
    r = fit_arima(y, order, "c")
    par = [r.mean * (1 - r.ar.sum())] + list(r.ar) + list(r.ma) + [r.sigma2]
    oracle = SARIMAX(y.values, order=order, trend="c").loglike(np.array(par))
    assert abs(r.loglik - oracle) < 1e-8
    sm = SARIMAX(y.values, order=order, trend="c").fit(disp=0, method="lbfgs", maxiter=1000)     # default flags: stationary initialisation = the exact likelihood (enforce_*=False switches statsmodels to a diffuse start)
    assert r.loglik >= sm.llf - 1e-4                      # production optimum at least as high as the oracle's optimum
    assert abs(r.loglik - sm.llf) < 5e-3
    assert np.allclose(r.ar, sm.arparams, atol=5e-3) and np.allclose(r.ma, sm.maparams, atol=5e-3)
    assert abs(r.sigma2 - sm.params[-1]) / sm.params[-1] < 5e-3


@pytest.mark.parametrize("order,ar,ma", [((1, 1, 1), [.5], [.3]), ((0, 1, 1), [], [-.4]), ((2, 1, 0), [.4, .2], []), ((1, 2, 0), [.5], [])])
def test_integrated_models_loglik_forecast_mean_and_variance_match_oracle(order, ar, ma):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    p, d, q = order
    z = sim_arma(ar, ma, 400, 21)
    lv = z
    for _ in range(d):
        lv = np.cumsum(lv)
    y = pd.Series(lv, index=IDX(400))
    r = fit_arima(y, order, "n")
    par = list(r.ar) + list(r.ma) + [r.sigma2]
    # differenced-series likelihood = SARIMAX on the d-times differenced series (d>0 diffuse handling differs by design)
    w = np.diff(lv, n=d)
    assert abs(r.loglik - SARIMAX(w, order=(p, 0, q), trend="n").loglike(np.array(par))) < 1e-8
    f = r.forecast(12)
    fo = SARIMAX(lv, order=order, trend="n").smooth(np.array(par)).get_forecast(12)
    assert np.allclose(f["mean"], fo.predicted_mean, atol=1e-7, rtol=1e-9)
    assert np.allclose(f["se"] ** 2, fo.var_pred_mean, rtol=1e-7)
    ci = fo.conf_int(alpha=0.05)
    assert np.allclose(f["lower"], ci[:, 0], atol=1e-6) and np.allclose(f["upper"], ci[:, 1], atol=1e-6)


@pytest.mark.parametrize("ar,ma,d", [([.6], [.3], 0), ([.5, -.2], [], 0), ([.4], [.3], 1)])
def test_forecast_variance_equals_psi_weight_formula_from_statsmodels_arma2ma(ar, ma, d):
    from statsmodels.tsa.arima_process import arma2ma
    z = sim_arma(ar, ma, 500, 5)
    y = pd.Series(np.cumsum(z) if d else z, index=IDX(500))
    r = fit_arima(y, (len(ar), d, len(ma)), "n" if d else "c")
    psi = arma2ma(np.r_[1, -r.ar], np.r_[1, r.ma], 15)
    if d:
        psi = np.cumsum(psi)
    assert np.allclose(r.forecast(15)["se"] ** 2, r.sigma2 * np.cumsum(psi ** 2), rtol=1e-8)


def test_ljung_box_matches_statsmodels_with_model_df():
    from statsmodels.stats.diagnostic import acorr_ljungbox
    y = pd.Series(sim_arma([.5], [.3], 500, 8), index=IDX(500))
    r = fit_arima(y, (1, 0, 1))
    lb = r.ljung_box(10)
    o = acorr_ljungbox(r.residuals.dropna(), lags=[10], model_df=2)
    vals = {k: v for k, v in lb.items() if isinstance(v, (float, np.floating))}
    assert any(abs(v - float(o["lb_stat"].iloc[0])) < 1e-8 for v in vals.values()), (lb, o)
    assert any(abs(v - float(o["lb_pvalue"].iloc[0])) < 1e-8 for v in vals.values()), (lb, o)


def test_causal_rolling_forecasts_ignore_the_future_and_95pct_interval_coverage_is_nominal():
    y = pd.Series(sim_arma([.6], [], 900, 3), index=IDX(900))
    a = rolling_forecasts(y, (1, 0, 0), min_train=300, refit_every=50)
    y2 = y.copy()
    y2.iloc[650:] = np.random.default_rng(0).normal(size=250) * 50
    b = rolling_forecasts(y2, (1, 0, 0), min_train=300, refit_every=50)
    head = a.index[a.index < y.index[650]]
    assert np.allclose(a.loc[head, "forecast"], b.loc[head, "forecast"], atol=1e-12) and np.allclose(a.loc[head, "se"], b.loc[head, "se"], atol=1e-12)
    cov = np.mean(np.abs(a["actual"] - a["forecast"]) < 1.96 * a["se"])
    lo, hi = stats.binomtest(int(round(cov * len(a))), len(a)).proportion_ci(0.999)
    assert lo - 0.02 <= 0.95 <= hi + 0.02, cov


def test_parameter_recovery_over_200_replications_with_hessian_free_oracle_check_of_ml_efficiency():
    # sampling sd of phi-hat for AR(1) is sqrt((1-phi^2)/n); recovery is checked against that, independent of production code
    phi, n, R = 0.5, 300, 200
    est = np.array([fit_arima(pd.Series(sim_arma([phi], [], n, 7000 + s), index=IDX(n)), (1, 0, 0)).ar[0] for s in range(R)])
    assert abs(est.mean() - phi) < 3 * est.std() / np.sqrt(R) + 0.005
    assert abs(est.std() / np.sqrt((1 - phi ** 2) / n) - 1) < 0.2


def test_edge_cases_constant_short_nonfinite_and_near_unit_root_and_noninvertible_ma():
    idx = IDX(100)
    with pytest.raises(ValueError):
        fit_arima(pd.Series(np.full(100, 3.0), index=idx), (1, 0, 0))
    with pytest.raises(ValueError):
        fit_arima(pd.Series(np.arange(100.0), index=idx), (1, 1, 0))          # d=1 of a linear trend is constant
    with pytest.raises(ValueError):
        fit_arima(pd.Series(sim_arma([.5], [], 8, 1), index=IDX(8)), (1, 0, 0))
    y = np.cumsum(np.random.default_rng(2).normal(size=400))
    r = fit_arima(pd.Series(y, index=IDX(400)), (1, 0, 0))                     # a random walk fitted as stationary AR(1): must stay finite
    assert np.isfinite(r.loglik) and abs(r.ar[0]) < 1.0 + 1e-9 and np.isfinite(r.forecast(5)["se"]).all()
    w = np.random.default_rng(4).normal(size=401)
    mi = pd.Series(w[1:] - w[:-1], index=IDX(400))                              # over-differenced white noise: MA root on the unit circle
    r2 = fit_arima(mi, (0, 0, 1))
    assert np.isfinite(r2.loglik) and abs(r2.ma[0]) <= 1.0 + 1e-6 and np.isfinite(r2.forecast(3)["se"]).all()
    bad = pd.Series(sim_arma([.5], [], 200, 1), index=IDX(200))
    bad.iloc[100] = np.nan
    with pytest.raises(ValueError):
        fit_arima(bad, (1, 0, 0))
    bad.iloc[100] = np.inf
    with pytest.raises(ValueError):
        fit_arima(bad, (1, 0, 0))


def test_trend_n_for_d_zero_has_zero_mean_and_trend_c_ignored_for_d_positive_is_stated():
    y = pd.Series(np.cumsum(sim_arma([.3], [], 300, 9)) , index=IDX(300))
    r = fit_arima(y, (1, 1, 0), "c")
    assert r.mean == 0.0                                                         # constant is not estimated when d>0 (documented): does not silently fit a drift
    r0 = fit_arima(pd.Series(sim_arma([.4], [], 300, 9, 2.0), index=IDX(300)), (1, 0, 0), "n")
    assert r0.mean == 0.0


def test_state_space_filter_with_missing_values_equals_statsmodels_marginal_likelihood_and_smoother():
    """Library level: StateSpace.filter / smooth marginalise a missing observation exactly (statsmodels UnobservedComponents is the oracle at the SAME variances)."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    from src.econometrics.statespace import StateSpace
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.normal(0, .3, 250)) + rng.normal(0, 1.0, 250)
    xg = x.copy()
    xg[[20, 21, 22, 90, 150, 151]] = np.nan
    ss = StateSpace([[1.0]], [[1.0]], [[0.8]], [[0.16]], P0=[[1e7]])
    uc = UnobservedComponents(xg, "llevel")
    assert abs(ss.filter(xg, 1).loglik - uc.loglike([0.8, 0.16])) < 1e-4
    sm = uc.smooth([0.8, 0.16])
    assert np.allclose(ss.smooth(xg, 1)["smoothed_state"][:, 0], sm.smoothed_state[0], atol=1e-4)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 (missing data in the fit API): local_level drops interior NaN with dropna() and fits / filters / smooths the survivors as if contiguous, so the reported likelihood is the "
                   "likelihood of a different, time-compressed series (here -373.20 against the marginalised -373.69 at the same variances) and the smoothed/filtered frames omit the gap dates, while the "
                   "criterion requires the missing-data case to equal the dense case with marginalised states. Neither a refusal nor a marginalisation is implemented. Fails under --runxfail.")
@pytest.mark.parametrize("fn", ["local_level", "local_linear_trend"])
def test_pin_state_space_fit_with_interior_gaps_marginalises_or_refuses(fn):
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    import src.econometrics.statespace as S
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.normal(0, .3, 250)) + rng.normal(0, 1.0, 250)
    xg = x.copy()
    xg[[20, 21, 22, 90, 150, 151]] = np.nan
    try:
        r = getattr(S, fn)(pd.Series(xg, index=IDX(250)))
    except ValueError:
        return                                                                    # an explicit refusal is an acceptable resolution
    assert len(r.smoothed) == 250 and len(r.filtered) == 250                     # the gap dates must still be on the time axis
    # likelihood must be the marginalised one: re-evaluate it by the production filter on the series WITH NaN at the fitted variances
    assert abs(r.loglik - r.model.filter(xg, 1 if fn == "local_level" else 2).loglik) < 1e-6
    del UnobservedComponents


# --------------------------------------------------------------------------------------------------------------------- VAR
def sim_var(A, n, seed, c=None, S=None, burn=200):
    A = np.asarray(A)
    p, k = A.shape[0], A.shape[1]
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.eye(k) if S is None else S)
    y = np.zeros((n + burn, k))
    c = np.zeros(k) if c is None else c
    for t in range(p, n + burn):
        y[t] = c + sum(A[j] @ y[t - 1 - j] for j in range(p)) + L @ rng.normal(size=k)
    return pd.DataFrame(y[burn:], index=IDX(n), columns=list("xyz"[:k]))


A2 = np.array([[[.5, .1, 0], [0, .4, .1], [.1, 0, .3]], [[-.2, 0, 0], [0, -.1, 0], [0, 0, -.1]]])
S3 = np.array([[1.0, .3, .1], [.3, 1.0, .2], [.1, .2, 1.0]])


def test_var_matches_statsmodels_and_irf_h0_is_cholesky_fevd_rows_sum_to_one_and_unstable_flagged():
    from statsmodels.tsa.api import VAR
    d = sim_var(A2, 400, 1, c=np.array([.1, .0, -.1]), S=S3)
    r = fit_var(d, 2)
    o = VAR(d).fit(2, trend="c")
    assert np.allclose(r.coefs, o.coefs, atol=1e-9) and np.allclose(r.intercept, o.intercept, atol=1e-9)
    assert np.allclose(r.sigma_u, o.sigma_u, atol=1e-9)
    assert np.allclose(r.irf(8)[0], np.linalg.cholesky(r.sigma_u), atol=1e-12)
    assert np.allclose(r.irf(8, True), o.irf(7).orth_irfs, atol=1e-8)
    assert np.allclose(r.irf(8, False), o.irf(7).irfs, atol=1e-9)
    f = r.fevd(10)
    assert np.allclose(f.sum(axis=2), 1.0, atol=1e-12)
    assert r.is_stable()
    fc = r.forecast(5)
    assert np.allclose(fc.to_numpy(), o.forecast(d.to_numpy()[-2:], 5), atol=1e-8)
    unstable = sim_var(np.array([[[1.05, 0, 0], [0, .5, 0], [0, 0, .5]]]), 60, 2, burn=0)
    assert not fit_var(unstable, 1).is_stable()


def test_var_fevd_matches_statsmodels_exactly():
    from statsmodels.tsa.api import VAR
    d = sim_var(A2, 400, 1, S=S3)
    r, o = fit_var(d, 2), VAR(d).fit(2, trend="c")
    ref = o.fevd(10).decomp                                                       # (variable, horizon, shock)
    mine = r.fevd(10)                                                             # (horizon, variable, shock); statsmodels horizon h uses h+1 steps
    assert np.allclose(mine, ref.transpose(1, 0, 2), atol=1e-8)


def test_var_lag_selection_equals_independent_numpy_oracle_on_the_common_sample():
    d = sim_var(A2, 500, 3, S=S3)
    tab = select_var_order(d, 6)
    Y = d.to_numpy()
    k, m = 3, 6
    for p in range(1, m + 1):
        y = Y[m:]
        X = np.hstack([np.ones((len(y), 1))] + [Y[m - j: len(Y) - j] for j in range(1, p + 1)])
        U = y - X @ np.linalg.solve(X.T @ X, X.T @ y)
        n = len(y)
        ld = np.log(np.linalg.det(U.T @ U / n))
        npar = p * k * k + k
        assert abs(tab.loc[p, "aic"] - (ld + 2 * npar / n)) < 1e-10 and abs(tab.loc[p, "bic"] - (ld + npar * np.log(n) / n)) < 1e-10
    assert tab["bic"].idxmin() == 2 and tab["aic"].idxmin() in (2, 3)             # planted VAR(2)


def test_granger_wald_equals_closed_form_f_test_on_restricted_regression():
    d = sim_var(np.array([[[.5, .3, 0], [0, .4, 0], [0, 0, .3]]]), 400, 4, S=S3)
    r = fit_var(d, 1)
    g = r.granger("x", "y")
    # F test by restricted vs unrestricted RSS in the equation for x
    Y = d.to_numpy()
    y, X = Y[1:, 0], np.column_stack([np.ones(399), Y[:-1]])
    rss = lambda Z: float(np.sum((y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]) ** 2))  # noqa: E731
    Xr = np.delete(X, 2, axis=1)
    F = (rss(Xr) - rss(X)) / 1 / (rss(X) / (399 - 4))
    assert abs(g["F"] - F) < 1e-8 and abs(g["F_pvalue"] - stats.f.sf(F, 1, 395)) < 1e-10


def test_irf_residual_bootstrap_bands_cover_the_planted_truth_near_nominal_over_200_replications():
    A = np.array([[[.5, .2], [0, .6]]])
    S = np.array([[1.0, .3], [.3, 1.0]])
    P = np.linalg.cholesky(S)
    truth = np.stack([np.linalg.matrix_power(A[0], h) @ P for h in range(4)])
    hit = tot = 0
    for s in range(200):
        d = sim_var(A, 150, 9000 + s, S=S)
        b = irf_bootstrap(fit_var(d, 1), steps=4, n_boot=99, level=0.90, seed=s)
        hit += int(np.sum((b["lower"] <= truth) & (truth <= b["upper"])))
        tot += truth.size
    cov = hit / tot
    assert cov > 0.90 - 0.045, cov                                                # pointwise; joint coverage is much lower (documented)
    assert cov < 0.99


# ------------------------------------------------------------------------------------------------------------------ Johansen
def planted(n, seed, rank, k=3, drift=0.0):
    rng = np.random.default_rng(seed)
    trends = np.cumsum(rng.normal(size=(n, k - rank)) + drift, axis=0)
    cols = [trends[:, i] for i in range(k - rank)]
    for j in range(rank):
        cols.append(trends[:, j % (k - rank)] + np.sin(0) + _ar1(rng, n, .5))
    return pd.DataFrame(np.column_stack(cols), index=IDX(n), columns=list("xyz"[:k]))


def _ar1(rng, n, phi):
    e, z = rng.normal(size=n), np.zeros(n)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + e[t]
    return z


def test_johansen_statistics_and_drift_table_equal_statsmodels():
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    d = planted(400, 1, 1)
    j = johansen(d, k_ar_diff=1, det_order=0, drift="present")
    o = coint_johansen(d, det_order=0, k_ar_diff=1)
    assert np.allclose(j["eigenvalues"], o.eig, atol=1e-9)
    assert np.allclose(j["trace"], o.lr1, atol=1e-7) and np.allclose(j["max_eig"], o.lr2, atol=1e-7)
    assert np.allclose(j["trace_cv_drift"], o.cvt, atol=1e-9) and np.allclose(j["max_eig_cv_drift"], o.cvm, atol=1e-9)
    j0 = johansen(d, 1, -1, "present")
    o0 = coint_johansen(d, det_order=-1, k_ar_diff=1)
    assert np.allclose(j0["trace"], o0.lr1, atol=1e-7)


def test_nodrift_table_provenance_matches_the_generator_and_a_small_independent_resimulation():
    """Honest provenance: the JSON is a Monte Carlo table produced by scripts/gen_johansen_tables.py with the PRODUCTION eigen-routine; here an independent statsmodels-based simulation (n=800, k_ar_diff=0,
    5000 replications) of the 95% trace quantile for m = 2 and 3 common trends (statsmodels needs k >= 2) must agree within Monte Carlo + finite-n error (< 0.6)."""
    import json
    import pathlib
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    tab = json.loads(pathlib.Path("src/econometrics/johansen_nodrift.json").read_text())
    assert tab["model"].startswith("unrestricted constant, driftless") and tab["n"] == 1500 and tab["replications"] == 10000
    assert (pathlib.Path("scripts/gen_johansen_tables.py")).exists()
    rng = np.random.default_rng(99)
    for m in (2, 3):
        st = [coint_johansen(np.cumsum(rng.normal(size=(800, m)), axis=0), det_order=0, k_ar_diff=0).lr1[0] for _ in range(5000)]
        assert abs(np.quantile(st, 0.95) - tab["trace"][str(m)][1]) < 0.6, (m, np.quantile(st, 0.95), tab["trace"][str(m)])


def test_johansen_rank_selection_error_rates_on_planted_cointegration_200_replications():
    n_rep, T = 200, 300
    hit = {0: 0, 1: 0, 2: 0}
    for rk in (0, 1, 2):
        for s in range(n_rep):
            hit[rk] += int(johansen(planted(T, 5000 + s + 1000 * rk, rk), 1, 0, "auto")["rank"] == rk)
    assert hit[0] / n_rep > 0.90                                                  # size: nominal 5% (conservative driftless table)
    assert hit[1] / n_rep > 0.80 and hit[2] / n_rep > 0.70, hit


def test_vecm_matches_statsmodels_pi_and_loglik_and_alpha_beta_product():
    from statsmodels.tsa.vector_ar.vecm import VECM
    d = planted(400, 7, 1)
    r = fit_vecm(d, rank=1, k_ar_diff=1, deterministic="co")
    o = VECM(d, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
    assert np.allclose(r.pi, o.alpha @ o.beta.T, atol=1e-7)
    assert np.allclose(np.asarray(r.gamma).reshape(-1), np.asarray(o.gamma).reshape(-1), atol=1e-6)


# ------------------------------------------------------------------------------------------------------------------- BVAR
def minnesota_oracle(d, p, lam, theta, decay, rw, sig):
    """Closed-form conjugate posterior mean of B | Sigma ~ MN(B0, Sigma, Omega): (X'X + Omega^-1)^-1 (X'Y + Omega^-1 B0), prior variances written from the Minnesota formula
    Var(b_{ij,l}) = (lam * theta_ij / l**decay)**2 * sigma_i**2 / sigma_j**2 (equation i, variable j), flat-ish intercept, NOT built from dummy rows."""
    Y = d.to_numpy(float)
    n, k = Y.shape
    y, X = Y[p:], np.column_stack([np.ones(n - p)] + [Y[p - j: n - j] for j in range(1, p + 1)])
    B = np.zeros((1 + k * p, k))
    for m in range(k):
        prec = np.zeros(1 + k * p)
        prec[0] = 1e-12
        b0 = np.zeros(1 + k * p)
        for l in range(1, p + 1):
            for j in range(k):
                th = 1.0 if j == m else theta
                prec[1 + (l - 1) * k + j] = (sig[j] * l ** decay / (lam * th * sig[m])) ** 2          # per-equation scaling by sigma_m, prior precision (sigma_j l^decay / (lam theta sigma_m))^2
                if l == 1 and j == m:
                    b0[1 + j] = rw
        # Sigma_mm cancels between the likelihood and prior blocks: posterior mean is (X'X + sigma_m^2 * diag(prec))^-1 (...)  with sigma_m folded into prec above
        Om = np.diag(prec * sig[m] ** 2)
        B[:, m] = np.linalg.solve(X.T @ X + Om, X.T @ y[:, m] + Om @ b0)
    return B


@pytest.mark.parametrize("p,lam,theta,decay,rw", [(2, .2, 1.0, 1.0, 1.0), (2, .5, 1.0, 2.0, 0.0), (3, .1, 1.0, 1.0, 0.5), (2, .3, 0.5, 1.0, 1.0)])
def test_bvar_posterior_mean_equals_closed_form_conjugate_posterior_to_1e8(p, lam, theta, decay, rw):
    d = sim_var(A2, 200, 17, c=np.array([.1, 0, 0]), S=S3)
    Y = d.to_numpy()
    sig = np.array([np.std(np.diff(Y[:, i])) if rw == 1.0 else np.std(Y[:, i]) for i in range(3)])
    r = fit_bvar(d, p=p, lam=lam, theta=theta, decay=decay, random_walk_mean=rw)
    B = minnesota_oracle(d, p, lam, theta, decay, rw, sig)
    mine = np.vstack([r.intercept[None, :]] + [r.coefs[j].T for j in range(p)])
    assert np.allclose(mine, B, atol=1e-8), np.abs(mine - B).max()


def test_bvar_ar_residual_scale_follows_banbura_giannone_reichlin_sigma_definition():
    d = sim_var(A2, 200, 18, S=S3)
    Y = d.to_numpy()
    n, p = 200, 2
    sig = []
    for i in range(3):
        v = Y[:, i]
        Xa = np.column_stack([np.ones(n - p), v[1:n - 1], v[0:n - 2]])
        e = v[p:] - Xa @ np.linalg.lstsq(Xa, v[p:], rcond=None)[0]
        sig.append(np.sqrt(e @ e / (n - p - 3)))
    B = minnesota_oracle(d, p, .2, 1.0, 1.0, 1.0, np.array(sig))
    r = fit_bvar(d, p=p, lam=.2, scale="ar_residual")
    assert np.allclose(np.vstack([r.intercept[None, :]] + [r.coefs[j].T for j in range(p)]), B, atol=1e-8)


def test_bvar_limits_lam_to_infinity_is_ols_and_lam_to_zero_is_the_prior_mean_and_theta_is_not_inert():
    d = sim_var(A2, 200, 19, c=np.array([.2, 0, 0]), S=S3)
    ols = fit_var(d, 2)
    big = fit_bvar(d, p=2, lam=1e8)
    assert np.allclose(big.coefs, ols.coefs, atol=1e-6) and np.allclose(big.intercept, ols.intercept, atol=1e-5)
    small = fit_bvar(d, p=2, lam=1e-8, random_walk_mean=1.0)
    assert np.allclose(small.coefs[0], np.eye(3), atol=1e-6) and np.allclose(small.coefs[1], 0.0, atol=1e-6)
    a, b = fit_bvar(d, p=2, lam=.2, theta=1.0), fit_bvar(d, p=2, lam=.2, theta=0.2)
    assert np.abs(a.coefs - b.coefs).max() > 1e-3                                  # theta must move the posterior
    tight = fit_bvar(d, p=2, lam=.2, theta=1e-6)
    off = tight.coefs[0] - np.diag(np.diag(tight.coefs[0]))
    assert np.abs(off).max() < 1e-3                                                # theta -> 0 kills cross-variable lag-1 coefficients


def test_bvar_shrinkage_is_monotone_in_lam_toward_the_prior_mean():
    d = sim_var(A2, 200, 20, S=S3)
    dist = [np.linalg.norm(fit_bvar(d, p=2, lam=l).coefs[1]) for l in (.01, .05, .2, 1.0, 10.0)]
    assert all(x <= y + 1e-12 for x, y in zip(dist, dist[1:]))


def test_bvar_beats_ols_in_large_n_small_t_simulation_bgr_finding():
    k, T, R, p = 20, 60, 30, 1
    rng = np.random.default_rng(1)
    A = np.diag(rng.uniform(.5, .9, k)) + 0.02 * rng.normal(size=(k, k))
    A *= min(1.0, 0.9 / max(abs(np.linalg.eigvals(A))))
    wins = []
    for s in range(R):
        rg = np.random.default_rng(100 + s)
        y = np.zeros((T + 101, k))
        for t in range(1, T + 101):
            y[t] = A @ y[t - 1] + rg.normal(size=k)
        tr, nxt = pd.DataFrame(y[100:-1], index=IDX(T)), y[-1]
        b = fit_bvar(tr, p=1, lam=.2, random_walk_mean=0.0, scale="ar_residual").forecast(1).to_numpy()[0]
        try:
            o = fit_var(tr, 1).forecast(1).to_numpy()[0]
        except ValueError:
            o = np.full(k, np.nan)                                                  # OLS underdetermined: the case BGR emphasise (N > T)
        wins.append((np.sum((b - nxt) ** 2), np.sum((o - nxt) ** 2)))
    w = np.array(wins)
    assert np.nanmean(w[:, 0]) < np.nanmean(w[:, 1]) or np.isnan(w[:, 1]).all()


def test_bvar_sum_of_coefficients_and_initial_observation_dummies_equal_the_bgr_closed_form_posterior():
    """BGR (2010) eq. (A.1)-(A.2) dummies written from the paper (y0 = mean of the first p observations; mu = sum_coef_mu, delta = co_persistence as the dummy weights), combined with the Minnesota prior in precision
    form; the oracle never builds the shrinkage dummy rows."""
    d = sim_var(A2, 200, 23, c=np.array([.1, 0, 0]), S=S3)
    p, lam, mu, dl = 2, 0.2, 5.0, 3.0
    Y = d.to_numpy()
    n, k = Y.shape
    sig = np.std(np.diff(Y, axis=0), axis=0)
    y, X = Y[p:], np.column_stack([np.ones(n - p)] + [Y[p - j: n - j] for j in range(1, p + 1)])
    y0 = Y[:p].mean(axis=0)
    Ysc, Xsc = mu * np.diag(y0), np.hstack([np.zeros((k, 1))] + [mu * np.diag(y0)] * p)
    Yco, Xco = (dl * y0)[None, :], np.hstack([[dl], np.tile(dl * y0, p)])[None, :]
    B = np.zeros((1 + k * p, k))
    for m in range(k):
        prec = np.zeros(1 + k * p)
        prec[0] = 1e-12
        b0 = np.zeros(1 + k * p)
        for l in range(1, p + 1):
            for j in range(k):
                prec[1 + (l - 1) * k + j] = (sig[j] * l / (lam * sig[m])) ** 2
                if l == 1 and j == m:
                    b0[1 + j] = 1.0
        Om = np.diag(prec * sig[m] ** 2)
        XtX = X.T @ X + Om + Xsc.T @ Xsc + Xco.T @ Xco
        rhs = X.T @ y[:, m] + Om @ b0 + Xsc.T @ Ysc[:, m] + Xco.T @ Yco[:, m]
        B[:, m] = np.linalg.solve(XtX, rhs)
    r = fit_bvar(d, p=p, lam=lam, sum_coef_mu=mu, co_persistence=dl)
    assert np.allclose(np.vstack([r.intercept[None, :]] + [r.coefs[j].T for j in range(p)]), B, atol=1e-8)
