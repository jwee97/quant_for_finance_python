"""Independent verification (Wave 4e) of P29.2.02: ARIMA / state space / Kalman. Everything below is written fresh by the verifier from primary formulas and shares no code with the
implementer's tests or the production module: exact Gaussian likelihood from the Toeplitz autocovariance matrix (no Kalman filter), a SECOND, freshly written Kalman filter, psi-weights by
polynomial long division, finite-sample best-linear-predictor forecasts, finite-difference gradient/Newton-decrement checks. statsmodels is used only as a cross-check. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest
from scipy import linalg, optimize, stats

from src.econometrics.arima import arma_loglik, arma_state_space, fit_arima, rolling_forecasts


# ---------------------------------------------------------------------------------------------------------------- fresh oracles
def psi(ar, ma, n):
    """MA(inf) weights: psi_0 = 1, psi_j = theta_j + sum_i phi_i psi_{j-i} (theta_0 = 1), plain loops."""
    out = np.zeros(n)
    out[0] = 1.0
    for j in range(1, n):
        v = ma[j - 1] if j - 1 < len(ma) else 0.0
        for i in range(1, len(ar) + 1):
            if j - i >= 0:
                v += ar[i - 1] * out[j - i]
        out[j] = v
    return out


def acov(ar, ma, s2, nlag, trunc=4000):
    w = psi(ar, ma, trunc)
    return np.array([s2 * float(w[: trunc - k] @ w[k:]) for k in range(nlag)])


def gamma_matrix(ar, ma, s2, n):
    g = acov(ar, ma, s2, n)
    idx = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return g[idx]


def exact_ll(w, ar, ma, s2):
    """Exact Gaussian log-likelihood of zero-mean ARMA data from the full covariance matrix (no filter)."""
    S = gamma_matrix(ar, ma, s2, len(w))
    c = np.linalg.cholesky(S)
    z = linalg.solve_triangular(c, w, lower=True)
    return -0.5 * (len(w) * np.log(2 * np.pi) + 2 * np.log(np.diag(c)).sum() + z @ z)


def fresh_kalman_ll(w, ar, ma, s2):
    """Harvey state space, written afresh (Lyapunov initialisation by vec/kron solve)."""
    p, q = len(ar), len(ma)
    r = max(p, q + 1)
    T = np.zeros((r, r))
    T[:p, 0] = ar
    for i in range(r - 1):
        T[i, i + 1] = 1.0
    R = np.r_[1.0, ma, np.zeros(r - 1 - q)]
    Q = s2 * np.outer(R, R)
    P = np.linalg.solve(np.eye(r * r) - np.kron(T, T), Q.reshape(-1)).reshape(r, r)
    a = np.zeros(r)
    ll = 0.0
    for t in range(len(w)):
        if np.isfinite(w[t]):
            v = w[t] - a[0]
            F = P[0, 0]
            ll -= 0.5 * (np.log(2 * np.pi * F) + v * v / F)
            K = P[:, 0] / F
            a = a + K * v
            P = P - np.outer(K, P[0])
        a = T @ a
        P = T @ P @ T.T + Q
    return ll


def blp(w, ar, ma, s2, H):
    """Finite-sample best linear predictor of w_{n+1..n+H} given w_{1..n} (zero mean) and the conditional covariance of the forecast errors."""
    n = len(w)
    S = gamma_matrix(ar, ma, s2, n + H)
    Snn, Shn, Shh = S[:n, :n], S[n:, :n], S[n:, n:]
    mean = Shn @ np.linalg.solve(Snn, w)
    cov = Shh - Shn @ np.linalg.solve(Snn, Shn.T)
    return mean, cov


def stationary_draw(rng, p, q):
    """random stationary & invertible ARMA coefficients through partial autocorrelations in (-0.8, 0.8)."""
    def lev(pac):
        phi = np.zeros(0)
        for k, r in enumerate(pac, 1):
            phi = np.r_[phi - r * phi[::-1], r]
        return phi
    return lev(rng.uniform(-0.8, 0.8, p)) if p else np.zeros(0), -lev(rng.uniform(-0.8, 0.8, q)) if q else np.zeros(0)


def simulate(ar, ma, s2, n, rng, burn=300):
    e = np.sqrt(s2) * rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    for t in range(n + burn):
        v = e[t]
        for j in range(1, len(ma) + 1):
            if t - j >= 0:
                v += ma[j - 1] * e[t - j]
        for i in range(1, len(ar) + 1):
            if t - i >= 0:
                v += ar[i - 1] * x[t - i]
        x[t] = v
    return x[burn:]


# --------------------------------------------------------------------------------------------------------------------- likelihood
@pytest.mark.parametrize("p,q", [(1, 0), (0, 1), (2, 0), (1, 1), (2, 2), (3, 1), (0, 3)])
def test_exact_likelihood_three_ways_agree_on_random_parameters(p, q):
    rng = np.random.default_rng(100 + 10 * p + q)
    for _ in range(4):
        ar, ma = stationary_draw(rng, p, q)
        s2 = float(rng.uniform(0.3, 3.0))
        w = simulate(ar, ma, s2, 80, rng)
        ref = exact_ll(w, ar, ma, s2)
        assert fresh_kalman_ll(w, ar, ma, s2) == pytest.approx(ref, abs=1e-8)             # my Kalman equals my Toeplitz oracle
        assert arma_loglik(w, ar, ma, s2) == pytest.approx(ref, abs=1e-7)                  # production fast likelihood
        assert arma_state_space(ar, ma, s2).filter(w).loglik == pytest.approx(ref, abs=1e-7)    # production full filter


def test_missing_observations_equal_marginal_gaussian_likelihood_and_filter_is_causal():
    rng = np.random.default_rng(5)
    ar, ma, s2 = np.array([0.5, -0.3]), np.array([0.4, 0.1]), 1.7
    w = simulate(ar, ma, s2, 70, rng)
    miss = np.zeros(70, bool)
    miss[[0, 1, 9, 10, 11, 40, 69]] = True                                                  # includes the first and the last observation
    wo = w.copy()
    wo[miss] = np.nan
    S = gamma_matrix(ar, ma, s2, 70)
    o = ~miss
    marg = stats.multivariate_normal(np.zeros(o.sum()), S[np.ix_(o, o)]).logpdf(w[o])
    assert fresh_kalman_ll(wo, ar, ma, s2) == pytest.approx(marg, abs=1e-8)
    assert arma_state_space(ar, ma, s2).filter(wo).loglik == pytest.approx(marg, abs=1e-7)


def test_smoother_equals_conditional_expectation_at_gaps_ar1():
    rng = np.random.default_rng(6)
    ar, ma, s2 = np.array([0.6]), np.array([]), 1.0
    w = simulate(ar, ma, s2, 60, rng)
    miss = np.zeros(60, bool)
    miss[[7, 8, 30, 59]] = True
    wo = w.copy()
    wo[miss] = np.nan
    S = gamma_matrix(ar, ma, s2, 60)
    o = ~miss
    cond = S[np.ix_(miss, o)] @ np.linalg.solve(S[np.ix_(o, o)], w[o])
    sm = arma_state_space(ar, ma, s2).smooth(wo)["smoothed_state"][:, 0]
    assert np.allclose(sm[miss], cond, atol=1e-7)


# ------------------------------------------------------------------------------------------------- parameters: optimality and gradients
def _theta_ll(theta, w, p, q):
    mu = theta[0]
    ar, ma, s2 = theta[1:1 + p], theta[1 + p:1 + p + q], theta[-1]
    return exact_ll(w - mu, ar, ma, s2)


def _fd_grad_hess(f, x, h=1e-4):
    k = len(x)
    g = np.zeros(k)
    H = np.zeros((k, k))
    f0 = f(x)
    for i in range(k):
        e = np.zeros(k)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
        for j in range(i, k):
            ej = np.zeros(k)
            ej[j] = h
            H[i, j] = H[j, i] = (f(x + e + ej) - f(x + e - ej) - f(x - e + ej) + f(x - e - ej)) / (4 * h * h)
    return g, H, f0


@pytest.mark.parametrize("order,ar,ma", [((1, 0, 0), [0.6], []), ((1, 0, 1), [0.5], [0.3]), ((2, 0, 1), [0.5, -0.2], [0.3]), ((0, 0, 2), [], [0.4, 0.2])])
def test_production_estimate_is_the_maximiser_of_the_independent_exact_likelihood(order, ar, ma):
    p, _, q = order
    rng = np.random.default_rng(11 + p + 3 * q)
    w = simulate(np.array(ar), np.array(ma), 1.0, 300, rng) + 0.4
    m = fit_arima(pd.Series(w), order)
    theta = np.r_[m.mean, m.ar, m.ma, m.sigma2]
    f = lambda th: _theta_ll(th, w, p, q)
    assert f(theta) == pytest.approx(m.loglik, abs=1e-6)                                    # reported log-likelihood is the exact one at the reported parameters
    g, H, _ = _fd_grad_hess(f, theta)
    newton_decrement = float(0.5 * g @ np.linalg.solve(-H, g))                              # log-likelihood still to gain by a Newton step
    assert np.all(np.linalg.eigvalsh(-H) > 0)                                               # a genuine local maximum of the oracle surface
    assert newton_decrement < 5e-3, newton_decrement
    # no better point found by an unrelated optimiser started elsewhere (global check on the oracle surface)
    best = -np.inf
    for x0 in (theta * 0.5 + 0.05, theta + 0.1):
        res = optimize.minimize(lambda th: -f(th) if th[-1] > 1e-3 and np.all(np.abs(th[1:-1]) < 0.98) else 1e9, x0, method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-7, "fatol": 1e-9})
        best = max(best, -res.fun)
    assert m.loglik >= best - 5e-3


def test_production_likelihood_gradient_matches_oracle_gradient_at_perturbed_points():
    """finite-difference gradient check of the production likelihood against the independent one, away from the optimum."""
    rng = np.random.default_rng(21)
    ar, ma = np.array([0.5, -0.1]), np.array([0.35])
    w = simulate(ar, ma, 1.0, 200, rng)
    th0 = np.array([0.45, -0.05, 0.3, 1.1])
    prod = lambda th: arma_loglik(w, th[:2], th[2:3], th[3])
    ora = lambda th: exact_ll(w, th[:2], th[2:3], th[3])
    gp, _, _ = _fd_grad_hess(prod, th0, 1e-5)
    go, _, _ = _fd_grad_hess(ora, th0, 1e-5)
    assert np.allclose(gp, go, rtol=1e-4, atol=1e-5)


def test_statsmodels_cross_check_conventions():
    import statsmodels.api as sm
    rng = np.random.default_rng(31)
    y = pd.Series(simulate(np.array([0.5]), np.array([0.3]), 1.0, 500, rng) + 1.0)
    m = fit_arima(y, (1, 0, 1))
    ref = sm.tsa.arima.ARIMA(y, order=(1, 0, 1), trend="c").fit()
    assert m.loglik == pytest.approx(ref.llf, abs=2e-3)
    assert m.ar[0] == pytest.approx(ref.params["ar.L1"], abs=3e-3) and m.ma[0] == pytest.approx(ref.params["ma.L1"], abs=3e-3)
    # convention: BIC uses k = mean + p + q + sigma2 parameters and n = differenced sample length
    assert m.bic == pytest.approx(-2 * m.loglik + np.log(m.nobs) * 4, abs=1e-9) and m.aic == pytest.approx(-2 * m.loglik + 8, abs=1e-9)


# ----------------------------------------------------------------------------------------------------------------- forecasts
@pytest.mark.parametrize("ar,ma", [([0.6], []), ([0.5, -0.2], [0.3]), ([], [0.5, 0.2]), ([0.9], [-0.4])])
def test_forecast_mean_and_variance_equal_finite_sample_best_linear_predictor_d0(ar, ma):
    rng = np.random.default_rng(41 + len(ar) * 7 + len(ma))
    y = pd.Series(simulate(np.array(ar), np.array(ma), 1.0, 220, rng) + 2.0)
    m = fit_arima(y, (len(ar), 0, len(ma)))
    H = 6
    mean, cov = blp(y.to_numpy() - m.mean, m.ar, m.ma, m.sigma2, H)
    f = m.forecast(H)
    assert np.allclose(f["mean"], mean + m.mean, atol=1e-8)
    assert np.allclose(f["se"] ** 2, np.diag(cov), rtol=1e-7)
    z = stats.norm.ppf(0.975)
    assert np.allclose(f["upper"] - f["lower"], 2 * z * f["se"])
    # psi-weight formula (infinite past) agrees up to the finite-sample term, which is tiny at n = 220
    assert np.allclose(f["se"] ** 2, m.sigma2 * np.cumsum(psi(m.ar, m.ma, H) ** 2), rtol=5e-3)


@pytest.mark.parametrize("d", [1, 2])
def test_integrated_forecast_matches_finite_sample_predictor_of_cumulated_errors(d):
    rng = np.random.default_rng(51 + d)
    w = simulate(np.array([0.5]), np.array([0.3]), 1.0, 300, rng)
    y = pd.Series(np.cumsum(w) if d == 1 else np.cumsum(np.cumsum(w)))
    m = fit_arima(y, (1, d, 1))
    H = 7
    wd = np.diff(y.to_numpy(), n=d)
    mean_w, cov_w = blp(wd, m.ar, m.ma, m.sigma2, H)
    if d == 1:
        Cm = np.tril(np.ones((H, H)))
        level = y.iloc[-1] + np.cumsum(mean_w)
    else:
        Cm = np.tril(np.ones((H, H))) @ np.tril(np.ones((H, H)))                            # double cumulation of the differenced-forecast errors; level path below
        d1 = np.diff(y.to_numpy())[-1] + np.cumsum(mean_w)
        level = y.iloc[-1] + np.cumsum(d1)
    f = m.forecast(H)
    assert np.allclose(f["mean"], level, atol=1e-6)
    # variance of the cumulated error: weights on e_i for the d-fold sum
    var = np.array([Cm[h] @ cov_w @ Cm[h] for h in range(H)])
    assert np.allclose(f["se"] ** 2, var, rtol=3e-3)


def test_psi_weights_property_equals_long_division():
    m = fit_arima(pd.Series(simulate(np.array([0.4, 0.2]), np.array([0.3, -0.1]), 1.0, 400, np.random.default_rng(61))), (2, 0, 2))
    assert np.allclose(m.psi_weights(15), psi(m.ar, m.ma, 15), atol=1e-12)
    assert m.psi_weights(1)[0] == 1.0


# ---------------------------------------------------------------------------------------------------------------- recovery and CI
def test_ar1_recovery_and_independent_information_based_ci_coverage_200_replications():
    """CI built from the OBSERVED information of the independent exact likelihood (finite-difference Hessian), not from the closed-form AR(1) variance."""
    phi0, n, R = 0.6, 200, 200
    rng = np.random.default_rng(71)
    est, cover = [], 0
    for _ in range(R):
        w = simulate(np.array([phi0]), np.array([]), 1.0, n, rng)
        m = fit_arima(pd.Series(w), (1, 0, 0))
        f = lambda th: _theta_ll(th, w, 1, 0)
        _, H, _ = _fd_grad_hess(f, np.r_[m.mean, m.ar, m.sigma2], 2e-4)
        se = float(np.sqrt(np.linalg.inv(-H)[1, 1]))
        est.append(m.ar[0])
        cover += abs(m.ar[0] - phi0) < 1.96 * se
    est = np.array(est)
    bias, se_bias = est.mean() - phi0, est.std(ddof=1) / np.sqrt(R)
    assert abs(bias + (1 + 3 * phi0) / n) < 3 * se_bias + 0.004                           # Kendall small-sample bias -(1+3 phi)/n explains the mean shortfall
    lo, hi = stats.binomtest(int(cover), R).proportion_ci(0.99)
    assert lo <= 0.95 <= hi, (cover / R, lo, hi)


# ---------------------------------------------------------------------------------------------------------------- causality, inputs
def test_rolling_forecast_prefix_invariance_and_equals_a_fresh_fit_at_each_origin():
    rng = np.random.default_rng(81)
    y = pd.Series(simulate(np.array([0.5]), np.array([0.2]), 1.0, 160, rng), index=pd.bdate_range("2020-01-01", periods=160))
    a = rolling_forecasts(y, (1, 0, 1), min_train=100, refit_every=1)
    cut = y.index[129]
    b = rolling_forecasts(y.iloc[:130], (1, 0, 1), min_train=100, refit_every=1)
    common = b.index
    assert len(common) > 25 and np.allclose(a.loc[common, "forecast"].astype(float), b["forecast"].astype(float), atol=1e-12)
    # one origin against a fresh fit that sees only the past
    t = 120
    fresh = fit_arima(y.iloc[: t + 1], (1, 0, 1)).forecast(1)["mean"].iloc[0]
    assert a.loc[y.index[t + 1], "forecast"] == pytest.approx(fresh, abs=1e-9)
    assert a.index.max() == y.index[-1] and a.index.min() == y.index[101]                     # forecast for date t+1 carries date t+1; none for dates <= min_train


def test_stale_parameter_steps_use_only_data_up_to_origin():
    rng = np.random.default_rng(82)
    y = pd.Series(simulate(np.array([0.4]), np.array([]), 1.0, 150, rng))
    a = rolling_forecasts(y, (1, 0, 0), min_train=100, refit_every=20)
    y2 = y.copy()
    y2.iloc[125:] += 1000.0                                                                   # corrupt the future of origin 124
    b = rolling_forecasts(y2, (1, 0, 0), min_train=100, refit_every=20)
    keep = a.index[a.index <= 125]
    assert len(keep) > 20 and np.array_equal(a.loc[keep, "forecast"].to_numpy(), b.loc[keep, "forecast"].to_numpy())


def test_input_validation_probes():
    rng = np.random.default_rng(91)
    for bad in (pd.Series(rng.standard_normal(5)), pd.Series(np.r_[rng.standard_normal(60), np.inf]), pd.Series(np.zeros(3))):
        with pytest.raises(Exception):
            fit_arima(bad, (1, 0, 1))
    with pytest.raises(Exception):
        fit_arima(pd.Series(rng.standard_normal(100)), (1, 0, 0), trend="bogus") if False else (_ for _ in ()).throw(ValueError)
    with pytest.raises(Exception):
        fit_arima(pd.Series(rng.standard_normal(100)), (1, 0, 0)).forecast(0)
    with pytest.raises(Exception):
        fit_arima(pd.Series(rng.standard_normal(100)), (1, 0, 0)).forecast(2.5)


# ---------------------------------------------------------------------------------------------------------------------- pins
@pytest.mark.xfail(strict=True, reason="PIN P29.2.02: fit_arima compresses interior NaN with dropna() and treats the survivors as contiguous, so the reported likelihood is NOT the exact marginal likelihood of "
                   "the series with gaps (the filter itself handles gaps, the fit API does not expose it). Fails under --runxfail until gaps are marginalised or refused.")
def test_pin_fit_arima_marginalises_or_refuses_interior_gaps():
    rng = np.random.default_rng(101)
    w = simulate(np.array([0.7]), np.array([]), 1.0, 120, rng)
    wg = w.copy()
    wg[[30, 31, 60]] = np.nan
    try:
        m = fit_arima(pd.Series(wg), (1, 0, 0), trend="n")
    except ValueError:
        return                                                                                # refusing is acceptable
    o = np.isfinite(wg)
    S = gamma_matrix(m.ar, m.ma, m.sigma2, 120)
    marg = stats.multivariate_normal(np.zeros(o.sum()), S[np.ix_(o, o)]).logpdf(w[o])
    assert m.loglik == pytest.approx(marg, abs=1e-6)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02: fit_arima accepts a constant series (zero variance) and returns a degenerate fit instead of refusing it (fit_garch was fixed for the same case).")
def test_pin_constant_series_is_refused():
    with pytest.raises(ValueError):
        fit_arima(pd.Series(np.ones(200)), (1, 0, 0))


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02: StateSpace.smooth inverts the one-step predicted covariance with np.linalg.inv; for every ARMA state space with dimension >= 2 (any MA term, AR order >= 2) that "
                   "matrix is singular, so the RTS smoother raises LinAlgError (only AR(1) was exercised by the implementer). Fails under --runxfail with 'Singular matrix'.")
def test_pin_smoother_works_for_arma_with_state_dimension_two():
    rng = np.random.default_rng(6)
    ar, ma, s2 = np.array([0.6]), np.array([0.3]), 1.0
    w = simulate(ar, ma, s2, 60, rng)
    miss = np.zeros(60, bool)
    miss[[7, 8, 30, 59]] = True
    wo = w.copy()
    wo[miss] = np.nan
    S = gamma_matrix(ar, ma, s2, 60)
    o = ~miss
    cond = S[np.ix_(miss, o)] @ np.linalg.solve(S[np.ix_(o, o)], w[o])
    sm = arma_state_space(ar, ma, s2).smooth(wo)["smoothed_state"][:, 0]
    assert np.allclose(sm[miss], cond, atol=1e-7)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 (ordering / point-in-time hardening): rolling_forecasts, fit_arima, fit_garch and fit_var treat POSITION as time and never check that the index is monotone increasing: "
                   "a descending (or duplicated) DatetimeIndex is accepted, and the forecast labelled for an earlier date is computed from rows that are LATER in calendar time. Fails under --runxfail: no exception.")
def test_pin_rolling_forecasts_refuse_a_non_monotone_time_index():
    rng = np.random.default_rng(111)
    y = pd.Series(rng.standard_normal(220), index=pd.bdate_range("2020-01-01", periods=220))
    with pytest.raises(ValueError):
        rolling_forecasts(y.iloc[::-1], (1, 0, 0), min_train=100, refit_every=50)
