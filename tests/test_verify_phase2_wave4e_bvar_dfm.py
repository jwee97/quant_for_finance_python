"""Independent verification (Wave 4e) of P29.3.02 (Minnesota BVAR) and P29.4.01 (dynamic factor model, Bai-Ng criteria). Oracles written fresh: the conjugate matric-normal posterior mean from the
Minnesota prior moments (not from dummy observations), eigen-decomposition based Bai-Ng / PCA, a sequential (univariate-update) Kalman filter for the factor state space. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles

from src.econometrics.factor import bai_ng_criteria, fit_bvar, fit_dynamic_factor, nowcast
from src.econometrics.var import fit_var


# --------------------------------------------------------------------------------------------------------------------- BVAR oracles
def rw_panel(n, k, seed, rho=1.0):
    rng = np.random.default_rng(seed)
    Y = np.zeros((n, k))
    for t in range(1, n):
        Y[t] = rho * Y[t - 1] + rng.standard_normal(k) * np.linspace(0.5, 2.0, k)
    return Y


def design(Y, p):
    n = len(Y)
    X = np.column_stack([np.ones(n - p)] + [Y[p - j: n - j] for j in range(1, p + 1)])
    return Y[p:], X


def prior_scale(Y, p, kind, delta):
    n, k = Y.shape
    if kind == "legacy":
        return np.array([np.std(np.diff(Y[:, i])) if delta == 1.0 else np.std(Y[:, i]) for i in range(k)])
    out = []
    for i in range(k):
        y, X = design(Y[:, [i]], p)
        e = y[:, 0] - X @ np.linalg.lstsq(X, y[:, 0], rcond=None)[0]
        out.append(np.sqrt(e @ e / (len(y) - p - 1)))
    return np.array(out)


def conjugate_posterior_mean(Y, p, lam, delta, decay, kind):
    """B_post = (X'X + Omega^-1)^-1 (X'Y + Omega^-1 B0): matric-normal prior B | Sigma ~ MN(B0, Sigma, Omega) with Omega_jj = lam^2 / (l^(2 decay) sigma_j^2) for the coefficient on variable j at lag l,
    own-first-lag prior mean delta, other means 0, a (practically) flat prior on the intercept (precision 1e-12)."""
    n, k = Y.shape
    sig = prior_scale(Y, p, kind, delta)
    y, X = design(Y, p)
    K = 1 + k * p
    prec = np.zeros(K)
    prec[0] = 1e-12
    B0 = np.zeros((K, k))
    for l in range(1, p + 1):
        for j in range(k):
            prec[1 + (l - 1) * k + j] = (l ** decay) ** 2 * sig[j] ** 2 / lam ** 2
        if l == 1:
            B0[1: 1 + k] = delta * np.eye(k)
    Oinv = np.diag(prec)
    return np.linalg.solve(X.T @ X + Oinv, X.T @ y + Oinv @ B0), B0, prec


def coef_matrix(r):
    return np.vstack([r.intercept[None, :]] + [r.coefs[j].T for j in range(r.p)])


@pytest.mark.parametrize("p,lam,delta,decay,kind", [(1, 0.2, 1.0, 1.0, "legacy"), (2, 0.1, 1.0, 1.0, "legacy"), (2, 0.5, 0.0, 2.0, "legacy"), (3, 0.3, 1.0, 0.5, "legacy"),
                                                    (1, 0.2, 1.0, 1.0, "ar_residual"), (2, 0.15, 0.5, 1.5, "ar_residual"), (3, 0.25, 1.0, 1.0, "ar_residual")])
def test_posterior_mean_equals_closed_form_conjugate_posterior_from_prior_moments(p, lam, delta, decay, kind):
    Y = rw_panel(90, 4, 1 + p)
    r = fit_bvar(pd.DataFrame(Y), p, lam=lam, decay=decay, random_walk_mean=delta, scale=kind)
    B, _, _ = conjugate_posterior_mean(Y, p, lam, delta, decay, kind)
    assert np.allclose(coef_matrix(r), B, atol=1e-8, rtol=1e-8)


def test_limiting_cases_lam_infinity_is_ols_and_lam_zero_is_the_prior_mean_with_data_implied_intercept():
    Y = rw_panel(80, 3, 7)
    df = pd.DataFrame(Y)
    ols = fit_var(df, 2)
    assert np.allclose(coef_matrix(fit_bvar(df, 2, lam=np.inf)), coef_matrix(ols), atol=1e-9)
    assert np.allclose(coef_matrix(fit_bvar(df, 2, lam=1e9)), coef_matrix(ols), atol=1e-5)
    r0 = fit_bvar(df, 2, lam=1e-7, random_walk_mean=1.0)
    _, B0, _ = conjugate_posterior_mean(Y, 2, 1.0, 1.0, 1.0, "legacy")
    assert np.allclose(coef_matrix(r0)[1:], B0[1:], atol=1e-5)                                         # lag coefficients equal the prior mean (own lag 1, rest 0)
    y, X = design(Y, 2)
    c_implied = (y - X[:, 1:] @ B0[1:]).mean(axis=0)
    assert np.allclose(r0.intercept, c_implied, atol=1e-5)                                              # CONVENTION: the intercept has a diffuse prior, so it does NOT go to zero but to the data-implied value
    d = [np.abs(coef_matrix(fit_bvar(df, 2, lam=l))[1:] - coef_matrix(ols)[1:]).max() for l in (1.0, 0.3, 0.1, 0.03)]
    assert all(a < b for a, b in zip(d, d[1:]))                                                         # shrinkage monotone: further from OLS as lam falls
    h = [np.abs(coef_matrix(fit_bvar(df, 2, lam=l))[1:] - B0[1:]).max() for l in (1.0, 0.3, 0.1, 0.03)]
    assert all(a > b for a, b in zip(h, h[1:]))


def test_sum_of_coefficients_and_initial_observation_dummies_follow_their_documented_convention():
    Y = rw_panel(70, 3, 9)
    k, p = 3, 2
    lam, mu, co = 0.2, 2.0, 1.5
    r = fit_bvar(pd.DataFrame(Y), p, lam=lam, sum_coef_mu=mu, co_persistence=co)
    sig = prior_scale(Y, p, "legacy", 1.0)
    y, X = design(Y, p)
    ybar = Y[:p].mean(axis=0)
    Yd, Xd = [], []
    for l in range(1, p + 1):
        Xd_l = np.zeros((k, 1 + k * p))
        Xd_l[:, 1 + (l - 1) * k: 1 + l * k] = np.diag(sig) * l / lam
        Xd.append(Xd_l)
        Yd.append(np.diag(sig) / lam if l == 1 else np.zeros((k, k)))
    Yd.append(np.diag(sig)); Xd.append(np.zeros((k, 1 + k * p)))
    Yd.append(np.zeros((1, k))); Xd.append(np.array([[1e-6] + [0.0] * (k * p)]))
    Yd.append(np.diag(ybar) * mu); Xd.append(np.hstack([np.zeros((k, 1))] + [np.diag(ybar) * mu] * p))                 # weight mu (= 1/tau): larger = tighter
    Yd.append((ybar * co)[None, :]); Xd.append(np.hstack([[co], np.tile(ybar * co, p)])[None, :])
    B = np.linalg.lstsq(np.vstack([X] + Xd), np.vstack([y] + Yd), rcond=None)[0]
    assert np.allclose(coef_matrix(r), B, atol=1e-9)


def test_returned_sigma_is_ols_style_residual_covariance_not_the_conjugate_posterior():
    Y = rw_panel(60, 3, 11)
    r = fit_bvar(pd.DataFrame(Y), 1, lam=0.1)
    B, _, _ = conjugate_posterior_mean(Y, 1, 0.1, 1.0, 1.0, "legacy")
    y, X = design(Y, 1)
    U = y - X @ B
    assert np.allclose(r.sigma_u, U.T @ U / (len(y) - X.shape[1]), atol=1e-9)                           # documented simplification: the prior's contribution to Sigma is ignored
    assert np.isnan(r.se.to_numpy()).all()                                                               # no posterior standard errors are provided


def test_default_prior_scale_is_not_the_banbura_giannone_reichlin_choice():
    """Finding (not a defect of the closed form): the default scale uses sd of first differences (or levels); BGR's sigma_i is the residual sd of a univariate AR(p). They differ materially for a
    stationary series with modest persistence, so the docstring's 'BGR 2010' label applies only with scale='ar_residual'."""
    rng = np.random.default_rng(13)
    Y = np.column_stack([np.zeros(400), np.zeros(400)])
    for t in range(1, 400):
        Y[t] = 0.3 * Y[t - 1] + rng.standard_normal(2)
    s_leg, s_ar = prior_scale(Y, 2, "legacy", 1.0), prior_scale(Y, 2, "ar_residual", 1.0)
    assert np.all(np.abs(s_leg / s_ar - 1) > 0.05)
    a = coef_matrix(fit_bvar(pd.DataFrame(Y), 2, lam=0.1))
    b = coef_matrix(fit_bvar(pd.DataFrame(Y), 2, lam=0.1, scale="ar_residual"))
    assert np.abs(a - b).max() > 1e-3


@pytest.mark.xfail(strict=True, reason="PIN P29.3.02: fit_bvar(theta=...) -- the documented cross-variable tightness -- has NO effect: the dummy block is multiplied elementwise by a matrix with a unit diagonal, "
                   "so the off-diagonal prior entries it was meant to create are zero and every theta gives the same posterior. Fails under --runxfail: posteriors are identical.")
def test_pin_cross_variable_tightness_theta_changes_the_posterior():
    Y = rw_panel(80, 3, 15)
    a = coef_matrix(fit_bvar(pd.DataFrame(Y), 2, lam=0.2, theta=1.0))
    b = coef_matrix(fit_bvar(pd.DataFrame(Y), 2, lam=0.2, theta=0.3))
    assert np.abs(a - b).max() > 1e-6


def test_bvar_improves_on_ols_one_step_forecasts_in_large_n_small_t_with_mc_se():
    R, N, T = 100, 20, 60
    rng = np.random.default_rng(21)
    lr, wins = [], 0
    for _ in range(R):
        A = 0.7 * np.eye(N) + 0.075 * rng.standard_normal((N, N)) / np.sqrt(N) * 2
        ev = np.max(np.abs(np.linalg.eigvals(A)))
        A = A * min(1.0, 0.95 / ev)
        Y = np.zeros((T + 101, N))
        for t in range(1, T + 101):
            Y[t] = A @ Y[t - 1] + rng.standard_normal(N)
        Y = Y[100:]
        tr, te = Y[:T], Y[T]
        e_ols = ((fit_var(pd.DataFrame(tr), 1).forecast(1).to_numpy()[0] - te) ** 2).sum()
        e_b = ((fit_bvar(pd.DataFrame(tr), 1, lam=0.2, random_walk_mean=0.0, scale="ar_residual").forecast(1).to_numpy()[0] - te) ** 2).sum()
        lr.append(np.log(e_b / e_ols))
        wins += e_b < e_ols
    lr = np.array(lr)
    assert lr.mean() < -3 * lr.std(ddof=1) / np.sqrt(R) and wins / R > 0.7


# ---------------------------------------------------------------------------------------------------------------------------- DFM
def factor_panel(N, T, r, seed, phi=0.5, noise=1.0):
    rng = np.random.default_rng(seed)
    F = np.zeros((T, r))
    for t in range(1, T):
        F[t] = phi * F[t - 1] + rng.standard_normal(r)
    L = rng.standard_normal((N, r))
    return F, L, F @ L.T + noise * rng.standard_normal((T, N))


def test_bai_ng_criteria_equal_fresh_definitions_via_eigen_decomposition():
    _, _, X = factor_panel(30, 90, 2, 3)
    df = pd.DataFrame(X)
    t = bai_ng_criteria(df, 6)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    T, N = Z.shape
    lam = np.sort(np.linalg.eigvalsh(Z @ Z.T))[::-1]                                                     # eigenvalues of ZZ' (same non-zero spectrum as Z'Z)
    for k in range(1, 7):
        V = lam[k:].sum() / (N * T)
        c2 = min(N, T)
        assert t.loc[k, "ic1"] == pytest.approx(np.log(V) + k * (N + T) / (N * T) * np.log(N * T / (N + T)), abs=1e-10)
        assert t.loc[k, "ic2"] == pytest.approx(np.log(V) + k * (N + T) / (N * T) * np.log(c2), abs=1e-10)
        assert t.loc[k, "ic3"] == pytest.approx(np.log(V) + k * np.log(c2) / c2, abs=1e-10)
        assert t.loc[k, "variance_share"] == pytest.approx(lam[:k].sum() / lam.sum(), abs=1e-10)


def test_bai_ng_selection_rates_200_replications_with_mc_se_and_the_ic3_weakness():
    R = 200
    hits = {"ic1": 0, "ic2": 0, "ic3": 0}
    for s in range(R):
        _, _, X = factor_panel(100, 200, 3, 500 + s)
        tab = bai_ng_criteria(pd.DataFrame(X), 8)
        for c in hits:
            hits[c] += int(tab[c].idxmin()) == 3
    assert hits["ic1"] / R >= 0.95 and hits["ic2"] / R >= 0.95                                            # the recommended criteria meet the literal 95 percent at adequate N, T
    assert hits["ic3"] / R < 0.95                                                                         # IC3 does NOT (measured ~0.86 here; implementer measured 0.615): recorded, see the pin


@pytest.mark.xfail(strict=True, reason="PIN P29.4.01: criterion 'Bai-Ng IC selects the true r in at least 95 percent of 200 replications for adequate N,T' is met by IC1 and IC2 (100 percent at N=100, T=200) but "
                   "NOT by IC3, which bai_ng_criteria returns on equal footing with no selector or default (independent Monte Carlo: IC3 about 0.86 at N=100, T=200). Fails under --runxfail on the IC3 rate.")
def test_pin_every_returned_bai_ng_criterion_selects_the_true_r_at_adequate_n_t():
    R, ok = 200, {"ic1": 0, "ic2": 0, "ic3": 0}
    for s in range(R):
        _, _, X = factor_panel(100, 200, 3, 500 + s)
        tab = bai_ng_criteria(pd.DataFrame(X), 8)
        for c in ok:
            ok[c] += int(tab[c].idxmin()) == 3
    assert min(ok.values()) / R >= 0.95, ok


def test_pca_step_and_factor_space_convergence():
    F, L, X = factor_panel(60, 150, 2, 31)
    r = fit_dynamic_factor(pd.DataFrame(X), 2, 1)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    w, V = np.linalg.eigh(Z @ Z.T / (60 * 150))
    Fh = V[:, ::-1][:, :2] * np.sqrt(150)
    assert np.degrees(subspace_angles(Fh, r.pca_factors.to_numpy()).max()) < 1e-6                         # same PCA factor space as the eigen-decomposition of ZZ'/(NT)
    assert np.allclose(np.abs(Z.T @ Fh / 150), np.abs(r.loadings.to_numpy()), atol=1e-6) or np.allclose(np.abs((Z.T @ r.pca_factors.to_numpy()) / 150), np.abs(r.loadings.to_numpy()), atol=1e-6)
    ang = {}
    for N, T in ((15, 40), (40, 100), (100, 250)):
        a = []
        for s in range(20):
            F, _, X = factor_panel(N, T, 2, 700 + s)
            Zs = (X - X.mean(0)) / X.std(0, ddof=1)
            u, sv, vt = np.linalg.svd(Zs, full_matrices=False)
            a.append(np.degrees(subspace_angles(F, u[:, :2]).max()))
        ang[(N, T)] = (np.mean(a), np.std(a, ddof=1) / np.sqrt(20))
    m = [v[0] for v in ang.values()]
    assert m[0] > m[1] + 2 * ang[(40, 100)][1] and m[1] > m[2] + 2 * ang[(100, 250)][1] and m[2] < 12


def _sequential_kalman(model, z):
    """univariate (sequential) measurement update, a different algorithm from the joint update used in production; returns filtered states and the log-likelihood."""
    T, Zm, H, Q, R = model.T, model.Z, np.diag(np.diag(model.H)), model.Q, model.R
    k = T.shape[0]
    a = np.zeros(k)
    P = model._initial_cov()
    ll, out = 0.0, []
    for t in range(len(z)):
        for i in range(Zm.shape[0]):
            if not np.isfinite(z[t, i]):
                continue
            zi = Zm[i]
            F = zi @ P @ zi + H[i, i]
            v = z[t, i] - zi @ a
            K = P @ zi / F
            a = a + K * v
            P = P - np.outer(K, zi @ P)
            ll -= 0.5 * (np.log(2 * np.pi * F) + v * v / F)
        out.append(a.copy())
        a = T @ a
        P = T @ P @ T.T + R @ Q @ R.T
    return np.array(out), ll


@pytest.mark.parametrize("missing", [0.0, 0.1])
def test_kalman_step_equals_fresh_sequential_filter_including_missing_values(missing):
    F, L, X = factor_panel(12, 70, 2, 41)
    rng = np.random.default_rng(2)
    Xm = X.copy()
    if missing:
        Xm[rng.random(X.shape) < missing] = np.nan
        Xm[-2:, :4] = np.nan                                                                              # plus a ragged edge
    r = fit_dynamic_factor(pd.DataFrame(Xm), 2, 1)
    Z = ((pd.DataFrame(Xm) - r.mean) / r.std).to_numpy()
    filt, ll = _sequential_kalman(r.model, Z)
    assert np.allclose(filt[:, :2], r.filtered_factors.to_numpy(), atol=1e-7)
    assert ll == pytest.approx(r.loglik, abs=1e-6)


def test_common_component_recovery_improves_with_n_and_t_and_ragged_edge_nowcast_is_filtered_not_smoothed():
    rcs = []
    for N, T in ((15, 50), (60, 200)):
        F, L, X = factor_panel(N, T, 2, 51)
        r = fit_dynamic_factor(pd.DataFrame(X), 2, 1)
        truth = F @ L.T
        rcs.append(np.corrcoef(r.common_component().to_numpy().ravel(), truth.ravel())[0, 1])
    assert rcs[1] > rcs[0] and rcs[1] > 0.95
    F, L, X = factor_panel(40, 160, 2, 52)
    dense = fit_dynamic_factor(pd.DataFrame(X), 2, 1)
    Xr = X.copy()
    Xr[-3:, :15] = np.nan
    rag = fit_dynamic_factor(pd.DataFrame(Xr), 2, 1)
    fill = nowcast(rag, rag.columns[0], pd.DataFrame(Xr, columns=rag.columns))
    assert fill.notna().all()
    err_rag = np.abs(fill.to_numpy()[-3:] - X[-3:, 0])
    assert err_rag.mean() < 3 * X[:, 0].std()                                                              # sane magnitude; accuracy statement is the MC above


def test_nowcast_and_forecast_use_no_data_after_the_origin_when_fitted_on_data_up_to_the_origin():
    F, L, X = factor_panel(25, 180, 2, 61)
    origin = 120
    past = fit_dynamic_factor(pd.DataFrame(X[: origin + 1]), 2, 1)
    X2 = X.copy()
    X2[origin + 1:] = 1e3 * np.random.default_rng(0).standard_normal(X2[origin + 1:].shape)
    past2 = fit_dynamic_factor(pd.DataFrame(X2[: origin + 1]), 2, 1)
    assert np.array_equal(past.filtered_factors.to_numpy(), past2.filtered_factors.to_numpy())             # a fit that sees only the past is blind to the future (trivial but explicit)
    assert np.array_equal(past.forecast(3).to_numpy(), past2.forecast(3).to_numpy())
    full = fit_dynamic_factor(pd.DataFrame(X), 2, 1)
    assert not np.allclose(full.loadings.to_numpy(), past.loadings.to_numpy())                             # parameters estimated on the full sample carry the future: refit per origin is required
    # nowcast() with an extended panel does not silently extend the filter: dates beyond the fit are NaN, not filled from future information
    Xe = X[: origin + 11].copy()
    Xe[origin + 1:, 0] = np.nan
    ext = nowcast(past, past.columns[0], pd.DataFrame(Xe, columns=past.columns))
    assert ext.iloc[origin + 1:].isna().all() and ext.iloc[: origin + 1].notna().all()
