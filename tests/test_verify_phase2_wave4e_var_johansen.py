"""Independent verification (Wave 4e) of P29.2.03: VAR / VECM / Johansen / IRF / FEVD / Granger / bootstrap IRF bands. All oracles are written fresh from primary formulas (Lutkepohl OLS, companion-matrix
IRF, Johansen's reduced-rank regression solved with a different eigen-routine, Monte Carlo of the asymptotic trace distribution). statsmodels is a cross-check only. Synthetic data only."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import linalg, stats

from src.econometrics.var import fit_var, fit_vecm, irf_bootstrap, johansen, select_var_order

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------------------------------------------------- fresh oracles
def var_dgp(n, A_list, S, rng, c=None, burn=200):
    k = S.shape[0]
    p = len(A_list)
    L = np.linalg.cholesky(S)
    Y = np.zeros((n + burn, k))
    c = np.zeros(k) if c is None else c
    for t in range(p, n + burn):
        Y[t] = c + sum(A_list[j] @ Y[t - 1 - j] for j in range(p)) + L @ rng.standard_normal(k)
    return Y[burn:]


def ols_var(Y, p):
    n, k = Y.shape
    Z = np.column_stack([np.ones(n - p)] + [Y[p - j: n - j] for j in range(1, p + 1)])
    B = np.linalg.solve(Z.T @ Z, Z.T @ Y[p:])
    U = Y[p:] - Z @ B
    return B, U, Z


def companion(As):
    k, p = As[0].shape[0], len(As)
    C = np.zeros((k * p, k * p))
    C[:k] = np.hstack(As)
    C[k:, :-k] = np.eye(k * (p - 1))
    return C


def phi_via_companion(As, H):
    k, p = As[0].shape[0], len(As)
    C = companion(As)
    J = np.zeros((k, k * p))
    J[:, :k] = np.eye(k)
    out, M = [], np.eye(k * p)
    for _ in range(H):
        out.append(J @ M @ J.T)
        M = C @ M
    return np.stack(out)


def johansen_fresh(Y, p, case):
    """Johansen (1988, 1991) reduced-rank ML. case: 'n' no deterministic, 'co' unrestricted constant, 'ci' restricted constant. Generalised symmetric eigenproblem via scipy.linalg.eigh."""
    n, k = Y.shape
    dY = np.diff(Y, axis=0)
    T = len(dY) - p
    D0 = dY[p:]
    L1 = Y[p:-1]
    lagd = [dY[p - j: len(dY) - j] for j in range(1, p + 1)]
    W = np.column_stack(lagd + ([np.ones(T)] if case == "co" else [])) if (p or case == "co") else np.zeros((T, 0))
    X1 = np.column_stack([L1, np.ones(T)]) if case == "ci" else L1
    if W.shape[1]:
        P = W @ np.linalg.solve(W.T @ W, W.T)
        R0, R1 = D0 - P @ D0, X1 - P @ X1
    else:
        R0, R1 = D0, X1
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    M = S01 @ np.linalg.solve(S00, S01.T) if False else S01.T @ np.linalg.solve(S00, S01)
    lam, vec = linalg.eigh(M, S11)
    o = np.argsort(-lam)
    lam, vec = lam[o], vec[:, o]
    lam_k = lam[:k]
    trace = np.array([-T * np.sum(np.log(1 - lam_k[r:])) for r in range(k)])
    maxeig = -T * np.log(1 - lam_k)
    return {"lam": lam_k, "trace": trace, "maxeig": maxeig, "T": T, "vec": vec, "S00": S00, "S01": S01, "S11": S11, "R0": R0, "R1": R1}


A1 = np.array([[0.5, 0.1, 0.0], [0.2, 0.4, 0.1], [0.0, 0.1, 0.3]])
A2 = np.array([[0.1, 0.0, 0.0], [0.0, -0.1, 0.05], [0.0, 0.0, 0.1]])
SIG = np.array([[1, .3, 0], [.3, 1, .2], [0, .2, 1]])


def frame(Y):
    return pd.DataFrame(Y, columns=list("xyz")[: Y.shape[1]], index=pd.bdate_range("2010-01-01", periods=len(Y)))


# ---------------------------------------------------------------------------------------------------------------------- VAR core
@pytest.mark.parametrize("p", [1, 2, 3])
def test_var_ols_residuals_information_criteria_and_forecast_against_normal_equations(p):
    rng = np.random.default_rng(10 + p)
    Y = var_dgp(300, [A1, A2][:p] + [0.05 * np.eye(3)] * max(0, p - 2), SIG, rng, c=np.array([0.1, 0.0, -0.1]))
    r = fit_var(frame(Y), p)
    B, U, Z = ols_var(Y, p)
    n = len(U)
    assert np.allclose(r.intercept, B[0], atol=1e-10)
    for j in range(p):
        assert np.allclose(r.coefs[j], B[1 + 3 * j: 4 + 3 * j].T, atol=1e-10)
    assert np.allclose(r.sigma_u, U.T @ U / (n - Z.shape[1]), atol=1e-12)                       # degrees-of-freedom corrected, as documented
    ml = U.T @ U / n
    m = 3 * (3 * p + 1)
    ll = -0.5 * n * (3 * np.log(2 * np.pi) + np.linalg.slogdet(ml)[1] + 3)
    assert r.loglik == pytest.approx(ll, abs=1e-8)
    assert r.aic == pytest.approx(-2 * ll + 2 * m, abs=1e-8) and r.bic == pytest.approx(-2 * ll + np.log(n) * m, abs=1e-8)
    assert r.hqic == pytest.approx(-2 * ll + 2 * np.log(np.log(n)) * m, abs=1e-8)
    # recursion forecast
    hist = [Y[-1 - j] for j in range(p)]
    want = []
    for _ in range(5):
        y = B[0] + sum(B[1 + 3 * j: 4 + 3 * j].T @ hist[j] for j in range(p))
        hist = [y] + hist[:-1]
        want.append(y)
    assert np.allclose(r.forecast(5).to_numpy(), np.array(want), atol=1e-10)
    # MSE matrices: Sigma_h = sum Phi_i Sigma_u Phi_i'
    phi = phi_via_companion(list(r.coefs), 4)
    acc = np.zeros((3, 3))
    for h, S_h in enumerate(r.forecast_cov(4)):
        acc = acc + phi[h] @ r.sigma_u @ phi[h].T
        assert np.allclose(S_h, acc, atol=1e-10)


def test_yule_walker_var1_is_close_to_ols_and_order_selection_matches_formula():
    rng = np.random.default_rng(20)
    Y = var_dgp(2000, [A1], SIG, rng)
    Yc = Y - Y.mean(0)
    G0 = Yc.T @ Yc / len(Yc)
    G1 = Yc[1:].T @ Yc[:-1] / len(Yc)
    A_yw = G1 @ np.linalg.inv(G0)
    assert np.allclose(A_yw, fit_var(frame(Y), 1).coefs[0], atol=5e-3)                          # asymptotically equivalent estimators agree at O(1/n)
    tab = select_var_order(frame(var_dgp(400, [A1, A2], SIG, rng)), 5)
    Y2 = var_dgp(400, [A1, A2], SIG, np.random.default_rng(21))
    maxlag = 5
    for p in range(1, 6):
        y = Y2[maxlag:]
        X = np.column_stack([np.ones(len(y))] + [Y2[maxlag - j: len(Y2) - j] for j in range(1, p + 1)])
        U = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        n = len(y)
        ld = np.linalg.slogdet(U.T @ U / n)[1]
        nfree = p * 9 + 3                                                                         # convention: includes the intercepts (the same for every p: ranking unchanged vs Lutkepohl p k^2)
        t2 = select_var_order(frame(Y2), 5)
        assert t2.loc[p, "aic"] == pytest.approx(ld + 2 * nfree / n, abs=1e-10) and t2.loc[p, "bic"] == pytest.approx(ld + np.log(n) * nfree / n, abs=1e-10)
    assert tab["bic"].idxmin() <= 2


def test_companion_stability_boundary_and_irf_fevd_from_companion_powers():
    rng = np.random.default_rng(30)
    for rho, stable in ((0.97, True), (1.03, False)):
        Y = var_dgp(500, [np.diag([rho, 0.3, 0.2])], np.eye(3), rng, burn=0) if rho < 1 else np.cumsum(rng.standard_normal((120, 3)) * 0.1, axis=0) * 0 + var_dgp(120, [np.diag([rho, 0.3, 0.2])], np.eye(3), rng, burn=0)
        r = fit_var(frame(Y), 1)
        rad = max(abs(np.linalg.eigvals(companion(list(r.coefs)))))
        assert r.is_stable() == (rad < 1)
        if rho == 1.03:
            assert rad > 1 - 0.05                                                                 # the estimate is near/above the unit circle for the explosive DGP
    r2 = fit_var(frame(var_dgp(400, [A1, A2], SIG, rng)), 2)
    # explicit stability by power iteration of the companion matrix (independent of eigvals)
    C = companion(list(r2.coefs))
    assert (np.linalg.norm(np.linalg.matrix_power(C, 200), 2) < 1e-3) == r2.is_stable()
    phi = phi_via_companion(list(r2.coefs), 12)
    assert np.allclose(r2.ma_representation(12), phi, atol=1e-10) and np.allclose(r2.irf(12, orthogonal=False), phi, atol=1e-10)
    P = np.linalg.cholesky(r2.sigma_u)
    orth = np.einsum("hij,jk->hik", phi, P)
    assert np.allclose(r2.irf(12), orth, atol=1e-10) and np.allclose(r2.irf(1)[0], P)
    num = np.cumsum(orth ** 2, axis=0)
    fe = num / num.sum(axis=2, keepdims=True)
    assert np.allclose(r2.fevd(12), fe, atol=1e-12) and np.allclose(fe.sum(axis=2), 1.0)
    # the Cholesky ordering matters (documented): reversing the order changes the response of the first variable to the second shock
    rev = fit_var(frame(var_dgp(400, [A1, A2], SIG, np.random.default_rng(31))).iloc[:, ::-1], 2)
    assert not np.allclose(np.sort(np.abs(rev.irf(1)[0]).ravel()), np.sort(np.abs(np.linalg.cholesky(fit_var(frame(var_dgp(400, [A1, A2], SIG, np.random.default_rng(31))), 2).sigma_u)).ravel()))


def test_granger_block_wald_equals_classical_f_from_restricted_unrestricted_rss():
    rng = np.random.default_rng(40)
    A = np.diag([0.5, 0.4, 0.3])
    A[0, 1] = 0.25
    Y = var_dgp(250, [A, 0.1 * np.eye(3)], SIG, rng)
    r = fit_var(frame(Y), 2)
    g = r.granger("x", "y")
    B, U, Z = ols_var(Y, 2)
    yi = Y[2:, 0]
    keep = [0, 1, 2, 3, 4, 5, 6][:1] + [c for c in range(1, 7) if c not in (2, 5)]                    # drop the two lags of y from the x-equation
    Zr = Z[:, keep]
    rss_u = float(((yi - Z @ np.linalg.lstsq(Z, yi, rcond=None)[0]) ** 2).sum())
    rss_r = float(((yi - Zr @ np.linalg.lstsq(Zr, yi, rcond=None)[0]) ** 2).sum())
    dof = len(yi) - Z.shape[1]
    F = ((rss_r - rss_u) / 2) / (rss_u / dof)
    assert g["F"] == pytest.approx(F, rel=1e-9) and g["F_pvalue"] == pytest.approx(stats.f.sf(F, 2, dof), rel=1e-9) and g["df"] == 2
    assert g["chi2"] == pytest.approx(2 * F, rel=1e-9)


# -------------------------------------------------------------------------------------------------------------------------- Johansen
@pytest.mark.parametrize("det_order,case", [(-1, "n"), (0, "co")])
@pytest.mark.parametrize("p", [1, 2])
def test_johansen_statistics_equal_fresh_reduced_rank_regression(det_order, case, p):
    rng = np.random.default_rng(50 + p)
    e = rng.standard_normal((320, 3))
    Y = np.cumsum(e, axis=0)
    Y[:, 1] = 0.5 * Y[:, 0] + rng.standard_normal(320) * 0.7                                          # a planted cointegrating relation
    mine = johansen_fresh(Y, p, case)
    prod = johansen(frame(Y), p, det_order)
    assert np.allclose(prod["eigenvalues"], mine["lam"], atol=1e-10)
    assert np.allclose(prod["trace"], mine["trace"], atol=1e-8) and np.allclose(prod["max_eig"], mine["maxeig"], atol=1e-8)
    assert prod["n_obs"] == mine["T"]                                                                  # effective sample T = n - p - 1


def _asym_trace_quantile(case, k, drift, n=3000, R=1200, seed=0):
    rng = np.random.default_rng(seed)
    q = []
    for _ in range(R):
        Y = np.cumsum(drift + rng.standard_normal((n, k)), axis=0)
        q.append(johansen_fresh(Y, 0, case)["trace"][0])
    return np.quantile(q, 0.95)


def test_critical_values_correspond_to_the_deterministic_case_they_are_paired_with():
    """Independent Monte Carlo of the asymptotic 95 percent trace quantile (rank 0 against k) vs the tables the production code uses."""
    from statsmodels.tsa.coint_tables import c_sjt
    k = 2
    assert _asym_trace_quantile("n", k, 0.0, seed=1) == pytest.approx(c_sjt(k, -1)[1], abs=0.5)         # no deterministic term: matches the table used for det_order=-1
    with_drift = _asym_trace_quantile("co", k, 0.3, seed=2)
    assert with_drift == pytest.approx(c_sjt(k, 0)[1], abs=0.6)                                          # unrestricted constant WITH a drift in the data: matches the table for det_order=0
    no_drift = _asym_trace_quantile("co", k, 0.0, seed=3)
    assert no_drift > c_sjt(k, 0)[1] + 1.3                                                               # WITHOUT drift the true quantile is clearly larger: the det_order=0 test is oversized on zero-drift data


@pytest.mark.xfail(strict=True, reason="PIN P29.2.03: johansen(det_order=0) pairs the unrestricted-constant statistic with critical values that are valid only when the series have a drift. On driftless "
                   "random walks the asymptotic rejection rate of the 5 percent trace test is about 0.12-0.14 (independent Monte Carlo, n=2000, k=2), and the result carries no warning or alternative table. "
                   "Fails under --runxfail: size 0.12 > 0.05 + 3 SE.")
def test_pin_johansen_size_on_driftless_random_walks_is_nominal_or_flagged():
    rng = np.random.default_rng(60)
    R, n = 300, 2000
    rej = 0
    for _ in range(R):
        j = johansen(frame(np.cumsum(rng.standard_normal((n, 2)), axis=0)), 1, 0)
        rej += j["trace"][0] > j["trace_cv"][0, 1]
    assert rej / R < 0.05 + 3 * np.sqrt(0.05 * 0.95 / R)


def test_johansen_size_is_nominal_when_the_data_have_the_drift_the_table_assumes():
    rng = np.random.default_rng(61)
    R, n = 400, 1500
    rej = 0
    for _ in range(R):
        j = johansen(frame(np.cumsum(0.3 + rng.standard_normal((n, 2)), axis=0)), 1, 0)
        rej += j["trace"][0] > j["trace_cv"][0, 1]
    lo, hi = stats.binomtest(rej, R).proportion_ci(0.999)
    assert lo <= 0.05 <= hi, (rej / R, lo, hi)


# ----------------------------------------------------------------------------------------------------------------------------- VECM
def coint_dgp(n, rng, alpha=-0.3, beta=-2.0):
    e = rng.standard_normal((n, 3))
    x = np.cumsum(e[:, 0]) + 0.2 * rng.standard_normal(n)
    z = np.cumsum(e[:, 1])
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] + alpha * (y[t - 1] + beta * x[t - 1]) + 0.5 * e[t, 2]
    return np.column_stack([y, x, z])


def test_vecm_matches_concentrated_ml_pi_loglik_and_normalisation():
    rng = np.random.default_rng(70)
    Y = coint_dgp(500, rng)
    for det, case in (("co", "co"), ("n", "n"), ("ci", "ci")):
        res = fit_vecm(frame(Y), rank=1, k_ar_diff=1, deterministic=det)
        f = johansen_fresh(Y, 1, case)
        beta = f["vec"][:, :1]
        beta = beta / beta[0, 0]
        alpha = f["S01"] @ beta @ np.linalg.inv(beta.T @ f["S11"] @ beta)
        Pi = alpha @ beta.T
        pi_prod = res.pi
        assert np.allclose(pi_prod, Pi, atol=1e-7), det
        b = res.beta.to_numpy()[:, 0]
        assert b[0] == pytest.approx(1.0)                                                          # normalised on the first variable
        T = f["T"]
        ll = -0.5 * T * (3 * np.log(2 * np.pi) + np.linalg.slogdet(f["S00"])[1] + np.log(1 - f["lam"][0]) + 3)
        assert res.loglik == pytest.approx(ll, abs=1e-6), det
    # identification: Pi is invariant to the scale of beta, alpha scales inversely
    r = fit_vecm(frame(Y), 1, 1, "co")
    assert np.allclose(r.alpha.to_numpy() @ r.beta.to_numpy().T, r.pi)


def test_vecm_parameter_recovery_with_mc_se():
    rng = np.random.default_rng(71)
    R, n = 120, 500
    fits = [fit_vecm(frame(Y), 1, 1, "co") for Y in (coint_dgp(n, rng) for _ in range(R))]
    est = np.array([[f.beta.to_numpy()[1, 0], f.alpha.to_numpy()[0, 0]] for f in fits])
    se = est.std(axis=0, ddof=1) / np.sqrt(R)
    assert abs(est[:, 0].mean() + 2.0) < 4 * se[0] + 0.02                                              # beta_x (superconsistent): normalised vector (1, -2, 0)' for the spread y - 2x
    assert abs(est[:, 1].mean() + 0.3) < 4 * se[1] + 0.04                                              # alpha_y: adjustment speed


# ------------------------------------------------------------------------------------------------------------------- bootstrap IRF bands
def _true_irf(A, S, steps):
    return np.einsum("hij,jk->hik", phi_via_companion([A], steps), np.linalg.cholesky(S))


def test_bootstrap_irf_band_mechanics_seed_order_and_level_monotone():
    rng = np.random.default_rng(80)
    r = fit_var(frame(var_dgp(300, [A1], SIG, rng)), 1)
    a, b = irf_bootstrap(r, 6, 199, 0.9, seed=3), irf_bootstrap(r, 6, 199, 0.9, seed=3)
    assert np.array_equal(a["lower"], b["lower"]) and np.array_equal(a["upper"], b["upper"])
    assert (a["lower"] <= a["upper"]).all() and np.allclose(a["irf"], r.irf(6))
    w99 = irf_bootstrap(r, 6, 199, 0.99, seed=3)
    assert ((w99["upper"] - w99["lower"]) >= (a["upper"] - a["lower"]) - 1e-12).all()
    assert not np.array_equal(a["lower"], irf_bootstrap(r, 6, 199, 0.9, seed=4)["lower"])
    for bad in (dict(n_boot=10), dict(level=1.5), dict(steps=0), dict(bias_correct=True)):
        with pytest.raises(ValueError):
            irf_bootstrap(r, **{"steps": 6, "n_boot": 199, **bad})


def _coverage(R, T, A, level, n_boot, seed):
    S = np.array([[1.0, 0.3], [0.3, 1.0]])
    tr = _true_irf(A, S, 6)
    rng = np.random.default_rng(seed)
    cov = []
    for r_ in range(R):
        Y = var_dgp(T, [A], S, rng)
        b = irf_bootstrap(fit_var(pd.DataFrame(Y, columns=["x", "y"]), 1), 6, n_boot, level, seed=r_)
        ok = (tr >= b["lower"]) & (tr <= b["upper"])
        cov.append(ok[1:].mean())
    cov = np.array(cov)
    return cov.mean(), cov.std(ddof=1) / np.sqrt(R)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.03: criterion 'residual-bootstrap IRF bands cover the truth at nominal rate on a planted VAR (200 replications)' is NOT met. The percentile residual bootstrap "
                   "without bias correction under-covers: independent Monte Carlo (VAR(1), nominal 0.90, 299 draws, 400 replications): coverage 0.867 at T=250 and 0.842 at T=100, 3.2 and 5.1 replication-level SE below nominal; "
                   "Kilian bias correction is refused (not implemented). Fails under --runxfail on the coverage assertion.")
def test_pin_bootstrap_irf_bands_cover_at_the_nominal_rate_200_replications():
    A = np.array([[0.5, 0.1], [0.2, 0.4]])
    cov, se = _coverage(200, 100, A, 0.90, 299, 82)
    assert cov >= 0.90 - 2 * se, (cov, se)


def test_bootstrap_irf_coverage_is_documented_close_to_but_below_nominal():
    """Not a pass of the nominal-rate criterion: this records the measured coverage band so the pin above cannot silently become vacuous."""
    A = np.array([[0.5, 0.1], [0.2, 0.4]])
    cov, se = _coverage(200, 250, A, 0.90, 299, 81)
    assert 0.80 < cov < 0.895 and se < 0.02


# ---------------------------------------------------------------------------------------------------------------------------- inputs
@pytest.mark.xfail(strict=True, reason="PIN P29.2.03: fit_var accepts samples with fewer usable observations than regressors (5 rows, 3 variables, p=3: 2 usable rows for 10 coefficients per equation) "
                   "and returns a minimum-norm least-squares 'fit' with a negative degrees-of-freedom divisor instead of refusing. Fails under --runxfail (no exception raised).")
def test_pin_fit_var_refuses_underdetermined_samples():
    rng = np.random.default_rng(90)
    with pytest.raises(ValueError):
        fit_var(pd.DataFrame(rng.standard_normal((5, 3))), 3)


def test_other_input_probes_are_refused():
    rng = np.random.default_rng(91)
    with pytest.raises(Exception):
        johansen(frame(np.cumsum(rng.standard_normal((100, 2)), axis=0)), 1, 3)
    with pytest.raises(Exception):
        fit_var(frame(rng.standard_normal((50, 2))), 1).forecast(0)
    with pytest.raises(Exception):
        johansen(pd.DataFrame({"a": np.ones(100), "b": rng.standard_normal(100)}))
