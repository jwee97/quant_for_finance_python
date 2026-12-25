"""P29.3.02 (Minnesota BVAR) and P29.4.01 (two-step dynamic factor model, Bai-Ng criteria). Production = src.econometrics.factor. Oracles = the closed-form conjugate posterior written independently here
(normal prior, precision form), OLS (src.econometrics.var and plain lstsq), analytic subspace angles (scipy), and planted truths. Synthetic only."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles

from src.econometrics.factor import bai_ng_criteria, fit_bvar, fit_dynamic_factor, nowcast
from src.econometrics.var import fit_var

warnings.filterwarnings("ignore")


def sim_var1(n, k, seed, rho=0.6, burn=50):
    rng = np.random.default_rng(seed)
    A = rho * np.eye(k) + 0.05 * rng.standard_normal((k, k)) / np.sqrt(k)
    while np.max(np.abs(np.linalg.eigvals(A))) > 0.95:
        A *= 0.9
    Y = np.zeros((n + burn, k))
    for t in range(1, n + burn):
        Y[t] = A @ Y[t - 1] + rng.standard_normal(k)
    return pd.DataFrame(Y[burn:], columns=[f"v{i}" for i in range(k)]), A


def closed_form(df, p, lam, decay, rw, sig):
    """Posterior mean of the conjugate normal prior with prior precision (sig_i j^decay / lam)^2 on lag j of variable i (theta = 1), prior mean rw on the own first lag, 0 elsewhere, and a flat-ish constant."""
    Y = df.to_numpy(float)
    n, k = Y.shape
    y, X = Y[p:], np.column_stack([np.ones(n - p)] + [Y[p - j: n - j] for j in range(1, p + 1)])
    prec = np.r_[1e-12, np.concatenate([np.repeat((sig * j ** decay / lam) ** 2, 1) for j in range(1, p + 1)])]
    B0 = np.zeros((1 + k * p, k))
    B0[1:1 + k] = np.diag(np.full(k, rw))
    D = np.diag(prec)
    return np.linalg.solve(X.T @ X + D, X.T @ y + D @ B0)


@pytest.mark.parametrize("p,lam,decay,rw", [(1, 0.2, 1.0, 0.0), (2, 0.1, 1.0, 0.0), (2, 0.5, 2.0, 1.0), (3, 0.3, 1.0, 0.5)])
def test_dummy_observation_posterior_equals_closed_form_conjugate_posterior(p, lam, decay, rw):
    df, _ = sim_var1(120, 5, 1)
    sig = np.array([np.std(np.diff(df.to_numpy()[:, i])) if rw == 1.0 else np.std(df.to_numpy()[:, i]) for i in range(5)])      # the documented 'legacy' scale
    res = fit_bvar(df, p=p, lam=lam, decay=decay, random_walk_mean=rw)
    B = closed_form(df, p, lam, decay, rw, sig)
    mine = np.vstack([res.intercept[None, :]] + [res.coefs[j].T for j in range(p)])
    assert np.allclose(mine, B, atol=1e-8)


def test_bga_scale_option_uses_univariate_ar_residual_sd():
    df, _ = sim_var1(150, 4, 2)
    Y = df.to_numpy()
    p = 2
    sig = []
    for i in range(4):
        Xa = np.column_stack([np.ones(len(Y) - p), Y[1:-1, i], Y[:-2, i]])
        e = Y[p:, i] - Xa @ np.linalg.lstsq(Xa, Y[p:, i], rcond=None)[0]
        sig.append(np.sqrt(e @ e / (len(e) - p - 1)))
    res = fit_bvar(df, p=p, lam=0.2, random_walk_mean=0.0, scale="ar_residual")
    B = closed_form(df, p, 0.2, 1.0, 0.0, np.array(sig))
    assert np.allclose(np.vstack([res.intercept[None, :]] + [res.coefs[j].T for j in range(p)]), B, atol=1e-8)
    with pytest.raises(ValueError):
        fit_bvar(df, scale="nonsense")


def test_limits_lambda_infinity_is_ols_and_lambda_zero_is_the_prior_mean():
    df, _ = sim_var1(100, 4, 3)
    ols = fit_var(df, 2)
    inf = fit_bvar(df, p=2, lam=float("inf"), random_walk_mean=0.0)
    assert np.allclose(inf.coefs, ols.coefs, atol=1e-9) and np.allclose(inf.intercept, ols.intercept, atol=1e-9)
    big = fit_bvar(df, p=2, lam=1e6, random_walk_mean=0.0)
    assert np.allclose(big.coefs, ols.coefs, atol=1e-5)
    zero = fit_bvar(df, p=2, lam=1e-6, random_walk_mean=0.7)
    assert np.allclose(zero.coefs[0], 0.7 * np.eye(4), atol=1e-6) and np.allclose(zero.coefs[1], 0.0, atol=1e-6)
    mid = [np.linalg.norm(fit_bvar(df, p=2, lam=l, random_walk_mean=0.0).coefs - ols.coefs) for l in (0.05, 0.2, 1.0, 5.0)]
    assert all(a > b for a, b in zip(mid, mid[1:]))                                                         # shrinkage is monotone in lambda


def test_bvar_improves_on_ols_in_large_n_small_t_simulation():
    """The documented BGR finding, shown as a simulation: N = 20 variables, T = 60, own-persistence VAR(1); out-of-sample one-step MSFE of the BVAR (lambda = 0.2) vs OLS over 100 draws."""
    wins, ratio = 0, []
    for s in range(100):
        df, A = sim_var1(70, 20, 100 + s, rho=0.6)
        train, last, nxt = df.iloc[:60], df.iloc[59].to_numpy(), df.iloc[60:70].to_numpy()
        o = fit_var(train, 1)
        b = fit_bvar(train, p=1, lam=0.2, random_walk_mean=0.0)
        # one-step forecasts for the 9 next origins
        errs = []
        for m in (o, b):
            f = [m.intercept + m.coefs[0] @ df.iloc[t].to_numpy() for t in range(59, 69)]
            errs.append(np.mean((np.array(f) - nxt) ** 2))
        ratio.append(errs[1] / errs[0])
        wins += errs[1] < errs[0]
    assert wins / 100 > 0.9 and np.median(ratio) < 0.9, (wins, np.median(ratio))


def test_bvar_input_checks():
    df, _ = sim_var1(80, 3, 4)
    r = fit_bvar(df, p=1)
    assert np.isfinite(r.coefs).all() and r.sigma_u.shape == (3, 3)


# ------------------------------------------------------------------------------------------------------------------------------------ dynamic factor model
def factor_panel(N, T, r, seed, sd=1.0):
    rng = np.random.default_rng(seed)
    F = np.zeros((T, r))
    e = rng.standard_normal((T, r))
    for t in range(1, T):
        F[t] = 0.6 * F[t - 1] + e[t]
    Lam = rng.standard_normal((N, r))
    return F, Lam, F @ Lam.T + sd * rng.standard_normal((T, N))


def test_bai_ng_selects_the_true_number_of_factors_in_at_least_95_percent_of_200_replications():
    hits = {"ic1": 0, "ic2": 0, "ic3": 0}
    for s in range(200):
        _, _, X = factor_panel(100, 200, 3, s)
        t = bai_ng_criteria(pd.DataFrame(X), k_max=8)
        for c in hits:
            hits[c] += int(t[c].idxmin()) == 3
    assert max(hits.values()) / 200 >= 0.95 and hits["ic2"] / 200 >= 0.95, hits                     # all three criteria are reported in the dossier


def test_bai_ng_inadequate_sample_is_reported_not_hidden():
    hits = sum(int(bai_ng_criteria(pd.DataFrame(factor_panel(10, 20, 3, s)[2]), 6)["ic2"].idxmin()) == 3 for s in range(60))
    assert hits / 60 < 0.95                                                                            # with N = 10, T = 20 the criterion is NOT reliable: the acceptance says 'adequate N, T'


def test_factor_space_angle_shrinks_as_n_and_t_grow():
    angles = []
    for N, T in [(15, 40), (40, 100), (100, 250)]:
        a = []
        for s in range(6):
            F, _, X = factor_panel(N, T, 2, s)
            r = fit_dynamic_factor(pd.DataFrame(X), 2, 1)
            a.append(np.degrees(subspace_angles(F, r.pca_factors.to_numpy()).max()))
        angles.append(np.mean(a))
    assert angles[0] > angles[1] > angles[2] and angles[2] < 12.0, angles


def test_ragged_edge_and_random_missing_values_reproduce_dense_estimates_up_to_a_documented_loss():
    F, Lam, X = factor_panel(60, 200, 2, 0)
    dense = fit_dynamic_factor(pd.DataFrame(X), 2, 1)
    ang_dense = np.degrees(subspace_angles(F, dense.filtered_factors.to_numpy()).max())
    rng = np.random.default_rng(1)
    Xm = X.copy()
    Xm[rng.random(X.shape) < 0.10] = np.nan                                                            # 10 percent missing completely at random
    miss = fit_dynamic_factor(pd.DataFrame(Xm), 2, 1)
    ang_miss = np.degrees(subspace_angles(F, miss.filtered_factors.to_numpy()).max())
    assert ang_miss < ang_dense + 8.0 and ang_miss < 20.0                                              # the loss from 10 percent MCAR is a few degrees (documented in the dossier)
    common = F @ Lam.T
    cc = fit_dynamic_factor(pd.DataFrame(Xm), 2, 1).common_component().to_numpy()
    mask = np.isnan(Xm)
    sd = X.std(axis=0)
    # recover the missing cells' common component: correlation of the nowcast with the true common component
    corr = np.corrcoef(cc[mask], common[mask])[0, 1]
    assert corr > 0.9, corr
    # ragged edge: the last 3 observations of 20 series are unpublished
    Xr = X.copy()
    Xr[-3:, :20] = np.nan
    r = fit_dynamic_factor(pd.DataFrame(Xr), 2, 1)
    now = nowcast(r, r.columns[0], pd.DataFrame(Xr, columns=r.columns))
    assert now.notna().all()            # the three missing recent values are filled by the common component


def test_filtered_nowcast_is_causal_given_parameters_while_smoothed_is_not():
    F, _, X = factor_panel(30, 160, 2, 3)
    res = fit_dynamic_factor(pd.DataFrame(X), 2, 1)
    cut = 100
    X2 = X.copy()
    X2[cut + 1:] = np.random.default_rng(0).standard_normal(X2[cut + 1:].shape) * 10
    Z = ((pd.DataFrame(X) - res.mean) / res.std).to_numpy()
    Z2 = ((pd.DataFrame(X2) - res.mean) / res.std).to_numpy()
    f1, f2 = res.model.filter(Z), res.model.filter(Z2)
    assert np.array_equal(f1.filtered_state[:cut + 1], f2.filtered_state[:cut + 1])                  # filter: no look-ahead with parameters held fixed
    s1, s2 = res.model.smooth(Z)["smoothed_state"], res.model.smooth(Z2)["smoothed_state"]
    assert not np.allclose(s1[:cut + 1], s2[:cut + 1])                                                # negative control: the smoother changes the past when the future changes


def test_parameters_estimated_on_the_full_sample_are_a_leak_so_the_adapter_refits_per_origin():
    """The fitted loadings use the whole sample passed to fit_dynamic_factor: nowcasting an early date with them is NOT point-in-time. The DFMForecaster adapter refits at every origin (tested for equality
    under a scrambled future in tests/test_ts_protocol.py); here we show the fit really depends on the future."""
    F, _, X = factor_panel(30, 200, 2, 5)
    a = fit_dynamic_factor(pd.DataFrame(X[:120]), 2, 1)
    b = fit_dynamic_factor(pd.DataFrame(X), 2, 1)
    assert not np.allclose(a.loadings.to_numpy(), b.loadings.to_numpy())
