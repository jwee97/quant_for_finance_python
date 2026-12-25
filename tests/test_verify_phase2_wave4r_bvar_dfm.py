"""Wave 4r re-verification of P29.3.02 (BVAR) and P29.4.01 (DFM model selection). Fresh oracles; synthetic data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.econometrics.factor import bai_ng_criteria, fit_bvar, select_n_factors
from src.econometrics.var import fit_var
from tests.test_verify_phase2_wave4e_bvar_dfm import coef_matrix, design, factor_panel, prior_scale, rw_panel


def per_equation_posterior(Y, p, lam, delta, decay, kind, theta):
    """Posterior mean of each equation m separately: ridge with prior precision (l^decay sigma_j / lam)^2 on the coefficient of variable j at lag l, multiplied by 1/theta^2 when j != m
    (cross-variable prior sd is theta times the own-variable one), own-first-lag prior mean ``delta``, others 0, intercept (practically) flat. Normal equations, written from scratch."""
    n, k = Y.shape
    sig = prior_scale(Y, p, kind, delta)
    y, X = design(Y, p)
    K = 1 + k * p
    B = np.empty((K, k))
    for m in range(k):
        prec = np.zeros(K)
        prec[0] = 1e-12
        b0 = np.zeros(K)
        for l in range(1, p + 1):
            for j in range(k):
                v = (l ** decay) ** 2 * sig[j] ** 2 / lam ** 2
                prec[1 + (l - 1) * k + j] = v if (theta is None or j == m) else v / theta ** 2
        b0[1 + m] = delta
        B[:, m] = np.linalg.solve(X.T @ X + np.diag(prec), X.T @ y[:, m] + prec * b0)
    return B


@pytest.mark.parametrize("p,lam,delta,decay,kind,theta", [(1, 0.2, 1.0, 1.0, "legacy", 0.3), (2, 0.15, 1.0, 1.0, "legacy", 2.5), (2, 0.3, 0.0, 2.0, "legacy", 0.5),
                                                          (1, 0.2, 1.0, 1.0, "ar_residual", 0.3), (2, 0.25, 0.5, 1.5, "ar_residual", 3.0), (3, 0.2, 1.0, 1.0, "ar_residual", 0.1)])
def test_theta_posterior_equals_independent_per_equation_closed_form(p, lam, delta, decay, kind, theta):
    Y = rw_panel(90, 4, 30 + p)
    r = fit_bvar(pd.DataFrame(Y), p, lam=lam, theta=theta, decay=decay, random_walk_mean=delta, scale=kind)
    assert np.allclose(coef_matrix(r), per_equation_posterior(Y, p, lam, delta, decay, kind, theta), atol=1e-8, rtol=1e-8)


def test_theta_one_is_the_joint_solve_and_limits_in_theta_and_lambda():
    Y = rw_panel(100, 3, 41)
    d = pd.DataFrame(Y)
    assert np.allclose(coef_matrix(fit_bvar(d, 2, lam=0.2, theta=1.0)), coef_matrix(fit_bvar(d, 2, lam=0.2)), atol=1e-12)
    k, p = 3, 2
    tiny = coef_matrix(fit_bvar(d, p, lam=0.2, theta=1e-6))
    off = [(1 + l * k + j, m) for l in range(p) for j in range(k) for m in range(k) if j != m]
    assert max(abs(tiny[i, m]) for i, m in off) < 1e-4                                                   # theta -> 0: every cross-variable coefficient -> its prior mean 0
    big = coef_matrix(fit_bvar(d, p, lam=0.2, theta=1e7))
    free = per_equation_posterior(Y, p, 0.2, 1.0, 1.0, "legacy", 1e7)
    assert np.allclose(big, free, atol=1e-6)                                                             # theta -> infinity: cross coefficients unpenalised (equation-wise ridge on own lags only)
    ols = fit_var(d, p)
    assert np.allclose(coef_matrix(fit_bvar(d, p, lam=1e8)), np.vstack([ols.intercept[None, :]] + [ols.coefs[j].T for j in range(p)]), atol=1e-5)    # lam -> infinity: OLS
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fit_bvar(d, 2, lam=0.2, theta=bad)


def test_default_scale_is_legacy_and_documented_as_not_bgr_and_ar_residual_matches_the_bgr_definition():
    assert fit_bvar.__defaults__ is not None
    import inspect
    sig = inspect.signature(fit_bvar)
    assert sig.parameters["scale"].default == "legacy"
    doc = fit_bvar.__doc__
    assert "NOT the BGR prior scale" in doc and "ar_residual" in doc
    # BGR sigma_i = residual sd of a univariate AR(p) with constant: my own recomputation
    rng = np.random.default_rng(13)
    Y = np.zeros((300, 2))
    for t in range(1, 300):
        Y[t] = 0.3 * Y[t - 1] + rng.standard_normal(2)
    s = prior_scale(Y, 2, "ar_residual", 1.0)
    for i in range(2):
        y, X = design(Y[:, [i]], 2)
        e = y[:, 0] - X @ np.linalg.lstsq(X, y[:, 0], rcond=None)[0]
        assert s[i] == pytest.approx(np.sqrt(e @ e / (len(y) - 3)))


# ----------------------------------------------------------------------------------------------------------- DFM / Bai-Ng
def fresh_ic(X, kmax):
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    T, N = Z.shape
    ev = np.linalg.eigvalsh(Z @ Z.T)[::-1]                                                              # squared singular values
    rows = []
    for k in range(1, kmax + 1):
        V = ev[k:].sum() / (N * T)
        C2 = min(N, T)
        rows.append((np.log(V) + k * (N + T) / (N * T) * np.log(N * T / (N + T)), np.log(V) + k * (N + T) / (N * T) * np.log(C2), np.log(V) + k * np.log(C2) / C2))
    return np.array(rows)


def test_bai_ng_definitions_and_default_selector_equal_fresh_formulas_and_ic3_penalty_is_data_independent():
    _, _, X = factor_panel(60, 120, 2, 7)
    tab = bai_ng_criteria(pd.DataFrame(X), 6)
    assert np.allclose(tab[["ic1", "ic2", "ic3"]].to_numpy(), fresh_ic(X, 6), atol=1e-9)
    f = fresh_ic(X, 6)
    assert select_n_factors(pd.DataFrame(X)) == int(np.argmin(f[:, 1]) + 1)                              # default is IC2
    assert select_n_factors(pd.DataFrame(X), criterion="ic1") == int(np.argmin(f[:, 0]) + 1)
    with pytest.raises(ValueError):
        select_n_factors(pd.DataFrame(X), criterion="ic4")
    # Penalty algebra (Bai-Ng 2002 definitions as coded and recomputed): g3 = ln C2 / C2 <= (N+T)/(NT) ln C2 = g2 for every N,T, with equality only as N,T -> the same limit order: IC3 never
    # penalises more than IC2 and its penalty does not depend on the data, so no tuning of it is possible inside the criterion.
    for N, T in ((20, 20), (50, 100), (100, 200), (200, 200), (300, 300), (1000, 100)):
        C2 = min(N, T)
        assert np.log(C2) / C2 <= (N + T) / (N * T) * np.log(C2) + 1e-15


def test_ic1_and_ic2_select_the_true_r_in_at_least_95_percent_of_200_replications_ic3_reported():
    R, ok = 200, {"ic1": 0, "ic2": 0, "ic3": 0}
    for s in range(R):
        _, _, X = factor_panel(100, 200, 3, 9000 + s)
        tab = bai_ng_criteria(pd.DataFrame(X), 8)
        for c in ok:
            ok[c] += int(tab[c].idxmin()) == 3
    assert ok["ic1"] / R >= 0.95 and ok["ic2"] / R >= 0.95, ok
    assert ok["ic3"] / R < 0.95, ok                                                                      # documents (does not hide) that the literal 'Bai-Ng IC' wording is not met by IC3 here
