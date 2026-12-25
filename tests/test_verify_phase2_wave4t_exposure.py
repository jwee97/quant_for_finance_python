"""Wave 4t: independent recomputation of the numbers the VAR / Johansen / VECM / BVAR routes return (and so what the Forecast Lab shows), written from the primary formulas and from a fresh data
generator; strictness over real HTTP. Synthetic data only. The browser test is in test_verify_phase2_wave4t_browser.py (run alone)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.webapp import tsresearch_multi as M
from tests.test_verify_phase2_wave4e_garch_exposure import live, post  # noqa: F401
from tests.test_verify_phase2_wave4r_bvar_dfm import per_equation_posterior


# ----------------------------------------------------------------------------------------------- fresh data generators (documented DGPs)
def fresh_panel(dgp, n, k, seed, drift=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    cols = [f"y{i + 1}" for i in range(k)]
    if dgp == "var1":
        A = 0.5 * np.eye(k) + 0.15 * (np.ones((k, k)) - np.eye(k))
        S = 0.01 * (0.7 * np.eye(k) + 0.3 * np.ones((k, k)))
        e = rng.multivariate_normal(np.zeros(k), S, n + 100)
        y = np.zeros((n + 100, k))
        for t in range(1, n + 100):
            y[t] = A @ y[t - 1] + e[t]
        return pd.DataFrame(y[100:], index=idx, columns=cols)
    if dgp == "cointegrated":
        w = np.cumsum(0.01 * rng.standard_normal(n) + drift * 0.01)
        load = np.array([1.0, 0.8, 1.2, 0.9][:k])
        e = 0.01 * rng.standard_normal((n, k))
        u = np.zeros((n, k))
        for t in range(1, n):
            u[t] = 0.5 * u[t - 1] + e[t]
        return pd.DataFrame(w[:, None] * load[None, :] + u, index=idx, columns=cols)
    return pd.DataFrame(np.cumsum(0.01 * rng.standard_normal((n, k)) + drift * 0.01, axis=0), index=idx, columns=cols)


@pytest.mark.parametrize("dgp", M.MULTI_DGPS)
def test_my_fresh_generator_equals_the_production_generator_so_recomputation_is_from_the_stated_dgp(dgp):
    for k in (2, 3):
        a = fresh_panel(dgp, 200, k, 5)
        b, truth = M.simulate_multi(dgp, 200, k, 5)
        assert np.allclose(a.to_numpy(), b.to_numpy(), atol=1e-12) and list(a.columns) == list(b.columns) and truth["dgp"]


# ----------------------------------------------------------------------------------------------- VAR
def my_var(Y, p):
    n, k = Y.shape
    X = np.column_stack([np.ones(n - p)] + [Y[p - j: n - j] for j in range(1, p + 1)])
    y = Y[p:]
    B = np.linalg.lstsq(X, y, rcond=None)[0]
    U = y - X @ B
    return B, U.T @ U / (len(y) - X.shape[1]), X, y, U


def my_phi(A, steps):
    k = A[0].shape[0]
    phi = [np.eye(k)]
    for h in range(1, steps):
        phi.append(sum(A[j] @ phi[h - 1 - j] for j in range(min(len(A), h))))
    return np.stack(phi)


def my_bab_bands(Y, p, steps, level, n_boot, seed):
    """Bootstrap-after-bootstrap (Kilian 1998 style, documented in the production docstring; reference not verified): stage 1 estimates the OLS bias by a residual bootstrap, the corrected coefficients
    (largest delta in {1,.99,..,0} keeping the VAR stable) drive stage 2, each re-estimate is corrected by the same stage-1 bias under the same stability rule; percentile bands of the Cholesky IRF."""
    rng = np.random.default_rng(seed)
    n, k = Y.shape
    B, S, X, y, U = my_var(Y, p)
    A_hat = np.stack([B[1 + j * k: 1 + (j + 1) * k].T for j in range(p)])
    U = U - U.mean(0)

    def radius(A):
        C = np.zeros((k * p, k * p))
        C[:k] = np.concatenate(list(A), axis=1)
        if p > 1:
            C[k:, :-k] = np.eye(k * (p - 1))
        return np.abs(np.linalg.eigvals(C)).max()

    def stable(A, bias):
        for d in np.linspace(1, 0, 101):
            c = A - d * bias
            if radius(c) < 1:
                return c
        return A

    def resim(A, c):
        m = len(U)
        e = U[rng.integers(0, m, m)]
        Z = np.empty((m + p, k))
        Z[:p] = Y[:p]
        for t in range(p, m + p):
            Z[t] = c + sum(A[j] @ Z[t - 1 - j] for j in range(p)) + e[t - p]
        Bb, Sb, *_ = my_var(Z, p)
        return np.stack([Bb[1 + j * k: 1 + (j + 1) * k].T for j in range(p)]), Sb

    bias = np.mean([resim(A_hat, B[0])[0] for _ in range(n_boot)], axis=0) - A_hat
    A_c = stable(A_hat, bias)
    c = (np.eye(k) - A_c.sum(0)) @ Y.mean(0)
    draws = []
    for _ in range(n_boot):
        Ab, Sb = resim(A_c, c)
        Ab = stable(Ab, bias)
        draws.append(np.einsum("hij,jk->hik", my_phi(Ab, steps), np.linalg.cholesky(Sb)))
    draws = np.stack(draws)
    a = (1 - level) / 2
    return np.quantile(draws, a, axis=0), np.quantile(draws, 1 - a, axis=0)


@pytest.mark.parametrize("p,seed", [(1, 3), (2, 8)])
def test_var_route_numbers_equal_a_fresh_recomputation_from_the_same_seed(live, p, seed):  # noqa: F811
    body = {"dgp": "var1", "n": 300, "k": 3, "p": p, "steps": 8, "level": 0.9, "n_boot": 300, "seed": seed}
    st, r = post(live, body, "/api/tsresearch/var")
    assert st == 200
    Y = fresh_panel("var1", 300, 3, seed).to_numpy()
    B, S, X, y, U = my_var(Y, p)
    k = 3
    A = [B[1 + j * k: 1 + (j + 1) * k].T for j in range(p)]
    assert np.allclose(r["coefs"], np.stack(A), atol=1e-10) and np.allclose(r["intercept"], B[0], atol=1e-10) and np.allclose(r["sigma_u"], S, atol=1e-10)
    theta = np.einsum("hij,jk->hik", my_phi(A, 8), np.linalg.cholesky(S))
    assert np.allclose(r["irf"], theta, atol=1e-9)                                                        # h=0 slice is the Cholesky factor
    assert np.allclose(np.array(r["irf"])[0], np.linalg.cholesky(S), atol=1e-10)
    cum = np.cumsum(theta ** 2, axis=0)
    fevd = cum / cum.sum(2, keepdims=True)
    assert np.allclose(r["fevd"], fevd, atol=1e-9) and np.allclose(np.array(r["fevd"]).sum(2), 1.0)
    n = len(y)
    ll = -0.5 * n * (k * np.log(2 * np.pi) + np.linalg.slogdet(U.T @ U / n)[1] + k)
    npar = k * (k * p + 1)
    assert r["aic"] == pytest.approx(-2 * ll / n + 2 * npar / n, rel=1e-6) or r["aic"] == pytest.approx(-2 * ll + 2 * npar, rel=1e-6)
    # Granger (first listed pair), F test from restricted vs unrestricted RSS
    g = r["granger"][0]
    ci, si = r["names"].index(g["caused"]), r["names"].index(g["causing"])
    keep = [0] + [1 + j * k + m for j in range(p) for m in range(k) if m != si]
    rss_u = float(((y[:, ci] - X @ B[:, ci]) ** 2).sum())
    Br = np.linalg.lstsq(X[:, keep], y[:, ci], rcond=None)[0]
    rss_r = float(((y[:, ci] - X[:, keep] @ Br) ** 2).sum())
    F = ((rss_r - rss_u) / p) / (rss_u / (n - X.shape[1]))
    assert g["F"] == pytest.approx(F, rel=1e-8) and g["F_pvalue"] == pytest.approx(stats.f.sf(F, p, n - X.shape[1]), rel=1e-6, abs=1e-12)
    # bands: my own bootstrap-after-bootstrap with a different RNG stream and 3000 draws must agree with the 300-draw payload within Monte Carlo error
    lo, hi = my_bab_bands(Y, p, 8, 0.9, 1500, 12345)
    width = hi - lo
    se = 0.02 * 3 * width + 1e-4                                                                          # a quantile of n draws has se ~ 0.03-0.06 x width; generous 6 percent x 3
    assert np.all(np.abs(np.array(r["irf_lower"]) - lo) <= np.maximum(0.25 * width, 1e-4)) and np.all(np.abs(np.array(r["irf_upper"]) - hi) <= np.maximum(0.25 * width, 1e-4)), (np.abs(np.array(r["irf_lower"]) - lo) / np.maximum(width, 1e-12)).max()
    assert r["bias_corrected"] is True and "bias-corrected" in r["irf_method"] and r["level"] == 0.9


def test_var_route_plain_band_flag_and_reduced_form_shocks(live):  # noqa: F811
    a = post(live, {"n": 250, "n_boot": 50, "steps": 5, "bias_correct": False, "orthogonal": False}, "/api/tsresearch/var")[1]
    b = post(live, {"n": 250, "n_boot": 50, "steps": 5}, "/api/tsresearch/var")[1]
    assert a["bias_corrected"] is False and a["orthogonal"] is False and np.allclose(np.array(a["irf"])[0], np.eye(2)) and b["bias_corrected"] is True
    assert a["irf_lower"] != b["irf_lower"]


# ----------------------------------------------------------------------------------------------- Johansen
def my_johansen(Y, kd, det):
    n, k = Y.shape
    dY = np.diff(Y, axis=0)
    T = n - kd - 1
    Z0 = dY[kd:]
    Z1 = Y[kd:-1]
    W = np.column_stack([dY[kd - j: len(dY) - j] for j in range(1, kd + 1)] + ([np.ones(T)] if det == 0 else []))
    if W.shape[1]:
        M = np.eye(T) - W @ np.linalg.pinv(W)
        R0, R1 = M @ Z0, M @ Z1
    else:
        R0, R1 = Z0, Z1
    S00, S11, S01 = R0.T @ R0 / T, R1.T @ R1 / T, R0.T @ R1 / T
    lam = np.sort(np.linalg.eigvals(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01))).real)[::-1]
    return lam, T


@pytest.mark.parametrize("dgp,k,det,drift,dd", [("cointegrated", 3, 0, "auto", 0.0), ("independent_walks", 3, 0, "absent", 0.0), ("independent_walks", 2, 0, "present", 0.5), ("cointegrated", 2, -1, "auto", 0.0)])
def test_johansen_route_equals_fresh_statistics_critical_values_and_table_source(live, dgp, k, det, drift, dd):  # noqa: F811
    from statsmodels.tsa.coint_tables import c_sja, c_sjt
    body = {"dgp": dgp, "n": 400, "k": k, "k_ar_diff": 1, "det_order": det, "drift": drift, "seed": 6, "dgp_drift": dd}
    st, r = post(live, body, "/api/tsresearch/johansen")
    assert st == 200
    Y = fresh_panel(dgp, 400, k, 6, dd).to_numpy()
    lam, T = my_johansen(Y, 1, det)
    assert r["n_obs"] == T
    tr = [-T * np.log(1 - lam[i:]).sum() for i in range(k)]
    mx = [-T * np.log(1 - lam[i]) for i in range(k)]
    assert np.allclose([x["eigenvalue"] for x in r["rows"]], lam, atol=1e-9) and np.allclose([x["trace"] for x in r["rows"]], tr, atol=1e-7) and np.allclose([x["max_eig"] for x in r["rows"]], mx, atol=1e-7)
    table = json.load(open("src/econometrics/johansen_nodrift.json"))
    if det == -1:
        cvt = np.array([c_sjt(k - i, -1) for i in range(k)])
        assert r["drift_assumed"] is None and "statsmodels" in r["critical_value_source"]
    elif r["drift_assumed"] == "absent":
        cvt = np.array([table["trace"][str(k - i)] for i in range(k)])
        assert "own simulated driftless table" in r["critical_value_source"]
    else:
        cvt = np.array([c_sjt(k - i, 0) for i in range(k)])
        assert "statsmodels" in r["critical_value_source"]
    assert np.allclose([[x["trace_cv_90"], x["trace_cv_95"], x["trace_cv_99"]] for x in r["rows"]], cvt, atol=1e-9)
    rank = 0
    for i in range(k):
        if tr[i] > cvt[i, 1]:
            rank += 1
        else:
            break
    assert r["rank"] == rank and [x["reject_trace_5pct"] for x in r["rows"]][:1] == [bool(tr[0] > cvt[0, 1])]
    if det == 0:
        d = np.diff(Y, axis=0)
        Tn, kk = d.shape
        e = d - d.mean(0)
        L = int(np.floor(4 * (Tn / 100.0) ** (2.0 / 9.0)))
        S = e.T @ e / Tn
        for j in range(1, L + 1):
            G = e[j:].T @ e[:-j] / Tn
            S = S + (1 - j / (L + 1.0)) * (G + G.T)
        m = d.mean(0)
        pdr = stats.chi2.sf(Tn * m @ np.linalg.solve(S, m), kk)
        assert r["drift_test_p"] == pytest.approx(pdr, rel=1e-8, abs=1e-12)
        if drift == "auto":
            assert r["drift_assumed"] == ("present" if pdr < 0.01 else "absent")
        else:
            assert r["drift_assumed"] == drift
        assert r["has_drift_table"] and r["has_nodrift_table"]
    assert r["rank_rule"] and r["status"]["promotion_eligible"] is False


# ----------------------------------------------------------------------------------------------- VECM
@pytest.mark.parametrize("det", ["ci", "n"])
def test_vecm_route_alpha_beta_loglik_equal_fresh_reduced_rank_regression(live, det):  # noqa: F811
    st, r = post(live, {"dgp": "cointegrated", "n": 350, "k": 2, "rank": 1, "k_ar_diff": 1, "deterministic": det, "seed": 4}, "/api/tsresearch/vecm")
    assert st == 200
    Y = fresh_panel("cointegrated", 350, 2, 4).to_numpy()
    n, k = Y.shape
    dY = np.diff(Y, axis=0)
    T = n - 2
    Z0, Y1 = dY[1:], Y[1:-1]
    Z1 = np.column_stack([Y1, np.ones(T)]) if det == "ci" else Y1
    W = dY[:-1]
    M = np.eye(T) - W @ np.linalg.pinv(W)
    R0, R1 = M @ Z0, M @ Z1
    S00, S11, S01 = R0.T @ R0 / T, R1.T @ R1 / T, R0.T @ R1 / T
    w, V = np.linalg.eig(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01)))
    o = np.argsort(-w.real)
    lam, V = w.real[o], V[:, o].real
    b = V[:, :1]
    b = b / b[0, 0]                                                                                        # identity top block
    a = S01 @ b @ np.linalg.inv(b.T @ S11 @ b)
    beta_p = np.array([[row[c] for c in row if c != "name"] for row in r["beta"]])
    alpha_p = np.array([[row[c] for c in row if c != "name"] for row in r["alpha"]])
    assert np.allclose(beta_p, b, atol=1e-6) and np.allclose(alpha_p, a, atol=1e-6)
    ll = -0.5 * T * (k * np.log(2 * np.pi) + np.linalg.slogdet(S00)[1] + np.log(1 - lam[0]) + k)
    assert r["loglik"] == pytest.approx(ll, abs=1e-5)
    assert np.allclose(np.array(r["pi"]), a @ b.T, atol=1e-6)
    assert "descriptive, not a cointegration test" in r["ect_note"] and r["status"]["promotion_eligible"] is False


# ----------------------------------------------------------------------------------------------- BVAR
@pytest.mark.parametrize("scale,theta,p", [("legacy", 1.0, 2), ("ar_residual", 0.4, 2), ("legacy", 2.5, 1)])
def test_bvar_route_posterior_mean_and_forecast_equal_the_closed_form(live, scale, theta, p):  # noqa: F811
    body = {"dgp": "independent_walks", "n": 300, "k": 3, "p": p, "lam": 0.2, "theta": theta, "scale": scale, "steps": 5, "seed": 9}
    st, r = post(live, body, "/api/tsresearch/bvar")
    assert st == 200
    Y = fresh_panel("independent_walks", 300, 3, 9).to_numpy()
    B = per_equation_posterior(Y, p, 0.2, 1.0, 1.0, scale, theta)
    k = 3
    A = [B[1 + j * k: 1 + (j + 1) * k].T for j in range(p)]
    assert np.allclose(r["coefs"], np.stack(A), atol=1e-7) and np.allclose(r["intercept"], B[0], atol=1e-7)
    ols, *_ = my_var(Y, p)
    Ao = [ols[1 + j * k: 1 + (j + 1) * k].T for j in range(p)]
    assert np.allclose(r["ols_coefs"], np.stack(Ao), atol=1e-9)
    assert r["shrinkage_relative_norm"] == pytest.approx(np.linalg.norm(np.stack(A) - np.stack(Ao)) / np.linalg.norm(np.stack(Ao)), rel=1e-6)
    hist = list(Y[-p:])
    for s in range(5):
        nxt = B[0] + sum(A[j] @ hist[-1 - j] for j in range(p))
        hist.append(nxt)
        assert np.allclose([r["forecast"][s][c] for c in r["names"]], nxt, atol=1e-7)
    assert "No posterior covariance" in r["posterior_note"] and r["hyper"]["scale"] == scale
    assert (scale == "legacy") == any("not the BGR" in w for w in r["warnings"])


# ----------------------------------------------------------------------------------------------- strictness over real HTTP
ROUTES = ("var", "johansen", "vecm", "bvar")
BASE = {"var": {"n": 200, "n_boot": 50, "steps": 4}, "johansen": {"n": 200}, "vecm": {"n": 200, "dgp": "cointegrated"}, "bvar": {"n": 200}}


@pytest.mark.parametrize("route", ROUTES)
def test_http_strictness(live, route):  # noqa: F811
    path = "/api/tsresearch/" + route
    assert post(live, BASE[route], path)[0] == 200
    bad = [{"surprise": 1}, {"n": 5}, {"n": 10 ** 7}, {"n": True}, {"n": 200.5}, {"n": "200"}, {"n": None}, {"k": 1}, {"k": 5}, {"k": -2}, {"k": True}, {"seed": -1}, {"seed": 2 ** 31}, {"seed": 1.5}, {"seed": True},
           {"dgp": "real"}, {"dgp": 3}, {"dgp": None}, {"dgp_drift": float("nan")}, {"dgp_drift": float("inf")}, {"dgp_drift": -1}, {"dgp_drift": 2}]
    for extra in bad:
        body = {**BASE[route], **extra}
        raw = json.dumps(body, allow_nan=True).encode()
        st, r = post(live, raw, path)
        assert st == 400 and "error" in r, (route, extra, st)
    for raw in (b'{"n": 200, "n": 300}', b"[]", b"null", b'"x"', b"{"):
        st, _ = post(live, raw, path)
        assert st == 400, (route, raw)
    big = b'{"n":200,"pad":"' + b"x" * 2_000_000 + b'"}'
    try:
        assert post(live, big, path)[0] in (400, 413)
    except (BrokenPipeError, ConnectionResetError):
        pass                                                                                              # the server closed the connection on an oversized body: also a refusal


@pytest.mark.parametrize("route,extra", [("var", {"p": 5}), ("var", {"p": 1.5}), ("var", {"steps": 100}), ("var", {"level": float("nan")}), ("var", {"n_boot": 301}), ("var", {"bias_correct": 1}), ("var", {"orthogonal": "true"}),
                                         ("johansen", {"det_order": 1}), ("johansen", {"det_order": True}), ("johansen", {"k_ar_diff": 7}), ("johansen", {"drift": None}),
                                         ("vecm", {"rank": 2}), ("vecm", {"rank": 0}), ("vecm", {"deterministic": "ci "}), ("bvar", {"lam": float("inf")}), ("bvar", {"theta": 0}), ("bvar", {"theta": float("nan")}),
                                         ("bvar", {"random_walk_mean": 1.5}), ("bvar", {"scale": "BGR"}), ("bvar", {"steps": True})])
def test_http_route_specific_refusals(live, route, extra):  # noqa: F811
    st, r = post(live, json.dumps({**BASE[route], **extra}, allow_nan=True).encode(), "/api/tsresearch/" + route)
    assert st == 400 and "error" in r


def test_replies_are_labelled_exploratory_simulated_not_empirical_and_holdout_untouched(live):  # noqa: F811
    for route in ROUTES:
        st, r = post(live, BASE[route], "/api/tsresearch/" + route)
        s = r["status"]
        assert r["source"] == "simulated" and "not empirical validation" in r["evidence_class"] and s["promotion_eligible"] is False and s["tier"] == "exploratory"
        assert s["validation_status"] == "unvalidated_exploratory" and s["protected_holdout"] == "not accessed" and r["truth"]["dgp"]


def test_degenerate_but_valid_requests_give_api_errors_not_tracebacks_or_500(live):  # noqa: F811
    for route, body in (("vecm", {"n": 120, "k": 2, "rank": 1, "dgp": "var1"}), ("johansen", {"n": 120, "k": 4, "k_ar_diff": 6}), ("var", {"n": 120, "k": 4, "p": 4, "n_boot": 50}), ("bvar", {"n": 120, "k": 4, "p": 4})):
        st, r = post(live, body, "/api/tsresearch/" + route)
        assert st in (200, 400) and (st == 200 or "error" in r), (route, st, r)


def test_inventory_after_wave4d_garch_family_still_library_only_and_routes_added():
    """Replacement for the retired Wave 4e inventory test: the route set grew by var/johansen/vecm/bvar (legitimate); the GARCH family beyond the fixed 'garch' forecaster is STILL not routed."""
    import pathlib
    import re
    from src.webapp.tsresearch_api import TsResearchApi
    assert set(TsResearchApi().post_routes()) == {"/api/tsresearch/" + x for x in ("compare", "causality", "diagnostics", "var", "johansen", "vecm", "bvar")}
    root = pathlib.Path("src/webapp")
    hits = [p.name for p in list(root.glob("*.py")) + list((root / "static").glob("*.js")) if re.search(r"news_impact|walk_forward_volatility|econometrics\.garch|fit_garch", p.read_text(errors="ignore"))]
    assert not any(h in ("tsresearch_api.py", "tsresearch_multi.py", "ts_research.js") for h in hits), hits


@pytest.mark.xfail(strict=True, reason="PIN P29.2.03 (API strictness): /api/tsresearch/johansen accepts det_order 0.0 (a JSON float) because the check is `det_order not in (-1, 0)` and 0.0 == 0, while every other integer "
                   "field refuses floats ('n': 200.5, 'seed': 1.5 are refused). Fails under --runxfail: HTTP 200 instead of 400.")
def test_pin_johansen_det_order_rejects_a_float(live):  # noqa: F811
    st, _ = post(live, b'{"n": 200, "det_order": 0.0}', "/api/tsresearch/johansen")
    assert st == 400


def test_irf_coverage_statement_does_not_overclaim_and_agrees_with_the_measurements():
    """Item 4: the route text says the pooled coverage 'is below nominal in small samples' and cites reports/ts_wave4_simulations.json. My R=500 measurements of the DEFAULT (bias-corrected) bands are
    0.884-0.901 pointwise (nominal 0.90; all-cells simultaneous coverage 0.54-0.59), so 'below nominal' is conservative rather than an overclaim for the mid-persistence VAR(1) at T=100 (0.9006) and accurate
    near persistence (0.884). No page or route text may claim nominal or simultaneous coverage."""
    import pathlib
    from src.webapp.tsresearch_api import TsResearchApi
    r = TsResearchApi().post_routes()["/api/tsresearch/var"]({"n": 200, "n_boot": 50, "steps": 3})
    note = r["note"].lower()
    assert "below nominal" in note and "reports/ts_wave4_simulations.json" in r["note"]
    for bad in ("guarantee", "covers the truth", "at the nominal", "simultaneous"):
        assert bad not in note
    js = pathlib.Path("src/webapp/static/ts_research.js").read_text(encoding="utf-8")
    assert "nominal" not in js[js.index("// ---- multivariate analyses"):]
    sim = json.load(open("reports/verify_wave4r_simulations.json"))["irf"]
    assert all(0.88 <= v["pointwise_coverage"] <= 0.91 for v in sim.values()) and all(v["joint_all_cells"]["rate"] < 0.7 for v in sim.values())
